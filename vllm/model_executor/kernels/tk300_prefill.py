# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager SM120 specializations for the DSV4.1 DP8 prefill placement."""

import ctypes
import os
from functools import lru_cache

import torch

ENABLED = (
    os.getenv("DSV41_ENGINE_ROLE") == "prefill"
    and os.getenv("DSV41_DP8_LSA") == "1"
    and os.getenv("DSV41_TK300_PREFILL") == "1"
)
LIB_DIR = os.getenv("DSV41_TK300_LIB_DIR", "/opt/prefill-lsa")


@lru_cache
def entry(name, symbol, pointers, integers):
    mod = ctypes.CDLL(os.path.join(LIB_DIR, name + ".so"))
    op = getattr(mod, symbol)
    op.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
    op.restype = ctypes.c_int
    return op


def eligible(t, *operands):
    return (
        ENABLED
        and t.is_cuda
        and torch.cuda.get_device_capability(t.device) == (12, 0)
        and torch.accelerator.current_device_index() == t.device.index
        and not torch.cuda.is_current_stream_capturing()
        and all(
            x is None or (x.device == t.device and x.data_ptr() % 16 == 0)
            for x in operands
        )
    )


def launch(fn, tensors, *args):
    ptrs = [None if t is None else t.data_ptr() for t in tensors]
    rc = fn(torch.cuda.current_stream().cuda_stream, *ptrs, *args)
    if rc:
        raise RuntimeError(f"{fn.__name__} CUDA launch error {rc}")


def permute(
    aq,
    aq_scale,
    topk_ids,
    local_num_experts,
    expert_map,
    expert_tokens_meta,
    aq_out,
    block_size,
    use_psum_layout,
    live_ends_out,
):
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        deepgemm_moe_permute,
    )
    from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

    x, sf, ids, em, y, meta = (
        aq,
        aq_scale,
        topk_ids,
        expert_map,
        aq_out,
        expert_tokens_meta,
    )
    n = x.shape[0]
    m = y.shape[0]
    buffers = x, sf, ids, em, y
    if not (
        x.dtype == torch.int8
        and local_num_experts == 49
        and block_size == 16
        and not use_psum_layout
        and sf is not None
        and x.shape == (n, 2560)
        and 0 < n <= 16384
        and m == ((n * 6 + 49 * 127 + 127) & ~127)
        and ids.shape == (n, 6)
        and ids.dtype == torch.int64
        and sf.shape == (n, 160)
        and sf.dtype == torch.uint8
        and y.dtype == torch.int8
        and y.shape == (m, 2560)
        and x.data_ptr() != y.data_ptr()
        and (
            meta is None
            or (meta.expert_num_tokens_cpu is None and meta.expert_num_tokens is None)
        )
        and (
            em is None
            or (em.dtype == torch.int32 and em.ndim == 1 and 49 <= em.numel() <= 4096)
        )
        and all(t is None or t.is_contiguous() for t in buffers)
        and get_mk_alignment_for_contiguous_layout()[0] == 128
        and eligible(x, *buffers)
    ):
        return deepgemm_moe_permute(
            x,
            sf,
            ids,
            local_num_experts,
            em,
            meta,
            aq_out=y,
            block_size=block_size,
            use_psum_layout=use_psum_layout,
            live_ends_out=live_ends_out,
        )
    opt = dict(device=x.device, dtype=torch.int32)
    # The extra 128 words are counters and prefix workspace.
    groups = torch.full((m + 128,), -1, **opt)
    inverse = torch.empty((n, 6), **opt)
    aux = torch.empty_like(inverse)
    scales = torch.empty((40, m), **opt).T
    ends = torch.empty((49,), **opt)
    launch(
        entry("route", "route", 11, 3),
        (*buffers, scales, groups, inverse, ends, aux),
        n,
        m,
        em.numel() if em is not None else 49,
    )
    if live_ends_out is not None:
        live_ends_out.append(ends)
    return y, scales, groups[:m], inverse, 128


def grouped(a, b, out, groups, *, use_psum_layout, recipe_a, recipe_b):
    from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous

    x, sx = a
    w, sw = b
    m, n = out.shape
    k = 5120 if n == 4608 else 2304
    q = k // 128
    operands = x, sx, w, sw, out, groups
    if not (
        n in (4608, 5120)
        and 0 < m <= 105000
        and m % 128 == 0
        and x.shape == (m, k // 2)
        and w.shape == (49, n, k // 2)
        and w.dtype == x.dtype == torch.int8
        and sx.shape == (m, q)
        and sw.shape == (49, n, q)
        and sx.dtype == sw.dtype == torch.int32
        and sx.stride() == (1, m)
        and sw.stride() == (n * q, 1, n)
        and groups.dtype == torch.int32
        and groups.shape == (m,)
        and out.dtype == torch.bfloat16
        and all(t.is_contiguous() for t in (x, w, out, groups))
        and not use_psum_layout
        and recipe_a == recipe_b == (1, 32)
        and eligible(x, *operands)
    ):
        return m_grouped_fp8_fp4_gemm_nt_contiguous(
            a,
            b,
            out,
            groups,
            use_psum_layout=use_psum_layout,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )
    launch(entry("experts", "mx4", 7, 5), operands, m, n, m, 49, int(m <= 12416))


def post(kernel, comb, residual, weight, hidden, output, hc, width):
    n = len(residual)
    tensors = comb, residual, weight, hidden, output
    if not (
        ENABLED
        and 256 <= n <= 4096
        and hc == 4
        and width == 5120
        and comb.shape == (n, 4, 4)
        and weight.shape == (n, 4)
        and residual.shape == output.shape == (n, 4, 5120)
        and hidden.shape == (n, 5120)
        and residual.dtype == hidden.dtype == output.dtype == torch.bfloat16
        and comb.dtype == weight.dtype == torch.float32
        and all(t.is_contiguous() for t in tensors)
        and eligible(residual, *tensors)
        and all(output.data_ptr() != t.data_ptr() for t in tensors[:-1])
    ):
        return kernel(*tensors, hc, width)
    launch(entry("post", "post", 6, 1), tensors, n)


# cuBLASLt selection uses the complete descriptor, not its order in a
# device-specific list. Missing plans fall back to the equivalent BF16 bmm.
_WOA_PLAN = {
    256: (8, 21, 15, 1, 0, 0, 0, 12, 0, 0),
    1023: (8, 21, 19, 1, 0, 0, 0, 10, 0, 0),
    2046: (4, 21, 19, 1, 0, 0, 0, 10, 0, 0),
    3069: (8, 21, 19, 1, 0, 0, 0, 10, 0, 0),
    4092: (8, 21, 19, 1, 0, 0, 0, 10, 0, 0),
    4096: (8, 21, 19, 1, 0, 0, 0, 10, 0, 0),
}


@lru_cache
def _woa(device, n):
    import weakref

    key = _WOA_PLAN.get(n)
    if key is None:
        return None
    p, i = ctypes.c_void_p, ctypes.c_int
    lib = ctypes.CDLL(os.path.join(LIB_DIR, "woa_lt.so"))
    lib.create_woa.argtypes = [i, i, ctypes.POINTER(i)]
    lib.create_woa.restype = p
    lib.config_woa.argtypes = [p, i, ctypes.POINTER(i)]
    lib.free_woa.argtypes = [p]
    lib.free_woa.restype = None
    lib.run_woa.argtypes = [p, i, p, p, p, p]
    count = i()
    handle = lib.create_woa(n, key[0], ctypes.byref(count))
    if not handle:
        return None
    for j in range(count.value):
        values = (i * 9)()
        if lib.config_woa(handle, j, values) == 0 and tuple(values) == key[1:]:

            def execute(*args, index=j):
                return lib.run_woa(handle, index, *args)

            weakref.finalize(execute, lib.free_woa, handle)
            return execute
    lib.free_woa(handle)
    return None


def project(layer, o, positions, table, wo_b):
    n = len(o)
    w = layer.wo_a.weight
    if not (
        256 <= n <= 4096
        and o.shape == (n, 64, 512)
        and o.is_contiguous()
        and layer.n_local_groups == 8
        and layer.nope_head_dim == 448
        and layer.rope_head_dim == 64
        and layer.o_lora_rank == 1024
        and getattr(layer.wo_a, "_humming_bmm_kernel", None) is None
        and w.dtype == o.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.numel() == 8192 * 4096
        and positions.numel() == n
        and positions.is_contiguous()
        and positions.dtype in (torch.int64, torch.int32)
        and table.ndim == 2
        and table.size(1) == 64
        and table.stride(1) == 1
        and table.dtype == torch.float32
        and eligible(o, positions, table, w)
        and (w.data_ptr() | o.data_ptr()) % 256 == 0
    ):
        return None
    plan = _woa(o.device.index, n)
    out = torch.empty((n, 8, 1024), dtype=o.dtype, device=o.device)
    # Only the 64-element RoPE suffix of the private attention output changes.
    launch(
        entry("rotate", "rotate_out", 4, 3),
        (o, positions, table),
        table.stride(0),
        n,
        positions.element_size(),
    )
    if plan is None or plan(
        torch.cuda.current_stream().cuda_stream,
        o.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
    ):
        torch.bmm(
            o.view(n, 8, 4096).transpose(0, 1),
            w.view(8, 1024, 4096).transpose(1, 2),
            out=out.transpose(0, 1),
        )
    return wo_b(out.flatten(1))


def can_rotate(q, kv, positions, table, slots, cache, block):
    n = q.shape[0]
    return (
        256 <= n <= 4096
        and q.shape == (n, 64, 512)
        and kv.shape == (n, 512)
        and q.dtype == kv.dtype == torch.bfloat16
        and q.data_ptr() != kv.data_ptr()
        and positions.dtype == torch.int64
        and positions.shape == (n,)
        and table.dtype == torch.float32
        and table.ndim == 2
        and table.shape[1] == 64
        and 0 < table.shape[0] < 2**31
        and slots.dtype == torch.int64
        and slots.ndim == 1
        and len(slots) <= n
        and block > 0
        and cache.stride(0) >= block * 584
        and cache.stride(-1) == 1
        and cache.device == q.device
        and all(
            t.is_contiguous() and t.device == q.device
            for t in (q, kv, positions, table, slots)
        )
        and eligible(q, q, positions, table)
    )


def rotate(q, positions, table):
    launch(entry("qtail", "qtail", 4, 2), (q, positions, table), len(q), len(table))


def project_experts(x, sx, w, sw, groups, workspace, other):
    m = len(x)
    if not (
        m in (55424, 67712, 92288)
        and x.shape == (m, 2560)
        and w.shape == (49, 4608, 2560)
        and x.dtype == w.dtype == torch.int8
        and sx.dtype == sw.dtype == torch.int32
        and sx.shape == (m, 40)
        and sw.shape == (49, 4608, 40)
        and sx.stride() == (1, m)
        and sw.stride() == (184320, 1, 4608)
        and groups.shape == (m,)
        and groups.dtype == torch.int32
        and other.dtype == torch.bfloat16
        and x.data_ptr() == workspace.data_ptr()
        and workspace.numel() * workspace.element_size() >= m * 3712
        and all(t.is_contiguous() for t in (x, w, groups, workspace, other))
        and (
            other.data_ptr() + other.numel() * 2 <= x.data_ptr()
            or x.data_ptr() + m * 3712 <= other.data_ptr()
        )
        and eligible(x, x, sx, w, sw, groups, workspace, other)
    ):
        return None
    # The FC1 input must remain readable until the last tile completes.
    # Store the packed result beyond it in the same workspace.
    packed = workspace.view(torch.int8).view(-1)[m * 2560 : m * 3712].view(m, 1152)
    scales = torch.empty((18, m), device=x.device, dtype=torch.int32).T
    launch(entry("experts", "gated", 8, 1), (x, sx, w, sw, packed, scales, groups), m)
    return packed, scales


def index_logits(stock, q, kv, weights, start, end, width):
    if not ENABLED:
        return stock(q, kv, weights, start, end, width)
    x, sq = q
    k, sk = kv
    m, n = len(x), len(k)
    tag = "s" if m < 192 else "m" if m < 512 else "l"
    plans = {"s": (0, 32), "m": (1, 16), "l": (0, 6)}
    if (
        tag not in plans
        or sq is None
        or not isinstance(width, int)
        or not (
            64 <= m <= 4096
            and m % 4 == 0
            and 8192 <= width <= n <= 262144
            and x.shape == (m, 32, 64)
            and sq.shape == (m, 32)
            and k.shape == (n, 64)
            and sk.shape == (n,)
            and weights.shape == (m, 32)
            and start.shape == end.shape == (m,)
            and x.dtype == k.dtype == torch.int8
            and sq.dtype == sk.dtype == start.dtype == end.dtype == torch.int32
            and weights.dtype == torch.float32
            and all(t.is_contiguous() for t in (x, sq, k, sk, weights, start, end))
            and eligible(x, x, sq, k, sk, weights, start, end)
        )
    ):
        return stock(q, kv, weights, start, end, width)
    code, parts = plans[tag]
    align = 256
    ld = (width + align - 1) // align * align
    y = torch.empty((m, ld), device=x.device, dtype=torch.float32)
    launch(
        entry("index", "scores", 9, 6),
        (x, sq, k, sk, weights, start, end, y),
        m,
        n,
        width,
        ld,
        parts,
        code,
    )
    return y[:, :width]
