# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clamped SiLU and MXFP4 quantization for routed DSV4.1 experts on SM120."""

import torch

from vllm.models.deepseek_v4.common.ops.fused_indexer_q import _fp32x2_to_fp4x2
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units


@triton.jit
def _active_silu_mxfp4(
    X,
    Y,
    S,
    Valid,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr,
    Start=None,
):
    # Only the prefix ending at expert_offsets[-1] belongs to this rank.
    # Bound the grid independently of the number of routed copies. No host
    # synchronization, per-expert padding, or clearing unused workspace rows.
    end = tl.load(Valid).to(tl.int32) * CHUNKS
    start = tl.program_id(0)
    if Start is not None:
        start += tl.load(Start).to(tl.int32) * CHUNKS
    for tile in tl.range(start, end, tl.num_programs(0)):
        row = (tile // CHUNKS).to(tl.int64)
        base = (tile % CHUNKS) * WIDTH
        col = base + tl.arange(0, WIDTH)
        gate = tl.load(X + row * (2 * K) + col, col < K, 0.0).to(tl.float32)
        up = tl.load(X + row * (2 * K) + K + col, col < K, 0.0).to(tl.float32)
        gate = tl.minimum(gate, 10.0)
        up = tl.maximum(tl.minimum(up, 10.0), -10.0)
        # Humming multiplies by (up + beta) with beta=+0, including for -0.
        up = tl.where(up.to(tl.uint32, bitcast=True) == 0x80000000, 0.0, up)
        # Match get_humming_activation's ex2.approx.ftz and __fdividef.
        ex = tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [-gate * 1.4426950408889634],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        act = tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0, $1, $2;",
            "=f,f,f",
            [gate, 1.0 + ex],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        val = tl.reshape(up * act, (WIDTH // 32, 32))

        # Round the group maximum divided by six up to a power of two.
        # E8M0 is biased by 127, so the reciprocal's biased exponent is 254-e.
        fp = tl.maximum(tl.div_rn(tl.max(tl.abs(val), axis=1), 6.0), 1e-30)
        power = (fp.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23
        inv = ((254 - power) << 23).to(tl.float32, bitcast=True)
        lo, hi = tl.split(tl.reshape(val * inv[:, None], (WIDTH // 2, 2)))
        q = _fp32x2_to_fp4x2(lo, hi)
        c = base // 2 + tl.arange(0, WIDTH // 2)
        g = base // 32 + tl.arange(0, WIDTH // 32)
        tl.store(Y + row * (K // 2) + c, q, c < K // 2)
        tl.store(S + row * (K // 32) + g, power.to(tl.uint8), g < K // 32)


def active_silu_mxfp4(
    gate_up: torch.Tensor,
    out: torch.Tensor,
    valid: torch.Tensor,
    *,
    start: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    """Write only rows [start, valid) of a grouped payload and its E8M0 scales."""
    rows = gate_up.size(0)
    k = 2304
    assert gate_up.shape == (rows, 2 * k) and gate_up.dtype == torch.bfloat16
    assert out.shape == (rows, k // 2) and out.dtype == torch.uint8
    assert gate_up.is_contiguous() and out.is_contiguous()
    assert valid.numel() == 1 and valid.dtype in (torch.int32, torch.int64)
    assert gate_up.device == out.device == valid.device
    if start is not None:
        assert start.numel() == 1 and start.dtype in (torch.int32, torch.int64)
        assert start.device == valid.device
    if scales is None:
        scales = out.new_empty((rows, k // 128), dtype=torch.int32)
    else:
        assert scales.shape == (rows, k // 128) and scales.dtype == torch.int32
        assert scales.is_contiguous() and scales.device == out.device
    if rows:
        width = 512
        chunks = triton.cdiv(k, width)
        blocks = min(rows * chunks, num_compute_units(gate_up.get_device()) * 24)
        _active_silu_mxfp4[(blocks,)](
            gate_up,
            out,
            scales.view(torch.uint8),
            valid,
            k,
            width,
            chunks,
            start,
            num_warps=2,
        )
    return out, scales, None
