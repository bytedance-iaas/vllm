# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Specialize FlashInfer's SM120 V4.1 mixed Cake decode in its own JIT module."""

import hashlib
import os
from functools import cache
from pathlib import Path

import torch
from filelock import FileLock

from vllm.logger import init_logger

logger = init_logger(__name__)

# Only these generated bodies and this host binding have the fragment layout
# below. Keep the installed FlashInfer sources and all other plans untouched.
_DECODE = 74
_MERGE = 7
_DECODE_SRC = "dual_tl_ip_e2f_heads_h32_64_96_128_fold.cu"
_MERGE_SRC = "merge_default_heads_h8_16_32_48_64_80_96_112_128_fold.cu"
_SOURCES = {
    _DECODE_SRC: "a21b0e197682c6c0404f39231c243e1b98eec0eaa6663d122322b8bed9c849c7",
    _MERGE_SRC: "512663daada3dfdf3df089b077fafac6a5101cf8abdf9f71ba9bd7b333ece37e",
    "kernels.h": "9853b456ccbcb11fbd8690eca6a92a667c2bbfb64caa7620c88deb2cc9af16bb",
    "binding.cu": "6a6e922b4ba34ee95fce182fbf3310727ef341ba4787a3d0b109dbd687b1c26c",
}
# FlashInfer 0.7.6 moved the unchanged argument checks into a shared
# header. Pin both files and include the header in the JIT cache key.
_SPLIT_BINDING_SHA256 = (
    "5047e951ecffc3ee959739bffc6a9fb79dad9e80f7ef547de75c8fd99828c047"
)
_HOST_CHECKS = "cake_sparse_mla_sm120_host_checks.h"
_HOST_CHECKS_SHA256 = "9eaf43c4ed169f9d6b6d750eec70b1deba921c1f4f5ee7df724e670d92cba311"

# Match the compiler guard on FlashInfer's cvt_bf16x2_e4m3x2_p112 exactly.
# With PTX 9.2 neither fragment needs the paired -112/+112 prescale. Check
# the compiler here since a JIT launcher can differ from the CUDA runtime.
_UNPACK = r"""
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || \
    (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
template<bool QK>
__device__ __forceinline__ void unpack_word(uint32_t x, uint32_t &a,
                                            uint32_t &b, uint32_t &c, uint32_t &d) {
    uint32_t p0, p1, p2, p3;
    asm("{.reg .b8 f0,f1,f2,f3;\n\t"
        "mov.b32 {f0,f1,f2,f3},%4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0,f0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1,f1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2,f2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3,f3;}"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3):"r"(x));
    if constexpr (QK) {
        a = p0; b = p1; c = p2; d = p3;
    } else {
        a = __byte_perm(p0, p1, 0x5410);
        b = __byte_perm(p0, p1, 0x7632);
        c = __byte_perm(p2, p3, 0x5410);
        d = __byte_perm(p2, p3, 0x7632);
    }
}
#else
// Byte tables produce the prescaled BF16, including signed zero.
template<bool QK>
__device__ __forceinline__ void unpack_word(uint32_t x, uint32_t &a,
                                            uint32_t &b, uint32_t &c, uint32_t &d) {
    unsigned mag = x & 0x77777777u;
    unsigned se = ((x >> 1) & 0x77777777u) | (x & 0x11111111u);
    #pragma unroll
    for (int h = 0; h != 2; ++h) {
        unsigned lo, hi, v0, v1;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo)
            : "r"(0xc0800000u), "r"(0xc0804000u), "r"(mag >> (16*h)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi)
            : "r"(0x08080700u), "r"(0x88888780u), "r"(se >> (16*h)));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v0)
            : "r"(lo), "r"(hi), "n"(QK ? 0x5140 : 0x6240));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v1)
            : "r"(lo), "r"(hi), "n"(QK ? 0x7362 : 0x7351));
        if (h == 0) { a = v0; b = v1; } else { c = v0; d = v1; }
    }
}
#endif
"""

# Each set of four lanes converts a distinct pair of footer bytes.
_FOOTER = (
    r"""
{
    int k = lane_0 >> 2;
    int w = (int)m_stage * 4352 + psx_w + OFFSET + 16 * (k & 1);
    uint32_t pair;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pair)
        : "r"(kv_u32[w]), "r"(kv_u32[w + 8]), "r"(0x40 + 0x11 * (k >> 1)));
    uint32_t owned = cvt_bf16x2_e4m3x2_p112((uint16_t)pair);
"""
    + "".join(
        f'asm("shfl.sync.idx.b32 %0, %1, {4 * i}, 0x031f, 0xffffffff;" '
        f': "=r"(scp[{i}]) : "r"(owned));\n'
        for i in range(8)
    )
    + "}\n"
)


def _pv_fragment() -> str:
    # The transposed V fragment needs even/odd dimensions and low/high row pairs.
    code = []
    for i in range(4):
        code.append(f"uint32_t v{i}[4];")
        code.append(
            f"unpack_word<false>(vraw[{i}], v{i}[0], v{i}[2], v{i}[1], v{i}[3]);"
        )
        for j in range(4):
            code.append(
                'asm volatile("mul.rn.bf16x2 %0, %1, %2;" '
                f': "=r"(vb[{4 * i + j}]) : "r"(v{i}[{j}]), "r"(scp[{2 * i + j % 2}]));'
            )
    return "{\n" + "\n".join(code) + "\n}\n"


_BINDING = """constexpr auto kDecodeBodies = [] {
  std::array<DecodeBody, kNumDecodeBodies> bodies{};
  bodies[74] = {64, 1, 2, &h64::decode_dual_tl_ip_e2f::launch};
  return bodies;
}();
constexpr auto kMergeBodies = [] {
  std::array<MergeBody, kNumMergeBodies> bodies{};
  bodies[7] = {64, &h64::merge_default::launch};
  return bodies;
}();"""


def _qk_fragment(i: int) -> str:
    # A lane selects the same byte position from two successive footer
    # words. The two groups still use independent E4M3 scales.
    pair = i // 2
    prefix = ""
    if i % 2 == 0:
        prefix = f"""
    uint32_t pair_{pair};
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pair_{pair})
        : "r"(_kv_u32_reg_17[{i}]), "r"(_kv_u32_reg_17[{i + 1}]),
          "r"(0x40 + 0x11 * tid_1));
    uint32_t scale_{pair} = cvt_bf16x2_e4m3x2_p112((uint16_t)pair_{pair});
"""
    selector = "0x3232" if i % 2 else "0x1010"
    return (
        prefix
        + f"""
{{
    uint32_t scale, k[8];
    asm("prmt.b32 %0, %1, %1, {selector};" : "=r"(scale) : "r"(scale_{pair}));
    unpack_word<true>(_kv_u32_reg_{18 + i}[0], k[0], k[1], k[2], k[3]);
    unpack_word<true>(_kv_u32_reg_{18 + i}[1], k[4], k[5], k[6], k[7]);
"""
        + "".join(
            'asm("mul.rn.bf16x2 %0, %1, %2;" '
            f': "=r"(kb[{j}]) : "r"(k[{j}]), "r"(scale));\n'
            for j in range(8)
        )
        + "}\n"
    )


def _specialize_decode(src: str) -> str:
    # Replace just the compressed-cache fragments. Keep the ring, barriers,
    # softmax, MMA ordering and epilogue from the pinned translation unit.
    marker = "__device__ __forceinline__ int make_warp_uniform"
    src = src.replace(marker, _UNPACK + marker)
    pos = src.index("{", src.index("\ndecode_body(")) + 1
    src = (
        src[:pos]
        + """
    page_size = extra_page_size = 1;
    page_stride_bytes = 528;
    extra_page_stride_bytes = 288;
"""
        + src[pos:]
    )
    for i in range(8):
        start = src.index(f"uint32_t _bfe_u32_{8 + i};")
        end = src.index("unsigned int _q_u32_reg_", start)
        src = src[:start] + _qk_fragment(i) + src[end:]
    for i, offset in enumerate((0, 1, 128, 129)):
        start = src.index(f"unsigned int _kv_u32_reg_{26 + 4 * i}[1];")
        ld = src.index('asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans', start)
        unpack = src.index("uint32_t _bf16x2_from_e2m1x2_", ld)
        end = src.index('asm volatile("mma.sync.', unpack)
        footer = _FOOTER.replace("OFFSET", str(offset))
        src = src[:start] + footer + src[ld:unpack] + _pv_fragment() + src[end:]
    return src


def _specialize_binding(src: str) -> str:
    # Only link the selected decode and merge translation units.
    src = src.replace("#include <cstdint>", "#include <cstdint>\n#include <array>")
    start = src.index("#define CAKE_SM120_DSV41_MIXED_DECODE_BODY")
    end = src.index("\n", src.index("#undef CAKE_SM120_DSV41_MIXED_MERGE_BODY"))
    return src[:start] + _BINDING + src[end:]


def _read_sources(source: Path) -> dict[str, str] | None:
    files = {}
    for suffix, expected in _SOURCES.items():
        name = "cake_sparse_mla_dsv41_mixed_" + suffix
        path = source / name
        data = path.read_bytes() if path.is_file() else b""
        digest = hashlib.sha256(data).hexdigest()
        if suffix == "binding.cu" and digest == _SPLIT_BINDING_SHA256:
            header = source / _HOST_CHECKS
            checks = header.read_bytes() if header.is_file() else b""
            if hashlib.sha256(checks).hexdigest() != _HOST_CHECKS_SHA256:
                logger.warning_once(
                    "Unsupported Cake source %s, using FlashInfer.", _HOST_CHECKS
                )
                return None
            files[_HOST_CHECKS] = checks.decode()
        elif digest != expected:
            logger.warning_once("Unsupported Cake source %s, using FlashInfer.", name)
            return None
        files[name] = data.decode()
        if suffix == _DECODE_SRC:
            files[name] = _specialize_decode(files[name])
        elif suffix == "binding.cu":
            files[name] = _specialize_binding(files[name])
    return files


@cache
def _load_kernel():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.cake_sparse_mla_sm120_dsv41_mixed import _source_dir
    from flashinfer.jit.core import gen_jit_spec, refresh_current_compilation_context
    from flashinfer.jit.cpp_ext import get_cuda_version

    version = get_cuda_version()
    source = _source_dir()
    if (version.major, version.minor) not in ((13, 0), (13, 2)) or source is None:
        logger.warning_once(
            "SM120 Cake tuning requires CUDA 13.0 or 13.2 and Cake sources."
        )
        return None
    files = _read_sources(source)
    if files is None:
        return None
    # Keep compiled variants separate across toolchains sharing a JIT cache.
    toolchain = (
        str(version),
        os.environ.get("FLASHINFER_NVCC", ""),
        os.environ.get("FLASHINFER_NVCC_LAUNCHER", ""),
    )
    key = repr(toolchain) + "".join(files.values())
    identity = hashlib.sha256(key.encode()).hexdigest()[:20]
    name = f"vllm_cake_dsv41_sm120_{identity}"
    root = jit_env.FLASHINFER_GEN_SRC_DIR / name
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "sources.lock")):
        for filename, text in files.items():
            target = root / filename
            if not target.exists() or target.read_text() != text:
                target.write_text(text)
    flags = refresh_current_compilation_context().get_nvcc_flags_list(
        supported_major_versions=[12]
    )
    module = gen_jit_spec(
        name,
        [root / f for f in files if f.endswith(".cu")],
        extra_cuda_cflags=flags,
        extra_include_paths=[root],
    ).build_and_load()
    logger.info_once("Loaded tuned SM120 V4.1 sparse MLA decode: %s", name)
    return module.cake_sparse_mla_sm120_dsv41_mixed_decode


def try_tuned_cake_decode(
    query: torch.Tensor,
    swa: torch.Tensor,
    extra: torch.Tensor,
    swa_indices: torch.Tensor,
    extra_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    prefill: bool = False,
) -> bool:
    """Run the opt-in H64 body on remapped, single-row cache views.

    FlashInfer also selects this decode body for the explicit Cake prefill
    backend. Retain its native split count and the caller's workspace bound.
    """
    tokens = query.shape[0]
    if prefill:
        if not 128 <= tokens <= 2048:
            return False
    elif tokens not in (32, 40):
        return False
    if (
        query.shape[1:] != (64, 512)
        or query.dtype != torch.bfloat16
        or not query.is_contiguous()
        or not output.is_contiguous()
        or swa_indices.shape != (tokens, 128)
        or extra_indices.shape != (tokens, 512)
        or swa.shape[1:] != (1, 528)
        or extra.shape[1:] != (1, 288)
        or swa.stride(0) != 528
        or extra.stride(0) != 288
        or torch.cuda.get_device_capability(query.device) != (12, 0)
    ):
        return False

    from flashinfer.mla._sparse_mla_sm120 import cake_dsv41_mixed as cake
    from flashinfer.mla._sparse_mla_sm120._prepared import _workspace_tensor_view

    adjacent_heads = False
    if prefill:
        properties = torch.cuda.get_device_properties(query.device)
        if properties.multi_processor_count != 110:
            return False
        # Both H32 blocks fetch the same SWA and selected KV rows. Once
        # the query alone exceeds L2, a full token sweep between the two
        # blocks displaces those rows. Launch the two blocks together.
        adjacent_heads = 0 < properties.L2_cache_size < query.nbytes
    call = cake._prepare_decode(
        query,
        swa,
        swa_indices,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=extra,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        num_splits=None,
        max_splits=16,
        variant=None,
        compute_precision=cake.DEFAULT_COMPUTE_PRECISION,
    )
    plan = call.plan
    if (plan.decode_body, plan.merge_body) != (_DECODE, _MERGE):
        return False
    layout = plan.chunks_per_block, plan.num_splits
    if prefill:
        if layout not in ((10, 1), (5, 2)):
            return False
    elif (tokens, *layout) not in ((40, 10, 1), (32, 3, 4)):
        return False
    kernel = _load_kernel()
    if kernel is None:
        return False

    # Match Cake functional_run's 16-byte aligned, caller-owned split scratch.
    offset = 0

    def view(shape, dtype):
        nonlocal offset
        value, offset = _workspace_tensor_view(
            workspace, byte_offset=offset, shape=shape, dtype=dtype, alignment=16
        )
        if value is None:
            raise ValueError("Insufficient workspace for SM120 Cake decode")
        return value

    mid = mid_lse = None
    if plan.num_splits > 1:
        shape = (tokens, 64, plan.num_splits)
        mid = view((*shape, 512), torch.bfloat16)
        mid_lse = view(shape, torch.float32)
    lse = view((tokens, 64), torch.float32)
    kernel(
        query,
        call.kv_flat,
        call.indices,
        call.extra_flat,
        call.extra_indices,
        call.topk_length,
        call.extra_topk_length,
        call.attn_sink,
        output,
        lse,
        mid,
        mid_lse,
        call.page_size,
        call.page_stride,
        call.extra_page_size,
        call.extra_page_stride,
        plan.chunks_per_block,
        plan.decode_body,
        plan.merge_body,
        plan.hb_major or (adjacent_heads and plan.num_splits == 1),
        float(scale),
        1.0,
        cake._resolve_enable_pdl(None, query.device),
    )
    return True
