# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clamped SiLU and MXFP4 quantization for routed DSV4.1 experts on SM120."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

from .fused_indexer_q import _fp32x2_to_fp4x2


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
        row = tile // CHUNKS
        base = (tile % CHUNKS) * WIDTH
        col = base + tl.arange(0, WIDTH)
        gate = tl.load(X + row * (2 * K) + col, col < K, 0.0).to(tl.float32)
        up = tl.load(X + row * (2 * K) + K + col, col < K, 0.0).to(tl.float32)
        gate = tl.minimum(gate, 10.0)
        up = tl.maximum(tl.minimum(up, 10.0), -10.0)
        # Humming multiplies by (up + beta) with beta=+0, including for -0.
        up = tl.where(up.to(tl.uint32, bitcast=True) == 0x80000000, 0.0, up)
        act = gate / (1.0 + tl.exp(-gate))
        val = tl.reshape(up * act, (WIDTH // 32, 32))

        # Round the group maximum divided by six up to a power of two.
        # E8M0 is biased by 127, so the reciprocal's biased exponent is 254-e.
        fp = tl.maximum(tl.max(tl.abs(val), axis=1) * (1.0 / 6.0), 1e-30)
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
