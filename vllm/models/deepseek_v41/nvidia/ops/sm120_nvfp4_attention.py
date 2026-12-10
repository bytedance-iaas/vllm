# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 sparse attention over DeepSeek-V4.1's inline NVFP4 records."""

import math

import torch

from vllm.models.deepseek_v41.common.ops import _fp32x2_to_fp4x2
from vllm.triton_utils import tl, triton


@triton.jit
def _quantize_nvfp4(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    groups = x.reshape((ROWS, COLS // 16, 16))
    scale = tl.max(tl.abs(groups), 2) / 6.0
    scale = tl.clamp(scale, 0.001953125, 448.0).to(tl.float8e4nv)
    scaled = tl.math.div_rn(groups, scale.to(tl.float32)[:, :, None])
    even, odd = tl.split(scaled.reshape((ROWS, COLS // 2, 2)))
    return _fp32x2_to_fp4x2(even, odd), scale


@triton.jit
def _compressed_attention(
    Q,
    KV,
    Indices,
    Lengths,
    Partial,
    LSE,
    indices_stride: tl.constexpr,
    kv_page_stride: tl.constexpr,
    kv_page_size: tl.constexpr,
    num_heads: tl.constexpr,
    topk: tl.constexpr,
    num_splits: tl.constexpr,
    sm_scale_log2: tl.constexpr,
    HEADS: tl.constexpr,
    CANDIDATES: tl.constexpr,
    DIM: tl.constexpr = 512,
):
    token = tl.program_id(0)
    head_tile = tl.program_id(1)
    split = tl.program_id(2)
    heads = head_tile * HEADS + tl.arange(0, HEADS)
    candidates = split * CANDIDATES + tl.arange(0, CANDIDATES)
    length = tl.load(Lengths + token)
    slots = tl.load(
        Indices + token * indices_stride + candidates,
        (candidates < topk) & (candidates < length),
        other=-1,
    )
    valid = slots >= 0
    slots = tl.maximum(slots, 0)
    rows = slots.to(tl.int64) // kv_page_size * kv_page_stride
    rows += (slots % kv_page_size) * (DIM // 2 + DIM // 16)
    partial_row = (token.to(tl.int64) * num_splits + split) * num_heads + heads

    if tl.sum(valid.to(tl.int32), 0) == 0:
        tl.store(LSE + partial_row, -float("inf"), heads < num_heads)
        return

    TILE_DIM: tl.constexpr = 128
    qk = tl.full((HEADS, CANDIDATES), 0, tl.float32)
    for tile in range(DIM // TILE_DIM):
        q_cols = tile * TILE_DIM + tl.arange(0, TILE_DIM)
        q = tl.load(
            Q + (token * num_heads + heads[:, None]) * DIM + q_cols[None, :],
            heads[:, None] < num_heads,
            other=0,
        ).to(tl.float32)
        q_bits, q_scale = _quantize_nvfp4(q, HEADS, TILE_DIM)
        k_cols = tile * (TILE_DIM // 2) + tl.arange(0, TILE_DIM // 2)
        k_bits = tl.load(KV + rows[:, None] + k_cols[None, :], valid[:, None], 0)
        scale_cols = tile * (TILE_DIM // 16) + tl.arange(0, TILE_DIM // 16)
        k_scale = tl.load(
            KV + rows[:, None] + DIM // 2 + scale_cols[None, :], valid[:, None], 0
        ).to(tl.float8e4nv, bitcast=True)
        qk = tl.dot_scaled(q_bits, q_scale, "e2m1", k_bits.T, k_scale, "e2m1", qk)

    logits = tl.where(valid[None, :], qk * sm_scale_log2, -float("inf"))
    max_logit = tl.max(logits, 1)
    probs = tl.exp2(logits - max_logit[:, None])
    denom = tl.sum(probs, 1)
    tl.store(LSE + partial_row, max_logit + tl.log2(denom), heads < num_heads)

    # The KV scale varies along the PV reduction axis. Fold it into P for
    # each output group of 16, so V only needs a nibble transpose and unit
    # scales. This uses the original E2M1 values for both tensor-core products.
    GROUP: tl.constexpr = 16
    cols = tl.arange(0, GROUP)
    unit_scale = tl.full((GROUP, CANDIDATES // GROUP), 1.0, tl.float8e4nv)
    all_rows = rows.reshape((CANDIDATES // 2, 2))
    even_rows, odd_rows = tl.split(all_rows)
    for group in range(DIM // GROUP):
        weight = tl.load(KV + rows + DIM // 2 + group, valid, 0)
        weight = weight.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        weighted_probs = probs * weight[None, :]
        max_prob = tl.maximum(tl.max(weighted_probs, 1), 1.0e-20)
        # 0.75 / 6 is exact in E4M3, so the largest probability avoids
        # an extra scale-rounding error before its E2M1 conversion.
        p_bits, p_scale = _quantize_nvfp4(
            tl.math.div_rn(weighted_probs * 0.75, max_prob[:, None]), HEADS, CANDIDATES
        )
        v_cols = group * (GROUP // 2) + cols // 2
        even_bits = tl.load(KV + even_rows[:, None] + v_cols[None, :])
        odd_bits = tl.load(KV + odd_rows[:, None] + v_cols[None, :])
        shift = (cols % 2) * 4
        lo = (even_bits >> shift[None, :]) & 15
        hi = (odd_bits >> shift[None, :]) & 15
        v_bits = (lo | (hi << 4)).to(tl.uint8)
        pv = tl.dot_scaled(p_bits, p_scale, "e2m1", v_bits, unit_scale, "e2m1")
        result = pv * (max_prob / (denom * 0.75))[:, None]
        tl.store(
            Partial + partial_row[:, None] * DIM + group * GROUP + cols[None, :],
            result,
            heads[:, None] < num_heads,
        )


@triton.jit
def _merge_attention(
    Out,
    SwaLSE,
    Partial,
    LSE,
    swa_lse_stride: tl.constexpr,
    num_heads: tl.constexpr,
    num_splits: tl.constexpr,
    SPLITS: tl.constexpr,
    DIM: tl.constexpr = 512,
):
    token, head = tl.program_id(0), tl.program_id(1)
    out_row = token.to(tl.int64) * num_heads + head
    swa_lse = tl.load(SwaLSE + token.to(tl.int64) * swa_lse_stride + head)
    splits = tl.arange(0, SPLITS)
    partial_rows = (token.to(tl.int64) * num_splits + splits) * num_heads + head
    lse = tl.load(LSE + partial_rows, splits < num_splits, other=-float("inf"))
    max_lse = tl.maximum(swa_lse, tl.max(lse, 0))
    max_lse = tl.where(max_lse == -float("inf"), 0.0, max_lse)
    swa_mass = tl.exp2(swa_lse - max_lse)
    mass = tl.exp2(lse - max_lse)
    cols = tl.arange(0, DIM)
    swa = tl.load(Out + out_row * DIM + cols).to(tl.float32)
    partial = tl.load(
        Partial + partial_rows[:, None] * DIM + cols[None, :],
        lse[:, None] != -float("inf"),
        other=0,
    ).to(tl.float32)
    total_mass = swa_mass + tl.sum(mass, 0)
    out = (swa * swa_mass + tl.sum(partial * mass[:, None], 0)) / tl.where(
        total_mass > 0, total_mass, 1.0
    )
    tl.store(Out + out_row * DIM + cols, out)


def merge_sm120_nvfp4_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    swa_lse: torch.Tensor,
    scale: float,
) -> None:
    """Accumulate compressed attention into the SWA output and base-2 LSE."""
    tokens, heads, dim = query.shape
    topk = indices.shape[-1]
    tile_heads, tile_candidates = 16, 64
    splits = triton.cdiv(topk, tile_candidates)
    partial = torch.empty(
        (tokens, splits, heads, dim), dtype=output.dtype, device=query.device
    )
    lse = torch.empty((tokens, splits, heads), dtype=torch.float32, device=query.device)
    _compressed_attention[(tokens, triton.cdiv(heads, tile_heads), splits)](
        query,
        cache,
        indices,
        lengths,
        partial,
        lse,
        indices.stride(0),
        cache.stride(0),
        cache.shape[1],
        heads,
        topk,
        splits,
        scale * math.log2(math.e),
        tile_heads,
        tile_candidates,
        num_warps=4,
    )
    _merge_attention[(tokens, heads)](
        output,
        swa_lse,
        partial,
        lse,
        swa_lse.stride(0),
        heads,
        splits,
        triton.next_power_of_2(splits),
    )
