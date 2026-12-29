# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange the exact V4.1 SWA cache records across a PCP group."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


logger = init_logger(__name__)


@cache
def swa_communication_stream(device: torch.device) -> torch.cuda.Stream:
    """Share one priority stream across sequential PCP layers on each GPU."""
    return torch.cuda.Stream(device=device, priority=-1)


@triton.jit
def _scatter_records(
    source,
    slots,
    dest,
    block_stride,
    block_size: tl.constexpr,
    width: tl.constexpr,
    indexed: tl.constexpr = False,
):
    row = tl.program_id(0)
    if indexed:
        src = source + row * (width + 4)
        row = tl.load(src + width)
        if row < 0:
            return
    else:
        src = source + row * width
    slot = tl.load(slots + row)
    if slot < 0:
        return
    start = slot // block_size * block_stride + slot % block_size * width
    # 512 E4M3 values followed immediately by 16 UE8M0 scales. Copy
    # 132 words so the full data region needs only one warp of uint4.
    cols = tl.arange(0, 128)
    dst = dest + start
    tl.store(dst + cols, tl.load(src + cols))
    tail = 128 + tl.arange(0, 4)
    tl.store(dst + tail, tl.load(src + tail))


@triton.jit
def _pack_swa_tails(
    cache,
    slots,
    starts,
    packed,
    first,
    segments,
    keep,
    stride,
    block_size: tl.constexpr,
):
    # Send the rank-major row id alongside each 528-byte record. Peers
    # resolve their own slots. Pad the id to keep records vector aligned.
    i = tl.program_id(0)
    seg = i // keep
    begin = tl.load(starts + seg, seg < segments, 0)
    end = tl.load(starts + seg + 1, seg < segments, 0)
    row = end - 1 - i % keep
    slot = tl.load(slots + first + row, row >= begin, -1)
    valid = slot >= 0
    src = cache + slot // block_size * stride + slot % block_size * 132
    dst = packed + i * 136
    cols = tl.arange(0, 128)
    tail = tl.arange(0, 4)
    tl.store(dst + cols, tl.load(src + cols, valid, 0))
    tl.store(dst + 128 + tail, tl.load(src + 128 + tail, valid, 0))
    tl.store(dst + 132 + tail, tl.where(tail == 0, tl.where(valid, first + row, -1), 0))


def gather_swa_records(
    group: GroupCoordinator,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_sin: torch.Tensor,
    cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor | None = None,
    max_segments_per_rank: int | None = None,
    window: int = 0,
) -> None:
    """Insert producer-local rows and exchange the records needed by peers.

    Positions and slots follow the same rank-major order as the original
    KV all-gather. Negative slots stay invalid through both writes. Use the
    original CUDA op for RoPE and scaling, including its rounding behavior.
    """
    rows = kv.shape[0]
    assert kv.shape == (rows, 512) and kv.dtype == torch.bfloat16
    assert cache.ndim == 3 and cache.shape[-1] == cache.stride(1) == 528
    assert cache.dtype == torch.uint8 and cache.stride(-1) == 1
    assert positions.shape == slots.shape == (rows * group.world_size,)
    assert slots.is_contiguous()
    first = group.rank_in_group * rows
    span = slice(first, first + rows)
    # Every causal query needs only its own segment and at most a window
    # from earlier segments. Keep two windows for replay, and the clipped
    # Mooncake blocks plus a page for an unaligned final token. Bound the
    # collective by the same segment count on every rank, including padding.
    page = cache.shape[1]
    keep = max(2 * window, ((window + page - 1) // page + 2) * page)
    count = keep * (max_segments_per_rank or 0)
    if window > 0 and 0 < count * 136 < rows * 132:
        assert query_start_loc is not None and max_segments_per_rank is not None
        assert query_start_loc.is_contiguous()
        assert query_start_loc.numel() - 1 <= max_segments_per_rank
        logger.info_once("Exchanging bounded V4.1 PCP SWA segment tails.")
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv.contiguous(),
            cache,
            slots[span],
            positions[span],
            cos_sin,
            page,
            None,
            True,
        )
        packed = torch.empty((count, 136), device=kv.device, dtype=torch.int32)
        _pack_swa_tails[(count,)](
            cache.view(torch.int32),
            slots,
            query_start_loc,
            packed,
            first,
            query_start_loc.numel() - 1,
            keep,
            cache.stride(0) // 4,
            page,
            num_warps=1,
        )
        gathered = group.all_gather(packed, dim=0)
        _scatter_records[(gathered.shape[0],)](
            gathered,
            slots,
            cache.view(torch.int32),
            cache.stride(0) // 4,
            page,
            132,
            indexed=True,
            num_warps=1,
        )
        return
    # A single token per temporary page is valid for this inline format.
    records = torch.zeros((rows, 1, 528), device=kv.device, dtype=torch.uint8)
    local = torch.arange(rows, device=kv.device, dtype=torch.long)
    local.masked_fill_(slots[span] < 0, -1)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv.contiguous(), records, local, positions[span], cos_sin, 1, None, True
    )
    packed = group.all_gather(records, dim=0)
    _scatter_records[(slots.numel(),)](
        packed.view(torch.int32),
        slots,
        cache.view(torch.int32),
        cache.stride(0) // 4,
        cache.shape[1],
        132,
        num_warps=1,
    )
