# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange the exact V4.1 SWA cache records across a PCP group."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


@cache
def swa_communication_stream(device: int) -> torch.cuda.Stream:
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
):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot < 0:
        return
    start = slot // block_size * block_stride + slot % block_size * width
    # 512 E4M3 values followed immediately by 16 UE8M0 scales. Copy
    # 132 words so the full data region needs only one warp of uint4.
    cols = tl.arange(0, 128)
    src = source + row * width
    dst = dest + start
    tl.store(dst + cols, tl.load(src + cols))
    tail = 128 + tl.arange(0, 4)
    tl.store(dst + tail, tl.load(src + tail))


def gather_swa_records(
    group: GroupCoordinator,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_sin: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Insert producer-local rows into temporary pages and replicate them.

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
