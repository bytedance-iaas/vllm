# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicate the native NVFP4 and MXFP4 records from V4.1 PCP KV sources."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
    rope_quant_insert,
)
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

logger = init_logger(__name__)


@triton.jit
def _boundary_rows(positions, indices, rows, capacity, BLOCK: tl.constexpr):
    rank = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    row = rank * rows + col
    keep = tl.load(positions + row, col < rows, 0) % 2 == 1
    offset = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.device_assert((~keep) | (offset < capacity), "PCP segment bound exceeded")
    tl.store(indices + rank * capacity + offset, row, keep & (offset < capacity))


@triton.jit
def _compact_records(indices, records, packed, start):
    slot = tl.program_id(0)
    row = tl.load(indices + slot)
    d = tl.arange(0, 128)
    # 288 bytes of NVFP4 + 68 bytes of MXFP4, rounded to 384 bytes.
    src = records + (row - start) * 96 + d
    value = tl.load(src, (row >= 0) & (d < 89), 0)
    tl.store(packed + slot * 96 + d, value, d < 96)


@triton.jit
def _publish_records(
    records,
    indices,
    main_slots,
    index_slots,
    swa_slots,
    main,
    index,
    swa,
    MAIN_PAGE: tl.constexpr,
    INDEX_PAGE: tl.constexpr,
    SWA_PAGE: tl.constexpr,
    MAIN_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    SWA_STRIDE: tl.constexpr,
):
    # Addresses and lengths below are in 32-bit words. All three cache
    # groups can have different block sizes, page padding and invalid slots.
    src = tl.program_id(0)
    if SWA_PAGE:
        row = src
        rec = records + src * 224
        slot = tl.load(swa_slots + row)
        if slot >= 0:
            dst = swa + slot // SWA_PAGE * SWA_STRIDE + slot % SWA_PAGE * 132
            cols = tl.arange(0, 128)
            tl.store(dst + cols, tl.load(rec + cols))
            scales = 128 + tl.arange(0, 4)
            tl.store(dst + scales, tl.load(rec + scales))
        rec += 132
    else:
        row = tl.load(indices + src)
        if row < 0:
            return
        rec = records + src * 96
    slot = tl.load(main_slots + row)
    if slot >= 0:
        dst = main + slot // MAIN_PAGE * MAIN_STRIDE + slot % MAIN_PAGE * 72
        cols = tl.arange(0, 64)
        tl.store(dst + cols, tl.load(rec + cols))
        scales = 64 + tl.arange(0, 8)
        tl.store(dst + scales, tl.load(rec + scales))
    slot = tl.load(index_slots + row)
    if slot >= 0:
        # The indexer stores all values first and segregates the scales.
        page = index + slot // INDEX_PAGE * INDEX_STRIDE
        col = slot % INDEX_PAGE
        cols = tl.arange(0, 16)
        tl.store(page + col * 16 + cols, tl.load(rec + 72 + cols))
        tl.store(page + INDEX_PAGE * 16 + col, tl.load(rec + 88))


def gather_kv_records(
    layer: DeepseekV4Attention,
    group: GroupCoordinator,
    metadata: dict[str, Any],
    latent: torch.Tensor,
    kv: torch.Tensor | None = None,
) -> None:
    """Encode each source row once, then publish the same bytes on every rank.

    Ratio 2 has already published SWA in parallel with Q. At the ratio-1
    replay boundary there is no Q, so send SWA in the same collective.
    """
    indexer = layer.indexer
    assert indexer is not None and indexer.owns_k and indexer.use_fp4_kv
    swa_meta = metadata[layer.swa_cache_layer.prefix]
    positions = swa_meta.cache_positions
    main_slots = metadata[layer.prefix].slot_mapping
    index_slots = metadata[indexer.k_cache.prefix].slot_mapping
    main = layer.kv_cache
    index = indexer.k_cache.kv_cache
    rows = latent.shape[0]
    world = group.world_size
    assert positions.shape == main_slots.shape == index_slots.shape == (rows * world,)
    assert positions.is_contiguous() and main_slots.is_contiguous()
    assert index_slots.is_contiguous()
    assert main.dtype == index.dtype == torch.uint8
    assert main.shape[-1] == main.stride(1) == 288
    assert index.shape[-1] == index.stride(1) == 68
    assert layer.compress_ratio == (2 if kv is None else 1)
    start = group.rank_in_group * rows
    local_pos = positions[start : start + rows]
    slots = torch.arange(rows, device=latent.device, dtype=torch.long)
    # A single token per temporary page lets the original writers populate
    # independent fields of the same aligned allocation without re-encoding.
    base = 0 if kv is None else 528
    records = torch.zeros(
        (rows, 1, 384 if kv is None else 896), device=latent.device, dtype=torch.uint8
    )
    swa = swa_slots = indices = None
    if kv is not None:
        swa = layer.swa_cache_layer.kv_cache
        swa_slots = swa_meta.cache_slot_mapping
        assert swa_slots.shape == positions.shape and swa_slots.is_contiguous()
        assert swa.dtype == torch.uint8 and swa.shape[-1] == swa.stride(1) == 528
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv.contiguous(),
            records[:, :, :528],
            slots,
            local_pos,
            layer.rotary_emb.cos_sin_cache,
            1,
            None,
            True,
        )
    rope_quant_insert(
        latent,
        local_pos,
        layer.rotary_emb.cos_sin_cache,
        records[:, :, base : base + 288],
        slots,
        layer.compress_ratio,
    )
    indexer._produce_k_into(
        latent,
        local_pos,
        layer.indexer_rotary_emb,
        records[:, :, base + 288 : base + 356],
        slots,
    )
    if kv is None:
        # Every request contributes at most two contiguous PCP segments per
        # rank. Each has <= ceil(length/2) odd positions, and padding is zero.
        # Derive the *same* upper bound on every rank without reading the GPU.
        requests = indexer.vllm_config.scheduler_config.max_num_seqs
        cap = min(rows, rows // 2 + requests)
        indices = torch.full((world, cap), -1, dtype=torch.int32, device=latent.device)
        _boundary_rows[(world,)](
            positions, indices, rows, cap, triton.next_power_of_2(rows)
        )
        packed = torch.empty((cap, 96), device=latent.device, dtype=torch.int32)
        _compact_records[(cap,)](
            indices[group.rank_in_group],
            records.view(torch.int32),
            packed,
            start,
            num_warps=1,
        )
    else:
        packed = records.view(torch.int32)
    logger.info_once(
        "Gathering V4.1 PCP cache records at ratio %d", layer.compress_ratio
    )
    gathered = group.all_gather(packed, dim=0)
    _publish_records[(gathered.shape[0],)](
        gathered,
        indices,
        main_slots,
        index_slots,
        swa_slots,
        main.view(torch.int32),
        index.view(torch.int32),
        swa.view(torch.int32) if swa is not None else None,
        main.shape[1],
        index.shape[1],
        swa.shape[1] if swa is not None else 0,
        main.stride(0) // 4,
        index.stride(0) // 4,
        swa.stride(0) // 4 if swa is not None else 0,
        num_warps=1,
    )
