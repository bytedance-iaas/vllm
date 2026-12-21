# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.worker.gpu.buffer_utils import _load_ptr


@triton.jit(do_not_specialize=["num_tokens"])
def _fill_swa_siblings_kernel(
    sibling_ptrs_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    replay_start_ptr,
    num_tokens,
    WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    tok = tl.program_id(0)
    ptrs = sibling_ptrs_ptr + tl.program_id(1) * 6
    lens_ptr = _load_ptr(ptrs + 1, tl.int32)
    if tok == num_tokens:
        # build() clears the entire unused lens tail for later metadata reuse.
        for start in range(num_tokens, CAPACITY, 256):
            rows = start + tl.arange(0, 256)
            tl.store(lens_ptr + rows, 0, mask=rows < CAPACITY)
        return
    valid = tl.load(_load_ptr(ptrs + 5, tl.int64) + tok) >= 0
    tl.store(_load_ptr(ptrs + 2, tl.int8) + tok, valid.to(tl.int8))
    cols = tl.arange(0, WINDOW_BLOCK)
    indices_ptr = _load_ptr(ptrs, tl.int32) + tok * WINDOW
    if not valid:
        tl.store(lens_ptr + tok, 0)
        tl.store(indices_ptr + cols, -1, mask=cols < WINDOW)
        return
    req = tl.load(token_to_req_indices_ptr + tok)
    query_start = tl.load(query_start_loc_ptr + req)
    query_len = tl.load(query_start_loc_ptr + req + 1) - query_start
    pos = tl.load(seq_lens_ptr + req) - query_len + tok - query_start
    start = tl.maximum(pos - (WINDOW - 1), 0)
    start = tl.maximum(start, tl.load(replay_start_ptr + req))
    swa_len = pos + 1 - start
    tl.store(lens_ptr + tok, swa_len)
    block_table_ptr = _load_ptr(ptrs + 3, tl.int32) + req * tl.load(ptrs + 4)
    window_pos = start + cols
    blocks = tl.load(
        block_table_ptr + window_pos // BLOCK_SIZE,
        mask=cols < swa_len,
        other=0,
    )
    slots = tl.where(cols < swa_len, blocks * BLOCK_SIZE + window_pos % BLOCK_SIZE, -1)
    tl.store(indices_ptr + cols, slots, mask=cols < WINDOW)


def fill_decode_swa_siblings(
    metadata: DeepseekSparseSWAMetadata,
    siblings: list[tuple[DeepseekSparseSWAMetadataBuilder, torch.Tensor, torch.Tensor]],
    ptr_tables: dict[tuple[int, ...], torch.Tensor],
) -> list[DeepseekSparseSWAMetadata]:
    """Fill same-spec causal target groups, preserving their physical pages."""
    assert siblings and metadata.num_prefill_tokens == metadata.num_prefills == 0
    builder = siblings[0][0]
    num_tokens = metadata.num_decode_tokens
    assert metadata.decode_swa_width == builder.window_size
    assert metadata.token_to_req_indices is not None
    assert metadata.replay_start is not None
    assert metadata.decode_swa_indices is not None
    assert metadata.decode_swa_indices.shape[-1] == builder.window_size
    key = tuple(
        value
        for b, block_table, slot_mapping in siblings
        for value in (
            b.decode_swa_indices.data_ptr(),
            b.decode_swa_lens.data_ptr(),
            b.is_valid_token.data_ptr(),
            block_table.data_ptr(),
            block_table.stride(0),
            slot_mapping.data_ptr(),
        )
    )
    if (ptrs := ptr_tables.get(key)) is None:
        if len(ptr_tables) >= 16:
            ptr_tables.clear()
        ptrs = async_tensor_h2d(list(key), builder.device, torch.int64).view(-1, 6)
        ptr_tables[key] = ptrs
    _fill_swa_siblings_kernel[(num_tokens + 1, len(siblings))](
        ptrs,
        metadata.query_start_loc,
        metadata.seq_lens,
        metadata.token_to_req_indices,
        metadata.replay_start,
        num_tokens,
        WINDOW=builder.window_size,
        BLOCK_SIZE=builder.block_size,
        WINDOW_BLOCK=triton.next_power_of_2(builder.window_size),
        CAPACITY=builder.decode_swa_lens.numel(),
    )
    filled = []
    for b, block_table, slot_mapping in siblings:
        sibling = copy(metadata)
        sibling.block_table = block_table
        sibling.slot_mapping = slot_mapping
        sibling.is_valid_token = b.is_valid_token[:num_tokens]
        sibling.decode_swa_indices = b.decode_swa_indices[:num_tokens]
        sibling.decode_swa_lens = b.decode_swa_lens[:num_tokens]
        sibling.flashinfer_sparse_index_cache = {}
        for layer_type, plan in b.build_tile_scheduler(num_tokens).items():
            setattr(sibling, f"tile_sched_{layer_type}", plan)
        filled.append(sibling)
    return filled
