# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact candidate scoring with the persistent selector's cutoff semantics."""

import torch

from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.triton_utils import tl, triton


@triton.jit
def _audit_rows(
    logits,
    scores,
    lengths,
    virtual_lens,
    fallback_lens,
    output,
    LOGITS_STRIDE: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    vlen = tl.load(virtual_lens + row)
    ids = tl.arange(0, BLOCK_K)
    if length <= K:
        tl.store(
            output + row * K + ids,
            tl.where(ids < length, ids, -1),
            ids < K,
        )
        tl.store(fallback_lens + row, 0)
    else:
        selected = tl.load(scores + row * K + ids, ids < K, other=float("inf"))
        cutoff = tl.min(selected, 0)
        cols = tl.arange(0, BLOCK_N)
        visible = (cols < N) & (cols < vlen)
        values = tl.load(
            logits + row * LOGITS_STRIDE + cols, visible, other=-float("inf")
        )
        above = tl.sum((visible & (values > cutoff)).to(tl.int32), 0)
        equal = tl.sum((visible & (values == cutoff)).to(tl.int32), 0)
        nonfinite = tl.sum(
            (visible & ((values != values) | (tl.abs(values) == float("inf")))).to(
                tl.int32
            ),
            0,
        )
        flagged = (
            (vlen < K)
            | (nonfinite > 0)
            | (above > K)
            | (above + equal < K)
            | ((above < K) & (above + equal > K))
        )
        tl.store(fallback_lens + row, tl.where(flagged, length, 0))


@triton.jit
def _fill_flagged(logits, lengths, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = tl.minimum(tl.load(lengths + row), WIDTH)
    start = tl.program_id(1) * BLOCK
    for offset in range(start, length, tl.num_programs(1) * BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        tl.store(logits + row * WIDTH + cols, -float("inf"), cols < length)


@triton.jit
def _scatter_flagged(
    compact,
    blocks,
    virtual_lens,
    lengths,
    logits,
    COMPACT_STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    if length > 0:
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        vlen = tl.load(virtual_lens + row)
        valid = (cols < N) & (cols < vlen)
        block = tl.load(blocks + row * NUM_BLOCKS + cols // BLOCK_SIZE, valid, other=-1)
        logical_ids = block * BLOCK_SIZE + cols % BLOCK_SIZE
        valid = valid & (logical_ids >= 0) & (logical_ids < length)
        values = tl.load(compact + row * COMPACT_STRIDE + cols, valid, other=0)
        tl.store(logits + row * WIDTH + logical_ids, values, valid)


@triton.jit
def _merge_flagged(fallback, lengths, output, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(lengths + row) > 0:
        ids = tl.arange(0, BLOCK)
        values = tl.load(fallback + row * K + ids, ids < K, other=-1)
        tl.store(output + row * K + ids, values, ids < K)


def select_candidate_topk(
    compact_logits: torch.Tensor,
    sorted_blocks: torch.Tensor,
    virtual_lens: torch.Tensor,
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    block_size: int,
    stock_width: int,
    max_seq_len: int,
    backend: str,
) -> torch.Tensor:
    """Preserve short prefixes; reuse scores for rows with ambiguous cutoffs."""
    rows, top_k = output.shape
    candidate_keys = sorted_blocks.shape[1] * block_size
    lengths = torch.empty(rows, dtype=torch.int32, device=output.device)
    _audit_rows[(rows,)](
        compact_logits,
        scores,
        seq_lens,
        virtual_lens,
        lengths,
        output,
        compact_logits.stride(0),
        top_k,
        candidate_keys,
        triton.next_power_of_2(top_k),
        triton.next_power_of_2(candidate_keys),
        num_warps=8,
    )
    stock_logits = torch.empty(
        (rows, stock_width), dtype=torch.float32, device=output.device
    )
    fallback = torch.empty_like(output)
    # The selector reads only the flagged prefix. Bound the grid even when
    # the captured logits buffer spans a million tokens per row.
    tiles = triton.cdiv(stock_width, 1024)
    if rows >= 8:
        tiles = min(tiles, 128)
    _fill_flagged[(rows, tiles)](stock_logits, lengths, stock_width, 1024)
    _scatter_flagged[(rows, triton.cdiv(candidate_keys, 1024))](
        compact_logits,
        sorted_blocks,
        virtual_lens,
        lengths,
        stock_logits,
        compact_logits.stride(0),
        sorted_blocks.shape[1],
        block_size,
        stock_width,
        candidate_keys,
        1024,
    )
    get_indexer_topk(backend)(
        stock_logits, lengths.view(-1, 1), 1, fallback, top_k, max_seq_len
    )
    _merge_flagged[(rows,)](
        fallback, lengths, output, top_k, triton.next_power_of_2(top_k)
    )
    return lengths


def candidate_topk_paged(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    output: torch.Tensor,
    max_seq_len: int,
    backend: str,
    q_scale: torch.Tensor | None = None,
) -> None:
    from flashinfer.experimental.sm120_dsa_indexer import dsa_indexer_det_topk_paged

    rows, top_k = output.shape
    stock_width = block_table.shape[1] * kv_cache.shape[1]
    compact_width = min(stock_width, candidate_blocks.shape[1] * block_size)
    compact = torch.empty(
        (rows, triton.cdiv(compact_width, 4) * 4),
        dtype=torch.float32,
        device=q.device,
    )
    sorted_blocks = torch.empty_like(candidate_blocks)
    virtual_lens = torch.empty(rows, dtype=torch.int32, device=q.device)
    scale_kwargs = {} if q_scale is None else {"q_scale": q_scale}
    _, scores = dsa_indexer_det_topk_paged(
        q,
        kv_cache,
        weights,
        seq_lens,
        block_table,
        top_k=top_k,
        max_context_len=stock_width,
        page_rows=kv_cache.shape[1],
        indices=output,
        return_scores=True,
        enable_pdl=False,
        candidate_blocks=candidate_blocks,
        candidate_block_size=block_size,
        candidate_scratch=(compact, sorted_blocks, virtual_lens),
        **scale_kwargs,
    )
    select_candidate_topk(
        compact,
        sorted_blocks,
        virtual_lens,
        scores,
        seq_lens,
        output,
        block_size,
        stock_width,
        max_seq_len,
        backend,
    )
