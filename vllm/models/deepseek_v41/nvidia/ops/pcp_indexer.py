# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shard a single replay owner's query rows over replicated MXFP4 index caches."""

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask,
    select_candidate_blocks,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import kv_cache_as_quant_view
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


def _owner_fields(metadata, q, scale, weights, rows, pages):
    if (
        not isinstance(metadata, DeepseekV32IndexerMetadata)
        or metadata.num_decode_tokens
        or metadata.prefill is None
        or q is None
        or q.shape != (rows, 32, 64)
        or q.dtype not in (torch.uint8, torch.int8)
        or scale is None
        or scale.dtype != torch.int32
        or scale.shape != (rows, 32)
        or weights is None
        or weights.shape != (rows, 32)
        or weights.dtype != torch.float32
    ):
        return None
    chunks = metadata.prefill.chunks
    if (
        not chunks
        or sum(c.cu_seqlen_ke.numel() for c in chunks) != rows
        or chunks[-1].block_table.shape[1] < pages
        or chunks[-1].block_table.dtype != torch.int32
        or any(
            c.cu_seqlen_ke.dtype != torch.int32 or c.cu_seqlen_ks.dtype != torch.int32
            for c in chunks
        )
    ):
        return None
    # Each request segment refers to the same global sequence and page table.
    # Strip the dense scorer's packed-key base from each local causal bound.
    ends = torch.cat([c.cu_seqlen_ke - c.cu_seqlen_ks for c in chunks])
    return [q, scale, weights, ends, chunks[-1].block_table[-1, :pages]]


def _score_rows(q, scale, weights, ends, blocks, kv, length, chosen, write, backend):
    count = ends.numel()
    lens = ends.view(count, 1)
    schedule = get_paged_mqa_logits_metadata(
        lens, kv.shape[1], num_compute_units(kv.device.index)
    )
    logits = fp8_fp4_paged_mqa_logits(
        (q.view(torch.int8).view(count, 1, 32, 64), scale.view(count, 1, 32)),
        kv_cache_as_quant_view(kv, 128, True),
        weights,
        lens,
        blocks.expand(count, -1),
        schedule,
        length,
    )
    if write:
        select_candidate_blocks(logits, None, ends, 2048, 8, chosen)
    else:
        apply_candidate_mask(logits, None, ends, chosen, 8, in_range_only=True)
    tokens = ends.new_empty((count, 512))
    get_indexer_topk(backend).forward_prefill(logits, None, ends, tokens, 512)
    return torch.cat((tokens, chosen), dim=1) if write else tokens


def try_sharded_replay(
    q, scale, weights, *, kv, prefix, indices, candidates, write, backend
) -> bool:
    ctx = get_forward_context()
    shape = ctx.additional_kwargs.get("pcp_indexer_shape")
    if shape is None:
        return False
    rows, length = shape
    group = get_pcp_group()
    if group.world_size != 8 or not 64 <= rows <= 512 or rows % 8 or length < 65536:
        return False
    rank = group.rank_in_group
    owner = ctx.additional_kwargs["pcp_replay_owner"]
    local = rows // 8
    # Native C1 pages are 64 keys even though the transfer record is 128 tokens.
    pages = cdiv(length, 64)
    assert indices is not None and candidates is not None
    ok = (
        kv.ndim == 3
        and kv.shape[1] == 64
        and kv.dtype == torch.uint8
        and kv.stride(0) >= 64 * 68
        and kv.stride(0) % 16 == 0
        and local * round_up(length, 256) * 4
        <= envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB << 20
        and indices.dtype == candidates.dtype == torch.int32
        and indices.shape[0] >= rows
        and candidates.shape[0] >= rows
    )
    fields = None
    if rank == owner and isinstance(ctx.attn_metadata, dict):
        fields = _owner_fields(
            ctx.attn_metadata.get(prefix), q, scale, weights, rows, pages
        )
    ok = ok and (fields is not None if rank == owner else q is None)
    # Host-only readiness: a missing owner input or incompatible replica must
    # fall back everywhere *before* any rank enters a device collective.
    ready = torch.tensor(int(ok), dtype=torch.int32, device="cpu")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not ready.item():
        return False

    sizes = [rows * 32 * 64, rows * 32 * 4, rows * 32 * 4, rows * 4, pages * 4]
    if not write:
        sizes.append(rows * 2048 * 4)
    if fields is not None:
        if not write:
            fields.append(candidates[:rows])
        packet = torch.cat([t.contiguous().view(torch.uint8).flatten() for t in fields])
    else:
        packet = torch.empty(sum(sizes), dtype=torch.uint8, device=kv.device)
    dist.broadcast(packet, src=group.ranks[owner], group=group.device_group)
    values, scales, w, ends, blocks, *prior = packet.split(sizes)
    part = slice(rank * local, (rank + 1) * local)
    chosen = (
        prior[0].view(torch.int32).view(rows, 2048)[part]
        if prior
        else candidates.new_empty((local, 2048))
    )
    result = _score_rows(
        values.view(rows, 32, 64)[part],
        scales.view(torch.int32).view(rows, 32)[part],
        w.view(torch.float32).view(rows, 32)[part],
        ends.view(torch.int32)[part],
        blocks.view(torch.int32).view(1, pages),
        kv,
        length,
        chosen,
        write,
        backend,
    )
    full = result.new_empty((rows, result.shape[1]))
    dist.all_gather_into_tensor(full, result, group=group.device_group)
    if rank == owner:
        indices[:rows, :512].copy_(full[:, :512])
        if write:
            candidates[:rows].copy_(full[:, 512:])
    return True
