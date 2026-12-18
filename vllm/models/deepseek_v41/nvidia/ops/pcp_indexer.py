# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distribute a single replay's paged MXFP4 indexer over replicated PCP KV."""

from functools import cache
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed import get_pcp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

logger = init_logger(__name__)


@cache
def _get_scorer(group: "GroupCoordinator"):
    """Agree on the extension once, before any rank starts the broadcast."""
    comm = getattr(group.device_communicator, "pynccl_comm", None)
    scorer = selector = None
    try:
        from flashinfer.experimental.sm120_dsa_indexer import _api

        if comm is not None and not comm.disabled:
            module = _api._module()
            scorer = getattr(module, "run_prefill_logits", None)
            selector = getattr(module, "run_prefill_candidates", None)
    except ImportError:
        pass
    supported = torch.tensor(
        [int(scorer is not None and selector is not None)], device="cpu"
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not supported.item():
        logger.warning_once("PCP indexer requires PyNCCL and paged MXFP4 logits")
        return None
    return (
        scorer,
        selector,
        _api.device_support_pdl(torch.device("cuda", torch.cuda.current_device())),
    )


def try_sharded_indexer(
    replay: dict[str, Any],
    metadata: "DeepseekV32IndexerMetadata",
    q: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor | None,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    candidates: torch.Tensor,
    *,
    write: bool,
    cache_key: str,
) -> bool:
    """Score disjoint query rows, then restore both outputs in query order.

    Only enter for a single global request with one replay owner and DCP=1.
    The producer's PCP replicas share the scheduler's physical page IDs and
    already contain the full KV. Neither the number of local segments nor
    rank-local sequence lengths may decide whether we communicate.
    """
    group = get_pcp_group()
    size = group.world_size
    rows = replay["pcp_replay_gathered_rows"] // size
    length = replay["pcp_replay_context_len"]
    page_rows = kv_cache.shape[1]
    page_bytes = page_rows * 68
    if (
        size != 8
        or not 64 <= rows <= 512
        or rows % size
        or length < 65536
        or candidates.shape[1] != 2048
        or page_rows not in (32, 64, 128, 256)
        or kv_cache.dtype != torch.uint8
        or kv_cache.stride(0) < page_bytes
        or kv_cache.stride(0) % 16
    ):
        return False

    local = rows // size
    # Growing a distinct allocation for each chunk can strand many GiB in
    # the caching allocator. Only expose the true column range to selection.
    max_cols = (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB << 20) // (4 * local)
    stride = min(1 << (length - 1).bit_length(), max_cols // 4 * 4)
    if stride < length:
        return False
    state = replay.get("pcp_indexer_shard")
    if not write and (state is None or state[0] != cache_key):
        return False
    api = _get_scorer(group)
    if api is None:
        return False
    scorer, selector, enable_pdl = api
    comm = group.device_communicator.pynccl_comm
    owner = replay["pcp_replay_owner"]
    rank = group.rank_in_group
    num_pages = (length + page_rows - 1) // page_rows
    device = kv_cache.device
    sizes = (rows * 32 * 64, rows * 32 * 4, rows * 32 * 4)
    if write:
        sizes += (rows * 4, num_pages * 4)
    if rank == owner:
        assert q is not None and q_scale is not None and weights is not None
        assert q.shape[1:] == (32, 64) and q.element_size() == 1
        assert weights.dtype == torch.float32
        fields = (q[:rows], q_scale[:rows], weights[:rows])
        if write:
            assert metadata.prefill is not None and metadata.num_decode_tokens == 0
            chunks = metadata.prefill.chunks
            # Preserve the causal bounds across split logit chunks.
            bounds = [c.cu_seqlen_ke - c.cu_seqlen_ks for c in chunks]
            ends = bounds[0] if len(bounds) == 1 else torch.cat(bounds)
            fields += (ends, chunks[-1].block_table[-1, :num_pages])
        assert tuple(t.nbytes for t in fields) == sizes
        packet = torch.cat([t.contiguous().view(torch.uint8).flatten() for t in fields])
    else:
        packet = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
    comm.broadcast(packet, src=owner)
    # After the first collective all ranks must finish the same exchange.
    values, scales, w, *source = packet.split(sizes)
    part = slice(rank * local, (rank + 1) * local)
    pages = torch.as_strided(
        kv_cache, (kv_cache.shape[0], page_bytes), (kv_cache.stride(0), 1)
    )
    q_part = values.view(rows, 32, 64)[part]
    scale_part = scales.view(torch.int32).view(rows, 32)[part]
    w_part = w.view(torch.float32).view(rows, 32)[part]
    tokens = indices.new_empty((local, 512))
    if not write:
        # Reuse only this forward's local candidates. A new replay creates
        # a fresh context even when the next request uses the same KV pages.
        _, row_ends, table, chosen = state
        selector(
            q_part,
            pages,
            w_part,
            row_ends,
            table.expand(local, -1),
            page_rows,
            1,
            1,
            512,
            length,
            scale_part,
            tokens,
            None,
            torch.empty((local, 2048 * 8), dtype=torch.float32, device=device),
            None,
            enable_pdl,
            chosen,
            3,
            torch.empty_like(chosen),
            row_ends.new_empty(local),
            None,
            None,
            None,
            None,
        )
        result = indices.new_empty((rows, 512))
        comm.all_gather(result, tokens)
        if rank == owner:
            indices[:rows, :512].copy_(result)
        logger.info_once("Reused local MXFP4 candidates across PCP replay layers")
        return True

    ke, blocks = source
    row_ends = ke.view(torch.int32)[part]
    table = blocks.view(torch.int32).view(1, num_pages)
    unit = 2 if local % 2 == 0 else 1
    logits = torch.empty((local, stride), dtype=torch.float32, device=device)
    scorer(
        q_part,
        pages,
        w_part,
        row_ends,
        table,
        page_rows,
        unit,
        local // unit,
        length,
        scale_part,
        logits,
        enable_pdl,
    )
    logits = logits[:, :length]
    chosen = candidates.new_empty((local, 2048))
    select_candidate_blocks(logits, None, row_ends, 2048, 8, chosen)
    ops.top_k_per_row_prefill(
        logits, torch.zeros_like(row_ends), row_ends, tokens, local, stride, 1, 512
    )
    result = indices.new_empty((rows, 2560))
    comm.all_gather(result, torch.cat((tokens, chosen), dim=1))
    if rank == owner:
        indices[:rows, :512].copy_(result[:, :512])
        candidates[:rows].copy_(result[:, 512:])
    replay["pcp_indexer_shard"] = (cache_key, row_ends, table, chosen)
    logger.info_once("Published MXFP4 Prefill indices over replicated PCP ranks")
    return True
