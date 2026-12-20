# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import itertools
import json
import logging
import os
import queue
import secrets
import sqlite3
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Collection
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Final

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from huggingface_hub.utils import httpx

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    TransferTopology,
    get_current_attn_backends,
    get_prefill_stop,
    select_transfer_kernel_block_size,
    truncate_prompt_for_prefill,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pcp_sender import (
    PCPRelayLedger,
    PCPSenderAssignments,
    PCPSenderDirectory,
    PCPWriterHistory,
    WriterUnsettledError,
    resolve_sender_devices,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pd_terminal import (
    PDTerminalJournal,
    make_pd_terminal_journal,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.readback_audit import (
    MooncakeReadbackAudit,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_path, make_zmq_socket
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.observability.level import (
    ENGINE_LEVEL,
    ObsLevel,
    detailed_transfers,
    edge_counters,
    legacy_trace_enabled,
    runtime_allows,
    runtime_details,
)
from vllm.v1.observability.transfer_ring import MooncakeSendStageRing
from vllm.v1.request import RequestStatus

logger = init_logger(__name__)
_EDGE_PINS = edge_counters()
_TIME_TRANSFERS = detailed_transfers()

_BOOTSTRAP_MAX_ATTEMPTS: Final[int] = 3

try:
    from mooncake.engine import TransferEngine
except ImportError:
    logger.warning(
        "Please install mooncake by following the instructions at "
        "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
        "to run VLLM with MooncakeTransferEngine."
    )
    TransferEngine = None

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)

# Follow NIXL (`nixl/base_worker.py`): HMA packed pages can put more than one
# KV group on a single allocation. group_index=-1 flattens every group's block
# ids onto that region. Hybrid KV manager assigns distinct ids per group, so
# flatten does not copy the same block twice.
_SHARED_REGION_GROUP_ID = -1

# Half-open logical page ranges, in the consumer's transfer-group order.
_GroupBlockRanges = list[list[tuple[int, int]]]


def _dsv41_missing_pages(
    blocks: "KVCacheBlocks", transfer_group_ids: tuple[int, ...]
) -> tuple[list[list[int]], _GroupBlockRanges]:
    """Pair each destination page with its logical position in the allocated hit."""
    destinations: list[list[int]] = []
    ranges: _GroupBlockRanges = []
    for group_id in transfer_group_ids:
        pages: list[int] = []
        spans: list[tuple[int, int]] = []
        start = None
        group = blocks.blocks[group_id]
        for ordinal, block in enumerate(group):
            if block.is_null or block.block_hash is not None:
                if start is not None:
                    spans.append((start, ordinal))
                    start = None
                continue
            if start is None:
                start = ordinal
            pages.append(block.block_id)
        if start is not None:
            spans.append((start, len(group)))
        destinations.append(pages)
        ranges.append(spans)
    return destinations, ranges


def _source_pages_in_ranges(
    blocks: list[int], ranges: list[tuple[int, int]], num_destinations: int
) -> list[int] | None:
    pages: list[int] = []
    previous_end = 0
    for start, end in ranges:
        if not previous_end <= start < end <= len(blocks):
            return None
        if len(pages) + end - start > num_destinations:
            return None
        pages.extend(blocks[start:end])
        previous_end = end
    return pages if len(pages) == num_destinations else None


@dataclass(frozen=True)
class TransferRegion:
    layer_name: str
    layer_index: int
    base_addr: int
    block_len: int
    kv_block_len: int
    group_index: int = 0
    # Groups that share this allocation. Empty unless group_index is -1.
    shared_group_ids: tuple[int, ...] = ()
    # Byte offset of this view from the start of its block row.
    row_offset: int = 0


def _block_ids_for_region(
    block_ids_by_group: list[list[int]],
    group_index: int,
    shared_group_ids: tuple[int, ...] = (),
) -> list[int]:
    """Follow NIXL `_block_ids_by_region`.

    -1 flattens only the groups that share this allocation. NIXL can flatten
    every group because its packed flag means they all share one storage;
    Mooncake can still have a separate Mamba group in the same request.
    """
    if group_index == _SHARED_REGION_GROUP_ID:
        assert shared_group_ids, "Shared packed region is missing its group ids."
        return list(
            itertools.chain.from_iterable(
                block_ids_by_group[group] for group in shared_group_ids
            )
        )
    assert 0 <= group_index < len(block_ids_by_group), (
        "Transfer region references a missing KV group."
    )
    return list(block_ids_by_group[group_index])


def _get_tp_ratio(local_tp_size: int, remote_tp_size: int) -> int:
    """Return the TP ratio used by heterogeneous TP transfer planning.

    Positive values mean one local rank maps into a larger remote KV region.
    Negative values mean one local rank must gather from multiple remote KV
    regions.
    """
    if local_tp_size >= remote_tp_size:
        assert local_tp_size % remote_tp_size == 0, (
            f"Local tensor parallel size {local_tp_size} is not divisible "
            f"by remote tensor parallel size {remote_tp_size}."
        )
        return local_tp_size // remote_tp_size

    assert remote_tp_size % local_tp_size == 0, (
        f"Remote tensor parallel size {remote_tp_size} is not divisible "
        f"by local tensor parallel size {local_tp_size}."
    )
    return -(remote_tp_size // local_tp_size)


def _expand_transfer_regions(
    base_addrs: list[int],
    block_lens: list[int],
    kv_block_lens: list[int],
    layer_names: list[str],
    layer_indices: list[int],
    group_indices: list[int] | None = None,
    shared_group_ids: list[tuple[int, ...]] | None = None,
    row_offsets: list[int] | None = None,
) -> list[TransferRegion]:
    """Expand registered KV tensors into the regions transferred by Mooncake."""
    assert (
        len(base_addrs)
        == len(block_lens)
        == len(kv_block_lens)
        == len(layer_names)
        == len(layer_indices)
    ), (
        "Mooncake transfer regions require matching metadata lengths, got "
        f"base_addrs={len(base_addrs)}, block_lens={len(block_lens)}, "
        f"kv_block_lens={len(kv_block_lens)}, "
        f"layer_names={len(layer_names)}, "
        f"layer_indices={len(layer_indices)}."
    )
    if group_indices is None:
        group_indices = [0] * len(layer_names)
    assert len(group_indices) == len(layer_names), (
        "Mooncake transfer regions require matching group metadata lengths, "
        f"got group_indices={len(group_indices)}, layer_names={len(layer_names)}."
    )
    if shared_group_ids is None:
        shared_group_ids = [() for _ in layer_names]
    assert len(shared_group_ids) == len(layer_names)
    # Missing offsets must not look like row starts, or every run would be
    # promoted to the full row.
    if row_offsets is None:
        row_offsets = [-1] * len(layer_names)
    assert len(row_offsets) == len(layer_names)
    regions: list[TransferRegion] = []
    for (
        base_addr,
        block_len,
        kv_block_len,
        layer_name,
        layer_index,
        group_index,
        region_groups,
        row_offset,
    ) in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        shared_group_ids,
        row_offsets,
    ):
        regions.append(
            TransferRegion(
                layer_name=layer_name,
                layer_index=layer_index,
                base_addr=base_addr,
                block_len=block_len,
                kv_block_len=kv_block_len,
                group_index=group_index,
                shared_group_ids=region_groups,
                row_offset=row_offset,
            )
        )
    return regions


def _compute_sender_transfer_plan(
    local_tp_rank: int,
    local_tp_size: int,
    remote_tp_rank: int,
    remote_tp_size: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> tuple[bool, int, int, int]:
    """Plan one producer-rank to one consumer-rank copy for heterogeneous TP."""
    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)

    if tp_ratio == 1:
        return True, 0, 0, local_kv_block_len

    if total_num_kv_heads is not None:
        consumer_cache_replicated = remote_tp_size > total_num_kv_heads
        if producer_cache_replicated != consumer_cache_replicated:
            local_head_count = max(total_num_kv_heads // local_tp_size, 1)
            local_replica_count = max(local_tp_size // total_num_kv_heads, 1)

            local_head = local_tp_rank * total_num_kv_heads // local_tp_size
            remote_head = remote_tp_rank * total_num_kv_heads // remote_tp_size
            bytes_per_head = local_kv_block_len // local_head_count

            return (
                local_tp_rank % local_replica_count == 0,
                max(remote_head - local_head, 0) * bytes_per_head,
                max(local_head - remote_head, 0) * bytes_per_head,
                bytes_per_head,
            )

    if tp_ratio > 0:
        if producer_cache_replicated:
            return local_tp_rank % tp_ratio == 0, 0, 0, local_kv_block_len
        return (
            True,
            0,
            (local_tp_rank % tp_ratio) * local_kv_block_len,
            local_kv_block_len,
        )

    if producer_cache_replicated:
        return True, 0, 0, local_kv_block_len

    ratio_abs = -tp_ratio
    return (
        True,
        (remote_tp_rank % ratio_abs) * remote_kv_block_len,
        0,
        remote_kv_block_len,
    )


def _can_coalesce_block_transfers(
    local_region_block_len: int,
    remote_region_block_len: int,
    src_region_offset: int,
    dst_region_offset: int,
    transfer_len: int,
) -> bool:
    """Whether a contiguous block group can be emitted as one larger copy."""
    return (
        src_region_offset == 0
        and dst_region_offset == 0
        and transfer_len == local_region_block_len
        and transfer_len == remote_region_block_len
    )


def _validate_asymmetric_region_lengths(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    local_tp_size: int,
    remote_tp_size: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> str | None:
    """Validate transfer-region metadata for a fixed producer/consumer pair.

    This checks registered KV regions, not per-request block counts. A region
    corresponds to one registered KV tensor, or one K/V half after expansion
    for layouts that store K and V together.
    """
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake asymmetric TP requires matching KV region counts between "
            "producer and consumer."
        )

    if total_num_kv_heads is not None:
        # TP ranks beyond the KV-head count replicate existing shards.
        local_tp_size = min(local_tp_size, total_num_kv_heads)
        remote_tp_size = min(remote_tp_size, total_num_kv_heads)
    elif producer_cache_replicated:
        return None

    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)
    for idx, (local_region, remote_region) in enumerate(
        zip(local_regions, remote_regions)
    ):
        if tp_ratio == 1:
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake KV region length mismatch for homogeneous TP at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        elif tp_ratio > 0:
            if remote_region.kv_block_len != local_region.kv_block_len * tp_ratio:
                return (
                    "Mooncake destination KV region length does not match the "
                    "producer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )
        else:
            ratio_abs = -tp_ratio
            if local_region.kv_block_len != remote_region.kv_block_len * ratio_abs:
                return (
                    "Mooncake source KV region length does not match the "
                    "consumer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )

    return None


def _align_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    allow_partial_layers: bool = False,
    allow_group_remap: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
    """Align KV transfer regions by registered layer-name occurrence.

    PP shards own different layer subsets. Positional matching is therefore
    wrong once producer and consumer have different PP layouts. Multiple
    registered transfer buffers for the same layer are represented by repeated
    layer names and matched by occurrence order.
    """

    def keyed_regions(
        regions: list[TransferRegion],
    ) -> list[tuple[tuple[str, int], TransferRegion]]:
        counts: dict[str, int] = defaultdict(int)
        keyed: list[tuple[tuple[str, int], TransferRegion]] = []
        for region in regions:
            occurrence = counts[region.layer_name]
            counts[region.layer_name] += 1
            keyed.append(((region.layer_name, occurrence), region))
        return keyed

    local_keyed = keyed_regions(local_regions)
    remote_keyed = keyed_regions(remote_regions)
    remote_by_key = dict(remote_keyed)
    aligned_local: list[TransferRegion] = []
    aligned_remote: list[TransferRegion] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            if (
                allow_partial_layers
                and (local_region.layer_name, 0) not in remote_by_key
            ):
                continue
            return (
                [],
                [],
                (
                    "Mooncake producer registered layer has no matching "
                    f"consumer occurrence: {key[0]} occurrence {key[1]}."
                ),
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                (
                    "Mooncake registered layer index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.layer_index}, consumer="
                    f"{remote_region.layer_index}."
                ),
            )
        if (
            not allow_group_remap
            and local_region.group_index != remote_region.group_index
        ):
            return (
                [],
                [],
                (
                    "Mooncake registered group index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.group_index}, consumer="
                    f"{remote_region.group_index}."
                ),
            )
        if (
            not allow_group_remap
            and local_region.shared_group_ids
            and remote_region.shared_group_ids
            and local_region.shared_group_ids != remote_region.shared_group_ids
        ):
            return (
                [],
                [],
                (
                    "Mooncake shared-group set mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.shared_group_ids}, consumer="
                    f"{remote_region.shared_group_ids}."
                ),
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)

    return aligned_local, aligned_remote, None


def _validate_dsv41_cache_only_regions(
    producer_regions: list[TransferRegion],
    consumer_regions: list[TransferRegion],
    *,
    allow_producer_subset: bool = False,
    required_consumer_suffixes: set[str] | None = None,
) -> str | None:
    """Require matching global cache layer identities on both Mooncake roles."""
    producer_layers = Counter(
        (region.layer_name, region.layer_index) for region in producer_regions
    )
    consumer_layers = Counter(
        (region.layer_name, region.layer_index) for region in consumer_regions
    )
    if required_consumer_suffixes is not None:
        seen_suffixes = {
            suffix
            for region in consumer_regions
            for suffix in required_consumer_suffixes
            if region.layer_name.endswith(suffix)
        }
        if seen_suffixes != required_consumer_suffixes or any(
            not any(
                region.layer_name.endswith(suffix)
                for suffix in required_consumer_suffixes
            )
            for region in consumer_regions
        ):
            return (
                "DeepSeek-V4.1 cache-only Mooncake consumer must register "
                "only the complete global Main-KV/Indexer-K regions."
            )
    regions_match = (
        producer_layers <= consumer_layers
        if allow_producer_subset
        else producer_layers == consumer_layers
    )
    if not producer_layers or not regions_match:
        return (
            "DeepSeek-V4.1 cache-only Mooncake handoff requires matching "
            "Main-KV/Indexer-K regions on producer and consumer."
        )
    return None


def _coalesce_contiguous_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    promote_full_row: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion]]:
    """Merge aligned packed slices that are adjacent on both sides.

    Page-contiguous views stay addressable by layer name for hetero PP
    (#56033). KV groups overlay one row and must stay separate: each group
    owns a different block-id space. A run that starts at row offset 0 is
    lifted to the full row so consecutive blocks can coalesce.
    """
    if len(local_regions) != len(remote_regions):
        return local_regions, remote_regions

    def adjacent(
        run_start: TransferRegion, prev: TransferRegion, nxt: TransferRegion
    ) -> bool:
        # Page padding sits between unpadded payloads. Allow that gap, but
        # keep the whole run inside the row that `run_start` began. Anchoring
        # on `prev` would slide the bound forward as the run grows.
        return (
            prev.group_index == nxt.group_index
            and prev.shared_group_ids == nxt.shared_group_ids
            and prev.block_len == nxt.block_len
            and prev.base_addr + prev.kv_block_len <= nxt.base_addr
            and nxt.base_addr + nxt.kv_block_len
            <= run_start.base_addr + run_start.block_len
        )

    def span(region: TransferRegion, kv_block_len: int) -> TransferRegion:
        return TransferRegion(
            layer_name=region.layer_name,
            layer_index=region.layer_index,
            base_addr=region.base_addr,
            block_len=region.block_len,
            kv_block_len=kv_block_len,
            group_index=region.group_index,
            shared_group_ids=region.shared_group_ids,
            row_offset=region.row_offset,
        )

    def promote(
        merged_local: list[TransferRegion], merged_remote: list[TransferRegion]
    ) -> tuple[list[TransferRegion], list[TransferRegion]]:
        if not promote_full_row:
            return merged_local, merged_remote
        # Each KV group overlays the row from offset 0. Promoting that run to
        # the full row copies bytes the group's block ids exclusively own.
        # Equal block_len is the row-structure check: both peers packed the
        # same stride, so row_offset does not need a second compare in align.
        promoted_local: list[TransferRegion] = []
        promoted_remote: list[TransferRegion] = []
        for local_region, remote_region in zip(merged_local, merged_remote):
            if (
                local_region.row_offset == 0
                and remote_region.row_offset == 0
                and local_region.block_len == remote_region.block_len
                and local_region.kv_block_len <= local_region.block_len
                and remote_region.kv_block_len <= remote_region.block_len
            ):
                promoted_local.append(span(local_region, local_region.block_len))
                promoted_remote.append(span(remote_region, remote_region.block_len))
            else:
                promoted_local.append(local_region)
                promoted_remote.append(remote_region)
        return promoted_local, promoted_remote

    if len(local_regions) <= 1:
        return promote(list(local_regions), list(remote_regions))

    merged_local: list[TransferRegion] = []
    merged_remote: list[TransferRegion] = []
    run_local = [local_regions[0]]
    run_remote = [remote_regions[0]]

    def flush() -> None:
        if len(run_local) == 1:
            merged_local.append(run_local[0])
            merged_remote.append(run_remote[0])
            return
        for merged, run in ((merged_local, run_local), (merged_remote, run_remote)):
            span_len = run[-1].base_addr + run[-1].kv_block_len - run[0].base_addr
            merged.append(span(run[0], span_len))

    for local_region, remote_region in zip(local_regions[1:], remote_regions[1:]):
        if adjacent(run_local[0], run_local[-1], local_region) and adjacent(
            run_remote[0], run_remote[-1], remote_region
        ):
            run_local.append(local_region)
            run_remote.append(remote_region)
            continue
        flush()
        run_local = [local_region]
        run_remote = [remote_region]
    flush()
    return promote(merged_local, merged_remote)


def _has_opaque_packed_row(
    row_offsets: list[int], kv_block_lens: list[int], block_lens: list[int]
) -> bool:
    """Branch B is one row-sized region at offset 0, so later layer names are gone.

    Page-contiguous views keep kv_block_len below the stride until promotion,
    and promotion happens after this handshake check.
    """
    if (
        not row_offsets
        or len(row_offsets) != len(kv_block_lens)
        or len(row_offsets) != len(block_lens)
    ):
        return False
    return any(
        offset == 0 and length == stride
        for offset, length, stride in zip(row_offsets, kv_block_lens, block_lens)
    )


def _pp_mismatch_hides_packed_layers(
    local_pp_size: int,
    remote_pp_size: int,
    *,
    local_has_opaque_row: bool,
    remote_row_offsets: list[int],
    remote_kv_block_lens: list[int],
    remote_block_lens: list[int],
) -> bool:
    """A row that dropped per-layer names cannot be aligned across PP sizes.

    Either side may be the one that collapsed the row. Matching PP still
    lines up, because both stages keep the same first layer name.
    """
    if local_pp_size == remote_pp_size:
        return False
    return local_has_opaque_row or _has_opaque_packed_row(
        remote_row_offsets, remote_kv_block_lens, remote_block_lens
    )


def _get_tensor_dense_flag(tensor: torch.Tensor) -> bool | None:
    is_dense = getattr(tensor, "is_non_overlapping_and_dense", None)
    if callable(is_dense):
        return bool(is_dense())
    return None


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    # Parallel to registered regions. Each entry is the groups that share
    # that region. Empty means the peer did not send the field.
    registered_shared_group_ids: list[list[int]] = msgspec.field(default_factory=list)
    # Byte offset of each registered view from its block row. -1 means the
    # peer did not send the field, so the run must not be promoted.
    registered_row_offsets: list[int] = msgspec.field(default_factory=list)
    remote_pp_size: int = 1
    req_block_ranges: dict[ReqId, _GroupBlockRanges] = msgspec.field(
        default_factory=dict
    )

    terminal_tokens: dict[ReqId, str] = msgspec.field(default_factory=dict)


class MooncakeXferResponseStatus(IntEnum):
    # Transfer finished
    FINISH = 0
    # Continue to receive
    CONTINUE = 1
    # Something wrong, see err_msg
    ERROR = 2


class MooncakeXferResponse(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    status: MooncakeXferResponseStatus
    ok_reqs: list[ReqId] | None = None
    err_reqs: list[ReqId] | None = None
    err_msg: str | None = None
    block_ranges_applied: bool = False


@dataclass
class PullReqMeta:
    d_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    remote_engine_id: EngineId
    remote_bootstrap_addr: str
    # Only a parked WAITING_FOR_REMOTE_KVS request expects a recv completion.
    awaiting_kvs: bool = True
    # Set expire time to avoid infinitely sending requests.
    expire_time: float = float("inf")
    # Designed for one D pairing to multiple P
    pull_tasks_count: int = 0
    completed_writers: set[str] = field(default_factory=set)
    terminal_tokens: dict[str, str] = field(default_factory=dict)
    # Set once any worker reports a failure, so a success from another worker
    # for the same request is not counted afterwards.
    failed: bool = False
    block_ranges: _GroupBlockRanges | None = None


async def recv_or_cancel(
    journal: PDTerminalJournal | None,
    finish: Callable[[ReqId], None],
    sock: zmq.asyncio.Socket,
    worker_addr: str,
    pull_metas: dict[ReqId, PullReqMeta],
) -> bytes | None:
    """Retire fenced pulls without treating a native receipt as KV readiness."""
    if journal is None:
        return await sock.recv()
    # Keep the same recv and its original transport timeout. Only stalled
    # control replies need a cross-process cancellation check.
    pending = asyncio.ensure_future(sock.recv())
    try:
        while not pending.done():
            done, _ = await asyncio.wait((pending,), timeout=1.0)
            if done:
                break
            waiting = False
            for meta in pull_metas.values():
                if meta.failed or worker_addr in meta.completed_writers:
                    continue
                token = meta.terminal_tokens.get(worker_addr)
                if token and journal.cancelled_and_complete(
                    meta.transfer_id, meta.remote_engine_id, meta.d_req_id, token
                ):
                    # The scheduler already aborted this request. Its regular
                    # finished-recv path owns the final local block fence.
                    # Suppress any late control reply on another writer.
                    meta.failed = True
                    finish(meta.d_req_id)
                else:
                    waiting = True
            if not waiting:
                return None
        return pending.result()
    finally:
        if not pending.done():
            pending.cancel()


@dataclass(slots=True)
class _TimedSend:
    """One executor call, sampled on the same clock as the send stage ring."""

    send: Callable[[str, list[int], list[int], list[int]], int]
    start_ns: int = 0
    end_ns: int = 0

    def __call__(
        self, session: str, src: list[int], dst: list[int], lengths: list[int]
    ) -> int:
        self.start_ns = time.monotonic_ns()
        try:
            return self.send(session, src, dst, lengths)
        finally:
            self.end_ns = time.monotonic_ns()


@dataclass
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    expire_time: float = float("inf")
    need_send: int = 0
    sent: int = 0
    sending: int = 0
    notify_scheduler: bool = True
    awaiting_gpu_writes: bool = False
    pinned_at: float | None = None
    ready_ns: int = 0
    verify_after_forward: Future[torch.cuda.Event] | None = None


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_not_processed: set[TransferId] = set()
        self.reqs_without_blocks: set[ReqId] = set()
        self.scheduler_transfer_group_ids: tuple[int, ...] = ()
        self.pcp_sender_ranks: dict[TransferId, int] = {}
        self.pcp_retired_transfers: set[TransferId] = set()
        self.pcp_writer_step = 0
        self.pcp_writers: tuple[ReqId, ...] = ()
        self.pcp_terminal_steps: dict[ReqId, int] = {}

    def set_pcp_writers(self, output: SchedulerOutput) -> None:
        state = output.kv_connector_block_state
        if state is not None and state.writer_step:
            self.pcp_writer_step = state.writer_step
            self.pcp_writers = tuple(output.num_scheduled_tokens)

    def committed_writes(self) -> dict[ReqId, int]:
        """Reject the entire shortcut on any unmatched or still-live writer."""
        expected = {
            req_id
            for req_id, (_, blocks) in self.reqs_to_send.items()
            if blocks and req_id not in self.reqs_without_blocks
        }
        if expected != self.pcp_terminal_steps.keys() or not expected.isdisjoint(
            self.pcp_writers
        ):
            return {}
        return self.pcp_terminal_steps

    def terminal_sends(self, required: dict[ReqId, int]) -> "MooncakeConnectorMetadata":
        """Keep the full transfer-group ABI for the already committed writes."""
        sends = MooncakeConnectorMetadata()
        sends.scheduler_transfer_group_ids = self.scheduler_transfer_group_ids
        sends.reqs_to_send = {key: self.reqs_to_send[key] for key in required}
        return sends

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: list[list[int]],
        kv_transfer_params: dict[str, Any],
        load_remote_cache: bool = True,
        awaiting_kvs: bool = True,
        block_ranges: _GroupBlockRanges | None = None,
    ):
        transfer_id = kv_transfer_params["transfer_id"]
        if load_remote_cache:
            remote_engine_id = kv_transfer_params["remote_engine_id"]
            self.reqs_to_recv[remote_engine_id][request_id] = PullReqMeta(
                d_req_id=request_id,
                local_block_ids=local_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=kv_transfer_params["remote_bootstrap_addr"],
                transfer_id=transfer_id,
                awaiting_kvs=awaiting_kvs,
                block_ranges=block_ranges,
            )
        else:
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)


def _pcp_sender_devices(vllm_config: VllmConfig) -> tuple[str, ...] | None:
    kv_config = vllm_config.kv_transfer_config
    assert kv_config is not None
    extra = kv_config.kv_connector_extra_config
    policy = extra.get("pcp_sender_policy", "rank0")
    return resolve_sender_devices(
        policy,
        full_prefill_profile=(
            policy == "round_robin" and vllm_config.is_dsv41_full_prefill_pcp_mooncake
        ),
        pcp_size=vllm_config.parallel_config.prefill_context_parallel_size,
        pool_device_names=extra.get("device_name"),
        rank_device_names=extra.get("pcp_sender_devices"),
    )


class MooncakeConnector(KVConnectorBase_V1, SupportsHMA):
    _cache_hit_source = CacheHitSource.P2P
    _writer_history: PCPWriterHistory[torch.cuda.Event] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None
        _pcp_sender_devices(vllm_config)
        parallel = vllm_config.parallel_config
        self._fence_pcp_saves = vllm_config.is_dsv41_full_prefill_pcp_mooncake
        self._fenced_saves: deque[Future[None]] = deque()
        self._publish_with_previous_fence = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "early_pcp_terminal_publish", False
            )
        )
        if type(self._publish_with_previous_fence) is not bool or (
            self._publish_with_previous_fence and not self._fence_pcp_saves
        ):
            raise ValueError("Early terminal publication requires Full-Prefill PCP")
        if (
            self._publish_with_previous_fence
            and vllm_config.scheduler_config.async_scheduling
            and role == KVConnectorRole.WORKER
        ):
            self._writer_history = PCPWriterHistory(vllm_config.max_concurrent_batches)
        self._previous_writer_fence: torch.cuda.Event | None = None
        self._published_before_forward = False
        self._verify_after_forward: Future[torch.cuda.Event] | None = None
        if parallel.prefill_context_parallel_size > 1 and not (
            self._fence_pcp_saves or self._supports_encoder_only_pcp(vllm_config)
        ):
            raise NotImplementedError(
                "Mooncake PCP requires the Full-Prefill DSpark producer profile "
                "or encoder-only PP2/PCP4 or PP4/PCP2 (TP1/DCP1/DP1)."
            )
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id

        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None, (
                "kv_cache_config is required for SCHEDULER role"
            )
            self.connector_scheduler: MooncakeConnectorScheduler | None = (
                MooncakeConnectorScheduler(vllm_config, self.engine_id, kv_cache_config)
            )
            self.connector_worker: MooncakeConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    @staticmethod
    def _supports_encoder_only_pcp(vllm_config: VllmConfig) -> bool:
        parallel = vllm_config.parallel_config
        kv_config = vllm_config.kv_transfer_config
        assert kv_config is not None
        return (
            vllm_config.is_dsv41_encoder_only_prefill
            and kv_config.kv_role == "kv_producer"
            and (
                parallel.pipeline_parallel_size,
                parallel.tensor_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
                parallel.data_parallel_size,
            )
            in ((2, 1, 4, 1, 1), (4, 1, 2, 1, 1))
        )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            # This fallback mostly exists for unit tests that instantiate the
            # connector without a fully populated model config.
            logger.warning_once(
                "Unable to detect current VLLM config. "
                "Fallback to default kv cache layout."
            )
            return None
        if vllm_config.model_config.use_mla:
            return None
        logger.info_once(
            "MooncakeConnector setting KV cache layout to LBHNC for "
            "heterogeneous TP-safe KV transfer."
        )
        return "LBHNC"

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        return self._kv_cache_config.transfer_group_ids

    def get_local_cache_hit_limit_for_replay(self, request: "Request") -> int | None:
        params = request.kv_transfer_params
        num_prompt_tokens = len(request.prompt_token_ids or ())
        if (
            not self._kv_transfer_config.is_kv_consumer
            or self._vllm_config.uses_dsv41_encoder_only_handoff
            or num_prompt_tokens < 2
            or request.num_output_tokens
            or request.skip_reading_prefix_cache
            or not params
            or not params.get("do_remote_prefill")
            or not all(
                params.get(key)
                for key in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            )
        ):
            return None
        # The producer stops at N - 1. Leave part of that prefix to load so
        # Mooncake imports the sliding-window KV along with the missing blocks.
        return num_prompt_tokens - 2

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.retire_completed_pcp_transfers(
            connector_output.finished_sending or ()
        )

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def get_finished_count(self) -> int | None:
        parallel = self._vllm_config.parallel_config
        if parallel.prefill_context_parallel_size > 1:
            # Native V4.1 PCP at DCP=1 publishes the gathered KV on every rank.
            # Only rank 0 of each PCP group serves the replicated cache.
            return parallel.world_size // parallel.prefill_context_parallel_size
        return None

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        sent, received = self.connector_worker.get_finished()
        if self._writer_history is not None:
            ready = sent or set()
            self._writer_history.filter_completions(ready)
            sent = ready or None
        return sent, received

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Get finished and failed sends/recvs from the worker."""
        assert self.connector_worker is not None
        while self._fenced_saves and self._fenced_saves[0].done():
            self._fenced_saves.popleft().result()
        results = self.connector_worker.get_transfer_results()
        if self._writer_history is not None:
            self._writer_history.filter_completions(results.finished_sending)
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get block IDs whose remote KV load failed."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        if not self._fence_pcp_saves:
            self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """MooncakeConnector does not save explicitly."""
        pass

    def get_committed_send_handler(
        self,
    ) -> Callable[[KVConnectorMetadata], None] | None:
        worker = self.connector_worker
        history = self._writer_history
        if (
            history is None
            or worker is None
            or not worker.is_sender_worker
            or worker._pcp_devices is not None
            or ENGINE_LEVEL == ObsLevel.L3_CANARY
            or self._vllm_config.parallel_config.nnodes_within_dp != 1
            or self._kv_transfer_config.get_from_extra_config(
                "pcp_committed_read_ahead", False
            )
            is not True
        ):
            return None

        def submit(metadata: KVConnectorMetadata) -> None:
            assert isinstance(metadata, MooncakeConnectorMetadata)
            required = metadata.committed_writes()
            if not required or metadata.reqs_not_processed:
                return
            fence = history.reserve(required)
            if fence is None:
                return
            # No speculative writes, directory changes, or new request setup.
            # The original command retains all non-terminal work on the worker.
            sends = metadata.terminal_sends(required)
            self._fenced_saves.append(
                asyncio.run_coroutine_threadsafe(
                    worker.record_send_reqs(sends, fence), worker.sender_loop
                )
            )
            logger.info_once("PCP committed sends submitted by the MP reader")

        return submit

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if not self._publish_with_previous_fence:
            return
        self._published_before_forward = False
        fence = self._previous_writer_fence
        if self._writer_history is not None:
            assert isinstance(connector_metadata, MooncakeConnectorMetadata)
            history = self._writer_history
            committed = connector_metadata.committed_writes()
            for key in history.bind(committed):
                # The reader already submitted this transfer. Leave registrations,
                # cancellation, and empty sends on the normal execution path.
                del connector_metadata.reqs_to_send[key]
                del connector_metadata.pcp_terminal_steps[key]
            fence = history.lookup(connector_metadata.committed_writes())
            if fence is not None:
                logger.info_once("PCP committed KV matched an async writer event")
        if fence is not None:
            if (
                ENGINE_LEVEL == ObsLevel.L3_CANARY
                and self.connector_worker is not None
                and self.connector_worker.is_sender_worker
            ):
                self._verify_after_forward = Future()
            self._publish_saves(fence)
            self._published_before_forward = True

    def wait_for_save(self):
        if not self._fence_pcp_saves:
            return
        worker = self.connector_worker
        assert worker is not None
        if not worker.is_sender_worker:
            return
        if self._publish_with_previous_fence:
            # The MRV2 finalize hook follows all joined attention/cache writers
            # and the DSpark context update. Keep that exact event for the next
            # step's terminal metadata, which already owns pinned source pages.
            self._previous_writer_fence = torch.cuda.Event()
            self._previous_writer_fence.record()
            if self._writer_history is not None:
                metadata = self._connector_metadata
                assert isinstance(metadata, MooncakeConnectorMetadata)
                # With DSpark, finalize_step runs after the speculative writes.
                self._writer_history.record(
                    metadata.pcp_writer_step,
                    metadata.pcp_writers,
                    self._previous_writer_fence,
                )
            if self._verify_after_forward is not None:
                self._verify_after_forward.set_result(self._previous_writer_fence)
                self._verify_after_forward = None
            if self._published_before_forward:
                return
        self._publish_saves(self._previous_writer_fence)

    def _publish_saves(self, writer_fence: torch.cuda.Event | None) -> None:
        worker = self.connector_worker
        assert worker is not None
        if not worker.is_sender_worker:
            return
        metadata = self._connector_metadata
        assert isinstance(metadata, MooncakeConnectorMetadata)
        if not (
            metadata.reqs_to_send
            or metadata.reqs_not_processed
            or metadata.pcp_retired_transfers
        ):
            return
        kv_ready = None
        if any(
            block_ids
            and req_id not in metadata.reqs_without_blocks
            and worker.owns_pcp_transfer(metadata, transfer_id)
            for req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items()
        ):
            kv_ready = writer_fence
            if kv_ready is None:
                kv_ready = torch.cuda.Event()
                kv_ready.record()
        self._fenced_saves.append(
            asyncio.run_coroutine_threadsafe(
                worker.record_send_reqs(
                    metadata, kv_ready, self._verify_after_forward
                ),
                worker.sender_loop,
            )
        )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return worker-local transfer stats since the last call.

        Note the P/D asymmetry: because Mooncake is P-push (P calls
        batch_transfer_sync_write), P records successful transfer latency,
        bytes, and descriptor counts, while D only records failures
        (recv/ZMQ errors). Aggregated NIXL-style dashboards will find
        successful-transfer metrics on the P worker, not D.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return MooncakeKVConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return MooncakePromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.kv_cache_config = kv_cache_config

        assert vllm_config.kv_transfer_config
        self.is_kv_producer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        self._async_publish = (
            self.is_kv_producer
            and vllm_config.scheduler_config.async_scheduling
            and vllm_config.kv_transfer_config.get_from_extra_config(
                "early_pcp_terminal_publish", False
            )
            is True
        )
        self.is_dsv41_encoder_only_prefill = vllm_config.is_dsv41_encoder_only_prefill
        self.uses_dsv41_encoder_only_handoff = (
            vllm_config.uses_dsv41_encoder_only_handoff
        )
        logger.info("Initializing Mooncake Transfer Engine Scheduler %s", engine_id)

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(g.kv_cache_spec, FullAttentionSpec)
                for g in kv_cache_config.transfer_groups
            )
        )
        # GDN is represented as a MambaSpec in vLLM. This Mooncake MambaSpec
        # path is currently tested with GDN; Mamba2 is not validated yet.
        self._has_mamba = kv_cache_config.has_mamba_layers
        self._bounded_replay = any(
            g.kv_cache_spec.prefix_replay_tokens > 0
            for g in kv_cache_config.kv_cache_groups
        )

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[
            ReqId, tuple[Request, list[list[int]], bool, _GroupBlockRanges | None]
        ] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        self._reqs_without_blocks: set[ReqId] = set()
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()
        sender_devices = _pcp_sender_devices(vllm_config)
        self._pcp_assignments = (
            PCPSenderAssignments(len(sender_devices)) if sender_devices else None
        )
        self._pcp_retired_transfers: set[TransferId] = set()

        # Compute sliding window block counts per KV cache group.
        sw_sizes_tokens: list[tuple[int, int]] = [
            (g.kv_cache_spec.sliding_window, g.kv_cache_spec.block_size)
            if isinstance(g.kv_cache_spec, SlidingWindowSpec)
            else (0, self.block_size)
            for g in kv_cache_config.transfer_groups
        ]
        # cdiv(n_tokens, block_size) gives blocks/window; add 1 to
        # conservatively account for boundary overlap.
        self.blocks_per_sw = [
            cdiv(n_tokens, block_size) + 1 if n_tokens else 0
            for n_tokens, block_size in sw_sizes_tokens
        ]

    def get_sw_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip per-group block IDs to sliding window size."""
        if len(block_ids) == 0:
            return []
        if len(block_ids) == len(self.kv_cache_config.transfer_group_ids):
            selected = list(block_ids)
        else:
            selected = list(self.kv_cache_config.select_transfer_block_ids(block_ids))
        if len(selected) == 0 or not self._is_hma_required:
            return selected
        return [
            blocks[-self.blocks_per_sw[i] :] if self.blocks_per_sw[i] > 0 else blocks
            for i, blocks in enumerate(selected)
        ]

    def _get_remote_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1), and for
        DSV41 SWA bounded replay, whose window is not replayed after a P/D load
        and must be laid out for that token."""
        if (self._has_mamba or self._bounded_replay) and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
            # A request that skips reading the prefix cache (prompt logprobs)
            # loads nothing on the decoder, which recomputes its whole prompt.
            and not request.get_skip_reading_prefix_cache()
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            params["_p_side_truncated"] = True

    def on_new_request(self, request: "Request") -> None:
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_decode"):
            return
        # Claim at engine admission, before queued KV allocation can outlive
        # the decoder-first placeholder timeout.
        if transfer_id := params.get("transfer_id"):
            if self._pcp_assignments is not None:
                self._pcp_assignments.assign(request.request_id, transfer_id)
            self._reqs_need_send[request.request_id] = (request, [])
        if params.get("_p_side_truncated"):
            return
        if self.uses_dsv41_encoder_only_handoff and request.mm_features:
            if request.get_skip_reading_prefix_cache():
                return
            stop = get_prefill_stop(request, 1)
            if 0 < stop < request.num_prompt_tokens:
                truncate_prompt_for_prefill(request, stop)
                request.max_tokens = 1
                params["_p_side_truncated"] = True
        elif self._has_mamba or self._bounded_replay:
            self._truncate_mamba_request_for_prefill(request)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).

        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            assert not self.is_kv_producer
            if self.uses_dsv41_encoder_only_handoff and request.mm_features:
                remote_prefill_tokens = get_prefill_stop(request, 1)
            else:
                token_ids = request.prompt_token_ids or []
                remote_prefill_tokens = self._get_remote_prefill_token_count(
                    len(token_ids)
                )
            count = remote_prefill_tokens - num_computed_tokens
            if count > 0:
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            if all(
                p in params
                for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            ):
                # If remote_blocks and num_external_tokens = 0, we have
                # a full prefix cache hit on the D worker. We need to call
                # send_notif in _read_blocks to free the memory on the P.
                block_ranges = None
                if self.uses_dsv41_encoder_only_handoff and num_external_tokens > 0:
                    # The async allocation ends at the scheduler-admitted hit and
                    # contains no lookahead. Preserve logical positions before
                    # filtering locally cached and null pages out of each group.
                    local_block_ids, block_ranges = _dsv41_missing_pages(
                        blocks, self.kv_cache_config.transfer_group_ids
                    )
                else:
                    unhashed_block_ids = (
                        blocks.get_unhashed_block_ids_all_groups()
                        if num_external_tokens > 0
                        else ()
                    )
                    local_block_ids = self.get_sw_clipped_blocks(unhashed_block_ids)
                # Get unhashed blocks to pull from remote.
                self._reqs_need_recv[request.request_id] = (
                    request,
                    local_block_ids,
                    num_external_tokens > 0,
                    block_ranges,
                )
            else:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            else:
                # Add an empty list to worker to create event.
                self._reqs_need_send[request.request_id] = (request, [])

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()
        if self.is_kv_producer and (
            self.is_dsv41_encoder_only_prefill
            or self.vllm_config.is_dsv41_full_prefill_pcp_mooncake
        ):
            meta.scheduler_transfer_group_ids = self.kv_cache_config.transfer_group_ids

        if self._async_publish:
            meta.set_pcp_writers(scheduler_output)

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, pending in self._reqs_need_recv.items():
                req, block_ids, awaiting_kvs, ranges = pending
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    awaiting_kvs=awaiting_kvs,
                    block_ranges=ranges,
                )
            self._reqs_need_recv.clear()

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                if self._pcp_assignments is not None:
                    transfer_id = req.kv_transfer_params["transfer_id"]
                    if transfer_id in self._reqs_not_processed:
                        continue
                    meta.pcp_sender_ranks[transfer_id] = self._pcp_assignments.rank(
                        req_id
                    )
                    if req_id in self._reqs_without_blocks:
                        self._pcp_assignments.finish(req_id)
                if (
                    self._async_publish
                    and block_ids
                    and req_id not in self._reqs_without_blocks
                    and req_id in scheduler_output.finished_req_ids
                    and req_id not in scheduler_output.num_scheduled_tokens
                    and req.last_sched_seq
                ):
                    meta.pcp_terminal_steps[req_id] = req.last_sched_seq
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
            meta.reqs_without_blocks = self._reqs_without_blocks
            self._reqs_without_blocks = set()
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()
            meta.pcp_retired_transfers = self._pcp_retired_transfers
            self._pcp_retired_transfers = set()

        return meta

    def retire_completed_pcp_transfers(self, request_ids: Collection[ReqId]) -> None:
        if self._pcp_assignments is None:
            return
        for req_id in request_ids:
            transfer_id = self._pcp_assignments.finish(req_id)
            if transfer_id is not None:
                self._pcp_retired_transfers.add(transfer_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished, req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params or not params.get("transfer_id"):
            return False, None

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            self._reqs_need_recv[request.request_id] = (request, [], False, None)
            params["do_remote_prefill"] = False
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        assert not self.is_kv_consumer

        cache_only_ready = (
            self.is_dsv41_encoder_only_prefill
            and params.get("cache_only")
            and request.status == RequestStatus.FINISHED_STOPPED
            and request.num_computed_tokens >= request.num_prompt_tokens
            and request.num_output_tokens == 0
        )
        conventional_stopped = (
            not self.is_dsv41_encoder_only_prefill
            and request.status == RequestStatus.FINISHED_STOPPED
        )
        if (
            request.status != RequestStatus.FINISHED_LENGTH_CAPPED
            and not cache_only_ready
            and not conventional_stopped
        ):
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(params["transfer_id"])
            if self._pcp_assignments is not None:
                self._pcp_assignments.finish(request.request_id)
            return False, None

        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        self._reqs_need_send[request.request_id] = (
            request,
            self.get_sw_clipped_blocks(block_ids),
        )
        if not delay_free_blocks:
            self._reqs_without_blocks.add(request.request_id)

        return delay_free_blocks, None


class MooncakeConnectorWorker:
    _send_stage_ring: MooncakeSendStageRing | None = None
    _send_audit: MooncakeReadbackAudit | None = None
    """Implementation of Worker side methods."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if TransferEngine is None:
            logger.error("Mooncake is not available")
            raise RuntimeError("Mooncake is not available")
        logger.info("Initializing Mooncake Transfer Engine worker %s", engine_id)

        self.vllm_config = vllm_config
        # Capture device BEFORE TransferEngine init — MNNVL's NVLink allocator
        # may change the current CUDA device during engine.initialize().
        self.device_id = torch.accelerator.current_device_index()
        current_platform.set_device(self.device_id)

        self.engine = TransferEngine()
        self.hostname = get_ip()

        assert (kv_transfer_config := vllm_config.kv_transfer_config)
        self._pd_terminal_journal = make_pd_terminal_journal(vllm_config)
        parallel_config = vllm_config.parallel_config
        self.pcp_rank = (
            get_pcp_group().rank_in_group
            if parallel_config.prefill_context_parallel_size > 1
            else 0
        )
        self._pcp_devices = _pcp_sender_devices(vllm_config)
        self._collect_pcp_send = kv_transfer_config.get_from_extra_config(
            "observe_pcp_sender", False
        )
        if ENGINE_LEVEL is not None and ENGINE_LEVEL < ObsLevel.L3_CANARY:
            self._collect_pcp_send = False
        if type(self._collect_pcp_send) is not bool or (
            self._collect_pcp_send
            and not vllm_config.is_dsv41_full_prefill_mooncake
        ):
            raise ValueError(
                "Sender telemetry requires Full-Prefill DeepSeek V4.1 Mooncake"
            )
        self._sender_slot_waiters = 0
        self.is_kv_producer: bool = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer: bool = kv_transfer_config.kv_role == "kv_consumer"
        self._observe_d_ready = (
            self.is_kv_consumer
            and legacy_trace_enabled(os.getenv("DSV41_OBSERVE_D_READY") == "1")
        )
        self.num_sender_workers = kv_transfer_config.kv_connector_extra_config.get(
            "num_workers", 10
        )
        # Create more tasks than workers to keep the thread pool saturated.
        # Tasks can await async events, so a surplus (2x is a robust heuristic)
        # prevents workers from idling.
        self.num_sender_tasks = self.num_sender_workers * 2
        self.max_pending_transfers = int(
            kv_transfer_config.kv_connector_extra_config.get(
                "max_pending_transfers", 1024
            )
        )
        if self.max_pending_transfers <= 0:
            raise ValueError("Mooncake max_pending_transfers must be positive.")
        protocol = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "mooncake_protocol", "rdma"
        )
        device_name = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "device_name", ""
        )
        if self._pcp_devices is not None:
            device_name = self._pcp_devices[self.pcp_rank]
            logger.info(
                "Mooncake PCP sender rank %d uses %s", self.pcp_rank, device_name
            )
        logger.info(
            "The Mooncake Transfer Engine is using %s as its protocol.", protocol
        )
        ret_value = self.engine.initialize(
            self.hostname, "P2PHANDSHAKE", protocol, device_name
        )
        if ret_value != 0:
            raise RuntimeError("Mooncake Transfer Engine initialization failed.")

        self.rpc_port = self.engine.get_rpc_port()

        logger.debug(
            "Mooncake Transfer Engine initialized at %s:%d",
            self.hostname,
            self.rpc_port,
        )

        self._remote_agents: dict[EngineId, dict[int, dict[int, str]]] = {}
        self._pending_bootstrap_queries: dict[str, asyncio.Event] = {}
        self.side_channel_port: int = 0  # we will bind it in register_kv_caches()
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.is_sender_worker = not self.is_kv_consumer and (
            self.pcp_rank == 0 or self._pcp_devices is not None
        )
        if (
            ENGINE_LEVEL == ObsLevel.L3_CANARY
            and self.is_sender_worker
            and kv_transfer_config.get_from_extra_config(
                "early_pcp_terminal_publish", False
            )
        ):
            self._send_audit = MooncakeReadbackAudit(self.engine, self.device_id)
            self._audits_remaining = 16
        self._pcp_directory = (
            PCPSenderDirectory(
                engine_id,
                parallel_config.prefill_context_parallel_size,
                self.max_pending_transfers * 8,
                envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60,
            )
            if self._pcp_devices is not None and self.pcp_rank == 0
            else None
        )
        self.block_len_per_layer: list[int] = []
        self.kv_block_len_per_layer: list[int] = []
        self.registered_layer_names: list[str] = []
        self.registered_layer_indices: list[int] = []
        self.registered_group_indices: list[int] = []
        # Parallel to registered regions. -1 flattens only these groups.
        self.region_shared_groups: list[tuple[int, ...]] = []
        # Parallel to registered regions. -1 is not a packed row view.
        self.region_row_offsets: list[int] = []
        self.opaque_packed_storages: set[int] = set()
        self.seen_base_addresses: list[int] = []
        # Aligned regions depend only on the peer's registered layout.
        # The third item is an error string when alignment cannot proceed.
        self._prepared_transfer_regions: dict[
            tuple,
            tuple[list[TransferRegion], list[TransferRegion], str | None],
        ] = {}

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group

        self.kv_caches_base_addr: list[int] = []
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}

        # For kv_both, we will act both prefiller and decoder.
        if self.is_sender_worker:
            # Background threads for sending kvcaches to D.
            # Each pool thread must be bound to the correct CUDA device
            # because CUDA device selection is thread-local.
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self.num_sender_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                self.num_sender_workers,
            )
            # Waiting for Prefill readiness must not occupy transfer slots.
            self._sender_semaphore = asyncio.Semaphore(self.num_sender_tasks)
            self.sender_loop = asyncio.new_event_loop()
            # Background thread for processing new sending requests.
            self._sender_listener_t = threading.Thread(
                target=_async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

            # Start bootstrap server on global rank 0.
            if should_launch_bootstrap_server(vllm_config):
                _, port = get_mooncake_bootstrap_addr(vllm_config)
                self.bootstrap_server = MooncakeBootstrapServer("0.0.0.0", port)
                self.bootstrap_server.start()

        if not self.is_kv_producer:
            self.receiver_loop = asyncio.new_event_loop()
            self._mooncake_receiver_t = threading.Thread(
                target=_async_loop, args=(self.receiver_loop,), daemon=True
            )
            self._mooncake_receiver_t.start()
            if self._pd_terminal_journal is not None and hasattr(
                self.engine, "get_notifies"
            ):
                self.receiver_loop.call_soon_threadsafe(
                    self._poll_native_terminal_receipts
                )
            logger.debug("Mooncake Decoder: start receiver thread")

        self.finished_sending_reqs: set[ReqId] = set()
        self.finished_recving_reqs: set[ReqId] = set()
        # Written from the receiver loop, drained from the worker thread.
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        self._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
        # Block IDs are only unique within a group, so with multiple groups
        # load failures are reported per request instead.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()

        self.xfer_stats = MooncakeKVConnectorStats()
        if _EDGE_PINS and self.is_sender_worker:
            self._pin_rank = parallel_config.rank
            self._next_pin_sample = 0.0

        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.kv_cache_config = kv_cache_config
        self.use_mla = self.model_config.use_mla
        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        self.attn_backends = get_current_attn_backends(vllm_config)
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )

        self._tp_size: dict[EngineId, int] = {self.engine_id: self.tp_size}
        self._layer_specs: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.transfer_groups:
            group_spec = group.kv_cache_spec
            specs_by_layer = getattr(group_spec, "kv_cache_specs", {})
            for layer_name in group.layer_names:
                self._layer_specs[layer_name] = specs_by_layer.get(
                    layer_name, group_spec
                )
        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            is_mamba=kv_cache_config.has_mamba_layers,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
        )

        self.async_zmq_ctx = zmq.asyncio.Context()
        self._encoder = msgspec.msgpack.Encoder()
        self._xfer_meta_decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)
        if (
            ENGINE_LEVEL is not None
            and ENGINE_LEVEL >= ObsLevel.L1_STEP
            and self.is_sender_worker
            and vllm_config.is_dsv41_full_prefill_mooncake
        ):
            try:
                self._send_stage_ring = MooncakeSendStageRing(parallel_config.rank)
            except OSError:
                logger.exception("Unable to initialize the Mooncake send ring")

    def _sync_block_size_with_kernel(self) -> None:
        # When speculative decoding (e.g. Eagle) is enabled, the main model
        # and draft model may use different attention backends with different
        # physical block sizes. Pick the common (smallest) block size so that
        # KV-cache registration and transfer work correctly for both models.
        backends = get_current_attn_backends(self.vllm_config)
        kernel_block_size = select_transfer_kernel_block_size(
            self.vllm_config, self.kv_cache_config, self.block_size, backends
        )
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size

    def __del__(self):
        self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        directory = getattr(self, "_pcp_directory", None)
        if directory is not None and self.sender_loop.is_running():
            self.sender_loop.call_soon_threadsafe(directory.close)
        self.async_zmq_ctx.term()
        if self.is_sender_worker:
            self._sender_executor.shutdown(wait=False)
            if self.sender_loop.is_running():
                self.sender_loop.call_soon_threadsafe(self.sender_loop.stop)
                self._sender_listener_t.join()
            if should_launch_bootstrap_server(self.vllm_config) and hasattr(
                self, "bootstrap_server"
            ):
                self.bootstrap_server.shutdown()
        if not self.is_kv_producer and self.receiver_loop.is_running():
            self.receiver_loop.call_soon_threadsafe(self.receiver_loop.stop)
            self._mooncake_receiver_t.join()
        if self._send_stage_ring is not None:
            self._send_stage_ring.close()
            self._send_stage_ring = None

    async def register_worker_with_bootstrap(self):
        if not self.is_sender_worker or self.pcp_rank != 0:
            return
        host, port = get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
        )
        timeout = envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        backoff = 1.0
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                logger.debug("Successfully registered with bootstrap server at %s", url)
                return
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                # Rank 0 may be busy registering a large memory segment.
                if attempt == max_attempts:
                    break
                logger.warning(
                    "Bootstrap registration attempt %d/%d for %s failed with %s: %s. "
                    "Retrying in %.1fs.",
                    attempt,
                    max_attempts,
                    payload,
                    type(e).__name__,
                    e,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
            except Exception as e:
                err_msg = (
                    e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
                )
                logger.exception(
                    "Error registering %s with bootstrap server: %s", payload, err_msg
                )
                raise
        raise RuntimeError(
            f"Failed to register {payload} with the Mooncake bootstrap server at "
            f"{url} after {max_attempts} attempts."
        )

    def _pcp_sender_address(self, rank: int) -> str:
        epoch = sha256(self.engine_id.encode()).hexdigest()[:28]
        return f"ipc://@vllm-mooncake-pcp-{epoch}-{rank}"

    async def _serve_pcp_sender_socket(
        self, sock: zmq.asyncio.Socket, *, relay: bool
    ) -> None:
        pending: set[asyncio.Task[None]] = set()
        handler = self._relay_pcp_pull if relay else self._sender_worker
        try:
            while True:
                frames = await sock.recv_multipart()
                if len(frames) != 2:
                    logger.warning("Unexpected PCP sender control frame count")
                    continue
                identity, metadata = frames
                if len(pending) >= self.max_pending_transfers:
                    response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR,
                        err_msg="Mooncake PCP sender has too many pending pulls.",
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    continue
                task = asyncio.create_task(handler(sock, identity, metadata))
                pending.add(task)
                task.add_done_callback(pending.discard)
        except zmq.ContextTerminated:
            pass
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _pcp_sender_listener(self, ready_event: threading.Event) -> None:
        owner_socket = self.async_zmq_ctx.socket(zmq.ROUTER)
        ingress_socket = None
        loops: list[asyncio.Task[None]] = []
        try:
            owner_socket.bind(self._pcp_sender_address(self.pcp_rank))
            loops.append(
                asyncio.create_task(
                    self._serve_pcp_sender_socket(owner_socket, relay=False)
                )
            )
            if self._pcp_directory is not None:
                ingress_socket = self.async_zmq_ctx.socket(zmq.ROUTER)
                self.side_channel_port = ingress_socket.bind_to_random_port(
                    f"tcp://{self.hostname}"
                )
                await self.register_worker_with_bootstrap()
                loops.append(
                    asyncio.create_task(
                        self._serve_pcp_sender_socket(ingress_socket, relay=True)
                    )
                )
            ready_event.set()
            await asyncio.gather(*loops)
        finally:
            for loop in loops:
                loop.cancel()
            await asyncio.gather(*loops, return_exceptions=True)
            owner_socket.close(linger=0)
            if ingress_socket is not None:
                ingress_socket.close(linger=0)

    async def _relay_pcp_pull(
        self, sock: zmq.asyncio.Socket, identity: bytes, data: bytes
    ) -> None:
        directory = self._pcp_directory
        assert directory is not None
        try:
            meta = self._xfer_meta_decoder.decode(data)
            if (
                (meta.remote_tp_size, meta.remote_pp_size, meta.remote_tp_rank)
                != (1, 1, 0)
                or not meta.req_blocks
                or meta.req_block_ranges
                or len({tid for tid, _ in meta.req_blocks.values()})
                != len(meta.req_blocks)
            ):
                raise ValueError(
                    "PCP sender relay requires a Full-Prefill TP1/PP1 peer"
                )
        except (ValueError, msgspec.DecodeError) as exc:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=str(exc)
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return

        # Leave part of the decoder's existing extra timeout margin for IPC
        # and the native completion. Decoder-first pulls only wait for the
        # admission announcement, not for P to finish computing.
        timeout = min(envs.VLLM_MOONCAKE_ORPHAN_TRANSFER_TIMEOUT, 30)
        req_ids = tuple(meta.req_blocks)
        bindings = await asyncio.gather(
            *(
                directory.claim(self.engine_id, meta.req_blocks[req_id][0], timeout)
                for req_id in req_ids
            ),
            return_exceptions=True,
        )
        owners = {
            req_id: rank
            for req_id, rank in zip(req_ids, bindings, strict=True)
            if isinstance(rank, int)
        }
        unsettled = {
            req_id
            for req_id, binding in zip(req_ids, bindings, strict=True)
            if isinstance(binding, WriterUnsettledError)
        }
        unbound = [
            req_id
            for req_id in req_ids
            if req_id not in owners and req_id not in unsettled
        ]
        if unsettled:
            logger.warning("Duplicate pulls await unsettled PCP writers: %s", unsettled)
        if unbound:
            response = MooncakeXferResponse(
                status=(
                    MooncakeXferResponseStatus.CONTINUE
                    if owners or unsettled
                    else MooncakeXferResponseStatus.FINISH
                ),
                err_reqs=unbound,
                err_msg="PCP sender binding unavailable before transfer.",
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
        if not owners:
            return

        ledger = PCPRelayLedger(self.engine_id, owners)
        emit_lock = asyncio.Lock()

        async def forward(rank: int) -> None:
            req_blocks = {
                req_id: meta.req_blocks[req_id]
                for req_id, owner in owners.items()
                if owner == rank
            }
            subset = msgspec.structs.replace(
                meta,
                req_blocks=req_blocks,
                terminal_tokens={
                    req_id: token
                    for req_id, token in meta.terminal_tokens.items()
                    if req_id in req_blocks
                },
            )
            settled: set[ReqId] = set()
            with make_zmq_socket(
                self.async_zmq_ctx,
                self._pcp_sender_address(rank),
                zmq.DEALER,
                bind=False,
                linger=0,
            ) as peer:
                peer.setsockopt(
                    zmq.RCVTIMEO,
                    (envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60) * 1000,
                )
                await peer.send(self._encoder.encode(subset))
                while True:
                    reply = self._xfer_resp_decoder.decode(await peer.recv())
                    terminal = reply.status != MooncakeXferResponseStatus.CONTINUE
                    if reply.status == MooncakeXferResponseStatus.ERROR:
                        # This is an explicit response from the owner. A
                        # local timeout or a lost socket is not such a signal.
                        ok = ()
                        failed = tuple(
                            req_id for req_id in req_blocks if req_id not in settled
                        )
                    else:
                        ok = tuple(reply.ok_reqs or ())
                        failed = tuple(reply.err_reqs or ())
                    async with emit_lock:
                        delta = ledger.record(
                            self.engine_id, rank, ok, failed, terminal=terminal
                        )
                        settled.update(delta.ok)
                        settled.update(delta.failed)
                        if delta.ok or delta.failed or delta.finish:
                            response = MooncakeXferResponse(
                                status=(
                                    MooncakeXferResponseStatus.FINISH
                                    if delta.finish and not unsettled
                                    else MooncakeXferResponseStatus.CONTINUE
                                ),
                                ok_reqs=list(delta.ok) or None,
                                err_reqs=list(delta.failed) or None,
                                err_msg=reply.err_msg if delta.failed else None,
                            )
                            await sock.send_multipart(
                                (identity, self._encoder.encode(response))
                            )
                        for req_id in (*delta.ok, *delta.failed):
                            directory.retire(self.engine_id, req_blocks[req_id][0])
                    if terminal:
                        return

        # An owner failure never cancels unrelated writer tasks. If the
        # internal stream is lost after dispatch, do not acknowledge it as a
        # terminal error while a native writer might still be active.
        results = await asyncio.gather(
            *(forward(rank) for rank in sorted(set(owners.values()))),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                logger.warning(
                    "Mooncake PCP relay did not settle the owner: %s", result
                )

    async def _mooncake_sender_listener(self, ready_event: threading.Event):
        """Background thread that listens for Mooncake requests, dispatches them
        to a thread pool, and sends acknowledgments upon completion.
        """
        if self._pcp_devices is not None:
            await self._pcp_sender_listener(ready_event)
            return
        sock = self.async_zmq_ctx.socket(zmq.ROUTER)
        self.side_channel_port = sock.bind_to_random_port(f"tcp://{self.hostname}")
        logger.debug(
            "Mooncake sender starting listening on path: tcp://%s:%d",
            self.hostname,
            self.side_channel_port,
        )

        await self.register_worker_with_bootstrap()

        self._pending_sender_tasks: set[asyncio.Task[None]] = set()
        sender_tasks = self._pending_sender_tasks
        ready_event.set()

        try:
            while True:
                identity, metadata_bytes = await sock.recv_multipart()
                if len(sender_tasks) >= self.max_pending_transfers:
                    response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR,
                        err_msg="Mooncake sender has too many pending transfers.",
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    continue
                task = asyncio.create_task(
                    self._sender_worker(sock, identity, metadata_bytes)
                )
                sender_tasks.add(task)
                task.add_done_callback(sender_tasks.discard)
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
        except Exception as e:
            logger.error("Error in Mooncake sender thread: %s. Exiting thread.", str(e))
        finally:
            for task in sender_tasks:
                task.cancel()
            await asyncio.gather(*sender_tasks, return_exceptions=True)
            sock.close()

    async def _sender_worker(
        self, sock: zmq.asyncio.Socket, identity: bytes, metadata_bytes: bytes
    ):
        try:
            metadata = self._xfer_meta_decoder.decode(metadata_bytes)
            await self.send_kv_to_decode(identity, sock, metadata)
        except zmq.ContextTerminated:
            return
        except Exception as e:
            logger.error("Error processing Mooncake xfer request: %s", e)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=str(e)
            )
            try:
                await sock.send_multipart((identity, self._encoder.encode(response)))
            except zmq.ZMQError:
                logger.debug("Mooncake sender socket closed while reporting an error.")

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ):
        pending_reqs: dict[ReqId, SendBlockMeta] = {}
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in remote_tp_ranks:
            # This D worker does not pair with the P worker.
            msg = (
                "This D tp_rank "
                f"{meta.remote_tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        if _pp_mismatch_hides_packed_layers(
            self.pp_size,
            meta.remote_pp_size,
            local_has_opaque_row=bool(self.opaque_packed_storages),
            remote_row_offsets=meta.registered_row_offsets,
            remote_kv_block_lens=meta.kv_block_lens,
            remote_block_lens=meta.block_lens,
        ):
            msg = (
                "Mooncake non-page-contiguous packed regions keep only the "
                "first layer name, so they cannot be aligned across PP sizes "
                f"{self.pp_size} and {meta.remote_pp_size}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        local_regions, remote_regions, prep_err = self._prepare_transfer_regions(meta)
        if prep_err is not None:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=prep_err,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        validation_err = _validate_asymmetric_region_lengths(
            local_regions=local_regions,
            remote_regions=remote_regions,
            local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
            total_num_kv_heads=(
                None
                if self.use_mla or self.kv_cache_config.has_mamba_layers
                else self.transfer_topo.total_num_kv_heads
            ),
        )
        if validation_err is not None:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=validation_err,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        for d_req_id, (transfer_id, _) in meta.req_blocks.items():
            if transfer_id not in self.reqs_need_send:
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                    expire_time=(
                        time.perf_counter() + envs.VLLM_MOONCAKE_ORPHAN_TRANSFER_TIMEOUT
                    ),
                )
            send_meta = self.reqs_need_send[transfer_id]
            pending_reqs[d_req_id] = send_meta

        async def wait_and_ret(
            d_req_id: ReqId, send_meta: SendBlockMeta
        ) -> tuple[ReqId, SendBlockMeta]:
            await send_meta.ready.wait()
            return d_req_id, send_meta

        wait_tasks = {
            d_req_id: asyncio.create_task(wait_and_ret(d_req_id, send_meta))
            for d_req_id, send_meta in pending_reqs.items()
        }
        wait_deadline = time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT

        try:
            while wait_tasks:
                min_expiry = min(
                    send_meta.expire_time for send_meta in pending_reqs.values()
                )
                wait_timeout = max(
                    0, min(wait_deadline, min_expiry) - time.perf_counter()
                )
                done, _ = await asyncio.wait(
                    wait_tasks.values(),
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    now = time.perf_counter()
                    expired_reqs = [
                        d_req_id
                        for d_req_id, send_meta in pending_reqs.items()
                        if min(wait_deadline, send_meta.expire_time) <= now
                    ]
                    if not expired_reqs:
                        continue
                    for d_req_id in expired_reqs:
                        task = wait_tasks.pop(d_req_id)
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        send_meta = pending_reqs.pop(d_req_id)
                        if (
                            not send_meta.p_req_id
                            and self.reqs_need_send.get(send_meta.transfer_id)
                            is send_meta
                        ):
                            self.reqs_need_send.pop(send_meta.transfer_id, None)
                    logger.warning("Timeout waiting for P side ready: %s", expired_reqs)
                    response = MooncakeXferResponse(
                        status=(
                            MooncakeXferResponseStatus.CONTINUE
                            if wait_tasks
                            else MooncakeXferResponseStatus.FINISH
                        ),
                        err_reqs=expired_reqs,
                        err_msg="Timeout waiting for P side ready.",
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    continue

                ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
                unavailable_reqs: list[ReqId] = []
                for task in done:
                    d_req_id, send_meta = task.result()
                    wait_tasks.pop(d_req_id)
                    del pending_reqs[d_req_id]
                    if self.reqs_need_send.get(send_meta.transfer_id) is send_meta:
                        if not send_meta.need_send:
                            self.resolve_need_send(
                                send_meta, remote_tp_ranks, meta.remote_pp_size
                            )
                        ready_reqs.append((d_req_id, send_meta))
                    else:
                        unavailable_reqs.append(d_req_id)
                response_status = (
                    MooncakeXferResponseStatus.CONTINUE
                    if wait_tasks
                    else MooncakeXferResponseStatus.FINISH
                )
                unavailable_response = None
                if unavailable_reqs:
                    unavailable_response = MooncakeXferResponse(
                        status=(
                            MooncakeXferResponseStatus.CONTINUE
                            if ready_reqs or wait_tasks
                            else MooncakeXferResponseStatus.FINISH
                        ),
                        err_reqs=unavailable_reqs,
                        err_msg="Prefill request cancelled or expired before KV send.",
                    )
                if not ready_reqs:
                    if unavailable_response is not None:
                        await sock.send_multipart(
                            (identity, self._encoder.encode(unavailable_response))
                        )
                    continue
                for _, send_meta in ready_reqs:
                    send_meta.sending += 1
                try:
                    if unavailable_response is not None:
                        await sock.send_multipart(
                            (identity, self._encoder.encode(unavailable_response))
                        )
                    response = await self._send_ready_kv(
                        ready_reqs, meta, local_regions, remote_regions, response_status
                    )
                finally:
                    for _, send_meta in ready_reqs:
                        send_meta.sending -= 1
                await sock.send_multipart((identity, self._encoder.encode(response)))
                wait_deadline = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
        finally:
            for task in wait_tasks.values():
                task.cancel()
            await asyncio.gather(*wait_tasks.values(), return_exceptions=True)

    @asynccontextmanager
    async def _sender_slot(self):
        if not getattr(self, "_collect_pcp_send", False):
            async with self._sender_semaphore:
                yield None
            return
        depth = self._sender_slot_waiters
        entered_ns = time.monotonic_ns()
        self._sender_slot_waiters += 1
        try:
            await self._sender_semaphore.acquire()
        finally:
            self._sender_slot_waiters -= 1
        try:
            yield depth, time.monotonic_ns() - entered_ns, entered_ns
        finally:
            self._sender_semaphore.release()

    async def _send_ready_kv(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
        response_status: MooncakeXferResponseStatus,
    ) -> MooncakeXferResponse:
        async with self._sender_slot() as slot_sample:
            (
                src_ptrs,
                dst_ptrs,
                lengths,
                err_reqs,
                err_msg,
            ) = await self._build_transfer_params(
                ready_reqs,
                meta,
                local_regions,
                remote_regions,
            )
            err_req_set = set(err_reqs)
            ok_ready_reqs = [
                (d_req_id, send_meta)
                for d_req_id, send_meta in ready_reqs
                if d_req_id not in err_req_set
            ]

            if src_ptrs:
                remote_session = f"{meta.remote_hostname}:{meta.remote_port}"
                send_blocks = self._send_blocks
                audit = self._send_audit
                if (
                    audit is not None
                    and self._audits_remaining
                    and len(ok_ready_reqs) == 1
                ):
                    _, send = ok_ready_reqs[0]
                    if send.verify_after_forward is not None:
                        self._audits_remaining -= 1
                        send_blocks = partial(
                            self._send_blocks_with_audit,
                            audit,
                            send,
                            send.verify_after_forward,
                        )
                terminal_tokens = [
                    meta.terminal_tokens[req_id]
                    for req_id, _ in ok_ready_reqs
                    if req_id in meta.terminal_tokens
                ]
                if terminal_tokens:
                    send_blocks = partial(
                        send_blocks, terminal_tokens=terminal_tokens
                    )
                send_stages = self._send_stage_ring
                if send_stages is not None and not runtime_details():
                    send_stages = None
                # Keep the existing ring ABI and shield the very same future.
                # Only wrap the executor call while stage sampling is active.
                timed_send = (
                    _TimedSend(send_blocks)
                    if send_stages is not None
                    and ENGINE_LEVEL is not None
                    and ENGINE_LEVEL >= ObsLevel.L2_STAGE
                    and runtime_allows(ObsLevel.L2_STAGE)
                    else None
                )
                submitted_ns = (
                    time.monotonic_ns()
                    if slot_sample is not None or send_stages is not None
                    else 0
                )
                transfer = self.sender_loop.run_in_executor(
                    self._sender_executor,
                    timed_send or send_blocks,
                    remote_session,
                    src_ptrs,
                    dst_ptrs,
                    lengths,
                )
                cancelled = False
                while True:
                    try:
                        ret_value = await asyncio.shield(transfer)
                        break
                    except asyncio.CancelledError:
                        # Repeated task.cancel() cannot stop native RDMA.
                        # Keep KV and the slot pinned until its true terminal
                        # state, then propagate the caller's cancellation.
                        cancelled = True
                        if transfer.done():
                            transfer.result()
                            raise
                if cancelled:
                    raise asyncio.CancelledError

                if ret_value == 0 and send_stages is not None:
                    done_ns = time.monotonic_ns()
                    for _, send in ok_ready_reqs:
                        if send.ready_ns:
                            send_stages.record(
                                send.transfer_id, send.ready_ns, submitted_ns, done_ns
                            )
                    if timed_send is not None:
                        # Join by submit/done timestamps. No transfer IDs, session
                        # names, token contents or device addresses in these logs.
                        logger.info(
                            "PCP send timing submit=%d start=%d end=%d done=%d "
                            "descriptors=%d bytes=%d",
                            submitted_ns,
                            timed_send.start_ns,
                            timed_send.end_ns,
                            done_ns,
                            len(lengths),
                            sum(lengths),
                        )

                if ret_value == 0 and slot_sample is not None:
                    logger.info(
                        "PCP_SEND_WINDOW %s",
                        json.dumps(
                            {
                                "engine_id": self.engine_id,
                                "pcp_rank": self.pcp_rank,
                                "transfer_ids": [
                                    send.transfer_id for _, send in ok_ready_reqs
                                ],
                                "descriptor_bytes": sum(lengths),
                                "descriptor_count": len(lengths),
                                "queued_before_slot": slot_sample[0],
                                "slot_wait_ns": slot_sample[1],
                                "slot_entered_ns": slot_sample[2],
                                "executor_submit_ns": submitted_ns,
                                "executor_return_ns": time.monotonic_ns(),
                            },
                            separators=(",", ":"),
                        ),
                    )

                if ret_value != 0:
                    transfer_err_msg = f"Mooncake transfer engine returned {ret_value}"
                    err_msg = (
                        transfer_err_msg
                        if err_msg is None
                        else f"{err_msg}; {transfer_err_msg}"
                    )
                    err_reqs = list(err_reqs)
                    for d_req_id, _ in ok_ready_reqs:
                        err_reqs.append(d_req_id)
                        err_req_set.add(d_req_id)
                    ok_ready_reqs = []

            for d_req_id, send_meta in ready_reqs:
                if d_req_id in err_req_set:
                    continue

                send_meta.sent += 1
                if (
                    send_meta.sent == send_meta.need_send
                    and self.reqs_need_send.get(send_meta.transfer_id) is send_meta
                ):
                    self.reqs_need_send.pop(send_meta.transfer_id)
                    if send_meta.notify_scheduler:
                        self.finished_sending_reqs.add(send_meta.p_req_id)

            return MooncakeXferResponse(
                status=response_status,
                block_ranges_applied=bool(meta.req_block_ranges),
                ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
                err_reqs=err_reqs or None,
                err_msg=err_msg,
            )

    def resolve_need_send(
        self,
        send_meta: SendBlockMeta,
        remote_tp_ranks: list[int],
        remote_pp_size: int = 1,
    ):
        # Prepare for heterogeneous TP (one P pairs to multiple D)
        send_meta.need_send = len(remote_tp_ranks)
        if remote_pp_size > 1 and remote_pp_size != self.pp_size:
            # Each consumer PP stage pulls every producer stage, including
            # peers with no shared layers.
            send_meta.need_send *= remote_pp_size
        logger.debug(
            "Mooncake request %s will be served by %d consumer workers: TP ranks=%s",
            send_meta.transfer_id,
            send_meta.need_send,
            remote_tp_ranks,
        )

    def _logical_to_kernel_block_ids(
        self, block_ids: list[list[int]]
    ) -> list[list[int]]:
        # For example, if a 544-token logical block is served by 32-token
        # FA kernel blocks, FA block id k expands to [17k, ..., 17k + 16],
        # while the matching Mamba/GDN state block remains k. Only attention
        # groups need logical block ids expanded to kernel block ids; Mamba/GDN
        # state block ids stay in the logical/page-id space.
        if self._physical_blocks_per_logical_kv_block == 1:
            return block_ids

        block_arange = np.arange(self._physical_blocks_per_logical_kv_block).reshape(
            1, -1
        )
        group_specs = self.kv_cache_config.transfer_groups
        return [
            (
                np.array(group)[:, None] * self._physical_blocks_per_logical_kv_block
                + block_arange
            )
            .reshape(-1)
            .tolist()
            if not isinstance(group_specs[i].kv_cache_spec, MambaSpec)
            else group
            for i, group in enumerate(block_ids)
        ]

    async def _build_transfer_params(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> tuple[list[int], list[int], list[int], list[ReqId], str | None]:
        src_ptrs = []
        dst_ptrs = []
        lengths = []
        err_reqs: list[ReqId] = []
        err_msg: str | None = None
        remote_session = f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"
        allow_group_remap = (
            self.vllm_config.is_dsv41_encoder_only_prefill
            and self.pp_size > 1
            and agent_meta.remote_pp_size == 1
        )

        for d_req_id, send_meta in ready_reqs:
            _, remote_block_ids_per_group = agent_meta.req_blocks[d_req_id]

            if not remote_block_ids_per_group or all(
                len(g) == 0 for g in remote_block_ids_per_group
            ):
                continue

            local_group_count = len(send_meta.local_block_ids)
            remote_group_count = len(remote_block_ids_per_group)
            ranges = agent_meta.req_block_ranges.get(d_req_id)
            needs_ranges = self.vllm_config.is_dsv41_encoder_only_prefill
            if (ranges is not None) != needs_ranges or (
                ranges is not None and len(ranges) != remote_group_count
            ):
                err_reqs.append(d_req_id)
                err_msg = "Missing or incompatible encoder-only logical page ranges"
                continue
            if not allow_group_remap and local_group_count != remote_group_count:
                logger.error(
                    "req %s: KV group count mismatch: local=%d, remote=%d",
                    d_req_id,
                    len(send_meta.local_block_ids),
                    len(remote_block_ids_per_group),
                )
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "KV group count mismatch"
                continue

            if allow_group_remap:
                group_mapping: dict[int, int] = {}
                mapping_error = len(local_regions) != len(
                    remote_regions
                ) or local_group_count != len(self.kv_cache_config.transfer_groups)
                for local_region, remote_region in zip(local_regions, remote_regions):
                    local_index = local_region.group_index
                    remote_index = remote_region.group_index
                    if (
                        not 0 <= local_index < local_group_count
                        or not 0 <= remote_index < remote_group_count
                        or local_region.shared_group_ids not in ((), (local_index,))
                        or remote_region.shared_group_ids not in ((), (remote_index,))
                        or group_mapping.get(local_index, remote_index) != remote_index
                    ):
                        mapping_error = True
                        break
                    group_mapping[local_index] = remote_index
                if (
                    mapping_error
                    or not group_mapping
                    or len(group_mapping) != local_group_count
                    or len(set(group_mapping.values())) != local_group_count
                ):
                    err_reqs.append(d_req_id)
                    if err_msg is None:
                        err_msg = "KV group mapping mismatch"
                    continue
                group_pairs = [(i, group_mapping[i]) for i in range(local_group_count)]
            else:
                group_pairs = [(i, i) for i in range(local_group_count)]

            # Keep KV-cache group identity. Hybrid/HMA groups can carry
            # different semantics (e.g. full-attention KV pages vs GDN/Mamba
            # inner-state slots), so their block IDs must not be flattened and
            # reused for every registered region.
            local_block_ids_by_group: list[list[int]] = []
            remote_block_ids_by_group: list[list[int]] = []
            has_block_error = False
            group_specs = self.kv_cache_config.transfer_groups
            for group_index, remote_group_index in group_pairs:
                local_group = send_meta.local_block_ids[group_index]
                remote_group = remote_block_ids_per_group[remote_group_index]
                is_mamba_group = isinstance(
                    group_specs[group_index].kv_cache_spec,
                    MambaSpec,
                )
                if is_mamba_group:
                    # Mamba/GDN prefix caching can use null blocks only as
                    # align-mode placeholders. They do not carry transferable
                    # state, so skip them on both producer and consumer sides.
                    local_group = [
                        block_id
                        for block_id in local_group
                        if block_id != NULL_BLOCK_ID
                    ]
                    remote_group = [
                        block_id
                        for block_id in remote_group
                        if block_id != NULL_BLOCK_ID
                    ]

                n_local = len(local_group)
                n_remote = len(remote_group)
                if ranges is not None:
                    # Decoder prefix hits and producer partial tails are independent.
                    # Select in logical-page units before any kernel-page expansion.
                    selected = _source_pages_in_ranges(
                        local_group, ranges[remote_group_index], n_remote
                    )
                    if selected is None:
                        has_block_error = True
                        err_msg = "Invalid encoder-only logical page range"
                        break
                    local_group = selected
                elif n_local < n_remote:
                    logger.error(
                        "req %s: local blocks(%d) < remote blocks(%d) "
                        "in a KV cache group (is_mamba_group=%s)",
                        d_req_id,
                        n_local,
                        n_remote,
                        is_mamba_group,
                    )
                    has_block_error = True
                    break
                elif n_local > n_remote:
                    # Partial prefix cache hit: just read uncomputed blocks.
                    local_group = local_group[-n_remote:] if n_remote > 0 else []
                local_block_ids_by_group.append(local_group)
                remote_block_ids_by_group.append(remote_group)

            if has_block_error:
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "P num blocks less than D"
                continue

            if not any(local_block_ids_by_group):
                continue

            local_block_ids_by_group = self._logical_to_kernel_block_ids(
                local_block_ids_by_group
            )
            remote_block_ids_by_group = self._logical_to_kernel_block_ids(
                remote_block_ids_by_group
            )

            for local_region, remote_region in zip(local_regions, remote_regions):
                if allow_group_remap:
                    assert (
                        group_pairs[local_region.group_index][1]
                        == remote_region.group_index
                    ), "Aligned Mooncake transfer regions must use the validated map."
                else:
                    assert local_region.group_index == remote_region.group_index, (
                        "Aligned Mooncake transfer regions must belong to the same "
                        "KV group."
                    )
                local_block_ids = _block_ids_for_region(
                    local_block_ids_by_group,
                    local_region.group_index,
                    local_region.shared_group_ids,
                )
                remote_block_ids = _block_ids_for_region(
                    remote_block_ids_by_group,
                    local_region.group_index
                    if allow_group_remap
                    else remote_region.group_index,
                    local_region.shared_group_ids,
                )
                if not local_block_ids:
                    continue

                # Group by indices within this region's KV-cache group only.
                group_local_block_ids, group_remote_block_ids = (
                    group_concurrent_contiguous(local_block_ids, remote_block_ids)
                )
                (
                    should_transfer,
                    src_region_offset,
                    dst_region_offset,
                    transfer_len,
                ) = self._get_sender_transfer_plan(
                    local_kv_block_len=local_region.kv_block_len,
                    remote_kv_block_len=remote_region.kv_block_len,
                    remote_tp_rank=agent_meta.remote_tp_rank,
                    remote_tp_size=agent_meta.remote_tp_size,
                )
                if not should_transfer:
                    # Replicated KV cache: only one producer rank in the TP group
                    # needs to send the actual bytes for this paired decoder rank.
                    # TODO: Account for replicated producer KV in
                    # get_target_remote_ranks() so we can avoid sending
                    # unnecessary ZMQ requests and remove this branch.
                    continue

                assert src_region_offset + transfer_len <= local_region.kv_block_len, (
                    "Computed source transfer region exceeds local KV block size."
                )
                assert dst_region_offset + transfer_len <= remote_region.kv_block_len, (
                    "Destination transfer region exceeds remote KV block size."
                )
                # Collapse one contiguous block group into a single larger
                # transfer descriptor when the per-block copy is identical.
                can_coalesce = _can_coalesce_block_transfers(
                    local_region_block_len=local_region.block_len,
                    remote_region_block_len=remote_region.block_len,
                    src_region_offset=src_region_offset,
                    dst_region_offset=dst_region_offset,
                    transfer_len=transfer_len,
                )

                for group_local_block_id, group_remote_block_id in zip(
                    group_local_block_ids, group_remote_block_ids
                ):
                    if can_coalesce:
                        src_ptrs.append(
                            local_region.base_addr
                            + group_local_block_id[0] * local_region.block_len
                            + src_region_offset
                        )
                        dst_ptrs.append(
                            remote_region.base_addr
                            + group_remote_block_id[0] * remote_region.block_len
                            + dst_region_offset
                        )
                        lengths.append(transfer_len * len(group_local_block_id))
                    else:
                        for local_block_id, remote_block_id in zip(
                            group_local_block_id, group_remote_block_id
                        ):
                            src_ptrs.append(
                                local_region.base_addr
                                + local_block_id * local_region.block_len
                                + src_region_offset
                            )
                            dst_ptrs.append(
                                remote_region.base_addr
                                + remote_block_id * remote_region.block_len
                                + dst_region_offset
                            )
                            lengths.append(transfer_len)

            logger.debug(
                "Sending kv_caches for request %s (%d blocks) to %s",
                d_req_id,
                sum(len(group) for group in local_block_ids_by_group),
                remote_session,
            )

        return src_ptrs, dst_ptrs, lengths, err_reqs, err_msg

    def _bind_sender_thread_device(self) -> None:
        """ThreadPoolExecutor initializer — binds each pool thread to the
        correct CUDA device.  CUDA device selection is thread-local, so
        without this, NVLink transfers fail for TP ranks > 0."""
        current_platform.set_device(self.device_id)

    def _send_blocks_with_audit(
        self,
        audit: MooncakeReadbackAudit,
        send: SendBlockMeta,
        current_writer: Future[torch.cuda.Event],
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
        *,
        terminal_tokens: list[str] | None = None,
    ) -> int:
        try:
            status, evidence = audit.run(
                remote_session,
                src_ptrs,
                dst_ptrs,
                lengths,
                current_writer,
                partial(self._send_blocks, terminal_tokens=terminal_tokens),
            )
        except (OSError, RuntimeError, TimeoutError):
            logger.exception("Mooncake canary readback failed for %s", send.transfer_id)
            status, evidence = -1, {}
        logger.info(
            "MOONCAKE_READBACK %s",
            json.dumps(
                {
                    "transfer_id": send.transfer_id,
                    "pcp_rank": self.pcp_rank,
                    "peer": remote_session,
                    "success": status == 0,
                    **evidence,
                },
                separators=(",", ":"),
            ),
        )
        return status

    def _send_blocks(
        self,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
        *,
        terminal_tokens: list[str] | None = None,
    ) -> int:
        start_time = (
            time.perf_counter() if _TIME_TRANSFERS and runtime_details() else None
        )
        if terminal_tokens:
            from mooncake.engine import TransferNotify

            ret_value = self.engine.batch_transfer_sync(
                remote_session,
                src_ptrs,
                dst_ptrs,
                lengths,
                self.engine.TransferOpcode.Write,
                TransferNotify("vllm-pd-terminal-v1", json.dumps(terminal_tokens)),
            )
        else:
            ret_value = self.engine.batch_transfer_sync_write(
                remote_session, src_ptrs, dst_ptrs, lengths
            )
        duration = None if start_time is None else time.perf_counter() - start_time
        if ret_value == 0:
            if duration is not None:
                self.xfer_stats.record_transfer(
                    duration_s=duration,
                    total_bytes=sum(lengths),
                    num_descs=len(src_ptrs),
                )
                logger.debug("Sending to %s done, took %s", remote_session, duration)
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                "Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)",
                remote_session,
                ret_value,
                duration,
                len(src_ptrs),
                sum(lengths),
            )
        return ret_value

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in mooncake."""
        if self.is_kv_producer and not self.is_sender_worker:
            self.device_kv_caches = kv_caches
            return
        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)

        kv_data_ptrs: list[int] = []
        kv_data_lens: list[int] = []
        region_base_addresses: list[int] = []
        seen_storage_ptrs: set[int] = set()
        self.block_len_per_layer = []
        self.kv_block_len_per_layer = []
        self.registered_layer_names = []
        self.registered_layer_indices = []
        self.registered_group_indices = []
        self.region_shared_groups = []
        self.region_row_offsets = []
        self.opaque_packed_storages = set()
        self._prepared_transfer_regions.clear()

        packed_storage_to_region: dict[int, int] = {}
        packed_view_to_region: dict[tuple[int, int, int], int] = {}
        collapsed_views = 0
        num_blocks = (
            self.kv_cache_config.num_blocks * self._physical_blocks_per_logical_kv_block
        )

        for layer_name, cache in kv_caches.items():
            layer_index = extract_layer_index(layer_name)
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            # One raw page tensor per layer; for Mamba that page holds all the
            # recurrent states, unpacked only when binding the cache for execution.
            self._log_debug_cache_registration(layer_name, cache)
            group_index = self.kv_cache_config.transfer_group_index_by_layer[layer_name]
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            if storage_addr not in seen_storage_ptrs:
                seen_storage_ptrs.add(storage_addr)
                kv_data_ptrs.append(storage_addr)
                kv_data_lens.append(storage.nbytes())

            is_mla_region = isinstance(
                layer_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
            )
            tensor_blocks = cache.shape[0] if cache.ndim > 1 else num_blocks
            if cache.ndim == 1:
                # A flat buffer is block-major only when it is an integral run
                # of this layer's pages. NIXL uses the same remainder check.
                hnc_contiguous = False
                page = (
                    layer_spec.page_size_bytes
                    if isinstance(layer_spec, AttentionSpec)
                    else 0
                )
                remainder = (
                    storage.nbytes() - tensor_blocks * page
                    if tensor_blocks > 0 and page > 0
                    else -1
                )
                if 0 <= remainder < page:
                    block_stride = page
                    storage_is_block_major = True
                else:
                    block_stride = 0
                    storage_is_block_major = False
            else:
                block_stride = cache.stride(0) * cache.element_size()
                storage_is_block_major = (
                    tensor_blocks > 0
                    and tensor_blocks * block_stride == storage.nbytes()
                )
                hnc_contiguous = (
                    cache.ndim == 4
                    and cache.stride(2) == cache.shape[3]
                    and cache.stride(1) == cache.shape[2] * cache.shape[3]
                )
            # Follow NIXL packed pages. Page-contiguous slices stay per layer so
            # hetero PP can align by name (#56033). A non-contiguous row cannot
            # name a sub-span, so it is one region anchored at the allocation.
            use_packed_row = (
                not isinstance(layer_spec, (MambaSpec, CircularBufferSpec))
                and storage_is_block_major
                and block_stride > 0
                and (is_mla_region or not hnc_contiguous)
            )
            if use_packed_row:
                page_contiguous = (
                    cache.ndim > 1
                    and cache[0].is_contiguous()
                    and 0 < cache[0].nbytes <= block_stride
                )
                if page_contiguous:
                    view_addr = cache.data_ptr()
                    kv_block_len = cache[0].nbytes
                else:
                    # NIXL branch B: length is the row, base is the allocation.
                    view_addr = storage_addr
                    kv_block_len = block_stride
                    self.opaque_packed_storages.add(storage_addr)
                # Same PP on both sides still aligns by the first layer name.
                # A remote PP mismatch is rejected at send time, once the
                # peer's PP size is known.
                dedupe_key = (view_addr, block_stride, kv_block_len)
                region_idx = packed_view_to_region.get(dedupe_key)
                if region_idx is not None:
                    collapsed_views += 1
                    # -1 means these groups share the view. Flatten only them.
                    groups = list(self.region_shared_groups[region_idx])
                    if group_index not in groups:
                        groups.append(group_index)
                        self.region_shared_groups[region_idx] = tuple(groups)
                    if len(self.region_shared_groups[region_idx]) > 1:
                        self.registered_group_indices[region_idx] = (
                            _SHARED_REGION_GROUP_ID
                        )
                    continue
                if not page_contiguous:
                    self.opaque_packed_storages.add(storage_addr)
                if storage_addr not in packed_storage_to_region:
                    packed_storage_to_region[storage_addr] = len(region_base_addresses)
                packed_view_to_region[dedupe_key] = len(region_base_addresses)
                region_base_addresses.append(view_addr)
                self.block_len_per_layer.append(block_stride)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(group_index)
                self.region_shared_groups.append((group_index,))
                self.region_row_offsets.append(view_addr - storage_addr)
                continue

            block_is_contiguous = is_non_overlapping_and_dense(cache[0])
            if not block_is_contiguous:
                # Non-block-compact layouts scatter a block across per-head
                # regions; each region's blocks are contiguous.
                region_caches = [cache[:, head] for head in range(cache.shape[1])]
                assert all(
                    is_non_overlapping_and_dense(region[0]) for region in region_caches
                )
            else:
                region_caches = [cache]

            for region_cache in region_caches:
                base_addr = region_cache.data_ptr()
                block_len = region_cache.stride(0) * region_cache.element_size()
                region_base_addresses.append(base_addr)

                if isinstance(layer_spec, AttentionSpec) and block_is_contiguous:
                    assert (
                        layer_spec.page_size_bytes
                        % self._physical_blocks_per_logical_kv_block
                        == 0
                    )
                    kv_block_len = (
                        layer_spec.page_size_bytes
                        // self._physical_blocks_per_logical_kv_block
                    )
                elif isinstance(layer_spec, MambaSpec) and block_is_contiguous:
                    kv_block_len = layer_spec.page_size_bytes
                else:
                    kv_block_len = block_len
                if kv_block_len > block_len:
                    raise RuntimeError(
                        "Mooncake transfer length exceeds physical block stride "
                        f"for {layer_name}: kv_block_len={kv_block_len}, "
                        f"block_len={block_len}."
                    )
                self.block_len_per_layer.append(block_len)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(group_index)
                self.region_shared_groups.append((group_index,))
                # Not a view into a shared packed row, so do not promote it.
                self.region_row_offsets.append(-1)

        self.kv_caches_base_addr = region_base_addresses
        self.seen_base_addresses = kv_data_ptrs

        if not kv_data_ptrs:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        if packed_storage_to_region and (
            collapsed_views
            or len(packed_view_to_region) != len(packed_storage_to_region)
        ):
            logger.info(
                "Mooncake packed KV xfer: %s layer regions over %s storage "
                "regions (%s duplicate views collapsed).",
                len(packed_view_to_region),
                len(packed_storage_to_region),
                collapsed_views,
            )

        ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")

        self.device_kv_caches = kv_caches
        logger.debug(
            "registered block_lens=%s kv_block_lens=%s",
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        )

        # No need to launch server for D node.
        if not self.is_sender_worker:
            return

        # httpx applies the timeout to each phase (connect, read, write, pool)
        # rather than to the whole request, so budget for all four.
        register_timeout = envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        backoff_total = sum(min(2.0**i, 10.0) for i in range(max_attempts - 1))
        ready_timeout = max_attempts * 4 * register_timeout + backoff_total + 30.0
        ready_event = threading.Event()
        fut = asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event), self.sender_loop
        )
        deadline = time.monotonic() + ready_timeout
        while not ready_event.wait(timeout=1.0):
            if fut.done():
                fut.result()
                raise RuntimeError(
                    "Mooncake sender listener exited before becoming ready."
                )
            if time.monotonic() > deadline:
                fut.cancel()
                raise RuntimeError(
                    "Mooncake sender listener did not become ready within "
                    f"{ready_timeout:.0f}s."
                )

    def _poll_native_terminal_receipts(self) -> None:
        # The request may have been aborted before the transport completed.
        # Keep the receiver alive independently of model steps for late receipts.
        try:
            for notification in self.engine.get_notifies():
                if notification.name != "vllm-pd-terminal-v1":
                    continue
                try:
                    tokens = json.loads(notification.msg)
                    if isinstance(tokens, list):
                        for token in tokens:
                            if isinstance(token, str) and len(token) == 32:
                                self._pd_terminal_journal.record_writer_success(token)
                except (ValueError, sqlite3.Error):
                    logger.exception("Failed to persist a native PD terminal receipt")
        finally:
            self.receiver_loop.call_later(0.1, self._poll_native_terminal_receipts)

    async def fetch_finished_recving_reqs(self) -> set[ReqId]:
        finished_recving_reqs = self.finished_recving_reqs
        self.finished_recving_reqs = set()
        return finished_recving_reqs

    async def fetch_finished_sending_reqs(self) -> set[ReqId]:
        finished_sending_reqs = self.finished_sending_reqs
        self.finished_sending_reqs = set()

        # Handle timeout to avoid stranding blocks on remote.
        now = time.perf_counter()

        expired_transfer_id = []
        for transfer_id, send_meta in self.reqs_need_send.items():
            if send_meta.sending != 0 or send_meta.awaiting_gpu_writes:
                continue
            if send_meta.p_req_id and send_meta.expire_time < now:
                if send_meta.notify_scheduler:
                    logger.warning(
                        "Request %s timed out after %d seconds without "
                        "being sent. Freeing its blocks on the producer side.",
                        send_meta.p_req_id,
                        envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                    )
                    self.xfer_stats.record_kv_expired_req()
                    finished_sending_reqs.add(send_meta.p_req_id)
                expired_transfer_id.append(transfer_id)
            elif not send_meta.p_req_id and send_meta.expire_time < now:
                logger.warning(
                    "Ownerless transfer %s expired after %d seconds.",
                    transfer_id,
                    envs.VLLM_MOONCAKE_ORPHAN_TRANSFER_TIMEOUT,
                )
                expired_transfer_id.append(transfer_id)

        for transfer_id in expired_transfer_id:
            del self.reqs_need_send[transfer_id]

        if _EDGE_PINS and now >= self._next_pin_sample:
            self._next_pin_sample = now + 10
            active = aged = 0
            for meta in self.reqs_need_send.values():
                if meta.pinned_at is not None and meta.notify_scheduler:
                    active += 1
                    if (
                        meta.ready.is_set()
                        and not meta.sending
                        and now - meta.pinned_at >= 30
                    ):
                        aged += 1
            self.xfer_stats.record_pin_snapshot(self._pin_rank, active, aged)
        return finished_sending_reqs

    def get_finished(self) -> tuple[set[str] | None, set[str] | None]:
        """Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        recv_fut = None
        send_fut = None
        if not self.is_kv_producer:
            recv_fut = asyncio.run_coroutine_threadsafe(
                self.fetch_finished_recving_reqs(), self.receiver_loop
            )

        if self.is_sender_worker:
            send_fut = asyncio.run_coroutine_threadsafe(
                self.fetch_finished_sending_reqs(), self.sender_loop
            )

        finished_recving_reqs = recv_fut.result() if recv_fut else set()
        finished_sending_reqs = send_fut.result() if send_fut else set()

        if finished_sending_reqs or finished_recving_reqs:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving",
                self.tp_rank,
                len(finished_sending_reqs),
                len(finished_recving_reqs),
            )

        return finished_sending_reqs or None, finished_recving_reqs or None

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Get transfers that completed on this specific worker, including
        requests whose remote KV load failed.

        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        finished_sending_reqs, finished_recving_reqs = self.get_finished()

        failed_recving_reqs: set[ReqId] = set()
        while True:
            try:
                failed_recving_reqs.add(self._failed_recv_reqs.get_nowait())
            except queue.Empty:
                break

        return KVConnectorTransferResults(
            finished_sending=set(finished_sending_reqs or ()),
            finished_recving=set(finished_recving_reqs or ()),
            failed_recving=failed_recving_reqs,
        )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return transfer stats collected since the last call, or None
        if nothing has been recorded in this interval."""
        if self.xfer_stats.is_empty():
            return None
        return self.xfer_stats.clone_and_reset()

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        req_ids = set(pull_metas)
        metadata = MooncakeXferMetadata(
            remote_hostname=self.hostname,
            remote_port=self.rpc_port,
            remote_tp_size=self.tp_size,
            remote_tp_rank=self.tp_rank,
            remote_pp_size=self.pp_size,
            terminal_tokens={
                req_id: pull_meta.terminal_tokens[worker_addr]
                for req_id, pull_meta in pull_metas.items()
                if worker_addr in pull_meta.terminal_tokens
            },
            req_blocks={
                req_id: (pull_meta.transfer_id, pull_meta.local_block_ids)
                for req_id, pull_meta in pull_metas.items()
            },
            req_block_ranges={
                req_id: pull_meta.block_ranges
                for req_id, pull_meta in pull_metas.items()
                if pull_meta.block_ranges is not None
            },
            kv_caches_base_addr=self.kv_caches_base_addr,
            block_lens=self.block_len_per_layer,
            kv_block_lens=self.kv_block_len_per_layer,
            registered_layer_names=self.registered_layer_names,
            registered_layer_indices=self.registered_layer_indices,
            registered_group_indices=self.registered_group_indices,
            registered_shared_group_ids=[
                list(groups) for groups in self.region_shared_groups
            ],
            registered_row_offsets=self.region_row_offsets,
        )

        encoded_data = self._encoder.encode(metadata)
        logger.debug(
            "Size of encoded MooncakeXferMetadata: %d bytes", len(encoded_data)
        )
        logger.debug(
            "Sending kv transfer request for %s on path: %s", req_ids, worker_addr
        )

        # Send query for the request.
        try:
            with make_zmq_socket(
                self.async_zmq_ctx, worker_addr, zmq.DEALER, bind=False, linger=0
            ) as sock:
                # If something goes wrong, let P wait timeout first (in asyncio.wait()).
                sock.setsockopt(
                    zmq.RCVTIMEO, (envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60) * 1000
                )
                await sock.send(encoded_data)
                while True:
                    ret_msg = await recv_or_cancel(
                        self._pd_terminal_journal,
                        lambda rid: self.finished_recving_reqs.add(rid),
                        sock,
                        worker_addr,
                        pull_metas,
                    )
                    if ret_msg is None:
                        return
                    response = self._xfer_resp_decoder.decode(ret_msg)
                    if response.status == MooncakeXferResponseStatus.ERROR:
                        self._handle_failed_recv(
                            pull_metas,
                            req_ids,
                            response.err_msg or "transfer error",
                        )
                        return
                    self.process_pulling_result(response, pull_metas, worker_addr)
                    if response.status == MooncakeXferResponseStatus.FINISH:
                        break
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
        except Exception as e:
            self._handle_failed_recv(pull_metas, req_ids, f"transfer failed: {e}")
            return

    def _handle_failed_recv(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        req_ids: Collection[ReqId],
        reason: str,
    ) -> None:
        """Report a failed remote KV load so the scheduler can fail or recompute it."""
        failed: list[ReqId] = []
        for req_id in req_ids:
            pull_meta = pull_metas.get(req_id)
            if pull_meta is None or pull_meta.failed:
                continue
            pull_meta.failed = True
            failed.append(req_id)
            self.xfer_stats.record_failed_recv()

            if not pull_meta.awaiting_kvs:
                continue
            invalid = {b for group in pull_meta.local_block_ids for b in group}
            if not invalid:
                # A parked request without a block-level recovery target must
                # fail by request ID. Notification-only pulls were gated above.
                self._failed_recv_reqs.put(pull_meta.d_req_id)
                self.finished_recving_reqs.add(pull_meta.d_req_id)
                continue
            if self._is_hma_required:
                self._failed_recv_reqs.put(pull_meta.d_req_id)
            else:
                self._invalid_block_ids.put(invalid)
            self.finished_recving_reqs.add(pull_meta.d_req_id)

        if failed:
            logger.error("pulling kv_caches for %s failed: %s", failed, reason)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the blocks whose remote KV load failed since the last call."""
        result: set[int] = set()
        while True:
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def process_pulling_result(
        self,
        response: MooncakeXferResponse,
        pull_metas: dict[ReqId, PullReqMeta],
        worker_addr: str,
    ):
        ok_reqs: list[ReqId] = response.ok_reqs or []
        failed_reqs = set(response.err_reqs or ())

        for req_id in ok_reqs:
            pull_meta = pull_metas[req_id]
            if (
                pull_meta.failed
                or req_id in failed_reqs
                or worker_addr in pull_meta.completed_writers
            ):
                continue
            if pull_meta.block_ranges is not None and not response.block_ranges_applied:
                self._handle_failed_recv(
                    pull_metas,
                    {req_id},
                    "Producer did not acknowledge logical page ranges",
                )
                continue
            # No race because we are in async loop.
            if token := pull_meta.terminal_tokens.get(worker_addr):
                assert self._pd_terminal_journal is not None
                try:
                    self._pd_terminal_journal.record_writer_success(token)
                except sqlite3.Error:
                    # The native notification can still provide a receipt.
                    logger.exception("Failed to persist the PD writer control receipt")
            pull_meta.completed_writers.add(worker_addr)
            pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0 and pull_meta.awaiting_kvs:
                if self._pd_terminal_journal is not None:
                    self._pd_terminal_journal.record_success(
                        pull_meta.transfer_id,
                        pull_meta.remote_engine_id,
                        pull_meta.d_req_id,
                    )
                self.finished_recving_reqs.add(pull_meta.d_req_id)
                if self._observe_d_ready:
                    logger.info(
                        "DSV41_D_READY transfer_id=%s engine_id=%s ready_ns=%s",
                        pull_meta.transfer_id,
                        self.engine_id,
                        time.monotonic_ns(),
                    )

        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)

        if response.err_reqs:
            self._handle_failed_recv(
                pull_metas, response.err_reqs, response.err_msg or "unknown error"
            )

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        url = remote_bootstrap_addr + "/query"
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        try:
            async with httpx.AsyncClient(
                timeout=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
            ) as client:
                retry_delay = 0.1
                for attempt in range(1, max_attempts + 1):
                    try:
                        response = await client.get(url)
                        break
                    except httpx.RequestError as e:
                        if attempt == max_attempts:
                            raise
                        logger.warning(
                            "Bootstrap query to %s failed on attempt %d/%d "
                            "(%s: %s); retrying in %.1f seconds",
                            remote_bootstrap_addr,
                            attempt,
                            max_attempts,
                            type(e).__name__,
                            e,
                            retry_delay,
                        )
                        await asyncio.sleep(retry_delay)
                response.raise_for_status()
                data: dict = response.json()
                for _, dp_entry in data.items():
                    remote_engine_id = dp_entry["engine_id"]
                    self._remote_agents[remote_engine_id] = {
                        int(tp_rank): {
                            int(pp_rank): worker_addr
                            for pp_rank, worker_addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    self._tp_size[remote_engine_id] = len(dp_entry["worker_addr"])
        except Exception as e:
            logger.error(
                "Failed to connect to bootstrap server %s (%s): %s",
                remote_bootstrap_addr,
                type(e).__name__,
                e,
            )

        # Always notify others regardless of connection success or failure.
        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def receive_kv(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
            self._tp_size[remote_engine_id]
        )
        worker_addrs: list[str] = []
        selected_remote_pp: dict[int, list[int]] = {}
        for remote_tp_rank in remote_tp_ranks:
            pp_to_addr = self._remote_agents[remote_engine_id][remote_tp_rank]
            if self.pp_size == len(pp_to_addr) and self.pp_rank in pp_to_addr:
                pp_ranks = [self.pp_rank]
            else:
                pp_ranks = sorted(pp_to_addr)
            selected_remote_pp[remote_tp_rank] = pp_ranks
            worker_addrs.extend(pp_to_addr[pp_rank] for pp_rank in pp_ranks)

        count = len(worker_addrs)
        logger.debug(
            "Receiving Mooncake KV for engine %s from producer TP ranks %s "
            "and PP ranks %s",
            remote_engine_id,
            remote_tp_ranks,
            selected_remote_pp,
        )
        granted = {}
        for req_id, pull_meta in pull_metas.items():
            pull_meta.pull_tasks_count = count
            if self._pd_terminal_journal is not None and pull_meta.awaiting_kvs:
                try:
                    if not worker_addrs or len(set(worker_addrs)) != count:
                        raise ValueError("Invalid PD writer set")
                    tokens = {writer: secrets.token_hex(16) for writer in worker_addrs}
                    destination = self._encoder.encode((
                        self.hostname, self.rpc_port, self.kv_caches_base_addr,
                        pull_meta.local_block_ids, pull_meta.block_ranges,
                    ))
                    self._pd_terminal_journal.grant_writers(
                        pull_meta.transfer_id, pull_meta.remote_engine_id,
                        pull_meta.d_req_id, secrets.token_hex(16),
                        sha256(destination).hexdigest(), tokens,
                    )
                    pull_meta.terminal_tokens = tokens
                except (ValueError, sqlite3.Error) as error:
                    self._handle_failed_recv(
                        pull_metas, {req_id}, f"Could not grant PD writers: {error}"
                    )
                    continue
            granted[req_id] = pull_meta
        if granted:
            for worker_addr in worker_addrs:
                asyncio.create_task(
                    self.receive_kv_from_single_worker(worker_addr, granted)
                )

    async def handle_new_engine_id(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        if remote_bootstrap_addr not in self._pending_bootstrap_queries:
            self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
            await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
        else:
            await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()

        if remote_engine_id not in self._remote_agents:
            self._handle_failed_recv(
                pull_metas,
                list(pull_metas),
                f"remote engine_id {remote_engine_id} not found from bootstrap "
                f"server {remote_bootstrap_addr}",
            )
            return

        self.receive_kv(remote_engine_id, pull_metas)

    async def _start_load_kv(
        self, reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]]
    ):
        for remote_engine_id, pull_metas in reqs_to_recv.items():
            if remote_engine_id not in self._remote_agents:
                asyncio.create_task(
                    self.handle_new_engine_id(remote_engine_id, pull_metas)
                )
            else:
                self.receive_kv(remote_engine_id, pull_metas)

    def owns_pcp_transfer(
        self, metadata: MooncakeConnectorMetadata, transfer_id: TransferId
    ) -> bool:
        return (
            self._pcp_devices is None
            or metadata.pcp_sender_ranks[transfer_id] == self.pcp_rank
        )

    async def record_send_reqs(
        self,
        metadata: MooncakeConnectorMetadata,
        kv_ready: torch.cuda.Event | None = None,
        verify_after_forward: Future[torch.cuda.Event] | None = None,
    ) -> None:
        if not self.is_sender_worker:
            return
        if self._pcp_directory is not None:
            for transfer_id, rank in metadata.pcp_sender_ranks.items():
                self._pcp_directory.publish(self.engine_id, transfer_id, rank)
            for transfer_id in (
                metadata.reqs_not_processed | metadata.pcp_retired_transfers
            ):
                self._pcp_directory.retire(self.engine_id, transfer_id)
        fenced: list[SendBlockMeta] = []
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if not self.owns_pcp_transfer(metadata, transfer_id):
                continue
            if block_ids or p_req_id in metadata.reqs_without_blocks:
                # Already gone through request_finished()
                send_meta = self.reqs_need_send[transfer_id]
                send_meta.p_req_id = p_req_id
                send_meta.notify_scheduler = (
                    p_req_id not in metadata.reqs_without_blocks
                )
                if not send_meta.notify_scheduler:
                    send_meta.local_block_ids = []
                elif (
                    self.vllm_config.is_dsv41_encoder_only_prefill and self.pp_size > 1
                ):
                    scheduler_groups = metadata.scheduler_transfer_group_ids
                    if len(block_ids) != len(scheduler_groups):
                        raise ValueError(
                            "DeepSeek-V4.1 Prefill PP Mooncake scheduler block "
                            "groups do not match its transfer-group metadata."
                        )
                    send_meta.local_block_ids = [
                        block_ids[scheduler_groups.index(group_id)]
                        for group_id in self.kv_cache_config.transfer_group_ids
                    ]
                else:
                    send_meta.local_block_ids = block_ids
                if (
                    _EDGE_PINS
                    and send_meta.notify_scheduler
                    and send_meta.pinned_at is None
                ):
                    send_meta.pinned_at = time.perf_counter()
                if kv_ready is not None and send_meta.notify_scheduler:
                    group_ids = self.kv_cache_config.transfer_group_ids
                    if metadata.scheduler_transfer_group_ids != group_ids or len(
                        block_ids
                    ) != len(group_ids):
                        raise ValueError("Mooncake PCP transfer-group layout mismatch")
                    send_meta.awaiting_gpu_writes = True
                    send_meta.verify_after_forward = verify_after_forward
                    send_meta.expire_time = float("inf")
                    fenced.append(send_meta)
                else:
                    send_meta.expire_time = (
                        time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                    )
                    if (
                        self._send_stage_ring is not None
                        and send_meta.notify_scheduler
                        and runtime_details()
                    ):
                        send_meta.ready_ns = time.monotonic_ns()
                    send_meta.ready.set()
            else:
                # From update_state_after_alloc(),
                # but not reach request_finished() yet
                # This may be already created by send_kv_to_decode()
                # when D is sending MooncakeXferMetadata.
                if transfer_id not in self.reqs_need_send:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
                elif not self.reqs_need_send[transfer_id].p_req_id:
                    send_meta = self.reqs_need_send[transfer_id]
                    send_meta.p_req_id = p_req_id
                    send_meta.expire_time = float("inf")
        for transfer_id in metadata.reqs_not_processed:
            dropped_meta = self.reqs_need_send.pop(transfer_id, None)
            if dropped_meta is not None:
                assert not dropped_meta.ready.is_set()
                dropped_meta.ready.set()

        if fenced:
            assert kv_ready is not None
            await asyncio.to_thread(kv_ready.synchronize)
            for send_meta in fenced:
                if self.reqs_need_send.get(send_meta.transfer_id) is not send_meta:
                    continue
                send_meta.awaiting_gpu_writes = False
                send_meta.expire_time = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                if self._send_stage_ring is not None and runtime_details():
                    send_meta.ready_ns = time.monotonic_ns()
                send_meta.ready.set()

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        if not self.is_kv_producer and metadata.reqs_to_recv:
            asyncio.run_coroutine_threadsafe(
                self._start_load_kv(metadata.reqs_to_recv), self.receiver_loop
            )

        if self.is_sender_worker and (
            metadata.reqs_to_send or metadata.reqs_not_processed
        ):
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def _producer_cache_is_replicated(self) -> bool:
        return self.transfer_topo.local_replicates_kv_cache

    def _prepare_transfer_regions(
        self, meta: MooncakeXferMetadata
    ) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
        """Align and coalesce once per peer layout.

        ``send_kv_to_decode`` runs on every scheduler batch. The registered
        layout does not change until the next ``register_kv_caches``.
        """
        cache_key = (
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_size,
            meta.remote_tp_rank,
            meta.remote_pp_size,
            tuple(meta.kv_caches_base_addr),
            tuple(meta.block_lens),
            tuple(meta.kv_block_lens),
            tuple(meta.registered_layer_names),
            tuple(meta.registered_layer_indices),
            tuple(meta.registered_group_indices),
            tuple(tuple(groups) for groups in meta.registered_shared_group_ids),
            tuple(meta.registered_row_offsets),
        )
        cached = self._prepared_transfer_regions.get(cache_key)
        if cached is not None:
            return cached

        def finish(
            local: list[TransferRegion],
            remote: list[TransferRegion],
            err: str | None,
        ) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
            prepared = (local, remote, err)
            self._prepared_transfer_regions[cache_key] = prepared
            return prepared

        shared_groups: list[tuple[int, ...]] | None = self.region_shared_groups
        if len(self.region_shared_groups) != len(self.registered_layer_names):
            if _SHARED_REGION_GROUP_ID in self.registered_group_indices:
                return finish(
                    [],
                    [],
                    (
                        "Mooncake shared-group metadata does not match "
                        "registered layers, so a shared packed region cannot "
                        "be transferred."
                    ),
                )
            shared_groups = None
        local_rows: list[int] | None = self.region_row_offsets
        if len(self.region_row_offsets) != len(self.registered_layer_names):
            local_rows = None
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
            self.registered_layer_names,
            self.registered_layer_indices,
            self.registered_group_indices,
            shared_groups,
            local_rows,
        )
        remote_shared_groups = [
            tuple(groups) for groups in meta.registered_shared_group_ids
        ]
        remote_shared: list[tuple[int, ...]] | None = remote_shared_groups
        if len(remote_shared_groups) != len(meta.registered_layer_names):
            remote_shared = None
        remote_rows = meta.registered_row_offsets
        remote_row_offsets: list[int] | None = remote_rows
        if len(remote_rows) != len(meta.registered_layer_names):
            remote_row_offsets = None
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
            remote_shared,
            remote_row_offsets,
        )
        pre_align_local = local_regions
        pre_align_remote = remote_regions
        cache_only_prefill_pp = (
            self.vllm_config.is_dsv41_encoder_only_prefill
            and self.pp_size > 1
            and meta.remote_pp_size == 1
        )
        if self.vllm_config.is_dsv41_encoder_only_prefill:
            hf_config = self.vllm_config.model_config.hf_text_config
            required_suffixes = {
                f".layers.{layer_id}.attn{suffix}"
                for layer_id in hf_config.kv_source_layer_ids
                for suffix in ("", ".indexer.k_cache")
            }
            profile_error = _validate_dsv41_cache_only_regions(
                local_regions,
                remote_regions,
                allow_producer_subset=cache_only_prefill_pp,
                required_consumer_suffixes=required_suffixes,
            )
            if profile_error is not None:
                return finish([], [], profile_error)
        local_regions, remote_regions, align_err = _align_transfer_regions(
            local_regions,
            remote_regions,
            allow_partial_layers=meta.remote_pp_size != self.pp_size,
            allow_group_remap=cache_only_prefill_pp,
        )
        if align_err is not None:
            return finish([], [], align_err)
        # Head checks must see every layer name. Coalesce keeps only the first.
        head_err = self._validate_head_resharding_layout(
            meta.remote_tp_size, local_regions
        )
        if head_err is not None:
            return finish([], [], head_err)
        # Hetero TP indexes kv_block_len as one head-sharded payload. A merged
        # multi-layer span would land that offset on the wrong layer.
        # Replicated KV keeps that offset at 0. MLA is replicated in practice;
        # gating on use_mla alone would promote and then fail the length check
        # for a non-replicated MLA rank with tp_ratio != 1.
        tp_ratio = _get_tp_ratio(self.tp_size, meta.remote_tp_size)
        # The consumer packs both producer stages' layers into its rows.
        # Matching names need not have matching relative byte offsets, so
        # retain the per-layer spans for this partial PP layout.
        if not cache_only_prefill_pp and (
            tp_ratio == 1 or self._producer_cache_is_replicated()
        ):
            covered_both_sides = len(local_regions) == len(pre_align_local) and len(
                remote_regions
            ) == len(pre_align_remote)
            n_aligned = len(local_regions)
            local_regions, remote_regions = _coalesce_contiguous_transfer_regions(
                local_regions,
                remote_regions,
                promote_full_row=covered_both_sides,
            )
            logger.info(
                "Mooncake packed coalesce: %s aligned regions -> %s transfer regions.",
                n_aligned,
                len(local_regions),
            )
        self._prepared_transfer_regions[cache_key] = (
            local_regions,
            remote_regions,
            None,
        )
        return local_regions, remote_regions, None

    def _validate_head_resharding_layout(
        self, remote_tp_size: int, local_regions: list[TransferRegion]
    ) -> str | None:
        """Reject unsupported layouts before splitting or gathering KV heads."""
        if self.use_mla or self.kv_cache_config.has_mamba_layers:
            return None
        num_kv_heads = self.transfer_topo.total_num_kv_heads
        if min(self.tp_size, num_kv_heads) == min(remote_tp_size, num_kv_heads):
            return None

        for region in local_regions:
            spec = self._layer_specs[region.layer_name]
            if not isinstance(spec, AttentionSpec):
                continue
            if spec.page_size_bytes > spec.unpadded_page_size_bytes:
                return (
                    "Mooncake KV-head re-sharding is not supported for padded "
                    f"KV pages (layer {region.layer_name})."
                )
            if spec.kv_quant_mode.is_nvfp4:
                return (
                    "Mooncake KV-head re-sharding is not supported for NVFP4 KV cache."
                )
        return None

    def _get_transfer_regions(
        self,
        base_addrs: list[int],
        block_lens: list[int],
        kv_block_lens: list[int],
        layer_names: list[str],
        layer_indices: list[int],
        group_indices: list[int] | None = None,
        shared_group_ids: list[tuple[int, ...]] | None = None,
        row_offsets: list[int] | None = None,
    ) -> list[TransferRegion]:
        if not group_indices:
            group_indices = [
                self.kv_cache_config.transfer_group_index_by_layer.get(layer_name, 0)
                for layer_name in layer_names
            ]
        return _expand_transfer_regions(
            base_addrs=base_addrs,
            block_lens=block_lens,
            kv_block_lens=kv_block_lens,
            layer_names=layer_names,
            layer_indices=layer_indices,
            group_indices=group_indices,
            shared_group_ids=shared_group_ids,
            row_offsets=row_offsets,
        )

    def _get_sender_transfer_plan(
        self,
        local_kv_block_len: int,
        remote_kv_block_len: int,
        remote_tp_rank: int,
        remote_tp_size: int,
    ) -> tuple[bool, int, int, int]:
        return _compute_sender_transfer_plan(
            local_tp_rank=self.tp_rank,
            local_tp_size=self.tp_size,
            remote_tp_rank=remote_tp_rank,
            remote_tp_size=remote_tp_size,
            local_kv_block_len=local_kv_block_len,
            remote_kv_block_len=remote_kv_block_len,
            producer_cache_replicated=self._producer_cache_is_replicated(),
            total_num_kv_heads=(
                None
                if self.use_mla or self.kv_cache_config.has_mamba_layers
                else self.transfer_topo.total_num_kv_heads
            ),
        )

    def _log_debug_cache_registration(
        self, layer_name: str, cache: torch.Tensor
    ) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "Mooncake register view layer=%s shape=%s stride=%s "
            "storage_offset=%d contiguous=%s dense=%s data_ptr=%d",
            layer_name,
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.storage_offset(),
            cache.is_contiguous(),
            _get_tensor_dense_flag(cache),
            cache.data_ptr(),
        )


def group_concurrent_contiguous(
    src_indices: list[int], dst_indices: list[int]
) -> tuple[list[list[int]], list[list[int]]]:
    """Vectorised NumPy implementation."""
    if len(src_indices) == 0:
        return [], []

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    # This logic is now centralized
    return (
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
        + vllm_config.parallel_config.data_parallel_index
        * vllm_config.parallel_config.tensor_parallel_size
    )


def _async_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


def should_launch_bootstrap_server(vllm_config: VllmConfig) -> bool:
    if (kv_config := vllm_config.kv_transfer_config) is not None and (
        kv_config.get_from_extra_config("bootstrap_server_address", None) is not None
    ):
        return False
    assert (parallel_config := vllm_config.parallel_config)
    # Only the TP=0, PP=0 worker of the designated engine should launch it.
    if get_tensor_model_parallel_rank() != 0:
        return False
    if get_pp_group().rank_in_group != 0:
        return False
    if (
        parallel_config.prefill_context_parallel_size > 1
        and get_pcp_group().rank_in_group != 0
    ):
        return False

    # In hybrid or external LB mode,
    # each instance should have its own bootstrap server.
    if parallel_config.local_engines_only:
        return parallel_config.data_parallel_rank_local == 0

    # In internal LB mode, only the first data-parallel engine should launch
    # the bootstrap server. EngineCore sets data_parallel_rank before it
    # creates the per-engine worker processes. Do not use data_parallel_index
    # here: a spawned worker config can still carry the driver's initial index
    # and make multiple DP engines race for the same bootstrap port.
    return parallel_config.data_parallel_rank == 0


def get_mooncake_bootstrap_addr(vllm_config: VllmConfig) -> tuple[str, int]:
    """Returns the address of the Mooncake bootstrap server.
    This is only used by prefillers to register workers.
    Decoders should get addr from kv_transfer_params.
    """
    if (kv_config := vllm_config.kv_transfer_config) is not None:
        address = kv_config.get_from_extra_config("bootstrap_server_address", None)
        if address is not None:
            from vllm.utils.network_utils import split_host_port

            host, port = split_host_port(address)
            if not host or not 1 <= port <= 65535:
                raise ValueError(
                    "bootstrap_server_address must specify a host and port"
                )
            return host, port
    assert (parallel_config := vllm_config.parallel_config)
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    port = envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
    return (host, port)
