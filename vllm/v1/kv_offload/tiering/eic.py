# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional EIC secondary tier for identically laid out Prefill pools."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from _thread import LockType
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import batched
from queue import Empty, Full, Queue, SimpleQueue
from typing import Any, ClassVar

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    RequestOffloadingContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.eic_page import EicPageChunks, EicPageLayout
from vllm.v1.kv_offload.tiering.host_budget import (
    HostByteBudget,
    HostByteLease,
    RankByteBudget,
    RankByteLease,
)
from vllm.v1.observability.level import (
    ENGINE_LEVEL,
    ObsLevel,
    edge_counters,
    legacy_trace_enabled,
    runtime_allows,
)
from vllm.v1.observability.request_stages import RequestStage

logger = init_logger(__name__)

_PROMOTION_PROBE_CAPABLE = ENGINE_LEVEL == ObsLevel.L2_STAGE
_CHECKSUM_BYTES = hashlib.sha256().digest_size
_EMPTY_CHECKSUM = bytes(_CHECKSUM_BYTES)
_COMMIT_BYTES = 2 * _CHECKSUM_BYTES
_STAGING_ALIGNMENT = 4096
_READ_BYTES_PER_SECOND = 900_000_000
_H2D_BYTES_PER_SECOND = 40_000_000_000
_READ_SETUP_SECONDS = 0.10
_SINGLE_V5_READ_WINDOW_SETUP_SECONDS = 0.01
_PCP_SINGLE_BATCH_READ_SLACK_SECONDS = 0.05
_V5_RECOMPUTE_FRACTION = 0.65
_V5_IO_DEADLINE_MULTIPLIER = 2.75
_V5_PROGRESS_MIN_KEYS = 2048
_V5_PROGRESS_STALL_SECONDS = 0.30
_BOUNDED_REPLAY_TOKENS = 134
_WRITE_COOLDOWN_SECONDS = 1.0

_LOOKUP_REJECT = "vllm:eic_lookup_reject"
_SUFFIX_AFTER_LOCAL_HIT = "vllm:eic_suffix_lookup_after_local_hit"
_STORE_SKIPPED = "vllm:offload_store_skipped"
_WIRE_PAGES_DISCARDED = "vllm:eic_wire_pages_discarded"
_TRANSPORT_RESERVED = "vllm:eic_transport_reserved_bytes"
_READ_PROGRESS_DECISION = "vllm:eic_read_progress_decision"


class _EicSuffixObserved:
    """Marker for a request counted once on its first deferred suffix lookup."""


def _is_certified_direct_page_group(
    active_groups: Collection[int], canonical_groups: Collection[int]
) -> bool:
    """Whether v5 has exactly one certified cache group to publish."""
    return len(active_groups) == 1 and set(active_groups) == set(canonical_groups)


def _payload_checksum(key: str, payload: memoryview) -> bytes:
    digest = hashlib.sha256(key.encode())
    digest.update(payload)
    return digest.digest()


@dataclass
class _EicClient:
    storage: Any
    lock: LockType = field(default_factory=threading.Lock)


@dataclass
class _EicLane:
    client: _EicClient
    staging: torch.Tensor
    view: memoryview


@dataclass
class _EicReadProgress:
    keys: list[OffloadKey] = field(default_factory=list)
    lock: LockType = field(default_factory=threading.Lock)
    started_at: float = 0.0
    economic_deadline: float | None = None
    last_verified_at: float = 0.0
    recovered_gap: float = 0.0
    # Only for a budgeted parallel window with no known failed batches.
    recovery_window: tuple[float, float] | None = None

    def mark_verified(self, now: float) -> None:
        """Record progress under the job lock, excluding initial queue latency."""
        if self.last_verified_at:
            self.recovered_gap = max(self.recovered_gap, now - self.last_verified_at)
        self.last_verified_at = now

    def retry_at(
        self, now: float, total: int, verified: int, *, running: bool = False
    ) -> float | None:
        """Keep useful in-flight reads inside their original economic budget."""
        staged = len(self.keys)
        # A missing first batch leaves the contiguous prefix empty even
        # when most pages passed validation. Use those pages as evidence
        # of progress only; they cannot be published across a gap.
        has_progress = verified > 0 or 2 * staged > total
        if self.recovery_window is not None and 2 * verified <= total:
            soft, hard = self.recovery_window
            until = soft + min(soft - self.started_at, _V5_PROGRESS_STALL_SECONDS)
            if not has_progress:
                # A shared storage stall can delay all first batches together.
                # Only an executing read may wait once without positive evidence.
                # Reserve at least half its original economic budget for recovery.
                if (
                    running
                    and now < until
                    and until - self.started_at <= (hard - self.started_at) / 2
                ):
                    return until
                return None
            # Only a minority is usable. A retrying SDK batch can block an
            # otherwise fast read. Reserve the projected service time of
            # missing pages at the verified rate, using only observations
            # from this job. Charge the whole wait to the remaining prefix.
            if verified <= staged < total and self.last_verified_at > self.started_at:
                elapsed = self.last_verified_at - self.started_at
                remaining = elapsed * (total - staged) / staged
                marginal = (hard - self.started_at) * (total - verified) / total
                # Anchor at the original soft limit. Neither another poll
                # nor another successful batch can reset this window.
                if now < until and until + remaining <= self.started_at + marginal:
                    return until

        if (
            self.economic_deadline is None
            or total < _V5_PROGRESS_MIN_KEYS
            or not verified
        ):
            return None
        remaining_seconds = (now - self.started_at) * (total - verified) / verified
        if now + remaining_seconds >= self.economic_deadline:
            return None
        stall = _V5_PROGRESS_STALL_SECONDS
        if 2 * verified > total:
            allowance = self.recovered_gap
            if verified < staged < total:
                # Parallel lanes have already verified pages behind a gap.
                # Allow one remaining service time at the observed rate,
                # anchored at the last successful batch, never at poll time.
                elapsed = self.last_verified_at - self.started_at
                service = elapsed * (total - staged) / staged
                allowance = max(allowance, stall + service)
            # Never expose pages beyond the contiguous prefix. Bound the
            # wait by its remaining value and one extra stall interval.
            marginal = (
                (self.economic_deadline - self.started_at) * (total - verified) / total
            )
            stall = max(stall, min(allowance, marginal, 2 * stall))
        until = min(self.economic_deadline, self.last_verified_at + stall)
        return until if now < until else None


@dataclass
class _EicDirectReadResult(JobResult):
    wire_bytes: int = 0
    copy_done_ns: int | None = None


@dataclass
class _EicReadState:
    active_job: int | None = None
    missing: set[OffloadKey] = field(default_factory=set)
    first_gap: int | None = None


@dataclass(slots=True)
class _EicLookupQuotaWait:
    deadline: float
    expired: bool = False


@dataclass(slots=True)
class _EicSuffixProbe:
    key: OffloadKey
    position: int
    local_tokens: int
    found: bool | None = None
    scan_started: bool = False
    pending_tail: OffloadKey | None = None
    discovery_complete: bool = False


@dataclass(frozen=True, slots=True)
class _EicAdvisoryPrefix:
    keys: frozenset[OffloadKey]


@dataclass(frozen=True, slots=True)
class _EicAdmissionMiss:
    key: OffloadKey
    first: OffloadKey
    last: OffloadKey


@dataclass(slots=True)
class _EicAdmissionAnswers:
    """One foreground query can consume a complete advisory RPC result."""

    owner: object
    expires_at: float
    batch: tuple[list[OffloadKey], list[bool]] | None

    def take(self, owner: object, keys: list[OffloadKey]) -> list[bool] | None:
        batch, self.batch = self.batch, None
        if (
            batch is not None
            and owner is self.owner
            and time.monotonic() < self.expires_at
            and keys == batch[0]
        ):
            return batch[1]
        return None


class _EicLookup(AsyncLookupManager):
    def __init__(self, tier: EicTierManager, max_outstanding_keys: int):
        self._tier = tier
        super().__init__(
            tier_type=tier.tier_type,
            max_outstanding_keys=max_outstanding_keys,
            context_independent=not tier._read_recompute_tokens_per_second,
            step_consistent=bool(tier._read_recompute_tokens_per_second),
            max_prefetch_probes=2 if tier.admission_promotion_enabled else 1,
        )

    def on_capacity_rejected(self, req_context: ReqContext) -> bool | None:
        tier = self._tier
        now = time.monotonic()
        wait = req_context.get_state(_EicLookupQuotaWait)
        if wait is None:
            seconds = tier._read_timeout_ms / 1_000 or 60.0
            wait = _EicLookupQuotaWait(now + seconds)
            req_context.set_state(wait)
            if tier._edge_stats is not None:
                tier._edge_stats.increase_counter(
                    _LOOKUP_REJECT, labelvalues=("key_capacity",)
                )
        if now < wait.deadline:
            return None
        if not wait.expired:
            wait.expired = True
            if tier._edge_stats is not None:
                tier._edge_stats.increase_counter(
                    _LOOKUP_REJECT, labelvalues=("key_capacity_timeout",)
                )
        # Abandon the lookup for this request only. Shared entries still
        # receive their backend verdict and can serve other requests.
        return False

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        tier = self._tier
        span = req_context.stage_span
        params = req_context.kv_transfer_params if tier._pd_stage_timing else None
        transfer_id = params.get("transfer_id") if params else None
        length = req_context.prompt_tokens
        if tier._read_recompute_tokens_per_second and length is not None:
            pages = len(keys)
            reusable = 128 * pages
            probe = req_context.get_state(_EicSuffixProbe)
            discovery = probe is not None and pages == 1 and keys[0] == probe.key
            verified_head = (
                probe
                if probe is not None
                and probe.found is True
                and probe.local_tokens == req_context.local_cache_hit_tokens
                and req_context.get_offload_key_position(keys[0])
                == probe.position + 128
                else None
            )
            if discovery:
                # A single existence probe may unlock a much longer suffix.
                # Charge one page to discovery; read admission still uses
                # the actual verified span rather than this potential reuse.
                assert probe is not None
                reusable = max(reusable, length - probe.position + 127)
            elif verified_head is not None:
                reusable += 128
            _, budget = tier._read_budgets_seconds(
                pages, reusable, pages * tier._staging_stride
            )
            if not budget:
                if _PROMOTION_PROBE_CAPABLE:
                    tier._record_promotion_probe(
                        req_context, "foreground", "read_budget", pages
                    )
                return [False] * len(keys)
            # Both paths run on this lookup worker. Reuse only the original
            # request's first matching batch. Never publish a second promotion
            # for it. The regular transfer still checks the actual page data.
            advisory = req_context.get_state(_EicAdmissionAnswers)
            if advisory is not None:
                answers = advisory.take(tier._admission_owner, keys)
                if (
                    answers is not None
                    and probe is None
                    and not req_context.local_cache_hit_tokens
                    and not req_context.request_finished
                ):
                    if _PROMOTION_PROBE_CAPABLE:
                        tier._record_promotion_probe(
                            req_context,
                            "foreground",
                            "reused_admission",
                            pages,
                            answers.index(False) if False in answers else pages,
                        )
                    return answers
            # The worker owns the probe budget. The resulting hits remain
            # usable when the scheduler observes them after a model step.
            early = tier._foreground_early_enabled and (
                not tier._early_prompt_limit or length <= tier._early_prompt_limit
            )
            started_ns = time.monotonic_ns() if transfer_id else 0
            if span is not None:
                span.mark_first(RequestStage.EIC_LOOKUP_START)
            hits = tier.exists(keys, time.monotonic() + budget, retry_transient=early)
            if span is not None:
                span.mark(RequestStage.EIC_LOOKUP_DONE)
            complete_ns = time.monotonic_ns() if transfer_id else 0
            if early and not discovery:
                assert tier._early_promotions is not None
                by_end = {
                    position: (key, hit)
                    for key, hit in zip(keys, hits, strict=True)
                    if get_offload_group_idx(key) in tier._canonical_groups
                    and (position := req_context.get_offload_key_position(key))
                    is not None
                }
                ready = []
                if by_end:
                    begin = min(by_end)
                    if (
                        verified_head is not None
                        and verified_head.position + 128 == begin
                    ):
                        # The first page came from the earlier discovery RPC.
                        # Include it so the scheduler can restore a prefix.
                        ready.append(verified_head.key)
                    for end in range(begin, begin + 128 * len(by_end), 128):
                        match = by_end.get(end)
                        if match is None or not match[1]:
                            break
                        ready.append(match[0])
                if ready and (
                    probe is None or (len(ready) > 1 and ready[0] == probe.key)
                ):
                    # A full queue leaves the probe result for foreground lookup.
                    try:
                        tier._early_promotions.put_nowait((req_context, ready))
                    except Full:
                        if _PROMOTION_PROBE_CAPABLE:
                            tier._record_promotion_probe(
                                req_context,
                                "foreground",
                                "promotion_queue_full",
                                pages,
                                len(ready),
                            )
                    else:
                        if _PROMOTION_PROBE_CAPABLE:
                            tier._record_promotion_probe(
                                req_context, "foreground", "queued", pages, len(ready)
                            )
                elif _PROMOTION_PROBE_CAPABLE:
                    tier._record_promotion_probe(
                        req_context,
                        "foreground",
                        "no_contiguous_prefix",
                        pages,
                        len(ready),
                    )
            elif _PROMOTION_PROBE_CAPABLE:
                tier._record_promotion_probe(
                    req_context,
                    "foreground",
                    "discovery"
                    if discovery
                    else "early_promotion_disabled_or_above_limit",
                    pages,
                )
            if tier._allow_dp_schedule_wait and tier._read_receipts:
                logger.info(
                    "EIC lookup request=%s keys=%d hits=%d",
                    req_context.req_id,
                    len(keys),
                    sum(hits),
                )
        else:
            started_ns = time.monotonic_ns() if transfer_id else 0
            if span is not None:
                span.mark_first(RequestStage.EIC_LOOKUP_START)
            hits = tier.exists(keys)
            if span is not None:
                span.mark(RequestStage.EIC_LOOKUP_DONE)
            complete_ns = time.monotonic_ns() if transfer_id else 0
        if transfer_id:
            logger.info(
                "EIC lookup timing %s",
                json.dumps(
                    {
                        "engine_id": tier._engine_id,
                        "transfer_id": transfer_id,
                        "lookup_start_ns": started_ns,
                        "lookup_done_ns": complete_ns,
                        "keys": len(keys),
                        "hits": sum(hits),
                    },
                    separators=(",", ":"),
                ),
            )
        return hits


class EicTierManager(SecondaryTierManager):
    """Store complete host chunks under an engine-independent content key.

    Each chunk includes the layout supplied by the primary tier. An object
    is written in one SDK call so there is no separately published manifest.
    Bound the size of registered Host memory independently of the host cache.
    The primary tier owns slot lifetime until a terminal JobResult.
    """

    medium: ClassVar[Medium] = Medium.STORAGE
    tolerates_off_thread_polling: ClassVar[bool] = True

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        endpoint: str,
        instance: str,
        namespace: str,
        domain: str,
        model_digest: str,
        layout_digest: str,
        flags_file: str,
        log_dir: str,
        ttl_seconds: int,
        batch_chunks: int = 8,
        max_queued_jobs: int = 64,
        max_store_pages_per_job: int = 0,
        cuda_id: int = 0,
        deduplicate_replicated_groups: bool = False,
        backpressure_detector: BackpressureDetector | None = None,
        read_lanes: int = 0,
        read_timeout_ms: int = 0,
        read_recompute_tokens_per_second: int = 0,
        read_min_prompt_tokens: int = 0,
        write_timeout_ms: int = 0,
        max_lookup_keys: int = 32768,
        store_min_prompt_tokens: int = 0,
        atomic_page_publish: bool = False,
        canonical_replicated_pages: bool = False,
        host_byte_budget_bytes: int = 0,
        host_byte_budget_name: str = "",
        protocol_version: str = "legacy",
        checksum_mode: str = "none",
        lookup_batch_keys: int = 1024,
        max_pending_reads: int | None = None,
        rank_local_host_budget: bool = False,
    ) -> None:
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, backpressure_detector
        )
        self.locality = Locality.REMOTE
        if not re.fullmatch(r"[a-z0-9-]{1,48}", domain) or not all(
            re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in (model_digest, layout_digest)
        ):
            raise ValueError("EIC requires a bounded domain and model/layout digests")
        direct_pages = protocol_version == "v5"
        max_batch = 256 if direct_pages else 64
        max_lanes = 8 if direct_pages else 2
        if not 0 < ttl_seconds <= 259200 or not 0 < batch_chunks <= max_batch:
            raise ValueError("Invalid EIC TTL or batch size")
        if max_queued_jobs <= 0 or max_lookup_keys <= 0:
            raise ValueError("Invalid EIC queue capacity")
        if not 0 <= max_store_pages_per_job <= max_batch or (
            max_store_pages_per_job and not atomic_page_publish
        ):
            raise ValueError(
                f"EIC store page caps require atomic pages (limit {max_batch})"
            )
        if min(store_min_prompt_tokens, read_min_prompt_tokens) < 0:
            raise ValueError("EIC minimum prompt lengths must be non-negative")
        if host_byte_budget_bytes < 0:
            raise ValueError("EIC host byte budget must be non-negative")
        if rank_local_host_budget and (
            not direct_pages
            or offloading_spec.config.parallel.data_parallel_size <= 1
            or not host_byte_budget_bytes
            or host_byte_budget_name
        ):
            raise ValueError("A rank-local byte budget requires DP and EIC v5")
        if not 0 <= read_lanes <= max_lanes:
            raise ValueError(f"EIC read_lanes must be between 0 and {max_lanes}")
        if max_pending_reads is not None and not (
            direct_pages and 0 < read_lanes <= max_pending_reads <= max_queued_jobs
        ):
            raise ValueError(
                "EIC max_pending_reads requires v5 and "
                "0 < read_lanes <= max_pending_reads <= max_queued_jobs"
            )
        if not 1 <= lookup_batch_keys <= 4096:
            raise ValueError("EIC lookup_batch_keys must be between 1 and 4096")
        if not all(0 <= ms <= 60_000 for ms in (read_timeout_ms, write_timeout_ms)):
            raise ValueError("Invalid EIC SDK timeout")
        if read_recompute_tokens_per_second < 0 or (
            read_recompute_tokens_per_second and not atomic_page_publish
        ):
            raise ValueError(
                "Adaptive EIC reads require atomic pages and a positive rate"
            )
        if canonical_replicated_pages and not atomic_page_publish:
            raise ValueError("Canonical EIC replication requires atomic pages")
        if protocol_version not in ("legacy", "v5"):
            raise ValueError("Unknown EIC protocol version")
        self._direct_pages = direct_pages
        if checksum_mode not in ("none", "crc32c") or (
            checksum_mode != "none" and not self._direct_pages
        ):
            raise ValueError("EIC CRC32C diagnostics require v5 pages")
        self._crc32c = None
        if checksum_mode == "crc32c":
            import google_crc32c

            if google_crc32c.implementation != "c":
                raise ValueError("EIC CRC32C diagnostics require the C implementation")
            self._crc32c = google_crc32c.value
        if primary_kv_view.nbytes % self.block_size_bytes:
            raise ValueError("EIC primary region is not aligned to a whole chunk")

        if offloading_spec.blocks_per_chunk != 1:
            raise ValueError("EIC direct layout requires one GPU block per chunk")
        config = offloading_spec.config
        self._engine_id = config.engine_id
        self._edge_stats = OffloadingConnectorStats() if edge_counters() else None
        if self._edge_stats is not None:
            for reason in ("key_capacity", "key_capacity_timeout"):
                self._edge_stats.increase_counter(_LOOKUP_REJECT, 0, (reason,))
            for decision in ("continue", "retire"):
                self._edge_stats.increase_counter(
                    _READ_PROGRESS_DECISION, 0, (decision,)
                )
            for reason in ("write_suspended", "queue_full", "host_byte_budget"):
                self._edge_stats.increase_counter(_STORE_SKIPPED, 0, (reason,))
            self._edge_stats.increase_counter(_SUFFIX_AFTER_LOCAL_HIT, 0)
            self._edge_stats.increase_counter(_WIRE_PAGES_DISCARDED, 0)
            self._edge_stats.set_gauge(_TRANSPORT_RESERVED, 0)
        self._edge_reserved_bytes = 0
        self._write_receipts = legacy_trace_enabled(
            os.getenv("EIC_WRITE_RECEIPTS") == "1"
        )
        self._read_receipts = legacy_trace_enabled(
            os.getenv("EIC_READ_RECEIPTS") == "1"
        )
        self._pd_stage_timing = legacy_trace_enabled(
            os.getenv("DSV41_PD_STAGE_TIMING") == "1"
        )
        self._stalled_write: int | None = None
        self._write_resume_at = 0.0
        self._write_probe: int | None = None
        self._deduplicate = deduplicate_replicated_groups
        self._ranks = config.parallel.world_size
        self._host_rank_count = 1 if config.packed_pcp_single_copy_host else self._ranks
        self._bytes_per_rank = config.worker_kv_bytes_per_block
        self._local_ranges = dict(config.packed_group_byte_ranges)
        self._canonical_groups = frozenset(
            config.packed_pcp_replicated_groups if canonical_replicated_pages else ()
        )
        if canonical_replicated_pages and not self._canonical_groups:
            logger.warning("No certified EIC replica groups; using full-rank EIC pages")
        self._group_ranges = {
            group: tuple(
                (
                    rank * config.worker_kv_bytes_per_block + begin,
                    rank * config.worker_kv_bytes_per_block + end,
                )
                for rank in range(self._host_rank_count)
                for begin, end in spans
            )
            for group, spans in config.packed_group_byte_ranges
        }
        active_groups = {group.group_id for group in offloading_spec.config.groups}
        if self._group_ranges.keys() != active_groups:
            raise ValueError("EIC ranges must cover each offloaded cache group")
        if (
            config.packed_pcp_single_copy_host
            and active_groups != self._canonical_groups
        ):
            raise ValueError("Every single-copy Host L2 group must be certified")
        self._page_ranges = {
            group: self._local_ranges[group]
            if group in self._canonical_groups
            else spans
            for group, spans in self._group_ranges.items()
        }
        for spans in self._group_ranges.values():
            prior_end = 0
            for begin, end in spans:
                if not prior_end <= begin < end <= self.block_size_bytes:
                    raise ValueError("EIC byte ranges overlap or exceed a primary slot")
                prior_end = end
            if not spans:
                raise ValueError("EIC cache group cannot have an empty payload")
        self._page_layout: EicPageLayout | None = None
        if self._direct_pages and not _is_certified_direct_page_group(
            active_groups, self._canonical_groups
        ):
            raise ValueError("EIC v5 requires one certified canonical page group")
        if atomic_page_publish:
            if (
                self._deduplicate
                or (
                    config.cache.tokens_per_hash != 128
                    and not (
                        self._direct_pages
                        and config.mixed_page_plan
                        and config.cache.tokens_per_hash == 64
                    )
                )
                or any(group.tokens_per_block != 128 for group in config.groups)
            ):
                raise ValueError("Atomic EIC pages require full-rank 128-token groups")
            self._page_layout = EicPageLayout(self._page_ranges)
            overhead = (
                (4 if self._crc32c else 0) if self._direct_pages else _COMMIT_BYTES
            )
            self._staging_stride = self._page_layout.payload_bytes + overhead
            if self._read_receipts:
                logger.info(
                    "EIC read layout payload_offsets=%s physical_spans=%s copies=%s",
                    self._page_layout.offsets,
                    self._page_ranges,
                    {
                        group: self._host_rank_count
                        if group in self._canonical_groups
                        else 1
                        for group in self._page_layout.groups
                    },
                )
        else:
            self._staging_stride = _CHECKSUM_BYTES + max(
                sum(end - begin for begin, end in spans)
                for spans in self._group_ranges.values()
            )

        # Native config describes the ordered groups, dtype and layout geometry.
        # Exclude worker-pool names and engine epochs; include the model weight
        # and task-verified format digests to fence incompatible representations.
        mapper = FileMapper.from_offloading_spec(
            "", offloading_spec, blocks_per_file=offloading_spec.blocks_per_chunk
        )
        identity = {
            "format": mapper.get_run_config(),
            "model_digest": model_digest,
            "layout_digest": layout_digest,
            "chunk_bytes": self.block_size_bytes,
            "group_ranges": self._group_ranges,
        }
        if self._deduplicate:
            identity["replica_dedup"] = True
        if self._canonical_groups:
            assert self._page_layout is not None
            identity.update(
                canonical_replica_groups=sorted(self._canonical_groups),
                chunk_bytes=self._page_layout.payload_bytes,
                group_ranges=self._page_ranges,
            )
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        version = "v3" if self._page_layout is not None else "v2"
        if self._canonical_groups:
            version = "v4"
        self._prefix = f"vllm-eic-{version}:{domain}:{digest}:"
        if self._direct_pages:
            # The page contains only certified rank-local source bytes. Its
            # identity does not depend on the number of copies in Host L2.
            direct_format = (
                model_digest,
                layout_digest,
                checksum_mode,
                config.model.dtype,
                config.cache.tokens_per_hash,
                tuple(
                    (
                        group.group_id,
                        group.layer_names,
                        self._page_ranges[group.group_id],
                    )
                    for group in config.groups
                ),
            )
            if config.mixed_page_plan:
                direct_format += ("dsv41-mxfp4-128x64-v1",)
                logger.info(
                    "EIC MXFP4 mixed page: hash=%d payload=%d plan=%s",
                    config.cache.tokens_per_hash,
                    self._page_layout.payload_bytes,
                    config.mixed_page_plan,
                )
            digest = hashlib.sha256(json.dumps(direct_format).encode()).hexdigest()
            self._prefix = f"v5:{domain}:{digest}:"
        self._host_budget: HostByteBudget | RankByteBudget | None = None
        if rank_local_host_budget:
            self._host_budget = RankByteBudget(host_byte_budget_bytes)
        elif host_byte_budget_bytes:
            if offloading_spec.extra_config.get("host_l2_cache_enabled") is False:
                self._host_budget = RankByteBudget(
                    host_byte_budget_bytes, owner_serialized=True
                )
            else:
                self._host_budget = HostByteBudget(
                    host_byte_budget_name or domain,
                    host_byte_budget_bytes,
                )
        self._data = primary_kv_view.cast("B")
        self._batch_chunks = batch_chunks
        self._lookup_batch_keys = lookup_batch_keys if direct_pages else batch_chunks
        self._max_queued_jobs = max_queued_jobs
        self._max_store_pages_per_job = max_store_pages_per_job
        self._store_min_prompt_tokens = store_min_prompt_tokens
        self._namespace = namespace
        self._ttl_seconds = ttl_seconds

        import eic as sdk

        if sdk.__version__ != "1.7.3":
            raise ValueError("EIC secondary tier requires EIC SDK 1.7.3")
        self._sdk = sdk
        self._read_timeout_ms = read_timeout_ms
        self._read_recompute_tokens_per_second = read_recompute_tokens_per_second
        self._read_min_prompt_tokens = read_min_prompt_tokens
        self._write_timeout_ms = write_timeout_ms
        self._read_lane_count = read_lanes
        self._max_pending_reads = (
            read_lanes if max_pending_reads is None else max_pending_reads
        )
        self._observed_read_rate = float(_READ_BYTES_PER_SECOND)
        self._read_ema_initialized = False
        self._allow_dp_schedule_wait = (
            self._direct_pages
            and self._ranks == 1
            and config.parallel.data_parallel_size > 1
            and read_recompute_tokens_per_second > 0
        )
        self._resources = ExitStack()
        self._resources.callback(self._data.release)
        option = sdk.InitOption()
        option.transport_type = sdk.TransportType.TRANSPORT_RDMA
        option.flag_file = flags_file
        option.log_dir = log_dir
        option.log_level = sdk.LogLevel(2)
        endpoint = endpoint.removeprefix("eic://")

        def open_client() -> _EicClient:
            storage = sdk.Client()
            if storage.init(instance, endpoint, option) != int(sdk.StatusCode.SUCCESS):
                storage.deinit()
                raise RuntimeError("EIC client initialization failed")
            self._resources.callback(self._deinit, storage)
            return _EicClient(storage)

        self._staging_pitch = self._staging_stride
        if self._direct_pages:
            self._staging_pitch = (
                (self._staging_stride + _STAGING_ALIGNMENT - 1)
                // _STAGING_ALIGNMENT
                * _STAGING_ALIGNMENT
            )

        # Single-copy PCP already pins the GPU-facing primary region in the
        # workers. The SDK pins CPU staging for RDMA during registration.
        # Avoid acquiring a CUDA context in the scheduler just to pin staging.
        host_rdma_staging = (
            self._direct_pages
            and config.packed_pcp_single_copy_host
            and config.parallel.pcp_size > 1
        )

        def open_lane() -> _EicLane:
            client = open_client()
            staging_bytes = batch_chunks * self._staging_pitch
            if self._direct_pages:
                backing = torch.empty(
                    staging_bytes + _STAGING_ALIGNMENT - 1,
                    dtype=torch.uint8,
                    pin_memory=not host_rdma_staging,
                )
                offset = -backing.data_ptr() % _STAGING_ALIGNMENT
                staging = backing.narrow(0, offset, staging_bytes)
            else:
                staging = torch.empty(staging_bytes, dtype=torch.uint8, pin_memory=True)
            view = memoryview(staging.numpy()).cast("B")
            self._resources.callback(view.release)
            registered = sdk.IOBuffers()
            registered.append(staging.data_ptr(), view.nbytes, True)
            memory_info = sdk.MemoryInfo()
            if host_rdma_staging:
                memory_info.type = sdk.MemoryType.MEMORY_DEFAULT
            else:
                memory_info.type = sdk.MemoryType.MEMORY_CUDA
                memory_info.cuda_id = cuda_id
            if client.storage.register_memory(registered, memory_info) is not True:
                raise RuntimeError("EIC staging registration failed")
            self._resources.callback(client.storage.unregister_memory, registered)
            return _EicLane(client, staging, view)

        try:
            self._write_lane = open_lane()
            self._read_lanes: SimpleQueue[_EicLane] = SimpleQueue()
            for _ in range(read_lanes):
                self._read_lanes.put(open_lane())
            self._lookup_client = (
                open_client() if read_lanes else self._write_lane.client
            )
        except BaseException:
            try:
                self._resources.close()
            finally:
                if self._host_budget is not None:
                    self._host_budget.close()
            raise

        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="eic_write"
        )
        self._read_executor = (
            ThreadPoolExecutor(max_workers=read_lanes, thread_name_prefix="eic_read")
            if read_lanes
            else self._write_executor
        )
        self._read_admission_lock = threading.Lock()
        self._read_borrow_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="eic_read_borrow")
            if read_lanes == 2
            and self._page_layout is not None
            and not direct_pages
            and os.getenv("EIC_V4_BORROW_READ_LANE") == "1"
            else None
        )
        self._read_batch_executor = (
            ThreadPoolExecutor(
                max_workers=read_lanes, thread_name_prefix="eic_read_batch"
            )
            if direct_pages and read_lanes > 1
            else None
        )
        self._pending: dict[
            int, tuple[TransferJob, Future[JobResult], float | None]
        ] = {}
        # An invalidated read keeps its staging lane and Host slots until the
        # worker can no longer touch them.
        self._retired_reads: dict[int, tuple[Future[JobResult], threading.Event]] = {}
        self._read_progress: dict[int, _EicReadProgress] = {}
        self._budget_leases: dict[int, HostByteLease | RankByteLease] = {}
        self._rejected: list[tuple[TransferJob, JobResult]] = []
        self._pending_reads = 0
        self._borrowed_read_lanes = 0
        self._read_deadlines: dict[str, float] = {}
        early_limit = os.getenv("EIC_EARLY_PROMOTE_MAX_PROMPT_TOKENS")
        self._early_prompt_limit = int(early_limit) if early_limit is not None else 0
        self._foreground_early_enabled = bool(
            direct_pages
            and early_limit is not None
            and self._early_prompt_limit >= 0
            and read_lanes
        )
        self.admission_promotion_enabled = bool(
            direct_pages
            and min(read_lanes, self._max_pending_reads) > 1
            and os.getenv("EIC_ADMISSION_PROMOTION") == "1"
        )
        self.reclaim_idle_for_admission = (
            self.admission_promotion_enabled
            and os.getenv("EIC_ADMISSION_RECLAIM_IDLE") == "1"
        )
        self._early_promotions: Queue[tuple[ReqContext, list[OffloadKey]]] | None = (
            Queue(maxsize=max(16, 2 * read_lanes))
            if self._foreground_early_enabled or self.admission_promotion_enabled
            else None
        )
        self._admission_owner = object()
        self._lookup = _EicLookup(self, max_lookup_keys)
        group_layout = tuple(
            (
                group.group_id,
                group.layer_names,
                self._local_ranges[group.group_id],
            )
            for group in config.groups
        )
        logger.info(
            "EIC packed groups (group_id, layer_names, rank_local_ranges): %s",
            group_layout,
        )
        logger.info(
            "EIC Host RDMA: slots=%d stride=%d read_lanes=%d write_lanes=1 "
            "registered_bytes=%d read_timeout_ms=%d write_timeout_ms=%d",
            self._data.nbytes // self.block_size_bytes,
            self.block_size_bytes,
            read_lanes,
            (1 + read_lanes) * batch_chunks * self._staging_pitch,
            read_timeout_ms,
            write_timeout_ms,
        )

    def _deinit(self, storage: Any) -> None:
        if storage.deinit() != int(self._sdk.StatusCode.SUCCESS):
            raise RuntimeError("EIC deinitialization failed")

    def _storage_key(self, key: OffloadKey, replica: bool) -> str:
        suffix = (":r" if replica else ":f") if self._deduplicate else ""
        return self._prefix + key.hex() + suffix

    def _key_vector(self, names: Iterable[str]):
        return self._sdk.StringVector(names)

    def _keys(self, keys: Iterable[OffloadKey], replicas: Iterable[bool]):
        return self._key_vector(
            self._storage_key(key, replica)
            for key, replica in zip(keys, replicas, strict=True)
        )

    def _commit_key(self, token_hash: bytes) -> str:
        return f"{self._prefix}commit:{token_hash.hex()}"

    def _page_key(self, token_hash: bytes) -> str:
        if self._direct_pages:
            return self._prefix + token_hash.hex()
        return self._commit_key(token_hash)

    def _page_data_key(self, digest: bytes) -> str:
        return f"{self._prefix}page:{digest.hex()}"

    def _outcomes(
        self, status, entries: list, count: int, *, missing_ok: bool, retryable=()
    ) -> list[bool]:
        code = self._sdk.StatusCode
        success = code.SUCCESS
        allowed = (code.SUCCESS, code.PARTIAL_FAILED, code.KEY_NOT_EXIST)
        item_failures = (code.KEY_NOT_EXIST, *retryable)
        partial_batch = (
            missing_ok
            and status == code.FAILED
            and any(item in item_failures for item in entries)
            and all(item == success or item in item_failures for item in entries)
        )
        if len(entries) != count or (status not in allowed and not partial_batch):
            status_counts = Counter(getattr(item, "name", item) for item in entries)
            raise RuntimeError(
                f"EIC batch error {status}, outcomes={len(entries)}/{count}, "
                f"per-key statuses={dict(status_counts)}"
            )
        return [item == success for item in entries]

    @staticmethod
    def _deadline(timeout_ms: int) -> float | None:
        return time.monotonic() + timeout_ms / 1000 if timeout_ms else None

    @staticmethod
    def _remaining_ms(deadline: float | None) -> int | None:
        if deadline is None:
            return None
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise TimeoutError("EIC job exceeded its deadline")
        return remaining

    def _exist_batch(
        self,
        keys: list[OffloadKey],
        client: _EicClient,
        deadline: float | None,
        *,
        replica: bool,
    ) -> list[bool]:
        return self._exist_names(
            [self._storage_key(key, replica) for key in keys], client, deadline
        )

    def _exist_names(
        self,
        names: Collection[str],
        client: _EicClient,
        deadline: float | None,
        *,
        retry_transient: bool = False,
        confirmed_absent: set[str] | None = None,
    ) -> list[bool]:
        if not names:
            return []
        option = self._sdk.ExistOption()
        option.ns = self._namespace
        retryable = self._retryable_status_codes() if retry_transient else ()
        with client.lock:
            timeout = self._remaining_ms(deadline)
            if timeout is not None:
                option.timeout_ms = (
                    3 * timeout // 4 if retryable and timeout >= 20 else timeout
                )
            status, result = client.storage.mexist(self._key_vector(names), option)
            # The binding materializes a Python list on each property read.
            # Keep the same reply for validation, misses and retry selection.
            entries = result.status_codes
            hits = self._outcomes(
                status, entries, len(names), missing_ok=True, retryable=retryable
            )
            if confirmed_absent is not None:
                assert not retry_transient
                self._remaining_ms(deadline)
                if not all(hits):
                    missing = self._sdk.StatusCode.KEY_NOT_EXIST
                    confirmed_absent.update(
                        name
                        for name, item in zip(names, entries, strict=True)
                        if item == missing
                    )
            if not retryable or all(hits):
                return hits
            retry_indices = [i for i, item in enumerate(entries) if item in retryable]
            if not retry_indices:
                return hits
            try:
                remaining = self._remaining_ms(deadline)
                if remaining is not None:
                    option.timeout_ms = remaining
                names = tuple(names)
                status, result = client.storage.mexist(
                    self._key_vector(names[i] for i in retry_indices), option
                )
                recovered = self._outcomes(
                    status,
                    result.status_codes,
                    len(retry_indices),
                    missing_ok=True,
                    retryable=retryable,
                )
            except (TimeoutError, RuntimeError) as exc:
                logger.warning("EIC v5 existence retry failed: %s", exc)
                return hits
        for i, found in zip(retry_indices, recovered, strict=True):
            hits[i] = found
        logger.info(
            "EIC v5 existence retry recovered %d/%d keys",
            sum(recovered),
            len(recovered),
        )
        return hits

    def _read_modes(
        self, keys: list[OffloadKey], client: _EicClient, deadline: float | None
    ) -> list[bool | None]:
        """True uses the replica object, False the full object, None is absent."""
        if not self._deduplicate:
            hits = self._exist_batch(keys, client, deadline, replica=False)
            return [False if found else None for found in hits]
        replica = self._exist_batch(keys, client, deadline, replica=True)
        remaining = [key for key, found in zip(keys, replica, strict=True) if not found]
        full = iter(self._exist_batch(remaining, client, deadline, replica=False))
        return [True if found else False if next(full) else None for found in replica]

    def exists(
        self,
        keys: list[OffloadKey],
        deadline: float | None = None,
        *,
        retry_transient: bool = False,
    ) -> list[bool]:
        if deadline is None:
            deadline = self._deadline(self._read_timeout_ms)
        if self._page_layout is not None:
            return self._pages_exist(keys, deadline, retry_transient=retry_transient)
        found = []
        try:
            for start in range(0, len(keys), self._batch_chunks):
                modes = self._read_modes(
                    keys[start : start + self._batch_chunks],
                    self._lookup_client,
                    deadline,
                )
                found.extend(mode is not None for mode in modes)
        except Exception as exc:
            logger.warning("EIC probe failed; falling back to recomputation: %s", exc)
            found.extend([False] * (len(keys) - len(found)))
        return found

    def _pages_exist(
        self,
        keys: list[OffloadKey],
        deadline: float | None,
        *,
        retry_transient: bool = False,
        confirmed_absent: set[str] | None = None,
    ) -> list[bool]:
        names = [self._page_key(get_offload_block_hash(key)) for key in keys]
        unique = list(dict.fromkeys(names))
        results: dict[str, bool] = {}
        try:
            for batch in batched(unique, self._lookup_batch_keys):
                hits = self._exist_names(
                    batch,
                    self._lookup_client,
                    deadline,
                    retry_transient=retry_transient,
                    confirmed_absent=confirmed_absent,
                )
                results.update(zip(batch, hits, strict=True))
        except Exception as exc:
            logger.warning("EIC page probe failed: %s", exc)
        return [results.get(name, False) for name in names]

    def _can_store_replica(self, key: OffloadKey, chunk: int) -> bool:
        if not self._deduplicate or self._ranks < 2:
            return False
        offset = chunk * self.block_size_bytes
        spans = self._local_ranges[get_offload_group_idx(key)]
        for begin, end in spans:
            source = self._data[offset + begin : offset + end]
            for rank in range(1, self._ranks):
                start = offset + rank * self._bytes_per_rank
                if self._data[start + begin : start + end] != source:
                    return False
        return True

    def _copy_batch(
        self,
        lane: _EicLane,
        keys: list[OffloadKey],
        chunk_ids: list[int],
        deadline: float | None,
        *,
        load: bool,
    ) -> list[int]:
        if load and self._deduplicate:
            modes = self._read_modes(keys, lane.client, deadline)
        elif load:
            modes = [False] * len(keys)
        else:
            modes = [
                self._can_store_replica(key, chunk)
                for key, chunk in zip(keys, chunk_ids, strict=True)
            ]
        buffers = self._sdk.IOBuffers()
        view = lane.view
        active = []
        for i, (key, chunk, replica) in enumerate(
            zip(keys, chunk_ids, modes, strict=True)
        ):
            if replica is None:
                continue
            group = get_offload_group_idx(key)
            spans = self._local_ranges[group] if replica else self._group_ranges[group]
            start = i * self._staging_stride
            nbytes = sum(end - begin for begin, end in spans) + _CHECKSUM_BYTES
            header_end = start + _CHECKSUM_BYTES
            buffers.append(lane.staging.data_ptr() + start, nbytes, True)
            active.append((i, key, chunk, replica, spans, nbytes))
            if load:
                # A short or failed read cannot reuse the previous batch's digest.
                view[start:header_end] = _EMPTY_CHECKSUM
            else:
                self._copy_spans(view, spans, chunk, header_end, load=False)
                view[start:header_end] = _payload_checksum(
                    self._storage_key(key, replica), view[header_end : start + nbytes]
                )

        counts = [0] * len(keys)
        if not active:
            return counts
        vector = self._keys(
            (key for _, key, *_ in active),
            (replica for _, _, _, replica, *_ in active),
        )
        with lane.client.lock:
            timeout = self._remaining_ms(deadline)
            if load:
                option = self._sdk.GetOption()
                option.ns = self._namespace
                option.atomic_read = True
                if timeout is not None:
                    option.timeout_ms = timeout
                status, _, result = lane.client.storage.mget(vector, option, buffers)
            else:
                option = self._sdk.SetOption()
                option.ns = self._namespace
                option.atomic_write = True
                option.ttl_second = self._ttl_seconds
                if timeout is not None:
                    option.timeout_ms = timeout
                status, result = lane.client.storage.mset(vector, buffers, option)
        # The synchronous call owns its buffers until it returns, even if late.
        self._remaining_ms(deadline)
        successes = self._outcomes(
            status, result.status_codes, len(active), missing_ok=load
        )
        for success, (i, key, chunk, replica, spans, nbytes) in zip(
            successes, active, strict=True
        ):
            if not success:
                continue
            if load:
                start = i * self._staging_stride
                header_end = start + _CHECKSUM_BYTES
                expected = _payload_checksum(
                    self._storage_key(key, replica),
                    view[header_end : start + nbytes],
                )
                if view[start:header_end] != expected:
                    logger.warning(
                        "EIC payload integrity check failed for group %s",
                        get_offload_group_idx(key),
                    )
                    continue
                self._copy_spans(
                    view,
                    spans,
                    chunk,
                    header_end,
                    load=True,
                    copies=self._ranks if replica else 1,
                )
            counts[i] = nbytes
        return counts

    def _object_buffers(self, lane: _EicLane, rows: list[tuple[str, int, int]]):
        buffers = self._sdk.IOBuffers()
        base = lane.staging.data_ptr()
        for _, offset, length in rows:
            buffers.append(base + offset, length, True)
        return buffers

    def _transfer_objects(
        self,
        lane: _EicLane,
        rows: list[tuple[str, int, int]],
        deadline: float | None,
        *,
        load: bool,
        failures: dict[int, tuple[str, str]] | None = None,
    ) -> list[bool]:
        if not rows:
            return []
        vector = self._key_vector(name for name, _, _ in rows)
        buffers = self._object_buffers(lane, rows)
        with lane.client.lock:
            timeout = self._remaining_ms(deadline)
            if load:
                options = self._sdk.GetOption()
                options.ns = self._namespace
                options.atomic_read = True
                if timeout is not None:
                    options.timeout_ms = timeout
                status, _, outcome = lane.client.storage.mget(vector, options, buffers)
                if self._direct_pages:
                    return self._retry_direct_read(
                        lane, rows, deadline, status, outcome, failures=failures
                    )
            else:
                options = self._sdk.SetOption()
                options.ns = self._namespace
                options.atomic_write = True
                options.ttl_second = self._ttl_seconds
                if timeout is not None:
                    options.timeout_ms = timeout
                status, outcome = lane.client.storage.mset(vector, buffers, options)
        if not self._direct_pages:
            self._remaining_ms(deadline)
        return self._outcomes(status, outcome.status_codes, len(rows), missing_ok=load)

    def _retryable_status_codes(self) -> tuple:
        code = self._sdk.StatusCode
        return tuple(
            getattr(code, name)
            for name in (
                "CLIENT_INTERNAL_ERROR",
                "NETWORK_ERROR",
                "EIC_IO_BUSY",
                "TIMEOUT",
            )
            if hasattr(code, name)
        )

    def _retry_direct_read(
        self,
        lane: _EicLane,
        rows: list[tuple[str, int, int]],
        deadline,
        status,
        outcome,
        *,
        failures: dict[int, tuple[str, str]] | None = None,
    ) -> list[bool]:
        # The blocking SDK call has returned. Reuse only the staging spans
        # that got transient errors, under the original job and byte lease.
        retryable = self._retryable_status_codes()
        entries = outcome.status_codes
        if failures is not None:
            success = self._sdk.StatusCode.SUCCESS
            failures.update(
                (i, (str(status), str(code)))
                for i, code in enumerate(entries)
                if i < len(rows) and code != success
            )
        hits = self._outcomes(
            status, entries, len(rows), missing_ok=True, retryable=retryable
        )
        if all(hits) or not retryable:
            return hits
        retry_indices = [i for i, item in enumerate(entries) if item in retryable]
        if not retry_indices:
            return hits

        retry_rows = [rows[i] for i in retry_indices]
        vector = self._key_vector(name for name, _, _ in retry_rows)
        buffers = self._object_buffers(lane, retry_rows)
        options = self._sdk.GetOption()
        options.ns = self._namespace
        options.atomic_read = True
        try:
            remaining = self._remaining_ms(deadline)
            if remaining is not None:
                options.timeout_ms = remaining
            status, _, outcome = lane.client.storage.mget(vector, options, buffers)
            entries = outcome.status_codes
            recovered = self._outcomes(
                status, entries, len(retry_rows), missing_ok=True, retryable=retryable
            )
        except (TimeoutError, RuntimeError) as exc:
            logger.warning(
                "EIC v5 retry for %d read objects failed: %s", len(retry_rows), exc
            )
            return hits
        for i, code, hit in zip(retry_indices, entries, recovered, strict=True):
            hits[i] = hit
            if failures is not None:
                if hit:
                    failures.pop(i, None)
                else:
                    failures[i] = (str(status), str(code))
        if self._read_receipts or not all(recovered):
            logger.info(
                "EIC v5 retry recovered %d/%d read objects",
                sum(recovered),
                len(recovered),
            )
        return hits

    def _store_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        job_id: int,
    ) -> tuple[list[OffloadKey], int]:
        if self._direct_pages:
            return self._transfer_direct_page_batch(lane, pages, deadline, load=False)
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        rows: dict[str, tuple[str, int, int]] = {}
        commits = []
        for index, (token_hash, chunks) in enumerate(pages):
            if chunks.keys() != layout.offsets.keys():
                continue
            start = index * self._staging_stride
            payload = start + _COMMIT_BYTES
            for group, (_, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    payload + layout.offsets[group][0],
                    load=False,
                )
            digest = hashlib.sha256(
                view[payload : payload + layout.payload_bytes]
            ).digest()
            commit_key = self._commit_key(token_hash)
            view[start : start + _CHECKSUM_BYTES] = digest
            view[start + _CHECKSUM_BYTES : payload] = _payload_checksum(
                commit_key, view[start : start + _CHECKSUM_BYTES]
            )
            data_key = self._page_data_key(digest)
            rows.setdefault(data_key, (data_key, payload, layout.payload_bytes))
            commits.append((commit_key, start, chunks, data_key))

        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=data_submit objects=%d at=%.6f",
                self._engine_id,
                job_id,
                len(rows),
                time.monotonic(),
            )
        data_acks = self._transfer_objects(
            lane, list(rows.values()), deadline, load=False
        )
        accepted = dict(zip(rows, data_acks, strict=True))
        ready = [
            (name, start, chunks)
            for name, start, chunks, data_key in commits
            if accepted[data_key]
        ]
        markers = [(name, start, _COMMIT_BYTES) for name, start, _ in ready]
        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=data_ack_commit_submit "
                "acked=%d objects=%d at=%.6f",
                self._engine_id,
                job_id,
                sum(data_acks),
                len(markers),
                time.monotonic(),
            )
        marker_acks = self._transfer_objects(lane, markers, deadline, load=False)
        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=commit_ack acked=%d at=%.6f",
                self._engine_id,
                job_id,
                sum(marker_acks),
                time.monotonic(),
            )
        successful = [
            key
            for (_, _, chunks), acked in zip(ready, marker_acks, strict=True)
            if acked
            for key, _ in chunks.values()
        ]
        return successful, sum(data_acks) * layout.payload_bytes + sum(
            marker_acks
        ) * _COMMIT_BYTES

    def _load_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        observed_job: TransferJob | None = None,
    ) -> tuple[list[OffloadKey], int]:
        if self._direct_pages:
            return self._transfer_direct_page_batch(
                lane, pages, deadline, load=True, observed_job=observed_job
            )
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        markers = []
        for index, (token_hash, _) in enumerate(pages):
            start = index * self._staging_stride
            view[start : start + _COMMIT_BYTES] = bytes(_COMMIT_BYTES)
            markers.append((self._commit_key(token_hash), start, _COMMIT_BYTES))
        observe = observed_job is not None
        marker_start_ns = time.monotonic_ns() if observe else 0
        marker_hits = self._transfer_objects(lane, markers, deadline, load=True)
        marker_done_ns = time.monotonic_ns() if observe else 0
        offsets: dict[bytes, int] = {}
        ready = []
        for (name, start, _), (_, chunks), hit in zip(
            markers, pages, marker_hits, strict=True
        ):
            if not hit:
                continue
            digest_end = start + _CHECKSUM_BYTES
            payload = start + _COMMIT_BYTES
            ref = view[start:digest_end]
            if view[digest_end:payload] != _payload_checksum(name, ref):
                logger.warning("EIC commit record failed integrity check")
                continue
            digest = bytes(ref)
            offsets.setdefault(digest, payload)
            ready.append((digest, chunks))

        rows = [
            (self._page_data_key(digest), offset, layout.payload_bytes)
            for digest, offset in offsets.items()
        ]
        data_start_ns = time.monotonic_ns() if observe else 0
        data_hits = self._transfer_objects(lane, rows, deadline, load=True)
        data_done_ns = time.monotonic_ns() if observe else 0
        valid: set[bytes] = set()
        for (digest, payload), hit in zip(offsets.items(), data_hits, strict=True):
            if not hit:
                continue
            actual = hashlib.sha256(
                view[payload : payload + layout.payload_bytes]
            ).digest()
            if actual == digest:
                valid.add(digest)
            else:
                logger.warning("EIC complete page failed integrity check")
        copy_start_ns = time.monotonic_ns() if observe else 0
        successful = []
        for digest, chunks in ready:
            if digest not in valid:
                continue
            payload = offsets[digest]
            for group, (key, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    payload + layout.offsets[group][0],
                    load=True,
                    copies=(
                        self._host_rank_count if group in self._canonical_groups else 1
                    ),
                )
                successful.append(key)
        if observed_job is not None:
            copy_done_ns = time.monotonic_ns()
            context = observed_job.req_context
            params = context.kv_transfer_params or {}
            logger.info(
                "EIC read timing %s",
                json.dumps(
                    {
                        "engine_id": self._engine_id,
                        "job_id": observed_job.job_id,
                        "request_id": context.req_id,
                        "transfer_id": params.get("transfer_id"),
                        "marker_start_ns": marker_start_ns,
                        "marker_done_ns": marker_done_ns,
                        "data_start_ns": data_start_ns,
                        "data_done_ns": data_done_ns,
                        "copy_start_ns": copy_start_ns,
                        "copy_done_ns": copy_done_ns,
                        "data_objects": len(rows),
                        "valid_objects": len(valid),
                        "same_slot_pages": sum(
                            digest in valid
                            and chunks.keys() == layout.offsets.keys()
                            and len({slot for _, slot in chunks.values()}) == 1
                            for digest, chunks in ready
                        ),
                        "payload_bytes": layout.payload_bytes,
                    },
                    separators=(",", ":"),
                ),
            )
        return successful, sum(marker_hits) * _COMMIT_BYTES + sum(
            data_hits
        ) * layout.payload_bytes

    def _transfer_direct_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        load: bool,
        observed_job: TransferJob | None = None,
    ) -> tuple[list[OffloadKey], int]:
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        rows = []
        entries = []
        for token_hash, chunks in pages:
            if not load and chunks.keys() != layout.offsets.keys():
                continue
            start = len(rows) * self._staging_pitch
            rows.append((self._page_key(token_hash), start, self._staging_stride))
            entries.append(chunks)
            if load:
                continue
            for group, (_, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    start + layout.offsets[group][0],
                    load=False,
                )
            if self._crc32c is not None:
                end = start + layout.payload_bytes
                view[end : end + 4] = self._crc32c(bytes(view[start:end])).to_bytes(4)

        started = time.monotonic_ns() if observed_job is not None else 0
        failures: dict[int, tuple[str, str]] | None = (
            {} if observed_job is not None and load else None
        )
        try:
            hits = self._transfer_objects(
                lane, rows, deadline, load=load, failures=failures
            )
        except (RuntimeError, TimeoutError):
            if observed_job is not None and failures:
                self._log_first_read_failure(observed_job, pages, failures)
            raise
        fetched = time.monotonic_ns() if observed_job is not None else 0
        successful = []
        accepted = 0
        for index, ((_, start, _), chunks, hit) in enumerate(
            zip(rows, entries, hits, strict=True)
        ):
            if not hit:
                continue
            if load:
                if self._crc32c is not None:
                    end = start + layout.payload_bytes
                    if self._crc32c(bytes(view[start:end])) != int.from_bytes(
                        view[end : end + 4]
                    ):
                        logger.warning("EIC v5 page failed CRC32C verification")
                        if failures is not None:
                            failures[index] = ("SUCCESS", "CRC32C_MISMATCH")
                        continue
                for group, (_, slot) in chunks.items():
                    self._copy_spans(
                        view,
                        self._page_ranges[group],
                        slot,
                        start + layout.offsets[group][0],
                        load=True,
                        copies=self._host_rank_count,
                    )
            successful.extend(key for key, _ in chunks.values())
            accepted += 1

        if observed_job is not None:
            if failures:
                self._log_first_read_failure(observed_job, pages, failures)
            done = time.monotonic_ns()
            context = observed_job.req_context
            logger.info(
                "EIC read timing %s",
                json.dumps(
                    {
                        "protocol_version": "v5",
                        "engine_id": self._engine_id,
                        "job_id": observed_job.job_id,
                        "request_id": context.req_id,
                        "transfer_id": (context.kv_transfer_params or {}).get(
                            "transfer_id"
                        ),
                        "marker_start_ns": started,
                        "marker_done_ns": started,
                        "data_start_ns": started,
                        "data_done_ns": fetched,
                        "copy_start_ns": fetched,
                        "copy_done_ns": done,
                        "data_objects": len(rows),
                        "valid_objects": accepted,
                        "same_slot_pages": accepted,
                        "payload_bytes": layout.payload_bytes,
                    },
                    separators=(",", ":"),
                ),
            )
        return successful, sum(hits) * self._staging_stride

    @staticmethod
    def _log_first_read_failure(
        job: TransferJob,
        pages: list[tuple[bytes, EicPageChunks]],
        failures: dict[int, tuple[str, str]],
    ) -> None:
        context = job.req_context
        first = min(failures)
        token_hash, chunks = pages[first]
        positions = (
            position
            for key, _ in chunks.values()
            if (position := context.get_offload_key_position(key)) is not None
        )
        batch_status, item_status = failures[first]
        logger.info(
            "EIC v5 first failed page request=%s transfer=%s job=%d page=%s "
            "position=%s batch_index=%d batch_status=%s item_status=%s failed_pages=%d",
            context.req_id,
            (context.kv_transfer_params or {}).get("transfer_id"),
            job.job_id,
            token_hash.hex(),
            min(positions, default=None),
            first,
            batch_status,
            item_status,
            len(failures),
        )

    def _copy_spans(
        self,
        view: memoryview,
        spans: tuple[tuple[int, int], ...],
        chunk: int,
        stage_offset: int,
        *,
        load: bool,
        copies: int = 1,
    ) -> None:
        row_offset = chunk * self.block_size_bytes
        for rank in range(copies):
            primary_offset = row_offset + rank * self._bytes_per_rank
            cursor = stage_offset
            for start, end in spans:
                stage_end = cursor + end - start
                primary = slice(primary_offset + start, primary_offset + end)
                staging = slice(cursor, stage_end)
                if load:
                    self._data[primary] = view[staging]
                else:
                    view[staging] = self._data[primary]
                cursor = stage_end

    def _transfer(
        self,
        job: TransferJob,
        deadline: float | None,
        *,
        load: bool,
        progress: _EicReadProgress | None = None,
    ) -> JobResult:
        pooled = load and self._read_lane_count > 0
        if pooled and (self._read_borrow_executor or self._read_batch_executor):
            started = time.monotonic_ns() if self._read_receipts else 0
            try:
                remaining = self._remaining_ms(deadline)
                lane = self._read_lanes.get(
                    timeout=None if remaining is None else remaining / 1_000
                )
            except (Empty, TimeoutError):
                return JobResult(job_id=job.job_id, success=False)
            if self._read_receipts:
                logger.info(
                    "EIC v4 read lane acquired job=%d wait_ns=%d",
                    job.job_id,
                    time.monotonic_ns() - started,
                )
        else:
            lane = self._read_lanes.get_nowait() if pooled else self._write_lane
        try:
            return self._transfer_on_lane(
                job, lane, deadline, load=load, progress=progress
            )
        finally:
            if pooled:
                self._read_lanes.put(lane)

    def _borrow_read_lane(self) -> _EicLane | None:
        if not (self._read_borrow_executor or self._read_batch_executor):
            return None
        with self._read_admission_lock:
            # Reserve one lane per admitted job even before its worker runs.
            if self._pending_reads + self._borrowed_read_lanes >= self._read_lane_count:
                return None
            try:
                lane = self._read_lanes.get_nowait()
            except Empty:
                return None
            self._borrowed_read_lanes += 1
            return lane

    def _return_borrowed_read_lane(self, lane: _EicLane) -> None:
        with self._read_admission_lock:
            self._read_lanes.put(lane)
            self._borrowed_read_lanes -= 1

    def _load_page_batches(
        self,
        job: TransferJob,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        progress: _EicReadProgress | None = None,
    ) -> Iterable[tuple[list[OffloadKey], int]]:
        observe = self._read_receipts or (
            _PROMOTION_PROBE_CAPABLE and runtime_allows(ObsLevel.L2_STAGE)
        )
        observed = job if observe else None
        # The outer read worker already owns this lane. Only fan out when
        # a second batch could use a spare lane before the deadline.
        if self._read_batch_executor is not None and len(pages) > self._batch_chunks:
            yield from self._load_page_window(lane, pages, deadline, observed, progress)
            return
        batches = iter(batched(pages, self._batch_chunks))
        current = next(batches, None)
        while current is not None:
            self._remaining_ms(deadline)
            following = next(batches, None)
            spare = self._borrow_read_lane() if following is not None else None
            if spare is None:
                yield self._load_page_batch(
                    lane, list(current), deadline, observed_job=observed
                )
                current = following
                continue

            assert self._read_borrow_executor is not None and following is not None
            try:
                borrowed = self._read_borrow_executor.submit(
                    self._load_page_batch,
                    spare,
                    list(following),
                    deadline,
                    observed_job=observed,
                )
                if self._read_receipts:
                    logger.info("EIC v4 read lane borrowed job=%d", job.job_id)
                try:
                    primary = self._load_page_batch(
                        lane, list(current), deadline, observed_job=observed
                    )
                finally:
                    # The outer job must remain live until both SDK calls and
                    # both SHA/copy paths exit, including when primary raises.
                    wait((borrowed,))
                yield primary
                yield borrowed.result()
            finally:
                self._return_borrowed_read_lane(spare)
            current = next(batches, None)

    def _load_page_window(
        self,
        primary_lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        observed_job: TransferJob | None,
        progress: _EicReadProgress | None,
    ) -> Iterable[tuple[list[OffloadKey], int]]:
        executor = self._read_batch_executor
        assert executor is not None
        batches = iter(batched(pages, self._batch_chunks))
        pending: dict[Future[tuple[list[OffloadKey], int]], tuple[_EicLane, int]] = {}
        batch = next(batches, None)

        def schedule(lane: _EicLane) -> None:
            nonlocal batch
            assert batch is not None
            pending[
                executor.submit(
                    self._load_page_batch,
                    lane,
                    list(batch),
                    deadline,
                    observed_job=observed_job,
                )
            ] = lane, len(batch)
            batch = next(batches, None)

        try:
            while pending or batch is not None:
                if batch is not None:
                    try:
                        self._remaining_ms(deadline)
                    except TimeoutError:
                        batch = None
                if batch is not None:
                    if all(lane is not primary_lane for lane, _ in pending.values()):
                        schedule(primary_lane)
                    while batch is not None and (lane := self._borrow_read_lane()):
                        try:
                            schedule(lane)
                        except BaseException:
                            self._return_borrowed_read_lane(lane)
                            raise
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    lane, expected = pending.pop(future)
                    if lane is not primary_lane:
                        self._return_borrowed_read_lane(lane)
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.warning("EIC v5 read batch failed: %s", exc)
                        if progress is not None:
                            with progress.lock:
                                progress.recovery_window = None
                        continue
                    if progress is not None and len(result[0]) != expected:
                        # Direct v5 has one canonical key per page. A miss
                        # cannot be repaired by later, disjoint batches.
                        with progress.lock:
                            progress.recovery_window = None
                    yield result
        finally:
            # Promotion cancellation may already have retired the failed slots.
            # Keep the enclosing job alive until neither staging nor L2 is in use.
            wait(pending)
            for lane, _ in pending.values():
                if lane is not primary_lane:
                    self._return_borrowed_read_lane(lane)

    def _transfer_on_lane(
        self,
        job: TransferJob,
        lane: _EicLane,
        deadline: float | None,
        *,
        load: bool,
        progress: _EicReadProgress | None = None,
    ) -> JobResult:
        started = time.monotonic()
        span = job.req_context.stage_span if load else None
        if span is not None:
            span.mark_first(RequestStage.EIC_READ_START)
        successful = []
        bytes_transferred = 0
        write_ack_unknown = False
        keys = list(job.keys)
        chunks = [int(chunk) for chunk in job.chunk_ids]
        if len(keys) != len(chunks) or any(
            chunk < 0 or (chunk + 1) * self.block_size_bytes > self._data.nbytes
            for chunk in chunks
        ):
            raise ValueError("EIC job covers an invalid primary cache slot")
        pages = None
        if self._page_layout is not None:
            pages = list(self._page_layout.partition(keys, chunks).items())
        if progress is not None and len(set(chunks)) != len(chunks):
            raise ValueError("EIC v5 read must target distinct primary slots")
        try:
            if pages is not None:
                if load:
                    for accepted, count in self._load_page_batches(
                        job, lane, pages, deadline, progress
                    ):
                        successful.extend(accepted)
                        bytes_transferred += count
                        if progress is not None and accepted:
                            with progress.lock:
                                progress.keys.extend(accepted)
                                if progress.started_at:
                                    progress.mark_verified(time.monotonic())
                else:
                    for page_batch in batched(pages, self._batch_chunks):
                        self._remaining_ms(deadline)
                        accepted, count = self._store_page_batch(
                            lane, list(page_batch), deadline, job_id=job.job_id
                        )
                        successful.extend(accepted)
                        bytes_transferred += count
            else:
                for start in range(0, len(keys), self._batch_chunks):
                    stop = start + self._batch_chunks
                    batch = keys[start:stop]
                    self._remaining_ms(deadline)
                    sizes = self._copy_batch(
                        lane, batch, chunks[start:stop], deadline, load=load
                    )
                    bytes_transferred += sum(sizes)
                    successful.extend(
                        key for key, count in zip(batch, sizes, strict=True) if count
                    )
        except Exception as exc:
            logger.warning("EIC transfer %s failed: %s", job.job_id, exc)
            if not load:
                # An exception can hide ACKs from the last SDK call.
                write_ack_unknown = True
                if self._write_receipts:
                    logger.info(
                        "EIC write epoch=%s job=%d stage=transfer_failed "
                        "error=%s at=%.6f",
                        self._engine_id,
                        job.job_id,
                        type(exc).__name__,
                        time.monotonic(),
                    )
        if load and pages is not None:
            if (
                not self._direct_pages
                and deadline is not None
                and time.monotonic() >= deadline
            ):
                successful = []
            elif len(successful) != len(keys):
                successful = self._verified_prefix(job.req_context, pages, successful)
        if load and self._direct_pages:
            return _EicDirectReadResult(
                job_id=job.job_id,
                success=len(successful) == len(keys),
                successful_keys=tuple(successful),
                transfer_time=time.monotonic() - started,
                # The direct layout has one certified canonical key per page.
                transfer_bytes=len(successful) * self._staging_stride,
                wire_bytes=bytes_transferred,
                copy_done_ns=(
                    time.monotonic_ns() if span is not None and successful else None
                ),
            )
        return JobResult(
            job_id=job.job_id,
            success=len(successful) == len(keys),
            successful_keys=tuple(successful) if load else None,
            transfer_time=time.monotonic() - started,
            transfer_bytes=None if write_ack_unknown else bytes_transferred,
        )

    @staticmethod
    def _verified_prefix(
        context: ReqContext,
        pages: list[tuple[bytes, EicPageChunks]],
        successful: list[OffloadKey],
    ) -> list[OffloadKey]:
        valid = set(successful)
        ordered = [[key for key, _ in chunks.values()] for _, chunks in pages]
        positions = [context.get_offload_key_position(keys[0]) for keys in ordered]
        if all(position is not None for position in positions):
            ordered = [
                keys
                for _, keys in sorted(
                    zip(positions, ordered), key=lambda row: row[0] or 0
                )
            ]
        prefix = []
        for keys in ordered:
            if not valid.issuperset(keys):
                break
            prefix.extend(keys)
        return prefix

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def _read_budgets_seconds(
        self, n_pages: int, reusable_tokens: int, transfer_bytes: int
    ) -> tuple[float, float]:
        """Return the scheduler patience and the SDK's absolute time budget."""
        rate = self._read_recompute_tokens_per_second
        rate_bytes = self._observed_read_rate
        queued = (
            max(self._pending_reads + 1 - self._read_lane_count, 0)
            / max(self._read_lane_count, 1)
            if self._direct_pages
            else 0
        )
        setup = _READ_SETUP_SECONDS
        single_batch = self._direct_pages and n_pages <= self._batch_chunks
        if single_batch:
            # One batch fits in this job's lane. Other lanes are only loaned
            # opportunistically, so a multi-batch job must budget serial I/O.
            setup = _SINGLE_V5_READ_WINDOW_SETUP_SECONDS
        io = setup + transfer_bytes / rate_bytes * (1.0 + queued)
        native_h2d = (
            n_pages * self._bytes_per_rank * self._ranks / _H2D_BYTES_PER_SECOND
        )
        rebuild = (
            native_h2d if self._canonical_groups and self._host_rank_count > 1 else 0
        )
        recompute_fraction = _V5_RECOMPUTE_FRACTION if self._direct_pages else 0.8
        economic = (
            (recompute_fraction * reusable_tokens - _BOUNDED_REPLAY_TOKENS) / rate
            - native_h2d
            - rebuild
        )
        hard_limit = self._read_timeout_ms / 1000 if self._read_timeout_ms else 60.0
        bounded = min(economic, hard_limit)
        if self._direct_pages:
            if bounded < io:
                return 0.0, 0.0
            patience = _V5_IO_DEADLINE_MULTIPLIER * io
            if single_batch and self._ranks > 1:
                patience += _PCP_SINGLE_BATCH_READ_SLACK_SECONDS
            return min(patience, bounded), bounded
        if not self._allow_dp_schedule_wait:
            transport_limit = math.ceil(io * 25) / 20
            bounded = min(bounded, transport_limit)
        budget = bounded if bounded >= io else 0.0
        return budget, budget

    def _fixed_read_deadline(self, req_context: ReqContext) -> float | None:
        if not self._read_timeout_ms:
            return None
        req_id = req_context.req_id
        deadline = self._read_deadlines.get(req_id)
        if deadline is None:
            deadline = time.monotonic() + self._read_timeout_ms / 1000
            self._read_deadlines[req_id] = deadline
        return deadline

    def _record_promotion_probe(
        self,
        context: ReqContext,
        source: str,
        outcome: str,
        requested_pages: int,
        prefix_pages: int = 0,
        first_miss_confirmed: bool = False,
    ) -> None:
        if not runtime_allows(ObsLevel.L2_STAGE):
            return
        logger.info(
            "EIC promotion probe %s",
            json.dumps(
                {
                    "request_id": context.req_id,
                    "source": source,
                    "outcome": outcome,
                    "prompt_tokens": context.prompt_tokens,
                    "requested_pages": requested_pages,
                    "prefix_pages": prefix_pages,
                    "first_miss_confirmed": first_miss_confirmed,
                    "read_min_prompt_tokens": self._read_min_prompt_tokens,
                    "early_prompt_limit": self._early_prompt_limit,
                    "monotonic_ns": time.monotonic_ns(),
                }
            ),
        )

    def submit_admission_promotion(
        self, context: ReqContext, keys: list[OffloadKey]
    ) -> None:
        """Stage a contiguous prefix only when restoring it can beat recompute."""
        assert self.admission_promotion_enabled and self._early_promotions is not None

        def verify_prefix() -> None:
            if context.request_finished:
                if _PROMOTION_PROBE_CAPABLE:
                    self._record_promotion_probe(
                        context, "admission", "finished_before_lookup", len(keys)
                    )
                return
            span = context.stage_span
            if span is not None:
                span.mark_first(RequestStage.EIC_ADMISSION_LOOKUP_START)
            absent: set[str] = set()
            deadline = time.monotonic() + 0.25
            hits = self._pages_exist(keys, deadline, confirmed_absent=absent)
            if span is not None:
                span.mark_first(RequestStage.EIC_ADMISSION_LOOKUP_DONE)
            prefix = hits.index(False) if False in hits else len(hits)
            # The connector only enables admission with an economic read
            # model. Price the verified contiguous pages, independent of the
            # uncached suffix. The actual job rechecks capacity and I/O cost.
            worth_reading = (
                prefix
                and self._read_budgets_seconds(
                    prefix, 128 * prefix, prefix * self._staging_stride
                )[1]
            )
            if context.request_finished or not worth_reading:
                if _PROMOTION_PROBE_CAPABLE:
                    self._record_promotion_probe(
                        context,
                        "admission",
                        "finished_after_lookup"
                        if context.request_finished
                        else "read_budget"
                        if prefix
                        else "no_contiguous_prefix",
                        len(keys),
                        prefix,
                        prefix < len(keys)
                        and self._page_key(get_offload_block_hash(keys[prefix]))
                        in absent,
                    )
                return
            assert self._early_promotions is not None
            try:
                self._early_promotions.put_nowait((context, keys[:prefix]))
            except Full:
                if _PROMOTION_PROBE_CAPABLE:
                    self._record_promotion_probe(
                        context, "admission", "promotion_queue_full", len(keys), prefix
                    )
                return

            confirmed_miss = False
            if prefix < len(keys):
                frontier = keys[prefix]
                confirmed_miss = (
                    self._page_key(get_offload_block_hash(frontier)) in absent
                )
                if confirmed_miss:
                    context.set_state(
                        _EicAdmissionMiss(frontier, keys[0], keys[prefix - 1])
                    )
            # A failed/partial probe also reports False. Only an explicit
            # KEY_NOT_EXIST may be reused as a negative answer. Original order
            # matters because the lookup owner associates hits positionally.
            if all(
                hit or self._page_key(get_offload_block_hash(key)) in absent
                for key, hit in zip(keys, hits, strict=True)
            ):
                context.set_state(
                    _EicAdmissionAnswers(
                        self._admission_owner, deadline, (keys.copy(), hits)
                    )
                )
            logger.info_once("EIC admission lookup verified a prefix before scheduling")
            if _PROMOTION_PROBE_CAPABLE:
                self._record_promotion_probe(
                    context, "admission", "queued", len(keys), prefix, confirmed_miss
                )

        submitted = self.submit_prefix_advisory(verify_prefix)
        if _PROMOTION_PROBE_CAPABLE and not submitted:
            self._record_promotion_probe(
                context, "admission", "advisory_slot_busy", len(keys)
            )

    def accepts_admission_prompt(self, prompt_tokens: int) -> bool:
        pages = (prompt_tokens - 1) // 128
        return self.admission_promotion_enabled and (
            prompt_tokens >= self._read_min_prompt_tokens
            and (
                self._host_budget is None
                or pages * self._staging_stride <= self._host_budget.capacity_bytes // 2
            )
        )

    def admission_ready_endpoints(
        self, context: ReqContext
    ) -> tuple[OffloadKey, OffloadKey] | None:
        frontier = context.get_state(_EicAdmissionMiss)
        if frontier is None or context.request_finished:
            return None
        return frontier.first, frontier.last

    def accepts_prefix_advisory(self, group_id: int) -> bool:
        return (
            self._direct_pages
            and self._host_rank_count == 1
            and self._ranks > 1
            and self._canonical_groups == {group_id}
            and self._read_recompute_tokens_per_second > 0
        )

    def submit_prefix_advisory(self, probe: Callable[[], None]) -> bool:
        return self._lookup.submit_prefetch(probe)

    @property
    def advisory_page_budget(self) -> int:
        return self._lookup_batch_keys

    def lookup_prefix_advisory(
        self, keys: list[OffloadKey], budget: float
    ) -> frozenset[OffloadKey]:
        keys = keys[: self._lookup_batch_keys]
        if len(keys) < 2 or len(keys) * 128 < self._read_min_prompt_tokens:
            return frozenset()
        hits = self.exists(keys, time.monotonic() + budget)
        prefix = hits.index(False) if False in hits else len(hits)
        _, read_budget = self._read_budgets_seconds(
            prefix, prefix * 128, prefix * self._staging_stride
        )
        return frozenset(keys[:prefix]) if read_budget else frozenset()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if req_context.request_finished:
            return LookupResult.MISS
        quota_wait = req_context.get_state(_EicLookupQuotaWait)
        if quota_wait is not None and quota_wait.expired:
            return LookupResult.MISS
        state = req_context.get_state(_EicReadState)
        if state is not None:
            position = req_context.get_offload_key_position(key)
            if key in state.missing or (
                position is not None
                and state.first_gap is not None
                and position >= state.first_gap
            ):
                return LookupResult.MISS
            if state.active_job is not None:
                return LookupResult.RETRY
        length = req_context.prompt_tokens
        if (
            length is not None
            and length - req_context.local_cache_hit_tokens
            < self._read_min_prompt_tokens
        ):
            return LookupResult.MISS
        if not self._read_recompute_tokens_per_second or length is None:
            deadline = self._fixed_read_deadline(req_context)
            if deadline is not None and time.monotonic() >= deadline:
                return LookupResult.MISS
        probe = None
        local_tokens = req_context.local_cache_hit_tokens
        if (ticket := req_context.eic_prefetch_ticket) is not None:
            req_context.eic_prefetch_ticket = None
            if local_tokens == 0 and (verified := ticket.consume()):
                req_context.set_state(_EicAdvisoryPrefix(verified))
        if local_tokens == 0:
            if self.admission_promotion_enabled:
                frontier = req_context.get_state(_EicAdmissionMiss)
                if frontier is not None and frontier.key == key:
                    logger.info_once("Reused an explicit EIC admission prefix boundary")
                    return LookupResult.MISS
            advisory = req_context.get_state(_EicAdvisoryPrefix)
            if advisory is not None and key in advisory.keys:
                return LookupResult.HIT
        if (
            self._direct_pages
            and local_tokens > 0
            and get_offload_group_idx(key) in self._canonical_groups
            and (position := req_context.get_offload_key_position(key)) is not None
            and position > local_tokens
        ):
            probe = req_context.get_state(_EicSuffixProbe)
            if (
                probe is None
                or local_tokens != probe.local_tokens
                or position < probe.position
            ):
                probe = _EicSuffixProbe(key, position, local_tokens)
                req_context.set_state(probe)
            if probe.found is False:
                return LookupResult.MISS
            if probe.found is None and probe.key != key:
                req_context.lookup_prefix_blocked = True
                return LookupResult.RETRY
        found = self._lookup.lookup(key, req_context)
        if probe is not None:
            if probe.key == key:
                probe.found = found
            elif probe.scan_started and not probe.discovery_complete:
                probe.pending_tail = key
        if found is None:
            if probe is not None and probe.found is None:
                req_context.lookup_prefix_blocked = True
            if (
                self._edge_stats is not None
                and req_context.local_cache_hit_tokens > 0
                and req_context.get_state(_EicSuffixObserved) is None
            ):
                req_context.set_state(_EicSuffixObserved())
                self._edge_stats.increase_counter(_SUFFIX_AFTER_LOCAL_HIT)
            return LookupResult.RETRY
        if (
            probe is not None
            and self._read_recompute_tokens_per_second
            and not probe.discovery_complete
        ):
            if key != probe.key:
                return LookupResult.RETRY if found else LookupResult.MISS
            if not found:
                return LookupResult.MISS
            if not probe.scan_started:
                # Let the scheduler enumerate its complete permitted suffix
                # before the manager can allocate a slot for the first page.
                probe.scan_started = True
                return LookupResult.RETRY
            if probe.pending_tail is None:
                return LookupResult.MISS
            if self._lookup.lookup(probe.pending_tail, req_context) is None:
                return LookupResult.RETRY
            probe.discovery_complete = True
        return LookupResult.HIT if found else LookupResult.MISS

    def should_cascade(self, req_context: ReqContext) -> bool:
        length = req_context.prompt_tokens
        return self._accepting_writes() and (
            self._store_min_prompt_tokens == 0
            or (length is not None and length >= self._store_min_prompt_tokens)
        )

    def can_stage_promotion(self, staged_jobs: int) -> bool:
        if not self._direct_pages or not self._read_lane_count:
            return True
        # A queued or retired read holds Host L2 until it is safe to release.
        return self._pending_reads + staged_jobs < self._max_pending_reads

    def can_stage_admission_promotion(self, staged_jobs: int) -> bool:
        if not self.admission_promotion_enabled:
            return self.can_stage_promotion(staged_jobs)
        if not self._direct_pages or not self._read_lane_count:
            return False
        # Staged foreground jobs need queue capacity, but they do not occupy
        # native lanes until the scheduler submits them. Budget each separately
        # so both a foreground job and its lane remain available.
        return (
            self._pending_reads + self._borrowed_read_lanes < self._read_lane_count - 1
            and self._pending_reads + staged_jobs < self._max_pending_reads - 1
        )

    def take_ready_promotions(
        self, staged_jobs: int
    ) -> Iterable[tuple[ReqContext, list[OffloadKey]]]:
        queue = self._early_promotions
        if queue is None:
            return
        while self.can_stage_admission_promotion(staged_jobs):
            try:
                context, prefix = queue.get_nowait()
            except Empty:
                break
            if context.request_finished:
                continue
            state = context.get_state(_EicReadState)
            if state is not None and (state.active_job is not None or state.missing):
                continue
            yield context, prefix
        if not queue.empty():
            logger.info_once(
                "Retaining EIC prefix promotions while the read queue is full"
            )

    def _accepting_writes(self) -> bool:
        return (
            self._stalled_write is None
            and self._write_probe is None
            and time.monotonic() >= self._write_resume_at
        )

    def select_cascade_keys(
        self, ready_keys: Collection[OffloadKey], is_ready: Callable[[OffloadKey], bool]
    ) -> Collection[OffloadKey]:
        if self._page_layout is None:
            return ready_keys
        return self._page_layout.cascade_keys(ready_keys, is_ready)

    def cascade_batches(
        self, keys: Collection[OffloadKey]
    ) -> Iterable[Collection[OffloadKey]]:
        if not self._max_store_pages_per_job:
            return super().cascade_batches(keys)
        by_page: dict[bytes, list[OffloadKey]] = {}
        for key in keys:
            by_page.setdefault(get_offload_block_hash(key), []).append(key)
        return (
            [key for page in pages for key in page]
            for pages in batched(by_page.values(), self._max_store_pages_per_job)
        )

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=False)

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=True)

    def _submit(self, job: TransferJob, *, load: bool) -> None:
        state = None
        if load and self._page_layout is not None:
            state = job.req_context.get_state(_EicReadState)
            if state is None:
                state = _EicReadState()
                job.req_context.set_state(state)
            assert state.active_job is None
        pending_jobs = len(self._pending) + len(self._retired_reads)
        pending_writes = pending_jobs - self._pending_reads
        if not load and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=attempt pending_writes=%d "
                "max_queued_jobs=%d at=%.6f",
                self._engine_id,
                job.job_id,
                pending_writes,
                self._max_queued_jobs,
                time.monotonic(),
            )
        if self._read_lane_count:
            at_capacity = (
                self._pending_reads >= self._max_pending_reads
                if load
                else pending_writes >= self._max_queued_jobs
            )
        else:
            at_capacity = pending_jobs >= self._max_queued_jobs
        write_suspended = not load and not self._accepting_writes()
        if at_capacity or write_suspended:
            reason = "write_suspended" if write_suspended else "queue_full"
            self._reject_job(job, reason)
            return
        track_bytes = self._host_budget is not None or (
            load and self._read_recompute_tokens_per_second
        )
        transfer_bytes = self._job_transfer_bytes(job) if track_bytes else 0
        progress = _EicReadProgress() if load and self._direct_pages else None
        if (
            load
            and self._read_recompute_tokens_per_second
            and job.req_context.prompt_tokens is not None
        ):
            pages = transfer_bytes // self._staging_stride
            # Native promotion supplies only the missing contiguous spans.
            # Apply their transport and recompute budget starting at submit.
            patience, budget = self._read_budgets_seconds(
                pages, 128 * pages, transfer_bytes
            )
            if not budget:
                logger.info(
                    "EIC request %s promotion %d skipped: "
                    "restore cost exceeds recompute budget",
                    job.req_context.req_id,
                    job.job_id,
                )
                self._reject_job(job, "read_deadline", promotion_skipped=True)
                return
            now = time.monotonic()
            decision_deadline = now + patience
            deadline = now + budget
            if (
                progress is not None
                and self._read_batch_executor is not None
                and pages > self._batch_chunks
                and budget > patience
            ):
                progress.started_at = now
                progress.recovery_window = decision_deadline, deadline
        elif load:
            decision_deadline = deadline = self._fixed_read_deadline(job.req_context)
        else:
            decision_deadline = deadline = self._deadline(self._write_timeout_ms)
        if self._host_budget is not None:
            if job.speculative_admission:
                spare = max(transfer_bytes, self._host_budget.capacity_bytes // 4)
                lease = self._host_budget.reserve(transfer_bytes, reserve_bytes=spare)
            else:
                lease = self._host_budget.reserve(transfer_bytes)
            if lease is None:
                logger.info(
                    "EIC host byte budget rejected job %d (%s)",
                    job.job_id,
                    "read" if load else "write",
                )
                self._reject_job(job, "host_byte_budget")
                return
            self._budget_leases[job.job_id] = lease
            if self._edge_stats is not None:
                self._edge_reserved_bytes += lease.nbytes
        executor = self._read_executor if load else self._write_executor
        if (
            progress is not None
            and deadline is not None
            and len(job.keys) >= _V5_PROGRESS_MIN_KEYS
        ):
            progress.started_at = progress.started_at or time.monotonic()
            progress.economic_deadline = deadline
        with self._read_admission_lock:
            self._pending_reads += int(load)
            if load and (span := job.req_context.stage_span) is not None:
                span.mark_first(RequestStage.EIC_LOAD_ENQUEUED)
            try:
                future = executor.submit(
                    self._transfer, job, deadline, load=load, progress=progress
                )
            except BaseException:
                self._pending_reads -= int(load)
                self._release_budget(job.job_id)
                raise
        self._pending[job.job_id] = job, future, decision_deadline
        if progress is not None:
            self._read_progress[job.job_id] = progress
        if not load and self._write_resume_at:
            self._write_probe = job.job_id
        if state is not None:
            state.active_job = job.job_id
            if job.speculative_admission:
                job.req_context.pending_prefix_key = next(iter(job.keys), None)
        if not load and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=enqueued chunks=%d bytes=%d "
                "slots=%s deadline=%s at=%.6f",
                self._engine_id,
                job.job_id,
                len(job.chunk_ids),
                transfer_bytes,
                tuple(int(chunk) for chunk in job.chunk_ids),
                deadline,
                time.monotonic(),
            )

    def _reject_job(
        self, job: TransferJob, reason: str, *, promotion_skipped: bool = False
    ) -> None:
        result = JobResult(
            job_id=job.job_id, success=False, promotion_skipped=promotion_skipped
        )
        self._rejected.append((job, result))
        if not job.is_promotion and self._edge_stats is not None:
            self._edge_stats.increase_counter(_STORE_SKIPPED, labelvalues=(reason,))
        if job.is_promotion and (
            self._read_receipts
            or (_PROMOTION_PROBE_CAPABLE and runtime_allows(ObsLevel.L2_STAGE))
        ):
            logger.info(
                "EIC read epoch=%s job=%d request=%s stage=rejected reason=%s",
                self._engine_id,
                job.job_id,
                job.req_context.req_id,
                reason,
            )
        elif not job.is_promotion and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=rejected reason=%s at=%.6f",
                self._engine_id,
                job.job_id,
                reason,
                time.monotonic(),
            )

    def _job_transfer_bytes(self, job: TransferJob) -> int:
        keys = list(job.keys)
        chunks = [int(chunk) for chunk in job.chunk_ids]
        if self._page_layout is not None:
            pages = self._page_layout.partition(keys, chunks)
            return len(pages) * self._staging_stride
        return sum(
            _CHECKSUM_BYTES
            + sum(
                end - start
                for start, end in self._group_ranges[get_offload_group_idx(key)]
            )
            for key in keys
        )

    def _release_budget(self, job_id: int) -> None:
        lease = self._budget_leases.pop(job_id, None)
        if lease is not None:
            lease.release()
            if self._edge_stats is not None:
                self._edge_reserved_bytes -= lease.nbytes

    def _release_read_slot(self) -> None:
        # Transport workers take the same lock when borrowing spare SDK lanes.
        with self._read_admission_lock:
            self._pending_reads -= 1

    def _reap_retired_reads(self) -> None:
        for job_id, (future, releasable) in list(self._retired_reads.items()):
            if future.done():
                del self._retired_reads[job_id]
                self._release_read_slot()
                self._release_budget(job_id)
                releasable.set()

    def get_finished_jobs(self) -> Iterable[JobResult]:
        self._reap_retired_reads()
        results, self._rejected = self._rejected, []
        for job_id, (job, future, deadline) in list(self._pending.items()):
            if (
                job.is_promotion
                and self._page_layout is not None
                and (
                    job.req_context.request_finished
                    or (
                        not future.done()
                        and deadline is not None
                        and time.monotonic() >= deadline
                    )
                )
            ):
                prefix: list[OffloadKey] = []
                progress = self._read_progress.get(job_id)
                if progress is not None and not job.req_context.request_finished:
                    with progress.lock:
                        loaded = progress.keys.copy()
                    assert self._page_layout is not None
                    pages = list(
                        self._page_layout.partition(job.keys, job.chunk_ids).items()
                    )
                    prefix = self._verified_prefix(job.req_context, pages, loaded)
                    with progress.lock:
                        retry_at = progress.retry_at(
                            time.monotonic(),
                            len(job.keys),
                            len(prefix),
                            running=future.running(),
                        )
                    if retry_at is not None:
                        self._pending[job_id] = job, future, retry_at
                        if self._edge_stats is not None:
                            self._edge_stats.increase_counter(
                                _READ_PROGRESS_DECISION, labelvalues=("continue",)
                            )
                        continue
                    if progress.economic_deadline is None and 2 * len(prefix) > len(
                        job.keys
                    ):
                        # Most of the useful prefix is ready. The SDK retains
                        # the economic deadline and the writer retains its slots.
                        self._pending[job_id] = job, future, None
                        continue
                    if (
                        progress.economic_deadline is not None
                        and self._edge_stats is not None
                    ):
                        self._edge_stats.increase_counter(
                            _READ_PROGRESS_DECISION, labelvalues=("retire",)
                        )
                del self._pending[job_id]
                self._read_progress.pop(job_id, None)
                releasable = None
                if future.done() or future.cancel():
                    self._release_read_slot()
                else:
                    releasable = threading.Event()
                    self._retired_reads[job_id] = future, releasable
                if _PROMOTION_PROBE_CAPABLE and runtime_allows(ObsLevel.L2_STAGE):
                    context = job.req_context
                    logger.info(
                        "EIC read retired request=%s transfer=%s job=%d "
                        "reason=%s requested_keys=%d verified_keys=%d deferred=%s",
                        context.req_id,
                        (context.kv_transfer_params or {}).get("transfer_id"),
                        job_id,
                        "request_finished" if context.request_finished else "deadline",
                        len(job.keys),
                        len(prefix),
                        releasable is not None,
                    )
                results.append(
                    (
                        job,
                        JobResult(
                            job_id,
                            False,
                            successful_keys=tuple(prefix),
                            deferred_release=releasable,
                        ),
                    )
                )
                continue
            if not future.done():
                if job.is_promotion or deadline is None or time.monotonic() < deadline:
                    continue
                # Only queued work can be cancelled safely. An active call
                # keeps its reservation and primary slots until it returns.
                if not future.cancel() and not future.done():
                    if self._stalled_write is None:
                        self._stalled_write = job_id
                        logger.error(
                            "EIC write epoch=%s job=%d still running past "
                            "deadline; suspending writes and retaining pinned slots",
                            self._engine_id,
                            job_id,
                        )
                    continue
            del self._pending[job_id]
            self._read_progress.pop(job_id, None)
            if job.is_promotion:
                self._release_read_slot()
            if future.cancelled():
                result = JobResult(job_id=job_id, success=False)
                if not job.is_promotion and self._write_receipts:
                    logger.info(
                        "EIC write epoch=%s job=%d stage=cancelled "
                        "reason=queue_deadline at=%.6f",
                        self._engine_id,
                        job_id,
                        time.monotonic(),
                    )
            else:
                try:
                    result = future.result()
                except Exception:
                    logger.exception("Unexpected EIC failure on job %s", job_id)
                    result = JobResult(job_id=job_id, success=False)
            if self._stalled_write == job_id:
                self._stalled_write = None
                self._write_resume_at = time.monotonic() + _WRITE_COOLDOWN_SECONDS
            if self._write_probe == job_id:
                self._write_probe = None
                self._write_resume_at = (
                    0.0
                    if result.success
                    else time.monotonic() + _WRITE_COOLDOWN_SECONDS
                )
            results.append((job, result))

        for job, result in results:
            try:
                if job.is_promotion:
                    self._record_read_result(job, result)
                yield result
            finally:
                if result.deferred_release is None:
                    self._release_budget(job.job_id)
                if not job.is_promotion and self._write_receipts:
                    ack_bytes = result.transfer_bytes
                    logger.info(
                        "EIC write epoch=%s job=%d stage=reaped success=%s "
                        "ack_bytes=%s at=%.6f",
                        self._engine_id,
                        job.job_id,
                        result.success,
                        ack_bytes if ack_bytes is not None else "unknown",
                        time.monotonic(),
                    )

    def _record_read_result(self, job: TransferJob, result: JobResult) -> None:
        if self._edge_stats is not None and isinstance(result, _EicDirectReadResult):
            discarded = (
                result.wire_bytes - (result.transfer_bytes or 0)
            ) // self._staging_stride
            if discarded > 0:
                self._edge_stats.increase_counter(_WIRE_PAGES_DISCARDED, discarded)
        context = job.req_context
        if (
            isinstance(result, _EicDirectReadResult)
            and result.copy_done_ns is not None
            and context.stage_span is not None
        ):
            context.stage_span.mark(RequestStage.EIC_COPY_DONE, result.copy_done_ns)
        state = context.get_state(_EicReadState)
        if state is not None and state.active_job == job.job_id:
            state.active_job = None
            if job.speculative_admission:
                context.pending_prefix_key = None
        if (
            isinstance(result, _EicDirectReadResult)
            and result.transfer_bytes
            and result.transfer_time
            and result.transfer_bytes >= 16 * self._staging_stride
        ):
            # Use verified bytes over the wall time of the concurrent batches.
            sample = result.transfer_bytes / result.transfer_time
            self._observed_read_rate = (
                0.75 * self._observed_read_rate + 0.25 * sample
                if self._read_ema_initialized
                else sample
            )
            self._read_ema_initialized = True
        if result.success:
            return
        missing = set(job.keys) - set(result.successful_keys or ())
        if state is None:
            self._lookup.mark_miss(missing)
            return
        state.missing.update(missing)
        measure_fallback = self._edge_stats is not None and self._direct_pages
        first_missing = last_missing = None
        for key in missing:
            position = context.get_offload_key_position(key)
            if position is None:
                continue
            if state.first_gap is None or position < state.first_gap:
                state.first_gap = position
            if measure_fallback:
                first_missing = (
                    position if first_missing is None else min(first_missing, position)
                )
                last_missing = (
                    position if last_missing is None else max(last_missing, position)
                )
        # Count only positions proven contiguous and associated with a known
        # failed load. Unknown lookup misses do not establish a fallback.
        if first_missing is not None and last_missing is not None:
            begin = first_missing - 128
            if last_missing - begin == 128 * len(missing):
                context.eic_recompute_span = (begin, last_missing)

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        if not edge_counters():
            return {}
        return {
            _LOOKUP_REJECT: OffloadingCounterMetadata(
                "EIC lookup keys rejected before submission.", ("reason",)
            ),
            _SUFFIX_AFTER_LOCAL_HIT: OffloadingCounterMetadata(
                "Requests with a deferred EIC lookup after a local cache hit."
            ),
            _STORE_SKIPPED: OffloadingCounterMetadata(
                "EIC store jobs rejected at admission.", ("reason",)
            ),
            _WIRE_PAGES_DISCARDED: OffloadingCounterMetadata(
                "Acknowledged direct pages unusable after a completed EIC read."
            ),
            _TRANSPORT_RESERVED: OffloadingGaugeMetadata(
                "Bytes reserved by active or draining EIC transport operations."
            ),
            _READ_PROGRESS_DECISION: OffloadingCounterMetadata(
                "Scheduler decisions at an EIC large-read patience deadline.",
                ("decision",),
            ),
        }

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self._edge_stats
        if stats is None:
            return None
        if self._host_budget is not None:
            stats.set_gauge(_TRANSPORT_RESERVED, self._edge_reserved_bytes)
        if stats.is_empty():
            return None
        self._edge_stats = OffloadingConnectorStats()
        return stats

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._read_deadlines.pop(req_context.req_id, None)
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup.flush()

    def has_pending_work(self) -> bool:
        return bool(self._pending or self._rejected or self._retired_reads)

    def drain_jobs(self) -> None:
        wait(
            [future for _, future, _ in self._pending.values()]
            + [future for future, _ in self._retired_reads.values()]
        )
        self._reap_retired_reads()

    def shutdown(self) -> None:
        self._lookup.shutdown()
        self._read_executor.shutdown(wait=True)
        if self._write_executor is not self._read_executor:
            self._write_executor.shutdown(wait=True)
        if self._read_borrow_executor is not None:
            self._read_borrow_executor.shutdown(wait=True)
        if self._read_batch_executor is not None:
            self._read_batch_executor.shutdown(wait=True)
        if self._host_budget is not None:
            self._host_budget.close()
        self._resources.close()
