# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side secondary tier for complete PCP EIC v5 pages."""

import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import ClassVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.eic.host_budget import HostByteBudget, HostByteLease
from vllm.v1.kv_offload.tiering.eic.pages import DirectPages
from vllm.v1.kv_offload.tiering.eic.read_policy import ReadCost, ReadProgress
from vllm.v1.kv_offload.tiering.eic.read_window import ReadWindow
from vllm.v1.kv_offload.tiering.eic.transport import EicClient, RegisteredLane

logger = init_logger(__name__)


def _deadline(timeout_ms: int) -> float | None:
    return time.monotonic() + timeout_ms / 1000 if timeout_ms else None


class _Lookup(AsyncLookupManager):
    def __init__(self, tier: "EicTierManager", client: EicClient, limit: int):
        self.tier = tier
        self.client = client
        self.limit = limit
        self.quota_deadlines: dict[str, float] = {}
        super().__init__(tier.tier_type)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        if key not in self._lookup_state and len(self._lookup_state) >= self.limit:
            self.drain_results()
            if len(self._lookup_state) >= self.limit:
                until = self.quota_deadlines.setdefault(
                    req_context.req_id,
                    time.monotonic() + (self.tier.read_ms or 60_000) / 1000,
                )
                return False if time.monotonic() >= until else None
        return super().lookup(key, req_context)

    def cleanup(self, req_id: str) -> None:
        self.quota_deadlines.pop(req_id, None)
        super().cleanup(req_id)

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        deadline = _deadline(self.tier.read_ms or (60_000 if self.tier._cost else 0))
        width = self.tier.lookup_batch
        for start in range(0, len(keys), width):
            yield from self.client.request(
                "exist",
                [self.tier.pages.key(k) for k in keys[start : start + width]],
                deadline,
                retry_transient=True,
            )


@dataclass
class _Transfer:
    job: TransferJob
    deadline: float | None
    check_at: float | None
    progress: ReadProgress | None
    accepted: list[OffloadKey] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    abandoned: bool = False
    ready: dict[int, list[OffloadKey]] = field(default_factory=dict)
    first_gap: int | None = None

    def record_read(self, start: int, keys: list[OffloadKey], hits: list[bool]) -> None:
        with self.lock:
            count = hits.index(False) if False in hits else len(keys)
            if count < len(keys):
                gap = start + count
                self.first_gap = (
                    gap if self.first_gap is None else min(self.first_gap, gap)
                )
            if self.progress is not None:
                if count != len(keys):
                    self.progress.recovery_window = None
                staged = sum(hits)
                if staged:
                    self.progress.staged += staged
                    self.progress.mark_verified(time.monotonic())
            self.ready[start] = keys[:count]
            while (batch := self.ready.pop(len(self.accepted), None)) is not None:
                self.accepted.extend(batch)


class EicTierManager(SecondaryTierManager):
    medium: ClassVar[Medium] = Medium.STORAGE
    tolerates_off_thread_polling: ClassVar[bool] = True

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        *,
        endpoint: str,
        instance: str,
        namespace: str,
        domain: str,
        model_digest: str,
        layout_digest: str,
        flags_file: str,
        log_dir: str,
        ttl_seconds: int,
        protocol_version: str,
        atomic_page_publish: bool,
        canonical_replicated_pages: bool,
        checksum_mode: str = "none",
        batch_chunks: int = 8,
        max_queued_jobs: int = 64,
        read_lanes: int = 1,
        max_pending_reads: int | None = None,
        max_lookup_keys: int = 32768,
        lookup_batch_keys: int = 1024,
        read_timeout_ms: int = 0,
        write_timeout_ms: int = 0,
        read_min_prompt_tokens: int = 0,
        read_recompute_tokens_per_second: int = 0,
        store_min_prompt_tokens: int = 0,
        max_store_pages_per_job: int = 0,
        host_byte_budget_bytes: int = 0,
        host_byte_budget_name: str = "",
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ) -> None:
        super().__init__(
            offloading_spec,
            primary_kv_view,
            tier_type,
            backpressure_detector,
            access_mode,
        )
        self.locality = Locality.REMOTE
        config = offloading_spec.config
        if not (
            protocol_version == "v5"
            and atomic_page_publish
            and canonical_replicated_pages
            and config.parallel.pcp_size == config.parallel.world_size == 8
            and config.parallel.data_parallel_size == 1
        ):
            raise ValueError("EIC requires atomic replicated PCP8 v5 pages")
        self.pages = DirectPages.from_config(
            config, domain, model_digest, layout_digest, checksum_mode
        )
        if not (
            primary_kv_view.c_contiguous
            and not primary_kv_view.readonly
            and self.block_size_bytes >= self.pages.payload_bytes
            and primary_kv_view.nbytes % self.block_size_bytes == 0
        ):
            raise ValueError("EIC needs contiguous writable primary slots")
        self.read_limit = read_lanes if max_pending_reads is None else max_pending_reads
        if not (
            0 < ttl_seconds <= 259200
            and 1 <= batch_chunks <= 256
            and host_byte_budget_bytes >= 0
            and read_recompute_tokens_per_second >= 0
            and 0 <= max_store_pages_per_job <= 256
            and 1 <= read_lanes <= 8
            and read_lanes <= self.read_limit <= max_queued_jobs
            and max_lookup_keys > 0
            and 1 <= lookup_batch_keys <= 4096
            and min(store_min_prompt_tokens, read_min_prompt_tokens) >= 0
            and all(0 <= ms <= 60_000 for ms in (read_timeout_ms, write_timeout_ms))
        ):
            raise ValueError("Invalid EIC v5 transfer limits")
        self._cost = (
            ReadCost(
                read_recompute_tokens_per_second,
                self.pages.payload_bytes,
                config.parallel.world_size,
                read_lanes,
                batch_chunks,
                read_timeout_ms,
            )
            if read_recompute_tokens_per_second
            else None
        )
        self.batch = batch_chunks
        self.max_chunks_per_cascade = max_store_pages_per_job
        self.write_limit = max_queued_jobs
        self.lookup_batch = lookup_batch_keys
        self.read_ms, self.write_ms = read_timeout_ms, write_timeout_ms
        self.read_min, self.store_min = read_min_prompt_tokens, store_min_prompt_tokens
        self._pending: dict[int, tuple[_Transfer, Future[JobResult]]] = {}
        self._retired: dict[Future[JobResult], tuple[int, threading.Event]] = {}
        self._results: list[JobResult] = []
        self._missing: dict[str, set[OffloadKey]] = {}
        self._leases: dict[int, HostByteLease] = {}
        with ExitStack() as stack:
            self._budget = (
                HostByteBudget(host_byte_budget_name or domain, host_byte_budget_bytes)
                if host_byte_budget_bytes
                else None
            )
            if self._budget is not None:
                stack.callback(self._budget.close)
            self.data = stack.enter_context(primary_kv_view.cast("B"))

            def client() -> EicClient:
                return stack.enter_context(
                    EicClient.open(
                        endpoint=endpoint,
                        instance=instance,
                        namespace=namespace,
                        flags_file=flags_file,
                        log_dir=log_dir,
                        ttl_seconds=ttl_seconds,
                    )
                )

            def lane() -> RegisteredLane:
                return stack.enter_context(
                    RegisteredLane.open(client(), self.pages, self.batch)
                )

            self._writer = lane() if self.access_mode.can_write else None
            self._window = None
            if self.access_mode.can_read:
                self._window = ReadWindow(
                    [lane() for _ in range(read_lanes)],
                    stack.enter_context(ThreadPoolExecutor(read_lanes, "eic_batch")),
                )
            self._writes = stack.enter_context(ThreadPoolExecutor(1, "eic_write"))
            self._reads = stack.enter_context(
                ThreadPoolExecutor(read_lanes, "eic_read")
            )
            self._lookup = (
                _Lookup(self, client(), max_lookup_keys)
                if self.access_mode.can_read
                else None
            )
            if self._lookup is not None:
                stack.callback(self._lookup.shutdown)
            self._probes: dict[Future[list[OffloadKey]], ReqContext] = {}
            self._probe_limit = min(max_lookup_keys, max(16, 2 * read_lanes))
            self._max_lookup_keys = max_lookup_keys
            self._probe_client = None
            self.reclaim_idle = os.getenv("EIC_ADMISSION_RECLAIM_IDLE") == "1"
            if (
                self._cost
                and self._window
                and read_lanes > 1
                and os.getenv("EIC_ADMISSION_PROMOTION") == "1"
            ):
                self._probe_client = client()
                self._prober = stack.enter_context(ThreadPoolExecutor(1, "eic_prefix"))
            self._resources = stack.pop_all()

    def accepts_admission(self, length: int) -> bool:
        pages = (length - 1) // 128
        return (
            self._probe_client is not None
            and length >= self.read_min
            and 0 < pages <= self._max_lookup_keys
            and (
                self._budget is None
                or pages * self.pages.payload_bytes <= self._budget.capacity_bytes // 2
            )
        )

    def offer_admission(self, context: ReqContext, keys: list[OffloadKey]) -> None:
        if (
            not self.accepts_admission(context.num_prompt_tokens or 0)
            or len(self._probes) >= self._probe_limit
        ):
            return
        client = self._probe_client
        assert client is not None

        def prefix() -> list[OffloadKey]:
            deadline = time.monotonic() + 0.25
            for start in range(0, len(keys), self.lookup_batch):
                batch = keys[start : start + self.lookup_batch]
                hits = client.request(
                    "exist",
                    [self.pages.key(k) for k in batch],
                    deadline,
                    retry_transient=True,
                )
                if False in hits:
                    return keys[: start + hits.index(False)]
            return keys

        self._probes[self._prober.submit(prefix)] = context

    def promote_ready(
        self,
        staged: int,
        allocate: Callable[[ReqContext, list[OffloadKey]], TransferJob | None],
    ) -> None:
        if not self._probes:
            return
        reads = sum(t.job.is_promotion for t, _ in self._pending.values()) + len(
            self._retired
        )
        if reads + staged >= self.read_limit - 1:
            return
        assert self._window is not None and self._cost is not None
        for future, context in list(self._probes.items()):
            if not future.done():
                continue
            with self._window.admission_slot() as granted:
                if not granted:
                    return
                del self._probes[future]
                if future.cancelled():
                    continue
                try:
                    keys = future.result()
                except Exception as exc:
                    logger.debug(
                        "EIC admission lookup unavailable: %s", type(exc).__name__
                    )
                    continue
                if (
                    not keys
                    or self._missing.get(context.req_id)
                    or any(
                        t.job.is_promotion and t.job.req_context is context
                        for t, _ in self._pending.values()
                    )
                    or not self._cost.budgets(len(keys), 128 * len(keys), reads)[1]
                ):
                    continue
                job = allocate(context, keys)
                if job is not None:
                    self.submit_load(job)
                    return

    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        return SecondaryTierRequestContext(
            receives_stores=self.access_mode.can_write
            and (
                not self.store_min
                or (req_context.num_prompt_tokens or 0) >= self.store_min
            )
        )

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if (
            self._lookup is None
            or key in self._missing.get(req_context.req_id, ())
            or (
                req_context.num_prompt_tokens is not None
                and req_context.num_prompt_tokens < self.read_min
            )
        ):
            return LookupResult.MISS
        hit = self._lookup.lookup(key, req_context)
        if hit is None:
            return LookupResult.RETRY
        return LookupResult.HIT if hit else LookupResult.MISS

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        if self._lookup is not None:
            self._lookup.flush()

    def on_request_finished(self, req_context: ReqContext) -> None:
        if self._lookup is not None:
            self._lookup.cleanup(req_context.req_id)
        for future, context in tuple(self._probes.items()):
            if context is req_context and future.cancel():
                del self._probes[future]
        self._missing.pop(req_context.req_id, None)
        for transfer, _ in self._pending.values():
            if (
                transfer.job.is_promotion
                and transfer.job.req_context.req_id == req_context.req_id
            ):
                transfer.abandoned = True

    def _run(self, transfer: _Transfer) -> JobResult:
        job = transfer.job
        load = job.is_promotion
        started = time.monotonic()
        width = self.batch
        try:
            pairs = list(zip(job.keys, map(int, job.chunk_ids), strict=True))
            if load:
                if len(set(job.keys)) != len(pairs) or len(set(job.chunk_ids)) != len(
                    pairs
                ):
                    raise ValueError("EIC reads require disjoint keys and slots")
                positions = [
                    job.req_context.get_offload_key_position(k) for k, _ in pairs
                ]
                if all(p is not None for p in positions):
                    pairs = [
                        pair
                        for _, pair in sorted(
                            zip(positions, pairs), key=lambda x: x[0] or 0
                        )
                    ]

            def copy(lane: RegisteredLane, start: int) -> None:
                if load:
                    with transfer.lock:
                        if (
                            transfer.first_gap is not None
                            and start >= transfer.first_gap
                        ):
                            return
                batch = pairs[start : start + width]
                keys = [k for k, _ in batch]
                try:
                    hits = lane.transfer(
                        self.data,
                        self.block_size_bytes,
                        keys,
                        [s for _, s in batch],
                        load=load,
                        deadline=transfer.deadline,
                    )
                except Exception:
                    if transfer.progress is not None:
                        with transfer.lock:
                            transfer.progress.recovery_window = None
                    raise
                if load:
                    transfer.record_read(start, keys, hits)
                else:
                    transfer.accepted.extend(
                        k for k, hit in zip(keys, hits, strict=True) if hit
                    )

            if load:
                assert self._window is not None
                self._window.run(
                    len(pairs),
                    width,
                    transfer.deadline,
                    copy,
                    speculative=job.speculative,
                )
            else:
                assert self._writer is not None
                for start in range(0, len(pairs), width):
                    copy(self._writer, start)
        except Exception as exc:
            logger.warning(
                "EIC %s failed on job %d: %s",
                "load" if load else "store",
                job.job_id,
                type(exc).__name__,
            )
        return JobResult(
            job.job_id,
            len(transfer.accepted) == len(job.keys),
            successful_keys=tuple(transfer.accepted) if load else None,
            transfer_time=time.monotonic() - started,
            transfer_bytes=len(transfer.accepted) * self.pages.payload_bytes,
        )

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, True)

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, False)

    def _submit(self, job: TransferJob, load: bool) -> None:
        assert load == job.is_promotion
        reads = sum(t.job.is_promotion for t, _ in self._pending.values())
        full = (
            reads + len(self._retired) >= self.read_limit
            if load
            else len(self._pending) - reads >= self.write_limit
        )
        allowed = not full and (
            self.access_mode.can_read
            if load
            else self.on_new_request(job.req_context).receives_stores
        )
        check_at = deadline = _deadline(self.read_ms if load else self.write_ms)
        progress = None
        if (
            allowed
            and load
            and self._cost
            and job.req_context.num_prompt_tokens is not None
        ):
            pages = len(job.keys)
            patience, budget = self._cost.budgets(
                pages, pages * 128, reads + len(self._retired)
            )
            allowed = budget > 0
            now = time.monotonic()
            check_at, deadline = now + patience, now + budget
            progress = ReadProgress(
                now,
                deadline if pages >= 2048 else None,
                (check_at, deadline)
                if self._cost.readers > 1 and pages > self.batch and patience < budget
                else None,
            )
        if allowed and self._budget is not None:
            size = len(job.keys) * self.pages.payload_bytes
            reserve = (
                max(size, self._budget.capacity_bytes // 4) if job.speculative else 0
            )
            lease = self._budget.reserve(size, reserve_bytes=reserve)
            if lease is None:
                allowed = False
            else:
                self._leases[job.job_id] = lease
        if not allowed:
            if load and not job.speculative:
                self._missing.setdefault(job.req_context.req_id, set()).update(job.keys)
            self._results.append(JobResult(job.job_id, False))
            return
        transfer = _Transfer(job, deadline, check_at, progress)
        window = self._window if load else None
        if window is not None:
            window.reserve()
        try:
            future = (self._reads if load else self._writes).submit(self._run, transfer)
        except BaseException:
            if window is not None:
                window.release()
            self._release_lease(job.job_id)
            raise
        if window is not None:
            future.add_done_callback(lambda _: window.release())
        self._pending[job.job_id] = transfer, future

    def _release_lease(self, job_id: int) -> None:
        if (lease := self._leases.pop(job_id, None)) is not None:
            lease.release()

    def _poll(self) -> None:
        for future, (job_id, releasable) in list(self._retired.items()):
            if future.done():
                self._release_lease(job_id)
                releasable.set()
                del self._retired[future]
        for job_id, (transfer, future) in list(self._pending.items()):
            job = transfer.job
            expired = (
                transfer.check_at is not None and time.monotonic() >= transfer.check_at
            )
            if job.is_promotion and (
                transfer.abandoned or (expired and not future.done())
            ):
                with transfer.lock:
                    keys = () if transfer.abandoned else tuple(transfer.accepted)
                    progress = transfer.progress
                    if (
                        not transfer.abandoned
                        and progress is not None
                        and transfer.deadline is not None
                        and (now := time.monotonic()) < transfer.deadline
                    ):
                        until = progress.retry_at(
                            now, len(job.keys), len(keys), running=future.running()
                        )
                        if (
                            until is None
                            and progress.economic_deadline is None
                            and 2 * len(keys) > len(job.keys)
                        ):
                            until = transfer.deadline
                        if until is not None:
                            transfer.check_at = min(until, transfer.deadline)
                            continue
                if keys and len(keys) == len(job.keys):
                    # All slots are ready. Let normal completion return the metrics;
                    # a full success must not carry a deferred-release event.
                    continue
                event = None
                if not future.cancel() and not future.done():
                    event = threading.Event()
                    self._retired[future] = job_id, event
                result = JobResult(
                    job_id,
                    False,
                    successful_keys=keys,
                    deferred_release=event,
                )
            elif future.done():
                result = future.result()
            elif expired and future.cancel():
                result = JobResult(job_id, False)
            else:
                continue
            if job.is_promotion and self._cost is not None:
                self._cost.observe(
                    result.transfer_bytes or 0, result.transfer_time or 0.0
                )
            if (
                job.is_promotion
                and not job.speculative
                and not result.success
                and not transfer.abandoned
            ):
                missing = self._missing.setdefault(job.req_context.req_id, set())
                missing.update(set(job.keys).difference(result.successful_keys or ()))
            elif (
                not job.is_promotion
                and self._lookup is not None
                and future.done()
                and not future.cancelled()
            ):
                self._lookup.mark_present(transfer.accepted)
            if result.deferred_release is None:
                self._release_lease(job_id)
            self._results.append(result)
            del self._pending[job_id]

    def get_finished_jobs(self) -> Iterable[JobResult]:
        self._poll()
        results, self._results = self._results, []
        return results

    def has_pending_work(self) -> bool:
        return bool(self._probes or self._pending or self._retired or self._results)

    def drain_jobs(self) -> None:
        for probe in self._probes:
            probe.cancel()
        wait(self._probes)
        self._probes.clear()
        wait([future for _, future in self._pending.values()] + list(self._retired))
        self._poll()

    def shutdown(self) -> None:
        self.drain_jobs()
        self._resources.close()
