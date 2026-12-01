# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional EIC secondary tier for identically laid out Prefill pools."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import ClassVar

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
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

logger = init_logger(__name__)


class _EicLookup(AsyncLookupManager):
    def __init__(self, tier: EicTierManager):
        self._tier = tier
        super().__init__(tier_type=tier.tier_type)

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        return self._tier.exists(keys)


class EicTierManager(SecondaryTierManager):
    """Store complete host chunks under an engine-independent content key.

    Each chunk includes the layout supplied by the primary tier. An object
    is written in one SDK call so there is no separately published manifest.
    Bound the size of registered Host memory independently of the host cache.
    The primary tier owns slot lifetime until a terminal JobResult.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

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
        cuda_id: int = 0,
        backpressure_detector: BackpressureDetector | None = None,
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
        if not 0 < ttl_seconds <= 86400 or not 0 < batch_chunks <= 64:
            raise ValueError("Invalid EIC TTL or batch size")
        if max_queued_jobs <= 0:
            raise ValueError("Invalid EIC queue capacity")
        if primary_kv_view.nbytes % self.block_size_bytes:
            raise ValueError("EIC primary region is not aligned to a whole chunk")

        if offloading_spec.blocks_per_chunk != 1:
            raise ValueError("EIC direct layout requires one GPU block per chunk")
        config = offloading_spec.config
        self._group_ranges = {
            group: tuple(
                (rank * config.worker_kv_bytes_per_block + begin,
                 rank * config.worker_kv_bytes_per_block + end)
                for rank in range(config.parallel.world_size)
                for begin, end in spans
            )
            for group, spans in config.packed_group_byte_ranges
        }
        active_groups = {group.group_id for group in offloading_spec.config.groups}
        if self._group_ranges.keys() != active_groups:
            raise ValueError("EIC ranges must cover each offloaded cache group")
        for spans in self._group_ranges.values():
            prior_end = 0
            for begin, end in spans:
                if not prior_end <= begin < end <= self.block_size_bytes:
                    raise ValueError("EIC byte ranges overlap or exceed a primary slot")
                prior_end = end
            if not spans:
                raise ValueError("EIC cache group cannot have an empty payload")
        self._staging_stride = max(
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
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self._prefix = f"vllm-eic-v1:{domain}:{digest}:"
        self._data = primary_kv_view.cast("B")
        self._batch_chunks = batch_chunks
        self._max_queued_jobs = max_queued_jobs
        self._namespace = namespace
        self._ttl_seconds = ttl_seconds

        import eic as sdk

        if sdk.__version__ != "1.7.3":
            raise ValueError("EIC secondary tier requires EIC SDK 1.7.3")
        self._sdk = sdk
        self._storage = sdk.Client()
        option = sdk.InitOption()
        option.transport_type = sdk.TransportType(2)
        option.flag_file = flags_file
        option.log_dir = log_dir
        option.log_level = sdk.LogLevel(2)
        endpoint = endpoint.removeprefix("eic://")
        if self._storage.init(instance, endpoint, option) != int(sdk.StatusCode.SUCCESS):
            self._storage.deinit()
            self._data.release()
            raise RuntimeError("EIC client initialization failed")
        try:
            self._staging = torch.empty(
                (batch_chunks, self._staging_stride), dtype=torch.uint8, pin_memory=True
            )
            self._staging_view = memoryview(self._staging.numpy()).cast("B")
            registered = sdk.IOBuffers()
            registered.append(self._staging.data_ptr(), self._staging_view.nbytes, True)
            memory_info = sdk.MemoryInfo()
            memory_info.type = sdk.MemoryType.MEMORY_CUDA
            memory_info.cuda_id = cuda_id
            if self._storage.register_memory(registered, memory_info) is not True:
                raise RuntimeError("EIC staging registration failed")
        except BaseException:
            self._storage.deinit()
            self._data.release()
            raise

        self._sdk_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eic_io")
        self._pending: dict[int, tuple[TransferJob, Future[JobResult]]] = {}
        self._rejected: list[tuple[TransferJob, JobResult]] = []
        self._lookup = _EicLookup(self)

    def _keys(self, keys: Iterable[OffloadKey]):
        vector = self._sdk.StringVector()
        for key in keys:
            vector.append(self._prefix + key.hex())
        return vector

    def _outcomes(self, status, outcome, count: int, *, missing_ok: bool) -> list[bool]:
        code = self._sdk.StatusCode
        entries = list(outcome.status_codes)
        allowed = (code.SUCCESS, code.PARTIAL_FAILED, code.KEY_NOT_EXIST)
        missing_batch = (
            missing_ok
            and status == code.FAILED
            and code.KEY_NOT_EXIST in entries
            and all(item in (code.SUCCESS, code.KEY_NOT_EXIST) for item in entries)
        )
        if len(entries) != count or (status not in allowed and not missing_batch):
            raise RuntimeError(f"EIC batch error {status}, outcomes={len(entries)}/{count}")
        return [item == code.SUCCESS for item in entries]

    def exists(self, keys: list[OffloadKey]) -> list[bool]:
        found = []
        try:
            for start in range(0, len(keys), self._batch_chunks):
                batch = keys[start : start + self._batch_chunks]
                option = self._sdk.ExistOption()
                option.ns = self._namespace
                with self._sdk_lock:
                    status, result = self._storage.mexist(self._keys(batch), option)
                found.extend(self._outcomes(status, result, len(batch), missing_ok=True))
        except Exception as exc:
            logger.warning("EIC probe failed; falling back to recomputation: %s", exc)
            found.extend([False] * (len(keys) - len(found)))
        return found

    def _copy_batch(
        self, keys: list[OffloadKey], chunk_ids: list[int], *, load: bool
    ) -> list[bool]:
        buffers = self._sdk.IOBuffers()
        for i, (key, chunk) in enumerate(zip(keys, chunk_ids, strict=True)):
            spans = self._group_ranges[get_offload_group_idx(key)]
            start = i * self._staging_stride
            nbytes = sum(end - begin for begin, end in spans)
            buffers.append(self._staging.data_ptr() + start, nbytes, True)
            if not load:
                self._copy_spans(spans, chunk, start, load=False)
        with self._sdk_lock:
            if load:
                option = self._sdk.GetOption()
                option.ns = self._namespace
                status, _, result = self._storage.mget(self._keys(keys), option, buffers)
            else:
                option = self._sdk.SetOption()
                option.ns = self._namespace
                option.ttl_second = self._ttl_seconds
                status, result = self._storage.mset(self._keys(keys), buffers, option)
        successes = self._outcomes(status, result, len(keys), missing_ok=load)
        if load:
            for i, (key, chunk, success) in enumerate(
                zip(keys, chunk_ids, successes, strict=True)
            ):
                if success:
                    spans = self._group_ranges[get_offload_group_idx(key)]
                    self._copy_spans(spans, chunk, i * self._staging_stride, load=True)
        return successes

    def _copy_spans(
        self,
        spans: tuple[tuple[int, int], ...],
        chunk: int,
        stage_offset: int,
        *,
        load: bool,
    ) -> None:
        primary_offset = chunk * self.block_size_bytes
        for start, end in spans:
            stage_end = stage_offset + end - start
            primary = slice(primary_offset + start, primary_offset + end)
            staging = slice(stage_offset, stage_end)
            if load:
                self._data[primary] = self._staging_view[staging]
            else:
                self._staging_view[staging] = self._data[primary]
            stage_offset = stage_end

    def _transfer(self, job: TransferJob, *, load: bool) -> JobResult:
        started = time.monotonic()
        successful = []
        keys = list(job.keys)
        chunks = [int(chunk) for chunk in job.chunk_ids]
        if len(keys) != len(chunks) or any(
            chunk < 0 or (chunk + 1) * self.block_size_bytes > self._data.nbytes
            for chunk in chunks
        ):
            raise ValueError("EIC job covers an invalid primary cache slot")
        try:
            for start in range(0, len(keys), self._batch_chunks):
                stop = start + self._batch_chunks
                batch = keys[start:stop]
                stored = self._copy_batch(batch, chunks[start:stop], load=load)
                successful.extend(key for key, ok in zip(batch, stored, strict=True) if ok)
        except Exception as exc:
            logger.warning("EIC transfer %s failed: %s", job.job_id, exc)
        return JobResult(
            job_id=job.job_id,
            success=len(successful) == len(keys),
            successful_keys=tuple(successful) if load else None,
            transfer_time=time.monotonic() - started,
            transfer_bytes=sum(
                end - begin
                for key in successful
                for begin, end in self._group_ranges[get_offload_group_idx(key)]
            ),
        )

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        found = self._lookup.lookup(key, req_context)
        if found is None:
            return LookupResult.RETRY
        return LookupResult.HIT if found else LookupResult.MISS

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=False)

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=True)

    def _submit(self, job: TransferJob, *, load: bool) -> None:
        if len(self._pending) >= self._max_queued_jobs:
            self._rejected.append((job, JobResult(job_id=job.job_id, success=False)))
            return
        self._pending[job.job_id] = job, self._executor.submit(self._transfer, job, load=load)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results, self._rejected = self._rejected, []
        for job_id, (job, future) in list(self._pending.items()):
            if not future.done():
                continue
            del self._pending[job_id]
            try:
                result = future.result()
            except Exception:
                logger.exception("Unexpected EIC failure on job %s", job_id)
                result = JobResult(job_id=job_id, success=False)
            results.append((job, result))

        for job, result in results:
            if job.is_promotion and not result.success:
                self._lookup.mark_miss(set(job.keys) - set(result.successful_keys or ()))
            yield result

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup.flush()

    def has_pending_work(self) -> bool:
        return bool(self._pending or self._rejected)

    def drain_jobs(self) -> None:
        wait([future for _, future in self._pending.values()])

    def shutdown(self) -> None:
        self._lookup.shutdown()
        self._executor.shutdown(wait=True)
        if self._storage.deinit() != int(self._sdk.StatusCode.SUCCESS):
            raise RuntimeError("EIC deinitialization failed")
        self._staging_view.release()
        self._data.release()
