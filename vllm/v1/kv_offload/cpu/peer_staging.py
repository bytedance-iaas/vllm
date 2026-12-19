# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distribute replicated, single-copy host pages below one PCIe switch."""

from __future__ import annotations

import os
import time
from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.shm_broadcast import (
    ShmRingBuffer,
    memory_fence,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .mixed_page_staging import MixedPageStager
    from .shared_offload_region import SharedOffloadRegion

logger = init_logger(__name__)


def _switch_groups(uuids: list[str]) -> list[tuple[int, ...]]:
    from vllm.utils.import_utils import import_pynvml

    nvml = import_pynvml()
    nvml.nvmlInit()
    try:
        devices = [nvml.nvmlDeviceGetHandleByUUID(u) for u in uuids]
        return [
            tuple(
                j
                for j, other in enumerate(devices)
                if i == j
                or nvml.nvmlDeviceGetTopologyCommonAncestor(dev, other)
                == nvml.NVML_TOPOLOGY_SINGLE
            )
            for i, dev in enumerate(devices)
        ]
    finally:
        nvml.nvmlShutdown()


def _partitioned(groups: list[tuple[int, ...]]) -> bool:
    # A non-clique, an asymmetric view, or unequal stripes cannot share a
    # common transfer plan. Each rank must be in exactly one complete group.
    return (
        bool(groups)
        and len(groups[0]) > 1
        and all(
            len(g) == len(groups[0]) == len(set(g))
            and i in g
            and all(0 <= j < len(groups) and groups[j] == g for j in g)
            for i, g in enumerate(groups)
        )
    )


def stripe_rows(begin: int, count: int, stripe: int, width: int) -> tuple[int, int]:
    """Half-open interval owned by this rank in a possibly partial tile."""
    # Split the remainder across ranks. In particular, no sender handles
    # more than one extra row, and a partial stripe never reads padding.
    rows, remainder = divmod(count, width)
    left = begin + stripe * rows + min(stripe, remainder)
    return left, left + rows + int(stripe < remainder)


def _gather(group, item):
    items = [None] * dist.get_world_size(group)
    dist.all_gather_object(items, item, group=group)
    return items


class _TileFence:
    """Publish IPC event records only to the ranks that will wait on them.

    One byte per writer, on separate cache lines. After publishing phase N
    a worker cannot finish N+1 until everyone has at least published N+1.
    A reader waiting at N may therefore see N or N+1, even across wrap.
    CUDA events still carry the device ordering and payload visibility.
    """

    _LINE = 64

    def __init__(self, ring: ShmRingBuffer, rank: int, peers: tuple[int, ...]):
        self.ring = ring
        self.offset = self._LINE * rank
        self.peers = [self._LINE * p for p in peers]
        self.phase = 0
        # Access the mapping at setup so attach failures are collective.
        assert ring.shared_memory.buf is not None
        ring.shared_memory.buf[self.offset] = 0

    def publish(self) -> None:
        buf = self.ring.shared_memory.buf
        assert buf is not None
        self.phase = (self.phase + 1) & 255
        memory_fence()
        buf[self.offset] = self.phase
        memory_fence()
        valid = (self.phase, (self.phase + 1) & 255)
        start = time.monotonic()
        for peer in self.peers:
            while buf[peer] not in valid:
                elapsed = time.monotonic() - start
                if elapsed >= 10.0:
                    # The IPC streams may already have enqueued writes.
                    # Local fallback after this point would race those writes.
                    raise TimeoutError("PCP tile event publication stalled")
                if elapsed > 0.0002:
                    os.sched_yield()
                memory_fence()
        memory_fence()


class PeerPageExchange:
    """One dedicated allocation per rank, exported only within this engine.

    The scheduler broadcasts the same ordered load jobs to the whole PCP
    group. The group is limited to one host and a single shared file. All
    CPU collectives here run in that job order on the worker thread. Each
    GPU covers a disjoint part of the tile and sends to its switch peers.
    Only the local scatter sees that worker's destination block table.
    """

    @classmethod
    def connect(
        cls,
        stager: MixedPageStager | None,
        region: SharedOffloadRegion | None,
        pinned: bool,
    ) -> PeerPageExchange | None:
        from vllm.distributed import get_pcp_group
        from vllm.distributed.parallel_state import in_the_same_node_as

        pcp = get_pcp_group()
        group = pcp.cpu_group
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        if (
            world < 2
            or world != dist.get_world_size()
            or not all(in_the_same_node_as(group, 0))
        ):
            return None
        info = None
        if stager is not None and region is not None and pinned and region.rank == 0:
            try:
                from cuda.bindings import runtime

                device = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(device)
                uid = "GPU-" + str(props.uuid).removeprefix("GPU-")
                assert region.fd is not None
                stat = os.fstat(region.fd)
                if (
                    stat.st_size != region.total_size_bytes
                    or stager.host.data_ptr() != region.base_tensor.data_ptr()
                ):
                    raise ValueError("PCP staging requires a single complete mapping")
                info = (
                    uid,
                    device,
                    (
                        stat.st_dev,
                        stat.st_ino,
                        stager.host.shape,
                        stager.stride,
                        stager.offsets,
                        stager.lengths,
                    ),
                )
            except Exception:
                logger.warning("Unable to certify PCP page staging", exc_info=True)
        members = _gather(group, info)
        if info is None or any(m is None or m[2] != info[2] for m in members):
            return None
        assert stager is not None
        uuids = [m[0] for m in members]
        if len(set(uuids)) != world:
            return None
        groups = None
        try:
            topology = _switch_groups(uuids)
            if (
                _partitioned(topology)
                and stager.capacity > 0
                and all(
                    torch.cuda.can_device_access_peer(device, members[j][1])
                    and str(
                        torch.cuda.get_device_properties(members[j][1]).uuid
                    ).removeprefix("GPU-")
                    == uuids[j][4:]
                    for j in topology[rank]
                    if j != rank
                )
            ):
                groups = topology
        except Exception:
            logger.warning("Unable to certify PCP PCIe switch", exc_info=True)
        votes = _gather(group, groups)
        if groups is None or any(v != groups for v in votes):
            return None
        self = cls(group, rank, groups[rank], runtime)
        # Always report local setup errors before opening peer views. A
        # single worker must not elect to use the fallback unilaterally.
        handles = None
        try:
            self.ptr, handle = ops.allocate_shared_buffer_and_handle(
                stager.capacity * stager.stride
            )
            self.events = [torch.cuda.Event(interprocess=True) for _ in range(2)]
            ring = (
                ShmRingBuffer(world - 1, _TileFence._LINE, world) if rank == 0 else None
            )
            handles = (
                handle,
                [e.ipc_handle() for e in self.events],
                ring.handle() if ring is not None else None,
            )
        except Exception:
            logger.warning("PCP page allocation failed", exc_info=True)
        records = _gather(group, handles)
        opened = False
        if all(r is not None for r in records):
            try:
                if rank != 0:
                    ring = ShmRingBuffer(*records[0][2])
                assert ring is not None
                self.fence = _TileFence(ring, rank, self.neighbors)
                for j in self.neighbors:
                    handle, events, _ = records[j]
                    self.imports.append(ops.open_mem_handle(handle))
                    for queue, raw in zip(self.waits, events):
                        queue.append(torch.cuda.Event.from_ipc_handle(device, raw))
                opened = True
            except Exception:
                logger.warning("PCP page import failed", exc_info=True)
        if not all(_gather(group, opened)):
            self.close()
            return None
        logger.info(
            "PCP peer staging enabled rank=%d switch=%s tile=%d",
            rank,
            groups[rank],
            stager.capacity,
        )
        return self

    def __init__(self, group, rank, members, runtime):
        self.group = group
        self.runtime = runtime
        self.stripe = members.index(rank)
        self.width = len(members)
        self.neighbors = members[self.stripe + 1 :] + members[: self.stripe]
        self.ptr = 0
        self.used = False
        self.fence: _TileFence | None = None
        self.imports: list[int] = []
        self.events: list[torch.cuda.Event] = []
        self.waits: list[list[torch.cuda.Event]] = [[], []]
        self.check = torch.empty(3, dtype=torch.int64, device="cpu")
        self.checks = [
            torch.empty_like(self.check) for _ in range(dist.get_world_size(group))
        ]

    def agree(self, job_id: int, slots: np.ndarray, eligible: bool) -> bool:
        from hashlib import blake2b

        # Never share destinations. Verify that the source slots in the
        # broadcast job still match, including any change to fragmentation.
        digest = blake2b(slots, digest_size=8).digest()
        self.check.numpy()[:] = (
            job_id,
            len(slots) if eligible else -1,
            int.from_bytes(digest, "little", signed=True),
        )
        dist.all_gather(self.checks, self.check, group=self.group)
        return eligible and all(torch.equal(self.check, x) for x in self.checks)

    def _check(self, err) -> None:
        if err != self.runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"PCP page transfer failed: {err}")

    def stage_local(
        self,
        host: torch.Tensor,
        slots: np.ndarray,
        boundaries: np.ndarray,
        begin: int,
        count: int,
        stream: torch.cuda.Stream,
    ) -> None:
        # The handler chains each stream behind its previous end event.
        # Previous inbound writes completed before our local scatter, and
        # peers never read this allocation. A local stripe can overlap the
        # job agreement or a prior peer's scatter. No remote writes yet.
        rt = self.runtime
        stride = host.stride(0)
        left, right = stripe_rows(begin, count, self.stripe, self.width)
        if left < right:
            base = (left - begin) * stride
            start = left
            cuts = boundaries[(boundaries > left) & (boundaries < right)]
            for end in [*cuts.tolist(), right]:
                size = (end - start - 1) * stride + host.size(1)
                self._check(
                    rt.cudaMemcpyAsync(
                        self.ptr + base + (start - left) * stride,
                        host.data_ptr() + int(slots[start]) * stride,
                        size,
                        rt.cudaMemcpyKind.cudaMemcpyHostToDevice,
                        stream.cuda_stream,
                    )[0]
                )
                start = end

    def copy_tile(
        self,
        host: torch.Tensor,
        slots: np.ndarray,
        boundaries: np.ndarray,
        begin: int,
        count: int,
        stream: torch.cuda.Stream,
    ) -> None:
        assert self.fence is not None
        if begin:
            self.stage_local(host, slots, boundaries, begin, count, stream)
        # The job agreement already publishes the previous release for
        # tile zero. Other tiles join only the peers sharing this scratch.
        if self.used:
            if begin:
                self.fence.publish()
            for event in self.waits[1]:
                event.wait(stream)
        rt = self.runtime
        stride = host.stride(0)
        left, right = stripe_rows(begin, count, self.stripe, self.width)
        if left < right:
            base = (left - begin) * stride
            size = (right - left - 1) * stride + host.size(1)
            for ptr in self.imports:
                self._check(
                    rt.cudaMemcpyAsync(
                        ptr + base,
                        self.ptr + base,
                        size,
                        rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                        stream.cuda_stream,
                    )[0]
                )
        # Tail ranks with no valid row participate in both phases too.
        self.events[0].record(stream)
        self.fence.publish()
        for event in self.waits[0]:
            event.wait(stream)

    def release_tile(self, stream: torch.cuda.Stream) -> None:
        self.events[1].record(stream)
        if not self.used:
            self.used = True
            logger.info(
                "PCP peer staging submitted (%d local peers)", len(self.imports)
            )

    def close(self) -> None:
        # Handler shutdown has drained all ordered streams. In a failed
        # process group prefer context teardown to freeing live IPC storage.
        if not dist.is_initialized():
            return
        dist.monitored_barrier(group=self.group, timeout=timedelta(seconds=10))
        for ptr in self.imports:
            self._check(self.runtime.cudaIpcCloseMemHandle(ptr)[0])
        self.imports.clear()
        self.waits.clear()
        dist.monitored_barrier(group=self.group, timeout=timedelta(seconds=10))
        self.fence = None
        self.events.clear()
        if self.ptr:
            ops.free_shared_buffer(self.ptr)
            self.ptr = 0
