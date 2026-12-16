# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, single-writer rank summaries of model forward submission."""

from __future__ import annotations

import mmap
import os
import struct
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch

_EVENT_SLOTS = 16
_SAMPLE_DELAY = 2
_RECORDS = 8192
_SEQUENCE = struct.Struct("<Q")
_PAYLOAD = struct.Struct("<QQQIIIIIIq")
_RECORD_BYTES = _SEQUENCE.size + _PAYLOAD.size
_UNKNOWN_PADDING = (1 << 32) - 1
_DUMMY_FLAG = 1 << 31


@dataclass(slots=True)
class _Forward:
    step: int
    slot: int
    start_ns: int
    actual_tokens: int
    padded_tokens: int
    pcp_padding: int
    graph_padding: int
    num_reqs: int
    graph_mode: int
    is_dummy: bool
    launch_ns: int = 0


class ForwardStepRing:
    """Record the forward stream and publish completed samples to shared memory.

    A single model-runner thread owns the events and the ring. A reader copies
    the payload between two matching even sequence reads. A changed or odd
    sequence means the reader must discard that copy. Sequence zero is empty.

    Steps delayed by unready events can be dropped when the event ring fills.
    CUDA event timing and host timings describe the forward boundary only.
    """

    def __init__(self, rank: int, directory: Path = Path("/dev/shm")):
        self._path = directory / f"vllm_step_ring_r{rank}.bin"
        self._events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(_EVENT_SLOTS)
        ]
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                os.ftruncate(fd, _RECORD_BYTES * _RECORDS)
                self._ring = mmap.mmap(fd, 0)
            except BaseException:
                self._path.unlink()
                raise
        finally:
            os.close(fd)
        self._step = 0
        self._pending: deque[_Forward] = deque()
        self._busy_slots: set[int] = set()
        self._previous: _Forward | None = None

    def begin(
        self,
        actual_tokens: int,
        padded_tokens: int,
        num_reqs: int,
        graph_mode: int,
        *,
        pcp: bool,
        pcp_tokens_before_graph: int | None = None,
        is_dummy: bool = False,
    ) -> _Forward | None:
        self._step += 1
        self._harvest()
        slot = self._step & (_EVENT_SLOTS - 1)
        if slot in self._busy_slots:
            return None
        padding = padded_tokens - actual_tokens
        pcp_padding = padding if pcp else 0
        graph_padding = padding if graph_mode else 0
        if pcp and graph_mode:
            if pcp_tokens_before_graph is None:
                pcp_padding = graph_padding = _UNKNOWN_PADDING
            else:
                pcp_padding = pcp_tokens_before_graph - actual_tokens
                graph_padding = padded_tokens - pcp_tokens_before_graph
        sample = _Forward(
            self._step,
            slot,
            time.monotonic_ns(),
            actual_tokens,
            padded_tokens,
            pcp_padding,
            graph_padding,
            num_reqs,
            graph_mode,
            is_dummy,
        )
        self._events[slot][0].record()
        return sample

    def end(self, sample: _Forward | None) -> None:
        if sample is None:
            return
        self._events[sample.slot][1].record()
        sample.launch_ns = time.monotonic_ns() - sample.start_ns
        self._busy_slots.add(sample.slot)
        self._pending.append(sample)

    def _harvest(self) -> None:
        if not self._pending:
            return
        sample = self._pending[0]
        start, end = self._events[sample.slot]
        if self._step - sample.step < _SAMPLE_DELAY or not end.query():
            return
        self._pending.popleft()
        prev = self._previous
        gap_ns = -1
        if prev is not None:
            if prev.step + 1 == sample.step:
                gap_ns = round(self._events[prev.slot][1].elapsed_time(start) * 1e6)
            self._busy_slots.remove(prev.slot)
        self._previous = sample
        forward_ns = round(start.elapsed_time(end) * 1e6)
        offset = (sample.step % _RECORDS) * _RECORD_BYTES
        sequence = sample.step * 2
        _SEQUENCE.pack_into(self._ring, offset, sequence | 1)
        _PAYLOAD.pack_into(
            self._ring,
            offset + _SEQUENCE.size,
            sample.start_ns,
            sample.launch_ns,
            forward_ns,
            sample.actual_tokens,
            sample.padded_tokens,
            sample.pcp_padding,
            sample.graph_padding,
            sample.num_reqs,
            sample.graph_mode | (_DUMMY_FLAG if sample.is_dummy else 0),
            gap_ns,
        )
        _SEQUENCE.pack_into(self._ring, offset, sequence)

    def close(self) -> None:
        self._ring.close()
        self._path.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class ForwardStepRecord:
    step_id: int
    start_ns: int
    launch_ns: int
    gpu_forward_ns: int
    num_tokens_actual: int
    num_tokens_padded: int
    pcp_pad_tokens: int | None
    cudagraph_num_paddings: int | None
    num_reqs: int
    cudagraph_mode: int
    inter_forward_gap_gpu_ns: int | None
    is_dummy: bool = False

    @property
    def capture_bucket(self) -> int | None:
        return self.num_tokens_padded if self.cudagraph_mode else None


def read_forward_step_ring(path: Path) -> dict[int, ForwardStepRecord]:
    """Read the records whose writer sequence remained stable during the copy."""
    records = {}
    with (
        path.open("rb") as fd,
        mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as ring,
    ):
        if len(ring) != _RECORDS * _RECORD_BYTES:
            raise ValueError(f"Invalid forward step ring size for {path}")
        for offset in range(0, len(ring), _RECORD_BYTES):
            (before,) = _SEQUENCE.unpack_from(ring, offset)
            if not before or before & 1:
                continue
            payload = ring[offset + _SEQUENCE.size : offset + _RECORD_BYTES]
            (after,) = _SEQUENCE.unpack_from(ring, offset)
            if before != after:
                continue
            (
                start_ns,
                launch_ns,
                gpu_forward_ns,
                actual_tokens,
                padded_tokens,
                pcp_padding,
                graph_padding,
                num_reqs,
                graph_mode,
                gap_ns,
            ) = _PAYLOAD.unpack(payload)
            step_id = before // 2
            records[step_id] = ForwardStepRecord(
                step_id,
                start_ns,
                launch_ns,
                gpu_forward_ns,
                actual_tokens,
                padded_tokens,
                None if pcp_padding == _UNKNOWN_PADDING else pcp_padding,
                None if graph_padding == _UNKNOWN_PADDING else graph_padding,
                num_reqs,
                graph_mode & ~_DUMMY_FLAG,
                None if gap_ns < 0 else gap_ns,
                bool(graph_mode & _DUMMY_FLAG),
            )
    return records
