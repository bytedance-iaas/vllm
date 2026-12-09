# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse CUDA event samples of the PCP eager step outside model forward."""

from __future__ import annotations

import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import torch

_SAMPLE_INTERVAL = 64
_RECORDS = 256
_SEQUENCE = struct.Struct("<Q")
_PAYLOAD = struct.Struct("<QQQQQQ")
_STRIDE = _SEQUENCE.size + _PAYLOAD.size


@dataclass(frozen=True, slots=True)
class EagerStageRecord:
    eager_step: int
    cpu_begin_ns: int
    input_gpu_ns: int
    forward_gpu_ns: int
    sampler_gpu_ns: int
    draft_gpu_ns: int
    cpu_submit_ns: int


class EagerStageSampler:
    """Sample one in 64 eager steps without waiting on any CUDA event."""

    def __init__(self, rank: int, directory: Path = Path("/dev/shm")) -> None:
        self._path = directory / f"vllm_eager_stage_r{rank}.bin"
        self._events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                os.ftruncate(fd, _RECORDS * _STRIDE)
                self._ring = mmap.mmap(fd, 0)
            except BaseException:
                self._path.unlink()
                raise
        finally:
            os.close(fd)
        self._eligible_steps = 0
        self._sample_step = 0
        self._active = False
        self._pending = False
        self._cpu_begin_ns = 0
        self._cpu_submit_ns = 0

    def begin(self, *, eager: bool) -> None:
        self._active = False
        if not eager:
            return
        self._eligible_steps += 1
        if self._pending and self._eligible_steps - self._sample_step >= 2:
            self._harvest()
        if self._pending or self._eligible_steps % _SAMPLE_INTERVAL:
            return
        self._sample_step = self._eligible_steps
        self._active = True
        self._cpu_begin_ns = time.monotonic_ns()
        self._events[0].record()

    def forward_start(self) -> None:
        if self._active:
            self._events[1].record()

    def forward_end(self) -> None:
        if self._active:
            self._events[2].record()

    def sampler_end(self) -> None:
        if self._active:
            self._events[3].record()

    def end(self) -> None:
        if self._active:
            self._events[4].record()
            self._cpu_submit_ns = time.monotonic_ns() - self._cpu_begin_ns
            self._pending = True
            self._active = False

    def _harvest(self) -> None:
        if not self._events[-1].query():
            return
        elapsed = tuple(
            round(start.elapsed_time(end) * 1e6)
            for start, end in zip(self._events[:-1], self._events[1:], strict=True)
        )
        offset = (self._sample_step // _SAMPLE_INTERVAL % _RECORDS) * _STRIDE
        sequence = self._sample_step * 2
        _SEQUENCE.pack_into(self._ring, offset, sequence | 1)
        _PAYLOAD.pack_into(
            self._ring,
            offset + _SEQUENCE.size,
            self._cpu_begin_ns,
            *elapsed,
            self._cpu_submit_ns,
        )
        _SEQUENCE.pack_into(self._ring, offset, sequence)
        self._pending = False

    def close(self) -> None:
        self._ring.close()
        self._path.unlink(missing_ok=True)


def read_eager_stage_ring(path: Path) -> dict[int, EagerStageRecord]:
    results = {}
    with path.open("rb") as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as ring:
        if len(ring) != _STRIDE * _RECORDS:
            raise ValueError(f"Invalid eager stage ring size for {path}")
        for offset in range(0, len(ring), _STRIDE):
            (seq,) = _SEQUENCE.unpack_from(ring, offset)
            if not seq or seq & 1:
                continue
            payload = ring[offset + _SEQUENCE.size : offset + _STRIDE]
            if _SEQUENCE.unpack_from(ring, offset)[0] == seq:
                results[seq // 2] = EagerStageRecord(seq // 2, *_PAYLOAD.unpack(payload))
    return results
