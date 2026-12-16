# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse CUDA event samples of the PCP eager step outside model forward."""

from __future__ import annotations

import mmap
import os
import struct
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import torch

_SAMPLE_INTERVAL = 64
_RECORDS = 256
_SEQUENCE = struct.Struct("<Q")
_MAX_MOE_LAYERS = 40
_MAX_MOE_OFFSETS = 513
_EXPORTED_EXPERTS_PER_RANK = 48
_PAYLOAD = struct.Struct("<QQQQQQIIIII")
_EXPERT_COUNTS = struct.Struct(f"<{_MAX_MOE_LAYERS * _EXPORTED_EXPERTS_PER_RANK}I")
_STRIDE = _SEQUENCE.size + _PAYLOAD.size + _EXPERT_COUNTS.size
active_moe_padding_sample: ContextVar[EagerStageSampler | None] = ContextVar(
    "active_moe_padding_sample", default=None
)


@dataclass(frozen=True, slots=True)
class EagerStageRecord:
    eager_step: int
    cpu_begin_ns: int
    input_gpu_ns: int
    forward_gpu_ns: int
    sampler_gpu_ns: int
    draft_gpu_ns: int
    cpu_submit_ns: int
    sampled_moe_layers: int
    moe_valid_routes: int
    moe_w13_tile_rows: int
    moe_w2_tile_rows: int
    has_full_local_expert_counts: int
    moe_expert_counts_by_layer: tuple[tuple[int, ...], ...]


class EagerStageSampler:
    """Sample one in 64 eager steps without waiting on any CUDA event."""

    def __init__(
        self,
        rank: int,
        directory: Path = Path("/dev/shm"),
        *,
        padding_device: torch.device | None = None,
    ) -> None:
        self._path = directory / f"vllm_eager_stage_r{rank}.bin"
        self._events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        self._moe_offsets = None
        self._host_moe_offsets = None
        self._moe_shapes: list[tuple[int, int, int]] = []
        if padding_device is not None:
            shape = (_MAX_MOE_LAYERS, _MAX_MOE_OFFSETS)
            self._moe_offsets = torch.empty(
                shape, dtype=torch.int32, device=padding_device
            )
            self._host_moe_offsets = torch.empty(
                shape, dtype=torch.int32, pin_memory=True
            )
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
        self._moe_shapes.clear()
        self._cpu_begin_ns = time.monotonic_ns()
        self._events[0].record()

    def forward_start(self) -> None:
        if self._active:
            self._events[1].record()

    def forward_end(self) -> None:
        if self._active:
            self._events[2].record()
            if self._moe_shapes:
                assert self._moe_offsets is not None
                assert self._host_moe_offsets is not None
                rows = len(self._moe_shapes)
                self._host_moe_offsets[:rows].copy_(
                    self._moe_offsets[:rows], non_blocking=True
                )

    def capture_moe_padding(self, offsets: torch.Tensor, w13: int, w2: int) -> None:
        if self._moe_offsets is None:
            return
        row, width = len(self._moe_shapes), offsets.numel()
        if row >= _MAX_MOE_LAYERS or not 1 < width <= _MAX_MOE_OFFSETS:
            return
        self._moe_offsets[row, :width].copy_(offsets.view(-1))
        self._moe_shapes.append((width, w13, w2))

    def _moe_padding(self) -> tuple[int, int, int, int, list[int]]:
        """Calculate per-expert M-tile geometry from completed host offsets."""
        if not self._moe_shapes:
            return 0, 0, 0, 0, []
        assert self._host_moe_offsets is not None
        valid_routes = w13_rows = w2_rows = 0
        export_counts = len(self._moe_shapes) == _MAX_MOE_LAYERS and all(
            width == _EXPORTED_EXPERTS_PER_RANK + 1 for width, _, _ in self._moe_shapes
        )
        counts = []
        for row, (width, w13, w2) in enumerate(self._moe_shapes):
            offsets = self._host_moe_offsets[row, :width].tolist()
            valid_routes += offsets[-1] - offsets[0]
            for start, end in zip(offsets[:-1], offsets[1:], strict=True):
                routes = end - start
                if export_counts:
                    counts.append(routes)
                w13_rows += (routes + w13 - 1) // w13 * w13
                w2_rows += (routes + w2 - 1) // w2 * w2
        return len(self._moe_shapes), valid_routes, w13_rows, w2_rows, counts

    def run_eager(self, model, model_inputs):
        if not self._active or self._moe_offsets is None:
            return model(**model_inputs)
        token = active_moe_padding_sample.set(self)
        try:
            return model(**model_inputs)
        finally:
            active_moe_padding_sample.reset(token)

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
        layers, routes, w13, w2, counts = self._moe_padding()
        _SEQUENCE.pack_into(self._ring, offset, sequence | 1)
        _PAYLOAD.pack_into(
            self._ring,
            offset + _SEQUENCE.size,
            self._cpu_begin_ns,
            *elapsed,
            self._cpu_submit_ns,
            layers,
            routes,
            w13,
            w2,
            bool(counts),
        )
        if counts:
            _EXPERT_COUNTS.pack_into(
                self._ring, offset + _SEQUENCE.size + _PAYLOAD.size, *counts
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
                fields = _PAYLOAD.unpack_from(payload)
                counts = ()
                if fields[-1]:
                    flat = _EXPERT_COUNTS.unpack_from(payload, _PAYLOAD.size)
                    counts = tuple(
                        flat[i : i + _EXPORTED_EXPERTS_PER_RANK]
                        for i in range(0, len(flat), _EXPORTED_EXPERTS_PER_RANK)
                    )
                results[seq // 2] = EagerStageRecord(seq // 2, *fields, counts)
    return results
