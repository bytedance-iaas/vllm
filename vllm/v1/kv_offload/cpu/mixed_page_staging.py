# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy long pinned host runs with DMA, then scatter their individual KV fields."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from .peer_staging import PeerPageExchange

_MAX_STAGE_BYTES = 112 * 1024**2
_MIN_TRANSFER_BYTES = 16 * 1024**2


@triton.jit(do_not_specialize=["begin", "count", "num_pages"])
def _scatter(
    buffer,
    destinations,
    begin,
    count,
    num_pages,
    STRIDE: tl.constexpr,
    OFFSETS: tl.constexpr,
    LENGTHS: tl.constexpr,
    TILE: tl.constexpr,
    RAW: tl.constexpr = False,
):
    if RAW:
        buffer = tl.multiple_of(buffer.to(tl.pointer_type(tl.int64)), 16)
    lanes = tl.arange(0, TILE)
    for row in tl.range(tl.program_id(0), count, tl.num_programs(0), num_stages=1):
        for f in tl.static_range(len(LENGTHS)):
            dst = tl.load(destinations + f * num_pages + begin + row).to(
                tl.pointer_type(tl.int64)
            )
            for k in tl.static_range(0, LENGTHS[f], TILE):
                mask = lanes + k < LENGTHS[f]
                data = tl.load(
                    buffer + row * STRIDE + OFFSETS[f] + k + lanes, mask, other=0
                )
                tl.store(dst + k + lanes, data, mask)


def _plan_runs(
    ids: np.ndarray, capacity: int, registration_rows: np.ndarray, num_rows: int
):
    """Sort destination columns with their source slots. A DMA run never crosses
    a hole, a tile boundary or the start of a new host registration.
    """
    order = ids.argsort(kind="stable")
    slots = ids[order]
    if len(slots) and (slots[0] < 0 or slots[-1] >= num_rows):
        raise ValueError("Mixed-page source slot is outside the host region")
    breaks = np.diff(slots) != 1
    breaks[capacity - 1 :: capacity] = True
    breaks |= np.isin(slots[1:], registration_rows)
    stops = (np.flatnonzero(breaks) + 1).tolist()
    if len(stops) > 2 * (len(ids) // capacity + 1) + 8:
        return None
    return order, slots, [*stops, len(slots)]


class MixedPageStager:
    """One scratch tile per regular ordered load handler; never shared with
    stores or expedited loads. The handler joins its preceding transfer before
    reusing the tile and drains before unregistering the source memory.
    """

    @classmethod
    def from_views(
        cls, fields: Sequence[torch.Tensor], registrations: list[int]
    ) -> MixedPageStager | None:
        first = fields[0]
        stride = first.stride(0)
        widths = tuple(t.size(1) for t in fields)
        width = sum(widths)
        if stride not in (width, round_up(width, 4096)) or not width:
            return None
        base = first.data_ptr()
        offset = 0
        for t, size in zip(fields, widths):
            if (
                t.dtype != torch.int8
                or t.ndim != 2
                or t.size(0) != len(first)
                or t.stride() != (stride, 1)
                or size % 8
                or not size
                or t.data_ptr() != base + offset
                or t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
            ):
                return None
            offset += size
        return cls(
            first.as_strided((len(first), width), (stride, 1)), widths, registrations
        )

    def __init__(
        self, host: torch.Tensor, widths: tuple[int, ...], registrations: list[int]
    ):
        self.peer: PeerPageExchange | None = None
        self.host = host
        self.widths = tuple(w // 8 for w in widths)
        self.offsets = tuple(sum(self.widths[:i]) for i in range(len(widths)))
        self.capacity = _MAX_STAGE_BYTES // host.stride(0)
        self.buffer: torch.Tensor | None = None
        # Deferred pinning populates this list before the worker becomes ready.
        self.registrations = registrations
        self.registration_rows: np.ndarray | None = None

    def large_enough(self, n: int) -> bool:
        return n * self.host.size(1) >= _MIN_TRANSFER_BYTES

    def try_load(self, ids: np.ndarray, dst: torch.Tensor, job_id: int = -1) -> bool:
        n = len(ids)
        peer = self.peer
        if peer is not None and peer.failed:
            peer.abort(job_id)
        if not self.capacity or not self.large_enough(n):
            return False
        stride = self.host.stride(0)
        if self.registration_rows is None:
            offsets = sorted(addr - self.host.data_ptr() for addr in self.registrations)
            if not offsets or offsets[0] != 0 or any(o % stride for o in offsets):
                if peer is not None:
                    peer.agree(job_id, np.ascontiguousarray(ids), False)
                return False
            self.registration_rows = np.asarray(offsets[1:], dtype=np.int64) // stride
        plan = _plan_runs(ids, self.capacity, self.registration_rows, len(self.host))
        if plan is None:
            if peer is not None:
                peer.agree(job_id, np.ascontiguousarray(ids), False)
            return False
        order, slots, stops = plan
        if peer is None and self.buffer is None:
            try:
                self.buffer = torch.empty(
                    self.capacity * stride, device="cuda", dtype=torch.int8
                )
            except torch.cuda.OutOfMemoryError:
                self.capacity = 0
                return False  # no copy has been submitted
        # v0.35 resolves each field independently, including the two indexer
        # halves. Never infer a destination from another layer's pointer.
        addresses = torch.empty(
            (len(self.widths), n), dtype=torch.int64, pin_memory=True
        )
        np.take(
            dst.numpy().reshape(len(self.widths), n),
            order,
            axis=1,
            out=addresses.numpy(),
        )
        targets = addresses.to("cuda", non_blocking=True)
        if peer is not None:
            stream = torch.cuda.current_stream()
            stops_np = np.asarray(stops)
            peer.stage_local(
                self.host, slots, stops_np, 0, min(n, self.capacity), stream
            )
            if not peer.agree(job_id, slots, True):
                return False
            for begin in range(0, n, self.capacity):
                count = min(self.capacity, n - begin)
                peer.copy_tile(self.host, slots, stops_np, begin, count, stream)
                self._scatter(peer.ptr, targets, begin, count, n)
                peer.release_tile(stream)
            return True
        assert self.buffer is not None
        begin = start = 0
        for stop in stops:
            length = (stop - start - 1) * stride + self.host.size(1)
            pos = (start - begin) * stride
            source = self.host[int(slots[start])].as_strided((length,), (1,))
            self.buffer[pos : pos + length].copy_(source, non_blocking=True)
            start = stop
            if stop - begin == self.capacity or stop == n:
                count = stop - begin
                self._scatter(self.buffer.view(torch.int64), targets, begin, count, n)
                begin = stop
        return True

    def _scatter(
        self,
        src: int | torch.Tensor,
        targets: torch.Tensor,
        begin: int,
        count: int,
        n: int,
    ) -> None:
        _scatter[(min(count, 32),)](
            src,
            targets,
            begin,
            count,
            n,
            self.host.stride(0) // 8,
            self.offsets,
            self.widths,
            1024,
            RAW=isinstance(src, int),
            num_warps=4,
        )
