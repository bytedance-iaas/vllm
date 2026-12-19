# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage long runs of host pages with DMA, then scatter only owned KV fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from .peer_staging import PeerPageExchange

# Bound temporary memory per asynchronous load stream chain. A larger tile
# cannot hide its scatter or improve the copy-engine bandwidth on SM120.
_MAX_STAGE_BYTES = 112 * 1024**2
_MIN_TRANSFER_BYTES = 16 * 1024**2
_SCATTER_PROGRAMS = 32


@triton.jit(do_not_specialize=["begin", "count", "num_pages"])
def _stage_scatter_kernel(
    buffer,
    destinations,
    begin,
    count,
    num_pages,
    STRIDE: tl.constexpr,
    OFFSETS: tl.constexpr,
    LENGTHS: tl.constexpr,
    GROUPS: tl.constexpr,
    DELTAS: tl.constexpr,
    FIELDS: tl.constexpr,
    TILE: tl.constexpr,
    RAW: tl.constexpr = False,
):
    if RAW:
        buffer = tl.multiple_of(buffer.to(tl.pointer_type(tl.int64)), 16)
    # One persistent program walks independent whole pages. Padded bytes
    # between pages and unrelated layers on shared device rows are untouched.
    lanes = tl.arange(0, TILE)
    for row in tl.range(tl.program_id(0), count, tl.num_programs(0), num_stages=1):
        for h in tl.static_range(0, FIELDS):
            idx = GROUPS[h] * num_pages + begin + row
            target = tl.load(destinations + idx)
            ptr = (target + DELTAS[h]).to(tl.pointer_type(tl.int64))
            for k in tl.static_range(0, LENGTHS[h], TILE):
                mask = lanes + k < LENGTHS[h]
                src = buffer + row * STRIDE + OFFSETS[h] + k
                data = tl.load(src + lanes, mask=mask, other=0)
                tl.store(ptr + k + lanes, data, mask=mask)


class MixedPageStager:
    """One bounded scratch tile shared by the ordered async load handler.

    The handler fences each transfer on its predecessor's completion event
    and keeps the registered host region alive until shutdown. Expedited
    transfers may borrow idle peer scratch. Regular scratch users must
    then wait on the expedited stream as well.
    """

    def __init__(self, host: torch.Tensor, plan: tuple[tuple[int, int, int, int], ...]):
        self.peer: PeerPageExchange | None = None
        self.host = host
        self.stride = host.stride(0)
        self.capacity = _MAX_STAGE_BYTES // self.stride
        self.buffer: torch.Tensor | None = None
        bases: dict[int, int] = {}
        for i, field in enumerate(plan):
            bases.setdefault(field[0], i)
        self.base_fields = tuple(bases.values())
        groups = tuple(bases)
        self.groups = tuple(groups.index(f[0]) for f in plan)
        self.deltas = tuple(f[1] - plan[bases[f[0]]][1] for f in plan)
        self.offsets = tuple(f[2] // 8 for f in plan)
        self.lengths = tuple(f[3] // 8 for f in plan)

    def large_enough(self, pages: int) -> bool:
        return pages * self.host.size(1) >= _MIN_TRANSFER_BYTES

    def try_load(
        self, host_ids: np.ndarray, dst: torch.Tensor, job_id: int = -1
    ) -> bool:
        n = len(host_ids)
        peer = self.peer
        large = self.large_enough(n)
        if (peer is None and not large) or not self.capacity:
            return False

        # Only read adjacent slots owned by this transfer. Fall back to the
        # descriptor kernel when the CPU cache is too fragmented for DMA.
        order = host_ids.argsort(kind="stable")
        chunks = host_ids[order]
        breaks = np.diff(chunks) != 1
        tile = self.capacity
        breaks[tile - 1 :: tile] = True
        boundaries = np.flatnonzero(breaks) + 1
        eligible = large and len(boundaries) <= 2 * (n // tile + 1) + 8
        if not eligible:
            if peer is not None:
                peer.agree(job_id, chunks, False)
            return False
        if peer is None and self.buffer is None:
            try:
                self.buffer = torch.empty(
                    tile * self.stride, device="cuda", dtype=torch.int8
                )
            except torch.cuda.OutOfMemoryError:
                # No DMA submitted and no descriptors modified. Avoid
                # allocator retries on subsequent transfers.
                self.capacity = 0
                return False

        # All fragments of a device row have constant relative offsets.
        # Send only one address per row, in the same order as the DMA.
        compact = torch.empty(
            (len(self.base_fields), n), dtype=torch.int64, pin_memory=True
        )
        rows = dst.numpy().reshape(len(self.groups), n)
        addresses = compact.numpy()
        for i, field in enumerate(self.base_fields):
            np.take(rows[field], order, out=addresses[i])
        targets = compact.to("cuda", non_blocking=True)
        if peer is not None:
            stream = torch.cuda.current_stream()
            peer.stage_local(self.host, chunks, boundaries, 0, min(n, tile), stream)
            if not peer.agree(job_id, chunks, True):
                # The local stripe is discarded. No scatter or peer copy
                # has touched a destination, so the direct path is safe.
                return False
            for begin in range(0, n, tile):
                count = min(tile, n - begin)
                peer.copy_tile(self.host, chunks, boundaries, begin, count, stream)
                self._scatter(peer.ptr, targets, begin, count, n)
                peer.release_tile(stream)
            return True

        assert self.buffer is not None
        begin = start = 0
        for stop in [*boundaries.tolist(), n]:
            offset = (start - begin) * self.stride
            length = (stop - start - 1) * self.stride + self.host.size(1)
            # Exclude the final row's padding even at the end of the mapping.
            first = int(chunks[start])
            source = self.host[first].as_strided((length,), (1,))
            self.buffer[offset : offset + length].copy_(source, non_blocking=True)
            start = stop
            if stop - begin == tile or stop == n:
                count = stop - begin
                self._scatter(self.buffer.view(torch.int64), targets, begin, count, n)
                begin = stop
        return True

    def _scatter(
        self,
        source: torch.Tensor | int,
        targets: torch.Tensor,
        begin: int,
        count: int,
        n: int,
    ) -> None:
        _stage_scatter_kernel[(min(count, _SCATTER_PROGRAMS),)](
            source,
            targets,
            begin,
            count,
            n,
            self.stride // 8,
            self.offsets,
            self.lengths,
            self.groups,
            self.deltas,
            len(self.groups),
            1024,
            RAW=isinstance(source, int),
            num_warps=4,
        )
