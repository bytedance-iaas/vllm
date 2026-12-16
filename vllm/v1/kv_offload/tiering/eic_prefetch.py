# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only EIC existence hints issued from engine ingress."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_offload.base import OffloadKey, make_offload_key

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.kv_offload.tiering.eic import EicTierManager
    from vllm.v1.request import Request

# Advisory work shares the SDK owner with real lookups. Limit it to one RPC.
_PROBE_SECONDS = 0.04
_MAX_HINT_AGE_SECONDS = 2.0


@dataclass(slots=True)
class EicPrefetchTicket:
    req_id: str
    expires_at: float
    cancelled: bool = False
    verified: frozenset[OffloadKey] = frozenset()

    def consume(self) -> frozenset[OffloadKey]:
        if self.cancelled or time.monotonic() >= self.expires_at:
            return frozenset()
        return self.verified


class EicPrefetchIntake:
    """Keep speculative queries separate from scheduler and transfer ownership."""

    def __init__(
        self,
        tier: EicTierManager,
        pool: BlockPool,
        group_id: int,
        hashes_per_chunk: int,
        eligible: Callable[[Request], bool],
    ) -> None:
        self._tier = tier
        self._pool = pool
        self._group_id = group_id
        self._hashes_per_chunk = hashes_per_chunk
        self._eligible = eligible
        # At most one probe is active or queued. The input thread owns this
        # pointer; it does not wait for the worker or for any engine lock.
        self._last: EicPrefetchTicket | None = None

    def submit(self, request: Request) -> None:
        if request.resumable or request.skip_reading_prefix_cache:
            return
        pages = min(
            (request.num_prompt_tokens - 1) // 128, self._tier.advisory_page_budget
        )
        if pages < 2 or not self._eligible(request):
            return
        ticket = EicPrefetchTicket(
            request.request_id, time.monotonic() + _MAX_HINT_AGE_SECONDS
        )
        if self._tier.submit_prefix_advisory(
            lambda: self._probe(request, ticket, pages)
        ):
            self._last = request.eic_prefetch_ticket = ticket

    def cancel(self, request_ids: Sequence[str]) -> None:
        ticket = self._last
        if ticket is not None and ticket.req_id in request_ids:
            ticket.cancelled = True

    def _probe(
        self, request: Request, ticket: EicPrefetchTicket, pages: int
    ) -> None:
        if ticket.cancelled or time.monotonic() >= ticket.expires_at:
            return
        first = self._hashes_per_chunk - 1
        if len(request.block_hashes) <= first:
            return
        index = self._pool.cached_block_hash_to_block
        key = make_block_hash_with_group_id(
            request.block_hashes[first], self._group_id
        )
        if index.has_hash(key):
            return
        keys = [
            make_offload_key(block_hash, self._group_id)
            for block_hash in islice(
                request.block_hashes,
                first,
                pages * self._hashes_per_chunk,
                self._hashes_per_chunk,
            )
        ]
        if index is not self._pool.cached_block_hash_to_block:
            return
        proved = self._tier.lookup_prefix_advisory(keys, _PROBE_SECONDS)
        if not ticket.cancelled:
            ticket.verified = proved
