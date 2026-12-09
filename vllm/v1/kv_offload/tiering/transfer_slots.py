# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Index transient transfer slots while a producer or consumer owns them."""

from collections.abc import Iterable

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus


class TransferSlotIndex(CachePolicy):
    """Slots are explicitly released at I/O completion, never evicted."""

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self._slots: dict[OffloadKey, ChunkStatus] = {}

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self._slots.get(key)

    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        assert key not in self._slots
        self._slots[key] = chunk

    def remove(self, key: OffloadKey) -> None:
        del self._slots[key]

    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        return None

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        return [] if n == 0 else None

    def clear(self) -> None:
        self._slots.clear()
