# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import heapq
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)

_Rank = tuple[int, int]
_IndexEntry = tuple[_Rank, OffloadKey]

# Target sublist length of _SortedEntries; a sublist is split at twice this.
_SUBLIST_LOAD = 512


class _SortedEntries:
    """Sorted list of distinct index entries in sublists of bounded length.

    An insert or remove bisects the per-sublist maxima, then moves at most one
    sublist's worth of elements. Splitting a full sublist or dropping an empty
    one also shifts the per-sublist lists, which is O(number of sublists).
    """

    __slots__ = ("_len", "_lists", "_maxes")

    def __init__(self) -> None:
        self._lists: list[list[_IndexEntry]] = []
        self._maxes: list[_IndexEntry] = []
        self._len = 0

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[_IndexEntry]:
        for sublist in self._lists:
            yield from sublist

    def clear(self) -> None:
        self._lists.clear()
        self._maxes.clear()
        self._len = 0

    def add(self, entry: _IndexEntry) -> None:
        lists, maxes = self._lists, self._maxes
        if not maxes:
            lists.append([entry])
            maxes.append(entry)
            self._len += 1
            return
        i = bisect.bisect_left(maxes, entry)
        if i == len(maxes):
            i -= 1
            lists[i].append(entry)
            maxes[i] = entry
        else:
            bisect.insort(lists[i], entry)
        sublist = lists[i]
        if len(sublist) > 2 * _SUBLIST_LOAD:
            upper = sublist[_SUBLIST_LOAD:]
            del sublist[_SUBLIST_LOAD:]
            maxes[i] = sublist[-1]
            lists.insert(i + 1, upper)
            maxes.insert(i + 1, upper[-1])
        self._len += 1

    def remove(self, entry: _IndexEntry) -> None:
        lists, maxes = self._lists, self._maxes
        i = bisect.bisect_left(maxes, entry)
        if i == len(maxes):
            raise ValueError(f"{entry!r} not in index")
        sublist = lists[i]
        j = bisect.bisect_left(sublist, entry)
        if j == len(sublist) or sublist[j] != entry:
            raise ValueError(f"{entry!r} not in index")
        del sublist[j]
        self._len -= 1
        if not sublist:
            del lists[i]
            del maxes[i]
        elif j == len(sublist):
            maxes[i] = sublist[-1]


class _EvictionIndex:
    """Exact rank order for one retention class.

    Fresh maximum ranks append to the ordered tail in O(1). Entries that
    cannot append go into bounded sorted sublists. Iteration merges both
    parts, and each indexed key has exactly one entry.
    """

    def __init__(self) -> None:
        self.tail: OrderedDict[OffloadKey, _Rank] = OrderedDict()
        self.sorted_entries = _SortedEntries()
        self.sorted_ranks: dict[OffloadKey, _Rank] = {}

    def discard(self, key: OffloadKey) -> bool:
        if self.tail.pop(key, None) is not None:
            return True
        rank = self.sorted_ranks.pop(key, None)
        if rank is None:
            return False
        self.sorted_entries.remove((rank, key))
        return True

    def add_many(
        self, keys: Iterable[OffloadKey], ranks: dict[OffloadKey, _Rank]
    ) -> None:
        """Index newly released keys. The two runs are independently sorted."""
        tail = self.tail
        last: _IndexEntry | None = None
        if tail:
            last_key = next(reversed(tail))
            last = (tail[last_key], last_key)
        for key in keys:
            rank = ranks[key]
            entry = (rank, key)
            if last is None or entry > last:
                tail[key] = rank
                last = entry
            else:
                self.sorted_entries.add(entry)
                self.sorted_ranks[key] = rank

    def __iter__(self) -> Iterator[_IndexEntry]:
        tail_entries = ((rank, key) for key, rank in self.tail.items())
        if not self.sorted_ranks:
            return tail_entries
        return heapq.merge(self.sorted_entries, tail_entries)

    def clear(self) -> None:
        self.tail.clear()
        self.sorted_entries.clear()
        self.sorted_ranks.clear()


@dataclass(slots=True)
class _RequestRank:
    owner: object
    cache_generation: int
    rank: int


class LRUCachePolicy(CachePolicy):
    """LRU caching policy with logical recency independent of transfer pinning.

    Evictable chunks are indexed by exact rank, independently of pinning.
    Fresh ranks append in order. Out-of-order releases enter sorted sublists.
    Active requests share a provisional rank across batches, ordered by token
    position so tails precede heads. Finalization commits the request's recency.

    A use is indicated by,
     - First time the key is added (store).
     - A request-scoped access.
    """

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._ranks: dict[OffloadKey, tuple[int, int]] = {}
        self._index = _EvictionIndex()
        self._next_rank = 0
        self._cache_generation = 0

    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestRank)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_rank += 1
            state = _RequestRank(self, self._cache_generation, self._next_rank)
            req_context.set_state(state)
        return state.rank

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if key not in self.chunks:
                continue
            self._next_rank += 1
            rank = (self._next_rank, 0)
            self._ranks[key] = rank
            if self._index.discard(key):
                self._index.tail[key] = rank

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)
        if chunk.ref_cnt == 0:
            self.mark_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._ranks.pop(key, None)
        self._index.discard(key)

    @override
    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        self._update_recency(reversed(list(keys)))

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        for key in keys:
            if key not in self.chunks:
                continue
            position = req_context.get_offload_key_position(key)
            if position is None:
                continue
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, -position)
            if self._ranks[key] >= rank:
                continue
            self._ranks[key] = rank
            if self._index.discard(key):
                self.mark_evictable(key)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self._update_recency(reversed(order_request_keys(key_groups, req_context)))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._index.clear()
        self._next_rank = 0
        self._cache_generation += 1

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        selected: list[tuple[OffloadKey, ChunkStatus]] = []
        for _, key in self._index:
            if key in protected:
                continue
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            selected.append((key, chunk))
            if len(selected) == n:
                break
        if len(selected) < n:
            return None
        for key, _ in selected:
            self.remove(key)
        return selected

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._index.add_many((key,), self._ranks)

    @override
    def mark_evictable_many(self, keys: Sequence[OffloadKey]) -> None:
        # Positions within a request usually have decreasing rank. Choose an
        # append-friendly direction. Mixed orders retain exact rank ordering.
        ranks = self._ranks
        if keys and ranks[keys[0]] > ranks[keys[-1]]:
            self._index.add_many(reversed(keys), ranks)
        else:
            self._index.add_many(keys, ranks)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        if not self._index.discard(key):
            raise KeyError(key)
