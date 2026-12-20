# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-epoch sender bindings for replicated PCP transfers."""

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

_Fence = TypeVar("_Fence")


class PCPWriterHistory(Generic[_Fence]):
    """Single-stream fences shared with an optional command reader."""

    def __init__(self, max_steps: int):
        self._steps: deque[tuple[int, tuple[str, ...], _Fence]] = deque(
            maxlen=max_steps
        )
        self._last = 0
        self._lock = threading.Lock()
        self._pending: dict[str, int] = {}
        self._held: set[str] = set()

    def record(self, step: int, writers: tuple[str, ...], fence: _Fence) -> None:
        if not step:
            return
        with self._lock:
            if step <= self._last:
                self._steps.clear()
                return
            self._last = step
            self._steps.append((step, writers, fence))

    def lookup(self, required: dict[str, int]) -> _Fence | None:
        """Use the newest matching fence only if it covers the entire send."""
        with self._lock:
            return self._lookup(required)

    def reserve(self, required: dict[str, int]) -> _Fence | None:
        """Reserve once before handing the ready event to the sender loop."""
        with self._lock:
            if self._pending.keys() & required.keys():
                return None
            fence = self._lookup(required)
            if fence is not None:
                self._pending.update(required)
            return fence

    def bind(self, committed: dict[str, int]) -> set[str]:
        """Consume only the exact reservations carried by this command."""
        with self._lock:
            sent = {
                key for key, step in committed.items() if self._pending.get(key) == step
            }
            for key in sent:
                del self._pending[key]
            return sent

    def filter_completions(self, finished: set[str]) -> None:
        """Keep early receipts out of the preceding batch's results."""
        with self._lock:
            finished.update(self._held)
            self._held = finished.intersection(self._pending)
            finished.difference_update(self._held)

    def _lookup(self, required: dict[str, int]) -> _Fence | None:
        if not required:
            return None
        remaining = set(required)
        newest = None
        for step, writers, fence in reversed(self._steps):
            for name in writers:
                if name not in remaining:
                    continue
                # Only the latest local writer for each request is valid.
                if required[name] != step:
                    return None
                if newest is None:
                    newest = fence
                remaining.remove(name)
            if not remaining:
                return newest
        return None


class SenderBindingError(RuntimeError):
    pass


class WriterUnsettledError(SenderBindingError):
    """No terminal error may be sent while the assigned writer is unsettled."""


def resolve_sender_devices(
    policy: object,
    *,
    full_prefill_profile: bool,
    pcp_size: int,
    pool_device_names: object,
    rank_device_names: object,
) -> tuple[str, ...] | None:
    if policy == "rank0":
        if rank_device_names is not None:
            raise ValueError("PCP rank device names require the round_robin policy")
        return None
    if policy != "round_robin" or not full_prefill_profile or pcp_size != 8:
        raise ValueError("Round-robin Mooncake send requires Full-Prefill PCP8")
    if not isinstance(pool_device_names, str) or not isinstance(
        rank_device_names, list
    ):
        raise ValueError("Missing Mooncake pool or ordered PCP rank device names")
    names = tuple(rank_device_names)
    pool_names = {name.strip() for name in pool_device_names.split(",") if name.strip()}
    if (
        len(names) != pcp_size
        or any(not isinstance(name, str) or name not in pool_names for name in names)
        or set(names) != pool_names
    ):
        raise ValueError("Expected one local Mooncake HCA per PCP rank across the pool")
    return names


class PCPSenderAssignments:
    """One scheduler epoch: allocate in admission order, retire by request ID."""

    def __init__(self, pcp_size: int) -> None:
        if pcp_size < 2:
            raise ValueError("PCP sender assignment requires multiple ranks")
        self.pcp_size = pcp_size
        self._next = 0
        self._requests: dict[str, str] = {}
        self._bindings: dict[str, tuple[str, int]] = {}

    def assign(self, request_id: str, transfer_id: str) -> int:
        if not request_id or not transfer_id:
            raise SenderBindingError("Missing producer request or transfer ID")
        current = self._requests.get(request_id)
        if current is not None and current != transfer_id:
            raise SenderBindingError(
                "A producer request cannot change transfer identity"
            )
        if binding := self._bindings.get(transfer_id):
            existing_request, rank = binding
            if existing_request != request_id:
                raise SenderBindingError(
                    "Transfer ID is already owned by another request"
                )
            return rank
        rank = self._next
        self._next = (rank + 1) % self.pcp_size
        self._requests[request_id] = transfer_id
        self._bindings[transfer_id] = (request_id, rank)
        return rank

    def rank(self, request_id: str) -> int:
        return self._bindings[self._requests[request_id]][1]

    def finish(self, request_id: str) -> str | None:
        transfer_id = self._requests.pop(request_id, None)
        if transfer_id is not None:
            del self._bindings[transfer_id]
        return transfer_id


@dataclass
class _Binding:
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    rank: int | None = None
    delegated: bool = False
    terminal_at: float | None = None
    observers: int = 0


class PCPSenderDirectory:
    """Run on the producer's control loop; never share across engine epochs.

    A decoder-first pull waits for the sender selected by P's scheduler. This
    directory only resolves the control route. The physical sender still owns
    the CUDA fence, RDMA completion, and scheduler's KV lease.
    """

    def __init__(
        self,
        engine_id: str,
        pcp_size: int,
        max_entries: int,
        terminal_ttl: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not engine_id or pcp_size < 2 or max_entries < 1 or terminal_ttl <= 0:
            raise ValueError("Invalid PCP sender directory configuration")
        self.engine_id = engine_id
        self.pcp_size = pcp_size
        self.max_entries = max_entries
        self.terminal_ttl = terminal_ttl
        self._clock = clock
        self._bindings: dict[str, _Binding] = {}
        self._closed = False

    def _entry(self, engine_id: str, transfer_id: str) -> _Binding:
        if engine_id != self.engine_id or self._closed:
            raise SenderBindingError("PCP sender epoch is not active")
        if not transfer_id:
            raise SenderBindingError("Missing PCP transfer identity")
        now = self._clock()
        expired = [
            tid
            for tid, binding in self._bindings.items()
            if binding.terminal_at is not None
            and binding.terminal_at + self.terminal_ttl <= now
            and not binding.observers
        ]
        for tid in expired:
            del self._bindings[tid]
        binding = self._bindings.get(transfer_id)
        if binding is None:
            if len(self._bindings) >= self.max_entries:
                raise SenderBindingError("PCP sender directory admission exhausted")
            binding = self._bindings[transfer_id] = _Binding()
        return binding

    def publish(self, engine_id: str, transfer_id: str, rank: int) -> None:
        if not 0 <= rank < self.pcp_size:
            raise SenderBindingError("Invalid physical PCP sender rank")
        binding = self._entry(engine_id, transfer_id)
        if binding.terminal_at is not None:
            raise SenderBindingError("Cannot publish a terminal PCP transfer")
        if binding.rank is not None and binding.rank != rank:
            raise SenderBindingError("Cannot change the owner of a PCP transfer")
        binding.rank = rank
        binding.changed.set()

    def retire(self, engine_id: str, transfer_id: str) -> None:
        """Caller has settled any native writer before retiring the binding."""
        binding = self._entry(engine_id, transfer_id)
        if binding.terminal_at is None:
            binding.terminal_at = self._clock()
        binding.changed.set()
        binding.settled.set()

    async def claim(self, engine_id: str, transfer_id: str, timeout: float) -> int:
        """Delegate at most one native writer for a logical transfer ID."""
        rank = await self.resolve(engine_id, transfer_id, timeout)
        binding = self._bindings[transfer_id]
        if not binding.delegated:
            binding.delegated = True
            return rank
        try:
            await asyncio.wait_for(binding.settled.wait(), timeout)
        except TimeoutError as exc:
            raise WriterUnsettledError("Existing PCP writer has not settled") from exc
        if binding.terminal_at is None:
            raise WriterUnsettledError("PCP directory closed with an unsettled writer")
        raise SenderBindingError("PCP transfer was already delegated and settled")

    async def resolve(self, engine_id: str, transfer_id: str, timeout: float) -> int:
        binding = self._entry(engine_id, transfer_id)
        binding.observers += 1
        try:
            try:
                await asyncio.wait_for(binding.changed.wait(), timeout)
            except TimeoutError as exc:
                raise SenderBindingError("Timed out awaiting PCP sender") from exc
            if self._closed or binding.terminal_at is not None:
                raise SenderBindingError("PCP transfer is not active")
            assert binding.rank is not None
            return binding.rank
        finally:
            binding.observers -= 1
            # A decode-only orphan does not consume a slot after its last waiter.
            if (
                not binding.observers
                and binding.rank is None
                and binding.terminal_at is None
                and self._bindings.get(transfer_id) is binding
            ):
                del self._bindings[transfer_id]

    def close(self) -> None:
        self._closed = True
        for binding in self._bindings.values():
            binding.changed.set()
            binding.settled.set()


@dataclass(frozen=True)
class PCPRelayReply:
    ok: tuple[str, ...]
    failed: tuple[str, ...]
    finish: bool


class PCPRelayLedger:
    """Emit at most one D-side result per request of a split producer pull.

    The relay must call record only for settled native writers. Losing the
    control socket is not a terminal signal for a submitted RDMA write.
    """

    def __init__(self, engine_id: str, request_owners: dict[str, int]) -> None:
        if (
            not engine_id
            or not request_owners
            or any(r < 0 for r in request_owners.values())
        ):
            raise ValueError("Missing epoch or invalid PCP request ownership")
        self.engine_id = engine_id
        self._owners = request_owners.copy()
        self._by_rank: dict[int, set[str]] = {}
        for req, rank in self._owners.items():
            self._by_rank.setdefault(rank, set()).add(req)
        self._outcomes: dict[str, bool] = {}
        self._closed_ranks: set[int] = set()

    def record(
        self,
        engine_id: str,
        rank: int,
        ok: tuple[str, ...] = (),
        failed: tuple[str, ...] = (),
        *,
        terminal: bool = False,
    ) -> PCPRelayReply:
        if engine_id != self.engine_id or rank not in self._by_rank:
            raise SenderBindingError("Unexpected PCP relay epoch or sender")
        outcomes = dict.fromkeys(ok, True) | dict.fromkeys(failed, False)
        if len(outcomes) != len(ok) + len(failed) or any(
            self._owners.get(req) != rank for req in outcomes
        ):
            raise SenderBindingError(
                "Invalid request membership in the PCP relay reply"
            )
        if any(
            self._outcomes.get(req, value) != value for req, value in outcomes.items()
        ):
            raise SenderBindingError(
                "PCP relay tried to change a settled request outcome"
            )
        if (
            terminal
            and not self._by_rank[rank] <= self._outcomes.keys() | outcomes.keys()
        ):
            raise SenderBindingError(
                "PCP sender ended without settling all assigned requests"
            )
        new_ok = tuple(req for req in ok if req not in self._outcomes)
        new_failed = tuple(req for req in failed if req not in self._outcomes)
        was_finished = self._closed_ranks == self._by_rank.keys()
        self._outcomes.update(outcomes)
        if terminal:
            self._closed_ranks.add(rank)
        return PCPRelayReply(
            new_ok,
            new_failed,
            not was_finished and self._closed_ranks == self._by_rank.keys(),
        )
