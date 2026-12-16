# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AsyncLookupManager: per-tier async lookup manager for secondary tier
existence checks.

Each secondary tier that wants non-blocking lookups composes its own
AsyncLookupManager instance internally.  The manager maintains lookup
state and uses a background thread to execute batch_lookup() calls.

Locking design
--------------
There is no explicit lock.  Thread safety is achieved by ownership:

* _lookup_state and _lookup_batch are owned by whichever thread holds the
  OffloadingManager lock.  lookup(), flush(), and cleanup() read and write
  them directly.  That is usually the scheduler thread, but a tier reached
  through ParentManager -- a peer lookup fanning out from another tier, say --
  can arrive on the tiering manager's tier-poll thread instead.  Both hold
  the manager lock, so the accesses stay serialized.

* _lookup_queue is written by the scheduler (flush → put_nowait, one item
  per step) and read by the background thread (get).  queue.Queue is
  thread-safe.

* _pending_results is written by the background thread (put) and read by
  the scheduler (get_nowait inside drain_results).  queue.SimpleQueue is
  thread-safe by design.

* Lookup credit accounting uses a single writer for each counter. The owner
  records accepted keys and cancellations before submission. The worker
  records completed keys after each backend batch. In-flight keys retain
  their credit through cleanup until their worker call completes.

lookup() accumulates new keys in _lookup_batch without touching the queue.
flush() is called once per step from the tier's on_schedule_end(), posting
the entire batch as a single queue item so the background thread sees one
batch per step.
Results are posted after each backend batch and drained on the first lookup
after a flush, when an in-flight key is revisited, at flush(), and after
shutdown.
In-flight lookups with no remaining request references
are retained until their results are drained, allowing new requests to share
the same probe.
"""

import itertools
import queue
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext

logger = init_logger(__name__)


class _WorkPriority(IntEnum):
    FOREGROUND = 0
    PREFETCH = 1
    SHUTDOWN = 2


class LookupPhase(Enum):
    """Lifecycle phase of a lookup probe."""

    PENDING = auto()  # Accumulated in _lookup_batch, but not yet submitted.
    IN_FLIGHT = auto()  # Submitted to the worker, but not yet resolved.
    RESOLVED = auto()  # A final verdict has been applied to the state.


@dataclass(slots=True)
class LookupState:
    generation: int
    phase: LookupPhase = LookupPhase.PENDING
    # None while pending/in flight; True if the key exists; False if absent or
    # explicitly marked missing after a failed load.
    result: bool | None = None
    request_ids: set[str] = field(default_factory=set)  # requests asking for the lookup


class AsyncLookupManager(ABC):
    """Per-tier async lookup manager for secondary tier existence checks.

    Each secondary tier that wants non-blocking lookups composes its own
    AsyncLookupManager instance internally. The manager maintains lookup
    state (cache, queue) and uses a background thread to execute the actual
    batch_lookup() calls.

    Subclasses implement only batch_lookup() — all queue management,
    state tracking, and result delivery is provided by this base class.

    The owning tier delegates its lookup(), on_schedule_end(), and
    on_request_finished() to this manager:
      - lookup() → drain_results() + lookup state check
      - on_schedule_end() → flush()
      - on_request_finished() → cleanup()
    """

    def __init__(
        self,
        tier_type: str,
        *,
        max_outstanding_keys: int | None = None,
        context_independent: bool = False,
        max_prefetch_probes: int = 1,
        step_consistent: bool = False,
    ) -> None:
        if max_outstanding_keys is not None and max_outstanding_keys <= 0:
            raise ValueError("max_outstanding_keys must be positive")
        self._tier_type = tier_type
        self._max_outstanding_keys = max_outstanding_keys
        self._accepted_keys = 0
        self._completed_keys = 0
        self._context_independent = context_independent
        self._step_consistent = step_consistent

        # key → LookupState; scheduler-owned, no lock needed.
        self._lookup_state: dict[OffloadKey, LookupState] = {}
        # req_id → keys looked up by that request (reverse index for cleanup).
        self._req_keys: dict[str, set[OffloadKey]] = {}
        # Results from an older state must not be applied after cleanup removes
        # and recreates a key.
        self._next_generation = 0

        # Accumulates (key, req_context, generation) triples during lookup().
        # Flushed as one queue item per step by flush().
        self._lookup_batch: list[tuple[OffloadKey, ReqContext, int]] = []

        # Scheduler → worker. Preserve order within each priority and drain
        # queued foreground batches before starting another advisory probe.
        self._lookup_sequence = itertools.count()
        self._lookup_queue: queue.PriorityQueue[
            tuple[
                _WorkPriority,
                int,
                list[tuple[OffloadKey, ReqContext, int]] | Callable[[], None] | None,
            ]
        ] = queue.PriorityQueue()
        self._prefetch_slot = threading.BoundedSemaphore(max_prefetch_probes)

        # Worker → scheduler: completed result batches.
        # Each item is a list of (key, generation, found) triples.
        # SimpleQueue is explicitly thread-safe for one writer / one reader.
        self._pending_results: queue.SimpleQueue[list[tuple[OffloadKey, int, bool]]] = (
            queue.SimpleQueue()
        )
        self._need_to_drain: bool = False

        self._thread = threading.Thread(
            target=self._worker,
            name=f"vllm_offloading_lookup_{tier_type}",
            daemon=True,
        )
        self._thread.start()

    @abstractmethod
    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        """Check whether a batch of blocks exist in this tier.

        Called from the worker thread — must be synchronous and must not
        touch the primary tier or scheduler state.

        Returns a list parallel to keys: True if present, False if not.
        """
        ...

    # ------------------------------------------------------------------
    # Scheduler-thread API
    # ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        """Non-blocking lookup called from the scheduler thread.

        Returns:
            True  — block is present in this tier.
            False — block is not present in this tier.
            None  — result not yet available; retry next step.

        """
        if self._need_to_drain:
            self.drain_results()
            self._need_to_drain = False
        req_id = req_context.req_id
        state = self._lookup_state.get(key)
        # For tiers with a per-job budget, draining mid-scan can split a
        # request-scoped batch and leave just its last page eligible for
        # promotion, failing the read budget for an otherwise complete hit.
        if (
            not self._step_consistent
            and state is not None
            and state.phase is LookupPhase.IN_FLIGHT
            and not self._pending_results.empty()
        ):
            self.drain_results()
            state = self._lookup_state.get(key)
        if state is None:
            if (limit := self._max_outstanding_keys) is not None:
                if self._accepted_keys - self._completed_keys >= limit:
                    return self.on_capacity_rejected(req_context)
                self._accepted_keys += 1
            state = LookupState(generation=self._next_generation)
            self._next_generation += 1
            self._lookup_state[key] = state
            self._lookup_batch.append((key, req_context, state.generation))
        state.request_ids.add(req_id)
        self._req_keys.setdefault(req_id, set()).add(key)
        return state.result

    def on_capacity_rejected(self, req_context: ReqContext) -> bool | None:
        """Return the tier's policy when a new key has no lookup credit."""
        return False

    def flush(self) -> None:
        """Post this step's accumulated keys to the worker thread.

        Called once per step from on_schedule_end() after all lookup() calls
        are done. The worker receives the full batch and processes it during
        the model-execution window, maximising time available before the next
        step's drain_results(). Also drains completed lookups when there
        are no new keys to submit.
        """
        self.drain_results()
        self._need_to_drain = True
        batch = self._lookup_batch
        self._lookup_batch = []
        in_flight_batch = []
        for key, req_context, generation in batch:
            state = self._lookup_state.get(key)
            if state is None or state.generation != generation:
                continue
            assert state.phase is LookupPhase.PENDING
            state.phase = LookupPhase.IN_FLIGHT
            in_flight_batch.append((key, req_context, generation))
        if in_flight_batch:
            self._lookup_queue.put(
                (_WorkPriority.FOREGROUND, next(self._lookup_sequence), in_flight_batch)
            )

    def drain_results(self) -> None:
        """Apply pending worker results to _lookup_state.

        Called from lookup(), flush(), and shutdown() on the scheduler thread.
        """
        while True:
            try:
                batch = self._pending_results.get_nowait()
            except queue.Empty:
                break
            for key, generation, result in batch:
                state = self._lookup_state.get(key)
                if state is None or state.generation != generation:
                    continue
                assert state.phase is LookupPhase.IN_FLIGHT
                if not state.request_ids:
                    del self._lookup_state[key]
                    continue
                # Each lookup generation is enqueued exactly once. A matching
                # generation must not receive a second result; stale
                # generations were discarded above.
                assert state.result is None, (
                    "cached key received a second lookup result; the "
                    "enqueue-once invariant is broken and could reopen the "
                    "failed-load livelock"
                )
                state.result = result
                state.phase = LookupPhase.RESOLVED

    def mark_miss(self, keys: Collection[OffloadKey]) -> None:
        """Force the cached verdict for ``keys`` to False after a failed load, so
        the scheduler stops re-issuing the doomed promotion (livelock, #49176).
        Keys with no cached entry are skipped, and so are keys whose entry is
        a newer probe still PENDING or IN_FLIGHT: its own result will land,
        and forcing it to RESOLVED here would trip the phase asserts in
        flush() / drain_results() on the scheduler thread."""
        for key in keys:
            state = self._lookup_state.get(key)
            if state is not None and state.phase is LookupPhase.RESOLVED:
                state.result = False

    def cleanup(self, req_id: str) -> None:
        """Release request references, retaining in-flight lookups.

        Called from the tier's on_request_finished(). Uses the reverse
        index to visit only keys associated with this request.
        """
        for key in self._req_keys.pop(req_id, ()):
            state = self._lookup_state[key]
            state.request_ids.discard(req_id)
            if not state.request_ids and state.phase is not LookupPhase.IN_FLIGHT:
                if (
                    state.phase is LookupPhase.PENDING
                    and self._max_outstanding_keys is not None
                ):
                    self._accepted_keys -= 1
                del self._lookup_state[key]

    def shutdown(self) -> None:
        """Stop the worker thread and drain completed lookups."""
        self._lookup_queue.put(
            (_WorkPriority.SHUTDOWN, next(self._lookup_sequence), None)
        )
        self._thread.join()
        self.drain_results()

    def submit_prefetch(self, probe: Callable[[], None]) -> bool:
        """Run one advisory probe with the same SDK owner as normal lookups."""
        if not self._prefetch_slot.acquire(blocking=False):
            return False
        self._lookup_queue.put(
            (_WorkPriority.PREFETCH, next(self._lookup_sequence), probe)
        )
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            _, _, pending = self._lookup_queue.get()
            if pending is None:
                break
            if callable(pending):
                try:
                    pending()
                except Exception:
                    logger.debug(
                        "Speculative %s lookup failed", self._tier_type, exc_info=True
                    )
                finally:
                    self._prefetch_slot.release()
                continue

            batches: dict[
                str | None, tuple[ReqContext, list[tuple[OffloadKey, int]]]
            ] = {}
            for key, req_context, generation in pending:
                batch_id = None if self._context_independent else req_context.req_id
                if batch_id not in batches:
                    batches[batch_id] = (req_context, [])
                batches[batch_id][1].append((key, generation))

            if not batches:
                continue

            for req_context, entries in batches.values():
                keys = [key for key, _ in entries]
                try:
                    hits = list(self.batch_lookup(keys, req_context))
                    if len(hits) != len(keys):
                        raise ValueError("batch_lookup returned an incomplete result")
                except Exception as exc:
                    logger.warning(
                        "batch_lookup failed on tier %s for %d keys: %s",
                        self._tier_type,
                        len(keys),
                        exc,
                    )
                    hits = [False] * len(keys)

                # Return capacity on the worker, independently of when the
                # owner consumes the verdicts.
                if self._max_outstanding_keys is not None:
                    self._completed_keys += len(entries)
                self._pending_results.put(
                    [
                        (key, generation, hit)
                        for (key, generation), hit in zip(entries, hits)
                    ]
                )
