# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parallelize one multi-batch read only over otherwise idle registered lanes."""

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from queue import Empty, Queue

from vllm.v1.kv_offload.tiering.eic.transport import RegisteredLane


class ReadWindow:
    def __init__(self, lanes: Sequence[RegisteredLane], executor: ThreadPoolExecutor):
        self._executor = executor
        self._count = len(lanes)
        self._free: Queue[RegisteredLane] = Queue()
        for lane in lanes:
            self._free.put(lane)
        self._lock = threading.Lock()
        self._jobs = 0
        self._borrowed = 0

    def reserve(self) -> None:
        with self._lock:
            self._jobs += 1

    def release(self) -> None:
        with self._lock:
            self._jobs -= 1

    @contextmanager
    def admission_slot(self) -> Iterator[bool]:
        with self._lock:
            available = self._jobs + self._borrowed < self._count - 1
            self._jobs += int(available)
        try:
            yield available
        finally:
            if available:
                self.release()

    def _borrow(self, spare: int = 0) -> RegisteredLane | None:
        with self._lock:
            if self._jobs + self._borrowed >= self._count - spare:
                return None
            try:
                lane = self._free.get_nowait()
            except Empty:
                return None
            self._borrowed += 1
            return lane

    def _return(self, lane: RegisteredLane) -> None:
        with self._lock:
            self._free.put(lane)
            self._borrowed -= 1

    def run(
        self,
        count: int,
        width: int,
        deadline: float | None,
        copy: Callable[[RegisteredLane, int], None],
        *,
        speculative: bool = False,
    ) -> None:
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        main = self._free.get(timeout=timeout)
        starts = iter(range(0, count, width))
        try:
            if count <= width or self._count == 1:
                for start in starts:
                    copy(main, start)
                return
            self._run_parallel(main, starts, deadline, copy, int(speculative))
        finally:
            self._free.put(main)

    def _run_parallel(
        self,
        main: RegisteredLane,
        starts: Iterator[int],
        deadline: float | None,
        copy: Callable[[RegisteredLane, int], None],
        spare: int,
    ) -> None:
        pending: dict[Future[None], RegisteredLane] = {}
        main_free = True
        start = next(starts, None)
        try:
            while start is not None or pending:
                while start is not None and (
                    deadline is None or time.monotonic() < deadline
                ):
                    lane = main if main_free else self._borrow(spare)
                    if lane is None:
                        break
                    try:
                        pending[self._executor.submit(copy, lane, start)] = lane
                    except BaseException:
                        if lane is not main:
                            self._return(lane)
                        raise
                    main_free = False
                    start = next(starts, None)
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    lane = pending.pop(future)
                    if lane is main:
                        main_free = True
                    else:
                        self._return(lane)
                    future.result()
        finally:
            # The enclosing job owns the primary slots until *every* SDK call
            # and host copy has stopped, including siblings of a failed batch.
            wait(pending)
            for lane in pending.values():
                if lane is not main:
                    self._return(lane)
