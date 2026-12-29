# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
import weakref
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.distributed.device_communicators.shm_tensor_arena import ShmTensorArena
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.multiproc_executor import (
    MultiprocExecutor,
    WorkerProc,
    _CommittedSendReader,
    _WorkerRPC,
)
from vllm.v1.outputs import DraftTokenIds


class _ExitWorkerLoop(RuntimeError):
    pass


class _RpcPayload:
    pass


class _PayloadLifetimeCheckingQueue:
    def __init__(self) -> None:
        self.payload_ref: weakref.ReferenceType[_RpcPayload] | None = None
        self.dequeue_count = 0

    def dequeue(self, *, indefinite: bool):
        assert indefinite
        self.dequeue_count += 1
        if self.dequeue_count == 1:
            payload = _RpcPayload()
            self.payload_ref = weakref.ref(payload)
            return "consume", (payload,), {}, None

        assert self.payload_ref is not None
        assert self.payload_ref() is None
        raise _ExitWorkerLoop


def test_worker_rpc_payload_released_before_next_dequeue():
    queue = _PayloadLifetimeCheckingQueue()
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = queue
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(
        consume=lambda payload: payload, next_kv_transfer_poll_time=lambda: None
    )
    worker_proc.handle_output = lambda output: None
    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[Any] = []
    worker_proc.handle_output = outputs.append
    worker_proc._execute_worker_rpc(("fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0], RuntimeError)
    assert str(outputs[0]) == "test error"


@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize(
    "method,result",
    [
        ("take_draft_token_ids", DraftTokenIds(["req"], [[1, 2, 3]])),
        ("execute_dummy_batch", ["iteration record"]),
    ],
)
def test_model_rpc_uses_execute_model_timeout(monkeypatch, method, result, stalled):
    """A wedged model RPC must not block EngineCore forever. For
    execute_dummy_batch this is an idle DP rank stuck in a collective with a
    hung peer."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "7")

    def dequeue(*, timeout=None):
        assert timeout is not None and 0 < timeout <= 7
        if stalled:
            raise TimeoutError
        return WorkerProc.ResponseStatus.SUCCESS, result

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.output_rank = 1
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda payload: None)
    executor.response_mqs = [None, SimpleNamespace(dequeue=dequeue)]

    if stalled:
        with pytest.raises(TimeoutError, match=f"{method} timed out"):
            getattr(executor, method)()
    else:
        assert getattr(executor, method)() is result


@pytest.mark.parametrize(
    "inherited_fds, local_world_size, is_cpu, numa_bind, expected",
    [
        (None, 8, False, False, True),  # spawn, GPU: start concurrently
        ([], 8, False, False, False),  # fork carries fds between workers
        (None, 1, False, False, False),  # nothing to overlap
        (None, 8, True, False, False),  # CPU backend sets OpenMP envs per worker
        (None, 8, False, True, False),  # NUMA wrapper patches the executable
    ],
)
def test_can_start_workers_concurrently(
    monkeypatch, inherited_fds, local_world_size, is_cpu, numa_bind, expected
):
    import vllm.v1.executor.multiproc_executor as mp_executor

    monkeypatch.setattr(
        mp_executor, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )
    executor: Any = SimpleNamespace(
        local_world_size=local_world_size,
        parallel_config=SimpleNamespace(numa_bind=numa_bind),
    )

    assert (
        MultiprocExecutor._can_start_workers_concurrently(executor, inherited_fds)
        is expected
    )


def test_start_workers_concurrently_keeps_started_workers_on_failure():
    """Workers that started must reach cleanup, in rank order, if one fails."""
    executor: Any = SimpleNamespace(local_world_size=4)
    handles = {rank: object() for rank in (0, 1, 3)}

    def start_worker(local_rank):
        if local_rank == 2:
            raise RuntimeError("boom")
        return handles[local_rank]

    unready_workers: list[Any] = []
    with pytest.raises(RuntimeError, match="boom"):
        MultiprocExecutor._start_workers_concurrently(
            executor, start_worker, unready_workers
        )

    assert unready_workers == [handles[0], handles[1], handles[3]]


def test_execute_worker_rpc_feeds_watchdog():
    """Verify the watchdog is fed immediately before and after each RPC."""

    def ok():
        calls.append("rpc")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(ok=ok)
    worker_proc.handle_output = lambda output: None
    calls: list[str] = []
    watchdog = MagicMock()
    watchdog.feed.side_effect = lambda: calls.append("feed")

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc._execute_worker_rpc(("ok", (), {}, None))

    assert calls == ["feed", "rpc", "feed"]


@pytest.mark.parametrize("fail", [False, True])
def test_committed_send_reader_keeps_rpc_order(fail: bool) -> None:
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=65536, max_chunks=3
    )
    source = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    seen = []
    notified = threading.Event()

    def submit(metadata):
        seen.append(metadata)
        notified.set()
        if fail:
            raise RuntimeError("submit failed")

    reader = None
    try:
        writer.wait_until_ready()
        source.wait_until_ready()
        assert source.try_enable_background_reads()
        reader = _CommittedSendReader(source, submit, device=None)
        output = SchedulerOutput.make_empty()
        output.kv_connector_metadata = MultiKVConnectorMetadata(metadata=())
        sample: _WorkerRPC = ("sample_tokens", (None,), {}, 0)
        writer.enqueue(sample)
        writer.enqueue(("execute_model", (output,), {}, None))
        # Simulate a long-running model call. The callback must not depend on
        # starting the next sample RPC or receiving another command.
        assert notified.wait(timeout=5)
        assert seen == [output.kv_connector_metadata]
        assert reader.dequeue() == sample
        if fail:
            with pytest.raises(RuntimeError, match="submit failed"):
                reader.dequeue()
        else:
            message = reader.dequeue()
            assert message[0] == "execute_model"
            assert message[1][0].kv_connector_metadata is seen[0]
            writer.enqueue(("reset", (), {}, None))
            writer.enqueue(("execute_model", (output,), {}, None))
            assert reader.dequeue()[0] == "reset"
            with pytest.raises(queue.Empty):
                reader.dequeue(timeout=0.02)
            assert len(seen) == 1
            reader.finish_control()
            assert reader.dequeue()[0] == "execute_model"
            assert len(seen) == 2
            writer.enqueue(("execute_model", (SchedulerOutput.make_empty(),), {}, 0))
            assert reader.dequeue()[1][0].kv_connector_metadata is None
            assert len(seen) == 2
    finally:
        if reader is not None:
            reader.close()
        else:
            source.shutdown()
        writer.shutdown()


def test_committed_send_reader_polls_transfers_between_rpcs():
    proc: Any = WorkerProc.__new__(WorkerProc)
    proc.worker = MagicMock()
    proc.worker.next_kv_transfer_poll_time.side_effect = [0, None, None]
    reader = MagicMock()
    reader.dequeue.side_effect = [queue.Empty, ("reset", (), {}, None), _ExitWorkerLoop]
    proc._execute_worker_rpc = MagicMock()
    with pytest.raises(_ExitWorkerLoop):
        proc._run_committed_reader(reader)
    proc.worker.poll_kv_transfers.assert_called_once_with()
    proc._execute_worker_rpc.assert_called_once_with(("reset", (), {}, None))
    reader.finish_control.assert_called_once_with()
    reader.close.assert_called_once_with()


def test_committed_send_reader_stops_when_full() -> None:
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=65536, max_chunks=3
    )
    source = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    reader = None
    arrived = threading.Event()
    seen = []

    def submit(metadata):
        seen.append(metadata)
        if len(seen) == 2:
            arrived.set()

    try:
        writer.wait_until_ready()
        source.wait_until_ready()
        assert source.try_enable_background_reads()
        reader = _CommittedSendReader(source, submit, device=None)
        output = SchedulerOutput.make_empty()
        output.kv_connector_metadata = MultiKVConnectorMetadata(metadata=())
        for _ in range(3):
            writer.enqueue(("execute_model", (output,), {}, None))
        assert arrived.wait(timeout=5)
    finally:
        if reader is not None:
            reader.close()
        else:
            source.shutdown()
        writer.shutdown()
    assert len(seen) == 2


def test_arena_release_stays_on_the_worker_stream() -> None:
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=65536, max_chunks=3
    )
    arena = ShmTensorArena(1, slot_bytes=4096, n_slots=2)
    handle = replace(writer.export_handle(), tensor_arena_handle=arena.handle())
    source = MessageQueue.create_from_handle(handle, rank=0)
    try:
        writer.wait_until_ready()
        source.wait_until_ready()
        assert not writer.try_enable_background_reads()
        assert not source.try_enable_background_reads()
        # A rejected handover leaves normal reads usable.
        writer.enqueue("foreground")
        assert source.dequeue(timeout=5) == "foreground"
    finally:
        source.shutdown()
        writer.shutdown()
