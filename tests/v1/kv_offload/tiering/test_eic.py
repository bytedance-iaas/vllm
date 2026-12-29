# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import multiprocessing
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm.v1.kv_offload.tiering.eic import host_budget
from vllm.v1.kv_offload.tiering.eic import manager as eic_manager
from vllm.v1.kv_offload.tiering.eic.host_budget import HostByteBudget
from vllm.v1.kv_offload.tiering.eic.pages import DirectPages
from vllm.v1.kv_offload.tiering.eic.read_policy import ReadCost, ReadProgress
from vllm.v1.kv_offload.tiering.eic.transport import EicClient, RegisteredLane
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


def mixed_config():
    config = make_offloading_config(
        groups=(OffloadingGroupConfig(128, ("layer.b", "layer.a"), 3),),
        tokens_per_hash=64,
        replicated_layout=True,
        world_size=8,
        tp_size=1,
        pcp_size=8,
        worker_kv_bytes_per_block=113920,
    )
    return replace(
        config,
        mixed_indexer_group_id=1,
        model=replace(config.model, dtype="nvfp4_ds_mla"),
    )


def test_v5_object_key_matches_format_vector():
    cfg = mixed_config()
    pages = DirectPages.from_config(cfg, "test", "1" * 64, "2" * 64)
    digest = "e90e3c0d1e0e18a6272990ddc44e2cc6b6f9f3110ec059ec5046a506a585d73b"
    key = make_offload_key(b"\x01\xff", 3)
    assert pages.key(key) == f"v5:test:{digest}:01ff"
    assert (
        DirectPages.from_config(
            replace(cfg, engine_id="other"), "test", "1" * 64, "2" * 64
        )
        == pages
    )
    with pytest.raises(ValueError, match="main-group key"):
        pages.key(make_offload_key(b"\x01\xff", 1))


@pytest.mark.parametrize(
    "change",
    [
        dict(replicated_layout=False),
        dict(mixed_indexer_group_id=None),
        dict(worker_kv_bytes_per_block=114688),
    ],
)
def test_v5_rejects_non_portable_layout(change):
    with pytest.raises(ValueError, match="certified"):
        DirectPages.from_config(
            replace(mixed_config(), **change), "test", "1" * 64, "2" * 64
        )


def test_v5_slot_excludes_padding_and_adjacent_pages():
    pages = DirectPages.from_config(mixed_config(), "test", "1" * 64, "2" * 64)
    stride = 114688
    host = memoryview(bytearray([255]) * (2 * stride))
    payload = bytes(i % 255 for i in range(113920))
    pages.slot(host, stride, 1)[:] = payload
    assert bytes(host) == bytes([255]) * stride + payload + bytes([255]) * 768
    for row in (-1, 2):
        with pytest.raises(ValueError, match="exceeds"):
            pages.slot(host, stride, row)


class Buffers:
    def __init__(self):
        self.rows = []

    def append(self, ptr, size, host):
        self.rows.append((ptr, size, host))


@pytest.fixture
def sdk_client():
    sdk = SimpleNamespace(
        StringVector=list,
        IOBuffers=Buffers,
        MemoryInfo=SimpleNamespace,
        MemoryType=SimpleNamespace(MEMORY_DEFAULT=0),
        GetOption=SimpleNamespace,
        SetOption=SimpleNamespace,
        ExistOption=SimpleNamespace,
        StatusCode=SimpleNamespace(
            SUCCESS=0, PARTIAL_FAILED=1, KEY_NOT_EXIST=2, FAILED=3, TIMEOUT=4
        ),
    )
    storage = MagicMock()
    storage.register_memory.return_value = True
    return EicClient(sdk, storage, "test", 60)


def test_v5_registered_batch_retries_only_transient_rows(sdk_client):
    client = sdk_client
    pages = DirectPages.from_config(mixed_config(), "test", "1" * 64, "2" * 64)
    keys = [make_offload_key(bytes([i]), 3) for i in range(3)]
    stride = 114688
    host = memoryview(bytearray([1]) * (3 * stride))
    with RegisteredLane.open(client, pages, 3) as lane:
        base = lane.storage.data_ptr()
        assert base % 4096 == 0 and lane.pitch == stride
        bufs, info = client.storage.register_memory.call_args.args
        assert bufs.rows == [(base, 3 * stride, True)]
        assert info.type == client.sdk.MemoryType.MEMORY_DEFAULT
        client.storage.mset.return_value = (0, SimpleNamespace(status_codes=[0, 0, 0]))
        assert (
            lane.transfer(host, stride, keys, [2, 0, 1], load=False, deadline=None)
            == [True] * 3
        )
        names, buffers, option = client.storage.mset.call_args.args
        assert names == [pages.key(k) for k in keys]
        assert buffers.rows == [(base + i * stride, 113920, True) for i in range(3)]
        assert option.atomic_write and option.ns == "test" and option.ttl_second == 60
        for i in range(3):
            offset = i * lane.pitch
            assert bytes(lane.view[offset : offset + 113920]) == bytes([1]) * 113920
            lane.view[offset : offset + 113920] = bytes([7 + i]) * 113920
        client.storage.mget.side_effect = [
            (3, None, SimpleNamespace(status_codes=[0, 2, 4])),
            (0, None, SimpleNamespace(status_codes=[0])),
        ]
        assert lane.transfer(
            host, stride, keys, [2, 0, 1], load=True, deadline=None
        ) == [True, False, True]
        retry_names, option, retry_buffers = client.storage.mget.call_args.args
        assert option.atomic_read and retry_names == names[2:]
        assert retry_buffers.rows == buffers.rows[2:]
        assert bytes(host[:stride]) == bytes([1]) * stride
        for slot, value in ((2, 7), (1, 9)):
            assert (
                bytes(host[slot * stride : (slot + 1) * stride])
                == bytes([value]) * 113920 + bytes([1]) * 768
            )
    client.storage.unregister_memory.assert_called_once_with(bufs)


def test_v5_malformed_reply_cannot_publish_a_host_page(sdk_client):
    pages = DirectPages.from_config(mixed_config(), "test", "1" * 64, "2" * 64)
    data = memoryview(bytearray(114688))
    key = make_offload_key(b"page", 3)
    sdk_client.storage.mget.return_value = (0, None, SimpleNamespace(status_codes=[]))
    with RegisteredLane.open(sdk_client, pages, 1) as lane:
        lane.view[:] = bytes([7]) * len(lane.view)
        with pytest.raises(RuntimeError, match="outcome count"):
            lane.transfer(data, 114688, [key], [0], load=True, deadline=None)
        assert bytes(data) == bytes(len(data))


def test_v5_expired_probe_submits_no_io(sdk_client):
    with pytest.raises(TimeoutError, match="deadline"):
        sdk_client.request("exist", ["page"], 0.0, retry_transient=True)
    sdk_client.storage.mexist.assert_not_called()


@pytest.fixture
def eic_config(sdk_client, monkeypatch):
    sdk = sdk_client.sdk
    storage = sdk_client.storage
    sdk.__version__ = "1.7.3"
    sdk.InitOption = SimpleNamespace
    sdk.TransportType = SimpleNamespace(TRANSPORT_RDMA=0)
    sdk.LogLevel = int
    sdk.Client = lambda: storage
    monkeypatch.setitem(sys.modules, "eic", sdk)
    storage.init.return_value = storage.deinit.return_value = 0
    return dict(
        type="eic",
        endpoint="test",
        instance="test",
        namespace="test",
        domain="test",
        model_digest="1" * 64,
        layout_digest="2" * 64,
        flags_file="",
        log_dir="",
        ttl_seconds=60,
        protocol_version="v5",
        atomic_page_publish=True,
        canonical_replicated_pages=True,
        batch_chunks=2,
    )


@pytest.fixture
def factory_tier(eic_config, sdk_client):
    stride = 114688
    host = bytearray([99]) * (3 * stride)
    primary = memoryview(host).cast("B", shape=(3, stride))
    spec = TieringOffloadingSpec(mixed_config())
    config, storage = eic_config, sdk_client.storage

    @contextmanager
    def open_tier(**changes):
        tier = SecondaryTierFactory.create_secondary_tier(
            config | changes, primary, spec
        )
        try:
            yield tier, storage, host
        finally:
            tier.shutdown()

    yield open_tier
    primary.release()


def test_factory_store_lookup_and_partial_load(factory_tier):
    context = ReqContext("test")
    keys = [make_offload_key(bytes([i]), 3) for i in range(3)]
    step = ScheduleEndContext([], [])
    stride = 114688
    objects = {}

    def store(names, buffers, option):
        for name, (ptr, size, _) in zip(names, buffers.rows, strict=True):
            objects[name] = ctypes.string_at(ptr, size)
        return 0, SimpleNamespace(status_codes=[0] * len(names))

    def get(names, option, buffers):
        codes = []
        for name, (ptr, size, _) in zip(names, buffers.rows, strict=True):
            payload = objects.get(name)
            codes.append(2 if payload is None else 0)
            if payload is not None:
                ctypes.memmove(ptr, payload, size)
        return 1, None, SimpleNamespace(status_codes=codes)

    with factory_tier() as (tier, storage, host):
        storage.mset.side_effect, storage.mget.side_effect = store, get
        for i in range(3):
            host[i * stride : i * stride + 113920] = bytes([i + 1]) * 113920
            context.set_offload_key_position(keys[i], 128 * (i + 1))
        tier.submit_store(TransferJob(1, keys, np.arange(3), False, context))
        tier.drain_jobs()
        (stored,) = tier.get_finished_jobs()
        assert stored.success and stored.transfer_bytes == 3 * 113920
        storage.mexist.side_effect = lambda names, opt: (
            0,
            SimpleNamespace(status_codes=[0 if n in objects else 2 for n in names]),
        )
        assert all(tier.lookup(k, context) is LookupResult.RETRY for k in keys)
        limit = time.monotonic() + 5
        while tier.lookup(keys[-1], context) is LookupResult.RETRY:
            assert time.monotonic() < limit
            tier.on_schedule_end(step)
        assert all(tier.lookup(k, context) is LookupResult.HIT for k in keys)
        del objects[next(k for k in objects if k.endswith(":01"))]
        host[:] = bytes([7]) * len(host)
        tier.submit_load(TransferJob(2, keys[::-1], np.arange(3), True, context))
        tier.drain_jobs()
        (loaded,) = tier.get_finished_jobs()
        assert not loaded.success and loaded.successful_keys == (keys[0],)
        assert loaded.transfer_bytes == 113920
        assert (
            host == bytes([7]) * (2 * stride) + bytes([1]) * 113920 + bytes([7]) * 768
        )
        assert tier.lookup(keys[1], context) is LookupResult.MISS
        assert tier.lookup(keys[2], context) is LookupResult.MISS
        tier.on_request_finished(context)
        assert not tier.has_pending_work()
    assert storage.unregister_memory.call_count == 2
    assert storage.deinit.call_count == 3


def test_cancelled_reader_keeps_slot_and_lane_until_io_exits(factory_tier):
    entered, finish = threading.Event(), threading.Event()
    first, second = ReqContext("first"), ReqContext("second")
    key = make_offload_key(b"x", 3)

    def get(names, option, buffers):
        entered.set()
        assert finish.wait(5)
        ptr, size, _ = buffers.rows[0]
        ctypes.memset(ptr, 42, size)
        return 0, None, SimpleNamespace(status_codes=[0])

    with factory_tier(max_pending_reads=2) as (tier, storage, host):
        storage.mget.side_effect = get
        try:
            tier.submit_load(TransferJob(1, [key], np.array([0]), True, first))
            assert entered.wait(5)
            tier.submit_load(TransferJob(2, [key], np.array([1]), True, second))
            tier.on_request_finished(first)
            tier.on_request_finished(second)
            active, queued = sorted(tier.get_finished_jobs(), key=lambda r: r.job_id)
            assert not active.success and not queued.success
            assert (
                active.deferred_release is not None
                and not active.deferred_release.is_set()
            )
            assert queued.deferred_release is None and host[114688] == 99
            assert tier.has_pending_work() and storage.unregister_memory.call_count == 0
        finally:
            finish.set()
        tier.drain_jobs()
        assert active.deferred_release.is_set() and host[0] == 42
        assert host[114688] == 99 and not list(tier.get_finished_jobs())
        assert storage.mget.call_count == 1 and not tier.has_pending_work()
    assert storage.unregister_memory.call_count == 2


def test_factory_partial_registration_unwinds_sdk_clients(factory_tier, sdk_client):
    storage = sdk_client.storage
    storage.register_memory.side_effect = [True, False]
    with pytest.raises(RuntimeError, match="registration failed"), factory_tier():
        pytest.fail("tier admitted after registration failed")
    assert storage.unregister_memory.call_count == 1 and storage.deinit.call_count == 2


def _hold_budget(root, ready, stop):
    budget = HostByteBudget("shared", 100, root)
    assert budget.reserve(60, reserve_bytes=40) is not None
    ready.set()
    assert stop.wait(15)
    # No close: simulate an engine exit while a transfer still holds a lease.


def test_shared_budget_reclaims_dead_engine_and_reserves_foreground(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    peer = ctx.Process(target=_hold_budget, args=(tmp_path, ready, stop))
    peer.start()
    budget = HostByteBudget("shared", 100, tmp_path)
    try:
        assert ready.wait(15)
        assert budget.reserve(1, reserve_bytes=40) is None
        lease = budget.reserve(40)
        assert lease is not None and budget.reserve(1) is None
        lease.release()
        with pytest.raises(ValueError, match="capacity cannot change"):
            HostByteBudget("shared", 101, tmp_path)
        stop.set()
        peer.join(15)
        assert peer.exitcode == 0
        assert budget.reserve(100) is not None
    finally:
        stop.set()
        if peer.is_alive():
            peer.terminate()
        peer.join(5)
        budget.close()


def test_factory_accounts_retired_bytes_until_reader_exits(
    factory_tier, monkeypatch, tmp_path
):
    monkeypatch.setattr(host_budget, "BUDGET_ROOT", tmp_path)
    observer = HostByteBudget("test", 113920, tmp_path)
    entered, released = threading.Event(), threading.Event()
    context = ReqContext("test")
    key = make_offload_key(b"x", 3)

    def hold(*args):
        entered.set()
        assert released.wait(5)
        return 0, None, SimpleNamespace(status_codes=[0])

    try:
        with factory_tier(host_byte_budget_bytes=113920) as (tier, storage, _):
            storage.mget.side_effect = hold
            try:
                tier.submit_load(TransferJob(1, [key], np.array([0]), True, context))
                assert entered.wait(5)
                tier.submit_store(TransferJob(2, [key], np.array([1]), False, context))
                (store,) = tier.get_finished_jobs()
                assert store.job_id == 2 and not store.success
                storage.mset.assert_not_called()
                tier.on_request_finished(context)
                (read,) = tier.get_finished_jobs()
                assert read.deferred_release is not None and observer.reserve(1) is None
            finally:
                released.set()
            tier.drain_jobs()
            assert (
                read.deferred_release.is_set() and observer.reserve(113920) is not None
            )
    finally:
        observer.close()


def test_parent_caps_eic_cascades_before_pinning_and_reserving(
    eic_config, sdk_client, monkeypatch, tmp_path
):
    monkeypatch.setattr(host_budget, "BUDGET_ROOT", tmp_path)
    keys = [make_offload_key(bytes([i]), 3) for i in range(3)]
    fourth = make_offload_key(b"new", 3)
    context = ReqContext("test")
    trigger = StoreTrigger.ON_COMPUTE
    entered, resume = threading.Event(), threading.Event()

    def store(names, buffers, opt):
        entered.set()
        assert resume.wait(5)
        return 0, SimpleNamespace(status_codes=[0] * len(names))

    sdk_client.storage.mset.side_effect = store
    spec = TieringOffloadingSpec(
        replace(
            mixed_config(),
            engine_id=uuid.uuid4().hex,
            extra_config=dict(
                cpu_bytes_to_use=3 * 114688,
                tier_poll_interval_s=0,
                secondary_tiers=[
                    eic_config
                    | dict(
                        batch_chunks=3,
                        max_store_pages_per_job=2,
                        host_byte_budget_bytes=2 * 113920,
                    )
                ],
            ),
        )
    )
    manager = spec.get_manager()
    assert isinstance(manager, TieringOffloadingManager)
    try:
        manager.on_new_request(context)
        assert manager.prepare_store(keys, context, trigger=trigger) is not None
        manager.complete_store(keys, context, trigger=trigger)
        assert entered.wait(5)
        # The first two slots remain pinned by the running store. Only the third
        # cascade was rejected; its slot can be evicted independently.
        manager.poll_tiers()
        assert manager.prepare_store([fourth], context, trigger=trigger) is not None
        manager.complete_store([fourth], context, trigger=trigger, success=False)
        assert all(
            manager.primary_tier.lookup(k, context) is LookupResult.HIT
            for k in keys[:2]
        )
        assert manager.primary_tier.lookup(keys[2], context) is LookupResult.MISS
        assert len(sdk_client.storage.mset.call_args.args[0]) == 2
        resume.set()
        manager.reset_cache()
        assert not manager.secondary_tiers[0].has_pending_work()
        assert all(
            manager.primary_tier.lookup(k, context) is LookupResult.MISS for k in keys
        )
    finally:
        resume.set()
        manager.shutdown()


@pytest.mark.parametrize("completion", ["full", "gap", "cancel", "batch_error"])
def test_parallel_read_window_drains_siblings_and_never_publishes_across_gap(
    factory_tier, completion
):
    first, tail, release = threading.Event(), threading.Event(), threading.Event()
    keys = [make_offload_key(bytes([i]), 3) for i in range(3)]
    ctx = ReqContext("parallel")

    def get(names, option, buffers):
        i = int(names[0].rsplit(":", 1)[1], 16)
        if i == 0:
            first.set()
            assert release.wait(5)
            if completion == "gap":
                return 2, None, SimpleNamespace(status_codes=[2])
        elif i == 1 and completion == "batch_error":
            tail.set()
            raise RuntimeError("read failed")
        elif i == 2:
            tail.set()
        ptr, size, _ = buffers.rows[0]
        ctypes.memset(ptr, i + 7, size)
        return 0, None, SimpleNamespace(status_codes=[0])

    with factory_tier(batch_chunks=1, read_lanes=2) as (tier, storage, host):
        storage.mget.side_effect = get
        event = None
        try:
            tier.submit_load(TransferJob(1, keys, np.arange(3), True, ctx))
            assert first.wait(5) and tail.wait(5)
            assert not list(tier.get_finished_jobs())
            if completion == "cancel":
                tier.on_request_finished(ctx)
                (retired,) = tier.get_finished_jobs()
                event = retired.deferred_release
                assert event is not None and not event.is_set()
                assert retired.successful_keys == ()
        finally:
            release.set()
        tier.drain_jobs()
        if event is not None:
            assert event.is_set() and not list(tier.get_finished_jobs())
        else:
            (result,) = tier.get_finished_jobs()
            assert result.success == (completion == "full")
            expected = (
                keys
                if completion == "full"
                else keys[: int(completion == "batch_error")]
            )
            assert result.successful_keys == tuple(expected)
            assert result.transfer_bytes == 113920 * len(expected)
        assert host[0] == (99 if completion == "gap" else 7)
        assert not tier.has_pending_work()


class _Prompt(ReqContext):
    @property
    def num_prompt_tokens(self) -> int:
        return 4096


def test_read_cost_charges_queue_h2d_and_bounded_replay():
    cost = ReadCost(44512, 113920, 8, 4, 128, 0)
    n = 96
    soft, hard = cost.budgets(n, n * 128, 3)
    assert soft == pytest.approx(2.75 * (0.01 + n * 113920 / 900_000_000) + 0.05)
    assert hard == pytest.approx(
        (0.65 * n * 128 - 134) / 44512 - n * 113920 * 8 / 40_000_000_000
    )
    queued, hard2 = cost.budgets(n, n * 128, 4)
    assert soft < queued < hard2 == hard
    cost.observe(16 * 113920, 0.01)
    assert cost.bytes_per_second == 16 * 113920 / 0.01
    assert cost.budgets(1, 128, 0) == (0.0, 0.0)


def test_parallel_progress_window_cannot_be_renewed_by_polling():
    p = ReadProgress(10, 12, (10.4, 12))
    p.staged = 8
    p.mark_verified(10.1)
    assert p.retry_at(10.41, 16, 0) is None
    assert p.retry_at(10.41, 16, 4) == pytest.approx(10.7)
    assert p.retry_at(10.65, 16, 4) == pytest.approx(10.7)
    assert p.retry_at(10.71, 16, 4) is None
    large = ReadProgress(10, 16, None, staged=3584)
    large.mark_verified(10.6)
    large.mark_verified(10.7)
    assert large.retry_at(11.02, 4096, 2560) == pytest.approx(11.1)
    assert large.retry_at(11.11, 4096, 2560) is None


def test_factory_declines_uneconomic_read_before_io(factory_tier):
    key = make_offload_key(b"x", 3)
    ctx = _Prompt("short-hit")
    with factory_tier(read_recompute_tokens_per_second=44512) as (tier, storage, _):
        tier.submit_load(TransferJob(1, [key], np.array([0]), True, ctx))
        (result,) = tier.get_finished_jobs()
        assert not result.success and tier.lookup(key, ctx) is LookupResult.MISS
        storage.mget.assert_not_called()


def test_factory_stalled_window_falls_back_before_sdk_returns(
    factory_tier, monkeypatch
):
    now = time.monotonic()
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(eic_manager, "time", clock)
    entered = [threading.Event(), threading.Event()]
    release = threading.Event()
    keys = [make_offload_key(bytes([i]), 3) for i in range(3)]

    def hold(names, opts, buffers):
        i = int(names[0].rsplit(":", 1)[1], 16)
        if i < 2:
            entered[i].set()
            assert release.wait(5)
        return 0, None, SimpleNamespace(status_codes=[0])

    # At this rate 3 pages justify a ~1.93s SDK budget; initial patience
    # is ~0.28s. Both executing lanes can recover once, not indefinitely.
    with factory_tier(
        read_recompute_tokens_per_second=60, batch_chunks=1, read_lanes=2
    ) as (tier, storage, _):
        storage.mget.side_effect = hold
        try:
            tier.submit_load(
                TransferJob(1, keys, np.arange(3), True, _Prompt("stalled"))
            )
            assert all(e.wait(5) for e in entered)
            now += 0.3
            assert not list(tier.get_finished_jobs())
            now += 0.3
            (result,) = tier.get_finished_jobs()
            assert not result.success and result.successful_keys == ()
            event = result.deferred_release
            assert event is not None and not event.is_set()
        finally:
            release.set()
        tier.drain_jobs()
        assert event.is_set() and not list(tier.get_finished_jobs())


@pytest.mark.parametrize("cancel", [False, True])
def test_admission_verified_prefix_between_steps(
    eic_config, sdk_client, monkeypatch, cancel
):
    monkeypatch.setenv("EIC_ADMISSION_PROMOTION", "1")
    keys = [make_offload_key(bytes([i]), 3) for i in range(7)]
    context = _Prompt("early")
    started, resume = threading.Event(), threading.Event()

    def exist(names, opt):
        started.set()
        assert resume.wait(5)
        return 1, SimpleNamespace(status_codes=[0, 0, 0, 0, 2, 0, 0])

    def load(names, opt, buffers):
        for ptr, size, _ in buffers.rows:
            ctypes.memset(ptr, 37, size)
        return 0, None, SimpleNamespace(status_codes=[0] * len(names))

    sdk_client.storage.mexist.side_effect = exist
    sdk_client.storage.mget.side_effect = load
    spec = TieringOffloadingSpec(
        replace(
            mixed_config(),
            engine_id=uuid.uuid4().hex,
            extra_config=dict(
                cpu_bytes_to_use=12 * 114688,
                tier_poll_interval_s=0,
                secondary_tiers=[
                    eic_config
                    | dict(
                        read_lanes=2,
                        batch_chunks=8,
                        read_recompute_tokens_per_second=100,
                    )
                ],
            ),
        )
    )
    manager = spec.get_manager()
    assert isinstance(manager, TieringOffloadingManager)
    try:
        manager.on_new_request(context)
        manager.offer_admission(context, keys)
        assert started.wait(5)
        assert not manager.admission_is_resident(context)
        if cancel:
            manager.on_request_finished(context)
        resume.set()
        if cancel:
            manager.reset_cache()
            manager.poll_tiers()
            assert sdk_client.storage.mget.call_count == 0
        else:
            until = time.monotonic() + 5
            while manager.primary_tier.lookup(keys[3], context) is not LookupResult.HIT:
                assert time.monotonic() < until
                manager.poll_tiers()
            assert manager.admission_is_resident(context)
            assert all(
                manager.primary_tier.lookup(k, context) is LookupResult.HIT
                for k in keys[:4]
            )
            assert all(
                manager.primary_tier.lookup(k, context) is LookupResult.MISS
                for k in keys[4:]
            )
            assert sdk_client.storage.mget.call_count == 1
            manager.on_request_finished(context)
    finally:
        resume.set()
        manager.shutdown()
