# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob
from vllm.v1.kv_offload.tiering.eic import (
    EicTierManager,
    _EicAdmissionAnswers,
    _EicAdmissionMiss,
    _EicLookup,
    _EicReadProgress,
    _is_certified_direct_page_group,
)
from vllm.v1.kv_offload.tiering.eic_prefetch import EicPrefetchIntake
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

_SCHEDULE_END = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())


def _wait_for(condition):
    deadline = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < deadline, "EIC test did not reach its next state"
        time.sleep(0.001)


@pytest.mark.parametrize("count", [57, 115, 128, 129])
def test_v5_single_batch_uses_the_assigned_read_worker(count, monkeypatch):
    tier = object.__new__(EicTierManager)
    tier._read_receipts = True
    tier._read_batch_executor = object()
    tier._batch_chunks = 128
    lane, job = object(), object()
    pages = [(i.to_bytes(4, "little"), {}) for i in range(count)]
    deadline = time.monotonic() + 5
    caller = threading.get_ident()

    def inline(assigned, rows, limit, *, observed_job):
        assert count <= 128 and assigned is lane and rows == pages
        assert limit == deadline and observed_job is job
        assert threading.get_ident() == caller
        return [], count

    def window(assigned, rows, limit, observed_job, progress):
        assert progress is None
        assert count > 128 and assigned is lane and rows == pages
        assert limit == deadline and observed_job is job
        yield [], count

    monkeypatch.setattr(tier, "_load_page_batch", inline)
    monkeypatch.setattr(tier, "_load_page_window", window)
    assert list(tier._load_page_batches(job, lane, pages, deadline)) == [([], count)]
    if count <= 128:
        with pytest.raises(TimeoutError):
            list(tier._load_page_batches(job, lane, pages, time.monotonic() - 1))


def test_v5_read_budget_only_uses_the_assigned_lane():
    tier = object.__new__(EicTierManager)
    tier._direct_pages = True
    tier._batch_chunks = 64
    tier._read_lane_count = 4
    tier._pending_reads = 3
    tier._observed_read_rate = 1_500_000_000
    tier._read_recompute_tokens_per_second = 44_512
    tier._bytes_per_rank = 117_216
    tier._ranks = 1
    tier._canonical_groups = (4,)
    tier._host_rank_count = 8
    tier._read_timeout_ms = 0
    tier._allow_dp_schedule_wait = False
    patience, hard = tier._read_budgets_seconds(57, 57 * 128, 57 * 113_920)
    io = 0.01 + 57 * 113_920 / tier._observed_read_rate
    assert patience == pytest.approx(2.75 * io)
    assert hard == pytest.approx(
        (0.65 * 57 * 128 - 134) / 44_512 - 2 * 57 * 117_216 / 40_000_000_000
    )
    assert patience < hard
    tier._pending_reads = 4
    queued_patience, queued_hard = tier._read_budgets_seconds(
        57, 57 * 128, 57 * 113_920
    )
    assert patience < queued_patience < queued_hard == hard


def test_v5_read_retries_transient_rows_in_the_same_registered_buffers():
    status = SimpleNamespace(
        SUCCESS=0, PARTIAL_FAILED=1, KEY_NOT_EXIST=2, FAILED=3, CLIENT_INTERNAL_ERROR=4
    )

    class Buffers(list):
        def append(self, address, length, registered):
            assert registered
            super().append((address, length))

    calls = []

    def mget(keys, options, buffers):
        calls.append((keys, buffers, options.atomic_read, options.timeout_ms))
        return (
            status.PARTIAL_FAILED,
            None,
            SimpleNamespace(
                status_codes=[status.SUCCESS, status.CLIENT_INTERNAL_ERROR]
            ),
        )

    tier = object.__new__(EicTierManager)
    tier._sdk = SimpleNamespace(
        StatusCode=status,
        IOBuffers=Buffers,
        StringVector=list,
        GetOption=SimpleNamespace,
    )
    tier._namespace = "test"
    tier._read_receipts = False
    lane = SimpleNamespace(
        staging=SimpleNamespace(data_ptr=lambda: 512),
        client=SimpleNamespace(storage=SimpleNamespace(mget=mget)),
    )
    rows = [(name, offset, 8) for offset, name in enumerate("abcd", start=1)]
    start = SimpleNamespace(
        status_codes=[
            status.SUCCESS,
            status.CLIENT_INTERNAL_ERROR,
            status.KEY_NOT_EXIST,
            status.CLIENT_INTERNAL_ERROR,
        ]
    )
    deadline = time.monotonic() + 1.0

    failures = {}
    assert tier._retry_direct_read(
        lane, rows, deadline, status.FAILED, start, failures=failures
    ) == [
        True,
        True,
        False,
        False,
    ]
    assert failures == {
        2: (str(status.FAILED), str(status.KEY_NOT_EXIST)),
        3: (str(status.PARTIAL_FAILED), str(status.CLIENT_INTERNAL_ERROR)),
    }
    [(keys, buffers, atomic, timeout_ms)] = calls
    assert keys == ["b", "d"]
    assert buffers == [(514, 8), (516, 8)]
    assert atomic and 0 < timeout_ms <= 1000
    calls.clear()
    assert tier._retry_direct_read(lane, rows, 0, status.FAILED, start) == [
        True,
        False,
        False,
        False,
    ]
    assert not calls


@pytest.fixture
def fake_eic_transport(monkeypatch, request):
    release = threading.Event()
    started = [threading.Event() for _ in range(6)]
    status = SimpleNamespace(
        SUCCESS=0, PARTIAL_FAILED=1, KEY_NOT_EXIST=2, FAILED=3, TIMEOUT=4
    )
    fail_probe_once = getattr(request, "param", False)

    class Buffers(list):
        def append(self, address, length, registered):
            super().append((address, length))

    class Client:
        def init(self, instance, endpoint, options):
            return status.SUCCESS

        def deinit(self):
            return status.SUCCESS

        def register_memory(self, buffers, info):
            return True

        def unregister_memory(self, buffers):
            pass

        def mexist(self, keys, options):
            nonlocal fail_probe_once
            if fail_probe_once:
                fail_probe_once = False
                return status.FAILED, SimpleNamespace(
                    status_codes=[status.TIMEOUT] + [status.SUCCESS] * (len(keys) - 1)
                )
            return status.SUCCESS, SimpleNamespace(status_codes=[0] * len(keys))

        def mget(self, keys, options, buffers):
            for key in keys:
                started[int(key.rsplit(":", 1)[-1], 16)].set()
            assert release.wait(5), "EIC test transport was never released"
            for address, length in buffers:
                assert address % 4096 == 0
                # In this synthetic layout, only the 8-byte v5 payload travels.
                assert length == 8
                ctypes.memset(address, 0x47, length)
            return status.SUCCESS, None, SimpleNamespace(status_codes=[0] * len(keys))

    monkeypatch.setitem(
        sys.modules,
        "eic",
        SimpleNamespace(
            __version__="1.7.3",
            Client=Client,
            TransportType=SimpleNamespace(TRANSPORT_RDMA=1),
            LogLevel=int,
            InitOption=SimpleNamespace,
            IOBuffers=Buffers,
            MemoryInfo=SimpleNamespace,
            MemoryType=SimpleNamespace(MEMORY_DEFAULT=0, MEMORY_CUDA=1),
            StatusCode=status,
            StringVector=list,
            ExistOption=SimpleNamespace,
            GetOption=SimpleNamespace,
            SetOption=SimpleNamespace,
        ),
    )
    # The fake SDK uses process memory and does not require CUDA pinning.
    torch_empty = torch.empty

    def empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return torch_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return started, release


@pytest.mark.parametrize("timeout_ms", [0, 70])
def test_pcp_single_batch_read_allows_retry_within_economic_budget(
    fake_eic_transport, tmp_path, timeout_ms, monkeypatch
):
    sdk = sys.modules["eic"]
    registrations = []

    def register_memory(self, buffers, info):
        registrations.append((buffers, info))
        return True

    monkeypatch.setattr(sdk.Client, "register_memory", register_memory)
    options = {
        "type": "eic",
        "endpoint": "localhost:1",
        "instance": "test",
        "namespace": "",
        "domain": "test",
        "model_digest": "a" * 64,
        "layout_digest": "b" * 64,
        "flags_file": str(tmp_path / "client.flags"),
        "log_dir": str(tmp_path),
        "ttl_seconds": 1,
        "protocol_version": "v5",
        "atomic_page_publish": True,
        "canonical_replicated_pages": True,
        "batch_chunks": 64,
        "read_timeout_ms": timeout_ms,
        "read_recompute_tokens_per_second": 44_512,
    }
    config = replace(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            engine_id=tmp_path.name,
            tokens_per_hash=128,
            groups=(OffloadingGroupConfig(128, ("layer",), 4),),
            world_size=8,
            tp_size=1,
            pcp_size=8,
            extra_config={"secondary_tiers": [options]},
        ),
        packed_group_byte_ranges=((4, ((0, 8),)),),
        packed_pcp_replicated_groups=(4,),
        packed_pcp_single_copy_host=True,
    )
    manager = TieringOffloadingSpec(config).get_manager()
    try:
        tier = manager.secondary_tiers[0]
        assert isinstance(tier, EicTierManager)
        assert registrations
        for buffers, info in registrations:
            assert info.type == sdk.MemoryType.MEMORY_DEFAULT
            assert not hasattr(info, "cuda_id")
            assert all(address % 4096 == 0 for address, _ in buffers)
        patience, hard = tier._read_budgets_seconds(57, 57 * 128, 57 * 113_920)
        if timeout_ms:
            assert patience == hard == 0.07
            assert tier._read_budgets_seconds(115, 115 * 128, 115 * 113_920) == (
                0.0,
                0.0,
            )
        else:
            assert 0.08 < patience <= hard < 0.11
        assert tier._read_budgets_seconds(1, 128, 113_920) == (0.0, 0.0)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("saturate_queue", [False, True])
@pytest.mark.parametrize("fake_eic_transport", [False, True], indirect=True)
@pytest.mark.parametrize("prefix_start", [0, 16_384])
def test_v5_prefetch_submits_confirmed_prefix_without_a_second_step(
    fake_eic_transport, monkeypatch, tmp_path, saturate_queue, prefix_start
):
    started, release = fake_eic_transport
    monkeypatch.setenv("EIC_EARLY_PROMOTE_MAX_PROMPT_TOKENS", "0")
    options = {
        "type": "eic",
        "endpoint": "localhost:1",
        "instance": "test",
        "namespace": "",
        "domain": "test",
        "model_digest": "a" * 64,
        "layout_digest": "b" * 64,
        "flags_file": str(tmp_path / "client.flags"),
        "log_dir": str(tmp_path),
        "ttl_seconds": 1,
        "protocol_version": "v5",
        "atomic_page_publish": True,
        "canonical_replicated_pages": True,
        "read_lanes": 1,
        "max_pending_reads": 1,
        "read_recompute_tokens_per_second": 1000,
    }
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        engine_id=tmp_path.name,
        tokens_per_hash=128,
        groups=(OffloadingGroupConfig(128, ("layer",), 4),),
        extra_config={"secondary_tiers": [options]},
    )
    config = replace(
        config,
        packed_group_byte_ranges=((4, ((0, 8),)),),
        packed_pcp_replicated_groups=(4,),
    )
    manager = TieringOffloadingSpec(config).get_manager()
    assert isinstance(manager, TieringOffloadingManager)
    context = ReqContext(req_id="prefetch", prompt_tokens=prefix_start + 8192)
    keys = [make_offload_key(bytes([i]), 4) for i in range(3)]
    for key, end in zip(keys, (128, 256, 512), strict=True):
        context.set_offload_key_position(key, prefix_start + end)
    other = ReqContext(req_id="next", prompt_tokens=8192)
    other_keys = [make_offload_key(bytes([i]), 4) for i in (4, 5)]
    for key, end in zip(other_keys, (128, 256), strict=True):
        other.set_offload_key_position(key, end)

    def completed():
        with manager.lock:
            return [manager.primary_tier.lookup(key, context) for key in keys] == [
                LookupResult.HIT,
                LookupResult.HIT,
                LookupResult.MISS,
            ]

    try:
        with manager.lock:
            manager.on_new_request(context)
            assert [manager.lookup(key, context) for key in keys] == [
                LookupResult.RETRY
            ] * 3
            manager.on_schedule_end(_SCHEDULE_END)
        assert started[0].wait(2) and started[1].wait(2)
        assert not started[2].is_set()
        # Only the owner of this submitted prefix can defer the rest of its scan.
        with manager.lock:
            assert context.pending_prefix_key == keys[0]
            assert other.pending_prefix_key is None
        if saturate_queue:
            tier = manager.secondary_tiers[0]
            assert isinstance(tier, EicTierManager)
            assert tier._early_promotions is not None
            with manager.lock:
                manager.on_new_request(other)
                assert [manager.lookup(key, other) for key in other_keys] == [
                    LookupResult.RETRY
                ] * 2
                manager.on_schedule_end(_SCHEDULE_END)
            _wait_for(lambda: not tier._early_promotions.empty())
            with manager.lock:
                manager.poll_tiers()
                assert not tier._early_promotions.empty()
        release.set()
        if saturate_queue:
            assert started[4].wait(2) and started[5].wait(2)
        else:
            _wait_for(completed)
            with manager.lock:
                assert context.pending_prefix_key is None
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.parametrize("queue_depth", [None, 4])
def test_eic_promotions_reap_between_steps(
    fake_eic_transport, tmp_path, queue_depth, monkeypatch
):
    monkeypatch.setenv("EIC_ADMISSION_PROMOTION", "1")
    started, release = fake_eic_transport
    tier_config = {
        "type": "eic",
        "endpoint": "localhost:1",
        "instance": "test",
        "namespace": "",
        "domain": "test",
        "model_digest": "a" * 64,
        "layout_digest": "b" * 64,
        "flags_file": str(tmp_path / "client.flags"),
        "log_dir": str(tmp_path),
        "ttl_seconds": 1,
        "protocol_version": "v5",
        "atomic_page_publish": True,
        "canonical_replicated_pages": True,
        "read_lanes": 2,
    }
    if queue_depth is not None:
        tier_config["max_pending_reads"] = queue_depth
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        engine_id=tmp_path.name,
        tokens_per_hash=128,
        groups=(OffloadingGroupConfig(128, ("layer",), 4),),
        extra_config={"secondary_tiers": [tier_config]},
    )
    config = replace(
        config,
        packed_group_byte_ranges=((4, ((0, 8),)),),
        packed_pcp_replicated_groups=(4,),
    )
    manager = TieringOffloadingSpec(config).get_manager()
    assert isinstance(manager, TieringOffloadingManager)
    contexts = [ReqContext(req_id=str(i)) for i in range(queue_depth or 1)]
    keys = [make_offload_key(bytes([i]), 4) for i in range(len(contexts))]
    requests = list(zip(keys, contexts, strict=True))

    def stage_promotions():
        with manager.lock:
            results = [manager.lookup(key, ctx) for key, ctx in requests]
            manager.on_schedule_end(_SCHEDULE_END)
        return all(result is LookupResult.HIT_PENDING for result in results)

    if queue_depth:
        expected = [
            LookupResult.MISS,
            LookupResult.HIT,
            LookupResult.HIT,
            LookupResult.MISS,
        ]
    else:
        expected = [LookupResult.HIT]

    def completions_ready():
        with manager.lock:
            actual = [manager.primary_tier.lookup(key, ctx) for key, ctx in requests]
            return (
                actual == expected
                and manager.primary_tier.num_deferred_release_chunks == 0
            )

    try:
        with manager.lock:
            tier = manager.secondary_tiers[0]
            assert tier.can_stage_admission_promotion(0)
            assert tier.can_stage_admission_promotion(1) == (queue_depth is not None)
            assert not tier.can_stage_admission_promotion(3)
            for _, ctx in requests:
                manager.on_new_request(ctx)
        _wait_for(stage_promotions)
        assert started[0].wait(3)
        with manager.lock:
            assert not tier.can_stage_admission_promotion(0)
        if queue_depth:
            assert started[1].wait(3)
            with manager.lock:
                assert not tier.can_stage_promotion(0)
                # Cancel both a real transfer and a queued job.
                manager.on_request_finished(contexts[0])
                manager.on_request_finished(contexts[3])

            def cancelled_while_dma_active():
                with manager.lock:
                    return (
                        manager.primary_tier.num_deferred_release_chunks == 1
                        and tier.can_stage_promotion(0)
                        and not tier.can_stage_promotion(1)
                    )

            _wait_for(cancelled_while_dma_active)

        release.set()
        # No scheduler step is run after releasing the transport.
        _wait_for(completions_ready)
        with manager.lock:
            assert manager.has_pending_work()
            assert manager.get_stats() is not None
            assert not manager.has_pending_work()
        if queue_depth:
            assert not started[3].is_set()
    finally:
        release.set()
        manager.shutdown()


def test_direct_eic_probes_only_the_first_page_after_a_local_hit(
    fake_eic_transport, monkeypatch, tmp_path
):
    started, release = fake_eic_transport
    monkeypatch.setenv("EIC_EARLY_PROMOTE_MAX_PROMPT_TOKENS", "0")
    options = {
        "type": "eic",
        "endpoint": "localhost:1",
        "instance": "test",
        "namespace": "",
        "domain": "test",
        "model_digest": "a" * 64,
        "layout_digest": "b" * 64,
        "flags_file": str(tmp_path / "client.flags"),
        "log_dir": str(tmp_path),
        "ttl_seconds": 1,
        "protocol_version": "v5",
        "atomic_page_publish": True,
        "canonical_replicated_pages": True,
        "read_lanes": 1,
        "read_min_prompt_tokens": 16_384,
        "read_recompute_tokens_per_second": 1_000,
    }
    config = replace(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            engine_id=tmp_path.name,
            tokens_per_hash=128,
            groups=(OffloadingGroupConfig(128, ("layer",), 4),),
            extra_config={"secondary_tiers": [options]},
        ),
        packed_group_byte_ranges=((4, ((0, 8),)),),
        packed_pcp_replicated_groups=(4,),
    )
    manager = TieringOffloadingSpec(config).get_manager()
    keys = [make_offload_key(bytes([i]), 4) for i in (1, 2, 3)]
    first, later, _ = keys
    short = ReqContext(req_id="short", prompt_tokens=32_768)
    short.local_cache_hit_tokens = 30_720
    long = ReqContext(req_id="long", prompt_tokens=131_072)
    long.local_cache_hit_tokens = 65_536
    for page, key in enumerate(keys, 1):
        long.set_offload_key_position(key, 65_536 + page * 128)
    tier = manager.secondary_tiers[0]
    try:
        with manager.lock:
            assert tier.lookup(first, short) is LookupResult.MISS
            scheduler = object.__new__(OffloadingConnectorScheduler)
            scheduler.manager = manager
            manager.on_new_request(long)

            def long_suffix():
                yield first
                pytest.fail("scanned beyond the pending first EIC suffix probe")

            assert (
                scheduler._maximal_prefix_lookup(long_suffix(), long, None, None, 512)
                is None
            )
            assert tier.lookup(later, long) is LookupResult.RETRY
            manager.on_schedule_end(_SCHEDULE_END)

        _wait_for(lambda: not tier._lookup._pending_results.empty())
        with manager.lock:
            assert not started[1].is_set()
            assert (
                scheduler._maximal_prefix_lookup(iter(keys), long, None, None, 512)
                is None
            )
            assert all(
                manager.primary_tier.lookup(key, long) is LookupResult.MISS
                for key in keys
            )
            manager.on_schedule_end(_SCHEDULE_END)
        assert all(started[i].wait(2) for i in (1, 2, 3))
        release.set()
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.parametrize(
    "cancel,resident", [(False, False), (True, False), (False, True)]
)
def test_input_prefetch_respects_abort_and_a_local_prefix(cancel, resident):
    pending = []
    probes = []

    def submit(run):
        pending.append(run)
        return True

    def exists(keys, budget):
        assert budget > 0
        probes.extend(keys)
        return frozenset(keys)

    tier = SimpleNamespace(
        advisory_page_budget=2,
        submit_prefix_advisory=submit,
        lookup_prefix_advisory=exists,
    )
    pool = BlockPool(2, enable_caching=True, hash_block_size=128)
    request = SimpleNamespace(
        request_id="read-ahead",
        num_prompt_tokens=385,
        block_hashes=[b"one", b"two", b"three"],
        resumable=False,
        skip_reading_prefix_cache=False,
        eic_prefetch_ticket=None,
    )
    if resident:
        pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(request.block_hashes[0], 4), pool.blocks[1]
        )
    intake = EicPrefetchIntake(tier, pool, 4, 1, lambda request: True)
    intake.submit(request)
    assert len(pending) == 1 and not probes
    if cancel:
        intake.cancel([request.request_id])
    pending[0]()
    keys = [make_offload_key(block_hash, 4) for block_hash in request.block_hashes[:2]]
    if cancel or resident:
        assert not probes and not request.eic_prefetch_ticket.consume()
    else:
        assert probes == keys
        assert request.eic_prefetch_ticket.consume() == frozenset(keys)


@pytest.fixture
def transfer_only_manager(fake_eic_transport, tmp_path, request):
    eic = {
        "type": "eic",
        "endpoint": "localhost:1",
        "instance": "test",
        "namespace": "",
        "domain": "test",
        "model_digest": "a" * 64,
        "layout_digest": "b" * 64,
        "flags_file": str(tmp_path / "client.flags"),
        "log_dir": str(tmp_path),
        "ttl_seconds": 1,
        "protocol_version": "v5",
        "atomic_page_publish": True,
        "canonical_replicated_pages": True,
        "read_lanes": 1,
        "store_min_prompt_tokens": 4096,
        "host_byte_budget_bytes": 1 << 20,
    }
    eic.update(getattr(request, "param", {}))
    config = replace(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            engine_id=tmp_path.name,
            tokens_per_hash=128,
            groups=(OffloadingGroupConfig(128, ("layer",), 4),),
            extra_config={"secondary_tiers": [eic], "host_l2_cache_enabled": False},
        ),
        packed_group_byte_ranges=((4, ((0, 8),)),),
        packed_pcp_replicated_groups=(4,),
    )
    manager = TieringOffloadingSpec(config).get_manager()
    try:
        yield manager
    finally:
        fake_eic_transport[1].set()
        manager.shutdown()


@pytest.mark.parametrize("terminal", ["consumed", "abort_inflight", "abort_ready"])
def test_transfer_only_slot_remains_reserved_until_its_last_ack(
    fake_eic_transport, transfer_only_manager, terminal
):
    started, release = fake_eic_transport
    manager = transfer_only_manager
    ctx = ReqContext(req_id="transfer", prompt_tokens=8_192)
    key = make_offload_key(b"\x01", 4)
    ctx.set_offload_key_position(key, 128)
    primary = manager.primary_tier
    initial_free = primary._get_num_free_chunks()

    def submitted():
        with manager.lock:
            manager.lookup(key, ctx)
            manager.on_schedule_end(_SCHEDULE_END)
        return started[1].is_set()

    def wait_for_slots(free):
        def reached():
            with manager.lock:
                manager.poll_tiers()
                return primary._get_num_free_chunks() == free

        _wait_for(reached)

    try:
        with manager.lock:
            manager.on_new_request(ctx)
        _wait_for(submitted)
        with manager.lock:
            assert primary._get_num_free_chunks() == initial_free - 1
            if terminal == "abort_inflight":
                manager.on_request_finished(ctx)
                manager.poll_tiers()
                assert primary.lookup(key, ctx) is LookupResult.MISS
                assert primary._get_num_free_chunks() == initial_free - 1
        release.set()
        if terminal != "abort_inflight":

            def ready():
                with manager.lock:
                    manager.poll_tiers()
                    return primary.lookup(key, ctx) is LookupResult.HIT

            _wait_for(ready)
            with manager.lock:
                if terminal == "consumed":
                    manager.prepare_load([key], ctx)
                    manager.prepare_load([key], ctx)
                    manager.complete_load([key], ctx)
                    assert primary.lookup(key, ctx) is LookupResult.HIT
                    assert primary._get_num_free_chunks() == initial_free - 1
                    manager.complete_load([key], ctx)
                manager.on_request_finished(ctx)
        wait_for_slots(initial_free)
        with manager.lock:
            assert primary.lookup(key, ctx) is LookupResult.MISS
    finally:
        release.set()


@pytest.mark.parametrize("eligible", [False, True])
def test_transfer_only_store_preserves_eic_write_and_skips_ineligible_d2h(
    monkeypatch, fake_eic_transport, transfer_only_manager, eligible
):
    started, release = fake_eic_transport
    manager = transfer_only_manager
    tier = manager.secondary_tiers[0]
    primary = manager.primary_tier
    initial_free = primary._get_num_free_chunks()
    ctx = ReqContext(req_id="cascade", prompt_tokens=8192 if eligible else 2048)
    key = make_offload_key(b"\x01", 4)
    writes = []

    def mset(keys, buffers, options):
        assert options.atomic_write
        writes.extend(
            (key, ctypes.string_at(address, length))
            for key, (address, length) in zip(keys, buffers, strict=True)
        )
        started[0].set()
        assert release.wait(5)
        return 0, SimpleNamespace(status_codes=[0] * len(keys))

    monkeypatch.setattr(tier._write_lane.client.storage, "mset", mset, raising=False)
    with manager.lock:
        manager.on_new_request(ctx)
        prepared = manager.prepare_store([key], ctx)
        assert prepared is not None
        if eligible:
            assert prepared.keys_to_store == [key]
            [slot] = prepared.store_spec.chunk_ids
            offset = int(slot) * tier.block_size_bytes
            tier._data[offset : offset + 8] = b"abcdefgh"
            manager.complete_store([key], ctx)
        else:
            assert not prepared.keys_to_store
            assert primary._get_num_free_chunks() == initial_free
        manager.on_request_finished(ctx)
    if eligible:
        assert started[0].wait(2)
        with manager.lock:
            assert primary._get_num_free_chunks() == initial_free - 1
            assert writes == [(tier._page_key(b"\x01"), b"abcdefgh")]
        release.set()

    def slots_released():
        with manager.lock:
            manager.poll_tiers()
            return primary._get_num_free_chunks() == initial_free

    _wait_for(slots_released)
    with manager.lock:
        assert primary.lookup(key, ctx) is LookupResult.MISS
        assert len(writes) == int(eligible)


@pytest.mark.parametrize(
    "transfer_only_manager",
    [{"read_lanes": 2, "batch_chunks": 1, "read_recompute_tokens_per_second": 120}],
    indirect=True,
)
@pytest.mark.parametrize("end", ["complete", "expired", "cancel", "miss", "error"])
@pytest.mark.parametrize("head_blocked", [False, True])
def test_parallel_read_recovery_preserves_prefix_and_slot_lifetime(
    transfer_only_manager, end, head_blocked, monkeypatch
):
    from vllm.v1.kv_offload.tiering import eic

    manager = transfer_only_manager
    tier = manager.secondary_tiers[0]
    ctx = ReqContext(req_id="lag", prompt_tokens=768)
    keys = [make_offload_key(bytes([i]), 4) for i in range(5)]
    for i, key in enumerate(keys, start=1):
        ctx.set_offload_key_position(key, i * 128)
    job = TransferJob(1, keys, np.arange(5), True, ctx)
    now = 10.0
    clock = SimpleNamespace(**vars(time))
    clock.monotonic = lambda: now
    monkeypatch.setattr(eic, "time", clock)
    release = threading.Event()

    def load(lane, pages, deadline, *, observed_job):
        nonlocal now
        (page,) = pages
        key, index = page[1][4]
        if head_blocked and index == 0:
            assert release.wait(5)
        elif index == 0:
            now += 0.02
        elif index == 1 and end == "miss":
            return [], 0
        elif index == 1 and end == "error":
            raise TimeoutError
        elif head_blocked:
            now += 0.02
        else:
            assert release.wait(5)
        return [key], 8

    monkeypatch.setattr(tier, "_load_page_batch", load)
    failed = end in ("miss", "error")
    with manager.lock:
        try:
            tier._submit(job, load=True)
            progress = tier._read_progress[1]
            _, future, soft = tier._pending[1]

            def ready():
                with progress.lock:
                    if head_blocked:
                        if failed:
                            return progress.recovery_window is None
                        return sorted(progress.keys) == sorted(keys[1:])
                    return progress.keys == keys[:1] and (
                        not failed or progress.recovery_window is None
                    )

            _wait_for(ready)
            now = soft + 0.01
            if not failed:
                assert not list(tier.get_finished_jobs())
                until = tier._pending[1][2]
                assert now < until <= soft + 0.30
                if end == "complete":
                    release.set()
                    future.result(timeout=3)
                    (result,) = tier.get_finished_jobs()
                    # Complete parallel reads return batches in completion
                    # order. Check every key exactly once.
                    assert result.success and result.successful_keys
                    assert sorted(result.successful_keys) == sorted(keys)
                    assert tier._pending_reads == 0
                    return
                if end == "cancel":
                    ctx.request_finished = True
                else:
                    now = until + 0.01
            (result,) = tier.get_finished_jobs()
            assert result.successful_keys == (
                () if head_blocked or end == "cancel" else tuple(keys[:1])
            )
            assert not result.deferred_release.is_set()
            assert tier._pending_reads == 1
            release.set()
            future.result(timeout=3)
            assert not list(tier.get_finished_jobs())
            assert result.deferred_release.is_set()
            assert tier._pending_reads == 0
        finally:
            release.set()


@pytest.mark.parametrize(
    "transfer_only_manager",
    [{"read_lanes": 2, "batch_chunks": 1, "read_recompute_tokens_per_second": 120}],
    indirect=True,
)
@pytest.mark.parametrize("end", ["complete", "expired", "cancel"])
def test_first_read_window_handles_stalled_lanes(
    transfer_only_manager, monkeypatch, end
):
    from vllm.v1.kv_offload.tiering import eic

    manager = transfer_only_manager
    tier = manager.secondary_tiers[0]
    ctx = ReqContext(req_id="first", prompt_tokens=768)
    keys = [make_offload_key(bytes([i]), 4) for i in range(5)]
    for i, key in enumerate(keys, start=1):
        ctx.set_offload_key_position(key, i * 128)
    job = TransferJob(1, keys, np.arange(5), True, ctx)
    now = 10.0
    clock = SimpleNamespace(**vars(time))
    clock.monotonic = lambda: now
    monkeypatch.setattr(eic, "time", clock)
    started = [threading.Event() for _ in range(2)]
    release = threading.Event()

    def load(lane, pages, deadline, *, observed_job):
        (page,) = pages
        key, index = page[1][4]
        if index < 2:
            started[index].set()
            assert release.wait(5)
        return [key], 8

    monkeypatch.setattr(tier, "_load_page_batch", load)
    with manager.lock:
        try:
            tier._submit(job, load=True)
            _, future, soft = tier._pending[1]
            assert all(event.wait(2) for event in started)
            now = soft + 0.01
            assert list(tier.get_finished_jobs()) == []
            until = tier._pending[1][2]
            assert now < until <= soft + 0.30
            assert tier._pending_reads == 1
            if end == "complete":
                release.set()
                future.result(timeout=3)
                (result,) = tier.get_finished_jobs()
                assert result.success and sorted(result.successful_keys) == sorted(keys)
            else:
                if end == "cancel":
                    ctx.request_finished = True
                else:
                    now = until + 0.01
                (result,) = tier.get_finished_jobs()
                assert result.successful_keys == ()
                assert not result.deferred_release.is_set()
                assert tier._pending_reads == 1
                release.set()
                future.result(timeout=3)
                assert list(tier.get_finished_jobs()) == []
                assert result.deferred_release.is_set()
            assert tier._pending_reads == 0
        finally:
            release.set()


def test_stalled_read_requires_active_work_and_economic_headroom():
    progress = _EicReadProgress(started_at=2.0, recovery_window=(2.4, 3.6))
    for staged in [0, 3, 8]:
        progress.keys = [make_offload_key(bytes([i]), 4) for i in range(staged)]
        assert progress.retry_at(2.41, 16, 0, running=False) is None
        assert progress.retry_at(2.41, 16, 0, running=True) == pytest.approx(2.7)
        assert progress.retry_at(2.71, 16, 0, running=True) is None
    progress.recovery_window = (2.4, 3.3)
    assert progress.retry_at(2.41, 16, 0, running=True) is None
    progress.recovery_window = None
    assert progress.retry_at(2.41, 16, 0, running=True) is None


def test_read_without_prefix_requires_majority_and_one_bounded_wait():
    progress = _EicReadProgress(started_at=1.0, recovery_window=(1.4, 2.0))
    progress.keys.extend(make_offload_key(bytes([i]), 4) for i in range(8, 16))
    progress.mark_verified(1.05)
    assert progress.retry_at(1.41, 16, 0) is None
    progress.keys.append(make_offload_key(b"late", 4))
    assert progress.retry_at(1.41, 16, 0) == pytest.approx(1.7)
    progress.mark_verified(1.2)
    assert progress.retry_at(1.6, 16, 0) == pytest.approx(1.7)
    assert progress.retry_at(1.71, 16, 0) is None
    # The extra wait and projected service must both fit the original budget.
    progress.recovery_window = (1.4, 1.8)
    assert progress.retry_at(1.41, 16, 0) is None
    progress.recovery_window = None
    assert progress.retry_at(1.41, 16, 0) is None


def test_parallel_read_recovery_charges_elapsed_service_and_remaining_value():
    progress = _EicReadProgress(started_at=10.0, recovery_window=(10.4, 12.0))
    progress.keys.extend(make_offload_key(bytes([i]), 4) for i in range(8))
    progress.mark_verified(10.10)
    # With no contiguous prefix, half of the pages alone do not justify waiting.
    assert progress.retry_at(10.41, 16, 0) is None
    for now in (10.41, 10.65):
        assert progress.retry_at(now, 16, 4) == pytest.approx(10.7)
    assert progress.retry_at(10.71, 16, 4) is None
    progress.recovery_window = 10.4, 11.0
    # Less than 800 ms left in saved work. Do not spend 700 ms waiting
    # plus the remaining 100 ms of projected service.
    assert progress.retry_at(10.41, 16, 4) is None
    progress.recovery_window = 10.4, 12.0
    assert progress.retry_at(10.41, 128, 4) is None
    progress.recovery_window = 10.1, 12.0
    assert progress.retry_at(10.11, 16, 4) == pytest.approx(10.2)


@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("ready_count", [2, 3])
def test_partial_read_patience_preserves_majority_but_abort_retires(
    finished, ready_count
):
    tier = object.__new__(EicTierManager)
    context = ReqContext(req_id="deadline", prompt_tokens=512)
    keys = [make_offload_key(bytes([i]), 4) for i in range(4)]
    for i, key in enumerate(keys, start=1):
        context.set_offload_key_position(key, i * 128)
    job = TransferJob(1, keys, np.arange(4), True, context)
    future = Future()
    assert future.set_running_or_notify_cancel()
    tier._page_layout = SimpleNamespace(
        partition=lambda keys, chunks: {
            key: {4: (key, chunk)} for key, chunk in zip(keys, chunks, strict=True)
        }
    )
    tier._pending = {1: (job, future, time.monotonic() - 1)}
    tier._rejected = []
    tier._retired_reads = {}
    tier._read_progress = {1: _EicReadProgress(keys[:ready_count])}
    tier._pending_reads = 1
    tier._read_admission_lock = threading.Lock()
    tier._budget_leases = {}
    tier._stalled_write = tier._write_probe = None
    tier._record_read_result = lambda job, result: None
    context.request_finished = finished

    results = list(tier.get_finished_jobs())
    if not finished and ready_count == 3:
        assert results == []
        assert tier._pending[1][2] is None
        assert not tier._retired_reads
        future.set_result(JobResult(1, True, successful_keys=keys))
        assert list(tier.get_finished_jobs())[0].success
    else:
        assert len(results) == 1
        assert results[0].successful_keys == tuple(() if finished else keys[:2])
        releasable = results[0].deferred_release
        assert releasable is not None and not releasable.is_set()
        future.set_result(JobResult(1, True, successful_keys=keys))
        assert list(tier.get_finished_jobs()) == []
        assert releasable.is_set()
    assert not tier._pending and not tier._retired_reads
    assert tier._pending_reads == 0


@pytest.mark.parametrize(
    ("total", "verified", "last_progress", "economic_deadline", "expected"),
    [
        (6849, 1536, 10.38, 16.0, 10.68),
        (6849, 1536, 10.01, 16.0, None),
        (6849, 1536, 10.38, 11.0, None),
        (6849, 0, 10.38, 16.0, None),
        (64, 16, 10.38, 16.0, None),
    ],
)
def test_large_read_requires_contiguous_recent_and_economical_progress(
    total, verified, last_progress, economic_deadline, expected
):
    progress = _EicReadProgress(
        started_at=10.0,
        economic_deadline=economic_deadline,
        last_verified_at=last_progress,
    )
    result = progress.retry_at(10.40, total, verified)
    assert result == (pytest.approx(expected) if expected is not None else None)


def test_large_read_waits_for_gap_only_when_later_pages_are_staged():
    progress = _EicReadProgress(started_at=10.0, economic_deadline=16.0)
    # Seven of eight parts are resident. The sixth part is still missing.
    keys = [make_offload_key(i.to_bytes(4, "little"), 4) for i in range(4096)]
    progress.keys.extend(keys[:2560])
    progress.mark_verified(10.60)
    progress.keys.extend(keys[3072:])
    progress.mark_verified(10.70)
    # At the measured rate the remaining eighth needs another 100 ms.
    for now in (11.02, 11.08):
        assert progress.retry_at(now, 4096, 2560) == pytest.approx(11.10)
    assert progress.retry_at(11.11, 4096, 2560) is None
    # Same last progress, but no already staged work beyond the prefix.
    assert progress.retry_at(11.02, 4096, 3584) is None
    assert progress.retry_at(11.02, 4096, 2048) is None
    assert progress.retry_at(11.02, 4096, 0) is None
    progress.economic_deadline = 11.20
    assert progress.retry_at(11.02, 4096, 2560) is None


def test_large_read_can_cover_a_repeated_gap_at_the_tail():
    progress = _EicReadProgress(started_at=10.0, economic_deadline=15.0)
    # The first batch only establishes the clock. A successful subsequent
    # batch demonstrates that a longer gap can recover on this read.
    progress.mark_verified(10.45)
    assert progress.retry_at(10.80, 4096, 3072) is None
    progress.mark_verified(10.92)
    progress.mark_verified(10.98)
    assert progress.retry_at(11.31, 4096, 3072) == pytest.approx(11.45)
    # Repeated polling does not renew a deadline without fresh progress.
    assert progress.retry_at(11.43, 4096, 3072) == pytest.approx(11.45)
    assert progress.retry_at(11.46, 4096, 3072) is None


@pytest.mark.parametrize(
    ("verified", "limit", "expected"),
    [
        (0, 16.0, None),  # No contiguous prefix.
        (2048, 16.0, None),  # No verified majority.
        (4095, 16.0, None),  # The remaining token value is negligible.
        (3072, 11.4, None),  # Estimated completion exceeds the hard limit.
        (3072, 12.0, 11.50),  # At most the marginal recomputation budget.
        (3072, 16.0, 11.60),  # At most one extra stall interval.
    ],
)
def test_large_read_tail_wait_is_bounded(verified, limit, expected):
    progress = _EicReadProgress(started_at=10.0, economic_deadline=limit)
    progress.mark_verified(10.10)
    progress.mark_verified(11.00)
    result = progress.retry_at(11.35, 4096, verified)
    assert result == (pytest.approx(expected) if expected is not None else None)


def _admission_tier() -> EicTierManager:
    from queue import Queue

    tier = EicTierManager.__new__(EicTierManager)
    tier.admission_promotion_enabled = True
    tier._early_promotions = Queue(maxsize=1)
    tier._admission_owner = object()
    tier._page_key = bytes.hex
    tier._direct_pages = True
    tier._batch_chunks = 64
    tier._read_lane_count = 4
    tier._pending_reads = 1
    tier._observed_read_rate = 1_500_000_000
    tier._read_recompute_tokens_per_second = 44_512
    tier._bytes_per_rank = 117_216
    tier._staging_stride = 113_920
    tier._ranks = 8
    tier._canonical_groups = (4,)
    tier._host_rank_count = 1
    tier._read_timeout_ms = 0
    tier._pd_stage_timing = False
    tier._allow_dp_schedule_wait = False
    tier._foreground_early_enabled = False
    tier._early_prompt_limit = 0
    tier._read_min_prompt_tokens = 4096
    return tier


@pytest.mark.parametrize(
    ("available", "confirmed", "cancelled", "expected"),
    [
        (90, True, False, 90),
        (90, False, False, 90),
        (87, True, False, 87),
        (23, True, False, 23),
        (1, True, False, 0),
        (0, True, False, 0),
        (90, True, True, 0),
    ],
)
def test_admission_promotion_prices_only_live_verified_prefixes(
    available: int, confirmed: bool, cancelled: bool, expected: int
) -> None:
    tier = _admission_tier()
    probes = []
    tier.submit_prefix_advisory = probes.append
    keys = [make_offload_key(bytes([i]) * 32, 4) for i in range(100)]

    def pages_exist(supplied, deadline, *, confirmed_absent):
        if confirmed:
            confirmed_absent.add((bytes([available]) * 32).hex())
        return [i < available for i in range(len(supplied))]

    tier._pages_exist = pages_exist
    context = ReqContext(req_id="admission-test")
    tier.submit_admission_promotion(context, keys)
    assert len(probes) == 1
    context.request_finished = cancelled
    probes[0]()
    if not expected:
        assert tier._early_promotions.empty()
    else:
        actual_context, promoted = tier._early_promotions.get_nowait()
        assert actual_context is context
        assert promoted == keys[:expected]
    frontier = context.get_state(_EicAdmissionMiss)
    assert frontier == (
        _EicAdmissionMiss(keys[available], keys[0], keys[available - 1])
        if expected and confirmed
        else None
    )
    # Only the first negative was confirmed. This cannot skip all the
    # remaining queries in the foreground batch.
    assert context.get_state(_EicAdmissionAnswers) is None


@pytest.mark.parametrize(
    "case",
    ["match", "all", "different", "cancelled", "owner", "local", "expired", "full"],
)
def test_admission_can_replace_one_identical_foreground_probe(case):
    tier = _admission_tier()
    tier.submit_prefix_advisory = lambda fn: fn()
    keys = [make_offload_key(bytes([i]) * 32, 4) for i in range(52)]
    context = ReqContext(req_id="reuse", prompt_tokens=128 * len(keys) + 1)
    prefix = len(keys) if case == "all" else 32
    status = [i < prefix for i in range(len(keys))]

    def pages_exist(supplied, deadline, *, confirmed_absent):
        confirmed_absent.update(
            (bytes([i]) * 32).hex() for i in range(prefix, len(keys))
        )
        return status

    tier._pages_exist = pages_exist
    if case == "full":
        tier._early_promotions.put_nowait((context, keys))
    tier.submit_admission_promotion(context, keys)
    if case == "different":
        keys = keys[::-1]
    elif case == "cancelled":
        context.request_finished = True
    elif case == "owner":
        tier._admission_owner = object()
    elif case == "local":
        context.local_cache_hit_tokens = 128
    elif case == "expired":
        answers = context.get_state(_EicAdmissionAnswers)
        assert answers is not None
        answers.expires_at = time.monotonic() - 1
    lookup = _EicLookup.__new__(_EicLookup)
    lookup._tier = tier
    calls = []

    def fetch(supplied, deadline, **kwargs):
        calls.append(supplied)
        return [False] * len(supplied)

    tier.exists = fetch
    first = list(lookup.batch_lookup(keys, context))
    if case in ("match", "all"):
        assert not calls
        assert first == status
        assert tier._early_promotions.qsize() == 1
    else:
        assert calls == [keys]
        assert not any(first)
    calls.clear()
    assert not any(lookup.batch_lookup(keys, context))
    assert calls == [keys]


@pytest.mark.parametrize("constraint", ["queue", "recompute", "read_rate"])
def test_admission_skips_uneconomic_even_on_full_hit(constraint):
    tier = _admission_tier()
    tier.submit_prefix_advisory = lambda fn: fn()
    keys = [make_offload_key(bytes([i]) * 32, 4) for i in range(48)]
    tier._pages_exist = lambda *args, **kwargs: [True] * len(keys)
    if constraint == "queue":
        tier._pending_reads = 8
        tier._observed_read_rate = 110_000_000
    elif constraint == "recompute":
        tier._read_recompute_tokens_per_second = 3_000_000
    else:
        tier._observed_read_rate = 10_000_000
    context = ReqContext(req_id="uneconomic")
    tier.submit_admission_promotion(context, keys)
    assert tier._early_promotions.empty()
    assert context.get_state(_EicAdmissionAnswers) is None


@pytest.mark.parametrize("capable", [False, True])
def test_admission_probe_slot_pressure_is_observed_only_at_stage_level(
    monkeypatch, capable
):
    from queue import Queue
    from unittest.mock import Mock

    from vllm.v1.kv_offload.tiering import eic

    monkeypatch.setattr(eic, "_PROMOTION_PROBE_CAPABLE", capable)
    tier = EicTierManager.__new__(EicTierManager)
    tier.admission_promotion_enabled = True
    tier._early_promotions = Queue(maxsize=1)
    tier.submit_prefix_advisory = Mock(return_value=False)
    tier._record_promotion_probe = Mock()
    context = ReqContext(req_id="admission-slot")
    tier.submit_admission_promotion(context, [make_offload_key(bytes(32), 4)])
    assert tier._early_promotions.empty()
    assert tier.submit_prefix_advisory.call_count == 1
    if capable:
        tier._record_promotion_probe.assert_called_once_with(
            context, "admission", "advisory_slot_busy", 1
        )
    else:
        tier._record_promotion_probe.assert_not_called()


@pytest.mark.parametrize(
    ("inflight", "last_ready", "expected"),
    [(False, True, True), (True, True, False), (False, False, False)],
)
def test_serial_eic_admission_requires_idle_h2d_and_ready_host_endpoints(
    inflight, last_ready, expected
):
    from unittest.mock import Mock

    stage = OffloadingConnectorScheduler.__new__(OffloadingConnectorScheduler)
    tier = EicTierManager.__new__(EicTierManager)
    keys = [make_offload_key(bytes([i]) * 32, 4) for i in range(3)]
    req = SimpleNamespace(request_id="serial-admission")
    context = ReqContext(req_id=req.request_id)
    context.set_state(_EicAdmissionMiss(keys[2], keys[0], keys[1]))
    stage._req_status = {req.request_id: SimpleNamespace(req_context=context)}
    stage._chunks_being_loaded = set(keys[:1]) if inflight else set()
    stage._current_batch_load_jobs = {}
    stage._reset_fence = {}
    stage._acquire_step = Mock()
    last = LookupResult.HIT if last_ready else LookupResult.HIT_PENDING
    stage.manager = SimpleNamespace(
        primary_tier=SimpleNamespace(lookup=Mock(side_effect=[LookupResult.HIT, last]))
    )
    assert stage.has_ready_serial_eic_load(req, tier) is expected
    assert stage._acquire_step.call_count == int(not inflight)


def test_eic_existence_marks_only_explicit_unexpired_misses():
    status = SimpleNamespace(
        SUCCESS=0, PARTIAL_FAILED=1, KEY_NOT_EXIST=2, FAILED=3, TIMEOUT=4
    )
    tier = EicTierManager.__new__(EicTierManager)
    tier._sdk = SimpleNamespace(
        StatusCode=status, ExistOption=SimpleNamespace, StringVector=list
    )
    tier._namespace = "test"
    codes = [status.SUCCESS, status.TIMEOUT, status.KEY_NOT_EXIST]
    storage = SimpleNamespace(
        mexist=lambda keys, options: (
            status.PARTIAL_FAILED,
            SimpleNamespace(status_codes=codes),
        )
    )
    client = SimpleNamespace(lock=threading.Lock(), storage=storage)
    absent: set[str] = set()
    names = ("cached", "unknown", "fresh")
    assert tier._exist_names(
        names, client, time.monotonic() + 2, confirmed_absent=absent
    ) == [True, False, False]
    assert absent == {"fresh"}
    absent.clear()
    with pytest.raises(TimeoutError):
        tier._exist_names(names, client, time.monotonic() - 1, confirmed_absent=absent)
    assert not absent


def test_direct_page_accepts_any_single_certified_group() -> None:
    assert _is_certified_direct_page_group({4}, {4})
    assert _is_certified_direct_page_group({8}, {8})


def test_direct_page_rejects_ambiguous_or_uncertified_groups() -> None:
    assert not _is_certified_direct_page_group(set(), set())
    assert not _is_certified_direct_page_group({4, 8}, {4, 8})
    assert not _is_certified_direct_page_group({8}, set())
    assert not _is_certified_direct_page_group({8}, {4})
