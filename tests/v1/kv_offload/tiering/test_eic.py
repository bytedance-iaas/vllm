# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.tiering.eic import _is_certified_direct_page_group
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

_SCHEDULE_END = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())


def _wait_for(condition):
    deadline = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < deadline, "EIC test did not reach its next state"
        time.sleep(0.001)


@pytest.fixture
def fake_eic_transport(monkeypatch):
    release = threading.Event()
    started = [threading.Event() for _ in range(4)]
    status = SimpleNamespace(SUCCESS=0, PARTIAL_FAILED=1, KEY_NOT_EXIST=2, FAILED=3)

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
            return status.SUCCESS, SimpleNamespace(status_codes=[0] * len(keys))

        def mget(self, keys, options, buffers):
            for key in keys:
                started[int(key.rsplit(":", 1)[-1], 16)].set()
            assert release.wait(5), "EIC test transport was never released"
            for address, length in buffers:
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
            MemoryType=SimpleNamespace(MEMORY_CUDA=1),
            StatusCode=status,
            StringVector=list,
            ExistOption=SimpleNamespace,
            GetOption=SimpleNamespace,
        ),
    )
    # The fake SDK uses process memory and does not require CUDA pinning.
    torch_empty = torch.empty

    def empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return torch_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return started, release


@pytest.mark.parametrize("queue_depth", [None, 4])
def test_eic_promotions_reap_between_steps(fake_eic_transport, tmp_path, queue_depth):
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
            for _, ctx in requests:
                manager.on_new_request(ctx)
        _wait_for(stage_promotions)
        assert started[0].wait(3)
        if queue_depth:
            assert started[1].wait(3)
            with manager.lock:
                tier = manager.secondary_tiers[0]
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


def test_direct_page_accepts_any_single_certified_group() -> None:
    assert _is_certified_direct_page_group({4}, {4})
    assert _is_certified_direct_page_group({8}, {8})


def test_direct_page_rejects_ambiguous_or_uncertified_groups() -> None:
    assert not _is_certified_direct_page_group(set(), set())
    assert not _is_certified_direct_page_group({4, 8}, {4, 8})
    assert not _is_certified_direct_page_group({8}, set())
    assert not _is_certified_direct_page_group({8}, {4})
