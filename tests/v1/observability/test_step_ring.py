# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import struct
from dataclasses import replace

import torch

from vllm.v1.observability.collect_steps import trace
from vllm.v1.observability.eager_stages import EagerStageSampler, read_eager_stage_ring
from vllm.v1.observability.request_stages import RequestStage, RequestStageSpan
from vllm.v1.observability.step_ring import (
    ForwardStepRecord,
    ForwardStepRing,
    read_forward_step_ring,
)
from vllm.v1.observability.transfer_ring import (
    MooncakeSendStageRing,
    RequestStageRing,
    read_request_stage_ring,
    read_send_stage_ring,
)


class FakeEvent:
    current_tick = 0
    ready = True

    def __init__(self, *, enable_timing):
        assert enable_timing
        self.tick = None

    def record(self):
        FakeEvent.current_tick += 1
        self.tick = FakeEvent.current_tick

    def query(self):
        return self.ready and self.tick is not None

    def elapsed_time(self, other):
        assert self.query() and other.query()
        return float(other.tick - self.tick)


def test_forward_ring_preserves_gap_and_local_padding(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    ring = ForwardStepRing(3, tmp_path)
    path = tmp_path / "vllm_step_ring_r3.bin"
    try:
        for step in range(1, 5):
            ring.end(ring.begin(9, 16, 2, 0, pcp=True))
            if step < 3:
                assert path.read_bytes()[64:128] == bytes(64)
        rows = path.read_bytes()
        first = struct.unpack_from("<QQQQIIIIIIq", rows, 64)
        second = struct.unpack_from("<QQQQIIIIIIq", rows, 128)
        assert first[0] == 2 and second[0] == 4
        assert first[1] < second[1]
        assert first[3:] == (1_000_000, 9, 16, 7, 0, 2, 0, -1)
        assert second[3:] == (1_000_000, 9, 16, 7, 0, 2, 0, 1_000_000)
    finally:
        ring.close()
    assert not path.exists()


def test_forward_ring_drops_when_all_events_are_in_flight(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(FakeEvent, "ready", False)
    ring = ForwardStepRing(0, tmp_path)
    try:
        for _ in range(16):
            sample = ring.begin(8, 8, 1, 0, pcp=False)
            assert sample is not None
            ring.end(sample)
        assert ring.begin(8, 8, 1, 0, pcp=False) is None
        assert len(ring._pending) == 16
        monkeypatch.setattr(FakeEvent, "ready", True)
        # The first sample remains pinned until the next sample's gap is read.
        assert ring.begin(8, 8, 1, 0, pcp=False) is None
        assert len(ring._pending) == 15
        assert ring._previous.step == 1
    finally:
        ring.close()



def test_forward_ring_reader_skips_uncommitted_and_preserves_unknown(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    ring = ForwardStepRing(0, tmp_path)
    path = tmp_path / "vllm_step_ring_r0.bin"
    try:
        for _ in range(4):
            ring.end(ring.begin(15, 16, 2, 2, pcp=True))
        records = read_forward_step_ring(path)
        assert list(records) == [1, 2]
        assert records[1].pcp_pad_tokens is None
        assert records[2].cudagraph_num_paddings is None
        assert records[2].num_tokens_actual == 15
        assert records[2].cudagraph_mode == 2
        assert records[1].inter_forward_gap_gpu_ns is None
        struct.pack_into("<Q", ring._ring, 128, 5)
        assert list(read_forward_step_ring(path)) == [1]
    finally:
        ring.close()



def test_forward_ring_separates_pcp_balance_from_graph_padding(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    ring = ForwardStepRing(0, tmp_path)
    try:
        for _ in range(3):
            ring.end(ring.begin(9, 16, 2, 2, pcp=True, pcp_tokens_before_graph=12))
        row = read_forward_step_ring(tmp_path / "vllm_step_ring_r0.bin")[1]
        assert row.pcp_pad_tokens == 3
        assert row.cudagraph_num_paddings == 4
    finally:
        ring.close()


def test_perfetto_uses_cpu_clock_and_only_compares_complete_steps():
    left = ForwardStepRecord(1, 1000, 1000, 10_000, 8, 8, 0, 0, 1, 0, None)
    right = replace(left, gpu_forward_ns=14_000)
    incomplete = replace(left, step_id=2)
    data = trace({0: {1: left, 2: incomplete}, 1: {1: right}})
    assert data["otherData"]["complete_steps"] == 1
    assert data["otherData"]["mean_rank_gpu_forward_spread_ns"] == 4_000
    events = [event for event in data["traceEvents"] if event["ph"] == "X"]
    assert all(event["dur"] == 1 for event in events)
    assert [event["args"].get("slowest_rank_id") for event in events] == [1, None, 1]


def test_terminal_mooncake_send_has_two_joinable_intervals(tmp_path):
    ring = MooncakeSendStageRing(0, tmp_path)
    path = tmp_path / "vllm_pd_send_r0.bin"
    try:
        ring.record("pd-test", 5_000, 15_000, 30_000)
        samples = read_send_stage_ring(path)
        assert list(samples) == [2]
        assert samples[2].transfer_digest == hashlib.blake2b(
            b"pd-test", digest_size=16
        ).hexdigest()
        result = trace({0: {}}, {0: samples})
        sends = [event for event in result["traceEvents"] if event["ph"] == "X"]
        assert [(event["ts"], event["dur"]) for event in sends] == [(5, 10), (15, 15)]
        assert result["otherData"]["send_samples_by_rank"] == {0: 1}
    finally:
        ring.close()
    assert not path.exists()


def test_eager_stage_sampling_excludes_graph_and_waits_two_eager_steps(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    sampler = EagerStageSampler(0, tmp_path)
    path = tmp_path / "vllm_eager_stage_r0.bin"
    try:
        for _ in range(96):
            sampler.begin(eager=False)
            sampler.end()
        assert not read_eager_stage_ring(path)
        for _ in range(64):
            sampler.begin(eager=True)
            sampler.forward_start()
            sampler.forward_end()
            sampler.sampler_end()
            sampler.end()
        assert not read_eager_stage_ring(path)
        sampler.begin(eager=True)
        assert not read_eager_stage_ring(path)
        sampler.begin(eager=True)
        records = read_eager_stage_ring(path)
        assert list(records) == [64]
        entry = records[64]
        assert entry.input_gpu_ns == entry.forward_gpu_ns == 1_000_000
        assert entry.sampler_gpu_ns == entry.draft_gpu_ns == 1_000_000
        result = trace({0: {}}, eager={0: records})
        assert result["otherData"]["eager_samples_by_rank"] == {0: 1}
    finally:
        sampler.close()


def test_eager_stage_samples_grouped_expert_offsets(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    sampler = EagerStageSampler(0, tmp_path)
    sampler._moe_offsets = torch.zeros((2, 4), dtype=torch.int32)
    sampler._host_moe_offsets = torch.zeros_like(sampler._moe_offsets)
    try:
        for _ in range(63):
            sampler.begin(eager=True)
        sampler.begin(eager=True)
        sampler.capture_moe_padding(torch.tensor([0, 3, 3, 8]), 4, 8)
        sampler.capture_moe_padding(torch.tensor([0, 1, 2, 4]), 2, 4)
        sampler.forward_start()
        sampler.forward_end()
        sampler.sampler_end()
        sampler.end()
        sampler.begin(eager=True)
        sampler.begin(eager=True)
        path = tmp_path / "vllm_eager_stage_r0.bin"
        record = read_eager_stage_ring(path)[64]
        assert record.sampled_moe_layers == 2
        assert record.moe_valid_routes == 12
        assert record.moe_w13_tile_rows == 18
        assert record.moe_w2_tile_rows == 28
    finally:
        sampler.close()


def test_eager_stage_exports_full_local_expert_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    sampler = EagerStageSampler(0, tmp_path)
    sampler._moe_offsets = torch.zeros((40, 49), dtype=torch.int32)
    sampler._host_moe_offsets = torch.zeros_like(sampler._moe_offsets)
    try:
        for _ in range(64):
            sampler.begin(eager=True)
        for layer in range(40):
            sampler.capture_moe_padding(torch.arange(49) * (layer + 1), 4, 8)
        sampler.forward_start()
        sampler.forward_end()
        sampler.sampler_end()
        sampler.end()
        sampler.begin(eager=True)
        sampler.begin(eager=True)
        path = tmp_path / "vllm_eager_stage_r0.bin"
        record = read_eager_stage_ring(path)[64]
        assert record.has_full_local_expert_counts
        assert record.moe_expert_counts_by_layer == tuple(
            (layer + 1,) * 48 for layer in range(40)
        )
        assert record.moe_valid_routes == sum(range(1, 41)) * 48
    finally:
        sampler.close()


def test_request_and_mooncake_stage_intervals_share_transfer_identity(tmp_path):
    scheduler = RequestStageRing(0, tmp_path)
    sender = MooncakeSendStageRing(0, tmp_path)
    try:
        span = RequestStageSpan()
        span.mark(RequestStage.ADMITTED, 1_000)
        span.mark(RequestStage.FIRST_TOKEN, 2_000)
        scheduler.record("pd-test", span.snapshot())
        sender.record("pd-test", 3_000, 4_000, 5_000)
        request = read_request_stage_ring(tmp_path / "vllm_request_r0.bin")
        completed = read_send_stage_ring(tmp_path / "vllm_pd_send_r0.bin")
        result = trace({0: {}}, {0: completed}, requests={0: request})
        spans = [row for row in result["traceEvents"] if row["ph"] in ("i", "X")]
        assert [(row["name"], row["ts"]) for row in spans] == [
            ("P ready to RDMA submit", 3),
            ("P RDMA executor", 4),
            ("ADMITTED", 1),
            ("FIRST_TOKEN", 2),
        ]
        assert len({row["args"]["transfer_digest"] for row in spans}) == 1
    finally:
        sender.close()
        scheduler.close()
