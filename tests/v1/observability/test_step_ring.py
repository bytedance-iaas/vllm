# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import struct

import torch

from vllm.v1.observability.step_ring import ForwardStepRing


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
