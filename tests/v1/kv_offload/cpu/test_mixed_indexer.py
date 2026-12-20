# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import ExitStack

import pytest
import torch

from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler


def test_mixed_indexer_round_trip():
    """Use discontiguous block IDs and leave all unrelated bytes intact."""
    stride = 107712
    gpu = torch.randint(-127, 127, (16, stride), device="cuda", dtype=torch.int8)
    cpu = torch.full((4, 114688), -1, dtype=torch.int8, pin_memory=True)
    original = gpu.cpu()
    refs = [[CanonicalKVCacheRef(0, stride)]]
    plan = ((0, 0, 0, 105216), (1, 0, 105216, 4352), (2, 0, 109568, 4352))
    source = GPULoadStoreSpec([3, 6], [2], [4])
    source.indexer_ids = [5, 2, 9, 1]
    target = GPULoadStoreSpec([14, 11], [2], [4])
    target.indexer_ids = [8, 13, 7, 12]
    chunks = CPULoadStoreSpec([2, 0])
    with ExitStack() as stack:
        for store in (True, False):
            handler = SingleDirectionOffloadingHandler(
                [gpu], [cpu[:, :113920]], 1, refs, store, mixed_page_plan=plan
            )
            stack.callback(handler.shutdown)
            pair = (source, chunks) if store else (chunks, target)
            assert handler.transfer_async(0, *pair)
            handler.wait({0})
    expected = original.clone()
    host = torch.full_like(cpu, -1)
    for page, src, dst in ((2, (3, 5, 2), (14, 8, 13)), (0, (6, 9, 1), (11, 7, 12))):
        for which, start, out, size in plan:
            x = original[src[which], start : start + size]
            host[page, out : out + size] = x
            expected[dst[which], start : start + size] = x
    assert torch.equal(host, cpu)
    assert torch.equal(gpu.cpu(), expected)


@pytest.mark.parametrize("pages, spacing", [(703, 1), (1051, 1), (257, 2)])
def test_mixed_indexer_large_load(pages, spacing):
    """Cover one tile, a tile boundary with a hole, and fragmented loads."""
    stride = 107712
    # Seven fragments of the 128-token row, then two independent 64-token rows.
    plan = []
    offset = 0
    for size in (18432, 4352, 18432, 4352, 18432, 4352, 36864):
        plan.append((0, offset, offset, size))
        offset += size
    plan.extend(((1, 0, offset, 4352), (2, 0, offset + 4352, 4352)))
    ids = [i * spacing + (i >= 500 and pages > 1024) for i in range(pages)]
    # Include a nonzero storage offset and omit the final row's padding.
    nbytes = ids[-1] * 114688 + 113920
    storage = torch.empty(nbytes + 16, dtype=torch.int8, pin_memory=True)
    host = storage[16:].as_strided((ids[-1] + 1, 113920), (114688, 1))
    gpu = torch.full((3 * pages + 1, stride), -1, device="cuda", dtype=torch.int8)
    torch.cuda.current_stream().synchronize()  # loads use their own stream
    # No writer may touch the sentinel row, unrelated layers or host padding.
    expected = torch.full_like(gpu, -1, device="cpu")
    chunks = CPULoadStoreSpec(ids[::-1])
    target = GPULoadStoreSpec(list(range(1, pages + 1)), [pages], [0])
    target.indexer_ids = list(reversed(range(pages + 1, 3 * pages + 1)))
    handler = SingleDirectionOffloadingHandler(
        [gpu],
        [host[:, :113920]],
        1,
        [[CanonicalKVCacheRef(0, stride)]],
        gpu_to_cpu=False,
        mixed_page_plan=tuple(plan),
    )
    required = SingleDirectionOffloadingHandler(
        [gpu],
        [host[:, :113920]],
        1,
        [[CanonicalKVCacheRef(0, stride)]],
        gpu_to_cpu=False,
        mixed_page_plan=tuple(plan),
        stage_mixed_loads=False,
    )
    try:
        for job in range(2):
            target.has_concurrent_compute = bool(job)
            host.random_(-127, 127)
            # Two consecutive jobs share scratch space but have different
            # sources. Only the last job's values should be visible.
            priority = required if job and handler._stager is not None else None
            if priority is not None:
                # Reuse the same destination to make stream ordering visible.
                # A required load must never overwrite the final prefetch.
                assert required.transfer_async(100, CPULoadStoreSpec(ids), target)
            assert handler.transfer_async(
                job * 2, CPULoadStoreSpec(ids), target, priority=priority
            )
            assert handler.transfer_async(job * 2 + 1, chunks, target)
            handler.wait({job * 2 + 1})
            if priority is not None:
                assert [r.job_id for r in required.get_finished()] == [100]
            results = handler.get_finished()
            assert [r.job_id for r in results] == [job * 2, job * 2 + 1]
            assert all(r.success and r.transfer_size == pages * 113920 for r in results)
            src = host[ids[::-1]]
            expected[1 : pages + 1, :offset] = src[:, :offset]
            expected[pages + 1 :, :4352] = (
                src[:, offset:113920].reshape(-1, 4352).flip(0)
            )
            assert torch.equal(gpu.cpu(), expected)
            if handler._stager is not None:
                assert (handler._stager.buffer is not None) == (
                    target.has_concurrent_compute and spacing == 1
                )
    finally:
        handler.shutdown()
        required.shutdown()


def test_peer_staging_requires_disjoint_and_symmetric_switch_groups():
    """An asymmetric map can leave a gap or overwrite another sender's rows."""
    from vllm.v1.kv_offload.cpu.peer_staging import _partitioned

    # Peer membership need not follow visible CUDA ordinals.
    assert _partitioned([(0, 2), (1, 3), (0, 2), (1, 3)])
    assert not _partitioned([(0,), (1,)])
    assert not _partitioned([(0, 2), (1, 3), (2, 3), (1, 3)])
    assert not _partitioned([(0, 1), (0, 1), (2,)])
    assert not _partitioned([(0, 0), (1, 1)])
    assert not _partitioned([(0, 1), (1, 0)])


@pytest.mark.parametrize("pages", [1, 2, 3, 4, 5, 63, 1023, 1024])
def test_peer_staging_writes_the_exact_tail_once(pages):
    """A tail may leave several peers idle, even in a multi-tile job."""
    from vllm.v1.kv_offload.cpu.peer_staging import stripe_rows

    begin = 1024
    for width in (2, 4, 8):
        owners = [
            list(range(*stripe_rows(begin, pages, i, width))) for i in range(width)
        ]
        assert [row for rows in owners for row in rows] == list(
            range(begin, begin + pages)
        )
        assert max(map(len, owners)) - min(map(len, owners)) <= 1


def test_peer_tile_event_phase_wrap_and_next_publication(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.kv_offload.cpu import peer_staging as peer

    ring = peer.ShmRingBuffer(2, peer._TileFence._LINE, 3)
    fence = peer._TileFence(ring, 0, (1, 2))
    buf = ring.shared_memory.buf
    assert buf is not None
    # A faster peer can post one, but never two, additional events
    # before the last reader finishes the current phase.
    ticks = iter(range(0, 9000, 11))
    monkeypatch.setattr(peer, "time", SimpleNamespace(monotonic=ticks.__next__))
    for i in range(1, 780):
        next_phase = (i + 1) & 255
        buf[64] = i & 255
        buf[128] = next_phase
        fence.publish()
        assert buf[0] == (i & 255)
    # The phase from a missing peer must not release any new work.
    with pytest.raises(TimeoutError, match="publication stalled"):
        fence.publish()


def test_peer_vote_wrap_lag_and_negative_votes(monkeypatch):
    from itertools import count
    from types import SimpleNamespace

    from vllm.v1.kv_offload.cpu import peer_staging as peer

    # Rank 2 is in a different switch group. It participates in votes,
    # never in this writer's CUDA publication sequence.
    ring = peer.ShmRingBuffer(2, peer._TileFence._LINE, 3)
    fence = peer._TileFence(ring, 0, (1,))
    buf = ring.shared_memory.buf
    assert buf is not None
    ticks = count(0, 11)
    monkeypatch.setattr(peer, "time", SimpleNamespace(monotonic=ticks.__next__))
    signed = fence._VOTE
    for i in range(1, 780):
        job, n, digest = i, 512, i.to_bytes(8, "little")
        slot = 8 + signed.size * (i % 2)
        other_slot = 8 + signed.size * (1 - i % 2)
        signed.pack_into(buf, 64 + slot, job, n, digest)
        buf[65] = i & 255
        mode = i % 6
        signed.pack_into(
            buf,
            128 + slot,
            job + (mode == 1),
            -1 if mode == 2 else n,
            bytes(8) if mode == 3 else digest,
        )
        # A faster writer has already entered the next vote.
        signed.pack_into(buf, 128 + other_slot, job + 1, 37, bytes(8))
        buf[129] = (i + 1) & 255
        assert fence.agree(job, -1 if mode == 4 else n, digest) is (mode in (0, 5))
        assert buf[1] == (i & 255)
        if i % 3:
            buf[64] = (fence.phase + 1) & 255
            fence.publish()
            assert buf[1] == (i & 255)

    # A missing voter fails the entire exchange, even on a negative vote.
    with pytest.raises(TimeoutError, match="publication stalled"):
        fence.agree(780, -1, bytes(8))
