# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.mixed_page import (
    mixed_page_pointers,
    register_mixed_page,
)
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu import gpu_worker
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.mixed_page_staging import MixedPageStager, _plan_runs


@pytest.mark.parametrize(
    "case",
    [
        "mixed",
        "ordinary",
        "store",
        "pageable",
        "base",
        "stride",
        "size",
        "no-triton",
        "not-cuda",
    ],
)
def test_mixed_scatter_selection(case, monkeypatch):
    monkeypatch.setattr(gpu_worker, "HAS_TRITON", case != "no-triton")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: case != "not-cuda")
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "num_compute_units", lambda device: 77)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    width = 36864
    host = torch.empty((2, width + (1 if case == "stride" else 8)), dtype=torch.int8)
    start = int(case == "base")
    host = host[:, start : start + width]
    refs = [[CanonicalKVCacheRef(0, width + int(case == "size"))]]
    copy = gpu_worker._select_swap_blocks_fn(
        refs,
        case == "store",
        case != "pageable",
        mixed_page_views=[] if case == "ordinary" else [host],
    )
    if case == "mixed":
        assert copy.func is gpu_worker.swap_blocks_batch
        assert copy.keywords == {"bytes_per_chunk": 8192, "num_programs": 77}
    else:
        assert copy is gpu_worker.ops.swap_blocks_batch


def test_staging_splits_holes_registrations_and_tiles():
    ids = np.array([7, 3, 2, 4, 8, 1, 5, 12, 10, 11])
    order, slots, stops = _plan_runs(ids, 4, np.array([3, 11]), 13)
    assert slots.tolist() == ids[order].tolist() == [1, 2, 3, 4, 5, 7, 8, 10, 11, 12]
    assert stops == [2, 4, 5, 7, 8, 10]
    assert _plan_runs(np.arange(0, 100, 2), 100, np.array([]), 100) is None
    for bad_slot in (-1, 13):
        with pytest.raises(ValueError, match="outside the host region"):
            _plan_runs(np.append(ids, bad_slot), 4, np.array([]), 13)


def test_staging_requires_one_contiguous_payload_in_a_host_slot():
    host = torch.empty((6, 4096), dtype=torch.int8)
    starts: list[int] = []
    fields = [host[:, :16], host[:, 16:48]]
    stager = MixedPageStager.from_views(fields, starts)
    assert stager is not None
    assert stager.host.stride() == (4096, 1) and stager.host.shape == (6, 48)
    assert stager.widths == (2, 4) and stager.offsets == (0, 2)
    assert not stager.try_load(np.arange(4), torch.empty(0))
    assert stager.buffer is None
    assert MixedPageStager.from_views(fields[::-1], starts) is None
    assert MixedPageStager.from_views([fields[0], fields[1].clone()], starts) is None
    assert MixedPageStager.from_views([host[:, :8], host[:, 16:48]], starts) is None
    assert (
        MixedPageStager.from_views(
            [torch.empty((6, 8192), dtype=torch.int8)[:, :48]], starts
        )
        is None
    )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not torch.cuda.is_available()
    or not gpu_worker.HAS_TRITON,
    reason="pinned mixed-page scatter needs CUDA and Triton",
)
@pytest.mark.parametrize("stage", [False, True])
def test_long_mixed_load_preserves_independent_rows_and_padding(stage):
    if stage and not current_platform.is_device_capability(120):
        pytest.skip("staging targets SM120")
    pages = 703  # 90K-token hit
    host = torch.empty((pages, 114688), dtype=torch.uint8, pin_memory=True)
    # Each physical device row contains several fields and unrelated bytes.
    # Only the layer-20 indexer is addressed through the independent 64-token IDs.
    raw = torch.full((2 * pages + 1, 114688), 255, dtype=torch.uint8, device="cuda")
    views = {}
    offset = 0
    for layer in (2, 8, 14, 20):
        for suffix, size in (
            ("", 36864 if layer == 20 else 18432),
            (".indexer.k_cache", 4352),
        ):
            name = f"language_model.model.layers.{layer}.attn{suffix}"
            views[name] = raw[:, offset : offset + size]
            offset += size
    registered = register_mixed_page(views, len(raw))
    assert registered.mixed_page
    host_views = []
    offset = 0
    for entry in registered.tensors:
        end = offset + entry.page_size_bytes
        host_views.append(host[:, offset:end].view(torch.int8))
        offset = end
    assert offset == 113920
    handler = gpu_worker.SingleDirectionOffloadingHandler(
        host_views,
        1,
        registered.group_data_refs,
        False,
        mixed_page_views=[*host_views, *(t.tensor for t in registered.tensors)],
        staging_registrations=[host.data_ptr()],
    )
    main = list(range(1, pages + 1))
    halves = list(range(2 * pages, 0, -1))
    spec = GPULoadStoreSpec(main, [pages], [0])
    spec.set_indexer_blocks(halves)
    ptrs = mixed_page_pointers(spec, registered)
    ptrs.has_concurrent_compute = stage
    slots = CPULoadStoreSpec(list(reversed(range(pages))))
    try:
        for job in range(2):
            host.random_(0, 255)
            assert handler.transfer_async(job, ptrs, slots)
            handler.wait({job})
            (result,) = handler.get_finished()
            assert result.success and result.transfer_size == pages * offset
            if stage:
                assert (
                    handler._stager is not None and handler._stager.buffer is not None
                )
            elif handler._stager is not None:
                assert handler._stager.buffer is None
            src = host.flip(0)
            expected = torch.full_like(raw, 255, device="cpu")
            pos = 0
            for name, view in sorted(views.items()):
                begin = view.data_ptr() - raw.data_ptr()
                width = view.shape[1]
                for ids in (
                    (halves[::2], halves[1::2])
                    if name.endswith("20.attn.indexer.k_cache")
                    else (main,)
                ):
                    expected[ids, begin : begin + width] = src[:, pos : pos + width]
                    pos += width
            assert torch.equal(raw.cpu(), expected)
    finally:
        handler.shutdown()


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
