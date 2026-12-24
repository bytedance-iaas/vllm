# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the exact membership, stripe ownership and reuse of PCIe relay banks."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_relay import (
    _ROW_BYTES,
    RelayCombine,
    _choose,
    _count_ranks,
    _final_sum,
    _relay,
    _route_plan,
    _send_first,
    _send_prefix,
    _split_tiles,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The PCP8 relay uses SM120 peer buffers",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [48, 49, 50, 63])
def test_relay_empty_slots_and_reuse(dtype: torch.dtype, width: int) -> None:
    # Simulate the two fences by completing each phase on every rank. NaNs in
    # inactive source rows and poisoned inboxes must never reach the output.
    device = torch.device("cuda")
    capacity = 93
    scratch = 14 * capacity * _ROW_BYTES
    inbox = torch.full(
        (8, RelayCombine.buffer_size(capacity)), 255, dtype=torch.uint8, device=device
    )
    ptr = torch.tensor([p.data_ptr() for p in inbox], dtype=torch.int64, device=device)
    policy = torch.empty(1, device=device, dtype=torch.int32)
    plan = torch.empty(8 * capacity, device=device, dtype=torch.int32)
    for epoch, m in enumerate((1, 93, 57, 12, 93, 1)):
        offset = epoch % 2 * (scratch // 2)
        row = torch.arange(8 * m, device=device)[:, None]
        col = torch.arange(6, device=device)[None, :]
        owners = (row * 3 + col + epoch) % 8
        if epoch % 2:
            owners[::2] = 5
        owners[3::11] = -1
        ids = torch.where(owners < 0, -1, owners * width + col).to(dtype)
        counts = torch.zeros(8, device=device, dtype=torch.int32)
        _count_ranks[(triton.cdiv(ids.numel(), 2048),)](
            ids, counts, ids.numel(), 2048, width
        )
        _choose[(1,)](counts, policy, num_warps=1)
        _route_plan[(triton.cdiv(8 * m, 256),)](ids, plan, m, policy, 256, SLOTS=width)
        expected = torch.bincount(owners[owners >= 0], minlength=8)
        assert torch.equal(counts, expected)
        hi, lo = expected.max().item(), expected.min().item()
        total = expected.sum().item()
        assert policy.item() == (
            4 if 16 * hi > 3 * total or 32 * (hi - lo) > 3 * total else 3
        )
        sources = []
        ref = torch.zeros((m * 8, 5120), device=device, dtype=torch.float32)
        for rank in range(8):
            active = (owners == rank).any(1)
            src = torch.full_like(ref, float("nan"), dtype=torch.bfloat16)
            src[active] = (-1) ** epoch * 2**rank
            src[active, :32] = 0
            ref[active] += src[active].float()
            sources.append(src)
            _send_first[(7 * m,)](
                src, plan, ptr, rank, m, offset, scratch, _ROW_BYTES, 8192, num_warps=8
            )
        for rank, src in enumerate(sources):
            _relay[(m,)](
                src, plan, ptr, rank, m, offset, scratch, _ROW_BYTES, 8192, num_warps=8
            )
        for rank, src in enumerate(sources):
            out = torch.empty_like(src[:m])
            _final_sum[(m, 5)](
                src, plan, ptr, out, rank, m, offset, _ROW_BYTES, 1024, num_warps=4
            )
            torch.testing.assert_close(
                out, ref[rank * m : (rank + 1) * m].bfloat16(), rtol=0, atol=0
            )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The PCP8 relay uses SM120 peer buffers",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_permuted_send_matches_separate_unpermute(dtype: torch.dtype) -> None:
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        DeferredUnpermute,
    )

    m = 53
    rows = 8 * m
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(699)
    scratch = 14 * m * _ROW_BYTES
    inbox = torch.empty(
        (8, RelayCombine.buffer_size(m)), dtype=torch.uint8, device=device
    )
    ptr = torch.tensor([p.data_ptr() for p in inbox], dtype=torch.int64, device=device)
    policy = torch.full((1,), 3, device=device, dtype=torch.int32)
    plan = torch.empty(rows, dtype=torch.int32, device=device)
    owners = torch.randint(0, 8, (rows, 6), generator=gen, device=device)
    owners[0::11] = -1
    owners[1::11] = 5
    ids = (owners * 48 + torch.arange(6, device=device)).to(dtype)
    _route_plan[(triton.cdiv(rows, 256),)](ids, plan, m, policy, 256)
    weights = torch.rand((rows, 6), generator=gen, device=device)
    for rank in range(8):
        local = owners == rank
        valid = int(local.sum())
        offsets = torch.tensor([0, valid], device=device, dtype=torch.int64)
        inv = torch.full((rows, 6), valid, device=device, dtype=torch.int32)
        inv[local] = torch.randperm(
            valid, device=device, dtype=torch.int32, generator=gen
        )
        down = torch.randn(
            (rows, 6, 5120), device=device, dtype=torch.bfloat16, generator=gen
        )
        down.view(-1, 5120)[valid:] = float("nan")
        src = torch.empty((rows, 5120), device=device, dtype=torch.bfloat16)
        args = (plan, ptr, rank, m, 0, scratch, _ROW_BYTES, 8192)
        inbox.fill_(255)
        DeferredUnpermute(down, inv, offsets).apply(None, src, weights, ids, False)
        _send_first[(7 * m,)](src, *args, num_warps=8)
        wanted = inbox.clone()
        actual = torch.full_like(src, float("nan"))
        inbox.fill_(255)
        _send_first[(8 * m,)](
            actual, *args, down, weights, inv, offsets[-1:], num_warps=8
        )
        assert torch.equal(inbox, wanted)
        dest = torch.arange(rows, device=device) // m
        keep = local.any(dim=1) & (
            (dest == rank) | ((dest == rank ^ 4) & ((plan & 256) != 0))
        )
        assert torch.equal(actual[keep], src[keep])
        assert torch.isnan(actual[~keep]).all()


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="SM120 routed PCP"
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("split_gate", [False, True])
@pytest.mark.parametrize("width", [48, 49, 50, 63])
def test_early_relay_writes_only_complete_remote_rows(dtype, split_gate, width):
    device = torch.device("cuda")
    work = object.__new__(RelayCombine)
    work.slots = width
    m = work.capacity = 67
    rows = m * 8
    work.plan = torch.empty(rows, device=device, dtype=torch.int32)
    work.policy = torch.empty(1, device=device, dtype=torch.int32)
    work.counts = torch.empty(8, device=device, dtype=torch.int32)
    inbox = torch.empty((8, work.buffer_size(m)), device=device, dtype=torch.uint8)
    work.pointers = torch.tensor([p.data_ptr() for p in inbox], device=device)
    gen = torch.Generator(device=device).manual_seed(321)
    weights = torch.rand((rows, 6), device=device, generator=gen)
    comm = torch.cuda.Stream(priority=-1)
    for rank in range(8):
        work.rank = rank
        work.offset = (rank % 2) * work.bank_bytes()
        ids = torch.randint(
            8 * width, (rows, 6), dtype=dtype, device=device, generator=gen
        )
        ids[::11] = -1
        # Include multiple local contributors on both sides of the cut.
        ids[1::11, :2] = rank * width + torch.tensor([23, 24], device=device)
        ids[2::11, :2] = rank * width + torch.tensor([0, 21], device=device)
        local = (ids // width) == rank
        slots = (ids[local] % width).long()
        counts = torch.bincount(slots, minlength=width)
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        inv = torch.full_like(ids, slots.numel(), dtype=torch.int32)
        inv[local] = slots.argsort().argsort().int()
        down = torch.randn(
            (rows * 6, 5120), device=device, dtype=torch.bfloat16, generator=gen
        )
        src = torch.full((rows, 5120), float("nan"), device=device, dtype=down.dtype)
        args = (
            work.plan,
            work.pointers,
            rank,
            m,
            work.offset,
            2 * work.bank_bytes(),
            _ROW_BYTES,
            8192,
        )
        work._plan(ids, m)
        inbox.fill_(165)
        _send_first[(rows,)](src, *args, down, weights, inv, offsets[-1:], num_warps=8)
        wanted = inbox.clone()
        actual = torch.full_like(src, float("nan"))
        partial = torch.full_like(down, float("nan"))
        inbox.fill_(165)
        split = int(offsets[24])
        if split_gate:
            size = slots.numel()
            split = min((4 * size + 320) // 640 * 128, size)
        layouts: list[torch.Tensor] = []

        def project(
            layout, concurrent, layouts=layouts, partial=partial, down=down, split=split
        ):
            assert concurrent == bool(layouts)
            layouts.append(layout)
            if len(layouts) == 1:
                partial[:split].copy_(down[:split])
            else:
                partial[split:].copy_(down[split:])

        stream = work.project_and_send(
            ids,
            weights,
            comm,
            partial,
            inv,
            offsets,
            project,
            split_gate,
            40 if split_gate else None,
        )
        assert stream == comm
        torch.cuda.current_stream().wait_stream(stream)
        assert torch.equal(layouts[0], offsets.clamp(max=split))
        assert torch.equal(layouts[1], offsets.clamp(min=split))
        late = inv >= split if split_gate else ids % width >= 24
        assert torch.equal((work.plan & 512) != 0, ~(local & late).any(dim=1))
        assert (inbox != 165).any()
        _send_first[(rows,)](
            actual,
            *args,
            partial,
            weights,
            inv,
            offsets[-1:],
            PREFIX_SENT=True,
            num_warps=8,
        )
        assert torch.equal(inbox, wanted)
        torch.testing.assert_close(actual, src, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="SM120 routed PCP"
)
@pytest.mark.parametrize("fail_at", [None, 1, 2])
def test_early_relay_stream_handoff(monkeypatch, fail_at):
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        DeferredUnpermute,
    )

    work = object.__new__(RelayCombine)
    work.rank = work.offset = 0
    work.capacity = 8
    work.plan = torch.empty(64, device="cuda", dtype=torch.int32)
    work.policy = torch.empty(1, device="cuda", dtype=torch.int32)
    work.counts = torch.empty(8, device="cuda", dtype=torch.int32)
    # No valid routes, so the early kernel must not dereference any peer.
    work.pointers = torch.zeros(8, device="cuda", dtype=torch.int64)
    ids = torch.full((64, 6), -1, device="cuda", dtype=torch.int32)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    offsets = torch.zeros(49, device="cuda", dtype=torch.int64)
    down = torch.empty((64 * 6, 5120), device="cuda", dtype=torch.bfloat16)
    main = torch.cuda.current_stream()
    aux = torch.cuda.Stream(priority=-1)
    waits = []
    original = torch.cuda.Stream.wait_stream

    def record(self, other):
        waits.append((self, other))
        return original(self, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", record)
    calls = 0

    def project(layout, concurrent):
        nonlocal calls
        assert concurrent == bool(calls)
        calls += 1
        if calls == fail_at:
            raise RuntimeError("interrupted projection")

    args = ids, weights, aux, down, ids, offsets, project
    if fail_at is not None:
        with pytest.raises(RuntimeError, match="interrupted projection"):
            work.project_and_send(*args)
        assert waits[-1] == (main, aux)
    else:
        reduction = DeferredUnpermute(prefix_stream=work.project_and_send(*args))
        assert calls == 2
        with torch.cuda.stream(aux):
            reduction.wait_for_prefix()
        assert waits == [(aux, main), (aux, main)]
        reduction.wait_for_prefix()
        assert waits[-1] == (main, aux)


def _reference_cuts(total, full, overlap):
    a, b = (total * 4 + 3) // 7, (total * 6 + 3) // 7
    if not full or not overlap or total < 8:
        return a, b

    def waves(rows, sms):
        return 20 * ((18 * rows + sms - 1) // sms) + 9 * ((20 * rows + sms - 1) // sms)

    _, _, right, left = min(
        (
            waves(x, full) + waves(y - x, overlap) + waves(total - y, overlap),
            abs(a - x) + abs(b - y),
            y,
            x,
        )
        for y in range(b - 4, b + 4)
        for x in range(a - 8, a + 8)
        if 0 < x < y < total
    )
    return left, right


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="SM120 routed PCP"
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [48, 49, 50, 63])
@pytest.mark.parametrize("grids", [(0, 0), (110, 96), (110, 92), (96, 80)])
def test_tile_boundaries_preserve_partial_and_empty_experts(
    dtype: torch.dtype, width, grids
):
    for counts in (
        [0] * width,
        [0] * (width - 1) + [1],
        [641] + [0] * (width - 1),
        [1] * 8 + [0] * (width - 8),
        [13111] + [0] * (width - 1),
        [i * i % 577 for i in range(width)],
        ([1, 128, 257, 0] * 16)[:width],
    ):
        offsets = torch.tensor([0, *counts], dtype=dtype, device="cuda").cumsum(
            0, dtype=dtype
        )
        ends: list[int] = []
        total = 0
        for count in counts:
            ends.extend(total + min(count, j + 128) for j in range(0, count, 128))
            total += count
        cuts = [
            0,
            *[([0] + ends)[i] for i in _reference_cuts(len(ends), *grids)],
            total,
        ]
        pieces = [torch.empty_like(offsets) for _ in range(3)]
        _split_tiles[(1,)](offsets, *pieces, width, *grids, num_warps=1)
        for piece, left, right in zip(pieces, cuts[:-1], cuts[1:]):
            assert torch.equal(piece, offsets.clamp(left, right))


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="SM120 routed PCP"
)
@pytest.mark.parametrize("width", [48, 49, 50, 63])
@pytest.mark.parametrize("grids", [(0, 0), (110, 96), (110, 92)])
def test_staggered_relay_matches_two_fence_reference(width, grids):
    # Stage all eight senders before each visibility fence. Leave rows on
    # both sides of a tile cut and poison all uncomputed projections.
    device = torch.device("cuda")
    m = 141
    rows = 8 * m
    rng = torch.Generator(device=device).manual_seed(925)
    scratch = m * 14 * _ROW_BYTES
    inbox = torch.empty(
        (8, RelayCombine.buffer_size(m)), dtype=torch.uint8, device=device
    )
    pointers = torch.tensor([p.data_ptr() for p in inbox], device=device)
    ids = torch.randint(7 * width, (rows, 6), device=device, generator=rng)
    ids[::9] = -1
    ids[1::9, :2] = 0
    ids[2::9] = torch.tensor(
        [0, width + 1, 2 * width + 2, 3 * width + 3, 4 * width + 1, 4 * width + 2],
        device=device,
    )
    weights = torch.rand((rows, 6), device=device, generator=rng)
    policy = torch.tensor([2], dtype=torch.int32, device=device)
    data = []
    for rank in range(8):
        local = ids // width == rank
        slots = ids[local] % width
        inv = torch.full_like(ids, slots.numel(), dtype=torch.int32)
        inv[local] = slots.argsort().argsort().int()
        offsets = torch.nn.functional.pad(
            torch.bincount(slots, minlength=width).cumsum(0), (1, 0)
        )
        down = torch.randn(
            (max(1, slots.numel()), 5120),
            device=device,
            generator=rng,
            dtype=torch.bfloat16,
        )
        data.append((inv, offsets, down))

    dest = torch.arange(8, device=device)[:, None]
    sender = (dest + torch.arange(1, 8, device=device)) % 8
    cross = (sender ^ dest) >= 4

    def step(stagger: bool, bank: int):
        inbox.fill_(255)
        stages = []
        for rank, (inv, offsets, down) in enumerate(data):
            src = torch.full(
                (rows, 5120), float("nan"), dtype=down.dtype, device=device
            )
            plan = torch.empty(rows, dtype=torch.int32, device=device)
            args = (plan, pointers, rank, m, bank, scratch, _ROW_BYTES, 8192)
            if stagger:
                first, middle, last = (torch.empty_like(offsets) for _ in range(3))
                _split_tiles[(1,)](
                    offsets, first, middle, last, width, *grids, num_warps=1
                )
                _route_plan[(triton.cdiv(rows, 256),)](
                    ids,
                    plan,
                    m,
                    policy,
                    256,
                    rank,
                    24,
                    inv,
                    middle[-1:],
                    first[-1:],
                    width,
                )
                partial = torch.full_like(down, float("nan"))
                for bit, cut in ((10, first), (9, middle)):
                    end = int(cut[-1])
                    partial[:end].copy_(down[:end])
                    ready = ~((ids // width == rank) & (inv >= end)).any(1)
                    assert torch.equal((plan & (1 << bit)) != 0, ready)
                    _send_prefix[(8,)](
                        pointers,
                        plan,
                        rank,
                        m,
                        bank,
                        scratch,
                        partial,
                        weights,
                        inv,
                        offsets[-1:],
                        _ROW_BYTES,
                        8192,
                        EARLY=bit == 10,
                        num_warps=8,
                    )
                partial.copy_(down)
            else:
                _route_plan[(triton.cdiv(rows, 256),)](
                    ids, plan, m, policy, 256, SLOTS=width
                )
            projected = (down, weights, inv, offsets[-1:])
            _send_first[(m * (4 if stagger else 8),)](
                src,
                *args,
                *projected,
                PREFIX_SENT=stagger,
                CROSS_ONLY=stagger,
                num_warps=8,
            )
            stages.append((src, args, projected))
        # All direct cross-switch records must already match the unpipelined
        # send at the first fence, including rows missing from both prefixes.
        # Late local messages still belong to the second phase.
        records = inbox[:, bank : bank + scratch // 2].view(8, 7, m, _ROW_BYTES)
        at_fence = records[cross]
        if stagger:
            plans = torch.stack([args[0] for _, args, _ in stages]).view(8, 8, m)
            pending = (plans[sender, dest] & 512) == 0
            assert torch.equal(at_fence, reference)
            assert (records[pending & ~cross[:, :, None]] == 255).all()
        for src, args, projected in stages:
            _relay[(5 * m if stagger else m,)](
                src, *args, *(projected if stagger else ()), num_warps=8
            )
        outputs = torch.empty((8, m, 5120), device=device, dtype=torch.bfloat16)
        for rank, (src, args, _) in enumerate(stages):
            _final_sum[(m, 5)](
                src,
                args[0],
                pointers,
                outputs[rank],
                rank,
                m,
                bank,
                _ROW_BYTES,
                1024,
                num_warps=4,
            )
        return outputs, at_fence

    expected, reference = step(False, 0)
    assert torch.isfinite(expected).all()
    for bank in (scratch // 2, 0):
        assert torch.equal(step(True, bank)[0], expected)
