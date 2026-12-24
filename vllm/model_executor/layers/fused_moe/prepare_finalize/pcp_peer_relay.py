# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCP8 routed combine for two groups of four PCIe neighbours.

Inputs and physical expert slots follow PCP rank order. Preserve the local
BF16 values. Remote contributions travel as INT8 with one BF16 scale per 32
values. A group with enough contributors uses one cross-switch write per row.
"""

from collections.abc import Callable

import torch

from vllm.triton_utils import tl, triton

from .pcp_peer_combine import PeerCombine

_ROW_BYTES = 5120 + 160 * 2
_FIRST_EXPERTS = 24


@triton.jit
def _compress(x, addr, BLOCK: tl.constexpr):
    lin = tl.arange(0, BLOCK)
    m = tl.reshape(x, (BLOCK // 32, 32))
    peak = tl.max(tl.abs(m), axis=1)
    inv = tl.where(peak > 0.0, 127.0 / peak, 0.0)
    q = tl.reshape(m * inv[:, None], (BLOCK,))
    q8 = tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;",
        constraints="=r,f",
        args=[q],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.int8)
    dst = tl.multiple_of(addr.to(tl.pointer_type(tl.int8)), 16)
    tl.store(dst + lin, q8, lin < 5120)
    sc = (addr + 5120).to(tl.pointer_type(tl.bfloat16))
    sl = tl.arange(0, BLOCK // 32)
    tl.store(sc + sl, peak * (1.0 / 127.0), sl < 160)


@triton.jit
def _accumulate(x, addr, lin):
    src = tl.multiple_of(addr.to(tl.pointer_type(tl.int8)), 16)
    factor = (addr + 5120).to(tl.pointer_type(tl.bfloat16))
    return x + tl.load(src + lin, lin < 5120, 0).to(tl.float32) * tl.load(
        factor + lin // 32, lin < 5120, 0.0
    )


@triton.jit
def _count_ranks(ids, counts, elems, BLOCK: tl.constexpr, SLOTS: tl.constexpr = 48):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ranks = tl.load(ids + ix, ix < elems, -1).to(tl.uint32) // SLOTS
    # Padding and out-of-range IDs contribute to none of the 8 ranks.
    a = tl.histogram(tl.where(ranks < 8, ranks, 8).to(tl.int32), num_bins=16)
    dst = tl.arange(0, 16)
    tl.atomic_add(counts + dst, a, dst < 8, sem="relaxed")


@triton.jit
def _choose(counts, policy):
    a = tl.load(counts + tl.arange(0, 8))
    total = tl.sum(a, 0)
    hi = tl.max(a, 0)
    lo = tl.min(a, 0)
    # All ranks have the same physical routes. Use integer comparisons
    # so a near-threshold batch cannot diverge between peers. The high
    # watermark is 1.5 times the mean or a spread of 0.75 times the mean.
    heavy = (hi * 16 > 3 * total) | ((hi - lo) * 32 > 3 * total)
    tl.store(policy, tl.where(heavy, 4, 3))


@triton.jit
def _route_plan(
    ids,
    plan,
    rows,
    policy,
    BLOCK: tl.constexpr,
    rank=None,
    FIRST: tl.constexpr = 0,
    Inv=None,
    Boundary=None,
    Early=None,
    SLOTS: tl.constexpr = 48,
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = tl.full((BLOCK,), 0, tl.int32)
    ready = tl.full((BLOCK,), 1, tl.int32)
    first_ready = ready
    for k in tl.static_range(6):
        slot = tl.load(ids + ix * 6 + k, ix < rows * 8, -1).to(tl.uint32)
        peer = slot // SLOTS
        mask = mask | tl.where(peer < 8, 1 << (peer.to(tl.int32) & 7), 0)
        if FIRST:
            # Bit 9 is local to this sender. Every contribution to an early
            # row must be ready, including repeated routes to the same GPU.
            if Inv is not None:
                # A row-based cut can fall inside an expert. Test the
                # actual permuted position of every local contribution.
                pos = tl.load(Inv + ix * 6 + k, ix < rows * 8, -1)
                complete = pos < tl.load(Boundary)
                if Early is not None:
                    first_ready &= ((peer != rank) | (pos < tl.load(Early))).to(
                        tl.int32
                    )
            else:
                complete = slot % SLOTS < FIRST
            ready = ready & ((peer != rank) | complete).to(tl.int32)
    if FIRST:
        mask = mask | (ready << 9)
        if Early is not None:
            # Bit 10 is the subset already complete at the earlier cut.
            mask = mask | (first_ready << 10)
    # Low eight bits are the physical participants, bit 8 denotes a relay.
    remote = (ix // rows & 4) ^ 4
    bits = (mask >> remote) & 15
    n = tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        args=[bits],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    threshold = tl.load(policy)
    # For uneven loads, avoid relaying smaller fan-ins. A late rank
    # otherwise delays every rank at the first visibility fence.
    apply = n >= threshold
    tl.store(plan + ix, mask | (apply.to(tl.int32) << 8), ix < rows * 8)


@triton.jit
def _split_offsets(Offsets, First, Second, SLOTS: tl.constexpr):
    # Target four fifths of this rank's actual work, rounded to the nearest
    # 128-row tile. Preserve absolute row numbers, including empty experts.
    i = tl.arange(0, 64)
    end = tl.load(Offsets + SLOTS)
    offsets = tl.load(Offsets + i, i <= SLOTS, 0)
    boundary = tl.minimum((4 * end + 320) // 640 * 128, end)
    tl.store(First + i, tl.minimum(offsets, boundary), i <= SLOTS)
    tl.store(Second + i, tl.maximum(offsets, boundary), i <= SLOTS)


@triton.jit
def _tile_boundary(start, stop, count, cumulative, cut):
    # An expert's final tile may be short. Never round into the next expert.
    before = cumulative - count
    within = tl.minimum(start + (cut - before) * 128, stop)
    return tl.max(tl.where((cut > before) & (cut <= cumulative), within, 0), 0)


@triton.jit
def _projection_cost(tiles, SMS: tl.constexpr):
    # The grouped 128x256 projections use one persistent CTA per SM and
    # no Stream-K. Count whole waves, weighted by K in units of 256.
    gate = tl.cdiv(tiles * (4608 // 256), SMS)
    down = tl.cdiv(tiles * (5120 // 256), SMS)
    return gate * (5120 // 256) + down * (2304 // 256)


@triton.jit
def _projection_cuts(total, FULL: tl.constexpr, OVERLAP: tl.constexpr):
    # A geometric 4:2:1 split leaves successively shorter projections
    # alongside each send. Keep both cuts nearby to preserve the overlap.
    first = (4 * total + 3) // 7
    second = (6 * total + 3) // 7
    if FULL > 0 and OVERLAP > 0:
        # Search 16 x 8 neighboring tile boundaries. A row tile launches
        # 18 or 20 CTAs, so moving just a few tiles can save a full wave.
        candidate = tl.arange(0, 128)
        a = first + candidate % 16 - 8
        b = second + candidate // 16 - 4
        valid = (a > 0) & (a < b) & (b < total)
        cost = (
            _projection_cost(a, FULL)
            + _projection_cost(b - a, OVERLAP)
            + _projection_cost(total - b, OVERLAP)
        )
        # Prefer the nearest cuts on ties, then the first candidate.
        distance = tl.abs(first - a) + tl.abs(second - b)
        score = (cost * 16 + distance) * 128 + candidate
        best = tl.min(tl.where(valid, score, 2147483647), 0) % 128
        first = tl.where(total >= 8, first + best % 16 - 8, first)
        second = tl.where(total >= 8, second + best // 16 - 4, second)
    return first, second


@triton.jit
def _split_tiles(
    offsets,
    first,
    middle,
    last,
    SLOTS: tl.constexpr,
    FULL: tl.constexpr = 0,
    OVERLAP: tl.constexpr = 0,
):
    i = tl.arange(0, 64)
    start = tl.load(offsets + i, i <= SLOTS, 0)
    stop = tl.load(offsets + i + 1, i < SLOTS, 0)
    count = tl.where(i < SLOTS, (stop - start + 127) // 128, 0)
    cumulative = tl.cumsum(count, 0)
    total = tl.sum(count, 0)
    x, y = _projection_cuts(total, FULL, OVERLAP)
    a = _tile_boundary(start, stop, count, cumulative, x)
    b = _tile_boundary(start, stop, count, cumulative, y)
    tl.store(first + i, tl.minimum(start, a), i <= SLOTS)
    tl.store(middle + i, tl.minimum(tl.maximum(start, a), b), i <= SLOTS)
    tl.store(last + i, tl.maximum(start, b), i <= SLOTS)


@triton.jit
def _weighted_row(permuted, weights, inv_perm, end, row, BLOCK: tl.constexpr):
    num_local = tl.load(end)
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(6):
        key = row * 6 + k
        pos = tl.load(inv_perm + key)
        if (pos >= 0) & (pos < num_local):
            value = tl.load(permuted + pos * 5120 + col, col < 5120, 0.0)
            acc = tl.fma(value.to(tl.float32), tl.load(weights + key), acc)
    # Match the BF16 output of moe_unpermute before any INT8 compression.
    return acc.to(tl.bfloat16)


@triton.jit
def _post_record(
    x,
    pointers,
    rank,
    rows,
    n,
    target,
    relay,
    bank,
    scratch,
    PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    remote = tl.load(pointers + target)
    stripe = tl.where(relay, (rank - target - 1) & 3, (rank - target - 1) & 7)
    addr = remote + tl.where(relay, scratch, bank) + (stripe * rows + n) * PITCH
    _compress(x.to(tl.float32), addr, BLOCK)


@triton.jit
def _send_prefix(
    pointers,
    plan,
    rank,
    rows,
    bank,
    scratch,
    permuted,
    weights,
    inv_perm,
    end,
    PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
    EARLY: tl.constexpr = False,
):
    # Bound the number of resident send blocks so the rest of the down
    # projection can run concurrently. Never touch its input workspace.
    for i in tl.range(tl.program_id(0), rows * 8, tl.num_programs(0), num_stages=1):
        n = i // 8
        dest = (rank + i % 8 + 1) & 7
        row = dest * rows + n
        bits = tl.load(plan + row)
        relay = ((rank ^ dest) >= 4) & ((bits & 256) != 0)
        target = tl.where(relay, dest ^ 4, dest)
        # The second prefix excludes all rows sent by the first.
        send = (bits & 1024) != 0 if EARLY else (bits & (512 | 1024)) == 512
        if (rank != target) & send & ((bits & (1 << rank)) != 0):
            x = _weighted_row(permuted, weights, inv_perm, end, row, BLOCK)
            _post_record(
                x, pointers, rank, rows, n, target, relay, bank, scratch, PITCH, BLOCK
            )


@triton.jit
def _send_first(
    values,
    plan,
    pointers,
    rank,
    rows,
    bank,
    scratch,
    _PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
    permuted=None,
    weights=None,
    inv_perm=None,
    end=None,
    PREFIX_SENT: tl.constexpr = False,
    CROSS_ONLY: tl.constexpr = False,
):
    i = tl.program_id(0)
    if CROSS_ONLY:
        n = i // 4
        dest = ((rank & 4) ^ 4) | ((rank + i % 4 + 1) & 3)
    elif permuted is not None:
        n = i // 8
        dest = (rank + i % 8 + 1) & 7
    else:
        n = i // 7
        dest = (rank + i % 7 + 1) & 7
    row = dest * rows + n
    bits = tl.load(plan + row)
    # Relayed contributions go to the same lane in the source group.
    relay = ((rank ^ dest) >= 4) & ((bits & 256) != 0)
    target = tl.where(relay, dest ^ 4, dest)
    if CROSS_ONLY:  # noqa: SIM102 - eliminate at compile time
        if rank == target:
            return
    if PREFIX_SENT:  # noqa: SIM102 - eliminate this branch at Triton compile time
        # Local stores still run here. Their workspace may alias W2 inputs.
        if (rank != target) & ((bits & 512) != 0):
            return
    if (bits & (1 << rank)) != 0:
        lin = tl.arange(0, BLOCK)
        if permuted is not None:
            x = _weighted_row(permuted, weights, inv_perm, end, row, BLOCK)
            if rank == target:
                # Only the local result and our contribution as relay are
                # read by later stages. The other rows travel directly.
                tl.store(values + row * 5120 + lin, x, lin < 5120)
                return
        else:
            if rank == target:
                return
            x = tl.load(values + row * 5120 + lin, lin < 5120, 0.0)
        _post_record(
            x, pointers, rank, rows, n, target, relay, bank, scratch, _PITCH, BLOCK
        )


@triton.jit
def _relay(
    values,
    plan,
    pointers,
    rank,
    rows,
    bank,
    scratch,
    _PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
    permuted=None,
    weights=None,
    inv_perm=None,
    end=None,
):
    i = tl.program_id(0)
    if permuted is not None:
        # One mirror across the switch, plus the four local ranks.
        n = i // 5
        lane = i % 5
        dest = tl.where(lane == 4, rank ^ 4, (rank & 4) | ((rank + lane) & 3))
    else:
        n = i
        dest = rank ^ 4
    row = dest * rows + n
    bits = tl.load(plan + row)
    has = (bits & (1 << rank)) != 0
    lin = tl.arange(0, BLOCK)
    if (dest ^ rank) >= 4:
        if ((bits & 256) == 0) | (rank != (dest ^ 4)):
            return
        if permuted is not None:
            x = tl.full((BLOCK,), 0.0, tl.float32)
            if has:
                x = _weighted_row(permuted, weights, inv_perm, end, row, BLOCK).to(
                    tl.float32
                )
        else:
            x = tl.load(values + row * 5120 + lin, (lin < 5120) & has, 0.0).to(
                tl.float32
            )
        base = tl.load(pointers + rank) + scratch
        for s in tl.static_range(3):
            sender = (rank & 4) | ((rank + s + 1) & 3)
            if (bits & (1 << sender)) != 0:
                x = _accumulate(x, base + (s * rows + n) * _PITCH, lin)
        remote = tl.load(pointers + dest)
        # For mirror ranks (sender - destination - 1) mod 8 is always 3.
        _compress(x, remote + bank + (3 * rows + n) * _PITCH, BLOCK)
        return
    if permuted is not None:  # noqa: SIM102 - the normal relay has no direct writes
        if has & ((dest == rank) | ((bits & 512) == 0)):
            value = _weighted_row(permuted, weights, inv_perm, end, row, BLOCK)
            if dest == rank:
                tl.store(values + row * 5120 + lin, value, lin < 5120)
            else:
                remote = tl.load(pointers + dest)
                stripe = (rank - dest - 1) & 7
                _compress(
                    value.to(tl.float32),
                    remote + bank + (stripe * rows + n) * _PITCH,
                    BLOCK,
                )


@triton.jit
def _final_sum(
    values,
    plan,
    pointers,
    out,
    rank,
    rows,
    bank,
    _PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    row = rank * rows + n
    bits = tl.load(plan + row)
    mask = tl.where(
        (bits & 256) != 0, (bits & (15 << (rank & 4))) | (1 << (rank ^ 4)), bits
    )
    ix = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(values + row * 5120 + ix, (bits & (1 << rank)) != 0, 0.0).to(
        tl.float32
    )
    base = tl.load(pointers + rank) + bank
    for s in tl.static_range(7):
        sender = (rank + s + 1) & 7
        if (mask & (1 << sender)) != 0:
            acc = _accumulate(acc, base + (s * rows + n) * _PITCH, ix)
    tl.store(out + n * 5120 + ix, acc)


class RelayCombine(PeerCombine):
    @staticmethod
    def buffer_size(rows: int) -> int:
        # Seven destinations per bank and three single-buffered intra-group
        # contributions. The second fence retires all users of that scratch.
        return rows * (2 * 7 + 3) * _ROW_BYTES

    def bank_bytes(self) -> int:
        # Keep the same bank boundaries across small and large batches.
        return 7 * self.capacity * _ROW_BYTES

    def __init__(self, rank: int, capacity: int, cpu_group, device: torch.device):
        super().__init__(rank, capacity, cpu_group, device)
        self.policy = torch.empty(1, dtype=torch.int32, device=device)
        self.counts = torch.empty(8, dtype=torch.int32, device=device)
        self.plan = torch.empty(8 * capacity, dtype=torch.int32, device=device)

    def _pipeline_tiles(self, rows: int) -> bool:
        # Same crossover as split_gate in Humming: an average of at
        # least one M128 tile per local expert across the top-six routes.
        return rows * 6 >= self.slots * 128

    def _plan(
        self,
        ids: torch.Tensor,
        m: int,
        first: int = 0,
        inv_perm: torch.Tensor | None = None,
        boundary: torch.Tensor | None = None,
        early: torch.Tensor | None = None,
    ) -> None:
        self.counts.zero_()
        _count_ranks[(triton.cdiv(ids.numel(), 2048),)](
            ids, self.counts, ids.numel(), 2048, self.slots
        )
        _choose[(1,)](self.counts, self.policy, num_warps=1)
        _route_plan[(triton.cdiv(8 * m, 256),)](
            ids,
            self.plan,
            m,
            self.policy,
            256,
            self.rank,
            first,
            inv_perm,
            boundary,
            early,
            self.slots,
        )

    def project_and_send(
        self,
        ids: torch.Tensor,
        weights: torch.Tensor,
        comm: torch.cuda.Stream,
        down: torch.Tensor,
        inv_perm: torch.Tensor,
        offsets: torch.Tensor,
        project: Callable[[torch.Tensor, bool], None],
        split_gate: bool = False,
        send_blocks: int | None = None,
        projection_sms: tuple[int, int] | None = None,
    ) -> torch.cuda.Stream:
        """Overlap remote writes from complete rows with the remaining W2.

        Clamp the offsets while preserving weights and permutation. This keeps the
        row numbers and physical experts unchanged after any EPLB move.
        The next run() always uses the same bank and both original fences.
        """
        m = ids.shape[0] // 8
        assert 0 < m <= self.capacity and ids.shape == weights.shape == (8 * m, 6)
        assert send_blocks is None or send_blocks > 0
        assert down.numel() == ids.numel() * 5120 and down.dtype == torch.bfloat16
        assert inv_perm.numel() == ids.numel() and offsets.shape == (self.slots + 1,)
        assert all(x.is_contiguous() for x in (ids, weights, down, inv_perm, offsets))
        compute = torch.cuda.current_stream()
        middle = None
        if split_gate and self._pipeline_tiles(m):
            first, middle, second = (torch.empty_like(offsets) for _ in range(3))
            # Offsets and the cuts stay on device. Only the static grid sizes
            # come from Humming, and publishers share the same boundaries.
            full, overlap = projection_sms or (0, 0)
            _split_tiles[(1,)](
                offsets, first, middle, second, self.slots, full, overlap, num_warps=1
            )
            first.record_stream(comm)
            middle.record_stream(comm)
        elif split_gate:
            first = torch.empty_like(offsets)
            second = torch.empty_like(offsets)
            _split_offsets[(1,)](offsets, first, second, self.slots, num_warps=1)
            first.record_stream(comm)
        else:
            boundary = offsets[_FIRST_EXPERTS]
            first = torch.minimum(offsets, boundary)
            second = torch.maximum(offsets, boundary)

        def publish(early: bool) -> None:
            comm.wait_stream(compute)
            with torch.cuda.stream(comm):
                _send_prefix[(96 if send_blocks is None else send_blocks,)](
                    self.pointers,
                    self.plan,
                    self.rank,
                    m,
                    self.offset,
                    2 * self.bank_bytes(),
                    down,
                    weights,
                    inv_perm,
                    offsets[-1:],
                    _ROW_BYTES,
                    8192,
                    EARLY=early,
                    num_warps=8,
                )

        comm.wait_stream(compute)
        try:
            with torch.cuda.stream(comm):
                if middle is not None:
                    self._plan(
                        ids, m, _FIRST_EXPERTS, inv_perm, middle[-1:], first[-1:]
                    )
                elif split_gate:
                    self._plan(ids, m, _FIRST_EXPERTS, inv_perm, first[-1:])
                else:
                    self._plan(ids, m, _FIRST_EXPERTS)
            project(first, False)
            if middle is not None:
                publish(True)
                project(middle, True)
            publish(False)
            project(second, True)
        except BaseException:
            compute.wait_stream(comm)
            raise
        # The remainder of the transfer is queued on comm. The existing
        # finalize receiver joins it after the shared expert.
        return comm

    def run(
        self,
        src: torch.Tensor,
        ids: torch.Tensor,
        out: torch.Tensor,
        fence: Callable[[torch.Tensor], None],
        permuted: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
        *,
        prefix_sent: bool = False,
    ) -> None:
        m = out.shape[0]
        assert 0 < m <= self.capacity
        if m < 320 and permuted is None:
            # Small rows cannot offset the second fence and policy launches.
            return super().run(src, ids, out, fence)
        assert (
            src.shape == (m * 8, 5120)
            and ids.shape == (m * 8, 6)
            and out.shape == (m, 5120)
        )
        assert out.dtype == src.dtype == torch.bfloat16
        assert ids.dtype in (torch.int32, torch.int64)
        assert src.is_contiguous() and ids.is_contiguous() and out.is_contiguous()
        ptr = self.pointers
        scratch = 2 * self.bank_bytes()
        if not prefix_sent:
            self._plan(ids, m)
        else:
            assert permuted is not None
        if permuted is not None:
            down, weights, inv_perm, offsets = permuted
            assert down.dtype == src.dtype and down.shape == (*ids.shape, 5120)
            assert weights.dtype == torch.float32 and weights.shape == ids.shape
            assert inv_perm.numel() == ids.numel() and offsets.shape == (
                self.slots + 1,
            )
            assert all(t.is_contiguous() for t in permuted)
            # The two workspaces may be disjoint views of one allocation.
            assert (
                src.data_ptr() + src.nbytes <= down.data_ptr()
                or down.data_ptr() + down.nbytes <= src.data_ptr()
            )
            end = offsets[-1:]
        else:
            down = weights = inv_perm = end = None
        # Overlap the last direct cross-switch sends with relay inputs.
        # Only local rows and the reduced mirror message need the second phase.
        stagger = prefix_sent and permuted is not None and self._pipeline_tiles(m)
        destinations = 4 if stagger else (7 if permuted is None else 8)
        _send_first[(m * destinations,)](
            src,
            self.plan,
            ptr,
            self.rank,
            m,
            self.offset,
            scratch,
            _ROW_BYTES,
            8192,
            down,
            weights,
            inv_perm,
            end,
            PREFIX_SENT=prefix_sent,
            CROSS_ONLY=stagger,
            num_warps=8,
        )
        # Always execute both fences, even on ranks with no local expert.
        fence(self.token)
        _relay[(5 * m if stagger else m,)](
            src,
            self.plan,
            ptr,
            self.rank,
            m,
            self.offset,
            scratch,
            _ROW_BYTES,
            8192,
            down if stagger else None,
            weights if stagger else None,
            inv_perm if stagger else None,
            end if stagger else None,
            num_warps=8,
        )
        fence(self.token)
        _final_sum[(m, 5)](
            src,
            self.plan,
            ptr,
            out,
            self.rank,
            m,
            self.offset,
            _ROW_BYTES,
            1024,
            num_warps=4,
        )
        # The next first fence retires the previous set of final reads.
        self.offset = scratch // 2 - self.offset
