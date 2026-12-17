# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer exchange of routed MoE contributions in an eager PCP8 group."""

from weakref import WeakKeyDictionary

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _has_slot(ids, row, sender, slots: tl.constexpr, k: tl.constexpr):
    owner = tl.load(ids + row * k).to(tl.uint32) // slots
    active = owner == sender
    for j in tl.static_range(1, k):
        owner = tl.load(ids + row * k + j).to(tl.uint32) // slots
        active |= owner == sender
    return active


@triton.jit
def _push_mx(x, scales, ids, addresses, rank, rows, bank):
    # One 2720-byte record per input row and participating expert rank.
    # Multiple local experts share the same packed MXFP4 activation.
    i = tl.program_id(0)
    n = i // 8
    dst = (rank + i % 8) % 8
    if _has_slot(ids, n, dst, 48, 6):
        row = rank * rows + n
        addr = tl.load(addresses + dst) + bank + row * 2720
        out = tl.multiple_of(addr.to(tl.pointer_type(tl.int32)), 16)
        ix = tl.arange(0, 1024)
        sc = tl.arange(0, 64)
        v = tl.load(x + n * 640 + ix, ix < 640, 0)
        s = tl.load(scales + n * 40 + sc, sc < 40, 0)
        tl.store(out + ix, v, ix < 640)
        tl.store(out + 640 + sc, s, sc < 40)


@triton.jit
def _unpack_mx(x, scales, ids, addresses, rank, bank):
    # Never consume a stale record for a token without a local expert.
    row = tl.program_id(0)
    addr = tl.load(addresses + rank) + bank + row * 2720
    src = tl.multiple_of(addr.to(tl.pointer_type(tl.int32)), 16)
    ix = tl.arange(0, 1024)
    sc = tl.arange(0, 64)
    active = _has_slot(ids, row, rank, 48, 6)
    v = tl.load(src + ix, (ix < 640) & active, 0)
    s = tl.load(src + 640 + sc, (sc < 40) & active, 0)
    tl.store(x + row * 640 + ix, v, ix < 640)
    tl.store(scales + row * 40 + sc, s, sc < 40)


@triton.jit
def _send(
    values,
    ids,
    addresses,
    rank,
    rows,
    bank,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Offset destinations on successive programs to distribute PCIe load.
    i = tl.program_id(0)
    n = i // 7
    distance = i % 7 + 1
    dest = (rank + distance) % 8
    row = dest * rows + n
    if _has_slot(ids, row, rank, SLOTS, K):
        lin = tl.arange(0, BLOCK)
        x = tl.load(values + row * H + lin, lin < H, 0.0).to(tl.float32)
        x2 = tl.reshape(x, (BLOCK // G, G))
        peak = tl.max(tl.abs(x2), axis=1)
        inv = tl.where(peak > 0.0, 127.0 / peak, 0.0)
        q = tl.reshape(x2 * inv[:, None], (BLOCK,))
        q8 = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[q],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        ).to(tl.int8)
        stripe = (7 - distance) * rows + n
        addr = tl.load(addresses + dest) + bank + stripe * (H + 4 * (H // G))
        dst = tl.multiple_of(addr.to(tl.pointer_type(tl.int8)), 16)
        tl.store(dst + lin, q8, lin < H)
        sc = (addr + H).to(tl.pointer_type(tl.float32))
        sl = tl.arange(0, BLOCK // G)
        tl.store(sc + sl, peak * (1.0 / 127.0), sl < H // G)


@triton.jit
def _receive(
    values,
    ids,
    addresses,
    out,
    rank,
    rows,
    bank,
    SLOTS: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    row = rank * rows + n
    ix = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(values + row * H + ix).to(tl.float32)
    base = tl.load(addresses + rank) + bank
    for s in tl.static_range(7):
        sender = (rank + s + 1) % 8
        if _has_slot(ids, row, sender, SLOTS, K):
            addr = base + (s * rows + n) * (H + 4 * (H // G))
            src = tl.multiple_of(addr.to(tl.pointer_type(tl.int8)), 16)
            factor = (addr + H).to(tl.pointer_type(tl.float32))
            acc += tl.load(src + ix).to(tl.float32) * tl.load(factor + ix // G)
    tl.store(out + n * H + ix, acc)


class PeerCombine:
    """Own both banks for the lifetime of the local PCP communicator."""

    @staticmethod
    def buffer_size(rows: int) -> int:
        return 2 * 7 * rows * (5120 + 4 * 40)

    def __init__(self, rank: int, capacity: int, cpu_group, device: torch.device):
        from vllm.model_executor.layers.minimax_rms_norm.lamport_workspace import (
            IpcBuffer,
        )

        self.rank = rank
        self.capacity = capacity
        self.memory = IpcBuffer(rank, 8, self.buffer_size(capacity), cpu_group)
        self.pointers = torch.tensor(
            self.memory.serialize(), dtype=torch.int64, device=device
        )
        self.token = torch.zeros(1, dtype=torch.int32, device=device)
        self.offset = 0

    def dispatch(
        self,
        x: torch.Tensor,
        scales: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        gather,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = x.shape[0]
        assert 0 < m <= self.capacity
        assert x.shape == (m, 2560) and x.dtype == torch.uint8
        assert scales.shape == (m, 40) and scales.dtype == torch.int32
        assert weights.shape == ids.shape == (m, 6)
        assert ids.dtype in (torch.int32, torch.int64)
        assert x.is_contiguous() and scales.is_contiguous()
        ids = ids.contiguous()
        # A full dispatch (8 * 2720 B) fits in one combine bank (7 * 5280 B).
        # Keep all route metadata intact, including invalid padding IDs.
        _push_mx[(8 * m,)](
            x.view(torch.int32), scales, ids, self.pointers, self.rank, m, self.offset
        )
        id_words = ids.view(torch.int32)
        meta = torch.cat((id_words, weights.contiguous().view(torch.int32)), dim=1)
        routes = meta.new_empty((8 * m, meta.shape[1]))
        # This collective is also the visibility fence for peer stores.
        gather(routes, meta)
        remote_ids, remote_weights = routes.split(
            (id_words.shape[1], meta.shape[1] - id_words.shape[1]), dim=1
        )
        remote_ids = remote_ids.contiguous().view(ids.dtype)
        remote_weights = remote_weights.contiguous().view(weights.dtype)
        packed = x.new_empty((8 * m, 2560))
        exponents = scales.new_empty((8 * m, 40))
        _unpack_mx[(8 * m,)](
            packed.view(torch.int32),
            exponents,
            remote_ids,
            self.pointers,
            self.rank,
            self.offset,
        )
        self.offset = self.buffer_size(self.capacity) // 2 - self.offset
        return packed, exponents, remote_weights, remote_ids

    def run(
        self, src: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, fence
    ) -> None:
        m = out.shape[0]
        assert 0 < m <= self.capacity
        assert ids.shape == (8 * m, 6) and src.shape == (8 * m, 5120)
        assert out.shape == (m, 5120)
        assert out.dtype == src.dtype == torch.bfloat16
        assert ids.dtype in (torch.int32, torch.int64)
        assert ids.is_contiguous() and src.is_contiguous() and out.is_contiguous()
        _send[(7 * m,)](
            src,
            ids,
            self.pointers,
            self.rank,
            m,
            self.offset,
            48,
            6,
            5120,
            128,
            8192,
            num_warps=8,
        )
        # This is also a visibility barrier for all stores to peer memory.
        fence(self.token)
        _receive[(m, 5)](
            src,
            ids,
            self.pointers,
            out,
            self.rank,
            m,
            self.offset,
            48,
            6,
            5120,
            128,
            1024,
            num_warps=4,
        )
        # The next fence joins all readers of this bank before reuse.
        self.offset = self.buffer_size(self.capacity) // 2 - self.offset


# Each PCP group shares exactly one bank pair across all MoE layers. Keeping
# the group out of the values also lets its buffers go at group teardown.
_shared: WeakKeyDictionary = WeakKeyDictionary()


def _get_peer(capacity: int, device: torch.device):
    from vllm.distributed import get_ep_group, get_pcp_group
    from vllm.distributed.parallel_state import in_the_same_node_as

    pcp = get_pcp_group()
    comm = pcp.device_communicator.pynccl_comm
    peer = _shared.get(pcp)
    if peer is None:
        # This path is opt-in for one eight-card PCIe domain. Check all
        # ranks before opening IPC mappings. Never let one rank fall back
        # to a different collective after any peer has started sending.
        cpu = pcp.cpu_group
        rank = pcp.rank_in_group
        same = all(in_the_same_node_as(cpu, source_rank=0))
        local = (
            pcp.world_size == 8
            and pcp.ranks == get_ep_group().ranks
            and rank == torch.cuda.current_device()
            and comm is not None
            and not comm.disabled
            and all(
                torch.cuda.can_device_access_peer(rank, p)
                for p in range(8)
                if p != rank
            )
        )
        ready = torch.tensor([int(local)], device="cpu")
        torch.distributed.all_reduce(ready, group=cpu)
        if not same or ready.item() != 8:
            raise RuntimeError(
                "PCP INT8 combine requires eight local peer-connected GPUs and PyNCCL"
            )
        peer = PeerCombine(rank, capacity, cpu, device)
        _shared[pcp] = peer
        logger.info(
            "PCP INT8 peer combine ready on rank %d, max rows %d", rank, capacity
        )
    return peer, comm


def broadcast_replay(
    x: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    owner: int,
    comm,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcast the only non-padding batch. Preserve physical EPLB routes."""
    fields = (x, scales, ids, weights)
    sizes = [t.nbytes for t in fields]
    assert not comm.disabled and 0 <= owner < comm.world_size
    if comm.rank == owner:
        data = torch.cat([t.contiguous().view(torch.uint8).reshape(-1) for t in fields])
    else:
        data = x.new_empty((sum(sizes),), dtype=torch.uint8)
    comm.broadcast(data, src=owner)
    logger.info_once("Using single-owner PCP replay MoE broadcast.")
    a, s, i, w = (
        part.view(t.dtype).view_as(t) for part, t in zip(data.split(sizes), fields)
    )
    return a, s, i, w


def reduce_replay(src: torch.Tensor, out: torch.Tensor, owner: int, comm) -> None:
    """Only the original owner consumes retained rows. Discard no real row."""
    assert not comm.disabled and src.shape == out.shape and src.dtype == out.dtype
    assert src.is_contiguous() and out.is_contiguous()
    comm.reduce(out, src, root=owner)
    if comm.rank != owner:
        out.zero_()


def dispatch_mxfp4(
    x: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    peer, comm = _get_peer(capacity, x.device)
    logger.info_once("Using sparse PCP MXFP4 peer dispatch.")
    return peer.dispatch(x, scales, weights, ids, comm.all_gather)


def combine_routed(
    src: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, capacity: int
) -> None:
    peer, comm = _get_peer(capacity, out.device)

    def barrier(token: torch.Tensor) -> None:
        if comm.all_reduce(token, token) is None:
            raise RuntimeError("Missing PCP visibility barrier")

    peer.run(src, ids, out, barrier)
