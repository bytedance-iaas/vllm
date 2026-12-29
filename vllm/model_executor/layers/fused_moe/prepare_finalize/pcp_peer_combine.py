# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer exchange of routed MoE contributions in an eager PCP8 group."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class PeerLayout:
    capacity: int
    slots: int
    relay: bool = False
    dispatch: bool = False
    fuse: bool = False
    priority: bool = False
    early: bool = False
    split_gate: bool = False

    @property
    def dispatch_min_rows(self) -> int:
        return 128 if self.early else 512

    @property
    def unpermute_min_rows(self) -> int:
        return 128 if self.early else 320

    @property
    def combine_min_rows(self) -> int:
        return 128 if self.early else 256


def agree_layout(group, layout: PeerLayout | None) -> None:
    """Fail on every rank before choosing different collectives or bank strides."""
    cfg = (
        [
            layout.capacity,
            layout.slots,
            int(layout.relay),
            int(layout.dispatch),
            int(layout.fuse),
            int(layout.priority),
            int(layout.early),
            int(layout.split_gate),
        ]
        if layout
        else [0] * 8
    )
    extrema = torch.tensor(cfg + [-x for x in cfg], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(
        extrema, op=torch.distributed.ReduceOp.MAX, group=group
    )
    largest, neg_smallest = extrema.chunk(2)
    if not torch.equal(largest, -neg_smallest):
        raise RuntimeError("Inconsistent PCP peer transport configuration across ranks")


class PeerCombine:
    """Own both banks for the lifetime of the local PCP communicator."""

    layout: PeerLayout
    slots: int = 48

    @staticmethod
    def buffer_size(rows: int) -> int:
        return 2 * 7 * rows * (5120 + 4 * 40)

    def bank_bytes(self) -> int:
        return PeerCombine.buffer_size(self.capacity) // 2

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
            self.slots,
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
            self.slots,
            6,
            5120,
            128,
            1024,
            num_warps=4,
        )
        # The next fence joins all readers of this bank before reuse.
        self.offset = self.bank_bytes() - self.offset


# Banks are shared by all layers and released with the group.
_shared: WeakKeyDictionary = WeakKeyDictionary()


def get_peer(layout: PeerLayout, device: torch.device):
    from vllm.distributed import get_ep_group, get_pcp_group
    from vllm.distributed.parallel_state import in_the_same_node_as

    pcp = get_pcp_group()
    rank = pcp.rank_in_group
    communicator = pcp.device_communicator
    comm = getattr(communicator, "pynccl_comm", None)
    peer = _shared.get(pcp)
    if peer is None:
        cpu = pcp.cpu_group
        same = all(in_the_same_node_as(cpu, source_rank=0))
        local = (
            same
            and pcp.world_size == 8
            and pcp.ranks == get_ep_group().ranks
            and rank == torch.accelerator.current_device_index() == device.index
            and comm is not None
            and not comm.disabled
            and comm.device == device
            and torch.accelerator.device_count() >= 8
            and all(
                torch.cuda.can_device_access_peer(rank, p)
                for p in range(8)
                if p != rank
            )
        )
        ready = torch.tensor(int(local), device="cpu")
        torch.distributed.all_reduce(ready, group=cpu)
        if ready.item() != 8:
            raise RuntimeError(
                "PCP INT8 combine needs eight local peer-connected GPUs and PyNCCL"
            )
        if layout.dispatch:
            from .pcp_peer_dispatch import DispatchRelayCombine

            peer = DispatchRelayCombine(rank, layout.capacity, cpu, device)
        elif layout.relay:
            from .pcp_peer_relay import RelayCombine

            peer = RelayCombine(rank, layout.capacity, cpu, device)
        else:
            peer = PeerCombine(rank, layout.capacity, cpu, device)
        peer.layout = layout
        peer.slots = layout.slots
        _shared[pcp] = peer
        logger.info_once("Using routed INT8 PCP combine")
    if peer.layout != layout:
        raise RuntimeError("PCP peer layout changed after initialization")
    return peer, comm


def combine_routed(
    src, ids, out, layout: PeerLayout, permuted=None, *, prefix_sent=False
) -> None:
    peer, comm = get_peer(layout, out.device)

    def fence(token: torch.Tensor) -> None:
        if comm.all_reduce(token, token) is None:
            raise RuntimeError("Missing PCP visibility barrier")

    if permuted is not None:
        from .pcp_peer_relay import RelayCombine

        assert isinstance(peer, RelayCombine)
        peer.run(src, ids, out, fence, permuted, prefix_sent=prefix_sent)
    else:
        peer.run(src, ids, out, fence)
