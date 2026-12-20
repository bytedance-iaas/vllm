# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer exchange of routed MoE contributions in an eager PCP8 group."""

import os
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


class PeerCombine:
    """Own both banks for the lifetime of the local PCP communicator."""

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


# Each PCP group shares exactly one bank pair across all MoE layers. Keeping
# the group out of the values also lets its buffers go at group teardown.
_shared: WeakKeyDictionary = WeakKeyDictionary()


def _get_peer(capacity: int, device: torch.device, slots: int):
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
        relay = os.getenv("VLLM_DSV41_PCP_AGRS_RELAY") == "1"
        dispatch = relay and os.getenv("VLLM_DSV41_PCP_AGRS_MX_DISPATCH") == "1"
        # Check the slot width in the existing handshake. Every rank
        # must use the same divisor before issuing any peer writes.
        ready = torch.tensor(
            [int(local), int(relay), int(dispatch), slots, slots * slots], device="cpu"
        )
        torch.distributed.all_reduce(ready, group=cpu)
        if not same or ready[0].item() != 8:
            raise RuntimeError(
                "PCP INT8 combine requires eight local peer-connected GPUs and PyNCCL"
            )
        if any(v not in (0, 8) for v in ready[1:3].tolist()):
            raise RuntimeError("PCP relay and dispatch modes must agree across ranks")
        total, squares = ready[3:].tolist()
        if not 48 <= slots < 64 or total * total != 8 * squares:
            raise RuntimeError("PCP physical slot counts must agree across ranks")
        if dispatch:
            from .pcp_peer_dispatch import DispatchRelayCombine

            peer = DispatchRelayCombine(rank, capacity, cpu, device)
            logger.info("PCP routed relay ready on rank %d with MX dispatch", rank)
        elif relay:
            from .pcp_peer_relay import RelayCombine

            peer = RelayCombine(rank, capacity, cpu, device)
            logger.info("PCP routed relay ready on rank %d", rank)
        else:
            peer = PeerCombine(rank, capacity, cpu, device)
        peer.slots = slots
        _shared[pcp] = peer
        logger.info(
            "PCP INT8 peer combine ready on rank %d, max rows %d", rank, capacity
        )
    if peer.slots != slots or peer.capacity != capacity:
        raise RuntimeError("PCP peer layout changed after initialization")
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


def dispatch_mx(
    x: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    capacity: int,
    slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    # Join peer initialization before choosing the first collective. All
    # ranks enter this helper for eligible shapes, even if relay is off.
    peer, comm = _get_peer(capacity, x.device, slots)
    from .pcp_peer_dispatch import DispatchRelayCombine

    if not isinstance(peer, DispatchRelayCombine):
        return None
    logger.info_once("Using two-stage PCP MXFP4 expert dispatch.")
    return peer.dispatch(x, scales, weights, ids, comm)


def reduce_replay(src: torch.Tensor, out: torch.Tensor, owner: int, comm) -> None:
    """Only the original owner consumes retained rows. Discard no real row."""
    assert not comm.disabled and src.shape == out.shape and src.dtype == out.dtype
    assert src.is_contiguous() and out.is_contiguous()
    comm.reduce(out, src, root=owner)
    if comm.rank != owner:
        out.zero_()


def combine_routed(
    src: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    capacity: int,
    permuted: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    *,
    slots: int,
    prefix_sent: bool = False,
) -> None:
    peer, comm = _get_peer(capacity, out.device, slots)

    def barrier(token: torch.Tensor) -> None:
        if comm.all_reduce(token, token) is None:
            raise RuntimeError("Missing PCP visibility barrier")

    if permuted is not None:
        from .pcp_peer_relay import RelayCombine

        assert isinstance(peer, RelayCombine)
        peer.run(src, ids, out, barrier, permuted, prefix_sent=prefix_sent)
        logger.info_once("Using fused PCP MoE unpermute and relay send.")
    else:
        peer.run(src, ids, out, barrier)
