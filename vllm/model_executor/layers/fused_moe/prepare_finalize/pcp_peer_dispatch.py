# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed MXFP4 gather for the SM120 PCP8 two-switch relay.

All ranks gather the original routing metadata. Only the rows that will
reach a local expert need an activation and its E8M0 scales. Send each
activation across switches at most once. The first active rank starting at
the peer lane forwards it to other active ranks on that switch.
"""

import torch

from vllm.triton_utils import tl, triton

from .pcp_peer_relay import RelayCombine

_BYTES = 2560 + 40 * 4


@triton.jit
def _destinations(ids, key, src, SLOTS: tl.constexpr):
    mask = tl.full((), 0, tl.int32)
    for k in tl.static_range(6):
        peer = tl.load(ids + key * 6 + k).to(tl.uint32) // SLOTS
        mask |= tl.where(peer < 8, 1 << (peer.to(tl.int32) & 7), 0)
    other = (src ^ 4) & 4
    relay = other
    for offset in tl.static_range(3, -1, -1):
        candidate = other | ((src + offset) & 3)
        relay = tl.where((mask & (1 << candidate)) != 0, candidate, relay)
    return mask, relay, (mask & (15 << other)) != 0


@triton.jit(do_not_specialize=["rank", "rows", "start"])
def _dispatch(
    values,
    scales,
    ids,
    pointers,
    rank,
    rows,
    FORWARD: tl.constexpr,
    SLOTS: tl.constexpr = 48,
    start=0,
    relay_values=None,
    relay_scales=None,
    relay_ids=None,
):
    i = tl.program_id(0)
    if relay_ids is not None:
        # Per input row, five direct destinations in the second stripe
        # interleaved with twelve possible relay destinations in the first.
        # The second stripe has the extra row for odd sizes.
        lane = i % 17
        bundle = i // 17
        forward = lane >= 5
        i = tl.where(forward, bundle * 12 + lane - 5, bundle * 5 + lane)
    else:
        forward = FORWARD

    if forward:
        n = i // 12
        if relay_ids is not None:
            if n >= start:
                return
            values = relay_values
            scales = relay_scales
            ids = relay_ids
        else:
            n += start
        # Four sources on the opposite switch, three local neighbours each.
        src = ((rank ^ 4) & 4) | ((i // 3) & 3)
        key = src * rows + n
        dst = (rank & 4) | ((rank + i % 3 + 1) & 3)
        mask, relay, _ = _destinations(ids, key, src, SLOTS)
        active = (relay == rank) & ((mask & (1 << dst)) != 0)
    else:
        n = start + i // 5
        src = rank
        key = n
        mask, relay, remote = _destinations(ids, key, src, SLOTS)
        dst = tl.where(i % 5 == 0, relay, (rank & 4) | ((rank + i % 5) & 3))
        active = tl.where(i % 5 == 0, remote, (mask & (1 << dst)) != 0)
    if active:
        base = tl.load(pointers + dst)
        ptr = tl.multiple_of(base.to(tl.pointer_type(tl.int32)), 16)
        col = tl.arange(0, 1024)
        group = tl.arange(0, 64)
        x = tl.load(values + key * 640 + col, col < 640, 0)
        s = tl.load(scales + key * 40 + group, group < 40, 0)
        row = src * rows + n
        tl.store(ptr + row * 640 + col, x, col < 640)
        tl.store(ptr + 8 * rows * 640 + row * 40 + group, s, group < 40)


class _LocalRegion:
    """Borrow the local cudaMalloc region. Its lifetime belongs to the peer."""

    def __init__(self, address: int, size: int):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "strides": None,
            "data": (address, False),
            "version": 2,
        }


class DispatchRelayCombine(RelayCombine):
    @staticmethod
    def buffer_size(rows: int) -> int:
        # The first combine stores may precede other ranks' last input reads.
        # Keep dispatch distinct from both combine banks and relay scratch.
        return RelayCombine.buffer_size(rows) + 8 * rows * _BYTES

    def __init__(self, rank: int, capacity: int, cpu_group, device: torch.device):
        super().__init__(rank, capacity, cpu_group, device)
        offset = RelayCombine.buffer_size(capacity)
        self.dispatch_pointers = self.pointers + offset
        address = self.memory.local_ptr + offset
        self.region = torch.as_tensor(
            _LocalRegion(address, 8 * capacity * _BYTES), device=device
        )
        assert self.region.data_ptr() == address and self.region.dtype == torch.uint8

    def dispatch(
        self,
        x: torch.Tensor,
        scales: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        comm,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = x.shape[0]
        assert 0 < m <= self.capacity and not comm.disabled
        assert x.shape == (m, 2560) and x.dtype == torch.uint8
        assert scales.shape == (m, 40) and scales.dtype == torch.int32
        assert x.is_contiguous() and scales.is_contiguous()
        assert ids.shape == weights.shape == (m, 6)
        assert ids.dtype in (torch.int32, torch.int64)
        ids = ids.contiguous()
        weights = weights.contiguous()
        split = 8 * m * 2560
        data = self.region[:split].view(8 * m, 2560)
        sc = self.region[split : 8 * m * _BYTES].view(torch.int32).view(8 * m, 40)
        all_ids = ids.new_empty((8 * m, 6))
        all_weights = weights.new_empty((8 * m, 6))
        # Independent of the local token distribution. Use two stripes
        # once each has at least 256 rows (two warps per SM per target).
        split = m // 2 if m >= 512 else 0
        _dispatch[(5 * (split or m),)](
            x.view(torch.int32),
            scales,
            ids,
            self.dispatch_pointers,
            self.rank,
            m,
            False,
            self.slots,
            num_warps=1,
        )
        if split:
            # Publish the first stripe and its routes. Relay reads are
            # confined to [0, split), so the second stripe can be sent at
            # the same time. The weight gather publishes that stripe.
            comm.all_gather(all_ids, ids)
            _dispatch[(17 * (m - split),)](
                x.view(torch.int32),
                scales,
                ids,
                self.dispatch_pointers,
                self.rank,
                m,
                False,
                self.slots,
                split,
                data.view(torch.int32),
                sc,
                all_ids,
                num_warps=1,
            )
            comm.all_gather(all_weights, weights)
        else:
            comm.group_start()
            try:
                comm.all_gather(all_weights, weights)
                comm.all_gather(all_ids, ids)
            finally:
                comm.group_end()
        _dispatch[(12 * (m - split),)](
            data.view(torch.int32),
            sc,
            all_ids,
            self.dispatch_pointers,
            self.rank,
            m,
            True,
            self.slots,
            split,
            num_warps=1,
        )
        if comm.all_reduce(self.token, self.token) is None:
            raise RuntimeError("Missing PCP dispatch visibility barrier")
        # Humming consumes the local rows before combine's first fence. That
        # fence retires all input reads before any rank can dispatch again.
        return data, sc, all_weights, all_ids
