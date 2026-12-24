# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-local load estimates for synchronous PCP8 replica routing."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _count_pcp_routes(
    ids,
    copies,
    counts,
    unpadded,
    num_ids,
    TOP_K: tl.constexpr,
    LOGICAL: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        # One extra element per redundant slot is sufficient for a compact,
        # deterministic list of replicated experts in logical order.
        logical = tl.arange(0, EXPERT_BLOCK)
        degree = tl.load(copies + logical, logical < LOGICAL, 1)
        replicated = ((degree > 1) & (degree <= 8)).to(tl.int32)
        offsets = tl.cumsum(replicated, axis=0)
        tl.store(counts + LOGICAL + offsets, logical, replicated != 0)
        tl.store(counts + LOGICAL, tl.sum(replicated, axis=0))
    else:
        offset = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
        if unpadded is not None:
            num_ids = tl.minimum(num_ids, tl.load(unpadded) * TOP_K)
        expert = tl.load(ids + offset, offset < num_ids, -1)
        valid = (expert >= 0) & (expert < LOGICAL)
        tl.atomic_add(counts + expert, 1, mask=valid, sem="relaxed")


@triton.jit
def _plan_pcp_replicas(
    counts,
    layout,
    physical_ids,
    copies,
    cdf,
    LOGICAL: tl.constexpr,
    STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
    SLOT_BLOCK: tl.constexpr,
):
    # Start from uniform splitting. Each source estimates its own contribution
    # to each destination without exchanging histograms across PCP ranks.
    ranks = tl.arange(0, 8)
    columns = tl.arange(0, SLOT_BLOCK)
    slots = ranks[:, None] * SLOTS + columns[None, :]
    logical = tl.load(layout + slots, columns[None, :] < SLOTS, 0).to(tl.int32)
    n = tl.load(counts + logical, columns[None, :] < SLOTS, 0)
    degree = tl.load(copies + logical).to(tl.float32)
    load = tl.sum(n.to(tl.float32) / degree, axis=1)
    num_replicated = tl.load(counts + LOGICAL)
    for i in range(num_replicated):
        expert = tl.load(counts + LOGICAL + 1 + i)
        rows = tl.load(counts + expert).to(tl.float32)
        num = tl.load(copies + expert).to(tl.int32)
        slot = tl.load(physical_ids + expert * STRIDE + ranks, ranks < num, 0)
        peers = slot.to(tl.int32) // SLOTS
        owns = (peers[:, None] == ranks[None, :]) & (ranks[:, None] < num)
        multiplicity = tl.sum(owns.to(tl.int32), axis=0)
        active = multiplicity > 0
        # Shift this expert's share towards less loaded peers, project to
        # nonnegative shares and renormalize. Retain equal shares if two
        # copies are co-located. Only the next expert sees this update.
        mean = tl.sum(tl.where(active, load, 0.0), axis=0) / num
        baseline = rows / num
        desired = tl.where(active, tl.maximum(0.0, baseline + mean - load), 0.0)
        scale = rows / tl.maximum(1e-6, tl.sum(desired, axis=0))
        colocated = tl.max(multiplicity, axis=0) > 1
        share = tl.where(colocated, baseline, desired * scale)
        load += tl.where(active, share - baseline, 0.0)
        ordered = tl.sum(tl.where(owns, share[None, :], 0.0), axis=1)
        cuts = tl.cumsum(ordered, axis=0) / tl.maximum(1.0, rows)
        tl.store(cdf + expert * 8 + ranks, cuts, ranks < num)


def pcp_replica_cdf(
    ids: torch.Tensor,
    layout: torch.Tensor,
    physical_ids: torch.Tensor,
    copies: torch.Tensor,
    unpadded: torch.Tensor | None,
) -> torch.Tensor | None:
    logical = copies.numel()
    physical = layout.numel()
    # Amortize planning when the expected destination work reaches one
    # 128-row grouped-GEMM tile per physical slot. Bound the one-warp scan.
    if (
        physical % 8
        or physical > 512
        or not 0 < physical - logical <= 32
        or ids.numel() * 8 < 128 * physical
    ):
        return None
    counts = torch.zeros(physical + 1, device=ids.device, dtype=torch.int32)
    cdf = torch.empty((logical, 8), device=ids.device, dtype=torch.float32)
    _count_pcp_routes[(1 + triton.cdiv(ids.numel(), 256),)](
        ids,
        copies,
        counts,
        unpadded,
        ids.numel(),
        ids.size(-1),
        logical,
        triton.next_power_of_2(logical),
        256,
    )
    _plan_pcp_replicas[(1,)](
        counts,
        layout,
        physical_ids,
        copies,
        cdf,
        logical,
        physical_ids.size(1),
        physical // 8,
        triton.next_power_of_2(physical // 8),
        num_warps=1,
    )
    return cdf
