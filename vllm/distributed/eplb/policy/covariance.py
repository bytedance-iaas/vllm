# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spread experts that are busy in the same steps across EP ranks."""

import math

import numpy as np
import torch
import torch.distributed as dist

from vllm.logger import init_logger

from .default import DefaultEplbPolicy

logger = init_logger(__name__)


def _load_gram(
    window: torch.Tensor, num_gpus: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode step-weighted rank variance in one Gram matrix per layer.

    Use actual routed rows as cost. Normalizing each step prevents one
    large prefill from dominating the estimate quadratically.
    """
    cost = window.float()
    step_tot = cost.sum(dim=-1)
    layer_tot = step_tot.sum(dim=0)
    active_steps = (step_tot > 0).sum(dim=0).clamp_min_(1)
    cost.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    features = cost.transpose(0, 1).contiguous()
    gram = torch.bmm(features.transpose(1, 2), features)
    gram.mul_((num_gpus**2 / layer_tot.clamp_min(1.0))[:, None, None])
    return (gram + gram.transpose(1, 2)).mul_(0.5), active_steps


def _solve_layer(
    gram: np.ndarray,
    old: np.ndarray,
    num_ranks: int,
    active_steps: int,
) -> np.ndarray:
    num_experts = len(old)
    rank = np.empty(num_experts, dtype=np.int64)
    rank[old] = np.arange(num_experts) // (num_experts // num_ranks)

    off_diag = gram.astype(np.float32)
    np.fill_diagonal(off_diag, 0.0)
    cost = np.empty((num_experts, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        cost[:, r] = off_diag[:, rank == r].sum(axis=1)

    # A pair's cost delta contributes 2 / num_ranks times as much to variance.
    swap_thresh = 2.0 / (num_experts * math.sqrt(active_steps))
    threshold = min(-0.5 * num_ranks * swap_thresh, -1e-7)
    # Keep Numba out of startup for policies that never swap experts.
    from .covariance_swap import swap_experts

    best = swap_experts(off_diag, cost, rank.copy(), num_experts // 2, threshold)
    if np.array_equal(best, rank):
        return old
    moved = best != rank

    # Leave stationary experts in their slots and fill vacancies in logical ID order.
    incoming = np.flatnonzero(moved)
    order = np.argsort(best[incoming], kind="stable")
    out = old.copy()
    out[moved[old]] = incoming[order]
    return out


def _spread_replicas(layout: np.ndarray, load: np.ndarray, num_ranks: int) -> None:
    """Separate collocated copies if the maximum mean rank load won't rise.

    Adapted from the post-packing pass in vLLM PR #74066. Here the input
    already has physical slot order, so a swap needs no packing metadata.
    """
    slots = layout.size // num_ranks
    rank = np.arange(layout.size) // slots
    holds = np.zeros((num_ranks, load.size), dtype=np.int64)
    np.add.at(holds, (rank, layout), 1)
    if holds.max() <= 1:
        return
    cost = (load / holds.sum(axis=0))[layout]
    totals = cost.reshape(num_ranks, slots).sum(axis=1)
    limit = totals.max()
    for i in np.argsort(-cost, kind="stable"):
        a, x = rank[i], layout[i]
        if holds[a, x] < 2:
            continue
        delta = cost - cost[i]
        allowed = (
            (holds[a, layout] == 0)
            & (holds[rank, x] == 0)
            & (totals[a] + delta <= limit)
            & (totals[rank] - delta <= limit)
        )
        if not allowed.any():
            continue
        j = np.where(allowed, np.abs(delta), np.inf).argmin()
        b, y = rank[j], layout[j]
        totals[a] += delta[j]
        totals[b] -= delta[j]
        holds[a, x] -= 1
        holds[b, y] -= 1
        holds[a, y] += 1
        holds[b, x] += 1
        layout[i], layout[j] = y, x
        cost[i], cost[j] = cost[j], cost[i]


def _solve_replicated_layer(
    gram: np.ndarray, old: np.ndarray, num_ranks: int, active_steps: int
) -> np.ndarray:
    """Allocate replicas by reduction in expected squared per-copy cost."""
    n = len(gram)
    mass = gram.diagonal()
    if not mass.any():
        return old
    present = np.bincount(old, minlength=n)
    copies = np.ones(n, dtype=np.int64)
    missing = []
    for _ in range(len(old) - n):
        # Splitting each step's load over c copies contributes G_ii / c.
        # Adding one more copy therefore saves G_ii / (c * (c+1)).
        benefit = mass / (copies * (copies + 1))
        chosen = np.where(copies < num_ranks, benefit, -1.0).argmax()
        copies[chosen] += 1
        if copies[chosen] > present[chosen]:
            missing.append(chosen)

    # Reuse existing replicas. Only replace copies above the new allocation.
    labels = old.copy()
    if missing:
        order = np.argsort(old, kind="stable")
        starts = np.repeat(present.cumsum() - present, present)
        excess = np.arange(len(old)) - starts >= copies[old[order]]
        labels[np.sort(order[excess])] = missing
    scaled = gram / np.outer(copies, copies)
    physical = scaled[np.ix_(labels, labels)].astype(np.float32)
    order = _solve_layer(physical, np.arange(len(old)), num_ranks, active_steps)
    result = labels[order]
    # The row sums of the normalized Gram are proportional to routed totals.
    _spread_replicas(result, gram.sum(axis=1, dtype=np.float64), num_ranks)
    return result


class CovarianceEplbPolicy(DefaultEplbPolicy):
    """Plan once on the EP coordinator and keep the default totals fallback."""

    @staticmethod
    def plan_window(
        window: torch.Tensor,
        old: torch.Tensor,
        group: dist.ProcessGroup,
        num_logical: int | None = None,
    ) -> torch.Tensor | None:
        """Plan from synchronous physical counts, preserving the live window.

        Each logical expert must own at least one slot. The coordinator
        publishes either a full placement or a negative sentinel before
        any rank starts transferring weights.
        """
        num_ranks = group.size()
        if num_logical is None:
            num_logical = old.size(-1)
        if not 0 < num_logical <= old.size(-1) <= num_logical * num_ranks:
            return None
        root = dist.get_global_rank(group, 0)
        counts = window.to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
        dist.reduce(counts, dst=root, group=group)
        result = torch.full(old.shape, -1, dtype=old.dtype, device="cpu")
        if group.rank() == 0:
            try:
                index = old.long()
                present = counts.new_zeros((len(old), num_logical))
                present.scatter_add_(1, index, torch.ones_like(old, dtype=counts.dtype))
                if (present > 0).all():
                    logical = counts.new_zeros((*counts.shape[:-1], num_logical))
                    logical.scatter_add_(
                        2, index.unsqueeze(0).expand_as(counts), counts
                    )
                    gram, steps = _load_gram(logical, num_ranks)
                    replicated = old.size(-1) > num_logical
                    solve = _solve_replicated_layer if replicated else _solve_layer
                    for layer, matrix in enumerate(gram.numpy()):
                        assignment = solve(
                            matrix, old[layer].numpy(), num_ranks, int(steps[layer])
                        )
                        result[layer].copy_(torch.from_numpy(assignment))
                    if replicated:
                        result.copy_(
                            torch.from_numpy(
                                DefaultEplbPolicy.preserve_intragpu_slots(
                                    result.numpy(), num_ranks, old.numpy()
                                )
                            )
                        )
                    logger.info(
                        "EPLB covariance planned %d layers, moving %d of %d slots",
                        len(old),
                        int((result != old).sum()),
                        old.numel(),
                    )
                else:
                    logger.warning(
                        "EPLB covariance missing logical experts, using default EPLB"
                    )
            except Exception:
                # Communicate failure before leaving peers waiting for a
                # placement. Use the same default policy on every rank.
                result.fill_(-1)
                logger.exception("Covariance planning failed, using default EPLB")
        dist.broadcast(result, src=root, group=group)
        return None if (result < 0).any() else result
