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


class CovarianceEplbPolicy(DefaultEplbPolicy):
    """Plan once on the EP coordinator and keep the default totals fallback."""

    @staticmethod
    def plan_window(
        window: torch.Tensor,
        old: torch.Tensor,
        group: dist.ProcessGroup,
    ) -> torch.Tensor | None:
        """Plan from synchronous physical counts, preserving the live window.

        Each logical expert must have exactly one slot. The coordinator
        publishes either a full placement or a negative sentinel before
        any rank starts transferring weights.
        """
        num_ranks = group.size()
        root = dist.get_global_rank(group, 0)
        counts = window.to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
        dist.reduce(counts, dst=root, group=group)
        result = torch.full(old.shape, -1, dtype=old.dtype, device="cpu")
        if group.rank() == 0:
            try:
                order = old.argsort(dim=-1)
                ids = torch.arange(old.size(-1), device=old.device).expand_as(old)
                if torch.equal(old.gather(1, order), ids):
                    logical = counts.gather(-1, order.unsqueeze(0).expand_as(counts))
                    gram, steps = _load_gram(logical, num_ranks)
                    for layer, matrix in enumerate(gram.numpy()):
                        assignment = _solve_layer(
                            matrix, old[layer].numpy(), num_ranks, int(steps[layer])
                        )
                        result[layer].copy_(torch.from_numpy(assignment))
                    logger.info(
                        "EPLB covariance planned %d layers, moving %d of %d slots",
                        len(old),
                        int((result != old).sum()),
                        old.numel(),
                    )
                else:
                    logger.warning(
                        "EPLB covariance requires unique slots, using default EPLB"
                    )
            except Exception:
                # Communicate failure before leaving peers waiting for a
                # placement. Use the same default policy on every rank.
                result.fill_(-1)
                logger.exception("Covariance planning failed, using default EPLB")
        dist.broadcast(result, src=root, group=group)
        return None if (result < 0).any() else result
