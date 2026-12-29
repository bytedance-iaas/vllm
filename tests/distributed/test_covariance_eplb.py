# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from itertools import combinations

import numpy as np
import pytest
import torch
import torch.distributed as dist

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.policy import EPLB_POLICIES
from vllm.distributed.eplb.policy.covariance import (
    CovarianceEplbPolicy,
    _load_gram,
    _solve_layer,
    _solve_replicated_layer,
    _spread_replicas,
)
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy


def _placement_variance(gram: np.ndarray, rank: np.ndarray, num_ranks: int) -> float:
    same_rank = rank[:, None] == rank[None, :]
    total_sq = float(gram[same_rank].sum())
    mean_sq = float(gram.sum()) / (num_ranks * num_ranks)
    return max(total_sq / num_ranks - mean_sq, 0.0)


def test_gram_matches_exact_step_variance():
    win = torch.randint(0, 25, (48, 3, 16), generator=torch.Generator().manual_seed(0))
    win[0] = 0
    gram, steps = _load_gram(win, 4)
    assert steps.tolist() == [47] * 3

    cost = win.float()
    rank_cost = cost.unflatten(-1, (4, 4)).sum(-1)
    total = rank_cost.sum(-1)
    relative = 4 * rank_cost / total.clamp_min(1).unsqueeze(-1)
    variance = (relative - 1).square().mean(-1)
    expected = (variance * total).sum(0) / total.sum(0)
    for matrix, value in zip(gram.numpy(), expected):
        assert _placement_variance(matrix, np.arange(16) // 4, 4) == pytest.approx(
            value.item(), abs=1e-5
        )


def test_covariance_swaps_match_exhaustive_search_with_ties():
    """Cached rank pairs must preserve row-major tie breaking and unmoved slots."""
    ranks, experts = 6, 24
    rng = np.random.default_rng(17)
    features = rng.integers(0, 3, (experts, 6))
    gram = features @ features.T
    old = rng.permutation(experts)
    expected = old.argsort() // (experts // ranks)
    steps = 64
    min_gain = max(2.0 / (experts * math.sqrt(steps)), 2e-7 / ranks)
    for _ in range(experts // 2):
        best = _placement_variance(gram, expected, ranks) - min_gain
        pair = None
        for i, j in combinations(range(experts), 2):
            candidate = expected.copy()
            candidate[i], candidate[j] = candidate[j], candidate[i]
            value = _placement_variance(gram, candidate, ranks)
            if value < best:
                best, pair = value, (i, j)
        if pair is None:
            break
        i, j = pair
        expected[i], expected[j] = expected[j], expected[i]
    slots = DefaultEplbPolicy.preserve_intragpu_slots(
        np.argsort(expected, kind="stable")[None], ranks, old[None]
    )
    new = _solve_layer(gram, old, ranks, steps)
    np.testing.assert_array_equal(new, slots[0])

    # Exact sampling-threshold boundary: delta_v == 0.25 holds at N=4 and swaps at N=9.
    vec = np.array([0.75, 0.75, 0.25, 0.25], dtype=np.float32)
    boundary_gram = np.outer(vec, vec)
    initial = np.arange(4, dtype=np.int64)
    np.testing.assert_array_equal(_solve_layer(boundary_gram, initial, 2, 4), initial)
    np.testing.assert_array_equal(
        _solve_layer(boundary_gram, initial, 2, 9), np.array([2, 1, 0, 3])
    )


def test_covariance_replicas():
    # Expert 3 is busiest, followed by expert 2. The two initial extra
    # copies belong to experts 0 and 1.
    old = np.array([0, 1, 2, 3, 0, 1])
    gram = np.diag([0.1, 0.2, 1.0, 2.0]).astype(np.float32)
    plan = _solve_replicated_layer(gram, old, 2, 32)
    np.testing.assert_array_equal(np.bincount(plan), [1, 1, 2, 2])
    np.testing.assert_array_equal(old, [0, 1, 2, 3, 0, 1])
    np.testing.assert_array_equal(_solve_replicated_layer(gram * 0, old, 2, 1), old)
    for rank in plan.reshape(2, -1):
        assert 3 in rank and 2 in rank


def test_spread_replicas_keeps_peak_and_counts():
    layout = np.array([0, 0, 1, 2, 3, 3])
    _spread_replicas(layout, np.array([4.0, 1.0, 1.0, 4.0]), 2)
    np.testing.assert_array_equal(np.bincount(layout), [2, 1, 1, 2])
    for rank in layout.reshape(2, -1):
        assert 0 in rank and 3 in rank
    no_room = np.array([0, 0, 1, 2])
    _spread_replicas(no_room, np.array([4.0, 3.0, 1.0]), 2)
    np.testing.assert_array_equal(no_room, [0, 0, 1, 2])


@pytest.mark.parametrize("extra", [8, 16, 32])
def test_covariance_repeated_replicas(extra: int):
    rng = np.random.default_rng(14)
    n = 64
    old = np.arange(n + extra) % n
    for step in range(5):
        features = rng.random((n, 12), dtype=np.float32)
        features[step] *= 20
        before = old.copy()
        plan = _solve_replicated_layer(features @ features.T, old, 8, 12)
        np.testing.assert_array_equal(old, before)
        assert len(plan) == n + extra
        counts = np.bincount(plan)
        assert len(counts) == n and counts.min() > 0 and counts.max() <= 8
        assert counts[step] > 1
        old = plan


def test_covariance_config():
    cfg = EPLBConfig(policy="covariance", use_async=False)
    assert cfg.policy is not None
    assert EPLB_POLICIES[cfg.policy] is CovarianceEplbPolicy
    assert EPLBConfig().policy is None
    with pytest.raises(ValueError, match="Async EPLB"):
        EPLBConfig(policy="covariance", use_async=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA workspace")
def test_sync_pcp_expert_workspace():
    from vllm.config.parallel import ParallelConfig
    from vllm.distributed.eplb.eplb_state import (
        _allocate_expert_buffer,
        _expert_workspace,
    )
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        reset_workspace_manager,
    )

    device = torch.device("cuda", torch.accelerator.current_device_index())
    config = ParallelConfig(
        prefill_context_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            policy="covariance", communicator="pynccl", use_async=False
        ),
    )
    weights = [
        torch.zeros((3, 13), device=device, dtype=torch.uint8),
        torch.ones((3, 5), device=device, dtype=torch.float32),
    ]
    init_workspace_manager(device)
    try:
        manager = current_workspace_manager()
        assert not _allocate_expert_buffer(config, weights)
        first = _expert_workspace(weights)
        # Keep the old lease alive to force growth to a distinct address.
        (large,) = manager.get_simultaneous(((8192,), torch.uint8))
        manager.lock()
        current = _expert_workspace(weights)
        assert first[0].data_ptr() != current[0].data_ptr() == large.data_ptr()
        for src, dst in zip(weights, current):
            assert dst.data_ptr() % 256 == 0
            assert (dst.shape, dst.dtype, dst.device) == (src.shape, src.dtype, device)
            dst.copy_(src)
        for src, dst in zip(weights, current):
            torch.testing.assert_close(src, dst)
        # A late registration cannot claim space after graph addresses freeze.
        independent = _allocate_expert_buffer(config, weights)
        assert independent[0].data_ptr() != large.data_ptr()
        manager.unlock()
        config.eplb_config.communicator = "nixl"
        assert _allocate_expert_buffer(config, weights)
        config.eplb_config.communicator = "pynccl"
        config.enable_dbo = True
        assert _allocate_expert_buffer(config, weights)
        config.enable_dbo = False
        assert _allocate_expert_buffer(config, [weights[0].t()])
        config.prefill_context_parallel_size = 1
        assert _allocate_expert_buffer(config, weights)
    finally:
        reset_workspace_manager()


def _test_collective(rank: int, init_method: str):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        # The totals are identical for all four experts. Each rank sees
        # only one of the two experts that activate in the same step.
        old = torch.tensor([[2, 0, 1, 3], [3, 0, 1, 2]])
        window = torch.zeros((16, 2, 4), dtype=torch.int32)
        window[:8, 0, rank] = 64
        window[8:, 0, 2 + rank] = 64
        original = window.clone()
        initial = old.clone()
        plan = CovarianceEplbPolicy.plan_window(window, old, group)
        assert plan is not None
        assert torch.equal(window, original)
        assert torch.equal(old, initial)
        assert torch.equal(plan[1], old[1])
        assert torch.equal(plan[0].sort().values, torch.arange(4))
        assert set(plan[0, :2].tolist()) not in ({0, 2}, {1, 3})
        peer = torch.empty_like(plan)
        dist.broadcast(peer.copy_(plan), src=0)
        assert torch.equal(plan, peer)
        # A transition with a missing or duplicate logical expert is
        # ineligible. All ranks must fall back together, even if only
        # the planner observes the error.
        if rank == 0:
            old[0, 1] = old[0, 0]
        assert CovarianceEplbPolicy.plan_window(window, old, group) is None
        # Each rank reports a distinct slot of expert 1. Only their sum
        # makes it busier than expert 0. The empty second layer stays put.
        prev = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 1, 2, 0, 3, 0]])
        counts = torch.zeros((16, 2, 6), dtype=torch.int32)
        counts[:, 0, 1 + 4 * rank] = 64
        if rank == 0:
            counts[:, 0, 0] = 72
            counts[:, 0, 2] = 82
        proposal = CovarianceEplbPolicy.plan_window(counts, prev, group, 4)
        assert proposal is not None
        assert torch.equal(proposal[1], prev[1])
        assert torch.equal(proposal[0].bincount(), torch.tensor([1, 2, 2, 1]))
        other = proposal.clone()
        dist.broadcast(other, src=0)
        assert torch.equal(proposal, other)
    finally:
        dist.destroy_process_group()


def test_covariance_shared_decision(tmp_path):
    torch.multiprocessing.spawn(
        _test_collective, args=((tmp_path / "group").as_uri(),), nprocs=2
    )
