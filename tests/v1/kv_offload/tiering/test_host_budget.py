# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import os
from multiprocessing.connection import Connection

import pytest

from vllm.v1.kv_offload.tiering.host_budget import HostByteBudget, RankByteBudget


def test_speculative_leases_leave_capacity_for_foreground(tmp_path):
    for budget in (HostByteBudget("reserved", 100, tmp_path), RankByteBudget(100)):
        try:
            speculative = budget.reserve(60, reserve_bytes=40)
            assert speculative is not None
            assert budget.reserve(1, reserve_bytes=40) is None
            foreground = budget.reserve(40)
            assert foreground is not None
            assert budget.reserve(1) is None
            foreground.release()
            speculative.release()
            restored = budget.reserve(100)
            assert restored is not None
            restored.release()
        finally:
            budget.close()


def _reserve_then_exit(root: str, ready: Connection) -> None:
    budget = HostByteBudget("shared", 100, root)
    assert budget.reserve(100) is not None
    ready.send(True)
    ready.close()
    os._exit(0)


def test_two_budget_instances_saturate_and_release(tmp_path):
    first = HostByteBudget("shared", 100, tmp_path)
    second = HostByteBudget("shared", 100, tmp_path)

    lease = first.reserve(60)
    assert lease is not None
    assert second.reserve(41) is None

    lease.release()
    replacement = second.reserve(41)
    assert replacement is not None

    replacement.release()
    second.close()
    first.close()


def test_stale_kernel_lease_is_reclaimed(tmp_path):
    parent, child = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.Process(
        target=_reserve_then_exit,
        args=(str(tmp_path), child),
    )
    process.start()
    child.close()
    assert parent.recv() is True
    process.join(timeout=5)
    assert process.exitcode == 0

    budget = HostByteBudget("shared", 100, tmp_path)
    lease = budget.reserve(100)
    assert lease is not None
    lease.release()
    budget.close()


def test_shared_budget_rejects_a_different_capacity(tmp_path):
    budget = HostByteBudget("shared", 100, tmp_path)
    with pytest.raises(ValueError, match="capacity cannot change"):
        HostByteBudget("shared", 101, tmp_path)
    budget.close()


def test_rank_budget_releases_each_lease_once_and_fences_shutdown():
    budget = RankByteBudget(100)
    first = budget.reserve(60)
    second = budget.reserve(40)
    assert first is not None and second is not None
    assert budget.reserve(1) is None

    first.release()
    first.release()
    assert budget.reserve(61) is None
    assert budget.reserve(60) is not None

    budget.close()
    second.release()
    assert budget.reserve(1) is None
