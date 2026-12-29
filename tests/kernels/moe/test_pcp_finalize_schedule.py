# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as pf
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)


@pytest.fixture
def producer(monkeypatch):
    cfg = SimpleNamespace(
        is_dsv41_full_prefill_pcp_mooncake=True,
        parallel_config=SimpleNamespace(
            enable_eplb=True, eplb_config=SimpleNamespace(use_async=False)
        ),
    )
    monkeypatch.setenv("VLLM_DSV41_PCP_AGRS_OVERLAP_FINALIZE", "1")
    monkeypatch.setattr(pf, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(pf, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    return cfg


@pytest.mark.parametrize(
    "case,enabled",
    [
        ("sync-eplb", True),
        ("eplb-off", True),
        ("async-eplb", False),
        ("not-producer", False),
        ("disabled", False),
        ("not-cuda", False),
        ("no-config", False),
    ],
)
def test_finalize_only_capability(case, enabled, producer, monkeypatch):
    if case == "eplb-off":
        producer.parallel_config.enable_eplb = False
        producer.parallel_config.eplb_config.use_async = True
    elif case == "async-eplb":
        producer.parallel_config.eplb_config.use_async = True
    elif case == "not-producer":
        producer.is_dsv41_full_prefill_pcp_mooncake = False
    elif case == "disabled":
        monkeypatch.delenv("VLLM_DSV41_PCP_AGRS_OVERLAP_FINALIZE")
    elif case == "not-cuda":
        monkeypatch.setattr(pf.current_platform, "is_cuda", lambda: False)
    elif case == "no-config":
        monkeypatch.setattr(pf, "get_current_vllm_config_or_none", lambda: None)
    op = pf.MoEPrepareAndFinalizeNaiveDPEPModular()
    assert not op.supports_async()
    assert op.supports_async_finalize() is enabled


@pytest.mark.parametrize(
    "case,expected",
    [
        ("overlap", ["fork", "combine", "shared", "join"]),
        ("alias", ["shared", "combine"]),
        ("no-shared", ["combine"]),
        ("combine-error", ["fork", "combine", "join"]),
        ("shared-error", ["fork", "combine", "shared", "join"]),
    ],
)
def test_finalize_stream_order(case, expected, producer, monkeypatch):
    calls = []
    compute, comm = Mock(), Mock()

    def fork(other):
        assert other is compute
        calls.append("fork")

    def join(other):
        assert other is comm
        calls.append("join")

    comm.wait_stream.side_effect = fork
    compute.wait_stream.side_effect = join
    monkeypatch.setattr(pf, "current_stream", lambda: compute)
    monkeypatch.setattr(pf, "_pcp_combine_stream", lambda device, priority: comm)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    def combine(src, dst, **kwargs):
        calls.append("combine")
        dst.copy_(src)
        if case == "combine-error":
            raise RuntimeError(case)

    def shared(src, order):
        assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        assert torch.all(src == 1)
        calls.append("shared")
        if case == "shared-error":
            raise RuntimeError(case)

    monkeypatch.setattr(
        pf, "get_ep_group", lambda: SimpleNamespace(combine_into_output=combine)
    )
    op = pf.MoEPrepareAndFinalizeNaiveDPEPModular()
    experts = Mock()
    experts.moe_config.moe_parallel_config = None
    experts.finalize_weight_and_reduce_impl.return_value = TopKWeightAndReduceNoOP()
    kernel = mk.FusedMoEKernelModularImpl(op, experts)
    hidden = torch.ones(2, 4)
    output = hidden.view_as(hidden) if case == "alias" else torch.empty_like(hidden)
    fused_out = torch.full_like(hidden, 3)
    ctx = (
        pytest.raises(RuntimeError, match=case)
        if case.endswith("-error")
        else nullcontext()
    )
    with ctx:
        result = kernel._finalize(
            output,
            fused_out,
            hidden,
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int32),
            False,
            None if case == "no-shared" else shared,
            hidden,
        )
        assert result is output
        torch.testing.assert_close(result, fused_out)
    assert calls == expected
