# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual PCP combine streams without starting a process group."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.modular_kernel import DeferredUnpermute
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA streams")
@pytest.mark.parametrize(
    "rows,deferred,enabled,priority",
    [
        (511, True, True, 0),
        (512, True, True, -1),
        (2048, True, True, -1),
        (2049, True, True, 0),
        (1024, False, True, 0),
        (1024, True, False, 0),
    ],
)
def test_pcp_priority_combine(rows, deferred, enabled, priority):
    seen = []

    def finalize(out, value, *args):
        seen.append(torch.cuda.current_stream().priority)
        torch.add(value, 7, out=out)

    impl = SimpleNamespace(
        _pcp_overlap_finalize=True,
        _pcp_priority_combine=enabled,
        pcp_peer_capacity=2048,
        finalize=finalize,
    )
    reduction = DeferredUnpermute() if deferred else TopKWeightAndReduceNoOP()
    x = torch.arange(rows, device="cuda")
    out = torch.empty_like(x)
    join = MoEPrepareAndFinalizeNaiveDPEPModular.finalize_async(
        impl, out, x, x, x, False, reduction
    )
    join()
    assert seen == [priority]
    torch.testing.assert_close(out, x + 7)
