# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual PCP combine streams without starting a process group."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as pf
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_combine import (
    PeerLayout,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    DeferredUnpermute,
    TopKWeightAndReduceNoOP,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="CUDA streams"
            ),
        ),
    ],
)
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
def test_pcp_priority_combine(rows, deferred, enabled, priority, device, monkeypatch):
    seen = []

    if device == "cpu":

        def stream(device, priority):
            seen.append(priority)
            return Mock()

        monkeypatch.setattr(pf, "current_stream", Mock)
        monkeypatch.setattr(pf, "_pcp_combine_stream", stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    def finalize(out, value, *args):
        if device == "cuda":
            seen.append(torch.cuda.current_stream().priority)
        torch.add(value, 7, out=out)

    impl = MoEPrepareAndFinalizeNaiveDPEPModular()
    impl._pcp_overlap_finalize = True
    impl._peer_layout = PeerLayout(2048, 48, relay=True, fuse=True, priority=enabled)
    monkeypatch.setattr(impl, "finalize", finalize)
    reduction = DeferredUnpermute() if deferred else TopKWeightAndReduceNoOP()
    x = torch.arange(rows, device=device)
    out = torch.empty_like(x)
    join = MoEPrepareAndFinalizeNaiveDPEPModular.finalize_async(
        impl, out, x, x, x, False, reduction
    )
    join()
    assert seen == [priority]
    torch.testing.assert_close(out, x + 7)
