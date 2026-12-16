# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)


@pytest.mark.parametrize("alias", [False, True])
def test_finalize_only_overlap_keeps_aliases_and_joins_exactly_once(alias):
    calls = []
    moe = object.__new__(FusedMoEKernelModularImpl)
    moe.prepare_finalize = Mock()
    moe.prepare_finalize.supports_async.return_value = False
    moe.prepare_finalize.supports_async_finalize.return_value = True
    moe.prepare_finalize.finalize.side_effect = lambda *args: calls.append("sync")

    def launch(*args):
        calls.append("launch")
        return lambda: calls.append("join")

    moe.prepare_finalize.finalize_async.side_effect = launch
    moe.fused_experts = Mock()
    shared = Mock(side_effect=lambda *args: calls.append("shared"))
    hidden = torch.ones(1, 4)
    output = hidden.view_as(hidden) if alias else torch.empty_like(hidden)
    result = moe._finalize(
        output, hidden, hidden, torch.ones(1, 1), torch.zeros(1, 1),
        False, shared, hidden,
    )
    assert result is output
    assert calls == (["shared", "sync"] if alias else ["launch", "shared", "join"])
