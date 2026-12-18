# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The packed permutation must preserve raw MX bytes and all valid routes."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    moe_permute,
    moe_permute_mxfp4,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The packed Humming PCP path targets SM120",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mxfp4_scatter(dtype: torch.dtype) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(4999)
    scratch = MoEPermuteScratch(num_experts=384, num_local_experts=48, device=device)
    mapping = torch.full((384,), -1, dtype=torch.int32, device=device)
    mapping[144:192] = torch.arange(48, device=device)
    for n in (1, 37, 3073, 128, 7):
        x = torch.randint(
            0, 256, (n, 2560), dtype=torch.uint8, generator=gen, device=device
        )
        scales = torch.randint(
            0, 256, (n, 160), dtype=torch.uint8, generator=gen, device=device
        ).view(torch.int32)
        ids = torch.randint(0, 384, (n, 6), dtype=dtype, device=device, generator=gen)
        ids[::11] = -1
        ids[1::5] = torch.arange(144, 150, device=device)
        if n == 7:
            ids[:] = 0
        y = x.new_empty((n * 6, 2560))
        ref = moe_permute(x, scales, ids, 384, 48, mapping, y, scratch)
        valid = int(ref[2][-1])
        assert valid == int(((ids >= 144) & (ids < 192)).sum())
        expected = [t.clone() for t in ref[:4]]
        y.fill_(255)
        values, exponents, offsets, inverse = moe_permute_mxfp4(
            x, scales, ids, mapping, y, scratch
        )
        assert torch.equal(offsets, expected[2])
        assert torch.equal(inverse, expected[3])
        assert torch.equal(values[:valid], expected[0][:valid])
        assert torch.equal(exponents[:valid], expected[1][:valid])
        assert torch.all(values[valid:] == 255)
