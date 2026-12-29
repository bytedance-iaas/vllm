# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that each active expert sees its exact prequantized activation."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_dispatch import (
    _BYTES,
    _dispatch,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The PCP8 relay uses SM120 peer buffers",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [48, 49, 50, 63])
def test_dispatch_local_remote_and_empty(dtype: torch.dtype, width: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261218)
    inbox = torch.empty((8, 8 * 513 * _BYTES), dtype=torch.uint8, device=device)
    ptr = torch.tensor([p.data_ptr() for p in inbox], device=device, dtype=torch.int64)
    for m in (135, 1, 44, 97, 511, 512, 513):
        split = m // 2 if m >= 512 else 0
        rows = 8 * m
        ids = torch.randint(
            0, width * 8, (rows, 6), device=device, generator=gen, dtype=dtype
        )
        ids[::9] = -1
        ids[1::9] %= width
        ids[2::9] = 8 * width - 3
        ids[3::9] = torch.tensor(
            [0, 1, 3, 4 * width, 5 * width + 16, 8 * width - 1], device=device
        )
        ids[4::9, :4] = -1
        x = torch.randint(
            0, 2**31, (rows, 640), device=device, dtype=torch.int32, generator=gen
        )
        scales = torch.randint(
            0, 2**31, (rows, 40), device=device, dtype=torch.int32, generator=gen
        )
        inbox.fill_(255)
        for rank in range(8):
            local = slice(m * rank, m * (rank + 1))
            _dispatch[((split or m) * 5,)](
                x[local],
                scales[local],
                ids[local],
                ptr,
                rank,
                m,
                False,
                width,
                num_warps=1,
            )
        data = inbox[:, : rows * 2560].view(torch.int32).view(8, rows, 640)
        sc = inbox[:, rows * 2560 : rows * _BYTES].view(torch.int32).view(8, rows, 40)
        if split:
            for rank in range(8):
                local = slice(m * rank, m * (rank + 1))
                _dispatch[(17 * (m - split),)](
                    x[local],
                    scales[local],
                    ids[local],
                    ptr,
                    rank,
                    m,
                    False,
                    width,
                    split,
                    data[rank],
                    sc[rank],
                    ids,
                    num_warps=1,
                )
        for rank in range(8):
            _dispatch[(12 * (m - split),)](
                data[rank], sc[rank], ids, ptr, rank, m, True, width, split, num_warps=1
            )
        for rank in range(8):
            active = ((ids // width) == rank).any(dim=1)
            assert torch.equal(data[rank, active], x[active])
            assert torch.equal(sc[rank, active], scales[active])
            assert torch.all(data[rank, ~active] == -1)
            assert torch.all(sc[rank, ~active] == -1)
        assert torch.all(inbox[:, rows * _BYTES :] == 255)
