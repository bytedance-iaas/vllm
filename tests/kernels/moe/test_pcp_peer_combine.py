# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_combine import (
    PeerCombine,
    _push_mx,
    _receive,
    _send,
    _unpack_mx,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The routed peer exchange targets SM120",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_routed_peer_banks(dtype: torch.dtype) -> None:
    # Emulate all eight local ranks on one device. Poison the unused stripes:
    # any unintended receive reads stale scales or signed bytes.
    capacity = 73
    size = PeerCombine.buffer_size(capacity)
    banks = torch.full((8, size), 255, dtype=torch.uint8, device="cuda")
    pointers = torch.tensor(
        [b.data_ptr() for b in banks], dtype=torch.int64, device="cuda"
    )
    for i, m in enumerate((1, 73, 57, 2, 73)):
        rows = torch.arange(8 * m, device="cuda")[:, None]
        cols = torch.arange(6, device="cuda")[None, :]
        owners = (3 * rows + cols + i) % 8
        owners[::3] = i
        owners[1::7] = -1
        ids = (owners * 48 + cols).to(dtype).contiguous()
        offset = (i % 2) * (size // 2)
        sources = []
        for rank in range(8):
            src = torch.full(
                (m * 8, 5120),
                (-1) ** i * 2**rank,
                dtype=torch.bfloat16,
                device="cuda",
            )
            src[~(owners == rank).any(1)] = 0
            src[:, :128] = 0
            src[:, 256:384] *= -2
            sources.append(src)
            _send[(m * 7,)](
                src, ids, pointers, rank, m, offset, 48, 6, 5120, 128, 8192, num_warps=8
            )
        ref = torch.stack(sources).float().sum(0).bfloat16()
        for rank in range(8):
            out = torch.empty_like(ref[:m])
            _receive[(m, 5)](
                sources[rank],
                ids,
                pointers,
                out,
                rank,
                m,
                offset,
                48,
                6,
                5120,
                128,
                1024,
                num_warps=4,
            )
            torch.testing.assert_close(
                out, ref[rank * m : (rank + 1) * m], rtol=0, atol=0
            )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The routed peer exchange targets SM120",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sparse_mxfp4_banks(dtype: torch.dtype) -> None:
    capacity = 257
    size = PeerCombine.buffer_size(capacity)
    banks = torch.full((8, size), 255, dtype=torch.uint8, device="cuda")
    pointers = torch.tensor(
        [b.data_ptr() for b in banks], dtype=torch.int64, device="cuda"
    )
    for i, m in enumerate((257, 5, 64, 257, 256)):
        rows = torch.arange(8 * m, device="cuda")[:, None]
        cols = torch.arange(6, device="cuda")[None, :]
        owners = (3 * rows + cols + i) % 8
        owners[::3] = i
        ids = (owners * 48 + cols).to(dtype)
        ids[1::7] = -1
        active = ids >= 0
        x = torch.randint(256, (8 * m, 2560), device="cuda", dtype=torch.uint8)
        scales = torch.randint(256, (8 * m, 160), device="cuda", dtype=torch.uint8)
        offset = (i % 2) * (size // 2)
        for rank in range(8):
            batch = slice(rank * m, (rank + 1) * m)
            _push_mx[(m * 8,)](
                x[batch].view(torch.int32),
                scales[batch].view(torch.int32),
                ids[batch],
                pointers,
                rank,
                m,
                offset,
            )
        for rank in range(8):
            packed = torch.empty_like(x)
            exponents = torch.empty_like(scales)
            _unpack_mx[(8 * m,)](
                packed.view(torch.int32),
                exponents.view(torch.int32),
                ids,
                pointers,
                rank,
                offset,
            )
            keep = ((owners == rank) & active).any(dim=1, keepdim=True)
            assert torch.equal(packed, x * keep)
            assert torch.equal(exponents, scales * keep)
