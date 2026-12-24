# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the exact membership, stripe ownership and reuse of PCIe relay banks."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_relay import (
    _ROW_BYTES,
    RelayCombine,
    _choose,
    _count_ranks,
    _final_sum,
    _relay,
    _route_plan,
    _send_first,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The PCP8 relay uses SM120 peer buffers",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [48, 49, 50, 63])
def test_relay_empty_slots_and_reuse(dtype: torch.dtype, width: int) -> None:
    # Simulate the two fences by completing each phase on every rank. NaNs in
    # inactive source rows and poisoned inboxes must never reach the output.
    device = torch.device("cuda")
    capacity = 93
    scratch = 14 * capacity * _ROW_BYTES
    inbox = torch.full(
        (8, RelayCombine.buffer_size(capacity)), 255, dtype=torch.uint8, device=device
    )
    ptr = torch.tensor([p.data_ptr() for p in inbox], dtype=torch.int64, device=device)
    policy = torch.empty(1, device=device, dtype=torch.int32)
    plan = torch.empty(8 * capacity, device=device, dtype=torch.int32)
    for epoch, m in enumerate((1, 93, 57, 12, 93, 1)):
        offset = epoch % 2 * (scratch // 2)
        row = torch.arange(8 * m, device=device)[:, None]
        col = torch.arange(6, device=device)[None, :]
        owners = (row * 3 + col + epoch) % 8
        if epoch % 2:
            owners[::2] = 5
        owners[3::11] = -1
        ids = torch.where(owners < 0, -1, owners * width + col).to(dtype)
        counts = torch.zeros(8, device=device, dtype=torch.int32)
        _count_ranks[(triton.cdiv(ids.numel(), 2048),)](
            ids, counts, ids.numel(), 2048, width
        )
        _choose[(1,)](counts, policy, num_warps=1)
        _route_plan[(triton.cdiv(8 * m, 256),)](ids, plan, m, policy, 256, SLOTS=width)
        expected = torch.bincount(owners[owners >= 0], minlength=8)
        assert torch.equal(counts, expected)
        hi, lo = expected.max().item(), expected.min().item()
        total = expected.sum().item()
        assert policy.item() == (
            4 if 16 * hi > 3 * total or 32 * (hi - lo) > 3 * total else 3
        )
        sources = []
        ref = torch.zeros((m * 8, 5120), device=device, dtype=torch.float32)
        for rank in range(8):
            active = (owners == rank).any(1)
            src = torch.full_like(ref, float("nan"), dtype=torch.bfloat16)
            src[active] = (-1) ** epoch * 2**rank
            src[active, :32] = 0
            ref[active] += src[active].float()
            sources.append(src)
            _send_first[(7 * m,)](
                src, plan, ptr, rank, m, offset, scratch, _ROW_BYTES, 8192, num_warps=8
            )
        for rank, src in enumerate(sources):
            _relay[(m,)](
                src, plan, ptr, rank, m, offset, scratch, _ROW_BYTES, 8192, num_warps=8
            )
        for rank, src in enumerate(sources):
            out = torch.empty_like(src[:m])
            _final_sum[(m, 5)](
                src, plan, ptr, out, rank, m, offset, _ROW_BYTES, 1024, num_warps=4
            )
            torch.testing.assert_close(
                out, ref[rank * m : (rank + 1) * m].bfloat16(), rtol=0, atol=0
            )
