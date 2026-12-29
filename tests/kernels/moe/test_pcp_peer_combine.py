# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize.pcp_peer_combine import (
    PeerCombine,
    PeerLayout,
    _receive,
    _send,
    agree_layout,
)
from vllm.platforms import current_platform


def _check_layout(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        same = PeerLayout(1024, 50)
        for layout in (None, same):
            agree_layout(dist.group.WORLD, layout)
        for other in (
            None,
            PeerLayout(1024, 51),
            PeerLayout(1025, 50),
            PeerLayout(1024, 50, True),
            PeerLayout(1024, 50, True, True),
        ):
            with pytest.raises(RuntimeError, match="across ranks"):
                agree_layout(dist.group.WORLD, other if rank else same)
        fast = PeerLayout(1024, 50, relay=True, dispatch=True, fuse=True, priority=True)
        for flag in ("early", "split_gate", "priority"):
            from dataclasses import replace

            other = replace(fast, **{flag: not getattr(fast, flag)})
            with pytest.raises(RuntimeError, match="across ranks"):
                agree_layout(dist.group.WORLD, other if rank else fast)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "early,minimum", [(True, (128, 128, 128)), (False, (512, 320, 256))]
)
def test_grouped_relay_crossovers(early, minimum):
    layout = PeerLayout(
        1024, 50, relay=True, dispatch=True, fuse=True, priority=True, early=early
    )
    assert (
        layout.dispatch_min_rows,
        layout.unpermute_min_rows,
        layout.combine_min_rows,
    ) == minimum


def test_peers_agree_before_selecting_transport(tmp_path):
    torch.multiprocessing.start_processes(
        _check_layout,
        args=((tmp_path / "group").as_uri(),),
        nprocs=2,
        join=True,
        start_method="fork",
    )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="The routed peer exchange targets SM120",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("slots", [48, 55, 63])
def test_routed_peer_banks(dtype: torch.dtype, slots: int) -> None:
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
        ids = (owners * slots + cols).to(dtype).contiguous()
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
                src,
                ids,
                pointers,
                rank,
                m,
                offset,
                slots,
                6,
                5120,
                128,
                8192,
                num_warps=8,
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
                slots,
                6,
                5120,
                128,
                1024,
                num_warps=4,
            )
            torch.testing.assert_close(
                out, ref[rank * m : (rank + 1) * m], rtol=0, atol=0
            )
