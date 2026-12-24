# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as moe
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)


def _run(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        group = SimpleNamespace(
            rank_in_group=rank, ranks=[0, 1], device_group=dist.group.WORLD
        )
        op = moe.MoEPrepareAndFinalizeNaiveDPEPModular()
        for owner in range(2):
            rows = torch.full((3, 6), float(rank + 1))[:, ::2]
            weights = torch.full((3, 1), float(rank + 2))
            ids = torch.full((3, 1), rank)
            with (
                patch.object(moe, "get_ep_group", return_value=group),
                patch.object(op, "_replay_owner", return_value=owner),
            ):
                x, scale, _, dest_ids, dest_weights = op.prepare(
                    rows, weights, ids, 2, None, False, None, defer_input_quant=True
                )
                assert scale is None and (x == owner + 1).all()
                assert dest_ids is not None and dest_weights is not None
                assert (dest_ids == owner).all() and (dest_weights == owner + 2).all()
                assert (
                    (rows == rank + 1).all()
                    and (ids == rank).all()
                    and (weights == rank + 2).all()
                )
                out = torch.empty_like(x)
                op.finalize(
                    out,
                    x * (rank + 1),
                    dest_weights,
                    dest_ids,
                    False,
                    TopKWeightAndReduceNoOP(),
                )
                assert (out == (3 * (owner + 1) if rank == owner else 0)).all()
    finally:
        dist.destroy_process_group()


def test_owner_collectives(tmp_path):
    torch.multiprocessing.spawn(_run, args=((tmp_path / "group").as_uri(),), nprocs=2)
