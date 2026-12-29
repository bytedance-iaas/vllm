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


def _indexer_exchange(rank, init_method):
    from datetime import timedelta

    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.nvidia.ops import pcp_indexer
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillChunkMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=30),
    )
    try:
        group = SimpleNamespace(
            rank_in_group=rank,
            world_size=8,
            ranks=list(range(8)),
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
        )
        rows, length, owner = 64, 65599, 5
        row = torch.arange(rows, dtype=torch.int32)
        ends = length - rows + row + 1
        table = torch.arange(1025, dtype=torch.int32).flip((0,))[None, :]
        chunks = []
        for start, stop in ((0, 27), (27, rows)):
            base = torch.full_like(row[start:stop], start * length)
            chunks.append(
                DeepseekV32IndexerPrefillChunkMetadata(
                    table,
                    base,
                    base + ends[start:stop],
                    ends[-1:],
                    row[start:stop],
                    length,
                    length,
                    start,
                    stop,
                    1,
                )
            )
        meta = DeepseekV32IndexerMetadata(
            ends[-1:],
            length,
            row,
            0,
            0,
            1,
            rows,
            prefill=DeepseekV32IndexerPrefillMetadata(chunks),
        )
        ctx = ForwardContext(
            {},
            {"k": meta} if rank == owner else {},  # type: ignore[dict-item]
            {},
            additional_kwargs={
                "pcp_replay_owner": owner,
                "pcp_indexer_shape": (rows, length),
            },
        )
        inputs = (
            (
                row[:, None, None].expand(-1, 32, 64).byte(),
                row[:, None].expand(-1, 32).contiguous(),
                row[:, None].expand(-1, 32).float(),
            )
            if rank == owner
            else (None, None, None)
        )
        indices = row.new_full((rows + 1, 513), -1)
        candidates = row.new_full((rows + 1, 2048), -1)
        kv = torch.empty(2, 64, 68, dtype=torch.uint8)

        def score(q, scales, w, ke, blocks, cache, width, chosen, write, backend):
            part = slice(rank * 8, (rank + 1) * 8)
            assert torch.equal(q[:, 0, 0], row[part])
            assert torch.equal(scales[:, 1], row[part]) and torch.equal(
                w[:, 2], row[part]
            )
            assert torch.equal(ke, ends[part]) and torch.equal(blocks, table)
            newest = ((ke - 1) // 8)[:, None]
            tokens = (ke - 1)[:, None].expand(-1, 512).contiguous()
            if write:
                return torch.cat((tokens, newest.expand(-1, 2048)), dim=1)
            assert torch.equal(chosen, newest.expand_as(chosen))
            return tokens - 1

        with (
            override_forward_context(ctx),
            patch.object(pcp_indexer, "get_pcp_group", return_value=group),
            patch.object(pcp_indexer, "_score_rows", score),
        ):
            common = dict(
                prefix="k", indices=indices, candidates=candidates, backend="auto"
            )
            # One peer with an incompatible page disables the exchange everywhere.
            assert not pcp_indexer.try_sharded_replay(
                *inputs, kv=kv[:, :32] if rank == 2 else kv, write=True, **common
            )
            for write in (True, False):
                assert pcp_indexer.try_sharded_replay(
                    *inputs, kv=kv, write=write, **common
                )
                if rank == owner:
                    assert torch.equal(indices[:rows, 0], ends - (1 if write else 2))
                    assert torch.equal(candidates[:rows, 0], (ends - 1) // 8)
                    assert (indices[:, -1] == -1).all() and (indices[-1] == -1).all()
                else:
                    assert (indices == -1).all() and (candidates == -1).all()
    finally:
        dist.destroy_process_group()


def _replay_vote(rank, init_method):
    from datetime import timedelta

    from vllm.v1.worker.gpu import pcp_manager as pcp

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=30),
    )
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD)
        manager = pcp.PCPManager.__new__(pcp.PCPManager)
        with patch.object(pcp, "get_pcp_group", return_value=group):
            assert manager.agree_replay_window(128, rank != 6) == 0
            assert manager.agree_replay_window(128, True) == 128
    finally:
        dist.destroy_process_group()


def test_pcp_write_only_collective_vote(tmp_path):
    torch.multiprocessing.start_processes(
        _replay_vote,
        args=((tmp_path / "vote").as_uri(),),
        nprocs=8,
        start_method="fork",
    )


def test_indexer_owner_collectives(tmp_path):
    torch.multiprocessing.start_processes(
        _indexer_exchange,
        args=((tmp_path / "indexer").as_uri(),),
        nprocs=8,
        start_method="fork",
    )


def test_owner_collectives(tmp_path):
    torch.multiprocessing.spawn(_run, args=((tmp_path / "group").as_uri(),), nprocs=2)
