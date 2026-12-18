# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-owner PCP publication with padding-only replicas."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.ops import pcp_indexer as publisher
from vllm.platforms import current_platform


def test_unavailable_on_one_rank(monkeypatch):
    class Group:
        device_communicator = None
        cpu_group = object()

    def agree(value, op, group):
        assert group is Group.cpu_group and op == torch.distributed.ReduceOp.MIN
        value.zero_()

    monkeypatch.setattr(publisher.dist, "all_reduce", agree)
    assert publisher._get_scorer(Group()) is None


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120), reason="SM120 PCP indexer"
)
@torch.inference_mode()
def test_owner_and_padding_rank(monkeypatch):
    dev = torch.device("cuda")
    rows, local, length = 128, 16, 65551
    owner, peer = 7, 1
    replay = dict(
        pcp_replay_owner=owner,
        pcp_replay_context_len=length,
        pcp_replay_gathered_rows=rows * 8,
    )
    group = SimpleNamespace(rank_in_group=owner, world_size=8)
    q = torch.randint(256, (rows, 32, 64), dtype=torch.uint8, device=dev)
    scales = torch.randint(128, (rows, 32, 4), dtype=torch.uint8, device=dev)
    w = torch.randn((rows, 32), device=dev)
    ends = torch.arange(length + 1 - rows, length + 1, device=dev, dtype=torch.int32)
    pages = (length + 127) // 128
    table = torch.randperm(pages, dtype=torch.int32, device=dev).view(1, -1)
    chunks = [
        SimpleNamespace(
            cu_seqlen_ke=e + offset,
            cu_seqlen_ks=torch.full_like(e, offset),
            block_table=table,
        )
        for offset, e in enumerate(ends.split(37))
    ]
    metadata = SimpleNamespace(
        num_decode_tokens=0, prefill=SimpleNamespace(chunks=chunks)
    )
    kv = torch.empty(pages, 128, 68, dtype=torch.uint8, device=dev)
    indices = torch.full((rows + 1, 513), -1, device=dev, dtype=torch.int32)
    candidates = indices.new_full((rows + 1, 2048), -1)
    calls = []

    class Comm:
        def __init__(self):
            self.packets = []

        def broadcast(self, data, src):
            assert src == owner
            if group.rank_in_group == owner:
                self.packets.append(data.clone())
            else:
                data.copy_(self.packets.pop(0))

        def all_gather(self, out, data):
            assert data.shape in ((local, 2560), (local, 512))
            out.copy_(data.repeat(8, 1))

    def score(values, cache, weights, ke, blocks, p, unit, units, k, sf, out, pdl):
        rank = group.rank_in_group
        calls.append(rank)
        part = slice(rank * local, (rank + 1) * local)
        assert (p, unit * units, k) == (128, local, length)
        assert cache.data_ptr() == kv.data_ptr()
        assert torch.equal(values, q[part])
        assert torch.equal(sf, scales.view(torch.int32).reshape(rows, 32)[part])
        assert torch.equal(weights, w[part])
        assert torch.equal(ke, ends[part])
        assert torch.equal(blocks, table)
        # The undefined tail has higher scores than any valid key.
        out.copy_(torch.arange(out.shape[1], device=dev))

    def consume(values, cache, weights, ke, blocks, *args):
        outputs, chosen = args[6], args[11]
        rank = group.rank_in_group
        part = slice(rank * local, (rank + 1) * local)
        assert torch.equal(values, q[part])
        assert torch.equal(weights, w[part])
        assert torch.equal(ke, ends[part])
        assert torch.equal(blocks, table.expand(local, -1))
        assert ((ke[:, None] - 1) // 8 == chosen).any(1).all()
        outputs.fill_(37)

    group.device_communicator = SimpleNamespace(pynccl_comm=Comm())
    monkeypatch.setattr(publisher, "get_pcp_group", lambda: group)
    monkeypatch.setattr(publisher, "_get_scorer", lambda _: (score, consume, False))
    args = (kv, indices, candidates)
    fresh = replay.copy()
    assert publisher.try_sharded_indexer(
        replay, metadata, q, scales, w, *args, write=True, cache_key="cache"
    )
    last = ends[-local:, None] - 1
    expected = last - torch.arange(512, device=dev)
    assert torch.equal(indices[:local, :512].sort(1, descending=True).values, expected)
    newest = last // 8
    assert torch.equal(
        candidates[:local].sort(1, descending=True).values,
        newest - torch.arange(2048, device=dev),
    )
    assert (indices[:, -1] == -1).all() and (indices[-1] == -1).all()
    assert (candidates[-1] == -1).all()
    for context, key in ((fresh, "cache"), (replay, "another")):
        assert not publisher.try_sharded_indexer(
            context, metadata, q, scales, w, *args, write=False, cache_key=key
        )
    assert publisher.try_sharded_indexer(
        replay, metadata, q, scales, w, *args, write=False, cache_key="cache"
    )
    assert (indices[:rows, :512] == 37).all()
    group.rank_in_group = peer
    indices.fill_(-1)
    candidates.fill_(-1)
    empty = SimpleNamespace(prefill=None)
    assert publisher.try_sharded_indexer(
        replay, empty, None, None, None, *args, write=True, cache_key="cache"
    )
    assert publisher.try_sharded_indexer(
        replay, empty, None, None, None, *args, write=False, cache_key="cache"
    )
    assert not group.device_communicator.pynccl_comm.packets
    assert (indices == -1).all() and (candidates == -1).all()
    replay["pcp_replay_context_len"] = 4096
    assert not publisher.try_sharded_indexer(
        replay, empty, None, None, None, *args, write=True, cache_key="cache"
    )
    assert calls == [owner, peer]
