# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import ExitStack

import torch

from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler


def test_mixed_indexer_round_trip():
    """Use discontiguous block IDs and leave all unrelated bytes intact."""
    stride = 107712
    gpu = torch.randint(-127, 127, (16, stride), device="cuda", dtype=torch.int8)
    cpu = torch.full((4, 114688), -1, dtype=torch.int8, pin_memory=True)
    original = gpu.cpu()
    refs = [[CanonicalKVCacheRef(0, stride)]]
    plan = ((0, 0, 0, 105216), (1, 0, 105216, 4352), (2, 0, 109568, 4352))
    source = GPULoadStoreSpec([3, 6], [2], [4])
    source.indexer_ids = [5, 2, 9, 1]
    target = GPULoadStoreSpec([14, 11], [2], [4])
    target.indexer_ids = [8, 13, 7, 12]
    chunks = CPULoadStoreSpec([2, 0])
    with ExitStack() as stack:
        for store in (True, False):
            handler = SingleDirectionOffloadingHandler(
                [gpu], [cpu[:, :113920]], 1, refs, store, mixed_page_plan=plan
            )
            stack.callback(handler.shutdown)
            pair = (source, chunks) if store else (chunks, target)
            assert handler.transfer_async(0, *pair)
            handler.wait({0})
    expected = original.clone()
    host = torch.full_like(cpu, -1)
    for page, src, dst in ((2, (3, 5, 2), (14, 8, 13)), (0, (6, 9, 1), (11, 7, 12))):
        for which, start, out, size in plan:
            x = original[src[which], start : start + size]
            host[page, out : out + size] = x
            expected[dst[which], start : start + size] = x
    assert torch.equal(host, cpu)
    assert torch.equal(gpu.cpu(), expected)
