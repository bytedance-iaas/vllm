# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check PCP publication against all three original V4.1 cache writers."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.attention import DeepseekV4Indexer
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
    rope_quant_insert,
)
from vllm.models.deepseek_v41.nvidia.ops.pcp_kv import gather_kv_records
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="SM120 PCP records"
)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("rows,padding", [(128, 0), (769, 128), (2048, 640)])
@torch.inference_mode()
def test_replicated_pcp_records(ratio, rows, padding):
    rng = torch.Generator(device="cuda").manual_seed(718)
    rank, world, requests = 2, 8, 2

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng, dtype=torch.bfloat16)

    def cache(width, block):
        pages = (rows * world + block - 1) // block + 1
        stride = block * width + padding
        storage = torch.full((pages, stride), 31, device="cuda", dtype=torch.uint8)
        ref = storage.clone()
        slots = torch.randperm(pages * block, device="cuda", generator=rng)[
            : rows * world
        ]
        slots[:: (width % 7 + 3)] = -1
        shape, strides = (pages, block, width), (stride, width, 1)
        return (
            storage,
            ref,
            storage.as_strided(shape, strides),
            ref.as_strided(shape, strides),
            slots,
        )

    # All replicas receive the same test input, but their three slot maps
    # differ. Include odd-length segments and a zero-padded suffix.
    pos = torch.arange(rows, device="cuda") + 1
    pos[95:] += 11
    pos[-3:] = 0
    positions = pos.repeat(world)
    latent, kv = rand(rows, 512), rand(rows, 514)[:, :512]
    if ratio == 2:
        latent[pos % 2 == 0] = float("nan")
    main, idx, swa = cache(288, 128), cache(68, 64), cache(528, 64)
    for record in (main, idx, swa):
        record[4][positions == 0] = -1
    rope = SimpleNamespace(cos_sin_cache=rand(rows + 32, 64).float())
    irope = SimpleNamespace(cos_sin_cache=rand(rows + 32, 64).float())
    weight = rand(128, 512)
    indexer = SimpleNamespace(
        owns_k=True,
        use_fp4_kv=True,
        compress_ratio=ratio,
        wk=lambda x: (torch.nn.functional.linear(x, weight), None),
        k_norm=SimpleNamespace(weight=rand(128), variance_epsilon=1e-20),
        k_cache=SimpleNamespace(kv_cache=idx[2], prefix="index"),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=requests)
        ),
    )
    indexer._produce_k_into = MethodType(DeepseekV4Indexer._produce_k_into, indexer)
    layer = SimpleNamespace(
        kv_cache=main[2],
        prefix="main",
        compress_ratio=ratio,
        indexer=indexer,
        rotary_emb=rope,
        indexer_rotary_emb=irope,
        swa_cache_layer=SimpleNamespace(kv_cache=swa[2], prefix="swa"),
    )
    meta = {
        "swa": SimpleNamespace(cache_positions=positions, cache_slot_mapping=swa[4]),
        "main": SimpleNamespace(slot_mapping=main[4]),
        "index": SimpleNamespace(slot_mapping=idx[4]),
    }
    sizes = []

    def gather(data, dim):
        sizes.append(data.nbytes)
        return torch.cat([data] * world, dim=dim)

    group = SimpleNamespace(rank_in_group=rank, world_size=world, all_gather=gather)
    full = latent.repeat(world, 1)
    rope_quant_insert(full, positions, rope.cos_sin_cache, main[3], main[4], ratio)
    indexer._produce_k_into(full, positions, irope, idx[3], idx[4])
    if ratio == 1:
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv.repeat(world, 1),
            swa[3],
            swa[4],
            positions,
            rope.cos_sin_cache,
            64,
            None,
            True,
        )
    gather_kv_records(layer, group, meta, latent, kv if ratio == 1 else None)
    assert sizes == [896 * rows if ratio == 1 else 384 * (rows // 2 + requests)]
    for actual, expected, *_ in (main, idx, swa):
        assert torch.equal(actual, expected)
