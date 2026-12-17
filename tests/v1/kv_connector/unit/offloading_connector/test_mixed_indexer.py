# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import (
    OffloadPolicy,
    ReqContext,
    RequestOffloadingContext,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.request import Request


def test_mxfp4_page_keys_and_block_tables(tmp_path):
    """The indexer may come first and its physical IDs need not be adjacent."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="gpt2",
                architectures=["GPT2LMHeadModel"],
                n_head=1,
                n_layer=1,
                n_embd=16,
                n_positions=128,
                vocab_size=50257,
            )
        )
    )
    tier = dict(
        type="eic",
        protocol_version="v5",
        atomic_page_publish=True,
        canonical_replicated_pages=True,
    )
    cfg = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="float16"),
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=128, enable_prefix_caching=True),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=8, distributed_executor_backend="mp"
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(
                cpu_bytes_to_use=64 * 1024**3,
                packed_pcp_single_copy_host=True,
                dsv41_sm120_inline_nvfp4_layout=True,
                secondary_tiers=[tier],
            ),
        ),
    )
    cfg.attention_config.indexer_kv_dtype = "mxfp4"
    cfg.cache_config.cache_dtype = "nvfp4_ds_mla"
    layers = [f"language_model.model.layers.{i}.attn" for i in (2, 8, 14, 20)]
    layers += [s + ".indexer.k_cache" for s in layers]
    tensors = []
    stride = 107712
    offset = 0
    for i, name in enumerate(layers):
        size = (18432, 18432, 18432, 36864, 4352, 4352, 4352, 4352)[i]
        tensors.append(
            KVCacheTensor(
                size=16 * stride,
                layers=[name],
                layer_stride=size,
                block_stride=stride,
                offset=0 if i == 7 else offset,
                packed_page_payload_bytes=size,
            )
        )
        offset += size

    def mla(n):
        return MLAAttentionSpec(
            block_size=n,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            dtype=torch.uint8,
        )

    cache = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=tensors,
        kv_cache_groups=[
            KVCacheGroupSpec(layers[-1:], mla(64)),
            KVCacheGroupSpec(layers[:-1], mla(128)),
        ],
    )
    config = build_offloading_config(cfg, cache, dsv41_full_prefill_pcp=True)
    assert config.worker_kv_bytes_per_block == 113920
    assert config.packed_group_byte_ranges == ((1, ((0, 113920),)),)
    assert config.cache.tokens_per_hash == 64
    scheduler = SchedulerOffloadConfig.from_spec(
        TieringOffloadingSpec(config), cfg, cache
    )
    req = Request("mixed", list(range(320)), SamplingParams(max_tokens=1), None)
    req.block_hashes.extend([BlockHash(bytes([i]) * 32) for i in range(5)])
    state = RequestOffloadState(
        scheduler,
        req,
        ReqContext(req_id=req.request_id),
        RequestOffloadingContext(policy=OffloadPolicy.CHUNK_LEVEL),
    )
    state.update_offload_keys()
    state.update_block_id_groups(([5, 1, 3], [6, 7]))
    (group,) = state.group_states
    assert group.offload_keys == [
        make_offload_key(req.block_hashes[i], 1) for i in (1, 3)
    ]
    assert group.indexer_pair(0) == [5, 1] and group.indexer_pair(1) == []
    state.update_block_id_groups(([4, 2, 0], []))
    assert group.indexer_pair(1) == [3, 4] and group.indexer_pair(2) == []
    group.clear_blocks()
    assert not group.indexer_ids and not group.block_ids
