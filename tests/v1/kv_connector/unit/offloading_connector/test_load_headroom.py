# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify CPU hit accounting with a real step-local sync budget."""

import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.utils import create_vllm_config
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
)
from vllm.v1.kv_offload.base import StoreTrigger
from vllm.v1.request import Request


@pytest.mark.parametrize(
    ("remaining", "prefetch"), [(None, False), (0, True), (31, True), (32, False)]
)
def test_dont_spend_sync_budget_on_a_split_prefill(tmp_path, remaining, prefetch):
    OPTConfig(
        num_hidden_layers=1, hidden_size=64, num_attention_heads=1
    ).save_pretrained(tmp_path)
    layer = "model.layers.0.self_attn"
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    page = spec.page_size_bytes
    cfg = create_vllm_config(
        model=str(tmp_path),
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 20,
            "blocks_per_chunk": 1,
            "sync_load_budget_bytes": 4 * page,
        },
    )
    cache = KVCacheConfig(
        num_blocks=64,
        kv_cache_groups=[make_kv_cache_group([layer], spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=64 * page,
                layers=[layer],
                block_stride=page,
                layer_stride=64 * page,
            )
        ],
    )
    connector = OffloadingConnector(cfg, KVConnectorRole.SCHEDULER, cache)
    scheduler = connector.scheduler
    try:
        inputs = []
        for i in range(2):
            req = Request(str(i), list(range(96)), SamplingParams(max_tokens=1), None)
            req.block_hashes.extend(
                BlockHash(bytes([i * 8 + j]) * 32) for j in range(6)
            )
            state = scheduler.on_new_request(req)
            state.update_offload_keys()
            keys = state.group_states[0].offload_keys[:4]
            store = scheduler.manager.prepare_store(
                keys, state.req_context, trigger=StoreTrigger.ON_COMPUTE
            )
            assert store and len(store.keys_to_store) == 4
            scheduler.manager.complete_store(
                keys, state.req_context, trigger=StoreTrigger.ON_COMPUTE
            )
            inputs.append(req)

        assert scheduler.get_num_new_matched_tokens(
            inputs[0], 0, max_sync_compute_tokens=remaining
        ) == (64, prefetch)
        # A deferred hit leaves the whole budget for a subsequent request.
        assert scheduler.get_num_new_matched_tokens(inputs[1], 0) == (64, not prefetch)
    finally:
        connector.shutdown()
