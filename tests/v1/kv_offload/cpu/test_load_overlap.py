# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise both phases of offloading with real host and device buffers."""

from unittest.mock import Mock, patch

import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.utils import create_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.forward_context import ForwardContext
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("stage", [False, True])
def test_load_before_forward_and_no_resubmit(
    tmp_path, dist_init, sync: bool, stage: bool
):
    # Avoid downloading model weights or tokenizer files.
    OPTConfig(
        num_hidden_layers=1, hidden_size=64, num_attention_heads=1
    ).save_pretrained(tmp_path)
    config = create_vllm_config(
        model=str(tmp_path),
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    layer = "model.layers.0.self_attn"
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    page = spec.page_size_bytes
    cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_groups=[KVCacheGroupSpec([layer], spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * page, layers=[layer], block_stride=page, layer_stride=4 * page
            )
        ],
    )
    connector = OffloadingConnector(config, KVConnectorRole.WORKER, cache_config)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    cache = torch.zeros(
        (4, page), dtype=torch.int8, device=current_platform.device_type
    )
    cache[1].fill_(37)
    try:
        connector.register_kv_caches({layer: cache})
        cpu = CPULoadStoreSpec([0])
        src = GPULoadStoreSpec([1], [1], [0])
        dst = GPULoadStoreSpec([2], [1], [0])
        store = OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={1: TransferJob("save", src, cpu)}
        )
        connector.handle_preemptions(store)
        connector.bind_connector_metadata(store)
        connector.start_load_kv(ctx)
        connector.wait_for_save()
        connector.clear_connector_metadata()

        load = OffloadingConnectorMetadata(
            load_jobs={2: TransferJob("load", cpu, dst, sync=sync)},
            store_jobs={},
            jobs_to_flush={1},
        )
        backend = connector.connector_worker
        assert backend is not None
        worker = backend.worker
        assert worker is not None
        if stage:
            # Use a real offloader. The sender has no involvement in the
            # restore, but its preemption hook must precede the transfer.
            multi = object.__new__(MultiConnector)
            sender = Mock()
            multi._connectors = [sender, connector]
            multi._split_pcp_completions = True
            multi._completion_epoch = "test"
            multi._local_offload_jobs = {}
            multi._offloader = 1
            meta = MultiKVConnectorMetadata((store, load))
            with (
                patch.object(worker, "submit_load", wraps=worker.submit_load) as issue,
                patch.object(worker, "wait", wraps=worker.wait) as wait,
            ):
                assert multi.stage_loads_before_attn(meta)
                sender.handle_preemptions.assert_called_once_with(store)
                sender.bind_connector_metadata.assert_not_called()
                issue.assert_called_once()
                wait.assert_called_once_with({1})
                with pytest.raises(RuntimeError, match="already staged"):
                    backend.stage_loads(load)
                with pytest.raises(RuntimeError, match="different offload batch"):
                    backend.submit_loads(store)
                multi.bind_connector_metadata(meta)
                sender.bind_connector_metadata.assert_called_once_with(store)
                assert wait.call_count == 1 + int(sync)
                if sync:
                    wait.assert_called_with({2})
                issue.assert_called_once()
        else:
            connector.handle_preemptions(load)
            connector.bind_connector_metadata(load)
        if not sync:
            # Wait only for work already enqueued before forward.
            worker.wait({2})
        assert torch.equal(cache[2], cache[1])
        assert connector.get_finished(set()) == (set(), set() if sync else {"load"})

        # A second submission in start_load_kv would overwrite the new contents.
        cache[2].fill_(19)
        connector.start_load_kv(ctx)
        worker.wait({2})
        assert connector.get_finished(set()) == (set(), set())
        assert torch.all(cache[2] == 19)
        result = connector.build_connector_worker_meta()
        assert result is not None
        assert result.completed_jobs == {1: 1, 2: 1}
        connector.clear_connector_metadata()
    finally:
        connector.shutdown()


def test_required_loads_keep_stable_priority():
    cpu = CPULoadStoreSpec([0])
    jobs = {
        i: TransferJob(str(i), cpu, GPULoadStoreSpec([i], [1], [0]), sync=i in (7, 5))
        for i in (12, 7, 3, 5)
    }
    metadata = OffloadingConnectorMetadata(load_jobs=jobs, store_jobs={})
    ordered = list(metadata.ordered_loads())
    assert [job_id for job_id, _ in ordered] == [7, 5, 12, 3]
    assert all(job is jobs[job_id] for job_id, job in ordered)
    assert list(metadata.load_jobs) == [12, 7, 3, 5]
    assert not list(OffloadingConnectorMetadata({}, {}).ordered_loads())


def test_only_composite_pcp_with_loads_can_stage():
    connector = object.__new__(MultiConnector)
    connector._connectors = [Mock(), Mock()]
    connector._offloader = 1
    empty = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    meta = MultiKVConnectorMetadata((empty, empty))
    for supported in (False, True):
        connector._split_pcp_completions = supported
        assert not connector.stage_loads_before_attn(meta)
    for child in connector._connectors:
        child.handle_preemptions.assert_not_called()
