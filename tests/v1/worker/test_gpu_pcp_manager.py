# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import CUDAGraphMode, KVTransferConfig, ParallelConfig, VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.v1.attention.backends.utils import PAD_SLOT_ID, get_dcp_local_seq_lens
from vllm.v1.attention.ops import pcp as attention_pcp
from vllm.v1.worker.gpu import cp_utils as gpu_cp_utils
from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers, set_dummy_context
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


def _copy_to_cpu(value, device=None, dtype=None, out=None):
    tensor = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
    if out is not None:
        return out.copy_(tensor)
    return tensor


@pytest.mark.parametrize("pcp_size", [2, 4, 8])
@pytest.mark.parametrize("shard_decode_requests", [False, True])
@pytest.mark.parametrize("max_decode_query_len", [1, 6])
def test_profile_budget_covers_mixed_rank_local_rows(
    pcp_size, shard_decode_requests, max_decode_query_len
):
    manager = PCPManager(
        pcp_world_size=pcp_size,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=shard_decode_requests,
    )
    for query_len in range(1, 4 * pcp_size**2 + 2):
        for num_decodes in (0, 3, 7):
            query_lens = np.array(
                [max_decode_query_len] * num_decodes + [query_len] * (7 - num_decodes),
                dtype=np.int32,
            )
            prefilling = np.arange(7) >= num_decodes
            global_rows = int(query_lens.sum())
            bound = manager.get_profile_num_tokens(
                global_rows, len(query_lens), max_decode_query_len
            )
            assert manager.get_num_tokens_for_dispatch(query_lens, prefilling) <= bound
            assert bound <= global_rows
    if pcp_size == 8 and max_decode_query_len == 6:
        assert manager.get_profile_num_tokens(16384, 32, max_decode_query_len) == 2216


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "boundary",
    [
        "intermediate",
        "last",
        "sampling",
        "scores",
        "trace",
        "drafts",
        "local",
        "custom",
    ],
)
def test_pcp_discarded_prefill_sampler(boundary, monkeypatch):
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sampler: Any = Sampler.__new__(Sampler)
    sampler.compute_nans = sampler.return_sampling_mask = False
    sampler._has_custom_processors = boundary == "custom"
    sampler.trace_replay_state = object() if boundary == "trace" else None
    sampler.thinking_budget_state = SimpleNamespace(enabled=False)
    sampler.sampling_states = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([0.0, float(boundary == "sampling")]))
    )
    monkeypatch.setattr(sampler, "get_logprobs_dims", lambda _: None)
    logprobs = PromptLogprobsWorker(2, torch.device("cpu"))
    logprobs.uses_prompt_logprobs[1] = boundary == "scores"
    batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["a", "b"],
        idx_mapping_np=np.array([1, 0]),
        pcp=True if boundary == "local" else None,
        has_structured_output_reqs=False,
        num_draft_tokens=int(boundary == "drafts"),
        seq_lens_cpu_upper_bound=torch.tensor([16, 32, 0]),
        prefill_len_np=np.array([17, 32 if boundary == "last" else 33]),
        logits_indices=torch.tensor([15, 31]),
        seq_lens=torch.tensor([16, 32], dtype=torch.int32),
    )
    assert sampler.can_discard_prefill(batch, logprobs) == (boundary == "intermediate")
    if boundary != "intermediate":
        return
    result = sampler.discarded_prefill_output(batch)
    assert result.sampled_token_ids.tolist() == [[-1], [-1]]
    assert result.num_sampled.tolist() == result.num_rejected.tolist() == [0, 0]
    assert result.logprobs_tensors is result.num_nans is None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "lens,window,observer,expected",
    [
        ([144, 160], 128, None, True),
        ([145, 161], 128, None, True),
        ([144, 159], 128, None, False),
        ([16, 160], 128, None, False),
        ([144, 160], None, None, False),
        ([144, 160], 128, "draft_logits", False),
        ([144, 160], 128, "acceptance_estimator", False),
        ([144, 160], 128, "draft_watermarker", False),
    ],
)
def test_pcp_discard_dspark_context(lens, window, observer, expected):
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    spec: Any = DSparkSpeculator.__new__(DSparkSpeculator)
    spec._discard_producer_window = None
    spec.context_window = window
    spec.draft_logits = spec.acceptance_estimator = spec.draft_watermarker = None
    if observer:
        setattr(spec, observer, object())
    batch = SimpleNamespace(
        num_reqs=2,
        prefill_len_np=np.array(lens),
        seq_lens_cpu_upper_bound=torch.tensor([16, 32, 999]),
    )
    assert spec.can_discard_prefill_context(batch) is expected


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "remaining,observer,expected",
    [
        (164, None, True),
        (163, None, False),
        (0, None, False),
        (164, "acceptance_estimator", False),
        (164, "draft_watermarker", False),
    ],
)
def test_pcp_discard_dspark_producer(remaining, observer, expected):
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    spec: Any = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.context_window = None
    spec._discard_producer_window = 164
    spec.draft_logits = object()
    spec.acceptance_estimator = spec.draft_watermarker = None
    if observer:
        setattr(spec, observer, object())
    batch = SimpleNamespace(
        num_reqs=2,
        prefill_len_np=np.array([1024, 32 + remaining]),
        seq_lens_cpu_upper_bound=torch.tensor([16, 32, 999]),
    )
    assert spec.can_discard_prefill_context(batch) is expected


@pytest.mark.parametrize("indices", [[], [2], [5, 0, 3]])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pcp_invalidate_drafts(indices, device):
    from vllm.v1.worker.gpu.states import RequestState

    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip):
        pytest.skip("CUDA sync detection required")
    state = RequestState.__new__(RequestState)
    state.draft_tokens = torch.arange(30, device=device).reshape(6, 5)
    mapping = torch.tensor(indices, dtype=torch.int64, device=device)
    expected = torch.arange(30).reshape(6, 5)
    expected[indices] = -1
    if device == "cuda":
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            state.invalidate_drafts(mapping)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    else:
        state.invalidate_drafts(mapping)
    torch.testing.assert_close(state.draft_tokens.cpu(), expected)


@pytest.mark.cpu_test
@pytest.mark.parametrize("aux", [(), (1,)])
def test_pcp_write_only_boundary_kv(aux, monkeypatch):
    from unittest.mock import Mock

    from vllm.models.deepseek_v41.nvidia import model as dsv41

    monkeypatch.setattr(
        dsv41, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    h = torch.arange(20).view(4, 5)
    pos = torch.arange(4) + 93
    ids = pos.flip((0,))
    mix = torch.ones(4, 2)
    residual = h[:, None, :]
    replay = SimpleNamespace(write_only=True, write_batch_kv=Mock())
    model: Any = SimpleNamespace(
        start_layer=0,
        decoder_replay_start=3,
        engram_hash=None,
        use_sequence_parallel=False,
        use_native_mega_moe=False,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=8, enable_expert_parallel=True
        ),
        _run_layers=Mock(return_value=(h, residual, mix, mix, mix)),
        aux_hidden_state_layers=aux,
        decoder_replay_layers=replay,
    )
    out = dsv41.DeepseekV4Model.forward(model, ids, pos, None, inputs_embeds=h)
    model._run_layers.assert_called_once()
    replay.write_batch_kv.assert_called_once_with(h, pos, ids, mix, mix, mix, residual)
    assert not replay.write_only
    if aux:
        assert isinstance(out, tuple)
        out, states = out
        assert states == []
    assert isinstance(out, torch.Tensor) and out.shape == (0, 5)


def _make_config(cudagraph_mode: CUDAGraphMode):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
        model_config=SimpleNamespace(
            use_mla=True,
            is_encoder_decoder=False,
            hf_text_config=SimpleNamespace(),
        ),
        lora_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )


def _full_prefill_config(role="kv_producer", async_opt_in=True, copies=1):
    from vllm.config import AttentionConfig

    config: Any = VllmConfig.__new__(VllmConfig)
    config.lora_config = None
    config.attention_config = AttentionConfig(indexer_kv_dtype="mxfp4")
    config.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=8,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        use_ubatching=False,
    )
    config.model_config = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        enforce_eager=True,
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v41", index_head_dim=128, index_n_heads=64
        ),
    )
    config.speculative_config = SimpleNamespace(
        use_dspark=lambda: True,
        num_speculative_tokens=5,
        enable_adaptive_verification=False,
    )
    config.cache_config = SimpleNamespace(
        swa_bounded_replay=True, cache_dtype="nvfp4_ds_mla", block_size=128
    )
    config.scheduler_config = SimpleNamespace(
        async_scheduling=True, disable_hybrid_kv_cache_manager=False
    )
    child = dict(
        kv_connector="MooncakeConnector",
        kv_role=role,
        kv_buffer_device="cuda",
        kv_connector_extra_config={"pcp_async_prefill": async_opt_in},
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"connectors": [child] * copies},
    )
    return config


@pytest.mark.parametrize(
    "role,async_opt_in,copies,expected",
    [
        ("kv_producer", True, 1, True),
        ("kv_consumer", True, 1, False),
        ("kv_both", True, 1, False),
        ("kv_producer", False, 1, False),
        ("kv_producer", True, 2, False),
    ],
)
def test_full_prefill_mooncake_child_gate(role, async_opt_in, copies, expected):
    config = _full_prefill_config(role, async_opt_in, copies)
    assert config.is_dsv41_full_prefill_pcp_mooncake is expected
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.data_parallel_size = 32
    assert not config.is_dsv41_full_prefill_pcp_mooncake


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "case",
    ["producer", "consumer", "dcp", "indexer", "page", "hybrid", "sm121", "decode"],
)
def test_sm120_packed_attention_selection(case, monkeypatch):
    from vllm.models.deepseek_v41.nvidia.model import (
        DeepseekV4FlashInferSM120Attention,
        _select_dsv4_attn_cls,
    )
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla import indexer

    config = _full_prefill_config(
        role="kv_consumer" if case in ("consumer", "decode") else "kv_producer"
    )
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda c: c == 120
    )
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda c: c == 120 and case != "sm121"
    )
    monkeypatch.setattr(indexer, "has_deep_gemm_sm120_fp4_mqa", lambda: True)
    if case == "dcp":
        config.parallel_config.decode_context_parallel_size = 2
    elif case == "indexer":
        config.attention_config.indexer_kv_dtype = "fp8"
    elif case == "page":
        config.cache_config.block_size = 64
    elif case == "hybrid":
        config.scheduler_config.disable_hybrid_kv_cache_manager = True
    elif case == "decode":
        config.parallel_config.prefill_context_parallel_size = 1
        config.parallel_config.data_parallel_size = 32
    assert config.supports_dsv41_sm120_packed_pcp is (case in ("producer", "page"))
    assert config.is_dsv41_sm120_packed_pcp_producer is (case == "producer")
    if case in ("decode", "producer"):
        assert _select_dsv4_attn_cls(config) is DeepseekV4FlashInferSM120Attention
        assert indexer.dsa_indexer_uses_fp4(config)
    else:
        with pytest.raises(ValueError, match="PCP"):
            _select_dsv4_attn_cls(config)
        if case == "indexer":
            assert not indexer.dsa_indexer_uses_fp4(config)
        else:
            with pytest.raises(ValueError, match="PCP"):
                indexer.dsa_indexer_uses_fp4(config)


def _make_capture_manager(block_table: torch.Tensor):
    block_tables = SimpleNamespace(
        input_block_tables=(block_table,),
        num_kv_cache_groups=1,
        block_sizes=(2,),
        cp_interleave=1,
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
        block_tables=block_tables,
    )
    return manager, block_tables


@pytest.mark.parametrize(
    "cudagraph_mode",
    [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE],
)
def test_validate_config_accepts_decode_only_full_graphs(cudagraph_mode):
    PCPManager.validate_config(_make_config(cudagraph_mode), supports_mm_inputs=False)


def test_validate_config_rejects_full_graph_for_prefills():
    with pytest.raises(NotImplementedError, match="decode-only routines"):
        PCPManager.validate_config(
            _make_config(CUDAGraphMode.FULL), supports_mm_inputs=False
        )


@pytest.mark.parametrize("draft_uses_mla", [False, True])
@pytest.mark.parametrize("dcp_size", [1, 2, 4])
def test_validate_config_dcp_for_dspark(draft_uses_mla, dcp_size):
    config = _make_config(CUDAGraphMode.NONE)
    config.parallel_config.prefill_context_parallel_size = 4
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.model_config.hf_text_config.index_topk = 1
    config.speculative_config = fake_speculative_config(
        DSparkSpeculatorConfig,
        draft_decode_context_parallel_size=dcp_size if draft_uses_mla else 1,
    )
    if draft_uses_mla and dcp_size == 2:
        with pytest.raises(NotImplementedError, match="requires DCP=1 or DCP=PCP"):
            PCPManager.validate_config(config, supports_mm_inputs=False)
        return
    PCPManager.validate_config(config, supports_mm_inputs=False)


def test_sharded_decode_piecewise_graph_padding(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)

    segments_by_rank, per_rank_num_tokens = manager._build_batch_layout(
        num_scheduled_tokens=np.ones(3, dtype=np.int32),
        num_computed_tokens=np.full(3, 16, dtype=np.int32),
        is_prefilling=np.zeros(3, dtype=np.bool_),
        query_start_loc_np=np.arange(4, dtype=np.int32),
        padded_num_tokens=4,
    )

    assert per_rank_num_tokens == [2, 1]
    request_indices = [
        [segment.global_batch_req_idx for segment in rank] for rank in segments_by_rank
    ]
    assert request_indices == [[0, 2], [1]]
    assert torch.equal(manager._hidden_restore_idx, torch.tensor([0, 4, 1]))
    assert torch.equal(
        manager._padded_gather_idx,
        torch.tensor([0, 2, 0, 0, 1, 0, 0, 0]),
    )
    assert torch.equal(
        manager._gathered_kv_write_mask,
        torch.tensor([True, True, False, False, True, False, False, False]),
    )


def test_input_buffers_are_exposed_for_cudagraph_capture():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )

    assert manager.input_buffers is manager._input_buffers
    assert manager.input_buffers.input_ids.shape == (8,)
    assert manager.input_buffers.positions.shape == (8,)
    assert manager.input_buffers.is_padding.shape == (8,)


def test_sync_drafts_writes_logits_to_request_slots(monkeypatch):
    """Rank 0's draft logits land in each batch request's persistent slot."""
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=1,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    root_tokens = torch.tensor([[11, 12, 13]])
    root_logits = torch.arange(24, dtype=torch.float32).view(1, 3, 8)
    broadcasts = iter([root_tokens, root_logits])
    group = SimpleNamespace(
        broadcast=lambda tensor, src: tensor.copy_(next(broadcasts))
    )
    monkeypatch.setattr(pcp_manager_module, "get_pcp_group", lambda: group)
    draft_tokens = torch.full((1, 3), -1)
    draft_logits = DraftLogitsCache(
        4, 3, 8, dtype=torch.float32, fill=-1.0, device="cpu"
    )

    manager.sync_drafts(draft_tokens, torch.tensor([2]), draft_logits)

    torch.testing.assert_close(draft_tokens, root_tokens)
    torch.testing.assert_close(draft_logits.values[2], root_logits[0])
    assert (draft_logits.values[[0, 1, 3]] == -1).all()


@pytest.mark.parametrize(
    ("pcp_world_size", "num_scheduled_tokens", "is_prefilling", "expected"),
    [
        (2, [8], [True], 4),
        (2, [7], [True], 4),
        (2, [3], [False], 3),
        (2, [3, 8], [False, True], 7),
        (4, [2, 9], [False, True], 4),
    ],
)
def test_num_tokens_for_dispatch_uses_largest_pcp_rank(
    pcp_world_size, num_scheduled_tokens, is_prefilling, expected
):
    manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
    )

    actual = manager.get_num_tokens_for_dispatch(
        np.asarray(num_scheduled_tokens, dtype=np.int32),
        np.asarray(is_prefilling, dtype=np.bool_),
    )

    assert actual == expected


def test_graph_padding_cannot_be_smaller_than_largest_pcp_rank(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)

    with pytest.raises(ValueError, match="smaller than the largest rank-local batch"):
        manager._build_batch_layout(
            num_scheduled_tokens=np.ones(3, dtype=np.int32),
            num_computed_tokens=np.full(3, 16, dtype=np.int32),
            is_prefilling=np.zeros(3, dtype=np.bool_),
            query_start_loc_np=np.arange(4, dtype=np.int32),
            padded_num_tokens=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
@pytest.mark.parametrize(
    ("cg_mode", "num_reqs", "expected_tokens", "expected_reqs"),
    [
        (CUDAGraphMode.NONE, 4, 2, 2),
        (CUDAGraphMode.PIECEWISE, None, 8, 2),
        (CUDAGraphMode.FULL, 4, 8, 4),
    ],
)
def test_partition_padding_is_derived_from_batch_descriptor(
    cg_mode, num_reqs, expected_tokens, expected_reqs
):
    """partition_batch derives graph padding from the batch descriptor: no
    padding without graphs, token padding only for PIECEWISE, and request
    padding on top for FULL."""
    device = torch.device("cuda:0")
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    global_batch = _make_global_decode_batch(
        [16, 24], InputBuffers(4, 8, device), device
    )

    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=cg_mode,
            num_tokens=8,
            num_reqs=num_reqs,
        ),
    )

    assert local_batch.num_tokens_after_padding == expected_tokens
    assert local_batch.num_reqs_after_padding == expected_reqs


@pytest.mark.parametrize("window", [64, 128])
def test_align_replay_preserves_partitions(window):
    opts = dict(
        pcp_world_size=8,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
    )
    baseline = PCPManager(**opts)
    aligned = PCPManager(**opts, record_replay_owner=True, replay_window=window)
    lengths = np.arange(4097, dtype=np.int32)
    flags = np.ones_like(lengths, dtype=np.bool_)
    outputs: list[list[tuple[int, int, int]]] = [[] for _ in lengths]
    for rank in range(8):
        original = list(baseline._iter_rank_chunks(rank, lengths, flags))
        actual = list(aligned._iter_rank_chunks(rank, lengths, flags))
        counts = np.zeros_like(lengths)
        for i, _, count in original:
            counts[i] += count
        for i, pos, count in actual:
            counts[i] -= count
            outputs[i].append((pos, count, rank))
        assert len(original) == len(actual)
        assert not counts.any()
    for length, segments in enumerate(outputs):
        offset = 0
        for start, size, _ in sorted(segments):
            assert start == offset
            assert size > 0
            offset += size
        assert offset == length
        chunk = (length + 15) // 16
        tail = length - 15 * chunk
        if 0 < tail < window < tail + chunk:
            assert max(segments) == (length - window, window, 0)


@pytest.mark.parametrize("enabled,dcp", [(True, 1), (True, 2), (False, 1)])
def test_align_replay_gather_and_write_order(monkeypatch, enabled, dcp):
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    lengths = np.array([1, 0, 1882, 6, 2050, 17, 16384], dtype=np.int32)
    prefill = np.array([False, True, True, False, True, True, True])
    starts = np.pad(np.cumsum(lengths, dtype=np.int32), (1, 0))
    opts = dict(
        pcp_world_size=8,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=dcp == 1,
        dcp_world_size=dcp,
    )
    manager = PCPManager(**opts, record_replay_owner=enabled, replay_window=128)
    ref = PCPManager(**opts)
    actual = manager._build_batch_layout(
        lengths, np.zeros_like(lengths), prefill, starts
    )
    expected = ref._build_batch_layout(lengths, np.zeros_like(lengths), prefill, starts)
    assert actual[1] == expected[1]
    assert (actual[0] != expected[0]) == (enabled and dcp == 1)
    gather = manager._padded_gather_idx
    writes = manager._gathered_kv_write_mask
    assert gather is not None and writes is not None
    assert manager._hidden_restore_idx is not None
    indices = torch.arange(int(starts[-1]))
    assert torch.equal(gather[writes].sort().values, indices)
    assert torch.equal(gather[manager._hidden_restore_idx], indices)


@pytest.mark.parametrize("length, owner", [(2048, None), (4097, 0)])
def test_global_replay_owner_across_ranks(monkeypatch, length, owner):
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(2, length, InputBuffers(2, length, device))
    batch = replace(
        batch,
        is_prefilling_np=np.ones(2, dtype=np.bool_),
        has_prefill=True,
        prefill_len_np=batch.num_scheduled_tokens,
    )
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=length, num_reqs=2
    )
    for rank in range(8):
        manager = PCPManager(
            8,
            rank,
            device,
            True,
            2,
            length,
            record_replay_owner=True,
            replay_window=128,
        )
        meta = manager.partition_batch(batch, desc).pcp
        assert meta is not None
        assert meta.single_suffix_owner(128, 256) == owner
        assert meta.single_suffix_owner(128, 257) is None
        assert meta.single_suffix_owner(128, 0) is None


def test_dummy_draft_does_not_reuse_previous_graph_batch():
    manager, _ = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))
    dummy_batch = InputBatch.make_dummy(1, 4, manager.input_buffers)
    manager.draft_prefill_batch = replace(dummy_batch)

    manager.prepare_draft_prefill(dummy_batch, dummy_batch.input_ids)

    draft_inputs, _ = manager.get_draft_input_buffers(
        manager.input_buffers, dummy_batch.num_tokens_after_padding
    )
    assert draft_inputs is manager.input_buffers


def test_capture_uses_pcp_persistent_inputs():
    manager, _ = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))

    dummy_batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=4,
        input_buffers=InputBuffers(4, 8, torch.device("cpu")),
        max_query_len=1,
    )
    dummy_batch.input_ids.copy_(torch.arange(4))
    dummy_batch.positions.fill_(7)
    input_batch = manager.prepare_inputs_for_capture_or_profile(dummy_batch)

    assert input_batch is not dummy_batch
    assert input_batch.req_ids == dummy_batch.req_ids
    for name in ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens"):
        actual = getattr(input_batch, name)
        torch.testing.assert_close(actual, getattr(dummy_batch, name))
        assert actual.data_ptr() == getattr(manager.input_buffers, name).data_ptr()


def test_block_table_rebind_updates_interleave():
    manager, block_tables = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))
    final_block_tables = SimpleNamespace(**vars(block_tables))
    final_block_tables.cp_interleave = 64

    manager.set_block_tables(final_block_tables)

    assert manager._block_tables is final_block_tables
    assert manager.cp_interleave == 64


def test_dummy_context_updates_pcp_local_block_tables():
    global_block_table = torch.full((4, 4), -1, dtype=torch.int32)
    manager, block_tables = _make_capture_manager(global_block_table)
    input_batch = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=2,
        input_buffers=manager.input_buffers,
        max_query_len=1,
    )
    input_batch = manager.prepare_inputs_for_capture_or_profile(input_batch)
    local_block_tables = manager.get_dummy_block_tables(input_batch.num_reqs)

    set_dummy_context(
        input_batch,
        block_tables,
        context_len=3,
        num_kv_blocks=16,
        max_model_len=16,
        input_block_tables=local_block_tables,
    )

    torch.testing.assert_close(
        local_block_tables[0][:2, :2],
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )
    assert torch.all(global_block_table == -1)


def _rank_request_ids(
    manager: PCPManager,
    rank: int,
    req_ids: list[str],
    *,
    is_prefilling: np.ndarray | None = None,
) -> list[str]:
    num_reqs = len(req_ids)
    if is_prefilling is None:
        is_prefilling = np.zeros(num_reqs, dtype=np.bool_)
    segments = manager._get_rank_segments(
        rank=rank,
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        is_prefilling=is_prefilling,
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32),
    )
    return [req_ids[segment.global_batch_req_idx] for segment in segments]


def test_pcp_only_decode_requests_are_round_robin_balanced_each_step():
    manager = PCPManager(
        pcp_world_size=4,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    req_ids = [f"request-{idx}" for idx in range(18)]

    owners: dict[str, int] = {}
    for rank in range(manager.pcp_world_size):
        for req_id in _rank_request_ids(manager, rank, req_ids):
            assert req_id not in owners
            owners[req_id] = rank

    assert owners == {
        req_id: index % manager.pcp_world_size for index, req_id in enumerate(req_ids)
    }
    counts = [list(owners.values()).count(rank) for rank in range(4)]
    assert max(counts) - min(counts) == 1

    reordered_req_ids = req_ids[::2] + req_ids[1::2]
    reordered_owners = {
        req_id: rank
        for rank in range(manager.pcp_world_size)
        for req_id in _rank_request_ids(manager, rank, reordered_req_ids)
    }
    assert reordered_owners == {
        req_id: index % manager.pcp_world_size
        for index, req_id in enumerate(reordered_req_ids)
    }
    assert reordered_owners != owners


def test_decode_requests_remain_replicated_when_dcp_is_enabled():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        dcp_world_size=2,
    )
    req_ids = ["request-a", "request-b", "request-c"]

    assert _rank_request_ids(manager, 0, req_ids) == req_ids
    assert _rank_request_ids(manager, 1, req_ids) == req_ids


def test_decode_sharding_allows_ranks_with_no_owned_request():
    manager = PCPManager(
        pcp_world_size=4,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    req_ids = ["request-a"]

    assert _rank_request_ids(manager, 0, req_ids) == req_ids
    assert _rank_request_ids(manager, 1, req_ids) == []
    assert _rank_request_ids(manager, 2, req_ids) == []
    assert _rank_request_ids(manager, 3, req_ids) == []


def test_prefill_partitioning_is_preserved_with_sharded_decode():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    segments_by_rank = [
        manager._get_rank_segments(
            rank=rank,
            num_scheduled_tokens=np.array([8, 1, 0, 1], dtype=np.int32),
            is_prefilling=np.array([True, False, False, False]),
            query_start_loc_np=np.array([0, 8, 9, 9, 10], dtype=np.int32),
        )
        for rank in range(manager.pcp_world_size)
    ]

    prefill_tokens = sorted(
        token_idx
        for segments in segments_by_rank
        for segment in segments
        if segment.global_batch_req_idx == 0
        for token_idx in range(
            segment.global_batch_slice.start, segment.global_batch_slice.stop
        )
    )
    decode_owners = {
        segment.global_batch_req_idx: rank
        for rank, segments in enumerate(segments_by_rank)
        for segment in segments
        if segment.global_batch_req_idx in (1, 3)
    }

    assert prefill_tokens == list(range(8))
    assert decode_owners == {1: 0, 3: 1}


def test_sharded_decode_layout_selects_owner_kv_for_replication(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager._build_batch_layout(
        num_scheduled_tokens=np.array([1, 1, 1], dtype=np.int32),
        num_computed_tokens=np.array([16, 16, 16], dtype=np.int32),
        is_prefilling=np.array([False, False, False]),
        query_start_loc_np=np.array([0, 1, 2, 3], dtype=np.int32),
    )

    gathered_slot_mapping = manager._convert_to_gathered_slot_mappings(
        torch.tensor([[123, 456, 789]], dtype=torch.int64)
    )
    assert torch.equal(
        gathered_slot_mapping,
        torch.tensor([[123, 789, 456, PAD_SLOT_ID]], dtype=torch.int64),
    )
    assert torch.equal(manager._hidden_restore_idx, torch.tensor([0, 2, 1]))

    class FakePCPGroup:
        world_size = 2

        def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            assert tensor.shape == (2, 1)
            return torch.tensor([[11.0], [33.0], [22.0], [0.0]])

    monkeypatch.setattr(attention_pcp, "get_pcp_group", FakePCPGroup)
    (gathered_kv,), cache_slot_mapping = attention_pcp._gather_prefill_cache_inputs(
        (torch.tensor([[11.0], [33.0]]),),
        gathered_slot_mapping[0],
        num_decode_tokens=0,
        shard_decode_requests=True,
    )

    assert torch.equal(gathered_kv, torch.tensor([[11.0], [33.0], [22.0], [0.0]]))
    assert torch.equal(cache_slot_mapping, torch.tensor([123, 789, 456, PAD_SLOT_ID]))


def test_replicated_draft_cache_inputs_keep_unexpanded_slot_mapping(monkeypatch):
    def unexpected_gather():
        pytest.fail("replicated draft decode must not gather PCP cache inputs")

    monkeypatch.setattr(attention_pcp, "get_pcp_group", unexpected_gather)
    kv = torch.tensor([[11.0], [22.0], [0.0]])
    slot_mapping = torch.tensor([123, 456])

    (cache_kv,), cache_slot_mapping = attention_pcp._gather_prefill_cache_inputs(
        (kv,), slot_mapping, num_decode_tokens=2, shard_decode_requests=True
    )

    assert torch.equal(cache_kv, kv[:2])
    assert torch.equal(cache_slot_mapping, slot_mapping)


def _rank_rows(
    pcp_rank: int,
    pcp_world_size: int,
    num_scheduled_tokens: np.ndarray,
    num_computed_tokens: np.ndarray,
    is_prefilling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One PCP+DCP rank's rows as (global request, extent)."""
    manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        dcp_world_size=2,
    )
    query_start_loc_np = np.concatenate([[0], np.cumsum(num_scheduled_tokens)]).astype(
        np.int32
    )
    segments = manager._get_rank_segments(
        pcp_rank, num_scheduled_tokens, is_prefilling, query_start_loc_np
    )
    rows = np.array([segment.global_batch_req_idx for segment in segments])
    extents = (num_computed_tokens + num_scheduled_tokens)[rows]
    return rows, extents


@pytest.mark.parametrize(
    ("num_scheduled_tokens", "num_computed_tokens"),
    [
        ([32, 32], [0, 0]),
        ([32, 32, 32, 32], [0, 0, 0, 0]),
        ([32, 32], [100, 0]),  # one continued, one fresh
        ([64, 32, 48], [0, 512, 0]),  # ragged lengths and mixed contexts
        # A replicated prefill BEHIND a split one. Sorting replicated rows first
        # put request 1 ahead of request 0.
        ([64, 3], [0, 0]),
        ([64, 3, 64], [0, 0, 0]),
    ],
)
@pytest.mark.parametrize("pcp_world_size", [2, 4])
def test_published_row_order_is_identical_on_every_pcp_rank(
    num_scheduled_tokens, num_computed_tokens, pcp_world_size
):
    """Every rank must map its rows to the same global requests, in the same order."""
    num_scheduled_tokens = np.array(num_scheduled_tokens, dtype=np.int32)
    num_computed_tokens = np.array(num_computed_tokens, dtype=np.int32)
    is_prefilling = np.ones(len(num_scheduled_tokens), dtype=np.bool_)

    orders = [
        _rank_rows(
            rank,
            pcp_world_size,
            num_scheduled_tokens,
            num_computed_tokens,
            is_prefilling,
        )[0]
        for rank in range(pcp_world_size)
    ]
    for rank, order in enumerate(orders[1:], start=1):
        assert np.array_equal(orders[0], order), (
            f"rank {rank} rows map to {order.tolist()}, rank 0 to {orders[0].tolist()}"
        )
    # Grouped by request and ascending: what the indexer plan indexes by.
    assert np.all(np.diff(orders[0]) >= 0)


def test_published_row_order_puts_every_decode_before_every_prefill():
    """split_decodes_and_prefills takes the FIRST prefilling row as the boundary."""
    # req 0 is a continued prefill, req 1 is a decode.
    req_idx, _ = _rank_rows(
        pcp_rank=0,
        pcp_world_size=2,
        num_scheduled_tokens=np.array([32, 1], dtype=np.int32),
        num_computed_tokens=np.array([100, 20], dtype=np.int32),
        is_prefilling=np.array([True, False], dtype=np.bool_),
    )
    # The decode (request 1) must be row 0.
    assert req_idx[0] == 1


def test_split_prefill_rows_repeat_the_request_and_its_full_extent():
    """Equal adjacent request indices are what let a backend share a KV region."""
    req_idx, extents = _rank_rows(
        pcp_rank=1,
        pcp_world_size=2,
        num_scheduled_tokens=np.array([64, 3], dtype=np.int32),
        num_computed_tokens=np.array([100, 0], dtype=np.int32),
        is_prefilling=np.ones(2, dtype=np.bool_),
    )
    assert req_idx.tolist() == [0, 0, 1]
    assert extents.tolist() == [164, 164, 3]


@pytest.mark.parametrize("query_len", [1, 2, 3, 5, 6, 9])
def test_dcp_replicates_prefills_too_short_to_split(query_len):
    """A prefill that cannot fill 2*pcp chunks is replicated, not split."""
    pcp_world_size = 2
    num_scheduled_tokens = np.array([query_len], dtype=np.int32)
    is_prefilling = np.ones(1, dtype=np.bool_)

    rows_per_rank = []
    for rank in range(pcp_world_size):
        manager = PCPManager(
            pcp_world_size=pcp_world_size,
            pcp_rank=rank,
            device=torch.device("cpu"),
            shard_decode_requests=False,
            dcp_world_size=2,
        )
        assert manager.replicated_requests(num_scheduled_tokens, is_prefilling)[0]
        rows = list(
            manager._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)
        )
        assert rows == [(0, 0, query_len)]
        rows_per_rank.append(rows)
    assert rows_per_rank[0] == rows_per_rank[1]


@pytest.mark.parametrize("pcp_world_size", [2, 4, 8])
@pytest.mark.parametrize(
    "query_len", [16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 4097]
)
def test_pcp_first_chunk_row_is_never_short(pcp_world_size, query_len):
    num_scheduled_tokens = np.array([query_len], dtype=np.int32)
    is_prefilling = np.ones(1, dtype=np.bool_)

    charged_per_rank = []
    for rank in range(pcp_world_size):
        manager = PCPManager(
            pcp_world_size=pcp_world_size,
            pcp_rank=rank,
            device=torch.device("cpu"),
            shard_decode_requests=False,
            dcp_world_size=pcp_world_size,
        )
        chunk_lens = [
            chunk_len
            for _, _, chunk_len in manager._iter_rank_chunks(
                rank, num_scheduled_tokens, is_prefilling
            )
        ]
        assert chunk_lens, f"rank {rank} got no rows for {query_len=}"
        assert chunk_lens[0] == max(chunk_lens), (
            f"rank {rank} emitted a short first chunk for {query_len=}: {chunk_lens}"
        )
        charged_per_rank.append(len(chunk_lens) * chunk_lens[0])

    assert len(set(charged_per_rank)) == 1, (
        f"ranks would chunk differently for {query_len=}: {charged_per_rank}"
    )


def _make_global_decode_batch(
    num_computed_tokens: list[int], buffers: InputBuffers, device: torch.device
) -> InputBatch:
    """A replicate-decode global batch as `prepare_inputs` would build it."""
    num_reqs = len(num_computed_tokens)
    num_tokens = num_reqs
    seq_lens_np = np.asarray(num_computed_tokens, dtype=np.int32) + 1

    base = InputBatch.make_dummy(num_reqs, num_tokens, buffers)
    buffers.seq_lens[:num_reqs] = torch.from_numpy(seq_lens_np).to(device)
    buffers.positions[:num_reqs] = torch.tensor(num_computed_tokens, device=device)
    query_start_loc_np = np.arange(num_reqs + 1, dtype=np.int32)
    buffers.query_start_loc[: num_reqs + 1] = torch.from_numpy(query_start_loc_np).to(
        device
    )

    return replace(
        base,
        req_ids=[f"req_{i}" for i in range(num_reqs)],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32, device=device),
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        num_draft_tokens=0,
        num_draft_tokens_per_req=np.zeros(num_reqs, dtype=np.int32),
        query_start_loc=buffers.query_start_loc[: num_reqs + 1],
        query_start_loc_np=query_start_loc_np,
        seq_lens=buffers.seq_lens[:num_reqs],
        seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_np),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.asarray(num_computed_tokens, dtype=np.int32),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        input_ids=buffers.input_ids[:num_tokens],
        positions=buffers.positions[:num_tokens],
        is_padding=buffers.is_padding[:num_tokens],
        prompt_lens=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
def test_partition_defers_dcp_metadata_to_post_partition_batch():
    """DCP-local lengths must derive from the partitioned batch, not the
    global one: the partition replaces seq_lens, so a pre-partition value is
    stale. partition_batch therefore returns None, and the runtime populates
    the field afterwards from the PCP-owned buffers.
    """
    device = torch.device("cuda:0")
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
        dcp_world_size=2,
        dcp_rank=0,
    )

    global_buffers = InputBuffers(4, 8, device)
    global_batch = _make_global_decode_batch([16, 24], global_buffers, device)
    # A leftover from an earlier DCP batch must not survive the partition.
    global_batch.dcp_local_seq_lens = global_buffers.dcp_local_seq_lens[:2]
    global_batch.dcp_local_seq_lens.fill_(-1)

    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=4,
            num_reqs=4,
        ),
    )

    assert local_batch.dcp_local_seq_lens is None
    assert local_batch.seq_lens.tolist() == [17, 25, 0, 0]
    assert local_batch.pcp is not None
    assert local_batch.pcp.dcp_local_seq_lens_cpu_upper_bound is not None
    expected_dcp_upper_bound = get_dcp_local_seq_lens(
        torch.tensor([17, 25], dtype=torch.int32), 2, 0, 1
    )
    assert torch.equal(
        local_batch.pcp.dcp_local_seq_lens_cpu_upper_bound,
        torch.cat([expected_dcp_upper_bound, torch.zeros(2, dtype=torch.int32)]),
    )

    # What execute_model does next: derive DCP metadata from the final batch
    # on the PCP-owned buffers.
    local_batch.dcp_local_seq_lens = gpu_cp_utils.prepare_dcp_local_seq_lens(
        manager.input_buffers.dcp_local_seq_lens,
        local_batch.seq_lens,
        local_batch.num_reqs,
        dcp_size=2,
        dcp_rank=0,
        cp_interleave=1,
        num_reqs_padded=local_batch.num_reqs_after_padding,
    )
    expected = get_dcp_local_seq_lens(
        torch.tensor([17, 25, 0, 0], dtype=torch.int32), 2, 0, 1
    )
    assert local_batch.dcp_local_seq_lens is not None
    assert torch.equal(local_batch.dcp_local_seq_lens.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
def test_moe_padding_matches_pcp_all_gather(monkeypatch):
    """The PCP batch carries the all-gather of every rank's local padding mask,
    the rows the MoE routes, even when ranks own different numbers of tokens."""
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    device = torch.device("cuda:0")
    local_masks, batch_masks = [], []
    for pcp_rank in range(2):
        manager = PCPManager(
            pcp_world_size=2,
            pcp_rank=pcp_rank,
            device=device,
            shard_decode_requests=True,
            max_num_reqs=4,
            max_num_tokens=8,
            moe_gathers_tokens=True,
        )
        global_batch = _make_global_decode_batch(
            [16, 24, 32], InputBuffers(4, 8, device), device
        )
        local_batch = manager.partition_batch(
            global_batch,
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4, num_reqs=None
            ),
        )
        num_tokens = local_batch.num_tokens_after_padding
        local_masks.append(manager.input_buffers.is_padding[:num_tokens].cpu())
        batch_masks.append(local_batch.is_padding.clone())

    # Sharded decode puts two requests on rank 0 and one on rank 1.
    assert [mask.logical_not().sum().item() for mask in local_masks] == [2, 1]
    for batch_mask in batch_masks:
        assert torch.equal(batch_mask.cpu(), torch.cat(local_masks))
        num_tokens = batch_mask.numel()
        hidden_states = torch.randn(num_tokens, 4, device=device)
        router_logits = torch.randn(num_tokens, 8, device=device)
        with set_forward_context(None, VllmConfig(), is_padding=batch_mask):
            _, topk_ids, _ = fused_topk(hidden_states, router_logits, 2, False)
        assert (topk_ids[~batch_mask] >= 0).all()
        assert (topk_ids[batch_mask] == -1).all()


@pytest.mark.parametrize(
    ("pcp_world_size", "dcp_world_size", "expected"),
    [(1, 1, False), (2, 1, True), (2, 2, False)],
)
def test_parallel_config_manages_decode_sharding(
    pcp_world_size: int, dcp_world_size: int, expected: bool
):
    parallel_config = ParallelConfig(
        prefill_context_parallel_size=pcp_world_size,
        decode_context_parallel_size=dcp_world_size,
        distributed_executor_backend="ray",
    )

    assert parallel_config.pcp_shard_decode_requests is expected


@pytest.mark.cpu_test
def test_pcp_tail_gather_preserves_order_with_empty_ranks():
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import _trailing_context_rows

    starts = np.array([0, 2, 37, 50])
    rows = _trailing_context_rows(starts, 4)
    assert rows is not None
    np.testing.assert_array_equal(rows, [0, 1, 33, 34, 35, 36, 46, 47, 48, 49])
    restore = np.arange(50) * 3 % 64
    shards = np.arange(64).reshape(8, 8)
    parts = []
    for rank in range(8):
        plan = pcp_manager_module._compact_restore_indices(restore, rows, 8, 8, rank)
        assert plan is not None
        selection, positions = plan
        parts.append(shards[rank, selection])
    gathered = np.stack(parts)
    assert gathered.shape[1] < 8
    np.testing.assert_array_equal(gathered.ravel()[positions], restore[rows])
    assert (
        pcp_manager_module._compact_restore_indices(
            np.arange(64), np.arange(8), 8, 8, 0
        )
        is None
    )


@pytest.mark.cpu_test
def test_pcp_tail_gather_dspark_mla_replay_blocks():
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
        SlidingWindowManager,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import _pcp_draft_window

    def group(params: Any, cacheable: bool = False) -> Any:
        return SimpleNamespace(
            manager_config=SimpleNamespace(params=params),
            block_size=32,
            prefix_cacheable=cacheable,
        )

    params = SlidingWindowManager.Params(sliding_window=128, bounded_replay=True)
    mla = group(params)
    assert _pcp_draft_window([mla], 5) == 128 + 5 + 31
    assert _pcp_draft_window([group(params, True)], 5) is None
    ordinary = group(SlidingWindowManager.Params(sliding_window=128))
    assert _pcp_draft_window([mla, ordinary], 5) is None
    assert _pcp_draft_window([mla], 128) is None
    assert _pcp_draft_window([], 5) is None
    dflash = group(
        DFlashSlidingWindowManager.Params(
            sliding_window=128,
            num_speculative_tokens=5,
            max_in_flight_steps=2,
            extra_retained_tokens=1,
        )
    )
    assert _pcp_draft_window([dflash, mla], 5) == 128 + 10 + 1 + 31
