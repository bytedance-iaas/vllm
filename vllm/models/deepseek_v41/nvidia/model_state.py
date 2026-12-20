# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import os
from collections import defaultdict
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.parallel_state import get_dp_group, get_pcp_group, get_pp_group
from vllm.forward_context import BatchDescriptor, DPMetadata, create_forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
    DecoderReplayCudaGraphManager,
)
from vllm.models.deepseek_v41.sparse_mla import PCPCachePositions
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool, _load_ptr
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    positions_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    begin = tl.load(query_start_loc_ptr + batch_idx, mask=in_batch, other=0)
    end = tl.load(query_start_loc_ptr + batch_idx + 1, mask=in_batch, other=0)
    in_batch = in_batch & (end > begin)
    num_computed = tl.load(positions_ptr + begin, mask=in_batch, other=0)

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx.to(tl.int64) * all_token_ids_stride + pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit
def _pad_replayed_slots_kernel(
    slot_mappings_ptr,  # [num_groups, num_tokens_padded]
    group_stride,
    cacheable_groups_ptr,  # [NUM_GROUPS] indices of the prefix-cacheable groups
    query_start_loc_ptr,  # [num_reqs + 1]
    positions_ptr,  # [num_tokens]
    replay_start_ptr,  # [num_reqs]
    window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start == 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offs, mask=offs < end, other=0)
        replayed = (offs < end) & (pos >= start) & (pos < start + window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offs,
                pad_slot_id,
                mask=replayed,
            )


@triton.jit
def _gather_replay_batch_kernel(
    query_start_loc_ptr,  # [num_reqs + 1]
    dropped_before_ptr,  # [num_reqs + 1] rows trimmed before each boundary
    seq_lens_ptr,  # [num_reqs]
    replay_start_ptr,  # [num_reqs] the encoder-side replay start
    positions_ptr,
    slot_mappings_ptr,  # [num_groups, num_tokens]
    slot_mappings_stride,
    rows_ptr,  # out: [num_kept] batch row of every kept row
    kept_query_start_loc_ptr,  # out: [num_reqs + 1]
    kept_positions_ptr,  # out: [num_kept]
    kept_slot_mappings_ptr,  # out: [num_groups, num_kept]
    kept_slot_mappings_stride,
    kept_kv_start_ptr,  # out: [num_reqs]
    window,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request: its kept rows are the last ones before its
    boundary, and land at that boundary minus the rows trimmed before it."""
    req = tl.program_id(0)
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    kept_begin = begin - tl.load(dropped_before_ptr + req)
    kept_end = end - tl.load(dropped_before_ptr + req + 1)
    if req == 0:
        tl.store(kept_query_start_loc_ptr, kept_begin)
    tl.store(kept_query_start_loc_ptr + req + 1, kept_end)

    # A trimmed request holds no replay-layer window KV below its kept rows.
    kv_start = tl.load(replay_start_ptr + req)
    if kept_end - kept_begin < end - begin:
        kv_start = tl.maximum(kv_start, tl.load(seq_lens_ptr + req) - window)
    tl.store(kept_kv_start_ptr + req, kv_start)

    first_row = end - (kept_end - kept_begin)
    for tok in range(kept_begin, kept_end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        mask = offs < kept_end
        row = first_row + (offs - kept_begin)
        tl.store(rows_ptr + offs, row.to(tl.int64), mask=mask)
        tl.store(
            kept_positions_ptr + offs,
            tl.load(positions_ptr + row, mask=mask),
            mask=mask,
        )
        for g in tl.static_range(NUM_GROUPS):
            tl.store(
                kept_slot_mappings_ptr + g * kept_slot_mappings_stride + offs,
                tl.load(slot_mappings_ptr + g * slot_mappings_stride + row, mask=mask),
                mask=mask,
            )


@triton.jit(do_not_specialize=["num_tokens"])
def _fill_swa_siblings_kernel(
    sibling_ptrs_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    replay_start_ptr,
    num_tokens,
    WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    tok = tl.program_id(0)
    ptrs = sibling_ptrs_ptr + tl.program_id(1) * 6
    lens_ptr = _load_ptr(ptrs + 1, tl.int32)
    if tok == num_tokens:
        # build() clears the entire unused lens tail for later metadata reuse.
        for start in range(num_tokens, CAPACITY, 256):
            rows = start + tl.arange(0, 256)
            tl.store(lens_ptr + rows, 0, mask=rows < CAPACITY)
        return
    valid = tl.load(_load_ptr(ptrs + 5, tl.int64) + tok) >= 0
    tl.store(_load_ptr(ptrs + 2, tl.int8) + tok, valid.to(tl.int8))
    cols = tl.arange(0, WINDOW_BLOCK)
    indices_ptr = _load_ptr(ptrs, tl.int32) + tok * WINDOW
    if not valid:
        tl.store(lens_ptr + tok, 0)
        tl.store(indices_ptr + cols, -1, mask=cols < WINDOW)
        return
    req = tl.load(token_to_req_indices_ptr + tok)
    query_start = tl.load(query_start_loc_ptr + req)
    query_len = tl.load(query_start_loc_ptr + req + 1) - query_start
    pos = tl.load(seq_lens_ptr + req) - query_len + tok - query_start
    start = tl.maximum(pos - (WINDOW - 1), 0)
    start = tl.maximum(start, tl.load(replay_start_ptr + req))
    swa_len = pos + 1 - start
    tl.store(lens_ptr + tok, swa_len)
    block_table_ptr = _load_ptr(ptrs + 3, tl.int32) + req * tl.load(ptrs + 4)
    window_pos = start + cols
    blocks = tl.load(
        block_table_ptr + window_pos // BLOCK_SIZE,
        mask=cols < swa_len,
        other=0,
    )
    slots = tl.where(cols < swa_len, blocks * BLOCK_SIZE + window_pos % BLOCK_SIZE, -1)
    tl.store(indices_ptr + cols, slots, mask=cols < WINDOW)


def _fill_decode_swa_siblings(
    metadata: DeepseekSparseSWAMetadata,
    siblings: list[tuple[Any, torch.Tensor, torch.Tensor]],
    ptr_tables: dict[tuple[int, ...], torch.Tensor],
) -> list[DeepseekSparseSWAMetadata]:
    """Fill same-spec causal target groups, preserving their physical pages."""
    assert siblings and metadata.num_prefill_tokens == metadata.num_prefills == 0
    builder = siblings[0][0]
    num_tokens = metadata.num_decode_tokens
    assert metadata.decode_swa_width == builder.window_size
    assert metadata.decode_swa_indices is not None
    assert metadata.decode_swa_indices.shape[-1] == builder.window_size
    key = tuple(
        value
        for b, block_table, slot_mapping in siblings
        for value in (
            b.decode_swa_indices.data_ptr(),
            b.decode_swa_lens.data_ptr(),
            b.is_valid_token.data_ptr(),
            block_table.data_ptr(),
            block_table.stride(0),
            slot_mapping.data_ptr(),
        )
    )
    if (ptrs := ptr_tables.get(key)) is None:
        if len(ptr_tables) >= 16:
            ptr_tables.clear()
        ptrs = async_tensor_h2d(list(key), builder.device, torch.int64).view(-1, 6)
        ptr_tables[key] = ptrs
    _fill_swa_siblings_kernel[(num_tokens + 1, len(siblings))](
        ptrs,
        metadata.query_start_loc,
        metadata.seq_lens,
        metadata.token_to_req_indices,
        metadata.replay_start,
        num_tokens,
        WINDOW=builder.window_size,
        BLOCK_SIZE=builder.block_size,
        WINDOW_BLOCK=triton.next_power_of_2(builder.window_size),
        CAPACITY=builder.decode_swa_lens.numel(),
    )
    filled = []
    for b, block_table, slot_mapping in siblings:
        sibling = copy.copy(metadata)
        sibling.block_table = block_table
        sibling.slot_mapping = slot_mapping
        sibling.is_valid_token = b.is_valid_token[:num_tokens]
        sibling.decode_swa_indices = b.decode_swa_indices[:num_tokens]
        sibling.decode_swa_lens = b.decode_swa_lens[:num_tokens]
        sibling.flashinfer_sparse_index_cache = {}
        for layer_type, plan in b.build_tile_scheduler(num_tokens).items():
            setattr(sibling, f"tile_sched_{layer_type}", plan)
        filled.append(sibling)
    return filled


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Pass replay starts and the common PCP segment bound to their builders."""

    def __init__(
        self,
        replay_start: torch.Tensor,
        max_segments_per_rank: int | None = None,
        *,
        pcp_positions: PCPCachePositions | None = None,
    ) -> None:
        self.replay_start = replay_start
        self.max_segments_per_rank = max_segments_per_rank
        self.pcp_positions = pcp_positions

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, DeepseekSparseSWAMetadataBuilder):
            kwargs: dict[str, Any] = {"replay_start": self.replay_start[:num_reqs]}
            if self.pcp_positions is not None and getattr(
                attn_metadata_builder, "supports_shared_pcp_positions", False
            ):
                kwargs["pcp_positions"] = self.pcp_positions
            return kwargs
        if self.max_segments_per_rank is not None and isinstance(
            attn_metadata_builder, CompressorMetadataBuilder
        ):
            return {"max_segments_per_rank": self.max_segments_per_rank}
        return {}


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window and SWA bounded replay.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start (see ``common/engram.py``). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    SWA bounded replay (``CacheConfig.swa_bounded_replay``) keeps the
    sliding-window KV out of prefix caching and rebuilds it after a prefix hit
    by recomputing the hit's last window; the scheduler tells each request the
    position from which it holds window KV (``NewRequestData.replay_start``).
    ``prepare_attn`` gathers those per batch, pads the replayed tokens' slots
    in the prefix-cacheable groups so the cached KV stays as is, and hands the
    starts to the sliding-window metadata builders, whose kernels read no
    window KV below them. With the decoder side on
    (``model.decoder_replay_layers``) it also prepares the replay layers'
    batch in eager steps: each prefill's last ``window`` rows as a sub-batch
    with metadata and a forward context of its own, like a microbatch.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        max_local_reqs = self.max_num_reqs * (2 if self.pcp_size > 1 else 1)
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (max_local_reqs, depth), -1, dtype=torch.int32, device=device
            )

        # Per request state index; batches gather from it (see prepare_attn).
        self._replay_start_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._replay_start = torch.zeros(
            max_local_reqs, dtype=torch.int32, device=device
        )
        self._replay_start_staging = UvaBufferPool(max_local_reqs, torch.int32)
        # The replay window and the indices of the prefix-cacheable groups, from
        # the KV cache config on first use; None until then.
        self._replay: tuple[int, torch.Tensor] | None = None
        self._swa_siblings: list[list[int]] = []
        self._swa_sibling_ptrs: dict[tuple[int, ...], torch.Tensor] = {}

        self._mixed_replay_graph_enabled = (
            os.environ.get("VLLM_DSV41_MIXED_REPLAY_GRAPH", "0") == "1"
        )

        if self._mixed_replay_graph_enabled:
            if (
                vllm_config.compilation_config.cudagraph_mode
                != CUDAGraphMode.FULL_DECODE_ONLY
            ):
                raise ValueError(
                    "VLLM_DSV41_MIXED_REPLAY_GRAPH requires FULL_DECODE_ONLY"
                )
            for field in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            ):
                if getattr(vllm_config.parallel_config, field) != 1:
                    raise ValueError(
                        f"VLLM_DSV41_MIXED_REPLAY_GRAPH requires {field}=1"
                    )

        self.decoder_replay_layers: DecoderReplayLayers | None = getattr(
            model, "decoder_replay_layers", None
        )
        if self.decoder_replay_layers is not None:
            if self.pcp_size > 1:
                assert self.decoder_replay_layers.window >= 2 * self.pcp_size, (
                    "PCP replay requires window >= 2 * PCP size so each trimmed "
                    "request is represented on every rank."
                )
                self._pcp_replay_start = UvaBufferPool(max_local_reqs, torch.int32)
            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._dropped_before = UvaBufferPool(max_local_reqs + 1, torch.int32)
            # The replay batch's inputs: its rows of the batch, query offsets,
            # positions, slot mappings (sized with the KV cache groups on first
            # use) and the position from which each request holds replay-layer
            # window KV.
            self._kept_rows = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            self._kept_query_start_loc = torch.zeros(
                max_local_reqs + 1, dtype=torch.int32, device=device
            )
            self._kept_positions = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            # Replay CUDA graphs pad the kept rows to a capture bucket. Keep a
            # persistent mask so captured MoE staging can skip the padded tail.
            self._kept_is_padding = torch.empty(
                self.max_num_tokens, dtype=torch.bool, device=device
            )
            self._kept_slot_mappings: torch.Tensor | None = None
            self._kept_kv_start = torch.zeros(
                max_local_reqs, dtype=torch.int32, device=device
            )
            # The replay layers' and the first one's SWA attention groups.
            self._replay_attn_groups: (
                tuple[list[list[AttentionGroup]], list[list[AttentionGroup]]] | None
            ) = None
        layers = self.decoder_replay_layers
        compilation_config = vllm_config.compilation_config
        self.replay_cudagraphs: DecoderReplayCudaGraphManager | None = None
        if (
            layers is not None
            and compilation_config.cudagraph_decoder_replay
            and (
                compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
                or (
                    self._mixed_replay_graph_enabled
                    and compilation_config.cudagraph_mode
                    == CUDAGraphMode.FULL_DECODE_ONLY
                )
            )
            and is_breakable_cudagraph_enabled()
            and get_pp_group().is_first_rank
            # The graphs' fixed inputs hold no LoRA mapping and no None input ids.
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
        ):
            threshold = compilation_config.decoder_replay_trim_threshold
            if threshold <= layers.window:
                raise ValueError(
                    "decoder_replay_trim_threshold must exceed the replay window "
                    f"of {layers.window} tokens: smaller graphs have nothing to trim"
                )
            self.replay_cudagraphs = DecoderReplayCudaGraphManager(
                vllm_config, device, layers
            )
            if compilation_config.cudagraph_mode.has_piecewise_cudagraphs():
                layers.trim_threshold = threshold
        if self._mixed_replay_graph_enabled and self.replay_cudagraphs is None:
            raise ValueError(
                "VLLM_DSV41_MIXED_REPLAY_GRAPH requires dedicated replay CUDA graphs"
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = new_req_data.replay_start
        if self.decoder_replay_layers is not None:
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (
                params is not None
                and (
                    params.prompt_logprobs is not None
                    or params.prompt_logprob_token_ids is not None
                )
            ) or self.vllm_config.aux_output_config.enable_return_routed_experts

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        window = self.lookback_token_ids
        if window is None:
            return model_inputs
        all_token_ids = req_states.all_token_ids.gpu
        depth = window.shape[1]
        _gather_lookback_kernel[(window.shape[0],)](
            window,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            all_token_ids,
            all_token_ids.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
        model_inputs["lookback_token_ids"] = window
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if self._replay is None:
            specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
            self._replay = (
                max(spec.prefix_replay_tokens for spec in specs),
                torch.tensor(
                    [i for i, spec in enumerate(specs) if spec.prefix_cacheable],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            if self.decoder_replay_layers is not None:
                self._kept_slot_mappings = torch.zeros(
                    len(specs),
                    self.max_num_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )
            self._warm_up_replay_kernels(input_batch, slot_mappings)
            from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
                DeepseekSparseSWAFlashInferMetadataBuilder,
            )

            sibling_builder_types = (
                DeepseekSparseSWAMetadataBuilder,
                DeepseekSparseSWAFlashInferMetadataBuilder,
            )
            by_spec: dict[Any, list[int]] = defaultdict(list)
            builder: Any
            for i, groups in enumerate(attn_groups):
                if len(groups) != 1 or groups[0].kv_cache_spec.is_draft:
                    continue
                builder = groups[0].get_metadata_builder()
                if type(builder) in sibling_builder_types:
                    key = (
                        type(builder),
                        groups[0].kv_cache_spec,
                        builder.window_size,
                        builder.block_size,
                        builder.decode_threshold,
                        builder.decode_swa_indices.shape,
                        tuple(sorted(builder._layer_types)),
                    )
                    by_spec[key].append(i)
            self._swa_siblings = [ids for ids in by_spec.values() if len(ids) > 1]
            logger.info("SWA sibling fusion target groups: %s", self._swa_siblings)
            for first, *_ in self._swa_siblings:
                builder = attn_groups[first][0].get_metadata_builder()
                _fill_swa_siblings_kernel.warmup(
                    torch.zeros(1, 6, dtype=torch.int64, device=self.device),
                    input_batch.query_start_loc,
                    input_batch.seq_lens,
                    builder.token_to_req_indices,
                    self._replay_start,
                    1,
                    WINDOW=builder.window_size,
                    BLOCK_SIZE=builder.block_size,
                    WINDOW_BLOCK=triton.next_power_of_2(builder.window_size),
                    CAPACITY=builder.decode_swa_lens.numel(),
                    grid=(1, 1),
                )
        if (
            self.pcp_size > 1
            and self.decoder_replay_layers is not None
            and self._replay_attn_groups is None
        ):
            # Initialize replay builders even for untrimmed warmup batches.
            layers = self.decoder_replay_layers
            self._replay_attn_groups = (
                self._copy_attn_groups(attn_groups, layers.metadata_prefixes),
                self._copy_attn_groups(attn_groups, {layers.first_swa_prefix}),
            )
        window, cacheable_groups = self._replay
        replay_start: torch.Tensor | None = None
        if window or self.decoder_replay_layers is not None:
            num_reqs = input_batch.num_reqs
            # Decode rows sit above the hit, so only prefills carry a replay
            # start; dummy batches (captures, profiling) carry none.
            replay_start_np = np.where(
                input_batch.is_prefilling_np[:num_reqs],
                self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
                0,
            ).astype(np.int32)
            replay_start = self._upload_replay_start(replay_start_np, num_reqs)
            local_slot_mappings = slot_mappings
            if window and self.pcp_size > 1:
                local_slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                    get_pcp_group().rank_in_group
                ]
            if window and replay_start_np.any():
                # The replayed tokens rebuild window KV only: their slots in the
                # prefix-cacheable groups are padded so the cached KV stays as is.
                _pad_replayed_slots_kernel[(num_reqs,)](
                    local_slot_mappings,
                    local_slot_mappings.stride(0),
                    cacheable_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    replay_start,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
            if window and self.pcp_size > 1:
                # Peers may have no replay rows. All ranks publish their masked
                # cacheable slots in the same order as the gathered KV payload.
                slot_mappings[cacheable_groups] = get_pcp_group().all_gather(
                    local_slot_mappings[cacheable_groups], dim=1
                )
            assert model_specific_attn_metadata is None
            pcp = input_batch.pcp
            model_specific_attn_metadata = ReplayAttnMetadata(
                replay_start,
                pcp.max_segments_per_rank
                if pcp is not None and not for_capture
                else None,
                pcp_positions=PCPCachePositions(
                    max_segments_per_rank=pcp.max_segments_per_rank
                )
                if pcp is not None
                and not for_capture
                and cudagraph_mode == CUDAGraphMode.NONE
                else None,
            )
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = int(input_batch.num_scheduled_tokens.max())
        # This target model state's base build uses causal=True. Draft groups,
        # captures, PCP, and every prefilling request retain their own build.
        siblings = []
        if (
            not for_capture
            and self.pcp_size == 1
            and input_batch.num_reqs > 0
            and input_batch.num_tokens > 0
            and not input_batch.is_prefilling_np[: input_batch.num_reqs].any()
        ):
            for ids in self._swa_siblings:
                builders: list[Any] = [
                    attn_groups[i][0].get_metadata_builder(ubatch_idx) for i in ids
                ]
                if all(max_query_len <= b.decode_threshold for b in builders):
                    siblings.append(ids)
        skipped = {i for ids in siblings for i in ids[1:]}
        attn_metadata = self._build_attn_metadata(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            [[] if i in skipped else groups for i, groups in enumerate(attn_groups)],
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        for first, *rest in siblings:
            leader = attn_metadata[attn_groups[first][0].layer_names[0]]
            leader_builder: Any = attn_groups[first][0].get_metadata_builder(ubatch_idx)
            assert leader.decode_swa_indices.data_ptr() == (
                leader_builder.decode_swa_indices.data_ptr()
            ), "SWA sibling fusion requires the causal target buffer"
            filled = _fill_decode_swa_siblings(
                leader,
                [
                    (
                        attn_groups[i][0].get_metadata_builder(ubatch_idx),
                        block_tables[i],
                        slot_mappings[i],
                    )
                    for i in rest
                ],
                self._swa_sibling_ptrs,
            )
            for i, metadata in zip(rest, filled):
                for layer_name in attn_groups[i][0].layer_names:
                    attn_metadata[layer_name] = metadata
        if self.decoder_replay_layers is not None:
            assert replay_start is not None
            self._prepare_replay_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
            )
        return attn_metadata

    def _upload_replay_start(self, values: np.ndarray, num_reqs: int) -> torch.Tensor:
        """Copy the batch's replay starts to their device buffer."""
        return self._replay_start_staging.copy_to_gpu(
            values, out=self._replay_start[:num_reqs]
        )

    def _build_attn_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The step's attention-metadata build (``DefaultModelState.prepare_attn``)."""
        return super().prepare_attn(*args, **kwargs)

    def _warm_up_replay_kernels(
        self, input_batch: InputBatch, slot_mappings: torch.Tensor
    ) -> None:
        """Compile the replay kernels on the buffers they run on: the startup
        dummy batches never replay or trim, so they would not launch them."""
        assert self._replay is not None
        window, cacheable_groups = self._replay
        # Pad warmup is prefix-cache SWA. A zero window must not skip the gather warmup.
        if window:
            _pad_replayed_slots_kernel.warmup(
                slot_mappings,
                slot_mappings.stride(0),
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                self._replay_start,
                window,
                PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=1024,
                grid=(1,),
            )
        if self.decoder_replay_layers is None:
            return
        assert self._kept_slot_mappings is not None
        _gather_replay_batch_kernel.warmup(
            input_batch.query_start_loc,
            self._dropped_before.copy_to_uva(np.zeros(1, dtype=np.int32)),
            input_batch.seq_lens,
            self._replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            self._kept_slot_mappings,
            self._kept_slot_mappings.stride(0),
            self._kept_kv_start,
            self.decoder_replay_layers.window,
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
            grid=(1,),
        )

    def _prepare_replay_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor,
        capture_desc: BatchExecutionDescriptor | None = None,
    ) -> None:
        """Set the replay layers' batch for this forward, or none. Eager steps trim;
        captures and PIECEWISE graphs at the trim threshold or above break out to a
        replay batch, trimmed or not; FULL and smaller PIECEWISE graphs keep the
        whole batch. Under DP every rank replays if any does."""
        layers = self.decoder_replay_layers
        assert layers is not None
        layers.replay_batch = None
        layers.write_only = False
        force_replay_batch = capture_desc is not None or (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and layers.graph_uses_replay_batch(input_batch.num_tokens_after_padding)
        )
        if cudagraph_mode != CUDAGraphMode.NONE and not force_replay_batch:
            return

        num_reqs = input_batch.num_reqs
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        seq_lens = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        keeps_rows = self._keeps_rows_np[idx_mapping_np]
        pcp = input_batch.pcp
        kv_start: np.ndarray | None = None
        num_padded: int | None = None
        if pcp is not None:
            if (
                input_batch.pcp_next_chunk_window == layers.window
                and layers.window > 0
                and layers.write_batch_kv is not None
                and not keeps_rows.any()
                and cudagraph_mode == CUDAGraphMode.NONE
                and capture_desc is None
            ):
                # The next trimmed chunk will anchor its decoder-only SWA
                # at its own suffix. Only the cut layer needs older rows.
                layers.write_only = True
                return
            # Every trimmed request spans all ranks, so each rank can derive
            # the same global kept count from its local request segments.
            global_dropped_lens = np.where(
                keeps_rows, 0, np.maximum(pcp.global_query_lens_np - layers.window, 0)
            )
            kv_start = np.where(
                global_dropped_lens > 0,
                pcp.global_seq_lens_cpu_upper_bound_np - layers.window,
                0,
            )
            kept_lens = np.clip(seq_lens - kv_start, 0, query_lens)
            _, first_indices = np.unique(idx_mapping_np, return_index=True)
            num_dropped_tokens = int(global_dropped_lens[first_indices].sum())
            num_padded = pcp.global_num_tokens - num_dropped_tokens
            needs_replay_batch = (
                force_replay_batch or num_padded < input_batch.num_tokens_after_padding
            )
        else:
            kept_lens = np.where(
                keeps_rows, query_lens, np.minimum(query_lens, layers.window)
            )
            # Idle DP batches have stale request slots and no context; keep one row.
            is_dummy = not input_batch.is_prefilling_np[:num_reqs].any() and bool(
                (seq_lens == query_lens).all()
            )
            if is_dummy and capture_desc is None:
                kept_lens = np.zeros_like(kept_lens)
                kept_lens[0] = 1
            needs_replay_batch = force_replay_batch or bool(
                (kept_lens < query_lens)[input_batch.is_prefilling_np[:num_reqs]].any()
            )
        num_tokens = int(kept_lens.sum())
        if num_padded is None:
            num_padded = num_tokens
        mixed_graph_coordination = (
            self._mixed_replay_graph_enabled
            and capture_desc is None
            and cudagraph_mode == CUDAGraphMode.NONE
        )
        dp_tokens = None
        force_mixed_graph = (
            mixed_graph_coordination and self._is_mixed_replay_candidate(input_batch)
        )
        mixed_graph_eligible = (
            mixed_graph_coordination and self.replay_cudagraphs is not None
        )
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            if mixed_graph_coordination:
                needs_replay_batch, force_mixed_graph, dp_tokens = (
                    self._agree_mixed_replay_across_dp(
                        needs_replay_batch,
                        force_mixed_graph,
                        mixed_graph_eligible,
                        num_padded,
                    )
                )
            else:
                needs_replay_batch, dp_tokens = self._agree_across_dp(
                    needs_replay_batch, num_padded
                )
        elif force_mixed_graph:
            force_mixed_graph = mixed_graph_eligible
            needs_replay_batch = needs_replay_batch or force_mixed_graph
        if not needs_replay_batch:
            return

        kept_replay_start = replay_start
        if kv_start is not None:
            kept_replay_start = torch.maximum(
                replay_start, self._pcp_replay_start.copy_to_gpu(kv_start)
            )

        cudagraphs, run_graph = self.replay_cudagraphs, None
        cg_mode = CUDAGraphMode.NONE
        if cudagraphs is not None and (
            not self._mixed_replay_graph_enabled
            or force_mixed_graph
            or capture_desc is not None
        ):
            # Every rank runs the graph that fits the largest rank's batch.
            dp_max_tokens = num_padded if dp_tokens is None else int(dp_tokens.max())
            desc = capture_desc or cudagraphs.dispatch(num_reqs, dp_max_tokens, None, 0)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE and (
                not force_mixed_graph
                or self._replay_graph_has_segments(cudagraphs, desc)
            ):
                num_padded, cg_mode = desc.num_tokens, desc.cg_mode
                run_graph = cudagraphs.run
                if dp_tokens is not None:
                    dp_tokens.fill_(num_padded)
        if force_mixed_graph:
            graph_ready = run_graph is not None
            if self.vllm_config.parallel_config.data_parallel_size > 1:
                graph_ready = self._all_dp_ranks_have_bucket(
                    num_padded if graph_ready else 0
                )
            if not graph_ready:
                return
            logger.info_once("Using mixed decoder replay graphs for resumed requests.")
            logger.debug(
                "Dispatching mixed decoder replay graph: local_tokens=%d, bucket=%d",
                num_tokens,
                num_padded,
            )
        dp_metadata = None
        if dp_tokens is not None:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config, num_padded, dp_tokens
            )
        replay_is_padding = None
        if self.pcp_size == 1 and run_graph is not None:
            replay_is_padding = self._kept_is_padding[:num_padded]
            replay_is_padding[:num_tokens].fill_(False)
            replay_is_padding[num_tokens:].fill_(True)
        kept_batch, kept_slot_mappings = self._kept_input_batch(
            input_batch, slot_mappings, kept_replay_start, kept_lens, num_padded
        )
        if self._replay_attn_groups is None:
            self._replay_attn_groups = (
                self._copy_attn_groups(attn_groups, layers.metadata_prefixes),
                self._copy_attn_groups(attn_groups, {layers.first_swa_prefix}),
            )
        replay_groups, first_swa_groups = self._replay_attn_groups
        # Replay has a different row layout from the full prompt. Both
        # replay builds use the same kept_batch even if their windows differ.
        replay_positions = PCPCachePositions() if pcp is not None else None
        attn_metadata = super().prepare_attn(
            kept_batch,
            CUDAGraphMode.NONE,
            block_tables,
            kept_slot_mappings,
            replay_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(
                self._kept_kv_start[:num_reqs], pcp_positions=replay_positions
            ),
        )
        # The first replay layer wrote every row's window KV: its window starts
        # are the batch's.
        if layers.write_batch_kv is not None:
            first_swa = layers.first_swa_prefix
            attn_metadata[first_swa] = super().prepare_attn(
                kept_batch,
                CUDAGraphMode.NONE,
                block_tables,
                kept_slot_mappings,
                first_swa_groups,
                kv_cache_config,
                model_specific_attn_metadata=ReplayAttnMetadata(
                    replay_start, pcp_positions=replay_positions
                ),
            )[first_swa]
        owner = None
        replay_context_len = None
        if (
            pcp is not None
            and self.pcp_size == 8
            and run_graph is None
            and self.vllm_config.is_dsv41_full_prefill_pcp_mooncake
            and self.vllm_config.model_config.enforce_eager
        ):
            owner = pcp.single_suffix_owner(layers.window, num_padded)
            if owner is not None:
                expected = num_padded if get_pcp_group().rank_in_group == owner else 0
                assert num_tokens == expected
                # The local list may contain two segments of one request or a
                # dummy row. Count *global* suffixes before taking its bound.
                if len(pcp.suffix_segments) == 1:
                    replay_context_len = int(pcp.global_seq_lens_cpu_upper_bound_np[0])
        layers.replay_batch = ReplayBatch(
            self._kept_rows[:num_tokens],
            create_forward_context(
                attn_metadata,
                self.vllm_config,
                dp_metadata=dp_metadata,
                cudagraph_runtime_mode=cg_mode,
                batch_descriptor=BatchDescriptor(num_tokens=num_padded),
                slot_mapping=build_slot_mappings_by_layer(
                    kept_slot_mappings, kv_cache_config
                ),
                is_padding=kept_batch.is_padding
                if self.pcp_size > 1
                else replay_is_padding,
                additional_kwargs={
                    "pcp_replay_owner": owner,
                    "pcp_replay_gathered_rows": self.pcp_size * num_padded,
                    "pcp_replay_context_len": replay_context_len,
                }
                if owner is not None
                else None,
            ),
            run_graph,
            num_padded if self.pcp_size > 1 else None,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        def prepare(desc: BatchExecutionDescriptor) -> None:
            # Capture reuses the runtime path on a dummy batch, so the graph reads
            # the buffers a real step fills.
            num_reqs = min(desc.num_tokens, self.max_num_reqs)
            self._prepare_replay_batch(
                InputBatch.make_dummy(num_reqs, desc.num_tokens, input_buffers),
                CUDAGraphMode.NONE,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(desc.num_tokens),
                attn_groups,
                kv_cache_config,
                self._replay_start[:num_reqs].zero_(),
                capture_desc=desc,
            )

        if self.replay_cudagraphs is not None:
            # profile_only captures use pre-KV-cache groups: drop the cache.
            self._replay_attn_groups = None
            self.replay_cudagraphs.capture_replay_graphs(prepare)

    def _kept_input_batch(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        replay_start: torch.Tensor,
        kept_lens: np.ndarray,
        num_padded: int,
    ) -> tuple[InputBatch, torch.Tensor]:
        """Build the sub-``InputBatch`` of each request's last ``kept_lens``
        rows, and its slot mappings.

        The kept rows follow the device boundaries minus the rows trimmed before
        them: adaptive verification resizes the decodes on the GPU alone, and
        decodes never trim. Like a microbatch's, the sub-batch describes the
        forward only; its sampling fields are carried over and must not be read.
        """
        num_reqs = input_batch.num_reqs
        num_tokens = int(kept_lens.sum())
        kept_query_start_loc_np = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(kept_lens, out=kept_query_start_loc_np[1:])
        dropped_before = self._dropped_before.copy_to_uva(
            input_batch.query_start_loc_np[: num_reqs + 1] - kept_query_start_loc_np
        )
        assert self._kept_slot_mappings is not None
        if self.pcp_size > 1:
            slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                get_pcp_group().rank_in_group
            ]
        kept_slot_mappings = self._kept_slot_mappings[:, :num_padded]
        kept_slot_mappings[:, num_tokens:].fill_(PAD_SLOT_ID)
        _gather_replay_batch_kernel[(num_reqs,)](
            input_batch.query_start_loc,
            dropped_before,
            input_batch.seq_lens,
            replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            kept_slot_mappings,
            kept_slot_mappings.stride(0),
            self._kept_kv_start,
            self.decoder_replay_layers.window,  # type: ignore[union-attr]
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
        )
        # Adaptive verification may lengthen the decodes on the device, up to
        # the batch's bound.
        max_query_len = max(int(kept_lens.max()), input_batch.max_query_len or 0)
        is_padding = input_batch.is_padding
        if self.pcp_size > 1:
            self._kept_positions[num_tokens:num_padded].zero_()
            is_padding = torch.arange(num_padded, device=self.device) >= num_tokens
            kept_slot_mappings = get_pcp_group().all_gather(
                kept_slot_mappings.contiguous(), dim=1
            )
            if not self.vllm_config.parallel_config.enable_expert_parallel:
                is_padding = (
                    get_pcp_group().all_gather(is_padding.to(torch.uint8), dim=0).bool()
                )
        kept_batch = replace(
            input_batch,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_padded,
            query_start_loc=self._kept_query_start_loc[: num_reqs + 1],
            query_start_loc_np=kept_query_start_loc_np,
            max_query_len=max_query_len,
            positions=self._kept_positions[:num_padded],
            is_padding=is_padding,
            fast_prefill=None,
        )
        return kept_batch, kept_slot_mappings

    def _agree_across_dp(
        self, needs_replay_batch: bool, num_tokens: int
    ) -> tuple[bool, torch.Tensor | None]:
        """Whether any rank needs a replay batch and, if so, each rank's token count."""
        parallel_config = self.vllm_config.parallel_config
        agreed = torch.zeros(2, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, parallel_config.data_parallel_rank] = torch.tensor(
            [needs_replay_batch, num_tokens]
        )
        if not should_skip_dp_coordination():
            dist.all_reduce(agreed, group=get_dp_group().cpu_group)
        if not agreed[0].any():
            return False, None
        return True, agreed[1]

    def _is_mixed_replay_candidate(self, input_batch: InputBatch) -> bool:
        """Whether this step mixes Decode rows with resumed Prefill replay."""
        num_reqs = input_batch.num_reqs
        is_prefilling = input_batch.is_prefilling_np[:num_reqs]
        if not is_prefilling.any() or is_prefilling.all():
            return False
        replay_starts = self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]]
        return bool((is_prefilling & (replay_starts > 0)).any())

    def _agree_mixed_replay_across_dp(
        self,
        needs_replay_batch: bool,
        force_mixed_graph: bool,
        mixed_graph_eligible: bool,
        num_tokens: int,
    ) -> tuple[bool, bool, torch.Tensor | None]:
        """Agree whether an eager mixed step may force the dedicated replay graph."""
        parallel_config = self.vllm_config.parallel_config
        rank = parallel_config.data_parallel_rank
        agreed = torch.zeros(4, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, rank] = torch.tensor(
            [
                needs_replay_batch,
                force_mixed_graph,
                mixed_graph_eligible,
                num_tokens,
            ]
        )
        if should_skip_dp_coordination():
            if force_mixed_graph and not mixed_graph_eligible:
                return False, False, None
            needs_replay_batch = needs_replay_batch or force_mixed_graph
            return (
                needs_replay_batch,
                force_mixed_graph,
                agreed[3] if needs_replay_batch else None,
            )
        dist.all_reduce(agreed, group=get_dp_group().cpu_group)
        force_requested = bool(agreed[1].any())
        if force_requested and not agreed[2].all():
            return False, False, None
        force_mixed_graph = force_requested
        needs_replay_batch = bool(agreed[0].any()) or force_mixed_graph
        return (
            needs_replay_batch,
            force_mixed_graph,
            agreed[3] if needs_replay_batch else None,
        )

    def _all_dp_ranks_have_bucket(self, local_bucket: int) -> bool:
        parallel_config = self.vllm_config.parallel_config
        if should_skip_dp_coordination():
            return local_bucket > 0
        buckets = torch.zeros(parallel_config.data_parallel_size, dtype=torch.int32)
        buckets[parallel_config.data_parallel_rank] = local_bucket
        dist.all_reduce(buckets, group=get_dp_group().cpu_group)
        return local_bucket > 0 and bool((buckets == local_bucket).all())

    @staticmethod
    def _replay_graph_has_segments(
        manager: DecoderReplayCudaGraphManager,
        descriptor: BatchExecutionDescriptor,
    ) -> bool:
        entry = manager.breakable_cg_runner.entries.get(
            BatchDescriptor(num_tokens=descriptor.num_tokens)
        )
        capture = entry.capture if entry is not None else None
        return capture is not None and capture.num_graphs >= 1

    def _copy_attn_groups(
        self, attn_groups: list[list[AttentionGroup]], prefixes: set[str]
    ) -> list[list[AttentionGroup]]:
        """Copies of the groups holding any of ``prefixes``, with builders of their
        own like a microbatch's: a builder keeps the metadata it built."""
        own_groups = []
        for groups in attn_groups:
            copies = []
            for group in groups:
                if prefixes.isdisjoint(group.layer_names):
                    continue
                copy = replace(group, metadata_builders=[])
                copy.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    group.kernel_block_size,
                )
                copies.append(copy)
            own_groups.append(copies)
        return own_groups
