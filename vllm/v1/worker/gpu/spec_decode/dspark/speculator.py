# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of ``num_speculative_tokens`` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly ``N =
    num_speculative_tokens`` query tokens (anchor + N-1 noise), NOT ``1 + N``.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and ``sample_pos = query_pos + 1``
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the ``sample_from_anchor`` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash ``1 + N`` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.
"""

from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, get_kv_cache_spec_sliding_window
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.tk300 import (
    _quantize_proposal,
    _sample_sparse_draft,
)
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Whether to sample from the anchor position. When True, uses anchor-as-first
        # (N slots, each position predicts the next token). When False, uses 1+N
        # fill-in block (anchor is a bonus token).
        self.sample_from_anchor = getattr(
            self.draft_model_config.hf_config, "sample_from_anchor", True
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        self._has_combined_aux = (
            envs.VLLM_TK300_FP4_DECODE
            and self._use_local_aux_projection(target_model, model)
        )
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.draft_logits is not None and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits.dtype,
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.use_confidence_head:
            # The acceptance estimator is not needed when a trained confidence head
            # is available.
            self.use_acceptance_estimator = False
        self._subset_tp = None
        self._last_support = None
        self._integer_draft = None
        if not envs.VLLM_TK300_FP4_DECODE:
            return model

        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if (
            tp.world_size == 4
            and self.vocab_size == 129280
            and self.speculative_config.draft_parallel_config.tensor_parallel_size == 4
            and type(model).__module__ == "vllm.models.deepseek_v41.nvidia.dspark"
            and type(model).__name__ == "DSparkDeepseekV4ForCausalLM"
            and self.use_confidence_head
            and self._draft_topk is None
            and self.draft_logits is not None
            and self.draft_watermarker is None
            and self._d2t_scatter_index is None
            and not hasattr(model, "apply_output_logit_transform")
            and self.dcp_size == 1
            and self.vllm_config.parallel_config.prefill_context_parallel_size == 1
        ):
            w2 = model.model.markov_head.markov_w2.weight
            head = model.lm_head.weight
            if (
                w2.is_contiguous()
                and w2.dtype == head.dtype == torch.bfloat16
                and model.logits_processor.head_dtype in (None, torch.bfloat16)
                and model.logits_processor.soft_cap is None
                and model.logits_processor.scale == 1.0
                and w2.shape == (129280, 256)
                and head.shape == (32320, 5120)
            ):
                self._subset_tp = tp
                logger.info("DSpark compact Markov proposal exchange enabled")
        if (
            self._subset_tp is not None
            and self.num_speculative_steps == 4
            and self.draft_logits is not None
            and self.draft_logits.is_contiguous()
            and self.draft_logits.dtype == torch.bfloat16
            and self.draft_logits.shape[1:] == (4, 129280)
        ):
            self._last_support = self.draft_logits.new_full(
                (*self.draft_logits.shape[:2], 4 * 512),
                -1,
                dtype=torch.int32,
            )
            logger.info("DSpark packed support sampling enabled")
            logger.info("DSpark proposal rescaling active")
        projection = getattr(model, "logits_processor", None)
        if (
            projection is not None
            and projection.soft_cap is None
            and projection.scale == 1.0
            and projection.head_dtype in (None, torch.bfloat16)
            and getattr(model.lm_head, "weight", None) is not None
            and model.lm_head.weight.dtype == torch.bfloat16
            and model.lm_head.weight.shape == (32320, 5120)
            and model.lm_head.weight.is_contiguous()
        ):
            # The target and draft may share the original projection. Never
            # edit either module or its weight; retain only a separate cache.
            self._integer_draft = _quantize_proposal(model.lm_head.weight.detach())
            logger.info("Created separate signed INT8 draft projection")
        return model

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        # DSV4.1 decoder-side SWA bounded replay, where draft context is never
        # attended beyond the fixed window at the end. Adaptive verification
        # splits the leading verification requests on the GPU only; they are
        # never trimmed, so the CPU row selection holds.
        windows = [
            get_kv_cache_spec_sliding_window(group.kv_cache_spec)
            for gid in self.draft_kv_cache_group_ids
            for group in self.attn_groups[gid]
        ]
        self.context_window: int | None = None
        if (
            windows
            and getattr(model_state, "decoder_replay_layers", None) is not None
            and all(
                isinstance(window, int) and window >= self.num_speculative_steps + 1
                for window in windows
            )
            and len(set(windows)) == 1
            and self.vllm_config.cache_config.swa_bounded_replay
        ):
            self.context_window = windows[0]
        # Rows of each request's trailing window (see _context_rows).
        self._context_row_pool = UvaBufferPool(self.max_num_tokens, torch.int64)

    def _use_local_aux_projection(self, target_model, draft):
        # The model owner sets the auxiliary layers before DSpark is loaded.
        # No PP/CP, partial layer relay, bounded replay, or alternate draft ABI.
        target = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        m = getattr(target, "model", None)
        if (
            m is None
            or type(m).__module__ != "vllm.models.deepseek_v41.nvidia.model"
            or type(draft).__module__ != "vllm.models.deepseek_v41.nvidia.dspark"
            or not m.use_sequence_parallel
            or m.decoder_replay_layers is not None
            or m.encoder_only_boundary is not None
            or m.pipeline_relay is not None
            or m._mtp_hidden_buffer is not None
            or m.vllm_config.lora_config is not None
        ):
            return False
        p = m.vllm_config.parallel_config
        if (
            p.tensor_parallel_size != 4
            or p.pipeline_parallel_size != 1
            or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1
            or p.use_ubatching
            or self._aux_staging is None
            or self._aux_staging.shape[1] != 15360
            or draft.model.hidden_size != 5120
            or type(draft.model.main_proj).__name__ != "ReplicatedLinear"
            or self.speculative_config.draft_parallel_config.tensor_parallel_size != 4
            or len(m.aux_hidden_state_layers) != 3
            or not all(
                m.start_layer < i <= m.end_layer for i in m.aux_hidden_state_layers
            )
        ):
            return False
        # Bind the replicated row-wise function, never register a new submodule.
        # Only the auxiliary draft features flow through this projection.
        m._sp_aux_combine = draft.model.combine_hidden_states
        self._aux_staging = None
        logger.info("DSpark TP4 local auxiliary projection enabled")
        return True

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        if not self._has_combined_aux:
            return super()._store_hidden_states(
                num_tokens,
                last_hidden_states,
                aux_hidden_states,
                num_graph_tokens,
            )
        # Full graph and eager tail consume the same buffer. _aux_staging=None
        # disables the second projection inside the inherited draft graph.
        assert self._aux_staging is None
        assert aux_hidden_states is not None and len(aux_hidden_states) == 1
        combined = aux_hidden_states[0]
        assert combined.shape[1] == self.hidden_states.shape[1]
        assert combined.shape[0] >= num_tokens
        self.hidden_states[:num_tokens].copy_(combined[:num_tokens])

    def _context_rows(self, input_batch: InputBatch) -> torch.Tensor | None:
        """Target rows whose draft context KV can still be read, or None for all.

        With a sliding-window drafter, a request's context beyond its last
        ``context_window`` scheduled tokens is never attended (and under the
        target's decoder-side replay was never computed), so it is skipped.
        """
        window = self.context_window
        if window is None or input_batch.num_reqs == 0:
            return None
        query_start_loc = input_batch.query_start_loc_np[: input_batch.num_reqs + 1]
        lens = np.diff(query_start_loc)
        if lens.max() <= window:
            return None
        keep = np.minimum(lens, window)
        # Kept row r of request i is window_start[i] + (r - kept_start[i]).
        window_start = query_start_loc[1:] - keep
        kept_start = np.cumsum(keep) - keep
        rows = np.repeat(window_start - kept_start, keep) + np.arange(int(keep.sum()))
        return self._context_row_pool.copy_to_uva(rows)

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = logits.argmax(dim=-1)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sampler = (
            gumbel_sample
            if self.draft_watermarker is None
            else self.draft_watermarker.sample
        )
        return sampler(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
        )

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self._subset_tp is not None and self.pcp_manager is None and num_reqs >= 8:
            _sample_sparse_draft(
                self, num_reqs, head_hidden, self._subset_tp, 512, False
            )
            return
        if self._last_support is not None:
            self._last_support[:, :, 0].fill_(-1)
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return
        # A draft model can run the Markov steps below with its own kernels.
        # It returns False, having done nothing, for a step that the loop
        # below must run.
        sample_sequential = getattr(self.model, "sample_sequential", None)
        if sample_sequential is not None and sample_sequential(
            self, num_reqs, head_hidden
        ):
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        for i in range(n_spec):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed = self.model.markov_embed(prev)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i] + bias
            if hasattr(self.model, "apply_output_logit_transform"):
                logits_i = self.model.apply_output_logit_transform(logits_i)
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to ``-inf``. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        for i in range(n_spec):
            markov_embed = self.model.markov_embed(prev)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed,
                base_logits[:, i],
                base_values[:, i],
                draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._sample_sequential(num_reqs, head_hidden)
