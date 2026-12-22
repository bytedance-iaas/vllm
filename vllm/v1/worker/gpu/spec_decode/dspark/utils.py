# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn

import vllm.envs as envs
from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.deepseek_v4.common.eplb_util import dspark_draft_supports_eplb
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

logger = init_logger(__name__)


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    # DeepSeek-V4(.1) draft layers share the target's KV-cache layout. Other
    # DSpark architectures may use a different attention kind.
    if draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41"):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    return None


def _get_dspark_parallel_config(
    parallel_config: ParallelConfig,
    tensor_parallel_size: int,
    draft_model_config: ModelConfig,
) -> ParallelConfig:
    if (
        envs.VLLM_TK300_FP4_DECODE
        and parallel_config.enable_eplb
        and not parallel_config.enable_elastic_ep
        and not parallel_config.eplb_config.use_async
        and tensor_parallel_size == 4
        and parallel_config.data_parallel_size == 8
        and getattr(draft_model_config.hf_config, "dspark_n_routed_experts", None)
        == 128
        and draft_model_config.hf_config.model_type == "deepseek_v41"
    ):
        return replace(
            parallel_config,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            enable_elastic_ep=False,
            eplb_config=replace(
                parallel_config.eplb_config,
                num_redundant_experts=32,
            ),
        )
    enable_draft_eplb = parallel_config.enable_eplb and dspark_draft_supports_eplb(
        draft_model_config
    )
    if parallel_config.enable_eplb and not enable_draft_eplb:
        logger.warning_once(
            "EPLB is disabled for the DSpark draft model (%s). EPLB remains "
            "enabled for the target model.",
            draft_model_config.hf_config.model_type,
        )

    if enable_draft_eplb:
        return replace(
            parallel_config,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            enable_elastic_ep=False,
        )

    return replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=tensor_parallel_size,
        enable_eplb=False,
        eplb_config=replace(
            parallel_config.eplb_config,
            num_redundant_experts=0,
        ),
        enable_elastic_ep=False,
    )


def load_dspark_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.model_executor.models.utils import get_draft_quant_config
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        _should_share,
        get_target_lm_head,
        maybe_share_target_embed,
    )

    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
    )

    draft_vllm_config = replace(
        vllm_config,
        parallel_config=_get_dspark_parallel_config(
            vllm_config.parallel_config,
            speculative_config.draft_parallel_config.tensor_parallel_size,
            draft_model_config,
        ),
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=draft_attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    # VllmConfig post-init restores the target's quant config because the target
    # config is retained for DSpark's target-layer metadata, so we must override it.
    draft_vllm_config.quant_config = get_draft_quant_config(vllm_config)

    with set_model_tag("dspark_head"):
        draft_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = draft_model.model

    # DSpark consumes the selected pooled auxiliary layers. It never reads
    # the flattened HC streams used by MTP. Collapse the final streams on
    # each owner, preserving the full normalization geometry after TP gather.
    if (
        envs.VLLM_TK300_FP4_DECODE
        and speculative_config.method == "dspark"
        and vllm_config.use_v2_model_runner
        and vllm_config.lora_config is None
        and type(draft_model).__module__ == "vllm.models.deepseek_v41.nvidia.dspark"
        and type(target_inner).__module__ == "vllm.models.deepseek_v41.nvidia.model"
        and target_inner.use_sequence_parallel
        and target_inner.decoder_replay_layers is None
        and target_inner.encoder_only_boundary is None
        and target_inner.pipeline_relay is None
        and target_inner.vllm_config.parallel_config.tensor_parallel_size == 4
        and target_inner.vllm_config.parallel_config.pipeline_parallel_size == 1
        and target_inner.vllm_config.parallel_config.prefill_context_parallel_size == 1
        and target_inner.vllm_config.parallel_config.decode_context_parallel_size == 1
        and not target_inner.vllm_config.parallel_config.use_ubatching
        and len(draft_inner.target_layer_ids)
        == len(target_inner.aux_hidden_state_layers)
        == 3
        and all(
            target_inner.start_layer < i <= target_inner.end_layer
            for i in target_inner.aux_hidden_state_layers
        )
        and draft_inner.hidden_size == 5120
        and target_inner._mtp_hidden_buffer is not None
        and target_inner._mtp_hidden_buffer.shape[1] == 20480
    ):
        target_inner._mtp_hidden_buffer = None
        target_inner._dspark_collect_collapsed = True
        logger.info("DSpark skips unused MTP residual gather")

    target_vocab_size = vllm_config.model_config.get_vocab_size()

    if draft_model_config.get_vocab_size() <= target_vocab_size:
        maybe_share_target_embed(draft_model, draft_inner, target_inner)
        if (
            envs.VLLM_TK300_FP4_DECODE
            and target_vocab_size == 129280
            and vllm_config.parallel_config.tensor_parallel_size == 4
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and not vllm_config.parallel_config.use_ubatching
            and type(draft_model).__module__ == "vllm.models.deepseek_v41.nvidia.dspark"
        ):
            from vllm.distributed.parallel_state import get_tp_group

            if _cache_remote_rows(
                target_inner,
                draft_inner,
                get_tp_group(),
                vllm_config.lora_config,
            ):
                logger.info("Shared TP4 BF16 token embedding available locally")

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(draft_model, "lm_head", None)
    draft_output_vocab_size = (
        getattr(draft_model_config.hf_config, "draft_vocab_size", None)
        or draft_model_config.get_vocab_size()
    )
    if (
        target_lm_head is not None
        and draft_output_vocab_size == target_vocab_size
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if draft_lm_head is not None:
            del draft_model.lm_head
        draft_model.lm_head = target_lm_head

    return draft_model


def _cache_remote_rows(target, draft, tp, adapters):
    # The two paths must share exactly one unpadded BF16 table. Avoid a
    # second copy per path. Keep the sharded weight and all logits intact.
    import torch

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if tp.world_size != 4 or adapters is not None:
        return False
    module = getattr(target, "embed_tokens", None)
    v, h = 129280, 5120
    local = v // 4
    same = type(module) is VocabParallelEmbedding and module is getattr(
        draft, "embed_tokens", None
    )
    if same:
        assert module is not None
        limits = module.shard_indices
        same = (
            module.use_fused_embedding
            and module.reduce_results
            and module.parallel_group is None
            and module.tp_size == 4
            and module.tp_rank == tp.rank_in_group
            and module.num_embeddings == module.org_vocab_size == v
            and limits.org_vocab_start_index == tp.rank_in_group * local
            and limits.org_vocab_end_index == (tp.rank_in_group + 1) * local
            and limits.num_org_vocab_padding == 0
            and limits.added_vocab_start_index == limits.added_vocab_end_index
            and module.weight.is_cuda
            and module.weight.dtype == torch.bfloat16
            and module.weight.is_contiguous()
            and module.weight.shape == (local, h)
        )
    # Resolve the same eligibility on every rank before any weight exchange.
    allowed = torch.tensor([int(same)], device="cuda", dtype=torch.int32)
    torch.distributed.all_reduce(allowed, group=tp.device_group)
    if int(allowed.item()) != 4:
        return False
    # Additional storage is exactly three shards per rank. Read the owner's
    # shard in place, keeping the parameter and any tied weight unchanged.
    assert module is not None
    peer = module.weight.new_empty((v - local, h))
    for source in range(4):
        if tp.rank_in_group == source:
            buf = module.weight.detach()
        else:
            offset = source - int(source > tp.rank_in_group)
            buf = peer.narrow(0, offset * local, local)
        torch.distributed.broadcast(
            buf,
            src=torch.distributed.get_global_rank(tp.device_group, source),
            group=tp.device_group,
        )
    # Only for a fixed inference checkpoint. Rebuild at each model load.
    module.register_buffer("_tk300_peer_rows", peer, persistent=False)
    return True
