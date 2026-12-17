# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate vLLM KV cache metadata for native offloading backends."""

import math
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import (
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheGroupRole,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec


# Full-Prefill PCP8 certifies these source-layer spans. SWA and the DSpark
# ring are reconstructed or handed off by the existing runtime paths.
_DSV41_PCP_SOURCE_LAYERS = {
    f"language_model.model.layers.{layer}.attn{suffix}"
    for layer in (2, 8, 14, 20)
    for suffix in ("", ".indexer.k_cache")
}
_DSV41_PCP_PAYLOAD_RANGES = (
    (0, 37376),
    (37440, 74816),
    (74880, 112256),
    (112320, 120768),
    (120960, 129408),
    (129600, 138048),
    (138240, 212992),
    (213120, 230016),
)
# SM120 inline NVFP4 compressed KV with the FP8 Indexer. Each source
# page is aligned to 512 B; contiguous spans are coalesced by the mapper.
_DSV41_PCP_INLINE_NVFP4_PAYLOAD_RANGES = (
    (0, 63744),
    (64000, 72448),
    (72704, 81152),
    (81408, 135168),
)
_DSV41_PCP_INLINE_NVFP4_MXFP4_PAYLOAD_RANGES = (
    (0, 59648),
    (59904, 64256),
    (64512, 68864),
    (69120, 114688),
)


def _mixed_indexer_plan(
    kv_cache_config: "KVCacheConfig",
    main: "KVCacheGroupSpec",
    indexer: "KVCacheGroupSpec",
    stride: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Pack only source layers. Never copy a whole row shared with SWA."""
    half = "language_model.model.layers.20.attn.indexer.k_cache"
    if set(indexer.layer_names) != {half} or set(main.layer_names) != (
        _DSV41_PCP_SOURCE_LAYERS - {half}
    ):
        raise ValueError(
            f"Unexpected MXFP4 layers: {main.layer_names}, {indexer.layer_names}"
        )
    pages = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        for i, name in enumerate(tensor.layers):
            if name not in _DSV41_PCP_SOURCE_LAYERS:
                continue
            start = tensor.offset + i * tensor.layer_stride
            size = tensor.packed_page_payload_bytes
            expected = (
                4352
                if name.endswith("k_cache")
                else (36864 if name.endswith(".20.attn") else 18432)
            )
            if (
                name in pages
                or tensor.block_stride != stride
                or size != expected
                or start < 0
                or start + size > stride
            ):
                raise ValueError(
                    f"Invalid MXFP4 payload {name}: {start=} {size=} {stride=}"
                )
            pages[name] = (start, size)
    plan = []
    offset = 0
    for name in sorted(_DSV41_PCP_SOURCE_LAYERS):
        start, size = pages[name]
        for selector in (1, 2) if name == half else (0,):
            plan.append((selector, start, offset, size))
            offset += size
    return tuple(plan)


def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:
    if kv_cache_config.hisparse_host_num_blocks is None:
        return kv_cache_config.prefix_cacheable_group_ids
    return tuple(
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
    )


def _group_kv_bytes_per_block(group: "KVCacheGroupSpec") -> int:
    """Return the physical bytes occupied by one block of a cache group.

    Worker configs may retain ``UniformTypeKVCacheSpecs`` while scheduler
    configs flatten that wrapper to one representative per-layer spec.  Keep
    the result invariant across those two representations.
    """
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return spec.page_size_bytes
    return spec.page_size_bytes * len(group.layer_names)


def _packed_group_byte_ranges(
    kv_cache_config: "KVCacheConfig",
    selected_groups: tuple[tuple[int, "KVCacheGroupSpec"], ...],
    worker_block_bytes: int,
) -> tuple[tuple[int, tuple[tuple[int, int], ...]], ...]:
    layers: dict[str, tuple[int, int]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        payload = tensor.packed_page_payload_bytes
        if payload is None or tensor.block_stride != worker_block_bytes:
            continue
        for index, layer_name in enumerate(tensor.layers):
            start = tensor.offset + index * tensor.layer_stride
            layers[layer_name] = (start, start + payload)

    groups = []
    for group_id, group in selected_groups:
        ranges: list[tuple[int, int]] = []
        for start, end in sorted(layers[name] for name in group.layer_names):
            if ranges and start == ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))
        groups.append((group_id, tuple(ranges)))
    return tuple(groups)


def get_sliding_window_size_in_chunks(
    kv_cache_spec: KVCacheSpec, tokens_per_chunk: int
) -> int | None:
    if isinstance(kv_cache_spec, SlidingWindowSpec):
        assert kv_cache_spec.sliding_window > 0
        return max(
            cdiv(kv_cache_spec.sliding_window, tokens_per_chunk),
            cdiv(
                kv_cache_spec.sliding_window - 1 + kv_cache_spec.extra_retained_tokens,
                tokens_per_chunk,
            ),
        )

    if isinstance(kv_cache_spec, ChunkedLocalAttentionSpec):
        # Attention never reaches back past one chunk
        assert kv_cache_spec.attention_chunk_size > 0
        return cdiv(kv_cache_spec.attention_chunk_size, tokens_per_chunk)

    if isinstance(kv_cache_spec, MambaSpec):
        # Mamba depends on a single state
        return 1

    assert isinstance(kv_cache_spec, FullAttentionSpec)
    return None


def build_offloading_config(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    *,
    dsv41_full_prefill_pcp: bool = False,
) -> OffloadingConfig:
    """Translate vLLM configuration into the native offloading boundary."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.engine_id is not None
    engine_id = kv_transfer_config.engine_id

    parallel_config = vllm_config.parallel_config
    selected_groups = tuple(
        (group_id, kv_cache_config.kv_cache_groups[group_id])
        for group_id in get_offloading_group_ids(kv_cache_config)
    )
    if not selected_groups:
        raise ValueError("KV offloading found no eligible cache groups.")

    group_tokens_per_block = tuple(
        resolve_dcp_kv_block_size(
            group.kv_cache_spec, parallel_config.decode_context_parallel_size
        )
        for _, group in selected_groups
    )
    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for tokens_per_block in group_tokens_per_block:
        assert tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )

    mixed_indexer_group_id = None
    mixed_page_plan = ()
    if (
        dsv41_full_prefill_pcp
        and extra_config.get("packed_pcp_single_copy_host") is True
        and extra_config.get("dsv41_sm120_inline_nvfp4_layout") is True
        and vllm_config.cache_config.cache_dtype == "nvfp4_ds_mla"
        and vllm_config.attention_config.indexer_kv_dtype == "mxfp4"
        and sorted(group_tokens_per_block) == [64, 128]
    ):
        # Keep both physical tables in the scheduler. Expose just one
        # atomic 128-token key and slot to the offload manager.
        mixed_indexer_group_id, indexer = selected_groups[
            group_tokens_per_block.index(64)
        ]
        primary = selected_groups[group_tokens_per_block.index(128)]
        selected_groups = (primary,)
        group_tokens_per_block = (128,)

    blocks_per_chunk = 1
    blocks_per_chunk_config = extra_config.get("blocks_per_chunk")
    tokens_per_chunk = extra_config.get("block_size")

    if blocks_per_chunk_config is not None and tokens_per_chunk is not None:
        raise ValueError(
            "Specify only one of 'block_size' or 'blocks_per_chunk' "
            "in kv_connector_extra_config."
        )

    if blocks_per_chunk_config is not None:
        blocks_per_chunk = int(blocks_per_chunk_config)

        if blocks_per_chunk <= 0:
            raise ValueError("'blocks_per_chunk' must be greater than 0.")

    elif tokens_per_chunk is not None:
        tokens_per_chunk_int = int(tokens_per_chunk)

        unique_tokens_per_block = set(group_tokens_per_block)

        assert len(unique_tokens_per_block) == 1, (
            "If 'block_size' is specified in kv_connector_extra_config, "
            "there must be at least one KV cache group, "
            "and all groups must have the same block size."
        )

        tokens_per_block = unique_tokens_per_block.pop()
        if tokens_per_chunk_int % tokens_per_block == 0:
            blocks_per_chunk = tokens_per_chunk_int // tokens_per_block
        else:
            raise ValueError(
                f"'block_size'={tokens_per_chunk_int} in kv_connector_extra_config "
                f"must be a multiple of the GPU KV cache block size "
                f"({tokens_per_block} tokens). Use "
                f"{round_up(tokens_per_chunk_int, tokens_per_block)} instead, or set "
                f"'blocks_per_chunk' to express the chunk size in blocks."
            )

    groups = tuple(
        OffloadingGroupConfig(
            group_id=group_id,
            tokens_per_block=tokens_per_block,
            layer_names=tuple(group.layer_names),
            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(
                next(iter(iter_layer_specs(group.kv_cache_spec))),
                tokens_per_block * blocks_per_chunk,
            ),
        )
        for (group_id, group), tokens_per_block in zip(
            selected_groups, group_tokens_per_block
        )
    )

    worker_kv_bytes_per_block = 0
    if (
        kv_cache_config.hisparse_host_num_blocks is None
        and kv_cache_config.num_blocks > 0
        and kv_cache_config.kv_cache_tensors
    ):
        # Scratch filtering must preserve the scheduler/worker allocation stride.
        # Every KVCacheTensor describes placement within the same backing allocation,
        # so its size is the total, not a per-tensor share.
        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size
        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks
    elif kv_cache_config.num_blocks > 0:
        worker_kv_bytes_per_block = sum(
            _group_kv_bytes_per_block(group) for _, group in selected_groups
        )

    single_group_spec = (
        kv_cache_config.kv_cache_groups[0].kv_cache_spec
        if len(kv_cache_config.kv_cache_groups) == 1
        else None
    )
    replicated_layout = (
        vllm_config.model_config.use_mla
        and parallel_config.tensor_parallel_size > 1
        and kv_cache_config.kv_tp_replicas == parallel_config.tensor_parallel_size
        and worker_kv_bytes_per_block > 0
        # Safe MVP boundary: TP-only, no other parallel axes.
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        # Shared /dev/shm mmap layout is single-node mp only.
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.nnodes_within_dp == 1
    )

    canonical_layout = bool(extra_config.get("canonical_layout", False))

    # Only a single non-MLA full-attention group with genuinely head-sharded
    # pages is parallelism-invariant: replicated latent or GQA heads,
    # per-token-head scales, CP token sharding, and the V2 model runner's
    # layout are all excluded.
    is_parallelism_agnostic = (
        not vllm_config.use_v2_model_runner
        and single_group_spec is not None
        and isinstance(single_group_spec, FullAttentionSpec)
        and not isinstance(single_group_spec, MLAAttentionSpec)
        and single_group_spec.num_kv_heads * parallel_config.tensor_parallel_size
        == vllm_config.model_config.get_total_num_kv_heads()
        and not single_group_spec.kv_quant_mode.is_per_token_head
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
    )
    # Canonical pages are topology-free, so the gate widens to every config
    # whose mappings derive portable, group by group; certification happens
    # per layer at registration and create_worker fails closed on this flag.
    if canonical_layout and not is_parallelism_agnostic:
        tp_size = parallel_config.tensor_parallel_size
        total_kv_heads = vllm_config.model_config.get_total_num_kv_heads()

        def spec_certifiable(spec: KVCacheSpec) -> bool:
            """Conservative static mirror of _layer_mapping's per-layer checks."""
            if not isinstance(spec, AttentionSpec):
                return False
            if spec.kv_quant_mode.is_per_token_head:
                return False
            if type(spec) is MLAAttentionSpec:
                return (
                    spec.tokens_per_state == 1
                    and spec.real_page_size_bytes % spec.block_size == 0
                )
            if isinstance(spec, (SlidingWindowMLASpec, MLAAttentionSpec)):
                return False
            if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                return False
            return (
                total_kv_heads % tp_size == 0 or tp_size % total_kv_heads == 0
            ) and spec.num_kv_heads == max(1, total_kv_heads // tp_size)

        # UniformTypeKVCacheSpecs groups (e.g. MLA plus its DSA indexer) hold
        # one spec per layer; certify per layer, as the mapping derivation does.
        layer_specs = [
            spec
            for group in kv_cache_config.kv_cache_groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        ]
        is_parallelism_agnostic = (
            len(layer_specs) > 0
            and all(spec_certifiable(spec) for spec in layer_specs)
            and parallel_config.decode_context_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.world_size == tp_size
        )

    if canonical_layout:
        replicated_layout = (
            is_parallelism_agnostic
            and all(
                type(spec) is MLAAttentionSpec
                for _, group in selected_groups
                for spec in iter_layer_specs(group.kv_cache_spec)
            )
            and parallel_config.nnodes_within_dp == 1
            and (
                parallel_config.world_size == 1
                or parallel_config.distributed_executor_backend == "mp"
            )
        )

    packed_ranges = ()
    packed_pcp_replicated_groups = ()
    packed_pcp_single_copy_host = extra_config.get("packed_pcp_single_copy_host", False)
    if not isinstance(packed_pcp_single_copy_host, bool):
        raise ValueError("packed_pcp_single_copy_host must be boolean")
    secondary_tiers = extra_config.get("secondary_tiers", [])
    if packed_pcp_single_copy_host and not isinstance(secondary_tiers, list):
        raise ValueError("Single-copy PCP Host L2 requires a list of secondary tiers")
    eic_tiers = [
        tier
        for tier in secondary_tiers
        if tier.get("type") == "eic"
    ]
    if eic_tiers or packed_pcp_single_copy_host:
        if (
            canonical_layout
            or replicated_layout
            or parallel_config.pipeline_parallel_size != 1
            or parallel_config.nnodes_within_dp != 1
        ):
            if eic_tiers:
                raise ValueError("EIC requires a single-node direct packed layout")
            raise ValueError("Single-copy PCP Host L2 requires a single-node packed layout")
        try:
            packed_ranges = _packed_group_byte_ranges(
                kv_cache_config, selected_groups, worker_kv_bytes_per_block
            )
        except KeyError as error:
            if eic_tiers:
                raise ValueError("Missing effective packed KV range for EIC") from error
            raise ValueError("Missing effective packed KV range for Host L2") from error
        if mixed_indexer_group_id is not None:
            if (
                blocks_per_chunk != 1
                or len(eic_tiers) != 1
                or (
                    eic_tiers[0].get("protocol_version") != "v5"
                    or not eic_tiers[0].get("atomic_page_publish")
                )
            ):
                raise ValueError("Mixed MXFP4 requires atomic EIC v5 pages")
            main_id, main = selected_groups[0]
            mixed_page_plan = _mixed_indexer_plan(
                kv_cache_config, main, indexer, worker_kv_bytes_per_block
            )
            payload = sum(span[3] for span in mixed_page_plan)
            # The host stores a full logical page, even when the overlaid
            # physical GPU row accommodates only one of its source groups.
            worker_kv_bytes_per_block = payload
            packed_ranges = ((main_id, ((0, payload),)),)
            packed_pcp_replicated_groups = (main_id,)
        elif (
            (
                dsv41_full_prefill_pcp
                or (
                    parallel_config.world_size == 1
                    and any(tier.get("protocol_version") == "v5" for tier in eic_tiers)
                )
            )
            and blocks_per_chunk == 1
            and tokens_per_hash == 128
        ):
            is_inline_nvfp4 = (
                extra_config.get("dsv41_sm120_inline_nvfp4_layout") is True
                and vllm_config.cache_config.cache_dtype == "nvfp4_ds_mla"
                and worker_kv_bytes_per_block % math.lcm(528, 288) == 0
            )
            expected_spans = ()
            if is_inline_nvfp4:
                expected_spans = (
                    _DSV41_PCP_INLINE_NVFP4_MXFP4_PAYLOAD_RANGES
                    if vllm_config.attention_config.indexer_kv_dtype == "mxfp4"
                    else _DSV41_PCP_INLINE_NVFP4_PAYLOAD_RANGES
                )
            elif worker_kv_bytes_per_block == 230400:
                expected_spans = _DSV41_PCP_PAYLOAD_RANGES
            packed_pcp_replicated_groups = tuple(
                group.group_id
                for group, (group_idx, spans) in zip(groups, packed_ranges, strict=True)
                if group.group_id == group_idx
                and group.tokens_per_block == 128
                and set(group.layer_names) == _DSV41_PCP_SOURCE_LAYERS
                and spans == expected_spans
            )
    if packed_pcp_single_copy_host:
        if not packed_pcp_replicated_groups or len(packed_pcp_replicated_groups) != len(
            groups
        ):
            raise ValueError("Single-copy PCP Host L2 requires certified packed KV groups")
        if secondary_tiers and (
            len(secondary_tiers) != 1
            or len(eic_tiers) != 1
            or not eic_tiers[0].get("canonical_replicated_pages")
        ):
            raise ValueError("Single-copy PCP Host L2 requires the certified EIC layout")

    kv_events_config = vllm_config.kv_events_config
    cache_dtype = (
        vllm_config.model_config.dtype
        if vllm_config.cache_config.cache_dtype == "auto"
        else vllm_config.cache_config.cache_dtype
    )

    return OffloadingConfig(
        groups=groups,
        mixed_indexer_group_id=mixed_indexer_group_id,
        mixed_page_plan=mixed_page_plan,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=(
            kv_events_config is not None and kv_events_config.enable_kv_cache_events
        ),
        extra_config=extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name=vllm_config.model_config.model,
            dtype=str(cache_dtype).removeprefix("torch."),
            max_model_len=vllm_config.model_config.max_model_len,
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
        ),
        parallel=OffloadingParallelConfig(
            rank=parallel_config.rank,
            world_size=parallel_config.world_size,
            tp_size=parallel_config.tensor_parallel_size,
            pp_size=parallel_config.pipeline_parallel_size,
            pcp_size=parallel_config.prefill_context_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            data_parallel_index=parallel_config.data_parallel_index,
            data_parallel_size=parallel_config.data_parallel_size,
            data_parallel_rank_local=parallel_config.data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,
        packed_group_byte_ranges=packed_ranges,
        packed_pcp_replicated_groups=packed_pcp_replicated_groups,
        packed_pcp_single_copy_host=packed_pcp_single_copy_host,
    )
