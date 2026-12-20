# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 FlashInfer sparse MLA backend."""

import functools
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v4.nvidia.ops.o_proj import compute_fp8_einsum_recipe
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.common.ops import (
    build_flashinfer_mixed_sparse_indices,
    compute_global_topk_indices_and_lens,
)
from vllm.models.deepseek_v41.common.ops.cache_utils import _remap_flashinfer_index
from vllm.models.deepseek_v41.nvidia.ops.o_proj import (
    dsv41_o_proj,
    register_dsv41_o_proj_warmup,
)
from vllm.models.deepseek_v41.nvidia.ops.sm120_nvfp4_attention import (
    merge_sm120_nvfp4_attention,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
    DeepseekV41SparseSWAMetadataBuilder,
    PCPCachePositions,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_sparse_mla_dsv4
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_dspark_swa_index_width,
)
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWABackend

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)

_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 128 * 1024 * 1024
_flashinfer_dsv4_workspace_by_device: dict[torch.device, torch.Tensor] = {}


def _get_flashinfer_dsv4_workspace(device: torch.device) -> torch.Tensor:
    workspace = _flashinfer_dsv4_workspace_by_device.get(device)
    if workspace is None:
        workspace = torch.zeros(
            _FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,
            dtype=torch.uint8,
            device=device,
        )
        _flashinfer_dsv4_workspace_by_device[device] = workspace
    return workspace


def _packed_block_span(pool: torch.Tensor) -> int:
    """Per-block stride of ``pool`` in tokens (``stride(0)//stride(-2)``): ==
    block_size for unpacked KV, larger when packed (#44577). Raises if not
    token-aligned."""
    block_stride = pool.stride(0)
    token_stride = pool.stride(-2)
    if block_stride % token_stride != 0:
        raise NotImplementedError(
            "FLASHINFER_MLA_SPARSE_DSV4 packed KV requires the per-block stride "
            f"({block_stride}) to be a multiple of the per-token stride "
            f"({token_stride}); this layout is not supported yet."
        )
    return block_stride // token_stride


@functools.cache
def _flashinfer_has_inline_swa() -> bool:
    from flashinfer.decode import trtllm_batch_decode_sparse_mla_dsv4

    param = inspect.signature(trtllm_batch_decode_sparse_mla_dsv4).parameters.get(
        "kv_cache_format"
    )
    return param is not None and "fp8_dsv41_inline" in str(param.annotation)


def _as_single_row_pages(cache: torch.Tensor, block_span: int) -> torch.Tensor:
    # For a one-row page, FlashInfer's footer-scale layout is byte-identical
    # to an inline record. Keep the same row offsets through packed blocks.
    blocks, rows_per_block, record_bytes = cache.shape
    rows = (blocks - 1) * block_span + rows_per_block
    return cache.as_strided((rows, 1, record_bytes), (record_bytes, record_bytes, 1))


@triton.jit
def _mixed_decode_remap(
    swa_indices,
    swa_rows,
    extra_indices,
    extra_rows,
    num_swa,
    num_extra,
    swa_page: tl.constexpr,
    swa_span: tl.constexpr,
    extra_page: tl.constexpr,
    extra_span: tl.constexpr,
    TILE: tl.constexpr,
):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    if tl.program_id(1) == 0:
        mask = offset < num_swa
        slots = tl.load(swa_indices + offset, mask, other=-1)
        slots = _remap_flashinfer_index(slots, swa_page, swa_span)
        tl.store(swa_rows + offset, slots, mask)
    else:
        mask = offset < num_extra
        slots = tl.load(extra_indices + offset, mask, other=-1)
        slots = _remap_flashinfer_index(slots, extra_page, extra_span)
        tl.store(extra_rows + offset, slots, mask)


@functools.cache
def _cake_prefill_chunk_rows(
    device: torch.device, heads: int, compressed_topk: int, swa_topk: int
) -> int:
    if (heads, compressed_topk, swa_topk) != (64, 512, 128):
        return 128
    props = torch.cuda.get_device_properties(device)
    # The pinned Cake plan was enumerated at every tail width through 2048.
    if (props.major, props.minor) == (12, 0) and props.multi_processor_count in (
        110,
        188,
    ):
        return 2048
    return 128


def _run_nvfp4_cake_attention(
    query: torch.Tensor,
    swa: torch.Tensor,
    extra: torch.Tensor,
    swa_indices: torch.Tensor,
    extra_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    is_decode: bool = False,
    expand_prefill_chunks: bool = False,
) -> None:
    swa_indices = swa_indices.reshape(query.shape[0], -1).contiguous()
    extra_indices = extra_indices.reshape(query.shape[0], -1).contiguous()
    swa_page, extra_page = swa.shape[1], extra.shape[1]
    swa_span, extra_span = _packed_block_span(swa), _packed_block_span(extra)
    if swa_span != swa_page or extra_span != extra_page:
        swa_rows = torch.empty_like(swa_indices)
        extra_rows = torch.empty_like(extra_indices)
        tile = 256
        _mixed_decode_remap[
            (triton.cdiv(max(swa_rows.numel(), extra_rows.numel()), tile), 2)
        ](
            swa_indices,
            swa_rows,
            extra_indices,
            extra_rows,
            swa_rows.numel(),
            extra_rows.numel(),
            swa_page,
            swa_span,
            extra_page,
            extra_span,
            tile,
        )
        swa_indices, extra_indices = swa_rows, extra_rows
    logger.info_once("Using FlashInfer V4.1 mixed FP4 attention with Cake.")
    swa_view = _as_single_row_pages(swa, swa_span)
    extra_view = _as_single_row_pages(extra, extra_span)
    chunk_rows = 128
    if expand_prefill_chunks:
        chunk_rows = _cake_prefill_chunk_rows(
            query.device, query.shape[1], extra_indices.shape[1], swa_indices.shape[1]
        )
    # Dispatch against the same slices as FlashInfer. A long prefill can
    # contain several supported tiles followed by an unsupported tail.
    tune = envs.VLLM_ENABLE_DSV41_SM120_SPARSE_MLA_TUNING and (
        query.shape[0] <= chunk_rows if is_decode else expand_prefill_chunks
    )
    if tune:
        from vllm.models.deepseek_v41.nvidia.ops.sm120_cake import (
            try_tuned_cake_decode,
        )

    for start in range(0, query.shape[0], chunk_rows):
        chunk = slice(start, start + chunk_rows)
        if tune and try_tuned_cake_decode(
            query[chunk],
            swa_view,
            extra_view,
            swa_indices[chunk],
            extra_indices[chunk],
            swa_lengths[chunk],
            extra_lengths[chunk],
            output[chunk],
            workspace,
            sink,
            scale,
            prefill=not is_decode,
        ):
            if not is_decode:
                logger.info_once("Using tuned SM120 Cake for V4.1 prefill.")
            continue
        flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
            query=query[chunk],
            swa_kv_cache=swa_view,
            workspace_buffer=workspace,
            sparse_indices=swa_indices[chunk],
            compressed_kv_cache=extra_view,
            out=output[chunk],
            bmm1_scale=scale,
            sinks=sink,
            kv_layout="NHD",
            swa_topk_lens=swa_lengths[chunk],
            extra_sparse_indices=extra_indices[chunk],
            extra_sparse_topk_lens=extra_lengths[chunk],
            backend="cake",
            kv_cache_format="fp8_dsv41_fp4_ca",
        )


# Sparse MLA h_q counts accepted natively (flashinfer>=0.6.14, #3545).
_SPARSE_MLA_SUPPORTED_Q_HEADS = (8, 16, 32, 64, 128)


def _pad_to_supported_q_heads(num_heads: int) -> int:
    for supported in _SPARSE_MLA_SUPPORTED_Q_HEADS:
        if num_heads <= supported:
            return supported
    raise ValueError(
        f"DeepseekV4 FlashInfer MLA Sparse does not support {num_heads} heads "
        "(sparse MLA kernel requires h_q in {8, 16, 32, 64, 128})."
    )


def _required_sm120_sparse_topk(vllm_config: VllmConfig, window_size: int) -> int:
    """Return the SM120 DSV4 SWA specialization needed by this model."""
    if not vllm_config.attention_config.use_non_causal:
        return window_size
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return window_size
    return get_dspark_swa_index_width(
        window_size,
        speculative_config.num_speculative_tokens,
    )


class DeepseekV4FlashInferMLASparseBackend(DeepseekV4SparseMLABackend):
    """FlashInfer backend using the DSv4 sparse metadata/cache layout.

    Inherits the base and backend reuses its``DeepseekV4SparseMLAMetadataBuilder``
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_ds_mla",
        "nvfp4_ds_mla",
    ]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype == "nvfp4_ds_mla":
            return current_platform.is_device_capability_family(120)
        return super().supports_kv_cache_dtype(kv_cache_dtype)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [128]

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_MLA_SPARSE_DSV41"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return current_platform.is_device_capability_family(120)

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [10, 12]

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if device_capability.major == 10:
            if kv_cache_dtype == "fp8_ds_mla":
                return (
                    "FLASHINFER_MLA_SPARSE_DSV4 SM10x uses the plain "
                    "per-tensor FP8 KV layout, not fp8_ds_mla"
                )
            if kv_cache_dtype not in (None, "auto", "bfloat16", "fp8", "fp8_e4m3"):
                return "kv_cache_dtype not supported"
            return None
        if device_capability.major == 12:
            if kv_cache_dtype not in ("fp8", "fp8_e4m3", "fp8_ds_mla", "nvfp4_ds_mla"):
                return "kv_cache_dtype not supported"
            from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

            if not has_flashinfer_sparse_mla_sm120():
                return (
                    "FLASHINFER_MLA_SPARSE_DSV4 SM120 requires FlashInfer's "
                    "sparse MLA decode API"
                )
            return None
        return "FLASHINFER_MLA_SPARSE_DSV4 requires SM10x or SM12x"

    @staticmethod
    def get_builder_cls() -> type["DeepseekV4FlashInferSparseMLAMetadataBuilder"]:
        return DeepseekV4FlashInferSparseMLAMetadataBuilder


class DeepseekV4FlashInferSparseMLAMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    """Varlen-capable metadata builder for the FlashInfer sparse MLA backend."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS


class DeepseekSparseSWAFlashInferMetadataBuilder(DeepseekV41SparseSWAMetadataBuilder):
    """SWA metadata for the FlashInfer sparse decode path (varlen decode)."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Graphs retain these addresses while each build refreshes their contents.
        self._decode_topk_lens = torch.empty(
            self._max_tokens, dtype=torch.int32, device=self.device
        )
        self._decode_seq_lens = torch.empty_like(self._decode_topk_lens)

    supports_shared_pcp_positions: ClassVar[bool] = True

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
        *,
        pcp_positions: PCPCachePositions | None = None,
    ) -> "DeepseekSparseSWAMetadata":
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build,
            replay_start,
            pcp_positions=pcp_positions,
        )
        if not common_attn_metadata.causal and metadata.num_decode_tokens > 0:
            self._fill_noncausal_decode_lens(metadata)
        return metadata

    def update_draft_decode_metadata(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        super().update_draft_decode_metadata(metadata)
        if metadata.flashinfer_decode_topk_lens is not None:
            self._fill_noncausal_decode_lens(metadata)

    def _fill_noncausal_decode_lens(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        num_tokens = metadata.num_decode_tokens
        assert metadata.decode_swa_lens is not None
        assert metadata.seq_lens is not None
        assert metadata.token_to_req_indices is not None
        topk_lens = self._decode_topk_lens[:num_tokens]
        seq_lens = self._decode_seq_lens[:num_tokens]
        torch.clamp(metadata.decode_swa_lens, min=self.window_size, out=topk_lens)
        torch.index_select(
            metadata.seq_lens,
            0,
            metadata.token_to_req_indices[:num_tokens],
            out=seq_lens,
        )
        metadata.flashinfer_decode_topk_lens = topk_lens
        metadata.flashinfer_decode_seq_lens = seq_lens


class DeepseekSparseSWAFlashInferBackend(DeepseekSparseSWABackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return current_platform.is_device_capability_family(120)

    @staticmethod
    def get_builder_cls() -> type[DeepseekSparseSWAFlashInferMetadataBuilder]:
        return DeepseekSparseSWAFlashInferMetadataBuilder


class DeepseekV4FlashInferMLAAttention(DeepseekV4Attention):
    """FlashInfer TRTLLM-gen sparse MLA attention layer for SM100 DeepSeek V4."""

    backend_cls = DeepseekV4FlashInferMLASparseBackend
    swa_backend_cls = DeepseekSparseSWAFlashInferBackend
    use_fp8_ds_mla_layout: ClassVar[bool] = False

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return _pad_to_supported_q_heads(num_heads)

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return dsv41_o_proj(self, attn_out, positions)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe(
            self._o_proj_block_size
        )
        register_dsv41_o_proj_warmup(self)
        # Per-tensor FP8 scale buffers + precomputed scalar BMM scales. Only the
        # per-tensor FP8 cache path consumes these; bf16 reads ``self.scale``.
        if self.kv_cache_torch_dtype != torch.float8_e4m3fn:
            return
        fp8_q_scale = 1.0
        fp8_kv_scale = 1.0
        self.register_buffer(
            "_flashinfer_fp8_q_scale",
            torch.tensor([fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_q_scale_inv",
            torch.tensor([1.0 / fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_kv_scale",
            torch.tensor([fp8_kv_scale], dtype=torch.float32),
            persistent=False,
        )
        # TRTLLM-gen takes scalar scale args on a distinct C++ path vs
        # one-element tensors, so these are Python floats.
        self._flashinfer_fp8_bmm1_scale = self.scale * fp8_q_scale * fp8_kv_scale
        self._flashinfer_fp8_bmm2_scale = fp8_kv_scale

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # The TRTLLM-gen kernel requires h_q in {64, 128}, so the output buffer
        # is allocated at the padded head count while q arrives at the local
        # head count; _forward pads q to match before the launcher.
        assert output.shape[0] == q.shape[0] and output.shape[-1] == q.shape[-1], (
            f"output buffer shape {output.shape} incompatible with q shape {q.shape}"
        )
        assert output.shape[1] >= q.shape[1], (
            f"output heads {output.shape[1]} must be >= q heads {q.shape[1]}"
        )
        # Per-tensor FP8 q produces a bf16 attention output.
        expected_output_dtype = (
            torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        )
        assert output.dtype == expected_output_dtype, (
            f"output dtype {output.dtype} must match expected {expected_output_dtype} "
            f"for q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            # Warmup dummy run: FlashInfer reads the cache directly and lazily
            # allocates its workspace, so nothing to reserve here.
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        # Compressed-cache metadata lives on the kv-source layer's prefix;
        # consumers share that cache and its block table.
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio == 0
        # SWA-only layers have no compressed KV cache; consumers read the kv
        # source's cache.
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        swa_kv_cache = self.swa_cache_layer.kv_cache

        self._forward(
            q=q,
            kv_cache=self_kv_cache,
            swa_k_cache=swa_kv_cache,
            swa_metadata=swa_metadata,
            attn_metadata=flashmla_metadata,
            swa_only=swa_only,
            output=output,
        )

    def _build_sparse_index_metadata(
        self,
        kv_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the combined sparse-index tensors for the mixed batch.

        Returns ``(compressed_kv_cache, seq_lens, sparse_indices,
        sparse_topk_lens)``.
        """
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_reqs = num_decodes + num_prefills
        num_tokens = num_decode_tokens + num_prefill_tokens

        assert swa_metadata.seq_lens is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.block_table is not None
        assert swa_metadata.replay_start is not None

        decode_swa_indices = swa_metadata.decode_swa_indices.reshape(
            num_decode_tokens, swa_metadata.decode_swa_width
        )
        decode_compressed_topk_lens = None
        decode_compressed_indices_are_local = False
        decode_is_valid_token = None

        if swa_only:
            assert self.topk_indices_buffer is not None
            compressed_kv_cache = swa_k_cache
            decode_compressed_indices = None
            prefill_topk_indices = self.topk_indices_buffer[
                num_decode_tokens:num_tokens, :0
            ]
            compressed_block_table = None
            compressed_block_size = swa_metadata.block_size
            top_k = 0
        else:
            assert kv_cache is not None
            assert attn_metadata is not None
            assert self.topk_indices_buffer is not None
            assert swa_metadata.is_valid_token is not None
            compressed_kv_cache = kv_cache
            compressed_block_table = attn_metadata.block_table[:num_reqs]
            compressed_block_size = attn_metadata.block_size // self.compress_ratio

            # Local indices filled by the index-source layer's indexer.
            if num_prefill_tokens > 0:
                prefill_topk_indices = self.topk_indices_buffer[
                    num_decode_tokens:num_tokens
                ]
                top_k = prefill_topk_indices.shape[-1]
            else:
                prefill_topk_indices = self.topk_indices_buffer[:0, :0]
                top_k = 0

            decode_compressed_indices_are_local = True
            decode_is_valid_token = swa_metadata.is_valid_token[:num_decode_tokens]
            if num_decode_tokens > 0:
                decode_compressed_indices = self.topk_indices_buffer[:num_decode_tokens]
            else:
                # Keep the logical width aligned with the mixed-batch case so
                # pure-prefill steps reuse the same Triton specialization.
                decode_compressed_indices = prefill_topk_indices[:0]

        query_start_loc = swa_metadata.query_start_loc[: num_reqs + 1]
        seq_lens = swa_metadata.seq_lens[:num_reqs]
        assert seq_lens.dtype == torch.int32
        # SWA-only layers all build the same mixed sparse indices, so the first
        # one caches them for the step; indexer layers depend on their own topk
        # indices and stay uncached.
        cached_sparse = (
            swa_metadata.flashinfer_sparse_index_cache.get("swa_only")
            if swa_only
            else None
        )
        if cached_sparse is None:
            swa_block_span = _packed_block_span(swa_k_cache)
            compressed_block_span = _packed_block_span(compressed_kv_cache)
            sparse_indices, sparse_topk_lens = build_flashinfer_mixed_sparse_indices(
                decode_swa_indices,
                decode_compressed_indices,
                decode_compressed_topk_lens,
                prefill_topk_indices[:num_prefill_tokens],
                query_start_loc,
                seq_lens,
                swa_metadata.token_to_req_indices[:num_tokens],
                swa_metadata.block_table[:num_reqs],
                swa_metadata.block_size,
                compressed_block_table,
                compressed_block_size,
                self.window_size,
                self.compress_ratio,
                top_k,
                decode_compressed_indices_are_local=decode_compressed_indices_are_local,
                decode_is_valid_token=decode_is_valid_token,
                swa_block_span=swa_block_span,
                compressed_block_span=compressed_block_span,
                replay_start=swa_metadata.replay_start[:num_reqs],
            )
            if swa_only:
                swa_metadata.flashinfer_sparse_index_cache["swa_only"] = (
                    sparse_indices,
                    sparse_topk_lens,
                )
        else:
            sparse_indices, sparse_topk_lens = cached_sparse
        return compressed_kv_cache, seq_lens, sparse_indices, sparse_topk_lens

    def _forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        assert self.kv_cache_torch_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_reqs = num_decodes + num_prefills
        num_tokens = num_decode_tokens + num_prefill_tokens
        if num_tokens == 0:
            return

        (
            compressed_kv_cache,
            seq_lens,
            sparse_indices,
            sparse_topk_lens,
        ) = self._build_sparse_index_metadata(
            kv_cache=kv_cache,
            swa_k_cache=swa_k_cache,
            swa_metadata=swa_metadata,
            attn_metadata=attn_metadata,
            swa_only=swa_only,
        )

        # CUDA graph execution can pad q/output past the scheduled token count;
        # restrict to the real tokens (the launcher validates sparse indices).
        query = q[:num_tokens]
        output = output[:num_tokens]
        bmm1_scale: float | torch.Tensor = self.scale
        bmm2_scale: float | torch.Tensor = 1.0
        if self.kv_cache_torch_dtype == torch.float8_e4m3fn:
            assert query.dtype == torch.float8_e4m3fn
            bmm1_scale = self._flashinfer_fp8_bmm1_scale
            bmm2_scale = self._flashinfer_fp8_bmm2_scale
        else:
            assert query.dtype == torch.bfloat16
            query = query.contiguous()

        # The TRTLLM-gen sparse-MLA kernel requires h_q in {64, 128}; zero-pad
        # the query heads to the allocated output head count. Padded heads attend
        # to the shared KV and are sliced off downstream (output is padded too).
        padded_heads = output.shape[1]
        if query.shape[1] < padded_heads:
            padded_query = query.new_zeros(
                (query.shape[0], padded_heads, query.shape[2])
            )
            padded_query[:, : query.shape[1], :] = query
            query = padded_query

        workspace = _get_flashinfer_dsv4_workspace(q.device)
        query_start_loc = swa_metadata.query_start_loc
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        assert query_start_loc is not None and query_start_loc_cpu is not None

        # Keep the TRTLLM-gen decode/prefill split: the launcher is tuned for
        # uniform-q batches, and this avoids flattening mixed batches into one call.
        if num_decode_tokens > 0:
            decode_query = query[:num_decode_tokens]
            decode_output = output[:num_decode_tokens]
            decode_cu = query_start_loc[: num_decodes + 1]
            decode_seq_lens = seq_lens[:num_decodes]
            decode_topk_lens = sparse_topk_lens[:num_decode_tokens]
            max_decode_query_len = swa_metadata.max_decode_query_len
            if swa_metadata.decode_swa_width > self.window_size:
                # DSpark's non-causal window extends past the fixed 128 SWA
                # columns into the aliased compressed pool. Exclude padding,
                # and expose the full block to each query instead of letting
                # TRTLLM derive a causal SWA length from its query position.
                assert swa_only
                assert swa_metadata.flashinfer_decode_topk_lens is not None
                assert swa_metadata.flashinfer_decode_seq_lens is not None
                decode_topk_lens = swa_metadata.flashinfer_decode_topk_lens
                decode_seq_lens = swa_metadata.flashinfer_decode_seq_lens
                decode_query = decode_query.unsqueeze(1)
                decode_output = decode_output.unsqueeze(1)
                decode_cu = None
                max_decode_query_len = 1
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=decode_query,
                swa_kv_cache=swa_k_cache,
                workspace_buffer=workspace,
                sparse_indices=sparse_indices[:num_decode_tokens],
                sparse_indices_are_storage_offsets=True,
                compressed_kv_cache=compressed_kv_cache,
                sparse_topk_lens=decode_topk_lens,
                seq_lens=decode_seq_lens,
                out=decode_output,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                sinks=self.attn_sink,
                cum_seq_lens_q=decode_cu,
                max_q_len=max_decode_query_len,
            )

        if num_prefill_tokens > 0:
            # The prefill query view re-anchors at offset 0, so rebase the
            # cumulative query offsets to start at 0.
            prefill_cu = (
                query_start_loc[num_decodes : num_reqs + 1]
                - query_start_loc[num_decodes]
            )
            prefill_cu_cpu = query_start_loc_cpu[num_decodes : num_reqs + 1]
            prefill_lens_cpu = prefill_cu_cpu[1:] - prefill_cu_cpu[:-1]
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=query[num_decode_tokens:num_tokens],
                swa_kv_cache=swa_k_cache,
                workspace_buffer=workspace,
                sparse_indices=sparse_indices[num_decode_tokens:num_tokens],
                sparse_indices_are_storage_offsets=True,
                compressed_kv_cache=compressed_kv_cache,
                sparse_topk_lens=sparse_topk_lens[num_decode_tokens:num_tokens],
                seq_lens=seq_lens[num_decodes:num_reqs],
                out=output[num_decode_tokens:num_tokens],
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                sinks=self.attn_sink,
                cum_seq_lens_q=prefill_cu,
                max_q_len=int(prefill_lens_cpu.max().item()),
            )


@dataclass
class _SM120DecodeTopk:
    indices: torch.Tensor
    unmasked_lens: torch.Tensor
    lens_by_swa: dict[int, torch.Tensor]


def _get_sm120_decode_topk(
    local_topk: torch.Tensor,
    swa: "DeepseekSparseSWAMetadata",
    compressed: DeepseekV4FlashMLAMetadata,
    compress_ratio: int,
    index_source: int,
    kv_source: int,
    *,
    is_index_source: bool,
    block_span: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert swa.is_valid_token is not None and swa.token_to_req_indices is not None
    num_tokens = swa.num_decode_tokens
    state = get_forward_context().additional_kwargs
    cache: dict[tuple[int, ...], _SM120DecodeTopk] = state.setdefault(
        "dsv41_sm120_decode_topk", {}
    )
    # The indexer overwrites local_topk before attention. Refresh even when
    # eager warmup and the subsequent capture share a forward context.
    if is_index_source:
        cache.clear()
    key = (
        index_source,
        kv_source,
        compress_ratio,
        block_span or 0,
        id(local_topk),
        id(compressed),
        swa.num_decodes,
        num_tokens,
        swa.token_to_req_indices.data_ptr(),
    )
    table = cache.get(key)
    swa_group = id(swa)
    if table is None:
        unmasked_lens = local_topk.new_empty(num_tokens, dtype=torch.int32)
        indices, lens = compute_global_topk_indices_and_lens(
            local_topk[:num_tokens],
            swa.token_to_req_indices,
            compressed.block_table[: swa.num_decodes],
            compressed.block_size // compress_ratio,
            swa.is_valid_token[:num_tokens],
            unmasked_lens_out=unmasked_lens,
            block_span=block_span,
        )
        cache[key] = _SM120DecodeTopk(indices, unmasked_lens, {swa_group: lens})
        return indices, lens
    if swa_group not in table.lens_by_swa:
        # Only the valid-row mask depends on the SWA cache group's slots.
        table.lens_by_swa[swa_group] = torch.where(
            swa.is_valid_token[:num_tokens], table.unmasked_lens, 0
        )
    return table.indices, table.lens_by_swa[swa_group]


def _sm120_inline_swa_rows(
    metadata: "DeepseekSparseSWAMetadata",
    cache: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    phase: str,
) -> torch.Tensor:
    block_size = metadata.block_size
    block_span = _packed_block_span(cache)
    if block_span == block_size:
        return indices
    key = f"dsv41_inline_swa_{phase}_{block_span}"
    cached = metadata.flashinfer_sparse_index_cache.get(key)
    if cached is not None:
        return cached[0]
    blocks = torch.div(indices, block_size, rounding_mode="floor")
    rows = torch.where(indices >= 0, indices + blocks * (block_span - block_size), -1)
    metadata.flashinfer_sparse_index_cache[key] = (rows, lens)
    return rows


class DeepseekV4FlashInferSM120Attention(DeepseekV4Attention):
    """DeepSeek V4 sparse MLA attention through FlashInfer's SM120 kernels."""

    backend_cls = DeepseekV4FlashInferMLASparseBackend
    swa_backend_cls = DeepseekSparseSWAFlashInferBackend
    use_fp8_ds_mla_layout: ClassVar[bool] = True

    @staticmethod
    def _get_workspace(device: torch.device) -> torch.Tensor:
        return _get_flashinfer_dsv4_workspace(device)

    @staticmethod
    def _as_sparse_cache(kv_cache: torch.Tensor) -> torch.Tensor:
        if kv_cache.dtype == torch.float8_e4m3fn:
            kv_cache = kv_cache.view(torch.uint8)
        if kv_cache.dim() == 4:
            return kv_cache
        return kv_cache.unsqueeze(-2)

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return _pad_to_supported_q_heads(num_heads)

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return dsv41_o_proj(self, attn_out, positions)

    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        super().__init__(vllm_config, *args, **kwargs)
        from vllm.utils.flashinfer import (
            has_flashinfer_sparse_mla_dsv41_inline,
            has_flashinfer_sparse_mla_sm120_config,
        )

        transfer = vllm_config.kv_transfer_config
        sparse_backend = vllm_config.attention_config.dsv41_sm120_nvfp4_mla_backend
        is_nvfp4 = self.kv_cache_dtype == "nvfp4_ds_mla"
        if sparse_backend != "auto" and not is_nvfp4:
            raise ValueError("Explicit SM120 mixed MLA requires nvfp4_ds_mla")
        self.expand_cake_prefill_chunks = sparse_backend == "cake"
        self.use_nvfp4_cake = self.expand_cake_prefill_chunks or (
            is_nvfp4
            and sparse_backend == "auto"
            and (
                transfer is None
                or transfer.is_kv_consumer
                or not transfer.is_kv_producer
            )
        )
        self.use_inline_nvfp4_prefill = (
            self.kv_mxfp8
            and not self.use_nvfp4_cake
            and has_flashinfer_sparse_mla_dsv41_inline()
        )
        if sparse_backend == "inline" and not self.use_inline_nvfp4_prefill:
            raise ValueError(
                "Explicit inline SM120 mixed MLA requires the FlashInfer inline kernel"
            )

        required_topk = _required_sm120_sparse_topk(vllm_config, self.window_size)
        if not has_flashinfer_sparse_mla_sm120_config(self.padded_heads, required_topk):
            raise RuntimeError(
                "FLASHINFER_MLA_SPARSE_DSV4 on SM120 requires a FlashInfer "
                "DSV4 sparse MLA decode specialization for "
                f"(num_q_heads={self.padded_heads}, top_k={required_topk}). "
                "Install a FlashInfer build containing "
                "flashinfer-ai/flashinfer#4380."
            )
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe(
            self._o_proj_block_size
        )
        # Per-tensor FP8 cache path scales.
        if self.kv_cache_torch_dtype != torch.float8_e4m3fn:
            return
        fp8_q_scale = 1.0
        fp8_kv_scale = 1.0
        self.register_buffer(
            "_flashinfer_fp8_q_scale",
            torch.tensor([fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_q_scale_inv",
            torch.tensor([1.0 / fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_kv_scale",
            torch.tensor([fp8_kv_scale], dtype=torch.float32),
            persistent=False,
        )
        # FlashInfer expects scalar scale arguments for this path.
        self._flashinfer_fp8_bmm1_scale = self.scale * fp8_q_scale * fp8_kv_scale
        self._flashinfer_fp8_bmm2_scale = fp8_kv_scale

    @staticmethod
    @functools.cache
    def _inline_swa_runner(device: torch.device, stream: int):
        from flashinfer.mla import SparseMLASm120Wrapper

        return SparseMLASm120Wrapper(
            kv_scale_format=(
                "ue8m0_g32_inline" if _flashinfer_has_inline_swa() else "ue8m0_g32"
            ),
            device=device,
            backend="sparse",
        )

    def _forward_nvfp4(
        self,
        query: torch.Tensor,
        swa_cache: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_lengths: torch.Tensor,
        output: torch.Tensor,
        compressed_cache: torch.Tensor | None,
        compressed_indices: torch.Tensor | None,
        compressed_lengths: torch.Tensor | None,
    ) -> None:
        block_size = swa_cache.shape[1]
        block_span = _packed_block_span(swa_cache)
        if block_size != block_span:
            pages = torch.div(swa_indices, block_size, rounding_mode="floor")
            rows = swa_indices + pages * (block_span - block_size)
            swa_indices = torch.where(swa_indices >= 0, rows, swa_indices)
        if not _flashinfer_has_inline_swa():
            swa_cache = _as_single_row_pages(swa_cache, block_span)
        runner = self._inline_swa_runner(
            query.device, torch.cuda.current_stream(query.device).cuda_stream
        )
        # Bound split-K temporary storage independently of max_num_batched_tokens.
        for start in range(0, query.shape[0], 256):
            chunk = slice(start, start + 256)
            swa_lse = runner.run(
                query[chunk],
                swa_cache,
                swa_indices[chunk],
                output[chunk],
                self.scale,
                topk_length=swa_lengths[chunk],
                attn_sink=self.attn_sink,
                return_lse=compressed_cache is not None,
            )
            if compressed_cache is not None:
                assert compressed_indices is not None and compressed_lengths is not None
                assert swa_lse is not None
                merge_sm120_nvfp4_attention(
                    query[chunk],
                    compressed_cache,
                    compressed_indices[chunk],
                    compressed_lengths[chunk],
                    output[chunk],
                    swa_lse,
                    self.scale,
                )

    def _reserve_empty_forward_workspace(self) -> None:
        self._get_workspace(
            torch.device("cuda", torch.accelerator.current_device_index())
        )

    def _forward_sparse_impl(
        self,
        q: torch.Tensor,
        output: torch.Tensor,
        flashmla_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        self_kv_cache: torch.Tensor | None,
        swa_kv_cache: torch.Tensor,
        swa_only: bool,
    ) -> None:
        num_decode_tokens = swa_metadata.num_decode_tokens
        if swa_metadata.num_prefill_tokens > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
            )
        if num_decode_tokens > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # Output may be padded to backend-supported head counts.
        assert output.shape[0] == q.shape[0] and output.shape[-1] == q.shape[-1], (
            f"output buffer shape {output.shape} incompatible with q shape {q.shape}"
        )
        assert output.shape[1] >= q.shape[1], (
            f"output heads {output.shape[1]} must be >= q heads {q.shape[1]}"
        )
        # Per-tensor FP8 q produces a bf16 attention output.
        expected_output_dtype = (
            torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        )
        assert output.dtype == expected_output_dtype, (
            f"output dtype {output.dtype} must match expected {expected_output_dtype} "
            f"for q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            self._reserve_empty_forward_workspace()
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        # Compressed-cache metadata lives on the kv-source layer's prefix;
        # consumers share that cache and its block table.
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        if self.use_pcp:
            num_tokens = (
                swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens
            )
            output[num_tokens:].zero_()
            if num_tokens == 0:
                return
            q = q[:num_tokens]
            output = output[:num_tokens]

        swa_only = self.compress_ratio == 0
        # SWA-only layers have no compressed KV cache; consumers read the kv
        # source's cache.
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        swa_kv_cache = self.swa_cache_layer.kv_cache

        self._forward_sparse_impl(
            q=q,
            output=output,
            flashmla_metadata=flashmla_metadata,
            swa_metadata=swa_metadata,
            self_kv_cache=self_kv_cache,
            swa_kv_cache=swa_kv_cache,
            swa_only=swa_only,
        )

    def _prepare_query(self, q: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if self.kv_cache_torch_dtype == torch.float8_e4m3fn:
            assert q.dtype == torch.float8_e4m3fn
            q = q.to(torch.bfloat16)
        else:
            assert q.dtype == torch.bfloat16
        padded_heads = output.shape[1]
        if q.shape[1] < padded_heads:
            padded_query = q.new_zeros((q.shape[0], padded_heads, q.shape[2]))
            padded_query[:, : q.shape[1], :] = q
            q = padded_query
        return q.contiguous()

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decode_tokens = swa_metadata.num_decode_tokens

        extra_sparse_indices = None
        extra_sparse_lengths = None
        if not swa_only:
            if attn_metadata is None:
                raise RuntimeError(
                    "Sparse MLA metadata is required for compressed layers."
                )
            if swa_metadata.is_valid_token is None:
                raise RuntimeError(
                    "SWA validity metadata is required for compressed layers."
                )
            if self.topk_indices_buffer is None:
                raise RuntimeError(
                    "Compressed-layer decode requires top-k indices from the indexer."
                )
            assert self.index_source_layer_id is not None
            assert self.kv_source_layer_id is not None
            block_span = None
            if self.use_inline_nvfp4_prefill:
                assert kv_cache is not None
                block_span = _packed_block_span(kv_cache)
            global_indices, extra_sparse_lengths = _get_sm120_decode_topk(
                self.topk_indices_buffer,
                swa_metadata,
                attn_metadata,
                self.compress_ratio,
                self.index_source_layer_id,
                self.kv_source_layer_id,
                is_index_source=self.is_index_source,
                block_span=block_span,
            )
            extra_sparse_indices = global_indices.view(num_decode_tokens, 1, -1)

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens
        assert swa_indices is not None
        assert swa_lens is not None
        q = self._prepare_query(q, output)
        if self.use_nvfp4_cake and kv_cache is not None:
            assert extra_sparse_indices is not None and extra_sparse_lengths is not None
            _run_nvfp4_cake_attention(
                q,
                self.swa_cache_layer.kv_cache,
                kv_cache,
                swa_indices,
                extra_sparse_indices,
                swa_lens,
                extra_sparse_lengths,
                output,
                self._get_workspace(q.device),
                self.attn_sink,
                self.scale,
                is_decode=True,
            )
            return
        if self.kv_cache_dtype == "nvfp4_ds_mla" and not self.use_inline_nvfp4_prefill:
            self._forward_nvfp4(
                q,
                self.swa_cache_layer.kv_cache,
                swa_indices,
                swa_lens,
                output,
                kv_cache,
                extra_sparse_indices,
                extra_sparse_lengths,
            )
            return
        swa_cache = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_cache = self._as_sparse_cache(kv_cache) if kv_cache is not None else None
        if extra_cache is not None and extra_sparse_indices is None:
            raise RuntimeError(
                "Compressed sparse MLA decode requires compressed sparse indices."
            )
        if self.kv_mxfp8:
            swa_indices = _sm120_inline_swa_rows(
                swa_metadata, swa_cache, swa_indices, swa_lens, "decode"
            )
        flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
            query=q,
            swa_kv_cache=swa_cache,
            workspace_buffer=self._get_workspace(q.device),
            sparse_indices=swa_indices,
            compressed_kv_cache=extra_cache,
            out=output,
            bmm1_scale=self.scale,
            sinks=self.attn_sink,
            kv_layout="NHD",
            swa_topk_lens=swa_lens,
            extra_sparse_indices=extra_sparse_indices,
            extra_sparse_topk_lens=extra_sparse_lengths,
            kv_cache_format=self._sm120_cache_format(extra_cache is not None),
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = self.compress_ratio == 0

        num_prefills = swa_metadata.num_prefills
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens

        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        assert query_start_loc_cpu is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        extra_sparse_indices: torch.Tensor | None = None
        extra_sparse_lengths: torch.Tensor | None = None
        if not swa_only:
            if self.topk_indices_buffer is None:
                raise RuntimeError(
                    "Compressed-layer prefill requires top-k indices from the indexer."
                )
            if attn_metadata is None:
                raise RuntimeError("Compressed-layer prefill metadata is missing.")
            if swa_metadata.token_to_req_indices is None:
                raise RuntimeError(
                    "Compressed-layer prefill request mapping is missing."
                )
            if swa_metadata.is_valid_token is None:
                raise RuntimeError(
                    "Compressed-layer prefill validity metadata is missing."
                )
            # Local indices filled by the index-source layer's indexer.
            local_topk_indices = self.topk_indices_buffer[
                num_decode_tokens : num_decode_tokens + num_prefill_tokens
            ]
            prefill_token_slice = slice(
                num_decode_tokens, num_decode_tokens + num_prefill_tokens
            )
            block_size = attn_metadata.block_size // self.compress_ratio
            block_span = None
            if self.use_inline_nvfp4_prefill:
                assert compressed_k_cache is not None
                block_span = _packed_block_span(compressed_k_cache)
            extra_sparse_indices, extra_sparse_lengths = (
                compute_global_topk_indices_and_lens(
                    local_topk_indices,
                    swa_metadata.token_to_req_indices[prefill_token_slice],
                    attn_metadata.block_table,
                    block_size,
                    swa_metadata.is_valid_token[prefill_token_slice],
                    block_span=block_span,
                )
            )

        assert swa_metadata.prefill_swa_indices is not None
        assert swa_metadata.prefill_swa_lens is not None
        prefill_swa_indices = swa_metadata.prefill_swa_indices

        q = self._prepare_query(q, output)
        if self.use_nvfp4_cake and compressed_k_cache is not None:
            assert extra_sparse_indices is not None and extra_sparse_lengths is not None
            _run_nvfp4_cake_attention(
                q,
                swa_k_cache,
                compressed_k_cache,
                swa_metadata.prefill_swa_indices,
                extra_sparse_indices,
                swa_metadata.prefill_swa_lens,
                extra_sparse_lengths,
                output,
                self._get_workspace(q.device),
                self.attn_sink,
                self.scale,
                expand_prefill_chunks=self.expand_cake_prefill_chunks,
            )
            return
        if self.kv_cache_dtype == "nvfp4_ds_mla" and not self.use_inline_nvfp4_prefill:
            self._forward_nvfp4(
                q,
                swa_k_cache,
                swa_metadata.prefill_swa_indices,
                swa_metadata.prefill_swa_lens,
                output,
                compressed_k_cache,
                extra_sparse_indices,
                extra_sparse_lengths,
            )
            return
        swa_kv_paged = self._as_sparse_cache(swa_k_cache)
        if self.kv_mxfp8:
            prefill_swa_indices = _sm120_inline_swa_rows(
                swa_metadata,
                swa_kv_paged,
                prefill_swa_indices,
                swa_metadata.prefill_swa_lens,
                "prefill",
            )
        if swa_only:
            extra_kv_paged = None
        else:
            if compressed_k_cache is None:
                raise RuntimeError(
                    "Compressed sparse MLA layers require their compressed KV cache."
                )
            extra_kv_paged = self._as_sparse_cache(compressed_k_cache)

        num_chunks = (
            num_prefills + self.PREFILL_CHUNK_SIZE - 1
        ) // self.PREFILL_CHUNK_SIZE
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
            chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            extra_sparse_indices_chunk = (
                extra_sparse_indices[query_start:query_end]
                if extra_sparse_indices is not None
                else None
            )
            extra_sparse_lengths_chunk = (
                extra_sparse_lengths[query_start:query_end]
                if extra_sparse_lengths is not None
                else None
            )

            q_chunk = q[query_start:query_end]
            swa_indices_chunk = prefill_swa_indices[query_start:query_end]
            swa_lens_chunk = swa_metadata.prefill_swa_lens[query_start:query_end]
            if extra_kv_paged is not None and extra_sparse_indices_chunk is None:
                raise RuntimeError(
                    "Compressed sparse MLA prefill requires compressed sparse indices."
                )
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=q_chunk,
                swa_kv_cache=swa_kv_paged,
                workspace_buffer=self._get_workspace(q.device),
                sparse_indices=swa_indices_chunk,
                compressed_kv_cache=extra_kv_paged,
                out=output[query_start:query_end],
                bmm1_scale=self.scale,
                sinks=self.attn_sink,
                kv_layout="NHD",
                swa_topk_lens=swa_lens_chunk,
                extra_sparse_indices=extra_sparse_indices_chunk,
                extra_sparse_topk_lens=extra_sparse_lengths_chunk,
                kv_cache_format=self._sm120_cache_format(extra_kv_paged is not None),
            )

    def _sm120_cache_format(self, has_compressed_cache: bool) -> str:
        if not self.kv_mxfp8:
            return "fp8"
        if has_compressed_cache and self.kv_cache_dtype == "nvfp4_ds_mla":
            return "fp8_dsv41_inline_fp4_ca"
        return "fp8_dsv41_inline"
