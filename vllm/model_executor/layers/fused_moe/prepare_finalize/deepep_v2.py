# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import deep_ep
import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    swizzle_mxfp8_scale,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
)

logger = init_logger(__name__)
_route32_seen = False


def _quantize_before_dispatch(
    quant_config: FusedMoEQuantConfig, defer_input_quant: bool
) -> bool:
    """Do quantized dispatch for blockfp8 and mxfp8, unless the
    subsequent moe kernel requires bf16 inputs.
    """
    if defer_input_quant:
        return False
    return quant_config.is_block_quantized or quant_config.quant_dtype == "mxfp8"


def _pack_mxfp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack row-major [M, K/32] UE8M0 scales into [M, K/128] int32.

    DeepEP moves scale factors as opaque 4-byte packs (`sf_pack_t` is a
    float/UE8M0x4 union), so 1-byte UE8M0 scales must be packed 4-per-int32.
    """
    assert scale.dtype == torch.uint8 and scale.ndim == 2, (
        f"expected 2D uint8 mxfp8 scales, got {scale.shape} {scale.dtype}"
    )
    assert scale.size(1) % 4 == 0, (
        f"mxfp8 dispatch needs hidden_size % {MXFP8_BLOCK_SIZE * 4} == 0, "
        f"got {scale.size(1)} scale columns"
    )
    return scale.contiguous().view(torch.int32)


def _unpack_mxfp8_scale(
    scale: torch.Tensor, hidden_size: int, is_scale_swizzled: bool
) -> torch.Tensor:
    """Inverse of `_pack_mxfp8_scale`, restoring the expert kernel's layout.

    TRTLLM consumes the row-major [M, K/32] scales as-is; CUTLASS wants them
    swizzled into F8_128x4, which can only happen here because the swizzle
    interleaves scales across a 128-row tile (i.e. across tokens).
    """
    scale = scale.contiguous().view(torch.uint8)
    if is_scale_swizzled:
        scale = swizzle_mxfp8_scale(scale, M=scale.size(0), K=hidden_size)
    return scale


def _magic_route_options(instance, n, num_experts):
    process = instance._tk300_dispatch_process_input
    if (
        not envs.VLLM_TK300_FP4_DECODE
        or process is None
        or not instance.use_cudagraph
        or not instance.defer_globalize
        or instance.sp_size != 4
        or instance.buffer.world_size != 32
        or num_experts != 416
        or instance.buffer.num_topk != 6
        or instance.rank_expert_offset != instance.buffer.rank * 13
        or n is None
        or not 16 <= n <= 48
        or not torch.cuda.is_current_stream_capturing()
    ):
        return {}
    prepare = getattr(process.__self__, "_prepare_magic_routes", None)
    return {} if prepare is None else {"align_received_ids": prepare}


class _MagicRouteMetadata(mk.ExpertTokensMetadata):
    """Optional fast path. The IDs are global already, including on fallback."""

    magic_alignment: tuple
    pcie_handle: object | None


class DeepEPV2PrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare/Finalize using DeepEP v2 ElasticBuffer (unified API).

    Supports two modes controlled by the `use_cudagraph` constructor arg:

    **Decode mode (use_cudagraph=True):**
      - do_expand=False, do_cpu_sync=False
      - Tokens returned in original order with recv_topk_idx (global IDs)
      - Worst-case tensor allocation; padding rows zeroed via
        handle.psum_num_recv_tokens_per_scaleup_rank
      - Fully cudagraph-capturable
      - Expert kernel sorts internally (expert_tokens_meta carries no counts)

    **Prefill mode (use_cudagraph=False):**
      - do_expand=True, do_cpu_sync=True
      - Per-expert-contiguous layout; exact memory allocation
      - Saves GPU memory (no worst-case allocation)
      - Not cudagraph-capturable (CPU polling), but prefill doesn't
        use cudagraphs anyway
      - Provides expert_tokens_meta for efficient batched expert kernels

    Dispatch always uses async_with_compute_stream=False. finalize_async
    issues the combine with async_with_compute_stream=True (except under
    DBO) so the modular kernel can overlap the shared-expert FFN with the
    combine a2a; the returned receiver joins via a device-side event wait.
    """

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int, dtype: torch.dtype) -> int:
        hidden_size_bytes = hidden_size * dtype.itemsize
        xfer_atom_size = 512  # 32 * 16 (size(int4))
        if hidden_size_bytes % xfer_atom_size == 0:
            return hidden_size

        hidden_size_bytes = round_up(hidden_size_bytes, xfer_atom_size)
        return hidden_size_bytes // dtype.itemsize

    def __init__(
        self,
        buffer: deep_ep.ElasticBuffer,
        num_dispatchers: int,
        dp_size: int,
        rank_expert_offset: int,
        num_experts: int,
        num_topk: int,
        use_fp8_dispatch: bool = False,
        use_cudagraph: bool = False,
        sp_size: int = 1,
    ):
        super().__init__()
        self.buffer = buffer
        self.num_dispatchers_ = num_dispatchers
        self.dp_size = dp_size
        self.rank_expert_offset = rank_expert_offset
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.use_fp8_dispatch = use_fp8_dispatch
        self.use_cudagraph = use_cudagraph
        self.sp_size = sp_size

        # Set by FusedMoEKernelModularImpl when the experts globalize
        # recv_topk_idx themselves, letting the decode path skip the standalone
        # _globalize_recv_topk_idx launch.
        self.defer_globalize = False

        # DBO microbatching: one handle slot per micro-batch.
        self.handles: list[deep_ep.EPHandle | None] = [None, None]

        # arange(num_local_experts) + rank_expert_offset. Rank-constant, so it
        # is built once per device instead of once per layer per step.
        self._global_expert_ids_cache: torch.Tensor | None = None
        self._tk300_dispatch_process_input: Callable | None = None
        self._tk300_mxfp4_dispatch = False

    def enable_tk300_dispatch_packing(self, process_input: Callable) -> None:
        """Move indexed Humming's row-local W13 quantization before dispatch."""
        from vllm.distributed.device_communicators.deepep_v2_pcie import (
            DeepEPV2PCIeBuffer,
        )

        owner = getattr(process_input, "__self__", None)
        if owner is None:
            raise ValueError("Expected Humming dispatch packing to be a bound method")
        config = owner.humming_configs["w13"]
        if (
            not self.use_cudagraph
            or not isinstance(self.buffer, DeepEPV2PCIeBuffer)
            or (config.shape_n, config.shape_k) != (4608, 5120)
            or config.pad_shape_n != 0
            or config.pad_shape_k != 0
            or not (
                config.a_dtype.dtype_str == "float8e4m3"
                or (
                    envs.VLLM_TK300_FP4_DECODE
                    and config.a_dtype.dtype_str == "float4e2m1"
                )
            )
            or config.as_dtype is None
            or config.as_dtype.dtype_str != "float8e8m0"
            or config.input_quant_mode.value != "dynamic_group"
            or config.input_scale_group_size != 32
            or config.input_quant_mode.has_secondary_scale
            or owner.quant_config.w1_hadamard_block_size not in (None, 0, 1)
        ):
            raise ValueError(
                "TK300 dispatch packing requires indexed group32 MXFP8/MXFP4; "
                f"graph={self.use_cudagraph}, buffer={type(self.buffer).__name__}, "
                f"W13={config}, hadamard={owner.quant_config.w1_hadamard_block_size}"
            )
        self._tk300_dispatch_process_input = process_input
        self._tk300_mxfp4_dispatch = config.a_dtype.dtype_str == "float4e2m1"
        if self._tk300_mxfp4_dispatch:
            logger.info_once(
                "TK300 W13 MXFP4 dispatch enabled, E2M1[2560 bytes] + UE8M0x4[40]"
            )
            return
        logger.info_once(
            "TK300 W13 MXFP8 dispatch enabled: rank=%d topk=%d "
            "E4M3[5120] + UE8M0x4[40], Humming source quantization, "
            "receiver requantization skipped.",
            self.buffer.rank,
            self.num_topk,
        )

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def _global_expert_ids(self, num_local: int, device: torch.device) -> torch.Tensor:
        ids = self._global_expert_ids_cache
        if ids is None or ids.numel() != num_local or ids.device != device:
            ids = (
                torch.arange(num_local, dtype=torch.int64, device=device)
                + self.rank_expert_offset
            )
            self._global_expert_ids_cache = ids
        return ids

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        # The PCIe transport consumes signed INT32 global physical IDs.
        # A validated packed W13 dispatch implies DeepEPV2PCIeBuffer.
        # Keep the general path and the receive-side types unchanged.
        if (
            self._tk300_mxfp4_dispatch
            and self.num_experts == 416
            and self.num_topk == 6
            and self.use_cudagraph
            and self.sp_size == 4
            and self.buffer.world_size == 32
        ):
            return torch.int32
        return torch.int64

    def _do_dispatch(
        self,
        tokens: torch.Tensor,
        token_scales: torch.Tensor | None,
        rank_topk_ids: torch.Tensor,
        rank_topk_weights: torch.Tensor,
        num_experts: int,
        a1_scale: torch.Tensor | None,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
    ) -> Callable:
        global _route32_seen
        if (
            not _route32_seen
            and self._tk300_mxfp4_dispatch
            and num_experts == 416
            and rank_topk_ids.dtype == torch.int32
            and rank_topk_ids.is_contiguous()
        ):
            _route32_seen = True
            logger.info("Magic32 FP4 direct INT32 route IDs")
        has_scales = token_scales is not None

        token_data = tokens
        if has_scales:
            token_data = (tokens, token_scales)

        # Decode: do_expand=False + do_cpu_sync=False (cudagraph-safe)
        # Prefill: do_expand=True + do_cpu_sync=True (memory-efficient)
        do_expand = not self.use_cudagraph
        do_cpu_sync = not self.use_cudagraph

        # In do_expand=False mode, the recv buffer is the worst case
        # R * num_max_tokens_per_rank. Defaulting to the buffer's init value
        # (= max_num_batched_tokens) makes the experts process ~R*8192 rows even
        # for a handful of decode tokens. Bound it to the actual DP-padded batch
        # size (uniform across ranks): max(num_tokens_across_dp).
        #
        # DeepEP JIT-compiles a separate dispatch kernel per distinct
        # num_max_tokens_per_rank, so feeding it the raw per-step size would make
        # it recompile for every batch size (a cicc storm that starves the GPU at
        # high concurrency). Round up to a power of 2 instead: this bounds the
        # set to ~log2(max_num_batched_tokens) values (compiled once, then
        # cached) while staying small for decode (e.g. 1 token -> 1) and capped
        # at the buffer's init capacity for prefill. With sequence parallelism,
        # each EP rank holds a ceil(n / sp_size) shard of its DP rank's batch.
        num_max_tokens_per_rank = None
        if not do_expand:
            dp_meta = get_forward_context().dp_metadata
            if dp_meta is not None:
                n = int(dp_meta.num_tokens_across_dp_cpu.max())
                n = cdiv(n, self.sp_size)
            else:
                n = tokens.shape[0]
            num_max_tokens_per_rank = 1 << max(n - 1, 0).bit_length()
            # The PCIe runtime allocates its network workspace at startup;
            # the receive tensors below have a separate, per-graph extent.
            # Each peer can send at most n rows on the small-shard path.
            # Keep the original policy for eager and mixed shard shapes.
            if (
                envs.VLLM_TK300_FP4_DECODE
                and dp_meta is not None
                and self.sp_size == 4
                and 9 <= n <= 48
                and tokens.shape[0] == n
                and self._tk300_dispatch_process_input is not None
                and self.buffer.world_size == 32
                and torch.cuda.is_current_stream_capturing()
            ):
                num_max_tokens_per_rank = n

        (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            handle,
            event,
        ) = self.buffer.dispatch(
            x=token_data,
            topk_idx=rank_topk_ids,
            topk_weights=rank_topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            do_expand=do_expand,
            do_cpu_sync=do_cpu_sync,
            async_with_compute_stream=False,
            **_magic_route_options(self, num_max_tokens_per_rank, num_experts),
        )

        a2a_idx = dbo_current_ubatch_id()
        self.handles[a2a_idx] = handle

        return lambda: self._receiver(
            event,
            has_scales,
            recv_x,
            recv_topk_idx,
            num_experts,
            handle.num_recv_tokens_per_expert_list,
            recv_topk_weights,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            a1_scale,
            quant_config,
            defer_input_quant=defer_input_quant,
            magic_alignment=getattr(handle, "magic_alignment", None),
            pcie_handle=handle if hasattr(handle, "packed_return") else None,
        )

    def _receiver(
        self,
        event: deep_ep.EventOverlap,
        has_scales: bool,
        recv_x: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
        recv_topk_idx: torch.Tensor | None,
        num_experts: int,
        recv_expert_num_tokens: list[int],
        recv_topk_weights: torch.Tensor | None,
        psum_recv_per_rank: torch.Tensor,
        a1_scale: torch.Tensor | None,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
        magic_alignment: tuple | None = None,
        pcie_handle=None,
    ) -> mk.PrepareResultType:
        if event.event is not None:
            event.current_stream_wait()

        if isinstance(recv_x, tuple):
            expert_x, expert_x_scale = recv_x
            if self._tk300_mxfp4_dispatch:
                # The Magic byte carrier is never used in arithmetic.
                if (
                    expert_x.dtype != torch.float8_e4m3fn
                    or expert_x.size(1) != 2560
                    or expert_x_scale.size(1) != 40
                ):
                    raise ValueError("Invalid packed MXFP4 receive layout")
                expert_x = expert_x.view(torch.uint8)
        else:
            expert_x, expert_x_scale = recv_x, None

        if recv_expert_num_tokens:
            expert_tokens_meta = mk.ExpertTokensMetadata.make_from_list(
                recv_expert_num_tokens,
                device=expert_x.device,
            )
        else:
            # Decode/cudagraph path (do_cpu_sync=False) skips the CPU sync and
            # leaves recv_expert_num_tokens empty. A present-but-empty
            # ExpertTokensMetadata violates the decode-mode contract above
            # (expert_tokens_meta must be None) and crashes DeepEP combine
            # during profile_run when CUDA graphs are enabled.
            expert_tokens_meta = None

        globalize_deferred = False
        if magic_alignment is not None:
            assert self.defer_globalize and self.use_cudagraph
            assert recv_topk_idx is not None and expert_tokens_meta is None
            expert_tokens_meta = _MagicRouteMetadata(
                expert_num_tokens=None,
                expert_num_tokens_cpu=None,
            )
            expert_tokens_meta.magic_alignment = magic_alignment
            expert_tokens_meta.pcie_handle = pcie_handle
        elif recv_topk_idx is None:
            # do_expand=True (prefill mode): build topk_ids from
            # per-expert token counts.
            assert expert_tokens_meta is not None
            total_tokens = sum(recv_expert_num_tokens)
            if total_tokens > 0:
                recv_topk_idx = torch.repeat_interleave(
                    self._global_expert_ids(
                        len(recv_expert_num_tokens), expert_x.device
                    ),
                    expert_tokens_meta.expert_num_tokens,
                    output_size=total_tokens,
                )
            else:
                recv_topk_idx = torch.empty(
                    0,
                    dtype=torch.int64,
                    device=expert_x.device,
                )
            recv_topk_idx = recv_topk_idx.unsqueeze(1)
        else:
            # do_expand=False (decode/cudagraph mode): the dispatch only writes
            # rows [0, num_recv_tokens); the rest of the worst-case-allocated
            # buffer is left UNINITIALIZED. For valid rows, recv_topk_idx holds
            # LOCAL expert IDs (-1 for non-local slots). Convert valid local IDs
            # to global and force everything else to -1:
            #   * non-local / out-of-range expert slots, and
            #   * every row >= num_recv_tokens (uninitialized padding): its
            #     stale contents can alias valid expert IDs and would otherwise
            #     be treated as real routed tokens by experts that build routing
            #     over *all* rows (e.g. triton MoE backend's make_routing_data),
            #     polluting the per-expert token lists and corrupting real tokens.
            if self.defer_globalize and self.use_cudagraph:
                globalize_deferred = True
            else:
                recv_topk_idx = _globalize_recv_topk_idx(
                    recv_topk_idx,
                    psum_recv_per_rank,
                    self.rank_expert_offset,
                    self.num_experts,
                )

        # Reshape recv_topk_weights to match recv_topk_idx shape [N, 1]
        if recv_topk_weights is not None and recv_topk_weights.ndim == 1:
            recv_topk_weights = recv_topk_weights.unsqueeze(1)

        if self.use_cudagraph:
            # Carry the per-rank prefix sum so SiTU can skip padding rows.
            # expert_num_tokens stays None: count-based consumers (DeepGEMM,
            # Triton) must treat a None field as "no counts" and derive their
            # own, exactly as in the meta-absent decode case.
            if expert_tokens_meta is None:
                expert_tokens_meta = mk.ExpertTokensMetadata(
                    expert_num_tokens=None,
                    expert_num_tokens_cpu=None,
                )
            expert_tokens_meta.psum_recv_per_rank = psum_recv_per_rank
            if globalize_deferred:
                # recv_topk_idx still holds LOCAL ids; experts globalize it.
                expert_tokens_meta.rank_expert_offset = self.rank_expert_offset

        if _quantize_before_dispatch(quant_config, defer_input_quant):
            if quant_config.quant_dtype == "mxfp8" and expert_x_scale is not None:
                expert_x_scale = _unpack_mxfp8_scale(
                    expert_x_scale,
                    hidden_size=expert_x.size(-1),
                    is_scale_swizzled=quant_config.is_scale_swizzled,
                )
        elif not defer_input_quant:
            expert_x_scale = None
            if expert_x.numel() != 0:
                expert_x, expert_x_scale = moe_kernel_quantize_input(
                    expert_x,
                    a1_scale,
                    quant_dtype=quant_config.quant_dtype,
                    per_act_token_quant=False,
                    block_shape=quant_config.block_shape,
                    is_scale_swizzled=quant_config.is_scale_swizzled,
                )

        return (
            expert_x,
            expert_x_scale,
            expert_tokens_meta,
            recv_topk_idx,
            recv_topk_weights,
        )

    def supports_async(self) -> bool:
        return True

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.ReceiverType:
        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        if self._tk300_dispatch_process_input is not None:
            if not defer_input_quant:
                raise ValueError(
                    "Humming dispatch packing requires deferred quantization"
                )
            a1q, a1q_scale, secondary_scale = self._tk300_dispatch_process_input(
                "w13", inputs=a1, quanted_input=None
            )
            # Humming already emits row-major UE8M0x4 int32 packs. Preserve
            # them through the receiver; W13 consumes these without requant.
            if (
                a1q.dtype
                != (torch.uint8 if self._tk300_mxfp4_dispatch else torch.float8_e4m3fn)
                or a1q.shape
                != (a1.size(0), 2560 if self._tk300_mxfp4_dispatch else 5120)
                or not a1q.is_contiguous()
                or a1q_scale is None
                or a1q_scale.dtype != torch.int32
                or a1q_scale.shape != (a1.size(0), a1.size(1) // 128)
                or not a1q_scale.is_contiguous()
                or a1q.device != a1.device
                or a1q_scale.device != a1.device
                or secondary_scale is not None
            ):
                raise ValueError("Unexpected Humming dispatch payload or scale layout")
            if self._tk300_mxfp4_dispatch:
                # Preserve both E2M1 nibbles. Magic transfers the bytes unchanged.
                a1q = a1q.view(torch.float8_e4m3fn)
            a1_post_scale = None
        elif _quantize_before_dispatch(quant_config, defer_input_quant):
            # Scales must be row-major [num_tokens, ...] here so each token's
            # scales can be shuffled with it; any swizzling the expert kernel
            # wants is applied post-dispatch in `_receiver`.
            a1q, a1q_scale = moe_kernel_quantize_input(
                a1,
                quant_config.a1_scale,
                quant_dtype=quant_config.quant_dtype,
                per_act_token_quant=quant_config.per_act_token_quant,
                block_shape=quant_config.block_shape,
                is_scale_swizzled=False,
                mx_alignment=quant_config.mx_alignment,
            )
            if a1q_scale is not None and a1q_scale.numel() == 1:
                a1q_scale = a1q_scale.view(1, 1)
            if quant_config.quant_dtype == "mxfp8":
                a1q_scale = _pack_mxfp8_scale(a1q_scale)
            a1_post_scale = None
        else:
            a1q = a1
            a1q_scale = None
            a1_post_scale = (
                quant_config.a1_gscale
                if quant_config.quant_dtype == "nvfp4"
                else quant_config.a1_scale
            )

        return self._do_dispatch(
            tokens=a1q,
            token_scales=a1q_scale,
            rank_topk_ids=topk_ids,
            rank_topk_weights=topk_weights,
            num_experts=num_experts,
            a1_scale=a1_post_scale,
            quant_config=quant_config,
            defer_input_quant=defer_input_quant,
        )

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        receiver = self.prepare_async(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )
        return receiver()

    def _finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        do_async: bool,
    ) -> Callable | None:
        a2a_idx = dbo_current_ubatch_id()
        handle = self.handles[a2a_idx]
        assert handle is not None

        if fused_expert_output.numel() != 0:
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                weight_and_reduce_impl = TopKWeightAndReduceContiguous()
            fused_expert_output = weight_and_reduce_impl.apply(
                output=None,
                fused_expert_output=fused_expert_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        if fused_expert_output.dtype != torch.bfloat16:
            raise ValueError(
                f"DeepEP v2 combine requires bfloat16 input, "
                f"got {fused_expert_output.dtype}"
            )

        # DBO drives its own hook/receiver schedule; keep the combine
        # synchronous there (the receiver then only performs the copy).
        combine_async = do_async and not dbo_enabled()
        # Only the PCIe implementation opts in. The shared FFN consumes
        # hidden_states and has no alias with this freshly allocated output.
        direct = (
            envs.VLLM_TK300_FP4_DECODE
            and getattr(self.buffer, "supports_direct_combine", False)
            and self.use_cudagraph
            and combine_async
            and output.is_contiguous()
            and output.dtype == fused_expert_output.dtype
            and output.device == fused_expert_output.device
            and output.shape == (handle.num_source_tokens, self.buffer.hidden)
            and torch.cuda.is_current_stream_capturing()
        )
        combined_x, _, event = self.buffer.combine(
            x=fused_expert_output,
            handle=handle,
            topk_weights=None,
            async_with_compute_stream=combine_async,
            allocate_on_comm_stream=combine_async,
            **({"output_buffer": output} if direct else {}),
        )

        if do_async:
            # The combine ran on DeepEP's comm stream; the modular kernel
            # issues the shared-expert FFN before calling the receiver, which
            # joins via a device-side cudaStreamWaitEvent (no host sync, so
            # this is safe inside a captured region).
            def _receiver():
                if event.event is not None:
                    event.current_stream_wait()
                if not direct:
                    output.copy_(combined_x, non_blocking=True)

            return _receiver
        else:
            output.copy_(combined_x, non_blocking=True)
            return None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> Callable:
        receiver = self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            True,
        )
        assert receiver is not None
        return receiver

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            False,
        )


@triton.jit
def _globalize_recv_topk_idx_kernel(
    topk_idx_ptr,  # [N*topk] local expert IDs (-1 = non-local), modified in place
    psum_ptr,  # [P] per-scaleup-rank recv prefix sum; num_recv = psum[P-1]
    P,
    rank_expert_offset,
    num_experts,
    n_elements,  # N * topk
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # num_recv_tokens read on-device (no host sync) -> cudagraph-safe.
    num_recv = tl.load(psum_ptr + P - 1)
    val = tl.load(topk_idx_ptr + offs, mask=mask, other=-1)
    g = val + rank_expert_offset
    row = offs // topk
    # Keep a slot iff: it is a local expert (val >= 0), its global id is in
    # range, and its row is a real received token (< num_recv). Otherwise -1.
    valid = (val >= 0) & (g < num_experts) & (row < num_recv)
    tl.store(topk_idx_ptr + offs, tl.where(valid, g, -1), mask=mask)


def _globalize_recv_topk_idx(
    recv_topk_idx: torch.Tensor,  # [N, topk] local expert IDs, -1 = non-local
    psum_recv_per_rank: torch.Tensor,
    rank_expert_offset: int,
    num_experts: int,
) -> torch.Tensor:
    N, topk = recv_topk_idx.shape
    n = N * topk
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _globalize_recv_topk_idx_kernel[grid](
        recv_topk_idx,
        psum_recv_per_rank,
        psum_recv_per_rank.shape[0],
        rank_expert_offset,
        num_experts,
        n,
        topk=topk,
        BLOCK=BLOCK,
    )
    return recv_topk_idx
