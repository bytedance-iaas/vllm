# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache, partial

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.platforms import current_platform
from vllm.utils.flashinfer import nvfp4_block_scale_interleave
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_switch_to_compute_sync,
    dbo_yield_and_switch_from_compute_to_comm,
)

logger = init_logger(__name__)


@cache
def _pcp_combine_stream(device: torch.device, priority: int = 0) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device, priority=priority)


def _quantize_and_setup_dispatch(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    defer_input_quant: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]:
    # Defer input quantization to the MoE kernel.
    if defer_input_quant:
        a1q = a1
        a1q_scale = None
    elif getattr(quant_config, "pre_dispatch_mx", False):
        from vllm.model_executor.layers.quantization.utils.humming.moe import (
            HummingMoEQuantConfig,
        )

        assert isinstance(quant_config, HummingMoEQuantConfig)
        a1q, a1q_scale = quant_config.quantize_mx_for_dispatch(a1)
        # The packed int32 scales keep their native row order through gather
        # and expert permutation, without unpacking the E8M0 exponents.
        return a1q, [a1q_scale], a1q_scale
    else:
        input_sf = (
            quant_config.a1_gscale
            if quant_config.use_nvfp4_w4a4
            else quant_config.a1_scale
        )

        # NOTE: swizzling pads the scales to multiple of 128
        # which makes the scales tensor different shape than
        # the hidden states, breaking the A2A kernel. So, we
        # delay the swizzling until after the A2A.
        a1q, a1q_scale = moe_kernel_quantize_input(
            a1,
            input_sf,
            quant_dtype=quant_config.quant_dtype,
            per_act_token_quant=quant_config.per_act_token_quant,
            block_shape=quant_config.block_shape,
            is_scale_swizzled=False,
            mx_alignment=quant_config.mx_alignment,
        )

    # Skip gathering scales if we have static quantization
    # (the scale is a scalar, replicated on all ranks) or
    # if quantization is deferred.
    skip_gather_scales = a1q_scale is None or a1q_scale.ndim == 0
    scales = None if skip_gather_scales else [a1q_scale]

    return a1q, scales, a1q_scale


def _unwrap_scale_and_prepare_for_moe(
    scales: list[torch.Tensor] | None,
    quant_config: FusedMoEQuantConfig,
) -> torch.Tensor:
    assert scales is not None and len(scales) == 1
    a1q_scale = scales[0]
    # Apply swizzling after a2a if the MoE kernel needs it.
    if quant_config.quant_dtype == "nvfp4" and quant_config.is_scale_swizzled:
        assert a1q_scale is not None
        if a1q_scale.element_size() == 1:
            a1q_scale = a1q_scale.view(torch.uint8)
        a1q_scale = nvfp4_block_scale_interleave(a1q_scale)

    return a1q_scale


class MoEPrepareAndFinalizeNaiveDPEPModular(mk.FusedMoEPrepareAndFinalizeModular):
    """Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the topk weights and ids.
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers
        # Set by FusedMoEWithLoRA.set_mapping() when LoRA is active. When
        # present, prepare() dispatches the per-token LoRA mapping alongside
        # hidden_states and writes the gathered result back to the context so
        # experts can use the per-rank-local mapping.
        self._lora_context = None
        cfg = get_current_vllm_config_or_none()
        self._pcp_overlap_finalize = (
            os.getenv("VLLM_DSV41_PCP_AGRS_OVERLAP_FINALIZE") == "1"
            and cfg is not None
            and cfg.is_dsv41_full_prefill_pcp_mooncake
            and cfg.model_config.enforce_eager
            and cfg.lora_config is None
            and not cfg.parallel_config.enable_dbo
            # The finalize-only receiver joins the combine stream before
            # forward returns. Synchronous EPLB moves weights after that
            # join. Keep concurrent weight migration on the original path.
            and not (
                cfg.parallel_config.enable_eplb
                and cfg.parallel_config.eplb_config.use_async
            )
            and cfg.parallel_config.all2all_backend == "allgather_reducescatter"
            and current_platform.is_cuda()
        )
        # A smaller profile can lock a workspace that does not cover the
        # largest unsplit forward. All ranks must make the same split.
        self.pcp_pipeline = (
            self._pcp_overlap_finalize
            and os.getenv("VLLM_DSV41_PCP_AGRS_PIPELINE") == "1"
            and cfg is not None
            and cfg.scheduler_config.max_num_batched_tokens
            >= 2 * 1024 * cfg.parallel_config.prefill_context_parallel_size
        )
        self.pcp_peer_capacity = 0
        self.pcp_peer_slots = 0
        self._pcp_fuse_unpermute = (
            os.getenv("VLLM_DSV41_PCP_AGRS_RELAY") == "1"
            and os.getenv("VLLM_DSV41_PCP_AGRS_FUSE_UNPERMUTE") == "1"
        )
        self._pcp_priority_combine = (
            self._pcp_fuse_unpermute
            and os.getenv("VLLM_DSV41_PCP_AGRS_PRIORITY") == "1"
        )
        self._pcp_early_combine = (
            self._pcp_priority_combine
            and os.getenv("VLLM_DSV41_PCP_AGRS_EARLY_COMBINE") == "1"
        )
        # With both sparse MX dispatch and fused unpermutation the two
        # PCIe switch relays amortize their fences from one 128-row tile.
        # Keep the independent crossovers for the other transport paths.
        grouped_relay = (
            self._pcp_early_combine
            and os.getenv("VLLM_DSV41_PCP_AGRS_MX_DISPATCH") == "1"
            and os.getenv("VLLM_DSV41_PCP_AGRS_WIDE_MX") == "1"
        )
        self._dispatch_min_rows = 128 if grouped_relay else 512
        self._unpermute_min_rows = 128 if grouped_relay else 320
        self._combine_min_rows = 128 if grouped_relay else 256
        self._pcp_owner_moe = os.getenv("VLLM_DSV41_PCP_REPLAY_OWNER_MOE") == "1"
        if (
            self._pcp_overlap_finalize
            and not self.pcp_pipeline
            and cfg is not None
            and os.getenv("VLLM_DSV41_PCP_AGRS_INT8_COMBINE") == "1"
            and cfg.parallel_config.expert_placement_strategy == "linear"
            and cfg.parallel_config.tensor_parallel_size == 1
            and current_platform.is_device_capability(120)
        ):
            from vllm.v1.worker.gpu.pcp_manager import pcp_rank_token_upper_bound

            # Each prompt rounds its two chunks independently. Size both IPC
            # banks like the rank-local forward, including replicated drafts.
            spec = cfg.speculative_config
            assert spec is not None
            self.pcp_peer_capacity = pcp_rank_token_upper_bound(
                cfg.scheduler_config.max_num_batched_tokens,
                cfg.scheduler_config.max_num_seqs,
                cfg.parallel_config.prefill_context_parallel_size,
                cfg.parallel_config.decode_context_parallel_size,
                1 + spec.num_speculative_tokens,
            )

    def _replay_owner(self) -> int | None:
        if not self.pcp_peer_capacity or not self._pcp_owner_moe:
            return None
        from vllm.forward_context import get_forward_context

        return get_forward_context().additional_kwargs.get("pcp_replay_owner")

    def set_lora_context(self, ctx) -> None:
        self._lora_context = ctx

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def _allocate_combine_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        return get_ep_group().allocate_combine_input(
            shape,
            dtype,
            device,
            is_sequence_parallel=self.is_sequence_parallel,
        )

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            return self._allocate_combine_input(shape, dtype, device)
        return None

    def supports_dbo(self) -> bool:
        # prepare()/finalize() hand the collective to the comm stream
        # themselves (see _comm_region), so the synchronous path is DBO-safe.
        # supports_async() stays False: it also selects MK-internal
        # shared-expert overlap. Only validated on ROCm so far.
        return current_platform.is_rocm()

    def supports_async_finalize(self) -> bool:
        return self._pcp_overlap_finalize

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> Callable[[], None]:
        assert self._pcp_overlap_finalize and not dbo_enabled()
        compute = current_stream()
        # At larger batch sizes the shared expert's GEMMs can delay both
        # peer writes and the visibility fences. Use the same dependency
        # chain on a priority stream only for the routed relay path.
        priority = 0
        if (
            self._pcp_priority_combine
            and 512 <= output.shape[0] <= self.pcp_peer_capacity
            and isinstance(weight_and_reduce_impl, mk.DeferredUnpermute)
        ):
            priority = -1
            logger.info_once("Using a priority stream for PCP MoE relay combine.")
        comm = _pcp_combine_stream(output.device, priority)
        comm.wait_stream(compute)
        try:
            with torch.cuda.stream(comm):
                self.finalize(
                    output,
                    fused_expert_output,
                    topk_weights,
                    topk_ids,
                    apply_router_weight_on_input,
                    weight_and_reduce_impl,
                )
        except BaseException:
            compute.wait_stream(comm)
            raise
        return lambda: compute.wait_stream(comm)

    @contextmanager
    def _comm_region(self) -> Iterator[None]:
        """Scope the dispatch/combine collective runs in.

        Without DBO the collective runs on the calling stream. Under DBO it
        runs on the comm stream so the peer ubatch can compute while it is in
        flight, using the same compute/comm handoff as DeepEP-HT. Graph
        capture keeps every collective on the capture stream, so overlap is
        limited to eager steps (prefill).
        """
        if not dbo_enabled() or torch.cuda.is_current_stream_capturing():
            yield
            return
        # Release the CPU to the peer ubatch so it can enqueue compute while
        # this ubatch's collective runs; the compute stream waits on exit.
        dbo_yield_and_switch_from_compute_to_comm()
        try:
            yield
        finally:
            dbo_switch_to_compute_sync()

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
        """Quantize and Dispatch Topk Weights and Topk Ids."""
        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )

        # When LoRA is active, dispatch the per-token LoRA id along with
        # hidden_states so every rank receives the correct mapping for the
        # tokens it ends up processing. The punica_wrapper stores indices as
        # int64 but the moe_lora_align_block_size kernel expects int32, so
        # pull the pre-cast view from token_mapping_meta.
        lora_ctx = self._lora_context
        local_token_lora_mapping = None
        if lora_ctx is not None:
            local_token_lora_mapping = (
                lora_ctx.punica_wrapper.token_mapping_meta.token_lora_mapping[
                    : a1.shape[0]
                ]
            )

        extra_tensors: list[torch.Tensor] | None = None
        if scales is not None:
            extra_tensors = list(scales)
        if local_token_lora_mapping is not None:
            if extra_tensors is None:
                extra_tensors = []
            extra_tensors.append(local_token_lora_mapping)

        owner = self._replay_owner()
        if owner is not None:
            from .pcp_peer_combine import _get_peer, broadcast_replay

            assert scales is not None and len(scales) == 1
            assert local_token_lora_mapping is None
            _, comm = _get_peer(self.pcp_peer_capacity, a1q.device, self.pcp_peer_slots)
            a1q, a1q_scale, topk_ids, topk_weights = broadcast_replay(
                a1q, scales[0], topk_ids, topk_weights, owner, comm
            )
            return a1q, a1q_scale, None, topk_ids, topk_weights

        routed = None
        if (
            self._dispatch_min_rows <= a1.shape[0] <= self.pcp_peer_capacity
            and a1q.shape[1] == 2560
            and a1q.dtype == torch.uint8
            and scales is not None
            and len(scales) == 1
            and scales[0].dtype == torch.int32
            and local_token_lora_mapping is None
        ):
            from .pcp_peer_combine import dispatch_mx

            routed = dispatch_mx(
                a1q,
                scales[0],
                topk_weights,
                topk_ids,
                self.pcp_peer_capacity,
                self.pcp_peer_slots,
            )
        if routed is not None:
            a1q, a1q_scale, topk_weights, topk_ids = routed
        else:
            with self._comm_region():
                res = get_ep_group().dispatch(
                    a1q,
                    topk_weights,
                    topk_ids,
                    is_sequence_parallel=self.is_sequence_parallel,
                    extra_tensors=extra_tensors,
                )

            if extra_tensors is None:
                assert len(res) == 3
                a1q, topk_weights, topk_ids = res
                a1q_scale = a1q_scale_orig
            else:
                assert len(res) == 4
                a1q, topk_weights, topk_ids, gathered_extras = res
                gathered_extras = list(gathered_extras)
                if local_token_lora_mapping is not None:
                    dispatched_lora_mapping = gathered_extras.pop()
                    assert lora_ctx is not None
                    lora_ctx.local_token_lora_mapping = dispatched_lora_mapping
                if scales is not None:
                    a1q_scale = _unwrap_scale_and_prepare_for_moe(
                        gathered_extras, quant_config
                    )
                else:
                    a1q_scale = a1q_scale_orig

        meta = None
        if (
            self._pcp_fuse_unpermute
            and self._unpermute_min_rows <= a1.shape[0] <= self.pcp_peer_capacity
            and not apply_router_weight_on_input
            and a1q_scale is not None
            and topk_weights.dtype == torch.float32
            and topk_weights.is_contiguous()
        ):
            # The owner-only broadcast above never reaches this path.
            assert topk_ids.shape[0] == a1.shape[0] * 8
            deferred = mk.DeferredUnpermute()
            if self._pcp_early_combine and routed is not None:
                # Routed dispatch has already established a relay on every
                # rank. Do not open new communication groups inside a GEMM.
                from .pcp_peer_combine import _get_peer

                peer, _ = _get_peer(
                    self.pcp_peer_capacity, a1q.device, self.pcp_peer_slots
                )
                deferred.project_and_send = partial(
                    peer.project_and_send,
                    topk_ids,
                    topk_weights,
                    _pcp_combine_stream(a1q.device, -1),
                )
            meta = mk.ExpertTokensMetadata(None, None, deferred_unpermute=deferred)
        return a1q, a1q_scale, meta, topk_ids, topk_weights

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        owner = self._replay_owner()
        if owner is not None:
            from .pcp_peer_combine import _get_peer, reduce_replay

            assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP)
            _, comm = _get_peer(
                self.pcp_peer_capacity, output.device, self.pcp_peer_slots
            )
            reduce_replay(fused_expert_output, output, owner, comm)
            return

        if (
            self.pcp_peer_capacity
            and self._combine_min_rows <= output.shape[0] <= self.pcp_peer_capacity
            and isinstance(
                weight_and_reduce_impl, (TopKWeightAndReduceNoOP, mk.DeferredUnpermute)
            )
        ):
            from .pcp_peer_combine import combine_routed

            # The router already converted logical to physical ids. Only
            # the layout of those physical slots is fixed across EPLB moves.
            permuted = None
            prefix_sent = False
            if isinstance(weight_and_reduce_impl, mk.DeferredUnpermute):
                values, indices, offsets = weight_and_reduce_impl.inputs()
                permuted = values, topk_weights, indices, offsets
                weight_and_reduce_impl.wait_for_prefix()
                prefix_sent = weight_and_reduce_impl.prefix_stream is not None
            combine_routed(
                fused_expert_output,
                topk_ids,
                output,
                self.pcp_peer_capacity,
                permuted,
                slots=self.pcp_peer_slots,
                prefix_sent=prefix_sent,
            )
            return
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceContiguous()

        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            # allocate_fused_expert_output already selected the combine input.
            # Reuse it directly; the symmetric allocator may return a new view
            # object for the same high-water backing allocation.
            combine_input = fused_expert_output
        else:
            combine_input = self._allocate_combine_input(
                (topk_ids.shape[0], fused_expert_output.shape[-1]),
                fused_expert_output.dtype,
                fused_expert_output.device,
            )
        out = weight_and_reduce_impl.apply(
            output=combine_input,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

        with self._comm_region():
            get_ep_group().combine_into_output(
                out,
                output,
                is_sequence_parallel=self.is_sequence_parallel,
            )


class MoEPrepareAndFinalizeNaiveDPEPMonolithic(mk.FusedMoEPrepareAndFinalizeMonolithic):
    """Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the router logits (the MoE kernel runs the router internally).
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def prepare(
        self,
        a1: torch.Tensor,
        router_logits: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareMonolithicResultType:
        """Quantize and Dispatch Router Logits."""
        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )

        res = get_ep_group().dispatch_router_logits(
            a1q,
            router_logits,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=scales,
        )

        if scales is None:
            assert len(res) == 2
            a1q, router_logits = res
            a1q_scale = a1q_scale_orig
        else:
            assert len(res) == 3
            a1q, router_logits, scales = res
            a1q_scale = _unwrap_scale_and_prepare_for_moe(scales, quant_config)

        return a1q, a1q_scale, router_logits

    def finalize(
        self,
        fused_expert_output: torch.Tensor,
    ) -> torch.Tensor:
        out = get_ep_group().combine(
            fused_expert_output, is_sequence_parallel=self.is_sequence_parallel
        )
        return out


def make_moe_prepare_and_finalize_naive_dp_ep(
    use_monolithic: bool,
    is_sequence_parallel: bool = False,
    num_dispatchers: int = 1,
) -> MoEPrepareAndFinalizeNaiveDPEPModular | MoEPrepareAndFinalizeNaiveDPEPMonolithic:
    return (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
        if use_monolithic
        else MoEPrepareAndFinalizeNaiveDPEPModular(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
    )
