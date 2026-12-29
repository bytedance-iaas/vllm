# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import cache, partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    DeferredUnpermute,
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    restore_dispatched_scale_layout,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_switch_to_compute_sync,
    dbo_yield_and_switch_from_compute_to_comm,
)

if TYPE_CHECKING:
    from .pcp_peer_combine import PeerLayout


@cache
def _pcp_combine_stream(device: torch.device, priority: int) -> torch.cuda.Stream:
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
    # Apply swizzling after a2a if the MoE kernel needs it.
    a1q_scale = restore_dispatched_scale_layout(
        scales[0], quant_config.quant_dtype, quant_config.is_scale_swizzled
    )
    assert a1q_scale is not None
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
        self._peer_layout: PeerLayout | None = None
        self._allow_owner_replay = envs.VLLM_DSV41_PCP_REPLAY_OWNER_MOE
        cfg = get_current_vllm_config_or_none()
        self._pcp_overlap_finalize = (
            envs.VLLM_DSV41_PCP_AGRS_OVERLAP_FINALIZE
            and cfg is not None
            and cfg.is_dsv41_full_prefill_pcp_mooncake
            and current_platform.is_cuda()
            # Synchronous EPLB moves weights after forward joins the streams.
            and not (
                cfg.parallel_config.enable_eplb
                and cfg.parallel_config.eplb_config.use_async
            )
        )

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts):
        cfg = get_current_vllm_config_or_none()
        if cfg is None or not cfg.is_dsv41_full_prefill_pcp_mooncake:
            return
        from vllm.distributed import get_pcp_group
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingGroupedExperts,
        )
        from vllm.v1.worker.gpu.pcp_manager import pcp_rank_token_upper_bound

        from .pcp_peer_combine import PeerLayout, agree_layout

        moe = fused_experts.moe_config
        slots = moe.num_local_experts
        layout = None
        if (
            self._pcp_overlap_finalize
            and envs.VLLM_DSV41_PCP_AGRS_INT8_COMBINE
            and cfg.parallel_config.expert_placement_strategy == "linear"
            and current_platform.is_device_capability(120)
            and isinstance(fused_experts, HummingGroupedExperts)
            and fused_experts.quant_config.pre_dispatch_mx
            and moe.num_logical_experts == 384
            and 48 <= slots < 64
            and moe.num_experts == 8 * slots
            and moe.experts_per_token == 6
            and moe.hidden_dim == 5120
        ):
            spec = cfg.speculative_config
            assert spec is not None
            capacity = pcp_rank_token_upper_bound(
                cfg.scheduler_config.max_num_batched_tokens,
                cfg.scheduler_config.max_num_seqs,
                cfg.parallel_config.prefill_context_parallel_size,
                cfg.parallel_config.decode_context_parallel_size,
                1 + spec.num_speculative_tokens,
            )
            relay = envs.VLLM_DSV41_PCP_AGRS_RELAY
            fuse = relay and envs.VLLM_DSV41_PCP_AGRS_FUSE_UNPERMUTE
            priority = fuse and envs.VLLM_DSV41_PCP_AGRS_PRIORITY
            early = (
                priority
                and envs.VLLM_DSV41_PCP_AGRS_MX_DISPATCH
                and fused_experts._split_w2_tuning is not None
            )
            layout = PeerLayout(
                capacity,
                slots,
                relay=relay,
                dispatch=relay and envs.VLLM_DSV41_PCP_AGRS_MX_DISPATCH,
                fuse=fuse,
                priority=priority,
                early=early,
                split_gate=early and fused_experts._split_gate_tuning is not None,
            )
        # All producer ranks participate before any of them selects peer I/O.
        agree_layout(get_pcp_group().cpu_group, layout)
        self._peer_layout = layout

    def _replay_owner(self) -> int | None:
        if not self._allow_owner_replay or not is_forward_context_available():
            return None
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
        if self._replay_owner() is not None:
            return None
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
        assert self.supports_async_finalize() and not dbo_enabled()
        compute = current_stream()
        layout = self._peer_layout
        priority = (
            layout is not None
            and layout.priority
            and 512 <= output.size(0) <= layout.capacity
            and isinstance(weight_and_reduce_impl, DeferredUnpermute)
        )
        combine = _pcp_combine_stream(output.device, -1 if priority else 0)
        combine.wait_stream(compute)
        try:
            with torch.cuda.stream(combine):
                self.finalize(
                    output,
                    fused_expert_output,
                    topk_weights,
                    topk_ids,
                    apply_router_weight_on_input,
                    weight_and_reduce_impl,
                )
        except BaseException:
            # Finalize may already have enqueued work before failing.
            compute.wait_stream(combine)
            raise
        return lambda: compute.wait_stream(combine)

    @contextmanager
    def _comm_region(self) -> Generator[None]:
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
            assert local_token_lora_mapping is None
            group = get_ep_group()

            def broadcast(t: torch.Tensor) -> torch.Tensor:
                # Do not overwrite the residual or routing tensors on non-owners.
                buf = (
                    t.contiguous()
                    if group.rank_in_group == owner
                    else torch.empty_like(t, memory_format=torch.contiguous_format)
                )
                dist.broadcast(
                    buf.view(torch.uint8),
                    src=group.ranks[owner],
                    group=group.device_group,
                )
                return buf

            a1q = broadcast(a1q)
            topk_weights = broadcast(topk_weights)
            topk_ids = broadcast(topk_ids)
            scale = (
                a1q_scale_orig
                if scales is None
                else _unwrap_scale_and_prepare_for_moe(
                    [broadcast(scales[0])], quant_config
                )
            )
            return a1q, scale, None, topk_ids, topk_weights

        layout = self._peer_layout
        deferred = (
            layout is not None
            and layout.fuse
            and layout.unpermute_min_rows <= a1.size(0) <= layout.capacity
            and not apply_router_weight_on_input
            and scales is not None
            and topk_weights.dtype == torch.float32
        )
        meta = (
            mk.ExpertTokensMetadata(None, None, deferred_unpermute=DeferredUnpermute())
            if deferred
            else None
        )
        if (
            layout is not None
            and layout.dispatch
            and layout.dispatch_min_rows <= a1.size(0) <= layout.capacity
        ):
            from .pcp_peer_combine import get_peer
            from .pcp_peer_dispatch import DispatchRelayCombine

            # The profile has no LoRA mapping; only group scales accompany values.
            assert local_token_lora_mapping is None and scales is not None
            peer, comm = get_peer(layout, a1.device)
            assert isinstance(peer, DispatchRelayCombine)
            a1q, scale, topk_weights, topk_ids = peer.dispatch(
                a1q, scales[0], topk_weights, topk_ids, comm
            )
            if layout.early and meta is not None:
                assert meta.deferred_unpermute is not None
                meta.deferred_unpermute.project_and_send = partial(
                    peer.project_and_send,
                    topk_ids,
                    topk_weights,
                    _pcp_combine_stream(a1q.device, -1),
                )
            return a1q, scale, meta, topk_ids, topk_weights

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
        if isinstance(weight_and_reduce_impl, DeferredUnpermute):
            from .pcp_peer_combine import combine_routed

            assert self._peer_layout is not None and self._peer_layout.fuse
            weight_and_reduce_impl.wait_for_prefix()
            values, indices, offsets = weight_and_reduce_impl.inputs()
            combine_routed(
                fused_expert_output,
                topk_ids,
                output,
                self._peer_layout,
                (values, topk_weights, indices, offsets),
                prefix_sent=weight_and_reduce_impl.prefix_stream is not None,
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

        owner = self._replay_owner()
        if owner is not None:
            group = get_ep_group()
            output.copy_(out)
            dist.reduce(output, dst=group.ranks[owner], group=group.device_group)
            if group.rank_in_group != owner:
                output.zero_()
            return

        if (
            self._peer_layout is not None
            and self._peer_layout.combine_min_rows
            <= output.shape[0]
            <= self._peer_layout.capacity
            and isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP)
        ):
            from .pcp_peer_combine import combine_routed

            combine_routed(out, topk_ids, output, self._peer_layout)
            return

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
        a1_scale: torch.Tensor | None = None,
    ) -> mk.PrepareMonolithicResultType:
        """Quantize and Dispatch Router Logits."""
        assert a1_scale is None, "naive DP/EP dispatch quantizes its own input"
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

    def supports_precomputed_routing(self) -> bool:
        return True

    def prepare_routed(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Quantize and dispatch topk weights and ids instead of logits."""
        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )
        res = get_ep_group().dispatch(
            a1q,
            topk_weights,
            topk_ids,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=scales,
        )
        if scales is None:
            assert len(res) == 3
            a1q, topk_weights, topk_ids = res
            return a1q, a1q_scale_orig, topk_weights, topk_ids
        assert len(res) == 4
        a1q, topk_weights, topk_ids, gathered_scales = res
        a1q_scale = _unwrap_scale_and_prepare_for_moe(gathered_scales, quant_config)
        return a1q, a1q_scale, topk_weights, topk_ids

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
