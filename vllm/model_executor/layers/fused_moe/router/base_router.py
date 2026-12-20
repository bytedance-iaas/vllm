# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Callable

import torch

from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if current_platform.is_cuda_alike() or current_platform.is_xpu():

    @triton.jit
    def _count_pcp_routes(
        ids,
        copies,
        counts,
        unpadded,
        num_ids,
        TOP_K: tl.constexpr,
        LOGICAL: tl.constexpr,
        EXPERT_BLOCK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            # One extra element per redundant slot is sufficient for a compact,
            # deterministic list of replicated experts in logical order.
            logical = tl.arange(0, EXPERT_BLOCK)
            degree = tl.load(copies + logical, logical < LOGICAL, 1)
            replicated = ((degree > 1) & (degree <= 8)).to(tl.int32)
            offsets = tl.cumsum(replicated, axis=0)
            tl.store(counts + LOGICAL + offsets, logical, replicated != 0)
            tl.store(counts + LOGICAL, tl.sum(replicated, axis=0))
        else:
            offset = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
            if unpadded is not None:
                num_ids = tl.minimum(num_ids, tl.load(unpadded) * TOP_K)
            expert = tl.load(ids + offset, offset < num_ids, -1)
            valid = (expert >= 0) & (expert < LOGICAL)
            tl.atomic_add(counts + expert, 1, mask=valid, sem="relaxed")

    @triton.jit
    def _plan_pcp_replicas(
        counts,
        layout,
        physical_ids,
        copies,
        cdf,
        LOGICAL: tl.constexpr,
        STRIDE: tl.constexpr,
        SLOTS: tl.constexpr,
        SLOT_BLOCK: tl.constexpr,
    ):
        # Start from uniform splitting. Each source estimates its own contribution
        # to each destination without exchanging histograms across PCP ranks.
        ranks = tl.arange(0, 8)
        columns = tl.arange(0, SLOT_BLOCK)
        slots = ranks[:, None] * SLOTS + columns[None, :]
        logical = tl.load(layout + slots, columns[None, :] < SLOTS, 0).to(tl.int32)
        n = tl.load(counts + logical, columns[None, :] < SLOTS, 0)
        degree = tl.load(copies + logical).to(tl.float32)
        load = tl.sum(n.to(tl.float32) / degree, axis=1)
        num_replicated = tl.load(counts + LOGICAL)
        for i in range(num_replicated):
            expert = tl.load(counts + LOGICAL + 1 + i)
            rows = tl.load(counts + expert).to(tl.float32)
            num = tl.load(copies + expert).to(tl.int32)
            slot = tl.load(physical_ids + expert * STRIDE + ranks, ranks < num, 0)
            peers = slot.to(tl.int32) // SLOTS
            owns = (peers[:, None] == ranks[None, :]) & (ranks[:, None] < num)
            multiplicity = tl.sum(owns.to(tl.int32), axis=0)
            active = multiplicity > 0
            # Shift this expert's share towards less loaded peers, project to
            # nonnegative shares and renormalize. Retain equal shares if two
            # copies are co-located. Only the next expert sees this update.
            mean = tl.sum(tl.where(active, load, 0.0), axis=0) / num
            baseline = rows / num
            desired = tl.where(active, tl.maximum(0.0, baseline + mean - load), 0.0)
            scale = rows / tl.maximum(1e-6, tl.sum(desired, axis=0))
            colocated = tl.max(multiplicity, axis=0) > 1
            share = tl.where(colocated, baseline, desired * scale)
            load += tl.where(active, share - baseline, 0.0)
            ordered = tl.sum(tl.where(owns, share[None, :], 0.0), axis=1)
            cuts = tl.cumsum(ordered, axis=0) / tl.maximum(1.0, rows)
            tl.store(cdf + expert * 8 + ranks, cuts, ranks < num)

    def _pcp_replica_cdf(
        ids: torch.Tensor,
        layout: torch.Tensor,
        physical_ids: torch.Tensor,
        copies: torch.Tensor,
        unpadded: torch.Tensor | None,
    ) -> torch.Tensor | None:
        logical = copies.numel()
        physical = layout.numel()
        # Amortize planning when the expected destination work reaches one
        # 128-row grouped-GEMM tile per physical slot. Bound the one-warp scan.
        if (
            physical % 8
            or physical > 512
            or not 0 < physical - logical <= 32
            or ids.numel() * 8 < 128 * physical
        ):
            return None
        counts = torch.zeros(physical + 1, device=ids.device, dtype=torch.int32)
        cdf = torch.empty((logical, 8), device=ids.device, dtype=torch.float32)
        _count_pcp_routes[(1 + triton.cdiv(ids.numel(), 256),)](
            ids,
            copies,
            counts,
            unpadded,
            ids.numel(),
            ids.size(-1),
            logical,
            triton.next_power_of_2(logical),
            256,
        )
        _plan_pcp_replicas[(1,)](
            counts,
            layout,
            physical_ids,
            copies,
            cdf,
            logical,
            physical_ids.size(1),
            physical // 8,
            triton.next_power_of_2(physical // 8),
            num_warps=1,
        )
        return cdf

    @triton.jit
    def _eplb_map_and_record_i32_kernel(
        topk_ids_ptr,
        logical_replica_count_ptr,
        logical_to_physical_ptr,
        out_ids_ptr,
        out_ptr,
        record_enabled_ptr,
        num_unpadded_tokens_ptr,
        replica_cdf,
        num_logical_experts,
        map_slots,
        out_size,
        numel,
        num_active_experts,
        HAS_NUM_UNPADDED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
        valid_expert = (expert_id >= 0) & (expert_id < num_logical_experts)
        safe_expert_id = tl.where(valid_expert, expert_id, 0)

        # 1. Convert the logical expert ids to physical expert ids
        replica_count = tl.load(
            logical_replica_count_ptr + safe_expert_id,
            mask=mask & valid_expert,
            other=1,
        )
        # Avoid invalid modulo/div by forcing at least 1.
        replica_count = tl.maximum(replica_count, 1)
        # floor(2^32 / phi), classic Knuth multiplicative hash multiplier.
        KNUTH_MULTIPLIER = 2654435769
        token_idx = (offs // num_active_experts).to(tl.int64)
        hashed = (token_idx * KNUTH_MULTIPLIER) & 0xFFFFFFFF
        replica_idx = hashed % replica_count
        if replica_cdf is not None:
            # The high 24 bits form an exactly representable uniform fraction.
            # The last copy gets the remainder, even for rounded thresholds.
            col = tl.arange(0, 8)
            adaptive = mask & valid_expert & (replica_count > 1) & (replica_count <= 8)
            used = adaptive[:, None] & (col[None, :] < replica_count[:, None] - 1)
            cuts = tl.load(
                replica_cdf + safe_expert_id[:, None] * 8 + col[None, :],
                mask=used,
                other=2.0,
            )
            u = (hashed >> 8).to(tl.float32) * (1.0 / 16777216.0)
            chosen = tl.sum((u[:, None] >= cuts).to(tl.int32), axis=1)
            replica_idx = tl.where(adaptive, chosen, replica_idx)
        map_index = safe_expert_id * map_slots + replica_idx
        physical_id = tl.load(
            logical_to_physical_ptr + map_index,
            mask=mask & valid_expert,
            other=-1,
        )
        tl.store(out_ids_ptr + offs, physical_id, mask=mask)

        # 2. Record expert load metrics.

        # TODO(bowen): When using `FusedMoEModularKernel`, this
        # can be done in a more unified way, since
        # `FusedMoEPrepareAndFinalize` will return the expert
        # token count, in some cases directly from the kernel.
        # However, now there are many code paths not using
        # the modular kernel, e.g. calling `fused_experts`,
        # so we decide to keep the logic here.
        #
        # If later refactor moved all the MoE kernel calls
        # to the modular kernel, we can move this logic there
        # to achieve better efficiency.

        record_enabled = tl.load(record_enabled_ptr) != 0
        # Skip padded tokens when recording.
        if HAS_NUM_UNPADDED:
            num_unpadded_tokens = tl.load(num_unpadded_tokens_ptr)
            is_unpadded = offs < num_unpadded_tokens * num_active_experts
        else:
            is_unpadded = True
        valid = (
            mask
            & record_enabled
            & is_unpadded
            & (physical_id >= 0)
            & (physical_id < out_size)
        )
        safe_physical_id = tl.where(physical_id >= 0, physical_id, 0)
        tl.atomic_add(out_ptr + safe_physical_id, 1, mask=valid)

    def _eplb_map_and_record_triton(
        topk_ids: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        expert_load_view: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None,
        pcp_replica_layout: torch.Tensor | None = None,
    ) -> torch.Tensor:
        topk_ids_in = topk_ids.contiguous().to(dtype=torch.int32)
        numel = topk_ids_in.numel()
        if numel == 0:
            return topk_ids
        num_active_experts = topk_ids_in.shape[-1]
        out_flat = torch.empty((numel,), device=topk_ids.device, dtype=topk_ids.dtype)
        grid = lambda meta: (triton.cdiv(numel, meta["BLOCK_SIZE"]),)
        assert expert_load_view.is_contiguous()
        copies = logical_replica_count.contiguous()
        physical_ids = logical_to_physical_map.contiguous()
        cdf = None
        if pcp_replica_layout is not None:
            cdf = _pcp_replica_cdf(
                topk_ids_in,
                pcp_replica_layout.contiguous(),
                physical_ids,
                copies,
                num_unpadded_tokens,
            )
        _eplb_map_and_record_i32_kernel[grid](
            topk_ids_in,
            copies,
            physical_ids,
            out_flat,
            expert_load_view,
            record_enabled,
            num_unpadded_tokens,
            cdf,
            logical_replica_count.shape[0],
            logical_to_physical_map.shape[1],
            expert_load_view.shape[0],
            numel,
            num_active_experts,
            HAS_NUM_UNPADDED=num_unpadded_tokens is not None,
            BLOCK_SIZE=128 if cdf is not None else 256,
        )
        return out_flat.reshape(topk_ids.shape)

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
        pcp_replica_layout: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Fused triton implementation: mapping + optional recording in one kernel.
        return _eplb_map_and_record_triton(
            topk_ids=topk_ids,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
            expert_load_view=expert_load_view,
            record_enabled=record_enabled,
            num_unpadded_tokens=num_unpadded_tokens,
            pcp_replica_layout=pcp_replica_layout,
        )
else:

    def eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        record_enabled: torch.Tensor,
        num_unpadded_tokens: torch.Tensor | None = None,
        pcp_replica_layout: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return topk_ids


class BaseRouter(FusedMoERouter):
    """Base class providing common functionality for all router implementations.

    This class implements the template method pattern where select_experts() handles
    common pre-processing and post-processing, delegating the actual routing logic
    to the abstract _compute_routing() method.
    """

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        eplb_state: EplbLayerState | None = None,
    ):
        """Args:
        top_k: Number of experts to select per token
        global_num_experts: Total number of experts
        eplb_state: Optional EPLBLayerState for load balancing

        """
        super().__init__(eplb_state=eplb_state)
        self.top_k = top_k
        self.global_num_experts = global_num_experts
        self.capture_fn: Callable[[torch.Tensor], None] | None = None

    def set_capture_fn(self, capture_fn: Callable[[torch.Tensor], None] | None) -> None:
        """Set a capture callback for logical routed expert IDs."""
        self.capture_fn = capture_fn

    def _validate_eplb_state(self) -> None:
        """Validate that EPLB state is properly initialized if EPLB is enabled."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            if eplb_state.expert_load_view is None:
                raise ValueError("EPLB requires expert_load_view != None")
            if eplb_state.logical_to_physical_map is None:
                raise ValueError("EPLB requires logical_to_physical_map != None")
            if eplb_state.logical_replica_count is None:
                raise ValueError("EPLB requires logical_replica_count != None")
            if eplb_state.should_record_tensor is None:
                raise ValueError("EPLB requires should_record_tensor != None")
            if eplb_state.num_unpadded_tokens_tensors is None:
                raise ValueError("EPLB requires num_unpadded_tokens_tensors != None")

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Apply EPLB mapping to convert logical expert IDs to physical expert IDs."""
        if self.eplb_state is not None:
            eplb_state = self.eplb_state
            assert eplb_state.expert_load_view is not None
            assert eplb_state.logical_to_physical_map is not None
            assert eplb_state.logical_replica_count is not None
            assert eplb_state.should_record_tensor is not None
            assert eplb_state.num_unpadded_tokens_tensors is not None
            return eplb_map_to_physical_and_record(
                topk_ids=topk_ids,
                logical_to_physical_map=eplb_state.logical_to_physical_map,
                logical_replica_count=eplb_state.logical_replica_count,
                expert_load_view=eplb_state.expert_load_view,
                record_enabled=eplb_state.should_record_tensor,
                pcp_replica_layout=eplb_state.pcp_replica_layout,
                num_unpadded_tokens=eplb_state.num_unpadded_tokens_tensors[
                    dbo_current_ubatch_id()
                ],
            )
        return topk_ids

    def _convert_indices_dtype(
        self, topk_ids: torch.Tensor, indices_type: torch.dtype | None
    ) -> torch.Tensor:
        """Convert topk_ids to the desired dtype if needed."""
        if (indices_type is not None) and topk_ids.dtype != indices_type:
            topk_ids = topk_ids.to(dtype=indices_type)

        assert topk_ids.dtype == indices_type or indices_type is None
        return topk_ids

    @abstractmethod
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the actual routing logic.

        This method must be implemented by subclasses to provide the specific
        routing algorithm (e.g., grouped_topk, fused_topk, custom routing, etc.).

        Args:
            hidden_states: Input hidden states
            router_logits: Router logits for expert selection
            indices_type: Desired dtype for expert indices (may be None)
            input_ids: Token ids, for routers that condition on them

        Returns:
            tuple of (topk_weights, topk_ids)

        """
        raise NotImplementedError

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route the input hidden states to the top-k experts based on the
        router logits.

        This method implements the template method pattern:
        1. Validates EPLB state
        2. Calls _compute_routing() to get topk_weights and topk_ids
        3. Applies EPLB mapping if enabled
        4. Converts indices dtype if needed

        Returns:
            (topk_weights, topk_ids)
            (tuple[torch.Tensor, torch.Tensor]):
            The weights and expert ids computation result.

            **Compatibility**: When EPLB is not enabled, the returned ids are
            equivalent to global logical ids, so should be compatible with
            plain MoE implementations without redundant experts.

        """
        # Step 1: Validate EPLB state
        self._validate_eplb_state()

        # Step 2: Compute routing (delegated to subclass)
        topk_weights, topk_ids = self._compute_routing(
            hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
        )

        # Capture logical ids before EPLB mapping.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        # Step 3: Apply EPLB mapping
        topk_ids = self._apply_eplb_mapping(topk_ids)

        # Step 4: Convert indices dtype
        topk_ids = self._convert_indices_dtype(topk_ids, topk_indices_dtype)

        return topk_weights, topk_ids
