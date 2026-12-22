# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IAAS EP32 routed experts for the TK300 target decode graph."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
_draft_scope = ContextVar("tk300_iaas_shared_draft_scope", default=None)


def shared_enabled() -> bool:
    return (
        os.getenv("VLLM_TK300_IAAS_MEGA_MOE") == "1"
        and os.getenv("VLLM_TK300_IAAS_SHARED_EXPERTS") == "1"
    )


def humming_variant(num_experts: int) -> str:
    variant = os.getenv("VLLM_TK300_HUMMING_EP32", "")
    if not variant or num_experts == 128:
        return ""
    if num_experts != 416 or not shared_enabled():
        raise ValueError("Humming EP32 requires 416 experts and shared decode")
    if variant not in ("base", "inter", "overlap"):
        raise ValueError(f"Unknown Humming EP32 variant {variant!r}")
    return variant


def pack_shared_piece(moe, name: str, weight: torch.Tensor) -> None:
    """Pack the replicated checkpoint expert before its normal linear conversion."""
    if not shared_enabled():
        return
    from iaas_kernels.rdma.tk300 import pack_tk300_shared_weight

    part, field = name.split(".shared_experts.", 1)[1].split(".")
    if part == "down_proj":
        part = "w2"
    assert part in ("w1", "w2", "w3")
    key = (part, "weight" if field == "weight" else "scale")
    if key[1] == "scale":
        assert field in ("scale", "weight_scale", "weight_scale_inv")
        assert weight.dtype in (torch.uint8, torch.float8_e8m0fnu)
    else:
        assert weight.dtype in (torch.uint8, torch.float8_e4m3fn)
    if moe.iaas_shared_panels is not None:
        raise RuntimeError(f"duplicate IAAS shared expert weights for {moe.prefix}")
    pending = moe.iaas_shared_pending
    assert key not in pending
    pending[key] = weight
    if len(pending) != 6:
        return

    device = moe.gate.weight.device
    panels = []
    with torch.no_grad():
        for parts in (("w1", "w3"), ("w2",)):
            def join(field, parts=parts):
                return torch.cat(
                    [pending[(part, field)].view(torch.uint8) for part in parts]
                ).to(device)

            panels.append(
                pack_tk300_shared_weight(
                    join("weight").view(torch.float8_e4m3fn), join("scale")
                )
            )
    moe.iaas_shared_panels = tuple(panels)
    pending.clear()


def _validate_shared_layers(model, experts: int, topk: int):
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE

    layers = [layer for layer in model.modules() if isinstance(layer, DeepseekV4MoE)]
    assert layers
    for moe in layers:
        routed = moe.experts.routed_experts
        assert moe.iaas_shared_panels is not None, moe.prefix
        assert moe.tp_size == 1 and not moe.use_sequence_parallel
        assert moe.swiglu_limit == 10.0 and moe.n_shared_experts == 1
        assert routed.global_num_experts == experts
        assert moe.n_activated_experts == topk
        assert moe.experts.routed_scaling_factor == 1.0
        assert moe.experts.routed_input_transform is None
        assert moe.experts.routed_output_transform is None
        assert not routed.apply_router_weight_on_input
        assert hasattr(routed, "iaas_w13_panel") and hasattr(routed, "iaas_w2_panel")
    return layers


def initialize_shared_draft(target, draft):
    if target.draft_session is not None:
        return target.draft_session
    layers = _validate_shared_layers(draft, 128, 3)
    session = IAASMegaMoESession(
        target.stock, target.max_rows, 128, (), num_topk=3, shared_expert=True
    )
    session.start()
    session.num_layers = len(layers)
    target.draft_session = session
    return session


@contextmanager
def draft_capture(session, rows):
    from .humming_mega_moe import CaptureScope

    scope = CaptureScope(rows, (), session)
    token = _draft_scope.set(scope)
    try:
        yield
        assert len(scope.calls) == session.num_layers, (rows, scope.calls)
    finally:
        _draft_scope.reset(token)


def apply_shared_graph(moe, hidden_states, input_ids):
    from .humming_mega_moe import _scope

    scope = _draft_scope.get() or _scope.get()
    if scope is None or not getattr(scope.session, "shared_expert", False):
        return None
    session = scope.session
    routed = moe.experts.routed_experts
    assert moe.iaas_shared_panels is not None
    assert hidden_states.shape == (scope.rows, 5120)
    assert hidden_states.dtype == torch.bfloat16
    assert session.num_experts == routed.global_num_experts
    assert session.num_topk == moe.n_activated_experts
    router_logits, _ = moe.gate(hidden_states)
    weights, ids = moe.experts.router.select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        topk_indices_dtype=routed.quant_method.topk_indices_dtype,
        input_ids=input_ids,
    )
    from humming import ops

    data, scales, _ = ops.process_input(
        hidden_states,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
    )
    output = torch.empty_like(hidden_states)
    session.runtime.forward_shared(
        data,
        scales.view(torch.uint8),
        ids.to(torch.int32).contiguous(),
        weights.contiguous(),
        *panel_views(routed),
        output,
        moe.iaas_shared_panels,
    )
    scope.calls.append((0, routed.w13_weight.data_ptr()))
    return output


def pack_checkpoint_panels(w13, w2, w13_scale, w2_scale):
    """Keep each packed weight and its scales in one movable expert row."""
    from iaas_kernels.rdma.tk300 import pack_weight, packed_expert_rows

    variant = humming_variant(w13.shape[0] * 32)
    if variant:
        from .humming_ep32_panels import pack

        rotate = variant in ("inter", "overlap")
        return pack(w13, w13_scale, rotate=rotate), pack(w2, w2_scale, rotate=rotate)

    panels = []
    for weight, scale in ((w13, w13_scale), (w2, w2_scale)):
        packed, factors = pack_weight(weight, scale, lane_bits=True, panel_packed=True)
        rows = packed_expert_rows(packed, factors)
        panels.append(rows.view(torch.int32).view(*packed.shape[:3], -1))
    return tuple(panels)


def panel_views(layer):
    # EPLB moves all bytes of each contiguous parameter, including its scales.
    panels = (layer.iaas_w13_panel, layer.iaas_w2_panel)
    if panels[0].ndim == 2:
        if not humming_variant(layer.global_num_experts):
            raise ValueError("Humming panel layout requires the EP32 launcher")
        from .humming_ep32_panels import views as humming_views

        return humming_views(panels[0], True), humming_views(panels[1], False)
    views = []
    for panel, words in zip(panels, (4096, 2048), strict=True):
        assert panel.shape[-1] == words + words // 16
        views.append((panel[..., :words], panel[..., words:].view(torch.uint8)))
    return tuple(views)


class IAASMegaMoESession:
    backend = "iaas-mega-moe"

    def __init__(
        self, stock, max_rows: int, num_experts: int, inventory: tuple,
        *, num_topk: int = 6, shared_expert: bool = False,
    ):
        assert stock.world_size == 32
        self.stock = stock
        self.rank = stock.rank
        self.max_rows = max_rows
        self.num_experts = num_experts
        self.inventory = inventory
        self.num_topk = num_topk
        self.shared_expert = shared_expert
        self.draft_session = None
        self.destroyed = False
        self.runtime = None

    def start(self) -> None:
        from iaas_kernels.rdma import TK300Decode

        variant = humming_variant(self.num_experts)
        decode = TK300Decode
        if variant:
            if not self.shared_expert or self.num_topk != 6:
                raise ValueError("Humming panels require the shared top-6 kernel")
            decode = import_module(f"hmx_{variant}.rdma.tk300").TK300Decode
        self.runtime = decode(
            self.stock.group, self.max_rows,
            num_experts=self.num_experts, num_topk=self.num_topk,
            shared_expert=self.shared_expert,
        )
        if variant:
            logger.info(
                "Humming EP32 ready rank=%d variant=%s binary=%s",
                self.rank, variant, self.runtime.lib._name,
            )
        logger.info(
            "iaas-mega-moe ready: rank=%d physical=%d capacity=%d workspace=%d "
            "combine=BF16 topk=%d shared=%s",
            self.rank, self.num_experts, self.max_rows, self.runtime.workspace_bytes,
            self.num_topk, self.shared_expert,
        )

    def reserve(self) -> None:
        # TK300Decode reserves the full workspace before graph capture.
        assert self.runtime is not None

    def destroy(self) -> None:
        from .humming_mega_moe import _sessions

        if not self.destroyed:
            if self.draft_session is not None:
                self.draft_session.destroy()
            if self.runtime is not None:
                self.runtime.close()
            self.destroyed = True
            if self.num_topk == 6:
                _sessions.pop(id(self.stock.group), None)

    def apply(self, helper, scope, output, hidden_states, w1, ids, weights) -> None:
        if humming_variant(self.num_experts):
            raise RuntimeError("Humming EP32 requires shared graph capture")
        assert self.runtime is not None
        data, scales, secondary = helper.experts.process_input(
            "w13", hidden_states, None
        )
        assert secondary is None and scales is not None
        assert scales.shape == (scope.rows, 40) and scales.dtype == torch.int32
        assert scales.is_contiguous()
        self.runtime.forward(
            data,
            scales.view(torch.uint8),
            ids.to(torch.int32).contiguous(),
            weights,
            *helper.iaas_panels,
            output,
        )
        scope.calls.append((0, w1.data_ptr()))
