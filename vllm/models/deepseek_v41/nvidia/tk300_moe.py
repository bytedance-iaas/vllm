# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash EP32 interleaved MegaMoE on the optional IAAS AOT wheel."""

from importlib import import_module
from os import getenv
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch.distributed as dist
from torch import nn

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group, get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE

logger = init_logger(__name__)

_EP_SIZE = 32
_HIDDEN = 5120
_INTERMEDIATE = 2304
_CAPACITY = 256
_DRAFT_CAPACITY = 96

DraftPanels: TypeAlias = tuple[
    tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]


class TK300MoERunner(MoERunner):
    """Keep the stock runner and use IAAS in supported decode graphs."""

    tk300_runtime: Any = None
    tk300_shared: tuple[torch.Tensor, torch.Tensor] | None = None
    tk300_draft_panels: DraftPanels | None = None
    tk300_capture_draft = False

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
    ):
        runtime = self.tk300_runtime
        if (
            runtime is None
            or hidden_states.shape[0] > runtime.capacity
            or not (
                self.tk300_capture_draft
                or get_forward_context().additional_kwargs.get("tk300_decode_capture")
            )
        ):
            return super()._forward_impl(
                hidden_states, router_logits, shared_experts_input, input_ids
            )

        assert self.gate is not None and self.tk300_shared is not None
        router_logits, _ = self.gate(hidden_states)
        weights, ids = self.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
            input_ids=input_ids,
        )
        padding = get_forward_context().is_padding
        if padding is not None:
            ids = ids.masked_fill(padding[: hidden_states.shape[0], None], -1)

        data, scales = mxfp8_e4m3_quantize(hidden_states)
        output = torch.empty_like(hidden_states)
        routed = self.routed_experts
        w13, w2 = self.tk300_draft_panels or (routed.tk300_w13, routed.tk300_w2)
        runtime.forward_shared(
            data.contiguous(),
            scales.view(torch.uint8).contiguous(),
            ids.contiguous(),
            weights.float().contiguous(),
            w13,
            w2,
            output,
            self.tk300_shared,
        )
        # The stock shared custom op has two outputs. IAAS already combined both.
        return torch.zeros_like(output), output


def _pack_experts(
    ffn: "DeepseekV4MoE", api: Any, *, draft: bool
) -> tuple[
    TK300MoERunner,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    DraftPanels | None,
]:
    runner = ffn.experts
    shared = ffn.shared_experts
    if (
        not isinstance(runner, TK300MoERunner)
        or shared is None
        or runner.shared_experts is None
        or runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or runner.routed_scaling_factor != 1.0
        or ffn.swiglu_limit != 10.0
        or ffn.n_shared_experts != 1
        or ffn.n_activated_experts != (3 if draft else 6)
        or ffn.use_sequence_parallel
        or ffn.gate.tid2eid is not None
        or runner.routed_experts.apply_router_weight_on_input
    ):
        raise ValueError(f"unsupported TK300 expert configuration at {ffn.prefix}")
    routed = runner.routed_experts
    num_experts = 128 if draft else 416
    if (
        routed.global_num_experts != num_experts
        or routed.local_num_experts != num_experts // _EP_SIZE
    ):
        raise ValueError(f"TK300 requires {num_experts} physical slots across EP32")
    if routed.w13_weight.device.type != "cuda":
        raise ValueError("TK300 needs CUDA-resident checkpoint weights")

    draft_panels = None
    if draft:
        panel_w13 = api.pack_weight(
            routed.w13_weight,
            routed.w13_weight_scale,
            lane_bits=True,
            panel_packed=True,
        )
        panel_w2 = api.pack_weight(
            routed.w2_weight,
            routed.w2_weight_scale,
            lane_bits=True,
            panel_packed=True,
        )
        draft_panels = (panel_w13, panel_w2)
        w13 = api.packed_expert_rows(*panel_w13)
        w2 = api.packed_expert_rows(*panel_w2)
    else:
        w13 = api.pack_interleaved_weight(routed.w13_weight, routed.w13_weight_scale)
        w2 = api.pack_interleaved_weight(routed.w2_weight, routed.w2_weight_scale)
    packed_shared = []
    for proj in (shared.gate_up_proj, shared.down_proj):
        scales = getattr(proj, "weight_scale_inv", None)
        if scales is None:
            # ModelOpt expands a checkpoint scale across its 32 output rows.
            ctx = getattr(proj.quant_method, "ctx", None)
            if getattr(ctx, "scale_block_size", None) != (32, 32):
                raise ValueError("TK300 shared expert requires 32x32 checkpoint scales")
            scales = proj.weight_scale[::32]
        packed_shared.append(api.pack_tk300_shared_weight(proj.weight, scales))
    return runner, w13, w2, (packed_shared[0], packed_shared[1]), draft_panels


@torch.no_grad()
def prepare_tk300_moe(
    config: "VllmConfig", layers: list["DeepseekV4MoE"], *, draft: bool = False
) -> Any:
    """Vote before registering native windows or committing extra expert rows."""
    parallel = config.parallel_config
    if (
        not parallel.enable_expert_parallel
        or parallel.data_parallel_size != _EP_SIZE
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return None

    ep = get_ep_group()
    if ep.world_size != _EP_SIZE or ep.ranks != get_dp_group().ranks:
        return None
    enabled = envs.VLLM_TK300_IAAS_MEGA_MOE
    reason = None
    key = None
    node = None
    api = None
    device = None
    try:
        if not enabled:
            raise ValueError("operator flag is off")
        if (
            parallel.enable_elastic_ep
            or parallel.enable_fault_tolerance
            or parallel.use_ubatching
            or parallel.expert_placement_strategy != "linear"
            or not parallel.enable_eplb
            or parallel.eplb_config.num_redundant_experts != (0 if draft else 32)
            or config.lora_config is not None
            or config.weight_transfer_config is not None
            or config.model_config is None
            or config.model_config.dtype != torch.bfloat16
            or config.model_config.enforce_eager
            or config.compilation_config.cudagraph_mode
            != CUDAGraphMode.FULL_DECODE_ONLY
            or not layers
        ):
            raise ValueError(
                "requires static EP32, supported EPLB geometry, and FULL_DECODE_ONLY"
            )
        if (
            not current_platform.is_cuda()
            or dist.get_backend(ep.device_group) != "nccl"
        ):
            raise ValueError("requires CUDA with an EP NCCL process group")
        device_idx = torch.accelerator.current_device_index()
        device = torch.device("cuda", device_idx)
        capability = current_platform.get_device_capability(device_idx)
        if (
            capability is None
            or capability.to_int() != 120
            or current_platform.num_compute_units(device_idx) < 109
        ):
            raise ValueError("requires SM120 with at least 109 SMs")
        if getenv("IAAS_TK300_CROSS_CPU_FORWARD", "1") != "1":
            raise ValueError("cross-socket forwarding is required")
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        api = import_module("iaas_kernels.rdma.tk300")
        key = (
            api.precompiled_decode_key(draft=True)
            if draft
            else api.precompiled_decode_key()
        )
        if not isinstance(key, str) or not key:
            raise ValueError("IAAS wheel did not identify its prebuilt TK300 library")
    except Exception as exc:  # noqa: BLE001
        # Every rank must reach the vote even if its package probe failed.
        reason = f"{type(exc).__name__}: {exc}"

    reports: list[Any] = [None] * _EP_SIZE
    dist.all_gather_object(reports, (enabled, reason, key, node), group=ep.cpu_group)
    if not any(report[0] for report in reports):
        return None
    bad = tuple(
        (rank, report[1])
        for rank, report in enumerate(reports)
        if report[1] is not None
    )
    if bad:
        logger.warning_once("TK300 MegaMoE disabled across EP32: %s", bad)
        return None
    keys = {report[2] for report in reports}
    nodes = [report[3] for report in reports]
    if len(keys) != 1 or (
        len(set(nodes[:16])) != 1 or len(set(nodes[16:])) != 1 or nodes[0] == nodes[16]
    ):
        logger.warning_once(
            "TK300 MegaMoE needs identical binaries and two contiguous 16-rank hosts."
        )
        return None

    assert api is not None and device is not None
    prepared = []
    error = None
    try:
        for ffn in layers:
            prepared.append(_pack_experts(ffn, api, draft=draft))
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    dist.all_gather_object(
        reports, (error, tuple(ffn.prefix for ffn in layers)), group=ep.cpu_group
    )
    if any(report[0] is not None or report[1] != reports[0][1] for report in reports):
        logger.warning_once(
            "TK300 MegaMoE weight preparation failed; using stock experts: %s",
            tuple(report[0] for report in reports),
        )
        return None

    # Initialize the existing EP NCCL communicator before the wheel reads it.
    assert device.index is not None
    dist.barrier(group=ep.device_group, device_ids=[device.index])
    # Do not downgrade a single rank after collective window registration starts.
    runtime = api.TK300Decode(
        ep.device_group,
        _DRAFT_CAPACITY if draft else _CAPACITY,
        num_experts=128 if draft else 416,
        num_topk=3 if draft else 6,
        hidden=_HIDDEN,
        intermediate=_INTERMEDIATE,
        shared_expert=True,
        interleaved=not draft,
        prebuilt_only=True,
    )
    for runner, w13, w2, shared, draft_panels in prepared:
        # EPLB snapshots live parameters by physical row. Move scales, IAAS
        # panels and original stock weights together at the same slot.
        runner.tk300_draft_panels = draft_panels
        runner.routed_experts.register_parameter("tk300_w13", nn.Parameter(w13, False))
        runner.routed_experts.register_parameter("tk300_w2", nn.Parameter(w2, False))
        runner.tk300_shared = shared
        runner.tk300_runtime = runtime
    logger.info_once(
        "TK300 %s MegaMoE ready: capacity=%d, binary=%s",
        "draft" if draft else "interleaved",
        runtime.capacity,
        key,
    )
    return runtime


def close_tk300_moe(runtime: Any, layers: list["DeepseekV4MoE"]) -> None:
    runtime.close()
    for ffn in layers:
        if isinstance(runner := ffn.experts, TK300MoERunner):
            runner.tk300_runtime = None
            runner.tk300_shared = None
            runner.tk300_draft_panels = None
            runner.routed_experts.register_parameter("tk300_w13", None)
            runner.routed_experts.register_parameter("tk300_w2", None)
