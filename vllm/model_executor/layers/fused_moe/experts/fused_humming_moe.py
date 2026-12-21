# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for Humming."""

import json
import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
    moe_permute_mxfp4,
    moe_permute_unpermute_supported,
    moe_prepare_scatter,
    moe_unpermute,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    INT8_DTYPE,
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4Static,
    kStaticTensorScale,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.utils.humming import (
        HummingMoEQuantConfig,
    )
    from vllm.utils.humming import (
        GemmType as HummingGemmType,
    )
    from vllm.utils.humming import (
        LayerConfig as HummingLayerConfig,
    )


logger = init_logger(__name__)


def _is_supported_wna16_weight_key(weight_key: QuantKey | None) -> bool:
    if weight_key is None or weight_key.scale2 is not None:
        return False

    group_shape = weight_key.scale.group_shape
    if not (
        group_shape == GroupShape.PER_CHANNEL
        or (group_shape.row == 1 and group_shape.col > 0)
    ):
        return False

    dtype = weight_key.dtype
    if dtype in (INT4_DTYPE, INT8_DTYPE, torch.uint8):
        return True

    return (
        isinstance(dtype, ScalarType)
        and dtype.is_integer()
        and not dtype.is_signed()
        and 2 <= dtype.size_bits <= 8
    )


def get_humming_moe_gemm_type(moe_config: FusedMoEConfig | None = None) -> str:
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    if env_gemm_type is not None and env_gemm_type.lower() != "auto":
        env_gemm_type = env_gemm_type.lower()
        if env_gemm_type == "grouped":
            gemm_type = "grouped_contiguous"
        else:
            gemm_type = env_gemm_type
    elif moe_config is not None and moe_config.moe_parallel_config.use_ep:
        gemm_type = "grouped_contiguous"
    else:
        gemm_type = "indexed"

    logger.info_once(f"Using {gemm_type} gemm for humming moe")  # noqa
    return gemm_type


class HummingExpertsBase(mk.FusedMoEExpertsModular):
    quant_config: "HummingMoEQuantConfig"

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        humming_quant_config = cast("HummingMoEQuantConfig", quant_config)
        self.humming_configs: dict[str, HummingLayerConfig] = {
            "w13": humming_quant_config.w1_humming_config,
            "w2": humming_quant_config.w2_humming_config,
        }
        self.locks = create_humming_locks(moe_config.device)
        self.num_experts = moe_config.num_local_experts
        self.global_num_experts = moe_config.num_experts
        self.quant_config = humming_quant_config
        self.init_humming_moe()

        if self.is_batched():
            assert max_num_tokens is not None and num_dispatchers is not None

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def init_humming_moe(self):
        from vllm.utils.humming import get_heuristics_config

        self.compute_config = {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
            "gemm_type": self.humming_gemm_type().value,
        }
        self.w13_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w13"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.w2_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w2"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.compute_config_str = json.dumps(self.compute_config)
        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)
        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)

    def process_input(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        quanted_input: torch.Tensor | None,
        input_scale: torch.Tensor | None = None,
        expert_tokens: torch.Tensor | None = None,
        activation: MoEActivation | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )
        from vllm.utils.humming import may_process_input

        quant_config = self.quant_config
        config = self.humming_configs[sublayer_name]
        if input_scale is not None:
            assert scatter_idx is None
            if activation is not None:
                raise ValueError("Cannot apply activation to prequantized input")
            return inputs, input_scale, None

        activation_kwargs = {}
        if activation is not None:
            activation_config = self.activation_config
            activation_kwargs = get_humming_activation(activation, activation_config)

        prefix = "w1" if sublayer_name == "w13" else "w2"
        scale = getattr(quant_config, f"{prefix}_input_scale")
        scale2 = getattr(quant_config, f"{prefix}_input_scale_2")
        mode = config.input_quant_mode
        layout = "grouped_mask" if self.is_batched() else "normal"
        if scatter_idx is not None:
            layout = "scatter"

        hadamard_block_size = getattr(quant_config, f"{prefix}_hadamard_block_size")
        has_input_processing = (
            mode.should_quantize
            or (hadamard_block_size is not None and hadamard_block_size > 1)
            or activation is not None
            or scatter_idx is not None
            or num_valid_tokens is not None
        )
        inputs, group_scales, token_scales = may_process_input(
            config,
            inputs=inputs,
            outputs=quanted_input if has_input_processing else None,
            token_scales=scale2 if mode.has_secondary_scale else scale,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens if layout == "grouped_mask" else None,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            **activation_kwargs,
        )
        input_scale = group_scales if mode.has_group_scale else token_scales
        input_scale_2 = token_scales if mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def humming_forward(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor | None,
        outputs: torch.Tensor,
        input_scale_2: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        from vllm.utils.humming import humming_forward

        index = 1 if sublayer_name == "w13" else 2
        return humming_forward(
            self.humming_configs[sublayer_name],
            inputs=inputs,
            weight=weight,
            weight_scale=getattr(self.quant_config, f"w{index}_scale"),
            zero_point=getattr(self.quant_config, f"w{index}_zp"),
            bias=getattr(self.quant_config, f"w{index}_bias"),
            weight_scale_2=getattr(self.quant_config, f"g{index}_alphas"),
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=self.locks,
            **kwargs,
        )

    def _get_permute_scratch(self) -> MoEPermuteScratch | None:
        if not moe_permute_unpermute_supported():
            return None

        return get_moe_permute_scratch(
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
            device=torch.device(self.moe_config.device),
        )

    def get_global_valid_shape_m(self, topk_ids: torch.Tensor):
        ctx = get_forward_context()
        if ctx.dp_metadata is not None:
            num_tokens = ctx.dp_metadata.num_tokens_across_dp_cpu.sum().item()
            return num_tokens * self.moe_config.experts_per_token

        # A single-owner replay broadcast omits padding, not expert work.
        # Keep the same GEMM tuning bucket as the padded PCP all-gather:
        # changing the K tile can change the MXFP4 accumulation order.
        rows = ctx.additional_kwargs.get("pcp_replay_gathered_rows", topk_ids.size(0))
        return rows * topk_ids.size(1)

    def estimate_local_valid_shape_m(self, topk_ids: torch.Tensor):
        # estimate shape_m for kernel tuning
        global_valid_shape_m = self.get_global_valid_shape_m(topk_ids)
        num_experts = self.num_experts
        global_num_experts = self.global_num_experts
        return math.ceil(global_valid_shape_m * num_experts / global_num_experts)

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        raise NotImplementedError

    @classmethod
    def is_batched(cls) -> bool:
        return cls.activation_format() == mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (
            activation_key is not None
            and activation_key.scale == kNvfp4Dynamic.scale
            and activation_key.dtype == kNvfp4Dynamic.dtype
            and activation_key.scale2 is not None
            and not activation_key.scale2.static
            and activation_key.scale2.group_shape == GroupShape.PER_TOKEN
            and activation_key.scale2.dtype == torch.float32
        ):
            activation_key = replace(activation_key, scale2=kStaticTensorScale)
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, kFp8DynamicTokenSym),
            # MXFP4 weight (group-32 e8m0) with block-FP8 activation
            # (group-128 float32). Runs via WGMMA software dequant, so it
            # works on Hopper (SM90/H200) as well as Blackwell.
            (kMxfp4Static, kFp8Dynamic128Sym),
            (kNvfp4Static, None),
            (kNvfp4Static, kFp8DynamicTokenSym),
            (kMxfp8Static, None),
            (kMxfp8Static, kFp8DynamicTokenSym),
            (kFp8StaticChannelSym, None),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, None),
            (kFp8Static128BlockSym, kFp8DynamicTokenSym),
            (kInt4Static, None),
            (kInt4Static, kFp8DynamicTokenSym),
            (kInt8Static, None),
            (kInt8Static, kFp8DynamicTokenSym),
            # Checkpoint-driven (weight, activation) pairs the dense/MoE oracles
            # pass. Humming defers input quant (see expects_unquantized_inputs),
            # so the activation key does not constrain support.
            # fp8 (compressed-tensors / native / modelopt)
            (kFp8StaticChannelSym, kFp8StaticTensorSym),
            (kFp8StaticChannelSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8Dynamic128Sym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            # int8 (compressed-tensors w8a8 / experts_int8)
            (kInt8StaticChannelSym, None),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            # nvfp4 (compressed-tensors / modelopt / quark)
            (kNvfp4Static, kNvfp4Dynamic),
            # mxfp8 (compressed-tensors / modelopt / online)
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A or (
            activation_key in (None, kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            and _is_supported_wna16_weight_key(weight_key)
        )

    def _prequantizes_dispatch_activation(self) -> bool:
        """Whether the prepare/finalize step should quantize activations before
        the (EP all-to-all) dispatch instead of leaving it to Humming.

        This is enabled only for block-FP8 (group-128) activations: quantizing
        to FP8 before dispatch sends FP8 rather than BF16 over the interconnect,
        and Humming then consumes the pre-quantized FP8 + scale directly (see
        the apply() methods, which forward the dispatch scale into
        HummingExpertsBase.process_input, which is a
        no-op when an input scale is already supplied). The scale layout
        produced by vLLM's block-FP8 quantization ([M, K // 128] float32,
        row-major) matches what the Humming WGMMA grouped GEMM expects.
        """
        quant_config = self.quant_config
        return (
            quant_config.is_block_quantized
            and quant_config.quant_dtype == current_platform.fp8_dtype()
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether the prepare/finalize step should defer input quantization to
        the experts (by setting defer_input_quant=True and passing unquantized
        inputs).

        Humming normally quantizes inputs internally via
        HummingExpertsBase.process_input() in apply(), so we defer quantization
        (return True) to avoid quantizing twice -- once in prepare and once in
        Humming's apply().

        The exception is block-FP8 (group-128) activations, which are quantized
        before the dispatch to save interconnect bandwidth (see
        _prequantizes_dispatch_activation): for those we must NOT defer.
        """
        return not self._prequantizes_dispatch_activation()

    @staticmethod
    def _supports_current_device() -> bool:
        platform = current_platform
        return (
            has_humming()
            and platform.is_cuda()
            and platform.has_device_capability((7, 5))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        meta1 = self.humming_configs["w13"]
        meta2 = self.humming_configs["w2"]

        assert meta1.num_experts == meta2.num_experts

        num_experts = meta1.num_experts
        top_k = topk_ids.size(1)
        assert w1.size(0) == num_experts
        assert w2.size(0) == num_experts

        if not self.is_batched():
            num_tokens = a1.size(0)
            assert topk_ids.size(0) == num_tokens
        else:
            assert a1.dim() == 3
            assert a1.size(0) == num_experts
            num_tokens = a1.size(1)

        intermediate_dim = meta2.shape_k - meta2.pad_shape_k
        hidden_dim = meta1.shape_k - meta1.pad_shape_k
        return meta1.num_experts, num_tokens, intermediate_dim, hidden_dim, top_k

    def get_buffer_metas(self, M: int, topk: int, activation: MoEActivation):
        from vllm.utils.humming import GemmType as HummingGemmType
        from vllm.utils.humming import dtypes

        num_experts = self.num_experts
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        gate_up_dim = w13_config.shape_n - w13_config.pad_shape_n
        intermediate_dim = w2_config.shape_k - w2_config.pad_shape_k
        K = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(num_experts, int)
        assert isinstance(gate_up_dim, int)
        assert isinstance(intermediate_dim, int)
        assert isinstance(K, int)
        assert intermediate_dim == self.adjust_N_for_activation(gate_up_dim, activation)

        # hidden_states
        # -> quanted_gate_up_input (Hadamard + optional quantization)
        # -> gate_up_output
        # -> quanted_down_input (activation + Hadamard + optional quantization)
        # -> down_output
        # (-> output) (if not is_batched)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The final output buffer is supplied by the modular kernel and may
        # alias workspace1.

        output_shape: tuple[int, ...]
        if self.is_batched():
            max_num_tokens = self.max_num_tokens
            num_dispatchers = self.num_dispatchers
            assert max_num_tokens is not None and num_dispatchers is not None
            real_shape_m = num_experts * max_num_tokens * num_dispatchers
            input_shape_m = real_shape_m
            output_shape = (num_experts, max_num_tokens * num_dispatchers, K)
        else:
            input_shape_m = M
            if self.humming_gemm_type() != HummingGemmType.INDEXED:
                input_shape_m = M * topk
            real_shape_m = M * topk
            output_shape = (M, K)

        a_dtype = self.humming_configs["w13"].a_dtype
        c_dtype = self.humming_configs["w13"].c_dtype
        down_a_dtype = w2_config.a_dtype
        torch_dtype_map = {
            dtypes.float16: torch.float16,
            dtypes.bfloat16: torch.bfloat16,
            dtypes.float32: torch.float32,
            dtypes.float8e3m4: torch.uint8,
            dtypes.float8e4m3: torch.float8_e4m3fn,
            dtypes.float8e5m2: torch.float8_e5m2,
            dtypes.int8: torch.int8,
            dtypes.int4: torch.uint8,
            dtypes.float4e0m3: torch.uint8,
            dtypes.float4e2m1: torch.uint8,
        }

        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, K),
                "dtype": torch_dtype_map[a_dtype],
            },
            "gate_up_output": {
                "shape": (real_shape_m, gate_up_dim),
                "dtype": torch_dtype_map[c_dtype],
            },
            "quanted_down_input": {
                "shape": (real_shape_m, intermediate_dim),
                "dtype": torch_dtype_map[down_a_dtype],
            },
            "down_output": {
                "shape": output_shape if self.is_batched() else (real_shape_m, K),
                "dtype": torch_dtype_map[c_dtype],
            },
            "output": {
                "shape": output_shape,
                "dtype": torch_dtype_map[c_dtype],
            },
        }

        for key in buffer_metas:
            meta = buffer_metas[key]
            input_dtype = down_a_dtype if key == "quanted_down_input" else a_dtype
            if "quanted" in key and input_dtype.num_bits == 4:
                last_dim = meta["shape"][-1]
                if last_dim % 2 != 0:
                    raise ValueError(
                        f"Int4 packing requires last dimension to be even, "
                        f"got {last_dim} for buffer '{key}'"
                    )
                meta["shape"] = meta["shape"][:-1] + (last_dim // 2,)

        required_buffers = [
            "quanted_gate_up_input",
            "gate_up_output",
            "quanted_down_input",
            "down_output",
        ]

        # batched moe use down_output as output
        if not self.is_batched():
            required_buffers.append("output")

        return buffer_metas, required_buffers

    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)

        workspace1_nbytes = 0
        workspace2_nbytes = 0

        for index, name in enumerate(required_buffers[::-1]):
            buffer_meta = buffer_metas[name]
            nelement = math.prod(buffer_meta["shape"])
            nbytes = nelement * buffer_meta["dtype"].itemsize
            if index % 2 == 0:
                workspace1_nbytes = max(workspace1_nbytes, nbytes)
            else:
                workspace2_nbytes = max(workspace2_nbytes, nbytes)

        output_key = "down_output" if self.is_batched() else "output"
        output_shape = buffer_metas[output_key]["shape"]
        elem_size = self.moe_config.in_dtype.itemsize

        return (
            (workspace1_nbytes // elem_size,),
            (workspace2_nbytes // elem_size,),
            output_shape,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return self._workspace_shapes(M, topk, activation)

    def make_workspaces(self, M: int, topk: int, activation: MoEActivation):
        shapes = self._workspace_shapes(M, topk, activation)
        workspace1_shape, workspace2_shape, output_shape = shapes
        torch_dtype = self.moe_config.in_dtype
        workspace1, workspace2 = current_workspace_manager().get_simultaneous(
            (workspace1_shape, torch_dtype),
            (workspace2_shape, torch_dtype),
        )
        output = _resize_cache(workspace1, output_shape)
        return workspace1, workspace2, output

    def prepare_buffers(
        self,
        workspace1: torch.Tensor,
        workspace2: torch.Tensor,
        M: int,
        topk: int,
        activation: MoEActivation,
    ) -> dict[str, torch.Tensor]:
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)
        buffers = {}
        for index, name in enumerate(required_buffers[::-1]):
            buffer_meta = buffer_metas[name]
            workspace = workspace1 if index % 2 == 0 else workspace2
            workspace = workspace.view(buffer_meta["dtype"])
            buffers[name] = _resize_cache(workspace, buffer_meta["shape"])

        return buffers

    # Note: apply method is implemented by subclasses following the
    # standard FusedMoEExpertsModular.apply signature

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

        if supported:
            assert hasattr(cls, "humming_gemm_type")
            gemm_type = cls.humming_gemm_type().value.lower()
            preferred_gemm_type = get_humming_moe_gemm_type(moe_config)
            supported = preferred_gemm_type.lower() == gemm_type
            if not supported:
                reason = (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )

        return supported, reason

    def apply_activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        activation_kwargs: dict[str, Any] = dict(
            activation=activation,
            input=input,
            output=output,
        )
        if valid_token_counts is not None:
            activation_kwargs["valid_token_counts"] = valid_token_counts
        self.activation(**activation_kwargs)


class HummingIndexedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.INDEXED

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        moe_block_size = None
        for min_shape_m, max_shape_m, config in self.w13_tuning_config:
            if valid_shape_m > min_shape_m and valid_shape_m <= max_shape_m:
                moe_block_size = config["block_shape"][0]
                break

        if moe_block_size is None:
            logger.warning_once(
                "No tuning config found for shape %s, using default block_size=64",
                valid_shape_m,
            )
            moe_block_size = 64

        use_scatter = False
        if expert_map is not None:
            num_sms = num_compute_units(topk_ids.get_device())
            use_scatter = topk_ids.numel() > 2 * num_sms

        # When DeepEP-v2 deferred globalization, fuse globalize + align + sort
        # into one launch (topk_ids globalized in place); else align only.
        rank_expert_offset = (
            expert_tokens_meta.rank_expert_offset
            if expert_tokens_meta is not None
            else None
        )
        psum = (
            expert_tokens_meta.psum_recv_per_rank
            if expert_tokens_meta is not None
            else None
        )
        if (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            alignment = fused_globalize_align_block_size(
                recv_topk_idx=topk_ids,
                psum_recv_per_rank=psum,
                rank_expert_offset=rank_expert_offset,
                global_num_experts=self.global_num_experts,
                local_num_experts=self.num_experts,
                block_size=moe_block_size,
                return_scatter_idx=use_scatter,
            )
            _, sorted_ids, expert_ids, num_tokens_padded = alignment[:4]
            scatter_idx = alignment[4] if use_scatter else None
        else:
            alignment = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
                return_scatter_idx=use_scatter,
            )
            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]
            scatter_idx = alignment[3] if len(alignment) == 4 else None

        moe_common_kwargs = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "compute_config": self.compute_config_str,
            "valid_shape_m": valid_shape_m,
        }

        top_k = topk_ids.size(1)
        moe_kwargs1 = {"top_k": top_k, "tuning_config": self.w13_tuning_config_str}
        moe_kwargs2 = {"top_k": 1, "tuning_config": self.w2_tuning_config_str}
        moe_kwargs1.update(moe_common_kwargs)
        moe_kwargs2.update(moe_common_kwargs)

        w2_block_size = 64
        for lower, upper, config in self.w2_tuning_config:
            if lower < valid_shape_m <= upper:
                w2_block_size = config["block_shape"][0]
                break
        if w2_block_size != moe_block_size:
            sorted_ids2, expert_ids2, num_tokens_padded2 = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=w2_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
            )
            moe_kwargs2.update(
                sorted_ids=sorted_ids2,
                expert_ids=expert_ids2,
                num_tokens_padded=num_tokens_padded2,
            )

        return moe_kwargs1, moe_kwargs2, scatter_idx

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming indexed experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into workspace13 via the buffer management.
        """
        assert not apply_router_weight_on_input

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )
        buffers["output"] = output

        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            **moe_kwargs1,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            scatter_idx=scatter_idx,
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"].view(-1, hidden_states.size(-1)),
            **moe_kwargs2,
        )

        # expert_map masks any non-local id; num_valid_tokens bounds the
        # persistent kernel to the real token rows [0, num_recv) so the padding
        # tail is never iterated (CUDA-graph-safe device scalar).
        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            outputs=output,
            num_valid_tokens=valid_tokens,
        )


def _prefer_wide_mxfp4(ranges: list) -> list:
    """Reuse a native FP4 tile already offered by this Humming layer.

    On SM120 the wide tile needs fewer weight reads at high expert load.
    Preserve the small-M and split-K choices, including their accumulation
    order. Never mutate Humming's shared heuristic tables in place.
    """
    wide = next(
        (
            cfg
            for _, _, cfg in ranges
            if tuple(cfg.get("block_shape", ())) == (128, 256, 128)
            and tuple(cfg.get("warp_shape", ())) == (64, 64, 128)
            and cfg.get("mma_type") == "mxmma"
            and cfg.get("num_stages") == 3
            and cfg.get("use_stream_k") is False
            and cfg.get("use_warp_spec") is False
        ),
        None,
    )
    if wide is None:
        return ranges

    def eligible(cfg: dict) -> bool:
        m, n, k = cfg["block_shape"]
        return (
            m >= 64
            and n == 256
            and k == cfg["warp_shape"][2] == 128
            and cfg.get("use_stream_k") is False
            and cfg.get("mma_type") == "mxmma"
            and cfg.get("num_sms") == wide.get("num_sms")
        )

    return [(lo, hi, wide if eligible(cfg) else cfg) for lo, hi, cfg in ranges]


def _pcp_grouped_tuning(ranges: list, humming_version: str) -> list:
    wide = _prefer_wide_mxfp4(ranges)
    if humming_version.partition("+")[0] != "0.1.19":
        return wide
    # The pinned kernels may read MoE routing data and rewrite TMA
    # descriptors before a dependent grid completes (Humming #220, #241).
    # Require stream ordering for unsplit launches too. Keep Stream-K
    # and never edit the package's shared heuristic dictionaries.
    return [(lo, hi, cfg | {"use_pdl": False}) for lo, hi, cfg in wide]


def _pcp_medium_tiles(ranges: list, wide: str, local_experts: int) -> list:
    """Consider unsplit MX once the average expert fills an M16 MMA tile.

    Grouped experts supply many independent N tiles even for short batches.
    The wider projection avoids Stream-K reductions and halves the number
    of times an input tile is consumed. Keep tiny buckets, particularly
    owner-only replay, on their original kernels.
    """
    full = json.loads(wide)
    limit = 16 * local_experts
    out = []
    for lo, hi, cfg in ranges:
        if (
            hi <= limit
            or cfg.get("use_stream_k") is not True
            or cfg.get("num_sms") != full["num_sms"]
            or cfg.get("mma_type") != "mxmma"
            or tuple(cfg["block_shape"])
            not in (
                (32, 128, 128),
                (48, 128, 256),
                (64, 128, 128),
            )
        ):
            out.append((lo, hi, cfg))
            continue
        if lo < limit:
            out.append((lo, limit, cfg))
        out.append((max(lo, limit), hi, full))
    return out


class _PCPTailTuning(NamedTuple):
    gate: str
    down: str
    send_blocks: int
    projection_sms: tuple[int, int]


def _pcp_tail_tuning(gate: str, down: str, sm_count: int) -> _PCPTailTuning | None:
    """Budget the two persistent projections that run alongside the PCP send."""
    up, w2 = json.loads(gate), json.loads(down)
    for cfg in (up, w2):
        if (
            cfg.get("num_sms") != sm_count
            or cfg.get("num_ctas_per_sm") != 1
            or cfg.get("use_stream_k") is not False
            or cfg.get("use_pdl") is not False
            or tuple(cfg.get("block_shape", ())) != (128, 256, 128)
            or tuple(cfg.get("warp_shape", ())) != (64, 64, 128)
            or cfg.get("mma_type") != "mxmma"
        ):
            return None

    # The wide SM120 MX tiles use nearly a full register file. A full grid
    # can stall the other stream until the last wave, even at high priority.
    # The 8-warp sender fits three CTAs per SM. Reserve one eighth of
    # the grid (rounded up) so the peer writes do not displace persistent tiles.
    # Keep complete peer groups, leaving any slack for the last wave.
    reserve = (sm_count + 7) // 8
    send_blocks = min(96, reserve * 3 // 8 * 8)
    if not send_blocks:
        return None
    up["num_sms"] = w2["num_sms"] = sm_count - reserve
    return _PCPTailTuning(
        json.dumps(up), json.dumps(w2), send_blocks, (sm_count, sm_count - reserve)
    )


class HummingGroupedExperts(HummingExpertsBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.v1.observability.level import ENGINE_LEVEL, ObsLevel

        self._pack_mxfp4 = (
            os.getenv("VLLM_DSV41_PCP_AGRS_PACK_MX") == "1"
            and self.quant_config.pre_dispatch_mx
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
        )
        self._active_mxfp4 = (
            os.getenv("VLLM_DSV41_PCP_AGRS_ACTIVE_MX") == "1"
            and self._pack_mxfp4
            and self._supports_active_mxfp4()
        )
        self._split_w2_tuning: str | None = None
        self._split_gate_tuning: str | None = None
        self._tail_tuning: _PCPTailTuning | None = None
        if (
            os.getenv("VLLM_DSV41_PCP_AGRS_WIDE_MX") == "1"
            and self._active_mxfp4
            and not self.compute_config["use_batch_invariant"]
            and self.moe_config.num_logical_experts == 384
            and 48 <= self.num_experts < 64
            and self.global_num_experts == 8 * self.num_experts
        ):
            self._tune_grouped_mxfp4()

        if ENGINE_LEVEL is not None and ENGINE_LEVEL >= ObsLevel.L2_STAGE:
            from vllm.config.vllm import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            if config is not None and config.is_dsv41_full_prefill_pcp_mooncake:
                self.humming_forward = self._humming_forward_with_padding_sample

    def _tune_grouped_mxfp4(self) -> None:
        from importlib.metadata import PackageNotFoundError, version

        from vllm.utils.humming import dtypes

        first = self.humming_configs["w13"]
        if (first.shape_k, first.shape_n) != (5120, 4608):
            return
        for cfg in self.humming_configs.values():
            if cfg.a_dtype != dtypes.float4e2m1 or cfg.b_dtype != dtypes.float4e2m1:
                return
        try:
            humming_version = version("humming-kernels")
        except PackageNotFoundError:
            humming_version = ""
        w13 = _pcp_grouped_tuning(self.w13_tuning_config, humming_version)
        w2 = _pcp_grouped_tuning(self.w2_tuning_config, humming_version)
        if os.getenv("VLLM_DSV41_PCP_AGRS_EARLY_COMBINE") == "1":
            # Use exactly the original large-M tile. With PDL the two
            # grouped launches can race at a partially filled boundary
            # block, so neither launch may signal an early completion.
            def split_tuning(ranges: list) -> str | None:
                large = [c for _, hi, c in ranges if hi > 512 * 6]
                if (
                    large
                    and all(c == large[0] for c in large)
                    and tuple(large[0]["block_shape"]) == (128, 256, 128)
                    and large[0].get("use_stream_k") is False
                ):
                    return json.dumps(large[0] | {"use_pdl": False})
                return None

            self._split_w2_tuning = split_tuning(w2)
            if os.getenv("VLLM_DSV41_PCP_AGRS_SPLIT_GATE") == "1":
                self._split_gate_tuning = split_tuning(w13)
                if self._split_gate_tuning and self._split_w2_tuning:
                    self._tail_tuning = _pcp_tail_tuning(
                        self._split_gate_tuning,
                        self._split_w2_tuning,
                        torch.cuda.get_device_properties().multi_processor_count,
                    )
                    if (
                        self._tail_tuning is not None
                        and humming_version.partition("+")[0] == "0.1.19"
                        and os.getenv("VLLM_DSV41_PCP_AGRS_MX_DISPATCH") == "1"
                    ):
                        w13 = _pcp_medium_tiles(
                            w13, self._split_gate_tuning, self.num_experts
                        )
                        w2 = _pcp_medium_tiles(
                            w2, self._split_w2_tuning, self.num_experts
                        )
        if w13 == self.w13_tuning_config and w2 == self.w2_tuning_config:
            return
        self.w13_tuning_config = w13
        self.w2_tuning_config = w2
        self.w13_tuning_config_str = json.dumps(w13)
        self.w2_tuning_config_str = json.dumps(w2)
        logger.info_once("Using wide grouped MXFP4 tiles on SM120.")

    def _supports_active_mxfp4(self) -> bool:
        from vllm.utils.humming import InputQuantizationMode, dtypes

        cfg = self.humming_configs["w2"]
        act = self.activation_config
        return (
            cfg.input_quant_mode == InputQuantizationMode.DynamicGroup
            and cfg.a_dtype == dtypes.float4e2m1
            and cfg.as_dtype == dtypes.float8e8m0
            and cfg.input_scale_group_size == 32
            and (cfg.shape_k, cfg.shape_n) == (2304, 5120)
            and cfg.pad_shape_k == cfg.pad_shape_n == 0
            and self.quant_config.w2_hadamard_block_size in (None, 0, 1)
            and act is not None
            and (act.clamp_limit, act.alpha, act.beta) == (10.0, 1.0, 0.0)
        )

    def _humming_forward_with_padding_sample(
        self, sublayer_name: str, *args, **kwargs
    ) -> torch.Tensor:
        from vllm.v1.observability.eager_stages import active_moe_padding_sample

        if sublayer_name == "w13" and (sample := active_moe_padding_sample.get()):
            m = kwargs["valid_shape_m"]
            w13 = next(
                (
                    cfg["block_shape"][0]
                    for low, high, cfg in self.w13_tuning_config
                    if low < m <= high
                ),
                0,
            )
            w2 = next(
                (
                    cfg["block_shape"][0]
                    for low, high, cfg in self.w2_tuning_config
                    if low < m <= high
                ),
                0,
            )
            if w13 and w2:
                sample.capture_moe_padding(kwargs["expert_layout"], w13, w2)
        return super().humming_forward(sublayer_name, *args, **kwargs)

    def _prequantizes_dispatch_activation(self) -> bool:
        return (
            self.quant_config.pre_dispatch_mx
            or super()._prequantizes_dispatch_activation()
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_CONTIGUOUS

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch. It is permuted alongside
        the tokens by moe_permute and forwarded to may_quant_input so Humming
        skips the redundant w13 quantization. The output is written into
        workspace13 via the buffer management.
        """
        assert not apply_router_weight_on_input

        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )
        buffers["output"] = output

        expanded_offsets = (
            expert_tokens_meta.expanded_expert_offsets
            if expert_tokens_meta is not None
            else None
        )
        inv_perm = None
        if expanded_offsets is not None:
            assert a1q_scale is not None and topk_ids.size(1) == 1
            assert expanded_offsets.numel() == self.num_experts + 1
            expert_offsets = expanded_offsets
            scatter_idx = None
            num_valid_tokens = expert_offsets[-1:]
        elif a1q_scale is None:
            scratch = self._get_permute_scratch()
            assert scratch is not None
            scatter_metadata = moe_prepare_scatter(topk_ids, expert_map, scratch)
            expert_offsets, scatter_idx = scatter_metadata
            inv_perm = scatter_idx.flatten()
            # Bound the dynamic input quantization to the valid routes. Rows
            # past expert_offsets[-1] belong to non-local experts or to invalid
            # routes (e.g. -1 for padding tokens), with or without expert_map.
            num_valid_tokens = expert_offsets[-1:]
        else:
            # Prequantized inputs skip w13 quantization, so its buffer is free
            # to hold the permuted hidden states.
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            assert permuted_hidden_states.dtype == hidden_states.dtype
            scratch = self._get_permute_scratch()
            if (
                self._pack_mxfp4
                and scratch is not None
                and expert_map is not None
                and topk_ids.size(1) == 6
                and topk_ids.size(0) > 0
                and hidden_states.dtype == torch.uint8
                and hidden_states.shape[1] == 2560
                and hidden_states.is_contiguous()
                and a1q_scale.dtype == torch.int32
                and a1q_scale.shape == (topk_ids.size(0), 40)
                and a1q_scale.is_contiguous()
            ):
                hidden_states, a1q_scale, expert_offsets, inv_perm = moe_permute_mxfp4(
                    hidden_states,
                    a1q_scale,
                    topk_ids,
                    expert_map,
                    permuted_hidden_states,
                    scratch,
                )
                logger.info_once("Using fused MXFP4 expert row and scale permutation.")
            else:
                hidden_states, a1q_scale, expert_offsets, inv_perm, _ = moe_permute(
                    hidden_states=hidden_states,
                    a1q_scale=a1q_scale,
                    topk_ids=topk_ids,
                    n_expert=global_num_experts,
                    n_local_expert=self.num_experts,
                    expert_map=expert_map,
                    permuted_hidden_states=permuted_hidden_states,
                    scratch=scratch,
                )
            scatter_idx = None
            num_valid_tokens = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
        )

        gate_up = buffers["gate_up_output"]
        down = buffers["quanted_down_input"]
        active = (
            self._active_mxfp4
            and activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI_UNINTERLEAVE)
            and gate_up.dtype == torch.bfloat16
            and down.dtype == torch.uint8
            and gate_up.shape == (gate_up.size(0), 4608)
            and down.shape == (gate_up.size(0), 1152)
            and gate_up.is_contiguous()
            and down.is_contiguous()
        )
        deferred = (
            expert_tokens_meta.deferred_unpermute
            if expert_tokens_meta is not None
            else None
        )
        early = (
            deferred is not None
            and deferred.project_and_send is not None
            and self._split_w2_tuning is not None
            and valid_shape_m >= 512 * 6
            and expanded_offsets is None
            and inv_perm is not None
        )
        out = buffers["down_output"]
        # Only pipeline both projections once the estimated average expert
        # fills at least one 128-row Humming tile. Small shapes keep W2 alone.
        split_gate = (
            early
            and active
            and self._split_gate_tuning is not None
            and valid_shape_m >= self.num_experts * 128
            and inputs.shape == (out.size(0), 2560)
            and inputs.dtype == torch.uint8
            and inputs.is_contiguous()
            and inputs.data_ptr() == down.data_ptr()
            and out.dtype == torch.bfloat16
            and out.shape == (gate_up.size(0), 5120)
            and out.is_contiguous()
        )
        if active:
            from vllm.models.deepseek_v4.common.ops.active_mxfp4 import (
                active_silu_mxfp4,
            )

        if split_gate:
            # The packed activation uses 1152 bytes per row in a workspace
            # holding 2560-byte input rows. Its prefix cannot reach the tail.
            # W2 uses 5120 values per row, W13 only 4608. Right-align W13 so
            # that for any cut b, out[:b] and gate_up[b:] are disjoint.
            gate_up = out.flatten()[out.size(0) * 512 :].view(-1, 4608)
            down_scale = down.new_empty((out.size(0), 18), dtype=torch.int32)
            logger.info_once("Overlapping grouped W13 and W2 with PCP relay writes.")
        else:
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=gate_up,
                valid_shape_m=valid_shape_m,
                expert_layout=expert_offsets,
                compute_config=self.compute_config_str,
                tuning_config=self.w13_tuning_config_str,
            )

            if active:
                logger.info_once("Using active-row PCP SiLU MXFP4 quantization.")
                inputs, input_scale, input_scale_2 = active_silu_mxfp4(
                    gate_up, down, expert_offsets[-1:]
                )
            else:
                inputs, input_scale, input_scale_2 = self.process_input(
                    "w2",
                    inputs=gate_up,
                    quanted_input=down,
                    activation=activation,
                    num_valid_tokens=expert_offsets[-1:],
                )

        if early:
            assert deferred is not None and deferred.project_and_send is not None
            assert inv_perm is not None
            logger.info_once("Overlapping grouped W2 with PCP relay writes.")

            tail = self._tail_tuning if split_gate else None

            def project(layout: torch.Tensor, concurrent: bool) -> None:
                tuning = tail if concurrent else None
                if split_gate:
                    self.humming_forward(
                        "w13",
                        inputs=inputs,
                        weight=w1,
                        input_scale=input_scale,
                        input_scale_2=input_scale_2,
                        outputs=gate_up,
                        valid_shape_m=valid_shape_m,
                        expert_layout=layout,
                        compute_config=self.compute_config_str,
                        tuning_config=tuning.gate
                        if tuning
                        else self._split_gate_tuning,
                    )
                    x, scales, secondary = active_silu_mxfp4(
                        gate_up, down, layout[-1:], start=layout[:1], scales=down_scale
                    )
                else:
                    x, scales, secondary = inputs, input_scale, input_scale_2
                self.humming_forward(
                    "w2",
                    inputs=x,
                    weight=w2,
                    input_scale=scales,
                    input_scale_2=secondary,
                    outputs=buffers["down_output"],
                    valid_shape_m=valid_shape_m,
                    expert_layout=layout,
                    compute_config=self.compute_config_str,
                    tuning_config=tuning.down if tuning else self._split_w2_tuning,
                )

            deferred.prefix_stream = deferred.project_and_send(
                buffers["down_output"],
                inv_perm,
                expert_offsets,
                project,
                split_gate,
                tail.send_blocks if tail else None,
                tail.projection_sms if tail else None,
            )
        else:
            self.humming_forward(
                "w2",
                inputs=inputs,
                weight=w2,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["down_output"],
                valid_shape_m=valid_shape_m,
                expert_layout=expert_offsets,
                compute_config=self.compute_config_str,
                tuning_config=self.w2_tuning_config_str,
            )
        down_output = buffers["down_output"].view(*topk_ids.shape, -1)
        if deferred is not None:
            assert expanded_offsets is None and inv_perm is not None
            deferred.permuted = down_output
            deferred.inv_perm = inv_perm
            deferred.offsets = expert_offsets
            return
        if expanded_offsets is not None:
            # Combine reads only the expanded rows named by its dispatch handle.
            moe_fused_mul_sum(
                inputs=down_output,
                topk_weights=topk_weights,
                outputs=output,
                num_valid_tokens=expert_offsets[-1:],
            )
        else:
            assert inv_perm is not None
            moe_unpermute(
                out=output,
                permuted_hidden_states=down_output,
                topk_weights=topk_weights,
                inv_permuted_idx=inv_perm,
                expert_first_token_offset=expert_offsets,
            )


class BatchedHummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_MASKED

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming batched grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into workspace13 via the buffer management.
        """
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        # Keep the (batched) block-FP8 scale row-aligned with the flattened
        # [num_experts * max_tokens, K] hidden states above.
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        expert_num_tokens = expert_tokens_meta.expert_num_tokens

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )
        buffers["down_output"] = output

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            expert_tokens=expert_num_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            expert_tokens=expert_num_tokens,
            activation=activation,
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=output.view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )
