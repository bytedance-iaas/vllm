# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for Humming."""

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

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
        if (
            envs.VLLM_TK300_FP4_DECODE
            and self.num_experts == 13
            and self.global_num_experts == 416
        ):
            for role, proj in self.humming_configs.items():
                if (
                    proj.a_dtype.dtype_str == "float4e2m1"
                    and proj.b_dtype.dtype_str == "float4e2m1"
                    and proj.input_scale_group_size == 32
                    and proj.as_dtype.dtype_str == "float8e8m0"
                    and self.compute_config["gemm_type"] == "indexed"
                ):
                    _mx4_roles[role] += 1
                    if _mx4_roles[role] == 40:
                        logger.info(
                            "Humming INDEXED MXFP4 activations role=%s layers=40", role
                        )
            old = self.w13_tuning_config
            self.w13_tuning_config = _indexed_pair_config(
                self.humming_configs["w13"],
                "w13",
                self.compute_config,
                old,
                "stages",
            )
            self.w2_tuning_config = _indexed_pair_config(
                self.humming_configs["w2"],
                "w2",
                self.compute_config,
                self.w2_tuning_config,
                "stages",
            )
            global _indexed_tile_logged
            if old is not self.w13_tuning_config and not _indexed_tile_logged:
                logger.info("Humming INDEXED tile change applied")
                _indexed_tile_logged = True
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

        return topk_ids.size(0) * topk_ids.size(1)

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

    def _prepare_magic_routes(self, raw_ids, psum, offset):
        if (
            self.num_experts != 13
            or self.global_num_experts != 416
            or raw_ids.dtype != torch.int32
            or not raw_ids.is_contiguous()
            or raw_ids.ndim != 2
            or raw_ids.shape[1] != 6
            or not 512 <= raw_ids.shape[0] <= 1536
            or psum.numel() != 32
            or psum.dtype != torch.int32
            or not psum.is_contiguous()
            or not current_platform.is_device_capability(120)
            or num_compute_units(raw_ids.get_device()) != 110
            or not torch.cuda.is_current_stream_capturing()
            or envs.VLLM_BATCH_INVARIANT
        ):
            return None
        m = self.estimate_local_valid_shape_m(raw_ids)
        for lo, hi, cfg in self.w13_tuning_config:
            if lo < m <= hi:
                block = cfg["block_shape"][0]
                if block not in (16, 32):
                    return None
                ids, order, experts, padded = _gas_compact(
                    raw_ids,
                    psum,
                    offset,
                    block,
                    global_source=True,
                )
                return ids, (block, order, experts, padded)
        return None

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        skip_identity: bool = False,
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
            use_scatter = not skip_identity and topk_ids.numel() > 2 * num_sms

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
        ready = getattr(expert_tokens_meta, "magic_alignment", None)
        if ready is not None and skip_identity and ready[0] == moe_block_size:
            global _magic_sorted_logged
            if not _magic_sorted_logged:
                logger.info("Humming uses prealigned Magic routes")
                _magic_sorted_logged = True
            _, sorted_ids, expert_ids, num_tokens_padded = ready
            scatter_idx = None
        elif (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            if (
                skip_identity
                and moe_block_size in (16, 32)
                and topk_ids.dtype == torch.int64
                and topk_ids.is_contiguous()
                and self.num_experts == 13
                and self.global_num_experts == 416
                and topk_ids.shape[1] == 6
                and 512 <= topk_ids.shape[0] <= 1536
                and psum.numel() == 32
                and psum.is_contiguous()
                and psum.dtype == torch.int32
            ):
                alignment = _gas_compact(
                    topk_ids, psum, rank_expert_offset, moe_block_size
                )
            else:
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

        live_input = envs.VLLM_TK300_FP4_DECODE and _live_w2_allowed(
            self,
            topk_ids,
            expert_tokens_meta,
            activation,
            buffers["gate_up_output"],
            buffers["quanted_down_input"],
            expert_map,
        )
        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
            skip_identity=live_input,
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

        if live_input:
            inputs, input_scale, input_scale_2 = _run_live_w2(
                buffers["gate_up_output"],
                buffers["quanted_down_input"],
                moe_kwargs1,
            )
        else:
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
            # Packed activations are half-width, but the W2 output is BF16.
            outputs=(
                buffers["down_output"]
                if envs.VLLM_TK300_FP4_DECODE
                else buffers["down_output"].view(-1, hidden_states.size(-1))
            ),
            **moe_kwargs2,
        )

        # expert_map masks any non-local id; num_valid_tokens bounds the
        # persistent kernel to the real token rows [0, num_recv) so the padding
        # tail is never iterated (CUDA-graph-safe device scalar).
        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        # The prealigned route map has already excluded non-local IDs.
        # Keep the ordinary BF16 output contract for every downstream caller.
        ticket = getattr(expert_tokens_meta, "pcie_handle", None)
        if (
            ticket is not None
            and valid_tokens is not None
            and self.num_experts == 13
            and self.global_num_experts == 416
            and topk_ids.shape[1] == 6
            and topk_ids.is_contiguous()
            and topk_weights.shape == topk_ids.shape
            and topk_weights.is_contiguous()
            and output.shape == (topk_ids.shape[0], 5120)
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and buffers["down_output"].is_contiguous()
            and torch.cuda.is_current_stream_capturing()
        ):
            global _magic_sum_logged
            if not _magic_sum_logged:
                logger.info("Magic fused weighted return active")
                _magic_sum_logged = True
            ticket.packed_return = _packed_moe_sum(
                buffers["down_output"],
                topk_weights,
                topk_ids,
                valid_tokens,
                output,
                128,
                1024,
                1100,
            )
            return
        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            outputs=output,
            num_valid_tokens=valid_tokens,
        )


class HummingGroupedExperts(HummingExpertsBase):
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

        scratch = self._get_permute_scratch()
        if a1q_scale is None:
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

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            num_valid_tokens=expert_offsets[-1:],
        )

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

        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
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


def _live_w2_allowed(layer, topk_ids, info, activation, x, y, expert_map):
    # Only the DeepEP-v2 fused GLOBALIZE + INDEXED align path produces the
    # masked identity route map. All other layouts use process_input unchanged.
    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
        or layer.global_num_experts != 416
        or layer.num_experts != 13
        or info is None
        or (
            info.rank_expert_offset is None
            and getattr(info, "magic_alignment", None) is None
        )
        or info.psum_recv_per_rank is None
        or info.psum_recv_per_rank.numel() != 32
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != 6
        or not (32 * 16 <= topk_ids.shape[0] <= 32 * 48)
        or not topk_ids.is_contiguous()
        or expert_map is None
        or activation != MoEActivation.SILU
        or getattr(layer.activation_config, "clamp_limit", None) != 10.0
        or envs.VLLM_BATCH_INVARIANT
        or not torch.cuda.is_current_stream_capturing()
        or num_compute_units(topk_ids.get_device()) != 110
    ):
        return False
    spec = layer.humming_configs["w2"]
    rows = topk_ids.numel()
    return (
        spec.input_quant_mode.value == "dynamic_group"
        and spec.input_scale_group_size == 32
        and spec.as_dtype.dtype_str == "float8e8m0"
        and layer.quant_config.w2_hadamard_block_size in (None, 0, 1)
        and x.dtype == torch.bfloat16
        and x.shape == (rows, 4608)
        and x.is_contiguous()
        and y.is_contiguous()
        and (
            (
                spec.a_dtype.dtype_str == "float8e4m3"
                and y.dtype == torch.float8_e4m3fn
                and y.shape == (rows, 2304)
            )
            or (
                spec.a_dtype.dtype_str == "float4e2m1"
                and y.dtype == torch.uint8
                and y.shape == (rows, 1152)
            )
        )
        and x.device == y.device == topk_ids.device
    )


_mx4_live_logged = False


def _run_live_w2(x, y, metadata):
    rows = x.shape[0]
    scales = x.new_empty((rows, 18), dtype=torch.int32)
    global _mx4_live_logged
    if y.dtype == torch.uint8 and not _mx4_live_logged:
        logger.info("Humming fused W2 E2M1 active")
        _mx4_live_logged = True
    quantize = _fx_down_indexed if y.dtype == torch.uint8 else _w2_live_indexed
    quantize[(1760,)](
        x,
        y.view(torch.uint8),
        scales.view(torch.uint8),
        metadata["sorted_ids"],
        metadata["num_tokens_padded"],
        rows,
        2304,
        256,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=True,
    )
    return y, scales, None


if current_platform.is_cuda():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _fx_down_values(X, Y, S, row, start, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        # Keep FP32 through the clamped SiLU, dynamic group scale and conversion.
        cols = start + tl.arange(0, BLOCK)
        valid = cols < WIDTH
        ix = row * (2 * WIDTH) + cols
        a = tl.load(X + ix, valid, other=0.0).to(tl.float32)
        b = tl.load(X + (ix + WIDTH), valid, other=0.0).to(tl.float32)
        gate = tl.minimum(a, 10.0)
        up = tl.maximum(tl.minimum(b, 10.0), -10.0)
        z = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate)) * up
        groups = tl.reshape(z, (BLOCK // 32, 32))
        peak = tl.max(tl.abs(groups), 1)
        raw = tl.maximum(
            tl.div_rn(peak, tl.full([BLOCK // 32], 6.0, tl.float32)), 1.0e-30
        )
        exp = (raw.to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23
        sc = start // 32 + tl.arange(0, BLOCK // 32)
        tl.store(S + (row * (WIDTH // 32) + sc), exp, sc < WIDTH // 32)
        # With the floor 1.e-30 and clamp 10 the scale and inverse are
        # both normal powers of two. This is exactly 1 / decode_e8m0(exp).
        mul = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        value = tl.reshape(groups * mul[:, None], (BLOCK,))
        # Humming packs two adjacent E2M1 values per byte, low nibble first.
        even, odd = tl.split(tl.reshape(value, (BLOCK // 2, 2)))
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 q; .reg .b32 w;"
            " cvt.rn.satfinite.e2m1x2.f32 q, $2, $1;"
            " mov.b32 w, {q, q, q, q}; and.b32 $0, w, 255; }",
            "=r,f,f",
            [even, odd],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
        dst = start // 2 + tl.arange(0, BLOCK // 2)
        tl.store(Y + row * (WIDTH // 2) + dst, packed, dst < WIDTH // 2)

    @triton.jit
    def _fx_down_indexed(
        X, Y, S, Sorted, Padded, rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr
    ):
        # num_tokens_post_pad bounds reads of sorted_ids. A padded tile may
        # contain sentinel ids and valid ids in any order. A valid route is
        # present exactly once and its input/output row is the same.
        work = tl.program_id(0)
        tiles: tl.constexpr = (WIDTH + BLOCK - 1) // BLOCK
        bound = tl.load(Padded) * tiles
        while work < bound:
            row = tl.load(Sorted + work // tiles)
            if (row >= 0) & (row < rows):
                _fx_down_values(X, Y, S, row, work % tiles * BLOCK, WIDTH, BLOCK)
            work += tl.num_programs(0)

    @triton.jit
    def _sum_pack_magic(
        X,
        W,
        Ids,
        Ends,
        Output,
        Bytes,
        Floats,
        G: tl.constexpr,
        TILE: tl.constexpr,
        KEEP: tl.constexpr,
    ):
        H: tl.constexpr = 5120
        STRIDE: tl.constexpr = H + (H // G) * 4
        work = tl.program_id(0)
        bound = tl.load(Ends).to(tl.int32) * (H // TILE)
        while work < bound:
            row = work // (H // TILE)
            first = work % (H // TILE) * TILE
            cols = first + tl.arange(0, TILE)
            # Prealigned Magic metadata has already dropped non-local IDs.
            acc = tl.zeros((TILE,), dtype=tl.float32)
            ok = ()  # type: tuple[Any, ...]
            ws = ()  # type: tuple[Any, ...]
            for k in tl.static_range(6):
                ok += (tl.load(Ids + row * 6 + k) >= 0,)
                ws += (tl.load(W + row * 6 + k).to(tl.float32),)
            for k in tl.static_range(6):
                if ok[k]:
                    z = tl.load(X + (row * 6 + k) * H + cols)
                    acc += z.to(tl.float32) * ws[k]
            y = acc.to(tl.bfloat16)
            if KEEP:
                tl.store(Output + row * H + cols, y)
            blocks = tl.reshape(y.to(tl.float32), (TILE // G, G))
            scale = tl.maximum(tl.max(tl.abs(blocks), 1), 1.0e-32) * (1.0 / 127.0)
            v = blocks / scale[:, None]
            code = tl.extra.cuda.libdevice.rint(
                tl.maximum(-127.0, tl.minimum(127.0, v))
            )
            tl.store(
                Bytes + row * STRIDE + cols,
                tl.reshape(code.to(tl.int8), (TILE,)).to(tl.uint8, bitcast=True),
            )
            sc = first // G + tl.arange(0, TILE // G)
            tl.store(Floats + row * (STRIDE // 4) + H // 4 + sc, scale)
            work += tl.num_programs(0)

    def _packed_moe_sum(
        x, scores, ids, ends, out, group, tile=1024, ctas=1100, keep=True
    ):
        count = scores.shape[0]
        pack = x.new_empty((count, 5120 + 4 * (5120 // group)), dtype=torch.uint8)
        _sum_pack_magic[(ctas,)](
            x,
            scores,
            ids,
            ends,
            out,
            pack,
            pack.view(torch.float32),
            group,
            tile,
            keep,
            num_warps=tile // 256,
            num_stages=1,
        )
        return pack

    @triton.jit
    def _w2_values(X, Y, S, row, start, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        # Keep FP32 through the clamped SiLU, dynamic group scale and conversion.
        cols = start + tl.arange(0, BLOCK)
        valid = cols < WIDTH
        ix = row * (2 * WIDTH) + cols
        a = tl.load(X + ix, valid, other=0.0).to(tl.float32)
        b = tl.load(X + (ix + WIDTH), valid, other=0.0).to(tl.float32)
        gate = tl.minimum(a, 10.0)
        up = tl.maximum(tl.minimum(b, 10.0), -10.0)
        z = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate)) * up
        groups = tl.reshape(z, (BLOCK // 32, 32))
        peak = tl.max(tl.abs(groups), 1)
        raw = tl.maximum(
            tl.div_rn(peak, tl.full([BLOCK // 32], 448.0, tl.float32)), 1.0e-30
        )
        exp = (raw.to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23
        sc = start // 32 + tl.arange(0, BLOCK // 32)
        tl.store(S + (row * (WIDTH // 32) + sc), exp, sc < WIDTH // 32)
        # With the floor 1.e-30 and clamp 10 the scale and inverse are
        # both normal powers of two. This is exactly 1 / decode_e8m0(exp).
        mul = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        value = tl.reshape(groups * mul[:, None], (BLOCK,))
        packed = value.to(tl.float8e4nv)
        tl.store(Y + (row * WIDTH + cols), packed.to(tl.uint8, bitcast=True), valid)

    @triton.jit
    def _w2_live_indexed(
        X, Y, S, Sorted, Padded, rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr
    ):
        # num_tokens_post_pad bounds reads of sorted_ids. A padded tile may
        # contain sentinel ids and valid ids in any order. A valid route is
        # present exactly once and its input/output row is the same.
        work = tl.program_id(0)
        tiles: tl.constexpr = (WIDTH + BLOCK - 1) // BLOCK
        bound = tl.load(Padded) * tiles
        while work < bound:
            row = tl.load(Sorted + work // tiles)
            if (row >= 0) & (row < rows):
                _w2_values(X, Y, S, row, work % tiles * BLOCK, WIDTH, BLOCK)
            work += tl.num_programs(0)


if current_platform.is_cuda():

    @triton.jit(do_not_specialize=["offset"])
    def _gas_rank_ids(
        Source,
        Ps,
        Global,
        Sorted,
        Experts,
        Padded,
        elements,
        offset,
        MOE: tl.constexpr,
        B: tl.constexpr,
        ORD: tl.constexpr,
        RAW: tl.constexpr,
    ):
        # Magic sends global int32, the compatibility path reads local int64.
        # Keep the input immutable through the prefix calculation.
        base = offset if RAW else 0
        expert = tl.program_id(0)
        live = tl.minimum(tl.load(Ps + 31).to(tl.int32) * 6, elements)
        if expert >= 13:
            idx = (expert - 13) * B + tl.arange(0, B)
            v = tl.load(Source + idx, idx < live, other=-1).to(tl.int32) - base
            tl.store(
                Global + idx,
                tl.where((v >= 0) & (v < 13), v + offset, -1),
                idx < elements,
            )
            return
        r = tl.arange(0, B)
        first = tl.load(Source + r, r < live, other=-1).to(tl.int32) - base
        valid = (first >= 0) & (first < 13)
        hist = tl.histogram(tl.where(valid, first, 15), 16)
        for lo in range(B, live, B):
            v = tl.load(Source + lo + r, lo + r < live, other=-1).to(tl.int32) - base
            hist += tl.histogram(tl.where((v >= 0) & (v < 13), v, 15), 16)
        j = tl.arange(0, 16)
        lengths = tl.where(j < 13, (hist + MOE - 1) // MOE, 0)
        start = tl.sum(tl.where(j < expert, lengths, 0), 0)
        total = tl.sum(tl.where(j == expert, lengths, 0), 0)
        if expert == 0:
            tl.store(Padded, tl.sum(lengths, 0) * MOE)
        if total > 0:
            # The independent rank slot determines the order of each padded group.
            e = tl.arange(0, ORD)
            for b in range(0, total, ORD):
                tl.store(Experts + start + b + e, expert, b + e < total)
            mask = first == expert
            prefix = tl.cumsum(mask.to(tl.int32), 0)
            tl.store(Sorted + start * MOE + prefix - 1, r, mask)
            head = tl.sum(mask.to(tl.int32), 0)
            for lo in range(B, live, B):
                v = (
                    tl.load(Source + lo + r, lo + r < live, other=-1).to(tl.int32)
                    - base
                )
                hit = v == expert
                seq = tl.cumsum(hit.to(tl.int32), 0)
                tl.store(Sorted + start * MOE + head + seq - 1, lo + r, hit)
                head += tl.sum(hit.to(tl.int32), 0)
            # All genuine ids for this expert are written before its padding.
            gap = tl.arange(0, MOE)
            tl.store(
                Sorted + start * MOE + head + gap, elements, head + gap < total * MOE
            )

    def _gas_compact(source, ps, offset, block, b=1024, warps=4, global_source=False):
        if global_source:
            ids = source
            glob = torch.empty_like(source, dtype=torch.int64)
        else:
            ids = source.clone()
            glob = source
        elements = ids.numel()
        limit = elements + 13 * (block - 1)
        out = ids.new_empty((limit,), dtype=torch.int32)
        which = ids.new_empty((triton.cdiv(limit, block),), dtype=torch.int32)
        padded = ids.new_empty((1,), dtype=torch.int32)
        _gas_rank_ids[(13 + triton.cdiv(elements, b),)](
            ids,
            ps,
            glob,
            out,
            which,
            padded,
            elements,
            offset,
            MOE=block,
            B=b,
            ORD=64,
            RAW=global_source,
            num_warps=warps,
            num_stages=1,
        )
        return glob, out, which, padded


_indexed_tile_logged = False
_mx4_roles = {"w13": 0, "w2": 0}

_INDEXED_MXFP4_SPEC = {
    "a_dtype": "float8e4m3",
    "as_dtype": "float8e8m0",
    "b_dtype": "float4e2m1",
    "bs_dtype": "float8e8m0",
    "c_dtype": "bfloat16",
    "has_bias": False,
    "has_zero_point": False,
    "input_quant_mode": "dynamic_group",
    "input_scale_group_size": 32,
    "is_fp_zero_point": False,
    "pad_shape_k": 0,
    "pad_shape_n": 0,
    "sm_version": 120,
    "use_fused_e8m0_scale": False,
    "use_int_weight_scale": False,
    "use_packed_k_layout": False,
    "weight_scale_2_type": "none",
    "weight_scale_group_size": 32,
    "weight_scale_group_size_n": 0,
    "weight_scale_type": "group",
}
_INDEXED_MXFP4_TILE = {
    "block_shape": [16, 256, 128],
    "mma_type": "mxmma",
    "num_ctas_per_sm": 1,
    "num_sms": 110,
    "num_stages": 3,
    "output_chunk_rows": 0,
    "use_f16_accum": False,
    "use_pdl": True,
    "use_stream_k": True,
    "use_tma": False,
    "use_tma_a": False,
    "use_tma_as": False,
    "use_tma_as2": False,
    "use_tma_c": False,
    "use_warp_spec": False,
    "warp_shape": [16, 32, 128],
}


def _indexed_pair_config(layer, role, flags, initial, mode):
    # Restrict edits to the audited 13-expert mixed MXFP8/MXFP4 projections.
    # Native FP4 only: route with 32-row blocks and one K reduction order.
    if (
        flags
        != dict(use_batch_invariant=False, use_f16_accum=False, gemm_type="indexed")
        or layer.num_experts != 13
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
        or torch.cuda.get_device_properties(0).multi_processor_count != 110
    ):
        return initial
    n, k = (4608, 5120) if role == "w13" else (5120, 2304)
    if json.loads(layer.to_str()) == dict(
        _INDEXED_MXFP4_SPEC,
        num_experts=13,
        shape_n=n,
        shape_k=k,
        a_dtype="float4e2m1",
    ):
        result = []
        hit = False
        for lo, hi, tile in initial:
            for end in [*(x for x in (95, 288) if lo < x < hi), hi]:
                chosen = tile
                if 95 <= lo < end <= 288:
                    chosen = dict(
                        _INDEXED_MXFP4_TILE,
                        block_shape=[32, 128, 128],
                        warp_shape=[32, 32, 128],
                        num_ctas_per_sm=2,
                        num_stages=4,
                        use_stream_k=False,
                        evict_weights_first=True,
                    )
                    hit = True
                result.append((lo, end, chosen))
                lo = end
        return result if hit else initial
    if json.loads(layer.to_str()) != dict(
        _INDEXED_MXFP4_SPEC, num_experts=13, shape_n=n, shape_k=k
    ):
        return initial
    result = []
    hit = False
    for lo, hi, tile in initial:
        baseline = json.loads(json.dumps(tile))
        evict = baseline.pop("evict_weights_first", None)
        if baseline != _INDEXED_MXFP4_TILE or evict is None or hi <= 95 or lo >= 288:
            result.append((lo, hi, tile))
            continue
        for end in [*(s for s in (95, 288) if lo < s < hi), hi]:
            chosen = tile
            if 95 <= lo < end <= 288:
                if mode == "both" or (mode == "first" and role == "w13"):
                    chosen = dict(tile, block_shape=[16, 128, 128], num_ctas_per_sm=2)
                elif mode == "stages" and role == "w13":
                    chosen = dict(tile, num_stages=4)
            result.append((lo, end, chosen))
            hit |= chosen is not tile
            lo = end
    return result if hit else initial


_magic_sorted_logged = False
_magic_sum_logged = False
