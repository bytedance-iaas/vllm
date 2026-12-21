# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Any

import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.humming import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    prepare_humming_linear_layer_config,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units

from .dsv41_sm120_tuning import DSV41_TK300_HUMMING_TUNING
from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig


class HummingMxfp8LinearKernel(Mxfp8LinearKernel):
    """Humming GEMM Kernel for MXFP8."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming only supported on CUDA"

        if not has_humming():
            return False, "Humming is not installed"

        if not current_platform.has_device_capability(75):
            return False, "Humming only supported on SM75+"

        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def _dsv41_tuning(self, device: torch.device) -> dict[int, str]:
        if (
            not envs.VLLM_ENABLE_DSV41_SM120_HUMMING_DENSE_TUNING
            or envs.VLLM_BATCH_INVARIANT
            or envs.VLLM_HUMMING_USE_F16_ACCUM
            or self.config.params_dtype != torch.bfloat16
            or not current_platform.is_device_capability(120)
        ):
            return {}
        key = (tuple(self.config.weight_shape), self.config.bmm_batch_size)
        schedules = DSV41_TK300_HUMMING_TUNING.get(key)
        if schedules is not None and num_compute_units(device.index) == 110:
            return schedules
        return {}

    def _tuning_for_rows(self, x: torch.Tensor) -> str | None:
        if (
            not self._dsv41_decode_tuning
            or x.dtype != torch.bfloat16
            or torch.compiler.is_compiling()
        ):
            return None
        rows = x.shape[0]
        if isinstance(rows, int):
            return self._dsv41_decode_tuning.get(rows)
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)
        name_map = {"weight": "weight", "weight_scale": "weight_scale"}

        quant_config = {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        }

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = quant_key_to_input_schema(kMxfp8Dynamic)
        self.layer_config = prepare_humming_linear_layer_config(
            layer, quant_config, input_schema=input_schema
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)
        self._dsv41_decode_tuning = self._dsv41_tuning(layer.weight.device)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_humming_linear(
            layer,
            x,
            skip_bias_add=bias is None,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
            tuning_config=self._tuning_for_rows(x) if x.ndim == 2 else None,
        )


class HummingMxfp8BmmLinearKernel(HummingMxfp8LinearKernel):
    """Grouped projection with checkpoint MXFP8 or online MXFP4 weights."""

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        groups = c.bmm_batch_size
        if c.params_dtype not in (torch.bfloat16, torch.float16):
            return False, "Humming MXFP8 BMM requires FP16 or BF16 parameters"
        n, k = c.weight_shape
        if groups is None or groups <= 0 or n % groups:
            return False, "BMM requires equally sized output groups"
        if (n // groups) % 32 or k % 32:
            return False, "MXFP8 BMM requires N and K aligned to 32"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from humming import dtypes
        from humming.config import GemmType, WeightScaleType
        from humming.schema import HummingInputSchema, HummingWeightSchema
        from humming.transform import prepare_and_transform_humming_tensors

        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.utils import replace_parameter

        groups = self.config.bmm_batch_size
        assert groups is not None
        total_n, k = self.config.weight_shape
        n = total_n // groups
        assert layer.weight.shape == (total_n, k)
        assert layer.weight.element_size() == 1
        scales = layer.weight_scale.data[:, : k // 32].contiguous()
        assert scales.shape == (total_n, k // 32)
        weight = layer.weight.data.contiguous()
        input_dtype = (
            dtypes.bfloat16 if layer.params_dtype == torch.bfloat16 else dtypes.float16
        )
        input_schema = HummingInputSchema(a_dtype=input_dtype)
        weight_dtype = dtypes.float8e4m3
        self.mx_activation = os.getenv("VLLM_DSV41_WOA_MX", "")
        if self.mx_activation:
            if not current_platform.is_device_capability_family(120) or k % 128:
                raise ValueError(
                    "Grouped MX activations require SM120 and K aligned to 128"
                )
            if self.mx_activation == "mxfp4":
                from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
                    mxfp4_quantize,
                )
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                    dequant_mxfp8_to_bf16,
                )

                weight, scales = mxfp4_quantize(
                    dequant_mxfp8_to_bf16(weight, scales.view(torch.uint8))
                )
                weight_dtype = dtypes.float4e2m1
                input_schema = quant_key_to_input_schema(kMxfp4Dynamic)
            elif self.mx_activation == "mxfp8":
                input_schema = quant_key_to_input_schema(kMxfp8Dynamic)
            else:
                raise ValueError("Unsupported DeepSeek V4.1 grouped MX mode")
        scales = scales.view(torch.float8_e8m0fnu).reshape(groups, n, k // 32)
        weight = weight.view(groups, n, -1).view(torch.int32)
        assert layer.params_dtype in (torch.bfloat16, torch.float16)
        assert layer.params_dtype == self.config.params_dtype
        self.layer_config, tensors = prepare_and_transform_humming_tensors(
            {"weight": weight, "weight_scale": scales},
            shape_n=n,
            shape_k=k,
            num_experts=groups,
            weight_schema=HummingWeightSchema(
                b_dtype=weight_dtype,
                bs_dtype=dtypes.float8e8m0,
                weight_scale_group_size=32,
                weight_scale_type=WeightScaleType.GROUP,
            ),
            input_schema=input_schema,
            torch_dtype=layer.params_dtype,
            device=weight.device,
        )
        if self.mx_activation and self.layer_config.a_dtype != weight_dtype:
            raise ValueError(
                "Grouped MX projection must retain the requested activation type"
            )
        for name, tensor in tensors.items():
            replace_parameter(layer, name, tensor)
        self.grouped_compute_config: dict[str, Any] = {
            "gemm_type": GemmType.GROUPED_CONTIGUOUS.value
        }
        self.locks = create_humming_locks(weight.device)
        self.group_ids = torch.arange(
            groups + 1, device=weight.device, dtype=torch.int32
        )
        vllm_config = get_current_vllm_config_or_none()
        max_rows = 512
        if vllm_config is not None:
            capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes
            max_rows = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                max(capture_sizes or [0]),
            )
        self.max_cached_rows = max_rows
        # Immutable device views avoid a multiply on every graph replay.
        rows = torch.arange(max_rows + 1, dtype=torch.int32)
        groups_cpu = torch.arange(groups + 1, dtype=torch.int32)
        self.group_offsets = (rows[:, None] * groups_cpu).to(weight.device)
        self._interleave_wo_a = (
            envs.VLLM_ENABLE_DSV41_SM120_WO_A_INTERLEAVED
            and current_platform.is_device_capability(120)
            and self.config.params_dtype == torch.bfloat16
            and (groups, n, k) == (8, 1024, 4096)
        )
        # MXFP4 prefill packs equal row counts per group, even for the
        # last partial chunk. Write directly into WO-B's token-major layout.
        self.use_interleaved_output = (
            self._interleave_wo_a and self.mx_activation == "mxfp4"
        )
        self._dsv41_decode_tuning = self._dsv41_tuning(weight.device)
        layer._humming_bmm_kernel = self

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        input_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from humming.forward import humming_forward

        groups = self.config.bmm_batch_size
        assert groups is not None
        m, actual_groups, input_width = x.shape
        k = self.config.weight_shape[1]
        assert actual_groups == groups
        if input_scale is None:
            assert input_width == k
        else:
            assert input_width == (k // 2 if self.mx_activation == "mxfp4" else k)
            input_scale = input_scale.reshape(groups * m, k // 32).view(torch.int32)
        grouped_input = x.transpose(0, 1).contiguous().reshape(groups * m, input_width)
        if torch.compiler.is_compiling() or isinstance(m, torch.SymInt):
            expert_layout = self.group_ids * m
        else:
            expert_layout = (
                self.group_offsets[m]
                if m <= self.max_cached_rows
                else self.group_ids * m
            )
        compute_config = self.grouped_compute_config
        interleaved = self.use_interleaved_output or (
            self._interleave_wo_a and isinstance(m, int) and m in (32, 40)
        )
        if interleaved:
            compute_config = {
                **compute_config,
                "use_grouped_interleaved_output": True,
            }
        output = humming_forward(
            self.layer_config,
            inputs=grouped_input,
            input_scale=input_scale,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            locks=self.locks,
            expert_layout=expert_layout,
            compute_config=compute_config,
            tuning_config=self._tuning_for_rows(x) if interleaved else None,
        )
        n = self.config.weight_shape[0] // groups
        if interleaved:
            output = output.view(m, groups, n)
        else:
            output = output.view(groups, m, n).transpose(0, 1).contiguous()
        if bias is not None:
            output = output + bias.reshape(1, groups, n)
        return output
