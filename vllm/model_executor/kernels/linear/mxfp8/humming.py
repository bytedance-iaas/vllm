# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib import import_module

import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.humming import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    humming_executed_input_quant_key,
    prepare_humming_linear_layer_config,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig


@cache
def _tk300_projection_module():
    if has_humming():
        try:
            return import_module("humming.tk300_projection")
        except ImportError:
            pass
    return None


def tk300_humming_projections_enabled(*, grouped: bool = False) -> bool:
    return (
        (
            envs.VLLM_TK300_HUMMING_PROJECTIONS
            or (grouped and envs.VLLM_DSV41_WOA_MX == "mxfp4")
        )
        and not envs.VLLM_BATCH_INVARIANT
        and not envs.VLLM_HUMMING_USE_F16_ACCUM
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and _tk300_projection_module() is not None
    )


def has_tk300_humming_dense_schedule(weight_shape: tuple[int, int]) -> bool:
    if not tk300_humming_projections_enabled():
        return False
    from humming.tk300_schedules import DSV41_TK300_HUMMING_TUNING

    return (tuple(weight_shape), None) in DSV41_TK300_HUMMING_TUNING


class HummingMxfp8LinearKernel(Mxfp8LinearKernel):
    """Humming GEMM Kernel for MXFP8."""

    weight_quant_config = {
        "quant_method": "humming",
        "dtype": "float8e4m3",
        "scale_dtype": "float8e8m0",
        "group_size": 32,
        "weight_scale_type": "group",
    }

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

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # Always converts for MXFP8 activations, whatever the layer requests.
        return humming_executed_input_quant_key(cls.weight_quant_config, kMxfp8Dynamic)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)
        name_map = {"weight": "weight", "weight_scale": "weight_scale"}

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = quant_key_to_input_schema(kMxfp8Dynamic)
        self.layer_config = prepare_humming_linear_layer_config(
            layer, self.weight_quant_config, input_schema=input_schema
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)
        self.tk300_schedules = {}
        if (
            self.layer_config.use_block_scaled_mma
            and tk300_humming_projections_enabled()
        ):
            from humming.tk300_schedules import projection_schedules

            self.tk300_schedules = projection_schedules(
                self.config.weight_shape, None, layer.weight.device
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tuning = None
        if (
            self.tk300_schedules
            and not torch.compiler.is_compiling()
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and isinstance(x.shape[0], int)
        ):
            tuning = self.tk300_schedules.get(x.shape[0])
        return apply_humming_linear(
            layer,
            x,
            skip_bias_add=bias is None,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
            tuning_config=tuning,
        )


class HummingMxfp8BmmLinearKernel(Mxfp8LinearKernel):
    """Adapter for the optional Humming TK300 WO-A projection."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not tk300_humming_projections_enabled(grouped=True):
            return False, "TK300 grouped Humming projection is unavailable"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        projection = _tk300_projection_module()
        if projection is None or (tuple(c.weight_shape), c.bmm_batch_size) != (
            projection.WO_A_WEIGHT_SHAPE,
            projection.WO_A_GROUPS,
        ):
            return False, "TK300 Humming WO-A requires eight 1024x4096 groups"
        return True, None

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp8Static and activation_key in (None, kMxfp8Dynamic)

    @classmethod
    def executed_activation_key(cls, activation_quant_key: QuantKey | None) -> None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        projection = _tk300_projection_module()
        assert projection is not None
        weight, scales = layer.weight.data, layer.weight_scale.data
        if envs.VLLM_DSV41_WOA_MX == "mxfp4":
            from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
                mxfp4_quantize,
            )
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                dequant_mxfp8_to_bf16,
            )

            prepare = getattr(projection.GroupedProjection, "prepare_mxfp4", None)
            if prepare is None:
                raise RuntimeError("MXFP4 WO-A requires Humming with prepare_mxfp4")
            weight, scales = mxfp4_quantize(
                dequant_mxfp8_to_bf16(weight, scales.view(torch.uint8))
            )
            self.projection, tensors = prepare(
                weight,
                scales,
                interleaved_output=envs.VLLM_ENABLE_DSV41_SM120_WO_A_INTERLEAVED,
            )
        else:
            self.projection, tensors = projection.GroupedProjection.prepare(
                weight, scales
            )
        for name, tensor in tensors.items():
            replace_parameter(layer, name, tensor)
        layer._tk300_humming_wo_a = self

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.projection(
            x, layer.weight, layer.weight_scale, getattr(layer, "weight_scale_2", None)
        )
        return out if bias is None else out + bias.reshape(out.shape[1:])
