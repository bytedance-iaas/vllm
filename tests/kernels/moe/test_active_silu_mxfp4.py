# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the byte contract of the SM120 active-row Humming w2 input."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability(120)
    or not has_humming(),
    reason="Requires Humming on SM120",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_active_silu_mxfp4(dtype: torch.dtype) -> None:
    from humming import ops

    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.quantization.utils.humming.activation import (
        get_humming_activation,
    )
    from vllm.models.deepseek_v4.common.ops.active_mxfp4 import active_silu_mxfp4
    from vllm.utils.humming import InputQuantizationMode, dtypes

    gen = torch.Generator(device="cuda").manual_seed(987)
    x = torch.randn((4097, 4608), dtype=torch.bfloat16, device="cuda", generator=gen)
    x[::7, :2304] = 11
    x[::5, 2304:] = -11
    x[::11, 2304::2] = -0.0
    x[3] = 0
    x[7].fill_(1e-18)
    y = torch.empty((len(x), 1152), dtype=torch.uint8, device=x.device)
    act = get_humming_activation(
        MoEActivation.SILU, ApplyMoEActivationConfig(clamp_limit=10.0)
    )
    for n in (0, 1, 77, 3071, len(x)):
        valid = torch.tensor([n], device=x.device, dtype=dtype)
        y.fill_(129)
        out, scales, secondary = active_silu_mxfp4(x, y, valid)
        assert out.data_ptr() == y.data_ptr()
        assert scales.dtype == torch.int32 and scales.shape == (len(x), 18)
        assert secondary is None
        assert torch.all(y[n:] == 129)
        if n:
            ref, ref_scales, _ = ops.process_input(
                inputs=x,
                outputs=torch.empty_like(y),
                quant_mode=InputQuantizationMode.DynamicGroup.value,
                quant_dtype=dtypes.float4e2m1.dtype_str,
                quant_group_size=32,
                group_scale_dtype=dtypes.float8e8m0.dtype_str,
                num_valid_tokens=valid,
                **act,
            )
            assert torch.equal(out[:n], ref[:n])
            assert torch.equal(scales[:n], ref_scales[:n])
        # The second projection may overwrite the first part of its input.
        # Starting at a device offset has to leave that part untouched.
        begin = n // 2
        start = torch.tensor([begin], dtype=dtype, device=x.device)
        dst = torch.full_like(y, 19)
        factors = torch.full_like(scales, 31)
        result, sf, _ = active_silu_mxfp4(x, dst, valid, start=start, scales=factors)
        assert (
            result.data_ptr() == dst.data_ptr() and sf.data_ptr() == factors.data_ptr()
        )
        assert (dst[:begin] == 19).all() and (factors[:begin] == 31).all()
        assert (dst[n:] == 19).all() and (factors[n:] == 31).all()
        assert torch.equal(dst[begin:n], out[begin:n])
        assert torch.equal(factors[begin:n], scales[begin:n])
