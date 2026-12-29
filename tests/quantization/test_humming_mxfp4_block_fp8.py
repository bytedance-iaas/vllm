# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Humming MXFP4-weight GEMM paired with a block-FP8 activation.

The Humming kernel already implements MXFP4 weight (group-32 e8m0) with a
grouped FP8 activation via WGMMA software dequant -- see the grouped-fp8
`test_mxfp4.py` cases in the humming repo, which run on SM90 (H200). Enabling
it in vLLM comes down to two things, both exercised here:

  1. A grouped FP8 activation must classify to a float32-scaled key
     (kFp8Dynamic128Sym), not a uint8 microscale key. MX microscale
     activations (group size 32) keep their e8m0 (uint8) scale.
  2. (kMxfp4Static, kFp8Dynamic128Sym) must be an allowed MoE
     (weight, activation) pair.
"""

import contextlib

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingExpertsBase,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kMxfp4Static,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

# make_humming_moe_quant_config stores per-sublayer humming LayerConfigs but the
# config-plumbing asserts below never read them, so a placeholder satisfies the
# required arg without pulling in the humming package.
_PLACEHOLDER_HUMMING_CONFIGS = {"w13": None, "w2": None}


def test_mxfp4_weight_with_block_fp8_activation_is_supported():
    """MXFP4 weight + block-FP8 (group-128) activation is an allowed pair."""
    assert HummingExpertsBase._supports_quant_scheme(kMxfp4Static, kFp8Dynamic128Sym)


def test_mxfp4_weight_with_per_token_fp8_activation_still_supported():
    """The pre-existing per-token FP8 pairing must keep working."""
    assert HummingExpertsBase._supports_quant_scheme(kMxfp4Static, kFp8DynamicTokenSym)


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
@pytest.mark.parametrize(
    "group_size,expected_key",
    [
        # per-token FP8 -> float32 per-token scale
        (0, kFp8DynamicTokenSym),
        # block FP8 -> float32 group-128 scale (the newly-fixed case)
        (128, kFp8Dynamic128Sym),
        # MXFP8 microscale -> e8m0 (uint8) group-32 scale (must be preserved)
        (32, kMxfp8Dynamic),
    ],
)
def test_humming_fp8_input_schema_to_quant_key(group_size, expected_key):
    from vllm.model_executor.layers.quantization.utils.humming import (
        input_schema_to_quant_key,
    )
    from vllm.utils.humming import HummingInputSchema
    from vllm.utils.humming import dtypes as humming_dtypes

    schema = HummingInputSchema(
        a_dtype=humming_dtypes.float8e4m3,
        input_scale_group_size=group_size,
    )
    assert input_schema_to_quant_key(schema, param_dtype=torch.bfloat16) == expected_key


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
def test_humming_bf16_input_schema_is_unquantized():
    from vllm.model_executor.layers.quantization.utils.humming import (
        input_schema_to_quant_key,
    )
    from vllm.utils.humming import HummingInputSchema

    # No a_dtype -> unquantized (bf16/fp16) inputs -> None.
    assert (
        input_schema_to_quant_key(HummingInputSchema(), param_dtype=torch.bfloat16)
        is None
    )


@pytest.fixture
def mx_config():
    pytest.importorskip("humming")
    from vllm.model_executor.layers.quantization.utils.humming import (
        make_humming_moe_quant_config,
    )
    from vllm.utils.humming import LayerConfig, dtypes

    layer = LayerConfig(
        sm_version=120,
        shape_k=5120,
        shape_n=4608,
        a_dtype=dtypes.float4e2m1,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.bfloat16,
        as_dtype=dtypes.float8e8m0,
        bs_dtype=dtypes.float8e8m0,
        input_quant_mode="dynamic_group",
        input_scale_group_size=32,
        weight_scale_type="group",
        weight_scale_group_size=32,
    )
    return make_humming_moe_quant_config(
        quant_dtype="float4e2m1",
        weight_dtype="float4e2m1",
        humming_configs={"w13": layer, "w2": layer},
    )


@pytest.mark.parametrize(
    "profile", ["producer", "decode", "disabled", "indexed", "bf16"]
)
def test_mx_dispatch_is_only_enabled_for_grouped_pcp(profile, mx_config, monkeypatch):
    from types import SimpleNamespace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.quantization.utils.humming import moe
    from vllm.utils.humming import dtypes

    conf = make_dummy_moe_config(hidden_dim=5120)
    parallel = conf.moe_parallel_config
    parallel.pcp_size = parallel.ep_size = 8
    parallel.use_ep = True
    parallel.all2all_backend = "allgather_reducescatter"
    monkeypatch.setenv(
        "VLLM_HUMMING_MXFP8_EP_PREQUANTIZE", str(int(profile != "disabled"))
    )
    monkeypatch.setenv(
        "VLLM_HUMMING_MOE_GEMM_TYPE", "indexed" if profile == "indexed" else "grouped"
    )
    monkeypatch.setattr(
        moe,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(is_dsv41_full_prefill_pcp_mooncake=profile != "decode"),
    )
    monkeypatch.setattr(
        moe,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability=lambda sm: sm == 120
        ),
    )
    if profile == "bf16":
        from dataclasses import replace

        mx_config.w1_humming_config = replace(
            mx_config.w1_humming_config,
            a_dtype=dtypes.bfloat16,
            as_dtype=None,
            input_quant_mode="none",
            input_scale_group_size=0,
        )
    assert moe._use_pcp_mx_dispatch(conf, mx_config) == (profile == "producer")


@pytest.mark.parametrize("rows", [0, 1, 33])
def test_mx_gather_keeps_native_scale_words(rows, mx_config, monkeypatch):
    import vllm.utils.humming as hm
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as pf

    inputs = torch.empty(rows, 5120, dtype=torch.bfloat16)
    values = torch.arange(rows, dtype=torch.uint8)[:, None].expand(rows, 2560)
    scales = torch.arange(rows * 40, dtype=torch.int32).view(rows, 40)

    def pack(config, *, inputs, layout):
        assert rows and layout == "normal" and config is mx_config.w1_humming_config
        return values, scales, None

    monkeypatch.setattr(hm, "may_process_input", pack)
    mx_config.pre_dispatch_mx = True
    packed, gathered, _ = pf._quantize_and_setup_dispatch(inputs, mx_config)
    assert torch.equal(packed, values) and packed.is_contiguous()
    assert torch.equal(
        pf._unwrap_scale_and_prepare_for_moe(gathered, mx_config), scales
    )
    deferred, extras, scale = pf._quantize_and_setup_dispatch(inputs, mx_config, True)
    assert deferred is inputs and extras is None and scale is None
    if rows:
        monkeypatch.setattr(
            hm,
            "may_process_input",
            lambda *a, **kw: (values, scales.view(torch.uint8), None),
        )
        with pytest.raises(ValueError, match="dispatch pack"):
            pf._quantize_and_setup_dispatch(inputs, mx_config)


@pytest.mark.skipif(
    not current_platform.is_device_capability(120), reason="needs SM120"
)
def test_mx_dispatch_permutation_matches_quantizing_expert_rows(mx_config):
    from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import moe_permute

    gen = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(33, 5120, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.arange(66, device="cuda", dtype=torch.int32).view(33, 2) % 3
    values, scales = mx_config.quantize_mx_for_dispatch(x)
    permuted, words, _, _, indices = moe_permute(values, scales, ids, 3)
    expected, expected_words = mx_config.quantize_mx_for_dispatch(x[indices // 2])
    assert torch.equal(permuted, expected)
    assert torch.equal(words, expected_words)


def test_active_mxfp4_empty_buffers():
    from vllm.models.deepseek_v41.nvidia.ops.active_mxfp4 import active_silu_mxfp4

    x = torch.empty((0, 4608), dtype=torch.bfloat16)
    y = torch.empty((0, 1152), dtype=torch.uint8)
    s = torch.empty((0, 18), dtype=torch.int32)
    n = torch.zeros(1, dtype=torch.int32)
    out, scales, secondary = active_silu_mxfp4(x, y, n, start=n, scales=s)
    assert out is y and scales is s and secondary is None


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
    from vllm.models.deepseek_v41.nvidia.ops.active_mxfp4 import active_silu_mxfp4
    from vllm.utils.humming import InputQuantizationMode, dtypes

    gen = torch.Generator(device="cuda").manual_seed(987)
    x = torch.randn((4097, 4608), dtype=torch.bfloat16, device="cuda", generator=gen)
    x[::7, :2304] = 11
    x[::5, 2304:] = -11
    x[::11, 2304::2] = -0.0
    x[1, :2304:2] = -88.0
    x[2, :2304:2] = -0.0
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


def test_block_fp8_activation_quant_config_is_block_quantized():
    """A block-FP8 activation group shape yields a block-quantized MoE config
    (FP8 dtype, [1, 128] block, not per-act-token). This is what makes the
    DeepEP prepare/finalize step quantize activations to block FP8 *before* the
    all-to-all dispatch instead of deferring to Humming -- and what makes
    HummingExpertsBase.expects_unquantized_inputs return False."""
    from vllm.model_executor.layers.quantization.utils.humming import (
        make_humming_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.platforms import current_platform

    qc = make_humming_moe_quant_config(
        quant_dtype=current_platform.fp8_dtype(),
        weight_dtype="float4e2m1",
        activation_group_shape=GroupShape(row=1, col=128),
        humming_configs=_PLACEHOLDER_HUMMING_CONFIGS,
    )
    assert qc.is_block_quantized
    assert qc.block_shape == [1, 128]
    assert not qc.per_act_token_quant
    assert qc.quant_dtype == current_platform.fp8_dtype()


def test_default_activation_quant_config_defers_to_humming():
    """Without a block activation shape the config stays per-token (the deferred
    path): Humming quantizes internally, preserving pre-existing behavior for
    every non-block-FP8 scheme."""
    from vllm.model_executor.layers.quantization.utils.humming import (
        make_humming_moe_quant_config,
    )
    from vllm.platforms import current_platform

    qc = make_humming_moe_quant_config(
        quant_dtype=current_platform.fp8_dtype(),
        weight_dtype="float4e2m1",
        humming_configs=_PLACEHOLDER_HUMMING_CONFIGS,
    )
    assert not qc.is_block_quantized
    assert qc.per_act_token_quant


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
@pytest.mark.parametrize(
    "capability,user_override,expected_group_size",
    [
        (90, None, 128),
        (90, kMxfp8Dynamic, 32),
        (100, None, 32),
    ],
)
def test_checkpoint_mxfp8_runs_as_block_fp8_on_hopper(
    monkeypatch, capability, user_override, expected_group_size
):
    """A checkpoint's MXFP8 MoE activations (e.g. DeepSeek V4) run as block
    FP8 on Humming's SM90 kernels; an explicit user request is honored."""
    from vllm.model_executor.layers.fused_moe.oracle import mxfp4
    from vllm.platforms import current_platform

    # Patch the class, not the instance: before pytest 9.2, undoing an instance
    # patch leaves the class attribute shadowed in the instance's __dict__.
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability_family",
        classmethod(lambda cls, cap: cap == capability),
    )
    monkeypatch.setattr(mxfp4, "_user_moe_activation_override", lambda: user_override)
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)

    schema = mxfp4._humming_input_schema(kMxfp8Dynamic)

    assert str(schema.a_dtype) == "float8e4m3"
    assert schema.input_scale_group_size == expected_group_size


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
@pytest.mark.parametrize(
    "capability,strict,honors",
    [
        # Hopper has no FP4 activations: falls back, and strict cannot run it.
        ((9, 0), False, False),
        ((9, 0), True, False),
        # Slow on SM10x, so it falls back unless strict mode forbids that.
        ((10, 3), False, False),
        ((10, 3), True, True),
        ((12, 1), False, True),
    ],
)
def test_humming_nvfp4_linear_declares_executed_activation(
    monkeypatch, capability, strict, honors
):
    """Humming picks its NVFP4 input schema at weight load, per device. Kernel
    selection needs the same answer up front so VLLM_STRICT_QUANT_SCHEME can
    move on to another kernel instead of failing at load."""
    import humming.schema.humming as humming_schema

    from vllm.model_executor.kernels.linear import HummingNvFp4LinearKernel
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    # Patch the class, not the instance: before pytest 9.2, undoing an instance
    # patch leaves a bound `@cache` classmethod in current_platform.__dict__,
    # which cloudpickle cannot pickle when a later test calls LLM.apply_model.
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(*capability)),
    )
    monkeypatch.setattr(
        type(humming_schema.current_device),
        "sm_version",
        property(lambda self: capability[0] * 10 + capability[1]),
    )

    executed = HummingNvFp4LinearKernel.executed_activation_key(kNvfp4Dynamic)
    assert executed == (kNvfp4Dynamic if honors else None)


def _mxfp6_weight_schema():
    from vllm.utils.humming import BaseWeightSchema

    return BaseWeightSchema.from_config(
        {
            "quant_method": "humming",
            "dtype": "float6e2m3",
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        }
    )


@contextlib.contextmanager
def _mock_sm_version(capability):
    from unittest.mock import patch

    from vllm.platforms.interface import DeviceCapability

    class _Device:
        sm_version = capability

    with (
        patch(
            "vllm.model_executor.layers.quantization.utils.humming.schema"
            ".current_platform"
        ) as platform_mock,
        patch("humming.schema.humming.current_device", _Device()),
    ):
        platform_mock.get_device_capability.return_value = DeviceCapability(
            capability // 10, capability % 10
        )
        yield


def _resolve_input_schema(capability, activation_key, **kwargs):
    from vllm.model_executor.layers.quantization.utils.humming import (
        check_and_fallback_input_schema,
        quant_key_to_input_schema,
    )

    with _mock_sm_version(capability):
        return check_and_fallback_input_schema(
            _mxfp6_weight_schema(),
            quant_key_to_input_schema(activation_key),
            param_dtype=torch.bfloat16,
            **kwargs,
        )


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
@pytest.mark.parametrize(
    "capability,activation_key,kwargs,expected",
    [
        # SM90 WGMMA has no block-scaled MX path: keep the 16-bit fallback.
        (90, kMxfp8Dynamic, {}, "16bit"),
        (100, kMxfp8Dynamic, {}, "fp8"),
        (103, kMxfp8Dynamic, {}, "fp8"),
        (120, kMxfp8Dynamic, {}, "fp8"),
        # MoE grouped-GEMM FP8 is unvalidated on SM100-SM119: keep the gate.
        (100, kMxfp8Dynamic, {"allow_fp8_sm100": False}, "16bit"),
        # FP4 requests keep their gate on SM100.
        (100, kNvfp4Dynamic, {}, "not_fp4"),
    ],
)
def test_input_schema_honors_sm_activation_gates(
    capability, activation_key, kwargs, expected
):
    """Honor MXFP8 requests while preserving architecture and MoE gates."""
    from vllm.utils.humming import dtypes as humming_dtypes

    resolved = _resolve_input_schema(capability, activation_key, **kwargs)
    if expected == "fp8":
        assert resolved.a_dtype == humming_dtypes.float8e4m3
        assert resolved.input_scale_group_size == 32
    elif expected == "16bit":
        assert resolved.a_dtype is None or resolved.a_dtype.num_bits == 16
    else:
        assert resolved.a_dtype is None or resolved.a_dtype.num_bits != 4
