# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from vllm.platforms import current_platform
from vllm.utils import import_utils


class _PassConfigKey:
    TL_DISABLE_WARP_SPECIALIZED = "disable_warp_specialized"
    TL_DISABLE_TMA_LOWER = "disable_tma_lower"
    TL_PTXAS_REGISTER_USAGE_LEVEL = "ptxas_register_usage_level"


def _install_tilelang_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    calls = {"jit_decorate": 0, "compiled_call": 0, "compiled_compile": 0}

    tilelang: Any = ModuleType("tilelang")

    class _JitImpl:
        def __init__(self, func: Any) -> None:
            self.func = func

        def __call__(self, *args: Any, **kw: Any) -> Any:
            calls["compiled_call"] += 1
            return self.func.__name__

        def compile(self, *args: Any, **kw: Any) -> Any:
            calls["compiled_compile"] += 1
            return self.func.__name__

    def jit(**kwargs: Any) -> Any:
        def decorate(func: Any) -> Any:
            calls["jit_decorate"] += 1
            return _JitImpl(func)

        return decorate

    tilelang.PassConfigKey = _PassConfigKey
    tilelang.jit = jit

    monkeypatch.setattr(import_utils, "has_tilelang", lambda: True)
    monkeypatch.setitem(sys.modules, "tilelang", tilelang)
    monkeypatch.setitem(
        sys.modules, "tilelang.language", ModuleType("tilelang.language")
    )
    monkeypatch.delitem(sys.modules, "vllm.tilelang_utils", raising=False)

    return calls


def test_post_collapse_requires_three_sm120_waves(monkeypatch):
    from vllm.model_executor.kernels.mhc import tilelang as mhc

    flag = "VLLM_DSV41_PCP_MHC_FUSED_INPUT"
    use = mhc.use_mhc_post_collapse
    device = torch.device("cuda", 1)
    monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap, i: (cap, i) == (120, 1)
    )
    monkeypatch.setattr(mhc, "num_compute_units", lambda i: 64)
    assert use(device, 5120, 4, 192)
    assert not use(device, 5120, 4, 191)
    assert not use(torch.device("cuda", 0), 5120, 4, 192)
    assert not use(torch.device("cpu"), 5120, 4, 192)
    assert not use(device, 4096, 4, 192)
    assert not use(device, 5120, 2, 192)
    monkeypatch.setenv(flag, "0")
    assert not use(device, 5120, 4, 192)


@pytest.mark.parametrize(
    ("carried", "aux", "cache_hit", "expected"),
    [
        (True, False, True, ("collapse", "stats")),
        (True, False, False, ("collapse", "post", "fused")),
        (True, True, True, ("post", "fused")),
        (False, False, True, ("post", "fused")),
    ],
)
def test_delayed_projection_keeps_bucket_and_only_skips_completed_input(
    monkeypatch, carried, aux, cache_hit, expected
):
    from vllm.model_executor.kernels.mhc import tilelang as mhc
    from vllm.utils import deep_gemm

    _install_tilelang_stub(monkeypatch)
    from vllm.model_executor.kernels.mhc import tilelang_kernels as kernels
    from vllm.model_executor.kernels.mhc import warmup

    events = []

    def launch(*args, **kw):
        events.append("collapse")
        return cache_hit

    projection = []
    monkeypatch.setattr(mhc, "use_mhc_post_collapse", lambda *args: True)
    monkeypatch.setattr(warmup.MHC_POST_COLLAPSE_KERNEL, "try_launch", launch)
    monkeypatch.setattr(
        kernels, "_MHC_POST_TILELANG_KERNEL", lambda *args: events.append("post")
    )
    monkeypatch.setattr(
        warmup, "MHC_PRE_NORM_KERNEL", lambda *a, **kw: events.append(kw["split_mode"])
    )
    monkeypatch.setattr(warmup, "compute_mhc_pre_num_splits", lambda *args: 4)
    monkeypatch.setattr(deep_gemm, "is_deep_gemm_supported", lambda: True)
    monkeypatch.setattr(
        deep_gemm,
        "tf32_hc_prenorm_gemm",
        lambda x, fn, mix, ss, splits: projection.append(
            (x.shape, mix.shape, ss.shape, splits)
        ),
    )
    n, h = 192, 5120

    def t(*dims, dtype=torch.float32):
        return torch.empty(dims, device="meta", dtype=dtype)

    bf = torch.bfloat16
    outputs = mhc.mhc_fused_post_pre_delayed_tilelang(
        t(n, h, dtype=bf),
        t(n, 4, h, dtype=bf),
        t(n, 4, 1),
        t(n, 4, 4),
        t(24, 4 * h),
        t(3),
        t(24),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        t(n, 4) if carried else None,
        t(h, dtype=bf),
        1e-6,
        aux,
    )
    assert tuple(events) == expected
    assert projection == [((n, 4 * h), (4, n, 24), (4, n), 4)]
    assert outputs[-1].shape == (n if aux else 0, h)


def test_cached_post_reuses_only_compatible_dynamic_calls(monkeypatch):
    calls = _install_tilelang_stub(monkeypatch)
    module_name = "vllm.model_executor.kernels.mhc.tilelang_kernels"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    module = importlib.import_module(module_name)
    jit = module.mhc_post_tilelang
    compiled, launched = [], []
    device, capturing = 0, False
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap, i: i < 2)

    def compile_executor(*args):
        compiled.append(device)
        compiled_device = device

        def run(*tensors):
            launched.append((compiled_device, tensors[0].shape[0]))

        return run

    monkeypatch.setattr(jit, "compile", compile_executor)
    kernel = module.CachedMhcPostTileLangKernel()
    mode = FakeTensorMode()

    def inputs(n):
        return [
            FakeTensor(
                mode,
                torch.empty(shape, dtype=dtype, device="meta"),
                torch.device("cuda", device),
            )
            for shape, dtype in (
                ((n, 4, 4), torch.float32),
                ((n, 4, 5120), torch.bfloat16),
                ((n, 4), torch.float32),
                ((n, 5120), torch.bfloat16),
                ((n, 4, 5120), torch.bfloat16),
            )
        ]

    kernel.compile(kernel.dispatch(hidden_size=5120, hc_mult=4))
    assert compiled == [0] and not launched
    for n in (64, 237):
        kernel(*inputs(n), 4, 5120)
    device = 1
    capturing = True
    kernel(*inputs(128), 4, 5120)  # Miss during capture: use TileLang's normal path.
    capturing = False
    kernel(*inputs(128), 4, 5120)
    capturing = True
    kernel(*inputs(192), 4, 5120)
    bad = inputs(32)
    bad[2] = bad[3]
    kernel(*bad, 4, 5120)
    kernel(*inputs(64), 4, 4096)
    device, capturing = 2, False
    kernel(*inputs(64), 4, 5120)
    assert compiled == [0, 1]
    assert launched == [(0, 64), (0, 237), (1, 128), (1, 192)]
    assert calls["compiled_call"] == 4


def test_tilelang_jit_decorator_is_lazy_only_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (current_platform.is_cuda() or current_platform.is_rocm()):
        pytest.skip("Test requires CUDA or ROCm")

    calls = _install_tilelang_stub(monkeypatch)
    module_name = "vllm.model_executor.kernels.mhc.tilelang_kernels"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    module = importlib.import_module(module_name)

    if current_platform.is_rocm():
        assert calls["jit_decorate"] == 0
    else:
        assert calls["jit_decorate"] > 0

    decorated_calls = calls["jit_decorate"]
    assert module.mhc_post_tilelang() == "mhc_post_tilelang"
    if current_platform.is_rocm():
        assert calls["jit_decorate"] == 1
    else:
        assert calls["jit_decorate"] == decorated_calls
    assert calls["compiled_call"] == 1


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Test requires ROCm")
def test_tilelang_jit_proxies_compile_only_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_tilelang_stub(monkeypatch)
    module_name = "vllm.model_executor.kernels.mhc.tilelang_kernels"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    module = importlib.import_module(module_name)

    assert module.mhc_post_tilelang.compile() == "mhc_post_tilelang"
    assert calls["jit_decorate"] == 1
    assert calls["compiled_compile"] == 1
    assert calls["compiled_call"] == 0


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Test requires ROCm")
def test_deepseek_v4_import_and_jit_monitor_do_not_hijack_hip_symbols() -> None:
    if importlib.util.find_spec("tilelang") is None:
        pytest.skip("Test requires TileLang to be installed")

    # Both claims are about process-global state, `sys.modules` and the symbol
    # table, and a sibling test legitimately imports TileLang to exercise those
    # kernels, so the checks only mean something in an interpreter of their own.
    script = Path(__file__).parents[1] / "scripts" / "check_no_tilelang_hijack.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        pytest.fail(f"HIP symbols were hijacked:\n{result.stdout}\n{result.stderr}")
