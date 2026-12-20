# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_tilelang

if not current_platform.is_cuda() or not has_tilelang():
    pytest.skip("Requires NVIDIA TileLang", allow_module_level=True)

from vllm.model_executor.kernels.mhc.tilelang_kernels import MhcPostTileLangKernel


@pytest.mark.parametrize("warmup", [True, False])
def test_dynamic_post_streams_and_graph(monkeypatch, warmup):
    monkeypatch.delenv("VLLM_DSV41_PCP_MHC_CACHED_POST", raising=False)
    stock = MhcPostTileLangKernel()
    monkeypatch.setenv("VLLM_DSV41_PCP_MHC_CACHED_POST", "1")
    cached = MhcPostTileLangKernel()
    if warmup:
        cached.compile(cached.CompileKey(5120, 4))
    device = torch.cuda.current_device()
    assert (device in cached._compiled_cache) == warmup
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for n, tiled in ((128, False), (40, True), (237, False), (2048, False)):
        with torch.cuda.stream(streams[n % 2]):
            residual = torch.randn(n, 4, 5120, device="cuda", dtype=torch.bfloat16)
            x = torch.randn(n, 5120, device="cuda", dtype=torch.bfloat16)
            mix = torch.randn(n, 4, 4, device="cuda")
            post = torch.randn(n, 4, device="cuda")
            args = (mix, residual, post, x)
            ref = torch.empty_like(residual)
            out = torch.empty_like(residual)
            stock(*args, ref, 4, 5120, tiled)
            cached(*args, out, 4, 5120, tiled)
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                cached(*args, out, 4, 5120, tiled)
            x.neg_()
            stock(*args, ref, 4, 5120, tiled)
            graph.replay()
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
            assert list(cached._compiled_cache) == [device]
            assert not stock._compiled_cache


def test_post_collapse_preserves_delayed_rounding(monkeypatch):
    from vllm.model_executor.kernels.mhc.tilelang import (
        mhc_fused_post_pre_delayed_tilelang,
        use_mhc_post_collapse,
    )
    from vllm.model_executor.kernels.mhc.warmup import MHC_POST_COLLAPSE_KERNEL
    from vllm.utils.deep_gemm import is_deep_gemm_supported
    from vllm.utils.platform_utils import num_compute_units

    if not current_platform.is_device_capability(120) or not is_deep_gemm_supported():
        pytest.skip("Requires SM120 DeepGEMM and TileLang")
    flag = "VLLM_DSV41_PCP_MHC_FUSED_INPUT"
    device = torch.device("cuda", torch.cuda.current_device())
    waves = 3 * num_compute_units(device.index)
    monkeypatch.setenv(flag, "1")
    assert not use_mhc_post_collapse(device, 5120, 4, waves - 1)
    assert use_mhc_post_collapse(device, 5120, 4, waves)
    assert not use_mhc_post_collapse(device, 4096, 4, waves)
    assert not use_mhc_post_collapse(device, 5120, 2, waves)
    gen = torch.Generator(device=device).manual_seed(1234)
    bf = torch.bfloat16

    def rand(*dims, dtype=torch.float32):
        return torch.randn(*dims, device=device, dtype=dtype, generator=gen)

    for n, eps, aux, carried in [
        (waves - 1, 1e-6, False, True),
        (waves, 1e-20, False, True),
        (573, 1e-6, False, True),
        (1877, 1e-20, False, True),
        (725, 1e-6, True, True),
        (1025, 1e-6, False, False),
    ]:
        with torch.cuda.stream(torch.cuda.Stream()):
            args = (
                rand(n, 5120, dtype=bf),
                rand(n, 4, 5120, dtype=bf),
                rand(n, 4, 1).sigmoid() * 2,
                rand(n, 4, 4).softmax(-1),
                rand(24, 4 * 5120) * 0.01,
                rand(3),
                rand(24),
                1e-20,
                1e-6,
                1e-6,
                2.0,
                20,
                rand(n, 4).sigmoid() if carried else None,
                rand(5120, dtype=bf),
                eps,
                aux,
            )
            op = mhc_fused_post_pre_delayed_tilelang
            monkeypatch.setenv(flag, "0")
            assert not use_mhc_post_collapse(device, 5120, 4, n)
            expected = op(*args)
            monkeypatch.setenv(flag, "1")
            if eps == 1e-20:
                MHC_POST_COLLAPSE_KERNEL.warmup(norm_eps=eps)
            actual = op(*args)
            for x, y in zip(expected, actual, strict=True):
                assert torch.equal(x, y)
            if aux or not carried or n < waves:
                continue
            assert MHC_POST_COLLAPSE_KERNEL.dispatch(norm_eps=eps) in (
                MHC_POST_COLLAPSE_KERNEL._compiled_cache
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                actual = op(*args)
            args[0].neg_()
            monkeypatch.setenv(flag, "0")
            expected = op(*args)
            graph.replay()
            for x, y in zip(expected, actual, strict=True):
                assert torch.equal(x, y)
