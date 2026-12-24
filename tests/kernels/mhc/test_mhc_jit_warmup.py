# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate JIT dispatch against pre-contract behavior."""

from typing import Any

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("NVIDIA dispatch tests require CUDA", allow_module_level=True)

from vllm.model_executor.kernels.mhc.tilelang_kernels import (
    CachedMhcPostTileLangKernel,
    HcHeadFusedTileLangKernel,
    HcPrenormGemmTileLangKernel,
    MhcFusedTileLangKernel,
    MhcPostTileLangKernel,
    MhcPreBigFuseTileLangKernel,
    mhc_fused_post_pre_split_config,
    require_fused_post_pre_config,
)
from vllm.model_executor.warmup import jit_warmup_tilelang_helper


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
    device = torch.device("cuda", torch.accelerator.current_device_index())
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
            assert MHC_POST_COLLAPSE_KERNEL.dispatch(
                device_index=device.index, norm_eps=eps
            ) in (MHC_POST_COLLAPSE_KERNEL._compiled_cache)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                actual = op(*args)
            args[0].neg_()
            monkeypatch.setenv(flag, "0")
            expected = op(*args)
            graph.replay()
            for x, y in zip(expected, actual, strict=True):
                assert torch.equal(x, y)


@pytest.mark.parametrize("warmup", [False, True])
def test_cached_post_dynamic_streams_and_graph(warmup):
    if not current_platform.is_cuda() or not current_platform.is_device_capability(120):
        pytest.skip("Requires SM120 TileLang")
    stock, cached = MhcPostTileLangKernel(), CachedMhcPostTileLangKernel()
    if warmup:
        cached.compile(cached.dispatch(hidden_size=5120, hc_mult=4))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for i, n in enumerate((128, 237, 2048)):
        with torch.cuda.stream(streams[i % 2]):
            residual = torch.randn(n, 4, 5120, device="cuda", dtype=torch.bfloat16)
            x = torch.randn_like(residual[:, 0].contiguous())
            mix = torch.randn(n, 4, 4, device="cuda", dtype=torch.float32)
            post = torch.randn(n, 4, device="cuda", dtype=torch.float32)
            ref, out = torch.empty_like(residual), torch.empty_like(residual)
            stock(mix, residual, post, x, ref, 4, 5120)
            cached(mix, residual, post, x, out, 4, 5120)
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                cached(mix, residual, post, x, out, 4, 5120)
            x.neg_()
            stock(mix, residual, post, x, ref, 4, 5120)
            graph.replay()
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
    assert list(cached._compiled_cache) == [torch.accelerator.current_device_index()]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            dict(
                num_tokens=64,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
            ),
            (2048, 2, 128, 1024, 4, 1, False, 1),
        ),
        (
            dict(
                num_tokens=1024,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
            ),
            (2048, 2, 128, 512, 12, 1, True, 2),
        ),
        (
            dict(
                num_tokens=64,
                hc_hidden_size=4096,
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=256,
                tile_n=8,
                n_splits=4,
            ),
            (2048, 2, 128, 256, 8, 4, False, 1),
        ),
    ],
)
def test_hc_prenorm_gemm_dispatch_matches_legacy_runtime_config(
    kwargs: dict[str, Any],
    expected: tuple[int, int, int, int, int, int, bool, int],
) -> None:
    kernel = HcPrenormGemmTileLangKernel()

    assert kernel.dispatch(**kwargs) == kernel.CompileKey(*expected)


@pytest.mark.parametrize(
    ("is_broadcast", "use_norm_weight", "expected_use_norm", "expected_eps"),
    [
        (False, False, False, 0.0),
        (False, True, True, 1.0e-5),
        (True, False, True, 2.0e-5),
    ],
)
def test_mhc_pre_big_fuse_dispatch_matches_legacy_runtime_config(
    is_broadcast: bool,
    use_norm_weight: bool,
    expected_use_norm: bool,
    expected_eps: float,
) -> None:
    kernel = MhcPreBigFuseTileLangKernel()

    assert kernel.dispatch(
        hidden_size=4096,
        hc_mult=4,
        n_splits=2,
        is_broadcast=is_broadcast,
        use_norm_weight=use_norm_weight,
        rms_eps=1.0e-6,
        hc_pre_eps=2.0e-6,
        hc_sinkhorn_eps=3.0e-6,
        hc_post_mult_value=0.5,
        sinkhorn_repeat=3,
        norm_eps=1.0e-5,
        broadcast_norm_eps=2.0e-5,
    ) == kernel.CompileKey(
        hidden_size=4096,
        hc_mult=4,
        n_splits=2,
        use_norm_weight=expected_use_norm,
        is_broadcast=is_broadcast,
        rms_eps=1.0e-6,
        hc_pre_eps=2.0e-6,
        hc_sinkhorn_eps=3.0e-6,
        hc_post_mult_value=0.5,
        sinkhorn_repeat=3,
        norm_eps=expected_eps,
    )


SM100_PLUS = current_platform.is_cuda() and current_platform.has_device_capability(100)


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "expected", "expected_sm100_plus"),
    [
        (1, 4096, (2, 8), (2, 16)),
        (4, 4096, (2, 8), (2, 16)),
        (5, 4096, (2, 8), (2, 8)),
        (4, 8192, (2, 8), (2, 8)),
        (8, 5120, (2, 8), (2, 8)),
        (16, 5120, (6, 8), (6, 8)),
        (32, 7168, (6, 8), (6, 8)),
    ],
)
def test_mhc_fused_dispatch_matches_the_launch_config(
    num_tokens: int,
    hidden_size: int,
    expected: tuple[int, int],
    expected_sm100_plus: tuple[int, int],
) -> None:
    """The compile key must be the config the launch will actually use.

    Both read mhc_fused_post_pre_split_config, so this pins the tuned bands
    and guards against the two drifting apart again.
    """
    kernel = MhcFusedTileLangKernel()
    tile_n, n_splits, n_thr = require_fused_post_pre_config(
        num_tokens, hidden_size, hc_mult=4
    )

    assert (tile_n, n_splits) == (expected_sm100_plus if SM100_PLUS else expected)
    assert kernel.dispatch(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_mult=4,
    ) == kernel.CompileKey(
        hidden_size=hidden_size,
        hc_mult=4,
        n_splits=n_splits,
        tile_n=tile_n,
        n_thr=n_thr,
    )


def test_mhc_fused_declines_shapes_it_cannot_tile() -> None:
    """Above the token cutoff, and for a hidden size the block cannot split."""
    assert mhc_fused_post_pre_split_config(33, 5120, 4) is None
    assert mhc_fused_post_pre_split_config(1, 5137, 4) is None
    with pytest.raises(ValueError, match="does not cover num_tokens"):
        require_fused_post_pre_config(33, 5120, 4)


@pytest.mark.parametrize(
    ("kernel", "compile_key"),
    [
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=1024,
                tile_n=4,
                n_splits=1,
                use_block_m=False,
                block_m=1,
            ),
        ),
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=512,
                tile_n=12,
                n_splits=1,
                use_block_m=False,
                block_m=1,
            ),
        ),
        (
            HcPrenormGemmTileLangKernel(),
            HcPrenormGemmTileLangKernel.CompileKey(
                hidden_size=2048,
                hc_mult=2,
                n_out=128,
                n_thr=512,
                tile_n=12,
                n_splits=1,
                use_block_m=True,
                block_m=2,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=2,
                use_norm_weight=True,
                is_broadcast=False,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=1.0e-5,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=1,
                use_norm_weight=False,
                is_broadcast=False,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=0.0,
            ),
        ),
        (
            MhcPreBigFuseTileLangKernel(),
            MhcPreBigFuseTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=2,
                use_norm_weight=True,
                is_broadcast=True,
                rms_eps=1.0e-6,
                hc_pre_eps=2.0e-6,
                hc_sinkhorn_eps=3.0e-6,
                hc_post_mult_value=0.5,
                sinkhorn_repeat=3,
                norm_eps=1.0e-5,
            ),
        ),
        (
            MhcPostTileLangKernel(),
            MhcPostTileLangKernel.CompileKey(hidden_size=4096, hc_mult=4),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=8,
                tile_n=6,
                n_thr=128,
            ),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=8,
                tile_n=2,
                n_thr=128,
            ),
        ),
        pytest.param(
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                n_splits=16,
                tile_n=2,
                n_thr=256,
            ),
            marks=pytest.mark.skipif(not SM100_PLUS, reason="SM100+ band"),
        ),
        (
            MhcFusedTileLangKernel(),
            MhcFusedTileLangKernel.CompileKey(
                hidden_size=8192,
                hc_mult=4,
                n_splits=8,
                tile_n=2,
                n_thr=128,
            ),
        ),
        (
            HcHeadFusedTileLangKernel(),
            HcHeadFusedTileLangKernel.CompileKey(
                hidden_size=4096,
                hc_mult=4,
                rms_eps=1.0e-6,
                hc_eps=2.0e-6,
            ),
        ),
    ],
)
def test_tilelang_warmup_inputs_reproduce_compile_key(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    compile_key: Any,
) -> None:
    compiled: list[Any] = []
    single_kernel = isinstance(
        kernel,
        (MhcPostTileLangKernel, MhcFusedTileLangKernel, HcHeadFusedTileLangKernel),
    )
    expected_kernel = kernel.kernel() if single_kernel else kernel.kernel(compile_key)
    if single_kernel:
        monkeypatch.setattr(
            kernel,
            "dispatch",
            lambda **kwargs: pytest.fail("single-kernel launch must not dispatch"),
        )
    monkeypatch.setattr(
        jit_warmup_tilelang_helper,
        "compile_tilelang",
        lambda jit_impl, *args, **kwargs: compiled.append(jit_impl),
    )

    kernel.compile(compile_key)

    assert compiled == [expected_kernel]
