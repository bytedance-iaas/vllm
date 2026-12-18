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
