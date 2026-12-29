# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavior checks for FlashInfer SM120 sparse MLA backend selection."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    required_sm120_sparse_topk,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils import flashinfer as fi_utils
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def _fake_vllm_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type, index_topk=2048),
        ),
    )


@pytest.mark.parametrize("num_tokens", [0, 2, 4])
def test_sm120_pcp_padding_is_not_an_attention_query(num_tokens):
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import _pcp_query_views

    q = torch.arange(8).reshape(4, 2)
    output = torch.full_like(q, -1)
    queries, result = _pcp_query_views(q, output, num_tokens)
    assert queries.shape == result.shape == (num_tokens, 2)
    result.copy_(queries)
    torch.testing.assert_close(output[:num_tokens], q[:num_tokens])
    assert not torch.count_nonzero(output[num_tokens:])


@pytest.mark.parametrize("planner_available", [True, False])
def test_sm120_prefill_tiles_fit_workspace_including_ragged_tail(
    monkeypatch, planner_available
):
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import _cake_prefill_rows

    mla = ModuleType("flashinfer.mla")
    if planner_available:

        def splits(*, num_tokens, head_tiles, ragged, **shape):
            assert head_tiles == 2 and ragged
            assert shape == dict(num_heads=64, topk=128, extra_topk=512, num_sms=188)
            # A near-full tile fits unsplit; its shorter tail needs partials.
            return (1 if num_tokens == 2048 else 4), 1

        monkeypatch.setattr(
            mla,
            "cake_sparse_mla_sm120_dsv41_mixed_plan_head_tiles",
            lambda **_: 2,
            raising=False,
        )
        monkeypatch.setattr(
            mla, "cake_sparse_mla_sm120_dsv41_mixed_plan_splits", splits, raising=False
        )
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)
    _cake_prefill_rows.cache_clear()
    workspace = 128 << 20
    safe_rows = (workspace - 48) // (64 * (16 * (512 * 2 + 4) + 4))
    remaining = 2048 + 801
    tiles = []
    try:
        while remaining:
            tile = _cake_prefill_rows(min(remaining, 2048), workspace, safe_rows, 188)
            assert 0 < tile <= remaining
            tiles.append(tile)
            remaining -= tile
    finally:
        _cake_prefill_rows.cache_clear()
    if planner_available:
        assert tiles == [2048, 400, 401]
    else:
        assert max(tiles) == safe_rows
        assert sum(tiles) == 2849


def test_sm120_backend_uses_dedicated_backend_name() -> None:
    assert FlashInferMLASparseSM120Backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120.get_class()
        is FlashInferMLASparseSM120Backend
    )


def test_sm120_backend_uses_sparse_mqa_for_prefill() -> None:
    impl_cls = FlashInferMLASparseSM120Backend.get_impl_cls()

    assert impl_cls.is_sparse
    assert not impl_cls.supports_dense_mha_prefill


def test_v32_glm_sm120_backend_accepts_glm_block_size(
    monkeypatch,
) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)

    with set_current_vllm_config(_fake_vllm_config("glm4_moe")):
        invalid_reasons = FlashInferMLASparseSM120Backend.validate_configuration(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=256,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(12, 0),
            attn_type="decoder",
        )

    assert invalid_reasons == []


def test_sm120_dsv4_capability_checks_exact_dispatch_shape(monkeypatch) -> None:
    fake_module = SimpleNamespace(
        _DECODE_DSV4_DISPATCH=frozenset({(32, 128), (32, 192)})
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    monkeypatch.setattr(fi_utils, "_get_submodule", lambda _name: fake_module)
    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()

    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 128)
    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 192)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 256)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(16, 192)

    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()


def test_sm120_dsv4_required_topk_tracks_dspark_width() -> None:
    causal = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    dspark = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )

    assert required_sm120_sparse_topk(causal, 128) == 128
    assert required_sm120_sparse_topk(dspark, 128) == 192
