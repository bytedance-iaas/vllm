# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _prefer_wide_mxfp4,
)


def test_wide_tile_keeps_small_m_and_split_k() -> None:
    standard = {
        "block_shape": (96, 256, 128),
        "warp_shape": (48, 64, 128),
        "num_stages": 3,
        "use_stream_k": False,
        "use_warp_spec": True,
        "num_sms": 110,
        "mma_type": "mxmma",
    }
    wide = dict(
        standard,
        block_shape=[128, 256, 128],
        warp_shape=[64, 64, 128],
        use_warp_spec=False,
    )
    keep = [
        dict(standard, block_shape=(32, 128, 128)),
        dict(standard, use_stream_k=True),
        dict(standard, block_shape=(96, 256, 256)),
        dict(standard, mma_type="other"),
        dict(standard, num_sms=68),
    ]
    buckets = [(i, i + 1, cfg) for i, cfg in enumerate(keep + [standard])]
    assert _prefer_wide_mxfp4(buckets) == buckets
    buckets.append((6, 7, wide))
    tuned = _prefer_wide_mxfp4(buckets)
    assert tuned[:-2] == buckets[:-2]
    assert tuned[-2:] == [(5, 6, wide), (6, 7, wide)]
    assert buckets[-2][2] is standard
    assert _prefer_wide_mxfp4(tuned) == tuned


def test_wide_tile_keeps_unknown_or_different_launch_modes():
    wide = dict(
        block_shape=(128, 256, 128),
        warp_shape=(64, 64, 128),
        mma_type="mxmma",
        num_stages=3,
        use_warp_spec=False,
        use_stream_k=False,
        use_pdl=False,
    )
    buckets = [(0, 8, {}), (8, 16, wide | {"use_pdl": True}), (16, 32, wide)]
    assert _prefer_wide_mxfp4(buckets) == buckets
