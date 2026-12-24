# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _pcp_split_tuning,
    _pcp_tail_tuning,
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


def test_pcp_tail_reserves_room_only_for_compatible_full_grids() -> None:
    cfg = dict(
        block_shape=[128, 256, 128],
        warp_shape=[64, 64, 128],
        num_ctas_per_sm=1,
        num_sms=110,
        use_stream_k=False,
        use_pdl=False,
        mma_type="mxmma",
    )
    gate = json.dumps(cfg)
    down = json.dumps(cfg | {"evict_weights_first": True})
    tuning = _pcp_tail_tuning(gate, down, 110)
    assert tuning is not None
    up, w2, blocks, grids = tuning
    assert grids == (110, 96)
    assert blocks == 40
    assert blocks % 8 == 0 and blocks <= 3 * (grids[0] - grids[1])
    assert json.loads(up) == cfg | {"num_sms": grids[1]}
    assert json.loads(w2) == json.loads(down) | {"num_sms": grids[1]}

    assert _pcp_tail_tuning(gate, down, 120) is None
    for change in ({"num_ctas_per_sm": 2}, {"use_stream_k": True}, {"use_pdl": True}):
        other = json.dumps(cfg | change)
        assert _pcp_tail_tuning(gate, other, 110) is None
        assert _pcp_tail_tuning(other, down, 110) is None


def test_split_tuning_needs_consistent_large_buckets():
    wide = dict(
        block_shape=(128, 256, 128),
        warp_shape=(64, 64, 128),
        mma_type="mxmma",
        use_stream_k=False,
        use_pdl=True,
    )
    small = wide | {"use_stream_k": True}
    assert _pcp_split_tuning([(0, 3072, small), (3072, 8192, wide)]) is None
    assert _pcp_split_tuning([(0, 8192, small)]) is None
    table = [(0, 2048, small), (2048, 4096, wide), (4096, 8192, wide)]
    assert _pcp_split_tuning(table) == json.dumps(wide | {"use_pdl": False})
    assert wide["use_pdl"]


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
