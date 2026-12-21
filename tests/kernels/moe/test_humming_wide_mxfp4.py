# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _pcp_grouped_tuning,
    _pcp_medium_tiles,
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


def test_pcp_humming_019_serializes_grids_without_changing_reductions():
    cfg = {"use_pdl": True, "use_stream_k": True}
    original = [(0, 8, cfg)]
    for version in ("0.1.19", "0.1.19+cu130"):
        assert _pcp_grouped_tuning(original, version) == [
            (0, 8, {"use_pdl": False, "use_stream_k": True})
        ]
    assert cfg["use_pdl"]
    for version in ("0.1.21.post1", ""):
        assert _pcp_grouped_tuning(original, version) == original


def test_medium_tiles_respect_expert_width_and_launch_mode() -> None:
    small = dict(
        block_shape=[32, 128, 128], use_stream_k=True, num_sms=110, mma_type="mxmma"
    )
    large = dict(small, block_shape=[128, 256, 128], use_stream_k=False)
    wide = json.dumps(large)
    for width in (48, 49, 50, 51, 63):
        limit = 16 * width
        original = [(0, 704, small), (704, 1424, small), (1424, 8192, large)]
        expect = [
            (0, 704, small),
            (704, limit, small),
            (limit, 1424, large),
            (1424, 8192, large),
        ]
        assert _pcp_medium_tiles(original, wide, width) == expect
        assert _pcp_medium_tiles(expect, wide, width) == expect
        assert original[1] == (704, 1424, small)
        assert _pcp_medium_tiles([(0, limit, small)], wide, width) == [
            (0, limit, small)
        ]
    for shape in ([48, 128, 256], [64, 128, 128]):
        table = [(1424, 2144, dict(small, block_shape=shape))]
        assert _pcp_medium_tiles(table, wide, 50) == [(1424, 2144, large)]
    for change in (
        {"block_shape": [16, 128, 256]},
        {"num_sms": 68},
        {"use_stream_k": False},
        {"mma_type": "other"},
    ):
        table = [(800, 1424, small | change)]
        assert _pcp_medium_tiles(table, wide, 50) == table
