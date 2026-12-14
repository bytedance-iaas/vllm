# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming schedules for the small DeepSeek-V4.1 Decode graphs on TK300."""

import json


def _schedule(
    block: tuple[int, int, int],
    warp: tuple[int, int, int],
    stages: int,
    *,
    stream_k: bool = False,
    tma: bool = False,
    evict_weights: bool = True,
    grouped: bool = False,
) -> str:
    config = {
        "block_shape": block,
        "warp_shape": warp,
        "num_stages": stages,
        "use_stream_k": stream_k,
        "use_tma": tma,
        "use_warp_spec": tma,
        "use_pdl": True,
        "use_f16_accum": False,
        "num_ctas_per_sm": 1,
        "output_chunk_rows": 0,
        "evict_weights_first": evict_weights,
        "mma_type": "mma" if grouped else "mxmma",
    }
    if grouped:
        # The WO-A epilogue writes token-major output for WO-B.
        config["use_tma_c"] = False
        config["num_sms"] = 110
    else:
        config["smem_reuse_mode"] = "last_stage"
        config["raster_group_m"] = 1
    return json.dumps(config)


# Keys are the logical weight shape (N, K) and the number of BMM groups.
# The row count is local to one Decode rank, before WO-A flattens the groups.
# These schedules use FP32 accumulation and keep the checkpoint's MXFP8 scales.
_NARROW_N_T40 = _schedule((48, 64, 256), (48, 32, 128), 3)
_NARROW_N_T32 = _schedule((32, 64, 256), (16, 32, 256), 3)
_WO_A = _schedule(
    (48, 128, 64), (48, 32, 32), 4, tma=True, evict_weights=False, grouped=True
)

DSV41_TK300_HUMMING_TUNING: dict[tuple[tuple[int, int], int | None], dict[int, str]] = {
    # WQ-B
    ((32768, 1280), None): {
        32: _schedule((32, 128, 128), (16, 32, 128), 3),
        40: _schedule((48, 128, 256), (48, 32, 256), 2, tma=True),
    },
    # WO-B
    ((5120, 8192), None): {32: _NARROW_N_T32, 40: _NARROW_N_T40},
    # QKV-A
    ((1792, 5120), None): {
        32: _schedule((32, 128, 128), (32, 32, 128), 2, stream_k=True, tma=True),
        40: _schedule((16, 64, 256), (16, 32, 128), 4, evict_weights=False),
    },
    # Indexer WQ-B
    ((4096, 1280), None): {32: _NARROW_N_T32, 40: _NARROW_N_T40},
    # WO-A: eight groups of (N=1024, K=4096).
    ((8192, 4096), 8): {32: _WO_A, 40: _WO_A},
}
