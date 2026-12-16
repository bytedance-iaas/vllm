# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys


def test_off_overrides_legacy_traces_and_drops_histograms_before_batching():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.renderers.prefix_token_cache import LOG_PREFIX_TOKEN_CACHE_TIMING
from vllm.v1.observability.level import detailed_transfers, legacy_trace_enabled

assert not LOG_PREFIX_TOKEN_CACHE_TIMING
assert not detailed_transfers()
assert not legacy_trace_enabled(True)

stats = OffloadingConnectorStats()
stats.observe_histogram("vllm:fixture_latency", 0.5)
assert stats.is_empty()
stats.increase_counter("vllm:fixture_bytes", 128)
_, metrics = stats.metric_sections()
assert metrics == {"vllm:fixture_bytes": {(): 128}}
""",
        ],
        env=os.environ
        | {
            "VLLM_OBS_LEVEL": "off",
            "DSV41_OBS_LEVEL": "off",
            "DSV41_PD_STAGE_TIMING": "1",
            "DSV41_PREFIX_TOKEN_CACHE_TIMING": "1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr
