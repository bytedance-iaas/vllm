# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A post-DP refill must preserve PCP's distinct local dispatch count."""

import numpy as np

from vllm.v1.worker.gpu.model_runner import (
    BatchReqState,
    _apply_post_dp_refill_num_tokens,
)


def test_refill_preserves_mismatched_dispatch_and_updates_matching_batch():
    empty = np.empty(0, dtype=np.int32)
    state = BatchReqState(
        req_ids=[],
        num_scheduled_tokens=empty,
        num_tokens=46,
        num_draft_tokens_np=empty,
        idx_mapping_np=empty,
        prefill_len_np=empty,
        num_computed_prefill_tokens_np=empty,
        is_prefilling_np=np.empty(0, dtype=np.bool_),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    )
    for new_count in (26, 32):
        unchanged, count = _apply_post_dp_refill_num_tokens(
            state, local_dispatch_tokens=26, refilled_num_tokens=new_count
        )
        assert unchanged is state
        assert count == 26

    updated, count = _apply_post_dp_refill_num_tokens(
        state._replace(num_tokens=26),
        local_dispatch_tokens=26,
        refilled_num_tokens=32,
    )
    assert updated.num_tokens == count == 32
    assert updated.idx_mapping_np is state.idx_mapping_np
