# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

import vllm.v1.request as request_module
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.observability.request_stages import (
    RequestStage,
    relative_stage_attributes,
)


@pytest.mark.parametrize("enabled", [False, True])
def test_spans_are_optional_and_keep_monotonic_offsets_across_ipc(monkeypatch, enabled):
    monkeypatch.setattr(request_module, "RECORD_REQUEST_STAGES", enabled)
    req = request_module.Request("test", [1], SamplingParams(max_tokens=1), None)
    if not enabled:
        assert req.stage_span is None
        return
    span = req.stage_span
    assert span is not None
    span.mark(RequestStage.EIC_LOOKUP_START, 1_000_000)
    span.mark_first(RequestStage.EIC_LOOKUP_START)
    span.mark(RequestStage.ADMITTED, 2_000_000)
    span.mark(RequestStage.EIC_COPY_DONE, 4_000_000)
    span.mark(RequestStage.EIC_HOST_READY, 5_000_000)
    span.mark(RequestStage.HOST_TO_DEVICE_ACK, 8_000_000)
    output = EngineCoreOutput("test", [2], request_stage_ns=span.snapshot())
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(output), type=EngineCoreOutput
    )
    assert decoded.request_stage_ns is not None and len(decoded.request_stage_ns) == 16
    assert relative_stage_attributes(decoded.request_stage_ns) == {
        "vllm.request.admitted_from_admit_ms": 0.0,
        "vllm.request.eic_lookup_start_from_admit_ms": -1.0,
        "vllm.request.eic_copy_done_from_admit_ms": 2.0,
        "vllm.request.eic_host_ready_from_admit_ms": 3.0,
        "vllm.request.host_to_device_ack_from_admit_ms": 6.0,
    }
