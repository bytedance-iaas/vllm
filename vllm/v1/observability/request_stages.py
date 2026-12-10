# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-size request timestamps sampled on the local monotonic clock."""

from array import array
from enum import IntEnum
from time import monotonic_ns

from vllm.v1.observability.level import ENGINE_LEVEL, ObsLevel

REQUEST_STAGE_SLOTS = 17
RECORD_REQUEST_STAGES = ENGINE_LEVEL is not None and ENGINE_LEVEL >= ObsLevel.L1_STEP


class RequestStage(IntEnum):
    ADMITTED = 0
    EIC_LOOKUP_START = 1
    EIC_LOOKUP_DONE = 2
    EIC_READ_START = 3
    EIC_COPY_DONE = 4
    RDMA_READY = 5
    FIRST_SCHEDULED = 6
    FIRST_TOKEN = 7
    RDMA_SUBMIT = 8
    RDMA_DONE = 9
    HOST_TO_DEVICE_ACK = 10
    EIC_HOST_READY = 11
    HOST_TO_DEVICE_SCHEDULED = 12
    EIC_ADMISSION_LOOKUP_START = 13
    EIC_ADMISSION_LOOKUP_DONE = 14
    FULL_STEP_ASYNC_LOAD = 15
    EIC_LOAD_ENQUEUED = 16


class RequestStageSpan:
    __slots__ = ("_values",)

    def __init__(self) -> None:
        self._values = array("Q", [0]) * REQUEST_STAGE_SLOTS

    def mark(self, stage: RequestStage, timestamp_ns: int | None = None) -> None:
        self._values[stage] = monotonic_ns() if timestamp_ns is None else timestamp_ns

    def mark_first(self, stage: RequestStage) -> None:
        if not self._values[stage]:
            self.mark(stage)

    def snapshot(self) -> tuple[int, ...]:
        return tuple(self._values)


def relative_stage_attributes(values: tuple[int, ...]) -> dict[str, float]:
    admitted = values[RequestStage.ADMITTED]
    if not admitted:
        return {}
    return {
        f"vllm.request.{stage.name.lower()}_from_admit_ms": (
            (values[stage] - admitted) / 1_000_000
        )
        for stage in RequestStage
        if values[stage]
    }
