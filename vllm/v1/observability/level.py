# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup observability capabilities and an optional runtime level control."""

import mmap
import os
import stat
from enum import IntEnum


class ObsLevel(IntEnum):
    OFF = 0
    L0_EDGE = 1
    L1_STEP = 2
    L2_STAGE = 3
    L3_CANARY = 4


def read_level(*, ingress: bool = False) -> ObsLevel | None:
    """Read the explicit level, falling back to legacy policy when unset."""
    variables = ("DSV41_OBS_LEVEL", "VLLM_OBS_LEVEL")
    if not ingress:
        variables = variables[::-1]
    for variable in variables:
        if (value := os.environ.get(variable)) is not None:
            try:
                return ObsLevel[value.upper()]
            except KeyError as exc:
                valid = ", ".join(level.name.lower() for level in ObsLevel)
                raise ValueError(f"{variable} must be one of {valid}") from exc
    return None


ENGINE_LEVEL = read_level()


def open_runtime_control(path: str, capability: ObsLevel | None) -> mmap.mmap:
    if capability != ObsLevel.L2_STAGE:
        raise ValueError("DSV41_OBS_CONTROL_FILE requires l2_stage startup capability")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != 1:
            raise ValueError("Observability control must be a one-byte regular file")
        mode = mmap.mmap(fd, 1, access=mmap.ACCESS_READ)
        if not ObsLevel.L0_EDGE <= mode[0] <= ObsLevel.L2_STAGE:
            mode.close()
            raise ValueError("Observability control must start at level 1, 2, or 3")
        return mode
    finally:
        os.close(fd)


_control_path = os.getenv("DSV41_OBS_CONTROL_FILE")
_runtime_control = (
    open_runtime_control(_control_path, ENGINE_LEVEL) if _control_path else None
)
RUNTIME_SWITCHABLE = _runtime_control is not None


def runtime_allows(minimum: ObsLevel) -> bool:
    """Gate a recorder that was provisioned by the startup capability."""
    if _runtime_control is None:
        return True
    active = _runtime_control[0]
    return minimum <= active <= ObsLevel.L2_STAGE


def runtime_details() -> bool:
    return runtime_allows(ObsLevel.L1_STEP)


def edge_counters() -> bool:
    return ENGINE_LEVEL is not None and ENGINE_LEVEL >= ObsLevel.L0_EDGE


def detailed_transfers() -> bool:
    return ENGINE_LEVEL is None or ENGINE_LEVEL >= ObsLevel.L1_STEP


def legacy_trace_enabled(legacy: bool, *, ingress: bool = False) -> bool:
    level = read_level(ingress=True) if ingress else ENGINE_LEVEL
    return legacy if level is None else level == ObsLevel.L3_CANARY
