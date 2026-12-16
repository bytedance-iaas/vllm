# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest

from vllm.v1.observability import level
from vllm.v1.observability.level import ObsLevel


def test_existing_observers_read_live_level_and_reject_out_of_range(tmp_path, monkeypatch):
    path = tmp_path / "control"
    path.write_bytes(bytes([ObsLevel.L0_EDGE]))
    with (
        level.open_runtime_control(str(path), ObsLevel.L2_STAGE) as reader,
        level.open_runtime_control(str(path), ObsLevel.L2_STAGE) as peer,
        path.open("r+b", buffering=0) as writer,
    ):
        monkeypatch.setattr(level, "_runtime_control", reader)
        assert not level.runtime_details()
        for active, details, stages in (
            (ObsLevel.L1_STEP, True, False),
            (ObsLevel.L2_STAGE, True, True),
            (ObsLevel.L0_EDGE, False, False),
            (ObsLevel.L3_CANARY, False, False),
        ):
            assert os.pwrite(writer.fileno(), bytes([active]), 0) == 1
            assert peer[0] == active
            assert level.runtime_details() is details
            assert level.runtime_allows(ObsLevel.L2_STAGE) is stages


@pytest.mark.parametrize("capability", (None, ObsLevel.OFF, ObsLevel.L0_EDGE, ObsLevel.L1_STEP))
def test_runtime_control_never_starts_without_l2_capability(tmp_path, capability):
    path = tmp_path / "control"
    path.write_bytes(bytes([ObsLevel.L0_EDGE]))
    with pytest.raises(ValueError, match="requires l2_stage"):
        level.open_runtime_control(str(path), capability)
