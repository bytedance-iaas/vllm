# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm import envs
from vllm.device_allocator import alloc_conf
from vllm.platforms import current_platform
from vllm.platforms.interface import PlatformEnum

pytestmark = pytest.mark.cpu_test

ES = alloc_conf.EXPANDABLE_SEGMENTS
FLAG = "VLLM_RUNTIME_EXPANDABLE_SEGMENTS"


@pytest.mark.parametrize(
    "environ,expected",
    [
        ({}, False),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:True"}, True),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:true"}, True),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:1"}, True),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:False"}, False),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, True),
        # ROCm users set this one; it was previously not looked at.
        ({"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}, True),
        (
            {"PYTORCH_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:True"},
            True,
        ),
        ({"PYTORCH_ALLOC_CONF": "max_split_size_mb:512"}, False),
        ({"PYTORCH_ALLOC_CONF": "not_expandable_segments_really:True"}, False),
        ({"PYTORCH_ALLOC_CONF": ""}, False),
        # torch's precedence: the accelerator-agnostic variable wins.
        (
            {
                "PYTORCH_ALLOC_CONF": "expandable_segments:False",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
            False,
        ),
    ],
)
def test_expandable_segments_from_env(environ, expected):
    assert alloc_conf.expandable_segments_enabled_from_env(environ) is expected


@pytest.mark.parametrize(
    "conf,key,expected",
    [
        ("", ES, False),
        ("expandable_segments:True", ES, True),
        ("expandable_segments:TRUE", ES, True),
        ("expandable_segments:1", ES, True),
        ("expandable_segments:0", ES, False),
        (" expandable_segments : True ", ES, True),
        ("max_split_size_mb:512", ES, False),
        ("max_split_size_mb:512", "max_split_size_mb", False),
        ("garbage_collection_threshold:0.9", ES, False),
    ],
)
def test_conf_flag_enabled(conf, key, expected):
    assert alloc_conf.conf_flag_enabled(conf, key) is expected


@pytest.mark.parametrize(
    "conf,enabled,expected",
    [
        ("", False, "expandable_segments:False"),
        ("expandable_segments:True", False, "expandable_segments:False"),
        ("expandable_segments:False", True, "expandable_segments:True"),
        (
            "max_split_size_mb:512,expandable_segments:True",
            False,
            "max_split_size_mb:512,expandable_segments:False",
        ),
        (
            "garbage_collection_threshold:0.9,max_split_size_mb:512",
            False,
            (
                "garbage_collection_threshold:0.9,max_split_size_mb:512,"
                "expandable_segments:False"
            ),
        ),
    ],
)
def test_with_conf_flag_preserves_other_fields(conf, enabled, expected):
    assert alloc_conf.with_conf_flag(conf, ES, enabled) == expected


def test_with_conf_flag_round_trips():
    """The regression this guards: torch resets every option absent from the
    string it is handed, so a one-field write drops the rest permanently."""
    conf = (
        "max_split_size_mb:512,expandable_segments:True,"
        "garbage_collection_threshold:0.9"
    )
    off = alloc_conf.with_conf_flag(conf, ES, False)
    assert "max_split_size_mb:512" in off
    assert "garbage_collection_threshold:0.9" in off
    assert alloc_conf.with_conf_flag(off, ES, True) == conf


def test_alloc_conf_from_env_precedence():
    assert (
        alloc_conf.alloc_conf_from_env(
            {
                "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:256",
                "PYTORCH_HIP_ALLOC_CONF": "max_split_size_mb:128",
            }
        )
        == "max_split_size_mb:256"
    )
    assert alloc_conf.alloc_conf_from_env({}) == ""


def test_current_alloc_conf_prefers_live_state(monkeypatch):
    monkeypatch.setattr(alloc_conf, "live_alloc_conf", lambda: "max_split_size_mb:64")
    monkeypatch.setattr(alloc_conf, "alloc_conf_from_env", lambda: "stale:True")
    assert alloc_conf.current_alloc_conf() == "max_split_size_mb:64"

    monkeypatch.setattr(alloc_conf, "live_alloc_conf", lambda: None)
    assert alloc_conf.current_alloc_conf() == "stale:True"


def test_expandable_segments_enabled_returns_none_when_unreadable(monkeypatch):
    """'cannot read' must stay distinct from 'disabled'."""

    class _NoSnapshot:
        @staticmethod
        def _snapshot():
            raise RuntimeError("no allocator here")

    monkeypatch.setattr(alloc_conf.torch.cuda, "memory", _NoSnapshot)
    assert alloc_conf.expandable_segments_enabled() is None


def test_non_expandable_allocations(monkeypatch):
    conf = "max_split_size_mb:512,expandable_segments:True"
    writes: list[str] = []
    monkeypatch.setattr(
        alloc_conf, "current_alloc_conf", lambda: writes[-1] if writes else conf
    )
    monkeypatch.setattr(alloc_conf, "set_alloc_conf", writes.append)
    with pytest.raises(RuntimeError), alloc_conf.non_expandable_allocations():
        assert writes == ["max_split_size_mb:512,expandable_segments:False"]
        with alloc_conf.non_expandable_allocations():  # already off: no-op
            pass
        raise RuntimeError("capture failed")
    assert writes == ["max_split_size_mb:512,expandable_segments:False", conf]


@pytest.mark.parametrize("raw,expected", [(None, False), ("0", False), ("1", True)])
def test_runtime_segments_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, raw)
    assert envs.environment_variables[FLAG]() is expected


@pytest.mark.parametrize(
    "enabled,platform,backend,switch",
    [
        (False, PlatformEnum.CUDA, "native", False),
        (True, PlatformEnum.CPU, "native", False),
        (True, PlatformEnum.CUDA, "cudaMallocAsync", False),
        (True, PlatformEnum.CUDA, "native", True),
        (True, PlatformEnum.ROCM, "native", True),
    ],
)
def test_runtime_segments_after_warmup(monkeypatch, enabled, platform, backend, switch):
    from vllm.v1.worker.gpu.eplb_utils import EPLBController
    from vllm.v1.worker.gpu_worker import Worker
    from vllm.v1.worker.worker_base import CompilationTimes

    events = []
    times = CompilationTimes(1.0, 2.0, 32768)

    class Runner:
        eplb = EPLBController(None, torch.device("cpu"))

    class WarmupWorker(Worker):
        def __init__(self):
            self.model_runner = Runner()

        def _compile_or_warm_up_model(self):
            assert self.model_runner.eplb.suppressed
            events.append("warmup")
            return times

    settings = {"PYTORCH_ALLOC_CONF": "max_split_size_mb:512"}

    def set_settings(conf):
        events.append(conf)
        settings["expandable_segments"] = True

    monkeypatch.setattr(envs, FLAG, enabled)
    monkeypatch.setattr(current_platform, "_enum", platform)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(
        torch.cuda.memory, "_snapshot", lambda: {"allocator_settings": settings}
    )
    monkeypatch.setattr(
        torch._C, "_accelerator_setAllocatorSettings", set_settings, raising=False
    )
    worker = WarmupWorker()
    assert worker.compile_or_warm_up_model() is times
    assert not worker.model_runner.eplb.suppressed
    expected = ["warmup"]
    if switch:
        expected.extend(["empty", "max_split_size_mb:512,expandable_segments:True"])
    assert events == expected
