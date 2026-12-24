# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.tiering.eic.pages import DirectPages


def mixed_config():
    config = make_offloading_config(
        groups=(OffloadingGroupConfig(128, ("layer.b", "layer.a"), 3),),
        tokens_per_hash=64,
        replicated_layout=True,
        world_size=8,
        tp_size=1,
        pcp_size=8,
        worker_kv_bytes_per_block=113920,
    )
    return replace(
        config,
        mixed_indexer_group_id=1,
        model=replace(config.model, dtype="nvfp4_ds_mla"),
    )


def test_v5_object_key_matches_format_vector():
    cfg = mixed_config()
    pages = DirectPages.from_config(cfg, "test", "1" * 64, "2" * 64)
    digest = "e90e3c0d1e0e18a6272990ddc44e2cc6b6f9f3110ec059ec5046a506a585d73b"
    key = make_offload_key(b"\x01\xff", 3)
    assert pages.key(key) == f"v5:test:{digest}:01ff"
    assert (
        DirectPages.from_config(
            replace(cfg, engine_id="other"), "test", "1" * 64, "2" * 64
        )
        == pages
    )
    with pytest.raises(ValueError, match="main-group key"):
        pages.key(make_offload_key(b"\x01\xff", 1))


@pytest.mark.parametrize(
    "change",
    [
        dict(replicated_layout=False),
        dict(mixed_indexer_group_id=None),
        dict(worker_kv_bytes_per_block=114688),
    ],
)
def test_v5_rejects_non_portable_layout(change):
    with pytest.raises(ValueError, match="certified"):
        DirectPages.from_config(
            replace(mixed_config(), **change), "test", "1" * 64, "2" * 64
        )


def test_v5_slot_excludes_padding_and_adjacent_pages():
    pages = DirectPages.from_config(mixed_config(), "test", "1" * 64, "2" * 64)
    stride = 114688
    host = memoryview(bytearray([255]) * (2 * stride))
    payload = bytes(i % 255 for i in range(113920))
    pages.slot(host, stride, 1)[:] = payload
    assert bytes(host) == bytes([255]) * stride + payload + bytes([255]) * 768
    for row in (-1, 2):
        with pytest.raises(ValueError, match="exceeds"):
            pages.slot(host, stride, row)
