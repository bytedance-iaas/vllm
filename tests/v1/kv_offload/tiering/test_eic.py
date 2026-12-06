# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.tiering.eic import _is_certified_direct_page_group


def test_direct_page_accepts_any_single_certified_group() -> None:
    assert _is_certified_direct_page_group({4}, {4})
    assert _is_certified_direct_page_group({8}, {8})


def test_direct_page_rejects_ambiguous_or_uncertified_groups() -> None:
    assert not _is_certified_direct_page_group(set(), set())
    assert not _is_certified_direct_page_group({4, 8}, {4, 8})
    assert not _is_certified_direct_page_group({8}, set())
    assert not _is_certified_direct_page_group({8}, {4})
