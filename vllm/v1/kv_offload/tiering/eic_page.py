# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Layout and cascade selection for complete EIC pages."""

from collections.abc import Callable, Collection

from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)

EicPageChunks = dict[int, tuple[OffloadKey, int]]


class EicPageLayout:
    def __init__(self, group_ranges: dict[int, tuple[tuple[int, int], ...]]) -> None:
        self.groups = tuple(sorted(group_ranges))
        if not self.groups:
            raise ValueError("EIC page must contain at least one group")
        self.offsets: dict[int, tuple[int, int]] = {}
        offset = 0
        for group in self.groups:
            size = sum(end - start for start, end in group_ranges[group])
            if size <= 0:
                raise ValueError("EIC page group must have a nonempty payload")
            self.offsets[group] = (offset, offset + size)
            offset += size
        self.payload_bytes = offset

    def cascade_keys(
        self,
        written: Collection[OffloadKey],
        is_ready: Callable[[OffloadKey], bool],
    ) -> list[OffloadKey]:
        """Plan whole pages, including siblings already resident in Host L2."""
        known_ready = set(written)
        hashes = dict.fromkeys(get_offload_block_hash(key) for key in written)
        result: list[OffloadKey] = []
        for token_hash in hashes:
            keys = [make_offload_key(token_hash, group) for group in self.groups]
            if all(key in known_ready or is_ready(key) for key in keys):
                result.extend(keys)
        return result

    def partition(
        self, keys: list[OffloadKey], chunk_ids: list[int]
    ) -> dict[bytes, dict[int, tuple[OffloadKey, int]]]:
        pages: dict[bytes, dict[int, tuple[OffloadKey, int]]] = {}
        for key, chunk_id in zip(keys, chunk_ids, strict=True):
            group = get_offload_group_idx(key)
            page = pages.setdefault(get_offload_block_hash(key), {})
            if group not in self.offsets or group in page:
                raise ValueError("Invalid EIC page group in transfer job")
            page[group] = (key, chunk_id)
        return pages
