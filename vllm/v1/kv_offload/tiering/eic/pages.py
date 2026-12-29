# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete, single-copy mixed pages shared between compatible EIC v5 producers."""

import hashlib
import json
from dataclasses import dataclass

import regex as re

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.mixed_page import (
    PAYLOAD_BYTES,
)
from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadingConfig


@dataclass(frozen=True, slots=True)
class DirectPages:
    prefix: str
    group_id: int
    payload_bytes: int

    @classmethod
    def from_config(
        cls,
        config: OffloadingConfig,
        domain: str,
        model_digest: str,
        layout_digest: str,
        checksum_mode: str = "none",
    ) -> "DirectPages":
        if not re.fullmatch(r"[a-z0-9-]{1,48}", domain) or not all(
            re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in (model_digest, layout_digest)
        ):
            raise ValueError("EIC requires a bounded domain and model/layout digests")
        if not (
            config.replicated_layout
            and not config.canonical_layout
            and config.mixed_indexer_group_id is not None
            and config.cache.blocks_per_chunk == 1
            and config.cache.tokens_per_hash == 64
            and len(config.groups) == 1
            and config.groups[0].tokens_per_block == 128
            and config.worker_kv_bytes_per_block == PAYLOAD_BYTES
            and checksum_mode == "none"
        ):
            raise ValueError("EIC v5 requires a certified unchecksummed mixed PCP page")
        (group,) = config.groups
        # The v5 namespace uses default JSON separators and the configured
        # layer order, not the aligned host stride or a worker's device pointers.
        identity = (
            model_digest,
            layout_digest,
            checksum_mode,
            config.model.dtype,
            config.cache.tokens_per_hash,
            ((group.group_id, group.layer_names, ((0, PAYLOAD_BYTES),)),),
            "dsv41-mxfp4-128x64-v1",
        )
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return cls(f"v5:{domain}:{digest}:", group.group_id, PAYLOAD_BYTES)

    def key(self, key: OffloadKey) -> str:
        if len(key) <= 4 or get_offload_group_idx(key) != self.group_id:
            raise ValueError("Expected a complete EIC main-group key")
        return self.prefix + get_offload_block_hash(key).hex()

    def slot(self, data: memoryview, stride: int, chunk: int) -> memoryview:
        """Return only the wire payload from a flat byte view of the host region."""
        if not (self.payload_bytes <= stride and 0 <= chunk < len(data) // stride):
            raise ValueError("EIC page exceeds the primary region")
        begin = int(chunk) * stride
        return data[begin : begin + self.payload_bytes]
