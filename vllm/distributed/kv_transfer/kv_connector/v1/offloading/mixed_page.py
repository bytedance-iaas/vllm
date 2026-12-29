# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One host page for the V4.1 producer's 128-token KV and two indexer blocks."""

from collections.abc import Mapping

import numpy as np
import torch

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, group_kernel_blocks
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    GPULoadStoreSpec,
)

# Field order is part of the host format (lexicographic layer names). Only
# layer 20's indexer uses two 64-token rows; all other fields use the main ID.
_FIELDS = tuple(
    (f"language_model.model.layers.{layer}.attn{suffix}", selector, size)
    for layer in (14, 2, 20, 8)
    for suffix, selectors, size in (
        ("", (0,), 36864 if layer == 20 else 18432),
        (".indexer.k_cache", (1, 2) if layer == 20 else (0,), 4352),
    )
    for selector in selectors
)
PAYLOAD_BYTES = sum(size for _, _, size in _FIELDS)


def certify_mixed_groups(main: KVCacheGroup, indexer: KVCacheGroup) -> None:
    for group, split, tokens in ((main, False, 128), (indexer, True, 64)):
        sizes = {
            name: size for name, selector, size in _FIELDS if bool(selector) == split
        }
        if (
            group.block_size != tokens
            or set(group.layer_names) != sizes.keys()
            or group.host_resident
            or not group.enable_kv_transfer
            or group.manager_cls is not FullAttentionManager
        ):
            raise ValueError("Mixed PCP page requires the full 128/64 source groups")
        for name, spec in group.kv_cache_specs.items():
            if (
                not isinstance(spec, AttentionSpec)
                or spec.dtype != torch.uint8
                or spec.unpadded_page_size_bytes != sizes[name]
            ):
                raise ValueError(f"Unexpected mixed PCP payload for {name}")


def register_mixed_page(
    caches: Mapping[str, torch.Tensor], num_blocks: int
) -> CanonicalKVCaches:
    tensors: list[CanonicalKVCacheTensor] = []
    refs = []
    for name, _, size in _FIELDS:
        raw = caches[name]
        if (
            num_blocks <= 0
            or raw.ndim < 2
            or raw.dtype != torch.uint8
            or raw.shape[0] % num_blocks
        ):
            raise ValueError(f"Unexpected mixed PCP cache view for {name}")
        # view(), not reshape(): copying here would disconnect transfers from
        # the actual model KV. Each source field must be contiguous in its row.
        view = (
            group_kernel_blocks(raw, num_blocks).view(num_blocks, -1).view(torch.int8)
        )
        if view.shape[1] != size or view.stride(1) != 1 or view.stride(0) < size:
            raise ValueError(f"Unexpected mixed PCP cache stride or payload for {name}")
        refs.append(CanonicalKVCacheRef(len(tensors), size))
        tensors.append(CanonicalKVCacheTensor(view, size))
    return CanonicalKVCaches(tensors, [refs], mixed_page=True)


def mixed_page_pointers(
    spec: GPULoadStoreSpec, caches: CanonicalKVCaches
) -> DevicePointers:
    main = spec.block_ids
    n = len(main)
    indexer = spec.indexer_block_ids
    if (
        tuple(spec.group_sizes) != (n,)
        or indexer is None
        or len(indexer) != 2 * n
        or len(caches.tensors) != len(_FIELDS)
    ):
        raise ValueError("Expected one main block and two indexer blocks per page")
    num_blocks = caches.tensors[0].tensor.shape[0]
    if any(np.any(ids <= 0) or np.any(ids >= num_blocks) for ids in (main, indexer)):
        raise ValueError("Mixed PCP transfer contains a null or out-of-range block")
    main = main.astype(np.uint64)
    indexer = indexer.astype(np.uint64)
    tables = (main, indexer[::2], indexer[1::2])
    ptrs = np.empty((len(_FIELDS), n), dtype=np.uint64)
    sizes = np.empty_like(ptrs)
    for i, ((_, selector, size), entry) in enumerate(
        zip(_FIELDS, caches.tensors, strict=True)
    ):
        view = entry.tensor
        ptrs[i] = np.uint64(view.data_ptr()) + tables[selector] * np.uint64(
            view.stride(0)
        )
        sizes[i] = size
    return DevicePointers(
        ptrs.ravel(), sizes.ravel(), (n,), (len(_FIELDS),), tuple(spec.block_indices)
    )
