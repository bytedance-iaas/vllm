# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import os
from functools import lru_cache

import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream


@lru_cache(maxsize=1)
def _load_library(path: str):
    op = ctypes.CDLL(path).gather5120
    op.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4
    op.restype = ctypes.c_int
    return op


def gather_fp4_experts(a, ids, weights, perm, expert_map, output, meta) -> bool:
    path = os.getenv("DSV41_GATHER_LIB")
    if (
        not path
        or os.getenv("DSV41_DP8_LSA") != "1"
        or os.getenv("DSV41_ENGINE_ROLE") != "prefill"
        or meta is None
        or getattr(meta, "psum_recv_per_rank", None) is None
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return False

    n = output.shape[0]
    operands = (a, ids, weights, perm, expert_map, output)
    if not (
        1024 <= n <= 16384
        and output.shape == (n, 5120)
        and a.ndim == 2
        and 0 < len(a) <= 200000
        and a.shape[1] == 5120
        and a.dtype == output.dtype == torch.bfloat16
        and a.data_ptr() % 16 == output.data_ptr() % 16 == 0
        and ids.shape == weights.shape == perm.shape == (n, 6)
        and ids.dtype == torch.int64
        and weights.dtype == torch.float32
        and perm.dtype == torch.int32
        and (
            expert_map is None
            or (expert_map.dtype == torch.int32 and expert_map.ndim == 1)
        )
        and all(
            t is None or (t.is_cuda and t.device == a.device and t.is_contiguous())
            for t in operands
        )
    ):
        return False

    # This path feeds Magic combine directly. No consumer reads padded rows.
    stream = current_stream().cuda_stream
    ptrs = [t.data_ptr() if t is not None else None for t in operands]
    if meta.local_rows is not None and all(meta.local_rows):
        from vllm.model_executor.kernels import tk300_prefill

        if tk300_prefill.eligible(a, *operands):
            # Keep the device pointers with this dispatch, even while the
            # following dispatch is using the alternate communication stream.
            rc = tk300_prefill.entry("pack", "combine_input", 9, 3)(
                stream,
                *ptrs,
                *meta.local_rows,
                len(a),
                n,
                expert_map.numel() if expert_map is not None else 0,
            )
            if rc:
                raise RuntimeError(f"gather and encoding CUDA launch error {rc}")
            meta.packed_peers = True
            return True
    rc = _load_library(path)(
        stream,
        *ptrs,
        None,
        len(a),
        n,
        expert_map.numel() if expert_map is not None else 0,
        2,
    )
    if rc:
        raise RuntimeError(f"gather5120 CUDA launch error {rc}")
    return True
