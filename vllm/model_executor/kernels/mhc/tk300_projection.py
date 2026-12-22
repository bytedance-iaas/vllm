# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 row-shared FP32 projection for graph-captured mHC."""

from collections.abc import Callable
from typing import Literal

import torch

# The compiler inputs are static. Keep only the in-process handle after startup.

_HC_PROJECT_HANDLE: tuple[Callable, object] | Literal[False] | None = None
_HC_PROJECT_SEEN = False


def _hc_project_build():
    import ctypes
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="mhc-rows-sm120-") as root:
        cu, so = Path(root) / "rows.cu", Path(root) / "rows.so"
        cu.write_bytes(Path(__file__).with_suffix(".cu").read_bytes())
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "--ftz=true",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--shared",
                "-Xcompiler=-fPIC",
                "-Xcompiler=-fvisibility=hidden",
                "-Xcompiler=-fvisibility-inlines-hidden",
                "--cudart=shared",
                str(cu),
                "-o",
                str(so),
            ],
            timeout=90,
            check=True,
            capture_output=True,
        )
        lib = ctypes.CDLL(str(so))
        fn = lib.run_hc
        fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 9
        fn.restype = ctypes.c_int
        return fn, lib


def _hc_project_maybe(args, kwargs, warming):
    global _HC_PROJECT_HANDLE, _HC_PROJECT_SEEN
    # Invoked only for the FP32 row-shared kernel, after its original
    # SM, dimension and reduction-split checks. Compile outside capture.
    if _HC_PROJECT_HANDLE is None:
        if not warming and torch.cuda.is_current_stream_capturing():
            return False
        try:
            _HC_PROJECT_HANDLE = _hc_project_build()
        except Exception as exc:
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "SM120 mHC unavailable (%s)", type(exc).__name__
            )
            _HC_PROJECT_HANDLE = False
    if (
        not _HC_PROJECT_HANDLE
        or warming
        or torch.compiler.is_compiling()
        or not torch.cuda.is_current_stream_capturing()
        or len(args) != 11
        or args[8:] != (4, 5120, 24)
        or kwargs != dict(n_thr=128, tile_n=8, tile_m=3, parts=8, inverse=0)
    ):
        return False
    t = args[:8]
    m = t[1].size(0)
    if (
        m < 16
        or m > 48
        or not t[1].is_cuda
        or t[1].device.index != torch.accelerator.current_device_index()
    ):
        return False
    shapes = (
        (m, 4, 4),
        (m, 4, 5120),
        (m, 4),
        (m, 5120),
        (24, 4, 5120),
        (8, m, 24),
        (8, m),
        (m, 4, 5120),
    )
    for i, x in enumerate(t):
        dtype = torch.bfloat16 if i in (1, 3, 7) else torch.float32
        if (
            x.device != t[1].device
            or x.shape != shapes[i]
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            return False
    fn, lib = _HC_PROJECT_HANDLE
    # Three rows per block fit the smaller grid in two waves up to 27
    # rows. Four rows reduce redundant weight reads on larger batches.
    rc = fn(
        int(m > 27),
        m,
        *(x.data_ptr() for x in t),
        torch.cuda.current_stream(t[1].device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f"SM120 mHC launch status {rc}")
    if not _HC_PROJECT_SEEN:
        from vllm.logger import init_logger

        init_logger(__name__).info("SM120 mHC FP32 row projection active")
        _HC_PROJECT_SEEN = True
    return True
