# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verified, private SM120 DEP32 assets for vLLM humming-mega-moe."""

import hashlib
import json
import sys
from pathlib import Path


def asset_dir() -> Path:
    """Return the installed bundle path without loading CUDA."""
    return Path(__file__).resolve().parent / "assets"


def verify(*, check_abi: bool = True) -> dict:
    """Check the binary bundle and, optionally, its serving ABI."""
    root = asset_dir()
    manifest = json.loads((root / "service-build.json").read_text())
    for name, digest in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"Invalid humming-mega-moe asset: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"humming-mega-moe asset hash mismatch: {name}")
    if check_abi:
        import platform

        import torch

        if (
            sys.version_info[:2] != (3, 12)
            or sys.platform != "linux"
            or platform.machine() != "x86_64"
        ):
            raise RuntimeError("This wheel requires CPython 3.12 on Linux x86_64")
        if manifest["abi"] != {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        }:
            raise RuntimeError("humming-mega-moe Torch/CUDA ABI mismatch")
    return manifest
