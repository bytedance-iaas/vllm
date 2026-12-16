# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build DeepGEMM's TORCH_LIBRARY extension and copy vendored artifacts.

DeepGEMM now registers ops via TORCH_LIBRARY into ``deep_gemm._C_extension``
(abi3) and exposes the legacy API through ``deep_gemm/_C.py``. This driver
delegates to DeepGEMM's ``setup.py build_ext --inplace`` and copies the shim
plus extension into the cmake output directory.

Usage: python build_deepgemm_C.py <DEEPGEMM_SRC_DIR> <OUTPUT_DIR>
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

if len(sys.argv) != 3:
    sys.exit(f"usage: {sys.argv[0]} <SRC> <OUT>")

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
_pkg = src / "deep_gemm"
out.mkdir(parents=True, exist_ok=True)

if not (_pkg / "_C.py").is_file():
    sys.exit(
        f"DeepGEMM source at {src} is missing deep_gemm/_C.py; "
        "expected TORCH_LIBRARY migration layout"
    )

# Avoid DeepGEMM's clean-git assertion when vendoring a local dirty tree.
env = os.environ.copy()
env.pop("DG_SKIP_CUDA_BUILD", None)
env["DG_USE_LOCAL_VERSION"] = "0"
source_lock = src / ".byteiaas-source-lock.json"
provenance = json.loads(source_lock.read_text()) if source_lock.is_file() else {}
if provenance and not provenance["submodules_initialized"]:
    sys.exit("Native source was prepared for tree verification only")
if provenance:
    for expression, expected in (
        ("HEAD", provenance["source_commit"]),
        ("HEAD^{tree}", provenance["source_tree"]),
    ):
        actual = subprocess.check_output(
            ["git", "rev-parse", expression], cwd=src, text=True
        ).strip()
        if actual != expected:
            sys.exit(f"Native source provenance mismatch: {expression}")
    subprocess.check_call(["git", "diff", "--exit-code", "HEAD"], cwd=src)

print(f"[build_deepgemm_C] building in {src} with {sys.executable}", flush=True)
# CMake decides when to rebuild; setuptools would only check python_api.cpp.
subprocess.check_call(
    [sys.executable, "setup.py", "build_ext", "--inplace", "--force"],
    cwd=src,
    env=env,
)

shim = _pkg / "_C.py"
shutil.copy2(shim, out / shim.name)

so = _pkg / "_C_extension.abi3.so"
if not so.is_file():
    sys.exit(f"DeepGEMM build did not produce {so}")
for stale in out.glob("_C_extension*.so"):
    stale.unlink()
shutil.copy2(so, out / so.name)
manifest = {
    "format_version": 1,
    "source": provenance,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cxx11_abi": torch.compiled_with_cxx11_abi(),
    "artifacts": {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in (shim.name, so.name)
    },
}
(out / "native-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"[build_deepgemm_C] installed {so.name} -> {out}", flush=True)
