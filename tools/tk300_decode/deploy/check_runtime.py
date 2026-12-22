# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the original Decode runtime to the measured dependency versions."""

import json
import platform
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

import regex as re


def identity():
    def digest(p):
        d = sha256()
        with p.open("rb") as h:
            for data in iter(lambda: h.read(1024 * 1024), b""):
                d.update(data)
        return d.hexdigest()

    data = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        versions={},
        modules={},
    )
    for name in ["vllm", "torch", "triton", "humming-kernels", "deep-ep"]:
        try:
            v = version(name)
        except PackageNotFoundError:
            continue
        if re.fullmatch("[A-Za-z0-9+._-]{1,90}", v):
            data["versions"][name] = v
    for name in ["humming", "deep_ep", "deep_ep_magic_C"]:
        module = find_spec(name)
        if module is None or module.origin is None:
            continue
        p = Path(module.origin)
        if module.submodule_search_locations is None:
            data["modules"][name] = dict(bytes=p.stat().st_size, sha256=digest(p))
        else:
            root = p.parent
            files = sorted(
                f
                for f in root.rglob("*")
                if f.is_file()
                and not f.is_symlink()
                and f.suffix in (".py", ".cu", ".cuh", ".h", ".hpp", ".so")
            )
            h = sha256()
            for f in files:
                h.update(
                    f.relative_to(root).as_posix().encode("utf-8")
                    + b"\0"
                    + digest(f).encode("ascii")
                    + b"\n"
                )
            data["modules"][name] = dict(files=len(files), tree_sha256=h.hexdigest())
    import shutil
    import subprocess

    if shutil.which("nvcc"):
        compiler = subprocess.check_output(["nvcc", "--version"], timeout=20)
        data["modules"]["cuda_compiler_banner"] = {
            "sha256": sha256(compiler).hexdigest()
        }
    flash = find_spec("flashinfer")
    if flash is not None and flash.origin:
        root = Path(flash.origin).parent / "data" / "include" / "flashinfer"
        for name in [
            "pcie_ipc_common.cuh",
            "pcie_ipc_reduce_scatter.cuh",
            "pcie_ipc_all_gather.cuh",
        ]:
            path = root / "comm" / name
            if path.is_file():
                data["modules"][name] = {
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                }
        mla = root / "attention" / "sparse_mla_sm120"
        files = sorted(x for x in mla.rglob("*") if x.is_file() and not x.is_symlink())
        if files:
            h = sha256()
            for f in files:
                h.update(
                    f.relative_to(mla).as_posix().encode("utf-8")
                    + b"\0"
                    + digest(f).encode("ascii")
                    + b"\n"
                )
            data["modules"]["sparse_mla_sm120"] = {
                "files": len(files),
                "tree_sha256": h.hexdigest(),
            }
    return data


def verify(path):
    ref = json.loads(path.read_bytes())
    actual = identity()
    errors = []
    for group in ("python", "machine"):
        if ref[group] != actual[group]:
            errors.append(group)
    for k in ("versions", "modules"):
        for name, val in ref[k].items():
            if actual[k].get(name) != val:
                errors.append(k + "/" + name)
    if errors:
        raise SystemExit(
            "Different from measured base environment: " + ", ".join(errors)
        )
    print("Base versions, Humming, DeepEP, Magic and CUDA inputs match.")


if __name__ == "__main__":
    verify(Path(__file__).with_name("runtime.json"))
