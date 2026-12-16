# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build humming-mega-moe DEP32/13-slot assets from the pinned source closure."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_revision(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    parser.add_argument("--combine-dtype", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--verify-source-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    record = json.loads((root / "provenance.json").read_text())
    layout = "layout/r35_layout"
    partial = "partial/partial_int8_r35"
    if args.combine_dtype == "bf16":
        del record["source_sha256"][f"sources/{layout}.cu"]
        del record["source_sha256"][f"sources/{partial}.cu"]
        record["source_sha256"].update(record["bf16_source_sha256"])
        record["layout_variant"] = "warp-v3"
        record["partial_variant"] = "bf16-vector"
        layout = "layout/dep32_layout"
        partial = "partial/partial_bf16"
    for name, digest in record["source_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"humming-mega-moe source hash mismatch: {name}")
    revision = source_revision(record["source_sha256"])
    if args.verify_source_only:
        print(f"humming-mega-moe source verified: {revision}")
        return

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("humming-mega-moe assets must be built on an SM120 GPU")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory to avoid mixing builds")
    commands = []

    def run(command: list[str]) -> None:
        commands.append(command)
        print(json.dumps(command), flush=True)
        subprocess.run(command, cwd=output, check=True)

    default_flags = [
        "-std=c++17",
        "-O3",
        "-cubin",
        "-gencode=arch=compute_120a,code=sm_120a",
        "-Xptxas=-v",
    ]
    templates = (
        "w13/fused",
        "w2/kernel",
        layout,
        partial,
    )
    for template in templates:
        destination = output / (template + ".cubin")
        destination.parent.mkdir(parents=True, exist_ok=True)
        flags = record["flags"].get(template, default_flags).copy()
        if template.startswith(("w13/", "w2/")):
            if args.combine_dtype == "bf16":
                flags.extend(["-DHUMMING_BALANCED_TILES", "-I" + str(root / "sources")])
            flags.append(
                "-I" + str(root / "sources" / Path(template).parent / "include")
            )
        run(
            [
                args.nvcc,
                str(root / "sources" / (template + ".cu")),
                "-o",
                str(destination),
                *flags,
            ]
        )
    native = output / "native"
    native.mkdir()
    run(
        [
            sys.executable,
            str(root / "setup_native.py"),
            *(["--split-receive"] if args.combine_dtype == "bf16" else []),
            "build_ext",
            "--build-temp",
            str(output / "build/native"),
            "--build-lib",
            str(native),
        ]
    )
    libraries = list(native.glob("deep_ep_magic_C*.so"))
    if len(libraries) != 1:
        raise RuntimeError(f"Expected exactly one native0 extension: {libraries}")
    shutil.move(libraries[0], native / "deep_ep_magic_C.so")
    paths = [template + ".cubin" for template in templates]
    paths.append("native/deep_ep_magic_C.so")
    build = {
        key: record[key]
        for key in (
            "schema_version",
            "variant",
            "world_size",
            "num_logical_experts",
            "num_physical_experts",
            "num_redundant_experts",
            "num_local_experts",
            "layout_variant",
            "partial_variant",
            "native_sidecar",
        )
    }
    build.update(
        source_revision=revision,
        sha256={name: sha256(output / name) for name in paths},
        abi={"torch": str(torch.__version__), "cuda": torch.version.cuda},
        nvcc_version=subprocess.check_output([args.nvcc, "--version"], text=True),
        commands=commands,
        status="Built from pinned sources; run validation before serving",
    )
    (output / "service-build.json").write_text(json.dumps(build, indent=2) + "\n")
    print(json.dumps(build["sha256"], indent=2), flush=True)


if __name__ == "__main__":
    main()
