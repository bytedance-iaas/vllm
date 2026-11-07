#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage the retained native sources inside a complete FlashInfer package."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New Python import directory"
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    manifest = json.loads((source / "sources.json").read_text())
    version = importlib.metadata.version("flashinfer-python")
    if version != manifest["flashinfer_version"]:
        raise RuntimeError(
            f"Expected FlashInfer {manifest['flashinfer_version']}, found {version}"
        )
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or spec.origin is None or not spec.submodule_search_locations:
        raise RuntimeError("Install the complete flashinfer-python package first")
    installed = Path(spec.origin).parent
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    for relative, digest in manifest["files"].items():
        body = (source / "sm120_dsa_indexer" / relative).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise RuntimeError(f"Retained source changed: {relative}")

    def ignore(directory: str, names: list[str]) -> set[str]:
        excluded = {"__pycache__"}
        if Path(directory) == installed / "experimental":
            excluded.add("sm120_dsa_indexer")
        return excluded.intersection(names)

    # Reuse installed binaries, headers and siblings. A partial top-level
    # flashinfer directory would hide the installed package's JIT utilities.
    shutil.copytree(
        installed,
        args.output / "flashinfer",
        symlinks=True,
        copy_function=os.symlink,
        ignore=ignore,
    )
    destination = args.output / "flashinfer/experimental"
    if destination.is_symlink():
        raise RuntimeError("The installed experimental directory must be a directory")
    for relative in manifest["files"]:
        src = source / "sm120_dsa_indexer" / relative
        dst = destination / "sm120_dsa_indexer" / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
