# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reconstruct the release-pinned SM90 DeepGEMM source once per build."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(source: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


def prepare(
    config_path: Path,
    source: Path,
    repository: str | None = None,
    skip_submodules: bool = False,
) -> dict:
    config = json.loads(config_path.read_text())
    if config["format_version"] != 1:
        raise ValueError("Unsupported native source lock")
    patches = []
    for item in config["patches"]:
        patch = config_path.parent / item["file"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Native patch checksum mismatch: {patch}")
        patches.append(str(patch.resolve()))
    source.mkdir(parents=True, exist_ok=False)
    git(source, "init")
    git(
        source,
        "fetch",
        "--no-tags",
        "--depth",
        "1",
        repository or config["repository"],
        config["upstream_commit"],
    )
    git(source, "checkout", "--detach", "FETCH_HEAD")
    git(
        source,
        "-c",
        f"user.name={config['committer_name']}",
        "-c",
        f"user.email={config['committer_email']}",
        "am",
        "--committer-date-is-author-date",
        *patches,
    )
    if git(source, "rev-parse", "HEAD") != config["source_commit"]:
        raise ValueError("Reconstructed native commit differs from source lock")
    if git(source, "rev-parse", "HEAD^{tree}") != config["source_tree"]:
        raise ValueError("Reconstructed native tree differs from source lock")
    gitlinks = {
        line.split("\t")[1]: line.split()[2]
        for line in git(source, "ls-tree", "-r", "HEAD").splitlines()
        if line.startswith("160000 ")
    }
    if gitlinks != config["submodules"]:
        raise ValueError("Native submodule gitlinks differ from source lock")
    if not skip_submodules:
        git(source, "submodule", "update", "--init", "--recursive")
        status = git(source, "submodule", "status", "--recursive")
        if any(line.startswith(("-", "+", "U")) for line in status.splitlines()):
            raise ValueError("Native submodule checkout differs from gitlinks")
    result = {**config, "submodules_initialized": not skip_submodules}
    (source / ".byteiaas-source-lock.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--repository", help="Local mirror for reconstruction checks")
    parser.add_argument(
        "--skip-submodules",
        action="store_true",
        help="Tree verification only; this checkout cannot be built",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.config.resolve(),
                args.source.resolve(),
                args.repository,
                args.skip_submodules,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
