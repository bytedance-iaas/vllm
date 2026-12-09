# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Package a verified native0 DEP32 build as a platform-specific asset wheel."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pybase64 as base64
import regex as re
from build import sha256, source_revision

ASSETS = {
    "w13/fused.cubin",
    "w2/kernel.cubin",
    "layout/r35_layout.cubin",
    "partial/partial_int8_r35.cubin",
    "native/deep_ep_magic_C.so",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--version", default="0.1.0+dep32.sm120.torch214.cu130.af062e3efb"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:\+[a-z0-9.]+)?", args.version):
        raise ValueError("Use a PEP440 release version with an optional local suffix")
    root = Path(__file__).resolve().parent
    assets = args.assets.resolve()
    build = json.loads((assets / "service-build.json").read_text())
    provenance = json.loads((root / "provenance.json").read_text())
    for name, digest in provenance["source_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Pinned source hash mismatch: {name}")
    if build["source_revision"] != source_revision(provenance["source_sha256"]):
        raise ValueError("The assets do not match the pinned source closure")
    geometry = (
        build["world_size"],
        build["num_logical_experts"],
        build["num_physical_experts"],
        build["num_redundant_experts"],
        build["num_local_experts"],
        build["native_sidecar"],
    )
    if geometry != (32, 384, 416, 32, 13, 0):
        raise ValueError("This wheel packages only native0 DEP32/13-slot assets")
    if build["abi"] != {"torch": "2.14.0+cu130", "cuda": "13.0"}:
        raise ValueError("A new ABI needs an explicitly updated wheel platform/version")
    if set(build["sha256"]) != ASSETS:
        raise ValueError("The bundle must contain exactly the five required binaries")
    files = {}
    for name in sorted(ASSETS):
        path = (assets / name).resolve()
        if not path.is_relative_to(assets) or sha256(path) != build["sha256"][name]:
            raise ValueError(f"Asset SHA256 mismatch: {name}")
        files["humming_mega_moe/assets/" + name] = path.read_bytes()
    files["humming_mega_moe/assets/service-build.json"] = (
        assets / "service-build.json"
    ).read_bytes()
    files["humming_mega_moe/__init__.py"] = (
        root / "wheel_package/__init__.py"
    ).read_bytes()
    files["humming_mega_moe/provenance.json"] = (root / "provenance.json").read_bytes()
    info = f"humming_mega_moe-{args.version}.dist-info"
    files[info + "/METADATA"] = (
        "Metadata-Version: 2.4\nName: humming-mega-moe\n"
        f"Version: {args.version}\n"
        "Summary: Private native0 SM120 DEP32 assets for vLLM\n"
        "Requires-Python: ==3.12.*\n"
        "Requires-Dist: torch==2.14.0+cu130\n"
        "License-Expression: Apache-2.0\n"
        "License-File: LICENSE\n\n"
        "Requires the pinned vLLM integration, Humming, stock DeepEP PCIe adapter, "
        "NCCL and CUDA driver from the validated serving image. "
        "Only the private assets are distributed by this wheel.\n"
    ).encode()
    files[info + "/licenses/LICENSE"] = (root.parents[2] / "LICENSE").read_bytes()
    files[info + "/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: humming-mega-moe.build_wheel\n"
        b"Root-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n"
    )
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        writer.writerow((name, "sha256=" + digest.rstrip(b"=").decode(), len(data)))
    writer.writerow((info + "/RECORD", "", ""))
    files[info + "/RECORD"] = record.getvalue().encode()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (
        f"humming_mega_moe-{args.version}-cp312-cp312-linux_x86_64.whl"
    )
    with zipfile.ZipFile(
        target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as wheel:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 9, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            wheel.writestr(entry, data)
    print(json.dumps({"wheel": str(target.resolve()), "sha256": sha256(target)}))


if __name__ == "__main__":
    main()
