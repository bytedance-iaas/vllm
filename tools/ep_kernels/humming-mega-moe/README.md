# humming-mega-moe on SM120

This directory contains the source closure for humming-mega-moe (the retained
DEP32 R35 implementation): Humming W13 with fused SiLU/clamp/FP8 activation,
StreamK W2, warp-v2 layout, loop-v2 INT8 partial reduction and the private
DeepEP Magic native0 extension. The default build targets 416 physical
experts (384 logical plus 32 redundant), 13 slots per rank and two LSA16
hosts. The runtime also accepts the previously validated DEP16 and DEP32
12-slot bundles; this builder produces the DEP32 13-slot bundle.

`provenance.json` pins every imported source file and records the original
binary hashes and compile flags. The sources retain their upstream headers.
They are excluded from automatic formatting because changing these snapshots
invalidates the source pins. Runtime and build code use the normal repository
checks. Frozen source filenames, CUDA symbols and binary manifest keys retain
their historical R35 labels so existing bundles remain reproducible.

## Build

Use the serving environment with Python 3.12, Torch, Humming, CUDA driver
bindings, CUDA 13 with `sm_120a` support, and NCCL device headers/library.
Stock DeepEP must include the PR821 PCIe adapter and
`get_physical_domain_size`. Its installation remains independent of this component.

```bash
uv venv --system-site-packages --python 3.12 .venv
# Check the closure without CUDA or Torch.
.venv/bin/python tools/ep_kernels/humming-mega-moe/build.py \
  --verify-source-only --output /unused
# Use a new, empty directory under the task/session artifact root.
.venv/bin/python tools/ep_kernels/humming-mega-moe/build.py --output "$MEGA_MOE_ASSET_DIR"
```

`EP_NCCL_ROOT_DIR` can select the NCCL package root (`include/` and `lib/`).
`--nvcc` selects the CUDA compiler. `MAX_JOBS=2` bounds native compilation
parallelism. The build never installs or replaces `deep_ep_magic_C`.

The output contains four cubins, `native/deep_ep_magic_C.so` and
`service-build.json`. Native intermediate files are under `build/native`.
The manifest records source revision, compile commands, compiler version,
Torch/CUDA ABI and output SHA256 values. Copy the five binaries and manifest
together to every rank. A different Torch/CUDA ABI requires a new build.

The native source includes historical code behind compile-time switches;
the builder explicitly sets `EP_MAGIC_NATIVE_SIDECAR=0`. Only native0
Dispatch/Combine is used by humming-mega-moe.

## Standalone wheel

Package a validated build without recompiling or replacing stock DeepEP:

```bash
.venv/bin/python tools/ep_kernels/humming-mega-moe/build_wheel.py \
  --assets "$MEGA_MOE_ASSET_DIR" --output "$MEGA_MOE_WHEEL_DIR"
uv pip install --python .venv/bin/python --no-deps \
  "$MEGA_MOE_WHEEL_DIR"/humming_mega_moe-*.whl
export TK300_HUMMING_MEGA_MOE_ASSETS=$(
  .venv/bin/python -c 'from humming_mega_moe import asset_dir; print(asset_dir())'
)
.venv/bin/python -c 'from humming_mega_moe import verify; verify()'
```

The wheel targets CPython 3.12 on Linux x86_64, Torch `2.14.0+cu130`,
CUDA 13 and SM120. It contains four cubins, private native0, the original
build manifest, source provenance and license. `build_wheel.py` checks source,
geometry, ABI and all binary hashes before packaging. `verify()` checks the
installed bundle and ABI without allocating CUDA tensors. This is an asset
wheel; the pinned vLLM hooks, Humming, stock DeepEP and NCCL still come from
the serving image. Changing the ABI requires rebuilding and updating the
wheel target. Use the `asset_dir()` path with the existing opt-in flags.

## Runtime

See [the serving guide](../../../docs/serving/expert_parallel_deployment.md#humming-mega-moe)
for opt-in flags, supported geometry and fallback behavior. Building assets
alone does not enable the implementation. Validate fresh graph capture,
changing routes, padded/empty inputs and real model outputs before using a
new compiler, dependency version or topology.

## Validate a rebuild

`validate.py` runs complete routed calls on DEP32 with distinct expert scales
and signs, repeated destination ranks, changing routes, empty ranks and
padding. It checks four row counts (1/32/64/96), eager execution, repeated
40-layer graph replay and the W13/W2 graph inventory. It does not measure
service capacity or replace a real-weight serving smoke test.

Run both hosts concurrently, with `NODE_RANK=0/1`, the same `MASTER_ADDR`,
and the validated NCCL/DeepEP topology environment:

```bash
# Produce the independent frozen reference on each host.
.venv/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=16 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29776 \
  tools/ep_kernels/humming-mega-moe/validate.py \
  --assets "$RETAINED_ASSETS" --adapter "$RETAINED_ADAPTER" \
  --output "$MEGA_MOE_RESULTS/reference"
# Compare the rebuild exactly, using this repository's runtime adapter.
.venv/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=16 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29777 \
  tools/ep_kernels/humming-mega-moe/validate.py \
  --assets "$MEGA_MOE_ASSET_DIR" \
  --adapter vllm/model_executor/layers/fused_moe/humming_mega_moe.py \
  --expected "$MEGA_MOE_RESULTS/reference" --output "$MEGA_MOE_RESULTS/rebuilt"
```

Each host stores only its local rank results. Success requires all 32 JSON
receipts with `passed: true` and exact comparison for every eager/graph case.
Keep reference and output directories under the task/session artifact root.

`validate_admission.py` uses real vLLM group coordinators and graph managers
to check uniform fallback on 32 ranks. It covers disabled settings, one rank
opting in, invalid source capacity, canonical disable overriding the legacy
alias and legacy opt-in. These cases reject before weight loading or native0
creation. The test reads the local model configuration and requires the serving
Python dependencies, uses CPU/Gloo collectives and avoids CUDA graph pools or
device allocations. Run it before starting the real-weight serving test.

```bash
.venv/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=16 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29787 \
  tools/ep_kernels/humming-mega-moe/validate_admission.py \
  --model "$MODEL_PATH" \
  --adapter vllm/model_executor/layers/fused_moe/humming_mega_moe.py \
  --output "$MEGA_MOE_RESULTS/admission"
```
