# humming-mega-moe on SM120

This directory contains the source closure for humming-mega-moe (the retained
DEP32 R35 implementation): Humming W13 with fused SiLU/clamp/FP8 activation,
StreamK W2, warp-v2 layout, loop-v2 INT8 partial reduction and the private
DeepEP Magic native0 extension. The default build targets 416 physical
experts (384 logical plus 32 redundant), 13 slots per rank and two LSA16
hosts. The runtime also accepts the previously validated DEP16 and DEP32
12-slot bundles; this builder produces the DEP32 13-slot bundle.

The optional BF16 bundle builds specialized W13, W2 and native0 kernels.
Its warp-v3 layout computes expert offsets with a parallel prefix sum and
only initializes padding within the consumed M16 blocks. The partial kernel
visits local routes in top-k order, accumulates in FP32, and writes eight
BF16 elements per vector. The launch covers the average top-k fan-out.
Blocks loop over additional received rows up to the full per-rank capacity,
including when all source ranks send to one owner. The grid does not depend
on a particular batch size or routing distribution.

W13 and W2 assign complete K reductions to individual thread blocks. For
more than two waves of work, they adjust the stride from the GPU's padded
tile count, retaining at least three quarters of the launch width. Both
GEMMs use 128 columns and 128 threads per block. W13 computes 64 gate and
64 up channels per block and keeps the original group size of 32 for
activation scales. A different reduction order can change rounding.

On graphs with at least eight source rows, the new BF16 bundle submits
dispatch asynchronously. The compute stream reads packed W13 weights into
L2 while the communication stream exchanges activations. The prefetch
budget grows with the row count, up to 60 MiB. When the mean route count
fits one M16 tile per local expert, the kernel reads the first K panels of
several experts. For larger loads it reads a contiguous prefix. This choice
uses the padded source row count and model geometry, without inspecting
device-side routing data. Layout waits for dispatch before consuming the
received tensors. The earlier BF16 bundle retains synchronous dispatch.

For timing, isolate the weight storage of each variant and rotate through
different weight addresses. Clear persisting L2 state between variants.
An INT8 graph can leave the beginning of a shared W13 tensor resident in
L2 even when the next graph has no persisting access window.

Dispatch and combine share each peer's received rows across up to four
blocks, subject to the cooperative grid's residency limit. One block per
peer publishes the receive range with the current dispatch sequence.
The BF16 reduction assigns independent column ranges to five blocks per
token while preserving the FP32 accumulation order within each column.

`provenance.json` pins every imported source file and records the original
binary hashes and compile flags. The sources retain their upstream headers.
They are excluded from automatic formatting because changing these snapshots
invalidates the source pins. Runtime and build code use the normal repository
checks. The adapter also accepts the previously pinned Release7 INT8 bundle.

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
# Optional BF16 transport for DEP32 with 13 slots per rank.
.venv/bin/python tools/ep_kernels/humming-mega-moe/build.py \
  --combine-dtype bf16 --output "$BF16_ASSETS"
```

`EP_NCCL_ROOT_DIR` can select the NCCL package root (`include/` and `lib/`).
`--nvcc` selects the CUDA compiler. `MAX_JOBS=2` bounds native compilation
parallelism. The build never installs or replaces `deep_ep_magic_C`.

Each output contains four cubins, `native/deep_ep_magic_C.so` and
`service-build.json`. Native intermediate files are under `build/native`.
The manifest records source revision, compile commands, compiler version,
Torch/CUDA ABI and output SHA256 values. Copy the five binaries and manifest
together to every rank. A different Torch/CUDA ABI requires a new build.

The native source includes historical code behind compile-time switches;
the builder explicitly sets `EP_MAGIC_NATIVE_SIDECAR=0`. Only native0
Dispatch/Combine is used by humming-mega-moe.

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

For BF16 validation add `--bf16-reference` to the first command and use
the original DEP32 13-slot loop-v2 assets. The reference sends the original
kernel's BF16 diagnostic output through native0 before INT8 compression.
In the second command use `--assets "$BF16_ASSETS"` with the current
adapter. Both runs cover 1, 8, 32, 40, 48, 64 and 96 rows. Use new output
directories for both commands. Exact comparison here applies to the synthetic
fixtures. For real checkpoints measure floating-point error against an
independent weighted-expert reference.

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
