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

## Runtime

See [the serving guide](../../../docs/serving/expert_parallel_deployment.md#humming-mega-moe)
for opt-in flags, supported geometry and fallback behavior. Building assets
alone does not enable the implementation. Validate fresh graph capture,
changing routes, padded/empty inputs and real model outputs before using a
new compiler, dependency version or topology.
