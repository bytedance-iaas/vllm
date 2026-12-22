# TK300 DeepSeek V4.1 Flash 1017

For Volcengine Kubernetes Engine, follow the [VKE Prefill and router guide](vke/README.md). It pairs this DP8 producer with the separate TP4/DP8 FP4 Decode service from [PR #198](https://github.com/bytedance-iaas/vllm/pull/198). The host commands below include the earlier TP1/DP32 consumer. Use only one Decode implementation in a deployment.

Run one DP8 Prefill and the router on one host, with two 16-GPU Decode nodes sharing DP32. Use a trusted private network. The router listens on loopback by default and has no authentication.

## Prepare the runtimes

- Prefill uses this vLLM checkout, `numactl`, CUDA 13.0, Python 3.12, PyTorch 2.14.0+cu130, the vLLM 0.33.0 DeepGEMM headers, FlashInfer 0.7.2.post1 and DeepEP 2.0.0+local. Keep compatible vLLM native extensions and the `deep_ep` Python package installed.
- Decode uses the existing TK300 Humming runtime with `deep_ep_magic_C` on both nodes. The Prefill library `deep_ep_magic_lsa_C` is separate. The launcher does not install the Decode runtime or weights.
- Both sides need Mooncake RDMA and NVIDIA peer memory. The tested shared memory allocations were 256 GiB for Prefill and 360 GiB per Decode node. The router uses FastAPI, HTTPX and Uvicorn.

For a fresh Prefill build, set `DEEPEP_SRC` and `FI_SRC` to clean checkouts at `cd63ec7f79b27192675700b5ede4c30b8c41f783` and `beabf5004585b03da60e927bbb803acbaa62fe36` respectively. Run from the repository root in a matching build environment.

```bash
set -euo pipefail
TK="$PWD/tools/tk300_prefill"
LIB=/opt/prefill-lsa
git -C "$FI_SRC" apply --check "$TK/patches/flashinfer.patch"
bash "$TK/native/compile.sh" "$DEEPEP_SRC" "$LIB"
bash "$TK/kernels/compile.sh" "$LIB"
bash "$TK/gather/build.sh"
install -m 755 "$TK/gather/gather5120.so" "$LIB/"
git -C "$FI_SRC" apply "$TK/patches/flashinfer.patch"
```

Install the patched FlashInfer Python package and headers in the Prefill environment. Use a fresh `FLASHINFER_WORKSPACE_BASE` for JIT compilation. The scripts apply the DeepEP, grouped GEMM and MLA patches to temporary copies. This launcher replaces the need for `launcher.patch` and `router.patch`.

## Configure and launch

Copy [config.example.json](config.example.json) to `config.json` beside it. Replace the example IPs, interfaces, RDMA device names, GPU indices or UUIDs, Prefill NUMA node and paths. Each node can override `model_path`. Use the same configuration on all hosts. Keep the Prefill GPUs and HCAs on the configured NUMA node. The Prefill API uses loopback, while Decode must reach the advertised Prefill IP for Mooncake bootstrap and KV transfers.

Run each command in the corresponding virtual environment from this directory. Set `PY` to its absolute Python executable. Preview any role with `--dry-run`. Start the Decode pair in separate terminals without waiting for the head to become ready. Skip both Decode commands when reusing an existing compatible DP32 service.

```bash
"$PY" launch.py prefill --config config.json --dry-run

# Decode host 1 and host 2, respectively
"$PY" launch.py decode-head --config config.json
"$PY" launch.py decode-worker --config config.json

# Prefill host, two separate processes
"$PY" launch.py prefill --config config.json
"$PY" launch.py router --config config.json
```

Check `curl -fsS http://127.0.0.1:30020/health` and `curl -fsS http://127.0.0.1:30020/runtime-info` on the Prefill host. Health requires both engines and eight consistent producer registrations. The router accepts `/v1/completions` and `/v1/chat/completions` with `n=1`. Each response identifies the selected ranks in `X-Prefill-DP-Rank` and `X-Decode-DP-Rank`.

The 4096-token eager Prefill uses MXFP4 for its local indexer and exports FP8 pages to Decode. Keep the shared Decode indexer at its FP8 default. Both roles use `fp8_ds_mla` for the main KV cache.
