# TK300 FP4 Decode

For Volcengine Kubernetes Engine, see the [VKE Decode guide](vke/README.md). The two-Pod StatefulSet pairs with the DP8 producer and router in [PR #195](https://github.com/bytedance-iaas/vllm/pull/195). The commands below cover direct host launches and preparation of the Decode image.

This is the low-tail-latency Decode profile for DeepSeek V4.1 Flash 1017. It uses two 16-GPU nodes with TP4, DP8, SP4 and EP32. Keep the existing Prefill producer and Mooncake router. Run the launcher once per host using the same configuration and the same source revision.

The branch starts at `af062e3efb2547d69e723173109c17858b250f47`. The vLLM changes are in the source tree. Remove any earlier Decode overlays from the launch environment. The launcher enables `VLLM_TK300_FP4_DECODE=1` in the child process. It does not change the environment for Prefill.

## Prepare an isolated runtime on each host

Start with the matching TK300 Decode image. Keep the existing RDMA, GPU peer access, Mooncake, FlashInfer PCIe IPC and DeepEP v2 Magic support. The measured environment used SM120 devices with 110 SMs, Python 3.12, PyTorch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0, Humming kernels 0.1.19 and a local DeepEP 2.0 build with `deep_ep_magic_C`. The image also needs CUDA 13.0 with nvcc, a host C++ compiler, matching FlashInfer headers, an executable private temporary directory and enough shared memory for all local workers.

Run the following in a **new** copy of the Decode environment from the repository root. Set `PY` to its absolute Python executable and `DEPS` to a new absolute directory outside this repository. Run the fingerprint check before replacing the original packages. A mismatch means that the installation differs from the measured image. Inspect it before comparing performance.

```bash
set -euo pipefail
umask 077
DEPLOY="$PWD/tools/tk300_decode/deploy"
"$PY" "$DEPLOY/check_runtime.py"
SOURCE=$("$PY" -P -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("humming").origin).parent)')
mkdir "$DEPS"
cp -a "$SOURCE" "$DEPS/humming"
patch --batch --forward --fuzz=0 -d "$DEPS" -p1 -i "$DEPLOY/../patches/humming.patch"
export PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}"
```

Install this vLLM checkout in that environment using the matching build toolchain and native extensions. A source build with the existing build dependencies can use `uv pip install --python "$PY" --no-build-isolation --no-deps -e .`. Use the same installation on both nodes. The five additional CUDA sources ship with the package and compile on the host during initialization. They require no edits to installed FlashInfer headers. The launcher checks the Humming module digest and the presence of the vLLM profile and CUDA sources.

## Configure and preview

Copy [config.example.json](config.example.json) to `config.json`. Replace the documentation addresses, model path, model alias, interfaces, HCA names and GPU indices or UUIDs. Each node accepts a `model_path` override. Keep the two nodes on a trusted private network. Match the head API port to the existing router. Reserve the listed control ports and the same 96 consecutive ports starting at `mc_rpc_start` on both hosts. Keep real configs and log files private.

```bash
cd "$DEPLOY"
cp -n config.example.json config.json
# Edit config.json before launch.
"$PY" launch.py decode-head --config config.json --dry-run
"$PY" launch.py decode-worker --config config.json --dry-run
```

A dry run prints the argument vector and explicit environment overrides without probing GPUs. The head serves DP ranks 0 through 3, and the headless worker starts at DP rank 4. Each host uses four ranks of four GPUs. The external router can keep sending slots 0 through 31. The Decode API maps these to DP8 and uses them to break ties between least-loaded groups for ordinary single-client generation.

## Launch, calibrate and check

Drain both previous Decode nodes before switching. Use a new private, host-local `TRACE` directory name visible to every rank on that host. Start the two commands in separate terminals without waiting for the first process to become ready. Each command runs on its corresponding host.

```bash
"$PY" launch.py decode-head --config config.json --trace-dir "$TRACE" > head.log 2>&1
"$PY" launch.py decode-worker --config config.json --trace-dir "$TRACE" > worker.log 2>&1
```

EPLB calibrates the target and draft separately and freezes their assignments. The measured profile used one additional 160-step calibration with representative traffic. Wait for the first calibration to finish, stop admissions and drain both nodes. On **both** hosts, create `"$TRACE/placements.log.arm"` before admitting any more traffic. Never arm a single host independently. Resume warmup and check for `placements.log.balance` and `placements.log.draft.balance` on the primary rank. Drain again before measuring. Omitting `--trace-dir` disables placement logging and the optional second calibration.

Use complete startup logs through the first warmup from one launch. Make both files available locally and run the read-only check.

```bash
"$PY" check_load.py --head head.log --worker worker.log
```

Check all 26 markers on each of the 32 EP ranks. A missing or duplicate marker needs investigation. The checker confirms initialization, while the actual mix of fallback paths depends on the requests. Test normal KV transfers, output quality, errors and per-request latency before admitting traffic. The profile includes lossy quantization and assumes static weights. Restart all Decode workers after a weight change.

## Roll back

Pause admissions and drain both nodes. Restore the previous vLLM and Humming environments, commands and port assignments together, then check both hosts, the router and a normal KV transfer. Keep the original installation intact until verification is complete. Do not replace a single rank or patch a running worker.
