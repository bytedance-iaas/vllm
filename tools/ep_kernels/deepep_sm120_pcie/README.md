# DeepEP v2 SM120 PCIe kernels

This builds the PCIe Magic implementation from DeepEP PR #821 as a separate
extension, while retaining the ElasticBuffer-based DeepEP v2 package used by
vLLM v0.33.0. The pinned upstream revision is
cd63ec7f79b27192675700b5ede4c30b8c41f783. The native kernel code remains in that
checkout. [Upstream implementation](https://github.com/deepseek-ai/DeepEP/pull/821)

Set DEEPEP_PCIE_SOURCE_DIR to the pinned checkout and EP_MAGIC_BUILD_DIR to a
build directory in the execution host's existing task session.

~~~bash
DEEPEP_PCIE_SOURCE_DIR=/path/to/DeepEP-pr821 \
uv run --no-project --python .venv/bin/python python \
  tools/ep_kernels/deepep_sm120_pcie/setup.py build_ext \
  --build-lib "$EP_MAGIC_BUILD_DIR/lib" \
  --build-temp "$EP_MAGIC_BUILD_DIR/objects"

PYTHONPATH="$EP_MAGIC_BUILD_DIR/lib:$PYTHONPATH" \
uv run --no-project --python .venv/bin/python python -m torch.distributed.run \\\n  --standalone --nproc-per-node 8 \
  tools/ep_kernels/deepep_sm120_pcie/validate.py
~~~

Run with the same Torch, NCCL and CUDA runtime used by the serving container.
The build defaults to SM120 and supports CPU-only compilation. CUDA/NCCL
headers and a CUDA toolkit are required.

For serving, put the built extension on PYTHONPATH, set
VLLM_DEEPEP_V2_USE_PCIE=1 and VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=0, then select
--all2all-backend deepep_v2. NCCL GIN must be available. On the tested TK300
host NCCL_GIN_TYPE=3 was used, together with explicit RDMA device passthrough.

The adapter implements the non-expanded Decode layout used with CUDA Graphs.
The validation covers BF16, packed MXFP8 scales, an idle route rank, and
CUDA Graph capture/replay on eight GPUs.

## Humming MXFP8 Dispatch on TK300

Set `NCCL_LSA_TEAM_SIZE=8` and `TK300_HUMMING_PACK_DISPATCH=1` for the
validated LSA8 Decode path with indexed Humming and CUDA Graphs. The opt-in
moves Humming's W13 input quantization to the sending rank. Dispatch carries
E4M3 activations and the same row-major UE8M0x4 scales used by Humming, so the
receiver skips requantization. Combine continues to carry BF16.

The supported W13 shape is `(N, K) = (4608, 5120)` without padding, with
dynamic group32 quantization, no secondary scale, and no input Hadamard
transform (`None`, `0`, or `1`). Each row carries 5120 E4M3 bytes plus 40
int32 scale packs. Unsupported quantization or payload layouts raise an error
when this option is enabled. The packing gate uses the actual Humming
configuration and is no longer restricted to DEP32.

The retained native extension has SHA256
`682bed342632b5453cdcb890055853027dbff18c0e3fde012b6a4a0fc4d7eaaa`.
Use the matching artifact when staging the Helm runtime; the upstream
revision above identifies the base implementation, while the artifact hash
identifies the tested native build.

The DEP16 B64/N256 short run completed without request errors and measured
255.7463 output tok/s/GPU and 13.37075 ms whole mean TPOT. The historical
LSA4/BF16 point was 242.77594 tok/s/GPU and 13.61133 ms. This is one paired
input point with different natural outputs and speculative acceptance; it
does not establish the capacity or performance of the chart's 8D geometry.

The 2026-12-02 DEP32 follow-up used 55 frozen long-context inputs, natural
EOS, N=4B, and two P/D cache-warm rounds at >=95% token hit rate:

| Concurrency | BF16 / LSA4 tok/s/GPU | MXFP8 / LSA8 tok/s/GPU | Throughput change | TPOT change |
| --- | ---: | ---: | ---: | ---: |
| B64 | 183.19 | 187.63 | +2.42% | -2.15% |
| B128 | 283.73 | 290.40 | +2.35% | -2.58% |

Both nodes loaded the measured source hashes and the extension above; all
32 workers were healthy, with no request errors or Decode preemptions.
This comparison also changes the LSA team size and keeps Humming BMM's
interleaved output disabled. It measures the complete configuration,
not an isolated dispatch-quantization speedup or SLO capacity increase.
