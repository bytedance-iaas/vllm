# TK300 candidate sparse indexer

The SM120 decode consumer can score the publisher's candidate blocks with
FlashInfer instead of scoring the full context. The source layer still uses the
existing publisher. Other shapes retain the original indexer.

The retained native sources are in `tools/flashinfer_sm120_dsa/sm120_dsa_indexer`.
They derive from FlashInfer [#7085](https://github.com/flashinfer-ai/flashinfer/pull/7085)
at `42af468a74861243ffe78ac36f196a06513d69ff` and
[#8740](https://github.com/flashinfer-ai/flashinfer/pull/8740)
at `54a05f8647f41e5ea16a37ca69f9ceaa3c92c731`. Their original license headers
remain intact. `sources.json` pins the adapted files by SHA256.

The local adaptation exposes compact FP32 scores, disables candidate scratch
discard, and preserves raw nonfinite scores for the stock selector. The bridge
audits the cutoff and reuses those scores with the stock persistent selector
when ties or nonfinite values require its semantics. CUDA Graph launch order
is fixed, with PDL disabled. The native JIT uses the installed FlashInfer
0.7.2.post1 APIs and a separate cache name.

## Setup

Use a Linux CUDA environment with FlashInfer 0.7.2.post1, its TVM-FFI dependency,
CUDA 12.9 or newer and an SM120 device. The validation used CUDA 13.0.
Stage a complete package with the retained overlay before starting vLLM:

```bash
# Set AGENT_SESSION to an existing task directory on this execution host.
.venv/bin/python tools/flashinfer_sm120_dsa/stage.py \
  --output "$AGENT_SESSION/scratch/flashinfer-python"
export PYTHONPATH="$AGENT_SESSION/scratch/flashinfer-python${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -c \
  'from flashinfer.experimental.sm120_dsa_indexer import dsa_indexer_det_topk_paged'
```

The output directory must be new. Staging keeps all installed FlashInfer
siblings, headers and binaries, adds the pinned experimental sources, and
leaves the installed package intact. Keep it available for the worker lifetime.
First use compiles the native JIT, so warm it before collecting measurements.

The automatic fast path requires FP8 decode, TP/DCP/PCP size one, the model's
candidate-publisher contract, persistent/auto top-k, supported head/page/block
sizes, and at most 16,384 candidate keys. Mixed prefill, FP4, unsupported layouts
and publisher calls use the original path. Without the adapted native extension,
the worker keeps using the original indexer. Availability is resolved during
model construction; stage the overlay before starting workers to enable it.

## Measured behavior

TK300 DEP32, B128/N512, frozen55 inputs, natural EOS, paired A/B/A, on top of the
Graph fixes and SWA sibling adaptation:

| Window | Output throughput | Mean TPOT |
| --- | ---: | ---: |
| Stable | +6.83% | -6.57% |
| Whole round | +5.71% | -6.99% |

The isolated GPU gate passed 40 mathematical-equivalence cases, including
CUDA Graph replay and consumer attention. All 32 Decode ranks showed the native
sequence in the service profile. This is a fixed-concurrency comparison against
the mean of A1/A2; it does not measure an SLO capacity limit. Equal-context speedup
and the live fallback-row fraction were not measured separately.

The configuration and extension-availability checks added during commit review
do not change the measured scoring kernels or launch sequence. They received
CPU construction and package-staging validation; their final source version
has not received another serving measurement.
