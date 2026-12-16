# ByteIAAS Decode optimizations

These optimizations extend the upstream vLLM Decode paths. Each path retains
its supported model, hardware and input checks and uses the upstream fallback
when those checks do not match.

## Bounded streaming prompt initialization

The fast incremental detokenizer initializes ByteLevel streams with a
UTF-8-safe suffix of 4–32 prompt tokens. This bounds the prompt work performed
when the first generated token reaches the stream, including for long prompts.

Short prompts retain their complete context. Other decoder types, unsafe or
empty decoded suffixes, and decoder errors also retain the complete prompt.
Special-token handling and the generated text follow the existing DecodeStream
behavior. This optimization requires no additional setting.

## Asynchronous long-prefix detokenization

With `VLLM_USE_FASTOKENS=1`, AsyncLLM runs the first text-emitting update on the
renderer executor when the detokenizer retains at least 4096 prompt tokens.
The GIL-releasing fastokens backend lets the event loop continue
handling cancellation and new requests while that update runs. Outputs retain
their order, weight-version offsets, stop checks and token/logprob trimming.
An aborted or replaced request cannot publish the worker's result. The entire
buffered batch retains its original request identities, and EOF cannot erase
the cleanup required for a terminated streaming session. Worker streams are
independent; skipped special tokens keep the long-prefix path eligible.

`VLLM_V1_DETOKENIZER_ASYNC_MIN_PROMPT_TOKENS` controls the retained-prefix
threshold. Set it to `0` to offload every eligible first update, or a negative
value to disable offload. Bounded ByteLevel prefixes normally use the inline
path. Native tokenizers, pooling outputs and request-rejection errors use their
existing paths.

## Draft model capture metadata

Fully causal DFlash and DSpark draft graphs prepare attention through the
model's `ModelState` hook, matching model-specific metadata preparation during
execution. Drafters with noncausal attention retain the per-group capture
builder. Existing graph-context preparation and metadata-update capture remain
in effect. This change requires no additional setting.

## DSpark context trailing windows

With `--swa-bounded-replay`, a DSpark drafter whose attention groups all use
the same positive sliding window projects and stores only each request's
trailing scheduled context rows. This avoids computing KV for rows the draft
cannot read. Mixed or non-windowed draft attention retains all context rows.
Trimmed batches store context eagerly and suppress duplicate graph KV writes;
ordinary Decode keeps the existing FULL graph path.

## Adaptive verification after DP synchronization

Set `VLLM_ADAPTIVE_VERIFICATION_POST_DP_REFILL=1` to refill omitted, already
scheduled draft tokens inside the FULL graph selected after DP synchronization.
The path checks the graph's request, query and token capacities and the
sampler's logits capacity. It skips batches with any prefill rank, eager or
non-FULL execution, PCP, multiple microbatches or changed local token counts.
The setting defaults to disabled and does not introduce a batch-specific
target-row calibration.

## Shared Decode global top-k mappings

Set `VLLM_DSV41_REUSE_DECODE_GLOBAL_TOPK=1` to let DSv4.1 FlashMLA consumer
layers reuse an index source's Decode remap for the same KV source and
compression ratio. The source refreshes its entries on each forward, including
graph warmups that reuse metadata. The setting defaults to `0`; other values
are rejected. Prefill and the upstream PCP metadata paths remain unchanged.

## Native Decode dependencies

Build the Docker image with `--build-arg BYTEIAAS_DECODE_NATIVE=1` to enable
the release-pinned SM90 DeepGEMM source. Both csrc build branches use the same
reconstructed commit through `DEEPGEMM_SRC_DIR`. The source lock checks the
patch digest, final commit/tree and CUTLASS/DeepJIT gitlinks. The vendored
`native-manifest.json` records the build's Torch/CUDA/C++ ABI and binary hashes;
the package version remains independent of Git identity. Release builds keep
Torch 2.14 and Humming 0.1.19. The default build keeps the upstream native pin.

For a local native build, run `tools/byteiaas/prepare_native_source.py` with
the checked-in source lock and a new source directory, then export that
directory as `DEEPGEMM_SRC_DIR`. External-first DeepGEMM import remains in
effect; the SM90 runtime checks the capabilities of the selected module.

## SM90 MegaMoE experts

On Hopper, `--moe-backend deep_gemm_mega_moe` runs DSv4.1-Flash routed FP4
experts with FP8 group128 activations and FP32 scales. It requires expert
parallelism, positive hidden and intermediate dimensions divisible by 128,
intermediate size at most 4096, and the ByteIAAS native APIs on the selected
DeepGEMM module. Other MegaMoE weight formats retain their SM100 checks.

Checkpoint shards load directly into contiguous GS32 packed scales and
eight-row gate/up interleaving. `DG_SM90_FP4_USE_RS=0` (default) chooses SS;
`1` chooses RS. Set it before importing DeepGEMM: the shard packer and kernel
share that immutable choice. Reload and EPLB keep the registered parameter
storage. Hopper uses GateLinear routing at every batch size and computes the
shared MLP separately once.

SM90 prepares distinct Decode, next-boundary and full scheduler capacity
buffers after loading, before profiling or graph capture. The selected
native alignment determines the physical capacities (1920 for the bundled
source). Reload reuses those buffers. Each forward chooses the smallest
prepared buffer covering the DP-wide padded count in local sequence-parallel
rows; eager batches use CPU DP metadata and FULL graphs use their uniform
padded shape. No capacity allocation occurs in a captured forward.

## Selected H20 Humming dense projections

Set `VLLM_DSV41_DECODE_HUMMING_DENSE=1` to enable ordered Humming dense
execution for selected DSv4.1 projections. The path requires H20 (excluding
H200), TP1, no bias, BF16 activations, contiguous MXFP8 weights and finite
group32 scales shared across each group of 32 output channels.

Target rows are 96/104/108/112; draft rows are 80/88/90/96. Selected target
attention and shared-expert projections also accept 64/256/384 replay rows.
Eligibility uses the exact model prefix and input shape; it does not inspect
Prefill metadata. All other inputs retain the selected upstream linear kernel.
Humming runs inside the normal linear/format dispatch, preserving adapters.

Weights are transformed and every selected native variant is prepared before
graph capture. Reload copies into the existing helper buffers. Humming 0.1.19
retains native ordered Stream-K and projection-specific tuning but exposes no
legacy three-slice cap; the migrated path does not claim identical slice counts
or revalidated historical performance. The setting defaults to disabled.

## Selected SM90 Triton dense projections

Set `VLLM_DSV41_DECODE_DENSE_TRITON=1` to retain checkpoint-layout MXFP8
weights for the target fused WQA/WKV and shared-expert gate/up and down
projections. Eligibility requires SM90, TP1, no bias, BF16 and finite group32
scales. Supported rows are 24/32/40/48/56/64/72/80/96/128; other inputs use
the upstream kernel. Humming takes precedence whenever it supports the input.

Shared gate/up projection and clamped SwiGLU fuse only for the bare
`MergedColumnParallelLinear`, limit 10, alpha 1 and beta 0. Adapter and other
wrapped linears keep their forward call. The fused path preserves BF16 GEMM
and SiLU rounding boundaries. Retained weights are independent of fallback
repacking, and reload updates existing buffers. The setting defaults to disabled.

## Routed and shared SM90 expert overlap

Set `VLLM_DSV41_MEGAMOE_SHARED_OVERLAP=1`,
`VLLM_DSV41_TARGET_MEGAMOE_NUM_SMS=72` or `76`, and
`VLLM_DSV41_DECODE_DENSE_TRITON=1` to overlap unfused shared experts with
SM90 native routed experts on DP8/TP1/EP8 without sequence parallelism.
The target geometry is hidden 5120, intermediate 2304, 384 experts and top-k 6;
draft layers retain the serial path. Local padded rows must be 48/56/64 and
match all DP counts. Other batches retain the serial expert call.

`VLLM_DSV4_MEGAMOE_NUM_SMS` optionally sets a generic SM90 routed budget.
Both budgets default to zero; overlap defaults to disabled. Startup requires
EP-wide agreement, even nonzero budgets within every rank's SM count and a
native API exposing `num_sms`. A generic budget cannot enable overlap.

Persistent streams and events use the upstream parallel-execution helper.
FULL capture retains its event dependencies; breakable capture runs the two
callables sequentially. Each expert path runs once, preserving padded rows,
MegaMoE capacity selection and downstream padding behavior.

## DSA candidate masking by live context

Candidate flags clear only each row's live block range and its packed-column
sentinel. Candidate masking uses a fixed eight-program grid per row and walks
only the causal range. The shared ROCm caller uses the same row ends. Consumers
continue to read only their row bounds; upstream length-aware block scoring,
DeepSelect and NaN handling are preserved. This requires no additional setting.

## Mixed Decode and resumed replay graphs

Set `VLLM_DSV41_MIXED_REPLAY_GRAPH=1` to let DSv4.1 batches mixing Decode and
resumed Prefill replay use dedicated segmented replay graphs under
`FULL_DECODE_ONLY`. Enable decoder replay graphs and breakable capture, with
TP/PP/PCP/DCP all equal to 1, LoRA disabled and token IDs available. Startup
rejects unsupported combinations; the default is disabled.

Ranks agree on eligibility, the largest padded replay batch and captured
segments before forcing replay. A missing segment on any rank keeps eager
execution. Ordinary Decode keeps its FULL graphs, and upstream PCP replay and
warmup behavior remain in effect. The path does not require an encoder-only
producer; it runs on resumed replay batches created by the Decode consumer.

## Direct Mooncake awaited receives

Direct Mooncake distinguishes remote KV loads from notification-only pulls.
Only requests parked for a remote load report receive completion or failure to
the scheduler. An awaited empty load can fail by request ID, and peer results
settle before reporting completion. Unexpected receive completion for a live
request is ignored without freeing its KV. This requires no new setting and
retains the release lease, sticky-failure and aborted-load handling.

## SWA replay boundary retention

Generated bounded-replay cache specs retain one extra token so a partial
cache hit cannot retire the block holding the first replay token. The scheduler
preserves non-block-aligned external hits when all active replay layers retain
that boundary. Legacy cache configs still round unsafe hits to whole blocks;
loads restoring the complete window keep the upstream no-replay behavior.
