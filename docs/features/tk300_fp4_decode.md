# TK300 FP4 Decode

`VLLM_TK300_FP4_DECODE=1` enables a low-tail-latency Decode profile for DeepSeek V4.1 Flash 1017. The default is off. Use `tools/tk300_decode/deploy/launch.py` on both Decode hosts with the matching Humming patch, FlashInfer SM120 headers and DeepEP v2 PCIe Magic runtime. Keep this flag unset on Prefill.

## Supported configuration

The reference configuration uses two nodes with 16 TK300 GPUs each, TP4, DP8, SP4, EP32, the V2 model runner and one API process. The external router can address 32 ingress slots. Each slot maps to one of eight DP groups. For ordinary non-resumable generation the API uses the selected group as a preference among the least-loaded engines. This changes explicit-rank routing semantics.

The launcher includes a dry run for each role. See `tools/tk300_decode/deploy/README.md` for dependency checks, the example configuration, launch commands, calibration and rollback.

## Compute and memory

- Humming INDEXED runs the main model's routed W13 and W2 projections with MXFP4 weights and activations. Magic carries packed W13 activations and a group-128 INT8 expert return. DSpark keeps its own expert precision and uses a separate INT8 draft projection.
- The main model has 384 logical experts and 416 physical slots per layer. The draft has 128 logical experts and 160 slots. The two placements calibrate separately. The optional second calibration requires a drained system and a coordinated trigger on both hosts.
- DSpark proposes up to four tokens and budgets optional verification rows from request progress. The target model samples with its original LM head. Bounded top-k graphs require an upper bound covering all scheduled positions. Longer requests retain the general graph.
- The H16 dual-cache sparse MLA kernel partitions work for compatible SM120 graphs with 111 to 165 query rows. Unsupported shapes use the FlashInfer path. TP4 peers agree on the lossless BF16 transfer format before graph capture.
- The fixed-weight embedding cache adds about 0.925 GiB per GPU. The device token table adds about 180 MiB at 45 slots and a context limit of 1,048,576 tokens. Check KV capacity after capture. Disable this profile for live weight updates.

## Verification

Start with ordinary Prefill-to-Decode traffic. Confirm KV transfer and the expected kernel and communication markers on all ranks. Check answer quality on representative requests because activation and return quantization can change model output. Measure the request-weighted mean and the latency tail separately. For throughput per Decode GPU, divide actual generated tokens by elapsed time and then by 32. Include the drain interval and keep warm-cache measurements separate from end-to-end traffic.
