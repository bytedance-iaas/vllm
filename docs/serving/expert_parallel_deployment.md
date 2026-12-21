# Expert Parallel Deployment

vLLM supports Expert Parallelism (EP), which allows experts in Mixture-of-Experts (MoE) models to be deployed on separate GPUs, increasing locality, efficiency, and throughput overall.

EP is typically coupled with Data Parallelism (DP). While DP can be used independently of EP, EP is more efficient when used in conjunction with DP. You can read more about data parallelism [here](data_parallel_deployment.md).

## Prerequisites

Before using EP, you need to install the necessary dependencies. We are actively working on making this easier in the future:

1. **Install DeepEP**: Set up host environment following vLLM's guide for EP kernels [here](../../tools/ep_kernels).
2. **Install DeepGEMM library**: Follow the [official instructions](https://github.com/deepseek-ai/DeepGEMM#installation).
3. **For disaggregated serving**: Install `gdrcopy` by running the [`install_gdrcopy.sh`](../../tools/install_gdrcopy.sh) script (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/).

!!! note "NCCL version (CUDA 13+)"
    The `deepep_v2` backend requires NCCL >= 2.30.4. PyTorch ships an older
    NCCL, so you must upgrade it before building or running DeepEP. See the
    [EP kernels guide](../../tools/ep_kernels) for instructions.

### Backend Selection Guide

vLLM provides multiple communication backends for EP. Use `--all2all-backend` to select one:

| Backend | Use Case | Features | Best For |
| ------- | -------- | -------- | -------- |
| `allgather_reducescatter` | Default backend | Standard all2all using allgather/reducescatter primitives | General purpose, works with any EP+DP configuration |
| `deepep_high_throughput` | Multi-node prefill | Grouped GEMM with continuous layout, optimized for prefill | Prefill-dominated workloads, high-throughput scenarios |
| `deepep_low_latency` | Multi-node decode | CUDA graph support, masked layout, optimized for decode | Decode-dominated workloads, low-latency scenarios |
| `flashinfer_nvlink_one_sided` | MNNVL systems | FlashInfer's one-sided A2A strategy for multi-node NVLink | High-throughput workloads |
| `passthrough` | Any | Internal, not accepted on the CLI: bound automatically for MoE backends that dispatch and combine themselves, so no all-to-all runs in the framework | `--moe-backend flashinfer_moe_ep_*` (FlashInfer MoE-EP megakernels) |
| `flashinfer_nvlink_two_sided` | MNNVL systems | FlashInfer's two-sided A2A strategy for multi-node NVLink | Systems with NVLink across nodes |

## Single Node Deployment

### Configuration

Enable EP by setting the `--enable-expert-parallel` flag. The EP size is automatically calculated as:

```text
EP_SIZE = TP_SIZE × DP_SIZE
```

Where:

- `TP_SIZE`: Tensor parallel size
- `DP_SIZE`: Data parallel size
- `EP_SIZE`: Expert parallel size (computed automatically)

### Layer Behavior with EP Enabled

When EP is enabled, different layers in MoE models behave differently:

| Layer Type | Behavior | Parallelism Used |
| ---------- | -------- | ---------------- |
| **Expert (MoE) Layers** | Sharded across all EP ranks | Expert Parallel (EP) of size `TP × DP` |
| **Attention Layers** | Behavior depends on TP size | See below |

**Attention layer parallelism:**

- **When `TP = 1`**: Attention weights are **replicated** across all DP ranks (data parallelism)
- **When `TP > 1`**: Attention weights are **sharded** using tensor parallelism across TP ranks within each DP group

For example, with `TP=2, DP=4` (8 GPUs total):

- Expert layers form an EP group of size 8, with experts distributed across all GPUs
- Attention layers use TP=2 within each of the 4 DP groups

!!! note "Key Difference from Data Parallel Deployment"
    Without `--enable-expert-parallel`, MoE layers would use tensor parallelism (forming a TP group of size `TP × DP`), similar to dense models. With EP enabled, expert layers switch to expert parallelism, which can provide better efficiency and locality for MoE models.

### Example Command

The following command serves a `DeepSeek-V3-0324` model with 1-way tensor parallel, 8-way (attention) data parallel, and 8-way expert parallel. The attention weights are replicated across all GPUs, while the expert weights are split across GPUs. It will work on a H200 (or H20) node with 8 GPUs. For H100, you can try to serve a smaller model or refer to the multi-node deployment section.

```bash
# Single node EP deployment
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism across 1 GPU
    --data-parallel-size 8 \         # Data parallelism across 8 processes
    --enable-expert-parallel         # Enable expert parallelism
```

## Multi-Node Deployment

For multi-node deployment, use the DeepEP communication kernel with one of two modes (see [Backend Selection Guide](#backend-selection-guide) above).

### Deployment Steps

1. **Run one command per node** - Each node requires its own launch command
2. **Configure networking** - Ensure proper IP addresses and port configurations
3. **Set node roles** - First node handles requests, additional nodes run in headless mode

### Example: 2-Node Deployment

The following example deploys `DeepSeek-V3-0324` across 2 nodes using `deepep_low_latency` mode:

```bash
# Node 1 (Primary - handles incoming requests)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node (8 GPUs per node)
    --data-parallel-address 192.168.1.100 \  # Replace with actual IP of Node 1
    --data-parallel-rpc-port 13345 \         # RPC communication port, can be any port as long as reachable by all nodes
    --api-server-count=8                     # Number of API servers for load handling (scaling this out to # local ranks is recommended)

# Node 2 (Secondary - headless mode, no API server)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node
    --data-parallel-start-rank 8 \           # Starting rank offset for this node
    --data-parallel-address 192.168.1.100 \  # IP of primary node (Node 1)
    --data-parallel-rpc-port 13345 \         # Same RPC port as primary
    --headless                               # No API server, worker only
```

### Key Configuration Notes

- **Headless mode**: Secondary nodes run with `--headless` flag, meaning all client requests are handled by the primary node
- **Rank calculation**: `--data-parallel-start-rank` should equal the cumulative local DP size of previous nodes
- **Load scaling**: Adjust `--api-server-count` on the primary node to handle higher request loads

### Network Configuration

!!! important "InfiniBand Clusters"
    On InfiniBand networked clusters, set this environment variable to prevent initialization hangs:
    ```bash
    export GLOO_SOCKET_IFNAME=eth0
    ```
    This ensures torch distributed group discovery uses Ethernet instead of InfiniBand for initial setup.

## Expert Parallel Load Balancer (EPLB)

While MoE models are typically trained so that each expert receives a similar number of tokens, in practice the distribution of tokens across experts can be highly skewed. vLLM provides an Expert Parallel Load Balancer (EPLB) to redistribute expert mappings across EP ranks, evening the load across experts.

### Configuration

Enable EPLB with the `--enable-eplb` flag.

When enabled, vLLM collects load statistics with every forward pass and periodically rebalances expert distribution.

### Overlap for a TK300 PCP producer

The DeepSeek V4.1 full-prefill Mooncake path can overlap the shared expert
with ReduceScatter using `VLLM_DSV41_PCP_AGRS_OVERLAP_FINALIZE=1`.
This requires eager PCP8 with DP1 and the `allgather_reducescatter`
backend. When using EPLB, set `use_async` to `false` so expert movement
starts only after the communication stream has joined. LoRA and dual batch
overlap are excluded.

For grouped Humming experts with MX prequantization, also set
`VLLM_DSV41_PCP_AGRS_PIPELINE=1` to split the routed rows into two parts.
This overlaps part of AllGather and ReduceScatter with the expert GEMMs.
Use at least 16,384 batched tokens and disable NCCL symmetric memory.
Small steps with fewer than 1,024 rows per rank stay on the single-pass path.

On SM120, the PCP peer relay can also overlap its first writes with the
remaining grouped projections. For compatible wide MX tiles, the persistent
grid leaves one eighth of the SMs free, rounded up. On a 110-SM device this
gives 96 projection blocks and 40 sender blocks in five groups of eight.
Other tile shapes and Stream-K retain their existing launch settings.

For an eight-GPU SM120 PCIe node, the eager full-prefill configuration
above can use `VLLM_DSV41_PCP_AGRS_INT8_COMBINE=1` with the single-pass
path. Leave `VLLM_DSV41_PCP_AGRS_PIPELINE` off. This experimental exchange
changes numerical results. It requires pairwise CUDA peer access, PyNCCL,
grouped Humming with MX input packing, linear placement of 384 experts
(48 per rank), top-6 routing and hidden size 5120. It follows the physical
expert IDs selected by EPLB. It does not change the weights or KV format.

Each GPU sends only active contributions to the token owner, with one
FP32 scale per 128 INT8 values. The owner adds its BF16 contribution and
the remote terms in FP32. Two IPC buffers cost about 144 MiB per GPU at
16,384 batched tokens. Steps below 256 local rows and steps beyond the
buffer capacity retain the original ReduceScatter. Check memory headroom
and generation quality before using this option.
The two-part schedule can change floating-point reduction order.

On the same eager PCP8 producer, `VLLM_DSV41_PCP_PACK_SWA=1` exchanges
528-byte V4.1 sliding-window cache records instead of 1024-byte BF16 rows
when there are at least 512 padded rows per rank. The producer runs the
existing rotary embedding and cache quantization before the gather. The
gather overlaps query projection and completes before compression.

With explicit `dsv41_sm120_nvfp4_mla_backend=cake` and
`VLLM_ENABLE_DSV41_SM120_SPARSE_MLA_TUNING=1`, the 110-SM profile can
also use the CUDA 13.0 specialization for 128–2048 prefill rows. It
uses the same FlashInfer split plan as the explicit Cake backend. Other
plans and source versions retain the standard implementation.

### EPLB Parameters

Configure EPLB with the `--eplb-config` argument, which accepts a JSON string. The available keys and their descriptions are:

| Parameter | Description | Default |
| --------- | ----------- | ------- |
| `window_size` | Number of engine steps to track for rebalancing decisions | 1000 |
| `step_interval` | Frequency of rebalancing (every N engine steps) | 3000 |
| `log_balancedness` | Log balancedness metrics (avg tokens per expert ÷ max tokens per expert) | `false` |
| `num_redundant_experts` | Additional global experts per EP rank beyond equal distribution | `0` |
| `use_async` | Use non-blocking EPLB for reduced latency overhead | `true` |
| `policy` | The policy type for expert parallel load balancing | `"default"` |
| `communicator` | Backend for expert weight transfers: `"torch_nccl"`, `"torch_gloo"`, `"pynccl"`, `"nixl"`,  or `null` (auto) | `null` |

For example:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-eplb \
  --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

??? tip "Prefer individual arguments instead of JSON?"

    ```bash
    vllm serve Qwen/Qwen3-30B-A3B \
            --enable-eplb \
            --eplb-config.window_size 1000 \
            --eplb-config.step_interval 3000 \
            --eplb-config.num_redundant_experts 2 \
            --eplb-config.log_balancedness true
    ```

### Local replica balancing for prefill context parallelism

Set `--eplb-config.balance_pcp_replicas true` to split traffic among existing
replicas using the source rank's current top-k counts. The default is `false`.
Each source estimates the work that it sends to each peer without exchanging
histograms. This changes physical routing and may affect floating-point
reduction order. The placement policy, logical experts and gate weights stay
the same.

This path supports synchronous EPLB (`use_async=false`) on eight CUDA PCP
ranks with TP, DP and PP each set to one. It requires 1–32 redundant slots
and at most 512 physical slots. Elastic EP, microbatch interleaving, and
batches averaging less than one 128-row tile per slot use the existing hash.
Experts with more than eight copies also keep the hash. Compare end-to-end
performance and output quality for your workload before enabling this option.

### Expert Distribution Formula

- **Default**: Each EP rank has `NUM_TOTAL_EXPERTS ÷ NUM_EP_RANKS` experts
- **With redundancy**: Each EP rank has `(NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS` experts

### Memory Footprint Overhead

EPLB uses redundant experts that need to fit in GPU memory. This means that EPLB may not be a good fit for memory constrained environments or when KV cache space is at a premium.

This overhead equals `NUM_MOE_LAYERS * BYTES_PER_EXPERT * (NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS`.
For DeepSeekV3, this is approximately `2.4 GB` for one redundant expert per EP rank.

### Example Command

Single node deployment with EPLB enabled:

```bash
# Single node with EPLB load balancing
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism
    --data-parallel-size 8 \         # Data parallelism
    --enable-expert-parallel \       # Enable EP
    --enable-eplb \                  # Enable load balancer
    --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

For multi-node deployment, add these EPLB flags to each node's command. We recommend setting `--eplb-config '{"num_redundant_experts":32}'` to 32 in large scale use cases so the most popular experts are always available.

## Advanced Configuration

### Performance Optimization

- **DeepEP kernels**: The `high_throughput` and `low_latency` kernels are optimized for disaggregated serving and may show poor performance for mixed workloads
- **Dual Batch Overlap**: Use `--enable-dbo` to overlap all-to-all communication with compute. See [Dual Batch Overlap](../design/dbo.md) for more details.
- **Async scheduling (experimental)**: Try `--async-scheduling` to overlap scheduling with model execution.

### Troubleshooting

- **`non-zero status: 7 cannot register cq buf`**: When using Infiniband/RoCE, make sure host VM and pods show `ulimit -l` "unlimited".
- **`init failed for transport: IBGDA`**: The InfiniBand GDA kernel modules are missing. Run `tools/ep_kernels/configure_system_drivers.sh` on each GPU node and reboot. Also fixes error `NVSHMEM API called before NVSHMEM initialization has completed`.
- **NVSHMEM peer disconnect**: Usually a networking misconfiguration. If deploying via Kubernetes, verify that every pod runs with `hostNetwork: true`, `securityContext.privileged: true` to access Infiniband.

### Benchmarking

- Use simulator flags `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` and `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1` so token routing is balanced across EP ranks.

## Disaggregated Serving (Prefill/Decode Split)

For production deployments requiring strict SLA guarantees for time-to-first-token and inter-token latency, disaggregated serving allows independent scaling of prefill and decode operations.

### Architecture Overview

- **Prefill Instance**: Uses `deepep_high_throughput` backend for optimal prefill performance
- **Decode Instance**: Uses `deepep_low_latency` backend for minimal decode latency  
- **KV Cache Transfer**: Connects instances via NIXL or other KV connectors

### Setup Steps

1. **Install gdrcopy/ucx/nixl**: For maximum performance, run the [install_gdrcopy.sh](../../tools/install_gdrcopy.sh) script to install `gdrcopy` (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/). If `gdrcopy` is not installed, things will still work with a plain `pip install nixl`, just with lower performance. `nixl` and `ucx` are installed as dependencies via pip. For non-cuda platform to install nixl with non-cuda UCX build, run the [install_nixl_from_source_ubuntu.py](../../tools/install_nixl_from_source_ubuntu.py) script.

2. **Configure Both Instances**: Add this flag to both prefill and decode instances `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}`. Noted, you may also specify one or multiple NIXL_Backend. Such as: `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both", "kv_connector_extra_config":{"backends":["UCX", "GDS"]}}'`

3. **Client Orchestration**: Use the client-side script below to coordinate prefill/decode operations. We are actively working on routing solutions.

### Client Orchestration Example

```python
from openai import OpenAI
import uuid

try:
    # 1: Set up clients for prefill and decode instances
    openai_api_key = "EMPTY"  # vLLM doesn't require a real API key
    
    # Replace these IP addresses with your actual instance addresses
    prefill_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.100:8000/v1",  # Prefill instance URL
    )
    decode_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.101:8001/v1",  # Decode instance URL  
    )
    
    # Get model name from prefill instance
    models = prefill_client.models.list()
    model = models.data[0].id
    print(f"Using model: {model}")

    # 2: Prefill Phase
    # Generate unique request ID to link prefill and decode operations
    request_id = str(uuid.uuid4())
    print(f"Request ID: {request_id}")
    
    prefill_response = prefill_client.completions.create(
        model=model,
        # Prompt must exceed vLLM's block size (16 tokens) for PD to work
        prompt="Write a detailed explanation of Paged Attention for Transformers works including the management of KV cache for multi-turn conversations",
        max_tokens=1,  # Force prefill-only operation
        extra_body={
            "kv_transfer_params": {
                "do_remote_decode": True,     # Enable remote decode
                "do_remote_prefill": False,   # This is the prefill instance
                "remote_engine_id": None,     # Will be populated by vLLM
                "remote_block_ids": None,     # Will be populated by vLLM
                "remote_host": None,          # Will be populated by vLLM
                "remote_port": None,          # Will be populated by vLLM
            }
        },
        extra_headers={"X-Request-Id": request_id},
    )
    
    print("-" * 50)
    print("✓ Prefill completed successfully")
    print(f"Prefill response: {prefill_response.choices[0].text}")
    
    # 3: Decode Phase
    # Transfer KV cache parameters from prefill to decode instance
    decode_response = decode_client.completions.create(
        model=model,
        prompt="This prompt is ignored during decode",  # Original prompt not needed
        max_tokens=150,  # Generate up to 150 tokens
        extra_body={
            "kv_transfer_params": prefill_response.kv_transfer_params  # Pass KV cache info
        },
        extra_headers={"X-Request-Id": request_id},  # Same request ID
    )
    
    print("-" * 50)
    print("✓ Decode completed successfully")
    print(f"Final response: {decode_response.choices[0].text}")

except Exception as e:
    print(f"❌ Error during disaggregated serving: {e}")
    print("Check that both prefill and decode instances are running and accessible")
```

### Benchmarking

- To simulate the decode deployment of disaggregated serving, pass `--kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both"}'` to the `vllm serve` invocation. The connector populates KV cache with random values so decode can be profiled in isolation. Add `"kv_connector_extra_config":{"startup_fill":true}` to fill the whole KV cache once at startup instead of in the decode steps that admit new requests (see the connector docstring for its limitations).

- **CUDAGraph capture**: Use `--compilation_config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'` to enable CUDA graph capture for decode only and save KV cache.

### DeepSeek V4.1 Decode on SM120 PCIe GPUs

On SM120, set `--kv-cache-dtype nvfp4_ds_mla` on both Prefill and Decode to
store DeepSeek V4.1 compressed KV as inline 288-byte NVFP4 records. The sliding
window uses inline 528-byte MXFP8 records. With this dtype, the
`FLASHINFER_MLA_SPARSE_DSV41` backend uses FlashInfer Cake for attention over
both caches on Decode and standalone engines. Cake reads the packed caches and
dequantizes them to BF16 on chip. This path requires a FlashInfer build with
SM120 DeepSeek V4.1 mixed-cache Cake attention.

A producer-only Prefill engine uses FlashInfer for sliding-window attention
and SM120 NVFP4 tensor cores for compressed attention. This path requires
Triton with SM120 NVFP4 `dot_scaled` support. Use the same KV cache and indexer
cache formats on both engines for P/D KV transfer.

To enable the tuned mixed-cache Sparse MLA kernel, set
`VLLM_ENABLE_DSV41_SM120_SPARSE_MLA_TUNING=1` on all Decode workers before
startup. The default is `0`. Restart the workers when changing the flag so
that CUDA graphs capture the new launches.

This optimization targets SM120, CUDA Toolkit 13.0 and the FlashInfer
0.7.2.post1 Cake source layout. It uses FlashInfer's JIT cache and requires
a writable cache and the CUDA compiler. The specialization decodes eight
FP4 values per word, converts adjacent scale pairs together and shares
scale loads within a warp. It preserves the inline cache format and the
existing split and merge plan.

The tuned path handles 64 BF16 query heads of dimension 512, 128 sliding
window indices and 512 compressed indices. It covers 40 local tokens with
one split and 32 local tokens with four splits. Prefill, other shapes and
unrecognized Cake sources retain the existing implementation. Check the
worker logs for `Loaded tuned SM120 V4.1 sparse MLA decode` on first use.
The flag is independent of the mHC tuning flag.

#### DeepSeek-V4.1 output projection

Set `VLLM_ENABLE_DSV41_SM120_WO_A_INTERLEAVED=1` on all workers of a
Prefill or Decode pool before startup to write the SM120 Humming grouped
projection directly in token-major order. This removes the layout copy into
WO-B for BF16 outputs with 8 groups, K=4096 and N=1024 per group.
Prefill with `VLLM_DSV41_WOA_MX=mxfp4` supports any local row count,
including partial chunks. Other input formats retain the 32 or 40 local
token restriction. This option defaults to `0` and requires a Humming build
supporting `use_grouped_interleaved_output`. Restart the workers when
changing it so that CUDA graphs capture the new layout.

#### DeepSeek-V4.1 Humming MXFP8 projections on TK300

Set `VLLM_ENABLE_DSV41_SM120_HUMMING_DENSE_TUNING=1` before starting the
Decode workers. The flag defaults to `0`. It selects tuned Humming schedules
for BF16 WQ-B, WO-B, QKV-A, Indexer WQ-B and grouped WO-A on SM120 with 110 SMs
and 32 or 40 local token rows. The grouped WO-A schedule also requires
`VLLM_ENABLE_DSV41_SM120_WO_A_INTERLEAVED=1`. The tuning keeps the checkpoint's
MXFP8 layout and FP32 accumulation. It was validated with Humming 0.1.19 on
TK300. Restart all Decode workers after changing the flag to rebuild their
CUDA graphs.

#### DeepSeek-V4.1 adaptive verification on SM120

`VLLM_ENABLE_DSV41_SM120_DP_VERIFY_TUNING=1` adjusts the number of draft
tokens each Decode rank asks to verify before DP selects a common CUDA graph.
It targets DeepSeek-V4.1 DSpark with five drafts, one bonus token, adaptive
verification, TP1, PP1, DP32 with expert parallelism, no context parallelism
and `VLLM_ADAPTIVE_VERIFICATION_POST_DP_REFILL=1`. Set it on all Decode
workers before startup. The default is `0`.

When every scheduled request has one non-draft token, the local vote
is limited to 40 total tokens for up to 16 requests, 48 for 17–19 and
64 for 20–22. Larger local batches keep their original vote. If a peer
needs a larger graph, the existing post-DP refill can use the free slots.
This changes verification lengths without changing sampling or sharing
generated text. The benefit depends on graph costs and acceptance rates.
Check throughput and latency at the expected concurrency before enabling it.

#### DeepEP v2 PCIe Magic

For a single-node, TP1 DP8/EP8 DeepSeek-V4.1 Decode group, build the
[DeepEP v2 PCIe Magic extension](../../tools/ep_kernels/deepep_sm120_pcie)
against the serving image's CUDA, PyTorch and NCCL. Select
`--all2all-backend deepep_v2` with `VLLM_DEEPEP_V2_USE_PCIE=1` and
`VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=0`. The adapter uses the Decode layout
and supports CUDA Graph replay. Allow RDMA device access for GIN communicator
setup. On the validated TK300, the default eight-rank LSA team uses PCIe P2P
for expert payload transfers.

For encoder-only P/D on TK300, `VLLM_DSV41_MIXED_REPLAY_GRAPH=1` enables
dedicated replay graphs for mixed live Decode and resumed Prefill rows with
`FULL_DECODE_ONLY` and TP/PP/PCP/DCP all set to one on Decode. DP ranks agree
on the graph decision and bucket. Configure `decoder_replay_cudagraph_capture_sizes`
separately from ordinary Decode buckets. The validated deployment uses SM120
FP8 indexer support for adaptive verification and enables post-DP refill.

#### humming-mega-moe

`TK300_HUMMING_MEGA_MOE=1` opts the V2 GPU runner into humming-mega-moe, the retained R35 decode
implementation. Build the assets from
[`tools/ep_kernels/humming-mega-moe`](../../tools/ep_kernels/humming-mega-moe/README.md) and make the
same complete bundle available at `TK300_HUMMING_MEGA_MOE_ASSETS` on every EP rank.
`TK300_HUMMING_MEGA_MOE_MAX_SOURCE_ROWS` bounds padded source rows per rank: the defaults
and hard limits are 96 for DEP32 and 192 for DEP16. A batch whose padded
graph exceeds the limit uses the ordinary path.

Each DP rank also votes on terminal prompt tails before the model selects a
Humming MegaMoE graph. A request can participate when its KV context is ready
and its only remaining prompt work is one token. All ranks must agree and
the batch must fit a captured Decode graph. The scheduler still records these
requests as prefill for sampling and speculative verification. Use the same
vLLM build on every Decode rank.

This component requires SM120, Humming FP4/UE8M0 expert weights, top-k 6, BF16 input and
output, hidden size 5120, intermediate size 2304, SiLU with clamp 10, TP1,
SP1 and `FULL_DECODE_ONLY`. The main model must have 40 routed layers.
DEP32 requires two consecutive groups of 16 ranks on two hosts, with NCCL
physical domains `(2, 16)`. It supports 384 physical experts without EPLB,
or 416 with EPLB and 32 redundant slots. The source builder supplies the
latter geometry. DEP16 accepts the retained 384-expert/24-slot bundle.
LoRA, DBO, other quantization/activation layouts and other geometries are
not admitted.

```bash
export TK300_HUMMING_MEGA_MOE=1
export TK300_HUMMING_MEGA_MOE_ASSETS=/absolute/path/to/humming-mega-moe-assets
export TK300_HUMMING_MEGA_MOE_MAX_SOURCE_ROWS=96
# Use the DeepEP v2 PCIe configuration above with the V2 GPU runner,
# FULL_DECODE_ONLY, DEP32, and EPLB num_redundant_experts=32.
```

For the DEP32 13-slot configuration, choose the combine precision when
building the assets. The default bundle retains INT8 transport. To return
BF16 partial sums, build a separate bundle with
`build.py --combine-dtype bf16 --output "$TK300_HUMMING_MEGA_MOE_ASSETS"`.
Use an empty output directory and deploy the same bundle on all ranks before
restarting Decode. Check for `combine=BF16` in each native0 startup log.
To switch back, select the original INT8 bundle and restart.

Both modes accumulate the local experts' weighted outputs in FP32 and round
to BF16. The BF16 bundle skips the subsequent INT8 quantization and sends
10,240 bytes per token and destination owner, compared with 5,280 bytes
including scales for INT8. This can increase communication time. The shared
expert still runs concurrently with the asynchronous combine.
The BF16 build also uses narrower full-K W13 and W2 tiles, parallel receive
blocks and a parallel reduction over the output columns.
Changing the reduction order can cause small numerical differences.

The historical `TK300_R35_MEGAMOE`, `TK300_R35_ASSETS` and
`TK300_R35_MAX_SOURCE_ROWS` settings remain accepted as aliases. Each canonical
setting takes precedence over its alias, including an explicit disable with `0`.

Admission runs after loading and repacking all main-model expert weights.
Every EP rank compares its geometry, complete layer inventory, asset hashes,
ABI and topology before creating the native0 collective. If any rank cannot
admit the component, all ranks retain ordinary graphs and log the reason. The private
native extension does not replace stock DeepEP.

Pure decode receives a separate graph descriptor. DP synchronization checks
that no participating rank has prefill before selecting it. Prefill, mixed
batches, draft execution and unsupported graph sizes retain their original
paths. During capture, the runner checks the W13 and W2 nodes in all 40 layers.
The INT8 bundle sets a 60 MiB persisting-L2 weight window for W13.
The BF16 bundle uses the default cache policy for both kernels. New BF16
builds prefetch part of W13 during dispatch for graphs with at least eight
rows. Prefetching does not change the weights or the routed inputs. Look for
`humming-mega-moe target admitted` and `humming-mega-moe target replay` to confirm
activation. Set `TK300_HUMMING_MEGA_MOE=0` and restart to disable it.

#### DeepSeek-V4.1 SM120 mHC tuning

Set `VLLM_ENABLE_DSV41_SM120_MHC_TUNING=1` before starting every worker to
enable the measured shifted TileLang mHC schedules on SM120 with hidden size
5120 and four residual streams. The default is `0`; restart workers to change
the setting because CUDA graphs retain the selected launches.
This native switch replaces the experimental mHC runtime-hook candidate;
use one implementation per worker.

```bash
export VLLM_ENABLE_DSV41_SM120_MHC_TUNING=1
```

At 32 local tokens, the fused post/pre projection uses `(tile_n, splits,
threads) = (6, 4, 128)`. At 40 local tokens, the post kernel partitions hidden
coordinates into five 1024-element tiles with 128 threads, and the existing
DeepGEMM projection uses 32 splits. Startup JIT warmup covers the registered
TileLang post, fused projection and normalization variants; the DeepGEMM
projection may still compile when it first receives 40 tokens.
Other token counts, shapes, devices, overlap and fused all-reduce retain their
existing schedules. The six outputs, FP32 post accumulation, BF16 store,
delayed normalization and Sinkhorn computation keep their existing contracts.

The retained runtime-hook candidate reduced full captured mHC sequence time
by about 24% at 40 tokens and 5.3–5.6% at 32 tokens. Formal same-map C176
acceptance measured conservative throughput gains of 1.912653% at 8K and
1.976857% at 64K, with TPOT reductions of 1.831760% and 1.810592%.
These end-to-end results are from the retained candidate; they are not a
new end-to-end measurement of the native integration.
