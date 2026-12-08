#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#ifndef EP_MAGIC_NATIVE_SIDECAR
#define EP_MAGIC_NATIVE_SIDECAR 0
#endif
#ifndef EP_MAGIC_COMBINE_DIAGNOSTIC
#define EP_MAGIC_COMBINE_DIAGNOSTIC 0
#endif
#ifndef EP_MAGIC_COMBINE_PREFIX
#define EP_MAGIC_COMBINE_PREFIX 0
#endif
#ifndef EP_MAGIC_COMBINE_PREFIX_DEFER_FLUSH
#define EP_MAGIC_COMBINE_PREFIX_DEFER_FLUSH 0
#endif
#ifndef EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
#define EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF 0
#endif
#ifndef EP_MAGIC_COMBINE_PREFIX_BULK_CUTOFF
#define EP_MAGIC_COMBINE_PREFIX_BULK_CUTOFF 0
#endif
#ifndef EP_MAGIC_COMBINE_PREFIX_LSA
#define EP_MAGIC_COMBINE_PREFIX_LSA 0
#endif
#if EP_MAGIC_COMBINE_PREFIX_LSA && !EP_MAGIC_COMBINE_PREFIX
#error "LSA prefix requires Combine prefix"
#endif
#if EP_MAGIC_COMBINE_PREFIX_BULK_CUTOFF && (!EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF || !EP_MAGIC_COMBINE_PREFIX_DEFER_FLUSH)
#error "Whole-bulk cutoff requires W2 cutoff and deferred flush"
#endif

namespace deep_ep::magic {

#if EP_MAGIC_NATIVE_SIDECAR
struct SidecarOutputs {
    int32_t *rows, *experts, *counts, *expected, *required;
    unsigned *ready, *published, *prefix;
    uint64_t* clock;
    unsigned capacity, blocks;
    int delay_source = -1, delay_peer = -1;
    uint64_t delay_ns = 0;
};
#endif
struct DispatchArgs {
    const void* x;
    const void* x_scale;
    const int32_t* topk_ids;
    const float* topk_weights;
    void* recv_x;
    void* recv_x_scale;
    int32_t* recv_topk_ids;
    float* recv_topk_weights;
    int32_t* psum_recv_per_rank;
    unsigned num_tokens;
    unsigned recv_capacity;
    unsigned topk;
    unsigned token_bytes;
    unsigned scale_bytes;
    unsigned num_local_experts;
};

struct CombineArgs {
    const void* x;
    void* out;
    unsigned num_tokens;
    unsigned recv_capacity;
    unsigned hidden_size;
    unsigned row_bytes;
    unsigned combine_num_sf_packs;
};

class Runtime {
    struct Context;
    std::unique_ptr<Context> context;

public:
    Runtime(unsigned rank, unsigned world_size, int64_t nccl_comm_ptr, unsigned max_tokens_per_rank, size_t workspace_size);
    ~Runtime();

    void destroy();
    void dispatch(const DispatchArgs& args, cudaStream_t stream);
    void combine(const CombineArgs& args, cudaStream_t stream);
#if EP_MAGIC_COMBINE_PREFIX
    void prepare_combine_prefix(const void* x, const unsigned* row_ready, unsigned row_bytes,
                                uint64_t* trace, void* snapshot, cudaStream_t stream,
                                uint64_t lsa_peer_mask = 0);
    void launch_combine_prefix(uint64_t budget_ns, unsigned ctas, cudaStream_t stream, bool observe);
    std::vector<uint64_t> combine_prefix_state();
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
    void set_combine_prefix_w2_cutoff(const unsigned* done, const int32_t* padded, unsigned blocks);
#endif
#endif
#if EP_MAGIC_COMBINE_DIAGNOSTIC
    void set_combine_trace(uint64_t* trace, size_t words);
    void copy_combine_metadata(unsigned* out, size_t words, cudaStream_t stream);
#endif
#if EP_MAGIC_NATIVE_SIDECAR
    void set_sidecar(const SidecarOutputs& outputs);
    void set_sidecar_epoch(unsigned* epoch);
    std::vector<int> sidecar_resources(unsigned token_bytes, unsigned scale_bytes, unsigned topk);
    std::vector<unsigned> sidecar_peer_layout();
    std::vector<unsigned> sidecar_combine_layout(unsigned hidden_size);
#endif
};

}
