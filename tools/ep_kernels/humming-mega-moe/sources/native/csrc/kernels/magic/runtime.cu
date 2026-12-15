#include <algorithm>
#include <utility>
#include <vector>
#include <cstdio>

#include <c10/cuda/CUDAGuard.h>
#include <deep_ep/common/compiled.cuh>

#include "../../utils/system.hpp"
#include "kernels.cuh"
#include "runtime.hpp"

namespace deep_ep::magic {

using namespace kernels;

static constexpr unsigned kMaxCombineRowBytes = 32 << 10;

__global__ void magic_barrier_kernel(ncclDevComm_t dev_comm) {
    const auto team = ncclTeamWorld(dev_comm);
    ncclGin gin(dev_comm, 0, NCCL_GIN_RESOURCE_SHARING_GPU);
    gin.flush(ncclCoopThread{});
    for (int peer = 0; peer < team.nRanks; ++peer)
        gin.signal(team, peer, ncclGin_SignalInc{static_cast<ncclGinSignal_t>(team.rank)});
    gin.flush(ncclCoopThread{});
    for (int peer = 0; peer < team.nRanks; ++peer)
        gin.waitSignal(ncclCoopThread{}, static_cast<ncclGinSignal_t>(peer), 1);
}

struct Runtime::Context {
    ncclComm_t host_comm = nullptr;
    int device = -1;
    MagicCommState comm_state{};
    MagicAllToAllState* all_to_all_state = nullptr;
    void* lsa_peer_workspaces[kMaxWorldSize]{};
    uint64_t* lsa_peer_completion_ptrs[kMaxWorldSize]{};
    uint8_t* combine_staging = nullptr;
    unsigned* send_counts = nullptr;
    unsigned* recv_counts = nullptr;
    unsigned* recv_peer_row_start = nullptr;
    unsigned* staging_row_indices = nullptr;
    unsigned* token_row_counts = nullptr;
    unsigned dispatch_num_tokens = 0, dispatch_recv_capacity = 0;
    unsigned dispatch_topk = 0;
    bool dispatch_pending = false;
#if EP_MAGIC_COMBINE_PREFIX
    CombinePrefixArgs combine_prefix{};
#endif
#if EP_MAGIC_COMBINE_DIAGNOSTIC
    uint64_t* combine_trace = nullptr;
    size_t combine_trace_words = 0;
#endif
    unsigned rank, world_size, lsa_size, max_tokens_per_rank;
    unsigned num_lsa_send_ctas, num_gin_send_ctas, num_recv_ctas, lsa_bulk_rows, gin_bulk_rows;
    unsigned dispatch_lsa_bulk_rows, dispatch_gin_bulk_rows;
    size_t rank_slot_bytes;
#if EP_MAGIC_NATIVE_SIDECAR
    MagicMemoryRegion sidecar_send{}, sidecar_recv{}, sidecar_control{};
    NativeSidecar sidecar{};
#endif

    void destroy() {
        const c10::cuda::CUDAGuard device_guard(device);
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
        magic_barrier_kernel<<<1, 1>>>(comm_state.dev_comm);
        CUDA_RUNTIME_CHECK(cudaGetLastError());
        CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

        NCCL_CHECK(ncclDevCommDestroy(host_comm, &comm_state.dev_comm));

#if EP_MAGIC_NATIVE_SIDECAR
        for (auto* region : {&sidecar_send, &sidecar_recv, &sidecar_control}) {
            NCCL_CHECK(ncclCommWindowDeregister(host_comm, region->window));
            NCCL_CHECK(ncclMemFree(region->base));
        }
#endif
        for (auto* region : {&comm_state.completion, &comm_state.recv_workspace, &comm_state.send_staging}) {
            NCCL_CHECK(ncclCommWindowDeregister(host_comm, region->window));
            NCCL_CHECK(ncclMemFree(region->base));
        }

        void* buffers[] = {token_row_counts, staging_row_indices, send_counts, combine_staging, all_to_all_state};
        for (void* buffer : buffers)
            CUDA_RUNTIME_CHECK(cudaFree(buffer));
#if EP_MAGIC_COMBINE_PREFIX
        CUDA_RUNTIME_CHECK(cudaFree(combine_prefix.seq));
        CUDA_RUNTIME_CHECK(cudaFree(combine_prefix.sent));
#endif
    }

    void allocate_window(ncclComm_t host_comm, MagicMemoryRegion& region, size_t bytes, int flags) {
        NCCL_CHECK(ncclMemAlloc(&region.base, bytes));
        NCCL_CHECK(ncclCommWindowRegister(host_comm, region.base, bytes, &region.window, flags));
    }

    MagicSlotLayout slot_layout(unsigned row_bytes, bool is_dispatch = false) const {
        const MagicSlotLayout slot{rank_slot_bytes,
                                   row_bytes,
                                   is_dispatch ? dispatch_lsa_bulk_rows : lsa_bulk_rows,
                                   is_dispatch ? dispatch_gin_bulk_rows : gin_bulk_rows,
                                   rank / lsa_size * lsa_size,
                                   lsa_size};
        for (const unsigned peer : {slot.lsa_first_rank, (slot.lsa_first_rank + lsa_size) % world_size})
            EP_HOST_ASSERT(slot.row_offset(peer, max_tokens_per_rank) <= rank_slot_bytes);
        return slot;
    }

    template <int kNumRanks, typename OperationArgs>
    void launch_all_to_all(const MagicSlotLayout& slot,
                           unsigned* send_counts,
                           unsigned* recv_counts,
                           const OperationArgs& operation_args,
                           cudaStream_t stream) {
        MagicAllToAllArgs<kNumRanks, OperationArgs> args{};
        args.send_counts = send_counts;
        args.recv_counts = recv_counts;
        args.state = all_to_all_state;
        std::copy_n(lsa_peer_completion_ptrs, kNumRanks, args.lsa_peer_completion_ptrs);
        std::copy_n(lsa_peer_workspaces, kNumRanks, args.lsa_peer_workspaces);
        args.comm_state = comm_state;
        args.slot = slot;
        args.operation_args = operation_args;
        args.num_lsa_send_ctas = num_lsa_send_ctas;
        args.num_gin_send_ctas = num_gin_send_ctas;
#if EP_MAGIC_NATIVE_SIDECAR
        args.sidecar = sidecar;
        constexpr bool is_dispatch = std::is_same_v<OperationArgs, DispatchOperationArgs>;
        const unsigned helpers = is_dispatch && sidecar.enabled() ? 2 : 0;
#else
        constexpr unsigned helpers = 0;
#endif
        void* kernel_args[] = {&args};
        const auto kernel = comm_state.dev_comm.lsaSize == kNumRanks ? magic_all_to_all_kernel<kNumRanks, false, OperationArgs>
                                                                     : magic_all_to_all_kernel<kNumRanks, true, OperationArgs>;
        const size_t smem_bytes = num_gin_send_ctas != 0 ? kAllToAllWarps * slot.gin_warp_smem_bytes() : 0;
        CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        const unsigned send_ctas = num_lsa_send_ctas + num_gin_send_ctas;
        unsigned parts = 1;
#if EP_MAGIC_SPLIT_RECEIVE
        if constexpr (kNumRanks == 32) {
            unsigned tokens = dispatch_num_tokens;
            if constexpr (std::is_same_v<OperationArgs, DispatchOperationArgs>)
                tokens = operation_args.num_tokens;
            // Bound the cooperative grid by residency and expected top-6 rows per peer.
            const auto demand = std::min(4u, (tokens * 6 + kNumRanks - 1) / kNumRanks);
            if (demand > 1) {
                int blocks = 0, sms = 0;
                CUDA_RUNTIME_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
                CUDA_RUNTIME_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kAllToAllThreads, smem_bytes));
                const unsigned limit = blocks * sms;
                if (limit > send_ctas)
                    parts = std::max(1u, std::min(demand, (limit - send_ctas) / num_recv_ctas));
            }
        }
#endif
        const dim3 grid(send_ctas + num_recv_ctas * parts + helpers);
        CUDA_RUNTIME_CHECK(cudaLaunchCooperativeKernel(kernel, grid, dim3(kAllToAllThreads), kernel_args, smem_bytes, stream));
    }

    template <typename OperationArgs>
    void all_to_all(const MagicSlotLayout& slot,
                    unsigned* send_counts,
                    unsigned* recv_counts,
                    const OperationArgs& operation_args,
                    cudaStream_t stream) {
        switch (world_size) {
            case 2: return launch_all_to_all<2>(slot, send_counts, recv_counts, operation_args, stream);
            case 4: return launch_all_to_all<4>(slot, send_counts, recv_counts, operation_args, stream);
            case 8: return launch_all_to_all<8>(slot, send_counts, recv_counts, operation_args, stream);
            case 16: return launch_all_to_all<16>(slot, send_counts, recv_counts, operation_args, stream);
            case 32: return launch_all_to_all<32>(slot, send_counts, recv_counts, operation_args, stream);
            case 64: return launch_all_to_all<64>(slot, send_counts, recv_counts, operation_args, stream);
            default: EP_HOST_UNREACHABLE("world_size must be 2, 4, 8, 16, 32 or 64");
        }
    }

#if EP_MAGIC_NATIVE_SIDECAR
    template <int Ranks>
    std::vector<int> sidecar_resources(unsigned token_bytes, unsigned scale_bytes, unsigned topk) {
        const auto slot = slot_layout(MagicRowLayout{token_bytes, scale_bytes, topk}.row_bytes(), true);
        const auto kernel = comm_state.dev_comm.lsaSize == Ranks
            ? magic_all_to_all_kernel<Ranks, false, DispatchOperationArgs>
            : magic_all_to_all_kernel<Ranks, true, DispatchOperationArgs>;
        const int smem = num_gin_send_ctas != 0 ? kAllToAllWarps * slot.gin_warp_smem_bytes() : 0;
        CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        int active = 0;
        CUDA_RUNTIME_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kAllToAllThreads, smem));
        cudaDeviceProp prop{};
        CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device));
        const int ctas = num_lsa_send_ctas + num_gin_send_ctas + num_recv_ctas + (sidecar.enabled() ? 2 : 0);
        EP_HOST_ASSERT(active > 0);
        const int reserved = (ctas + active - 1) / active;
        const int workers = std::max(0, std::min(110, prop.multiProcessorCount - reserved));
        return {workers, active, prop.multiProcessorCount, ctas, smem, static_cast<int>(lsa_size)};
    }
#endif
};

Runtime::Runtime(unsigned rank, unsigned world_size, int64_t nccl_comm_ptr, unsigned max_tokens_per_rank, size_t workspace_size)
    : context(std::make_unique<Context>()) {
    const size_t rank_slot_bytes = workspace_size / kNumStages / world_size;
    EP_HOST_ASSERT(rank_slot_bytes != 0);
    EP_HOST_ASSERT(rank_slot_bytes % kHeaderBytes == 0);
    auto& ctx = *context;
    const auto host_comm = reinterpret_cast<ncclComm_t>(nccl_comm_ptr);
    ctx.host_comm = host_comm;
    ctx.rank = rank;
    ctx.world_size = world_size;
    ctx.max_tokens_per_rank = max_tokens_per_rank;
    ctx.rank_slot_bytes = rank_slot_bytes;

    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginContextCount = 1;
    reqs.ginExclusiveContexts = true;
    reqs.ginSignalCount = world_size;
#if EP_MAGIC_NATIVE_SIDECAR
    reqs.ginSignalCount += 2 * world_size;
#endif
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    const int traffic_class = get_env<int>("EP_MAGIC_GIN_TRAFFIC_CLASS", -1);
    EP_HOST_ASSERT(traffic_class >= -1 && traffic_class <= 255);
    if (traffic_class >= 0)
        reqs.ginTrafficClass = traffic_class;
    NCCL_CHECK(ncclDevCommCreate(host_comm, &reqs, &ctx.comm_state.dev_comm));
    if (traffic_class >= 0)
        std::fprintf(stderr, "EP_MAGIC_GIN: rank=%u world=%u traffic_class=%d dscp=%d\n",
                     rank, world_size, traffic_class, traffic_class >> 2);

    const size_t bytes = kNumStages * world_size * rank_slot_bytes;
    ctx.allocate_window(host_comm, ctx.comm_state.send_staging, bytes, NCCL_WIN_DEFAULT);
    ctx.allocate_window(host_comm, ctx.comm_state.recv_workspace, bytes, NCCL_WIN_DEFAULT);
    ctx.allocate_window(host_comm, ctx.comm_state.completion, kNumStages * world_size * sizeof(uint64_t), NCCL_WIN_STRICT_ORDERING);
    ctx.lsa_size = static_cast<unsigned>(ctx.comm_state.dev_comm.lsaSize);
    EP_HOST_ASSERT(world_size % ctx.lsa_size == 0 && ctx.comm_state.dev_comm.lsaRank == rank % ctx.lsa_size);
    EP_HOST_ASSERT(ctx.comm_state.dev_comm.ginContextCount == 1);
    const bool use_gin = ctx.lsa_size != world_size;
    ctx.num_lsa_send_ctas = get_env<int>("EP_MAGIC_NUM_LSA_SEND_CTAS", use_gin ? 8 : 16);
    ctx.num_gin_send_ctas = (world_size - ctx.lsa_size + kAllToAllWarps - 1) / kAllToAllWarps;
    ctx.num_recv_ctas = world_size;
    ctx.lsa_bulk_rows = get_env<int>("EP_MAGIC_LSA_BULK_ROWS", 2);
    EP_HOST_ASSERT(ctx.lsa_bulk_rows >= 1);
    ctx.gin_bulk_rows = get_env<int>("EP_MAGIC_GIN_BULK_ROWS", 2);
    EP_HOST_ASSERT(ctx.gin_bulk_rows >= 1 && ctx.gin_bulk_rows <= 32);
    // Dispatch and combine may use different dtypes (e.g. FP4 dispatch + INT8 combine),
    // so allow independent dispatch bulk sizes. For FP4 dispatch, 4/4 is recommended.
    ctx.dispatch_lsa_bulk_rows = get_env<int>("EP_MAGIC_DISPATCH_LSA_BULK_ROWS", ctx.lsa_bulk_rows);
    EP_HOST_ASSERT(ctx.dispatch_lsa_bulk_rows >= 1);
    ctx.dispatch_gin_bulk_rows = get_env<int>("EP_MAGIC_DISPATCH_GIN_BULK_ROWS", ctx.gin_bulk_rows);
    EP_HOST_ASSERT(ctx.dispatch_gin_bulk_rows >= 1 && ctx.dispatch_gin_bulk_rows <= 32);

    const unsigned lsa_first_rank = rank / ctx.lsa_size * ctx.lsa_size;
    for (unsigned peer = lsa_first_rank; peer < lsa_first_rank + ctx.lsa_size; ++peer) {
        NCCL_CHECK(ncclGetLsaDevicePointer(ctx.comm_state.recv_workspace.window, 0, peer % ctx.lsa_size, &ctx.lsa_peer_workspaces[peer]));
        void* completion_ptr = nullptr;
        NCCL_CHECK(ncclGetLsaDevicePointer(ctx.comm_state.completion.window, 0, peer % ctx.lsa_size, &completion_ptr));
        ctx.lsa_peer_completion_ptrs[peer] = static_cast<uint64_t*>(completion_ptr);
    }

#if EP_MAGIC_NATIVE_SIDECAR
    auto& sc = ctx.sidecar;
    sc.slot_bytes = align_bytes((max_tokens_per_rank + 2) * sizeof(uint64_t), kHeaderBytes);
    const size_t meta_bytes = 2 * world_size * sc.slot_bytes;
    ctx.allocate_window(host_comm, ctx.sidecar_send, meta_bytes, NCCL_WIN_DEFAULT);
    ctx.allocate_window(host_comm, ctx.sidecar_recv, meta_bytes, NCCL_WIN_DEFAULT);
    ctx.allocate_window(host_comm, ctx.sidecar_control, 2 * world_size * sizeof(uint64_t), NCCL_WIN_STRICT_ORDERING);
    sc.send = static_cast<uint8_t*>(ctx.sidecar_send.base);
    sc.recv = static_cast<uint8_t*>(ctx.sidecar_recv.base);
    sc.control = static_cast<uint64_t*>(ctx.sidecar_control.base);
    sc.send_window = ctx.sidecar_send.window;
    sc.recv_window = ctx.sidecar_recv.window;
    sc.control_window = ctx.sidecar_control.window;
    CUDA_RUNTIME_CHECK(cudaMemset(sc.control, 0, 2 * world_size * sizeof(uint64_t)));
    for (unsigned peer = lsa_first_rank; peer < lsa_first_rank + ctx.lsa_size; ++peer) {
        void* ptr = nullptr;
        NCCL_CHECK(ncclGetLsaDevicePointer(sc.recv_window, 0, peer % ctx.lsa_size, &ptr));
        sc.lsa_recv[peer] = static_cast<uint8_t*>(ptr);
        NCCL_CHECK(ncclGetLsaDevicePointer(sc.control_window, 0, peer % ctx.lsa_size, &ptr));
        sc.lsa_control[peer] = static_cast<uint64_t*>(ptr);
    }
#endif
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.all_to_all_state, sizeof(MagicAllToAllState)));
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.combine_staging, static_cast<size_t>(max_tokens_per_rank) * world_size * kMaxCombineRowBytes));
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.send_counts, 3 * world_size * sizeof(unsigned)));
    ctx.recv_counts = ctx.send_counts + world_size;
    ctx.recv_peer_row_start = ctx.recv_counts + world_size;
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.staging_row_indices, static_cast<size_t>(world_size) * max_tokens_per_rank * sizeof(unsigned)));
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.token_row_counts, max_tokens_per_rank * sizeof(unsigned)));
    CUDA_RUNTIME_CHECK(cudaMemset(ctx.all_to_all_state, 0, sizeof(MagicAllToAllState)));
    CUDA_RUNTIME_CHECK(cudaMemset(ctx.send_counts, 0, world_size * sizeof(unsigned)));
#if EP_MAGIC_COMBINE_PREFIX
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.combine_prefix.seq, world_size * sizeof(uint64_t)));
    CUDA_RUNTIME_CHECK(cudaMalloc(&ctx.combine_prefix.sent, world_size * sizeof(unsigned)));
    CUDA_RUNTIME_CHECK(cudaMemset(ctx.combine_prefix.seq, 0, world_size * sizeof(uint64_t)));
    CUDA_RUNTIME_CHECK(cudaMemset(ctx.combine_prefix.sent, 0, world_size * sizeof(unsigned)));
#endif

    std::vector<uint64_t> initial_completions(kNumStages * world_size);
    for (unsigned stage = 0; stage < kNumStages; ++stage)
        for (unsigned peer = 0; peer < world_size; ++peer)
            initial_completions[stage * world_size + peer] = static_cast<uint64_t>(stage + 1) - kNumStages;
    CUDA_RUNTIME_CHECK(cudaMemcpy(
        ctx.comm_state.completion.base, initial_completions.data(), initial_completions.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    initialize_magic_workspace_kernel<<<dim3(64), dim3(kAllToAllThreads)>>>(ctx.comm_state.recv_workspace.base, bytes);
    CUDA_RUNTIME_CHECK(cudaGetLastError());
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    CUDA_RUNTIME_CHECK(cudaGetDevice(&ctx.device));
}

Runtime::~Runtime() = default;

void Runtime::destroy() {
    EP_HOST_ASSERT(context != nullptr);
    auto ctx = std::move(context);
    ctx->destroy();
}

#if EP_MAGIC_COMBINE_PREFIX
void Runtime::prepare_combine_prefix(const void* x, const unsigned* row_ready, unsigned row_bytes,
                                     uint64_t* trace, void* snapshot, cudaStream_t stream,
                                     uint64_t lsa_peer_mask) {
    EP_HOST_ASSERT(context && context->dispatch_pending);
    auto& ctx = *context;
    EP_HOST_ASSERT(row_bytes > 0 && row_bytes <= kMaxCombineRowBytes && row_bytes % sizeof(uint4) == 0);
    EP_HOST_ASSERT(x && row_ready && ((trace == nullptr) == (snapshot == nullptr)));
    auto& p = ctx.combine_prefix;
    p.comm = ctx.comm_state; p.state = ctx.all_to_all_state; p.slot = ctx.slot_layout(row_bytes);
    EP_HOST_ASSERT(EP_MAGIC_COMBINE_PREFIX_LSA || lsa_peer_mask == 0);
    if (ctx.world_size < 64)
        EP_HOST_ASSERT((lsa_peer_mask >> ctx.world_size) == 0);
    for (unsigned peer = 0; peer < ctx.world_size; ++peer)
        if ((lsa_peer_mask >> peer) & 1ull)
            EP_HOST_ASSERT(peer != ctx.rank && p.slot.is_lsa_peer(peer) && ctx.lsa_peer_workspaces[peer]);
    p.lsa_peer_mask = lsa_peer_mask;
    std::copy_n(ctx.lsa_peer_workspaces, ctx.world_size, p.lsa_peer_workspaces);
    p.op = {static_cast<const uint8_t*>(x), ctx.recv_peer_row_start, ctx.combine_staging,
            ctx.staging_row_indices, ctx.send_counts, row_bytes, ctx.max_tokens_per_rank
#if EP_MAGIC_COMBINE_DIAGNOSTIC
            , nullptr
#endif
            , p.seq, p.sent};
    p.counts = ctx.recv_counts; p.ready = row_ready; p.trace = trace; p.snapshot = static_cast<uint8_t*>(snapshot);
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
    p.w2_done = nullptr; p.w2_padded = nullptr; p.w2_blocks = 0;
#endif
    prepare_combine_prefix_kernel<<<1, kAllToAllThreads, 0, stream>>>(p);
    CUDA_RUNTIME_CHECK(cudaGetLastError());
}
std::vector<uint64_t> Runtime::combine_prefix_state() {
    EP_HOST_ASSERT(context && !context->dispatch_pending);
    const auto& ctx = *context;
    const c10::cuda::CUDAGuard device_guard(ctx.device);
    // Validation-only readback after Combine; absent from measured graphs.
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    std::vector<uint64_t> result(ctx.world_size * 2 + 2);
    std::vector<unsigned> sent(ctx.world_size);
    CUDA_RUNTIME_CHECK(cudaMemcpy(result.data(), ctx.combine_prefix.seq,
                                  ctx.world_size * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_RUNTIME_CHECK(cudaMemcpy(sent.data(), ctx.combine_prefix.sent,
                                  ctx.world_size * sizeof(unsigned), cudaMemcpyDeviceToHost));
    std::copy(sent.begin(), sent.end(), result.begin() + ctx.world_size);
    CUDA_RUNTIME_CHECK(cudaMemcpy(&result[ctx.world_size * 2], &ctx.all_to_all_state->seq,
                                  sizeof(uint64_t), cudaMemcpyDeviceToHost));
    result.back() = ctx.combine_prefix.lsa_peer_mask;
    return result;
}
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
void Runtime::set_combine_prefix_w2_cutoff(const unsigned* done, const int32_t* padded, unsigned blocks) {
    EP_HOST_ASSERT(context && context->dispatch_pending && context->combine_prefix.ready);
    EP_HOST_ASSERT(done && padded && blocks > 0);
    auto& p = context->combine_prefix;
    p.w2_done = done; p.w2_padded = padded; p.w2_blocks = blocks;
}
#endif
void Runtime::launch_combine_prefix(uint64_t budget_ns, unsigned ctas, cudaStream_t stream, bool observe) {
    EP_HOST_ASSERT(context && context->dispatch_pending && ctas > 0 && ctas <= 8);
    auto& p = context->combine_prefix;
    EP_HOST_ASSERT(p.ready && (!observe || (p.trace && p.snapshot)));
    if (observe) {
        combine_prefix_observe_kernel<<<ctas, kAllToAllThreads, 0, stream>>>(p, budget_ns);
    } else {
        const unsigned smem = kAllToAllWarps * p.slot.gin_warp_smem_bytes();
        CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(combine_prefix_send_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        combine_prefix_send_kernel<<<ctas, kAllToAllThreads, smem, stream>>>(p, budget_ns);
    }
    CUDA_RUNTIME_CHECK(cudaGetLastError());
}
#endif

void Runtime::dispatch(const DispatchArgs& args, cudaStream_t stream) {
    EP_HOST_ASSERT(context != nullptr);
    auto& ctx = *context;
    EP_HOST_ASSERT(!ctx.dispatch_pending);
#if EP_MAGIC_NATIVE_SIDECAR
    if (ctx.sidecar.enabled()) {
        EP_HOST_ASSERT(ctx.world_size <= 32 && args.topk <= 8 && args.num_local_experts <= 255 && args.num_local_experts > 0);
        EP_HOST_ASSERT(args.num_tokens <= ctx.max_tokens_per_rank && args.recv_capacity == ctx.sidecar.capacity);
        EP_HOST_ASSERT((args.recv_capacity * args.topk + args.num_local_experts * 15 + 15) / 16 <= ctx.sidecar.blocks);
    }
#endif
    EP_HOST_ASSERT(args.token_bytes % sizeof(uint4) == 0 && args.scale_bytes % sizeof(uint4) == 0);
    EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(args.x) % sizeof(uint4) == 0);
    EP_HOST_ASSERT(args.scale_bytes == 0 || reinterpret_cast<uintptr_t>(args.x_scale) % sizeof(uint4) == 0);
    const MagicRowLayout row{args.token_bytes, args.scale_bytes, args.topk};
    const MagicSlotLayout slot = ctx.slot_layout(row.row_bytes(), true);

    const DispatchOperationArgs operation_args{static_cast<const uint8_t*>(args.x),
                                               static_cast<const uint8_t*>(args.x_scale),
                                               args.topk_ids,
                                               args.topk_weights,
                                               ctx.staging_row_indices,
                                               ctx.token_row_counts,
                                               args.num_tokens,
                                               ctx.max_tokens_per_rank,
                                               args.num_local_experts,
                                               static_cast<uint8_t*>(args.recv_x),
                                               static_cast<uint8_t*>(args.recv_x_scale),
                                               args.recv_topk_ids,
                                               args.recv_topk_weights,
                                               args.psum_recv_per_rank,
                                               ctx.recv_peer_row_start,
                                               row};
    ctx.all_to_all(slot, ctx.send_counts, ctx.recv_counts, operation_args, stream);

    ctx.dispatch_num_tokens = args.num_tokens;
    ctx.dispatch_topk = args.topk;
    ctx.dispatch_recv_capacity = args.recv_capacity;
    ctx.dispatch_pending = true;
}

#if EP_MAGIC_NATIVE_SIDECAR
void Runtime::set_sidecar_epoch(unsigned* epoch) {
    EP_HOST_ASSERT(context && !context->dispatch_pending);
    context->sidecar.epoch = epoch;
}
void Runtime::set_sidecar(const SidecarOutputs& out) {
    EP_HOST_ASSERT(context && !context->dispatch_pending);
    auto& sc = context->sidecar;
    sc.rows = out.rows; sc.experts = out.experts; sc.counts = out.counts;
    sc.expected = out.expected; sc.required = out.required; sc.ready = out.ready;
    sc.published = out.published; sc.prefix = out.prefix; sc.clock = out.clock;
    sc.capacity = out.capacity; sc.blocks = out.blocks;
    sc.delay_source = out.delay_source; sc.delay_peer = out.delay_peer; sc.delay_ns = out.delay_ns;
}
std::vector<unsigned> Runtime::sidecar_peer_layout() {
    EP_HOST_ASSERT(context);
    const c10::cuda::CUDAGuard device_guard(context->device);
    std::vector<unsigned> layout(context->world_size * 2);
    // Validation-only readback; never called from a measured operator graph.
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    CUDA_RUNTIME_CHECK(cudaMemcpy(layout.data(), context->recv_counts,
                                  layout.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    return layout;
}
std::vector<unsigned> Runtime::sidecar_combine_layout(unsigned hidden_size) {
    EP_HOST_ASSERT(context && hidden_size > 0 && hidden_size <= kMaxCombineRowBytes / 2);
    const auto& ctx = *context;
    // Validation-only host query: use the exact BF16 Combine slot selection.
    const unsigned row_bytes = hidden_size * sizeof(__nv_bfloat16);
    const auto slot = ctx.slot_layout(row_bytes);
    return {row_bytes, slot.lsa_bulk_rows, slot.gin_bulk_rows,
            slot.lsa_first_rank, slot.lsa_size, ctx.world_size,
            ctx.num_lsa_send_ctas, ctx.num_gin_send_ctas, ctx.num_recv_ctas};
}
std::vector<int> Runtime::sidecar_resources(unsigned token_bytes, unsigned scale_bytes, unsigned topk) {
    EP_HOST_ASSERT(context);
    auto& ctx = *context;
    switch (ctx.world_size) {
        case 2: return ctx.sidecar_resources<2>(token_bytes, scale_bytes, topk);
        case 4: return ctx.sidecar_resources<4>(token_bytes, scale_bytes, topk);
        case 8: return ctx.sidecar_resources<8>(token_bytes, scale_bytes, topk);
        case 16: return ctx.sidecar_resources<16>(token_bytes, scale_bytes, topk);
        case 32: return ctx.sidecar_resources<32>(token_bytes, scale_bytes, topk);
        case 64: return ctx.sidecar_resources<64>(token_bytes, scale_bytes, topk);
        default: EP_HOST_UNREACHABLE("unsupported sidecar world size");
    }
}
#endif

#if EP_MAGIC_COMBINE_DIAGNOSTIC
void Runtime::copy_combine_metadata(unsigned* out, size_t words, cudaStream_t stream) {
    EP_HOST_ASSERT(context && !context->dispatch_pending && out);
    const auto& ctx = *context;
    const size_t peers = ctx.world_size, tokens = ctx.max_tokens_per_rank;
    EP_HOST_ASSERT(words == peers * 3 + tokens + peers * tokens);
    // Caller must have joined Combine. Capture-safe D2D snapshots preserve the
    // actual atomic dispatch row ordering. No protocol or scheduler changes.
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(out, ctx.send_counts, peers * 3 * sizeof(unsigned),
                                      cudaMemcpyDeviceToDevice, stream));
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(out + peers * 3, ctx.token_row_counts, tokens * sizeof(unsigned),
                                      cudaMemcpyDeviceToDevice, stream));
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(out + peers * 3 + tokens, ctx.staging_row_indices,
                                      peers * tokens * sizeof(unsigned), cudaMemcpyDeviceToDevice, stream));
}
#endif

#if EP_MAGIC_COMBINE_DIAGNOSTIC
void Runtime::set_combine_trace(uint64_t* trace, size_t words) {
    EP_HOST_ASSERT(context != nullptr);
    EP_HOST_ASSERT(trace == nullptr || words >= kCombineTraceSummary
                   + context->world_size * kCombineTracePeer + context->max_tokens_per_rank * 2);
    context->combine_trace = trace;
    context->combine_trace_words = words;
}
#endif

void Runtime::combine(const CombineArgs& args, cudaStream_t stream) {
    EP_HOST_ASSERT(context != nullptr);
    auto& ctx = *context;
    EP_HOST_ASSERT(ctx.dispatch_pending);
    EP_HOST_ASSERT(args.num_tokens == ctx.dispatch_num_tokens && args.recv_capacity == ctx.dispatch_recv_capacity);
    EP_HOST_ASSERT(args.row_bytes <= kMaxCombineRowBytes);
    EP_HOST_ASSERT(args.row_bytes % sizeof(uint4) == 0);
    EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(args.x) % sizeof(uint4) == 0);
    const unsigned quant_block_size = args.combine_num_sf_packs != 0 ? args.hidden_size / args.combine_num_sf_packs : 0;
    if (args.combine_num_sf_packs != 0) {
        EP_HOST_ASSERT(args.hidden_size % args.combine_num_sf_packs == 0);
        EP_HOST_ASSERT(quant_block_size % sizeof(uint4) == 0);
    }
    const MagicSlotLayout slot = ctx.slot_layout(args.row_bytes);
#if EP_MAGIC_COMBINE_DIAGNOSTIC
    if (ctx.combine_trace) {
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(ctx.combine_trace, 0, ctx.combine_trace_words * sizeof(uint64_t), stream));
    }
#endif

    const CombineOperationArgs operation_args{static_cast<const uint8_t*>(args.x),
                                              ctx.recv_peer_row_start,
                                              ctx.combine_staging,
                                              ctx.staging_row_indices,
                                              ctx.send_counts,
                                              args.row_bytes,
                                              ctx.max_tokens_per_rank
#if EP_MAGIC_COMBINE_DIAGNOSTIC
                                              , ctx.combine_trace
#endif
#if EP_MAGIC_COMBINE_PREFIX
                                              , ctx.combine_prefix.seq, ctx.combine_prefix.sent
#endif
                                              };
    ctx.all_to_all(slot, ctx.recv_counts, nullptr, operation_args, stream);

    if (args.num_tokens) {
        auto reduce_kernel = args.combine_num_sf_packs != 0 ? magic_combine_reduce_kernel<true> : magic_combine_reduce_kernel<false>;
        dim3 grid(args.num_tokens);
        unsigned threads = kReduceThreads;
#if EP_MAGIC_SPLIT_RECEIVE && !EP_MAGIC_COMBINE_DIAGNOSTIC
        if (args.combine_num_sf_packs == 0 && ctx.dispatch_topk == 6 && args.hidden_size == 5120) {
            // Cover one BF16 row in independent 16-byte vectors across five CTAs.
            threads = 128;
            grid.y = args.hidden_size * sizeof(__nv_bfloat16) / (threads * sizeof(uint4));
            reduce_kernel = magic_combine_reduce_kernel<false, 6>;
        }
#endif
        reduce_kernel<<<grid, threads, 0, stream>>>(ctx.world_size,
                                                                      args.row_bytes,
                                                                      args.hidden_size,
                                                                      quant_block_size,
                                                                      ctx.combine_staging,
                                                                      ctx.token_row_counts,
                                                                      static_cast<__nv_bfloat16*>(args.out)
#if EP_MAGIC_COMBINE_DIAGNOSTIC
                                                                      , ctx.combine_trace
#endif
                                                                      );
        CUDA_RUNTIME_CHECK(cudaGetLastError());
    }
    ctx.dispatch_pending = false;
}

}
