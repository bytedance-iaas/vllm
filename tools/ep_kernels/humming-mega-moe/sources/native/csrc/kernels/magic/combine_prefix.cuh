#if EP_MAGIC_COMBINE_PREFIX
// Same registered future Combine slots and context-0 QPs as ordinary Combine.
// Each peer has one producer. Kernel joins transfer QP ownership to Combine.
// No early signal: its original strong VA signal covers every preceding put.
struct CombinePrefixArgs {
    MagicCommState comm;
    MagicAllToAllState* state;
    MagicSlotLayout slot;
    CombineOperationArgs op;
    const unsigned* counts;
    const unsigned* ready;
    uint64_t* seq;
    unsigned* sent;
    uint64_t* trace;  // world * 12: sender[0:6], receiver[6:12]
    uint8_t* snapshot; // world * gin_bulk_bytes; diagnostic first complete bulk
    uint64_t lsa_peer_mask = 0;
    void* lsa_peer_workspaces[kMaxWorldSize]{};
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
    const unsigned* w2_done = nullptr;
    const int32_t* w2_padded = nullptr;
    unsigned w2_blocks = 0;
#endif
};
static_assert(sizeof(CombinePrefixArgs) <= 4096, "Prefix launch argument limit");

__device__ __forceinline__ unsigned prefix_peer_count(const CombinePrefixArgs& args) {
    return args.comm.dev_comm.nRanks - args.slot.lsa_size + __popcll(args.lsa_peer_mask);
}

__device__ __forceinline__ unsigned prefix_peer(const CombinePrefixArgs& args, unsigned index) {
    const unsigned gin_peers = args.comm.dev_comm.nRanks - args.slot.lsa_size;
    if (index < gin_peers)
        return (args.slot.lsa_first_rank + args.slot.lsa_size + index) % args.comm.dev_comm.nRanks;
    // Mask positions are stable throughout this generation: one warp owns each
    // selected peer. Keep the original GIN peer-to-warp assignment unchanged.
    uint64_t mask = args.lsa_peer_mask;
    for (unsigned i = gin_peers; i < index; ++i) mask &= mask - 1;
    return __ffsll(mask) - 1;
}

#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
__device__ __forceinline__ bool prefix_w2_complete(const CombinePrefixArgs& args, unsigned lane) {
    if (!args.w2_done) return false;
    const int32_t padded = *args.w2_padded; // Dispatch joined; stable this generation.
    if (padded < 0 || padded % 16 || unsigned(padded / 16) > args.w2_blocks) return false;
    bool complete = true;
    for (unsigned block = lane; block < unsigned(padded / 16); block += 32) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> ref(
            const_cast<unsigned&>(args.w2_done[block]));
        complete &= ref.load(cuda::memory_order_acquire) == 20;
    }
    return __all_sync(0xffffffffu, complete);
}
#endif

__device__ __forceinline__ uint64_t prefix_now() {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__global__ void prepare_combine_prefix_kernel(CombinePrefixArgs args) {
    const unsigned peers = args.comm.dev_comm.nRanks;
    for (unsigned peer = threadIdx.x; peer < peers; peer += blockDim.x) {
        args.seq[peer] = args.state->seq + 1;
        args.sent[peer] = 0;
    }
    if (args.trace)
        for (unsigned i = threadIdx.x; i < peers * 12; i += blockDim.x) args.trace[i] = 0;
    __syncthreads();
    if (args.trace)
        for (unsigned peer = threadIdx.x; peer < peers; peer += blockDim.x) {
            args.trace[peer * 12] = args.state->seq + 1;
            args.trace[peer * 12 + 2] = prefix_now();
        }
}

__global__ void combine_prefix_send_kernel(CombinePrefixArgs args, uint64_t budget_ns) {
    extern __shared__ __align__(kHeaderBytes) uint8_t smem[];
    const unsigned lane = threadIdx.x % 32;
    const unsigned worker = blockIdx.x * kAllToAllWarps + threadIdx.x / 32;
    const unsigned workers = gridDim.x * kAllToAllWarps;
    const unsigned world = args.comm.dev_comm.nRanks, rank = args.comm.dev_comm.rank;
    const unsigned peers = prefix_peer_count(args);
    const uint64_t seq = args.state->seq + 1;
    const unsigned bank = (seq - 1) % kNumStages;
    const uint64_t start = __shfl_sync(0xffffffffu, prefix_now(), 0), deadline = start + budget_ns;
    const ncclGin gin(args.comm.dev_comm, 0, NCCL_GIN_RESOURCE_SHARING_THREAD);
    const auto team = ncclTeamWorld(args.comm.dev_comm);
    GinSendBuffer buffer;
    buffer.init(smem, args.slot, args.op.tma_row_bytes());
    bool any = false;
    while (__shfl_sync(0xffffffffu, prefix_now(), 0) < deadline) {
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
        // Only ordered whole bulks are committed. Native sends the remainder
        // after the unchanged early/helper/sender joins.
        if (prefix_w2_complete(args, lane)) break;
#endif
        bool complete = true;
        bool cutoff = false;
        for (unsigned i = worker; i < peers; i += workers) {
            const unsigned peer = prefix_peer(args, i);
            const bool is_lsa = args.slot.is_lsa_peer(peer);
            const unsigned count = args.counts[peer];
            const unsigned first = __shfl_sync(0xffffffffu, args.sent[peer], 0);
            if (first == count) continue; // Empty peers remain entirely native.
            complete = false;
            const unsigned rows = min(is_lsa ? args.slot.lsa_bulk_rows : args.slot.gin_bulk_rows, count - first);
            bool ready = true;
            if (lane == 0)
                for (unsigned row = 0; row < rows; ++row) {
                    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ref(
                        const_cast<unsigned&>(args.ready[args.op.recv_peer_row_start[peer] + first + row]));
                    ready &= ref.load(cuda::memory_order_acquire) != 0;
                }
            ready = __shfl_sync(0xffffffffu, ready, 0);
            if (!ready) continue; // Rotate peers, never spin on a single owner.
#if EP_MAGIC_COMBINE_PREFIX_BULK_CUTOFF
            // Stop uniformly before committing a whole bulk. Never cancel
            // copy_bulk or put; their exact prefix remains owned by Combine.
            if (prefix_w2_complete(args, lane)) {
                cutoff = true;
                break;
            }
#endif
            const unsigned src = bank * world + peer, dst = bank * world + rank;
            if (is_lsa) {
                // Payload only. The canonical header/completion remain native.
                // Every writing lane fences its own remote stores before the
                // warp owner commits the exact contiguous local prefix.
                const auto* source = args.op.x_row(peer, first);
                auto* remote = reinterpret_cast<uint4*>(
                    static_cast<uint8_t*>(args.lsa_peer_workspaces[peer])
                    + dst * args.slot.rank_slot_bytes + args.slot.row_offset(peer, first));
                const unsigned vectors = rows * args.slot.row_bytes / sizeof(uint4);
                for (unsigned v = lane; v < vectors; v += 32)
                    st_volatile_global(source[v], remote + v);
                __threadfence_system();
                __syncwarp();
                if (lane == 0) {
                    args.sent[peer] = first + rows;
                    if (args.trace) {
                        auto* t = args.trace + peer * 12;
                        t[0] = seq; t[1] = first + rows; t[2] = start;
                        if (first == 0) t[3] = prefix_now();
                        t[4] = prefix_now();
                    }
                }
                __syncwarp();
                continue;
            }
            auto* staging = static_cast<uint8_t*>(args.comm.send_staging.base) + src * args.slot.rank_slot_bytes;
            if (lane == 0 && first == 0)
                reinterpret_cast<uint4*>(staging)[0] = make_uint4(count, static_cast<uint32_t>(seq), 0, 0);
            buffer.copy_bulk<kMaxWorldSize>(args.op, peer, first, rows,
                                           staging + args.slot.row_offset(peer, first));
            if (lane == 0) {
                const size_t offset = first == 0 ? 0 : args.slot.row_offset(peer, first);
                const size_t bytes = (first == 0 ? kHeaderBytes : 0) + size_t(rows) * args.slot.row_bytes;
                gin.put(team, peer, args.comm.recv_workspace.window, dst * args.slot.rank_slot_bytes + offset,
                        args.comm.send_staging.window, src * args.slot.rank_slot_bytes + offset, bytes);
                args.sent[peer] = first + rows;
                if (args.trace) {
                    auto* t = args.trace + peer * 12;
                    t[0] = seq; t[1] = first + rows; t[2] = start;
                    if (first == 0) t[3] = prefix_now();
                    t[4] = prefix_now();
                }
            }
            __syncwarp();
            any = true;
        }
        if (complete || cutoff) break;
        __nanosleep(64);
    }
    // R38 retains source staging through native Combine and the following
    // Dispatch. Native skips these exact prefix bytes and issues the original
    // strong VA signal on the same context-0 per-peer QP after this kernel join.
    // A peer's following Dispatch cannot start until it consumes that Combine;
    // completing the local following Dispatch therefore retires every old
    // prefix before prepare reuses its source bank. No source is reused here.
    // Default R37 still flushes. Neither path's exit clock proves arrival.
#if !EP_MAGIC_COMBINE_PREFIX_DEFER_FLUSH
    if (lane == 0 && any) gin.flush(ncclCoopThread{});
#endif
    if (lane == 0 && args.trace)
        for (unsigned i = worker; i < peers; i += workers) {
            const unsigned peer = prefix_peer(args, i);
            args.trace[peer * 12 + 5] = prefix_now();
        }
}

__global__ void combine_prefix_observe_kernel(CombinePrefixArgs args, uint64_t budget_ns) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned worker = blockIdx.x * kAllToAllWarps + threadIdx.x / 32;
    const unsigned workers = gridDim.x * kAllToAllWarps;
    const unsigned world = args.comm.dev_comm.nRanks;
    const unsigned peers = prefix_peer_count(args);
    const uint64_t seq = args.state->seq + 1;
    const unsigned bank = (seq - 1) % kNumStages;
    const uint64_t deadline = __shfl_sync(0xffffffffu, prefix_now(), 0) + budget_ns;
    while (__shfl_sync(0xffffffffu, prefix_now(), 0) < deadline) {
        bool complete = true;
        for (unsigned i = worker; i < peers; i += workers) {
            const unsigned peer = prefix_peer(args, i);
            auto* t = args.trace + peer * 12;
            if (__shfl_sync(0xffffffffu, t[9], 0)) continue;
            complete = false;
            auto* recv = static_cast<uint8_t*>(args.comm.recv_workspace.base)
                + (bank * world + peer) * args.slot.rank_slot_bytes;
            unsigned count;
            if (args.slot.is_lsa_peer(peer)) {
                // Local Dispatch counts are the exact expected return counts.
                // The early LSA path deliberately has no current header yet.
                // Match this sentinel-guarded snapshot with sender seq/sent
                // and exact bytes after the unchanged joins.
                count = args.op.dispatch_send_counts[peer];
            } else {
                auto header = ld_volatile_global(reinterpret_cast<const uint2*>(recv));
                header.x = __shfl_sync(0xffffffffu, header.x, 0);
                header.y = __shfl_sync(0xffffffffu, header.y, 0);
                if (header.y != static_cast<uint32_t>(seq)) continue;
                count = header.x;
            }
            if (count == 0 || count > args.op.max_tokens_per_rank) continue;
            const unsigned rows = min(count, args.slot.is_lsa_peer(peer)
                                              ? args.slot.lsa_bulk_rows : args.slot.gin_bulk_rows);
            const unsigned vectors = rows * args.slot.row_bytes / sizeof(uint4);
            const auto* source = reinterpret_cast<const uint4*>(recv + args.slot.row_offset(peer, 0));
            auto* dest = reinterpret_cast<uint4*>(args.snapshot + peer * args.slot.gin_bulk_bytes());
            bool valid = true;
            for (unsigned v = lane; v < vectors; v += 32) {
                const auto value = ld_volatile_global(source + v);
                valid &= !is_magic(value);
                dest[v] = value;
            }
            valid = __all_sync(0xffffffffu, valid);
            if (valid) {
                __threadfence();
                __syncwarp();
                if (lane == 0) {
                    t[6] = seq; t[7] = count; t[8] = rows;
                    t[9] = prefix_now(); t[10] = peer; t[11] = vectors;
                }
            }
        }
        if (complete) break;
        __nanosleep(64);
    }
}
#endif
