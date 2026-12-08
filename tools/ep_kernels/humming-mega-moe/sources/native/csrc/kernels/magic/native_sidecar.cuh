#pragma once

// Experimental protocol. Zero removes all sidecar code from native kernels.
#ifndef EP_MAGIC_NATIVE_SIDECAR
#define EP_MAGIC_NATIVE_SIDECAR 0
#endif

#if EP_MAGIC_NATIVE_SIDECAR
namespace deep_ep::magic::kernels {

struct NativeSidecar {
    ncclWindow_t send_window{}, recv_window{}, control_window{};
    uint8_t* send{};
    uint8_t* recv{};
    uint64_t* control{};
    uint8_t* lsa_recv[kMaxWorldSize]{};
    uint64_t* lsa_control[kMaxWorldSize]{};
    size_t slot_bytes{};
    int32_t *rows{}, *experts{}, *counts{}, *expected{}, *required{};
    unsigned *ready{}, *published{}, *prefix{};
    uint64_t* clock{};
    // Optional consumer generation: [current_epoch, producer_admitted_epoch].
    // The consumer reset runs before the dispatch/compute stream fork.
    unsigned* epoch{};
    unsigned capacity{}, blocks{};
    // Probe builds only: delay final TX bulk of one source -> destination.
    int delay_source = -1, delay_peer = -1;
    uint64_t delay_ns{};
    __host__ __device__ bool enabled() const { return rows != nullptr; }
};

__device__ __forceinline__ uint64_t sidecar_now() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}
__device__ __forceinline__ unsigned sidecar_acquire(const unsigned* ptr) {
    return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
        *const_cast<unsigned*>(ptr)).load(cuda::memory_order_acquire);
}
__device__ __forceinline__ void sidecar_release(unsigned* ptr, unsigned value) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*ptr).store(value, cuda::memory_order_release);
}
__device__ __forceinline__ uint64_t sidecar_seq(uint64_t native_seq) {
    return (native_seq + 1) / 2;
}
__device__ __forceinline__ unsigned sidecar_bank(uint64_t sequence) {
    return (sequence - 1) % 2;
}
__device__ __forceinline__ uint64_t* sidecar_packet(
    uint8_t* base, const NativeSidecar& sc, unsigned world, unsigned bank, unsigned peer) {
    return reinterpret_cast<uint64_t*>(base + (bank * world + peer) * sc.slot_bytes);
}

template <unsigned World>
__device__ __forceinline__ void sidecar_send_lsa(
    const NativeSidecar& sc, const unsigned* counts, unsigned peer, unsigned rank, uint64_t sequence) {
    const unsigned bank = sidecar_bank(sequence);
    auto* src = sidecar_packet(sc.send, sc, World, bank, peer);
    auto* dst = sidecar_packet(sc.lsa_recv[peer], sc, World, bank, rank);
    if (threadIdx.x == 0) {
        src[0] = sequence;
        src[1] = (uint64_t{1} << 32) | counts[peer];
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < counts[peer] + 2; i += blockDim.x)
        dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        st_release_sys_global(sequence, sc.lsa_control[peer] + bank * World + rank);
    __syncthreads();
}

template <unsigned World, typename Team>
__device__ __forceinline__ void sidecar_send_gin(
    const NativeSidecar& sc, const ncclGin& gin, const Team& team,
    unsigned count, unsigned peer, unsigned rank, uint64_t sequence) {
    const unsigned bank = sidecar_bank(sequence);
    auto* src = sidecar_packet(sc.send, sc, World, bank, peer);
    if (threadIdx.x % 32 == 0) {
        src[0] = sequence;
        src[1] = (uint64_t{1} << 32) | count;
        __threadfence();
        gin.put(team, peer, sc.recv_window, (bank * World + rank) * sc.slot_bytes,
                sc.send_window, (bank * World + peer) * sc.slot_bytes,
                (count + 2) * sizeof(uint64_t),
                ncclGin_StrongSignalInc{static_cast<ncclGinSignal_t>(World + bank * World + rank)});
    }
    __syncwarp();
}

template <unsigned World, bool UseGin>
__device__ __forceinline__ unsigned sidecar_recv_count(
    const NativeSidecar& sc, const ncclDevComm_t& comm, unsigned peer,
    unsigned rank, unsigned lsa_first, unsigned lsa_size, uint64_t sequence,
    const unsigned* send_counts) {
    if (peer == rank) return send_counts[rank];
    const unsigned bank = sidecar_bank(sequence);
    if (peer >= lsa_first && peer < lsa_first + lsa_size) {
        while (ld_acquire_sys_global(sc.control + bank * World + peer) != sequence) {}
    } else if constexpr (UseGin) {
        const ncclGin gin(comm, 0, NCCL_GIN_RESOURCE_SHARING_THREAD);
        gin.waitSignal(ncclCoopThread{},
            static_cast<ncclGinSignal_t>(World + bank * World + peer), (sequence + 1) / 2);
    }
    const auto* packet = sidecar_packet(sc.recv, sc, World, bank, peer);
    EP_DEVICE_ASSERT(packet[0] == sequence && (packet[1] >> 32) == 1);
    return static_cast<unsigned>(packet[1]);
}

// One route rule for all three layout passes. Native IDs are signed and may
// contain slots owned by other ranks even when the payload row is local.
template <unsigned World, typename Dispatch>
__device__ __forceinline__ unsigned sidecar_local_expert(
    const NativeSidecar& sc, const Dispatch& op, unsigned rank, unsigned bank,
    unsigned peer, unsigned row, unsigned slot) {
#if EP_MAGIC_NATIVE_SIDECAR >= 5
    const int32_t id = op.recv_topk_ids[
        (op.recv_peer_row_start[peer] + row) * op.row.topk + slot];
    return id >= 0 && static_cast<unsigned>(id) / op.num_local_experts == rank
        ? static_cast<unsigned>(id) % op.num_local_experts : 255u;
#else
    const auto* packet = sidecar_packet(
        peer == rank ? sc.send : sc.recv, sc, World, bank, peer);
    return (packet[row + 2] >> (slot * 8)) & 255u;
#endif
}

template <unsigned World, typename Dispatch>
__device__ void sidecar_helpers(const NativeSidecar& sc, const Dispatch& op,
                               unsigned rank, unsigned helper, uint64_t sequence,
                               const unsigned* recv_counts) {
    __shared__ unsigned histogram[255], offsets[256], cursors[255];
    __shared__ unsigned row_stride, peer_counts[World];
#if EP_MAGIC_NATIVE_SIDECAR >= 3
    __shared__ unsigned sealed_expert, sealed_rows[16], seal_end[World];
#endif
    const unsigned tid = threadIdx.x, bank = sidecar_bank(sequence);
    if (helper == 0) {
#if EP_MAGIC_NATIVE_SIDECAR >= 3
        // Scratch is private until the winning IDs are copied to shared memory.
        // A prefix acquire certifies allocation plus every covered payload row.
        EP_DEVICE_ASSERT(sc.blocks >= op.num_local_experts);
        if (tid == 0) {
            unsigned scanned[World] = {};
            for (unsigned e = 0; e < op.num_local_experts; ++e) histogram[e] = 0;
            sealed_expert = ~0u;
            bool allocated = false;
            do {
                allocated = true;
                for (unsigned peer = 0; peer < World && sealed_expert == ~0u; ++peer) {
                    const unsigned have = sidecar_acquire(sc.prefix + peer);
                    if (have == ~0u) { allocated = false; continue; }
                    for (unsigned row = scanned[peer]; row < have && sealed_expert == ~0u; ++row) {
                        for (unsigned slot = 0; slot < op.row.topk; ++slot) {
                            const unsigned e = sidecar_local_expert<World>(
                                sc, op, rank, bank, peer, row, slot);
                            if (e == 255) continue;
                            EP_DEVICE_ASSERT(e < op.num_local_experts);
                            const unsigned count = histogram[e]++;
                            sc.rows[e * 16 + count] =
                                (op.recv_peer_row_start[peer] + row) * op.row.topk + slot;
                            if (count == 15) { sealed_expert = e; break; }
                        }
                    }
                    scanned[peer] = have;
                }
            } while (sealed_expert == ~0u && !allocated);
            if (sealed_expert != ~0u)
                for (unsigned i = 0; i < 16; ++i)
                    sealed_rows[i] = sc.rows[sealed_expert * 16 + i];
        }
        __syncthreads();
        if (sealed_expert != ~0u) {
            if (tid < 16) sc.rows[tid] = sealed_rows[tid];
            if (tid == 0) {
                sc.experts[0] = sealed_expert;
                sc.expected[0] = 16;
            }
            for (unsigned peer = tid; peer < World; peer += blockDim.x) {
                unsigned end = 0;
                if (sidecar_acquire(sc.prefix + peer) != ~0u) {
                    const unsigned base = op.recv_peer_row_start[peer] * op.row.topk;
                    const unsigned span = recv_counts[peer] * op.row.topk;
                    for (unsigned i = 0; i < 16; ++i) {
                        const unsigned id = sealed_rows[i];
                        if (id >= base && id - base < span)
                            end = max(end, id - base + 1);
                    }
                }
                seal_end[peer] = end;
                sc.required[peer] = end ? 1 + (end - 1) / op.row.topk : 0;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
#if EP_MAGIC_NATIVE_SIDECAR == 4 || EP_MAGIC_NATIVE_SIDECAR == 6
                sc.clock[4] = sidecar_now();
#endif
                sidecar_release(sc.ready, (1u << 18) - 1);
                sc.published[0] = 1;
                sidecar_release(reinterpret_cast<unsigned*>(sc.counts + op.num_local_experts), 16);
                sidecar_release(sc.published + sc.blocks, 1);
            }
        }
#endif
        for (unsigned peer = tid; peer < World; peer += blockDim.x) {
            while (sidecar_acquire(sc.prefix + peer) == ~0u) {}
#if EP_MAGIC_NATIVE_SIDECAR >= 5
            // Allocation publishes count/start; only the final payload prefix
            // permits flattened reads of all native ID rows.
            const unsigned count = recv_counts[peer];
            unsigned have;
            do { have = sidecar_acquire(sc.prefix + peer); }
            while (have == ~0u || have < count);
            peer_counts[peer] = count;
#endif
        }
        __syncthreads();
        // Every count and native physical offset is published by prefix.
        // Flatten peer/row work so short peers do not leave 56 of 64 lanes
        // inactive through 32 sequential packet loops.
#if EP_MAGIC_NATIVE_SIDECAR < 5
        for (unsigned peer = tid; peer < World; peer += blockDim.x)
            peer_counts[peer] = recv_counts[peer];
#endif
        __syncthreads();
        if (tid == 0) {
            row_stride = 0;
            for (unsigned peer = 0; peer < World; ++peer)
                row_stride = max(row_stride, peer_counts[peer]);
        }
        __syncthreads();
        const unsigned n = op.num_local_experts;
        for (unsigned e = tid; e < n; e += blockDim.x) histogram[e] = 0;
        __syncthreads();
        for (unsigned flat = tid; flat < World * row_stride; flat += blockDim.x) {
            const unsigned peer = flat / row_stride, row = flat % row_stride;
            if (row >= peer_counts[peer]) continue;
            for (unsigned slot = 0; slot < op.row.topk; ++slot) {
                const unsigned e = sidecar_local_expert<World>(
                    sc, op, rank, bank, peer, row, slot);
                if (e != 255) { EP_DEVICE_ASSERT(e < n); atomicAdd(histogram + e, 1); }
            }
        }
        __syncthreads();
        if (tid == 0) {
            offsets[0] = 0;
#if EP_MAGIC_NATIVE_SIDECAR >= 3
            if (sealed_expert != ~0u) {
                EP_DEVICE_ASSERT(histogram[sealed_expert] >= 16);
                histogram[sealed_expert] -= 16;
                offsets[0] = 16;
            }
#endif
            for (unsigned e = 0; e < n; ++e) offsets[e + 1] = offsets[e] + align_bytes(histogram[e], 16);
            EP_DEVICE_ASSERT(offsets[n] <= sc.blocks * 16);
        }
        __syncthreads();
        for (unsigned e = tid; e < n; e += blockDim.x) {
            cursors[e] = offsets[e];
            sc.counts[e] = histogram[e];
#if EP_MAGIC_NATIVE_SIDECAR >= 3
            if (e == sealed_expert) sc.counts[e] += 16;
#endif
        }
        for (unsigned i = offsets[0] + tid; i < offsets[n]; i += blockDim.x)
            sc.rows[i] = sc.capacity * op.row.topk;
        for (unsigned e = 0; e < n; ++e)
            for (unsigned b = offsets[e] / 16 + tid; b < offsets[e + 1] / 16; b += blockDim.x) {
                sc.experts[b] = e;
                sc.expected[b] = min(16u, histogram[e] - (b * 16 - offsets[e]));
            }
        __syncthreads();
        for (unsigned flat = tid; flat < World * row_stride; flat += blockDim.x) {
            const unsigned peer = flat / row_stride, row = flat % row_stride;
            if (row >= peer_counts[peer]) continue;
            for (unsigned slot = 0; slot < op.row.topk; ++slot) {
                const unsigned e = sidecar_local_expert<World>(
                    sc, op, rank, bank, peer, row, slot);
                if (e == 255) continue;
                EP_DEVICE_ASSERT(e < n);
#if EP_MAGIC_NATIVE_SIDECAR >= 3
                if (e == sealed_expert && row * op.row.topk + slot < seal_end[peer]) continue;
#endif
                const unsigned output = atomicAdd(cursors + e, 1);
                sc.rows[output] = (op.recv_peer_row_start[peer] + row) * op.row.topk + slot;
                atomicMax(sc.required + output / 16 * World + peer, static_cast<int>(row + 1));
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
#if EP_MAGIC_NATIVE_SIDECAR >= 3
            sidecar_release(reinterpret_cast<unsigned*>(sc.counts + n), offsets[n]);
#else
            sc.counts[n] = offsets[n];
#endif
#if EP_MAGIC_NATIVE_SIDECAR == 2 || EP_MAGIC_NATIVE_SIDECAR == 4 || EP_MAGIC_NATIVE_SIDECAR == 6
            sc.clock[1] = sidecar_now();
#endif
#if EP_MAGIC_NATIVE_SIDECAR >= 3
            sidecar_release(sc.published + sc.blocks, 2);
#else
            sidecar_release(sc.published + sc.blocks, 1); // layout release
#endif
        }
    }
#if EP_MAGIC_NATIVE_SIDECAR >= 3
    while (sidecar_acquire(sc.published + sc.blocks) != 2) {}
    const unsigned blocks = sidecar_acquire(
        reinterpret_cast<unsigned*>(sc.counts + op.num_local_experts)) / 16;
    const unsigned lane = tid % 32, warp = helper + 2 * (tid / 32);
    unsigned remaining = 0;
    for (unsigned b = warp; b < blocks; b += 4)
        if (!(helper == 0 && b == 0 && sealed_expert != ~0u)) ++remaining;
#else
    while (sidecar_acquire(sc.published + sc.blocks) == 0) {}
    const unsigned blocks = sc.counts[op.num_local_experts] / 16;
    const unsigned lane = tid % 32, warp = helper * 2 + tid / 32;
    unsigned remaining = (blocks + 3 - warp) / 4;
#endif
    while (remaining) {
        for (unsigned b = warp; b < blocks; b += 4) {
            bool done = lane == 0 && sc.published[b] != 0;
            done = __shfl_sync(0xffffffffu, done, 0);
            if (done) continue;
            bool ready = true;
            for (unsigned peer = lane; peer < World; peer += 32) {
                const unsigned have = sidecar_acquire(sc.prefix + peer);
#if EP_MAGIC_NATIVE_SIDECAR >= 3
                const unsigned need = static_cast<unsigned>(sc.required[b * World + peer]);
                ready &= need == 0 || (have != ~0u && have >= need);
#else
                ready &= have != ~0u && have >= static_cast<unsigned>(sc.required[b * World + peer]);
#endif
            }
            if (__all_sync(0xffffffffu, ready)) {
                // Carry every lane's acquired payload visibility to publisher lane 0.
                __syncwarp(0xffffffffu);
                if (lane == 0) {
#if EP_MAGIC_NATIVE_SIDECAR == 2 || EP_MAGIC_NATIVE_SIDECAR == 4 || EP_MAGIC_NATIVE_SIDECAR == 6
                    sc.clock[4 + b] = sidecar_now();
#endif
                    sidecar_release(sc.ready + b, (1u << 18) - 1);
                    sc.published[b] = 1;
                }
                --remaining;
            }
        }
    }
#if EP_MAGIC_NATIVE_SIDECAR == 2 || EP_MAGIC_NATIVE_SIDECAR == 4 || EP_MAGIC_NATIVE_SIDECAR == 6
    // Both publisher warps must finish before this CTA contributes its end time.
    __syncthreads();
    if (tid == 0)
        atomicMax(reinterpret_cast<unsigned long long*>(sc.clock + 3), static_cast<unsigned long long>(sidecar_now()));
#endif
}

} // namespace deep_ep::magic::kernels
#endif
