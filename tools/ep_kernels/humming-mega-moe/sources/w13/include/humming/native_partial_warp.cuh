#pragma once
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef NATIVE_PARTIAL_WARP_DIAGNOSTIC
#define NATIVE_PARTIAL_WARP_DIAGNOSTIC 0
#endif

// Device-scope publication is consumed by the unchanged P2P sender. Each
// output writer fences before the owner releases READY; a claim is never READY.
__device__ __forceinline__ unsigned pw_acquire(const unsigned *p) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
      *const_cast<unsigned *>(p)).load(cuda::memory_order_acquire);
}
__device__ __forceinline__ uint64_t pw_clock() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
__device__ __forceinline__ void pw_publish(
    unsigned *state, uint64_t *clocks, unsigned *publications, unsigned row) {
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
  clocks[row] = pw_clock();
  atomicAdd(publications + row, 1u);
#endif
  cuda::atomic_ref<unsigned, cuda::thread_scope_device>(state[row]).store(
      1u, cuda::memory_order_release);
}

extern "C" __global__ void native_partial_warp_reset(
    int *route_blocks, unsigned *row_state, uint64_t *clocks,
    unsigned *publications, uint64_t *stats, unsigned capacity, unsigned topk) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < capacity * topk) route_blocks[i] = -1;
  if (i < capacity) {
    row_state[i] = 0;
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
    clocks[i] = 0;
    publications[i] = 0;
#endif
  }
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
  // Per early CTA: start, exit, last-pass start/end, probes, publications.
  // Final two words: finish entry READY rows and actually computed rows.
  if (i < 20) stats[i] = 0;
#endif
}

extern "C" __global__ void native_partial_warp_map(
    const unsigned *routes, const unsigned *padded, int *route_blocks,
    unsigned route_capacity) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < *padded;
       i += gridDim.x * blockDim.x) {
    unsigned route = routes[i];
    if (route < route_capacity) route_blocks[route] = i / 16;
  }
}

extern "C" __global__ __launch_bounds__(256) void native_partial_warp_early(
    const __nv_bfloat16 *input, const float *weights, __nv_bfloat16 *output,
    const int *ids, const int *expert_map, const int *num_valid,
    const int *route_blocks, const unsigned *done2, unsigned *row_state,
    uint64_t *clocks, unsigned *publications, uint64_t *stats,
    unsigned capacity, unsigned topk, unsigned hidden, uint64_t budget_ns) {
  __shared__ uint64_t start;
  if (threadIdx.x == 0) {
    start = pw_clock();
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
    stats[blockIdx.x * 6] = start;
#endif
  }
  __syncthreads();
  constexpr unsigned mask = 0xffffffffu;
  unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  unsigned global_warp = blockIdx.x * 8 + warp, stride = gridDim.x * 8;
  unsigned valid = min(capacity, static_cast<unsigned>(*num_valid));
  uint64_t probes = 0, published = 0, pass_start = 0, pass_end = 0;
  bool expired = false;
  while (!expired) {
    bool unfinished = false;
    if (lane == 0) pass_start = pw_clock();
    for (unsigned row = global_warp; row < valid; row += stride) {
      unsigned stop = lane == 0 && pw_clock() - start >= budget_ns;
      if (__shfl_sync(mask, stop, 0)) { expired = true; break; }
      unsigned state = lane == 0 ? pw_acquire(row_state + row) : 0;
      state = __shfl_sync(mask, state, 0);
      if (state == 1) continue;
      if (state == 2) asm volatile("trap;");  // Static warp ownership.
      if (lane == 0) ++probes;
      unsigned own_take = 0, ready = 1;
      float own_weight = 0.0f;
      if (lane < topk) {
        int id = ids[row * topk + lane];
        own_take = id >= 0 && expert_map[id] >= 0;
        own_weight = weights[row * topk + lane];
        if (own_take) {
          int block = route_blocks[row * topk + lane];
          if (block < 0) asm volatile("trap;");
          ready = pw_acquire(done2 + block) == 20;
        }
      }
      if (!__all_sync(mask, ready)) { unfinished = true; continue; }
      // Metadata probing may consume the remaining budget. Do not start a
      // new owned row after expiry; a row already claimed must finish.
      stop = lane == 0 && pw_clock() - start >= budget_ns;
      if (__shfl_sync(mask, stop, 0)) { expired = true; break; }
      unsigned claimed = 0;
      if (lane == 0)
        claimed = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
            row_state[row]).compare_exchange_strong(
                state, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire);
      if (!__shfl_sync(mask, claimed, 0)) asm volatile("trap;");
      unsigned take[6];
      float weight[6];
#pragma unroll
      for (unsigned slot = 0; slot < 6; ++slot) {
        take[slot] = __shfl_sync(mask, own_take, slot);
        weight[slot] = __shfl_sync(mask, own_weight, slot);
      }
      for (unsigned col = lane; col < hidden; col += 32) {
        float acc = 0.0f;
#pragma unroll
        for (unsigned slot = 0; slot < 6; ++slot)
          if (take[slot])
            acc = fmaf(__bfloat162float(input[(row * topk + slot) * hidden + col]),
                       weight[slot], acc);
        output[row * hidden + col] = __float2bfloat16_rn(acc);
      }
      __threadfence();
      __syncwarp(mask);
      if (lane == 0) {
        pw_publish(row_state, clocks, publications, row);
        ++published;
      }
      __syncwarp(mask);
    }
    if (lane == 0) pass_end = pw_clock();
    if (!unfinished || expired) break;
    __nanosleep(64);
  }
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
  if (lane == 0) {
    unsigned offset = blockIdx.x * 6;
    atomicMax(reinterpret_cast<unsigned long long *>(stats + offset + 1), pw_clock());
    atomicMax(reinterpret_cast<unsigned long long *>(stats + offset + 2), pass_start);
    atomicMax(reinterpret_cast<unsigned long long *>(stats + offset + 3), pass_end);
    atomicAdd(reinterpret_cast<unsigned long long *>(stats + offset + 4), probes);
    atomicAdd(reinterpret_cast<unsigned long long *>(stats + offset + 5), published);
  }
#endif
}

// This entry runs only after joining W2 and the finite early helper. It must
// never poll completion counters or inspect metadata for an already READY row.
extern "C" __global__ __launch_bounds__(256) void native_partial_warp_finish(
    const __nv_bfloat16 *input, const float *weights, __nv_bfloat16 *output,
    const int *ids, const int *expert_map, const int *num_valid,
    unsigned *row_state, uint64_t *clocks, unsigned *publications, uint64_t *stats,
    unsigned capacity, unsigned topk, unsigned hidden) {
  unsigned row = blockIdx.x;
  if (row >= capacity || row >= static_cast<unsigned>(*num_valid)) return;
  __shared__ unsigned state, take[6];
  __shared__ float weight[6];
  if (threadIdx.x == 0) state = pw_acquire(row_state + row);
  __syncthreads();
  if (state == 1) {
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
    if (threadIdx.x == 0)
      atomicAdd(reinterpret_cast<unsigned long long *>(stats + 18), 1ull);
#endif
    return;
  }
  if (state != 0) asm volatile("trap;");
  if (threadIdx.x == 0) {
    unsigned expected = 0;
    if (!cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
            row_state[row]).compare_exchange_strong(
            expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire))
      asm volatile("trap;");
#if NATIVE_PARTIAL_WARP_DIAGNOSTIC
    atomicAdd(reinterpret_cast<unsigned long long *>(stats + 19), 1ull);
#endif
  }
  if (threadIdx.x < 6) {
    unsigned slot = threadIdx.x;
    int id = slot < topk ? ids[row * topk + slot] : -1;
    take[slot] = id >= 0 && expert_map[id] >= 0;
    weight[slot] = slot < topk ? weights[row * topk + slot] : 0.0f;
  }
  __syncthreads();
  for (unsigned col = threadIdx.x; col < hidden; col += blockDim.x) {
    float acc = 0.0f;
#pragma unroll
    for (unsigned slot = 0; slot < 6; ++slot)
      if (take[slot])
        acc = fmaf(__bfloat162float(input[(row * topk + slot) * hidden + col]),
                   weight[slot], acc);
    output[row * hidden + col] = __float2bfloat16_rn(acc);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) pw_publish(row_state, clocks, publications, row);
}
