#pragma once
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef NATIVE_PARTIAL_DIAGNOSTIC
#define NATIVE_PARTIAL_DIAGNOSTIC 0
#endif
#ifndef NATIVE_PARTIAL_ROTATING
#define NATIVE_PARTIAL_ROTATING 0
#endif

__device__ __forceinline__ unsigned partial_acquire(const unsigned *p) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
      *const_cast<unsigned *>(p)).load(cuda::memory_order_acquire);
}

extern "C" __global__ void native_partial_reset(
    int *route_blocks, unsigned *row_ready, uint64_t *clocks,
    unsigned capacity, unsigned topk) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < capacity * topk) route_blocks[i] = -1;
  if (i < capacity) {
    row_ready[i] = 0;
#if NATIVE_PARTIAL_DIAGNOSTIC
    clocks[i] = 0;
#endif
  }
}

// Called after Dispatch has sealed the layout. Each local route occurs once.
extern "C" __global__ void native_partial_map(
    const unsigned *routes, const unsigned *padded, int *route_blocks,
    unsigned route_capacity) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < *padded;
       i += gridDim.x * blockDim.x) {
    unsigned route = routes[i];
    if (route < route_capacity) route_blocks[route] = i / 16;
  }
}

extern "C" __global__ __launch_bounds__(256) void native_partial_rows(
    const __nv_bfloat16 *input, const float *weights, __nv_bfloat16 *output,
    const int *ids, const int *expert_map, const int *num_valid,
    const int *route_blocks, const unsigned *done2, unsigned *row_ready,
    uint64_t *clocks, unsigned capacity, unsigned topk, unsigned hidden) {
  __shared__ unsigned take[6], any_valid;
  __shared__ float weight[6];
#if NATIVE_PARTIAL_ROTATING
  __shared__ uint64_t start;
  __shared__ bool repeat;
  if (threadIdx.x == 0)
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  __syncthreads();
  for (;;) {
  bool unfinished = false;
#endif
  for (unsigned row = blockIdx.x; row < capacity; row += gridDim.x) {
    if (row >= static_cast<unsigned>(*num_valid)) break;
    if (threadIdx.x == 0) {
      any_valid = 0;
#if NATIVE_PARTIAL_ROTATING
      bool ready = partial_acquire(row_ready + row) == 0;
#endif
      for (unsigned slot = 0; slot < topk; ++slot) {
        int id = ids[row * topk + slot];
        any_valid |= id >= 0;
        take[slot] = id >= 0 && expert_map[id] >= 0;
        weight[slot] = weights[row * topk + slot];
        if (take[slot]) {
          int block = route_blocks[row * topk + slot];
          if (block < 0) asm volatile("trap;");
          // Acquire the complete W2 tile-store chain, including early owners.
#if NATIVE_PARTIAL_ROTATING
          ready &= partial_acquire(done2 + block) == 20;
#else
          while (partial_acquire(done2 + block) != 20) __nanosleep(64);
#endif
        }
      }
#if NATIVE_PARTIAL_ROTATING
      if (!ready) any_valid = 0;
#endif
    }
    __syncthreads();
#if NATIVE_PARTIAL_ROTATING
    unfinished |= !any_valid && partial_acquire(row_ready + row) == 0;
#endif
    if (any_valid) {
      for (unsigned col = threadIdx.x; col < hidden; col += blockDim.x) {
        float acc = 0.0f;
        for (unsigned slot = 0; slot < topk; ++slot)
          if (take[slot])
            acc = fmaf(__bfloat162float(input[(row * topk + slot) * hidden + col]),
                       weight[slot], acc);
        output[row * hidden + col] = __float2bfloat16_rn(acc);
      }
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) {
#if NATIVE_PARTIAL_DIAGNOSTIC
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        clocks[row] = now;
#endif
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(row_ready[row]).store(
            1u, cuda::memory_order_release);
      }
    }
    __syncthreads();
  }
#if NATIVE_PARTIAL_ROTATING
  if (threadIdx.x == 0) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    repeat = unfinished && now - start < 160000;
  }
  __syncthreads();
  if (!repeat) break;
  __nanosleep(64);
  }
#endif
}
