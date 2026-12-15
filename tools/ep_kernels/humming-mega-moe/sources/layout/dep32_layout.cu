// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256)
void dep32_layout(const int32_t* raw_ids, const int32_t* psum,
                 int32_t* live, int32_t* sorted_ids,
                 int32_t* block_ids, int32_t* padded,
                 int32_t* w13_locks, int32_t rank, int32_t capacity) {
  constexpr int Experts = 13, Warps = 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rows = psum[31], base = rank * Experts;
  if (rows < 0 || rows > capacity) asm volatile("trap;");
  const int active = rows * 6;
  extern __shared__ int slots[];
  __shared__ int counts[Warps * Experts];
  __shared__ int offsets[Experts];
  if (tid < Warps * Experts) counts[tid] = 0;
  if (tid < 242) w13_locks[tid] = 0;
  __syncthreads();

  for (int start = warp * 32; start < active; start += 256) {
    const int i = start + lane;
    const int id = i < active ? raw_ids[i] : -1;
    if (i < active) live[i] = id;
    const int e = id >= base && id < base + Experts ? id - base : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int leader = __ffs(peers) - 1;
    int first = 0;
    if (e >= 0 && lane == leader)
      first = atomicAdd(counts + warp * Experts + e, __popc(peers));
    first = __shfl_sync(0xffffffffu, first, leader);
    // At most 32 * 96 * 6 routes. Keep the warp-local index from the count pass.
    if (i < active)
      slots[i] = e < 0 ? -1 : (e << 16) |
          (first + __popc(peers & ((1u << lane) - 1)));
  }
  __syncthreads();

  // Prefix over warps within each expert, then over the padded expert sizes.
  // Only the tail of each M16 tile needs sentinel stores.
  if (warp == 0) {
    int count = 0;
    if (lane < Experts) {
#pragma unroll
      for (int w = 0; w < Warps; ++w) {
        int& value = counts[w * Experts + lane];
        int n = value;
        value = count;
        count += n;
      }
    }
    const int span = (count + 15) / 16 * 16;
    int end = span;
#pragma unroll
    for (int d = 1; d < 16; d *= 2) {
      const int prev = __shfl_up_sync(0xffffffffu, end, d);
      if (lane >= d) end += prev;
    }
    if (lane == Experts - 1) padded[0] = end;
    if (lane < Experts) {
      offsets[lane] = end - span;
      for (int i = end - span + count; i < end; ++i)
        sorted_ids[i] = capacity * 6;
      for (int b = (end - span) / 16; b < end / 16; ++b)
        block_ids[b] = lane;
    }
  }
  __syncthreads();

  for (int i = tid; i < active; i += 256) {
    const int packed = slots[i];
    if (packed < 0) continue;
    const int e = packed >> 16;
    sorted_ids[offsets[e] + counts[warp * Experts + e] + (packed & 0xffff)] = i;
  }
}
