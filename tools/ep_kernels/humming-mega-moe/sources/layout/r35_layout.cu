// SPDX-License-Identifier: Apache-2.0
// One CTA, warp-aggregated per-expert counts and disjoint per-warp scatter.
// Expert route order is warp-major; each expert keeps the same route multiset.
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256)
void r35_dep32_layout_warp(const int32_t* raw_ids, const int32_t* psum,
                          int32_t* live, int32_t* sorted_ids,
                          int32_t* block_ids, int32_t* padded,
                          int32_t* w13_locks, int32_t rank,
                          int32_t capacity) {
  constexpr int Experts = 13, Warps = 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int routes = capacity * 6;
  const int sorted = (routes + Experts * 15 + 15) / 16 * 16;
  const int blocks = sorted / 16;
  const int rows = psum[31], base = rank * Experts;
  if (rows < 0 || rows > capacity) asm volatile("trap;");
  const int active = rows * 6;
  extern __shared__ int ids[];
  __shared__ int warp_counts[Warps * Experts];
  __shared__ int offsets[Experts + 1];
  if (tid < Warps * Experts) warp_counts[tid] = 0;
  for (int i = tid; i < routes; i += 256) {
    const int id = i < active ? raw_ids[i] : -1;
    if (i < active) ids[i] = id;
    live[i] = id;
  }
  for (int i = tid; i < sorted; i += 256) sorted_ids[i] = routes;
  for (int i = tid; i < blocks; i += 256) block_ids[i] = -1;
  if (tid < 242) w13_locks[tid] = 0;
  __syncthreads();
  // All lanes execute every warp operation, including a partial final tile.
  for (int start = warp * 32; start < active; start += 256) {
    const int id = start + lane < active ? ids[start + lane] : -1;
    const int e = id >= base && id < base + Experts ? id - base : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1)
      atomicAdd(warp_counts + warp * Experts + e, __popc(peers));
  }
  __syncthreads();
  if (tid == 0) {
    int cursor = 0;
    for (int e = 0; e < Experts; ++e) {
      offsets[e] = cursor;
      int count = 0;
      for (int w = 0; w < Warps; ++w) {
        const int index = w * Experts + e;
        const int n = warp_counts[index];
        warp_counts[index] = count;
        count += n;
      }
      cursor += (count + 15) / 16 * 16;
    }
    offsets[Experts] = cursor;
    padded[0] = cursor;
  }
  __syncthreads();
  for (int start = warp * 32; start < active; start += 256) {
    const int id = start + lane < active ? ids[start + lane] : -1;
    const int e = id >= base && id < base + Experts ? id - base : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int leader = __ffs(peers) - 1;
    int first = 0;
    if (e >= 0 && lane == leader)
      first = atomicAdd(warp_counts + warp * Experts + e, __popc(peers));
    first = __shfl_sync(0xffffffffu, first, leader);
    if (e >= 0)
      sorted_ids[offsets[e] + first + __popc(peers & ((1u << lane) - 1))] = start + lane;
  }
  for (int e = warp; e < Experts; e += Warps)
    for (int block = offsets[e] / 16 + lane; block < offsets[e+1] / 16; block += 32)
      block_ids[block] = e;
}
