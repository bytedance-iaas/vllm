// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr unsigned kTopK = 6;
constexpr unsigned kWidth = 5120;
constexpr unsigned kSlots = 13;
struct alignas(16) Pack {
  __nv_bfloat16 values[8];
};
constexpr unsigned kPacks = kWidth / 8;
}  // namespace

extern "C" __global__ void partial_bf16(
    const Pack* __restrict__ input, const float* __restrict__ weights,
    const int* __restrict__ ids, unsigned first_expert, const int* num_valid,
    Pack* __restrict__ output, unsigned capacity) {
  const unsigned rows = min(static_cast<unsigned>(*num_valid), capacity);
  const unsigned lane = threadIdx.x % warpSize;
  for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
    // The layout and admission check both use consecutive physical slots.
    const unsigned route = row * kTopK + lane;
    const int id = lane < kTopK ? ids[route] : -1;
    const float weight = lane < kTopK ? weights[route] : 0.f;
    if (!__any_sync(0xffffffff, id >= 0)) continue;
    const unsigned local = __ballot_sync(0xffffffff, id - first_expert < kSlots);
    for (unsigned col = blockIdx.y * blockDim.x + threadIdx.x; col < kPacks;
         col += gridDim.y * blockDim.x) {
      float acc[8] = {};
      for (unsigned mask = local; mask; mask &= mask - 1) {
        const unsigned k = __ffs(mask) - 1;
        const float w = __shfl_sync(0xffffffff, weight, k);
        const Pack src = input[(row * kTopK + k) * kPacks + col];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          acc[j] = __fmaf_rn(__bfloat162float(src.values[j]), w, acc[j]);
      }
      Pack dst;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        dst.values[j] = __float2bfloat16_rn(acc[j]);
      output[row * kPacks + col] = dst;
    }
  }
}
