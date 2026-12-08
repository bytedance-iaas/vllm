// SPDX-License-Identifier: Apache-2.0
// Amortize row metadata and CTA scheduling over multiple quantization groups.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

extern "C" __global__ void partial_int8_loop(
    const __nv_bfloat16* input, const float* weights, const int* ids,
    const int* expert_map, const int* num_valid, uint8_t* packed,
    __nv_bfloat16* diagnostic, unsigned capacity) {
  const unsigned row = blockIdx.x;
  if (row >= capacity || row >= static_cast<unsigned>(*num_valid)) return;
  __shared__ int take[6];
  __shared__ float weight[6];
  __shared__ int any_valid;
  if (threadIdx.x == 0) {
    any_valid = 0;
    #pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
      const int id = ids[row * 6 + k];
      any_valid |= id >= 0;
      take[k] = id >= 0 && expert_map[id] >= 0;
      weight[k] = weights[row * 6 + k];
    }
  }
  __syncthreads();
  if (!any_valid) return;
  const unsigned lane = threadIdx.x & 31;
  for (unsigned group = blockIdx.y * 4 + threadIdx.x / 32;
       group < 40; group += gridDim.y * 4) {
    const unsigned column = group * 128 + lane * 4;
    float acc[4] = {};
    #pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
      if (take[k]) {
        const auto* src = input + (static_cast<size_t>(row) * 6 + k) * 5120 + column;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
          acc[j] = __fmaf_rn(__bfloat162float(src[j]), weight[k], acc[j]);
      }
    }
    float maximum = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const __nv_bfloat16 rounded = __float2bfloat16_rn(acc[j]);
      acc[j] = __bfloat162float(rounded);
      if (diagnostic) diagnostic[static_cast<size_t>(row) * 5120 + column + j] = rounded;
      maximum = fmaxf(maximum, fabsf(acc[j]));
    }
    #pragma unroll
    for (unsigned offset = 16; offset; offset >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const float scale = maximum == 0 ? 1.f : __fdiv_rn(maximum, 127.f);
    uint32_t bytes = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const int value = max(-127, min(127, __float2int_rn(__fdiv_rn(acc[j], scale))));
      bytes |= static_cast<uint32_t>(static_cast<uint8_t>(value)) << (j * 8);
    }
    auto* dst = packed + static_cast<size_t>(row) * 5280;
    *reinterpret_cast<uint32_t*>(dst + column) = bytes;
    if (lane == 0) reinterpret_cast<float*>(dst + 5120)[group] = scale;
  }
}
