#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using Vec = uint4;
union Pack {
  Vec data;
  unsigned short h[8];
};

// The PCIe adapter has already turned every nonlocal or padded route into -1.
// Assign four contiguous 16-byte vectors to each lane, 160 threads per row.
template <bool check, bool skip>
__global__ __launch_bounds__(160) void route_gather(
    const Vec* __restrict__ input, const int64_t* __restrict__ ids,
    const float* __restrict__ weights, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ map, Vec* __restrict__ out, int* bad,
    int input_rows, int experts) {
  const int row = blockIdx.x, lane = threadIdx.x % 32;
  const int k = row * 6 + lane;
  int id = lane < 6 ? static_cast<int>(ids[k]) : -1;
  if (map && id >= 0) id = id < experts ? map[id] : -1;
  unsigned mask = __ballot_sync(0xffffffff, id >= 0);
  if (!mask && skip) return;
  const int source = id >= 0 ? perm[k] : 0;
  const float w = id >= 0 ? weights[k] : 0.f;
  float acc[4][8] = {};
  while (mask) {
    int j = __ffs(mask) - 1;
    int src = __shfl_sync(0xffffffff, source, j);
    float mult = __shfl_sync(0xffffffff, w, j);
    mask &= mask - 1;
    if (static_cast<unsigned>(src) >= input_rows) {
      if (check && !threadIdx.x) atomicAdd(bad + 1, 1);
      continue;
    }
    Pack x[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
      x[i].data = input[src * 640 + threadIdx.x + i * 160];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int n = 0; n < 8; n++)
        acc[i][n] = __fmaf_rn(__uint_as_float(unsigned(x[i].h[n]) << 16), mult,
                              acc[i][n]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int dst = row * 640 + threadIdx.x + i * 160;
    Pack y;
#pragma unroll
    for (int n = 0; n < 8; n++)
      y.h[n] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][n]));
    if constexpr (check) {
      Vec x = out[dst];
      if ((x.x != y.data.x) | (x.y != y.data.y) | (x.z != y.data.z) |
          (x.w != y.data.w))
        atomicAdd(bad, 1);
    } else
      out[dst] = y.data;
  }
}
extern "C" int gather5120(cudaStream_t stream, const Vec* input,
                          const int64_t* ids, const float* weights,
                          const int32_t* perm, const int32_t* map, Vec* out,
                          int* bad, int m, int n, int experts, int mode) {
  if (n <= 0 || n > 16384 || m <= 0 || m > 200000) return -1;
  auto op = mode == 0   ? route_gather<true, false>
            : mode == 1 ? route_gather<false, false>
                        : route_gather<false, true>;
  op<<<n, 160, 0, stream>>>(input, ids, weights, perm, map, out, bad, m,
                            experts);
  return cudaGetLastError();
}
