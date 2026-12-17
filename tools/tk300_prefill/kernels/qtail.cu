// DSV4.1. The projection owns its 64 unpadded heads. RMS normalization
// precedes the projection, so only the last 32 pairs change here.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
using Pair = __nv_bfloat162;
template <unsigned Order>
__device__ __forceinline__ float sum(float x, float c, float y, float s) {
  if constexpr (Order == 0) return __fmaf_rn(x, c, __fmul_rn(y, s));
  if constexpr (Order == 1) return __fmaf_rn(y, s, __fmul_rn(x, c));
  return __fadd_rn(__fmul_rn(x, c), __fmul_rn(y, s));
}
template <unsigned Form, int V>
__global__ void query_tail(Pair* __restrict__ q,
                           const int64_t* __restrict__ pos,
                           const float* __restrict__ cache, unsigned limit) {
  constexpr unsigned W = 32 / V;
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned head = t / W, row = head >> 6, column = (t % W) * V;
  int64_t index = pos[row];
  if (static_cast<uint64_t>(index) >= limit) {
    return;
  }
  const float* cs = cache + index * 64 + column;
  auto* dst = q + head * 256 + 224 + column;
  using Bits = std::conditional_t<V == 4, uint4,
                                  std::conditional_t<V == 2, uint2, unsigned>>;
  Bits input = *reinterpret_cast<const Bits*>(dst);
  Bits c = *reinterpret_cast<const Bits*>(cs);
  Bits s = *reinterpret_cast<const Bits*>(cs + 32);
  Bits result{};
#pragma unroll
  for (unsigned v = 0; v < V; v++) {
    float2 a = __bfloat1622float2(reinterpret_cast<Pair*>(&input)[v]);
    float u = reinterpret_cast<float*>(&c)[v],
          w = reinterpret_cast<float*>(&s)[v];
    auto x = sum<Form % 3>(a.x, u, -a.y, w);
    auto y = sum<Form / 3>(a.x, w, a.y, u);
    reinterpret_cast<Pair*>(&result)[v] = __floats2bfloat162_rn(x, y);
  }
  *reinterpret_cast<Bits*>(dst) = result;
}
extern "C" __attribute__((visibility("default"))) int qtail(cudaStream_t stream,
                                                            Pair* q,
                                                            const int64_t* pos,
                                                            const float* tab,
                                                            int n, int limit) {
  if (!q || !pos || !tab || n <= 0 || n > 4096 || limit < 1 ||
      ((uintptr_t(q) | uintptr_t(tab) | uintptr_t(pos)) & 15))
    return -1;
  constexpr unsigned V = 4, T = 256;
  static_assert(2048 % (V * T) == 0);
  query_tail<0, V><<<n * (2048 / (V * T)), T, 0, stream>>>(q, pos, tab, limit);
  return int(cudaGetLastError());
}
