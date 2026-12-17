// SM120, exclusive BF16 attention output. Rotate the 64-wide suffix in place.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
template <int F>
__device__ __forceinline__ float rot(float x, float c, float y, float s) {
  if constexpr (F == 0) return __fmaf_rn(x, c, __fmul_rn(y, s));
  if constexpr (F == 1) return __fmaf_rn(y, s, __fmul_rn(x, c));
  return __fadd_rn(__fmul_rn(x, c), __fmul_rn(y, s));
}
template <int F, typename Index>
__global__ void rotate(__nv_bfloat162* x, const Index* pos, const float* tab,
                       int stride, int n) {
  const int entry = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int row = entry >> 6, lane = threadIdx.x & 31;
  if (row >= n) return;
  auto angle = tab + ((size_t)pos[row]) * stride + lane;
  float c = angle[0], s = angle[32];
  auto dst = x + (size_t)entry * 256 + 224 + lane;
  const float2 a = __bfloat1622float2(*dst);
  *dst = __floats2bfloat162_rn(rot<F>(a.x, c, a.y, s), rot<F>(a.y, c, -a.x, s));
}
extern "C" __attribute__((visibility("default"))) int rotate_out(
    void* stream, __nv_bfloat162* x, const void* pos, const float* table,
    int stride, int n, int dtype) {
  if (dtype == 8)
    rotate<0, int64_t><<<n * 8, 256, 0, (cudaStream_t)stream>>>(
        x, (const int64_t*)pos, table, stride, n);
  else
    rotate<0, int32_t><<<n * 8, 256, 0, (cudaStream_t)stream>>>(
        x, (const int32_t*)pos, table, stride, n);
  return cudaGetLastError();
}
