// Four residual streams. Preserve the ordered FP32 multiply-adds before
// converting to BF16.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using bf = __nv_bfloat16;
constexpr int H = 5120;
template <int V>
struct alignas(2 * V) Vec {
  bf data[V];
};
struct alignas(16) Coeff {
  float v[4];
};
template <int V, int Threads, int Columns, int MinBlocks = 1,
          bool Striped = false>
__global__ void __launch_bounds__(Threads, MinBlocks)
    mix4(const Coeff* __restrict__ a, const Vec<V>* __restrict__ b,
         const Coeff* __restrict__ c, const Vec<V>* __restrict__ d,
         Vec<V>* __restrict__ out, int n) {
  static_assert(H % (Columns * V) == 0);
  constexpr int W = H / V, Block = Columns;
  const int row = Striped ? blockIdx.x % n : blockIdx.x / (W / Block);
  const int col = (Striped ? blockIdx.x / n : blockIdx.x % (W / Block)) * Block;
  const Coeff post = c[row];
  Coeff mix[4];
#pragma unroll
  for (int i = 0; i < 4; i++) mix[i] = a[row * 4 + i];
#pragma unroll
  for (int t = 0; t < Block; t += Threads) {
    const int j = threadIdx.x + t;
    if constexpr (Block % Threads != 0)
      if (j >= Block) continue;
    const int x = row * 4 * W + col + j;
    Vec<V> v[4];
    const Vec<V> delta = d[row * W + col + j];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = b[x + i * W];
    float z[4][V], dx[V];
#pragma unroll
    for (int l = 0; l < V; l++) {
      dx[l] = __bfloat162float(delta.data[l]);
#pragma unroll
      for (int i = 0; i < 4; i++) z[i][l] = __bfloat162float(v[i].data[l]);
    }
#pragma unroll
    for (int o = 0; o < 4; o++) {
      Vec<V> result;
#pragma unroll
      for (int l = 0; l < V; l += 2) {
        // TileLang emits FMUL for the first residual and FFMA for the layer
        // input.
        float f = __fmul_rn(z[0][l], mix[0].v[o]);
        f = __fmaf_rn(dx[l], post.v[o], f);
        float g = __fmul_rn(z[0][l + 1], mix[0].v[o]);
        g = __fmaf_rn(dx[l + 1], post.v[o], g);
#pragma unroll
        for (int i = 1; i < 4; i++) {
          f = __fmaf_rn(mix[i].v[o], z[i][l], f);
          g = __fmaf_rn(mix[i].v[o], z[i][l + 1], g);
        }
        *reinterpret_cast<__nv_bfloat162*>(&result.data[l]) =
            __floats2bfloat162_rn(f, g);
      }
      out[x + o * W] = result;
    }
  }
}
extern "C" __attribute__((visibility("default"))) int post(
    void* stream, const Coeff* a, const void* b, const Coeff* c, const void* d,
    void* out, int n) {
  if (n <= 0 || n > 16384 ||
      ((uintptr_t(a) | uintptr_t(b) | uintptr_t(c) | uintptr_t(d) |
        uintptr_t(out)) &
       15))
    return -1;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mix4<8, 160, 160, 4, false><<<n*(H / (8 * 160)), 160, 0, s>>>(
      a, (const Vec<8>*)b, c, (const Vec<8>*)d, (Vec<8>*)out, n);
  return int(cudaGetLastError());
}
