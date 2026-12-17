// A destination GPU returns its own rows in BF16. Peer packets occupy the
// first 2880 bytes of a 10240-byte row. No additional live routing buffers.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace fastwire {
__device__ __forceinline__ unsigned pair_half(float lo, float hi) {
  unsigned x;
  asm("{ .reg .b8 t; .reg .b32 h; cvt.rn.f16x2.f32 h,%1,%2; "
      "cvt.rn.satfinite.e2m1x2.f16x2 t,h; cvt.u32.u8 %0,t; }"
      : "=r"(x)
      : "f"(hi), "f"(lo));
  return x;
}
__device__ __forceinline__ float inverse(float s) {
  float inv;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(s));
  return inv;
}
}  // namespace fastwire

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace pack6 {
union Word {
  uint4 value;
  unsigned short bits[8];
};
__device__ __forceinline__ float unpack(unsigned x) {
  return __uint_as_float(x << 16);
}
__device__ __forceinline__ void encode(Word w, uint4* dst, unsigned b,
                                       unsigned lane) {
  float m = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(unpack(w.bits[i])));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1, 4));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2, 4));
  float scale =
      __bfloat162float(__float2bfloat16_rn(fmaxf(m * (1.f / 6.f), 1.e-20f)));
  float inv = fastwire::inverse(scale);
  unsigned data = 0;
#pragma unroll
  for (int k = 0; k < 4; k++)
    data |= fastwire::pair_half(unpack(w.bits[2 * k]) * inv,
                                unpack(w.bits[2 * k + 1]) * inv)
            << (8 * k);
  reinterpret_cast<unsigned*>(dst + b * 8)[(lane & 7) * 4 + (lane >> 3)] = data;
  // Sender warp order in the established compact wire layout.
  if (!(lane & 3))
    reinterpret_cast<unsigned short*>(dst + 160 + (b & 1) * 10 +
                                      b / 2)[lane >> 2] =
        __float_as_uint(scale) >> 16;
}

template <int W, int Items, bool Strided>
__global__ __launch_bounds__(32 * W) void gather(
    const uint4* __restrict__ act, const int64_t* __restrict__ ids,
    const float* __restrict__ weights, const int* __restrict__ perm,
    const int* __restrict__ em, uint4* __restrict__ out,
    const unsigned* __restrict__ local_start,
    const unsigned* __restrict__ local_size, int m, int experts, int offset) {
  static_assert(20 % (W * Items) == 0);
  int tid = threadIdx.x, lane = tid % 32;
  int row = offset + blockIdx.x;
  int pos = row * 6 + lane;
  int id = lane < 6 ? int(ids[pos]) : -1;
  if (em && id >= 0) id = id < experts ? em[id] : -1;
  unsigned valid = __ballot_sync(0xffffffffu, id >= 0);
  if (!valid) return;
  const int src = id >= 0 ? perm[pos] : 0;
  const float weight = id >= 0 ? weights[pos] : 0;
  bool local = unsigned(row) - *local_start < *local_size;
  uint4* dst = out + blockIdx.x * 640;
#pragma unroll 1
  for (int j = 0; j < 20 / (W * Items); j++) {
    int grp[Items];
#pragma unroll
    for (int i = 0; i < Items; i++) {
      grp[i] =
          j * W * Items + (Strided ? tid / 32 + i * W : tid / 32 * Items + i);
    }
    float a[Items][8] = {};
    unsigned mask = valid;
    while (mask) {
      int k = __ffs(mask) - 1;
      int r = __shfl_sync(0xffffffffu, src, k);
      float w = __shfl_sync(0xffffffffu, weight, k);
      mask &= mask - 1;
      if (unsigned(r) >= unsigned(m)) continue;
      Word x[Items];
#pragma unroll
      for (int i = 0; i < Items; i++)
        x[i].value = act[r * 640 + grp[i] * 32 + lane];
#pragma unroll
      for (int i = 0; i < Items; i++)
#pragma unroll
        for (int k = 0; k < 8; k++)
          a[i][k] = __fmaf_rn(unpack(x[i].bits[k]), w, a[i][k]);
    }
#pragma unroll
    for (int i = 0; i < Items; i++) {
      Word z;
#pragma unroll
      for (int k = 0; k < 8; k += 2)
        *reinterpret_cast<__nv_bfloat162*>(&z.bits[k]) =
            __floats2bfloat162_rn(a[i][k], a[i][k + 1]);
      if (local)
        dst[grp[i] * 32 + lane] = z.value;
      else
        encode(z, dst, grp[i], lane);
    }
  }
}
}  // namespace pack6
extern "C" __attribute__((visibility("default"))) int combine_input(
    cudaStream_t stream, const uint4* a, const int64_t* ids,
    const float* weights, const int* perm, const int* em, uint4* out,
    const unsigned* first, const unsigned* count, int m, int n, int experts) {
  constexpr int offset = 0, code = 4;
  if (n <= 0 || offset < 0 || offset + n > 16384 || m <= 0 || m > 200000 ||
      !first || !count)
    return -1;
#define CODE(c, W, N, S)                                                   \
  case c:                                                                  \
    pack6::gather<W, N, S><<<n, 32 * W, 0, stream>>>(                      \
        a, ids, weights, perm, em, out, first, count, m, experts, offset); \
    break
  switch (code) {
    CODE(4, 2, 5, true);
    default:
      return -2;
  }
  return int(cudaGetLastError());
}
