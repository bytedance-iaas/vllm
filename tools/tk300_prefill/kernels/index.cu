#include <cuda_runtime.h>
#include <cstdint>
#include <deep_gemm/mma/sm120.cuh>

template <int B, int W, int Stages, int Layout>
__global__ void __launch_bounds__(W * 32, 1)
    index_score(const unsigned* __restrict__ q, const unsigned* __restrict__ sq,
                const unsigned* __restrict__ k, const unsigned* __restrict__ sk,
                const float* __restrict__ weights,
                const unsigned* __restrict__ starts,
                const unsigned* __restrict__ ends, float* __restrict__ y,
                unsigned m, unsigned n, unsigned ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using namespace deep_gemm::mma::sm120;
  __shared__ __align__(128) unsigned work[W][Stages ? Stages : 1][256];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2,
            t = lane & 3;
  const unsigned row = blockIdx.x * B;
  unsigned start[B], end[B];
  unsigned first = n, last = 0;
  #pragma unroll
  for (int i = 0; i < B; i++) {
    unsigned r = min(row + i, m - 1);
    start[i] = starts[r];
    end[i] = ends[r];
    first = min(first, start[i]);
    last = max(last, end[i]);
  }
  if (first >= last) return;
  const unsigned lo = first & ~15u;
  const unsigned all = (last - lo + 15u) / 16u;
  const unsigned wa = blockIdx.y * W + warp;
  const unsigned nw = gridDim.y * W;
  const unsigned j0 = all * wa / nw, j1 = all * (wa + 1) / nw;
  if (j1 <= j0) return;
  const unsigned base = lo + 16 * j0, cnt = j1 - j0;
  auto issue = [&](int stage, unsigned id) {
    if constexpr (Stages > 0) {
      auto dst = work[warp][stage];
  #pragma unroll
      for (int s = 0; s < 2; s++) {
        int r = lane / 4 + s * 8;
        int off = lane & 3;
        unsigned u = base + id * 16 + r;
        unsigned valid = (u < n && id < cnt) ? 16 : 0;
        auto src = k + (valid ? u * 16 + off * 4 : 0);
        const int flip = Layout == 0 ? ((r >> 1) & 3) : (r & 3);
        unsigned ptr =
            unsigned(__cvta_generic_to_shared(dst + r * 16 + 4 * (off ^ flip)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ptr),
                     "l"(src), "r"(valid)
                     : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
  #pragma unroll
  for (int i = 0; i < Stages - 1; i++) issue(i, i);
  uint32_t queries[B][4][4], scales[B][4];
  float w[B][4][2];
  #pragma unroll
  for (int i = 0; i < B; i++) {
    unsigned u = min(row + i, m - 1) * 32;
  #pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned h = u + 8 * j + g;
  #pragma unroll
      for (int l = 0; l < 4; l++) queries[i][j][l] = q[h * 16 + t + 4 * l];
      scales[i][j] = sq[h];
      w[i][j][0] = weights[u + j * 8 + t * 2];
      w[i][j][1] = weights[u + j * 8 + t * 2 + 1];
    }
  }
  #pragma unroll 1
  for (unsigned id = 0; id < cnt; id++) {
    unsigned v = base + id * 16;
    uint32_t af[2][4];
    unsigned sf = sk[min(v + g + (t & 1) * 8, n - 1)];
    if constexpr (Stages > 0) {
      issue((id + Stages - 1) % Stages, id + Stages - 1);
      asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 1) : "memory");
      __syncwarp();
      auto tile = work[warp][id % Stages];
      int r = lane & 15;
      int flip = Layout == 0 ? ((r >> 1) & 3) : (r & 3);
  #pragma unroll
      for (int b = 0; b < 2; b++) {
        unsigned ptr = unsigned(__cvta_generic_to_shared(
            tile + r * 16 + 4 * ((2 * b + lane / 16) ^ flip)));
        auto& a = af[b];
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
            : "r"(ptr)
            : "memory");
      }
      __syncwarp();
    } else {
  #pragma unroll
      for (int b = 0; b < 2; b++) {
  #pragma unroll
        for (int j = 0; j < 4; j++)
          af[b][j] = k[min(v + g + (j & 1) * 8, n - 1) * 16 + t + b * 8 +
                       (j >> 1) * 4];
      }
    }
  #pragma unroll
    for (int i = 0; i < B; i++) {
      float low = 0, high = 0;
  #pragma unroll
      for (int j = 0; j < 4; j++) {
        float d[4] = {};
  #pragma unroll
        for (int b = 0; b < 2; b++)
          fp4_mma_block_scaled(
              d, af[b], queries[i][j][b * 2], queries[i][j][b * 2 + 1],
              extract_sf_pair(sf, b * 2), extract_sf_pair(scales[i][j], b * 2));
        low += fmaxf(d[0], 0.f) * w[i][j][0] + fmaxf(d[1], 0.f) * w[i][j][1];
        high += fmaxf(d[2], 0.f) * w[i][j][0] + fmaxf(d[3], 0.f) * w[i][j][1];
      }
  #pragma unroll
      for (int b = 1; b <= 2; b *= 2) {
        low += __shfl_xor_sync(0xffffffff, low, b);
        high += __shfl_xor_sync(0xffffffff, high, b);
      }
      if (t == 0 && row + i < m) {
        const unsigned offset = (row + i) * ld;
        if (v + g >= start[i] && v + g < end[i])
          y[offset + v + g - start[i]] = low;
        if (v + g + 8 >= start[i] && v + g + 8 < end[i])
          y[offset + v + g + 8 - start[i]] = high;
      }
    }
  }
  if constexpr (Stages > 0) asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}
template <int B, int W, int Stages, int Layout>
static int launch(cudaStream_t s, const unsigned* q, const unsigned* sq,
                  const unsigned* k, const unsigned* sk, const float* w,
                  const unsigned* a, const unsigned* b, float* out, unsigned m,
                  unsigned n, unsigned width, unsigned ld, unsigned splits) {
  if (m == 0 || m > 4096 || n == 0 || n > 262144 || width > n || ld < width ||
      ld > 262144 || !splits || splits > 64)
    return -2;
  index_score<B, W, Stages, Layout>
      <<<dim3((m + B - 1) / B, splits, 1), 32 * W, 0, s>>>(q, sq, k, sk, w, a,
                                                           b, out, m, n, ld);
  return cudaGetLastError();
}
extern "C" __attribute__((visibility("default"))) int scores(
    cudaStream_t s, const unsigned* q, const unsigned* sq, const unsigned* k,
    const unsigned* sk, const float* w, const unsigned* a, const unsigned* b,
    float* out, unsigned m, unsigned n, unsigned width, unsigned ld,
    unsigned splits, unsigned mode) {
  switch (mode) {
    case 0:
      return launch<2, 4, 0, 0>(s, q, sq, k, sk, w, a, b, out, m, n, width, ld,
                                splits);
    case 1:
      return launch<2, 4, 2, 0>(s, q, sq, k, sk, w, a, b, out, m, n, width, ld,
                                splits);

    default:
      return -1;
  }
}
