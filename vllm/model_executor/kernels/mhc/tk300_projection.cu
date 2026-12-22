// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Experimental FP32 hyper-connection post + pre, HC=4, hidden=5120.
// Exact multiply-add, 8 splits, FP32 accumulation of the unrounded residual.
// No reduction reordering and no change to the final per-row softmax/norm.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using bf = nv_bfloat16;
__device__ __forceinline__ float lane_sum(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x = __fadd_rn(x, __shfl_down_sync(0xffffffff, x, delta));
  return x;
}
template <int M, int N, int Vec, int Unroll, int Grid>
__global__ __launch_bounds__(128, 2) void hc_project(
    const float* __restrict__ comb, const bf* __restrict__ prev,
    const float* __restrict__ post, const bf* __restrict__ layer,
    const float* __restrict__ weight, float* __restrict__ mixes,
    float* __restrict__ squares, bf* __restrict__ next, int m) {
  static_assert(M * N <= 32 && 24 % N == 0 && M >= 1 && M <= 4);
  constexpr int H = 5120;
  int u = (Grid == 0 ? blockIdx.x : blockIdx.y) * M;
  int group = Grid == 0 ? blockIdx.y : (Grid == 1 ? blockIdx.z : blockIdx.x);
  int split = Grid == 1 ? blockIdx.x : blockIdx.z;
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  int h0 = split * (H / 8) + tid;
  int j0 = group * N;
  float pm[M][4], cm[M][4][4];
  float acc[M][N] = {}, sq[M] = {};
  __shared__ float sums[4][M * N + M];
#pragma unroll
  for (int i = 0; i < M; i++) {
    int row = min(m - 1, u + i);
    float4 z = reinterpret_cast<const float4*>(post)[row];
    pm[i][0] = z.x;
    pm[i][1] = z.y;
    pm[i][2] = z.z;
    pm[i][3] = z.w;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float4 v = reinterpret_cast<const float4*>(comb)[4 * row + k];
      cm[i][k][0] = v.x;
      cm[i][k][1] = v.y;
      cm[i][k][2] = v.z;
      cm[i][k][3] = v.w;
    }
  }
#pragma unroll Unroll
  for (int t = 0; t < 5; t++) {
    int h = h0 + t * 128;
    float y[M][4];
#pragma unroll
    for (int i = 0; i < M; i++) {
      int row = min(m - 1, u + i);
      float x = __bfloat162float(layer[row * H + h]);
#pragma unroll
      for (int c = 0; c < 4; c++) y[i][c] = __fmul_rn(pm[i][c], x);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        // Match the generated TileLang FMA. The first standalone
        // rounded product is comb[0] * previous[0], then add pm*x.
        float p = __bfloat162float(prev[(row * 4 + k) * H + h]);
#pragma unroll
        for (int c = 0; c < 4; c++)
          y[i][c] = k == 0 ? __fmaf_rn(pm[i][c], x, __fmul_rn(cm[i][k][c], p))
                           : __fmaf_rn(cm[i][k][c], p, y[i][c]);
      }
      if (group == 0 && u + i < m) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
          next[((u + i) * 4 + c) * H + h] = __float2bfloat16_rn(y[i][c]);
          sq[i] = __fmaf_rn(y[i][c], y[i][c], sq[i]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
      float w[4];
      if constexpr (Vec) {
        float4 v = reinterpret_cast<const float4*>(weight)[(j0 + n) * H + h];
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
      } else {
#pragma unroll
        for (int c = 0; c < 4; c++) w[c] = weight[((j0 + n) * 4 + c) * H + h];
      }
#pragma unroll
      for (int c = 0; c < 4; c++) {
#pragma unroll
        for (int i = 0; i < M; i++)
          acc[i][n] = __fmaf_rn(w[c], y[i][c], acc[i][n]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < M; i++) {
#pragma unroll
    for (int n = 0; n < N; n++) {
      float v = lane_sum(acc[i][n]);
      if (lane == 0) sums[warp][i * N + n] = v;
    }
    if (group == 0) {
      float v = lane_sum(sq[i]);
      if (lane == 0) sums[warp][M * N + i] = v;
    }
  }
  __syncthreads();
  if (tid < M * N && u + tid / N < m) {
    float z = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) z = __fadd_rn(z, sums[w][tid]);
    mixes[((split * m + u + tid / N) * 24 + j0 + tid % N)] = z;
  }
  if (!group && tid < M && u + tid < m) {
    float z = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) z = __fadd_rn(z, sums[w][M * N + tid]);
    squares[split * m + u + tid] = z;
  }
}
extern "C" __attribute__((visibility("default"))) int run_hc(
    int mode, int m, const float* comb, const bf* prev, const float* post,
    const bf* layer, const float* weight, float* mixes, float* squares,
    bf* next, cudaStream_t stream) {
  if (m < 16 || m > 48 || !comb || !prev || !post || !layer || !weight ||
      !mixes || !squares || !next ||
      ((reinterpret_cast<uintptr_t>(post) | reinterpret_cast<uintptr_t>(comb) |
        reinterpret_cast<uintptr_t>(weight)) &
       15))
    return -1;
#define RUN(ID, M, N, V, U, G)                                               \
  case ID: {                                                                 \
    int r = (m + M - 1) / M;                                                 \
    dim3 dims = G == 0 ? dim3(r, 24 / N, 8)                                  \
                       : (G == 1 ? dim3(8, r, 24 / N) : dim3(24 / N, r, 8)); \
    hc_project<M, N, V, U, G><<<dims, 128, 0, stream>>>(                     \
        comb, prev, post, layer, weight, mixes, squares, next, m);           \
    break;                                                                   \
  }
  switch (mode) {
    RUN(0, 3, 8, 0, 1, 1)
    RUN(1, 4, 8, 0, 1, 0)
    default:
      return -2;
  }
  return (int)cudaGetLastError();
}
