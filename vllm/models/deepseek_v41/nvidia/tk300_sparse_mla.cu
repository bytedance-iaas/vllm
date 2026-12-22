// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_runtime.h>
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh>
#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>

// Split work is limited to the excess over a saturated wave.  Up to 110
// partial rows are stored only in the independent scratch allocation.
static inline int partitions(int n, int total_tiles, int ceiling) {
  if (n <= 110 || n > 165 || total_tiles < 2) return 1;
  int available = 110 / (n - 110);
  if (available > ceiling) available = ceiling;
  int max_tiles = (total_tiles + available - 1) / available;
  return (total_tiles + max_tiles - 1) / max_tiles;
}
template <int S>
__global__ void merge_heads(bf16* __restrict__ y, float* __restrict__ lse,
                            int n) {
  const int row = blockIdx.x / 16, head = blockIdx.x % 16;
  constexpr int W = 4;
  const int target = (110 + row) * 16 + head;
  const int source = (110 + row * S) * 16 + head;
  const bf16* scratch = reinterpret_cast<const bf16*>(lse + 220 * 16);
  float score[S], scale[S];
  uint2 cols[S];
  float maxv = -INFINITY;
#pragma unroll
  for (int p = 0; p < S; p++) {
    score[p] = lse[source + 16 * p];
    cols[p] = reinterpret_cast<const uint2*>(
        scratch + (source + 16 * p - 110 * 16) * 512)[threadIdx.x];
    maxv = fmaxf(maxv, score[p]);
  }
  float denom = 0.f;
#pragma unroll
  for (int p = 0; p < S; p++) {
    scale[p] = (maxv == -INFINITY) ? 0.f : exp2f(score[p] - maxv);
    denom += scale[p];
  }
  const float d = denom > 0.f ? 1.f / denom : 0.f;
  uint2 result;
#pragma unroll
  for (int j = 0; j < W; j++) {
    float acc = 0;
#pragma unroll
    for (int p = 0; p < S; p++)
      acc = fmaf(scale[p],
                 __bfloat162float(reinterpret_cast<bf16*>(&cols[p])[j]), acc);
    reinterpret_cast<bf16*>(&result)[j] = __float2bfloat16_rn(acc * d);
  }
  reinterpret_cast<uint2*>(y + target * 512)[threadIdx.x] = result;
}

#define OK(stmt)                                   \
  do {                                             \
    cudaError_t status = (stmt);                   \
    if (status != cudaSuccess) return (int)status; \
  } while (false)
template <int P, int X, QkComputeMode QK>
static int invoke(int n, int pages, int extra, int k, int kk, size_t ms,
                  size_t xs, float scale, const bf16* q, const uint8_t* m,
                  const int32_t* i, const uint8_t* x, const int32_t* j,
                  const float* sink, const int* len, const int* xlen, bf16* y,
                  float* lse, cudaStream_t stream, int* meta) {
  constexpr auto V = ModelType::DSV4;
  constexpr int smem = SmemLayoutMG<V, QK>::TOTAL;
  auto kernel = sparse_mla_prefill_mg_dual_kernel<V, QK, 16, P, X, 1>;
  if (meta) {
    OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            smem));
    cudaFuncAttributes att;
    OK(cudaFuncGetAttributes(&att, kernel));
    int num;
    OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num, kernel,
                                                     BLOCK_THREADS, smem));
    meta[0] = smem;
    meta[1] = num;
    meta[2] = att.numRegs;
    meta[3] = att.localSizeBytes;
    meta[4] = BLOCK_THREADS;
    meta[5] = BI;
    return 0;
  }
  if (n < 111 || n > 165 || pages < 1 || extra < 1 || k < 64 || kk < 64 ||
      k > 1024 || kk > 1024 || ms < pages * 584 || xs < extra * 584)
    return -2;
  if ((P > 0 && P != pages) || (X > 0 && X != extra) || n <= 0 || k % BI != 0 ||
      kk % BI != 0)
    return -1;
  PrefillColdParams p{scale, n,   ms,   xs, 16, k,     kk,
                      sink,  len, xlen, x,  j,  extra, pages};
  p.main_div = flashinfer::uint_fastdiv(static_cast<uint32_t>(pages));
  p.extra_div = flashinfer::uint_fastdiv(static_cast<uint32_t>(extra));
  int part_count = partitions(n, (k + kk + 63) / 64, 10);
  int blocks = part_count > 1 ? 110 + part_count * (n - 110) : n;
  cudaLaunchConfig_t config{
      dim3(blocks), dim3(BLOCK_THREADS), smem, stream, nullptr, 0};
  void* args[] = {(void*)&q, (void*)&m,   (void*)&i,    (void*)&x, (void*)&j,
                  (void*)&y, (void*)&lse, (void*)&sink, (void*)&p};
  OK(cudaLaunchKernelExC(&config, (const void*)kernel, args));
  if (part_count > 1) {
    switch (part_count) {
      case 2:
        merge_heads<2><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 3:
        merge_heads<3><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 4:
        merge_heads<4><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 5:
        merge_heads<5><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 6:
        merge_heads<6><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 7:
        merge_heads<7><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 8:
        merge_heads<8><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 9:
        merge_heads<9><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      case 10:
        merge_heads<10><<<(n - 110) * 16, 128, 0, stream>>>(y, lse, n);
        break;
      default:
        return -2;
    }
    OK(cudaGetLastError());
  }
  return 0;
}
extern "C" __attribute__((visibility("default"))) int mla(
    int id, int n, int pages, int extra, int k, int kk, size_t ms, size_t xs,
    float scale, const bf16* q, const uint8_t* m, const int32_t* i,
    const uint8_t* x, const int32_t* j, const float* sink, const int* len,
    const int* xlen, bf16* y, float* lse, cudaStream_t stream, int* meta) {
  switch (id) {
    case 0:
      return invoke<0, 0, QkComputeMode::BF16>(n, pages, extra, k, kk, ms, xs,
                                               scale, q, m, i, x, j, sink, len,
                                               xlen, y, lse, stream, meta);
    default:
      return -1;
  }
}
