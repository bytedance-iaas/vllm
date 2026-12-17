// Narrow kernel launcher for TK300 grouped MXFP4 with pre-packed, MN-major
// UE8M0 scales.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "grouped.cuh"
using namespace deep_gemm;
using BF = cutlass::bfloat16_t;
using Epi = epilogue::operators::Identity;
using Desc = cute::TmaDescriptor;

static int descriptor(Desc& map, void* ptr, CUtensorMapDataType dt, uint32_t x,
                      uint32_t y, uint64_t pitch, unsigned bx, unsigned by,
                      CUtensorMapSwizzle sw) {
  cuuint64_t dims[] = {x, y}, strides[] = {pitch};
  cuuint32_t box[] = {bx, by}, elt[] = {1, 1};
  return int(cuTensorMapEncodeTiled(&map, dt, 2, ptr, dims, strides, box, elt,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template <int N, int K, int R, int MTile, int NTile, int Stages, int EpiM,
          int SMs = 110, int Stripe = 0, int TMA = 128, int Math = 256,
          int NW = 2, bool Mat = false>
static int launch(cudaStream_t stream, void* a, void* sa, void* b, void* sb,
                  void* out, int* groups, unsigned m, unsigned stride_sa,
                  unsigned count) {
  constexpr auto op = sm120_fp8_fp4_gemm_1d1d_impl<
      0, N, K, 32, 32, 49, MTile, NTile, 128, 64, 64, 128, Stages, TMA, Math,
      SMs, GemmType::MGroupedContiguous, false, BF, Epi, true, false, false,
      true, false, EpiM, 1, 128, R, Stripe, NW, Mat>;
  constexpr unsigned smem =
      NTile * 2 * EpiM + Stages * ((MTile + NTile) * 68 + 16);
  static_assert(smem <= 101376 && MTile % 32 == 0 && NTile % 64 == 0 &&
                K % 128 == 0 && N % NTile == 0);
  if (!m || m % MTile || stride_sa < m || stride_sa % 4 || !count || count > 49)
    return -1;
  static int init = int(cudaFuncSetAttribute(
      op, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (init) return init + 1000;
  constexpr auto packed = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_64B;
  constexpr auto plain = CU_TENSOR_MAP_SWIZZLE_NONE;
  alignas(64) Desc ma{}, mb{}, msa{}, msb{}, mo{};
  int rc = 0;
  if ((rc = descriptor(ma, a, packed, K, m, K / 2, 128, MTile, sw)))
    return 2000 + rc;
  if ((rc = descriptor(mb, b, packed, K, N * count, K / 2, 128, NTile, sw)))
    return 3000 + rc;
  if ((rc = descriptor(msa, sa, CU_TENSOR_MAP_DATA_TYPE_UINT32, m, K / 128,
                       stride_sa * 4, MTile, 1, plain)))
    return 4000 + rc;
  if ((rc = descriptor(msb, sb, CU_TENSOR_MAP_DATA_TYPE_UINT32, N,
                       count * (K / 128), N * 4, NTile, 1, plain)))
    return 5000 + rc;
  if ((rc = descriptor(mo, out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, N, m, N * 2,
                       64, EpiM, CU_TENSOR_MAP_SWIZZLE_128B)))
    return 6000 + rc;
  op<<<SMs, TMA + Math, smem, stream>>>(
      (BF*)out, nullptr, (__nv_fp8_e4m3*)a, (__nv_fp8_e4m3*)b, groups, nullptr,
      nullptr, m, N, K, N, 1, 0, m, Epi{}, 0, ma, mb, msa, msb, mo, nullptr);
  return int(cudaGetLastError());
}
#define RUN(N, K, ...)                                                       \
  launch<N, K, __VA_ARGS__>(stream, a, sa, b, sb, out, groups, m, stride_sa, \
                            count)
template <int N, int K, int R, int MTile, int NTile, int Stages, int EpiM,
          int SMs = 110, int Stripe = 0, int TMA = 128, int Math = 256,
          int Store = 0, bool Half = false>
static int launch_gate(cudaStream_t stream, void* a, void* sa, void* b,
                       void* sb, void* out, int* groups, unsigned m,
                       unsigned stride_sa, unsigned count, void* scale) {
  constexpr auto op = sm120_fp8_fp4_gemm_1d1d_impl<
      0, N, K, 32, 32, 49, MTile, NTile, 128, 64, 64, 128, Stages, TMA, Math,
      SMs, GemmType::MGroupedContiguous, false, BF, Epi, true, false, false,
      true, false, EpiM, 1, 128, R, Stripe, 2, false, true, Store, Half>;
  constexpr unsigned smem = Stages * ((MTile + NTile) * 68 + 16);
  static_assert(smem <= 101376 && MTile % 32 == 0 && NTile % 64 == 0 &&
                K % 128 == 0 && N % NTile == 0);
  if (!m || m % MTile || stride_sa < m || stride_sa % 4 || !count || count > 49)
    return -1;
  static int init = int(cudaFuncSetAttribute(
      op, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (init) return init + 1000;
  constexpr auto packed = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_64B;
  constexpr auto plain = CU_TENSOR_MAP_SWIZZLE_NONE;
  alignas(64) Desc ma{}, mb{}, msa{}, msb{}, mo{};
  int rc = 0;
  if ((rc = descriptor(ma, a, packed, K, m, K / 2, 128, MTile, sw)))
    return 2000 + rc;
  if ((rc = descriptor(mb, b, packed, K, N * count, K / 2, 128, NTile / 2, sw)))
    return 3000 + rc;
  if ((rc = descriptor(msa, sa, CU_TENSOR_MAP_DATA_TYPE_UINT32, m, K / 128,
                       stride_sa * 4, MTile, 1, plain)))
    return 4000 + rc;
  if ((rc = descriptor(msb, sb, CU_TENSOR_MAP_DATA_TYPE_UINT32, N,
                       count * (K / 128), N * 4, NTile / 2, 1, plain)))
    return 5000 + rc;
  op<<<SMs, TMA + Math, smem, stream>>>(
      (BF*)out, nullptr, (__nv_fp8_e4m3*)a, (__nv_fp8_e4m3*)b, groups, nullptr,
      nullptr, m, N, K, N, 1, 0, m, Epi{}, 0, ma, mb, msa, msb, mo,
      (unsigned char*)scale);
  return int(cudaGetLastError());
}
extern "C" __attribute__((visibility("default"))) int gated(
    cudaStream_t stream, void* a, void* sa, void* b, void* sb, void* out,
    void* scale, int* groups, unsigned m) {
  return launch_gate<4608, 5120, 144, 128, 128, 3, 128, 2048, 64, 128, 256, 0,
                     0>(stream, a, sa, b, sb, out, groups, m, m, 49, scale);
}
extern "C" __attribute__((visibility("default"))) int mx4(
    void* s, void* a, void* sa, void* b, void* sb, void* out, int* groups,
    unsigned m, unsigned n, unsigned stride_sa, unsigned count, int small) {
  auto stream = (cudaStream_t)s;
  if (m % 128 != 0 || (n != 4608 && n != 5120)) return -2;
  if (small)
    return n == 4608 ? RUN(4608, 5120, 128, 64, 128, 3, 32, 2048, 32, 128, 128)
                     : RUN(5120, 2304, 128, 64, 128, 3, 32, 2048, 32, 128, 128);
  return n == 4608
             ? RUN(4608, 5120, 216, 128, 128, 3, 128, 2048, 64, 32, 256, 2, 1)
             : RUN(5120, 2304, 192, 128, 128, 4, 64, 2048, 64, 32, 256, 4, 1);
}
