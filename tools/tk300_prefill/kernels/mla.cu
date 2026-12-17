#include <cuda_runtime.h>
#include <flashinfer/attention/sparse_mla_sm120/model/model_type.h>
#include <flashinfer/attention/sparse_mla_sm120/arch/common.cuh>
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh>
#include "variant.cuh"
using layout = SmemLayoutMG<ModelType::DSV4, QkComputeMode::BF16>;
constexpr int shared_size = layout::TOTAL + ADDED;
static_assert(shared_size <= 101376);
static_assert(BI == 64 && HPB == 16 && N_MATH_WARPS == 8);
__global__ void __launch_bounds__(BLOCK_THREADS, 1)
    tk_mla(const bf16* __restrict__ q, const uint8_t* __restrict__ cache,
           const int* __restrict__ idx, const uint8_t* __restrict__ extra,
           const int* __restrict__ extidx, bf16* __restrict__ out,
           float* __restrict__ lse, const float* __restrict__ sink,
           __grid_constant__ const PrefillColdParams p) {
  prefill_mg_impl<ModelType::DSV4, QkComputeMode::BF16, 64, 0, true, 0, 2,
                  false>(q, cache, idx, extra, extidx, out, lse, sink, p);
}
extern "C" __attribute__((visibility("default"))) int run(
    void* stream, const bf16* q, const uint8_t* cache, const int* idx,
    const uint8_t* extra, const int* extidx, bf16* out, float* lse,
    const float* sink, const int* lengths, const int* extlens, float scale,
    float lse_scale, int n, int stride, int extstride, int ld, int width,
    int extwidth, int page, int extpage) {
  static thread_local int device = -1;
  int actual = -1;
  auto err = cudaGetDevice(&actual);
  if (err) return err;
  if (device != actual) {
    err = cudaFuncSetAttribute(
        tk_mla, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_size);
    if (err) return err;
    device = actual;
  }
  if (n < 1 || !lengths || !extlens || !page || !extpage || width % 64 ||
      extwidth % 64 || ld < 64)
    return -2;
  PrefillColdParams p{scale,      n,       (size_t)stride, (size_t)extstride,
                      (size_t)ld, width,   extwidth,       sink,
                      lengths,    extlens, extra,          extidx,
                      extpage,    page};
  p.main_div = flashinfer::uint_fastdiv(uint32_t(page));
  p.extra_div = flashinfer::uint_fastdiv(uint32_t(extpage));
  p.lse_scale = lse_scale;
  tk_mla<<<n * 2, BLOCK_THREADS, shared_size, (cudaStream_t)stream>>>(
      q, cache, idx, extra, extidx, out, lse, sink, p);
  return cudaGetLastError();
}
