#pragma once

#include <humming/epilogue/pipeline.cuh>
#include <humming/kernel/process_input/quantization.cuh>

struct FusedW13Quant {
  using TargetType = Float8E4M3;
  using QuantScaleType = Float8E8M0;
  static constexpr unsigned kValuesPerThread = 4, kScaleSize = 32;
  static constexpr unsigned kThreadsPerTask = HUMMING_NUM_THREADS;
  static constexpr unsigned kNumWarps = kThreadsPerTask / 32;
  static constexpr bool kStaticTensorScale = false, kDynamicGroupScale = true;
  static constexpr bool kDynamicScale = true, kFusedGroupToken = false;
  static constexpr bool kDynamicTokenMode = false;
  static constexpr ProcessInputQuantizationPhase kPhase = ProcessInputQuantizationPhase::Fused;
};

// The pointer-only private ABI uses C for partial BF16 reduction scratch,
// Bias for final FP8 output and BS2 for final packed E8M0 scales. BZP is an
// optional diagnostic pointer; all three are absent in this layer's arithmetic.
template <class Ctx, class MMA, class Arith>
class FusedW13Epilogue : public EpiloguePipeline<Ctx, MMA, Arith> {
  using Base = EpiloguePipeline<Ctx, MMA, Arith>;
  using Storage = typename Ctx::SharedStorage;
  static constexpr unsigned kHalfN = Ctx::BlockShape::N / 2;
  static constexpr unsigned kGroupsPerRow = kHalfN / 32;
  unsigned block = 0, pair = 0;
public:
  CUDA_INLINE FusedW13Epilogue(Ctx &ctx, Arith &arith) : Base(ctx, arith) {
    static_assert(Ctx::BlockShape::M == 16 && (kHalfN == 64 || kHalfN == 128));
    static_assert(Ctx::BlockShape::K == Ctx::WarpShape::K);
    static_assert(Ctx::kNumMathThreads == 2 * kHalfN && Storage::kOutputRows == 16);
    static_assert(!Ctx::kUseTmaC && !Ctx::kHasTensorWeightScale);
  }

  CUDA_INLINE void seek(unsigned e, unsigned m, unsigned n, unsigned rows, unsigned offset) {
    block = m; pair = n;
    Base::seek(e, m, n, rows, offset);
  }

  CUDA_INLINE unsigned half_offset(unsigned row, unsigned col) {
    constexpr unsigned base = offsetof(Storage, reduce) / 128 % 8;
    return (col / 64 * 16 + row) * 64
        + ((col % 64 / 8) ^ ((row + base) % 8)) * 8 + col % 8;
  }

  CUDA_INLINE void call(unsigned *registers) {
    auto &ctx = this->ctx;
    ctx.sync_math_threads();
    this->smem_writer.write(registers, this->slice_count, 0);
    ctx.sync_math_threads();
    // Ordered BF16 addition retains stock rounding before activation. This
    // private path has no early publication while a partial slice is live.
    if (this->slice_count > 1)
      barrier_acquire<Ctx::kNumMathThreads, Ctx::kNumThreads>(
          this->locks + this->locks_offset, this->slice_id, ctx.math_thread_id());
    constexpr unsigned smem_base = offsetof(Storage, reduce) / 128 % 8;
    const bool last = this->slice_id + 1 == this->slice_count;
    auto *scratch = reinterpret_cast<int4 *>(const_cast<void *>(ctx.params.c));
    auto *diagnostic = reinterpret_cast<unsigned *>(const_cast<void *>(ctx.params.bzp));
    if (diagnostic) for (unsigned i = 0; i < 2; ++i) {
      const unsigned idx = ctx.math_thread_id() + Ctx::kNumMathThreads * i;
      const unsigned row = idx / 8 % 16, slab = idx / 128, chunk = idx % 8;
      const unsigned route = ctx.get_wr_row_index()[row];
      if (route >= ctx.params.shape_m * ctx.params.top_k) continue;
      const unsigned smem_offset = (slab * 16 + row) * 8 + (chunk ^ ((row + smem_base) % 8));
      const unsigned col = slab * 64 + chunk * 8;
      const unsigned original_col = pair * kHalfN + col % kHalfN + (col >= kHalfN ? 2304 : 0);
      const unsigned output_offset = route * 576 + original_col / 8;
      int4 value = ctx.smem.reduce[smem_offset];
      if (this->slice_id != 0)
        reduce_add_f162<__nv_bfloat162>(value, scratch[output_offset]);
      if (!last || diagnostic) scratch[output_offset] = value;
      if (last) ctx.smem.reduce[smem_offset] = value;
    }
    ctx.sync_math_threads();
    if (last) {
      auto *shared = reinterpret_cast<__nv_bfloat16 *>(ctx.smem.reduce);
      auto *output = reinterpret_cast<uint8_t *>(const_cast<void *>(ctx.params.bias));
      void *scales = const_cast<void *>(ctx.params.bs2);
      for (unsigned i = 0; i < 2; ++i) {
#ifdef HUMMING_BALANCED_TILES
        const unsigned group = (ctx.math_thread_id() + Ctx::kNumMathThreads * i) / 8;
#else
        // Preserve the original 256-thread kernel's instruction sequence.
        const unsigned group = ctx.math_thread_id() / 8 + 32 * i;
#endif
        const unsigned row = group / kGroupsPerRow;
        const unsigned col = group % kGroupsPerRow * 32 + ctx.lane_id() % 8 * 4;
        const unsigned route = ctx.get_wr_row_index()[row];
        float values[4] = {};
        if (route < ctx.params.shape_m * ctx.params.top_k) {
          PRAGMA_UNROLL
          for (unsigned v = 0; v < 4; ++v) {
            const float gate = float(shared[half_offset(row, col + v)]);
            const float up = float(shared[half_offset(row, col + v + kHalfN)]);
            values[v] = FusedW13Activation::apply(gate, up);
          }
        }
        const auto result = quant_group<FusedW13Quant>(values, nullptr, 1.f);
        if (route < ctx.params.shape_m * ctx.params.top_k) {
          const unsigned output_col = pair * kHalfN + col;
          *reinterpret_cast<unsigned *>(output + route * 2304 + output_col) =
              *reinterpret_cast<const unsigned *>(result.packed);
          if (ctx.lane_id() % 8 == 0)
            store_scale<Float8E8M0>(scales, route * 72 + output_col / 32, result.scale);
        }
      }
    }
    if (diagnostic && ctx.math_thread_id() == 0) {
      const unsigned tile = block * (2304 / kHalfN) + pair;
      atomicAdd(diagnostic + tile * 6, 1);
      if (last) atomicAdd(diagnostic + tile * 6 + 1, 1);
      diagnostic[tile * 6 + 2] = this->slice_count;
    }
    if (this->slice_count > 1)
      barrier_release<Ctx::kNumMathThreads, Ctx::kNumThreads>(
          this->locks + this->locks_offset, last, ctx.math_thread_id());
    ctx.sync_math_threads();
  }
};
