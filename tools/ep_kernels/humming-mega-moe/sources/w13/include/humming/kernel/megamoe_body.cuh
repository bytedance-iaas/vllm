#pragma once

#include <humming/kernel/humming.cuh>
#include <humming/kernel/megamoe_diagnostic.cuh>

#ifndef MEGAMOE_BODY_STAGE_UNROLL
#define MEGAMOE_BODY_STAGE_UNROLL 0
#endif
#ifndef MEGAMOE_EARLY_STAGE_REFILL
#define MEGAMOE_EARLY_STAGE_REFILL 0
#endif
#ifndef MEGAMOE_LAST_MMA_BEFORE_WAIT
#define MEGAMOE_LAST_MMA_BEFORE_WAIT 0
#endif

struct MegaMoETile {
  const uint32_t *route_ids;
  uint32_t expert;
  uint32_t n_tile;
  uint32_t valid_rows;
};

CUDA_INLINE uint64_t megamoe_timestamp() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

// A dynamically selected, complete-K output tile. The caller owns task
// publication and completion; this body never constructs the static scheduler.
template <class Ctx>
struct MegaMoEGemmBody {
  using Block = typename Ctx::BlockShape;
  using Problem = typename Ctx::ProblemShape;
  using Producer = ProducerPipeline<Ctx>;
  using Consumer = ConsumerPipeline<Ctx>;
  using Mainloop = MainloopArithmetic<Ctx>;
  using OutputArithmetic = EpilogueArithmetic<Ctx>;
  using MMA = Mma<Ctx, Mainloop>;
  using Output = EpiloguePipeline<Ctx, MMA, OutputArithmetic>;
  using S2R = S2RMemoryPipeline<Ctx, MMA, Output>;

  static_assert(Ctx::kUseMxmma && Ctx::kIsIndexedGemm);
  static_assert(!Ctx::kUseWarpSpec && !Ctx::kUseStreamK && !Ctx::kUsePdl);
  static_assert(Ctx::kMultiCastSize == 1 && Ctx::kNumThreads == 128);
  static_assert(Ctx::kNumStages == 2 && Block::K == 128);
  static_assert(Ctx::kUseTmaB && Ctx::kUseTmaBS && !Ctx::kUseTmaA && !Ctx::kUseTmaAS);
  static_assert(!Ctx::kHasBias && !Ctx::kHasZeroPoint && !Ctx::kHasInputScale2);
  static_assert(!MEGAMOE_EARLY_STAGE_REFILL ||
                (Ctx::kUseMxmma && Ctx::kNumStages == 2 && Ctx::kWarpIters == 4));
  static_assert(!MEGAMOE_LAST_MMA_BEFORE_WAIT ||
                (Ctx::kUseMxmma && Ctx::kNumStages == 2 && Ctx::kWarpIters == 4));

  CUDA_INLINE static void run(typename Ctx::SharedStorage &smem,
                              const KernelParams &params,
                              MegaMoETile tile,
                              uint64_t *first_mma_clock = nullptr
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                              , MegaMoEDiagnostic *diagnostic = nullptr,
                              uint32_t diagnostic_body = 0
#endif
                              ) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0)
      diagnostic->stamp[0] = megamoe_timestamp();
#endif
    Ctx ctx(smem, params);
    for (uint32_t row = threadIdx.x; row < Block::M; row += Ctx::kNumThreads) {
      uint32_t rid = row < tile.valid_rows ? tile.route_ids[row]
                                         : params.shape_m * params.top_k;
      ctx.get_wr_row_index()[row] = rid;
      ctx.get_rd_row_index()[row] = rid / params.top_k;
    }
    __syncthreads();

    // Each task starts with new pipeline objects and parity zero. Initialize
    // only barriers with live producers; no zero-count channel barrier.
    if (threadIdx.x <= Ctx::kNumStages) {
      uint32_t count = threadIdx.x == Ctx::kNumStages
          ? (Producer::kHasFirstStageCpAsyncMBarrier ? Ctx::kNumLoadThreads : 0)
            + (Producer::kHasFirstStageTmaMBarrier ? 1 : 0)
          : (Producer::kHasStageCpAsyncMBarrier ? Ctx::kNumLoadThreads : 0)
            + (Producer::kHasStageTmaMBarrier ? 1 : 0);
      __mbarrier_init(&smem.load_mbar[threadIdx.x], count);
    }
    tma_fence_async_shared();
    __syncthreads();

    Mainloop mainloop;
    OutputArithmetic output_arithmetic;
    MMA mma(ctx, mainloop);
    Output output(ctx, output_arithmetic);
    Producer producer(ctx);
    Consumer consumer(ctx);
    S2R s2r(ctx, mma, output);
    constexpr uint32_t stages = Ctx::kNumStages;
    constexpr uint32_t iters = Problem::K / Block::K;
    static_assert(!MEGAMOE_BODY_STAGE_UNROLL ||
                  (Problem::K % Block::K == 0 && (iters == 40 || iters == 18)));
    mma.zero_accum();
    __syncthreads();
    producer.seek(tile.expert, 0, tile.n_tile, 0, params.shape_m, 0);
    s2r.seek(0);
    output.seek(tile.expert, 0, tile.n_tile, params.shape_m, 0);
    output.set_streamk_state(1, 0, 0);
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0)
      diagnostic->stamp[1] = megamoe_timestamp();
#endif
    producer.template load_stage<true, true>(0);
    producer.load_stage(1, iters > 1);
    consumer.template wait_stage<true>(stages);
    s2r.template load_stage_iter<true>(0, 0);
    mma.transform_b(0, 0);
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0)
      diagnostic->stamp[2] = megamoe_timestamp();
#endif

    auto consume_stage = [&](uint32_t stage, uint32_t iteration) {
      uint32_t remaining = iters - iteration;
      if (remaining == 1) producer.load_channel();
      PRAGMA_UNROLL
      for (uint32_t warp_iter = 0; warp_iter < Ctx::kWarpIters; ++warp_iter) {
#if MEGAMOE_LAST_MMA_BEFORE_WAIT
        if (warp_iter == Ctx::kWarpIters - 1 && remaining > 1) {
          // Current operands live in register slot 1; the next S2R writes
          // slot 0. Issue the final current MMA before waiting for that load.
          mma.run(stage, warp_iter);
          consumer.wait_stage((stage + 1) % stages);
          s2r.load_stage_iter(stage, warp_iter + 1);
          mma.transform_b(((warp_iter + 1) % Ctx::kWarpIters) % 2,
                          (warp_iter + 1) % Ctx::kWarpIters);
          continue;
        }
#endif
        if constexpr (Ctx::kWarpIters == 1) {
          if (first_mma_clock && iteration == 0 && threadIdx.x == 0)
            atomicCAS(reinterpret_cast<unsigned long long *>(first_mma_clock),
                      0ull, static_cast<unsigned long long>(megamoe_timestamp()));
          mma.run(stage, warp_iter);
          __syncthreads();
        }
        if (warp_iter == Ctx::kWarpIters - 1 && remaining > 1)
          consumer.wait_stage((stage + 1) % stages);
        s2r.load_stage_iter(stage, warp_iter + 1);
        if constexpr (Ctx::kWarpIters > 1) {
          if (first_mma_clock && iteration == 0 && warp_iter == 0 && threadIdx.x == 0)
            atomicCAS(reinterpret_cast<unsigned long long *>(first_mma_clock),
                      0ull, static_cast<unsigned long long>(megamoe_timestamp()));
          mma.run(stage, warp_iter);
        }
        if (Ctx::kWarpIters > 1 && warp_iter == Ctx::kWarpIters - 2) {
          __syncthreads();
#if MEGAMOE_EARLY_STAGE_REFILL
          // The last A/B/scale fragment is now in every warp's registers.
          // Refill this slot before waiting on the other slot at warp_iter 3.
          producer.load_stage(stage, remaining > stages);
#endif
        }
        mma.transform_b(((warp_iter + 1) % Ctx::kWarpIters) % 2,
                        (warp_iter + 1) % Ctx::kWarpIters);
      }
#if !MEGAMOE_EARLY_STAGE_REFILL
      producer.load_stage(stage, remaining > stages);
#endif
    };
#if MEGAMOE_BODY_STAGE_UNROLL
    for (uint32_t cycle = 0; cycle < iters / stages; ++cycle) {
      unroll_for<0, 2, 2>([&](uint32_t stage) {
        consume_stage(stage, cycle * stages + stage);
      });
    }
#else
    for (uint32_t iteration = 0; iteration < iters; ++iteration) {
      consume_stage(iteration % stages, iteration);
    }
#endif
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0)
      diagnostic->stamp[3] = megamoe_timestamp();
#endif
    consumer.wait_channel();
    s2r.load_channel(0);
    __syncthreads();
    output.call(mma.final_regs_c_as_ptr());
    if constexpr (Ctx::kUseTmaC) tma_wait_store_group<0, false>();
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0)
      diagnostic->stamp[4] = megamoe_timestamp();
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x <= Ctx::kNumStages) {
      uint32_t address = cast_smem_ptr_to_uint(&smem.load_mbar[threadIdx.x]);
      asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(address) : "memory");
    }
    __syncthreads();
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (diagnostic && threadIdx.x == 0) {
      diagnostic->stamp[5] = megamoe_timestamp();
      PRAGMA_UNROLL
      for (uint32_t segment = 0; segment < 5; ++segment)
        diagnostic->record.body_ns[diagnostic_body][segment] +=
            diagnostic->stamp[segment + 1] - diagnostic->stamp[segment];
    }
#endif
  }
};
