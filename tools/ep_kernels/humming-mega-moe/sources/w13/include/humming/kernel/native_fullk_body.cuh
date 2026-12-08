#pragma once

#include <humming/kernel/humming.cuh>

#if NATIVE_PIPELINE_RACE_TEST
// Test specialization only. Hold a claimed task until another stream publishes
// phase 2. All CTA threads rejoin before finishing the original arithmetic.
CUDA_INLINE void native_pipeline_race_gate(unsigned *control, unsigned target) {
  if (native_ready_acquire(control) != target) return;
  __syncthreads();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device>(control[1]).store(
        target, cuda::memory_order_release);
    const uint64_t limit = native_ready_now() + 200000000ull;
    while (!native_ready_acquire(control + 2)) {
      if (native_ready_now() >= limit) {
        control[3] = 1;
        break;
      }
    }
  }
  __syncthreads();
}
#endif

// Full-K M16/N256 body with the same pipeline and math as the frozen kernel.
// New contexts restart barrier parity when the CTA switches W13/W2.
template <class Ctx>
struct NativeFullKBody {
  using P = ProducerPipeline<Ctx>;
  using Q = ConsumerPipeline<Ctx>;
  using MA = MainloopArithmetic<Ctx>;
  using EA = EpilogueArithmetic<Ctx>;
  using MM = Mma<Ctx, MA>;
  using E = EpiloguePipeline<Ctx, MM, EA>;
  using R = S2RMemoryPipeline<Ctx, MM, E>;
  static_assert(Ctx::kUseMxmma && Ctx::kIsIndexedGemm);
  static_assert(!Ctx::kUseStreamK && !Ctx::kUsePdl && !Ctx::kUseWarpSpec);
  static_assert(Ctx::kNumThreads == 256);
#if NATIVE_PIPELINE_FLEX_STAGES
  static_assert(Ctx::kNumStages == 2 || Ctx::kNumStages == 3);
#else
  static_assert(Ctx::kNumStages == 3);
#endif
  static_assert(!Ctx::kUseTmaA && !Ctx::kUseTmaB && !Ctx::kUseTmaBS && !Ctx::kUseTmaC);

  CUDA_INLINE static void run(typename Ctx::SharedStorage &smem,
                              const KernelParams &params, const unsigned *routes,
                              unsigned expert, unsigned n, uint64_t *first_mma = nullptr
#if NATIVE_PIPELINE_RACE_TEST
                              , unsigned *race_control = nullptr
#endif
                              ) {
    Ctx ctx(smem, params);
    for (unsigned row = threadIdx.x; row < 16; row += 256) {
      unsigned id = routes[row];
      ctx.get_wr_row_index()[row] = id;
      ctx.get_rd_row_index()[row] = id / params.top_k;
    }
    __syncthreads();
    MA ma;
    EA ea;
    MM mma(ctx, ma);
    E epilogue(ctx, ea);
    P producer(ctx);
    Q consumer(ctx);
    R s2r(ctx, mma, epilogue);
    producer.init_mbarrier();
    mbarrier_init_sync<false>();
    constexpr unsigned stages = Ctx::kNumStages;
    constexpr unsigned iters = Ctx::ProblemShape::K / Ctx::BlockShape::K;
    mma.zero_accum();
    __syncthreads();
    producer.seek(expert, 0, n, 0, params.shape_m, 0);
    s2r.seek(0);
    epilogue.seek(expert, 0, n, params.shape_m, 0);
    epilogue.set_streamk_state(1, 0, 0);
    producer.template load_stage<true, true>(0);
    unroll_for<1, MAX(stages - 1, 2), 3>([&](unsigned stage) {
      producer.load_stage(stage, stage < iters);
    });
    consumer.template wait_stage<true>(stages);
    s2r.template load_stage_iter<true>(0, 0);
    mma.transform_b(0, 0);
    auto consume = [&](unsigned stage, unsigned iteration) {
      const unsigned remaining = iters - iteration;
      if (remaining == 1) producer.load_channel();
      PRAGMA_UNROLL
      for (unsigned wi = 0; wi < Ctx::kWarpIters; ++wi) {
#if NATIVE_PIPELINE_DIAGNOSTIC
        if (first_mma && iteration == 0 && wi == 0 && threadIdx.x == 0) {
          uint64_t now;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          atomicCAS(reinterpret_cast<unsigned long long *>(first_mma), 0ull,
                    static_cast<unsigned long long>(now));
        }
#endif
        if constexpr (Ctx::kWarpIters == 1) {
          mma.run(stage, wi);
          __syncthreads();
          if constexpr (stages > 2)
            producer.load_stage(stage + stages - 1, remaining >= stages);
        }
        if (wi == Ctx::kWarpIters - 1 && remaining > 1)
          consumer.wait_stage((stage + 1) % stages);
        s2r.load_stage_iter(stage, wi + 1);
        if constexpr (Ctx::kWarpIters > 1) mma.run(stage, wi);
        if (Ctx::kWarpIters > 1 && wi == Ctx::kWarpIters - 2) {
          __syncthreads();
          if constexpr (stages > 2)
            producer.load_stage(stage + stages - 1, remaining >= stages);
        }
        mma.transform_b(((wi + 1) % Ctx::kWarpIters) % 2,
                        (wi + 1) % Ctx::kWarpIters);
      }
      // With two slots, refill the consumed slot only after all its register
      // prefetches have finished. The three-slot early refill targets a
      // different slot and would overwrite the next unread tile here.
      if constexpr (stages == 2)
        producer.load_stage(stage, remaining > stages);
#if NATIVE_PIPELINE_RACE_TEST
      if (race_control && iteration == 0)
        native_pipeline_race_gate(race_control, 3);
#endif
    };
    for (unsigned cycle = 0; cycle < iters / stages; ++cycle)
      unroll_for<0, stages, 3>([&](unsigned stage) { consume(stage, cycle * stages + stage); });
    unroll_for<0, stages, 3>([&](unsigned stage) {
      if (stage < iters % stages) consume(stage, iters / stages * stages + stage);
    });
    consumer.wait_channel();
    s2r.load_channel(0);
    __syncthreads();
    epilogue.call(mma.final_regs_c_as_ptr());
    __threadfence();
    __syncthreads();
  }
};
