

#define HUMMING_SM_VERSION 120
#define HUMMING_SHAPE_N 4608
#define HUMMING_SHAPE_K 5120
#define HUMMING_PAD_SHAPE_N 0
#define HUMMING_PAD_SHAPE_K 0
#define HUMMING_NUM_EXPERTS 13
#define HUMMING_INPUT_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE_N 0
#define HUMMING_USE_INT_WEIGHT_SCALE 0
#define HUMMING_USE_FUSED_E8M0_SCALE 0
#define HUMMING_HAS_ZERO_POINT 0
#define HUMMING_IS_FP_ZERO_POINT 0
#define HUMMING_HAS_BIAS 0
#define HUMMING_USE_PACKED_K_LAYOUT 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_IS_BLOCK_WEIGHT_SCALE 0
#define HUMMING_IS_GROUP_WEIGHT_SCALE 1
#define HUMMING_IS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE_2 0
#define HUMMING_IS_TENSOR_WEIGHT_SCALE_2 0
#define HUMMING_HAS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_HAS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_HAS_INPUT_SCALE 1
#define HUMMING_HAS_INPUT_SCALE_2 0
#define HUMMING_IS_GROUP_INPUT_SCALE 1
#define HUMMING_IS_TOKEN_INPUT_SCALE 0
#define HUMMING_IS_TENSOR_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE_2 0
#define HUMMING_IS_TENSOR_INPUT_SCALE_2 0
#define HUMMING_USE_RAW_WEIGHT 0
#define HUMMING_USE_FLAT_WEIGHT 0
#define HUMMING_USE_LDMATRIX_DEQUANT 0
#define HUMMING_USE_NATIVE_DEQUANT 0
#define HUMMING_USE_BLOCK_SCALED_MMA 1
#define HUMMING_MMA_SCALE_GROUP_SIZE 32

#define HUMMING_USE_F16_ACCUM 0
#define HUMMING_USE_BATCH_INVARIANT 0
#define HUMMING_USE_M_MAJOR_INPUT_SCALE 0
#define HUMMING_USE_GROUPED_INTERLEAVED_OUTPUT 0
#define HUMMING_GEMM_TYPE_ID 1
#define HUMMING_IS_INDEXED_GEMM 1
#define HUMMING_IS_GROUPED_GEMM 0
#define HUMMING_IS_GROUPED_CONTIGUOUS_GEMM 0
#define HUMMING_IS_GROUPED_MASKED_GEMM 0

#define HUMMING_USE_STREAM_K 1
#define HUMMING_WGMMA_USE_LATE_AS 0
#define HUMMING_WGMMA_SPLIT_ISSUE_WAIT 0
#define HUMMING_NUM_STAGES 2
#define HUMMING_PRODUCER_STAGE_UNROLL 3
#define HUMMING_CONSUMER_STAGE_UNROLL 3
#define HUMMING_NUM_CTAS_PER_SM 1
#define HUMMING_UMMA_NUM_DEQUANT_WARPGROUPS 1
#define HUMMING_UMMA_CTA_GROUP_SIZE 1
#define HUMMING_OUTPUT_CHUNK_ROWS 0
#define HUMMING_USE_WARP_SPEC 0
#define HUMMING_USE_TMA 0
#define HUMMING_USE_TMA_A 0
#define HUMMING_USE_TMA_AS 0
#define HUMMING_USE_TMA_AS2 0
#define HUMMING_USE_TMA_B 0
#define HUMMING_USE_TMA_C 0
#define HUMMING_USE_TMA_BS 0
#define HUMMING_USE_TMA_BS2 0
#define HUMMING_USE_TMA_BZP 0
#define HUMMING_USE_TMA_BIAS 0
#define HUMMING_MULTI_CAST_SIZE_A 1
#define HUMMING_MULTI_CAST_SIZE_B 1
#define HUMMING_USE_PDL 0
#define HUMMING_RASTER_GROUP_M 1
#define HUMMING_EVICT_WEIGHTS_FIRST 1
#define HUMMING_MMA_TYPE_ID 3
#define HUMMING_USE_UMMA_SS 0
#ifdef HUMMING_BALANCED_TILES
#define HUMMING_BLOCK_SHAPE_N 128
#else
#define HUMMING_BLOCK_SHAPE_N 256
#endif
#define HUMMING_NUM_THREADS HUMMING_BLOCK_SHAPE_N
#define HUMMING_NUM_MATH_THREADS HUMMING_NUM_THREADS
#define HUMMING_NUM_LOAD_THREADS HUMMING_NUM_THREADS
#define HUMMING_SMEM_REUSE_MODE_ID 2

#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_USE_NATIVE_LDMATRIX_DEQUANT 0
#define HUMMING_BLOCK_SHAPE_M 16
#define HUMMING_BLOCK_SHAPE_K 128


#pragma once

#include <humming/scheduler.cuh>
#include <humming/utils/all.cuh>

#include <humming/arith/epilogue_arith.cuh>
#include <humming/arith/mainloop_arith.cuh>

#include <humming/epilogue/pipeline.cuh>
#include <humming/memory/g2s_pipeline.cuh>
#include <humming/memory/s2r_pipeline.cuh>
#include <humming/mma/all.cuh>

#include <humming/datatype/dequant.cuh>

#if HUMMING_STREAMK_RETURN
#include <cuda/atomic>
#endif
#if HUMMING_NATIVE_READY
#include <humming/native_ready.cuh>
#endif

#include <humming/kernel/process_input/activation.cuh>
struct FusedW13Activation {
static constexpr ActivationType kType = ActivationType::BinarySplit;
__device__ static float apply(float a, float b) { return ([](float a, float b) {
    const float gate = fminf(a, 10.0f);
    const float up = fmaxf(fminf(b, 10.0f), -10.0f);
    return (gate / (1.0f + expf(-gate))) * up;
})(a, b); }
};
#include <humming/fused_w13_act_full_k.cuh>
#include <humming/full_k_w13_scheduler.cuh>

template <bool kUseTma>
class KernelTensorParamType {
public:
  using Type = std::conditional_t<kUseTma, CUtensorMap const, void *const>;
};

CUDA_INLINE const void *param_to_ptr(const CUtensorMap &x) { return &x; }
CUDA_INLINE const void *param_to_ptr(void *const &x) { return x; }


template <
    class MmaOpClass,
    class ProblemShape, class BlockShape, class WarpShape, class PadShape,
    class ElementA, class ElementQB, class ElementC, class ElementBS,
    class LayerConfig, class ComputeConfig, class TuningConfig>
__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaA>::Type A,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaB>::Type B,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaC>::Type C,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS>::Type AS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS2>::Type AS2,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS>::Type BS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBZP>::Type BZP,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBias>::Type Bias,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS2>::Type BS2,
    const uint32_t *sorted_ids_ptr,
    const uint32_t *expert_ids_ptr,
    const uint32_t *num_tokens_padded_ptr,
    const uint32_t *expert_layout_ptr,
    CUtensorMap *tensor_map_buffer,
    int32_t *locks,
    uint32_t shape_m,
    uint32_t top_k,
    bool use_int64_expert_layout
#if HUMMING_NATIVE_READY
    , NativeReadyState ready_state
#endif
    ) {

  uint64_t debug_start_clock = debug_kernel_timer_start();
  constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;
  constexpr uint32_t kNumStages = TuningConfig::kNumStages;
  constexpr bool kUsePdl = TuningConfig::kUsePdl;

  using SharedStorage = SharedStorage<
      MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Ctx = KernelContext<
      MmaOpClass, ProblemShape, BlockShape, WarpShape, PadShape,
      ElementA, ElementQB, ElementC, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
#if HUMMING_NATIVE_READY
  static_assert(!kUsePdl, "native ready scheduling requires PDL disabled");
  using Scheduler = NativeReadyScheduler<Ctx>;
  const uint64_t ready_deadline = native_ready_now() + ready_state.budget_ns;
  if (!native_ready_admit(ready_state, ready_deadline)) return;
#else
  using Scheduler = FullKW13Scheduler<Ctx>;
#endif
  using ProducerPipeline = ProducerPipeline<Ctx>;
  using ConsumerPipeline = ConsumerPipeline<Ctx>;
  using MainloopArithmetic = MainloopArithmetic<Ctx>;
  using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
  using MMA = Mma<Ctx, MainloopArithmetic>;
  using Epilogue = FusedW13Epilogue<Ctx, MMA, EpilogueArithmetic>;
  using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;

  extern __shared__ int4 shared_memory[];
  auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);

  const KernelParams params{
      shape_m, top_k, use_int64_expert_layout,
      param_to_ptr(A), param_to_ptr(B), param_to_ptr(AS), param_to_ptr(AS2), param_to_ptr(BS),
      param_to_ptr(BZP), param_to_ptr(Bias), param_to_ptr(C), param_to_ptr(BS2),
      sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr, expert_layout_ptr,
      tensor_map_buffer, locks};
  auto ctx = Ctx(smem, params);

#if HUMMING_NATIVE_READY
  auto scheduler = Scheduler(ctx, ready_state, ready_deadline);
#else
  auto scheduler = Scheduler(ctx);
#endif
  auto mainloop_arith = MainloopArithmetic();
  auto epilogue_arith = EpilogueArithmetic();
  auto mma = MMA(ctx, mainloop_arith);
  auto epilogue = Epilogue(ctx, epilogue_arith);
  auto producer = ProducerPipeline(ctx);
  auto consumer = ConsumerPipeline(ctx);
  auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

  producer.init_mbarrier();
  mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();

  bool pdl_waited = false;
  while (scheduler.get_next_block()) {
    debug_kernel_timeout_check(debug_start_clock);
    mma.zero_accum();
    __syncthreads();

    uint32_t &slice_iters = scheduler.slice_iters;
    constexpr uint32_t kStaticSliceIters = ProblemShape::K / BlockShape::K;
    const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
    producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);
    s2r_pipe.seek(scheduler.m_offset);
    if constexpr (Ctx::kUseTmaA) producer.prefetch_stage();
    epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
    epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);

    if constexpr (TuningConfig::kUseTmaC) {
      tma_wait_store_group<0, true>();
      __syncthreads();
    }
    if constexpr (kUsePdl) {
      if (!pdl_waited) {
        griddepcontrol_wait();
        if (threadIdx.x == 0) griddepcontrol_launch_dependents();
        pdl_waited = true;
      }
    }
    producer.template load_stage<true, true>(0);
    unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
      producer.load_stage(stage_id, stage_id < num_slice_iters);
    });

    consumer.template wait_stage<true>(kNumStages);
    s2r_pipe.template load_stage_iter<true>(0, 0);
    mma.transform_b(0, 0);

    auto consume_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
      debug_kernel_timeout_check(debug_start_clock);
      const uint32_t remaining_iters = num_slice_iters - slice_iter;
      if (remaining_iters == 1) producer.load_channel();
      PRAGMA_UNROLL
      for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
        if constexpr (Ctx::kWgmmaSplitIssueWait) {
          mma.issue(stage_id, warp_iter_id);
          if constexpr (Ctx::kWarpIters == 1) {
            // Refill a different stage; the current WGMMA stage stays live until wait.
            __syncthreads();
            if constexpr (kNumStages > 2)
              producer.load_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages);
          }
          if (warp_iter_id == Ctx::kWarpIters - 1 && remaining_iters > 1)
            consumer.wait_stage((stage_id + 1) % kNumStages);
          const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
          else
            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
          mma.wait_and_promote(stage_id, warp_iter_id);
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);

          if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
            __syncthreads();
            if constexpr (kNumStages > 2)
              producer.load_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages);
          }
        } else {
          if constexpr (Ctx::kWarpIters == 1) {
            mma.run(stage_id, warp_iter_id);
            __syncthreads();
            if constexpr (kNumStages > 2) {
              producer.load_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages);
            }
          }
          if (warp_iter_id == Ctx::kWarpIters - 1 && remaining_iters > 1) {
            consumer.wait_stage((stage_id + 1) % kNumStages);
          }
          constexpr bool kDeferScalePrefetch = Ctx::kUseWgmma && ElementA::kBits < 16 &&
                                               (Ctx::kPreserveASForPromotion || Ctx::kPreserveBSForPromotion);
          if constexpr (kDeferScalePrefetch) {
            s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
            if constexpr (Ctx::kWarpIters > 1) mma.run(stage_id, warp_iter_id);
            s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);
          } else {
            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
            if constexpr (Ctx::kWarpIters > 1) mma.run(stage_id, warp_iter_id);
          }
          if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
            __syncthreads();
            if constexpr (kNumStages > 2) {
              producer.load_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages);
            }
          }
        }
        mma.transform_b(
            ((warp_iter_id + 1) % Ctx::kWarpIters) % 2,
            (warp_iter_id + 1) % Ctx::kWarpIters);
      }
      if constexpr (kNumStages == 2) {
        producer.load_stage(stage_id, remaining_iters > kNumStages);
      }
    };

    const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
    for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
      unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
        consume_stage(stage_id, cycle_id * kNumStages + stage_id);
      });
    }
    const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
    unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
      if (stage_id < tail_stage_iters) {
        consume_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
      }
    });

    consumer.wait_channel();
    s2r_pipe.load_channel(scheduler.slice_id);
    __syncthreads();
    epilogue.call(mma.final_regs_c_as_ptr());
    if (BZP && threadIdx.x == 0) {
      auto *diagnostic = reinterpret_cast<unsigned *>(const_cast<void *>(ctx.params.bzp));
      const unsigned tile = scheduler.m_block_id * (ProblemShape::N / BlockShape::N) + scheduler.n_block_id;
      diagnostic[tile * 6 + 3] = scheduler.k_block_id;
      diagnostic[tile * 6 + 4] = scheduler.slice_iters;
      diagnostic[tile * 6 + 5] = blockIdx.x + 1;
    }
#if HUMMING_STREAMK_RETURN
    // The unchanged launcher supplies the ordinary locks followed by independent
    // per-tile slice counters and per-M-block completed-N-tile counters.
    static_assert(!Ctx::kUseTmaC && Ctx::kUseStreamK);
    static_assert(BlockShape::M == 16 && BlockShape::N == 256);
    constexpr unsigned return_n_tiles = ProblemShape::N / BlockShape::N;
    const unsigned native_locks = (gridDim.x + gridDim.x / 10) *
        SharedStorage::kNumStreamKLocksPerTile;
    const unsigned return_m_blocks = (shape_m + Ctx::kNumExperts * 15 + 15) / 16;
    auto* slice_done = reinterpret_cast<unsigned*>(locks + native_locks);
    auto* done2 = slice_done + return_m_blocks * return_n_tiles;
    // Every output writer contributes its stores before the CTA owner publishes.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> slices(
          slice_done[scheduler.m_block_id * return_n_tiles + scheduler.n_block_id]);
      unsigned arrived = slices.fetch_add(1, cuda::memory_order_acq_rel) + 1;
      if (arrived == scheduler.slice_count) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(done2[scheduler.m_block_id])
            .fetch_add(1, cuda::memory_order_acq_rel);
      }
    }
    __syncthreads();
#endif
  }

  __syncthreads();
  if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {
    asm volatile("barrier.cluster.arrive;\n");
    asm volatile("barrier.cluster.wait;\n");
  }
};



class MmaOpClass {
public:
using ElementB = FloatingPointType<4, 2, 1>;
  static constexpr MmaType kMmaType = MmaType::MXMMA;
  using MmaShape = Shape<16, 8, 32>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kScaleVec = 1;
  static constexpr uint32_t kATypeBits = 8;
  static constexpr uint32_t kBTypeBits = 4;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr uint32_t kSFTypeBits = 8;
  static constexpr bool kSFIsE4M3 = false;
  static constexpr bool kNativeMixed = true;

  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[2];
  using CRegisters = float[4];
  using DRegisters = float[4];

  CUDA_INLINE
  static void fma(uint32_t *a, uint32_t *b, uint32_t sfa, uint32_t sfb, float *c, float *d, uint32_t byte_id_a, uint32_t thread_id_a, uint32_t byte_id_b, uint32_t thread_id_b) {
    asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, "
      "{%17}, {%18, %19};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "r"(sfa), "h"((uint16_t)byte_id_a), "h"((uint16_t)thread_id_a),
        "r"(sfb), "h"((uint16_t)byte_id_b), "h"((uint16_t)thread_id_b)
    );
  };
};

class LayerConfig {
public:
  static constexpr auto kSmVersion = 120u;
  static constexpr auto kShapeN = 4608u;
  static constexpr auto kShapeK = 5120u;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 13u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kInputScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = false;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = false;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = false;
  static constexpr auto kHasInputScale = true;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = true;
  static constexpr auto kIsTokenInputScale = false;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = false;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = false;
  static constexpr auto kUseBlockScaledMma = true;
  static constexpr auto kMmaScaleGroupSize = 32u;
};

class ComputeConfig {
public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kUseGroupedInterleavedOutput = false;
  static constexpr auto kGemmType = GemmType::INDEXED;
  static constexpr auto kGemmTypeId = 1u;
  static constexpr auto kIsIndexedGemm = true;
  static constexpr auto kIsGroupedGemm = false;
  static constexpr auto kIsGroupedContiguousGemm = false;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
public:
  static constexpr auto kMmaType = MmaType::MXMMA;
  static constexpr auto kUseStreamK = true;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = false;
  static constexpr auto kNumStages = 2u;
  static constexpr auto kProducerStageUnroll = 3u;
  static constexpr auto kConsumerStageUnroll = 3u;
  static constexpr auto kNumCtasPerSm = 1u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = true;
  static constexpr auto kMmaTypeId = 3u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr unsigned kNumThreads = HUMMING_NUM_THREADS;
  static constexpr unsigned kNumMathThreads = HUMMING_NUM_MATH_THREADS;
  static constexpr unsigned kNumLoadThreads = HUMMING_NUM_LOAD_THREADS;
  static constexpr auto kSmemReuseModeId = 2u;
};

using SharedStorageType = SharedStorage<
    MmaOpClass,
    Shape<16, HUMMING_BLOCK_SHAPE_N, 128>,
    Shape<16, 32, 128>,
    FloatingPointType<8, 4, 3>,
    FloatingPointType<4, 2, 1>,
    FloatingPointType<8, 8, 0>,
    LayerConfig,
    ComputeConfig,
    TuningConfig>;



extern "C" __constant__ uint32_t SMEM_SIZE = sizeof(SharedStorageType);
extern "C" __constant__ uint32_t OUTPUT_TILE_ROWS = SharedStorageType::kOutputTileRows;
extern "C" __constant__ uint32_t OUTPUT_TILE_COLUMNS = SharedStorageType::kOutputTileColumns;
extern "C" __constant__ uint32_t NUM_STREAM_K_LOCKS_PER_TILE = SharedStorageType::kNumStreamKLocksPerTile;
extern "C" __constant__ uint32_t SMEM_SIZE_A = 
    SharedStorageType::kNumStages * SharedStorageType::kStageSizeA * sizeof(int4);
extern "C" __constant__ uint32_t SMEM_SIZE_B = 
    SharedStorageType::kNumStages * SharedStorageType::kStageSizeB * sizeof(int4);
extern "C" __constant__ uint32_t SMEM_SIZE_REDUCE = sizeof(SharedStorageType::reduce);

extern "C" __constant__ uint32_t PROBLEM_SHAPE_N = 4608;
extern "C" __constant__ uint32_t PROBLEM_SHAPE_K = 5120;

extern "C" __constant__ uint32_t BLOCK_SHAPE_M = 16;
extern "C" __constant__ uint32_t BLOCK_SHAPE_N = HUMMING_BLOCK_SHAPE_N;
extern "C" __constant__ uint32_t BLOCK_SHAPE_K = 128;

extern "C" __constant__ uint32_t WARP_SHAPE_M = 16;
extern "C" __constant__ uint32_t WARP_SHAPE_N = 32;
extern "C" __constant__ uint32_t WARP_SHAPE_K = 128;

extern "C" __constant__ uint32_t A_DTYPE_ID = FloatingPointType<8, 4, 3>::kId;
extern "C" __constant__ uint32_t B_DTYPE_ID = FloatingPointType<4, 2, 1>::kId;
extern "C" __constant__ uint32_t C_DTYPE_ID = FloatingPointType<16, 8, 7>::kId;
extern "C" __constant__ uint32_t BS_DTYPE_ID = FloatingPointType<8, 8, 0>::kId;

extern "C" __constant__ uint32_t SM_VERSION = 120;
extern "C" __constant__ uint32_t SHAPE_N = 4608;
extern "C" __constant__ uint32_t SHAPE_K = 5120;
extern "C" __constant__ uint32_t PAD_SHAPE_N = 0;
extern "C" __constant__ uint32_t PAD_SHAPE_K = 0;
extern "C" __constant__ uint32_t NUM_EXPERTS = 13;
extern "C" __constant__ uint32_t INPUT_SCALE_GROUP_SIZE = 32;
extern "C" __constant__ uint32_t WEIGHT_SCALE_GROUP_SIZE = 32;
extern "C" __constant__ uint32_t WEIGHT_SCALE_GROUP_SIZE_N = 0;
extern "C" __constant__ uint32_t USE_INT_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t USE_FUSED_E8M0_SCALE = 0;
extern "C" __constant__ uint32_t HAS_ZERO_POINT = 0;
extern "C" __constant__ uint32_t IS_FP_ZERO_POINT = 0;
extern "C" __constant__ uint32_t HAS_BIAS = 0;
extern "C" __constant__ uint32_t USE_PACKED_K_LAYOUT = 0;
extern "C" __constant__ uint32_t IS_CHANNEL_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t IS_BLOCK_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t IS_GROUP_WEIGHT_SCALE = 1;
extern "C" __constant__ uint32_t IS_TENSOR_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t IS_CHANNEL_WEIGHT_SCALE_2 = 0;
extern "C" __constant__ uint32_t IS_TENSOR_WEIGHT_SCALE_2 = 0;
extern "C" __constant__ uint32_t HAS_CHANNEL_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t HAS_TENSOR_WEIGHT_SCALE = 0;
extern "C" __constant__ uint32_t HAS_INPUT_SCALE = 1;
extern "C" __constant__ uint32_t HAS_INPUT_SCALE_2 = 0;
extern "C" __constant__ uint32_t IS_GROUP_INPUT_SCALE = 1;
extern "C" __constant__ uint32_t IS_TOKEN_INPUT_SCALE = 0;
extern "C" __constant__ uint32_t IS_TENSOR_INPUT_SCALE = 0;
extern "C" __constant__ uint32_t IS_TOKEN_INPUT_SCALE_2 = 0;
extern "C" __constant__ uint32_t IS_TENSOR_INPUT_SCALE_2 = 0;
extern "C" __constant__ uint32_t USE_RAW_WEIGHT = 0;
extern "C" __constant__ uint32_t USE_FLAT_WEIGHT = 0;
extern "C" __constant__ uint32_t USE_LDMATRIX_DEQUANT = 0;
extern "C" __constant__ uint32_t USE_NATIVE_DEQUANT = 0;
extern "C" __constant__ uint32_t USE_BLOCK_SCALED_MMA = 1;
extern "C" __constant__ uint32_t MMA_SCALE_GROUP_SIZE = 32;

extern "C" __constant__ uint32_t USE_F16_ACCUM = 0;
extern "C" __constant__ uint32_t USE_BATCH_INVARIANT = 0;
extern "C" __constant__ uint32_t USE_M_MAJOR_INPUT_SCALE = 0;
extern "C" __constant__ uint32_t USE_GROUPED_INTERLEAVED_OUTPUT = 0;
extern "C" __constant__ uint32_t GEMM_TYPE_ID = 1;
extern "C" __constant__ uint32_t IS_INDEXED_GEMM = 1;
extern "C" __constant__ uint32_t IS_GROUPED_GEMM = 0;
extern "C" __constant__ uint32_t IS_GROUPED_CONTIGUOUS_GEMM = 0;
extern "C" __constant__ uint32_t IS_GROUPED_MASKED_GEMM = 0;

extern "C" __constant__ uint32_t USE_STREAM_K = 1;
extern "C" __constant__ uint32_t WGMMA_USE_LATE_AS = 0;
extern "C" __constant__ uint32_t WGMMA_SPLIT_ISSUE_WAIT = 0;
extern "C" __constant__ uint32_t NUM_STAGES = 2;
extern "C" __constant__ uint32_t PRODUCER_STAGE_UNROLL = 3;
extern "C" __constant__ uint32_t CONSUMER_STAGE_UNROLL = 3;
extern "C" __constant__ uint32_t NUM_CTAS_PER_SM = 1;
extern "C" __constant__ uint32_t UMMA_NUM_DEQUANT_WARPGROUPS = 1;
extern "C" __constant__ uint32_t UMMA_CTA_GROUP_SIZE = 1;
extern "C" __constant__ uint32_t OUTPUT_CHUNK_ROWS = 0;
extern "C" __constant__ uint32_t USE_WARP_SPEC = 0;
extern "C" __constant__ uint32_t USE_TMA = 0;
extern "C" __constant__ uint32_t USE_TMA_A = 0;
extern "C" __constant__ uint32_t USE_TMA_AS = 0;
extern "C" __constant__ uint32_t USE_TMA_AS2 = 0;
extern "C" __constant__ uint32_t USE_TMA_B = 0;
extern "C" __constant__ uint32_t USE_TMA_C = 0;
extern "C" __constant__ uint32_t USE_TMA_BS = 0;
extern "C" __constant__ uint32_t USE_TMA_BS2 = 0;
extern "C" __constant__ uint32_t USE_TMA_BZP = 0;
extern "C" __constant__ uint32_t USE_TMA_BIAS = 0;
extern "C" __constant__ uint32_t MULTI_CAST_SIZE_A = 1;
extern "C" __constant__ uint32_t MULTI_CAST_SIZE_B = 1;
extern "C" __constant__ uint32_t USE_PDL = 0;
extern "C" __constant__ uint32_t RASTER_GROUP_M = 1;
extern "C" __constant__ uint32_t EVICT_WEIGHTS_FIRST = 1;
extern "C" __constant__ uint32_t MMA_TYPE_ID = 3;
extern "C" __constant__ uint32_t USE_UMMA_SS = 0;
extern "C" __constant__ uint32_t NUM_THREADS = HUMMING_NUM_THREADS;
extern "C" __constant__ uint32_t NUM_MATH_THREADS = HUMMING_NUM_MATH_THREADS;
extern "C" __constant__ uint32_t NUM_LOAD_THREADS = HUMMING_NUM_LOAD_THREADS;
extern "C" __constant__ uint32_t SMEM_REUSE_MODE_ID = 2;

auto ptr = reinterpret_cast<void*>(&humming<
    MmaOpClass,
    Shape<0, 4608, 5120>,
    Shape<16, HUMMING_BLOCK_SHAPE_N, 128>,
    Shape<16, 32, 128>,
    Shape<0, 0, 0>,
    FloatingPointType<8, 4, 3>,
    FloatingPointType<4, 2, 1>,
    FloatingPointType<16, 8, 7>,
    FloatingPointType<8, 8, 0>,
    LayerConfig,
    ComputeConfig,
    TuningConfig>);
