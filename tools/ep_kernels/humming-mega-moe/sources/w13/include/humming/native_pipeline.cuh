#pragma once

#include <humming/native_ready.cuh>
#include <humming/kernel/native_fullk_body.cuh>
#include <humming/kernel/process_input/activation.cuh>
#include <humming/kernel/process_input/quantization.cuh>

#ifndef NATIVE_PIPELINE_RETIRE_CLAIMED
#define NATIVE_PIPELINE_RETIRE_CLAIMED 0
#endif
#ifndef NATIVE_PIPELINE_PAIRED_ACT
#define NATIVE_PIPELINE_PAIRED_ACT 0
#endif
#ifndef NATIVE_PIPELINE_EARLY_DISPATCH
#define NATIVE_PIPELINE_EARLY_DISPATCH 0
#endif
#ifndef NATIVE_PIPELINE_PHASE_ONE_ONLY
#define NATIVE_PIPELINE_PHASE_ONE_ONLY 0
#endif
#ifndef NATIVE_PIPELINE_PHASE_TWO_EXIT
#define NATIVE_PIPELINE_PHASE_TWO_EXIT 0
#endif
#ifndef NATIVE_PIPELINE_PREFERRED_PAIR_ONCE
#define NATIVE_PIPELINE_PREFERRED_PAIR_ONCE 0
#endif
#ifndef NATIVE_PIPELINE_BLOCK_CLOCKS
#define NATIVE_PIPELINE_BLOCK_CLOCKS 0
#endif
#ifndef NATIVE_PIPELINE_DRAIN_W13_PREFERENCE
#define NATIVE_PIPELINE_DRAIN_W13_PREFERENCE 0
#endif
#if NATIVE_PIPELINE_BLOCK_CLOCKS && !NATIVE_PIPELINE_DIAGNOSTIC
#error "Per-block clocks are validation-only"
#endif

struct NativePipelineState {
  NativeReadyState dispatch;
  unsigned *claim_act, *claim2, *done13, *done_act, *done2;
  void *a2, *as2;
  unsigned *finished;
  uint64_t *clocks;  // diagnostic TU only: first MMA13, first MMA2, last W13, last W2
};

struct NativeActQuant {
  using TargetType = Float8E4M3;
  using QuantScaleType = Float8E8M0;
  static constexpr unsigned kValuesPerThread = 4, kScaleSize = 32;
  static constexpr unsigned kNumWarps = 8, kThreadsPerTask = 256;
  static constexpr bool kStaticTensorScale = false, kDynamicGroupScale = true;
  static constexpr bool kDynamicScale = true, kFusedGroupToken = false;
  static constexpr bool kDynamicTokenMode = false;
  static constexpr ProcessInputQuantizationPhase kPhase = ProcessInputQuantizationPhase::Fused;
};

template <class Activation>
CUDA_INLINE void native_activate(const NativePipelineState &state,
                                 const __nv_bfloat16 *c13, unsigned route, float *scratch) {
  for (unsigned offset = 0; offset < 2304; offset += 256 * 4) {
    unsigned column = offset + threadIdx.x * 4;
    float values[4] = {};
    if (column < 2304) InputActivation<Activation, 2304, 4>::load(values, c13, route, column);
    auto result = quant_group<NativeActQuant>(values, scratch, 1.f);
    if (column < 2304) {
      *reinterpret_cast<unsigned *>(static_cast<uint8_t *>(state.a2) + route * 2304 + column) =
          *reinterpret_cast<const unsigned *>(result.packed);
      if (column % 32 == 0)
        store_scale<Float8E8M0>(state.as2, route * 72 + column / 32, result.scale);
    }
  }
  __threadfence();
  __syncthreads();
}

template <class Activation>
CUDA_INLINE void native_activate_segment(const NativePipelineState &state,
                                         const __nv_bfloat16 *c13,
                                         const unsigned *routes, unsigned segment,
                                         unsigned valid_routes) {
  // Two full warps cover one row; eight lanes cover one canonical group32.
  // Padded rows participate in every shuffle while suppressing payload access.
  for (unsigned round = 0; round < 4; ++round) {
    const unsigned row = round * 4 + (threadIdx.x >> 6);
    const unsigned column = segment * 256 + (threadIdx.x & 63) * 4;
    const unsigned route = routes[row];
    float values[4] = {};
    if (route < valid_routes)
      InputActivation<Activation, 2304, 4>::load(values, c13, route, column);
    auto result = quant_group<NativeActQuant>(values, nullptr, 1.f);
    if (route < valid_routes) {
      *reinterpret_cast<unsigned *>(static_cast<uint8_t *>(state.a2) + route * 2304 + column) =
          *reinterpret_cast<const unsigned *>(result.packed);
      if (column % 32 == 0)
        store_scale<Float8E8M0>(state.as2, route * 72 + column / 32, result.scale);
    }
  }
  __threadfence();
  __syncthreads();
}

CUDA_INLINE unsigned native_increment(unsigned *ptr) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*ptr).fetch_add(
      1u, cuda::memory_order_acq_rel);
}

CUDA_INLINE unsigned native_claim_load(unsigned *ptr) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*ptr).load(
      cuda::memory_order_relaxed);
}

// Early CTAs have a finite deadline. Ordered drain waits for in-flight work
// and exits only when every block has completed W2, including empty layouts.
template <class C13, class C2, class Activation>
CUDA_INLINE void native_pipeline(const KernelParams &p13, const KernelParams &p2,
                                 NativePipelineState state, uint8_t *workspace) {
  const uint64_t deadline = native_ready_now() + state.dispatch.budget_ns;
  if (!native_ready_admit(state.dispatch, deadline)) return;
  __shared__ unsigned snapshot_blocks;
  if (threadIdx.x == 0) {
    if constexpr (NATIVE_PIPELINE_EARLY_DISPATCH) {
      const unsigned layout_phase = native_ready_acquire(state.dispatch.layout);
      if (!state.dispatch.budget_ns && layout_phase != 2) asm volatile("trap;");
      if constexpr (NATIVE_PIPELINE_PHASE_ONE_ONLY) {
        snapshot_blocks = state.dispatch.budget_ns ? (layout_phase == 1 ? 1 : 0) :
            native_ready_acquire(p13.num_tokens_padded_ptr) / 16;
      } else {
        snapshot_blocks = layout_phase == 1 ? 1 :
            native_ready_acquire(p13.num_tokens_padded_ptr) / 16;
      }
    } else {
      snapshot_blocks = p13.num_tokens_padded_ptr[0] / 16;
    }
    if (snapshot_blocks > state.dispatch.block_capacity) asm volatile("trap;");
  }
  __syncthreads();
  const unsigned blocks = snapshot_blocks;
  if constexpr (NATIVE_PIPELINE_PHASE_ONE_ONLY)
    if (blocks == 0) return;
  auto &smem13 = *reinterpret_cast<typename C13::SharedStorage *>(workspace);
  auto &smem2 = *reinterpret_cast<typename C2::SharedStorage *>(workspace);
  __shared__ unsigned phase, m, n;
  unsigned cursor = blocks ? blockIdx.x % blocks : 0;
#if NATIVE_PIPELINE_DRAIN_W13_PREFERENCE
  // A zero-budget drain gets one stock-like initial M/N claim attempt.
  // Completion priority and the global safe claim fallback remain unchanged.
  bool preferred_w13_tried = false;
#endif
  for (;;) {
#if NATIVE_PIPELINE_PREFERRED_PAIR_ONCE
    if (state.dispatch.budget_ns) {
      if (threadIdx.x == 0) {
        phase = 4;
        if (blockIdx.x < 9) {
          const unsigned bit = 1u << blockIdx.x;
          while (native_ready_now() < deadline &&
                 native_ready_acquire(state.dispatch.layout) != 2) {
            const unsigned ready = native_ready_acquire(state.dispatch.ready);
            if ((ready & bit) && (ready & (bit << 9))) {
              // The phase publication may race this final acquire/claim.
              // A winning owner still completes both bodies and activation.
              if (native_ready_acquire(state.dispatch.layout) == 2) break;
              if (!(atomicOr(state.dispatch.claims, bit) & bit)) {
                phase = 1;
                m = 0;
                n = blockIdx.x;
              }
              break;
            }
          }
        }
      }
    } else
#endif
    if (threadIdx.x < 32) {
      const unsigned lane = threadIdx.x;
      unsigned selected_phase = 0;
      do {
        unsigned stop = 0;
        if (lane == 0)
          stop = native_ready_acquire(state.finished) >= blocks ||
                 (state.dispatch.budget_ns && native_ready_now() >= deadline);
#if NATIVE_PIPELINE_PHASE_TWO_EXIT
        if (lane == 0 && state.dispatch.budget_ns)
          stop |= native_ready_acquire(state.dispatch.layout) == 2;
#endif
        if (__shfl_sync(0xffffffffu, stop, 0)) { selected_phase = 4; break; }
        // Completion priority: W2, then activation, then unrelated W13.
        for (unsigned type = 3; type > 0 && selected_phase == 0; --type) {
          if constexpr (NATIVE_PIPELINE_PAIRED_ACT)
            if (type == 2) continue;
#if NATIVE_PIPELINE_DRAIN_W13_PREFERENCE
          if (type == 1 && !state.dispatch.budget_ns && !preferred_w13_tried) {
            preferred_w13_tried = true;
            unsigned won = 0;
            const unsigned preferred_m = blocks ? (blockIdx.x / 9) % blocks : 0;
            const unsigned preferred_n = blockIdx.x % 9;
            if (lane == 0 && blocks) {
              const unsigned bit = 1u << preferred_n;
              const unsigned ready = native_ready_acquire(state.dispatch.ready + preferred_m);
              if ((ready & bit) && (ready & (bit << 9)) &&
                  !(native_claim_load(state.dispatch.claims + preferred_m) & bit))
                won = !(atomicOr(state.dispatch.claims + preferred_m, bit) & bit);
            }
            if (__shfl_sync(0xffffffffu, won, 0)) {
              cursor = preferred_m;
              if (lane == 0) { m = preferred_m; n = preferred_n; }
              selected_phase = 1;
              break;
            }
          }
#endif
          unsigned pending2 = 0;
          for (unsigned offset = 0; offset < blocks && selected_phase == 0; offset += 32) {
            unsigned block = (cursor + offset + lane) % blocks;
            unsigned available = 0;
            unsigned *claim = nullptr;
            bool unclaimed2 = false;
            if (offset + lane < blocks) {
              if (type == 3) {
                claim = state.claim2 + block;
                if constexpr (NATIVE_PIPELINE_RETIRE_CLAIMED) {
                  unsigned remaining = ((1u << 20) - 1) & ~native_claim_load(claim);
                  unclaimed2 = remaining != 0;
                  if (native_ready_acquire(state.done_act + block) == 16)
                    available = remaining;
                } else if (native_ready_acquire(state.done_act + block) == 16) {
                  available = ((1u << 20) - 1) & ~native_claim_load(claim);
                }
              } else if (type == 2) {
                claim = state.claim_act + block;
                if (native_ready_acquire(state.done13 + block) == 18)
                  available = 0xffffu & ~native_claim_load(claim);
              } else {
                claim = state.dispatch.claims + block;
                unsigned ready = native_ready_acquire(state.dispatch.ready + block);
                if constexpr (NATIVE_PIPELINE_PAIRED_ACT)
                  available = ready & (ready >> 9) & 0x1ffu & ~native_claim_load(claim);
                else
                  available = ready & ((1u << 18) - 1) & ~native_claim_load(claim);
              }
            }
            if constexpr (NATIVE_PIPELINE_RETIRE_CLAIMED)
              if (type == 3) pending2 |= __ballot_sync(0xffffffffu, unclaimed2);
            for (;;) {
              unsigned expired = 0;
              if (lane == 0)
                expired = state.dispatch.budget_ns && native_ready_now() >= deadline;
#if NATIVE_PIPELINE_PHASE_TWO_EXIT
              if (lane == 0 && state.dispatch.budget_ns)
                expired |= native_ready_acquire(state.dispatch.layout) == 2;
#endif
              if (__shfl_sync(0xffffffffu, expired, 0)) {
                selected_phase = 4;
                break;
              }
              unsigned candidates = __ballot_sync(0xffffffffu, available != 0);
              if (!candidates) break;
              unsigned winner = __ffs(candidates) - 1, tile = 0, won = 0;
              if (lane == winner) {
                tile = __ffs(available) - 1;
                unsigned bit = 1u << tile;
                won = (atomicOr(claim, bit) & bit) == 0;
                available &= ~bit;
              }
              if (__shfl_sync(0xffffffffu, won, winner)) {
                cursor = __shfl_sync(0xffffffffu, block, winner);
                tile = __shfl_sync(0xffffffffu, tile, winner);
                if (lane == 0) { m = cursor; n = tile; }
                selected_phase = type;
                break;
              }
            }
          }
          // Monotonic claims certify that no future task can be created.
          // The owning CTAs still complete stores/counters before kernel end;
          // the stream join, not this idle CTA, certifies completed output.
          if constexpr (NATIVE_PIPELINE_RETIRE_CLAIMED)
            if (type == 3 && selected_phase == 0 && pending2 == 0)
              selected_phase = 4;
        }
      } while (selected_phase == 0);
      if (lane == 0) phase = selected_phase;
    }
    __syncthreads();
    if (phase == 4) return;
    const unsigned *routes = p13.sorted_ids_ptr + m * 16;
    if (phase == 1) {
      NativeFullKBody<C13>::run(smem13, p13, routes, p13.expert_ids_ptr[m], n, state.clocks);
      if constexpr (NATIVE_PIPELINE_PAIRED_ACT) {
        static_assert(C13::ProblemShape::N == 4608 && C13::ProblemShape::K == 5120);
#if NATIVE_PIPELINE_RACE_TEST
        native_pipeline_race_gate(reinterpret_cast<unsigned *>(state.clocks + 4), 1);
#endif
        NativeFullKBody<C13>::run(smem13, p13, routes, p13.expert_ids_ptr[m], n + 9,
                                 state.clocks);
        native_activate_segment<Activation>(
            state, static_cast<const __nv_bfloat16 *>(p13.c), routes, n,
            p13.shape_m * p13.top_k);
        if (threadIdx.x == 0) {
          atomicOr(state.dispatch.claims + m, 1u << (n + 9));
          const unsigned old = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
              state.done13[m]).fetch_add(2u, cuda::memory_order_acq_rel);
          if (old == 16) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device>(state.claim_act[m]).store(
                0xffffu, cuda::memory_order_release);
            cuda::atomic_ref<unsigned, cuda::thread_scope_device>(state.done_act[m]).store(
                16u, cuda::memory_order_release);
          }
        }
      } else if (threadIdx.x == 0) native_increment(state.done13 + m);
#if NATIVE_PIPELINE_DIAGNOSTIC
      if (threadIdx.x == 0)
        atomicMax(reinterpret_cast<unsigned long long *>(state.clocks + 2),
                  static_cast<unsigned long long>(native_ready_now()));
#endif
    } else if (phase == 2) {
      unsigned route = routes[n];
      if (route < p13.shape_m * p13.top_k)
        native_activate<Activation>(state, static_cast<const __nv_bfloat16 *>(p13.c), route,
                                    reinterpret_cast<float *>(workspace));
      if (threadIdx.x == 0) native_increment(state.done_act + m);
    } else {
      NativeFullKBody<C2>::run(smem2, p2, routes, p13.expert_ids_ptr[m], n,
                             state.clocks ? state.clocks + 1 : nullptr
#if NATIVE_PIPELINE_RACE_TEST
                             , reinterpret_cast<unsigned *>(state.clocks + 4)
#endif
                             );
#if NATIVE_PIPELINE_DIAGNOSTIC
      if (threadIdx.x == 0)
        atomicMax(reinterpret_cast<unsigned long long *>(state.clocks + 3),
                  static_cast<unsigned long long>(native_ready_now()));
#endif
      if (threadIdx.x == 0 && native_increment(state.done2 + m) + 1 == 20) {
#if NATIVE_PIPELINE_BLOCK_CLOCKS
        // This owner acquired every preceding tile's W2 completion chain.
        // All tile stores and their CTA barriers precede the 19->20 RMW.
        state.clocks[4 + m] = native_ready_now();
#endif
        native_increment(state.finished);
      }
    }
    __syncthreads();
#if NATIVE_PIPELINE_PREFERRED_PAIR_ONCE
    if (state.dispatch.budget_ns) return;
#endif
  }
}

extern "C" __global__ void native_pipeline_reset(NativePipelineState state) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
       i < state.dispatch.block_capacity; i += gridDim.x * blockDim.x) {
    state.dispatch.claims[i] = state.claim_act[i] = state.claim2[i] = 0;
    state.done13[i] = state.done_act[i] = state.done2[i] = 0;
#if NATIVE_PIPELINE_BLOCK_CLOCKS
    state.clocks[4 + i] = 0;
#endif
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned *epoch = const_cast<unsigned *>(state.dispatch.epoch);
    unsigned next = epoch[0] + 1;
    epoch[0] = next ? next : 1;
    epoch[1] = 0;
    *state.finished = 0;
#if NATIVE_PIPELINE_DIAGNOSTIC
    for (unsigned i = 0; i < 4; ++i) state.clocks[i] = 0;
#endif
  }
}
