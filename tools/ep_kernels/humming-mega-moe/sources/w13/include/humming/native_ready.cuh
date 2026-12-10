#pragma once

#include <cuda/atomic>
#include <humming/scheduler.cuh>

// One generation per buffer set. Reset precedes the stream fork; the next
// reset waits for dispatch, both consumers, and final Combine.
struct NativeReadyState {
  const unsigned *epoch, *layout, *ready;
  unsigned *claims;
  uint32_t block_capacity;
  uint64_t budget_ns;  // zero: ordered drain after dispatch completion
};

CUDA_INLINE uint64_t native_ready_now() {
  uint64_t result;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result));
  return result;
}

CUDA_INLINE unsigned native_ready_acquire(const unsigned *ptr) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(
      *const_cast<unsigned *>(ptr)).load(cuda::memory_order_acquire);
}

// No indexed metadata or payload access is allowed before both acquires.
CUDA_INLINE bool native_ready_admit(const NativeReadyState &state, uint64_t deadline) {
  __shared__ unsigned admitted;
  if (threadIdx.x == 0) {
    const unsigned epoch = native_ready_acquire(state.epoch);
    admitted = 0;
    do {
      if (epoch != 0 && native_ready_acquire(state.epoch + 1) == epoch &&
          native_ready_acquire(state.layout) != 0) {
        admitted = 1;
        break;
      }
    } while (state.budget_ns != 0 && native_ready_now() < deadline);
  }
  __syncthreads();
  return admitted != 0;
}

template <class Ctx>
class NativeReadyScheduler : public Scheduler<Ctx> {
  using Base = Scheduler<Ctx>;
  using BlockShape = typename Ctx::BlockShape;
  using ProblemShape = typename Ctx::ProblemShape;
  static constexpr unsigned kNTiles = ProblemShape::N / BlockShape::N;
  static constexpr unsigned kMask = (1u << kNTiles) - 1;
  NativeReadyState state;
  uint64_t deadline;
  unsigned blocks, cursor;

public:
  CUDA_INLINE NativeReadyScheduler(Ctx &ctx, NativeReadyState state, uint64_t deadline)
      : Base(ctx), state(state), deadline(deadline) {
    static_assert(Ctx::kIsIndexedGemm && !Ctx::kUseStreamK && !Ctx::kUseWarpSpec);
    static_assert(BlockShape::M == 16 && BlockShape::N == 256);
    static_assert(kNTiles <= 18 && Ctx::kMultiCastSizeA == 1 && Ctx::kMultiCastSizeB == 1);
    blocks = ctx.params.num_tokens_padded_ptr[0] / 16;
    if (blocks > state.block_capacity) asm volatile("trap;");
    cursor = blocks ? blockIdx.x % blocks : 0;
  }

  CUDA_INLINE bool get_next_block() {
    __shared__ unsigned selected_m, selected_n;
    if (threadIdx.x == 0) {
      selected_m = ~0u;
      // An early CTA never waits indefinitely for a producer. A drain CTA
      // scans once: all ready flags are final after the dispatch-stream join.
      do {
        for (unsigned offset = 0; offset < blocks; ++offset) {
          if (state.budget_ns != 0 && native_ready_now() >= deadline) break;
          const unsigned m = (cursor + offset) % blocks;
          unsigned available = native_ready_acquire(state.ready + m) & kMask;
          available &= ~atomicAdd(state.claims + m, 0u);
          while (available) {
            if (state.budget_ns != 0 && native_ready_now() >= deadline) break;
            const unsigned n = __ffs(available) - 1;
            const unsigned bit = 1u << n;
            if ((atomicOr(state.claims + m, bit) & bit) == 0) {
              selected_m = m;
              selected_n = n;
              cursor = m;
              break;
            }
            available &= ~bit;
          }
          if (selected_m != ~0u) break;
        }
        if (selected_m != ~0u) break;
      } while (state.budget_ns != 0 && native_ready_now() < deadline);
    }
    __syncthreads();
    if (selected_m == ~0u) return false;
    this->m_block_id = selected_m;
    this->n_block_id = selected_n;
    this->k_block_id = 0;
    this->slice_iters = ProblemShape::K / BlockShape::K;
    this->fetch_moe_index_block();
    return true;
  }
};

extern "C" __global__ void native_ready_reset(unsigned *epoch, unsigned *claims, unsigned blocks) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
       i < blocks; i += gridDim.x * blockDim.x)
    claims[i] = 0;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned next = epoch[0] + 1;
    epoch[0] = next ? next : 1;
    epoch[1] = 0;
  }
}
