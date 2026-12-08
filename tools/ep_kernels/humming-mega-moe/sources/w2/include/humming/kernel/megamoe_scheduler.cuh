#pragma once

#include <cuda/atomic>
#include <humming/kernel/megamoe_body.cuh>
#include <humming/kernel/megamoe_return_diagnostic.cuh>
#include <humming/kernel/megamoe_w13_readiness.cuh>
#include <humming/kernel/megamoe_eligibility.cuh>
#include <humming/kernel/process_input/activation.cuh>
#include <humming/kernel/process_input/quantization.cuh>

namespace humming_megamoe {

constexpr uint32_t kMaxExperts = 24;
constexpr uint32_t kChunkRows = 16;
constexpr uint32_t kW13Tiles = 36;
constexpr uint32_t kW2Tiles = 40;

template <class T>
CUDA_INLINE T acquire(const T* address) {
  return cuda::atomic_ref<T, cuda::thread_scope_device>(
      *const_cast<T*>(address)).load(cuda::memory_order_acquire);
}
template <class T>
CUDA_INLINE void release(T* address, T value) {
  cuda::atomic_ref<T, cuda::thread_scope_device>(*address).store(
      value, cuda::memory_order_release);
}
template <class T>
CUDA_INLINE T increment(T* address, T value = T{1}) {
  return cuda::atomic_ref<T, cuda::thread_scope_device>(*address).fetch_add(
      value, cuda::memory_order_acq_rel);
}

struct alignas(128) Chunk {
  uint64_t epoch;
  uint64_t w13_ready;
  uint64_t act_ready;
  uint64_t w2_ready;
  uint32_t expert;
  uint32_t valid_rows;
  uint32_t done13;
  uint32_t done_act;
  uint32_t done2;
  uint32_t routes[kChunkRows];
#if MEGAMOE_FIRST_W13_PUBLISH_PROBE
  // Diagnostic only: the first published chunk's single bridge writer owns it.
  // The host reads it after event completion, before the next epoch resets it.
  uint64_t first_w13_publish_ns;
#endif
};
static_assert(sizeof(Chunk) == 128);
static_assert(alignof(Chunk) == 128);
static_assert(offsetof(Chunk, epoch) == 0);
static_assert(offsetof(Chunk, w13_ready) == 8);
static_assert(offsetof(Chunk, act_ready) == 16);
static_assert(offsetof(Chunk, w2_ready) == 24);
static_assert(offsetof(Chunk, expert) == 32);
static_assert(offsetof(Chunk, valid_rows) == 36);
static_assert(offsetof(Chunk, done13) == 40);
static_assert(offsetof(Chunk, done_act) == 44);
static_assert(offsetof(Chunk, done2) == 48);
static_assert(offsetof(Chunk, routes) == 52);
#if MEGAMOE_FIRST_W13_PUBLISH_PROBE
static_assert(offsetof(Chunk, first_w13_publish_ns) == 120);
static_assert(offsetof(Chunk, first_w13_publish_ns) % alignof(uint64_t) == 0);
#endif

struct State {
  uint64_t epoch;
  uint64_t first_mma;
  uint64_t last_input;
  uint64_t first_w2;
  uint64_t first_reduce;
  uint64_t kernel_start;
  uint64_t dispatch_done;
  uint64_t compute_done;
  uint64_t return_done;
  uint64_t kernel_end;
  uint32_t published;
  uint32_t closed;
  uint32_t completed_chunks;
  uint32_t received_rows;
  uint32_t reduced_rows;
  uint32_t count_heads;
  uint32_t early_seals;
  uint32_t error;
  uint32_t expected[kMaxExperts];
  uint32_t arrived[kMaxExperts];
  uint32_t pending_count[kMaxExperts];
  uint32_t early_used[kMaxExperts];
  uint32_t pending_routes[kMaxExperts][kChunkRows];
};

// Allocated once per worker/bucket, shared by all layer launches. Every mutable
// field resets on-device at epoch prologue, including row masks and ready flags.
struct Arena {
  State* state;
  Chunk* chunks;
  uint32_t* row_expected;
  uint32_t* row_slots;
  uint32_t* row_reduce;
  __nv_bfloat16* c13;
  uint8_t* a2;
  uint8_t* as2;
  __nv_bfloat16* c2;
  __nv_bfloat16* partial;
  uint32_t rows;
  uint32_t topk;
  uint32_t experts;
  uint32_t chunk_capacity;
  uint32_t enable_early;
  uint32_t serial;
};

#if MEGAMOE_ELIGIBILITY_PROBE
CUDA_INLINE MegaMoEEligibilityView eligibility_view(const Arena& a) {
  auto* descriptor = reinterpret_cast<const MegaMoEEligibilityDescriptor*>(
      a.chunks + a.chunk_capacity);
  return {reinterpret_cast<MegaMoEEligibilityPacket*>(descriptor->packet_base),
          reinterpret_cast<MegaMoEEligibilityChunk*>(descriptor->chunk_base),
          descriptor->world, descriptor->max_packets, descriptor->chunk_capacity};
}
#endif

enum class Phase : uint32_t { W13, Activation, W2, Reduce, None, Exit };
struct Task {
  Phase phase;
  uint32_t chunk;
  uint32_t tile;
};
struct alignas(16) Control {
  Task task;
#if MEGAMOE_COMPUTE_DIAGNOSTIC
  MegaMoEDiagnostic diagnostic;
#endif
};

#if MEGAMOE_CHUNK_READY_BITMAP
CUDA_INLINE uint32_t chunk_bitmap_words(const Arena& a) {
  return (a.chunk_capacity + 31) / 32;
}
CUDA_INLINE uint32_t* chunk_bitmap(const Arena& a, Phase phase) {
  return a.row_reduce + a.rows
#if MEGAMOE_REDUCE_READY_BITMAP
      + (a.rows + 31) / 32
#endif
      + static_cast<uint32_t>(phase) * chunk_bitmap_words(a);
}
CUDA_INLINE void publish_chunk_bitmap(const Arena& a, Phase phase, uint32_t index) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
      chunk_bitmap(a, phase)[index / 32]).fetch_or(
          uint32_t{1} << (index % 32), cuda::memory_order_release);
}
#endif

CUDA_INLINE void fail(const Arena& a) {
  atomicExch(&a.state->error, 1u);
  asm volatile("trap;");
}

#if MEGAMOE_PUBLICATION_PROBE
// Host-only history in an ON allocation tail. No scheduler consumes these
// records; the original Arena/State/Chunk and kernel parameter ABI stay intact.
struct PublicationDescriptor {
  uint64_t magic;
  uint64_t first_epoch;
  uint32_t epoch_slots;
  uint32_t chunk_capacity;
  uint64_t reserved;
};
struct PublicationEpoch {
  uint64_t epoch;
  uint64_t last_input;
  uint64_t published;
  uint64_t reserved;
};
struct PublicationStamp {
  uint64_t p, a, b, f;
};
static_assert(sizeof(PublicationDescriptor) == 32);
static_assert(sizeof(PublicationEpoch) == 32);
static_assert(sizeof(PublicationStamp) == 32);
static_assert(offsetof(PublicationDescriptor, epoch_slots) == 16);
static_assert(offsetof(PublicationDescriptor, chunk_capacity) == 20);
static_assert(offsetof(PublicationStamp, f) == 24);

CUDA_INLINE PublicationEpoch* publication_epoch(const Arena& a) {
  auto* descriptor = reinterpret_cast<const PublicationDescriptor*>(
      a.chunks + a.chunk_capacity);
  uint64_t epoch = a.state->epoch;
  if (descriptor->magic != 0x5041424600000001ull ||
      descriptor->chunk_capacity != a.chunk_capacity ||
      epoch < descriptor->first_epoch ||
      epoch - descriptor->first_epoch >= descriptor->epoch_slots)
    fail(a);
  uint64_t stride = sizeof(PublicationEpoch) +
                    uint64_t(a.chunk_capacity) * sizeof(PublicationStamp);
  return reinterpret_cast<PublicationEpoch*>(
      reinterpret_cast<uint8_t*>(const_cast<PublicationDescriptor*>(descriptor) + 1) +
      (epoch - descriptor->first_epoch) * stride);
}
CUDA_INLINE PublicationStamp* publication_stamp(const Arena& a, uint32_t index) {
  if (index >= a.chunk_capacity) fail(a);
  return reinterpret_cast<PublicationStamp*>(publication_epoch(a) + 1) + index;
}
#endif

CUDA_INLINE void reset(const Arena& a, uint64_t epoch) {
  uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t threads = gridDim.x * blockDim.x;
  if (thread == 0) {
    *a.state = {};
    a.state->epoch = epoch;
    a.state->kernel_start = megamoe_timestamp();
  }
  for (uint32_t row = thread; row < a.rows; row += threads) {
    a.row_expected[row] = 0;
    a.row_slots[row] = 0;
    a.row_reduce[row] = 0;
  }
#if MEGAMOE_REDUCE_READY_BITMAP
  // The owner appends these words to the unchanged row-state prefix.
  for (uint32_t word = thread; word < (a.rows + 31) / 32; word += threads)
    a.row_reduce[a.rows + word] = 0;
#endif
#if MEGAMOE_CHUNK_READY_BITMAP
  // Fixed owner allocation follows the optional row summary; no ABI change.
  for (uint32_t word = thread; word < 3 * chunk_bitmap_words(a); word += threads)
    chunk_bitmap(a, Phase::W13)[word] = 0;
#endif
}

// Only RX thread zero mutates the append buffers and publication count.
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
struct BridgeCounters {
  uint32_t expected[kMaxExperts];
  uint32_t arrived[kMaxExperts];
  uint32_t pending_count[kMaxExperts];
};
static_assert(sizeof(BridgeCounters) == 288);
static_assert(offsetof(BridgeCounters, expected) == 0);
static_assert(offsetof(BridgeCounters, arrived) == 96);
static_assert(offsetof(BridgeCounters, pending_count) == 192);
#endif

#if MEGAMOE_BRIDGE_SHARED_ROUTES
struct BridgeRoutes {
  uint32_t pending[kMaxExperts][kChunkRows];
};
static_assert(sizeof(BridgeRoutes) == 1536);
#endif

struct Receiver {
  const Arena& a;
#if MEGAMOE_W13_READINESS_PROBE
  const MegaMoEW13Readiness& w13_readiness;
#endif
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
  BridgeCounters* counters;
#endif
#if MEGAMOE_BRIDGE_SHARED_ROUTES
  BridgeRoutes* routes;
#endif
  CUDA_INLINE uint32_t* expected_counts() const {
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
    return counters->expected;
#else
    return a.state->expected;
#endif
  }
  CUDA_INLINE uint32_t* arrived_counts() const {
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
    return counters->arrived;
#else
    return a.state->arrived;
#endif
  }
  CUDA_INLINE uint32_t* pending_counts() const {
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
    return counters->pending_count;
#else
    return a.state->pending_count;
#endif
  }
  CUDA_INLINE void seal(uint32_t expert) const {
    uint32_t count = pending_counts()[expert];
    if (!count) return;
    uint32_t index = a.state->published;
    if (index >= a.chunk_capacity) fail(a);
    auto& chunk = a.chunks[index];
    chunk = {};
    chunk.epoch = a.state->epoch;
    chunk.expert = expert;
    chunk.valid_rows = count;
#if MEGAMOE_BRIDGE_SHARED_ROUTES
    for (uint32_t row = 0; row < kChunkRows; ++row) {
      if (row < count) {
        uint32_t rid = routes->pending[expert][row];
        chunk.routes[row] = rid;
        // Preserve the original append buffer's valid prefix before publish.
        // A shorter later chunk must leave the previous global suffix intact.
        a.state->pending_routes[expert][row] = rid;
      } else {
        chunk.routes[row] = a.rows * a.topk;
      }
    }
#else
    for (uint32_t row = 0; row < kChunkRows; ++row)
      chunk.routes[row] = row < count ? a.state->pending_routes[expert][row]
                                     : a.rows * a.topk;
#endif
    chunk.w13_ready = (uint64_t{1} << kW13Tiles) - 1;
    pending_counts()[expert] = 0;
#if MEGAMOE_CHUNK_READY_BITMAP
    publish_chunk_bitmap(a, Phase::W13, index);
#endif
#if MEGAMOE_FIRST_W13_PUBLISH_PROBE
    if (index == 0) chunk.first_w13_publish_ns = megamoe_timestamp();
#endif
#if MEGAMOE_W13_READINESS_PROBE
    if (auto* stamp = w13_readiness.publication(index)) {
      stamp->epoch = a.state->epoch;
      stamp->cta = blockIdx.x;
      ++stamp->count;
      stamp->ns = megamoe_timestamp();
    }
#endif
#if MEGAMOE_PUBLICATION_PROBE
    publication_stamp(a, index)->p = megamoe_timestamp();
#endif
#if MEGAMOE_ELIGIBILITY_PROBE
    auto* eligibility = eligibility_view(a).chunk(index);
    eligibility->epoch = a.state->epoch;
    eligibility->count_heads = a.state->count_heads;
    eligibility->publish_ns = megamoe_eligibility_timestamp();
#endif
    release(&a.state->published, index + 1);
  }
  CUDA_INLINE void tails() const {
    for (uint32_t expert = 0; expert < a.experts; ++expert)
      if (arrived_counts()[expert] == expected_counts()[expert]) seal(expert);
  }
  CUDA_INLINE void count(const uint32_t* expected, uint32_t world) const {
    for (uint32_t expert = 0; expert < a.experts; ++expert)
      expected_counts()[expert] += expected[expert];
    if (++a.state->count_heads == world) tails();
  }
  CUDA_INLINE void row(uint32_t row, const int32_t* ids) const {
    uint32_t slots = 0;
    for (uint32_t slot = 0; slot < a.topk; ++slot)
      if (ids[slot] >= 0) slots |= uint32_t{1} << slot;
    if (!slots) fail(a);
    // Must be visible before a W2 task can publish its first completed slot.
    a.row_expected[row] = slots;
    ++a.state->received_rows;
    a.state->last_input = megamoe_timestamp();
    for (uint32_t slot = 0; slot < a.topk; ++slot) {
      int32_t expert = ids[slot];
      if (expert < 0) continue;
      if (uint32_t(expert) >= a.experts) fail(a);
      uint32_t index = pending_counts()[expert]++;
#if MEGAMOE_BRIDGE_SHARED_ROUTES
      routes->pending[expert][index] = row * a.topk + slot;
#else
      a.state->pending_routes[expert][index] = row * a.topk + slot;
#endif
      ++arrived_counts()[expert];
      if (index + 1 == kChunkRows) seal(expert);
      else if (a.state->count_heads && a.state->count_heads == count_world
               && arrived_counts()[expert] == expected_counts()[expert])
        seal(expert);
    }
  }
  uint32_t count_world = 1;
  CUDA_INLINE void idle() const {
    if (!a.enable_early) return;
    // One opportunistic short block per expert, only when no W13/ACT/W2 bits
    // are available. Completed/inflight tasks do not change chunk contents.
    uint32_t count = acquire(&a.state->published);
    for (uint32_t chunk = 0; chunk < count; ++chunk) {
      auto& c = a.chunks[chunk];
      if (acquire(&c.w13_ready) || acquire(&c.act_ready) || acquire(&c.w2_ready))
        return;
    }
    for (uint32_t expert = 0; expert < a.experts; ++expert) {
      if (pending_counts()[expert] >= 4 && !a.state->early_used[expert]) {
        a.state->early_used[expert] = 1;
        ++a.state->early_seals;
        seal(expert);
      }
    }
  }
  CUDA_INLINE void close() const {
    if (a.state->count_heads != count_world) fail(a);
    for (uint32_t expert = 0; expert < a.experts; ++expert) {
      if (arrived_counts()[expert] != expected_counts()[expert]) fail(a);
      seal(expert);
    }
#if MEGAMOE_BRIDGE_SHARED_COUNTERS
    // Only bridge thread zero writes these counts. Preserve the original State
    // after the final seal and before workers observe the release of closed.
    for (uint32_t expert = 0; expert < kMaxExperts; ++expert) {
      a.state->expected[expert] = expected_counts()[expert];
      a.state->arrived[expert] = arrived_counts()[expert];
      a.state->pending_count[expert] = pending_counts()[expert];
    }
#endif
#if MEGAMOE_PUBLICATION_PROBE
    auto* history = publication_epoch(a);
    history->epoch = a.state->epoch;
    history->last_input = a.state->last_input;
    history->published = a.state->published;
    history->reserved = 0;
#endif
    release(&a.state->closed, 1u);
  }
};

CUDA_INLINE bool claim_bit(uint64_t* ready, uint32_t& bit
#if MEGAMOE_CHUNK_READY_BITMAP
                           , uint32_t* summary, uint32_t summary_bit
#endif
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                           , MegaMoEDiagnostic& diagnostic
#endif
                           ) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
  ++diagnostic.record.ready_probes;
#endif
  auto ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*ready);
  uint64_t mask = ref.load(cuda::memory_order_acquire);
  while (mask) {
    bit = __ffsll(mask) - 1;
    uint64_t desired = mask & ~(uint64_t{1} << bit);
    if (ref.compare_exchange_weak(mask, desired, cuda::memory_order_acquire,
                                 cuda::memory_order_relaxed)) {
#if MEGAMOE_CHUNK_READY_BITMAP
      // Each phase is published once per chunk/epoch. Only its last leaf CAS
      // winner may clear this bit, preserving concurrent ORs for other chunks.
      if (!desired)
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*summary).fetch_and(
            ~summary_bit, cuda::memory_order_acq_rel);
#endif
      return true;
    }
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    ++diagnostic.record.bit_cas_retries;
#endif
  }
  return false;
}

// A CTA never owns an unavailable task. The scan is bounded and skips empty
// phases; W2 is preferred with a periodic ACT/W13 opportunity.
CUDA_INLINE Task claim(const Arena& a, uint32_t& cursor, uint32_t iteration
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                       , MegaMoEDiagnostic& diagnostic
#endif
                       ) {
  if (a.serial && !acquire(&a.state->closed)) return {Phase::None, 0, 0};
  uint32_t count = acquire(&a.state->published);
  for (uint32_t priority = 0; priority < 3; ++priority) {
    uint32_t phase = iteration % 8 == 7 ? (priority + 1) % 3 : priority;
#if MEGAMOE_CHUNK_READY_BITMAP
    if (!count) continue;
    Phase task_phase = phase == 0 ? Phase::W2
                                 : phase == 1 ? Phase::Activation : Phase::W13;
    uint32_t* summary = chunk_bitmap(a, task_phase);
    uint32_t start = cursor % count;
#if MEGAMOE_SINGLE_WORD_SNAPSHOT
    if (count <= 32) {
      // One phase-local acquire snapshot. A concurrently published bit that
      // is absent here is reconsidered on the next claim; leaf CAS owns tasks.
      uint32_t valid = count == 32 ? ~uint32_t{0} : (uint32_t{1} << count) - 1;
      uint32_t snapshot = acquire(summary) & valid;
      uint32_t lower = (uint32_t{1} << start) - 1;
      for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t mask = snapshot & (pass ? lower : ~lower);
        while (mask) {
          uint32_t index = __ffs(mask) - 1;
          uint32_t summary_bit = uint32_t{1} << index;
          mask &= ~summary_bit;
          auto& chunk = a.chunks[index];
          uint64_t* bits = phase == 0 ? &chunk.w2_ready
                             : phase == 1 ? &chunk.act_ready : &chunk.w13_ready;
          uint32_t bit;
          if (claim_bit(bits, bit, summary, summary_bit
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                        , diagnostic
#endif
                        )) {
            cursor = (index + 1) % count;
            return {task_phase, index, bit};
          }
        }
      }
      continue;
    }
#endif
    // Two bounded ranges preserve the original cyclic cursor order exactly.
    for (uint32_t pass = 0; pass < 2; ++pass) {
      uint32_t begin = pass ? 0 : start, end = pass ? start : count;
      for (uint32_t word = begin / 32; word < (end + 31) / 32; ++word) {
        uint32_t mask = acquire(summary + word);
        if (word == begin / 32) mask &= ~uint32_t{0} << (begin % 32);
        if (word == end / 32 && end % 32)
          mask &= (uint32_t{1} << (end % 32)) - 1;
        while (mask) {
          uint32_t offset = __ffs(mask) - 1;
          uint32_t summary_bit = uint32_t{1} << offset;
          mask &= ~summary_bit;
          uint32_t index = word * 32 + offset;
          auto& chunk = a.chunks[index];
          uint64_t* bits = phase == 0 ? &chunk.w2_ready
                             : phase == 1 ? &chunk.act_ready : &chunk.w13_ready;
          uint32_t bit;
          if (claim_bit(bits, bit, summary + word, summary_bit
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                        , diagnostic
#endif
                        )) {
            cursor = (index + 1) % count;
            return {task_phase, index, bit};
          }
        }
      }
    }
#else
    for (uint32_t step = 0; step < count; ++step) {
      uint32_t index = (cursor + step) % count;
      auto& chunk = a.chunks[index];
      uint64_t* bits = phase == 0 ? &chunk.w2_ready
                         : phase == 1 ? &chunk.act_ready : &chunk.w13_ready;
      uint32_t bit;
      if (claim_bit(bits, bit
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                    , diagnostic
#endif
                    )) {
        cursor = (index + 1) % count;
        return {phase == 0 ? Phase::W2 : phase == 1 ? Phase::Activation : Phase::W13,
                index, bit};
      }
    }
#endif
  }
#if MEGAMOE_REDUCE_READY_BITMAP
  uint32_t words = (a.rows + 31) / 32;
  for (uint32_t step = 0; step < words; ++step) {
    uint32_t word = (step + blockIdx.x) % words;
    auto ready = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
        a.row_reduce[a.rows + word]);
    uint32_t mask = ready.load(cuda::memory_order_acquire);
    while (mask) {
      uint32_t bit = uint32_t{1} << (__ffs(mask) - 1);
      uint32_t row = word * 32 + __ffs(mask) - 1;
      mask &= ~bit;
      auto ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
          a.row_reduce[row]);
      uint32_t expected = 1;
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      ++diagnostic.record.reduce_cas_attempts;
#endif
      if (ref.compare_exchange_strong(expected, 2u, cuda::memory_order_acquire,
                                     cuda::memory_order_relaxed)) {
        // Never clear a whole word: another W2 CTA may be publishing a row.
        ready.fetch_and(~bit, cuda::memory_order_acq_rel);
        return {Phase::Reduce, row, 0};
      }
    }
  }
#else
  for (uint32_t step = 0; step < a.rows; ++step) {
    uint32_t row = (step + blockIdx.x) % a.rows;
    auto ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(a.row_reduce[row]);
#if MEGAMOE_REDUCE_LOAD_GUARD
    // Empty scans need a read, not a failed read-modify-write for every row.
    // The CAS still owns the task; a concurrent 0->1 release is seen next scan.
    if (ref.load(cuda::memory_order_acquire) != 1u) continue;
#endif
    uint32_t expected = 1;
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    ++diagnostic.record.reduce_cas_attempts;
#endif
    if (ref.compare_exchange_strong(expected, 2u, cuda::memory_order_acquire,
                                   cuda::memory_order_relaxed))
      return {Phase::Reduce, row, 0};
  }
#endif
  if (acquire(&a.state->closed)) {
    uint32_t final_count = acquire(&a.state->published);
    if (acquire(&a.state->completed_chunks) == final_count
        && acquire(&a.state->reduced_rows) == a.state->received_rows)
      return {Phase::Exit, 0, 0};
  }
  return {Phase::None, 0, 0};
}

struct ActQuant {
  using TargetType = Float8E4M3;
  using QuantScaleType = Float8E8M0;
  static constexpr uint32_t kValuesPerThread = 4;
  static constexpr uint32_t kScaleSize = 32;
  static constexpr uint32_t kNumWarps = 4;
  static constexpr uint32_t kThreadsPerTask = 128;
  static constexpr bool kStaticTensorScale = false;
  static constexpr bool kDynamicGroupScale = true;
  static constexpr bool kDynamicScale = true;
  static constexpr bool kFusedGroupToken = false;
  static constexpr bool kDynamicTokenMode = false;
  static constexpr ProcessInputQuantizationPhase kPhase = ProcessInputQuantizationPhase::Fused;
};

template <class Activation>
CUDA_INLINE void activate(const Arena& a, uint32_t route, float* scratch) {
  // Four values/lane, eight lanes/group32. Last partial iteration consists of
  // complete groups; every lane still calls shuffles with full warp participation.
  for (uint32_t offset = 0; offset < 2304; offset += 128 * 4) {
    uint32_t column = offset + threadIdx.x * 4;
    float values[4] = {};
    if (column < 2304)
      InputActivation<Activation, 2304, 4>::load(values, a.c13, route, column);
    auto result = quant_group<ActQuant>(values, scratch, 1.f);
    if (column < 2304) {
      *reinterpret_cast<uint32_t*>(a.a2 + route * 2304 + column) =
          *reinterpret_cast<const uint32_t*>(result.packed);
      if ((column % 32) == 0)
        store_scale<Float8E8M0>(a.as2, route * 72 + column / 32, result.scale);
    }
  }
  __threadfence();
  __syncthreads();
}

CUDA_INLINE void reduce(const Arena& a, uint32_t row, const float* weights
#if MEGAMOE_RETURN_DIAGNOSTIC
                        , MegaMoEReturnPublication* publications
#endif
                        ) {
  for (uint32_t column = threadIdx.x; column < 5120; column += 128) {
    float result = 0;
    for (uint32_t slot = 0; slot < a.topk; ++slot)
      if (a.row_expected[row] & (uint32_t{1} << slot))
        result += __bfloat162float(a.c2[(row * a.topk + slot) * 5120 + column])
                  * weights[row * a.topk + slot];
    a.partial[row * 5120 + column] = __float2bfloat16_rn(result);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicCAS(reinterpret_cast<unsigned long long*>(&a.state->first_reduce),
              0ull, static_cast<unsigned long long>(megamoe_timestamp()));
#if MEGAMOE_RETURN_DIAGNOSTIC
    auto& publication = publications[row];
    publication.epoch = a.state->epoch;
    publication.cta = blockIdx.x;
    publication.physical_row = row;
    // Pre-release boundary; never read by TX and never a ready flag.
    publication.ns = megamoe_timestamp();
#endif
    release(a.row_reduce + row, 3u);
    increment(&a.state->reduced_rows);
  }
  __syncthreads();
}

CUDA_INLINE void finish(const Arena& a, Task task) {
  auto& c = a.chunks[task.chunk];
  if (task.phase == Phase::W13) {
    if (increment(&c.done13) + 1 == kW13Tiles) {
#if MEGAMOE_PUBLICATION_PROBE
      publication_stamp(a, task.chunk)->a = megamoe_timestamp();
#endif
      release(&c.act_ready, (uint64_t{1} << c.valid_rows) - 1);
#if MEGAMOE_CHUNK_READY_BITMAP
      publish_chunk_bitmap(a, Phase::Activation, task.chunk);
#endif
    }
  } else if (task.phase == Phase::Activation) {
    if (increment(&c.done_act) + 1 == c.valid_rows) {
#if MEGAMOE_PUBLICATION_PROBE
      publication_stamp(a, task.chunk)->b = megamoe_timestamp();
#endif
      release(&c.w2_ready, (uint64_t{1} << kW2Tiles) - 1);
#if MEGAMOE_CHUNK_READY_BITMAP
      publish_chunk_bitmap(a, Phase::W2, task.chunk);
#endif
    }
  } else if (task.phase == Phase::W2 && increment(&c.done2) + 1 == kW2Tiles) {
#if MEGAMOE_ELIGIBILITY_PROBE
    eligibility_view(a).chunk(task.chunk)->finish_ns = megamoe_eligibility_timestamp();
#endif
#if MEGAMOE_PUBLICATION_PROBE
    publication_stamp(a, task.chunk)->f = megamoe_timestamp();
#endif
    for (uint32_t index = 0; index < c.valid_rows; ++index) {
      uint32_t route = c.routes[index], row = route / a.topk, slot = route % a.topk;
      uint32_t bit = uint32_t{1} << slot;
      auto mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(a.row_slots[row]);
      uint32_t ready = mask.fetch_or(bit, cuda::memory_order_acq_rel) | bit;
      if (ready == a.row_expected[row]) {
        release(a.row_reduce + row, 1u);
#if MEGAMOE_REDUCE_READY_BITMAP
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            a.row_reduce[a.rows + row / 32]).fetch_or(
                uint32_t{1} << (row % 32), cuda::memory_order_release);
#endif
      }
    }
    increment(&a.state->completed_chunks);
  }
}

template <class Ctx13, class Ctx2, class Activation>
CUDA_INLINE void compute(const Arena& a, const KernelParams& p13,
                         const KernelParams& p2, const float* weights,
                         uint8_t* workspace, Control& ctrl
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                         , MegaMoEDiagnosticRecord* records
#endif
#if MEGAMOE_RETURN_DIAGNOSTIC
                         , MegaMoEReturnPublication* publications
#endif
#if MEGAMOE_W13_READINESS_PROBE
                         , const MegaMoEW13Readiness& w13_readiness
#endif
                         ) {
  uint32_t cursor = blockIdx.x, iteration = 0;
  uint64_t begin = clock64();
#if MEGAMOE_COMPUTE_DIAGNOSTIC
  auto& diagnostic = ctrl.diagnostic;
  if (threadIdx.x == 0) {
    auto* words = reinterpret_cast<volatile uint64_t*>(&diagnostic.record);
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < sizeof(MegaMoEDiagnosticRecord) / sizeof(uint64_t); ++i)
      words[i] = 0;
    diagnostic.record.version = 1;
    diagnostic.record.epoch = a.state->epoch;
    diagnostic.record.cta = blockIdx.x;
    diagnostic.record.begin_ns = megamoe_timestamp();
  }
#endif
  for (;;) {
    if (threadIdx.x == 0) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      uint64_t claim_begin = megamoe_timestamp();
#endif
      ctrl.task = claim(a, cursor, iteration++
#if MEGAMOE_COMPUTE_DIAGNOSTIC
                        , diagnostic
#endif
                        );
#if MEGAMOE_W13_READINESS_PROBE
      if (ctrl.task.phase == Phase::W13) {
        if (auto* stamp = w13_readiness.task(ctrl.task.chunk, ctrl.task.tile)) {
          stamp->epoch = a.state->epoch;
          stamp->cta = blockIdx.x;
          ++stamp->claim_count;
          stamp->claim_ns = megamoe_timestamp();
        }
      }
#endif
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      uint64_t claim_end = megamoe_timestamp();
      uint32_t phase = static_cast<uint32_t>(ctrl.task.phase);
      ++diagnostic.record.task_count[phase];
      diagnostic.record.claim_ns[phase == 4 ? 1 : phase == 5 ? 2 : 0] +=
          claim_end - claim_begin;
#endif
      if (clock64() - begin > 20000000000ull) fail(a);
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      diagnostic.broadcast_begin = megamoe_timestamp();
#endif
    }
    __syncthreads();
    Task task = ctrl.task;
    // Every warp must snapshot this iteration before thread zero can publish
    // the next one, including the fast None/Exit branches.
    __syncthreads();
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (threadIdx.x == 0) {
      uint64_t now = megamoe_timestamp();
      diagnostic.record.broadcast_ns += now - diagnostic.broadcast_begin;
      if (task.phase != Phase::None && task.phase != Phase::Exit) {
        diagnostic.work_begin = now;
        if (!diagnostic.record.first_work_ns) diagnostic.record.first_work_ns = now;
      }
    }
#endif
    if (task.phase == Phase::Exit) {
      if (threadIdx.x == 0)
        atomicCAS(reinterpret_cast<unsigned long long*>(&a.state->compute_done),
                  0ull, static_cast<unsigned long long>(megamoe_timestamp()));
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      if (threadIdx.x == 0) {
        diagnostic.record.end_ns = megamoe_timestamp();
        auto* destination = reinterpret_cast<uint64_t*>(records + blockIdx.x);
        const auto* source = reinterpret_cast<const volatile uint64_t*>(&diagnostic.record);
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < sizeof(MegaMoEDiagnosticRecord) / sizeof(uint64_t); ++i)
          destination[i] = source[i];
      }
#endif
      return;
    }
    if (task.phase == Phase::None) continue;
    if (task.phase == Phase::Reduce) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      if (threadIdx.x == 0) diagnostic.stamp[0] = megamoe_timestamp();
#endif
      reduce(a, task.chunk, weights
#if MEGAMOE_RETURN_DIAGNOSTIC
             , publications
#endif
             );
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      if (threadIdx.x == 0) {
        uint64_t end = megamoe_timestamp();
        diagnostic.record.reduce_ns += end - diagnostic.stamp[0];
        diagnostic.record.task_wall_ns[3] += end - diagnostic.work_begin;
        diagnostic.record.last_work_begin_ns = diagnostic.work_begin;
        diagnostic.record.last_work_end_ns = end;
        diagnostic.record.last_phase = 3;
        diagnostic.record.last_chunk = task.chunk;
        diagnostic.record.last_tile = task.tile;
      }
#endif
      continue;
    }
    auto& c = a.chunks[task.chunk];
    MegaMoETile tile{c.routes, c.expert, task.tile, c.valid_rows};
    if (task.phase == Phase::W13) {
      MegaMoEGemmBody<Ctx13>::run(
          *reinterpret_cast<typename Ctx13::SharedStorage*>(workspace), p13, tile,
          &a.state->first_mma
#if MEGAMOE_COMPUTE_DIAGNOSTIC
          , &diagnostic, 0
#endif
          );
#if MEGAMOE_W13_READINESS_PROBE
      if (threadIdx.x == 0) {
        if (auto* stamp = w13_readiness.task(task.chunk, task.tile)) {
          stamp->return_ns = megamoe_timestamp();
          ++stamp->return_count;
        }
      }
#endif
    }
    else if (task.phase == Phase::Activation) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      if (threadIdx.x == 0) diagnostic.stamp[0] = megamoe_timestamp();
#endif
      activate<Activation>(a, c.routes[task.tile], reinterpret_cast<float*>(workspace));
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      if (threadIdx.x == 0)
        diagnostic.record.act_ns += megamoe_timestamp() - diagnostic.stamp[0];
#endif
    }
    else {
      if (threadIdx.x == 0)
        atomicCAS(reinterpret_cast<unsigned long long*>(&a.state->first_w2),
                  0ull, static_cast<unsigned long long>(megamoe_timestamp()));
      MegaMoEGemmBody<Ctx2>::run(
          *reinterpret_cast<typename Ctx2::SharedStorage*>(workspace), p2, tile
#if MEGAMOE_COMPUTE_DIAGNOSTIC
          , nullptr, &diagnostic, 1
#endif
          );
    }
    if (threadIdx.x == 0) {
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      uint64_t finish_begin = megamoe_timestamp();
#endif
      finish(a, task);
#if MEGAMOE_COMPUTE_DIAGNOSTIC
      diagnostic.record.finish_ns += megamoe_timestamp() - finish_begin;
#endif
    }
    __syncthreads();
#if MEGAMOE_COMPUTE_DIAGNOSTIC
    if (threadIdx.x == 0) {
      uint64_t end = megamoe_timestamp();
      diagnostic.record.task_wall_ns[static_cast<uint32_t>(task.phase)] +=
          end - diagnostic.work_begin;
      diagnostic.record.last_work_begin_ns = diagnostic.work_begin;
      diagnostic.record.last_work_end_ns = end;
      diagnostic.record.last_phase = static_cast<uint32_t>(task.phase);
      diagnostic.record.last_chunk = task.chunk;
      diagnostic.record.last_tile = task.tile;
    }
#endif
  }
}

}  // namespace humming_megamoe
