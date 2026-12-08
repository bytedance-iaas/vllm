#pragma once

#ifndef MEGAMOE_W13_READINESS_PROBE
#define MEGAMOE_W13_READINESS_PROBE 0
#endif

// Independent diagnostic storage; no Arena, State, packet or native ABI change.
struct MegaMoEW13Publication {
  uint64_t epoch, ns, cta, count;
};
struct MegaMoEW13TaskStamp {
  uint64_t epoch, claim_ns, return_ns, cta, claim_count, return_count;
};
static_assert(sizeof(MegaMoEW13Publication) == 32);
static_assert(sizeof(MegaMoEW13TaskStamp) == 48);

struct MegaMoEW13Readiness {
  MegaMoEW13Publication* publications;
  MegaMoEW13TaskStamp* tasks;
  uint32_t* sticky_error;
  uint32_t chunk_cap;
  uint32_t reserved;
#if MEGAMOE_W13_READINESS_PROBE
  __device__ inline void reset(uint32_t tiles) const {
    uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t threads = gridDim.x * blockDim.x;
    auto* pub = reinterpret_cast<uint64_t*>(publications);
    auto* task = reinterpret_cast<uint64_t*>(tasks);
    for (uint32_t i = thread; i < chunk_cap * 4; i += threads) pub[i] = 0;
    for (uint32_t i = thread; i < chunk_cap * tiles * 6; i += threads) task[i] = 0;
    // Error and trailing sentinels persist across every epoch of the batch.
  }
  __device__ inline MegaMoEW13Publication* publication(uint32_t chunk) const {
    if (chunk >= chunk_cap) {
      atomicOr(sticky_error, 1u);
      return nullptr;
    }
    return publications + chunk;
  }
  __device__ inline MegaMoEW13TaskStamp* task(uint32_t chunk, uint32_t tile) const {
    uint32_t error = (chunk >= chunk_cap ? 1u : 0u) | (tile >= 36 ? 2u : 0u);
    if (error) {
      atomicOr(sticky_error, error);
      return nullptr;
    }
    return tasks + chunk * 36 + tile;
  }
#endif
};
static_assert(sizeof(MegaMoEW13Readiness) == 32);
static_assert(offsetof(MegaMoEW13Readiness, sticky_error) == 16);
static_assert(offsetof(MegaMoEW13Readiness, chunk_cap) == 24);
static_assert(offsetof(MegaMoEW13Readiness, reserved) == 28);
