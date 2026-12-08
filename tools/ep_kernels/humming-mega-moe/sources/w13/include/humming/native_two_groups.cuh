#pragma once

#include <humming/kernel/process_input/quantization.cuh>

// Group layouts retain the original padded M16 order and output route IDs.
// The ready W2's done2 addresses are independent banks at done_stride apart.
extern "C" __global__ void two_groups_build(
    const unsigned *sorted, const int *experts, const unsigned *padded,
    unsigned *group_sorted, int *group_experts, unsigned *group_padded,
    int *route_blocks, unsigned sorted_capacity, unsigned expert_capacity,
    unsigned route_capacity, unsigned done_stride, int split_override) {
  const unsigned blocks = *padded / 16;
  const unsigned first = split_override < 0 ? blocks / 2 : unsigned(split_override);
  if (first > blocks) asm volatile("trap;");
  const unsigned counts[2] = {first, blocks - first};
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < route_capacity) route_blocks[index] = -1;
  if (index == 0) {
    group_padded[0] = counts[0] * 16;
    group_padded[1] = counts[1] * 16;
  }
  for (unsigned group = 0; group < 2; ++group) {
    const unsigned offset = group ? first : 0;
    if (index < sorted_capacity)
      group_sorted[group * sorted_capacity + index] =
          index < counts[group] * 16 ? sorted[offset * 16 + index] : route_capacity;
    if (index < expert_capacity)
      group_experts[group * expert_capacity + index] =
          index < counts[group] ? experts[offset + index] : -1;
  }
}

// Separate launch avoids a reset/write race between build CTAs.
extern "C" __global__ void two_groups_map(
    const unsigned *group_sorted, const unsigned *group_padded, int *route_blocks,
    unsigned sorted_capacity, unsigned route_capacity, unsigned done_stride) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned group = 0; group < 2; ++group) {
    if (index < group_padded[group]) {
      const unsigned route = group_sorted[group * sorted_capacity + index];
      if (route < route_capacity)
        route_blocks[route] = int(group * done_stride + index / 16);
    }
  }
}

struct TwoGroupsQuant {
  using TargetType = Float8E4M3;
  using QuantScaleType = Float8E8M0;
  static constexpr unsigned kValuesPerThread = 4, kScaleSize = 32;
  static constexpr unsigned kNumWarps = 8, kThreadsPerTask = 256;
  static constexpr bool kStaticTensorScale = false, kDynamicGroupScale = true;
  static constexpr bool kDynamicScale = true, kFusedGroupToken = false;
  static constexpr bool kDynamicTokenMode = false;
  static constexpr ProcessInputQuantizationPhase kPhase = ProcessInputQuantizationPhase::Fused;
};

extern "C" __global__ void two_groups_activate(
    const __nv_bfloat16 *c13, void *a2, void *scales,
    const unsigned *sorted, const unsigned *padded, unsigned route_capacity) {
  for (unsigned index = blockIdx.x; index < *padded; index += gridDim.x) {
    const unsigned route = sorted[index];
    if (route >= route_capacity) continue;
    for (unsigned offset = 0; offset < 2304; offset += 1024) {
      const unsigned column = offset + threadIdx.x * 4;
      float values[4] = {};
      if (column < 2304)
        InputActivation<TwoGroupsActivation, 2304, 4>::load(values, c13, route, column);
      const auto result = quant_group<TwoGroupsQuant>(values, nullptr, 1.f);
      if (column < 2304) {
        *reinterpret_cast<unsigned *>(static_cast<uint8_t *>(a2) + route * 2304 + column) =
            *reinterpret_cast<const unsigned *>(result.packed);
        if (column % 32 == 0)
          store_scale<Float8E8M0>(scales, route * 72 + column / 32, result.scale);
      }
    }
  }
}

// These entries are used only for independent timing/dependency diagnostics.
extern "C" __global__ void two_groups_delay(uint64_t duration) {
  uint64_t begin, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now - begin < duration);
}

extern "C" __global__ void two_groups_stamp(uint64_t *clock) {
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*clock));
}
