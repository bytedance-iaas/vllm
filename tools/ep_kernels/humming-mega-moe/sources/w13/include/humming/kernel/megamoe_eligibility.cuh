#pragma once

#ifndef MEGAMOE_ELIGIBILITY_PROBE
#define MEGAMOE_ELIGIBILITY_PROBE 0
#endif

#if MEGAMOE_ELIGIBILITY_PROBE
__device__ inline uint64_t megamoe_eligibility_timestamp() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

// Bounded diagnostic history appended to the original chunks allocation.
// None of these fields participates in transport or scheduler readiness.
struct MegaMoEEligibilityDescriptor {
  uint64_t magic, first_epoch;
  uint32_t epoch_slots, chunk_capacity, world, max_tokens, bulk_rows, max_packets;
  // Only the epoch owner writes this diagnostic cache, before grid.sync().
  uint64_t cached_epoch, packet_base, chunk_base;
};
struct MegaMoEEligibilityPacket {
  uint64_t epoch, ns;
};
struct alignas(128) MegaMoEEligibilityChunk {
  uint64_t epoch, publish_ns, finish_ns;
  // Production Chunk owns metadata. Leave the former duplicate fields unused.
  uint32_t reserved_metadata[18];
  uint32_t count_heads;
  uint32_t reserved[7];
};
static_assert(sizeof(MegaMoEEligibilityDescriptor) == 64);
static_assert(offsetof(MegaMoEEligibilityDescriptor, cached_epoch) == 40);
static_assert(offsetof(MegaMoEEligibilityDescriptor, packet_base) == 48);
static_assert(offsetof(MegaMoEEligibilityDescriptor, chunk_base) == 56);
static_assert(sizeof(MegaMoEEligibilityPacket) == 16);
static_assert(sizeof(MegaMoEEligibilityChunk) == 128);
static_assert(offsetof(MegaMoEEligibilityChunk, reserved_metadata) == 24);
static_assert(offsetof(MegaMoEEligibilityChunk, count_heads) == 96);

__device__ inline void megamoe_eligibility_initialize(
    MegaMoEEligibilityDescriptor* descriptor, uint64_t epoch, uint32_t chunks,
    uint32_t world, uint32_t max_tokens, uint32_t bulk_rows, uint32_t max_packets) {
  auto& d = *descriptor;
  if (d.magic != 0x454c494700000003ull || epoch < d.first_epoch ||
      epoch - d.first_epoch >= d.epoch_slots || d.chunk_capacity != chunks ||
      d.world != world || d.max_tokens != max_tokens || d.bulk_rows != bulk_rows ||
      d.max_packets != max_packets) asm volatile("trap;");
  uint64_t packet_bytes = (uint64_t(world) * max_packets * 16 + 127) & ~uint64_t{127};
  uint64_t stride = packet_bytes + uint64_t(chunks) * 128;
  uint64_t base = reinterpret_cast<uint64_t>(descriptor) +
                  128 + (epoch - d.first_epoch) * stride;
  d.cached_epoch = epoch;
  d.packet_base = base;
  d.chunk_base = base + packet_bytes;
}

struct MegaMoEEligibilityView {
  MegaMoEEligibilityPacket* packets;
  MegaMoEEligibilityChunk* chunks;
  uint32_t world, max_packets, chunk_capacity;

  __device__ inline MegaMoEEligibilityPacket* packet(uint32_t peer, uint32_t sequence) const {
    if (peer >= world || sequence >= max_packets)
      asm volatile("trap;");
    return packets + uint64_t(peer) * max_packets + sequence;
  }
  __device__ inline MegaMoEEligibilityChunk* chunk(uint32_t index) const {
    if (index >= chunk_capacity) asm volatile("trap;");
    return chunks + index;
  }
};
#endif
