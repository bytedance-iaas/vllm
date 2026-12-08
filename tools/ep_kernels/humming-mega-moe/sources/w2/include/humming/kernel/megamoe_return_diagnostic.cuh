#pragma once

#ifndef MEGAMOE_RETURN_DIAGNOSTIC
#define MEGAMOE_RETURN_DIAGNOSTIC 0
#endif

// Diagnostic-only PODs. Production descriptors and protocol packets are unchanged.
struct MegaMoEReturnPublication {
  uint64_t epoch, cta, ns, physical_row;
};
struct MegaMoEReturnPacket {
  uint64_t version, epoch, cta, source, destination, sequence, kind, rows, lsa;
  uint64_t begin_ns, observed_ns, staged_ns, publish_return_ns;
  uint64_t flush_begin_ns, flush_end_ns, ack_begin_ns, ack_observed_ns;
  uint64_t entry_ns, count_ready_ns, process_end_ns, reserved[4];
};
struct MegaMoEReturnMapping {
  uint64_t version, epoch, cta, sequence, packet_row, physical_row;
  uint64_t source_token, peer_order, source_rank, copy_end_ns, sum_begin_ns, sum_end_ns;
  uint64_t reserved[4];
};
static_assert(sizeof(MegaMoEReturnPublication) == 32);
static_assert(sizeof(MegaMoEReturnPacket) == 192);
static_assert(sizeof(MegaMoEReturnMapping) == 128);

struct MegaMoEReturnDiagnostic {
  MegaMoEReturnPublication* publications;
  MegaMoEReturnPacket* packets;
  MegaMoEReturnMapping* mappings;
#if MEGAMOE_RETURN_DIAGNOSTIC
  __device__ inline MegaMoEReturnPacket& packet(
      uint32_t role, uint32_t world, uint32_t peer, uint32_t packets_per_peer,
      uint32_t sequence) const {
    return packets[(role * world + peer) * packets_per_peer + sequence];
  }
  __device__ inline MegaMoEReturnMapping& mapping(
      uint32_t role, uint32_t world, uint32_t peer, uint32_t max_tokens,
      uint32_t ordinal) const {
    return mappings[(role * world + peer) * max_tokens + ordinal];
  }
  __device__ inline void reset(uint32_t world, uint32_t max_tokens,
                               uint32_t packets_per_peer) const {
    uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t threads = gridDim.x * blockDim.x;
    auto* pub = reinterpret_cast<uint64_t*>(publications);
    auto* pkt = reinterpret_cast<uint64_t*>(packets);
    auto* map = reinterpret_cast<uint64_t*>(mappings);
    for (uint32_t i = thread; i < world * max_tokens * 4; i += threads) pub[i] = 0;
    for (uint32_t i = thread; i < 2 * world * packets_per_peer * 24; i += threads) pkt[i] = 0;
    for (uint32_t i = thread; i < 2 * world * max_tokens * 16; i += threads) map[i] = 0;
  }
#endif
};
static_assert(sizeof(MegaMoEReturnDiagnostic) == 24);
