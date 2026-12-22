// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Experimental payload codecs, keeping FlashInfer's four-rank flat IPC
// workspace, ordered stream protocol, two staging slots and CTA rendezvous.
#include <flashinfer/comm/pcie_ipc_reduce_scatter.cuh>
namespace rs = flashinfer::comm::pcie_ipc::reduce_scatter;
using bf = nv_bfloat16;
using U64 = unsigned long long;
using U32 = unsigned;
__device__ __forceinline__ void put64(void* p, U64 v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ U64 get64(const void* p) {
  U64 v;
  asm volatile("ld.volatile.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void put32(void* p, U32 v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ U32 get32(const void* p) {
  U32 v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}
// One 32-lane warp carries 256 BF16 words. A shared exponent origin and
// 4-bit exact deltas suffice for a dense warp with a small dynamic range.
// Code 15 preserves exponent zero, including all subnormals and both zeros.
// Fall back to the original 512-byte transfer for the whole warp if needed.
// Every lane still runs the same rendezvous, regardless of payload values.
__device__ __forceinline__ void send_exact(U64* dst, int p, int count,
                                           uint4 x) {
  const unsigned short* v = reinterpret_cast<const unsigned short*>(&x);
  U32 mx = 0, mn = 255;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    U32 e = (v[j] >> 7) & 255U;
    mx = max(mx, e);
    mn = min(mn, e == 0 ? 255U : e);
  }
  constexpr U32 full = 0xffffffffU;
  U32 hi = __reduce_max_sync(full, mx);
  bool raw = __any_sync(full, hi > mn + 14U);
  // The flag uses 4 additional bytes per 512B warp. Both choices
  // consume less than the 25% headroom reserved by the launch guard.
  if ((p & 31) == 0)
    put32(reinterpret_cast<U32*>(dst + 2 * count) + (p >> 5), raw ? 256U : hi);
  if (raw) {
    rs::detail::store_global_volatile_u4(reinterpret_cast<uint4*>(dst) + p, x);
  } else {
    U64 mant = 0;
    U32 code = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      U32 t = v[j];
      U32 e = (t >> 7) & 255U;
      U32 d = e == 0 ? 15U : hi - e;
      code |= d << (4 * j);
      mant |= U64((t & 127U) | ((t >> 8) & 128U)) << (8 * j);
    }
    // Both layouts are warp-local. A raw warp can neighbor compact
    // warps without any overlap between their address ranges.
    U64* area = dst + 2 * (p & ~31);
    put64(area + (p & 31), mant);
    put32(reinterpret_cast<U32*>(area + 32) + (p & 31), code);
  }
}
__device__ __forceinline__ uint4 read_exact(const U64* src, int p, int count) {
  U32 hi = get32(reinterpret_cast<const U32*>(src + 2 * count) + (p >> 5));
  if (hi == 256U)
    return rs::detail::load_global_volatile_u4(
        reinterpret_cast<const uint4*>(src) + p);
  const U64* area = src + 2 * (p & ~31);
  U64 mant = get64(area + (p & 31));
  U32 code = get32(reinterpret_cast<const U32*>(area + 32) + (p & 31));
  uint4 x;
  unsigned short* v = reinterpret_cast<unsigned short*>(&x);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    U32 t = (mant >> (8 * j)) & 255U;
    U32 d = (code >> (4 * j)) & 15U;
    U32 e = d == 15U ? 0U : hi - d;
    v[j] = (t & 127U) | ((t & 128U) << 8) | (e << 7);
  }
  return x;
}
// The split vector is replicated by the batch sharder. Each source has
// the same owner-sorted rows but a disjoint BF16 vocabulary shard.
// Receivers materialize [local_row, owner, column] in one pass.
struct Plan4 {
  int packs[4], start[4];
};
template <int rank>
__global__ __launch_bounds__(512, 1) void logits_send(rs::KernelParams par,
                                                      Plan4 plan) {
  namespace base = flashinfer::comm::pcie_ipc::reduce_scatter::detail;
  const U32 slot = base::select_staging_slot<rank>(par);
  constexpr int columns = 32320 / 8;
  const uint4* inp = static_cast<const uint4*>(par.input);
  uint4* out = static_cast<uint4*>(par.output);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
// Each warp is either fully present or fully skipped for every peer.
#pragma unroll 1
  for (int pass = 1; pass <= 3; ++pass) {
    int dest = (rank + pass) & 3;
    int n = plan.packs[dest], padded = (n + 31) & ~31;
    auto ptr = base::staging_base(par, slot, dest) + rank * par.pack_stride;
    for (int p = tid; p < padded; p += stride) {
      uint4 x = make_uint4(0, 0, 0, 0);
      if (p < n) x = base::load_global_nc_u4(inp + plan.start[dest] + p);
      send_exact(reinterpret_cast<U64*>(ptr), p, padded, x);
    }
  }
  // The read assignment matches the writing CTA even for ragged splits.
  // All participants rendezvous, including those with zero local rows.
  base::block_mask_barrier<4, rank>(par, 15U);
  const int n = plan.packs[rank];
  for (int p = tid; p < n; p += stride) {
    int j = p / columns, col = p % columns;
#pragma unroll
    for (int from = 0; from < 4; ++from) {
      uint4 x;
      if (from == rank)
        x = base::load_global_nc_u4(inp + plan.start[rank] + p);
      else {
        auto ptr = base::staging_base(par, slot, rank) + from * par.pack_stride;
        x = read_exact(reinterpret_cast<const U64*>(ptr), p, (n + 31) & ~31);
      }
      base::store_global_u4(out + (j * 4 + from) * columns + col, x);
    }
  }
}
static int rank_launch(rs::KernelParams par, Plan4 split, int blocks,
                       int threads, cudaStream_t stream) {
#define GO(r)                                                   \
  case r:                                                       \
    logits_send<r><<<blocks, threads, 0, stream>>>(par, split); \
    break;
  switch (par.rank) { GO(0) GO(1) GO(2) GO(3) default : return -1; }
#undef GO
  return (int)cudaGetLastError();
}
extern "C" __attribute__((visibility("default"))) int run_logits(
    const int64_t* ptrs, int rank, int n0, int n1, int n2, int n3, int threads,
    int mode, const bf* x, bf* y, cudaStream_t stream) {
  constexpr int limit = 64 * 32768, max_blocks = 64, blocks = 64;
  if (!ptrs || !x || rank < 0 || rank > 3 || threads < 32 || threads > 512 ||
      threads % 32 || (mode != 0 && mode != 1))
    return -1;
  const int counts[4] = {n0, n1, n2, n3};
  if (counts[rank] > 0 && (!y || x == y)) return -1;
  Plan4 split{};
  int packs = 0;
  for (int i = 0; i < 4; ++i) {
    if (counts[i] < 0 || counts[i] > 64) return -1;
    split.start[i] = packs;
    split.packs[i] = counts[i] * (32320 / 8);
    int padded = (split.packs[i] + 31) & ~31;
    if (16 * padded + 4 * (padded >> 5) > 2 * limit) return -1;
    packs += split.packs[i];
  }
  if (packs <= 0) return -1;
  rs::WorkspaceLayout layout{};
  if (!rs::try_compute_workspace_layout(4, limit, 2, max_blocks, &layout))
    return -2;
  rs::PeerViews views = rs::make_peer_views(ptrs, 4, layout);
  rs::KernelParams par{};
  for (int j = 0; j < 4; ++j) {
    par.signal_ptrs[j] = views.signal[j];
    par.staging0_ptrs[j] = views.staging0[j];
    par.staging1_ptrs[j] = views.staging1[j];
  }
  par.input = x;
  par.output = y;
  par.output_packs = split.packs[rank];
  par.pack_stride = layout.pack_stride;
  par.max_blocks = max_blocks;
  par.world_size = 4;
  par.rank = rank;
  par.flag_base_word = layout.flag_base_word;
  par.call_epoch_word = layout.call_epoch_word;
  par.call_blocks_arrived_word = layout.call_blocks_arrived_word;
  if (mode != 1 || threads != 512) return -3;
  return rank_launch(par, split, blocks, threads, stream);
}
