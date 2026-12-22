// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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

template <int rank>
__global__ __launch_bounds__(512, 1) void rs_tile(rs::KernelParams par) {
  namespace base = flashinfer::comm::pcie_ipc::reduce_scatter::detail;
  const U32 slot = base::select_staging_slot<rank>(par);
  const int count = par.output_packs;
  const uint4* inp = static_cast<const uint4*>(par.input);
  uint4* out = static_cast<uint4*>(par.output);
  const int local = blockIdx.x * blockDim.x + threadIdx.x;
  const int wave = gridDim.x * blockDim.x;
  for (int first = 0; first < count; first += wave) {
    const int p = first + local;
    float acc[8];
    base::zero_accumulator<bf>(acc);
    if (p < count) {
      base::accumulate_pack<bf>(
          acc, base::load_global_nc_u4(inp + rank * count + p));
#pragma unroll 1
      for (int step = 1; step < 4; ++step) {
        const int to = (rank + step) & 3;
        uint4 x = base::load_global_nc_u4(inp + to * count + p);
        auto peer = base::staging_base(par, slot, to) + rank * par.pack_stride;
        send_exact(reinterpret_cast<U64*>(peer), p, count, x);
      }
    }
    base::block_mask_barrier<4, rank>(par, 15U);
    if (p < count) {
#pragma unroll
      for (int from = 0; from < 4; ++from) {
        if (from != rank) {
          auto src =
              base::staging_base(par, slot, rank) + from * par.pack_stride;
          base::accumulate_pack<bf>(
              acc, read_exact(reinterpret_cast<const U64*>(src), p, count));
        }
      }
      base::store_global_u4(out + p, base::pack<bf>(acc));
    }
  }
}
static int rank_launch(rs::KernelParams par, int blocks, int threads,
                       cudaStream_t stream) {
#define GO(r)                                        \
  case r:                                            \
    rs_tile<r><<<blocks, threads, 0, stream>>>(par); \
    break;
  switch (par.rank) { GO(0) GO(1) GO(2) GO(3) default : return -1; }
#undef GO
  return (int)cudaGetLastError();
}
extern "C" __attribute__((visibility("default"))) int run_rs(
    const int64_t* ptrs, int rank, int limit, int max_blocks, int count,
    const bf* x, bf* y, cudaStream_t stream) {
  constexpr int blocks = 64, threads = 512;
  if (!ptrs || !x || !y || x == y || count <= 0 || count % 256 || rank < 0 ||
      rank > 3 || blocks < 1 || blocks > max_blocks || max_blocks > 64 ||
      threads < 32 || threads > 512 || threads % 32 || limit != 48 * 5120 ||
      count % 5120 || count > limit || count * 5 > limit * 4 ||
      (reinterpret_cast<uintptr_t>(x) & 15) ||
      (reinterpret_cast<uintptr_t>(y) & 15))
    return -1;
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
  par.output_packs = count / 8;
  par.pack_stride = layout.pack_stride;
  par.max_blocks = max_blocks;
  par.world_size = 4;
  par.rank = rank;
  par.flag_base_word = layout.flag_base_word;
  par.call_epoch_word = layout.call_epoch_word;
  par.call_blocks_arrived_word = layout.call_blocks_arrived_word;
  return rank_launch(par, blocks, threads, stream);
}
