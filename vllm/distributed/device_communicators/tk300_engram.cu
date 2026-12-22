// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// TP4 all-to-all, distributing identical tokens as the SP window after
// NCCL all-gather. One rank's 1536 BF16 values go to only one consumer.
#include <flashinfer/comm/pcie_ipc_all_gather.cuh>
namespace ag = flashinfer::comm::pcie_ipc::all_gather;
namespace ipc = ag::ipc;
using Params = ag::detail::KernelParams;
template <int R>
__global__ __launch_bounds__(512, 1) void engram_shard_exchange(Params a,
                                                                int m) {
  auto* word = ag::detail::signal_base(a, R);
  const auto bank = ipc::select_staging_slot(word, a.call_epoch_word,
                                             a.call_blocks_arrived_word);
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  const int stride = gridDim.x * blockDim.x;
  constexpr int cols = 1536 / 8;
  const int len = ((m + 3) / 4) * cols;
  const uint4* x = static_cast<const uint4*>(a.input);
  uint4* out = static_cast<uint4*>(a.output);
  // The sender and the receiver of a given pack use the same block id.
  // Each block can therefore commit through its ordinary all-rank barrier.
  for (int b = i; b < len; b += stride) {
    const int y = (b / cols) * 4 * cols + b % cols;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int dst = (R + j) % 4;
      const int p = dst * len + b;
      const uint4 v =
          p < cols * m ? ipc::load_global_nc_u4(x + p) : make_uint4(0, 0, 0, 0);
      if (j == 0)
        ipc::store_global_u4(out + y + R * cols, v);
      else {
        auto* peer = ag::detail::staging_base(a, bank, dst);
        ipc::store_global_volatile_u4(peer + R * a.pack_stride + b, v);
      }
    }
  }
  ag::detail::block_all_rank_barrier<4, R>(a);
  const auto* here = ag::detail::staging_base(a, bank, R);
  for (int b = i; b < len; b += stride) {
    const int y = (b / cols) * 4 * cols + b % cols;
#pragma unroll
    for (int j = 1; j < 4; j++) {
      const int src = (R + j) % 4;
      auto v = ipc::load_global_volatile_u4(here + src * a.pack_stride + b);
      ipc::store_global_u4(out + y + src * cols, v);
    }
  }
}
extern "C" __attribute__((visibility("default"))) int run_window(
    const int64_t* slabs, int rank, int limit, int cap, int m, int blocks,
    int threads, const void* x, void* y, cudaStream_t stream) {
  ag::WorkspaceLayout layout;
  if (rank < 0 || rank >= 4 || m < 1 || m > 256 ||
      limit < 1536 * ((m + 3) / 4) || blocks < 1 || blocks > cap ||
      threads < 32 || threads % 32 || threads > 512 || !x || !y || !slabs ||
      ((uintptr_t(x) | uintptr_t(y)) & 15) ||
      !ag::try_compute_workspace_layout(4, limit, 2, cap, false, &layout))
    return int(cudaErrorInvalidValue);
  auto peers = ag::make_peer_views(slabs, 4, layout);
  auto a =
      ag::detail::make_kernel_params(x, y, ((m + 3) / 4) * 1536, peers, layout);
#define CALL(r)                                                     \
  case r:                                                           \
    engram_shard_exchange<r><<<blocks, threads, 0, stream>>>(a, m); \
    break
  switch (rank) {
    CALL(0);
    CALL(1);
    CALL(2);
    CALL(3);
  }
#undef CALL
  return int(cudaGetLastError());
}
