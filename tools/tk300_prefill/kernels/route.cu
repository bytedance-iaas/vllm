// TK300 eager, 49 local experts, six choices per route, MXFP4 packed bytes.
// Histogram and compact assignment reuse the -1 initialization of
// grouped_layout. A packed assignment never crosses an expert's 128-row aligned
// range.
#include <cuda_runtime.h>
#include <cstdint>
static constexpr unsigned EXP = 49, TOP = 6, MSHIFT = 17, THREADS = 256;
static constexpr unsigned MASK = (1 << MSHIFT) - 1;
struct Work {
  const uint4* x;
  const unsigned* sf;
  const int64_t* ids;
  const int* map;
  uint4* y;
  unsigned* gs;
  int *layout, *placed, *ends, *aux;
  unsigned n, m, nmap;
  __device__ __forceinline__ int expert(int i) const {
    int64_t id = ids[i];
    if (id < 0 || id >= int(nmap)) return -1;
    int local = map ? map[id] : int(id);
    return unsigned(local) < EXP ? local : -1;
  }
  __device__ int* counts() const { return layout + m; }
  __device__ int* bases() const { return layout + m + 64; }
};
// Distinct slots are issued on the device. Only the inverse mapping affects the
// order of summation, so reordering independent rows within a GEMM is exact.
template <bool local>
__global__ void assign(Work w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ int hist[EXP];
  if constexpr (local) {
    if (threadIdx.x < EXP) hist[threadIdx.x] = 0;
    __syncthreads();
  }
  int e = i < w.n * TOP ? w.expert(i) : -1, slot = -1;
  if constexpr (local) {
    if (e >= 0) slot = atomicAdd(hist + e, 1);
    __syncthreads();
    if (threadIdx.x < EXP) {
      auto c = hist[threadIdx.x];
      hist[threadIdx.x] = c ? -1 - atomicSub(w.counts() + threadIdx.x, c) : 0;
    }
    __syncthreads();
    if (e >= 0) slot += hist[e];
  } else if (e >= 0)
    slot = -1 - atomicSub(w.counts() + e, 1);
  if (i < w.n * TOP) w.aux[i] = e >= 0 ? (e << MSHIFT) | slot : -1;
}
__device__ __forceinline__ int scan(int n) {
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    int x = __shfl_up_sync(0xffffffff, n, delta);
    if ((threadIdx.x & 31) >= delta) n += x;
  }
  return n;
}
__device__ __forceinline__ void prefix(const Work& w, int* table, bool store) {
  unsigned lane = threadIdx.x & 31;
  int a = -1 - w.counts()[lane], b = -1 - w.counts()[lane + 32];
  int na = (a + 127) & ~127, nb = (b + 127) & ~127;
  int sa = scan(na);
  int sb = scan(nb) + __shfl_sync(0xffffffff, sa, 31);
  table[lane] = sa - na;
  table[lane + 32] = sb - nb;
  if (store) {
    w.ends[lane] = sa - na + a;
    if (lane + 32 < EXP) w.ends[lane + 32] = sb - nb + b;
  }
}
__global__ void prefix_kernel(Work w) { prefix(w, w.bases(), true); }
template <int Warps, int Rows, bool LocalScan, bool Early>
__global__ void scatter(Work w) {
  static_assert(Warps * Rows <= 32 && Warps >= 1);
  constexpr int T = Warps * 32, V = (160 + T - 1) / T, U = (40 + T - 1) / T;
  unsigned row = blockIdx.x * Rows + threadIdx.x / T, lane = threadIdx.x & 31,
           tid = threadIdx.x % T;
  __shared__ int lut[64];
  const int* tab = w.bases();
  if constexpr (LocalScan) {
    if (threadIdx.x < 32) prefix(w, lut, blockIdx.x == 0);
    __syncthreads();
    tab = lut;
  }
  if (row >= w.n) return;
  int slot = lane < TOP ? w.aux[row * TOP + lane] : -1;
  unsigned dest = 0;
  uint4 v[V];
  unsigned sc[U];
  auto load = [&]() {
#pragma unroll
    for (int k = 0; k < V; k++)
      if (k * T + tid < 160) v[k] = w.x[row * 160 + k * T + tid];
#pragma unroll
    for (int k = 0; k < U; k++)
      if (k * T + tid < 40) sc[k] = w.sf[row * 40 + k * T + tid];
  };
  if constexpr (Early) load();
  if (slot >= 0) {
    int e = slot >> MSHIFT;
    dest = tab[e] + (slot & MASK);
    if (tid < 32 && dest < w.m) {
      w.placed[row * TOP + lane] = dest;
      w.layout[dest] = e;
    }
  }
  unsigned mask = __ballot_sync(0xffffffff, slot >= 0 && dest < w.m);
  if (!mask) return;
  if constexpr (!Early) load();
  while (mask) {
    unsigned dst = __shfl_sync(0xffffffff, dest, __ffs(mask) - 1);
    mask &= mask - 1;
#pragma unroll
    for (int k = 0; k < V; k++)
      if (k * T + tid < 160) w.y[dst * 160 + k * T + tid] = v[k];
#pragma unroll
    for (int k = 0; k < U; k++)
      if (k * T + tid < 40) w.gs[(k * T + tid) * w.m + dst] = sc[k];
  }
}
template <bool Histogram, int W, int Rows, bool L, bool E>
int invoke(cudaStream_t stream, const Work& w) {
  assign<Histogram>
      <<<(w.n * TOP + THREADS - 1) / THREADS, THREADS, 0, stream>>>(w);
  if (auto rc = cudaGetLastError()) return int(rc);
  if constexpr (!L) {
    prefix_kernel<<<1, 32, 0, stream>>>(w);
    if (auto rc = cudaGetLastError()) return int(rc);
  }
  scatter<W, Rows, L, E>
      <<<(w.n + Rows - 1) / Rows, W * Rows * 32, 0, stream>>>(w);
  return int(cudaGetLastError());
}
extern "C" __attribute__((visibility("default"))) int route(
    cudaStream_t stream, const uint4* x, const unsigned* sf, const int64_t* ids,
    const int* map, uint4* y, unsigned* gs, int* layout, int* placed, int* ends,
    int* aux, unsigned n, unsigned m, unsigned nmap) {
  if (!n || n > 16384 || m < 6 * n || m % 128 || m > 105000 || nmap > 4096 ||
      !nmap)
    return -2;
  Work w{x, sf, ids, map, y, gs, layout, placed, ends, aux, n, m, nmap};
  return invoke<false, 2, 4, true, false>(stream, w);
}
