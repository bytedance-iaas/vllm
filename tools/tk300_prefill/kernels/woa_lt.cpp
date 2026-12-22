// BF16 WO-A. Keep activations and outputs token-major, with eight interleaved
// heads. Column-major view for one group: (W^T [1024,K]) * X [K,n] -> Y
// [1024,n].
#include <cublasLt.h>
#include <cstdint>
#include <array>
#include <cstring>
#include <new>
#include <vector>
#include <algorithm>
using Algo = cublasLtMatmulAlgo_t;
struct Plan {
  cublasLtHandle_t h{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, d{};
  cublasLtMatmulPreference_t pref{};
  int n, groups;
  std::vector<Algo> algos;
  std::vector<std::array<int, 10>> configs;
  ~Plan() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (d) cublasLtMatrixLayoutDestroy(d);
    if (op) cublasLtMatmulDescDestroy(op);
    if (h) cublasLtDestroy(h);
  }
  int add(const Algo& x) {
    std::array<int, 10> ck{};
    for (int i = 0; i < 9; i++) {
      size_t len = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(
              &x, (cublasLtMatmulAlgoConfigAttributes_t)i, &ck[i],
              i < 7 ? 4 : 2, &len))
        ck[i] = -1;
    }
    if (ck[2] > 1 || ck[3] != 0) return -1;
    if (std::find(configs.begin(), configs.end(), ck) != configs.end())
      return -1;
    cublasLtMatmulHeuristicResult_t info{};
    if (cublasLtMatmulAlgoCheck(h, op, a, b, d, d, &x, &info) != 0 ||
        info.state != CUBLAS_STATUS_SUCCESS || info.workspaceSize != 0)
      return -1;
    algos.push_back(x);
    configs.push_back(ck);
    return int(algos.size()) - 1;
  }
  int init(int rows, int g) {
    if (rows < 256 || rows > 4096 || (g != 1 && g != 2 && g != 4 && g != 8))
      return 1;
    n = rows;
    groups = g;
    if (cublasLtCreate(&h) ||
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F))
      return 2;
    cublasOperation_t trans = CUBLAS_OP_T;
    if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                       sizeof(trans)))
      return 3;
    auto layout = [&](auto* ptr, int rows, int cols, int ld, int64_t stride) {
      if (cublasLtMatrixLayoutCreate(ptr, CUDA_R_16BF, rows, cols, ld))
        return false;
      if (g != 1 &&
          (cublasLtMatrixLayoutSetAttribute(
               *ptr, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &g, 4) ||
           cublasLtMatrixLayoutSetAttribute(
               *ptr, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, 8)))
        return false;
      return true;
    };
    if (!layout(&a, 4096, 1024, 4096, 1024 * 4096) ||
        !layout(&b, 4096, n, 32768, 4096) || !layout(&d, 1024, n, 8192, 1024))
      return 4;
    if (cublasLtMatmulPreferenceCreate(&pref)) return 5;
    uint64_t scratch = 0;
    if (cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &scratch,
            sizeof(scratch)))
      return 6;
    cublasLtMatmulHeuristicResult_t found[96]{};
    int num = 0;
    if (cublasLtMatmulAlgoGetHeuristic(h, op, a, b, d, d, pref, 96, found,
                                       &num))
      return 7;
    for (int i = 0; i < num; i++)
      if (found[i].state == CUBLAS_STATUS_SUCCESS &&
          found[i].workspaceSize == 0)
        add(found[i].algo);
    return 0;
  }
};
extern "C" Plan* create_woa(int n, int groups, int* count) {
  auto* p = new (std::nothrow) Plan;
  if (!p) {
    *count = -1;
    return nullptr;
  }
  int rc = p->init(n, groups);
  if (rc) {
    *count = -rc;
    delete p;
    return nullptr;
  }
  *count = int(p->algos.size());
  return p;
}
extern "C" void free_woa(Plan* p) { delete p; }
extern "C" int config_woa(Plan* p, int idx, int* cfg) {
  if (!p || idx < 0 || idx >= int(p->algos.size())) return -1;
  std::memcpy(cfg, p->configs[idx].data(), 9 * sizeof(int));
  return 0;
}
extern "C" int run_woa(Plan* p, int idx, cudaStream_t stream, const uint16_t* x,
                       const uint16_t* w, uint16_t* out) {
  if (!p || idx < 0 || idx >= int(p->algos.size()) ||
      ((uintptr_t(x) | uintptr_t(w) | uintptr_t(out)) & 255))
    return -1;
  const float alpha = 1.f, beta = 0.f;
  for (int i = 0; i < 8; i += p->groups) {
    auto* z = out + i * 1024;
    auto rc = cublasLtMatmul(p->h, p->op, &alpha, w + i * 4194304, p->a,
                             x + i * 4096, p->b, &beta, z, p->d, z, p->d,
                             &p->algos[idx], nullptr, 0, stream);
    if (rc) return int(rc);
  }
  return 0;
}
