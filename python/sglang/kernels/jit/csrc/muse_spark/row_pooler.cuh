#pragma once  // cuBLASLt plan queries and pinned-plan router GEMM for row-owned
              // prefill projections.
#include <tvm/ffi/container/tensor.h>

#include <cublasLt.h>
namespace sglang::row_pooler {
constexpr auto Ok = CUBLAS_STATUS_SUCCESS;
using tvm::ffi::TensorView;
inline bool nonsplit(
    cublasLtHandle_t handle,
    cublasLtMatmulPreference_t pref,
    int m,
    int n,
    int k,
    bool router = 0,
    cublasLtMatmulAlgo_t* algo = nullptr) {
  cublasLtMatmulDescOpaque_t op;
  cublasLtMatrixLayoutOpaque_t a, b, d;
  const auto trans = router ? CUBLAS_OP_N : CUBLAS_OP_T;
  if (cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != Ok ||
      cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != Ok ||
      cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, router ? n : k, router ? k : n, router ? n : k) != Ok ||
      cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, m, k) != Ok ||
      cublasLtMatrixLayoutInit(&d, router ? CUDA_R_32F : CUDA_R_16BF, n, m, n) != Ok)
    return false;
  cublasLtMatmulHeuristicResult_t pick{};
  int count = 0;
  if (cublasLtMatmulAlgoGetHeuristic(handle, &op, &a, &b, &d, &d, pref, 1, &pick, &count) != Ok || count != 1 ||
      pick.state != Ok)
    return false;
  if (algo) *algo = pick.algo;
  int id = 0, split = 0, r = 0;
  size_t got = 0;
  auto get = [&](auto key, int& v) {
    return cublasLtMatmulAlgoConfigGetAttribute(&pick.algo, key, &v, sizeof(v), &got) == Ok;
  };
  return get(CUBLASLT_ALGO_CONFIG_ID, id) && id == 66 && get(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split) && split <= 1 &&
         get(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, r) && r == 0;
}
inline void prepare(TensorView allow, int64_t n, int64_t k, int64_t world, int64_t budget) {
  cublasLtHandle_t handle;
  if (cublasLtCreate(&handle) != Ok) return;
  cublasLtMatmulPreferenceOpaque_t pref;
  if (cublasLtMatmulPreferenceInit(&pref) != Ok ||
      cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &budget, sizeof(budget)) !=
          Ok) {
    cublasLtDestroy(handle);
    return;
  }
  auto* output = static_cast<uint8_t*>(allow.data_ptr());
  for (int m = k; m < allow.size(0); ++m)
    if (m % world == 0 && nonsplit(handle, &pref, m, n, k) && nonsplit(handle, &pref, m / world, n, k)) output[m] = 1;
  cublasLtDestroy(handle);
}
}  // namespace sglang::row_pooler
#include <sgl_kernel/runtime.cuh>

#include <vector>
namespace forced_router {
using sglang::row_pooler::Ok;
using tvm::ffi::TensorView;
struct Plan {
  cublasLtMatrixLayout_t b{}, d{};
  cublasLtMatmulAlgo_t algo{};
  ~Plan() {
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (d) cublasLtMatrixLayoutDestroy(d);
  }
};
struct State {
  cublasLtHandle_t h{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{};
  std::vector<Plan> plan;
  ~State() {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
    if (h) cublasLtDestroy(h);
  }
};
inline int64_t prepare(TensorView mask, int64_t n, int64_t k, int64_t world, int64_t cap) {
  sglang::host::RuntimeCheck(mask.device().device_type == kDLCPU, "CPU mask");
  auto* s = new State();
  s->plan.resize(mask.size(0));
  cublasLtMatmulPreference_t pref{};
  if (cublasLtCreate(&s->h) != Ok || cublasLtMatmulDescCreate(&s->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != Ok ||
      cublasLtMatrixLayoutCreate(&s->a, CUDA_R_16BF, n, k, n) != Ok || cublasLtMatmulPreferenceCreate(&pref) != Ok ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap)) != Ok) {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    delete s;
    return 0;
  }
  auto* out = static_cast<uint8_t*>(mask.data_ptr());
  for (int m = k; m < mask.size(0); m += world) {
    auto& p = s->plan[m];
    if (!sglang::row_pooler::nonsplit(s->h, pref, m, n, k, true, &p.algo)) continue;
    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m / world, k);
    cublasLtMatrixLayoutCreate(&p.d, CUDA_R_32F, n, m / world, n);
    cublasLtMatmulHeuristicResult_t check{};
    out[m] = cublasLtMatmulAlgoCheck(s->h, s->op, s->a, p.b, p.d, p.d, &p.algo, &check) == Ok && check.state == Ok &&
             check.workspaceSize == 0;
  }
  cublasLtMatmulPreferenceDestroy(pref);
  return reinterpret_cast<int64_t>(s);
}
inline void release(int64_t h) {
  delete reinterpret_cast<State*>(h);
}
inline void run(TensorView x, TensorView w, TensorView y, TensorView work, int64_t h, int64_t rows) {
  using namespace sglang::host;
  auto* s = reinterpret_cast<State*>(h);
  auto& p = s->plan.at(rows);
  float alpha = 1, beta = 0;
  auto stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
  auto status = cublasLtMatmul(
      s->h,
      s->op,
      &alpha,
      w.data_ptr(),
      s->a,
      x.data_ptr(),
      p.b,
      &beta,
      y.data_ptr(),
      p.d,
      y.data_ptr(),
      p.d,
      &p.algo,
      work.data_ptr(),
      work.numel(),
      stream);
  RuntimeCheck(status == Ok, "GEMM: ", int(status));
}
}  // namespace forced_router
