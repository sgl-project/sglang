#include "decode_projection.cuh"
namespace sglang {

inline bool dense_lt_slice(
    TV x,
    TV w,
    TV y,
    TV workspace,
    int64_t handle,
    int64_t tile,
    int64_t cluster,
    int64_t custom,
    int64_t rank,
    int64_t world,
    int64_t pooler_budget) {
  using namespace host;
  cublasLtHandle_t h = reinterpret_cast<cublasLtHandle_t>(handle);
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  int m = x.size(0), n = w.size(0), k = x.size(1);
  if (m <= 8 && k >= 4096) return false;
  cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t trans = CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans));
  cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t bytes = 8 * 1024 * 1024;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
  cublasLtMatmulHeuristicResult_t heuristic{};
  int count = 0;
  cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 1, &heuristic, &count);
  cublasLtMatmulPreferenceDestroy(pref);
  ProjectionLtChoice choice{};
  if (count) projection_lt_choice<false>(&heuristic.algo, choice);
  auto [split, id, stock_cluster, stock_option, reduction_default] = choice;
  bool ran = 0;
  if (count && id == 66 &&
      (n >= 4096 || (2 * n < k && split <= 1 && stock_cluster == 7 && stock_option == 3) ||
       (2 * n < k && m > 128 && split > 1) || (2 * n < k && split == 2 && m <= 128))) {
    const int local_n = n / world;
    n = local_n;
    cublasLtMatmulAlgo_t algo;
    auto status = cublasLtMatmulAlgoInit(
        h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 66, &algo);
    auto config =
        projection_lt_config<true>(m, n, k, 132, split, tile, cluster, custom, reduction_default, pooler_budget);
    status = set_projection_lt_attributes<false>(&algo, config);
    cublasLtMatrixLayout_t local_a, local_c;
    cublasLtMatrixLayoutCreate(&local_a, CUDA_R_16BF, k, local_n, k);
    cublasLtMatrixLayoutCreate(&local_c, CUDA_R_16BF, local_n, m, local_n);
    cublasLtMatmulHeuristicResult_t check{};
    status = cublasLtMatmulAlgoCheck(h, op, local_a, b, local_c, local_c, &algo, &check);
    if (status == CUBLAS_STATUS_SUCCESS && check.state == CUBLAS_STATUS_SUCCESS &&
        check.workspaceSize <= size_t(workspace.size(0))) {
      float alpha = 1, beta = 0;
      auto stream = cudaStream_t(TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
      status = cublasLtMatmul(
          h,
          op,
          &alpha,
          static_cast<const bf16_t*>(w.data_ptr()) + rank * local_n * k,
          local_a,
          x.data_ptr(),
          b,
          &beta,
          y.data_ptr(),
          local_c,
          y.data_ptr(),
          local_c,
          &algo,
          workspace.data_ptr(),
          workspace.size(0),
          stream);
      RuntimeCheck(status == CUBLAS_STATUS_SUCCESS, "dense GEMM failed: ", int(status));
      ran = true;
    }
    cublasLtMatrixLayoutDestroy(local_a);
    cublasLtMatrixLayoutDestroy(local_c);
  }
  cublasLtMatrixLayoutDestroy(a);
  cublasLtMatrixLayoutDestroy(b);
  cublasLtMatrixLayoutDestroy(c);
  cublasLtMatmulDescDestroy(op);
  return ran;
}
}  // namespace sglang
