#pragma once
#include <sgl_kernel/runtime.cuh>

#include <cstring>
#include <cublasLt.h>
#define L(x) cublasLt##x
#define A(x) CUBLASLT_##x
namespace sglang {
using TV = tvm::ffi::TensorView;
struct NarrowLt {
  static bool run(TV x, TV w, TV y, TV ws, int64_t H, TV plan, bool query) {
    L(MatmulDesc_t) op{};
    L(MatrixLayout_t) a{}, b{}, c{};
    L(MatmulPreference_t) pref{};
    auto h = reinterpret_cast<L(Handle_t)>(H);
    if (plan.device().device_type != kDLCPU || plan.numel() != sizeof(L(MatmulAlgo_t))) return false;
    auto ok = [](cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; };
    bool r = [&] {
      cublasOperation_t trans = CUBLAS_OP_T;
      size_t bytes = ws.numel();
      const int d = x.ndim() - 2;
      auto k = x.size(d + 1), m = x.size(d), n = w.size(d);
      if (!ok(L(MatmulDescCreate)(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F)) ||
          !ok(L(MatmulDescSetAttribute)(op, A(MATMUL_DESC_TRANSA), &trans, sizeof(trans))) ||
          !ok(L(MatrixLayoutCreate)(&a, CUDA_R_16BF, k, n, k)) ||
          !ok(L(MatrixLayoutCreate)(&b, CUDA_R_16BF, k, m, x.stride(d))) ||
          !ok(L(MatrixLayoutCreate)(&c, CUDA_R_16BF, n, m, n)))
        return false;
      if (d) {
        int batch = x.size(0);
        L(MatrixLayout_t) ls[] = {a, b, c};
        int64_t strides[] = {w.stride(0), x.stride(0), y.stride(0)};
        for (int i = 0; i < 3; ++i)
          if (!ok(L(MatrixLayoutSetAttribute)(ls[i], A(MATRIX_LAYOUT_BATCH_COUNT), &batch, 4)) ||
              !ok(L(MatrixLayoutSetAttribute)(ls[i], A(MATRIX_LAYOUT_STRIDED_BATCH_OFFSET), &strides[i], 8)))
            return false;
      }
      L(MatmulAlgo_t) algo;
      if (query) {
        if (!ok(L(MatmulPreferenceCreate)(&pref)) ||
            !ok(L(MatmulPreferenceSetAttribute)(pref, A(MATMUL_PREF_MAX_WORKSPACE_BYTES), &bytes, sizeof(bytes))))
          return false;
        L(MatmulHeuristicResult_t) f{};
        int count = 0;
        if (!ok(L(MatmulAlgoGetHeuristic)(h, op, a, b, c, c, pref, 1, &f, &count)) || !count) return false;
        int split = 0, red = 0;
        size_t used = 0;
        if (!ok(L(MatmulAlgoConfigGetAttribute)(&f.algo, A(ALGO_CONFIG_SPLITK_NUM), &split, 4, &used)) ||
            !ok(L(MatmulAlgoConfigGetAttribute)(&f.algo, A(ALGO_CONFIG_REDUCTION_SCHEME), &red, 4, &used)) ||
            split != 1 || red)
          return false;
        std::memcpy(plan.data_ptr(), &f.algo, sizeof(algo));
        return true;
      }
      std::memcpy(&algo, plan.data_ptr(), sizeof(algo));
      float alpha = 1, beta = 0;
      auto stream = host::LaunchKernel::resolve_device(x.device());
      return ok(L(Matmul)(
          h,
          op,
          &alpha,
          w.data_ptr(),
          a,
          x.data_ptr(),
          b,
          &beta,
          y.data_ptr(),
          c,
          y.data_ptr(),
          c,
          &algo,
          ws.data_ptr(),
          bytes,
          stream));
    }();
    if (pref) L(MatmulPreferenceDestroy)(pref);
    if (a) L(MatrixLayoutDestroy)(a);
    if (b) L(MatrixLayoutDestroy)(b);
    if (c) L(MatrixLayoutDestroy)(c);
    if (op) L(MatmulDescDestroy)(op);
    return r;
  }
};
}  // namespace sglang
#undef L
#undef A
