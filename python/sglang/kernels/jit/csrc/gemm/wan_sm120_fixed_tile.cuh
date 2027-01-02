// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/extra/cuda/device_guard.h>

#include <cstdint>
#include <cublasLt.h>
#include <map>
#include <memory>
#include <tuple>

namespace sglang::wan_sm120 {

using tvm::ffi::TensorView;
using namespace host;

constexpr int64_t kWorkspaceBytes = 1 << 20;
static_assert(CUBLASLT_MATMUL_TILE_256x128 == 24);

inline void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) throw status;
}

struct Plan {
  cublasLtHandle_t handle{};
  cublasLtMatmulDesc_t operation{};
  cublasLtMatrixLayout_t weight{}, input{}, output{};
  cublasLtMatmulAlgo_t algorithm{};
  size_t workspace_bytes{};

  ~Plan() {
    if (output) cublasLtMatrixLayoutDestroy(output);
    if (input) cublasLtMatrixLayoutDestroy(input);
    if (weight) cublasLtMatrixLayoutDestroy(weight);
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (handle) cublasLtDestroy(handle);
  }

  void set_bias(const void* bias) const {
    check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }

  void initialize(int64_t m, int64_t n, int64_t k, const void* bias) {
    check(cublasLtCreate(&handle));
    check(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    set_bias(bias);

    // [N, M] column-major output shares storage with Torch's [M, N] row-major output.
    check(cublasLtMatrixLayoutCreate(&weight, CUDA_R_16BF, k, n, k));
    check(cublasLtMatrixLayoutCreate(&input, CUDA_R_16BF, k, m, k));
    check(cublasLtMatrixLayoutCreate(&output, CUDA_R_16BF, n, m, n));
    check(cublasLtMatmulAlgoInit(
        handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 21, &algorithm));

    // Keep the measured RTX 5090 K partitions and in-place reduction.
    const int tile = CUBLASLT_MATMUL_TILE_256x128;
    const int stages = 9;
    const int split_k = k == 5120 ? 5 : 7;
    const int reduction = CUBLASLT_REDUCTION_SCHEME_INPLACE;
    check(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)));
    check(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)));
    check(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k, sizeof(split_k)));
    check(cublasLtMatmulAlgoConfigSetAttribute(
        &algorithm, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof(reduction)));

    cublasLtMatmulHeuristicResult_t result{};
    check(cublasLtMatmulAlgoCheck(handle, operation, weight, input, output, output, &algorithm, &result));
    check(result.state);
    workspace_bytes = result.workspaceSize;
    if (workspace_bytes > kWorkspaceBytes) throw CUBLAS_STATUS_NOT_SUPPORTED;
  }
};

inline int64_t
fixed_tile_linear(TensorView out, TensorView x, TensorView weight, TensorView bias, TensorView workspace) {
  static const bool supported_version = cublasLtGetVersion() == 130101;
  if (!supported_version) return CUBLAS_STATUS_NOT_SUPPORTED;

  SymbolicSize m{"M"}, n{"N"}, k{"K"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({m, k}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
  TensorMatcher({n, k}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(weight);
  TensorMatcher({n}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(bias);
  TensorMatcher({m, n}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
  TensorMatcher({kWorkspaceBytes}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(workspace);

  const int64_t rows = m.unwrap(), cols = n.unwrap(), inner = k.unwrap();
  if (rows != 32760 && rows != 75600) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!((inner == 5120 && (cols == 5120 || cols == 13824)) || (inner == 13824 && cols == 5120))) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  const DLDevice dev = device.unwrap();
  const tvm::ffi::CUDADeviceGuard device_guard(dev.device_id);
  const cudaStream_t stream = LaunchKernel::resolve_device(dev);
  const auto key = std::make_tuple(dev.device_id, rows, cols, inner);
  static thread_local std::map<std::tuple<int, int64_t, int64_t, int64_t>, std::unique_ptr<Plan>> plans;

  try {
    auto& plan = plans[key];
    if (!plan) {
      auto candidate = std::make_unique<Plan>();
      candidate->initialize(rows, cols, inner, bias.data_ptr());
      plan = std::move(candidate);
    } else {
      plan->set_bias(bias.data_ptr());
    }
    constexpr float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(
        plan->handle,
        plan->operation,
        &alpha,
        weight.data_ptr(),
        plan->weight,
        x.data_ptr(),
        plan->input,
        &beta,
        out.data_ptr(),
        plan->output,
        out.data_ptr(),
        plan->output,
        &plan->algorithm,
        workspace.data_ptr(),
        plan->workspace_bytes,
        stream);
  } catch (cublasStatus_t status) {
    return status;
  }
}

}  // namespace sglang::wan_sm120
