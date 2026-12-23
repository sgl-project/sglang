// Single-launch bit-exact MRoPE per-token cos/sin row gather + optional arange indices:
// Replaces the 6-kernel PyTorch chain in `MRotaryEmbedding.cos_sin_rows` +
// `Indexer._fused_rope_args` (`positions[row_axes].t()` + `cos_sin_cache[..., row_lanes].float()`
// + `torch.arange(tokens)`) with one PDL-enabled kernel launch.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {

namespace mrope_cos_sin_rows {

inline constexpr uint32_t kThreads = 256;

template <typename T>
SGL_DEVICE float to_float(T v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, bf16_t>) {
    return __bfloat162float(v);
  } else {
    return __half2float(v);
  }
}

SGL_DEVICE int64_t read_index(const void* ptr, int64_t idx, bool is_i64) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[idx];
  }
  return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

template <typename CacheT, bool kWriteIndices, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) mrope_cos_sin_rows_kernel(
    const CacheT* __restrict__ cos_sin_cache,
    const int64_t max_pos,
    const int64_t cache_s0,
    const void* __restrict__ positions,
    const int64_t pos_s0,
    const bool pos_is_i64,
    const void* __restrict__ row_axes,
    const bool axes_is_i64,
    float* __restrict__ rows_out,
    int64_t* __restrict__ pos_indices_out,
    const int64_t num_tokens,
    const int64_t rotary_dim) {
  device::PDLWaitPrimary<kUsePDL>();

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + static_cast<int64_t>(threadIdx.x);
  const int64_t total = num_tokens * rotary_dim;
  if (idx < total) {
    const int64_t tok = idx / rotary_dim;
    const int64_t lane = idx - tok * rotary_dim;
    const int64_t axis = read_index(row_axes, lane, axes_is_i64);
    int64_t pos = read_index(positions, axis * pos_s0 + tok, pos_is_i64);
    if (pos < 0) {
      pos += max_pos;
    }
    rows_out[idx] = to_float(cos_sin_cache[pos * cache_s0 + lane]);
    if constexpr (kWriteIndices) {
      if (lane == 0) {
        pos_indices_out[tok] = tok;
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace mrope_cos_sin_rows

template <typename CacheT, bool kWriteIndices, bool kUsePDL>
struct MRopeCosSinRows {
  static void
  run(const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView row_axes,
      const tvm::ffi::TensorView rows_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pos_indices_out) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto MaxPos = SymbolicSize{"MaxPos"};
    auto RotaryDim = SymbolicSize{"RotaryDim"};
    auto CacheS0 = SymbolicSize{"CacheS0"};
    auto NumTokens = SymbolicSize{"NumTokens"};
    auto PosS0 = SymbolicSize{"PosS0"};

    TensorMatcher({MaxPos, RotaryDim})
        .with_strides({CacheS0, 1})
        .with_dtype<CacheT>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({NumTokens, RotaryDim})
        .with_strides({RotaryDim, 1})
        .with_dtype<float>()
        .with_device(device)
        .verify(rows_out);

    CHECK_HOST(positions.ndim() == 2 && positions.size(0) == 3 && positions.stride(1) == 1)
        << "positions must have shape (3, num_tokens) with stride(1) == 1";
    CHECK_HOST(positions.size(1) == NumTokens.unwrap()) << "positions token count mismatch";
    CHECK_HOST(row_axes.ndim() == 1 && row_axes.is_contiguous() && row_axes.size(0) == RotaryDim.unwrap())
        << "row_axes must be contiguous 1D of length rotary_dim";

    auto is_i64_dtype = [](const tvm::ffi::TensorView& t, const char* name) -> bool {
      const auto dt = t.dtype();
      CHECK_HOST(dt.code == kDLInt && (dt.bits == 32 || dt.bits == 64)) << name << " must be int32 or int64";
      return dt.bits == 64;
    };
    const bool pos_is_i64 = is_i64_dtype(positions, "positions");
    const bool axes_is_i64 = is_i64_dtype(row_axes, "row_axes");

    int64_t* idx_ptr = nullptr;
    if constexpr (kWriteIndices) {
      CHECK_HOST(pos_indices_out.has_value()) << "pos_indices_out required when kWriteIndices=true";
      const auto& idx_t = pos_indices_out.value();
      TensorMatcher({NumTokens}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(idx_t);
      idx_ptr = static_cast<int64_t*>(idx_t.data_ptr());
    }

    const int64_t num_tokens = NumTokens.unwrap();
    const int64_t rotary_dim = RotaryDim.unwrap();
    if (num_tokens == 0 || rotary_dim == 0) {
      return;
    }

    const int64_t total = num_tokens * rotary_dim;
    const uint32_t grid =
        static_cast<uint32_t>((total + mrope_cos_sin_rows::kThreads - 1) / mrope_cos_sin_rows::kThreads);
    host::LaunchKernel(grid, mrope_cos_sin_rows::kThreads, cos_sin_cache.device())
        .enable_pdl(kUsePDL)(
            mrope_cos_sin_rows::mrope_cos_sin_rows_kernel<CacheT, kWriteIndices, kUsePDL>,
            static_cast<const CacheT*>(cos_sin_cache.data_ptr()),
            MaxPos.unwrap(),
            CacheS0.unwrap(),
            positions.data_ptr(),
            positions.stride(0),
            pos_is_i64,
            row_axes.data_ptr(),
            axes_is_i64,
            static_cast<float*>(rows_out.data_ptr()),
            idx_ptr,
            num_tokens,
            rotary_dim);
  }
};

}  // namespace sglang
