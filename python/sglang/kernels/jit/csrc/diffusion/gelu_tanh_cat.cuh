#include <sgl_kernel/tensor.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace sglang {

template <typename T, int kVecN>
__global__ void gelu_tanh_cat_kernel(
    const T* __restrict__ attn,
    const T* __restrict__ mlp,
    T* __restrict__ output,
    uint32_t num_vecs,
    uint32_t attn_vecs,
    uint32_t mlp_vecs,
    uint32_t attn_row_vecs,
    uint32_t mlp_row_vecs) {
  using vec_t = device::AlignedVector<T, kVecN>;
  const uint32_t row_vecs = attn_vecs + mlp_vecs;
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_vecs; i += stride) {
    const uint32_t row = i / row_vecs;
    const uint32_t col = i % row_vecs;
    vec_t value;
    if (col < attn_vecs) {
      value.load(attn, row * attn_row_vecs + col);
    } else {
      value.load(mlp, row * mlp_row_vecs + col - attn_vecs);
#pragma unroll
      for (int j = 0; j < kVecN; ++j) {
        const float x = device::cast<fp32_t>(value[j]);
        // Rounded to T like the eager GELU output that precedes the concatenation.
        value[j] = device::cast<T>(device::activation::gelu_tanh<false>(x));
      }
    }
    value.store(output, i);
  }
}

template <typename T>
void gelu_tanh_cat(tvm::ffi::TensorView attn, tvm::ffi::TensorView mlp, tvm::ffi::TensorView output) {
  using namespace host;
  constexpr int kVecN = 16 / sizeof(T);
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLGPU>();
  // Any number of leading dimensions, equal across the three tensors, so the rank check is by hand.
  const int64_t rank = attn.ndim();
  CHECK_HOST(rank >= 2) << "gelu_tanh_cat: expected at least two dimensions";
  // Row-aligned 2D matrix view: inner dim contiguous, leading dims packed. The
  // last two dims may be a slice of a wider row (e.g. a fused-QKV/MLP split).
  const auto row_stride = [&](const tvm::ffi::TensorView t) {
    CHECK_HOST(t.ndim() == rank && is_type<T>(t.dtype()))
        << "gelu_tanh_cat: expected tensors of equal rank and dtype";
    for (int64_t dim = 0; dim < rank - 1; ++dim) {
      CHECK_HOST(t.size(dim) == attn.size(dim)) << "gelu_tanh_cat: leading dimensions must match";
    }
    CHECK_HOST(t.stride(rank - 1) == 1) << "gelu_tanh_cat: innermost dimension must be contiguous";
    for (int64_t dim = 0; dim < rank - 2; ++dim) {
      CHECK_HOST(t.stride(dim) == t.size(dim + 1) * t.stride(dim + 1))
          << "gelu_tanh_cat: leading dimensions must be packed";
    }
    const int64_t s = t.stride(rank - 2);
    CHECK_HOST(s > 0 && s % kVecN == 0) << "gelu_tanh_cat: row stride must be a positive multiple of " << kVecN;
    device_.verify(t.device());
    CHECK_HOST(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0) << "gelu_tanh_cat: tensors must be 16-byte aligned";
    return s;
  };
  const int64_t attn_stride = row_stride(attn);
  const int64_t mlp_stride = row_stride(mlp);
  CHECK_HOST(output.ndim() == rank && is_type<T>(output.dtype()) && output.is_contiguous())
      << "gelu_tanh_cat: expected a contiguous output tensor of equal rank and dtype";
  for (int64_t dim = 0; dim < rank - 1; ++dim) {
    CHECK_HOST(output.size(dim) == attn.size(dim)) << "gelu_tanh_cat: leading dimensions must match";
  }
  device_.verify(output.device());
  CHECK_HOST(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0) << "gelu_tanh_cat: tensors must be 16-byte aligned";
  const int64_t a = attn.size(-1);
  const int64_t m = mlp.size(-1);
  CHECK_HOST(output.size(-1) == a + m) << "gelu_tanh_cat: incorrect output width";
  CHECK_HOST(a > 0 && m > 0 && a % kVecN == 0 && m % kVecN == 0)
      << "gelu_tanh_cat: both widths must be positive multiples of " << kVecN;
  const int64_t rows = attn.numel() / a;
  CHECK_HOST(rows > 0) << "gelu_tanh_cat: rows must be positive";
  const int64_t n = rows * ((a + m) / kVecN);
  CHECK_HOST(n <= std::numeric_limits<int32_t>::max()) << "gelu_tanh_cat: tensor is too large";
  constexpr int kBlockSize = 256;
  const auto kernel = gelu_tanh_cat_kernel<T, kVecN>;
  const int64_t occupancy = runtime::get_blocks_per_sm(kernel, kBlockSize);
  const int64_t sms = runtime::get_sm_count(device_.unwrap().device_id);
  const int64_t grid = std::min(sms * occupancy, div_ceil(n, int64_t{kBlockSize}));
  LaunchKernel(grid, kBlockSize, device_.unwrap())(
      kernel,
      static_cast<const T*>(attn.data_ptr()),
      static_cast<const T*>(mlp.data_ptr()),
      static_cast<T*>(output.data_ptr()),
      static_cast<uint32_t>(n),
      static_cast<uint32_t>(a / kVecN),
      static_cast<uint32_t>(m / kVecN),
      static_cast<uint32_t>(attn_stride / kVecN),
      static_cast<uint32_t>(mlp_stride / kVecN));
}

}  // namespace sglang
