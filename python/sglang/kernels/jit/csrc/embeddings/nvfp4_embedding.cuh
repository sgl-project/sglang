#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#if !defined(USE_ROCM) && defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH >= 1000)
#include <cuda_fp4.h>
#endif

namespace sglang {

namespace device::nvfp4_embedding {

inline constexpr uint32_t kBlockSize = 128u;
inline constexpr int64_t kBytesPerGroup = 8;
inline constexpr int64_t kGroupSize = 16;

SGL_DEVICE float decode_e2m1_nibble(uint32_t nibble) {
  const uint32_t mag_code = nibble & 0x7u;
  const float mag =
      mag_code < 4u ? static_cast<float>(mag_code) * 0.5f
                    : (mag_code < 6u ? static_cast<float>(mag_code) - 2.0f : static_cast<float>(mag_code - 4u) * 2.0f);
  // Preserve -0.0f for code 0x8 to match IEEE E2M1 and PyTorch dequant semantics.
  return __uint_as_float(__float_as_uint(mag) | ((nibble & 0x8u) << 28));
}

SGL_DEVICE fp32x2_t decode_fp4x2(uint8_t code) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  return device::cast<fp32x2_t>(fp16x2_t{__nv_cvt_fp4x2_to_halfraw2(code, __NV_E2M1)});
#else
  return make_float2(decode_e2m1_nibble(code & 0x0Fu), decode_e2m1_nibble(code >> 4));
#endif
}

template <typename IdxT, typename OutT, bool kUsePDL, bool kStore32B>
__global__ void nvfp4_embedding_kernel(
    const IdxT* __restrict__ ids,
    const uint8_t* __restrict__ weight,
    const fp8_e4m3_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    OutT* __restrict__ out,
    int64_t vocab_size,
    int64_t num_tokens,
    int64_t chunk_tokens,
    int64_t num_groups,
    device::math::fast_mod_div_u32_t groups_div) {
  static_assert(std::is_same_v<IdxT, int32_t> || std::is_same_v<IdxT, int64_t>, "IdxT must be int32_t or int64_t");
  static_assert(std::is_same_v<OutT, bf16_t> || std::is_same_v<OutT, fp16_t>, "OutT must be bf16_t or fp16_t");

  using OutPacked = packed_t<OutT>;
  using OutVec16 = device::AlignedVector<OutPacked, 4>;
  static_assert(sizeof(OutVec16) == 16, "OutVec16 must be a 16-byte aligned vector");

  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * chunk_tokens;
  const int64_t remaining_tokens = num_tokens - token_base;
  const int64_t local_tokens = (remaining_tokens < chunk_tokens) ? remaining_tokens : chunk_tokens;
  const uint32_t local_groups = static_cast<uint32_t>(local_tokens * num_groups);
  const uint32_t local_t = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_t >= local_groups) {
    return;
  }

  const uint32_t local_tok = local_t / groups_div;
  const uint32_t group_idx = local_t - local_tok * static_cast<uint32_t>(groups_div);
  const int64_t token_idx = token_base + static_cast<int64_t>(local_tok);
  const int64_t out_group = token_idx * num_groups + static_cast<int64_t>(group_idx);

  device::PDLWaitPrimary<kUsePDL>();

  int64_t row = static_cast<int64_t>(ids[token_idx]);
  if (row < 0) {
    row += vocab_size;
  }
  if (row < 0 || row >= vocab_size) {
    __trap();
    return;
  }

  const int64_t src_group = row * num_groups + static_cast<int64_t>(group_idx);
  const uint64_t word = reinterpret_cast<const uint64_t*>(weight)[src_group];
  const float scale = __fmul_rn(static_cast<float>(scales[src_group]), *global_scale);
  const fp32x2_t scale_x2{scale, scale};

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if constexpr (kStore32B) {
    using OutVec32 = device::AlignedVector<OutPacked, 8>;
    static_assert(sizeof(OutVec32) == 32, "OutVec32 must be a 32-byte aligned vector");
    OutVec32 out_vec;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t code = static_cast<uint8_t>(word >> (8 * i));
      const fp32x2_t val = decode_fp4x2(code);
      out_vec[i] = device::cast<OutPacked>(device::math::mul_f32x2(val, scale_x2));
    }
    out_vec.store(out, out_group);
  } else
#else
  static_assert(!kStore32B, "32B vector store requires SGL_ARCH_BLACKWELL_OR_GREATER");
#endif
  {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      OutVec16 half_group;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint8_t code = static_cast<uint8_t>(word >> (8 * (b * 4 + i)));
        const fp32x2_t val = decode_fp4x2(code);
        half_group[i] = device::cast<OutPacked>(device::math::mul_f32x2(val, scale_x2));
      }
      half_group.store(out + out_group * kGroupSize, b);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::nvfp4_embedding

// Gather and dequantize NVFP4 (E2M1, group_size=16) embedding rows into 16B-aligned output
// (dispatches 32B STG.256 on Blackwell when `out` is 32B-aligned).
template <typename IdxT, typename OutT, bool kUsePDL>
void nvfp4_embedding(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView out) {
  using namespace host;
  using namespace device::nvfp4_embedding;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto vocab_size = SymbolicSize{"vocab_size"};
  auto num_groups = SymbolicSize{"num_groups"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({num_tokens})  //
      .with_dtype<IdxT>()
      .with_device(device)
      .verify(ids);
  TensorMatcher({vocab_size, num_groups})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .verify(scales);

  const int64_t groups_per_row = num_groups.unwrap();
  CHECK_HOST(groups_per_row > 0) << "nvfp4_embedding: num_groups must be > 0, got " << groups_per_row;

  TensorMatcher({vocab_size, groups_per_row * kBytesPerGroup})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(weight);
  TensorMatcher({1})  //
      .with_dtype<float>()
      .with_device(device)
      .verify(global_scale);
  TensorMatcher({num_tokens, groups_per_row * kGroupSize})  //
      .with_dtype<OutT>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);

  const int64_t n_tokens = num_tokens.unwrap();
  if (n_tokens == 0) {
    return;
  }

  const int64_t n_vocab = vocab_size.unwrap();
  // fast_mod_div_u32_t is exact for dividends and divisors strictly below 2^31.
  const int64_t max_fast_groups = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  CHECK_HOST(groups_per_row <= max_fast_groups)
      << "nvfp4_embedding: num_groups exceeds int32 limit: " << groups_per_row;

  const int64_t max_chunk_tokens = max_fast_groups / groups_per_row;
  const int64_t chunk_tokens = (n_tokens < max_chunk_tokens) ? n_tokens : max_chunk_tokens;
  const int64_t chunk_groups = chunk_tokens * groups_per_row;
  const int64_t grid_x = div_ceil(chunk_groups, static_cast<int64_t>(kBlockSize));
  const int64_t grid_y = div_ceil(n_tokens, chunk_tokens);
  CHECK_HOST(grid_y <= 65535) << "nvfp4_embedding: grid_y exceeds CUDA limit: " << grid_y;

  const device::math::fast_mod_div_u32_t groups_div(static_cast<uint32_t>(groups_per_row));
  const dim3 grid(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u);
  const dim3 block(kBlockSize, 1u, 1u);

  const auto launch = [&]<bool kStore32B>() {
    LaunchKernel(grid, block, device.unwrap())
        .enable_pdl(kUsePDL)(
            nvfp4_embedding_kernel<IdxT, OutT, kUsePDL, kStore32B>,
            static_cast<const IdxT*>(ids.data_ptr()),
            static_cast<const uint8_t*>(weight.data_ptr()),
            static_cast<const fp8_e4m3_t*>(scales.data_ptr()),
            static_cast<const float*>(global_scale.data_ptr()),
            static_cast<OutT*>(out.data_ptr()),
            n_vocab,
            n_tokens,
            chunk_tokens,
            groups_per_row,
            groups_div);
  };

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (reinterpret_cast<std::uintptr_t>(out.data_ptr()) % 32 == 0) {
    launch.template operator()<true>();
    return;
  }
#endif
  launch.template operator()<false>();
}

}  // namespace sglang
