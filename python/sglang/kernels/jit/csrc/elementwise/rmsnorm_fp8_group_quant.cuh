#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang {

struct RMSNormFP8GroupQuantParams {
  const void* __restrict__ input;
  const void* __restrict__ weight;
  void* __restrict__ residual;        // fused_add only: residual in, T(x + residual) out
  fp8_e4m3_t* __restrict__ output_q;  // contiguous [num_tokens, kDim] fp8_e4m3
  void* __restrict__ output_s;        // col-major packed int32 UE8M0 or float32 [num_tokens, G]
  int64_t input_stride;
  int64_t residual_stride;
  int64_t output_q_stride;
  int64_t scale_group_stride;  // stride(1) of output_s
  uint32_t num_tokens;
  float eps;
};

// Fused (optional residual-add +) RMSNorm + 1x128 FP8 group quantization:
//   - kScaleUE8M0 == true: DeepGEMM TMA-aligned column-major packed int32 UE8M0 scales.
//   - kScaleUE8M0 == false: CUTLASS SM120 column-major float32 [num_tokens, kDim / 128] scales.
//
// Each 32-thread warp owns 4 contiguous 128-element groups (= 512 elements): 8 consecutive
// lanes per group, each lane loading/storing 16 BF16/FP16 elements (32B load, 16B FP8 store).
template <
    typename T,
    int64_t kDim,
    bool kFusedAdd,
    bool kUsePDL,
    uint32_t kWarpsPerRow,
    uint32_t kRowsPerCTA,
    bool kScaleUE8M0 = true>
__global__ __launch_bounds__(kWarpsPerRow* device::kWarpThreads* kRowsPerCTA) void rmsnorm_fp8_group_quant_kernel(
    const RMSNormFP8GroupQuantParams __grid_constant__ params) {
  using namespace device;
  using T2 = packed_t<T>;
  static_assert(sizeof(T) == 2, "bf16 / fp16 only");
  static_assert(kDim >= 128 && kDim % 128 == 0, "hidden size must be a positive multiple of 128");

  constexpr uint32_t kGroupSize = 128;
  constexpr uint32_t kVecBytes = 32;  // 16 elements = 8 packed T2 per lane
  constexpr uint32_t kPacks = (kVecBytes / sizeof(T)) / 2;
  constexpr uint32_t kLanesPerGroup = kGroupSize / (kVecBytes / sizeof(T));  // 8 lanes
  static_assert(kLanesPerGroup == 8 && kPacks == 8);
  constexpr uint32_t kNumGroups = static_cast<uint32_t>(kDim / kGroupSize);
  constexpr uint32_t kPackedGroups = host::div_ceil(kNumGroups, 4u);
  constexpr uint32_t kIters = host::div_ceil(kPackedGroups, kWarpsPerRow);
  constexpr uint32_t kThreadsPerRow = kWarpsPerRow * kWarpThreads;
  constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
  constexpr float kFP8MaxInv = 1.0f / kFP8E4M3Max;
  constexpr bool kMixedFMA = std::is_same_v<T, bf16_t> && SGL_ARCH_BLACKWELL_OR_GREATER;

  using vec_t = AlignedVector<T2, kPacks>;
  using out_vec_t = AlignedVector<fp8x2_e4m3_t, kPacks>;

  const uint32_t tid = threadIdx.x % kThreadsPerRow;
  const uint32_t row_in_cta = threadIdx.x / kThreadsPerRow;
  const uint32_t warp_in_row = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const uint32_t subwarp_id = lane_id / kLanesPerGroup;  // 0..3 within packed int32
  const uint32_t row = blockIdx.x * kRowsPerCTA + row_in_cta;
  const bool valid = (kRowsPerCTA == 1) || (row < params.num_tokens);

  __shared__ float s_partial[kRowsPerCTA][kWarpsPerRow];

  // Prefetch weight slices before waiting on upstream PDL kernel.
  vec_t weight[kIters];
#pragma unroll
  for (uint32_t i = 0; i < kIters; ++i) {
    const uint32_t packed_g = i * kWarpsPerRow + warp_in_row;
    const uint32_t group_idx = packed_g * 4u + subwarp_id;
    const uint32_t vec_idx = packed_g * kWarpThreads + lane_id;
    if (group_idx < kNumGroups) {
      weight[i].load(params.weight, vec_idx);
    } else {
      weight[i].fill(T2{});
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const auto input_ptr =
      assume_global(pointer::offset<T>(params.input, static_cast<int64_t>(row) * params.input_stride));
  vec_t x[kIters];
#pragma unroll
  for (uint32_t i = 0; i < kIters; ++i) {
    const uint32_t packed_g = i * kWarpsPerRow + warp_in_row;
    const uint32_t group_idx = packed_g * 4u + subwarp_id;
    const uint32_t vec_idx = packed_g * kWarpThreads + lane_id;
    if (valid && group_idx < kNumGroups) {
      x[i].load(input_ptr, vec_idx);
    } else {
      x[i].fill(T2{});
    }
  }

  if constexpr (kFusedAdd) {
    const auto residual_ptr =
        assume_global(pointer::offset<T>(params.residual, static_cast<int64_t>(row) * params.residual_stride));
    vec_t res[kIters];
#pragma unroll
    for (uint32_t i = 0; i < kIters; ++i) {
      const uint32_t packed_g = i * kWarpsPerRow + warp_in_row;
      const uint32_t group_idx = packed_g * 4u + subwarp_id;
      const uint32_t vec_idx = packed_g * kWarpThreads + lane_id;
      if (valid && group_idx < kNumGroups) {
        res[i].load(residual_ptr, vec_idx);
      } else {
        res[i].fill(T2{});
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < kIters; ++i) {
      const uint32_t packed_g = i * kWarpsPerRow + warp_in_row;
      const uint32_t group_idx = packed_g * 4u + subwarp_id;
      const uint32_t vec_idx = packed_g * kWarpThreads + lane_id;
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        x[i][j] = ReductionTrait<ReductionOp::SUM, T2>::reduce(x[i][j], res[i][j]);
      }
      if (valid && group_idx < kNumGroups) {
        x[i].store(residual_ptr, vec_idx);
      }
    }
  }

  // Row RMS reduction (matches rmsnorm.cuh mixed-FMA two-chain accumulation).
  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kIters; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
        acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        acc0 = fmaf(v.x, v.x, acc0);
        acc1 = fmaf(v.y, v.y, acc1);
      }
    }
  }
  float sum = warp::reduce_sum<kWarpThreads>(acc0 + acc1);
  if constexpr (kWarpsPerRow > 1) {
    if (lane_id == 0) {
      s_partial[row_in_cta][warp_in_row] = sum;
    }
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarpsPerRow; ++w) {
      sum += s_partial[row_in_cta][w];
    }
  }
  const float r = math::rsqrt(sum * kInvDim + params.eps);

  const auto output_q_ptr =
      assume_global(pointer::offset<fp8_e4m3_t>(params.output_q, static_cast<int64_t>(row) * params.output_q_stride));

#pragma unroll
  for (uint32_t i = 0; i < kIters; ++i) {
    const uint32_t packed_g = i * kWarpsPerRow + warp_in_row;
    const uint32_t group_idx = packed_g * 4u + subwarp_id;
    const uint32_t vec_idx = packed_g * kWarpThreads + lane_id;

    // Normalize and round to T (BF16/FP16) before group quantization so FP8 codes
    // match an unfused RMSNorm followed by per_token_group_quant.
    vec_t y;
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      fp32x2_t norm_val;
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        const auto& g = unpack(weight[i][j]);
        norm_val = fp32x2_t{
            math::fma_f32_bf16(e[0], g[0], -0.0f) * r,
            math::fma_f32_bf16(e[1], g[1], -0.0f) * r,
        };
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        const auto g = cast<fp32x2_t>(weight[i][j]);
        norm_val = fp32x2_t{v.x * g.x * r, v.y * g.y * r};
      }
      y[j] = cast<T2>(norm_val);
    }

    // 1x128 absmax over the 8-lane subwarp (exact in packed 16-bit domain).
    T2 local_amax2 = math::abs(y[0]);
#pragma unroll
    for (uint32_t j = 1; j < kPacks; ++j) {
      local_amax2 = math::max(local_amax2, math::abs(y[j]));
    }
    const auto amax2 = cast<fp32x2_t>(warp::reduce_max<kLanesPerGroup>(local_amax2));
    const float amax = math::max(math::max(amax2.x, amax2.y), 1e-10f);

    out_vec_t q_out;
    if constexpr (kScaleUE8M0) {
      const int32_t exp = device::fp8::cast_to_ue8m0(amax * kFP8MaxInv);
      const float quant_scale = device::fp8::inv_scale_ue8m0(exp);
      if constexpr (std::is_same_v<T, bf16_t>) {
        // Exact power-of-two scale multiplication in BF16.
        const auto scale2 = cast<T2>(fp32x2_t{quant_scale, quant_scale});
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          q_out[j] = static_cast<fp8x2_e4m3_t>(__hmul2(y[j], scale2));
        }
      } else {
        const fp32x2_t scale2{quant_scale, quant_scale};
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          const auto sv = math::mul_f32x2(cast<fp32x2_t>(y[j]), scale2);
          q_out[j] = device::fp8::pack_fp8<false>(sv.x, sv.y);
        }
      }

      if (valid && group_idx < kNumGroups) {
        q_out.store(output_q_ptr, vec_idx);
      }

      // Pack the 4 UE8M0 scale bytes of this warp into a single coalesced int32 store.
      const uint32_t my_byte = (group_idx < kNumGroups) ? static_cast<uint32_t>(exp & 0xFF) : 0u;
      const uint32_t b0 = warp::broadcast(my_byte, 0);
      const uint32_t b1 = warp::broadcast(my_byte, 8);
      const uint32_t b2 = warp::broadcast(my_byte, 16);
      const uint32_t b3 = warp::broadcast(my_byte, 24);
      if (valid && lane_id == 0 && packed_g < kPackedGroups) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        static_cast<int32_t*>(params.output_s)[static_cast<int64_t>(packed_g) * params.scale_group_stride + row] =
            static_cast<int32_t>(packed);
      }
    } else {
      const float raw_scale = amax * kFP8MaxInv;
      const float quant_scale = __fdividef(kFP8E4M3Max, amax);
      const fp32x2_t scale2{quant_scale, quant_scale};
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        const auto sv = math::mul_f32x2(cast<fp32x2_t>(y[j]), scale2);
        if constexpr (std::is_same_v<T, bf16_t>) {
          q_out[j] = fp8x2_e4m3_t{sv};
        } else {
          q_out[j] = device::fp8::pack_fp8<false>(sv.x, sv.y);
        }
      }
      if (valid && group_idx < kNumGroups) {
        q_out.store(output_q_ptr, vec_idx);
        if (lane_id % kLanesPerGroup == 0) {
          static_cast<float*>(params.output_s)[static_cast<int64_t>(group_idx) * params.scale_group_stride + row] =
              raw_scale;
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <
    typename T,
    int64_t kDim,
    bool kFusedAdd,
    bool kUsePDL,
    uint32_t kWarpsPerRow,
    uint32_t kRowsPerCTA,
    bool kScaleUE8M0 = true>
struct RMSNormFP8GroupQuantKernel {
  static constexpr uint32_t kNumThreads = kWarpsPerRow * device::kWarpThreads * kRowsPerCTA;
  static constexpr auto kernel =
      rmsnorm_fp8_group_quant_kernel<T, kDim, kFusedAdd, kUsePDL, kWarpsPerRow, kRowsPerCTA, kScaleUE8M0>;

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView output_q,
      const tvm::ffi::TensorView output_s,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const float eps) {
    using namespace host;
    constexpr int64_t D = kDim;
    constexpr int64_t kNumGroups = D / 128;
    constexpr int64_t kPackedGroups = div_ceil(kNumGroups, int64_t{4});
    auto N = SymbolicSize{"num_tokens"};
    auto S_stride = SymbolicSize{"scale_group_stride"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();

    TensorMatcher({N, D})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(32)
        .verify(input);
    TensorMatcher({D}).with_dtype<T>().with_device(device_sym).ensure_alignment(32).verify(weight);
    TensorMatcher({N, D})
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(output_q);
    if constexpr (kScaleUE8M0) {
      TensorMatcher({N, kPackedGroups})
          .with_strides({1, S_stride})
          .with_dtype<int32_t>()
          .with_device(device_sym)
          .verify(output_s);
    } else {
      TensorMatcher({N, kNumGroups})
          .with_strides({1, S_stride})
          .with_dtype<float>()
          .with_device(device_sym)
          .verify(output_s);
    }

    RMSNormFP8GroupQuantParams params{};
    params.input = input.data_ptr();
    params.weight = weight.data_ptr();
    params.output_q = static_cast<fp8_e4m3_t*>(output_q.data_ptr());
    params.output_s = output_s.data_ptr();
    params.input_stride = input.stride(0);
    params.output_q_stride = output_q.stride(0);
    params.scale_group_stride = S_stride.unwrap();
    params.eps = eps;

    if constexpr (kFusedAdd) {
      CHECK_HOST(residual.has_value()) << "fused_add mode requires residual";
      TensorMatcher({N, D})
          .with_strides({-1, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(32)
          .verify(residual.value());
      params.residual = residual.value().data_ptr();
      params.residual_stride = residual.value().stride(0);
    }

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    CHECK_HOST(num_tokens == 1 || params.output_q_stride >= D)
        << "output_q stride(0) must be >= hidden_size when num_tokens > 1";
    if constexpr (kFusedAdd) {
      CHECK_HOST(num_tokens == 1 || params.residual_stride >= D)
          << "residual stride(0) must be >= hidden_size when num_tokens > 1";
    }
    CHECK_HOST(params.scale_group_stride >= static_cast<int64_t>(num_tokens))
        << "scale_group_stride must be >= num_tokens";
    params.num_tokens = num_tokens;
    const auto num_blocks = div_ceil(num_tokens, kRowsPerCTA);
    LaunchKernel(num_blocks, kNumThreads, device_sym.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
