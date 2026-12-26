#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/push/epilogue/common.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

#include <cstdint>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView;

/**
 * \brief Fused residual add + RMSNorm + 1x128 UE8M0 FP8 group quantization epilogue for Blackwell DeepGEMM:
 *        `residual_out = bf16(x + residual)`, `normed = rmsnorm(residual_out)`,
 *        `(output_q, output_s) = quant_fp8_ue8m0_1x128(normed)`.
 *
 * Each thread holds 8 consecutive BF16 elements (one 16B vector), so each 16-lane half-warp owns one 1x128
 * quantization group and each 32-thread warp produces 2 consecutive UE8M0 scale bytes (`uint16_t`).
 * - `kPackViaSmem == false`: each warp's lane 0 writes its aligned `uint16_t` half-word directly into the
 *   column-major packed `int32_t` scale tensor (zero extra `__syncthreads()`, zero extra SMEM, works for any
 *   cluster geometry including odd warps-per-CTA).
 * - `kPackViaSmem == true`: when `kNumWarps` is even, adjacent warp pairs exchange `uint16_t` via shared memory
 *   to emit a single 32-bit `int32_t` store.
 */
template <uint32_t kHiddenSize, bool kPackViaSmem = false>
struct ResidualRMSNormFp8GroupQuant {
 public:
  static_assert(
      kHiddenSize >= 256 && kHiddenSize % 256 == 0,
      "hidden size must be a positive multiple of 256 (whole warps of 1x128 quant groups)");

  using Vec = VecStorage<bf16_t>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>>;

  static constexpr uint32_t kGroupSize = 128;
  static constexpr uint32_t kLanesPerGroup = 16;  // 16 threads * 8 bf16 = 128 elements
  static constexpr uint32_t kNumGroups = kHiddenSize / kGroupSize;
  static constexpr uint32_t kPackedGroups = host::div_ceil(kNumGroups, 4u);
  static constexpr uint32_t kTotalWarps = kHiddenSize / 256;
  static constexpr float kFP8MaxInv = 1.0f / kFP8E4M3Max;

  template <uint32_t kClusterSize, uint32_t kNumWarps>
  struct PackSmem : ClusterRowSum<kClusterSize, kNumWarps, 1> {
    static constexpr uint32_t kWarps = kNumWarps;
    alignas(16) uint16_t scale_pairs[kNumWarps];
  };

  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem =
      std::conditional_t<kPackViaSmem, PackSmem<kClusterSize, kNumWarps>, ClusterRowSum<kClusterSize, kNumWarps, 1>>;

  struct Params {
    fp8_e4m3_t* output_q;       // contiguous [num_tokens, kHiddenSize]
    int32_t* output_s;          // col-major packed UE8M0 [num_tokens, kPackedGroups], stride=(1, scale_group_stride)
    const bf16_t* residual;     // contiguous [num_tokens, kHiddenSize]
    bf16_t* residual_out;       // contiguous [num_tokens, kHiddenSize], may alias `residual`
    const bf16_t* norm_weight;  // contiguous [kHiddenSize]
    int64_t scale_group_stride;
    float eps;
  };

  SGL_DEVICE ResidualRMSNormFp8GroupQuant(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    m_residual.load(assume_global(p.residual), m_vid);
    m_norm_weight.load(assume_global(p.norm_weight), col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    Vec sum;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      sum[j] = __hadd2(x[j], m_residual[j]);
    }
    sum.store(assume_global(m_params.residual_out), m_vid);

    const Vec normed = smem.rms_norm(sum, m_norm_weight, m_params.eps, 1.0f / kHiddenSize);

    // 1x128 group absmax across the 16-lane half-warp (exact in packed BF16 domain).
    bf16x2_t local_amax2 = math::abs(normed[0]);
#pragma unroll
    for (uint32_t j = 1; j < kVecPairs<bf16_t>; ++j) {
      local_amax2 = math::max(local_amax2, math::abs(normed[j]));
    }
    const auto amax2 = cast<fp32x2_t>(warp::reduce_max<kLanesPerGroup>(local_amax2));
    const float amax = math::max(math::max(amax2.x, amax2.y), 1e-10f);
    const int32_t exp = device::fp8::cast_to_ue8m0(amax * kFP8MaxInv);
    const float quant_scale = device::fp8::inv_scale_ue8m0(exp);

    // Exact power-of-two scale multiplication in BF16 (matches rmsnorm_fp8_group_quant.cuh).
    const auto scale2 = cast<bf16x2_t>(fp32x2_t{quant_scale, quant_scale});
    OutVec q_out;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      q_out[j] = static_cast<fp8x2_e4m3_t>(__hmul2(normed[j], scale2));
    }
    q_out.store(assume_global(m_params.output_q), m_vid);

    // Pack the 2 UE8M0 scale bytes owned by this warp (lane 0 -> even group, lane 16 -> odd group).
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t warp_global = m_col >> 5;
    const uint32_t my_byte = static_cast<uint32_t>(exp & 0xFF);
    const uint32_t b0 = warp::broadcast(my_byte, 0);
    const uint32_t b1 = warp::broadcast(my_byte, 16);
    const uint16_t pair_u16 = static_cast<uint16_t>(b0 | (b1 << 8));

    if constexpr (kPackViaSmem) {
      if constexpr (SmemT::kWarps % 2 == 0) {
        const uint32_t warp_in_cta = threadIdx.x >> 5;
        if (lane_id == 0) {
          smem.scale_pairs[warp_in_cta] = pair_u16;
        }
        __syncthreads();
        if (lane_id == 0 && (warp_in_cta & 1u) == 0u) {
          const uint32_t lo = static_cast<uint32_t>(smem.scale_pairs[warp_in_cta]);
          const uint32_t hi = static_cast<uint32_t>(smem.scale_pairs[warp_in_cta + 1u]);
          const uint32_t packed_word_idx = warp_global >> 1;
          m_params.output_s[static_cast<int64_t>(packed_word_idx) * m_params.scale_group_stride + m_row] =
              static_cast<int32_t>(lo | (hi << 16));
        }
        return;
      }
    }

    if (lane_id == 0) {
      const uint32_t packed_word_idx = warp_global >> 1;
      const uint32_t half_slot = warp_global & 1u;
      auto* word_ptr = m_params.output_s + static_cast<int64_t>(packed_word_idx) * m_params.scale_group_stride + m_row;
      if constexpr (kTotalWarps % 2 == 1) {
        if (warp_global == kTotalWarps - 1) {
          *word_ptr = static_cast<int32_t>(pair_u16);
          return;
        }
      }
      reinterpret_cast<uint16_t*>(word_ptr)[half_slot] = pair_u16;
    }
  }

  static Params make_params(
      CallShape& shape,
      TensorView output_q,
      TensorView output_s,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps) {
    using namespace host;
    auto S_stride = SymbolicSize{"scale_group_stride"};
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    TensorMatcher({shape.m_tokens, static_cast<int64_t>(kHiddenSize)})
        .with_dtype<fp8_e4m3_t>()
        .with_device(shape.m_device)
        .ensure_alignment(16)
        .verify(output_q);
    TensorMatcher({shape.m_tokens, static_cast<int64_t>(kPackedGroups)})
        .with_strides({1, S_stride})
        .with_dtype<int32_t>()
        .with_device(shape.m_device)
        .verify(output_s);
    const int64_t scale_stride = S_stride.unwrap();
    CHECK_HOST(scale_stride >= static_cast<int64_t>(shape.get_num_tokens()))
        << "scale_group_stride (" << scale_stride << ") must be >= num_tokens (" << shape.get_num_tokens() << ")";
    return {
        .output_q = get_pointer<fp8_e4m3_t>(output_q),
        .output_s = get_pointer<int32_t>(output_s),
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .scale_group_stride = scale_stride,
        .eps = eps,
    };
  }

 private:
  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
  Vec m_residual;
  Vec m_norm_weight;
};

static_assert(Epilogue<ResidualRMSNormFp8GroupQuant<5120, false>>);
static_assert(Epilogue<ResidualRMSNormFp8GroupQuant<5120, true>>);

}  // namespace sglang::device::distributed::push
