// JIT port of the AOT sgl_per_token_group_quant_8bit_v2 (sgl-kernel).
//
// Same math as the AOT v2 kernel (256-bit vectorized loads, 8 threads/128-group,
// PDL, NaiveScheduler + MaskedLayoutScheduler, ue8m0/float scales, fp8/int8
// output, fused silu+mul) so it is a drop-in replacement; the only changes vs the
// AOT source are the launcher (tvm::ffi::TensorView + TensorMatcher + the JIT
// LaunchKernel/PDL helpers) and the FP8 type alias.
#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize/Device
#include <sgl_kernel/utils.h>   // RuntimeCheck, Panic

#include <sgl_kernel/math.cuh>   // fast_mod_div_u32_t, math::abs/max
#include <sgl_kernel/type.cuh>   // packed_t, cast
#include <sgl_kernel/utils.cuh>  // LaunchKernel, fp8_e4m3_t, SGL_DEVICE, device::PDLWaitPrimary/TriggerSecondary
#include <sgl_kernel/vec.cuh>    // AlignedVector
#include <sgl_kernel/warp.cuh>   // device::warp::reduce_max

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#ifdef USE_ROCM
#include <hip/hip_fp8.h>
#else
#include <cuda_fp8.h>
#endif
#include <type_traits>

namespace sglang {

#ifdef USE_ROCM
using fp8x2_storage_t = __hip_fp8x2_storage_t;
#if HIP_FP8_TYPE_FNUZ
constexpr __hip_fp8_interpretation_t kFp8E4M3Interp = __HIP_E4M3_FNUZ;
constexpr float kFp8E4M3Max = 224.0f;
#else
constexpr __hip_fp8_interpretation_t kFp8E4M3Interp = __HIP_E4M3;
constexpr float kFp8E4M3Max = 448.0f;
#endif
SGL_DEVICE fp8x2_storage_t cvt_f32x2_to_fp8x2_e4m3(float2 v) {
  return __hip_cvt_float2_to_fp8x2(v, __HIP_SATFINITE, kFp8E4M3Interp);
}
#else
using fp8x2_storage_t = __nv_fp8x2_storage_t;
constexpr float kFp8E4M3Max = 448.0f;
SGL_DEVICE fp8x2_storage_t cvt_f32x2_to_fp8x2_e4m3(float2 v) {
  return __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
}
#endif
constexpr float LOCAL_ABSMAX_ABS = 1e-10f;
constexpr uint32_t INPUT_PRIMARY_VEC_NUM_BYTES = 32;

template <int THREADS_PER_SUBWARP>
SGL_DEVICE float GroupReduceMax(float val) {
  static_assert(
      (THREADS_PER_SUBWARP & (THREADS_PER_SUBWARP - 1)) == 0 && THREADS_PER_SUBWARP <= 16 && THREADS_PER_SUBWARP >= 1,
      "THREADS_PER_SUBWARP must be 1, 2, 4, 8, or 16");
  // Reduce within this thread's contiguous THREADS_PER_SUBWARP-lane subgroup via
  // the shared warp primitive, but pass an explicit subgroup mask instead of its
  // default 0xffffffff: the block can be < 32 lanes (subwarps_per_block *
  // THREADS_PER_SUBWARP, e.g. 1..16), where a full-warp mask names non-existent
  // lanes and is UB / can hang.
  constexpr device::warp::mask_t kSub = (device::warp::mask_t{1} << THREADS_PER_SUBWARP) - 1;
  const device::warp::mask_t mask = kSub << (THREADS_PER_SUBWARP * ((threadIdx.x % 32) / THREADS_PER_SUBWARP));
  return device::warp::reduce_max<THREADS_PER_SUBWARP>(val, mask);
}

SGL_DEVICE float silu(const float& val) {
  // Match the AOT v2 kernel: tanh-based silu on SM100+ (Blackwell), exp-based
  // elsewhere, so the fused silu+mul output stays bit-identical to the AOT op.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  float half = 0.5f * val;
  float t = __tanhf(half);
  return half * (1.0f + t);
#else
  return val / (1.0f + __expf(-val));
#endif
}

SGL_DEVICE float2 fmul2_rn(float2 a, float2 b) {
  // Match the AOT v2 kernel: use the __fmul2_rn intrinsic on SM100+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  return __fmul2_rn(a, b);
#else
  float2 result;
  result.x = a.x * b.x;
  result.y = a.y * b.y;
  return result;
#endif
}

// Copied from DeepEP.
SGL_DEVICE float fast_pow2(int x) {
  uint32_t bits_x = (x + 127) << 23;
  return __uint_as_float(bits_x);  // type-safe bit cast (no strict-aliasing UB)
}
SGL_DEVICE int fast_log2_ceil(float x) {
  auto bits_x = __float_as_uint(x);  // type-safe bit cast (no strict-aliasing UB)
  auto exp_x = (bits_x >> 23) & 0xff;
  auto man_bits = bits_x & ((1 << 23) - 1);
  return exp_x - 127 + (man_bits != 0);
}

template <typename T>
struct DtypeInfo;
template <>
struct DtypeInfo<int8_t> {
  static constexpr float MIN = -128;
  static constexpr float MAX = 127;
};
template <>
struct DtypeInfo<fp8_e4m3_t> {
  static constexpr float MIN = -kFp8E4M3Max;
  static constexpr float MAX = kFp8E4M3Max;
};

template <bool ROUND_SCALE, typename dtype_info>
SGL_DEVICE void calculate_fp8_scales(float amax, float& scale, float& scale_inv) {
  constexpr float MAX_8BIT_INV = 1.0f / dtype_info::MAX;
  if constexpr (ROUND_SCALE) {
    auto exp_scale_inv = fast_log2_ceil(amax * MAX_8BIT_INV);
    scale = fast_pow2(-exp_scale_inv);
    scale_inv = fast_pow2(exp_scale_inv);
  } else {
    scale_inv = amax * MAX_8BIT_INV;
    scale = dtype_info::MAX / amax;
  }
}

template <bool SCALE_UE8M0, typename OUT_DTYPE_T = std::conditional_t<SCALE_UE8M0, uint8_t, float>>
SGL_DEVICE OUT_DTYPE_T extract_required_scale_format(float value) {
  if constexpr (SCALE_UE8M0) {
    return static_cast<uint8_t>(__float_as_uint(value) >> 23);
  } else {
    return value;
  }
}

// Offsets into the input (here) and into output_q (offset_num_groups in the kernel) can
// exceed INT_MAX, e.g. at 299,594 tokens of hidden size 7168. Both are computed in int64.
template <bool FUSE_SILU_AND_MUL>
SGL_DEVICE int64_t compute_input_group_start_offset(
    int expert_idx,
    int token_idx,
    int hidden_dim_group_idx,
    int hidden_size,
    int num_tokens_per_expert,
    int group_size) {
  const int64_t row = static_cast<int64_t>(expert_idx) * num_tokens_per_expert + token_idx;
  return row * hidden_size * (FUSE_SILU_AND_MUL ? 2 : 1) + static_cast<int64_t>(hidden_dim_group_idx) * group_size;
}

struct NaiveScheduler {
  static void compute_exec_config(
      int threads_per_subwarp,
      int num_local_experts,
      int hidden_dim_num_groups,
      int num_groups,
      int& subwarps_per_block,
      dim3& grid,
      dim3& block) {
    subwarps_per_block = (num_groups % 16 == 0)  ? 16
                         : (num_groups % 8 == 0) ? 8
                         : (num_groups % 4 == 0) ? 4
                         : (num_groups % 2 == 0) ? 2
                                                 : 1;
    grid = dim3(num_groups / subwarps_per_block);
    block = dim3(subwarps_per_block * threads_per_subwarp);
  }

  template <bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
  SGL_DEVICE static void execute(
      const int subwarps_per_block,
      const int hidden_dim_num_groups,
      const int32_t* masked_m,
      const int num_tokens_per_expert,
      FUNC fn) {
    constexpr int expert_idx = 0;
    const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
    const int lane_id = threadIdx.x % THREADS_PER_SUBWARP;
    const int64_t group_id = static_cast<int64_t>(blockIdx.x) * subwarps_per_block + subwarp_id;

    int64_t input_group_start_offset;
    if constexpr (!FUSE_SILU_AND_MUL) input_group_start_offset = group_id * GROUP_SIZE;
    const int token_idx = group_id / hidden_dim_num_groups;
    const int hidden_dim_group_idx = group_id % hidden_dim_num_groups;
    if constexpr (FUSE_SILU_AND_MUL) {
      const int hidden_size = hidden_dim_num_groups * GROUP_SIZE;
      input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
          expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
    }
    fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset);
  }
};

struct MaskedLayoutScheduler {
  static constexpr int TOKEN_DIM_BLOCK_NUM_PER_EXPERT = 1024;
  static constexpr int SUBWARPS_PER_BLOCK = 16;

  static void compute_exec_config(
      int threads_per_subwarp,
      int num_local_experts,
      int hidden_dim_num_groups,
      int num_groups,
      int& subwarps_per_block,
      dim3& grid,
      dim3& block) {
    subwarps_per_block = SUBWARPS_PER_BLOCK;
    host::RuntimeCheck(hidden_dim_num_groups % subwarps_per_block == 0, "hidden_dim_num_groups not divisible by 16");
    grid = dim3(hidden_dim_num_groups / subwarps_per_block, TOKEN_DIM_BLOCK_NUM_PER_EXPERT, num_local_experts);
    block = dim3(subwarps_per_block * threads_per_subwarp);
  }

  template <bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
  SGL_DEVICE static void execute(
      const int subwarps_per_block,
      const int hidden_dim_num_groups,
      const int32_t* masked_m,
      const int num_tokens_per_expert,
      FUNC fn) {
    const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
    const int lane_id = threadIdx.x % THREADS_PER_SUBWARP;
    const int expert_idx = blockIdx.z;
    const int token_idx_start = blockIdx.y;
    const int64_t hidden_dim_group_idx = static_cast<int64_t>(blockIdx.x) * SUBWARPS_PER_BLOCK + subwarp_id;
    const int curr_expert_token_num = masked_m[expert_idx];
    for (int token_idx = token_idx_start; token_idx < curr_expert_token_num;
         token_idx += TOKEN_DIM_BLOCK_NUM_PER_EXPERT) {
      const int hidden_size = hidden_dim_num_groups * GROUP_SIZE;
      const int64_t input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
          expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
      fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset);
    }
  }
};

template <
    typename SCHEDULER,
    int GROUP_SIZE,
    int THREADS_PER_SUBWARP,
    typename T,
    typename DST_DTYPE,
    bool IS_COLUMN_MAJOR,
    bool SCALE_UE8M0,
    bool FUSE_SILU_AND_MUL,
    bool kUsePDL,
    typename scale_packed_t = std::conditional_t<SCALE_UE8M0 && IS_COLUMN_MAJOR, uint32_t, float>>
__global__ void per_token_group_quant_8bit_v2_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    scale_packed_t* __restrict__ output_s,
    const int32_t* __restrict__ masked_m,
    const int subwarps_per_block,
    const int hidden_dim_num_groups,
    const int scale_expert_stride,
    const int scale_hidden_stride,
    const int num_tokens_per_expert) {
  using dst_dtype_info = DtypeInfo<DST_DTYPE>;
  using scale_element_t = std::conditional_t<SCALE_UE8M0 && IS_COLUMN_MAJOR, uint8_t, float>;
  static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

  device::PDLWaitPrimary<kUsePDL>();

  SCHEDULER::template execute<FUSE_SILU_AND_MUL, GROUP_SIZE, THREADS_PER_SUBWARP>(
      subwarps_per_block,
      hidden_dim_num_groups,
      masked_m,
      num_tokens_per_expert,
      [&](const int expert_idx,
          const int token_idx,
          const int hidden_dim_group_idx,
          const int lane_id,
          const int64_t input_group_start_offset) {
        constexpr uint32_t INPUT_PRIMARY_VEC_SIZE = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(T);
        constexpr uint32_t INPUT_PRIMARY_INT4_SIZE = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(int4);

        const int64_t offset_num_groups =
            (static_cast<int64_t>(expert_idx) * num_tokens_per_expert + token_idx) * hidden_dim_num_groups +
            hidden_dim_group_idx;

        int4 input_primary_int4[INPUT_PRIMARY_INT4_SIZE];
        T* input_primary_vec = reinterpret_cast<T*>(input_primary_int4);
        int4 input_secondary_int4[INPUT_PRIMARY_INT4_SIZE];
        T* input_secondary_vec = reinterpret_cast<T*>(input_secondary_int4);

#pragma unroll
        for (uint32_t j = 0; j < INPUT_PRIMARY_INT4_SIZE; ++j) {
          // Ordinary 128-bit vectorized load (LDG.128); .nc gave no measurable
          // gain on this streaming read-once kernel, so no inline asm.
          input_primary_int4[j] =
              reinterpret_cast<const int4*>(input + input_group_start_offset + lane_id * INPUT_PRIMARY_VEC_SIZE)[j];
        }
        if constexpr (FUSE_SILU_AND_MUL) {
          const int secondary_offset = hidden_dim_num_groups * GROUP_SIZE;
#pragma unroll
          for (uint32_t j = 0; j < INPUT_PRIMARY_INT4_SIZE; ++j) {
            input_secondary_int4[j] = reinterpret_cast<const int4*>(
                input + input_group_start_offset + lane_id * INPUT_PRIMARY_VEC_SIZE + secondary_offset)[j];
          }
        }

        constexpr int num_elems_per_pack = static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
        scale_element_t* scale_output;
        if constexpr (IS_COLUMN_MAJOR) {
          constexpr int scale_token_stride = 1;
          const int hidden_idx_packed = hidden_dim_group_idx / num_elems_per_pack;
          const int pack_idx = hidden_dim_group_idx % num_elems_per_pack;
          scale_output = reinterpret_cast<scale_element_t*>(output_s) +
                         (expert_idx * scale_expert_stride * num_elems_per_pack +
                          hidden_idx_packed * scale_hidden_stride * num_elems_per_pack +
                          token_idx * scale_token_stride * num_elems_per_pack + pack_idx);
        } else {
          static_assert(!SCALE_UE8M0 || std::is_same_v<scale_packed_t, float>);
          scale_output = reinterpret_cast<scale_element_t*>(output_s) + offset_num_groups;
        }

        if constexpr (IS_COLUMN_MAJOR and SCALE_UE8M0) {
          const int remainder_num_groups = hidden_dim_num_groups % num_elems_per_pack;
          if ((remainder_num_groups != 0) and (hidden_dim_group_idx == hidden_dim_num_groups - 1) and
              (lane_id < num_elems_per_pack - remainder_num_groups)) {
            const int shift = 1 + lane_id;
            *(scale_output + shift) = 0;
          }
        }

        float local_absmax = LOCAL_ABSMAX_ABS;
#pragma unroll
        for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; ++j) {
          float val;
          if constexpr (FUSE_SILU_AND_MUL) {
            T val_lowprec = static_cast<T>(silu(static_cast<float>(input_primary_vec[j]))) * input_secondary_vec[j];
            val = static_cast<float>(val_lowprec);
            input_primary_vec[j] = val_lowprec;
          } else {
            val = static_cast<float>(input_primary_vec[j]);
          }
          local_absmax = fmaxf(local_absmax, fabsf(val));
        }

        local_absmax = GroupReduceMax<THREADS_PER_SUBWARP>(local_absmax);

        float y_scale, y_scale_inv;
        // When SCALE_UE8M0, always quantize with the rounded (power-of-2) scale
        // — not with the exact scale followed by post-hoc rounding.
        // This matches the official DeepSeek-V4 kernel.py act_quant(scale_fmt="ue8m0")
        // and avoids a scale mismatch between quantization and downstream GEMM dequant,
        // which otherwise amplifies error ~14x and degrades EAGLE accept rate on Blackwell.
        calculate_fp8_scales<SCALE_UE8M0, dst_dtype_info>(local_absmax, y_scale, y_scale_inv);
        if (lane_id == 0) {
          *scale_output = extract_required_scale_format < SCALE_UE8M0 && IS_COLUMN_MAJOR > (y_scale_inv);
        }
        float2 y_scale_repeated = {y_scale, y_scale};

        int4 output_buf;
        if constexpr (std::is_same_v<DST_DTYPE, fp8_e4m3_t>) {
          const auto output_buf_ptr = reinterpret_cast<fp8x2_storage_t*>(&output_buf);
#pragma unroll
          for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; j += 2) {
            float2 inputx2 = {static_cast<float>(input_primary_vec[j]), static_cast<float>(input_primary_vec[j + 1])};
            float2 outputx2 = fmul2_rn(inputx2, y_scale_repeated);
            outputx2.x = fminf(fmaxf(outputx2.x, dst_dtype_info::MIN), dst_dtype_info::MAX);
            outputx2.y = fminf(fmaxf(outputx2.y, dst_dtype_info::MIN), dst_dtype_info::MAX);
            output_buf_ptr[j / 2] = cvt_f32x2_to_fp8x2_e4m3(outputx2);
          }
        } else {
          const auto output_buf_ptr = reinterpret_cast<DST_DTYPE*>(&output_buf);
#pragma unroll
          for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; ++j) {
            float val = static_cast<float>(input_primary_vec[j]);
            float q_val = fminf(fmaxf(val * y_scale, dst_dtype_info::MIN), dst_dtype_info::MAX);
            output_buf_ptr[j] = DST_DTYPE(q_val);
          }
        }

        // Ordinary 128-bit vectorized store (STG.128); no inline asm.
        *reinterpret_cast<int4*>(output_q + offset_num_groups * GROUP_SIZE + lane_id * INPUT_PRIMARY_VEC_SIZE) =
            output_buf;
      });

  device::PDLTriggerSecondary<kUsePDL>();
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Blackwell 256-bit persistent path for dense 128-group FP8 column-major UE8M0 quantization:
// - True 32-byte LDG.256 loads via AlignedVector<packed_t<T>, 8> + assume_global
// - Packed 16-bit absmax reduction (8 lanes/group -> 4 groups/warp)
// - Coalesced 32-bit uint32 scale stores (1 store per warp instead of 4 competing byte stores)
// - Persistent grid-stride loop with fast_mod_div_u32_t (no 64-bit div, no 16K+ CTA overhead)
template <typename T, bool kUsePDL, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) per_token_group_quant_8bit_v2_sm100_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    uint32_t* __restrict__ output_s,
    const uint32_t total_groups,
    const uint32_t hidden_dim_num_groups,
    const device::math::fast_mod_div_u32_t hidden_groups_div,
    const uint32_t scale_hidden_stride) {
  using namespace device;
  using T2 = packed_t<T>;
  using InVec = AlignedVector<T2, 8>;  // 16 elements = 32 bytes (LDG.256)
  using OutVec = AlignedVector<fp8x2_storage_t, 8>;
  using dst_dtype_info = DtypeInfo<fp8_e4m3_t>;
  constexpr uint32_t kThreadsPerGroup = 8u;  // 128 / 16
  constexpr uint32_t kGroupsPerBlock = kBlockThreads / kThreadsPerGroup;

  PDLWaitPrimary<kUsePDL>();

  const T* in_ptr = assume_global(input);
  fp8_e4m3_t* out_q_ptr = assume_global(output_q);
  const uint32_t lane_in_warp = threadIdx.x & 31u;
  const uint32_t lane_id = lane_in_warp & 7u;
  const uint32_t subwarp_in_block = threadIdx.x >> 3;
  const uint32_t group_stride = gridDim.x * kGroupsPerBlock;
  const uint32_t total_aligned = ((total_groups + kGroupsPerBlock - 1u) / kGroupsPerBlock) * kGroupsPerBlock;

  for (uint32_t group_id = blockIdx.x * kGroupsPerBlock + subwarp_in_block; group_id < total_aligned;
       group_id += group_stride) {
    const bool valid = group_id < total_groups;
    uint32_t token_idx = 0u;
    uint32_t hidden_dim_group_idx = 0u;
    InVec primary;
    T2 amax2{};
    if (valid) {
      token_idx = group_id / hidden_groups_div;
      hidden_dim_group_idx = group_id - token_idx * hidden_dim_num_groups;
      const uint64_t vec_off = static_cast<uint64_t>(group_id) * 8ull + lane_id;
      primary.load(in_ptr, vec_off);
      const T2 a0 = math::max(math::abs(primary[0]), math::abs(primary[1]));
      const T2 a1 = math::max(math::abs(primary[2]), math::abs(primary[3]));
      const T2 a2 = math::max(math::abs(primary[4]), math::abs(primary[5]));
      const T2 a3 = math::max(math::abs(primary[6]), math::abs(primary[7]));
      amax2 = math::max(math::max(a0, a1), math::max(a2, a3));
    }

    const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kThreadsPerGroup>(amax2));
    const float local_absmax = fmaxf(LOCAL_ABSMAX_ABS, fmaxf(amax2_f.x, amax2_f.y));
    float y_scale, y_scale_inv;
    calculate_fp8_scales<true, dst_dtype_info>(local_absmax, y_scale, y_scale_inv);
    const uint32_t exp_byte = static_cast<uint32_t>(__float_as_uint(y_scale_inv) >> 23);

    if (valid) {
      const float2 y_scale_repeated = {y_scale, y_scale};
      OutVec out_buf;
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const auto inputx2 = cast<fp32x2_t>(primary[j]);
        float2 outputx2 = fmul2_rn(inputx2, y_scale_repeated);
        outputx2.x = fminf(fmaxf(outputx2.x, dst_dtype_info::MIN), dst_dtype_info::MAX);
        outputx2.y = fminf(fmaxf(outputx2.y, dst_dtype_info::MIN), dst_dtype_info::MAX);
        out_buf[j] = cvt_f32x2_to_fp8x2_e4m3(outputx2);
      }
      out_buf.store(out_q_ptr, static_cast<uint64_t>(group_id) * 8ull + lane_id);
    }

    // Because hidden_dim_num_groups % 4 == 0, all 4 groups in a warp belong to the same token
    // and form one complete packed uint32 scale word in output_s.
    const uint32_t b0 = __shfl_sync(0xffffffffu, exp_byte, 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, exp_byte, 8);
    const uint32_t b2 = __shfl_sync(0xffffffffu, exp_byte, 16);
    const uint32_t b3 = __shfl_sync(0xffffffffu, exp_byte, 24);
    if (valid && lane_in_warp == 0u) {
      const uint32_t hidden_idx_packed = hidden_dim_group_idx >> 2;
      output_s[static_cast<uint64_t>(hidden_idx_packed) * scale_hidden_stride + token_idx] =
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}
#endif

// ----------------------------------------------------------------------------
// Launcher (JIT). Shape-derived scalars are passed in from the Python wrapper;
// the flat FP32 power-of-two scale path validates its buffers before dispatch.
// Runtime combos (column_major / ue8m0 / silu / masked / group_size) are
// dispatched to the templated kernel; launch is PDL-aware via LaunchKernel.
// ----------------------------------------------------------------------------
template <typename S>
struct TypeTag {
  using type = S;
};

template <typename T, typename DST_DTYPE, bool kUsePDL>
struct PerTokenGroupQuant8bitV2Kernel {
  template <
      typename SCHEDULER,
      int GROUP_SIZE,
      int THREADS_PER_SUBWARP,
      bool IS_COLUMN_MAJOR,
      bool SCALE_UE8M0,
      bool FUSE_SILU_AND_MUL>
  static void launch(
      const DLDevice& device,
      dim3 grid,
      dim3 block,
      int subwarps_per_block,
      int hidden_dim_num_groups,
      int scale_expert_stride,
      int scale_hidden_stride,
      int num_tokens_per_expert,
      const void* input,
      void* output_q,
      void* output_s,
      const int32_t* masked_m) {
    using scale_packed_t = std::conditional_t<SCALE_UE8M0 && IS_COLUMN_MAJOR, uint32_t, float>;
    auto kernel = per_token_group_quant_8bit_v2_kernel<
        SCHEDULER,
        GROUP_SIZE,
        THREADS_PER_SUBWARP,
        T,
        DST_DTYPE,
        IS_COLUMN_MAJOR,
        SCALE_UE8M0,
        FUSE_SILU_AND_MUL,
        kUsePDL>;
    host::LaunchKernel(grid, block, device)
        .enable_pdl(kUsePDL)(
            kernel,
            static_cast<const T*>(input),
            static_cast<DST_DTYPE*>(output_q),
            static_cast<scale_packed_t*>(output_s),
            masked_m,
            subwarps_per_block,
            hidden_dim_num_groups,
            scale_expert_stride,
            scale_hidden_stride,
            num_tokens_per_expert);
  }

  template <int GROUP_SIZE>
  static void dispatch_bools(
      const DLDevice& device,
      bool is_column_major,
      bool scale_ue8m0,
      bool fuse_silu_and_mul,
      bool masked_layout,
      int num_local_experts,
      int hidden_dim_num_groups,
      int num_groups,
      int scale_expert_stride,
      int scale_hidden_stride,
      int num_tokens_per_expert,
      const void* input,
      void* output_q,
      void* output_s,
      const int32_t* masked_m) {
    constexpr int THREADS_PER_SUBWARP = GROUP_SIZE / 16;

    auto launch_with_config = [&](auto sched_tag, auto colmajor_tag, auto ue8m0_tag, auto silu_tag) {
      using SCHEDULER = typename decltype(sched_tag)::type;
      int subwarps_per_block;
      dim3 grid, block;
      SCHEDULER::compute_exec_config(
          THREADS_PER_SUBWARP, num_local_experts, hidden_dim_num_groups, num_groups, subwarps_per_block, grid, block);
      launch<
          SCHEDULER,
          GROUP_SIZE,
          THREADS_PER_SUBWARP,
          decltype(colmajor_tag)::value,
          decltype(ue8m0_tag)::value,
          decltype(silu_tag)::value>(
          device,
          grid,
          block,
          subwarps_per_block,
          hidden_dim_num_groups,
          scale_expert_stride,
          scale_hidden_stride,
          num_tokens_per_expert,
          input,
          output_q,
          output_s,
          masked_m);
    };

    if (masked_layout) {
      host::RuntimeCheck(is_column_major && scale_ue8m0, "masked v2 quantization requires column-major UE8M0 scales");
      if (fuse_silu_and_mul) {
        launch_with_config(TypeTag<MaskedLayoutScheduler>{}, std::true_type{}, std::true_type{}, std::true_type{});
      } else {
        launch_with_config(TypeTag<MaskedLayoutScheduler>{}, std::true_type{}, std::true_type{}, std::false_type{});
      }
      return;
    }

    auto launch_dense = [&](auto colmajor, auto ue8m0) {
      if (fuse_silu_and_mul) {
        launch_with_config(TypeTag<NaiveScheduler>{}, colmajor, ue8m0, std::true_type{});
      } else {
        launch_with_config(TypeTag<NaiveScheduler>{}, colmajor, ue8m0, std::false_type{});
      }
    };
    if (is_column_major) {
      if (scale_ue8m0) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
        if constexpr (
            GROUP_SIZE == 128 && (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) &&
            std::is_same_v<DST_DTYPE, fp8_e4m3_t>) {
          constexpr uint32_t kSm100Threads = 256u;
          constexpr uint32_t kSm100GroupsPerBlock = kSm100Threads / 8u;
          constexpr uint32_t kSm100MaxBlocks = 2368u;
          constexpr int kSm100MinGroups = 16384;
          const bool aligned_sm100 = ((reinterpret_cast<uintptr_t>(input) & 31u) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(output_q) & 15u) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(output_s) & 3u) == 0u);
          if (!fuse_silu_and_mul && num_local_experts == 1 && num_groups >= kSm100MinGroups &&
              hidden_dim_num_groups > 0 && (hidden_dim_num_groups & 3) == 0 && aligned_sm100) {
            const uint32_t total_g = static_cast<uint32_t>(num_groups);
            const uint32_t h_groups = static_cast<uint32_t>(hidden_dim_num_groups);
            uint32_t grid_blocks = host::div_ceil(total_g, kSm100GroupsPerBlock);
            if (grid_blocks > kSm100MaxBlocks) grid_blocks = kSm100MaxBlocks;
            const auto h_div = device::math::fast_mod_div_u32_t(h_groups);
            host::LaunchKernel(grid_blocks, kSm100Threads, device)
                .enable_pdl(kUsePDL)(
                    per_token_group_quant_8bit_v2_sm100_kernel<T, kUsePDL, kSm100Threads>,
                    static_cast<const T*>(input),
                    static_cast<fp8_e4m3_t*>(output_q),
                    static_cast<uint32_t*>(output_s),
                    total_g,
                    h_groups,
                    h_div,
                    static_cast<uint32_t>(scale_hidden_stride));
            return;
          }
        }
#endif
        launch_dense(std::true_type{}, std::true_type{});
      } else {
        launch_dense(std::true_type{}, std::false_type{});
      }
    } else {
      if (scale_ue8m0)
        launch_dense(std::false_type{}, std::true_type{});
      else
        launch_dense(std::false_type{}, std::false_type{});
    }
  }

  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output_q,
      tvm::ffi::TensorView output_s,
      tvm::ffi::TensorView masked_m,
      int64_t group_size,
      bool scale_ue8m0,
      bool fuse_silu_and_mul,
      bool masked_layout,
      int64_t num_groups,
      int64_t num_local_experts,
      bool is_column_major,
      int64_t hidden_dim_num_groups,
      int64_t num_tokens_per_expert,
      int64_t scale_expert_stride,
      int64_t scale_hidden_stride) {
    // Validate the BF16 group32 FP8 fallback used by the FP32-scale trait path.
    if (std::is_same_v<T, bf16_t> && std::is_same_v<DST_DTYPE, fp8_e4m3_t> && group_size == 32 && scale_ue8m0 &&
        !is_column_major && !fuse_silu_and_mul && !masked_layout && input.dim() == 2) {
      using namespace host;
      auto device = SymbolicDevice{};
      device.set_options<kDLGPU>();
      auto N = SymbolicSize{"num_tokens"};
      auto H = SymbolicSize{"hidden_size"};
      TensorMatcher({N, H}).with_dtype<T>().with_device(device).ensure_alignment(16).verify(input);
      TensorMatcher({N, H}).with_dtype<DST_DTYPE>().with_device(device).ensure_alignment(16).verify(output_q);
      CHECK_HOST(H.unwrap() % group_size == 0);
      TensorMatcher({N, H.unwrap() / group_size}).with_dtype<float>().with_device(device).verify(output_s);
    }
    const DLDevice dev = input.device();
    const void* in = input.data_ptr();
    void* oq = output_q.data_ptr();
    void* os = output_s.data_ptr();
    const int32_t* masked_ptr = masked_layout ? static_cast<const int32_t*>(masked_m.data_ptr()) : nullptr;

    auto dispatch_gs = [&](auto gs_tag) {
      constexpr int GS = decltype(gs_tag)::value;
      static_assert((GS / 16) * INPUT_PRIMARY_VEC_NUM_BYTES == GS * static_cast<int>(sizeof(T)));
      dispatch_bools<GS>(
          dev,
          is_column_major,
          scale_ue8m0,
          fuse_silu_and_mul,
          masked_layout,
          static_cast<int>(num_local_experts),
          static_cast<int>(hidden_dim_num_groups),
          static_cast<int>(num_groups),
          static_cast<int>(scale_expert_stride),
          static_cast<int>(scale_hidden_stride),
          static_cast<int>(num_tokens_per_expert),
          in,
          oq,
          os,
          masked_ptr);
    };
    switch (group_size) {
      case 16:
        dispatch_gs(std::integral_constant<int, 16>{});
        break;
      case 32:
        dispatch_gs(std::integral_constant<int, 32>{});
        break;
      case 64:
        dispatch_gs(std::integral_constant<int, 64>{});
        break;
      case 128:
        dispatch_gs(std::integral_constant<int, 128>{});
        break;
      default:
        host::Panic("Unsupported group_size ", group_size);
    }
  }
};

}  // namespace sglang
