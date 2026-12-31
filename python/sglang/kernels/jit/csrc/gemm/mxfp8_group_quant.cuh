#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::mxfp8_group_quant::ptx {

/// \brief `div.full.f32`: the instruction Triton lowers an fp32 `/` to. Using it
/// here keeps the scale bit-identical to `triton_kernels.downcast_to_mxfp`.
SGL_DEVICE float div_full_f32(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

/// \brief Exact `1.0f / __uint_as_float(exp << 23)` without a floating-point divide.
SGL_DEVICE float inv_pow2_from_exp(uint32_t exp) {
  if (exp == 0u || exp == 255u) return 0.0f;
  if (exp == 254u) return __uint_as_float(0x00400000u);  // 2^-127 subnormal
  return __uint_as_float((254u - exp) << 23);
}

}  // namespace device::mxfp8_group_quant::ptx

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Blackwell 256-bit persistent path: 32 B LDG.256 loads (16 bf16/fp16 or 8 fp32 per thread),
// 16 B / 8 B coalesced fp8 stores, exact exponent reciprocal (1 div.full.f32 instead of 2),
// and optional 32-bit packed scale stores (4 blocks per uint32).
template <typename T, bool kUsePDL, bool kPackScale32, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads) mxfp8_group_quant_v32_kernel(
    const T* __restrict__ x, fp8_e4m3_t* __restrict__ q, uint8_t* __restrict__ scale, uint64_t num_vecs) {
  using namespace device;
  namespace ptx = device::mxfp8_group_quant::ptx;

  constexpr uint32_t kBlockElems = 32;
  constexpr uint32_t kVecElems = 32 / sizeof(T);
  constexpr uint32_t kThreadsPerBlock = kBlockElems / kVecElems;  // 2 (bf16/fp16) or 4 (fp32)
  constexpr uint32_t kPackLanes = kThreadsPerBlock * 4u;          // 8 (bf16/fp16) or 16 (fp32)
  static_assert(kVecElems % 2 == 0 && kPackLanes <= kWarpThreads);

  using OutVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  PDLWaitPrimary<kUsePDL>();

  const T* x_ptr = assume_global(x);
  fp8_e4m3_t* q_ptr = assume_global(q);
  const uint32_t base_lane = (threadIdx.x & 31u) & ~(kPackLanes - 1u);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
  const uint64_t total_aligned = ((num_vecs + kBlockThreads - 1ull) / kBlockThreads) * kBlockThreads;

  for (uint64_t vec_id = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; vec_id < total_aligned;
       vec_id += stride) {
    const bool valid = vec_id < num_vecs;
    uint32_t exp = 0u;
    if constexpr (sizeof(T) == 2) {
      using T2 = packed_t<T>;
      using InVec2 = AlignedVector<T2, kVecElems / 2>;  // 32 bytes (LDG.256)
      InVec2 in;
      if (valid) {
        in.load(x_ptr, vec_id);
      } else {
        in.fill(T2{});
      }
      const T2 a0 = math::max(math::abs(in[0]), math::abs(in[1]));
      const T2 a1 = math::max(math::abs(in[2]), math::abs(in[3]));
      const T2 a2 = math::max(math::abs(in[4]), math::abs(in[5]));
      const T2 a3 = math::max(math::abs(in[6]), math::abs(in[7]));
      const T2 amax2 = math::max(math::max(a0, a1), math::max(a2, a3));
      const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kThreadsPerBlock>(amax2));
      const float amax = fmaxf(amax2_f.x, amax2_f.y);
      const float dequant = ptx::div_full_f32(amax, 448.0f);
      const uint32_t scale_bits = (__float_as_uint(dequant) + 0x007FFFFFu) & 0x7F800000u;
      exp = scale_bits >> 23;
      const float quant_scale = ptx::inv_pow2_from_exp(exp);
      if (valid) {
        OutVec out;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const auto vf = cast<fp32x2_t>(in[j]);
          out[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
        }
        out.store(q_ptr, vec_id);
      }
    } else {
      using InVec2 = AlignedVector<fp32x2_t, kVecElems / 2>;  // 32 bytes (LDG.256)
      InVec2 in;
      float local_max = 0.0f;
      if (valid) {
        in.load(x_ptr, vec_id);
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          local_max = fmaxf(local_max, fmaxf(fabsf(in[j].x), fabsf(in[j].y)));
        }
      }
      const float amax = warp::reduce_max<kThreadsPerBlock>(local_max);
      const float dequant = ptx::div_full_f32(amax, 448.0f);
      const uint32_t scale_bits = (__float_as_uint(dequant) + 0x007FFFFFu) & 0x7F800000u;
      exp = scale_bits >> 23;
      const float quant_scale = ptx::inv_pow2_from_exp(exp);
      if (valid) {
        OutVec out;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          out[j] = fp8x2_e4m3_t{fp32x2_t{in[j].x * quant_scale, in[j].y * quant_scale}};
        }
        out.store(q_ptr, vec_id);
      }
    }

    if constexpr (kPackScale32) {
      const uint32_t s0 = __shfl_sync(0xffffffffu, exp, base_lane);
      const uint32_t s1 = __shfl_sync(0xffffffffu, exp, base_lane + kThreadsPerBlock);
      const uint32_t s2 = __shfl_sync(0xffffffffu, exp, base_lane + 2u * kThreadsPerBlock);
      const uint32_t s3 = __shfl_sync(0xffffffffu, exp, base_lane + 3u * kThreadsPerBlock);
      if (valid && (vec_id & (kPackLanes - 1u)) == 0u) {
        reinterpret_cast<uint32_t*>(scale)[vec_id / kPackLanes] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      }
    } else {
      if (valid && (vec_id & (kThreadsPerBlock - 1u)) == 0u) {
        scale[vec_id / kThreadsPerBlock] = static_cast<uint8_t>(exp);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}
#endif

/**
 * \brief MXFP8 (OCP 1x32 block, E8M0 scale) quantization of a row-major tensor.
 *
 * Each 32-element block along the last dim gets the scale
 * 2^ceil(log2(amax / 448)) (ROUND_UP: the block amax never clips) and its values
 * become e4m3 = rn_satfinite(x / scale). Because the input is contiguous and the
 * last dim is a multiple of 32, blocks are consecutive 32-element chunks of the
 * flat buffer, so the kernel walks it as 1-D: one thread owns one 16-byte vector,
 * `kThreadsPerBlock` adjacent lanes own one block.
 *
 * \tparam T       Input type: fp32_t | fp16_t | bf16_t
 * \tparam kUsePDL Whether to emit the PDL wait/trigger pair
 */
template <typename T, bool kUsePDL>
__global__ void mxfp8_group_quant_kernel(
    const T* __restrict__ x, fp8_e4m3_t* __restrict__ q, uint8_t* __restrict__ scale, uint64_t num_vecs) {
  using namespace device;
  namespace ptx = device::mxfp8_group_quant::ptx;

  constexpr uint32_t kBlockElems = 32;
  constexpr uint32_t kVecElems = 16 / sizeof(T);
  constexpr uint32_t kThreadsPerBlock = kBlockElems / kVecElems;
  static_assert(kVecElems % 2 == 0 && kThreadsPerBlock <= kWarpThreads);
  using InVec = AlignedVector<T, kVecElems>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  const uint64_t vec_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  // num_vecs is a multiple of kThreadsPerBlock and blockDim.x a multiple of 32,
  // so a block's lanes are all in range or all out; out-of-range lanes still join
  // the shuffle below instead of exiting early.
  const bool valid = vec_id < num_vecs;

  PDLWaitPrimary<kUsePDL>();

  float vals[kVecElems];
  float local_max = 0.0f;
  if (valid) {
    InVec in;
    in.load(x, vec_id);
#pragma unroll
    for (uint32_t i = 0; i < kVecElems; ++i) {
      vals[i] = static_cast<float>(in[i]);
      local_max = fmaxf(local_max, fabsf(vals[i]));
    }
  }
  const float amax = warp::reduce_max<kThreadsPerBlock>(local_max);

  // Round the dequant scale up to a power of two: adding 0x007FFFFF carries into
  // the exponent unless the mantissa is already zero.
  const float dequant = ptx::div_full_f32(amax, 448.0f);
  const uint32_t scale_bits = (__float_as_uint(dequant) + 0x007FFFFFu) & 0x7F800000u;
  const float dequant_rounded = __uint_as_float(scale_bits);
  const float quant_scale = dequant_rounded == 0.0f ? 0.0f : ptx::div_full_f32(1.0f, dequant_rounded);

  if (valid) {
    OutVec out;
#pragma unroll
    for (uint32_t i = 0; i < kVecElems / 2; ++i) {
      out[i] = fp8x2_e4m3_t{fp32x2_t{vals[2 * i] * quant_scale, vals[2 * i + 1] * quant_scale}};
    }
    out.store(q, vec_id);
    if (vec_id % kThreadsPerBlock == 0) {
      scale[vec_id / kThreadsPerBlock] = static_cast<uint8_t>(scale_bits >> 23);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Validate and launch `mxfp8_group_quant_kernel`.
 *
 * \param x     [M, K] contiguous input, K % 32 == 0
 * \param q     [M, K] float8_e4m3fn output
 * \param scale [M, K / 32] uint8 output (biased E8M0 exponents, row-major)
 */
template <typename T, bool kUsePDL>
void mxfp8_group_quant(tvm::ffi::TensorView x, tvm::ffi::TensorView q, tvm::ffi::TensorView scale) {
  using namespace host;

  auto M = SymbolicSize{"num_rows"};
  auto K = SymbolicSize{"hidden"};
  auto KB = SymbolicSize{"num_blocks"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K})  //
      .with_dtype<T>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x);
  TensorMatcher({M, K})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .verify(q);
  TensorMatcher({M, KB})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(scale);

  const int64_t num_rows = M.unwrap();
  const int64_t hidden = K.unwrap();
  CHECK_HOST(hidden % 32 == 0) << "mxfp8_group_quant: hidden " << hidden << " is not a multiple of 32";
  CHECK_HOST(KB.unwrap() == hidden / 32) << "mxfp8_group_quant: scale has " << KB.unwrap() << " columns, expected "
                                         << hidden / 32;

  const uint64_t num_vecs = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(hidden) / (16 / sizeof(T));
  if (num_vecs == 0) return;

#if SGL_ARCH_BLACKWELL_OR_GREATER
  {
    constexpr uint32_t kV32BlockSize = 256u;
    constexpr uint32_t kV32MaxBlocks = 2368u;
    constexpr size_t kOutAlign = (sizeof(T) == 2) ? 16u : 8u;
    const bool aligned_v32 = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(q.data_ptr()) & (kOutAlign - 1u)) == 0u);
    if (aligned_v32) {
      const uint64_t num_vecs_v32 = num_vecs >> 1;
      const uint64_t total_blocks = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(hidden / 32);
      uint64_t grid_v32 = div_ceil(num_vecs_v32, static_cast<uint64_t>(kV32BlockSize));
      if (grid_v32 > kV32MaxBlocks) grid_v32 = kV32MaxBlocks;
      const bool pack_scale32 =
          ((total_blocks & 3ull) == 0ull) && ((reinterpret_cast<uintptr_t>(scale.data_ptr()) & 3u) == 0u);
      auto k = pack_scale32 ? mxfp8_group_quant_v32_kernel<T, kUsePDL, true, kV32BlockSize>
                            : mxfp8_group_quant_v32_kernel<T, kUsePDL, false, kV32BlockSize>;
      LaunchKernel(static_cast<uint32_t>(grid_v32), kV32BlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(
              k,
              static_cast<const T*>(x.data_ptr()),
              static_cast<fp8_e4m3_t*>(q.data_ptr()),
              static_cast<uint8_t*>(scale.data_ptr()),
              num_vecs_v32);
      return;
    }
  }
#endif

  constexpr uint32_t kBlockSize = 256;
  const uint64_t grid = div_ceil(num_vecs, static_cast<uint64_t>(kBlockSize));
  CHECK_HOST(grid <= 0x7FFFFFFFull) << "mxfp8_group_quant: input too large (" << num_vecs << " vectors)";

  LaunchKernel(static_cast<uint32_t>(grid), kBlockSize, device.unwrap())
      .enable_pdl(kUsePDL)(
          mxfp8_group_quant_kernel<T, kUsePDL>,
          static_cast<const T*>(x.data_ptr()),
          static_cast<fp8_e4m3_t*>(q.data_ptr()),
          static_cast<uint8_t*>(scale.data_ptr()),
          num_vecs);
}

}  // namespace sglang
