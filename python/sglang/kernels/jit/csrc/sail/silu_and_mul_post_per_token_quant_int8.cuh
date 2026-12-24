#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>

namespace sglang {
namespace {

constexpr int kElemPerThread = 8;
constexpr float kInt8Max = 127.0f;
constexpr float kAbsmaxFloor = 1e-10f;

struct alignas(16) SiluMulInt8Params {
  const __nv_bfloat16* __restrict__ input;
  int8_t* __restrict__ output;
  float* __restrict__ output_scale;
  int32_t N;
  float swiglu_limit;
};

template <bool kApplySwigluLimit>
SGL_DEVICE float silu_mul_elem(float g, float u, float swiglu_limit) {
  if constexpr (kApplySwigluLimit) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
  }
  return (g * __ppu_sgmdf(g)) * u;
}

template <bool kApplySwigluLimit>
SGL_DEVICE float2 silu_mul_pair(uint32_t gate_bits, uint32_t up_bits, float swiglu_limit, float& local_absmax) {
  const auto g2 = *reinterpret_cast<const __nv_bfloat162*>(&gate_bits);
  const auto u2 = *reinterpret_cast<const __nv_bfloat162*>(&up_bits);
  const float p0 = silu_mul_elem<kApplySwigluLimit>(
      __bfloat162float(__low2bfloat16(g2)), __bfloat162float(__low2bfloat16(u2)), swiglu_limit);
  const float p1 = silu_mul_elem<kApplySwigluLimit>(
      __bfloat162float(__high2bfloat16(g2)), __bfloat162float(__high2bfloat16(u2)), swiglu_limit);
  local_absmax = fmaxf(local_absmax, fmaxf(fabsf(p0), fabsf(p1)));
  return make_float2(p0, p1);
}

template <bool kApplySwigluLimit>
SGL_DEVICE void compute_silu_mul_8(
    uint4 gate_pack, uint4 up_pack, float swiglu_limit, float4& prod_lo, float4& prod_hi, float& local_absmax) {
  const float2 p01 = silu_mul_pair<kApplySwigluLimit>(gate_pack.x, up_pack.x, swiglu_limit, local_absmax);
  const float2 p23 = silu_mul_pair<kApplySwigluLimit>(gate_pack.y, up_pack.y, swiglu_limit, local_absmax);
  const float2 p45 = silu_mul_pair<kApplySwigluLimit>(gate_pack.z, up_pack.z, swiglu_limit, local_absmax);
  const float2 p67 = silu_mul_pair<kApplySwigluLimit>(gate_pack.w, up_pack.w, swiglu_limit, local_absmax);
  prod_lo = make_float4(p01.x, p01.y, p23.x, p23.y);
  prod_hi = make_float4(p45.x, p45.y, p67.x, p67.y);
}

SGL_DEVICE uint32_t pack_int8x4_rne(float4 v, float inv_scale) {
  const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(v.x * inv_scale));
  const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(v.y * inv_scale));
  const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(v.z * inv_scale));
  const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(v.w * inv_scale));
  return __byte_perm(__byte_perm(q0, q1, 0x0040), __byte_perm(q2, q3, 0x0040), 0x5410);
}

template <int kBlockThreads, bool kApplySwigluLimit, bool kSingleRound>
__global__ __launch_bounds__(kBlockThreads) void silu_and_mul_post_per_token_quant_int8_kernel(
    const SiluMulInt8Params __grid_constant__ params) {
  static_assert(kBlockThreads % device::kWarpThreads == 0);
  constexpr int kNumWarps = kBlockThreads / device::kWarpThreads;

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  const __nv_bfloat16* in_row = params.input + static_cast<size_t>(token_id) * 2 * params.N;
  int8_t* out_row = params.output + static_cast<size_t>(token_id) * params.N;

  __shared__ float smem_warp_max[kNumWarps];
  extern __shared__ __align__(16) float4 smem_f4[];

  const uint32_t n_vec = static_cast<uint32_t>(params.N / kElemPerThread);
  float local_absmax = 0.0f;
  float4 single_lo{};
  float4 single_hi{};

  if constexpr (kSingleRound) {
    if (tid < n_vec) {
      const uint32_t elem_off = tid * kElemPerThread;
      const uint4 gate_pack = *reinterpret_cast<const uint4*>(in_row + elem_off);
      const uint4 up_pack = *reinterpret_cast<const uint4*>(in_row + params.N + elem_off);
      compute_silu_mul_8<kApplySwigluLimit>(
          gate_pack, up_pack, params.swiglu_limit, single_lo, single_hi, local_absmax);
    }
  } else {
    // Stage warp-coalesced float4 halves in shared memory so 32 lanes stride
    // by 16B across all 32 banks and alternate across 128B groups on ZW810E.
    for (uint32_t v = tid, r = 0; v < n_vec; v += kBlockThreads, ++r) {
      const uint32_t elem_off = v * kElemPerThread;
      const uint4 gate_pack = *reinterpret_cast<const uint4*>(in_row + elem_off);
      const uint4 up_pack = *reinterpret_cast<const uint4*>(in_row + params.N + elem_off);
      float4 lo, hi;
      compute_silu_mul_8<kApplySwigluLimit>(gate_pack, up_pack, params.swiglu_limit, lo, hi, local_absmax);
      smem_f4[(2 * r) * kBlockThreads + tid] = lo;
      smem_f4[(2 * r + 1) * kBlockThreads + tid] = hi;
    }
  }

  device::cta::reduce_max(local_absmax, smem_warp_max, 0.0f);
  __syncthreads();
  const float absmax = fmaxf(smem_warp_max[0], kAbsmaxFloor);
  const float inv_scale = __fdiv_rn(kInt8Max, absmax);
  if (tid == 0) params.output_scale[token_id] = __fdiv_rn(absmax, kInt8Max);

  if constexpr (kSingleRound) {
    if (tid < n_vec) {
      const uint32_t elem_off = tid * kElemPerThread;
      *reinterpret_cast<uint2*>(out_row + elem_off) =
          make_uint2(pack_int8x4_rne(single_lo, inv_scale), pack_int8x4_rne(single_hi, inv_scale));
    }
  } else {
    for (uint32_t v = tid, r = 0; v < n_vec; v += kBlockThreads, ++r) {
      const uint32_t elem_off = v * kElemPerThread;
      const float4 lo = smem_f4[(2 * r) * kBlockThreads + tid];
      const float4 hi = smem_f4[(2 * r + 1) * kBlockThreads + tid];
      *reinterpret_cast<uint2*>(out_row + elem_off) =
          make_uint2(pack_int8x4_rne(lo, inv_scale), pack_int8x4_rne(hi, inv_scale));
    }
  }
}

/**
 * \brief SAIL 2D fused SwiGLU and dynamic per-token RNE INT8 quantization.
 *
 * Covers contiguous BF16 inputs of shape `(M, 2H)` with `0 < H <= 24576` and
 * `H % 8 == 0` on SAIL PPUs (`__ppu_sgmdf`).
 *
 * \tparam kBlockThreads     Threads per CTA (multiple of 32; 256 when `!kSingleRound`).
 * \tparam kApplySwigluLimit Clamp `gate <= limit` and `|up| <= limit` in FP32 when true.
 * \tparam kSingleRound      Keep products in registers for `H <= 8 * kBlockThreads` when true;
 *                           otherwise stage warp-coalesced `float4` rounds in dynamic shared memory.
 */
template <int kBlockThreads, bool kApplySwigluLimit, bool kSingleRound>
struct SiluMulInt8TP {
  static_assert(kBlockThreads % device::kWarpThreads == 0);
  static_assert(kSingleRound || kBlockThreads == 256, "Multi-round shared-memory budget assumes 256 threads per CTA");
  static constexpr int32_t kMaxSmemRounds = 12;             // 96 KiB dynamic shared memory (H <= 24576)
  static constexpr size_t kPpuSmemBytesPerCu = 256 * 1024;  // 256 KiB shared memory per CU on ZW810E and M890P
  static constexpr int32_t kMaxSmemN = kMaxSmemRounds * kBlockThreads * kElemPerThread;
  static constexpr size_t kMaxSmemBytes = static_cast<size_t>(2 * kMaxSmemRounds * kBlockThreads) * sizeof(float4);
  static_assert(
      kSingleRound || kMaxSmemBytes + (kBlockThreads / device::kWarpThreads) * sizeof(float) <= kPpuSmemBytesPerCu,
      "Combined dynamic and static shared memory must fit within PPU per-CU shared memory capacity");

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView output_scale,
      double swiglu_limit) {
    using namespace host;

    auto tokens = SymbolicSize{"tokens"};
    auto device_sym = SymbolicDevice{};
    TensorMatcher({tokens, -1})  //
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device_sym)
        .ensure_alignment(16)
        .verify(input);

    const int64_t m64 = tokens.unwrap();
    const int64_t two_n64 = input.size(1);
    CHECK_HOST(two_n64 > 0 && two_n64 % (2 * kElemPerThread) == 0)
        << "two_N must be positive and divisible by " << (2 * kElemPerThread) << ", got " << two_n64;
    CHECK_HOST(m64 <= std::numeric_limits<int32_t>::max()) << "tokens exceeds int32_t: " << m64;
    CHECK_HOST(two_n64 / 2 <= std::numeric_limits<int32_t>::max()) << "N exceeds int32_t";

    const int32_t M = static_cast<int32_t>(m64);
    const int32_t N = static_cast<int32_t>(two_n64 / 2);
    if constexpr (kSingleRound) {
      CHECK_HOST(N <= kBlockThreads * kElemPerThread)
          << "Single-round specialization requires N <= " << (kBlockThreads * kElemPerThread) << ", got " << N;
    } else {
      CHECK_HOST(N <= kMaxSmemN) << "N exceeds maximum shared-memory cached width " << kMaxSmemN << ", got " << N;
    }

    TensorMatcher({tokens, N})  //
        .with_dtype<int8_t>()
        .with_device<kDLCUDA>(device_sym)
        .ensure_alignment(8)
        .verify(output);
    TensorMatcher({tokens, 1})  //
        .with_dtype<float>()
        .with_device<kDLCUDA>(device_sym)
        .verify(output_scale);

    if (M == 0) return;

    constexpr auto kKernel =
        silu_and_mul_post_per_token_quant_int8_kernel<kBlockThreads, kApplySwigluLimit, kSingleRound>;
    const auto dev = device_sym.unwrap();
    size_t smem_bytes = 0;
    if constexpr (!kSingleRound) {
      const int32_t n_rounds = div_ceil(N / kElemPerThread, kBlockThreads);
      smem_bytes = static_cast<size_t>(2 * n_rounds * kBlockThreads) * sizeof(float4);
      runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kMaxSmemBytes);
    }

    const SiluMulInt8Params params = {
        .input = static_cast<const __nv_bfloat16*>(input.data_ptr()),
        .output = static_cast<int8_t*>(output.data_ptr()),
        .output_scale = static_cast<float*>(output_scale.data_ptr()),
        .N = N,
        .swiglu_limit = static_cast<float>(swiglu_limit),
    };

    LaunchKernel(dim3(static_cast<uint32_t>(M)), kBlockThreads, dev, smem_bytes)(kKernel, params);
  }
};

}  // namespace
}  // namespace sglang
