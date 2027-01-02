// Blackwell SM100+ native PTX paged KV cache dequantization for DeepSeek-V4 / V4.1:
//   - V41_FP4 / V41_FP4_NEW: 512 E2M1 + 32 E4M3 scales -> BF16 via cvt.rn.f16x2.e2m1x2 + mul.rn.f32x2 + STG.256
//   - V4:                    448 E4M3 + 7 UE8M0 scales + 64 BF16 RoPE -> BF16 (or fused FP8 requant + pad zero-fill)
// Bit-exact with the Triton / PyTorch references across all 256 byte codes (including -0.0 and NaN).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace deepseek_v4::dequant_kv {

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarpsPerBlock = kThreads / 32;  // 8 tokens per CTA (1 warp per 512-dim token)
constexpr int32_t kDimTotal = 512;
constexpr int32_t kV4DimNope = 448;
constexpr int32_t kV4DimRope = 64;
constexpr int32_t kV4NopeRopeBytes = kV4DimNope + kV4DimRope * 2;  // 576
constexpr int32_t kV4PaddedScaleBytes = 8;

#if SGL_ARCH_BLACKWELL_OR_GREATER

// Exact V4 UE8M0 byte -> fp32 scale matching dequantize_k_cache_paged_ref and Triton tl.exp2:
// byte 0 flushes subnormal (< 2^-126) to +0.0f, byte 255 maps to +inf, and 1..254 map to 2^(u8 - 127).
SGL_DEVICE float ue8m0_v4_to_fp32(uint32_t u8) {
  return __uint_as_float(u8 << 23);
}

SGL_DEVICE fp32x2_t e4m3_byte_to_fp32x2(uint32_t u8) {
  const uint16_t pair = static_cast<uint16_t>(u8 | (u8 << 8));
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

SGL_DEVICE void store_bf16x16(bf16_t* dst, const device::AlignedVector<bf16x2_t, 8>& vec, bool aligned32) {
  if (aligned32) {
    vec.store(dst, 0);
  } else {
    const uint4* src = reinterpret_cast<const uint4*>(vec.data());
    *reinterpret_cast<uint4*>(dst) = src[0];
    *reinterpret_cast<uint4*>(dst + 8) = src[1];
  }
}

SGL_DEVICE void dequant_e4m3x8_to_bf16x8(uint32_t packed4_lo, uint32_t packed4_hi, fp32x2_t s2, bf16x2_t* out4) {
  uint32_t h0, h1, h2, h3;
  asm("{\n"
      ".reg .b16 p0, p1, p2, p3;\n"
      "mov.b32 {p0, p1}, %4;\n"
      "mov.b32 {p2, p3}, %5;\n"
      "cvt.rn.f16x2.e4m3x2 %0, p0;\n"
      "cvt.rn.f16x2.e4m3x2 %1, p1;\n"
      "cvt.rn.f16x2.e4m3x2 %2, p2;\n"
      "cvt.rn.f16x2.e4m3x2 %3, p3;\n"
      "}"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed4_lo), "r"(packed4_hi));
  out4[0] = device::cast<bf16x2_t>(device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h0)), s2));
  out4[1] = device::cast<bf16x2_t>(device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h1)), s2));
  out4[2] = device::cast<bf16x2_t>(device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h2)), s2));
  out4[3] = device::cast<bf16x2_t>(device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h3)), s2));
}

SGL_DEVICE uint2 dequant_e4m3x8_to_e4m3x8(uint32_t packed4_lo, uint32_t packed4_hi, fp32x2_t s2) {
  uint32_t h0, h1, h2, h3;
  asm("{\n"
      ".reg .b16 p0, p1, p2, p3;\n"
      "mov.b32 {p0, p1}, %4;\n"
      "mov.b32 {p2, p3}, %5;\n"
      "cvt.rn.f16x2.e4m3x2 %0, p0;\n"
      "cvt.rn.f16x2.e4m3x2 %1, p1;\n"
      "cvt.rn.f16x2.e4m3x2 %2, p2;\n"
      "cvt.rn.f16x2.e4m3x2 %3, p3;\n"
      "}"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed4_lo), "r"(packed4_hi));
  const fp32x2_t f0 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h0)), s2);
  const fp32x2_t f1 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h1)), s2);
  const fp32x2_t f2 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h2)), s2);
  const fp32x2_t f3 = device::math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h3)), s2);
  const uint32_t e0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e2 = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
  const uint32_t e3 = __nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3);
  return make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
}

// -----------------------------------------------------------------------------
// 1. V41_FP4 / V41_FP4_NEW: 1 warp = 1 token (32 lanes x 16 elems = 512 elems)
//    Each lane owns one 16-element E2M1 block (8B packed + 1B E4M3 scale -> 32B BF16).
// -----------------------------------------------------------------------------
template <typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void dequant_v41_fp4_kernel(
    bf16_t* __restrict__ out,
    const uint8_t* __restrict__ cache,
    const LocT* __restrict__ page_table,
    int64_t num_tokens,
    int64_t out_stride,
    int64_t bytes_per_page,
    int32_t page_size,
    int64_t data_stride,
    int64_t scale_base,
    int64_t scale_stride) {
  using namespace device;
  using out32_t = AlignedVector<bf16x2_t, 8>;

  PDLWaitPrimary<kUsePDL>();
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (tok >= num_tokens) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const bool out_aligned32 =
      ((reinterpret_cast<uintptr_t>(out) | (static_cast<uintptr_t>(out_stride) * 2u)) & 31u) == 0u;
  const int64_t loc = static_cast<int64_t>(page_table[tok]);
  const int64_t page_idx = loc / page_size;
  const int64_t in_page = loc % page_size;
  const int64_t page_base = page_idx * bytes_per_page;
  const uint8_t* data_ptr = cache + page_base + in_page * data_stride + lane * 8;
  const uint8_t* scale_ptr = cache + page_base + scale_base + in_page * scale_stride;

  const uint2 pk = *reinterpret_cast<const uint2*>(data_ptr);
  const fp32x2_t s2 = e4m3_byte_to_fp32x2(scale_ptr[lane]);

  uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "mov.b32 {b0, b1, b2, b3}, %8;\n"
      "mov.b32 {b4, b5, b6, b7}, %9;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "cvt.rn.f16x2.e2m1x2 %4, b4;\n"
      "cvt.rn.f16x2.e2m1x2 %5, b5;\n"
      "cvt.rn.f16x2.e2m1x2 %6, b6;\n"
      "cvt.rn.f16x2.e2m1x2 %7, b7;\n"
      "}"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3), "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7)
      : "r"(pk.x), "r"(pk.y));

  out32_t res;
  res[0] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h0)), s2));
  res[1] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h1)), s2));
  res[2] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h2)), s2));
  res[3] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h3)), s2));
  res[4] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h4)), s2));
  res[5] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h5)), s2));
  res[6] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h6)), s2));
  res[7] = cast<bf16x2_t>(math::mul_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h7)), s2));
  store_bf16x16(out + tok * out_stride + lane * 16, res, out_aligned32);
  PDLTriggerSecondary<kUsePDL>();
}

// -----------------------------------------------------------------------------
// 2. V4: 1 warp = 1 token (lanes 0..27: 448 FP8 NoPE + 7 UE8M0 scales; lanes 28..31: 64 BF16 RoPE)
// -----------------------------------------------------------------------------
template <typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void dequant_v4_kernel(
    bf16_t* __restrict__ out,
    const uint8_t* __restrict__ cache,
    const LocT* __restrict__ page_table,
    int64_t num_tokens,
    int64_t out_stride,
    int64_t bytes_per_page,
    int32_t page_size) {
  using namespace device;
  using out32_t = AlignedVector<bf16x2_t, 8>;

  PDLWaitPrimary<kUsePDL>();
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (tok >= num_tokens) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const bool out_aligned32 =
      ((reinterpret_cast<uintptr_t>(out) | (static_cast<uintptr_t>(out_stride) * 2u)) & 31u) == 0u;
  const int64_t loc = static_cast<int64_t>(page_table[tok]);
  const int64_t page_idx = loc / page_size;
  const int64_t in_page = loc % page_size;
  const int64_t page_base = page_idx * bytes_per_page;
  const int64_t token_data_base = page_base + in_page * kV4NopeRopeBytes;

  if (lane < 28) {
    const uint4 pk = *reinterpret_cast<const uint4*>(cache + token_data_base + lane * 16);
    const int64_t scale_base =
        page_base + static_cast<int64_t>(page_size) * kV4NopeRopeBytes + in_page * kV4PaddedScaleBytes;
    const float s = ue8m0_v4_to_fp32(cache[scale_base + (lane >> 2)]);
    const fp32x2_t s2{s, s};
    out32_t res;
    dequant_e4m3x8_to_bf16x8(pk.x, pk.y, s2, &res[0]);
    dequant_e4m3x8_to_bf16x8(pk.z, pk.w, s2, &res[4]);
    store_bf16x16(out + tok * out_stride + lane * 16, res, out_aligned32);
  } else {
    const int32_t r_lane = lane - 28;  // 0..3 -> 16 bf16 (32B) each = 64 bf16 RoPE
    out32_t rope;
    rope.load(cache + token_data_base + kV4DimNope + r_lane * 32, 0);
    store_bf16x16(out + tok * out_stride + kV4DimNope + r_lane * 16, rope, out_aligned32);
  }
  PDLTriggerSecondary<kUsePDL>();
}

// -----------------------------------------------------------------------------
// 4. V4 Fused Gather + Dequant + FP8 Requant + Trailing Pad Zero-Fill
//    Replaces 1-CTA/token Triton kernel + separate out[num_tokens:].zero_() launch!
// -----------------------------------------------------------------------------
template <typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void gather_dequant_requant_v4_kernel(
    uint8_t* __restrict__ out,
    const uint8_t* __restrict__ cache,
    const LocT* __restrict__ page_table,
    int64_t num_tokens,
    int64_t total_rows,
    int64_t out_stride,
    int64_t bytes_per_page,
    int32_t page_size) {
  using namespace device;

  PDLWaitPrimary<kUsePDL>();
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (tok >= total_rows) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  uint8_t* dst = out + tok * out_stride + lane * 16;
  if (tok >= num_tokens) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int64_t loc = static_cast<int64_t>(page_table[tok]);
  const int64_t page_idx = loc / page_size;
  const int64_t in_page = loc % page_size;
  const int64_t page_base = page_idx * bytes_per_page;
  const int64_t token_data_base = page_base + in_page * kV4NopeRopeBytes;

  if (lane < 28) {
    const uint4 pk = *reinterpret_cast<const uint4*>(cache + token_data_base + lane * 16);
    const int64_t scale_base =
        page_base + static_cast<int64_t>(page_size) * kV4NopeRopeBytes + in_page * kV4PaddedScaleBytes;
    const float s = ue8m0_v4_to_fp32(cache[scale_base + (lane >> 2)]);
    const fp32x2_t s2{s, s};
    const uint2 lo = dequant_e4m3x8_to_e4m3x8(pk.x, pk.y, s2);
    const uint2 hi = dequant_e4m3x8_to_e4m3x8(pk.z, pk.w, s2);
    *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
  } else {
    const int32_t r_lane = lane - 28;
    AlignedVector<bf16x2_t, 8> rope;
    rope.load(cache + token_data_base + kV4DimNope + r_lane * 32, 0);
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t e0 = __nv_cvt_float2_to_fp8x2(__bfloat1622float2(rope[2 * i]), __NV_SATFINITE, __NV_E4M3);
      const uint32_t e1 = __nv_cvt_float2_to_fp8x2(__bfloat1622float2(rope[2 * i + 1]), __NV_SATFINITE, __NV_E4M3);
      w[i] = e0 | (e1 << 16);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  PDLTriggerSecondary<kUsePDL>();
}

#endif  // SGL_ARCH_BLACKWELL_OR_GREATER

}  // namespace

template <bool kUsePDL>
struct DequantKCacheDsv4Kernel {
  static void dequant_v41_fp4(
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView cache,
      const tvm::ffi::TensorView page_table,
      const int64_t page_size,
      const int64_t data_stride,
      const int64_t scale_base,
      const int64_t scale_stride) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    using namespace host;
    auto T = SymbolicSize{"tokens"};
    auto P = SymbolicSize{"pages"};
    auto BPP = SymbolicSize{"bytes_per_page"};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T, kDimTotal}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({P, BPP}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(cache);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(loc_dtype).with_device<kDLCUDA>(device).verify(page_table);

    const int64_t num_tokens = T.unwrap();
    if (num_tokens == 0) return;
    CHECK_HOST(page_size > 0);
    const uint32_t grid = static_cast<uint32_t>(div_ceil(num_tokens, int64_t{kWarpsPerBlock}));
    if (loc_dtype.is_type<int32_t>()) {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              dequant_v41_fp4_kernel<int32_t, kUsePDL>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int32_t*>(page_table.data_ptr()),
              num_tokens,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size),
              data_stride,
              scale_base,
              scale_stride);
    } else {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              dequant_v41_fp4_kernel<int64_t, kUsePDL>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int64_t*>(page_table.data_ptr()),
              num_tokens,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size),
              data_stride,
              scale_base,
              scale_stride);
    }
#else
    (void)out;
    (void)cache;
    (void)page_table;
    (void)page_size;
    (void)data_stride;
    (void)scale_base;
    (void)scale_stride;
    CHECK_HOST(false) << "dequant_v41_fp4 requires SM100+ with CUDA >= 12.9";
#endif
  }

  static void dequant_v4(
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView cache,
      const tvm::ffi::TensorView page_table,
      const int64_t page_size) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    using namespace host;
    auto T = SymbolicSize{"tokens"};
    auto P = SymbolicSize{"pages"};
    auto BPP = SymbolicSize{"bytes_per_page"};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T, kDimTotal}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({P, BPP}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(cache);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(loc_dtype).with_device<kDLCUDA>(device).verify(page_table);

    const int64_t num_tokens = T.unwrap();
    if (num_tokens == 0) return;
    CHECK_HOST(page_size > 0);
    const uint32_t grid = static_cast<uint32_t>(div_ceil(num_tokens, int64_t{kWarpsPerBlock}));
    if (loc_dtype.is_type<int32_t>()) {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              dequant_v4_kernel<int32_t, kUsePDL>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int32_t*>(page_table.data_ptr()),
              num_tokens,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size));
    } else {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              dequant_v4_kernel<int64_t, kUsePDL>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int64_t*>(page_table.data_ptr()),
              num_tokens,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size));
    }
#else
    (void)out;
    (void)cache;
    (void)page_table;
    (void)page_size;
    CHECK_HOST(false) << "dequant_v4 requires SM100+ with CUDA >= 12.9";
#endif
  }

  static void gather_dequant_requant_v4(
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView cache,
      const tvm::ffi::TensorView page_table,
      const int64_t page_size) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    using namespace host;
    auto R = SymbolicSize{"total_rows"};
    auto T = SymbolicSize{"tokens"};
    auto P = SymbolicSize{"pages"};
    auto BPP = SymbolicSize{"bytes_per_page"};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({R, kDimTotal}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({P, BPP}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(cache);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(loc_dtype).with_device<kDLCUDA>(device).verify(page_table);

    const int64_t total_rows = R.unwrap();
    const int64_t num_tokens = T.unwrap();
    CHECK_HOST(total_rows >= num_tokens);
    if (total_rows == 0) return;
    CHECK_HOST(page_size > 0);
    const uint32_t grid = static_cast<uint32_t>(div_ceil(total_rows, int64_t{kWarpsPerBlock}));
    if (loc_dtype.is_type<int32_t>()) {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              gather_dequant_requant_v4_kernel<int32_t, kUsePDL>,
              static_cast<uint8_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int32_t*>(page_table.data_ptr()),
              num_tokens,
              total_rows,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size));
    } else {
      LaunchKernel(grid, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(
              gather_dequant_requant_v4_kernel<int64_t, kUsePDL>,
              static_cast<uint8_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(cache.data_ptr()),
              static_cast<const int64_t*>(page_table.data_ptr()),
              num_tokens,
              total_rows,
              out.stride(0),
              BPP.unwrap(),
              static_cast<int32_t>(page_size));
    }
#else
    (void)out;
    (void)cache;
    (void)page_table;
    (void)page_size;
    CHECK_HOST(false) << "gather_dequant_requant_v4 requires SM100+ with CUDA >= 12.9";
#endif
  }
};

}  // namespace deepseek_v4::dequant_kv
}  // namespace sglang
