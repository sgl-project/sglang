/**
 * \brief Device helpers of the MuseSpark norm + NVFP4 quantizer (norm_fp4_quant.cuh).
 *
 * Self-contained (CUDA headers only) so that another kernel can quantize with the
 * same instruction sequence, byte for byte.
 */

#pragma once

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

namespace device::norm_fp4_quant {

inline constexpr int kBlock = 16;  // elements per e4m3 scale factor
inline constexpr float kFloat32Max = 3.4028234663852886e38f;

__forceinline__ __device__ float rcp_approx_ftz(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__forceinline__ __device__ uint32_t cvt_f32_to_e4m3(float a) {
  uint32_t r;
  asm("{\n"
      "  .reg .b16 pair;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n"
      "  cvt.u32.u16 %0, pair;\n"
      "}"
      : "=r"(r)
      : "f"(a));
  return r;
}

// FlashInfer's nvfp4_compute_output_scale, kept instruction for instruction.
__forceinline__ __device__ float output_scale(uint32_t fp8, float encode_scale) {
  float r;
  asm("{\n"
      "  .reg .pred p_zero;\n"
      "  .reg .b16 fp8_pair;\n"
      "  .reg .b32 h2_32;\n"
      "  .reg .b16 h_lo, h_hi;\n"
      "  .reg .f32 scale_f32, rcp_gs, product, result;\n"
      "  cvt.u16.u32 fp8_pair, %1;\n"
      "  cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;\n"
      "  mov.b32 {h_lo, h_hi}, h2_32;\n"
      "  cvt.f32.f16 scale_f32, h_lo;\n"
      "  rcp.approx.ftz.f32 rcp_gs, %2;\n"
      "  mul.f32 product, scale_f32, rcp_gs;\n"
      "  rcp.approx.ftz.f32 result, product;\n"
      "  setp.eq.f32 p_zero, scale_f32, 0f00000000;\n"
      "  selp.f32 %0, 0f00000000, result, p_zero;\n"
      "}"
      : "=f"(r)
      : "r"(fp8), "f"(encode_scale));
  return r;
}

__forceinline__ __device__ uint32_t cvt_e2m1x8(const float* v) {
  uint32_t r;
  asm("{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}

__forceinline__ __device__ float mul_f32(float a, float b) {
  float r;
  asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__forceinline__ __device__ float output_scale_static(uint32_t fp8, float block_max, float global_scale) {
  if (block_max == 0.0f) return 0.0f;
  __nv_fp8_e4m3 sf;
  sf.__x = static_cast<uint8_t>(fp8);
  return rcp_approx_ftz(mul_f32(static_cast<float>(sf), rcp_approx_ftz(global_scale)));
}

}  // namespace device::norm_fp4_quant

}  // namespace sglang
