#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/quantization/fp8.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>

// DSA indexer helpers for the warp-per-row layout: kHeadDim = 128 over 32 lanes,
// each lane owning one 4-element pack, the leading kRopeDim = 64 dims roped.
namespace sglang::device::dsa_indexer {

// NeoX ("halves") cos/sin for this lane's pack; the cache row is [cos(32) | sin(32)].
template <int64_t kRopeDim>
SGL_DEVICE void load_neox_cos_sin(
    const float* __restrict__ cos_sin_cache,
    int32_t lane_id,
    AlignedVector<float, 4>& fcos,
    AlignedVector<float, 4>& fsin) {
  constexpr int64_t kHalfRopeDim = kRopeDim / 2;
  const int32_t idx = lane_id & static_cast<int32_t>(kHalfRopeDim / 4 - 1);
  fcos.load(cos_sin_cache, idx);
  fsin.load(cos_sin_cache + kHalfRopeDim, idx);
}

// NeoX rope in place; the shuffle needs every lane, so call this on all of them.
template <uint32_t kRopeSize>
SGL_DEVICE void apply_neox_rope(
    AlignedVector<float, 4>& data,
    const AlignedVector<float, 4>& fcos,
    const AlignedVector<float, 4>& fsin,
    int32_t lane_id,
    bool is_rope_lane) {
  AlignedVector<float, 4> other;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    other[i] = __shfl_xor_sync(warp::kFullMask, data[i], kRopeSize / 2, kWarpThreads);
  }
  if (!is_rope_lane) return;
  const bool is_first_half = (lane_id & (kRopeSize / 2)) == 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float t = other[i] * fsin[i];
    data[i] = __fmaf_rn(data[i], fcos[i], is_first_half ? -t : t);
  }
}

// 128-point Hadamard (Sylvester order) scaled by 1/sqrt(128), in place.
SGL_DEVICE void hadamard_128(AlignedVector<float, 4>& data, int32_t lane_id) {
  {
    const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
    data[0] = a0 + a1;
    data[1] = a0 - a1;
    data[2] = a2 + a3;
    data[3] = a2 - a3;
  }
  {
    const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
    data[0] = a0 + a2;
    data[1] = a1 + a3;
    data[2] = a0 - a2;
    data[3] = a1 - a3;
  }
#pragma unroll
  for (uint32_t mask = 1; mask < kWarpThreads; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(warp::kFullMask, data[i], mask, kWarpThreads);
      data[i] = (lane_id & mask) ? (other - data[i]) : (data[i] + other);
    }
  }
  const float scale = math::rsqrt(128.0f);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    data[i] *= scale;
}


// FP4 E2M1 round-to-nearest-even code, matching the Triton indexer quantizer
// (`_fp4_e2m1_code_rne`): exact-boundary ties drop to the even code, and a
// rounded-to-zero negative loses its sign.
SGL_DEVICE uint8_t quantize_fp4_e2m1_rne(float x) {
  const float ax = fminf(fabsf(x), 6.0f);
  uint8_t idx = 0;
  idx += (ax >= 0.25f);
  idx += (ax >= 0.75f);
  idx += (ax >= 1.25f);
  idx += (ax >= 1.75f);
  idx += (ax >= 2.5f);
  idx += (ax >= 3.5f);
  idx += (ax >= 5.0f);
  const bool boundary =
      (ax == 0.25f || ax == 0.75f || ax == 1.25f || ax == 1.75f || ax == 2.5f || ax == 3.5f || ax == 5.0f);
  if (boundary && (idx & 1)) idx -= 1;
  const uint8_t sign = (x < 0.0f && idx != 0) ? 8 : 0;
  return static_cast<uint8_t>(idx | sign);
}

SGL_DEVICE uint8_t pack_fp4_pair_rne(float x, float y) {
  return static_cast<uint8_t>(quantize_fp4_e2m1_rne(x) | (quantize_fp4_e2m1_rne(y) << 4));
}

// UE8M0 exponent of one 32-element FP4 indexer group: ceil_ue8m0(max(amax/6, 1e-4)).
SGL_DEVICE int32_t fp4_index_pack_exponent(float amax) {
  const int32_t exponent = fp8::cast_to_ue8m0(fmaxf(amax / 6.0f, 1.0e-4f));
  return exponent < 1 ? 1 : (exponent > 254 ? 254 : exponent);
}

}  // namespace sglang::device::dsa_indexer
