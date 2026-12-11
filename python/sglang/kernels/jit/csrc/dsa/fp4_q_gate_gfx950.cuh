// Native CDNA4 (gfx950) HIP kernel for MXFP4 indexer query quantization + head gate scaling.
//
// Replaces the Triton `_q_fp4_head_gate_kernel` in `fp4_index_hip.py` with hardware
// `v_cvt_scalef32_pk_fp4_f32`, vectorized 128-bit bf16 loads, 4-lane warp-level amax
// reduction, and direct packed uint32 stores to the [T, 1, 4, 16, 4] UE8M0 scale tile
// (zeroing unused head slots [H, 64) in place).
//
// Bit-exact semantics with `_q_fp4_head_gate_kernel`:
//   - Q:       [T, H, 128] bf16 (stride(-1) == 1, stride(1) == 128, stride(0) == q_stride)
//   - G:       [T, H] bf16 or fp32 (stride(-1) == 1, stride(0) == gate_stride)
//   - QP:      [T, H, 64] uint8 contiguous (even elem in low nibble, odd in high nibble; -0 -> +0)
//   - QS:      [T, 1, 4, 16, 4] uint8 contiguous (exp at [t, 0, c, h % 16, h // 16], 0 for h >= H)
//   - W:       [T, H, 1] bf16 or fp32 contiguous: float(bf16_rn(gate * gate_scale)) * softmax_scale
//   - Scale:   exp = clamp(ceil_pow2(max(amax / 6.0f, 1.0e-4f)), 1, 254), scale = 2^(exp - 127)

#pragma once

#ifndef USE_ROCM
#error "fp4_q_gate_gfx950.cuh targets ROCm gfx950"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace fp4_q_gate_gfx950 {

constexpr int kHeadDim = 128;
constexpr int kPayloadBytesPerHead = kHeadDim / 2;  // 64
constexpr int kScaleBytesPerToken = 256;            // 4 chunks * 16 * 4
constexpr int kBlockThreads = 256;                  // 4 wave64s per CTA
constexpr int kWarpSize = 64;
constexpr int64_t kOneTokenPerWaveThreshold = 2048;  // >= 512 CTAs (>= 2 WGs/CU on 256 CUs)

SGL_DEVICE float bf16_u16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// IEEE-754 round-to-nearest-even fp32 -> bf16 (matches Triton `.to(tl.bfloat16)`).
SGL_DEVICE uint16_t f32_to_bf16_rn_u16(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

// Clear sign bit of any -0.0 nibble (0x8 -> 0x0) across 8 packed e2m1 nibbles
// to match Triton `_fp4_e2m1_code_rne` (`sign = (x < 0) & (idx != 0)`).
SGL_DEVICE uint32_t clear_negative_zero(uint32_t packed) {
  const uint32_t any_mag = (packed | (packed >> 1) | (packed >> 2)) & 0x11111111u;
  return packed & ((any_mag << 3) | 0x77777777u);
}

// Software RNE e2m1 fallback for non-gfx950 compile paths (gfx950 always uses HW instruction).
SGL_DEVICE uint32_t e2m1_code_rne_sw(float x) {
  const float ax = fminf(fabsf(x), 6.0f);
  uint32_t idx = static_cast<uint32_t>(ax >= 0.25f) + static_cast<uint32_t>(ax >= 0.75f) +
                 static_cast<uint32_t>(ax >= 1.25f) + static_cast<uint32_t>(ax >= 1.75f) +
                 static_cast<uint32_t>(ax >= 2.50f) + static_cast<uint32_t>(ax >= 3.50f) +
                 static_cast<uint32_t>(ax >= 5.00f);
  const bool is_boundary = (ax == 0.25f) || (ax == 0.75f) || (ax == 1.25f) || (ax == 1.75f) ||
                           (ax == 2.50f) || (ax == 3.50f) || (ax == 5.00f);
  if (is_boundary && (idx & 1u)) {
    idx -= 1u;
  }
  const uint32_t sign = (x < 0.0f && idx != 0u) ? 8u : 0u;
  return idx | sign;
}

// Quantize 8 bf16 elements (one lane's quarter of a 32-element MXFP4 group) using
// 4-lane warp reduction (adjacent lanes `sub = 0..3`) and CDNA4 hardware packed FP4 cvt.
SGL_DEVICE uint32_t quantize_group_8xbf16(uint4 q_raw, uint32_t& out_exp) {
  const float f0 = __uint_as_float(q_raw.x << 16);
  const float f1 = __uint_as_float(q_raw.x & 0xFFFF0000u);
  const float f2 = __uint_as_float(q_raw.y << 16);
  const float f3 = __uint_as_float(q_raw.y & 0xFFFF0000u);
  const float f4 = __uint_as_float(q_raw.z << 16);
  const float f5 = __uint_as_float(q_raw.z & 0xFFFF0000u);
  const float f6 = __uint_as_float(q_raw.w << 16);
  const float f7 = __uint_as_float(q_raw.w & 0xFFFF0000u);

  const float m0 = fmaxf(fabsf(f0), fabsf(f1));
  const float m1 = fmaxf(fabsf(f2), fabsf(f3));
  const float m2 = fmaxf(fabsf(f4), fabsf(f5));
  const float m3 = fmaxf(fabsf(f6), fabsf(f7));
  float amax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

  // Reduce amax across the 4 adjacent lanes owning this 32-element group.
  // On gfx950, quad_perm DPP compiles to pure VALU (zero ds_bpermute / lgkmcnt).
#if defined(__gfx950__)
  amax = fmaxf(
      amax,
      __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(amax), 0xb1, 0xf, 0xf, true)));
  amax = fmaxf(
      amax,
      __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(amax), 0x4e, 0xf, 0xf, true)));
#else
  amax = fmaxf(amax, __shfl_xor(amax, 1));
  amax = fmaxf(amax, __shfl_xor(amax, 2));
#endif

  // Exhaustively verified bit-exact with `amax / 6.0f` across all 32,768 non-negative bf16 values.
  constexpr float kInvSix = 1.0f / 6.0f;
  const float sf = fmaxf(amax * kInvSix, 1.0e-4f);
  const uint32_t bits = __float_as_uint(sf);
  uint32_t exp = ((bits >> 23) & 0xFFu) + static_cast<uint32_t>((bits & 0x7FFFFFu) != 0u);
  exp = exp < 1u ? 1u : (exp > 254u ? 254u : exp);
  out_exp = exp;

  const float scale_f32 = __uint_as_float(exp << 23);

  uint32_t packed = 0u;
#if defined(__gfx950__)
  packed = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(packed, f0, f1, scale_f32, 0);
  packed = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(packed, f2, f3, scale_f32, 1);
  packed = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(packed, f4, f5, scale_f32, 2);
  packed = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(packed, f6, f7, scale_f32, 3);
  packed = clear_negative_zero(packed);
#else
  const float inv = 1.0f / scale_f32;
  packed = (e2m1_code_rne_sw(f0 * inv)) | (e2m1_code_rne_sw(f1 * inv) << 4) |
           (e2m1_code_rne_sw(f2 * inv) << 8) | (e2m1_code_rne_sw(f3 * inv) << 12) |
           (e2m1_code_rne_sw(f4 * inv) << 16) | (e2m1_code_rne_sw(f5 * inv) << 20) |
           (e2m1_code_rne_sw(f6 * inv) << 24) | (e2m1_code_rne_sw(f7 * inv) << 28);
#endif
  return packed;
}

template <typename GateT>
SGL_DEVICE float load_gate_f32(const GateT* __restrict__ gate_tok, int h) {
  if constexpr (std::is_same_v<GateT, uint16_t>) {
    return bf16_u16_to_f32(gate_tok[h]);
  } else {
    return gate_tok[h];
  }
}

template <typename WeightT>
SGL_DEVICE void store_head_gate(
    WeightT* __restrict__ weights_tok,
    int h,
    float g_val,
    float gate_scale,
    float softmax_scale) {
  const uint16_t g_bf16 = f32_to_bf16_rn_u16(g_val * gate_scale);
  const float w_f32 = bf16_u16_to_f32(g_bf16) * softmax_scale;
  if constexpr (std::is_same_v<WeightT, uint16_t>) {
    weights_tok[h] = f32_to_bf16_rn_u16(w_f32);
  } else {
    weights_tok[h] = w_f32;
  }
}

// ---------------------------------------------------------------------------
// Kernel variant A (small/medium T < 2048): 1 token per 256-thread CTA (4 waves/token).
// Each thread owns one 8-element slice (`sub = 0..3`) of one 32-element group (`chunk = 0..3`)
// across the `kHeadGroups` head groups sharing `h_local = h % 16`.
// ---------------------------------------------------------------------------
template <int kHeadGroups, typename GateT, typename WeightT>
__global__ __launch_bounds__(kBlockThreads) void fp4_q_head_gate_1tok_cta_kernel(
    const uint16_t* __restrict__ query,
    const GateT* __restrict__ gate,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scale,
    WeightT* __restrict__ weights,
    int64_t q_stride,
    int64_t gate_stride,
    float gate_scale,
    float softmax_scale) {
  constexpr int kHeads = kHeadGroups * 16;

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int h_local = tid >> 4;       // 0..15
  const int chunk = (tid >> 2) & 3;   // 0..3
  const int sub = tid & 3;            // 0..3

  const uint16_t* __restrict__ q_tok = query + t * q_stride;
  uint8_t* __restrict__ qp_tok = payload + t * (kHeads * kPayloadBytesPerHead);
  uint8_t* __restrict__ qs_tok = scale + t * kScaleBytesPerToken;

  // Issue gate load (unconditional safe index on wave 0 to avoid pre-loop vmcnt(0)
  // around EXEC restore) and all 128-bit Q loads up front to overlap HBM latency.
  GateT g_raw{};
  if (tid < kWarpSize) {
    g_raw = gate[t * gate_stride + (tid < kHeads ? tid : 0)];
  }

  uint4 q_raw[kHeadGroups];
#pragma unroll
  for (int g = 0; g < kHeadGroups; ++g) {
    const int h = g * 16 + h_local;
    q_raw[g] = *reinterpret_cast<const uint4*>(q_tok + h * kHeadDim + chunk * 32 + sub * 8);
  }

  uint32_t qs_pack = 0u;
#pragma unroll
  for (int g = 0; g < kHeadGroups; ++g) {
    uint32_t exp = 0u;
    const uint32_t packed = quantize_group_8xbf16(q_raw[g], exp);
    const int h = g * 16 + h_local;
    *reinterpret_cast<uint32_t*>(qp_tok + h * kPayloadBytesPerHead + chunk * 16 + sub * 4) =
        packed;
    qs_pack |= (exp << (g * 8));
  }

  // Write packed 4-head UE8M0 slot; bytes [kHeadGroups..3] are zero-filled for unused heads.
  if (sub == 0) {
    *reinterpret_cast<uint32_t*>(qs_tok + chunk * 64 + h_local * 4) = qs_pack;
  }

  // Gate value is already in register (issued before Q loads); scale and store on wave 0.
  if (tid < kHeads) {
    const float g_val = std::is_same_v<GateT, uint16_t> ? bf16_u16_to_f32(static_cast<uint16_t>(g_raw))
                                                        : static_cast<float>(g_raw);
    store_head_gate(weights + t * kHeads, tid, g_val, gate_scale, softmax_scale);
  }
}

// ---------------------------------------------------------------------------
// Kernel variant B (prefill T >= 2048): 1 token per wave64 (4 tokens per 256-thread CTA).
// Minimizes wave launch/retire overhead and keeps 2-stage 128-bit load pipelining
// across the 4 passes of 4 heads each (`h_local = p * 4 + (lane >> 4)`).
// ---------------------------------------------------------------------------
template <int kHeadGroups, typename GateT, typename WeightT>
__global__ __launch_bounds__(kBlockThreads) void fp4_q_head_gate_1tok_wave_kernel(
    const uint16_t* __restrict__ query,
    const GateT* __restrict__ gate,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scale,
    WeightT* __restrict__ weights,
    int64_t num_tokens,
    int64_t q_stride,
    int64_t gate_stride,
    float gate_scale,
    float softmax_scale) {
  constexpr int kHeads = kHeadGroups * 16;

  const int wave = static_cast<int>(threadIdx.x) >> 6;  // 0..3
  const int lane = static_cast<int>(threadIdx.x) & 63;  // 0..63
  const int64_t t = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (t >= num_tokens) return;

  const int h_in_pass = lane >> 4;    // 0..3
  const int chunk = (lane >> 2) & 3;  // 0..3
  const int sub = lane & 3;           // 0..3

  const uint16_t* __restrict__ q_tok = query + t * q_stride;
  uint8_t* __restrict__ qp_tok = payload + t * (kHeads * kPayloadBytesPerHead);
  uint8_t* __restrict__ qs_tok = scale + t * kScaleBytesPerToken;

  // Prime gate load (branchless safe index avoids EXEC-restore vmcnt(0)) and pass 0 Q loads.
  const GateT g_raw = gate[t * gate_stride + (lane < kHeads ? lane : 0)];

  uint4 q_cur[kHeadGroups];
#pragma unroll
  for (int g = 0; g < kHeadGroups; ++g) {
    const int h = g * 16 + h_in_pass;
    q_cur[g] = *reinterpret_cast<const uint4*>(q_tok + h * kHeadDim + chunk * 32 + sub * 8);
  }

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint4 q_nxt[kHeadGroups];
    if (p + 1 < 4) {
      const int h_local_nxt = (p + 1) * 4 + h_in_pass;
#pragma unroll
      for (int g = 0; g < kHeadGroups; ++g) {
        const int h_nxt = g * 16 + h_local_nxt;
        q_nxt[g] =
            *reinterpret_cast<const uint4*>(q_tok + h_nxt * kHeadDim + chunk * 32 + sub * 8);
      }
    }

    const int h_local = p * 4 + h_in_pass;
    uint32_t qs_pack = 0u;
#pragma unroll
    for (int g = 0; g < kHeadGroups; ++g) {
      uint32_t exp = 0u;
      const uint32_t packed = quantize_group_8xbf16(q_cur[g], exp);
      const int h = g * 16 + h_local;
      *reinterpret_cast<uint32_t*>(qp_tok + h * kPayloadBytesPerHead + chunk * 16 + sub * 4) =
          packed;
      qs_pack |= (exp << (g * 8));
    }

    if (sub == 0) {
      *reinterpret_cast<uint32_t*>(qs_tok + chunk * 64 + h_local * 4) = qs_pack;
    }

    if (p + 1 < 4) {
#pragma unroll
      for (int g = 0; g < kHeadGroups; ++g) {
        q_cur[g] = q_nxt[g];
      }
    }
  }

  if (lane < kHeads) {
    const float g_val = std::is_same_v<GateT, uint16_t> ? bf16_u16_to_f32(static_cast<uint16_t>(g_raw))
                                                        : static_cast<float>(g_raw);
    store_head_gate(weights + t * kHeads, lane, g_val, gate_scale, softmax_scale);
  }
}

template <int kHeadGroups, typename GateT, typename WeightT>
inline void dispatch_kernel(
    const tvm::ffi::TensorView query,
    const tvm::ffi::TensorView gate,
    const tvm::ffi::TensorView payload,
    const tvm::ffi::TensorView scale,
    const tvm::ffi::TensorView weights,
    int64_t num_tokens,
    int64_t q_stride,
    int64_t gate_stride,
    float gate_scale,
    float softmax_scale) {
  using namespace host;
  if (num_tokens >= kOneTokenPerWaveThreshold) {
    const uint32_t grid = static_cast<uint32_t>((num_tokens + 3) / 4);
    LaunchKernel(grid, kBlockThreads, query.device())(
        fp4_q_head_gate_1tok_wave_kernel<kHeadGroups, GateT, WeightT>,
        static_cast<const uint16_t*>(query.data_ptr()),
        static_cast<const GateT*>(gate.data_ptr()),
        static_cast<uint8_t*>(payload.data_ptr()),
        static_cast<uint8_t*>(scale.data_ptr()),
        static_cast<WeightT*>(weights.data_ptr()),
        num_tokens,
        q_stride,
        gate_stride,
        gate_scale,
        softmax_scale);
  } else {
    const uint32_t grid = static_cast<uint32_t>(num_tokens);
    LaunchKernel(grid, kBlockThreads, query.device())(
        fp4_q_head_gate_1tok_cta_kernel<kHeadGroups, GateT, WeightT>,
        static_cast<const uint16_t*>(query.data_ptr()),
        static_cast<const GateT*>(gate.data_ptr()),
        static_cast<uint8_t*>(payload.data_ptr()),
        static_cast<uint8_t*>(scale.data_ptr()),
        static_cast<WeightT*>(weights.data_ptr()),
        q_stride,
        gate_stride,
        gate_scale,
        softmax_scale);
  }
}

template <typename GateT, typename WeightT>
inline void dispatch_heads(
    int heads,
    const tvm::ffi::TensorView query,
    const tvm::ffi::TensorView gate,
    const tvm::ffi::TensorView payload,
    const tvm::ffi::TensorView scale,
    const tvm::ffi::TensorView weights,
    int64_t num_tokens,
    int64_t q_stride,
    int64_t gate_stride,
    float gate_scale,
    float softmax_scale) {
  switch (heads) {
    case 16:
      dispatch_kernel<1, GateT, WeightT>(
          query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
      break;
    case 32:
      dispatch_kernel<2, GateT, WeightT>(
          query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
      break;
    case 48:
      dispatch_kernel<3, GateT, WeightT>(
          query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
      break;
    case 64:
      dispatch_kernel<4, GateT, WeightT>(
          query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
      break;
    default:
      host::RuntimeCheck(false, "fp4_q_head_gate expects heads in {16, 32, 48, 64}");
  }
}

}  // namespace fp4_q_gate_gfx950

struct Fp4QGateGfx950Kernel {
  static void run(
      const tvm::ffi::TensorView query,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView payload,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView weights,
      const double gate_scale_d,
      const double softmax_scale_d) {
    using namespace host;
    namespace k = fp4_q_gate_gfx950;

    RuntimeCheck(
        query.ndim() == 3 && query.size(2) == k::kHeadDim && query.stride(2) == 1 &&
            query.stride(1) == k::kHeadDim,
        "query must be [T, H, 128] with stride(-1)==1 and stride(1)==128");
    const DLDataType q_dt = query.dtype();
    RuntimeCheck(
        q_dt.code == kDLBfloat && q_dt.bits == 16 && q_dt.lanes == 1,
        "query must be bfloat16");

    const int64_t num_tokens = query.size(0);
    const int64_t heads = query.size(1);
    const int64_t q_stride = query.stride(0);
    RuntimeCheck(
        heads == 16 || heads == 32 || heads == 48 || heads == 64,
        "heads must be one of {16, 32, 48, 64}");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(query.data_ptr()) & 15u) == 0u && (q_stride & 7) == 0,
        "query base ptr must be 16-byte aligned and stride(0) multiple of 8");

    RuntimeCheck(
        gate.ndim() == 2 && gate.size(0) == num_tokens && gate.size(1) == heads &&
            gate.stride(1) == 1,
        "gate must be [T, H] with stride(-1)==1");
    RuntimeCheck(
        payload.ndim() == 3 && payload.size(0) == num_tokens && payload.size(1) == heads &&
            payload.size(2) == k::kPayloadBytesPerHead && payload.is_contiguous(),
        "payload must be contiguous [T, H, 64] uint8");
    RuntimeCheck(
        scale.ndim() == 5 && scale.size(0) == num_tokens && scale.size(1) == 1 &&
            scale.size(2) == 4 && scale.size(3) == 16 && scale.size(4) == 4 &&
            scale.is_contiguous(),
        "scale must be contiguous [T, 1, 4, 16, 4] uint8");
    RuntimeCheck(
        weights.ndim() == 3 && weights.size(0) == num_tokens && weights.size(1) == heads &&
            weights.size(2) == 1 && weights.is_contiguous(),
        "weights must be contiguous [T, H, 1]");

    if (num_tokens == 0) return;

    const DLDataType g_dt = gate.dtype();
    const DLDataType w_dt = weights.dtype();
    const bool g_bf16 = (g_dt.code == kDLBfloat && g_dt.bits == 16 && g_dt.lanes == 1);
    const bool g_f32 = (g_dt.code == kDLFloat && g_dt.bits == 32 && g_dt.lanes == 1);
    const bool w_bf16 = (w_dt.code == kDLBfloat && w_dt.bits == 16 && w_dt.lanes == 1);
    const bool w_f32 = (w_dt.code == kDLFloat && w_dt.bits == 32 && w_dt.lanes == 1);
    RuntimeCheck((g_bf16 || g_f32) && (w_bf16 || w_f32), "gate and weights must be bf16 or fp32");

    const int64_t gate_stride = gate.stride(0);
    const float gate_scale = static_cast<float>(gate_scale_d);
    const float softmax_scale = static_cast<float>(softmax_scale_d);

    if (g_bf16 && w_bf16) {
      k::dispatch_heads<uint16_t, uint16_t>(
          static_cast<int>(heads), query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
    } else if (g_bf16 && w_f32) {
      k::dispatch_heads<uint16_t, float>(
          static_cast<int>(heads), query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
    } else if (g_f32 && w_bf16) {
      k::dispatch_heads<float, uint16_t>(
          static_cast<int>(heads), query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
    } else {
      k::dispatch_heads<float, float>(
          static_cast<int>(heads), query, gate, payload, scale, weights, num_tokens, q_stride, gate_stride, gate_scale, softmax_scale);
    }
  }
};

}  // namespace sglang
