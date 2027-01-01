// SPDX-License-Identifier: Apache-2.0
// Specialized CDNA4 (gfx950) HIP/ASM MoE kernels for MAGI-2 Base (D=512, I=2048).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <initializer_list>
#include <utility>

#if !defined(USE_ROCM)
#error "magi2_moe_gfx950.cuh requires ROCm/HIP (gfx950)"
#endif

namespace sglang {

namespace {

constexpr int kHeadDim = 512;
constexpr int kInterSize = 2048;

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using u32x8 = uint32_t __attribute__((ext_vector_type(8)));
using f32x4 = float __attribute__((ext_vector_type(4)));

// 8-XCD contiguous remap keeps each expert's W_gu (1.11 MB) and W2 (0.56 MB)
// resident inside one XCD's 4 MB L2 cache across all M-tiles of that expert.
SGL_DEVICE int32_t xcd_remap(int32_t pid, int32_t num_pids) {
  constexpr int32_t kNumXcd = 8;
  if (num_pids >= kNumXcd) {
    const int32_t q = num_pids / kNumXcd;
    const int32_t r = num_pids % kNumXcd;
    const int32_t xcd = pid % kNumXcd;
    const int32_t local_id = pid / kNumXcd;
    return (local_id < q) ? (xcd * q + (xcd < r ? xcd : r) + local_id) : (xcd * q + xcd + local_id);
  }
  return pid;
}

// Silicon-verified F4xF8 K-layout: a[0..3] holds k = grp*16 .. grp*16+15,
// a[4..7] holds k = 64 + grp*16 .. 64 + grp*16+15, sa = xs[m, kb*4 + grp].
SGL_DEVICE void mfma_16x16x128_f4f8(f32x4& acc, u32x4 b, u32x8 a, uint32_t sb, uint32_t sa) {
  asm volatile("v_mfma_scale_f32_16x16x128_f8f6f4 %0, %1, %2, %0, %3, %4 cbsz:4 blgp:0"
               : "+v"(acc)
               : "v"(b), "v"(a), "v"(sb), "v"(sa));
}

// Silicon-verified FP8 E4M3 x E4M3 (cbsz:0 blgp:0, unity E8M0 scales 127).
SGL_DEVICE void mfma_16x16x128_f8f8(f32x4& acc, u32x8 b, u32x8 a) {
  const uint32_t one = 127u;
  asm volatile("v_mfma_scale_f32_16x16x128_f8f6f4 %0, %1, %2, %0, %3, %4 cbsz:0 blgp:0"
               : "+v"(acc)
               : "v"(b), "v"(a), "v"(one), "v"(one));
}

SGL_DEVICE float hw_exp2f(float x) {
  float out;
  asm("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
  return out;
}

SGL_DEVICE float hw_rcpf(float x) {
  float out;
  asm("v_rcp_f32 %0, %1" : "=v"(out) : "v"(x));
  return out;
}

SGL_DEVICE float swiglu7_hw(float g, float u, float neg_alpha_log2e, float g_floor, float limit) {
  g = fmaxf(fminf(g, limit), g_floor);
  u = fmaxf(fminf(u, limit), -limit);
  return g * hw_rcpf(1.0f + hw_exp2f(neg_alpha_log2e * g)) * (u + 1.0f);
}

SGL_DEVICE uint32_t f32x2_to_bf16x2_rne(float a, float b) {
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ub = __float_as_uint(b);
  const uint32_t lo = ((ua & 0x7FFFFFFFu) > 0x7F800000u) ? 0x7FC0u : ((ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16);
  const uint32_t hi =
      ((ub & 0x7FFFFFFFu) > 0x7F800000u) ? 0x7FC00000u : ((ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u);
  return lo | hi;
}

SGL_DEVICE float bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

SGL_DEVICE uint8_t e8m0_from_amax_fp8_inv(float amax, float& inv_s) {
  const float scaled = amax * (1.0f / 448.0f);
  const int32_t bits = __float_as_int(scaled);
  int32_t exp_i = ((bits + 0x007FFFFF) >> 23) & 0xFF;
  if (amax == 0.0f) {
    inv_s = 0.0f;
    return 127;
  }
  exp_i = exp_i < 1 ? 1 : (exp_i > 253 ? 253 : exp_i);
  inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp_i) << 23);
  return static_cast<uint8_t>(exp_i);
}

SGL_DEVICE uint8_t e8m0_from_amax_fp8_scale(float amax, float& s_f32) {
  const float scaled = amax * (1.0f / 448.0f);
  const int32_t bits = __float_as_int(scaled);
  int32_t exp_i = ((bits + 0x007FFFFF) >> 23) & 0xFF;
  if (amax == 0.0f) {
    exp_i = 127;
  } else {
    exp_i = exp_i < 1 ? 1 : (exp_i > 253 ? 253 : exp_i);
  }
  s_f32 = __uint_as_float(static_cast<uint32_t>(exp_i) << 23);
  return static_cast<uint8_t>(exp_i);
}

SGL_DEVICE uint32_t cvt_pk_fp8(float lo, float hi) {
  uint32_t out = 0;
  asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(out) : "v"(lo), "v"(hi));
  return out;
}

SGL_DEVICE uint32_t cvt_scale_pk_fp8(float lo, float hi, float scale) {
  uint32_t out = 0;
  asm volatile("v_cvt_scalef32_pk_fp8_f32 %0, %1, %2, %3" : "=v"(out) : "v"(lo), "v"(hi), "v"(scale));
  return out;
}

// Wait strictly on LDS ops (never vmcnt) so in-flight global NT stores do not
// stall the intra-wave LDS epilogue transpose.
SGL_DEVICE void wait_lgkm() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

SGL_DEVICE void store_nt_u32x4(u32x4* ptr, u32x4 val) {
  __builtin_nontemporal_store(val, ptr);
}

SGL_DEVICE void store_nt_u32x2(u32x2* ptr, u32x2 val) {
  __builtin_nontemporal_store(val, ptr);
}

// =========================================================================
// MXFP4 weight preshuffle kernels
// =========================================================================

template <bool kInterleaved>
__global__ void preshuffle_up_kernel(
    const uint8_t* __restrict__ wg_or_w13_q,
    const uint8_t* __restrict__ wg_or_w13_s,
    const uint8_t* __restrict__ wu_q,
    const uint8_t* __restrict__ wu_s,
    u32x4* __restrict__ wgu_q_sh,
    uint8_t* __restrict__ wgu_s_sh,
    int32_t num_experts,
    int32_t inter,
    int32_t head_dim) {
  const int32_t nk = head_dim >> 7;
  const int32_t nb32 = inter >> 5;
  const int64_t total_blocks = static_cast<int64_t>(num_experts) * nb32 * nk * 4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= total_blocks) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t which = static_cast<int32_t>(idx & 3);
  int64_t t = idx >> 2;
  const int32_t kb = static_cast<int32_t>(t % nk);
  t /= nk;
  const int32_t b32 = static_cast<int32_t>(t % nb32);
  const int64_t e = t / nb32;

  const int32_t n_abs = b32 * 32 + (which & 1) * 16 + (lane & 15);
  const int32_t grp = lane >> 4;

  const uint8_t* wq;
  const uint8_t* ws;
  int64_t row_idx;
  if constexpr (kInterleaved) {
    wq = wg_or_w13_q;
    ws = wg_or_w13_s;
    const int32_t is_up = (which >= 2) ? 1 : 0;
    row_idx = e * (2LL * inter) + (2LL * n_abs + is_up);
  } else {
    wq = (which < 2) ? wg_or_w13_q : wu_q;
    ws = (which < 2) ? wg_or_w13_s : wu_s;
    row_idx = e * inter + n_abs;
  }

  wgu_q_sh[idx * 64 + lane] = *reinterpret_cast<const u32x4*>(wq + row_idx * (head_dim >> 1) + kb * 64 + grp * 16);
  wgu_s_sh[idx * 64 + lane] = ws[row_idx * (head_dim >> 5) + kb * 4 + grp];
}

__global__ void preshuffle_dn_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    u32x4* __restrict__ w_q_sh,
    uint8_t* __restrict__ w_s_sh,
    int32_t num_experts,
    int32_t out_n,
    int32_t in_k) {
  const int32_t nk = in_k >> 7;
  const int32_t nn = out_n >> 4;
  const int64_t total_blocks = static_cast<int64_t>(num_experts) * nk * nn;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= total_blocks) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t nb = static_cast<int32_t>(idx % nn);
  int64_t t = idx / nn;
  const int32_t kb = static_cast<int32_t>(t % nk);
  const int64_t e = t / nk;

  const int32_t n_abs = nb * 16 + (lane & 15);
  const int32_t grp = lane >> 4;
  const int64_t row_idx = e * out_n + n_abs;

  w_q_sh[idx * 64 + lane] = *reinterpret_cast<const u32x4*>(w_q + row_idx * (in_k >> 1) + kb * 64 + grp * 16);
  w_s_sh[idx * 64 + lane] = w_s[row_idx * (in_k >> 5) + kb * 4 + grp];
}

SGL_DEVICE float fp4_e2m1_to_f32(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const float v = (m < 5u) ? (static_cast<float>(m) * 0.5f) : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f));
  return ((nib & 8u) != 0u) ? -v : v;
}

SGL_DEVICE float e8m0_to_f32(uint8_t exp_u8) {
  if (exp_u8 == 0u) return __uint_as_float(0x00400000u);
  if (exp_u8 == 255u) return __uint_as_float(0x7FC00000u);
  return __uint_as_float(static_cast<uint32_t>(exp_u8) << 23);
}

SGL_DEVICE void unpack_fp4_32_to_bf16(u32x4 pk, float s_f32, u32x4* dst) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t word = pk[w];
    const uint32_t p0 =
        f32x2_to_bf16x2_rne(fp4_e2m1_to_f32(word & 0xFu) * s_f32, fp4_e2m1_to_f32((word >> 4) & 0xFu) * s_f32);
    const uint32_t p1 =
        f32x2_to_bf16x2_rne(fp4_e2m1_to_f32((word >> 8) & 0xFu) * s_f32, fp4_e2m1_to_f32((word >> 12) & 0xFu) * s_f32);
    const uint32_t p2 =
        f32x2_to_bf16x2_rne(fp4_e2m1_to_f32((word >> 16) & 0xFu) * s_f32, fp4_e2m1_to_f32((word >> 20) & 0xFu) * s_f32);
    const uint32_t p3 =
        f32x2_to_bf16x2_rne(fp4_e2m1_to_f32((word >> 24) & 0xFu) * s_f32, fp4_e2m1_to_f32((word >> 28) & 0xFu) * s_f32);
    dst[w] = u32x4{p0, p1, p2, p3};
  }
}

__global__ void dequant_up_mxfp4_kernel(
    const u32x4* __restrict__ wgu_q_sh,
    const uint8_t* __restrict__ wgu_s_sh,
    const int32_t* __restrict__ active_counts,
    uint16_t* __restrict__ w13_out,
    int32_t num_experts,
    int32_t inter,
    int32_t head_dim) {
  const int32_t nk = head_dim >> 7;
  const int32_t nb32 = inter >> 5;
  const int64_t blocks_per_e = static_cast<int64_t>(nb32) * nk * 4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  const int64_t e = idx / blocks_per_e;
  if (e >= num_experts) return;
  if (active_counts != nullptr && active_counts[e] == 0) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t which = static_cast<int32_t>(idx & 3);
  int64_t t = (idx - e * blocks_per_e) >> 2;
  const int32_t kb = static_cast<int32_t>(t % nk);
  const int32_t b32 = static_cast<int32_t>(t / nk);

  const int32_t n_abs = b32 * 32 + (which & 1) * 16 + (lane & 15);
  const int32_t is_up = (which >= 2) ? 1 : 0;
  const int32_t grp = lane >> 4;
  const int64_t row_idx = e * (2LL * inter) + (2LL * n_abs + is_up);

  const u32x4 pk = wgu_q_sh[idx * 64 + lane];
  const float s_f32 = e8m0_to_f32(wgu_s_sh[idx * 64 + lane]);
  u32x4* dst = reinterpret_cast<u32x4*>(w13_out + row_idx * head_dim + kb * 128 + grp * 32);
  unpack_fp4_32_to_bf16(pk, s_f32, dst);
}

__global__ void dequant_dn_mxfp4_kernel(
    const u32x4* __restrict__ w_q_sh,
    const uint8_t* __restrict__ w_s_sh,
    const int32_t* __restrict__ active_counts,
    uint16_t* __restrict__ w2_out,
    int32_t num_experts,
    int32_t out_n,
    int32_t in_k) {
  const int32_t nk = in_k >> 7;
  const int32_t nn = out_n >> 4;
  const int64_t blocks_per_e = static_cast<int64_t>(nk) * nn;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  const int64_t e = idx / blocks_per_e;
  if (e >= num_experts) return;
  if (active_counts != nullptr && active_counts[e] == 0) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int64_t rem = idx - e * blocks_per_e;
  const int32_t nb = static_cast<int32_t>(rem % nn);
  const int32_t kb = static_cast<int32_t>(rem / nn);

  const int32_t n_abs = nb * 16 + (lane & 15);
  const int32_t grp = lane >> 4;
  const int64_t row_idx = e * out_n + n_abs;

  const u32x4 pk = w_q_sh[idx * 64 + lane];
  const float s_f32 = e8m0_to_f32(w_s_sh[idx * 64 + lane]);
  u32x4* dst = reinterpret_cast<u32x4*>(w2_out + row_idx * in_k + kb * 128 + grp * 32);
  unpack_fp4_32_to_bf16(pk, s_f32, dst);
}

// =========================================================================
// Fast native HIP input quantizers (D=512, zero shuffles, zero LDS)
// =========================================================================

__global__ __launch_bounds__(256, 8) void quant_mxfp8_d512_kernel(
    const uint16_t* __restrict__ x,
    int64_t x_stride,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int64_t num_tokens) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + (tid >> 4);
  const int32_t blk = tid & 15;
  if (row >= num_tokens) return;

  const u32x4* src = reinterpret_cast<const u32x4*>(x + row * x_stride + blk * 32);
  const u32x4 v0 = src[0];
  const u32x4 v1 = src[1];
  const u32x4 v2 = src[2];
  const u32x4 v3 = src[3];

  float f[32];
  auto unpack = [&](u32x4 v, int off) {
    f[off + 0] = bf16_to_f32(static_cast<uint16_t>(v[0] & 0xFFFFu));
    f[off + 1] = bf16_to_f32(static_cast<uint16_t>(v[0] >> 16));
    f[off + 2] = bf16_to_f32(static_cast<uint16_t>(v[1] & 0xFFFFu));
    f[off + 3] = bf16_to_f32(static_cast<uint16_t>(v[1] >> 16));
    f[off + 4] = bf16_to_f32(static_cast<uint16_t>(v[2] & 0xFFFFu));
    f[off + 5] = bf16_to_f32(static_cast<uint16_t>(v[2] >> 16));
    f[off + 6] = bf16_to_f32(static_cast<uint16_t>(v[3] & 0xFFFFu));
    f[off + 7] = bf16_to_f32(static_cast<uint16_t>(v[3] >> 16));
  };
  unpack(v0, 0);
  unpack(v1, 8);
  unpack(v2, 16);
  unpack(v3, 24);

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    amax = fmaxf(amax, fabsf(f[i]));
  }
  float s_f32;
  const uint8_t exp_u8 = e8m0_from_amax_fp8_scale(amax, s_f32);

  u32x4 pk0;
  u32x4 pk1;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int i = w * 4;
    const uint32_t p0 = cvt_scale_pk_fp8(f[i + 0], f[i + 1], s_f32) & 0xFFFFu;
    const uint32_t p1 = cvt_scale_pk_fp8(f[i + 2], f[i + 3], s_f32) & 0xFFFFu;
    pk0[w] = p0 | (p1 << 16);
    const int j = 16 + w * 4;
    const uint32_t q0 = cvt_scale_pk_fp8(f[j + 0], f[j + 1], s_f32) & 0xFFFFu;
    const uint32_t q1 = cvt_scale_pk_fp8(f[j + 2], f[j + 3], s_f32) & 0xFFFFu;
    pk1[w] = q0 | (q1 << 16);
  }
  u32x4* dst = reinterpret_cast<u32x4*>(xq + row * 512 + blk * 32);
  store_nt_u32x4(dst + 0, pk0);
  store_nt_u32x4(dst + 1, pk1);
  xs[row * 16 + blk] = exp_u8;
}

// =========================================================================
// A8W4 UP GEMM + SwiGLU7 + MXFP8 epilogue
// =========================================================================

template <int kBM, int kNS, int kGroupM, int kMinOcc>
__global__ __launch_bounds__(512, kMinOcc) void up8_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const u32x4* __restrict__ wgu_sh,
    const uint8_t* __restrict__ wgus_sh,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ n_tiles_ptr,
    uint8_t* __restrict__ hq,
    uint8_t* __restrict__ hs,
    float neg_alpha_log2e,
    float g_floor,
    float limit,
    int32_t top_k) {
  constexpr int kMWarps = 2;
  constexpr int kNWarps = 4;
  constexpr int kThreads = 512;
  constexpr int kWM = kBM / kMWarps;
  constexpr int kMT = kWM / 16;
  constexpr int kBNH = kNWarps * 32;
  constexpr int kNumPn = (kInterSize / kBNH) / kNS;
  constexpr int kHqRowB = kBNH;
  constexpr int kHqVecs = kHqRowB / 16;
  constexpr int kHqMask = kHqVecs - 1;
  constexpr int kHsRowB = kNS * kNWarps;
  constexpr int kHsVecs = kHsRowB / 16;
  constexpr int kHsMask = kHsVecs - 1;

  static_assert(kBM == 64);
  static_assert(kInterSize % (kBNH * kNS) == 0);
  static_assert(kHqRowB % 16 == 0 && (kHqVecs & kHqMask) == 0);
  static_assert(kHsRowB % 16 == 0 && (kHsVecs & kHsMask) == 0);

  const int32_t total_tiles = *n_tiles_ptr;
  const int32_t total_pids = total_tiles * kNumPn;
  const int32_t pid_raw = static_cast<int32_t>(blockIdx.x);
  if (pid_raw >= total_pids) return;

  const int32_t pid = xcd_remap(pid_raw, total_pids);
  int32_t t_idx;
  int32_t pn_outer;
  if constexpr (kNumPn == 1) {
    t_idx = pid;
    pn_outer = 0;
  } else if constexpr (kGroupM > 1) {
    constexpr int32_t kNumInGrp = kGroupM * kNumPn;
    const int32_t grp_id = pid / kNumInGrp;
    const int32_t first_m = grp_id * kGroupM;
    int32_t grp_m = total_tiles - first_m;
    if (grp_m > kGroupM) grp_m = kGroupM;
    const int32_t in_grp = pid - grp_id * kNumInGrp;
    t_idx = first_m + (in_grp % grp_m);
    pn_outer = in_grp / grp_m;
  } else {
    t_idx = pid / kNumPn;
    pn_outer = pid % kNumPn;
  }

  const int32_t e = tile_e[t_idx];
  const int32_t m0 = tile_m0[t_idx];
  const int32_t c = cnt[e];
  const int64_t base = static_cast<int64_t>(off[e]) + static_cast<int64_t>(m0);
  const int32_t rem = c - m0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;
  const int32_t m_warp = warp & 1;
  const int32_t n_warp = warp >> 1;
  const int32_t r_in16 = lane & 15;
  const int32_t grp = lane >> 4;

  // Double-buffered 16B-aligned hq_buf[2] (55.3 KB total LDS <= 80 KB half-LDS
  // limit) keeps 2 WGs/CU (16 waves/CU) while cutting per-CTA __syncthreads() in half.
  __shared__ u32x4 xq_lds[kBM][33];
  __shared__ uint8_t xs_lds[kBM][17];
  __shared__ int32_t s_lds[kBM];
  alignas(16) __shared__ uint8_t hq_buf[2][kBM][kHqRowB];
  alignas(16) __shared__ uint8_t hs_buf[kBM][kHsRowB];
  static_assert(sizeof(hq_buf[0][0]) % 16 == 0);
  static_assert(sizeof(hs_buf[0]) % 16 == 0);

  if (tid < kBM) {
    s_lds[tid] = (tid < rem) ? order[base + tid] : 0;
  }
  __syncthreads();

  {
    constexpr int32_t kRowsPerIt = kThreads / 32;
    constexpr int32_t kIters = kBM / kRowsPerIt;
    const int32_t r_in_grp = tid >> 5;
    const int32_t c16 = tid & 31;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int32_t m = it * kRowsPerIt + r_in_grp;
      if (m < rem) {
        const int64_t tok = static_cast<int64_t>(s_lds[m] / top_k);
        xq_lds[m][c16] = reinterpret_cast<const u32x4*>(xq + tok * 512)[c16];
        if (c16 < 16) xs_lds[m][c16] = xs[tok * 16 + c16];
      } else {
        xq_lds[m][c16] = u32x4{0, 0, 0, 0};
        if (c16 < 16) xs_lds[m][c16] = 127;
      }
    }
  }
  __syncthreads();

  constexpr int32_t kNb32Total = kInterSize >> 5;
  const size_t e_w_base = static_cast<size_t>(e) * kNb32Total * 1024;
  const u32x4* wgu_e = wgu_sh + e_w_base;
  const uint8_t* wgus_e = wgus_sh + e_w_base;
  constexpr int64_t kInterS = kInterSize >> 5;
  const int32_t b32_start = (pn_outer * kNS) * kNWarps + n_warp;

  const u32x4* wp_cur = wgu_e + static_cast<size_t>(b32_start) * 1024 + lane;
  const uint8_t* wsp_cur = wgus_e + static_cast<size_t>(b32_start) * 1024 + lane;
  u32x4 bg0 = wp_cur[0];
  u32x4 bg1 = wp_cur[64];
  u32x4 bu0 = wp_cur[128];
  u32x4 bu1 = wp_cur[192];
  uint32_t sbg0 = wsp_cur[0];
  uint32_t sbg1 = wsp_cur[64];
  uint32_t sbu0 = wsp_cur[128];
  uint32_t sbu1 = wsp_cur[192];

  const int32_t m_r0 = m_warp * kWM + r_in16;

  for (int32_t sl = 0; sl < kNS; ++sl) {
    const int32_t b32 = b32_start + sl * kNWarps;
    const u32x4* wp = wgu_e + static_cast<size_t>(b32) * 1024 + lane;
    const uint8_t* wsp = wgus_e + static_cast<size_t>(b32) * 1024 + lane;

    f32x4 ag0[kMT], ag1[kMT], au0[kMT], au1[kMT];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      ag0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      ag1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      au0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      au1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int32_t c_lo = kb * 8 + grp;
      const int32_t c_hi = c_lo + 4;
      const int32_t c_s = kb * 4 + grp;
      const u32x4* wp_nxt = (kb + 1 < 4) ? (wp + (kb + 1) * 256)
                                         : ((sl + 1 < kNS) ? (wp + static_cast<size_t>(kNWarps) * 1024) : nullptr);
      const uint8_t* wsp_nxt = (kb + 1 < 4) ? (wsp + (kb + 1) * 256)
                                            : ((sl + 1 < kNS) ? (wsp + static_cast<size_t>(kNWarps) * 1024) : nullptr);

      // Overlap next-stage bg0/bu0 loads with current bg1/bu1 MFMAs.
      const u32x4 a0_lo = xq_lds[m_r0 + 0][c_lo];
      const u32x4 a0_hi = xq_lds[m_r0 + 0][c_hi];
      const u32x8 a0 = {a0_lo[0], a0_lo[1], a0_lo[2], a0_lo[3], a0_hi[0], a0_hi[1], a0_hi[2], a0_hi[3]};
      const uint32_t sa0 = xs_lds[m_r0 + 0][c_s];

      const u32x4 a1_lo = xq_lds[m_r0 + 16][c_lo];
      const u32x4 a1_hi = xq_lds[m_r0 + 16][c_hi];
      const u32x8 a1 = {a1_lo[0], a1_lo[1], a1_lo[2], a1_lo[3], a1_hi[0], a1_hi[1], a1_hi[2], a1_hi[3]};
      const uint32_t sa1 = xs_lds[m_r0 + 16][c_s];

      mfma_16x16x128_f4f8(ag0[0], bg0, a0, sbg0, sa0);
      mfma_16x16x128_f4f8(au0[0], bu0, a0, sbu0, sa0);
      mfma_16x16x128_f4f8(ag0[1], bg0, a1, sbg0, sa1);
      mfma_16x16x128_f4f8(au0[1], bu0, a1, sbu0, sa1);
      if (wp_nxt != nullptr) {
        bg0 = wp_nxt[0];
        bu0 = wp_nxt[128];
        sbg0 = wsp_nxt[0];
        sbu0 = wsp_nxt[128];
      }
      mfma_16x16x128_f4f8(ag1[0], bg1, a0, sbg1, sa0);
      mfma_16x16x128_f4f8(au1[0], bu1, a0, sbu1, sa0);
      mfma_16x16x128_f4f8(ag1[1], bg1, a1, sbg1, sa1);
      mfma_16x16x128_f4f8(au1[1], bu1, a1, sbu1, sa1);
      if (wp_nxt != nullptr) {
        bg1 = wp_nxt[64];
        bu1 = wp_nxt[192];
        sbg1 = wsp_nxt[64];
        sbu1 = wsp_nxt[192];
      }
    }

    const int32_t buf_id = sl & 1;
    const int32_t v0 = n_warp * 2;
    const int32_t v1 = v0 + 1;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int32_t m_abs = m_r0 + mt * 16;
      const float h0 = swiglu7_hw(ag0[mt][0], au0[mt][0], neg_alpha_log2e, g_floor, limit);
      const float h1 = swiglu7_hw(ag0[mt][1], au0[mt][1], neg_alpha_log2e, g_floor, limit);
      const float h2 = swiglu7_hw(ag0[mt][2], au0[mt][2], neg_alpha_log2e, g_floor, limit);
      const float h3 = swiglu7_hw(ag0[mt][3], au0[mt][3], neg_alpha_log2e, g_floor, limit);
      const float h4 = swiglu7_hw(ag1[mt][0], au1[mt][0], neg_alpha_log2e, g_floor, limit);
      const float h5 = swiglu7_hw(ag1[mt][1], au1[mt][1], neg_alpha_log2e, g_floor, limit);
      const float h6 = swiglu7_hw(ag1[mt][2], au1[mt][2], neg_alpha_log2e, g_floor, limit);
      const float h7 = swiglu7_hw(ag1[mt][3], au1[mt][3], neg_alpha_log2e, g_floor, limit);
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))),
          fmaxf(fmaxf(fabsf(h4), fabsf(h5)), fmaxf(fabsf(h6), fabsf(h7))));
      amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
      amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
      float inv_s;
      const uint8_t exp_u8 = e8m0_from_amax_fp8_inv(amax, inv_s);
      const uint32_t q0 =
          (cvt_pk_fp8(h0 * inv_s, h1 * inv_s) & 0xFFFFu) | ((cvt_pk_fp8(h2 * inv_s, h3 * inv_s) & 0xFFFFu) << 16);
      const uint32_t q1 =
          (cvt_pk_fp8(h4 * inv_s, h5 * inv_s) & 0xFFFFu) | ((cvt_pk_fp8(h6 * inv_s, h7 * inv_s) & 0xFFFFu) << 16);
      const int32_t swz0 = (v0 ^ (m_abs & kHqMask)) * 16 + grp * 4;
      const int32_t swz1 = (v1 ^ (m_abs & kHqMask)) * 16 + grp * 4;
      *reinterpret_cast<uint32_t*>(&hq_buf[buf_id][m_abs][swz0]) = q0;
      *reinterpret_cast<uint32_t*>(&hq_buf[buf_id][m_abs][swz1]) = q1;
      if (grp == 0) {
        const int32_t c_byte = sl * kNWarps + n_warp;
        const int32_t swz_byte = (((c_byte >> 4) ^ (m_abs & kHsMask)) << 4) | (c_byte & 15);
        hs_buf[m_abs][swz_byte] = exp_u8;
      }
    }

    __syncthreads();
    constexpr int32_t kU16PerRow = kHqVecs;
    constexpr int32_t kRowsPerIt = kThreads / kU16PerRow;
    constexpr int32_t kFlushIts = kBM / kRowsPerIt;
    const int32_t r_f = tid / kU16PerRow;
    const int32_t c_f = tid % kU16PerRow;
    const int64_t col_off_base = static_cast<int64_t>((pn_outer * kNS + sl) * kBNH) + c_f * 16;
#pragma unroll
    for (int it = 0; it < kFlushIts; ++it) {
      const int32_t m = it * kRowsPerIt + r_f;
      if (m < rem) {
        const int32_t swz_off = (c_f ^ (m & kHqMask)) * 16;
        const u32x4 v = *reinterpret_cast<const u32x4*>(&hq_buf[buf_id][m][swz_off]);
        store_nt_u32x4(reinterpret_cast<u32x4*>(hq + (base + m) * kInterSize + col_off_base), v);
      }
    }
  }

  __syncthreads();
  constexpr int32_t kHsU16PerRow = kHsVecs;
  const int64_t hs_col_base = static_cast<int64_t>(pn_outer * kNS * kNWarps);
  for (int32_t flat = tid; flat < kBM * kHsU16PerRow; flat += kThreads) {
    const int32_t m = flat / kHsU16PerRow;
    const int32_t c16 = flat % kHsU16PerRow;
    if (m < rem) {
      const int32_t swz_off = (c16 ^ (m & kHsMask)) * 16;
      const u32x4 v = *reinterpret_cast<const u32x4*>(&hs_buf[m][swz_off]);
      store_nt_u32x4(reinterpret_cast<u32x4*>(hs + (base + m) * kInterS + hs_col_base + c16 * 16), v);
    }
  }
}

// =========================================================================
// A8W4 DN GEMM (16 waves, BM=128, BN=512, BK=128, 1x H_fp8 read)
// =========================================================================

__global__ __launch_bounds__(1024, 4) void dn8_kernel(
    const uint8_t* __restrict__ hq,
    const uint8_t* __restrict__ hs,
    const u32x4* __restrict__ w2_sh,
    const uint8_t* __restrict__ w2s_sh,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ n_tiles_ptr,
    bf16_t* __restrict__ y) {
  constexpr int kBM = 128;
  constexpr int kWM = 64;
  constexpr int kMT = 4;
  constexpr int kNT = 4;
  constexpr int kNK128 = kInterSize >> 7;
  constexpr int kNNTotal = kHeadDim >> 4;
  constexpr int64_t kInterS = kInterSize >> 5;

  static_assert(kHeadDim == 512 && kInterSize == 2048);

  const int32_t total_tiles = *n_tiles_ptr;
  const int32_t pid_raw = static_cast<int32_t>(blockIdx.x);
  if (pid_raw >= total_tiles) return;
  const int32_t t_idx = xcd_remap(pid_raw, total_tiles);

  const int32_t e = tile_e[t_idx];
  const int32_t m0 = tile_m0[t_idx];
  const int32_t c = cnt[e];
  const int64_t base = static_cast<int64_t>(off[e]) + static_cast<int64_t>(m0);
  const int32_t rem = c - m0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;
  const int32_t m_warp = warp & 1;
  const int32_t n_warp = warp >> 1;
  const int32_t r_in16 = lane & 15;
  const int32_t grp = lane >> 4;

  union alignas(16) SharedMem {
    struct {
      u32x4 a[2][kBM][9];
      uint8_t as[2][kBM][5];
    } pipe;
    uint16_t y[16][16][64];
  };
  static_assert(alignof(SharedMem) >= 16);
  static_assert(sizeof(SharedMem::y[0][0]) == 128);
  __shared__ SharedMem smem;
  __shared__ int32_t s_lds[kBM];
  if (tid < kBM) {
    s_lds[tid] = (tid < rem) ? order[base + tid] : 0;
  }

  f32x4 acc[kMT][kNT];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  const int32_t nb_base = n_warp * kNT;
  const size_t e_w_base = static_cast<size_t>(e) * kNK128 * kNNTotal * 64;
  const u32x4* w2_e = w2_sh + e_w_base;
  const uint8_t* w2s_e = w2s_sh + e_w_base;

  const int32_t m_ld = tid >> 3;
  const int32_t c16 = tid & 7;
  if (m_ld < rem) {
    smem.pipe.a[0][m_ld][c16] = reinterpret_cast<const u32x4*>(hq + (base + m_ld) * kInterSize)[c16];
    if (c16 < 4) smem.pipe.as[0][m_ld][c16] = hs[(base + m_ld) * kInterS + c16];
  } else {
    smem.pipe.a[0][m_ld][c16] = u32x4{0, 0, 0, 0};
    if (c16 < 4) smem.pipe.as[0][m_ld][c16] = 127;
  }
  __syncthreads();

  const u32x4* wk0 = w2_e + static_cast<size_t>(nb_base) * 64 + lane;
  const uint8_t* wsk0 = w2s_e + static_cast<size_t>(nb_base) * 64 + lane;
  u32x4 b0 = wk0[0];
  u32x4 b1 = wk0[64];
  uint32_t sb0 = wsk0[0];
  uint32_t sb1 = wsk0[64];
  const int32_t m0_r = m_warp * kWM + r_in16;

  for (int32_t k128 = 0; k128 < kNK128; ++k128) {
    const int32_t cur = k128 & 1;
    const int32_t nxt = cur ^ 1;
    u32x4 a_pf = {0, 0, 0, 0};
    uint8_t as_pf = 127;
    if (k128 + 1 < kNK128 && m_ld < rem) {
      const int32_t kn = k128 + 1;
      a_pf = reinterpret_cast<const u32x4*>(hq + (base + m_ld) * kInterSize + kn * 128)[c16];
      if (c16 < 4) as_pf = hs[(base + m_ld) * kInterS + kn * 4 + c16];
    }

    const u32x4* wk = w2_e + (static_cast<size_t>(k128) * kNNTotal + nb_base) * 64 + lane;
    const uint8_t* wsk = w2s_e + (static_cast<size_t>(k128) * kNNTotal + nb_base) * 64 + lane;
    const u32x4 b2 = wk[128];
    const u32x4 b3 = wk[192];
    const uint32_t sb2 = wsk[128];
    const uint32_t sb3 = wsk[192];

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int32_t m = m0_r + mt * 16;
      const u32x4 a_lo = smem.pipe.a[cur][m][grp];
      const u32x4 a_hi = smem.pipe.a[cur][m][grp + 4];
      const u32x8 a8 = {a_lo[0], a_lo[1], a_lo[2], a_lo[3], a_hi[0], a_hi[1], a_hi[2], a_hi[3]};
      const uint32_t sa = smem.pipe.as[cur][m][grp];
      mfma_16x16x128_f4f8(acc[mt][0], b0, a8, sb0, sa);
      mfma_16x16x128_f4f8(acc[mt][1], b1, a8, sb1, sa);
      mfma_16x16x128_f4f8(acc[mt][2], b2, a8, sb2, sa);
      mfma_16x16x128_f4f8(acc[mt][3], b3, a8, sb3, sa);
    }

    if (k128 + 1 < kNK128) {
      const u32x4* wk_n = wk + static_cast<size_t>(kNNTotal) * 64;
      const uint8_t* wsk_n = wsk + static_cast<size_t>(kNNTotal) * 64;
      b0 = wk_n[0];
      b1 = wk_n[64];
      sb0 = wsk_n[0];
      sb1 = wsk_n[64];

      smem.pipe.a[nxt][m_ld][c16] = a_pf;
      if (c16 < 4) smem.pipe.as[nxt][m_ld][c16] = as_pf;
      __syncthreads();
    }
  }
  __syncthreads();

  const int32_t r_out = lane >> 3;
  const int32_t c_v = lane & 7;
  const int32_t c_out = c_v * 8;
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int32_t m_base = m_warp * kWM + mt * 16;
    if (m_base >= rem) break;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const uint2 pack = {
          f32x2_to_bf16x2_rne(acc[mt][sub][0], acc[mt][sub][1]),
          f32x2_to_bf16x2_rne(acc[mt][sub][2], acc[mt][sub][3]),
      };
      const int32_t v = sub * 2 + (grp >> 1);
      const int32_t swz_u16 = (v ^ (r_in16 & 7)) * 8 + ((grp & 1) * 4);
      *reinterpret_cast<uint2*>(&smem.y[warp][r_in16][swz_u16]) = pack;
    }
    wait_lgkm();
    const int32_t col_base = nb_base * 16 + c_out;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int32_t r_tile = p * 8 + r_out;
      const int32_t m_abs = m_base + r_tile;
      if (m_abs < rem) {
        const int64_t slot = static_cast<int64_t>(s_lds[m_abs]);
        const int32_t swz_u16 = (c_v ^ (r_tile & 7)) * 8;
        const u32x4 v8 = *reinterpret_cast<const u32x4*>(&smem.y[warp][r_tile][swz_u16]);
        store_nt_u32x4(reinterpret_cast<u32x4*>(y + slot * kHeadDim + col_base), v8);
      }
    }
    // Ensure this wave's LDS reads finish before the next mt iteration reuses smem.y[warp].
    wait_lgkm();
  }
}

// =========================================================================
// Native FP8 A8W8 weight preshuffle, rowwise quant, UP & DN (zero-spill)
// =========================================================================

__global__ void
preshuffle_up_fp8_kernel(const uint8_t* __restrict__ w13_q, u32x8* __restrict__ wgu_sh, int32_t num_experts) {
  constexpr int32_t nk = kHeadDim >> 7;
  constexpr int32_t nb32 = kInterSize >> 5;
  const int64_t total_blocks = static_cast<int64_t>(num_experts) * nb32 * nk * 4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= total_blocks) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t which = static_cast<int32_t>(idx & 3);
  int64_t t = idx >> 2;
  const int32_t kb = static_cast<int32_t>(t % nk);
  t /= nk;
  const int32_t b32 = static_cast<int32_t>(t % nb32);
  const int64_t e = t / nb32;

  const int32_t n_abs = b32 * 32 + (which & 1) * 16 + (lane & 15);
  const int32_t grp = lane >> 4;
  const int32_t is_up = (which >= 2) ? 1 : 0;
  const int64_t row_idx = e * (2LL * kInterSize) + (2LL * n_abs + is_up);
  const u32x4 lo = *reinterpret_cast<const u32x4*>(w13_q + row_idx * kHeadDim + kb * 128 + grp * 16);
  const u32x4 hi = *reinterpret_cast<const u32x4*>(w13_q + row_idx * kHeadDim + kb * 128 + 64 + grp * 16);
  wgu_sh[idx * 64 + lane] = u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

__global__ void
preshuffle_dn_fp8_kernel(const uint8_t* __restrict__ w2_q, u32x8* __restrict__ w2_sh, int32_t num_experts) {
  constexpr int32_t nk = kInterSize >> 7;
  constexpr int32_t nn = kHeadDim >> 4;
  const int64_t total_blocks = static_cast<int64_t>(num_experts) * nk * nn;
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= total_blocks) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t nb = static_cast<int32_t>(idx % nn);
  int64_t t = idx / nn;
  const int32_t kb = static_cast<int32_t>(t % nk);
  const int64_t e = t / nk;

  const int32_t n_abs = nb * 16 + (lane & 15);
  const int32_t grp = lane >> 4;
  const int64_t row_idx = e * kHeadDim + n_abs;
  const u32x4 lo = *reinterpret_cast<const u32x4*>(w2_q + row_idx * kInterSize + kb * 128 + grp * 16);
  const u32x4 hi = *reinterpret_cast<const u32x4*>(w2_q + row_idx * kInterSize + kb * 128 + 64 + grp * 16);
  w2_sh[idx * 64 + lane] = u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

__global__ __launch_bounds__(256, 8) void quant_fp8_row_d512_kernel(
    const uint16_t* __restrict__ x,
    int64_t x_stride,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs,
    int64_t num_tokens) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row >= num_tokens) return;
  const u32x4 v = *reinterpret_cast<const u32x4*>(x + row * x_stride + lane * 8);
  float f[8] = {
      bf16_to_f32(static_cast<uint16_t>(v[0] & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(v[0] >> 16)),
      bf16_to_f32(static_cast<uint16_t>(v[1] & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(v[1] >> 16)),
      bf16_to_f32(static_cast<uint16_t>(v[2] & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(v[2] >> 16)),
      bf16_to_f32(static_cast<uint16_t>(v[3] & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(v[3] >> 16)),
  };
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
      fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
#pragma unroll
  for (int d = 32; d >= 1; d >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, d, 64));
  }
  const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
  const float inv_s = 1.0f / scale;
  const uint32_t q0 =
      (cvt_pk_fp8(f[0] * inv_s, f[1] * inv_s) & 0xFFFFu) | ((cvt_pk_fp8(f[2] * inv_s, f[3] * inv_s) & 0xFFFFu) << 16);
  const uint32_t q1 =
      (cvt_pk_fp8(f[4] * inv_s, f[5] * inv_s) & 0xFFFFu) | ((cvt_pk_fp8(f[6] * inv_s, f[7] * inv_s) & 0xFFFFu) << 16);
  store_nt_u32x2(reinterpret_cast<u32x2*>(xq + row * 512 + lane * 8), u32x2{q0, q1});
  if (lane == 0) {
    xs[row] = scale;
  }
}

// Native FP8 A8W8 UP GEMM (16 waves = 4 M-warps x 4 N-warps, BM=128, 108 VGPRs, 0 spills).
__global__ __launch_bounds__(1024, 1) void up_fp8_kernel(
    const uint8_t* __restrict__ xq,
    const float* __restrict__ xs,
    const u32x8* __restrict__ wgu_sh,
    const float* __restrict__ w13_s,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ n_tiles_ptr,
    uint8_t* __restrict__ hq,
    float neg_alpha_log2e,
    float g_floor,
    float limit,
    float inv_h_scale,
    int32_t top_k) {
  constexpr int kBM = 128;
  constexpr int kWM = 32;
  constexpr int kMT = 2;
  constexpr int kNS = 16;
  constexpr int kNb32Total = kInterSize >> 5;

  static_assert(kHeadDim == 512 && kInterSize == 2048);

  const int32_t total_tiles = *n_tiles_ptr;
  const int32_t pid_raw = static_cast<int32_t>(blockIdx.x);
  if (pid_raw >= total_tiles) return;
  const int32_t t_idx = xcd_remap(pid_raw, total_tiles);

  const int32_t e = tile_e[t_idx];
  const int32_t m0 = tile_m0[t_idx];
  const int32_t c = cnt[e];
  const int64_t base = static_cast<int64_t>(off[e]) + static_cast<int64_t>(m0);
  const int32_t rem = c - m0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;
  const int32_t m_warp = warp & 3;
  const int32_t n_warp = warp >> 2;
  const int32_t r_in16 = lane & 15;
  const int32_t grp = lane >> 4;

  __shared__ u32x4 xq_lds[kBM][32];
  __shared__ float xs_lds[kBM];
  __shared__ int32_t s_lds[kBM];
  alignas(16) __shared__ uint8_t hq_buf[2][kBM][128];

  if (tid < kBM) {
    s_lds[tid] = (tid < rem) ? order[base + tid] : 0;
  }
  __syncthreads();

  {
    const int32_t r_in = tid >> 5;
    const int32_t c32 = tid & 31;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t m = it * 32 + r_in;
      const int32_t swz = c32 ^ (m & 7);
      if (m < rem) {
        const int64_t tok = static_cast<int64_t>(s_lds[m] / top_k);
        xq_lds[m][swz] = reinterpret_cast<const u32x4*>(xq + tok * 512)[c32];
        if (c32 == 0) xs_lds[m] = xs[tok];
      } else {
        xq_lds[m][swz] = u32x4{0, 0, 0, 0};
        if (c32 == 0) xs_lds[m] = 0.0f;
      }
    }
  }
  __syncthreads();

  const u32x8* wgu_e = wgu_sh + static_cast<size_t>(e) * kNb32Total * 1024;
  const float* w13s_e = w13_s + static_cast<size_t>(e) * (2 * kInterSize);
  const int32_t m_r0 = m_warp * kWM + r_in16;

  const u32x8* wp0 = wgu_e + static_cast<size_t>(n_warp) * 1024 + lane;
  u32x8 bg0 = wp0[0];
  u32x8 bu0 = wp0[128];

  for (int32_t sl = 0; sl < kNS; ++sl) {
    const int32_t b32 = sl * 4 + n_warp;
    const u32x8* wp = wgu_e + static_cast<size_t>(b32) * 1024 + lane;
    f32x4 ag0[kMT], ag1[kMT], au0[kMT], au1[kMT];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      ag0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      ag1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      au0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
      au1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int32_t c_lo = kb * 8 + grp;
      const int32_t c_hi = c_lo + 4;
      const u32x8* wkb = wp + kb * 256;
      const u32x8* wnxt = (kb + 1 < 4) ? (wkb + 256) : ((sl + 1 < kNS) ? (wp + 4 * 1024) : nullptr);
      const u32x8 bg1 = wkb[64];
      const u32x8 bu1 = wkb[192];

      const int32_t m0_ = m_r0;
      const u32x4 a0l = xq_lds[m0_][c_lo ^ (m0_ & 7)];
      const u32x4 a0h = xq_lds[m0_][c_hi ^ (m0_ & 7)];
      const u32x8 a0 = {a0l[0], a0l[1], a0l[2], a0l[3], a0h[0], a0h[1], a0h[2], a0h[3]};
      mfma_16x16x128_f8f8(ag0[0], bg0, a0);
      mfma_16x16x128_f8f8(au0[0], bu0, a0);
      mfma_16x16x128_f8f8(ag1[0], bg1, a0);
      mfma_16x16x128_f8f8(au1[0], bu1, a0);

      const int32_t m1_ = m_r0 + 16;
      const u32x4 a1l = xq_lds[m1_][c_lo ^ (m1_ & 7)];
      const u32x4 a1h = xq_lds[m1_][c_hi ^ (m1_ & 7)];
      const u32x8 a1 = {a1l[0], a1l[1], a1l[2], a1l[3], a1h[0], a1h[1], a1h[2], a1h[3]};
      mfma_16x16x128_f8f8(ag0[1], bg0, a1);
      mfma_16x16x128_f8f8(au0[1], bu0, a1);
      if (wnxt != nullptr) {
        bg0 = wnxt[0];
        bu0 = wnxt[128];
      }
      mfma_16x16x128_f8f8(ag1[1], bg1, a1);
      mfma_16x16x128_f8f8(au1[1], bu1, a1);
    }

    const int32_t col0 = b32 * 32 + grp * 4;
    const int32_t col4 = col0 + 16;
    float sg[8], su[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sg[j] = w13s_e[2 * (col0 + j) + 0];
      su[j] = w13s_e[2 * (col0 + j) + 1];
      sg[4 + j] = w13s_e[2 * (col4 + j) + 0];
      su[4 + j] = w13s_e[2 * (col4 + j) + 1];
    }
    const int32_t buf_id = sl & 1;
    const int32_t v0 = n_warp * 2;
    const int32_t v1 = v0 + 1;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int32_t m = m_r0 + mt * 16;
      const float xm = xs_lds[m];
      const float h0 =
          swiglu7_hw(ag0[mt][0] * (xm * sg[0]), au0[mt][0] * (xm * su[0]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h1 =
          swiglu7_hw(ag0[mt][1] * (xm * sg[1]), au0[mt][1] * (xm * su[1]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h2 =
          swiglu7_hw(ag0[mt][2] * (xm * sg[2]), au0[mt][2] * (xm * su[2]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h3 =
          swiglu7_hw(ag0[mt][3] * (xm * sg[3]), au0[mt][3] * (xm * su[3]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h4 =
          swiglu7_hw(ag1[mt][0] * (xm * sg[4]), au1[mt][0] * (xm * su[4]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h5 =
          swiglu7_hw(ag1[mt][1] * (xm * sg[5]), au1[mt][1] * (xm * su[5]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h6 =
          swiglu7_hw(ag1[mt][2] * (xm * sg[6]), au1[mt][2] * (xm * su[6]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const float h7 =
          swiglu7_hw(ag1[mt][3] * (xm * sg[7]), au1[mt][3] * (xm * su[7]), neg_alpha_log2e, g_floor, limit) *
          inv_h_scale;
      const uint32_t q0 = (cvt_pk_fp8(h0, h1) & 0xFFFFu) | ((cvt_pk_fp8(h2, h3) & 0xFFFFu) << 16);
      const uint32_t q1 = (cvt_pk_fp8(h4, h5) & 0xFFFFu) | ((cvt_pk_fp8(h6, h7) & 0xFFFFu) << 16);
      *reinterpret_cast<uint32_t*>(&hq_buf[buf_id][m][(v0 ^ (m & 7)) * 16 + grp * 4]) = q0;
      *reinterpret_cast<uint32_t*>(&hq_buf[buf_id][m][(v1 ^ (m & 7)) * 16 + grp * 4]) = q1;
    }
    __syncthreads();
    const int32_t r_f = tid >> 3;
    const int32_t c_f = tid & 7;
    if (r_f < rem) {
      const u32x4 v = *reinterpret_cast<const u32x4*>(&hq_buf[buf_id][r_f][(c_f ^ (r_f & 7)) * 16]);
      store_nt_u32x4(reinterpret_cast<u32x4*>(hq + (base + r_f) * kInterSize + sl * 128 + c_f * 16), v);
    }
  }
}

// Native FP8 A8W8 DN GEMM (16 waves, BM=128, BN=512, BK=128, 126 VGPRs, 0 spills).
__global__ __launch_bounds__(1024, 1) void dn_fp8_kernel(
    const uint8_t* __restrict__ hq,
    const u32x8* __restrict__ w2_sh,
    const float* __restrict__ w2_s,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ n_tiles_ptr,
    bf16_t* __restrict__ y,
    float h_scale) {
  constexpr int kBM = 128;
  constexpr int kWM = 64;
  constexpr int kMT = 4;
  constexpr int kNT = 4;
  constexpr int kNK128 = kInterSize >> 7;
  constexpr int kNNTotal = kHeadDim >> 4;

  static_assert(kHeadDim == 512 && kInterSize == 2048);

  const int32_t total_tiles = *n_tiles_ptr;
  const int32_t pid_raw = static_cast<int32_t>(blockIdx.x);
  if (pid_raw >= total_tiles) return;
  const int32_t t_idx = xcd_remap(pid_raw, total_tiles);

  const int32_t e = tile_e[t_idx];
  const int32_t m0 = tile_m0[t_idx];
  const int32_t c = cnt[e];
  const int64_t base = static_cast<int64_t>(off[e]) + static_cast<int64_t>(m0);
  const int32_t rem = c - m0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;
  const int32_t m_warp = warp & 1;
  const int32_t n_warp = warp >> 1;
  const int32_t r_in16 = lane & 15;
  const int32_t grp = lane >> 4;

  union alignas(16) SharedMem {
    u32x4 a[2][kBM][9];
    uint16_t y[16][16][64];
  };
  __shared__ SharedMem smem;
  __shared__ int32_t s_lds[kBM];
  if (tid < kBM) {
    s_lds[tid] = (tid < rem) ? order[base + tid] : 0;
  }

  f32x4 acc[kMT][kNT];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  const int32_t nb_base = n_warp * kNT;
  const u32x8* w2_e = w2_sh + static_cast<size_t>(e) * kNK128 * kNNTotal * 64;
  const float* w2s_e = w2_s + static_cast<size_t>(e) * kHeadDim;
  const int32_t m_ld = tid >> 3;
  const int32_t c16 = tid & 7;
  smem.a[0][m_ld][c16] =
      (m_ld < rem) ? reinterpret_cast<const u32x4*>(hq + (base + m_ld) * kInterSize)[c16] : u32x4{0, 0, 0, 0};
  __syncthreads();

  const u32x8* wk0 = w2_e + static_cast<size_t>(nb_base) * 64 + lane;
  u32x8 b0 = wk0[0];
  u32x8 b1 = wk0[64];
  const int32_t m0_r = m_warp * kWM + r_in16;

  for (int32_t k128 = 0; k128 < kNK128; ++k128) {
    const int32_t cur = k128 & 1;
    const int32_t nxt = cur ^ 1;
    const u32x4 a_pf = (k128 + 1 < kNK128 && m_ld < rem)
                           ? reinterpret_cast<const u32x4*>(hq + (base + m_ld) * kInterSize + (k128 + 1) * 128)[c16]
                           : u32x4{0, 0, 0, 0};
    const u32x8* wk = w2_e + (static_cast<size_t>(k128) * kNNTotal + nb_base) * 64 + lane;
    const u32x8 b2 = wk[128];
    const u32x8 b3 = wk[192];

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int32_t m = m0_r + mt * 16;
      const u32x4 a_lo = smem.a[cur][m][grp];
      const u32x4 a_hi = smem.a[cur][m][grp + 4];
      const u32x8 a8 = {a_lo[0], a_lo[1], a_lo[2], a_lo[3], a_hi[0], a_hi[1], a_hi[2], a_hi[3]};
      mfma_16x16x128_f8f8(acc[mt][0], b0, a8);
      mfma_16x16x128_f8f8(acc[mt][1], b1, a8);
      mfma_16x16x128_f8f8(acc[mt][2], b2, a8);
      mfma_16x16x128_f8f8(acc[mt][3], b3, a8);
    }
    if (k128 + 1 < kNK128) {
      const u32x8* wkn = wk + static_cast<size_t>(kNNTotal) * 64;
      b0 = wkn[0];
      b1 = wkn[64];
      smem.a[nxt][m_ld][c16] = a_pf;
      __syncthreads();
    }
  }
  __syncthreads();

  float s2[4][4];
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const int32_t c0 = (nb_base + sub) * 16 + grp * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s2[sub][j] = h_scale * w2s_e[c0 + j];
    }
  }
  const int32_t r_out = lane >> 3;
  const int32_t c_v = lane & 7;
  const int32_t c_out = c_v * 8;
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int32_t m_base = m_warp * kWM + mt * 16;
    if (m_base >= rem) break;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const uint2 pack = {
          f32x2_to_bf16x2_rne(acc[mt][sub][0] * s2[sub][0], acc[mt][sub][1] * s2[sub][1]),
          f32x2_to_bf16x2_rne(acc[mt][sub][2] * s2[sub][2], acc[mt][sub][3] * s2[sub][3]),
      };
      const int32_t v = sub * 2 + (grp >> 1);
      const int32_t swz_u16 = (v ^ (r_in16 & 7)) * 8 + ((grp & 1) * 4);
      *reinterpret_cast<uint2*>(&smem.y[warp][r_in16][swz_u16]) = pack;
    }
    wait_lgkm();
    const int32_t col_base = nb_base * 16 + c_out;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int32_t r_tile = p * 8 + r_out;
      const int32_t m_abs = m_base + r_tile;
      if (m_abs < rem) {
        const int64_t slot = static_cast<int64_t>(s_lds[m_abs]);
        const int32_t swz_u16 = (c_v ^ (r_tile & 7)) * 8;
        const u32x4 v8 = *reinterpret_cast<const u32x4*>(&smem.y[warp][r_tile][swz_u16]);
        store_nt_u32x4(reinterpret_cast<u32x4*>(y + slot * kHeadDim + col_base), v8);
      }
    }
    wait_lgkm();
  }
}

// Keep shape and device symbols shared across the launcher's arguments.
// Pass the caller's location through to TensorMatcher for actionable errors.
template <typename T, int Alignment = 0>
inline void check_moe_tensors(
    host::SymbolicDevice& device,
    host::TensorMatcher&& matcher,
    std::initializer_list<tvm::ffi::TensorView> views,
    host::DebugInfo location = {}) {
  std::move(matcher).with_dtype<T>();
  std::move(matcher).with_device<kDLGPU>(device);
  if constexpr (Alignment != 0) {
    std::move(matcher).ensure_alignment(Alignment);
  }
  for (const auto& view : views) {
    std::move(matcher).verify(view, location);
  }
}

}  // namespace

// =========================================================================
// TVM-FFI host launchers
// =========================================================================

/**
 * \brief Preshuffle split gate/up MXFP4 weights into the unified gfx950 MFMA layout.
 */
void magi2_moe_gfx950_preshuffle_up_split(
    tvm::ffi::TensorView wgu_q_sh,
    tvm::ffi::TensorView wgu_s_sh,
    tvm::ffi::TensorView wg_q,
    tvm::ffi::TensorView wg_s,
    tvm::ffi::TensorView wu_q,
    tvm::ffi::TensorView wu_s) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto inter = SymbolicSize{"inter"};
  auto d_half = SymbolicSize{"d_half"};
  auto d_scales = SymbolicSize{"d_scales"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_experts, inter, d_half}), {wg_q, wu_q});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, inter, d_scales}), {wg_s, wu_s});

  const int64_t e = num_experts.unwrap();
  const int64_t i_sz = inter.unwrap();
  const int64_t d_sz = d_half.unwrap() * 2;
  CHECK_HOST(i_sz % 32 == 0 && d_sz % 128 == 0 && d_scales.unwrap() == d_sz / 32)
      << "preshuffle_up_split: invalid shape E=" << e << " I=" << i_sz << " D=" << d_sz;

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({e, i_sz / 32, d_sz / 128, 4, 64, 16}), {wgu_q_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({e, i_sz / 32, d_sz / 128, 4, 64}), {wgu_s_sh});

  if (e == 0 || i_sz == 0 || d_sz == 0) return;
  const int64_t blocks = e * (i_sz / 32) * (d_sz / 128) * 4;
  CHECK_HOST(blocks <= INT32_MAX) << "preshuffle_up_split: grid overflow " << blocks;
  LaunchKernel(static_cast<uint32_t>(blocks), 64, device.unwrap())(
      preshuffle_up_kernel<false>,
      static_cast<const uint8_t*>(wg_q.data_ptr()),
      static_cast<const uint8_t*>(wg_s.data_ptr()),
      static_cast<const uint8_t*>(wu_q.data_ptr()),
      static_cast<const uint8_t*>(wu_s.data_ptr()),
      static_cast<u32x4*>(wgu_q_sh.data_ptr()),
      static_cast<uint8_t*>(wgu_s_sh.data_ptr()),
      static_cast<int32_t>(e),
      static_cast<int32_t>(i_sz),
      static_cast<int32_t>(d_sz));
}

/**
 * \brief Preshuffle interleaved w13 MXFP4 weights into the unified gfx950 MFMA layout.
 */
void magi2_moe_gfx950_preshuffle_up_interleaved(
    tvm::ffi::TensorView wgu_q_sh,
    tvm::ffi::TensorView wgu_s_sh,
    tvm::ffi::TensorView w13_q,
    tvm::ffi::TensorView w13_s) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto inter2 = SymbolicSize{"inter2"};
  auto d_half = SymbolicSize{"d_half"};
  auto d_scales = SymbolicSize{"d_scales"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_experts, inter2, d_half}), {w13_q});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, inter2, d_scales}), {w13_s});

  const int64_t e = num_experts.unwrap();
  const int64_t n2 = inter2.unwrap();
  const int64_t i_sz = n2 / 2;
  const int64_t d_sz = d_half.unwrap() * 2;
  CHECK_HOST(n2 % 64 == 0 && d_sz % 128 == 0 && d_scales.unwrap() == d_sz / 32)
      << "preshuffle_up_interleaved: invalid shape E=" << e << " 2I=" << n2 << " D=" << d_sz;

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({e, i_sz / 32, d_sz / 128, 4, 64, 16}), {wgu_q_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({e, i_sz / 32, d_sz / 128, 4, 64}), {wgu_s_sh});

  if (e == 0 || i_sz == 0 || d_sz == 0) return;
  const int64_t blocks = e * (i_sz / 32) * (d_sz / 128) * 4;
  CHECK_HOST(blocks <= INT32_MAX) << "preshuffle_up_interleaved: grid overflow " << blocks;
  LaunchKernel(static_cast<uint32_t>(blocks), 64, device.unwrap())(
      preshuffle_up_kernel<true>,
      static_cast<const uint8_t*>(w13_q.data_ptr()),
      static_cast<const uint8_t*>(w13_s.data_ptr()),
      static_cast<const uint8_t*>(nullptr),
      static_cast<const uint8_t*>(nullptr),
      static_cast<u32x4*>(wgu_q_sh.data_ptr()),
      static_cast<uint8_t*>(wgu_s_sh.data_ptr()),
      static_cast<int32_t>(e),
      static_cast<int32_t>(i_sz),
      static_cast<int32_t>(d_sz));
}

/**
 * \brief Preshuffle down-projection MXFP4 weights into the gfx950 MFMA layout.
 */
void magi2_moe_gfx950_preshuffle_dn(
    tvm::ffi::TensorView w2_q_sh, tvm::ffi::TensorView w2_s_sh, tvm::ffi::TensorView w2_q, tvm::ffi::TensorView w2_s) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto out_n = SymbolicSize{"out_n"};
  auto k_half = SymbolicSize{"k_half"};
  auto k_scales = SymbolicSize{"k_scales"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_experts, out_n, k_half}), {w2_q});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, out_n, k_scales}), {w2_s});

  const int64_t e = num_experts.unwrap();
  const int64_t n_sz = out_n.unwrap();
  const int64_t k_sz = k_half.unwrap() * 2;
  CHECK_HOST(n_sz % 16 == 0 && k_sz % 128 == 0 && k_scales.unwrap() == k_sz / 32)
      << "preshuffle_dn: invalid shape E=" << e << " N=" << n_sz << " K=" << k_sz;

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({e, k_sz / 128, n_sz / 16, 64, 16}), {w2_q_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({e, k_sz / 128, n_sz / 16, 64}), {w2_s_sh});

  if (e == 0 || n_sz == 0 || k_sz == 0) return;
  const int64_t blocks = e * (k_sz / 128) * (n_sz / 16);
  CHECK_HOST(blocks <= INT32_MAX) << "preshuffle_dn: grid overflow " << blocks;
  LaunchKernel(static_cast<uint32_t>(blocks), 64, device.unwrap())(
      preshuffle_dn_kernel,
      static_cast<const uint8_t*>(w2_q.data_ptr()),
      static_cast<const uint8_t*>(w2_s.data_ptr()),
      static_cast<u32x4*>(w2_q_sh.data_ptr()),
      static_cast<uint8_t*>(w2_s_sh.data_ptr()),
      static_cast<int32_t>(e),
      static_cast<int32_t>(n_sz),
      static_cast<int32_t>(k_sz));
}

/**
 * \brief Quantize [T, 512] BF16 tokens to OCP MXFP8 (uint8 view + E8M0 scales).
 */
void magi2_moe_gfx950_quant_mxfp8_d512(tvm::ffi::TensorView xq, tvm::ffi::TensorView xs, tvm::ffi::TensorView x) {
  using namespace host;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto x_stride = SymbolicSize{"x_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({num_tokens, kHeadDim})  //
      .with_strides({x_stride, 1})
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(x);
  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_tokens, kHeadDim}), {xq});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_tokens, kHeadDim / 32}), {xs});

  const int64_t t = num_tokens.unwrap();
  if (t == 0) return;
  const uint32_t grid = static_cast<uint32_t>(div_ceil(t, int64_t{16}));
  LaunchKernel(grid, 256, device.unwrap())(
      quant_mxfp8_d512_kernel,
      static_cast<const uint16_t*>(x.data_ptr()),
      x_stride.unwrap(),
      static_cast<uint8_t*>(xq.data_ptr()),
      static_cast<uint8_t*>(xs.data_ptr()),
      t);
}

/**
 * \brief A8W4 UP GEMM + SwiGLU7 + MXFP8 epilogue launcher (D=512, I=2048).
 */
template <int kBM, int kNS, int kGroupM, int kMinOcc>
void magi2_moe_gfx950_up8(
    tvm::ffi::TensorView hq,
    tvm::ffi::TensorView hs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView wgu_sh,
    tvm::ffi::TensorView wgus_sh,
    tvm::ffi::TensorView order,
    tvm::ffi::TensorView off,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView tile_e,
    tvm::ffi::TensorView tile_m0,
    tvm::ffi::TensorView n_tiles,
    float neg_alpha_log2e,
    float g_floor,
    float limit,
    int32_t top_k) {
  using namespace host;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto m_slots = SymbolicSize{"m_slots"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto tile_cap = SymbolicSize{"tile_cap"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_tokens, kHeadDim}), {xq});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_tokens, kHeadDim / 32}), {xs});
  check_moe_tensors<uint8_t, 16>(
      device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64, 16}), {wgu_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64}), {wgus_sh});
  check_moe_tensors<int32_t>(device, TensorMatcher({m_slots}), {order});
  check_moe_tensors<int32_t>(device, TensorMatcher({num_experts}), {off, cnt});
  check_moe_tensors<int32_t>(device, TensorMatcher({tile_cap}), {tile_e, tile_m0});
  check_moe_tensors<int32_t>(device, TensorMatcher({1}), {n_tiles});
  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({m_slots, kInterSize}), {hq});
  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({m_slots, kInterSize / 32}), {hs});

  CHECK_HOST(top_k > 0 && m_slots.unwrap() == num_tokens.unwrap() * top_k)
      << "up8: m_slots mismatch m_slots=" << m_slots.unwrap() << " T=" << num_tokens.unwrap() << " top_k=" << top_k;
  const int64_t max_tiles = tile_cap.unwrap();
  if (max_tiles == 0 || m_slots.unwrap() == 0) return;

  constexpr int64_t kNumPn = (kInterSize / 128) / kNS;
  const int64_t grid = max_tiles * kNumPn;
  CHECK_HOST(grid <= INT32_MAX) << "up8: grid overflow " << grid;
  LaunchKernel(static_cast<uint32_t>(grid), 512, device.unwrap())(
      up8_kernel<kBM, kNS, kGroupM, kMinOcc>,
      static_cast<const uint8_t*>(xq.data_ptr()),
      static_cast<const uint8_t*>(xs.data_ptr()),
      static_cast<const u32x4*>(wgu_sh.data_ptr()),
      static_cast<const uint8_t*>(wgus_sh.data_ptr()),
      static_cast<const int32_t*>(order.data_ptr()),
      static_cast<const int32_t*>(off.data_ptr()),
      static_cast<const int32_t*>(cnt.data_ptr()),
      static_cast<const int32_t*>(tile_e.data_ptr()),
      static_cast<const int32_t*>(tile_m0.data_ptr()),
      static_cast<const int32_t*>(n_tiles.data_ptr()),
      static_cast<uint8_t*>(hq.data_ptr()),
      static_cast<uint8_t*>(hs.data_ptr()),
      neg_alpha_log2e,
      g_floor,
      limit,
      top_k);
}

/**
 * \brief A8W4 DN GEMM launcher (D=512, I=2048).
 */
void magi2_moe_gfx950_dn8(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView hq,
    tvm::ffi::TensorView hs,
    tvm::ffi::TensorView w2_sh,
    tvm::ffi::TensorView w2s_sh,
    tvm::ffi::TensorView order,
    tvm::ffi::TensorView off,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView tile_e,
    tvm::ffi::TensorView tile_m0,
    tvm::ffi::TensorView n_tiles) {
  using namespace host;
  auto m_slots = SymbolicSize{"m_slots"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto tile_cap = SymbolicSize{"tile_cap"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({m_slots, kInterSize}), {hq});
  check_moe_tensors<uint8_t>(device, TensorMatcher({m_slots, kInterSize / 32}), {hs});
  check_moe_tensors<uint8_t, 16>(
      device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64, 16}), {w2_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64}), {w2s_sh});
  check_moe_tensors<int32_t>(device, TensorMatcher({m_slots}), {order});
  check_moe_tensors<int32_t>(device, TensorMatcher({num_experts}), {off, cnt});
  check_moe_tensors<int32_t>(device, TensorMatcher({tile_cap}), {tile_e, tile_m0});
  check_moe_tensors<int32_t>(device, TensorMatcher({1}), {n_tiles});
  check_moe_tensors<bf16_t, 16>(device, TensorMatcher({m_slots, kHeadDim}), {y});

  const int64_t max_tiles = tile_cap.unwrap();
  if (max_tiles == 0 || m_slots.unwrap() == 0) return;
  CHECK_HOST(max_tiles <= INT32_MAX) << "dn8: grid overflow " << max_tiles;
  LaunchKernel(static_cast<uint32_t>(max_tiles), 1024, device.unwrap())(
      dn8_kernel,
      static_cast<const uint8_t*>(hq.data_ptr()),
      static_cast<const uint8_t*>(hs.data_ptr()),
      static_cast<const u32x4*>(w2_sh.data_ptr()),
      static_cast<const uint8_t*>(w2s_sh.data_ptr()),
      static_cast<const int32_t*>(order.data_ptr()),
      static_cast<const int32_t*>(off.data_ptr()),
      static_cast<const int32_t*>(cnt.data_ptr()),
      static_cast<const int32_t*>(tile_e.data_ptr()),
      static_cast<const int32_t*>(tile_m0.data_ptr()),
      static_cast<const int32_t*>(n_tiles.data_ptr()),
      static_cast<bf16_t*>(y.data_ptr()));
}

/**
 * \brief Preshuffle rowwise FP8 w13 into gfx950 MFMA layout.
 */
void magi2_moe_gfx950_preshuffle_up_fp8(tvm::ffi::TensorView wgu_sh, tvm::ffi::TensorView w13_q) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_experts, 2 * kInterSize, kHeadDim}), {w13_q});
  check_moe_tensors<uint8_t, 32>(
      device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64, 32}), {wgu_sh});

  const int64_t e = num_experts.unwrap();
  if (e == 0) return;
  const int64_t blocks = e * (kInterSize / 32) * (kHeadDim / 128) * 4;
  CHECK_HOST(blocks <= INT32_MAX) << "preshuffle_up_fp8: grid overflow " << blocks;
  LaunchKernel(static_cast<uint32_t>(blocks), 64, device.unwrap())(
      preshuffle_up_fp8_kernel,
      static_cast<const uint8_t*>(w13_q.data_ptr()),
      static_cast<u32x8*>(wgu_sh.data_ptr()),
      static_cast<int32_t>(e));
}

/**
 * \brief Preshuffle rowwise FP8 w2 into gfx950 MFMA layout.
 */
void magi2_moe_gfx950_preshuffle_dn_fp8(tvm::ffi::TensorView w2_sh, tvm::ffi::TensorView w2_q) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_experts, kHeadDim, kInterSize}), {w2_q});
  check_moe_tensors<uint8_t, 32>(
      device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64, 32}), {w2_sh});

  const int64_t e = num_experts.unwrap();
  if (e == 0) return;
  const int64_t blocks = e * (kInterSize / 128) * (kHeadDim / 16);
  CHECK_HOST(blocks <= INT32_MAX) << "preshuffle_dn_fp8: grid overflow " << blocks;
  LaunchKernel(static_cast<uint32_t>(blocks), 64, device.unwrap())(
      preshuffle_dn_fp8_kernel,
      static_cast<const uint8_t*>(w2_q.data_ptr()),
      static_cast<u32x8*>(w2_sh.data_ptr()),
      static_cast<int32_t>(e));
}

/**
 * \brief Quantize [T, 512] BF16 tokens to rowwise FP8 E4M3FN.
 */
void magi2_moe_gfx950_quant_fp8_row_d512(tvm::ffi::TensorView xq, tvm::ffi::TensorView xs, tvm::ffi::TensorView x) {
  using namespace host;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto x_stride = SymbolicSize{"x_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({num_tokens, kHeadDim})  //
      .with_strides({x_stride, 1})
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(x);
  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_tokens, kHeadDim}), {xq});
  check_moe_tensors<float>(device, TensorMatcher({num_tokens}), {xs});

  const int64_t t = num_tokens.unwrap();
  if (t == 0) return;
  const uint32_t grid = static_cast<uint32_t>(div_ceil(t, int64_t{4}));
  LaunchKernel(grid, 256, device.unwrap())(
      quant_fp8_row_d512_kernel,
      static_cast<const uint16_t*>(x.data_ptr()),
      x_stride.unwrap(),
      static_cast<uint8_t*>(xq.data_ptr()),
      static_cast<float*>(xs.data_ptr()),
      t);
}

/**
 * \brief Native FP8 A8W8 UP GEMM + SwiGLU7 + static-scale FP8 epilogue launcher (D=512, I=2048).
 */
void magi2_moe_gfx950_up_fp8(
    tvm::ffi::TensorView hq,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView wgu_sh,
    tvm::ffi::TensorView w13_s,
    tvm::ffi::TensorView order,
    tvm::ffi::TensorView off,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView tile_e,
    tvm::ffi::TensorView tile_m0,
    tvm::ffi::TensorView n_tiles,
    float neg_alpha_log2e,
    float g_floor,
    float limit,
    float inv_h_scale,
    int32_t top_k) {
  using namespace host;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto m_slots = SymbolicSize{"m_slots"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto tile_cap = SymbolicSize{"tile_cap"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({num_tokens, kHeadDim}), {xq});
  check_moe_tensors<float>(device, TensorMatcher({num_tokens}), {xs});
  check_moe_tensors<uint8_t, 32>(
      device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64, 32}), {wgu_sh});
  check_moe_tensors<float>(device, TensorMatcher({num_experts, 2 * kInterSize}), {w13_s});
  check_moe_tensors<int32_t>(device, TensorMatcher({m_slots}), {order});
  check_moe_tensors<int32_t>(device, TensorMatcher({num_experts}), {off, cnt});
  check_moe_tensors<int32_t>(device, TensorMatcher({tile_cap}), {tile_e, tile_m0});
  check_moe_tensors<int32_t>(device, TensorMatcher({1}), {n_tiles});
  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({m_slots, kInterSize}), {hq});

  CHECK_HOST(top_k > 0 && m_slots.unwrap() == num_tokens.unwrap() * top_k)
      << "up_fp8: m_slots mismatch m_slots=" << m_slots.unwrap() << " T=" << num_tokens.unwrap() << " top_k=" << top_k;
  const int64_t max_tiles = tile_cap.unwrap();
  if (max_tiles == 0 || m_slots.unwrap() == 0) return;
  CHECK_HOST(max_tiles <= INT32_MAX) << "up_fp8: grid overflow " << max_tiles;
  LaunchKernel(static_cast<uint32_t>(max_tiles), 1024, device.unwrap())(
      up_fp8_kernel,
      static_cast<const uint8_t*>(xq.data_ptr()),
      static_cast<const float*>(xs.data_ptr()),
      static_cast<const u32x8*>(wgu_sh.data_ptr()),
      static_cast<const float*>(w13_s.data_ptr()),
      static_cast<const int32_t*>(order.data_ptr()),
      static_cast<const int32_t*>(off.data_ptr()),
      static_cast<const int32_t*>(cnt.data_ptr()),
      static_cast<const int32_t*>(tile_e.data_ptr()),
      static_cast<const int32_t*>(tile_m0.data_ptr()),
      static_cast<const int32_t*>(n_tiles.data_ptr()),
      static_cast<uint8_t*>(hq.data_ptr()),
      neg_alpha_log2e,
      g_floor,
      limit,
      inv_h_scale,
      top_k);
}

/**
 * \brief Native FP8 A8W8 DN GEMM launcher (D=512, I=2048).
 */
void magi2_moe_gfx950_dn_fp8(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView hq,
    tvm::ffi::TensorView w2_sh,
    tvm::ffi::TensorView w2_s,
    tvm::ffi::TensorView order,
    tvm::ffi::TensorView off,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView tile_e,
    tvm::ffi::TensorView tile_m0,
    tvm::ffi::TensorView n_tiles,
    float h_scale) {
  using namespace host;
  auto m_slots = SymbolicSize{"m_slots"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto tile_cap = SymbolicSize{"tile_cap"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<uint8_t, 16>(device, TensorMatcher({m_slots, kInterSize}), {hq});
  check_moe_tensors<uint8_t, 32>(
      device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64, 32}), {w2_sh});
  check_moe_tensors<float>(device, TensorMatcher({num_experts, kHeadDim}), {w2_s});
  check_moe_tensors<int32_t>(device, TensorMatcher({m_slots}), {order});
  check_moe_tensors<int32_t>(device, TensorMatcher({num_experts}), {off, cnt});
  check_moe_tensors<int32_t>(device, TensorMatcher({tile_cap}), {tile_e, tile_m0});
  check_moe_tensors<int32_t>(device, TensorMatcher({1}), {n_tiles});
  check_moe_tensors<bf16_t, 16>(device, TensorMatcher({m_slots, kHeadDim}), {y});

  const int64_t max_tiles = tile_cap.unwrap();
  if (max_tiles == 0 || m_slots.unwrap() == 0) return;
  CHECK_HOST(max_tiles <= INT32_MAX) << "dn_fp8: grid overflow " << max_tiles;
  LaunchKernel(static_cast<uint32_t>(max_tiles), 1024, device.unwrap())(
      dn_fp8_kernel,
      static_cast<const uint8_t*>(hq.data_ptr()),
      static_cast<const u32x8*>(w2_sh.data_ptr()),
      static_cast<const float*>(w2_s.data_ptr()),
      static_cast<const int32_t*>(order.data_ptr()),
      static_cast<const int32_t*>(off.data_ptr()),
      static_cast<const int32_t*>(cnt.data_ptr()),
      static_cast<const int32_t*>(tile_e.data_ptr()),
      static_cast<const int32_t*>(tile_m0.data_ptr()),
      static_cast<const int32_t*>(n_tiles.data_ptr()),
      static_cast<bf16_t*>(y.data_ptr()),
      h_scale);
}

/**
 * \brief Dequantize active (or all) preshuffled OCP MXFP4 wgu experts to interleaved BF16 w13 [E, 2I, D].
 */
void magi2_moe_gfx950_dequant_w13_mxfp4(
    tvm::ffi::TensorView w13_out,
    tvm::ffi::TensorView wgu_sh,
    tvm::ffi::TensorView wgus_sh,
    tvm::ffi::TensorView active_counts) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto act_len = SymbolicSize{"act_len"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<bf16_t, 16>(device, TensorMatcher({num_experts, 2 * kInterSize, kHeadDim}), {w13_out});
  check_moe_tensors<uint8_t, 16>(
      device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64, 16}), {wgu_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, kInterSize / 32, kHeadDim / 128, 4, 64}), {wgus_sh});
  check_moe_tensors<int32_t>(device, TensorMatcher({act_len}), {active_counts});

  const int64_t e = num_experts.unwrap();
  const int64_t alen = act_len.unwrap();
  CHECK_HOST(alen == 0 || alen == e) << "dequant_w13_mxfp4: active_counts len=" << alen << " != E=" << e;
  if (e == 0) return;
  const int64_t blocks_per_expert = (kInterSize / 32) * (kHeadDim / 128) * 4;
  CHECK_HOST(e <= static_cast<int64_t>(UINT32_MAX / 64u) / blocks_per_expert)
      << "dequant_w13_mxfp4: grid overflow for E=" << e;
  const int64_t total_blocks = e * blocks_per_expert;
  const int32_t* act_ptr = (alen == 0) ? nullptr : static_cast<const int32_t*>(active_counts.data_ptr());
  LaunchKernel(static_cast<uint32_t>(total_blocks), 64, device.unwrap())(
      dequant_up_mxfp4_kernel,
      static_cast<const u32x4*>(wgu_sh.data_ptr()),
      static_cast<const uint8_t*>(wgus_sh.data_ptr()),
      act_ptr,
      static_cast<uint16_t*>(w13_out.data_ptr()),
      static_cast<int32_t>(e),
      kInterSize,
      kHeadDim);
}

/**
 * \brief Dequantize active (or all) preshuffled OCP MXFP4 w2 experts to BF16 w2 [E, D, I].
 */
void magi2_moe_gfx950_dequant_w2_mxfp4(
    tvm::ffi::TensorView w2_out,
    tvm::ffi::TensorView w2_sh,
    tvm::ffi::TensorView w2s_sh,
    tvm::ffi::TensorView active_counts) {
  using namespace host;
  auto num_experts = SymbolicSize{"num_experts"};
  auto act_len = SymbolicSize{"act_len"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  check_moe_tensors<bf16_t, 16>(device, TensorMatcher({num_experts, kHeadDim, kInterSize}), {w2_out});
  check_moe_tensors<uint8_t, 16>(
      device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64, 16}), {w2_sh});
  check_moe_tensors<uint8_t>(device, TensorMatcher({num_experts, kInterSize / 128, kHeadDim / 16, 64}), {w2s_sh});
  check_moe_tensors<int32_t>(device, TensorMatcher({act_len}), {active_counts});

  const int64_t e = num_experts.unwrap();
  const int64_t alen = act_len.unwrap();
  CHECK_HOST(alen == 0 || alen == e) << "dequant_w2_mxfp4: active_counts len=" << alen << " != E=" << e;
  if (e == 0) return;
  const int64_t blocks_per_expert = (kInterSize / 128) * (kHeadDim / 16);
  CHECK_HOST(e <= static_cast<int64_t>(UINT32_MAX / 64u) / blocks_per_expert)
      << "dequant_w2_mxfp4: grid overflow for E=" << e;
  const int64_t total_blocks = e * blocks_per_expert;
  const int32_t* act_ptr = (alen == 0) ? nullptr : static_cast<const int32_t*>(active_counts.data_ptr());
  LaunchKernel(static_cast<uint32_t>(total_blocks), 64, device.unwrap())(
      dequant_dn_mxfp4_kernel,
      static_cast<const u32x4*>(w2_sh.data_ptr()),
      static_cast<const uint8_t*>(w2s_sh.data_ptr()),
      act_ptr,
      static_cast<uint16_t*>(w2_out.data_ptr()),
      static_cast<int32_t>(e),
      kHeadDim,
      kInterSize);
}

}  // namespace sglang
