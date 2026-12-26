// Bit-exact zero-smem warp-shuffle Gemma3 RMSNorm, sandwich post-norm+add+pre-norm,
// and fused QK-RMSNorm+RoPE(head_dim=256) CUDA kernels for LTX-2 / LTX-2.3 Gemma3.
//
// Matches PyTorch ATen `Reduce.cuh` (`block_width = 32`, `input_vec_size = 4`,
// `MeanOps` factor multiply + `rsqrtf`) for rows >= 16 and D % 128 == 0,
// achieving 100% bitwise equality with eager `Gemma3RMSNorm` and `_rotate_half`.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace gemma3_rmsnorm_rope {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kBlockThreads = kWarpSize * kWarpsPerBlock;

SGL_DEVICE float warp_reduce_mean_rsqrt(float acc0, float acc1, float acc2, float acc3, int lane, int D, float eps) {
  float val = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  float inv = 0.0f;
  if (lane == 0) {
    const float mean = __fmul_rn(val, 1.0f / static_cast<float>(D));
    inv = rsqrtf(__fadd_rn(mean, eps));
  }
  return __shfl_sync(0xffffffffu, inv, 0);
}

SGL_DEVICE uint2 apply_norm_vec4(uint2 rx, uint2 rw, float inv) {
  const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&rx.x);
  const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&rx.y);
  const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&rw.x);
  const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&rw.y);
  __nv_bfloat162 y0, y1;
  y0.x = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(x0.x), inv), __fadd_rn(1.0f, __bfloat162float(w0.x))));
  y0.y = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(x0.y), inv), __fadd_rn(1.0f, __bfloat162float(w0.y))));
  y1.x = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(x1.x), inv), __fadd_rn(1.0f, __bfloat162float(w1.x))));
  y1.y = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(x1.y), inv), __fadd_rn(1.0f, __bfloat162float(w1.y))));
  uint2 ry;
  ry.x = *reinterpret_cast<const uint32_t*>(&y0);
  ry.y = *reinterpret_cast<const uint32_t*>(&y1);
  return ry;
}

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int D,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* xr = x + row * D;
  __nv_bfloat16* yr = out + row * D;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int base = lane * 4; base < D; base += 128) {
    const uint2 rx = *reinterpret_cast<const uint2*>(xr + base);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&rx.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&rx.y);
    const float v0 = __bfloat162float(p0.x), v1 = __bfloat162float(p0.y);
    const float v2 = __bfloat162float(p1.x), v3 = __bfloat162float(p1.y);
    acc0 = __fadd_rn(acc0, __fmul_rn(v0, v0));
    acc1 = __fadd_rn(acc1, __fmul_rn(v1, v1));
    acc2 = __fadd_rn(acc2, __fmul_rn(v2, v2));
    acc3 = __fadd_rn(acc3, __fmul_rn(v3, v3));
  }
  const float inv = warp_reduce_mean_rsqrt(acc0, acc1, acc2, acc3, lane, D, eps);

  for (int base = lane * 4; base < D; base += 128) {
    const uint2 rx = *reinterpret_cast<const uint2*>(xr + base);
    const uint2 rw = *reinterpret_cast<const uint2*>(w + base);
    *reinterpret_cast<uint2*>(yr + base) = apply_norm_vec4(rx, rw, inv);
  }
}

// Fuses post_attention_layernorm(x) + residual -> res_out, then pre_feedforward_layernorm(res_out) -> norm_out.
__global__ void post_norm_add_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    int64_t rows,
    int D,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* xr = x + row * D;
  const __nv_bfloat16* rr = res_in + row * D;
  __nv_bfloat16* ror = res_out + row * D;
  __nv_bfloat16* nor = norm_out + row * D;

  // Pass 1: post_norm statistics on x
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int base = lane * 4; base < D; base += 128) {
    const uint2 rx = *reinterpret_cast<const uint2*>(xr + base);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&rx.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&rx.y);
    const float v0 = __bfloat162float(p0.x), v1 = __bfloat162float(p0.y);
    const float v2 = __bfloat162float(p1.x), v3 = __bfloat162float(p1.y);
    acc0 = __fadd_rn(acc0, __fmul_rn(v0, v0));
    acc1 = __fadd_rn(acc1, __fmul_rn(v1, v1));
    acc2 = __fadd_rn(acc2, __fmul_rn(v2, v2));
    acc3 = __fadd_rn(acc3, __fmul_rn(v3, v3));
  }
  const float inv1 = warp_reduce_mean_rsqrt(acc0, acc1, acc2, acc3, lane, D, eps);

  // Pass 2: compute res_out = bf16(res_in + bf16(post_norm(x))), store res_out,
  // and simultaneously accumulate pre_norm statistics on res_out in registers!
  float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;
  for (int base = lane * 4; base < D; base += 128) {
    const uint2 rx = *reinterpret_cast<const uint2*>(xr + base);
    const uint2 rw = *reinterpret_cast<const uint2*>(post_w + base);
    const uint2 rr_v = *reinterpret_cast<const uint2*>(rr + base);
    const uint2 pn = apply_norm_vec4(rx, rw, inv1);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&pn.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&pn.y);
    const __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(&rr_v.x);
    const __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(&rr_v.y);
    // Match aten bf16 add: fp32 add then round to bf16
    __nv_bfloat162 s0, s1;
    s0.x = __float2bfloat16(__fadd_rn(__bfloat162float(r0.x), __bfloat162float(p0.x)));
    s0.y = __float2bfloat16(__fadd_rn(__bfloat162float(r0.y), __bfloat162float(p0.y)));
    s1.x = __float2bfloat16(__fadd_rn(__bfloat162float(r1.x), __bfloat162float(p1.x)));
    s1.y = __float2bfloat16(__fadd_rn(__bfloat162float(r1.y), __bfloat162float(p1.y)));
    uint2 ro;
    ro.x = *reinterpret_cast<const uint32_t*>(&s0);
    ro.y = *reinterpret_cast<const uint32_t*>(&s1);
    *reinterpret_cast<uint2*>(ror + base) = ro;

    const float u0 = __bfloat162float(s0.x), u1 = __bfloat162float(s0.y);
    const float u2 = __bfloat162float(s1.x), u3 = __bfloat162float(s1.y);
    bcc0 = __fadd_rn(bcc0, __fmul_rn(u0, u0));
    bcc1 = __fadd_rn(bcc1, __fmul_rn(u1, u1));
    bcc2 = __fadd_rn(bcc2, __fmul_rn(u2, u2));
    bcc3 = __fadd_rn(bcc3, __fmul_rn(u3, u3));
  }
  const float inv2 = warp_reduce_mean_rsqrt(bcc0, bcc1, bcc2, bcc3, lane, D, eps);

  // Pass 3: write norm_out = pre_norm(res_out)
  for (int base = lane * 4; base < D; base += 128) {
    const uint2 ro = *reinterpret_cast<const uint2*>(ror + base);
    const uint2 rw2 = *reinterpret_cast<const uint2*>(pre_w + base);
    *reinterpret_cast<uint2*>(nor + base) = apply_norm_vec4(ro, rw2, inv2);
  }
}

SGL_DEVICE __nv_bfloat16
bf16_rope_pair(__nv_bfloat16 x_a, __nv_bfloat16 x_b, __nv_bfloat16 c, __nv_bfloat16 s, bool neg_b) {
  // Match eager bf16: q * cos + _rotate_half(q) * sin
  // Each op rounds to bf16 via fp32 opmath!
  const float fa = __bfloat162float(x_a);
  const float fb = neg_b ? -__bfloat162float(x_b) : __bfloat162float(x_b);
  const __nv_bfloat16 t0 = __float2bfloat16(__fmul_rn(fa, __bfloat162float(c)));
  const __nv_bfloat16 t1 = __float2bfloat16(__fmul_rn(fb, __bfloat162float(s)));
  return __float2bfloat16(__fadd_rn(__bfloat162float(t0), __bfloat162float(t1)));
}

// Single-launch bit-exact QK-RMSNorm + RoPE for head_dim = 256 reading directly
// from fused QKV [B, S, (num_q + 2*num_kv) * 256] and writing contiguous
// q_out [B, S, num_q, 256] and k_out [B, S, num_kv, 256].
// Because lane `l` loads `l*4` (lo) and `l*4 + 128` (hi), every lane already holds
// its exact rotate-half partner in registers (zero shuffle for RoPE, zero reload!).
__global__ void qk_rmsnorm_rope_256_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ cos_buf,
    const __nv_bfloat16* __restrict__ sin_buf,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int64_t num_tokens,
    int seq_len,
    int cos_rows,
    int num_q_heads,
    int num_kv_heads,
    int qkv_stride,
    float eps) {
  const int total_heads = num_q_heads + num_kv_heads;
  const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  const int64_t total_warps = num_tokens * total_heads;
  if (warp_id >= total_warps) return;

  const int lane = threadIdx.x & 31;
  const int64_t tok = warp_id / total_heads;
  const int h_idx = static_cast<int>(warp_id - tok * total_heads);
  const bool is_q = h_idx < num_q_heads;
  const int local_h = is_q ? h_idx : (h_idx - num_q_heads);

  const __nv_bfloat16* src = qkv + tok * qkv_stride + static_cast<int64_t>(h_idx) * 256;
  const __nv_bfloat16* w = is_q ? q_w : k_w;
  __nv_bfloat16* dst =
      is_q ? (q_out + (tok * num_q_heads + local_h) * 256) : (k_out + (tok * num_kv_heads + local_h) * 256);

  const int lo = lane * 4;
  const int hi = lo + 128;

  // Load both halves once into registers!
  const uint2 rx_lo = *reinterpret_cast<const uint2*>(src + lo);
  const uint2 rx_hi = *reinterpret_cast<const uint2*>(src + hi);
  const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&rx_lo.x);
  const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&rx_lo.y);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&rx_hi.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&rx_hi.y);

  const float fa0 = __bfloat162float(a0.x), fa1 = __bfloat162float(a0.y);
  const float fa2 = __bfloat162float(a1.x), fa3 = __bfloat162float(a1.y);
  const float fb0 = __bfloat162float(b0.x), fb1 = __bfloat162float(b0.y);
  const float fb2 = __bfloat162float(b1.x), fb3 = __bfloat162float(b1.y);

  const float acc0 = __fadd_rn(__fmul_rn(fa0, fa0), __fmul_rn(fb0, fb0));
  const float acc1 = __fadd_rn(__fmul_rn(fa1, fa1), __fmul_rn(fb1, fb1));
  const float acc2 = __fadd_rn(__fmul_rn(fa2, fa2), __fmul_rn(fb2, fb2));
  const float acc3 = __fadd_rn(__fmul_rn(fa3, fa3), __fmul_rn(fb3, fb3));
  const float inv = warp_reduce_mean_rsqrt(acc0, acc1, acc2, acc3, lane, 256, eps);

  const uint2 rw_lo = *reinterpret_cast<const uint2*>(w + lo);
  const uint2 rw_hi = *reinterpret_cast<const uint2*>(w + hi);
  const uint2 n_lo = apply_norm_vec4(rx_lo, rw_lo, inv);
  const uint2 n_hi = apply_norm_vec4(rx_hi, rw_hi, inv);

  const __nv_bfloat162 qlo0 = *reinterpret_cast<const __nv_bfloat162*>(&n_lo.x);
  const __nv_bfloat162 qlo1 = *reinterpret_cast<const __nv_bfloat162*>(&n_lo.y);
  const __nv_bfloat162 qhi0 = *reinterpret_cast<const __nv_bfloat162*>(&n_hi.x);
  const __nv_bfloat162 qhi1 = *reinterpret_cast<const __nv_bfloat162*>(&n_hi.y);

  // cos_buf / sin_buf are [cos_rows, seq_len, 256], where cos_rows is 1 or B.
  const int64_t cs_tok = (cos_rows == 1) ? (tok % seq_len) : tok;
  const __nv_bfloat16* c_row = cos_buf + cs_tok * 256;
  const __nv_bfloat16* s_row = sin_buf + cs_tok * 256;

  const uint2 rc_lo = *reinterpret_cast<const uint2*>(c_row + lo);
  const uint2 rc_hi = *reinterpret_cast<const uint2*>(c_row + hi);
  const uint2 rs_lo = *reinterpret_cast<const uint2*>(s_row + lo);
  const uint2 rs_hi = *reinterpret_cast<const uint2*>(s_row + hi);

  const __nv_bfloat162 clo0 = *reinterpret_cast<const __nv_bfloat162*>(&rc_lo.x);
  const __nv_bfloat162 clo1 = *reinterpret_cast<const __nv_bfloat162*>(&rc_lo.y);
  const __nv_bfloat162 chi0 = *reinterpret_cast<const __nv_bfloat162*>(&rc_hi.x);
  const __nv_bfloat162 chi1 = *reinterpret_cast<const __nv_bfloat162*>(&rc_hi.y);
  const __nv_bfloat162 slo0 = *reinterpret_cast<const __nv_bfloat162*>(&rs_lo.x);
  const __nv_bfloat162 slo1 = *reinterpret_cast<const __nv_bfloat162*>(&rs_lo.y);
  const __nv_bfloat162 shi0 = *reinterpret_cast<const __nv_bfloat162*>(&rs_hi.x);
  const __nv_bfloat162 shi1 = *reinterpret_cast<const __nv_bfloat162*>(&rs_hi.y);

  __nv_bfloat162 olo0, olo1, ohi0, ohi1;
  olo0.x = bf16_rope_pair(qlo0.x, qhi0.x, clo0.x, slo0.x, true);
  olo0.y = bf16_rope_pair(qlo0.y, qhi0.y, clo0.y, slo0.y, true);
  olo1.x = bf16_rope_pair(qlo1.x, qhi1.x, clo1.x, slo1.x, true);
  olo1.y = bf16_rope_pair(qlo1.y, qhi1.y, clo1.y, slo1.y, true);

  ohi0.x = bf16_rope_pair(qhi0.x, qlo0.x, chi0.x, shi0.x, false);
  ohi0.y = bf16_rope_pair(qhi0.y, qlo0.y, chi0.y, shi0.y, false);
  ohi1.x = bf16_rope_pair(qhi1.x, qlo1.x, chi1.x, shi1.x, false);
  ohi1.y = bf16_rope_pair(qhi1.y, qlo1.y, chi1.y, shi1.y, false);

  uint2 out_lo, out_hi;
  out_lo.x = *reinterpret_cast<const uint32_t*>(&olo0);
  out_lo.y = *reinterpret_cast<const uint32_t*>(&olo1);
  out_hi.x = *reinterpret_cast<const uint32_t*>(&ohi0);
  out_hi.y = *reinterpret_cast<const uint32_t*>(&ohi1);
  *reinterpret_cast<uint2*>(dst + lo) = out_lo;
  *reinterpret_cast<uint2*>(dst + hi) = out_hi;
}

struct Kernel {
  static void run_rmsnorm(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out, double eps) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R, D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(x).verify(out);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(w);
    const int64_t rows = R.unwrap();
    const int64_t dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % 128 == 0) << "dim must be a positive multiple of 128, got " << dim;
    if (rows == 0) return;
    const auto blocks = static_cast<uint32_t>(div_ceil(rows, static_cast<int64_t>(kWarpsPerBlock)));
    LaunchKernel(blocks, kBlockThreads, device.unwrap())(
        rmsnorm_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        static_cast<int>(dim),
        static_cast<float>(eps));
  }

  static void run_post_norm_add_pre_norm(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView res_in,
      tvm::ffi::TensorView post_w,
      tvm::ffi::TensorView pre_w,
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView norm_out,
      double eps) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R, D})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(x)
        .verify(res_in)
        .verify(res_out)
        .verify(norm_out);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(post_w).verify(pre_w);
    const int64_t rows = R.unwrap();
    const int64_t dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % 128 == 0) << "dim must be a positive multiple of 128, got " << dim;
    if (rows == 0) return;
    const auto blocks = static_cast<uint32_t>(div_ceil(rows, static_cast<int64_t>(kWarpsPerBlock)));
    LaunchKernel(blocks, kBlockThreads, device.unwrap())(
        post_norm_add_pre_norm_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        static_cast<const __nv_bfloat16*>(post_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(pre_w.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        rows,
        static_cast<int>(dim),
        static_cast<float>(eps));
  }

  static void run_qk_rmsnorm_rope_256(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_w,
      tvm::ffi::TensorView k_w,
      tvm::ffi::TensorView cos_buf,
      tvm::ffi::TensorView sin_buf,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      int64_t seq_len,
      int64_t num_q_heads,
      int64_t num_kv_heads,
      double eps) {
    using namespace host;
    auto T = SymbolicSize{"tokens"};
    auto QKV = SymbolicSize{"qkv_dim"};
    auto CR = SymbolicSize{"cos_rows"};
    auto S = SymbolicSize{"seq_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, QKV}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(qkv);
    TensorMatcher({256}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(q_w).verify(k_w);
    TensorMatcher({CR, S, 256})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(cos_buf)
        .verify(sin_buf);
    TensorMatcher({T, num_q_heads, 256}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(q_out);
    TensorMatcher({T, num_kv_heads, 256}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(k_out);
    const int64_t tokens = T.unwrap();
    const int64_t qkv_dim = QKV.unwrap();
    const int64_t cos_rows = CR.unwrap();
    CHECK_HOST(S.unwrap() == seq_len);
    CHECK_HOST(qkv_dim == (num_q_heads + 2 * num_kv_heads) * 256);
    CHECK_HOST(cos_rows == 1 || cos_rows * seq_len == tokens);
    if (tokens == 0) return;
    const int64_t total_warps = tokens * (num_q_heads + num_kv_heads);
    const auto blocks = static_cast<uint32_t>(div_ceil(total_warps, static_cast<int64_t>(kWarpsPerBlock)));
    LaunchKernel(blocks, kBlockThreads, device.unwrap())(
        qk_rmsnorm_rope_256_kernel,
        static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(q_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(k_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(cos_buf.data_ptr()),
        static_cast<const __nv_bfloat16*>(sin_buf.data_ptr()),
        static_cast<__nv_bfloat16*>(q_out.data_ptr()),
        static_cast<__nv_bfloat16*>(k_out.data_ptr()),
        tokens,
        static_cast<int>(seq_len),
        static_cast<int>(cos_rows),
        static_cast<int>(num_q_heads),
        static_cast<int>(num_kv_heads),
        static_cast<int>(qkv_dim),
        static_cast<float>(eps));
  }
};

}  // namespace gemma3_rmsnorm_rope

}  // namespace sglang
