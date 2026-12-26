// SPDX-License-Identifier: Apache-2.0
// Zero-SMEM bit-exact fused 3-axis QK-RMSNorm + 3D rotate-half RoPE + V BNSD
// layout transform for SenseNova-U1 (head_dim = 128: t=64, h=32, w=32).
//
// Matches SGLang's JIT `rmsnorm.cuh` (D=64, vec_bytes=32, threads_per_row=4,
// cast_x_before_out_mul=true) and eager BF16 `(x * cos) + (rotate_half(x) * sin)`
// rounding boundaries bit-for-bit (`torch.equal == True`).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace sensenova_qk_rope {

struct Params {
  const void* __restrict__ q;
  const void* __restrict__ k;
  const void* __restrict__ v;
  const void* __restrict__ w_qt;
  const void* __restrict__ w_qhw;
  const void* __restrict__ w_kt;
  const void* __restrict__ w_khw;
  const void* __restrict__ cos_t;
  const void* __restrict__ sin_t;
  const void* __restrict__ cos_h;
  const void* __restrict__ sin_h;
  const void* __restrict__ cos_w;
  const void* __restrict__ sin_w;
  void* __restrict__ q_out;
  void* __restrict__ k_out;
  void* __restrict__ v_out;
  int64_t batch;
  int64_t seq_len;
  int64_t num_q_heads;
  int64_t num_kv_heads;
  float eps;
};

constexpr int kHeadDim = 128;
#if SGL_ARCH_BLACKWELL_OR_GREATER
constexpr int kVecPacks = 8;        // 16 bf16 = 32 bytes (matches rmsnorm.cuh SM100+ D=64)
constexpr int kThreadsPerHalf = 4;  // 64 / 16 = 4
constexpr int kThreadShift = 3;     // log2(kThreadsPerHead = 8)
#else
constexpr int kVecPacks = 4;        // 8 bf16 = 16 bytes (matches rmsnorm.cuh SM80/SM90 D=64)
constexpr int kThreadsPerHalf = 8;  // 64 / 8 = 8
constexpr int kThreadShift = 4;     // log2(kThreadsPerHead = 16)
#endif
constexpr int kThreadsPerHead = kThreadsPerHalf * 2;
constexpr int kHeadsPerCTA = 256 / kThreadsPerHead;
constexpr int kNumThreads = kThreadsPerHead * kHeadsPerCTA;  // 256

template <bool kOutputBNSD>
__global__ __launch_bounds__(kNumThreads) void qknorm_3d_rope_kernel(const Params __grid_constant__ params) {
  using namespace device;
  using T = bf16_t;
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, kVecPacks>;
  constexpr bool kMixedFMA = SGL_ARCH_BLACKWELL_OR_GREATER;

  const int64_t head_in_cta = threadIdx.x >> kThreadShift;
  const int t_in_head = threadIdx.x & (kThreadsPerHead - 1);
  const int64_t head_global = static_cast<int64_t>(blockIdx.x) * kHeadsPerCTA + head_in_cta;

  const int64_t total_heads = params.num_q_heads + 2 * params.num_kv_heads;
  const int64_t total_work = params.batch * params.seq_len * total_heads;
  if (head_global >= total_work) return;

  const int64_t bs = head_global / total_heads;
  const int64_t rem = head_global - bs * total_heads;
  const int64_t b = bs / params.seq_len;
  const int64_t s = bs - b * params.seq_len;

  // V head: pure 32-byte coalesced layout copy into BNSD (or BSND)
  if (rem >= params.num_q_heads + params.num_kv_heads) {
    const int64_t h = rem - params.num_q_heads - params.num_kv_heads;
    const int64_t in_elem = (bs * params.num_kv_heads + h) * kHeadDim;
    const int64_t out_elem = kOutputBNSD ? (((b * params.num_kv_heads + h) * params.seq_len + s) * kHeadDim) : in_elem;
    vec_t vv;
    vv.load(pointer::offset<T>(params.v, in_elem), t_in_head);
    vv.store(pointer::offset<T>(params.v_out, out_elem), t_in_head);
    return;
  }

  const bool is_q = (rem < params.num_q_heads);
  const int64_t h = is_q ? rem : (rem - params.num_q_heads);
  const int64_t n_heads = is_q ? params.num_q_heads : params.num_kv_heads;
  const void* src_base = is_q ? params.q : params.k;
  void* dst_base = is_q ? params.q_out : params.k_out;
  const void* w_base =
      (t_in_head < kThreadsPerHalf) ? (is_q ? params.w_qt : params.w_kt) : (is_q ? params.w_qhw : params.w_khw);

  const int64_t in_elem = (bs * n_heads + h) * kHeadDim;
  const int64_t out_elem = kOutputBNSD ? (((b * n_heads + h) * params.seq_len + s) * kHeadDim) : in_elem;

  vec_t x;
  x.load(pointer::offset<T>(src_base, in_elem), t_in_head);
  vec_t w;
  w.load(w_base, t_in_head & (kThreadsPerHalf - 1));

  // Exact match to `rmsnorm.cuh` (D=64, cast_x_before_out_mul=true):
  // SM100+: vec_bytes=32, threads_per_row=4; SM80/SM90: vec_bytes=16, threads_per_row=8.
  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (int j = 0; j < kVecPacks; ++j) {
    if constexpr (kMixedFMA) {
      const auto& e = unpack(x[j]);
      acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
      acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
    } else {
      const auto v = cast<fp32x2_t>(x[j]);
      acc0 = fmaf(v.x, v.x, acc0);
      acc1 = fmaf(v.y, v.y, acc1);
    }
  }
  const float sum = warp::reduce_sum<kThreadsPerHalf>(acc0 + acc1);
  const float r = math::rsqrt(sum * (1.0f / 64.0f) + params.eps);

  vec_t xn;
#pragma unroll
  for (int j = 0; j < kVecPacks; ++j) {
    auto v = cast<fp32x2_t>(x[j]);
    const auto wg = cast<fp32x2_t>(w[j]);
    v = cast<fp32x2_t>(cast<T2>(fp32x2_t{v.x * r, v.y * r}));
    xn[j] = cast<T2>(fp32x2_t{v.x * wg.x, v.y * wg.y});
  }

  // Load 3-axis cos/sin slice (`kVecPacks * 2` bf16 per thread)
  constexpr int kHalfT = kThreadsPerHalf / 2;
  constexpr int kQuarterT = kThreadsPerHalf / 4;
  const void* cos_ptr;
  const void* sin_ptr;
  int cs_vec_idx;
  int xor_mask;
  float partner_sign;
  if (t_in_head < kThreadsPerHalf) {
    cos_ptr = pointer::offset<T>(params.cos_t, bs * 64);
    sin_ptr = pointer::offset<T>(params.sin_t, bs * 64);
    cs_vec_idx = t_in_head;
    xor_mask = kHalfT;
    partner_sign = (cs_vec_idx < kHalfT) ? -1.0f : 1.0f;
  } else if (t_in_head < kThreadsPerHalf + kHalfT) {
    cos_ptr = pointer::offset<T>(params.cos_h, bs * 32);
    sin_ptr = pointer::offset<T>(params.sin_h, bs * 32);
    cs_vec_idx = t_in_head - kThreadsPerHalf;
    xor_mask = kQuarterT;
    partner_sign = (cs_vec_idx < kQuarterT) ? -1.0f : 1.0f;
  } else {
    cos_ptr = pointer::offset<T>(params.cos_w, bs * 32);
    sin_ptr = pointer::offset<T>(params.sin_w, bs * 32);
    cs_vec_idx = t_in_head - (kThreadsPerHalf + kHalfT);
    xor_mask = kQuarterT;
    partner_sign = (cs_vec_idx < kQuarterT) ? -1.0f : 1.0f;
  }

  vec_t cos_v;
  vec_t sin_v;
  cos_v.load(cos_ptr, cs_vec_idx);
  sin_v.load(sin_ptr, cs_vec_idx);

  // Bit-exact rotate-half via symmetric butterfly warp shuffle
  vec_t out;
#pragma unroll
  for (int j = 0; j < kVecPacks; ++j) {
    const uint32_t self_u32 = *reinterpret_cast<const uint32_t*>(&xn[j]);
    const uint32_t partner_u32 = __shfl_xor_sync(0xffffffffu, self_u32, xor_mask);
    const T2 partner_t2 = *reinterpret_cast<const T2*>(&partner_u32);

    const auto xv = cast<fp32x2_t>(xn[j]);
    const auto pv = cast<fp32x2_t>(partner_t2);
    const auto cv = cast<fp32x2_t>(cos_v[j]);
    const auto sv = cast<fp32x2_t>(sin_v[j]);

    // Round each product to bf16 before fp32 add, matching eager `(x * cos) + (rotate_half(x) * sin)`.
    const auto p1 = cast<fp32x2_t>(cast<T2>(fp32x2_t{xv.x * cv.x, xv.y * cv.y}));
    const auto p2 = cast<fp32x2_t>(cast<T2>(fp32x2_t{(partner_sign * pv.x) * sv.x, (partner_sign * pv.y) * sv.y}));
    out[j] = cast<T2>(fp32x2_t{p1.x + p2.x, p1.y + p2.y});
  }

  out.store(pointer::offset<T>(dst_base, out_elem), t_in_head);
}

template <bool kOutputBNSD>
struct SenseNovaQKNorm3DRoPEKernel {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView w_qt,
      const tvm::ffi::TensorView w_qhw,
      const tvm::ffi::TensorView w_kt,
      const tvm::ffi::TensorView w_khw,
      const tvm::ffi::TensorView cos_t,
      const tvm::ffi::TensorView sin_t,
      const tvm::ffi::TensorView cos_h,
      const tvm::ffi::TensorView sin_h,
      const tvm::ffi::TensorView cos_w,
      const tvm::ffi::TensorView sin_w,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView k_out,
      const tvm::ffi::TensorView v_out,
      double eps) {
    using namespace host;
    const int64_t batch = q.size(0);
    const int64_t seq_len = q.size(1);
    const int64_t num_q_heads = q.size(2);
    const int64_t num_kv_heads = k.size(2);
    const int64_t total_work = batch * seq_len * (num_q_heads + 2 * num_kv_heads);
    if (total_work == 0) return;

    Params params{
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        w_qt.data_ptr(),
        w_qhw.data_ptr(),
        w_kt.data_ptr(),
        w_khw.data_ptr(),
        cos_t.data_ptr(),
        sin_t.data_ptr(),
        cos_h.data_ptr(),
        sin_h.data_ptr(),
        cos_w.data_ptr(),
        sin_w.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        batch,
        seq_len,
        num_q_heads,
        num_kv_heads,
        static_cast<float>(eps),
    };

    const uint32_t num_blocks = static_cast<uint32_t>(div_ceil(total_work, int64_t{kHeadsPerCTA}));
    LaunchKernel(num_blocks, kNumThreads, q.device())(qknorm_3d_rope_kernel<kOutputBNSD>, params);
  }
};

}  // namespace sensenova_qk_rope

}  // namespace sglang
