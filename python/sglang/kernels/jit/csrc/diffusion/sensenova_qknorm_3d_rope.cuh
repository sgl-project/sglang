// SPDX-License-Identifier: Apache-2.0
// Zero-SMEM fused 3-axis QK-RMSNorm + 3D rotate-half RoPE CUDA kernel for
// SenseNova-U1 (head_dim = 128: t=64, h=32, w=32).

#pragma once

#if defined(USE_ROCM)
#error "sensenova_qknorm_3d_rope.cuh is CUDA-only"
#endif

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
#include <limits>
#include <type_traits>

namespace sglang {

namespace sensenova_qk_rope {

struct Params {
  const void* __restrict__ q;
  const void* __restrict__ k;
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
  int64_t batch;
  int64_t seq_len;
  int64_t cos_batch;
  int64_t num_q_heads;
  int64_t num_kv_heads;
  float eps;
};

constexpr int kHeadDim = 128;
#if SGL_ARCH_BLACKWELL_OR_GREATER
constexpr int kVecPacks = 8;        // 16 elements = 32 bytes (256-bit vectorized access)
constexpr int kThreadsPerHalf = 4;  // 64 / 16 = 4 threads per 64-element half
constexpr int kThreadShift = 3;     // log2(kThreadsPerHead = 8)
#else
constexpr int kVecPacks = 4;        // 8 elements = 16 bytes (128-bit vectorized access)
constexpr int kThreadsPerHalf = 8;  // 64 / 8 = 8 threads per 64-element half
constexpr int kThreadShift = 4;     // log2(kThreadsPerHead = 16)
#endif
constexpr int kThreadsPerHead = kThreadsPerHalf * 2;
constexpr int kHeadsPerCTA = 256 / kThreadsPerHead;
constexpr int kNumThreads = kThreadsPerHead * kHeadsPerCTA;  // 256

static_assert(kNumThreads % device::kWarpThreads == 0);
static_assert(device::kWarpThreads % kThreadsPerHead == 0);
static_assert(kThreadsPerHalf >= 4);

template <typename T, bool kOutputBNSD>
__global__ __launch_bounds__(kNumThreads) void qknorm_3d_rope_kernel(const Params __grid_constant__ params) {
  static_assert(std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>);
  using namespace device;
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, kVecPacks>;

  const int64_t head_in_cta = threadIdx.x >> kThreadShift;
  const int t_in_head = threadIdx.x & (kThreadsPerHead - 1);
  const int64_t head_global = static_cast<int64_t>(blockIdx.x) * kHeadsPerCTA + head_in_cta;

  const int64_t num_qk_heads = params.num_q_heads + params.num_kv_heads;
  const int64_t total_work = params.batch * params.seq_len * num_qk_heads;
  // Never early-return before warp shuffles: tail subwarps may hold inactive
  // heads alongside active heads when total_work is not a multiple of heads/warp.
  const bool active = head_global < total_work;

  vec_t x;
  vec_t w;
  void* dst_base = nullptr;
  int64_t out_elem = 0;
  int64_t cos_row = 0;

  if (active) {
    const int64_t bs = head_global / num_qk_heads;
    const int64_t rem = head_global - bs * num_qk_heads;
    const int64_t b = bs / params.seq_len;
    const int64_t s = bs - b * params.seq_len;
    cos_row = (params.cos_batch == 1) ? s : bs;

    const bool is_q = (rem < params.num_q_heads);
    const int64_t h = is_q ? rem : (rem - params.num_q_heads);
    const int64_t n_heads = is_q ? params.num_q_heads : params.num_kv_heads;
    const void* src_base = is_q ? params.q : params.k;
    dst_base = is_q ? params.q_out : params.k_out;
    const void* w_base =
        (t_in_head < kThreadsPerHalf) ? (is_q ? params.w_qt : params.w_kt) : (is_q ? params.w_qhw : params.w_khw);

    const int64_t in_elem = (bs * n_heads + h) * kHeadDim;
    out_elem = kOutputBNSD ? (((b * n_heads + h) * params.seq_len + s) * kHeadDim) : in_elem;

    x.load(pointer::offset<T>(src_base, in_elem), t_in_head);
    w.load(w_base, t_in_head & (kThreadsPerHalf - 1));
  } else {
    x.fill(T2{});
    w.fill(T2{});
  }

  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (int j = 0; j < kVecPacks; ++j) {
    if constexpr (std::is_same_v<T, bf16_t> && SGL_ARCH_BLACKWELL_OR_GREATER) {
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

  // 3-axis cos/sin slice mapping (t: 64, h: 32, w: 32)
  constexpr int kHalfT = kThreadsPerHalf / 2;
  constexpr int kQuarterT = kThreadsPerHalf / 4;
  int cs_vec_idx;
  int xor_mask;
  float partner_sign;
  if (t_in_head < kThreadsPerHalf) {
    cs_vec_idx = t_in_head;
    xor_mask = kHalfT;
    partner_sign = (cs_vec_idx < kHalfT) ? -1.0f : 1.0f;
  } else if (t_in_head < kThreadsPerHalf + kHalfT) {
    cs_vec_idx = t_in_head - kThreadsPerHalf;
    xor_mask = kQuarterT;
    partner_sign = (cs_vec_idx < kQuarterT) ? -1.0f : 1.0f;
  } else {
    cs_vec_idx = t_in_head - (kThreadsPerHalf + kHalfT);
    xor_mask = kQuarterT;
    partner_sign = (cs_vec_idx < kQuarterT) ? -1.0f : 1.0f;
  }

  vec_t cos_v;
  vec_t sin_v;
  if (active) {
    const void* cos_ptr;
    const void* sin_ptr;
    if (t_in_head < kThreadsPerHalf) {
      cos_ptr = pointer::offset<T>(params.cos_t, cos_row * 64);
      sin_ptr = pointer::offset<T>(params.sin_t, cos_row * 64);
    } else if (t_in_head < kThreadsPerHalf + kHalfT) {
      cos_ptr = pointer::offset<T>(params.cos_h, cos_row * 32);
      sin_ptr = pointer::offset<T>(params.sin_h, cos_row * 32);
    } else {
      cos_ptr = pointer::offset<T>(params.cos_w, cos_row * 32);
      sin_ptr = pointer::offset<T>(params.sin_w, cos_row * 32);
    }
    cos_v.load(cos_ptr, cs_vec_idx);
    sin_v.load(sin_ptr, cs_vec_idx);
  } else {
    cos_v.fill(T2{});
    sin_v.fill(T2{});
  }

  // Rotate-half via convergent symmetric butterfly warp shuffle
  vec_t out;
#pragma unroll
  for (int j = 0; j < kVecPacks; ++j) {
    const T2 partner_t2 = __shfl_xor_sync(warp::kFullMask, xn[j], xor_mask);
    const auto xv = cast<fp32x2_t>(xn[j]);
    const auto pv = cast<fp32x2_t>(partner_t2);
    const auto cv = cast<fp32x2_t>(cos_v[j]);
    const auto sv = cast<fp32x2_t>(sin_v[j]);

    out[j] = cast<T2>(fp32x2_t{
        fmaf(partner_sign * pv.x, sv.x, xv.x * cv.x),
        fmaf(partner_sign * pv.y, sv.y, xv.y * cv.y),
    });
  }

  if (active) {
    out.store(pointer::offset<T>(dst_base, out_elem), t_in_head);
  }
}

template <typename T, bool kOutputBNSD>
struct SenseNovaQKNorm3DRoPEKernel {
  static_assert(std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>);

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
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
      double eps) {
    using namespace host;
    using vec_t = device::AlignedVector<packed_t<T>, kVecPacks>;
    constexpr int64_t kAlign = static_cast<int64_t>(sizeof(vec_t));

    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq_len"};
    auto Bc = SymbolicSize{"cos_batch"};
    auto Hq = SymbolicSize{"num_q_heads"};
    auto Hkv = SymbolicSize{"num_kv_heads"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, S, Hq, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(q);
    TensorMatcher({B, S, Hkv, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(k);
    TensorMatcher({kHeadDim / 2})
        .with_dtype<T>()
        .with_device(device)
        .ensure_alignment(kAlign)
        .verify(w_qt)
        .verify(w_qhw)
        .verify(w_kt)
        .verify(w_khw);
    TensorMatcher({Bc, S, 64}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(cos_t).verify(sin_t);
    TensorMatcher({Bc, S, 32})
        .with_dtype<T>()
        .with_device(device)
        .ensure_alignment(kAlign)
        .verify(cos_h)
        .verify(sin_h)
        .verify(cos_w)
        .verify(sin_w);

    if constexpr (kOutputBNSD) {
      TensorMatcher({B, Hq, S, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(q_out);
      TensorMatcher({B, Hkv, S, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(k_out);
    } else {
      TensorMatcher({B, S, Hq, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(q_out);
      TensorMatcher({B, S, Hkv, kHeadDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(k_out);
    }

    const int64_t batch = B.unwrap();
    const int64_t seq_len = S.unwrap();
    const int64_t cos_batch = Bc.unwrap();
    const int64_t num_q_heads = Hq.unwrap();
    const int64_t num_kv_heads = Hkv.unwrap();
    RuntimeCheck(
        cos_batch == 1 || cos_batch == batch,
        "cos/sin batch dimension must be 1 or match q batch (",
        batch,
        "), got ",
        cos_batch);
    RuntimeCheck(eps >= 0.0, "eps must be non-negative, got ", eps);

    const int64_t total_work = batch * seq_len * (num_q_heads + num_kv_heads);
    if (total_work == 0) return;

    RuntimeCheck(
        q_out.data_ptr() != q.data_ptr() && q_out.data_ptr() != k.data_ptr() && k_out.data_ptr() != q.data_ptr() &&
            k_out.data_ptr() != k.data_ptr() && q_out.data_ptr() != k_out.data_ptr(),
        "sensenova_qknorm_3d_rope outputs must not alias inputs or each other");

    const int64_t num_blocks_i64 = div_ceil(total_work, int64_t{kHeadsPerCTA});
    RuntimeCheck(
        num_blocks_i64 <= std::numeric_limits<uint32_t>::max(),
        "sensenova_qknorm_3d_rope grid size exceeds uint32: ",
        num_blocks_i64);

    Params params{
        q.data_ptr(),     k.data_ptr(),     w_qt.data_ptr(),  w_qhw.data_ptr(), w_kt.data_ptr(),
        w_khw.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), cos_h.data_ptr(), sin_h.data_ptr(),
        cos_w.data_ptr(), sin_w.data_ptr(), q_out.data_ptr(), k_out.data_ptr(), batch,
        seq_len,          cos_batch,        num_q_heads,      num_kv_heads,     static_cast<float>(eps),
    };

    LaunchKernel(static_cast<uint32_t>(num_blocks_i64), kNumThreads, device.unwrap())(
        qknorm_3d_rope_kernel<T, kOutputBNSD>, params);
  }
};

}  // namespace sensenova_qk_rope

}  // namespace sglang
