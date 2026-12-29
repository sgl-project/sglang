// Bit-exact 128-wide RMSNorm + complex RoPE for Qwen-Image-2.1 attention prep.
//
// Eager chain reproduced for bf16 activations:
//   RMSNorm(cast_x_before_out_mul=True): var = mean(float(x)^2) in aten's
//   vectorized 128-wide fp32 mean order (aten lane t owns elements 4t..4t+3,
//   sums them left to right, then a 32-lane shuffle tree with offsets
//   16,8,4,2,1). Here 16 lanes hold a row, lane l owning aten lanes 2l and
//   2l+1, so the tree is lane offsets 8,4,2,1 and then one in-thread add,
//   inv = rsqrtf(var + eps), n = bf16(x * inv), o = bf16(n * w);
//   complex RoPE on interleaved pairs: out = view_as_real(complex(o) * rope),
//   with the FMA orientation PyTorch's complex64 multiply uses on this GPU
//   (kFuseRealSin, probed on the Python side).
// One launch handles the Q rows and the K rows (source -> destination, in place
// when they alias), copies the cached prefix K/V into rows [0:P] of the
// [B, P+S, H, 128] K/V buffers and, with kCopyV, the raw V rows into [P:P+S].
// A half-warp per row with 16-byte accesses and 32-bit work indices; Q/K rows go two at a time,
// both loaded before either computes.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <algorithm>
#include <bit>
#include <cstdint>

namespace sglang {

namespace qknorm_complex_rope {

constexpr int kHeadDim = 128;
constexpr int kRowLanes = 16;
constexpr int kLaneElems = kHeadDim / kRowLanes;  // 8 bf16 per lane: aten lanes 2l and 2l+1
constexpr uint32_t kThreads = 128;
constexpr uint32_t kRowsPerBlock = kThreads / kRowLanes;
constexpr uint32_t kMaxBlocks = 65535;
constexpr int64_t kVecAlignBytes = 16;

static_assert(kLaneElems == 8, "the aten mean replica assumes two 4-element groups per lane");

using RowVec = device::AlignedVector<bf16_t, kLaneElems>;  // 16 bytes
using RopeVec = device::AlignedVector<fp32_t, 4>;          // cos0 sin0 cos1 sin1

/// Strided [B, T, H, 128] tensor: element (b, t, h, d) lives at ptr + b*batch_stride + t*token_stride + h*128 + d.
struct Rows {
  const bf16_t* ptr;
  int64_t batch_stride;
  int64_t token_stride;
};

struct MutableRows {
  bf16_t* ptr;
  int64_t batch_stride;
  int64_t token_stride;
};

struct Params {
  Rows q_src;
  MutableRows q_dst;
  Rows k_src;
  MutableRows k_dst;  // [B, P+S, H, 128]; token rows land at P + s
  MutableRows v_dst;  // [B, P+S, H, 128]
  Rows v_src;         // read only with kCopyV
  const bf16_t* q_weight;
  const bf16_t* k_weight;
  const bf16_t* k_prefix;  // contiguous [B, P, H, 128]
  const bf16_t* v_prefix;  // contiguous [B, P, H, 128]
  const fp32_t* rope;      // [S, 128] = view_as_real of the complex64 [S, 64] table
  uint32_t batch;
  uint32_t seq;
  uint32_t heads;
  uint32_t prefix;
  uint32_t k_rows_enabled;  // 0 for the single-tensor entry point
  float eps;
};

SGL_DEVICE const bf16_t* row_ptr(const Rows& rows, int64_t b, int64_t t, int64_t h) {
  return rows.ptr + b * rows.batch_stride + t * rows.token_stride + h * kHeadDim;
}

SGL_DEVICE bf16_t* row_ptr(const MutableRows& rows, int64_t b, int64_t t, int64_t h) {
  return rows.ptr + b * rows.batch_stride + t * rows.token_stride + h * kHeadDim;
}

/// \brief Normalize and rotate one 128-wide row held by a half-warp; lane l owns elements 8l..8l+7.
struct RowIn {
  RowVec x;
  RowVec w;
  RopeVec r[2];
};

SGL_DEVICE void load_row(
    const bf16_t* __restrict__ src,
    const bf16_t* __restrict__ weight,
    const fp32_t* __restrict__ rope_row,
    int lane,
    RowIn& in) {
  in.x.load(src + lane * kLaneElems);
  in.w.load(weight + lane * kLaneElems);
  in.r[0].load(rope_row + lane * kLaneElems);
  in.r[1].load(rope_row + lane * kLaneElems + 4);
}

template <bool kFuseRealSin>
SGL_DEVICE void norm_rope_store(const RowIn& in, bf16_t* __restrict__ dst, float eps, int lane) {
  const RowVec& x = in.x;
  const RowVec& w = in.w;
  const RopeVec* r = in.r;

  float value[kLaneElems];
#pragma unroll
  for (int i = 0; i < kLaneElems; ++i) {
    value[i] = device::cast<fp32_t>(x[i]);
  }
  // aten vectorized mean: four squares combined left to right per aten lane ...
  float part[2];
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const float* v = value + 4 * g;
    part[g] = __fmul_rn(v[0], v[0]);
    part[g] = __fadd_rn(part[g], __fmul_rn(v[1], v[1]));
    part[g] = __fadd_rn(part[g], __fmul_rn(v[2], v[2]));
    part[g] = __fadd_rn(part[g], __fmul_rn(v[3], v[3]));
  }
  // ... then its tree: aten offsets 16,8,4,2 are lane offsets 8,4,2,1 within this half-warp, offset 1 the two groups.
  const unsigned mask = 0xffffu << (threadIdx.x & kRowLanes);
#pragma unroll
  for (int offset = kRowLanes / 2; offset > 0; offset >>= 1) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      part[g] = __fadd_rn(part[g], __shfl_xor_sync(mask, part[g], offset));
    }
  }
  const float variance = __fmul_rn(__fadd_rn(part[0], part[1]), 1.0f / kHeadDim);
  const float inv = rsqrtf(__fadd_rn(variance, eps));

  // cast_x_before_out_mul: round after the normalize, then again after the weight.
  float out_f32[kLaneElems];
#pragma unroll
  for (int i = 0; i < kLaneElems; ++i) {
    const float normalized = device::cast<fp32_t>(device::cast<bf16_t>(__fmul_rn(value[i], inv)));
    out_f32[i] = device::cast<fp32_t>(device::cast<bf16_t>(__fmul_rn(normalized, device::cast<fp32_t>(w[i]))));
  }

  RowVec out;
#pragma unroll
  for (int p = 0; p < kLaneElems / 2; ++p) {
    const float re = out_f32[2 * p];
    const float im = out_f32[2 * p + 1];
    const float cos = r[p / 2][2 * (p % 2)];
    const float sin = r[p / 2][2 * (p % 2) + 1];
    const float out_re = __fmaf_rn(re, cos, -__fmul_rn(im, sin));
    float out_im;
    if constexpr (kFuseRealSin) {
      out_im = __fmaf_rn(re, sin, __fmul_rn(im, cos));
    } else {
      out_im = __fmaf_rn(im, cos, __fmul_rn(re, sin));
    }
    out[2 * p] = device::cast<bf16_t>(out_re);
    out[2 * p + 1] = device::cast<bf16_t>(out_im);
  }
  out.store(dst + lane * kLaneElems);
}

template <bool kFuseRealSin>
SGL_DEVICE void norm_rope_row(
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    const bf16_t* __restrict__ weight,
    const fp32_t* __restrict__ rope_row,
    float eps,
    int lane) {
  RowIn in;
  load_row(src, weight, rope_row, lane, in);
  norm_rope_store<kFuseRealSin>(in, dst, eps, lane);
}

SGL_DEVICE void copy_row(const bf16_t* __restrict__ src, bf16_t* __restrict__ dst, int lane) {
  RowVec v;
  v.load(src + lane * kLaneElems);
  v.store(dst + lane * kLaneElems);
}

/// Work list: Q rows, K rows, prefix-K copies, prefix-V copies, then (kCopyV) V copies. One half-warp per row.
template <bool kFuseRealSin, bool kCopyV>
__global__ void kernel(const Params __grid_constant__ params) {
  const int lane = threadIdx.x & (kRowLanes - 1);
  const uint32_t slot = threadIdx.x / kRowLanes;
  const uint32_t heads = params.heads;
  const uint32_t seq = params.seq;
  const uint32_t prefix = params.prefix;
  const uint32_t rows_q = params.batch * seq * heads;
  const uint32_t rows_k = params.k_rows_enabled ? rows_q : 0;
  const uint32_t rows_p = params.k_rows_enabled ? params.batch * prefix * heads : 0;
  const uint32_t rows_v = kCopyV ? rows_q : 0;
  const uint32_t total = rows_q + rows_k + 2 * rows_p + rows_v;
  const uint32_t stride = gridDim.x * kRowsPerBlock;

  // Q/K rows two at a time per half-warp: both rows' loads are issued before either row computes,
  // so a half-warp keeps twice the bytes in flight. Same per-row arithmetic as norm_rope_row.
  const uint32_t rows_qk = rows_q + rows_k;
  auto qk_ptrs = [&](uint32_t r, const bf16_t*& src, bf16_t*& dst, const bf16_t*& weight, const fp32_t*& rope_row) {
    const bool is_k = r >= rows_q;
    const uint32_t rr = is_k ? r - rows_q : r;
    const uint32_t h = rr % heads, t = rr / heads, s = t % seq, b = t / seq;
    src = is_k ? row_ptr(params.k_src, b, s, h) : row_ptr(params.q_src, b, s, h);
    dst = is_k ? row_ptr(params.k_dst, b, prefix + s, h) : row_ptr(params.q_dst, b, s, h);
    weight = is_k ? params.k_weight : params.q_weight;
    rope_row = params.rope + int64_t{s} * kHeadDim;
  };
  uint32_t row = blockIdx.x * kRowsPerBlock + slot;
  for (; row + stride < rows_qk; row += 2 * stride) {
    const bf16_t *src0, *src1, *w0, *w1;
    bf16_t *dst0, *dst1;
    const fp32_t *rope0, *rope1;
    qk_ptrs(row, src0, dst0, w0, rope0);
    qk_ptrs(row + stride, src1, dst1, w1, rope1);
    RowIn in0, in1;
    load_row(src0, w0, rope0, lane, in0);
    load_row(src1, w1, rope1, lane, in1);
    norm_rope_store<kFuseRealSin>(in0, dst0, params.eps, lane);
    norm_rope_store<kFuseRealSin>(in1, dst1, params.eps, lane);
  }
  // the shuffles are masked per half-warp, so the two rows of a warp may take different branches
  for (; row < total; row += stride) {
    uint32_t r = row;
    if (r < rows_q) {
      const uint32_t h = r % heads, t = r / heads, s = t % seq, b = t / seq;
      norm_rope_row<kFuseRealSin>(
          row_ptr(params.q_src, b, s, h),
          row_ptr(params.q_dst, b, s, h),
          params.q_weight,
          params.rope + int64_t{s} * kHeadDim,
          params.eps,
          lane);
      continue;
    }
    r -= rows_q;
    if (r < rows_k) {
      const uint32_t h = r % heads, t = r / heads, s = t % seq, b = t / seq;
      norm_rope_row<kFuseRealSin>(
          row_ptr(params.k_src, b, s, h),
          row_ptr(params.k_dst, b, prefix + s, h),
          params.k_weight,
          params.rope + int64_t{s} * kHeadDim,
          params.eps,
          lane);
      continue;
    }
    r -= rows_k;
    if (r < rows_p) {
      const uint32_t h = r % heads, t = r / heads, p = t % prefix, b = t / prefix;
      copy_row(
          params.k_prefix + ((int64_t{b} * prefix + p) * heads + h) * kHeadDim, row_ptr(params.k_dst, b, p, h), lane);
      continue;
    }
    r -= rows_p;
    if (r < rows_p) {
      const uint32_t h = r % heads, t = r / heads, p = t % prefix, b = t / prefix;
      copy_row(
          params.v_prefix + ((int64_t{b} * prefix + p) * heads + h) * kHeadDim, row_ptr(params.v_dst, b, p, h), lane);
      continue;
    }
    if constexpr (kCopyV) {
      r -= rows_p;
      const uint32_t h = r % heads, t = r / heads, s = t % seq, b = t / seq;
      copy_row(row_ptr(params.v_src, b, s, h), row_ptr(params.v_dst, b, prefix + s, h), lane);
    }
  }
}

template <bool kFuseRealSin, bool kCopyV>
struct Kernel {
  /// \brief Single tensor, out of place: `out = rope(rmsnorm(x))` for a [B, S, H, 128] bf16 tensor with packed head
  /// rows.
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView rope,
      float eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto H = SymbolicSize{"heads"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto Bx = SymbolicSize{"input_batch_stride"};
    auto Tx = SymbolicSize{"input_token_stride"};
    TensorMatcher({B, S, H, kHeadDim})  //
        .with_strides({Bx, Tx, kHeadDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kVecAlignBytes)
        .verify(x);
    TensorMatcher({B, S, H, kHeadDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kVecAlignBytes)
        .verify(out);
    TensorMatcher({kHeadDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kVecAlignBytes)
        .verify(weight);
    TensorMatcher({S, kHeadDim / 2, 2})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(rope);
    // float4 loads span two complex pairs; only the token rows need 16-byte alignment.
    CHECK_HOST(std::bit_cast<uintptr_t>(rope.data_ptr()) % kVecAlignBytes == 0);
    const int64_t batch = B.unwrap(), seq = S.unwrap(), heads = H.unwrap();
    if (batch == 0 || seq == 0 || heads == 0) return;
    const int64_t token_stride = heads * kHeadDim;
    Params params{};
    params.q_src = Rows{static_cast<const bf16_t*>(x.data_ptr()), Bx.unwrap(), Tx.unwrap()};
    params.q_dst = MutableRows{static_cast<bf16_t*>(out.data_ptr()), seq * token_stride, token_stride};
    params.q_weight = static_cast<const bf16_t*>(weight.data_ptr());
    params.k_weight = params.q_weight;
    params.rope = static_cast<const fp32_t*>(rope.data_ptr());
    params.batch = static_cast<uint32_t>(batch);
    params.seq = static_cast<uint32_t>(seq);
    params.heads = static_cast<uint32_t>(heads);
    params.prefix = 0;
    params.k_rows_enabled = 0;
    params.eps = eps;
    launch(params, batch * seq * heads, device.unwrap());
  }

  /// \brief Q in place, K source -> rows [P:] of k_out, prefix K/V -> rows [0:P] of k_out/v_out,
  /// raw V -> rows [P:] of v_out when kCopyV (v_src is ignored otherwise).
  static void run_pack(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_src,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::TensorView v_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> v_src,
      tvm::ffi::TensorView rope,
      tvm::ffi::TensorView k_prefix,
      tvm::ffi::TensorView v_prefix,
      float eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto H = SymbolicSize{"heads"};
    auto P = SymbolicSize{"prefix"};
    auto PS = SymbolicSize{"prefix_plus_seq"};
    auto Bq = SymbolicSize{"q_batch_stride"}, Tq = SymbolicSize{"q_token_stride"};
    auto Bk = SymbolicSize{"k_src_batch_stride"}, Tk = SymbolicSize{"k_src_token_stride"};
    auto Bko = SymbolicSize{"k_out_batch_stride"}, Tko = SymbolicSize{"k_out_token_stride"};
    auto Bvo = SymbolicSize{"v_out_batch_stride"}, Tvo = SymbolicSize{"v_out_token_stride"};
    auto Bv = SymbolicSize{"v_src_batch_stride"}, Tv = SymbolicSize{"v_src_token_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    // TensorMatcher is not copyable, so verify inside the lambda; the member
    // template call on a dependent expression needs `template`.
    const auto verify_rows = [&](const tvm::ffi::TensorView& t, auto& rows, auto& batch_stride, auto& token_stride) {
      TensorMatcher({B, rows, H, kHeadDim})  //
          .with_strides({batch_stride, token_stride, kHeadDim, 1})
          .template with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kVecAlignBytes)
          .verify(t);
    };
    verify_rows(q, S, Bq, Tq);
    verify_rows(k_src, S, Bk, Tk);
    verify_rows(k_out, PS, Bko, Tko);
    verify_rows(v_out, PS, Bvo, Tvo);
    if constexpr (kCopyV) {
      CHECK_HOST(v_src.has_value());
      verify_rows(v_src.value(), S, Bv, Tv);
    }
    TensorMatcher({B, P, H, kHeadDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kVecAlignBytes)
        .verify(k_prefix)
        .verify(v_prefix);
    TensorMatcher({kHeadDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kVecAlignBytes)
        .verify(q_weight)
        .verify(k_weight);
    TensorMatcher({S, kHeadDim / 2, 2})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(rope);
    // float4 loads span two complex pairs; only the token rows need 16-byte alignment.
    CHECK_HOST(std::bit_cast<uintptr_t>(rope.data_ptr()) % kVecAlignBytes == 0);
    const int64_t batch = B.unwrap(), seq = S.unwrap(), heads = H.unwrap(), prefix = P.unwrap();
    CHECK_HOST(PS.unwrap() == prefix + seq) << PS.unwrap() << ' ' << prefix << ' ' << seq;
    if (batch == 0 || heads == 0 || (seq == 0 && prefix == 0)) return;

    Params params{};
    params.q_src = Rows{static_cast<const bf16_t*>(q.data_ptr()), Bq.unwrap(), Tq.unwrap()};
    params.q_dst = MutableRows{static_cast<bf16_t*>(q.data_ptr()), Bq.unwrap(), Tq.unwrap()};
    params.k_src = Rows{static_cast<const bf16_t*>(k_src.data_ptr()), Bk.unwrap(), Tk.unwrap()};
    params.k_dst = MutableRows{static_cast<bf16_t*>(k_out.data_ptr()), Bko.unwrap(), Tko.unwrap()};
    params.v_dst = MutableRows{static_cast<bf16_t*>(v_out.data_ptr()), Bvo.unwrap(), Tvo.unwrap()};
    if constexpr (kCopyV) {
      params.v_src = Rows{static_cast<const bf16_t*>(v_src.value().data_ptr()), Bv.unwrap(), Tv.unwrap()};
    }
    params.q_weight = static_cast<const bf16_t*>(q_weight.data_ptr());
    params.k_weight = static_cast<const bf16_t*>(k_weight.data_ptr());
    params.k_prefix = static_cast<const bf16_t*>(k_prefix.data_ptr());
    params.v_prefix = static_cast<const bf16_t*>(v_prefix.data_ptr());
    params.rope = static_cast<const fp32_t*>(rope.data_ptr());
    params.batch = static_cast<uint32_t>(batch);
    params.seq = static_cast<uint32_t>(seq);
    params.heads = static_cast<uint32_t>(heads);
    params.prefix = static_cast<uint32_t>(prefix);
    params.k_rows_enabled = 1;
    params.eps = eps;
    const int64_t rows = batch * heads * (2 * seq + 2 * prefix + (kCopyV ? seq : 0));
    launch(params, rows, device.unwrap());
  }

 private:
  static void launch(const Params& params, int64_t rows, DLDevice device) {
    using namespace host;
    CHECK_HOST(rows <= int64_t{UINT32_MAX}) << "qknorm_complex_rope indexes its rows with 32 bits";
    const int64_t needed = div_ceil(rows, static_cast<int64_t>(2 * kRowsPerBlock));
    const auto blocks = static_cast<uint32_t>(std::min<int64_t>(needed, kMaxBlocks));
    LaunchKernel(blocks, kThreads, device)(kernel<kFuseRealSin, kCopyV>, params);
  }
};

}  // namespace qknorm_complex_rope

}  // namespace sglang
