// Single-pass register-cached CUDA fusions for LTX-2 / LTX-2.3 transformer blocks:
//   1. Gated residual + weightless RMSNorm (Site A: attn1 -> attn2)
//   2. Gated residual + weightless RMSNorm + adaLN modulate (Site C/D/LTX-2.3 Site A)
//   3. (Gated or ungated) residual + weightless RMSNorm + dual adaLN modulate (Site B: attn2 -> a2v + v2a)
//
// Each thread block processes one (batch, token) row with 128 threads (4 warps) and
// 16-byte Vec8 loads/stores. For D=4096 (4 Vec8/thread) and D=2048 (2 Vec8/thread),
// the bf16 residual values stay in registers across the 4-warp FP32 reduction,
// eliminating global reload of residual_out and needing only 16 bytes of shared memory.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>

namespace sglang {

namespace ltx2_resnorm_fusions {

constexpr int kThreads = 128;
constexpr int kWarps = 4;
constexpr int kVecElems = 8;
constexpr int64_t kVecAlign = sizeof(device::AlignedVector<bf16_t, kVecElems>);

struct StridedRow {
  const void* ptr;
  int64_t b_stride;
  int64_t t_stride;
};

struct Params {
  void* res_out;
  void* out1;
  void* out2;
  const void* residual;
  const void* update;
  StridedRow gate;
  StridedRow scale1;
  StridedRow shift1;
  StridedRow scale2;
  StridedRow shift2;
  int64_t tokens;
  float eps;
};

template <int kHidden, bool kGated, int kMode>
__global__ __launch_bounds__(kThreads) void ltx2_resnorm_kernel(const __grid_constant__ Params p) {
  static_assert(kHidden % (kThreads * kVecElems) == 0);
  constexpr int kIters = kHidden / (kThreads * kVecElems);
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  using Vec = device::AlignedVector<bf16_t, kVecElems>;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t row_off = (b * p.tokens + t) * kHidden;

  const bf16_t* __restrict__ res_ptr = static_cast<const bf16_t*>(p.residual) + row_off;
  const bf16_t* __restrict__ upd_ptr = static_cast<const bf16_t*>(p.update) + row_off;
  bf16_t* __restrict__ res_out_ptr = static_cast<bf16_t*>(p.res_out) + row_off;
  bf16_t* __restrict__ out1_ptr = static_cast<bf16_t*>(p.out1) + row_off;

  const bf16_t* __restrict__ gate_ptr = nullptr;
  if constexpr (kGated) {
    gate_ptr = static_cast<const bf16_t*>(p.gate.ptr) + b * p.gate.b_stride + t * p.gate.t_stride;
  }

  float cached[kIters][kVecElems];
  float sum_sq = 0.0f;

  // Pass 1: residual (+ gate) update, store exact bf16 residual_out, cache fp32 values, accumulate sum_sq.
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = (it * kThreads + static_cast<int>(threadIdx.x)) * kVecElems;
    Vec vr, vu, vres;
    vr.load(res_ptr + col);
    vu.load(upd_ptr + col);
    if constexpr (kGated) {
      Vec vg;
      vg.load(gate_ptr + col);
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        const bf16_t prod = static_cast<bf16_t>(__fmul_rn(static_cast<float>(vu[e]), static_cast<float>(vg[e])));
        const bf16_t r = static_cast<bf16_t>(__fadd_rn(static_cast<float>(vr[e]), static_cast<float>(prod)));
        vres[e] = r;
        const float rf = static_cast<float>(r);
        cached[it][e] = rf;
        sum_sq = __fmaf_rn(rf, rf, sum_sq);
      }
    } else {
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        const bf16_t r = static_cast<bf16_t>(__fadd_rn(static_cast<float>(vr[e]), static_cast<float>(vu[e])));
        vres[e] = r;
        const float rf = static_cast<float>(r);
        cached[it][e] = rf;
        sum_sq = __fmaf_rn(rf, rf, sum_sq);
      }
    }
    vres.store(res_out_ptr + col);
  }

  // 4-warp FP32 reduction using 16 bytes of shared memory.
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
  }
  __shared__ float warp_sums[kWarps];
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  if (lane_id == 0) {
    warp_sums[warp_id] = sum_sq;
  }
  __syncthreads();
  const float total_sq = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
  const float inv_rms = rsqrtf(total_sq * kInvHidden + p.eps);

  // Pass 2: normalize (+ single or dual adaLN modulate) directly from registers.
  if constexpr (kMode == 0) {
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int col = (it * kThreads + static_cast<int>(threadIdx.x)) * kVecElems;
      Vec vo;
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        vo[e] = static_cast<bf16_t>(cached[it][e] * inv_rms);
      }
      vo.store(out1_ptr + col);
    }
  } else if constexpr (kMode == 1) {
    const bf16_t* __restrict__ s1_ptr =
        static_cast<const bf16_t*>(p.scale1.ptr) + b * p.scale1.b_stride + t * p.scale1.t_stride;
    const bf16_t* __restrict__ sh1_ptr =
        static_cast<const bf16_t*>(p.shift1.ptr) + b * p.shift1.b_stride + t * p.shift1.t_stride;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int col = (it * kThreads + static_cast<int>(threadIdx.x)) * kVecElems;
      Vec vs1, vsh1, vo;
      vs1.load(s1_ptr + col);
      vsh1.load(sh1_ptr + col);
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        const float n = cached[it][e] * inv_rms;
        vo[e] = static_cast<bf16_t>(__fmaf_rn(n, 1.0f + static_cast<float>(vs1[e]), static_cast<float>(vsh1[e])));
      }
      vo.store(out1_ptr + col);
    }
  } else {
    bf16_t* __restrict__ out2_ptr = static_cast<bf16_t*>(p.out2) + row_off;
    const bf16_t* __restrict__ s1_ptr =
        static_cast<const bf16_t*>(p.scale1.ptr) + b * p.scale1.b_stride + t * p.scale1.t_stride;
    const bf16_t* __restrict__ sh1_ptr =
        static_cast<const bf16_t*>(p.shift1.ptr) + b * p.shift1.b_stride + t * p.shift1.t_stride;
    const bf16_t* __restrict__ s2_ptr =
        static_cast<const bf16_t*>(p.scale2.ptr) + b * p.scale2.b_stride + t * p.scale2.t_stride;
    const bf16_t* __restrict__ sh2_ptr =
        static_cast<const bf16_t*>(p.shift2.ptr) + b * p.shift2.b_stride + t * p.shift2.t_stride;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int col = (it * kThreads + static_cast<int>(threadIdx.x)) * kVecElems;
      Vec vs1, vsh1, vs2, vsh2, vo1, vo2;
      vs1.load(s1_ptr + col);
      vsh1.load(sh1_ptr + col);
      vs2.load(s2_ptr + col);
      vsh2.load(sh2_ptr + col);
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        const float n = cached[it][e] * inv_rms;
        vo1[e] = static_cast<bf16_t>(__fmaf_rn(n, 1.0f + static_cast<float>(vs1[e]), static_cast<float>(vsh1[e])));
        vo2[e] = static_cast<bf16_t>(__fmaf_rn(n, 1.0f + static_cast<float>(vs2[e]), static_cast<float>(vsh2[e])));
      }
      vo1.store(out1_ptr + col);
      vo2.store(out2_ptr + col);
    }
  }
}

template <int kHidden>
inline StridedRow
validate_mod_row(tvm::ffi::TensorView tv, int64_t batch, int64_t tokens, host::SymbolicDevice& device) {
  using namespace host;
  TensorMatcher({batch, -1, kHidden})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(kVecAlign)
      .verify(tv);
  const auto mt = tv.size(1);
  CHECK_HOST(mt == 1 || mt == tokens) << mt << ' ' << tokens;
  const auto bs = (batch == 1) ? 0 : tv.stride(0);
  const auto ts = (mt == 1) ? 0 : tv.stride(1);
  return StridedRow{.ptr = tv.data_ptr(), .b_stride = bs, .t_stride = ts};
}

template <int kHidden>
struct Kernel {
 private:
  template <bool kGated, int kMode>
  static void launch(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView out1,
      const tvm::ffi::TensorView* out2,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      const tvm::ffi::TensorView* gate,
      const tvm::ffi::TensorView* scale1,
      const tvm::ffi::TensorView* shift1,
      const tvm::ffi::TensorView* scale2,
      const tvm::ffi::TensorView* shift2,
      float eps) {
    using namespace host;
    auto batch = SymbolicSize{"batch"};
    auto tokens = SymbolicSize{"tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    if constexpr (kMode == 2) {
      TensorMatcher({batch, tokens, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kVecAlign)
          .verify(residual)
          .verify(update)
          .verify(res_out)
          .verify(out1)
          .verify(*out2);
    } else {
      TensorMatcher({batch, tokens, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kVecAlign)
          .verify(residual)
          .verify(update)
          .verify(res_out)
          .verify(out1);
    }
    const auto B = batch.unwrap();
    const auto T = tokens.unwrap();
    CHECK_HOST(B > 0 && T > 0) << B << ' ' << T;

    Params params{
        .res_out = res_out.data_ptr(),
        .out1 = out1.data_ptr(),
        .out2 = kMode == 2 ? out2->data_ptr() : nullptr,
        .residual = residual.data_ptr(),
        .update = update.data_ptr(),
        .gate = {},
        .scale1 = {},
        .shift1 = {},
        .scale2 = {},
        .shift2 = {},
        .tokens = T,
        .eps = eps,
    };

    if constexpr (kGated) params.gate = validate_mod_row<kHidden>(*gate, B, T, device);
    if constexpr (kMode >= 1) {
      params.scale1 = validate_mod_row<kHidden>(*scale1, B, T, device);
      params.shift1 = validate_mod_row<kHidden>(*shift1, B, T, device);
    }
    if constexpr (kMode == 2) {
      params.scale2 = validate_mod_row<kHidden>(*scale2, B, T, device);
      params.shift2 = validate_mod_row<kHidden>(*shift2, B, T, device);
    }

    LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(B)), kThreads, device.unwrap())(
        ltx2_resnorm_kernel<kHidden, kGated, kMode>, params);
  }

 public:
  static void run_gated_resnorm(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      float eps) {
    launch<true, 0>(res_out, norm_out, nullptr, residual, update, &gate, nullptr, nullptr, nullptr, nullptr, eps);
  }

  static void run_gated_resnorm_mod(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView mod_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      float eps) {
    launch<true, 1>(res_out, mod_out, nullptr, residual, update, &gate, &scale, &shift, nullptr, nullptr, eps);
  }

  static void run_add_resnorm_dual_mod(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView mod1_out,
      tvm::ffi::TensorView mod2_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView scale1,
      tvm::ffi::TensorView shift1,
      tvm::ffi::TensorView scale2,
      tvm::ffi::TensorView shift2,
      float eps) {
    launch<false, 2>(res_out, mod1_out, &mod2_out, residual, update, nullptr, &scale1, &shift1, &scale2, &shift2, eps);
  }

  static void run_gated_resnorm_dual_mod(
      tvm::ffi::TensorView res_out,
      tvm::ffi::TensorView mod1_out,
      tvm::ffi::TensorView mod2_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale1,
      tvm::ffi::TensorView shift1,
      tvm::ffi::TensorView scale2,
      tvm::ffi::TensorView shift2,
      float eps) {
    launch<true, 2>(res_out, mod1_out, &mod2_out, residual, update, &gate, &scale1, &shift1, &scale2, &shift2, eps);
  }
};

}  // namespace ltx2_resnorm_fusions

}  // namespace sglang
