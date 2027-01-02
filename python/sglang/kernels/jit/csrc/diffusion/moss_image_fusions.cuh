// Bit-exact MOSSImage CUDA fusions:
//   1. Gated residual + ATen-ordered RMSNorm (BF16 cast before weight) + adaLN modulation (D=3072)
//   2. Standalone ATen-ordered RMSNorm + adaLN modulation (D=3072)
//   3. Single-launch per-token Q/K ATen-ordered RMSNorm + rotate-half RoPE (head_dim=128)
//
// All kernels replicate ATen Reduce.cuh's 32-lane x 4-accumulator FP32 mean-square
// reduction and exact BF16 rounding boundaries, with zero Triton recompilation across
// dynamic prompt lengths.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>

namespace sglang {

namespace moss_image_fusions {

constexpr int kResnormWarps = 4;
constexpr int kResnormThreads = kResnormWarps * device::kWarpThreads;  // 128
constexpr int kQKWarps = 8;
constexpr int kQKThreads = kQKWarps * device::kWarpThreads;  // 256
constexpr int kVecElems = 4;
constexpr int64_t kResnormVecAlign = sizeof(device::AlignedVector<bf16_t, 8>);
constexpr int64_t kQKVecAlign = sizeof(device::AlignedVector<bf16_t, kVecElems>);

struct ResnormModParams {
  void* output;
  void* residual_out;
  const void* residual;
  const void* update;
  const void* gate;
  const void* weight;
  const void* scale;
  const void* shift;
  int64_t seq_len;
  int64_t gate_row_stride;
  int64_t scale_row_stride;
  int64_t shift_row_stride;
  float eps;
};

template <int kHidden, bool kHasResidual>
__global__ void resnorm_modulate_kernel(const ResnormModParams __grid_constant__ params) {
  // 1 block (128 threads = 4 warps) per row using 16-byte (8x bf16) vectorized
  // global loads/stores. Each thread keeps its 3 Vec8 chunks (24 bf16 = 12 regs)
  // in registers across Pass 2 (zero global reload of residual_out), while a 6 KiB
  // shared-memory staging buffer feeds exact ATen Reduce.cuh order (32 lanes x 4 accs).
  static_assert(kHidden % (kResnormThreads * 8) == 0);
  constexpr int kVec8 = 8;
  constexpr int kIters = kHidden / (kResnormThreads * kVec8);  // 3 for D=3072
  constexpr int kChunks = kHidden / kResnormThreads;           // 24 for D=3072
  using namespace device;
  using Vec8 = AlignedVector<bf16_t, kVec8>;

  const int tid = threadIdx.x;
  const int64_t s_idx = int64_t(blockIdx.x);
  const int64_t batch_idx = int64_t(blockIdx.y);
  const int64_t row_offset = (batch_idx * params.seq_len + s_idx) * kHidden;

  const bf16_t* residual_ptr = static_cast<const bf16_t*>(params.residual) + row_offset;
  const bf16_t* update_ptr = kHasResidual ? (static_cast<const bf16_t*>(params.update) + row_offset) : nullptr;
  const bf16_t* gate_row =
      kHasResidual ? (static_cast<const bf16_t*>(params.gate) + batch_idx * params.gate_row_stride) : nullptr;
  bf16_t* residual_out_ptr = kHasResidual ? (static_cast<bf16_t*>(params.residual_out) + row_offset) : nullptr;
  const bf16_t* weight_ptr = static_cast<const bf16_t*>(params.weight);
  const bf16_t* scale_row = static_cast<const bf16_t*>(params.scale) + batch_idx * params.scale_row_stride;
  const bf16_t* shift_row = static_cast<const bf16_t*>(params.shift) + batch_idx * params.shift_row_stride;
  bf16_t* output_ptr = static_cast<bf16_t*>(params.output) + row_offset;

  __shared__ bf16_t smem_row[kHidden];
  __shared__ float lane_sums[32];
  __shared__ float shared_rstd;

  Vec8 cached[kIters];

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = it * (kResnormThreads * kVec8) + tid * kVec8;
    Vec8 val;
    if constexpr (kHasResidual) {
      Vec8 res;
      Vec8 upd;
      Vec8 gate;
      res.load(residual_ptr + col);
      upd.load(update_ptr + col);
      gate.load(gate_row + col);
#pragma unroll
      for (int e = 0; e < kVec8; ++e) {
        const bf16_t prod = static_cast<bf16_t>(__fmul_rn(static_cast<float>(upd[e]), static_cast<float>(gate[e])));
        val[e] = static_cast<bf16_t>(__fadd_rn(static_cast<float>(res[e]), static_cast<float>(prod)));
      }
      val.store(residual_out_ptr + col);
    } else {
      val.load(residual_ptr + col);
    }
    cached[it] = val;
    val.store(smem_row + col);
  }
  __syncthreads();

  // Exact ATen Reduce.cuh order: thread tid owns (lane = tid >> 2, part = tid & 3).
  float acc = 0.0f;
#pragma unroll
  for (int chunk = 0; chunk < kChunks; ++chunk) {
    const float fv = static_cast<float>(smem_row[chunk * kResnormThreads + tid]);
    acc = __fadd_rn(acc, __fmul_rn(fv, fv));
  }

  const float a0 = acc;
  const float a1 = __shfl_down_sync(0xffffffffu, acc, 1);
  const float a2 = __shfl_down_sync(0xffffffffu, acc, 2);
  const float a3 = __shfl_down_sync(0xffffffffu, acc, 3);
  const float lane_sum = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);

  if ((tid & 3) == 0) {
    lane_sums[tid >> 2] = lane_sum;
  }
  __syncthreads();
  if (tid < 32) {
    float total = lane_sums[tid];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    }
    if (tid == 0) {
      shared_rstd = rsqrtf(__fadd_rn(__fmul_rn(total, 1.0f / float(kHidden)), params.eps));
    }
  }
  __syncthreads();
  const float rstd = shared_rstd;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = it * (kResnormThreads * kVec8) + tid * kVec8;
    Vec8 weight;
    Vec8 scale;
    Vec8 shift;
    Vec8 out;
    weight.load(weight_ptr + col);
    scale.load(scale_row + col);
    shift.load(shift_row + col);
    const Vec8& val = cached[it];
#pragma unroll
    for (int e = 0; e < kVec8; ++e) {
      const bf16_t normed = static_cast<bf16_t>(__fmul_rn(static_cast<float>(val[e]), rstd));
      const bf16_t weighted = static_cast<bf16_t>(__fmul_rn(static_cast<float>(normed), static_cast<float>(weight[e])));
      const bf16_t factor = static_cast<bf16_t>(__fadd_rn(1.0f, static_cast<float>(scale[e])));
      const bf16_t scaled = static_cast<bf16_t>(__fmul_rn(static_cast<float>(weighted), static_cast<float>(factor)));
      out[e] = static_cast<bf16_t>(__fadd_rn(static_cast<float>(scaled), static_cast<float>(shift[e])));
    }
    out.store(output_ptr + col);
  }
}

struct QKRmsnormRopeParams {
  void* q_out;
  void* k_out;
  const void* q_in;
  const void* k_in;
  const void* q_weight;
  const void* k_weight;
  const void* cos_ptr;
  const void* sin_ptr;
  int64_t heads;
  int64_t seq_len;
  int64_t q_batch_stride;
  int64_t q_tok_stride;
  int64_t k_batch_stride;
  int64_t k_tok_stride;
  float eps;
};

__global__ void qk_rmsnorm_rope_128_kernel(const QKRmsnormRopeParams __grid_constant__ params) {
  // 1 block per (batch, token): loads cos, sin, q_weight, k_weight once into registers
  // and applies bit-exact RMSNorm + warp-shuffle rotate-half RoPE across all Q and K heads.
  constexpr int kHeadDim = 128;
  using namespace device;
  using Vec = AlignedVector<bf16_t, kVecElems>;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & int(kWarpThreads - 1);
  const int64_t s_idx = int64_t(blockIdx.x);
  const int64_t b_idx = int64_t(blockIdx.y);
  const int64_t tok_idx = b_idx * params.seq_len + s_idx;
  const int col = lane * kVecElems;

  Vec cos_v;
  Vec sin_v;
  Vec q_w;
  Vec k_w;
  cos_v.load(static_cast<const bf16_t*>(params.cos_ptr) + tok_idx * kHeadDim + col);
  sin_v.load(static_cast<const bf16_t*>(params.sin_ptr) + tok_idx * kHeadDim + col);
  q_w.load(static_cast<const bf16_t*>(params.q_weight) + col);
  k_w.load(static_cast<const bf16_t*>(params.k_weight) + col);

  const bf16_t* q_tok_in =
      static_cast<const bf16_t*>(params.q_in) + b_idx * params.q_batch_stride + s_idx * params.q_tok_stride;
  const bf16_t* k_tok_in =
      static_cast<const bf16_t*>(params.k_in) + b_idx * params.k_batch_stride + s_idx * params.k_tok_stride;
  bf16_t* q_tok_out = static_cast<bf16_t*>(params.q_out) + tok_idx * params.heads * kHeadDim;
  bf16_t* k_tok_out = static_cast<bf16_t*>(params.k_out) + tok_idx * params.heads * kHeadDim;

  const float sign = (lane < 16) ? -1.0f : 1.0f;

  auto process_head = [&](const bf16_t* in_ptr, bf16_t* out_ptr, const Vec& w) {
    Vec x;
    x.load(in_ptr + col);
    const float f0 = static_cast<float>(x[0]);
    const float f1 = static_cast<float>(x[1]);
    const float f2 = static_cast<float>(x[2]);
    const float f3 = static_cast<float>(x[3]);
    float total =
        __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1)), __fmul_rn(f2, f2)), __fmul_rn(f3, f3));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    }
    const float mean = __fmul_rn(total, 1.0f / float(kHeadDim));
    const float rstd = __shfl_sync(0xffffffffu, rsqrtf(__fadd_rn(mean, params.eps)), 0);
    Vec out;
#pragma unroll
    for (int e = 0; e < kVecElems; ++e) {
      const bf16_t normed = static_cast<bf16_t>(__fmul_rn(static_cast<float>(x[e]), rstd));
      const bf16_t weighted = static_cast<bf16_t>(__fmul_rn(static_cast<float>(normed), static_cast<float>(w[e])));
      const float val = static_cast<float>(weighted);
      const float partner = __shfl_xor_sync(0xffffffffu, val, 16);
      const bf16_t p1 = static_cast<bf16_t>(__fmul_rn(val, static_cast<float>(cos_v[e])));
      const bf16_t p2 = static_cast<bf16_t>(__fmul_rn(__fmul_rn(sign, partner), static_cast<float>(sin_v[e])));
      out[e] = static_cast<bf16_t>(__fadd_rn(static_cast<float>(p1), static_cast<float>(p2)));
    }
    out.store(out_ptr + col);
  };

  for (int64_t h = warp; h < params.heads; h += kQKWarps) {
    const int64_t h_off = h * kHeadDim;
    process_head(q_tok_in + h_off, q_tok_out + h_off, q_w);
    process_head(k_tok_in + h_off, k_tok_out + h_off, k_w);
  }
}

template <int kHidden>
struct ResnormKernel {
 private:
  template <bool kHasResidual>
  static void launch(
      tvm::ffi::TensorView output,
      const tvm::ffi::TensorView* residual_out,
      tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView* update,
      const tvm::ffi::TensorView* gate,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      float eps) {
    using namespace host;
    auto batch = SymbolicSize{"batch"};
    auto seq = SymbolicSize{"seq"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    if constexpr (kHasResidual) {
      TensorMatcher({batch, seq, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kResnormVecAlign)
          .verify(output)
          .verify(*residual_out)
          .verify(residual)
          .verify(*update);
    } else {
      TensorMatcher({batch, seq, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kResnormVecAlign)
          .verify(output)
          .verify(residual);
    }
    TensorMatcher({kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kResnormVecAlign)
        .verify(weight);

    const auto b = batch.unwrap();
    const auto s = seq.unwrap();
    CHECK_HOST(b > 0 && b <= 65535 && s > 0) << b << ' ' << s;

    auto verify_mod = [&](tvm::ffi::TensorView tv) -> int64_t {
      TensorMatcher({batch, kHidden})  //
          .with_strides({-1, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(kResnormVecAlign)
          .verify(tv);
      return b > 1 ? tv.stride(0) : 0;
    };
    const auto gate_row_stride = kHasResidual ? verify_mod(*gate) : 0;
    const auto scale_row_stride = verify_mod(scale);
    const auto shift_row_stride = verify_mod(shift);

    const auto params = ResnormModParams{
        .output = output.data_ptr(),
        .residual_out = kHasResidual ? residual_out->data_ptr() : nullptr,
        .residual = residual.data_ptr(),
        .update = kHasResidual ? update->data_ptr() : nullptr,
        .gate = kHasResidual ? gate->data_ptr() : nullptr,
        .weight = weight.data_ptr(),
        .scale = scale.data_ptr(),
        .shift = shift.data_ptr(),
        .seq_len = s,
        .gate_row_stride = gate_row_stride,
        .scale_row_stride = scale_row_stride,
        .shift_row_stride = shift_row_stride,
        .eps = eps,
    };
    LaunchKernel(dim3(static_cast<uint32_t>(s), static_cast<uint32_t>(b)), kResnormThreads, device.unwrap())(
        resnorm_modulate_kernel<kHidden, kHasResidual>, params);
  }

 public:
  static void run_gated_resnorm(
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      float eps) {
    launch<true>(output, &residual_out, residual, &update, &gate, weight, scale, shift, eps);
  }

  static void run_norm_modulate(
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      float eps) {
    launch<false>(output, nullptr, x, nullptr, nullptr, weight, scale, shift, eps);
  }
};

struct QKRopeKernel {
  static void run_qk_rmsnorm_rope(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView q_in,
      tvm::ffi::TensorView k_in,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::TensorView cos_t,
      tvm::ffi::TensorView sin_t,
      float eps) {
    using namespace host;
    auto batch = SymbolicSize{"batch"};
    auto seq = SymbolicSize{"seq"};
    auto heads = SymbolicSize{"heads"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({batch, seq, heads, 128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kQKVecAlign)
        .verify(q_out)
        .verify(k_out);
    TensorMatcher({batch, seq, heads, 128})  //
        .with_strides({-1, -1, 128, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kQKVecAlign)
        .verify(q_in);
    TensorMatcher({batch, seq, heads, 128})  //
        .with_strides({-1, -1, 128, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kQKVecAlign)
        .verify(k_in);
    TensorMatcher({128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kQKVecAlign)
        .verify(q_weight)
        .verify(k_weight);

    const auto b = batch.unwrap();
    const auto s = seq.unwrap();
    const auto h = heads.unwrap();
    CHECK_HOST(b > 0 && b <= 65535 && s > 0 && h > 0) << b << ' ' << s << ' ' << h;

    TensorMatcher({b * s, 128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(kQKVecAlign)
        .verify(cos_t)
        .verify(sin_t);

    const auto params = QKRmsnormRopeParams{
        .q_out = q_out.data_ptr(),
        .k_out = k_out.data_ptr(),
        .q_in = q_in.data_ptr(),
        .k_in = k_in.data_ptr(),
        .q_weight = q_weight.data_ptr(),
        .k_weight = k_weight.data_ptr(),
        .cos_ptr = cos_t.data_ptr(),
        .sin_ptr = sin_t.data_ptr(),
        .heads = h,
        .seq_len = s,
        .q_batch_stride = b > 1 ? q_in.stride(0) : 0,
        .q_tok_stride = s > 1 ? q_in.stride(1) : 0,
        .k_batch_stride = b > 1 ? k_in.stride(0) : 0,
        .k_tok_stride = s > 1 ? k_in.stride(1) : 0,
        .eps = eps,
    };
    LaunchKernel(dim3(static_cast<uint32_t>(s), static_cast<uint32_t>(b)), kQKThreads, device.unwrap())(
        qk_rmsnorm_rope_128_kernel, params);
  }
};

}  // namespace moss_image_fusions

}  // namespace sglang
