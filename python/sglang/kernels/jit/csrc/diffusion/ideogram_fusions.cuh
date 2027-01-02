// Bit-exact CUDA fusions for Ideogram-4 / 4.6 DiT transformer blocks.
//
// All kernels reproduce PyTorch ATen BF16 rounding and vectorized RMSNorm
// reduction order bit for bit (torch.equal), so they run unconditionally at
// default quality="lossless" and capture cleanly inside CUDA graphs / BCG:
//
// 1. QKVQKNormRoPEKernel<kHeadDim=256>:
//    Splits packed [B, S, 3, H, 256] QKV, applies ATen F.rms_norm to Q and K,
//    applies Qwen3-style rotate-half RoPE to Q and K, and writes contiguous
//    Q, K, V in a single launch.
// 2. RMSNormScaleKernel<kHidden=4608>:
//    F.rms_norm(x, (D,), w, eps) * (1.0 + scale) in one register-cached pass.
// 3. RMSNormTanhResidualKernel<kHidden=4608, kFusedNextScale>:
//    x_out = residual + tanh(gate) * F.rms_norm(x, (D,), w, eps), optionally
//    followed in the same register-cached pass by
//    next_out = F.rms_norm(x_out, (D,), w_next, eps_next) * (1.0 + scale_next).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace ideogram_fusions {

namespace {

constexpr int kNormThreads = 128;
constexpr int kNormWarps = kNormThreads / device::kWarpThreads;
constexpr int kVecElems = 4;
constexpr uintptr_t kAlignment = 16;

static_assert(kNormWarps == 4);

SGL_DEVICE float div_rn_f32(float a, float b) {
  float out;
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

SGL_DEVICE float warp_reduce_sum_down(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

// Reproduces ATen vectorized_layer_norm 32x4 block reduction:
// lanes fold via shfl_down(16..1), warps fold as (w0 + w2) + (w1 + w3).
SGL_DEVICE float block_reduce_sum_4warps(float val, int warp, int lane, float* smem_warps) {
  val = warp_reduce_sum_down(val);
  if (lane == 0) {
    smem_warps[warp] = val;
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {
    const float lo = __fadd_rn(smem_warps[0], smem_warps[2]);
    const float hi = __fadd_rn(smem_warps[1], smem_warps[3]);
    smem_warps[0] = __fadd_rn(lo, hi);
  }
  __syncthreads();
  return smem_warps[0];
}

// Reproduces ATen vectorized_layer_norm 32x2 reduction for D=256 (64 threads):
// lanes fold via shfl_down(16..1), then warps fold w0 + w1.
SGL_DEVICE float block_reduce_sum_2warps(float val, int warp, int lane, float* smem_warps) {
  val = warp_reduce_sum_down(val);
  if (lane == 0) {
    smem_warps[warp] = val;
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {
    smem_warps[0] = __fadd_rn(smem_warps[0], smem_warps[1]);
  }
  __syncthreads();
  return smem_warps[0];
}

SGL_DEVICE bf16_t bf16_mul_rn(bf16_t a, bf16_t b) {
  return device::cast<bf16_t>(__fmul_rn(device::cast<fp32_t>(a), device::cast<fp32_t>(b)));
}

SGL_DEVICE bf16_t bf16_add_rn(bf16_t a, bf16_t b) {
  return device::cast<bf16_t>(__fadd_rn(device::cast<fp32_t>(a), device::cast<fp32_t>(b)));
}

SGL_DEVICE bf16_t bf16_sub_rn(bf16_t a, bf16_t b) {
  return device::cast<bf16_t>(__fsub_rn(device::cast<fp32_t>(a), device::cast<fp32_t>(b)));
}

// ---------------------------------------------------------------------------
// 1. QKV Split + QK-RMSNorm (D=256) + Qwen3 Rotate-Half RoPE + Contiguous V
// ---------------------------------------------------------------------------

template <int kHeadDim>
__global__ void qkv_qknorm_rope_kernel(
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_out,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_weight,
    const bf16_t* __restrict__ k_weight,
    const bf16_t* __restrict__ cos_ptr,
    const bf16_t* __restrict__ sin_ptr,
    int64_t num_tokens,
    int64_t num_heads,
    float eps) {
  static_assert(kHeadDim == 256);
  using Vec = device::AlignedVector<bf16_t, kVecElems>;

  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;    // 0 (cols 0..127) or 1 (cols 128..255)
  const int lane = tid & 31;

  const int64_t head = blockIdx.y;
  const int64_t token = blockIdx.x;
  if (token >= num_tokens || head >= num_heads) {
    return;
  }

  __shared__ float smem_warps[2];
  __shared__ bf16_t smem_norm[kHeadDim];

  const int col_vec = tid;  // vector index 0..63 (each holds 4 bf16 elems)
  const int col_base = tid * kVecElems;
  const int partner_base = col_base ^ (kHeadDim / 2);

  // Load cos and sin once (shared for both Q and K).
  const int64_t trig_vec_offset = token * (kHeadDim / kVecElems) + col_vec;
  Vec cos_vec, sin_vec;
  cos_vec.load(cos_ptr, trig_vec_offset);
  sin_vec.load(sin_ptr, trig_vec_offset);

  const int64_t qkv_token_vecs = token * (3 * num_heads * (kHeadDim / kVecElems));
  const int64_t head_vecs = num_heads * (kHeadDim / kVecElems);
  const int64_t head_offset_vecs = head * (kHeadDim / kVecElems) + col_vec;
  const int64_t out_vec_offset = token * head_vecs + head_offset_vecs;

  // --- Q: RMSNorm + Rotate-Half RoPE ---
  {
    Vec q_vec, w_vec;
    q_vec.load(qkv, qkv_token_vecs + head_offset_vecs);
    w_vec.load(q_weight, col_vec);

    float qf[kVecElems];
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      qf[i] = device::cast<fp32_t>(q_vec[i]);
      acc = __fadd_rn(acc, __fmul_rn(qf[i], qf[i]));
    }
    const float total = block_reduce_sum_2warps(acc, warp, lane, smem_warps);
    const float rstd = rsqrtf(__fadd_rn(__fmul_rn(total, 1.0f / float(kHeadDim)), eps));

    Vec qn_vec;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float wf = device::cast<fp32_t>(w_vec[i]);
      qn_vec[i] = device::cast<bf16_t>(__fmul_rn(wf, __fmul_rn(rstd, qf[i])));
    }
    qn_vec.store(smem_norm, col_vec);
    __syncthreads();

    Vec qp_vec;
    qp_vec.load(smem_norm, partner_base / kVecElems);

    Vec roped;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const bf16_t p1 = bf16_mul_rn(qn_vec[i], cos_vec[i]);
      const bf16_t p2 = bf16_mul_rn(qp_vec[i], sin_vec[i]);
      roped[i] = (warp == 0) ? bf16_sub_rn(p1, p2) : bf16_add_rn(p1, p2);
    }
    roped.store(q_out, out_vec_offset);
  }

  __syncthreads();

  // --- K: RMSNorm + Rotate-Half RoPE ---
  {
    Vec k_vec, w_vec;
    k_vec.load(qkv, qkv_token_vecs + head_vecs + head_offset_vecs);
    w_vec.load(k_weight, col_vec);

    float kf[kVecElems];
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      kf[i] = device::cast<fp32_t>(k_vec[i]);
      acc = __fadd_rn(acc, __fmul_rn(kf[i], kf[i]));
    }
    const float total = block_reduce_sum_2warps(acc, warp, lane, smem_warps);
    const float rstd = rsqrtf(__fadd_rn(__fmul_rn(total, 1.0f / float(kHeadDim)), eps));

    Vec kn_vec;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float wf = device::cast<fp32_t>(w_vec[i]);
      kn_vec[i] = device::cast<bf16_t>(__fmul_rn(wf, __fmul_rn(rstd, kf[i])));
    }
    kn_vec.store(smem_norm, col_vec);
    __syncthreads();

    Vec kp_vec;
    kp_vec.load(smem_norm, partner_base / kVecElems);

    Vec roped;
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const bf16_t p1 = bf16_mul_rn(kn_vec[i], cos_vec[i]);
      const bf16_t p2 = bf16_mul_rn(kp_vec[i], sin_vec[i]);
      roped[i] = (warp == 0) ? bf16_sub_rn(p1, p2) : bf16_add_rn(p1, p2);
    }
    roped.store(k_out, out_vec_offset);
  }

  // --- V: contiguous copy ---
  {
    Vec v_vec;
    v_vec.load(qkv, qkv_token_vecs + 2 * head_vecs + head_offset_vecs);
    v_vec.store(v_out, out_vec_offset);
  }
}

// ---------------------------------------------------------------------------
// 2. RMSNorm(x, w, eps) * (1 + scale), D % 512 == 0 (D=4608 -> 9 chunks)
// ---------------------------------------------------------------------------

template <int kHidden>
__global__ void rmsnorm_scale_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ scale,
    int64_t num_rows,
    int64_t rows_per_batch,
    float eps) {
  static_assert(kHidden % (kNormThreads * kVecElems) == 0);
  constexpr int kChunks = kHidden / (kNormThreads * kVecElems);
  constexpr int kRowVecs = kHidden / kVecElems;
  using Vec = device::AlignedVector<bf16_t, kVecElems>;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  const int64_t batch = row / rows_per_batch;
  const int64_t row_vec_base = row * kRowVecs;
  const int64_t scale_vec_base = batch * kRowVecs;

  __shared__ float smem_warps[kNormWarps];

  Vec x_regs[kChunks];
  float acc = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col_vec = c * kNormThreads + tid;
    x_regs[c].load(x, row_vec_base + col_vec);
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float xf = device::cast<fp32_t>(x_regs[c][i]);
      acc = __fadd_rn(acc, __fmul_rn(xf, xf));
    }
  }
  const float total = block_reduce_sum_4warps(acc, warp, lane, smem_warps);
  const float rstd = rsqrtf(__fadd_rn(div_rn_f32(total, float(kHidden)), eps));

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col_vec = c * kNormThreads + tid;
    Vec w_vec, s_vec, out_vec;
    w_vec.load(weight, col_vec);
    s_vec.load(scale, scale_vec_base + col_vec);
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float xf = device::cast<fp32_t>(x_regs[c][i]);
      const float wf = device::cast<fp32_t>(w_vec[i]);
      const bf16_t normed = device::cast<bf16_t>(__fmul_rn(wf, __fmul_rn(rstd, xf)));
      const bf16_t one_plus_s = device::cast<bf16_t>(__fadd_rn(1.0f, device::cast<fp32_t>(s_vec[i])));
      out_vec[i] = bf16_mul_rn(normed, one_plus_s);
    }
    out_vec.store(out, row_vec_base + col_vec);
  }
}

// ---------------------------------------------------------------------------
// 3. residual + tanh(gate) * RMSNorm(x, w, eps)
//    Optionally chained in registers with:
//    next_out = RMSNorm(x_out, next_w, next_eps) * (1 + next_scale)
// ---------------------------------------------------------------------------

template <int kHidden, bool kChainedNextScale>
__global__ void rmsnorm_tanh_residual_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ next_out,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gate,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ next_weight,
    const bf16_t* __restrict__ next_scale,
    int64_t num_rows,
    int64_t rows_per_batch,
    float eps,
    float next_eps) {
  static_assert(kHidden % (kNormThreads * kVecElems) == 0);
  constexpr int kChunks = kHidden / (kNormThreads * kVecElems);
  constexpr int kRowVecs = kHidden / kVecElems;
  using Vec = device::AlignedVector<bf16_t, kVecElems>;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  const int64_t batch = row / rows_per_batch;
  const int64_t row_vec_base = row * kRowVecs;
  const int64_t cond_vec_base = batch * kRowVecs;

  __shared__ float smem_warps[kNormWarps];

  // Pass 1: Load x into registers + accumulate exact ATen sum of squares.
  Vec regs[kChunks];
  float acc1 = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col_vec = c * kNormThreads + tid;
    regs[c].load(x, row_vec_base + col_vec);
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float xf = device::cast<fp32_t>(regs[c][i]);
      acc1 = __fadd_rn(acc1, __fmul_rn(xf, xf));
    }
  }
  const float total1 = block_reduce_sum_4warps(acc1, warp, lane, smem_warps);
  const float rstd1 = rsqrtf(__fadd_rn(div_rn_f32(total1, float(kHidden)), eps));

  // Pass 2: Compute x_out = residual + tanh(gate) * RMSNorm(x), write x_out,
  // and if chained, keep x_out in regs[] while accumulating exact ATen sum of squares.
  float acc2 = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col_vec = c * kNormThreads + tid;
    Vec w_vec, g_vec, r_vec, y_vec;
    w_vec.load(weight, col_vec);
    g_vec.load(gate, cond_vec_base + col_vec);
    r_vec.load(residual, row_vec_base + col_vec);
#pragma unroll
    for (int i = 0; i < kVecElems; ++i) {
      const float xf = device::cast<fp32_t>(regs[c][i]);
      const float wf = device::cast<fp32_t>(w_vec[i]);
      const bf16_t normed = device::cast<bf16_t>(__fmul_rn(wf, __fmul_rn(rstd1, xf)));
      const bf16_t tg = device::cast<bf16_t>(::tanhf(device::cast<fp32_t>(g_vec[i])));
      const bf16_t gated = bf16_mul_rn(tg, normed);
      const bf16_t y = bf16_add_rn(r_vec[i], gated);
      y_vec[i] = y;
      if constexpr (kChainedNextScale) {
        regs[c][i] = y;
        const float yf = device::cast<fp32_t>(y);
        acc2 = __fadd_rn(acc2, __fmul_rn(yf, yf));
      }
    }
    y_vec.store(x_out, row_vec_base + col_vec);
  }

  if constexpr (kChainedNextScale) {
    const float total2 = block_reduce_sum_4warps(acc2, warp, lane, smem_warps);
    const float rstd2 = rsqrtf(__fadd_rn(div_rn_f32(total2, float(kHidden)), next_eps));
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int col_vec = c * kNormThreads + tid;
      Vec w2_vec, s2_vec, z_vec;
      w2_vec.load(next_weight, col_vec);
      s2_vec.load(next_scale, cond_vec_base + col_vec);
#pragma unroll
      for (int i = 0; i < kVecElems; ++i) {
        const float yf = device::cast<fp32_t>(regs[c][i]);
        const float w2f = device::cast<fp32_t>(w2_vec[i]);
        const bf16_t normed2 = device::cast<bf16_t>(__fmul_rn(w2f, __fmul_rn(rstd2, yf)));
        const bf16_t one_plus_s = device::cast<bf16_t>(__fadd_rn(1.0f, device::cast<fp32_t>(s2_vec[i])));
        z_vec[i] = bf16_mul_rn(normed2, one_plus_s);
      }
      z_vec.store(next_out, row_vec_base + col_vec);
    }
  }
}

}  // namespace

template <int kHeadDim>
struct QKVQKNormRoPEKernel {
  static void run(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::TensorView cos,
      tvm::ffi::TensorView sin,
      double eps) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"num_heads"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({T, 3, H, kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(qkv);
    TensorMatcher({T, H, kHeadDim})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_out)
        .verify(k_out)
        .verify(v_out);
    TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({T, kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(cos).verify(sin);

    const int64_t num_tokens = T.unwrap();
    const int64_t num_heads = H.unwrap();
    if (num_tokens == 0 || num_heads == 0) {
      return;
    }

    const dim3 grid(static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_heads));
    const dim3 block(kHeadDim / kVecElems);
    LaunchKernel(grid, block, device.unwrap())(
        qkv_qknorm_rope_kernel<kHeadDim>,
        static_cast<bf16_t*>(q_out.data_ptr()),
        static_cast<bf16_t*>(k_out.data_ptr()),
        static_cast<bf16_t*>(v_out.data_ptr()),
        static_cast<const bf16_t*>(qkv.data_ptr()),
        static_cast<const bf16_t*>(q_weight.data_ptr()),
        static_cast<const bf16_t*>(k_weight.data_ptr()),
        static_cast<const bf16_t*>(cos.data_ptr()),
        static_cast<const bf16_t*>(sin.data_ptr()),
        num_tokens,
        num_heads,
        static_cast<float>(eps));
  }
};

template <int kHidden>
struct RMSNormScaleKernel {
  static void run(
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;

    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, S, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out).verify(x);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({B, kHidden}).with_dtype<bf16_t>().with_device(device).verify(scale);

    const int64_t batch = B.unwrap();
    const int64_t seq_len = S.unwrap();
    const int64_t num_rows = batch * seq_len;
    if (num_rows == 0) {
      return;
    }

    LaunchKernel(static_cast<uint32_t>(num_rows), kNormThreads, device.unwrap())(
        rmsnorm_scale_kernel<kHidden>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<const bf16_t*>(scale.data_ptr()),
        num_rows,
        seq_len,
        static_cast<float>(eps));
  }
};

template <int kHidden>
struct RMSNormTanhResidualKernel {
  static void run(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView weight,
      double eps) {
    using namespace host;

    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, S, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(x_out)
        .verify(x)
        .verify(residual);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({B, kHidden}).with_dtype<bf16_t>().with_device(device).verify(gate);

    const int64_t batch = B.unwrap();
    const int64_t seq_len = S.unwrap();
    const int64_t num_rows = batch * seq_len;
    if (num_rows == 0) {
      return;
    }

    auto* out_ptr = static_cast<bf16_t*>(x_out.data_ptr());
    const auto* w_ptr = static_cast<const bf16_t*>(weight.data_ptr());
    const auto* g_ptr = static_cast<const bf16_t*>(gate.data_ptr());
    LaunchKernel(static_cast<uint32_t>(num_rows), kNormThreads, device.unwrap())(
        rmsnorm_tanh_residual_kernel<kHidden, false>,
        out_ptr,
        out_ptr,
        static_cast<const bf16_t*>(x.data_ptr()),
        g_ptr,
        static_cast<const bf16_t*>(residual.data_ptr()),
        w_ptr,
        w_ptr,
        g_ptr,
        num_rows,
        seq_len,
        static_cast<float>(eps),
        static_cast<float>(eps));
  }
};

template <int kHidden>
struct RMSNormTanhResidualRMSNormScaleKernel {
  static void run(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView next_out,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView next_weight,
      tvm::ffi::TensorView next_scale,
      double eps,
      double next_eps) {
    using namespace host;

    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, S, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(x_out)
        .verify(next_out)
        .verify(x)
        .verify(residual);
    TensorMatcher({kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(weight)
        .verify(next_weight);
    TensorMatcher({B, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(gate)
        .verify(next_scale);

    const int64_t batch = B.unwrap();
    const int64_t seq_len = S.unwrap();
    const int64_t num_rows = batch * seq_len;
    if (num_rows == 0) {
      return;
    }

    LaunchKernel(static_cast<uint32_t>(num_rows), kNormThreads, device.unwrap())(
        rmsnorm_tanh_residual_kernel<kHidden, true>,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(next_out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(gate.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<const bf16_t*>(next_weight.data_ptr()),
        static_cast<const bf16_t*>(next_scale.data_ptr()),
        num_rows,
        seq_len,
        static_cast<float>(eps),
        static_cast<float>(next_eps));
  }
};

}  // namespace ideogram_fusions

}  // namespace sglang
