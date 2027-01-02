// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>

namespace sglang {
namespace wan_s2v_seg_resnorm {

namespace {

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kVecSize = 8;
constexpr uint32_t kMaxRegVecs = 4;  // hidden_dim <= 8192 stays fully in registers

using Vec8 = device::AlignedVector<bf16_t, kVecSize>;
using FVec4 = device::AlignedVector<float, 4>;

SGL_DEVICE float block_reduce_sum(float val, float* smem) {
  constexpr uint32_t kNumWarps = kBlockSize / 32;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (uint32_t offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kNumWarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (uint32_t offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();
  return result;
}

// Compute two-pass FP32 mean & variance over register-cached BF16 row (falls back to
// reloading from `fallback_ptr` only if hidden_dim > 8192).
SGL_DEVICE void compute_row_mean_invstd(
    const Vec8* reg,
    const bf16_t* fallback_ptr,
    int64_t hidden_dim,
    float eps,
    float* smem,
    float& out_mean,
    float& out_inv_std) {
  const int64_t num_vecs = hidden_dim / kVecSize;
  float sum = 0.0f;
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec = (idx < static_cast<int>(kMaxRegVecs)) ? reg[idx] : Vec8{};
    if (idx >= static_cast<int>(kMaxRegVecs)) {
      vec.load(fallback_ptr + v * kVecSize);
    }
    ++idx;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize; ++i) {
      sum += static_cast<float>(vec[i]);
    }
  }
  const float mean = block_reduce_sum(sum, smem) / static_cast<float>(hidden_dim);

  float var_sum = 0.0f;
  idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec = (idx < static_cast<int>(kMaxRegVecs)) ? reg[idx] : Vec8{};
    if (idx >= static_cast<int>(kMaxRegVecs)) {
      vec.load(fallback_ptr + v * kVecSize);
    }
    ++idx;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize; ++i) {
      const float diff = static_cast<float>(vec[i]) - mean;
      var_sum += diff * diff;
    }
  }
  const float var = block_reduce_sum(var_sum, smem) / static_cast<float>(hidden_dim);
  out_mean = mean;
  out_inv_std = rsqrtf(var + eps);
}

SGL_DEVICE void write_ln_mod_row(
    const Vec8* reg,
    const bf16_t* fallback_ptr,
    bf16_t* dst,
    const float* shift_row,
    const float* scale_row,
    int64_t hidden_dim,
    float mean,
    float inv_std) {
  const int64_t num_vecs = hidden_dim / kVecSize;
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec = (idx < static_cast<int>(kMaxRegVecs)) ? reg[idx] : Vec8{};
    if (idx >= static_cast<int>(kMaxRegVecs)) {
      vec.load(fallback_ptr + v * kVecSize);
    }
    ++idx;
    const int64_t base = v * kVecSize;
    FVec4 sh0, sh1, sc0, sc1;
    sh0.load(shift_row + base);
    sh1.load(shift_row + base + 4);
    sc0.load(scale_row + base);
    sc1.load(scale_row + base + 4);
    Vec8 out;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const float n0 = (static_cast<float>(vec[i]) - mean) * inv_std;
      out[i] = static_cast<bf16_t>(n0 * (1.0f + sc0[i]) + sh0[i]);
      const float n1 = (static_cast<float>(vec[i + 4]) - mean) * inv_std;
      out[i + 4] = static_cast<bf16_t>(n1 * (1.0f + sc1[i]) + sh1[i]);
    }
    out.store(dst + base);
  }
}

SGL_DEVICE Vec8 gated_add_vec(const Vec8& xv, const Vec8& yv, const float* gate_base) {
  FVec4 g0, g1;
  g0.load(gate_base);
  g1.load(gate_base + 4);
  Vec8 res;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    // Match eager: y_scaled = (y.float() * gate).to(bf16); x_new = x + y_scaled
    const bf16_t ys0 = static_cast<bf16_t>(static_cast<float>(yv[i]) * g0[i]);
    res[i] = static_cast<bf16_t>(static_cast<float>(xv[i]) + static_cast<float>(ys0));
    const bf16_t ys1 = static_cast<bf16_t>(static_cast<float>(yv[i + 4]) * g1[i]);
    res[i + 4] = static_cast<bf16_t>(static_cast<float>(xv[i + 4]) + static_cast<float>(ys1));
  }
  return res;
}

// 1. Bit-exact segmented gate + residual add: x_out = x + bf16(fp32(y) * gate[seg])
__global__ void segmented_gate_res_bf16_kernel(
    bf16_t* __restrict__ x_out,
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ y_in,
    const float* __restrict__ gate,  // [B, 2, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t hidden_dim) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const bf16_t* yr = y_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  const float* gr = gate + (b * 2 + seg) * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 xv, yv;
    xv.load(xr + base);
    yv.load(yr + base);
    Vec8 out = gated_add_vec(xv, yv, gr + base);
    out.store(xw + base);
  }
}

// 2. Segmented LayerNorm(affine=False) + (1 + scale[seg]) + shift[seg]
__global__ void segmented_ln_mod_kernel(
    bf16_t* __restrict__ norm_out,
    const bf16_t* __restrict__ x_in,
    const float* __restrict__ shift,  // [B, 2, D]
    const float* __restrict__ scale,  // [B, 2, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t hidden_dim,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;

  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    if (idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx].load(xr + v * kVecSize);
    }
    ++idx;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xr, hidden_dim, eps, smem, mean, inv_std);
  write_ln_mod_row(
      reg,
      xr,
      norm_out + row * hidden_dim,
      shift + (b * 2 + seg) * hidden_dim,
      scale + (b * 2 + seg) * hidden_dim,
      hidden_dim,
      mean,
      inv_std);
}

// 3. Fused segmented gate+residual -> x_out AND affine FP32LayerNorm -> norm_out
__global__ void segmented_gate_res_affine_ln_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ norm_out,
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ y_in,
    const float* __restrict__ gate,    // [B, 2, D]
    const float* __restrict__ weight,  // [D]
    const float* __restrict__ bias,    // [D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t hidden_dim,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const bf16_t* yr = y_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  bf16_t* nw = norm_out + row * hidden_dim;
  const float* gr = gate + (b * 2 + seg) * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;

  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 xv, yv;
    xv.load(xr + base);
    yv.load(yr + base);
    Vec8 updated = gated_add_vec(xv, yv, gr + base);
    updated.store(xw + base);
    if (idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx] = updated;
    }
    ++idx;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xw, hidden_dim, eps, smem, mean, inv_std);

  idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 vec = (idx < static_cast<int>(kMaxRegVecs)) ? reg[idx] : Vec8{};
    if (idx >= static_cast<int>(kMaxRegVecs)) {
      vec.load(xw + base);
    }
    ++idx;
    FVec4 w0, w1, b0, b1;
    w0.load(weight + base);
    w1.load(weight + base + 4);
    b0.load(bias + base);
    b1.load(bias + base + 4);
    Vec8 out;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      out[i] = static_cast<bf16_t>((static_cast<float>(vec[i]) - mean) * inv_std * w0[i] + b0[i]);
      out[i + 4] = static_cast<bf16_t>((static_cast<float>(vec[i + 4]) - mean) * inv_std * w1[i] + b1[i]);
    }
    out.store(nw + base);
  }
}

// 4. Fused residual add (x + res) -> x_out AND segmented LN+mod -> norm_out
__global__ void res_add_segmented_ln_mod_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ norm_out,
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ res_in,
    const float* __restrict__ shift,  // [B, 2, D]
    const float* __restrict__ scale,  // [B, 2, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t hidden_dim,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const bf16_t* rr = res_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;

  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 xv, rv, updated;
    xv.load(xr + base);
    rv.load(rr + base);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize; ++i) {
      updated[i] = static_cast<bf16_t>(static_cast<float>(xv[i]) + static_cast<float>(rv[i]));
    }
    updated.store(xw + base);
    if (idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx] = updated;
    }
    ++idx;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xw, hidden_dim, eps, smem, mean, inv_std);
  write_ln_mod_row(
      reg,
      xw,
      norm_out + row * hidden_dim,
      shift + (b * 2 + seg) * hidden_dim,
      scale + (b * 2 + seg) * hidden_dim,
      hidden_dim,
      mean,
      inv_std);
}

// 5. Fused segmented gate+residual -> x_out AND next-block segmented LN+mod -> norm_out
__global__ void segmented_gate_res_next_ln_mod_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ norm_out,
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ y_in,
    const float* __restrict__ gate,        // [B, 2, D]
    const float* __restrict__ next_shift,  // [B, 2, D]
    const float* __restrict__ next_scale,  // [B, 2, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t hidden_dim,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const bf16_t* yr = y_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  const float* gr = gate + (b * 2 + seg) * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;

  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 xv, yv;
    xv.load(xr + base);
    yv.load(yr + base);
    Vec8 updated = gated_add_vec(xv, yv, gr + base);
    updated.store(xw + base);
    if (idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx] = updated;
    }
    ++idx;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xw, hidden_dim, eps, smem, mean, inv_std);
  write_ln_mod_row(
      reg,
      xw,
      norm_out + row * hidden_dim,
      next_shift + (b * 2 + seg) * hidden_dim,
      next_scale + (b * 2 + seg) * hidden_dim,
      hidden_dim,
      mean,
      inv_std);
}

// 6. Fused segmented gate+residual -> x_out AND per-frame AdaLayerNorm on prefix [0, orig_seq_len) -> adain_out
__global__ void segmented_gate_res_adain_prefix_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ adain_out,  // [B * orig_seq_len, D]
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ y_in,
    const float* __restrict__ gate,         // [B, 2, D]
    const float* __restrict__ adain_shift,  // [B * num_frames, D]
    const float* __restrict__ adain_scale,  // [B * num_frames, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t orig_seq_len,
    int64_t num_frames,
    int64_t tokens_per_frame,
    int64_t hidden_dim,
    float eps_adain) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  const bf16_t* yr = y_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  const float* gr = gate + (b * 2 + seg) * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;

  const bool is_prefix = (t < orig_seq_len);
  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 xv, yv;
    xv.load(xr + base);
    yv.load(yr + base);
    Vec8 updated = gated_add_vec(xv, yv, gr + base);
    updated.store(xw + base);
    if (is_prefix && idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx] = updated;
    }
    ++idx;
  }

  if (!is_prefix) {
    return;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xw, hidden_dim, eps_adain, smem, mean, inv_std);
  const int64_t frame = t / tokens_per_frame;
  const int64_t mod_row = b * num_frames + frame;
  const int64_t out_row = b * orig_seq_len + t;
  write_ln_mod_row(
      reg,
      xw,
      adain_out + out_row * hidden_dim,
      adain_shift + mod_row * hidden_dim,
      adain_scale + mod_row * hidden_dim,
      hidden_dim,
      mean,
      inv_std);
}

// 7. Fused prefix residual add (x[:, :orig] + res) -> x_out AND next-block segmented LN+mod -> norm_out
__global__ void prefix_res_add_segmented_ln_mod_kernel(
    bf16_t* __restrict__ x_out,
    bf16_t* __restrict__ norm_out,
    const bf16_t* __restrict__ x_in,
    const bf16_t* __restrict__ res_prefix,  // [B * orig_seq_len, D]
    const float* __restrict__ next_shift,   // [B, 2, D]
    const float* __restrict__ next_scale,   // [B, 2, D]
    int64_t seq_len,
    int64_t seg_idx,
    int64_t orig_seq_len,
    int64_t hidden_dim,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / seq_len;
  const int64_t t = row - b * seq_len;
  const int64_t seg = (t >= seg_idx) ? 1 : 0;
  const bf16_t* xr = x_in + row * hidden_dim;
  bf16_t* xw = x_out + row * hidden_dim;
  const int64_t num_vecs = hidden_dim / kVecSize;
  const bool is_prefix = (t < orig_seq_len);
  const bf16_t* rr = is_prefix ? (res_prefix + (b * orig_seq_len + t) * hidden_dim) : nullptr;

  __shared__ float smem[kBlockSize / 32];
  Vec8 reg[kMaxRegVecs];
  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    const int64_t base = v * kVecSize;
    Vec8 updated;
    updated.load(xr + base);
    if (is_prefix) {
      Vec8 rv;
      rv.load(rr + base);
#pragma unroll
      for (uint32_t i = 0; i < kVecSize; ++i) {
        updated[i] = static_cast<bf16_t>(static_cast<float>(updated[i]) + static_cast<float>(rv[i]));
      }
    }
    updated.store(xw + base);
    if (idx < static_cast<int>(kMaxRegVecs)) {
      reg[idx] = updated;
    }
    ++idx;
  }

  float mean, inv_std;
  compute_row_mean_invstd(reg, xw, hidden_dim, eps, smem, mean, inv_std);
  write_ln_mod_row(
      reg,
      xw,
      norm_out + row * hidden_dim,
      next_shift + (b * 2 + seg) * hidden_dim,
      next_scale + (b * 2 + seg) * hidden_dim,
      hidden_dim,
      mean,
      inv_std);
}

}  // namespace

struct WanS2VSegmentedResNormKernel {
  static void run_gate_res(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView y_in,
      tvm::ffi::TensorView gate,
      int64_t seg_idx) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D}).with_dtype<bf16_t>().with_device(device).verify(x_out).verify(x_in).verify(y_in);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(gate);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        segmented_gate_res_bf16_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(y_in.data_ptr()),
        static_cast<const float*>(gate.data_ptr()),
        seq_len,
        seg_idx,
        dim);
  }

  static void run_ln_mod(
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView shift,
      tvm::ffi::TensorView scale,
      int64_t seg_idx,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D}).with_dtype<bf16_t>().with_device(device).verify(norm_out).verify(x_in);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(shift).verify(scale);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        segmented_ln_mod_kernel,
        static_cast<bf16_t*>(norm_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const float*>(shift.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        seq_len,
        seg_idx,
        dim,
        static_cast<float>(eps));
  }

  static void run_gate_res_affine_ln(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView y_in,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView bias,
      int64_t seg_idx,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(x_out)
        .verify(norm_out)
        .verify(x_in)
        .verify(y_in);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(gate);
    TensorMatcher({D}).with_dtype<float>().with_device(device).verify(weight).verify(bias);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        segmented_gate_res_affine_ln_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(norm_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(y_in.data_ptr()),
        static_cast<const float*>(gate.data_ptr()),
        static_cast<const float*>(weight.data_ptr()),
        static_cast<const float*>(bias.data_ptr()),
        seq_len,
        seg_idx,
        dim,
        static_cast<float>(eps));
  }

  static void run_res_add_ln_mod(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView res_in,
      tvm::ffi::TensorView shift,
      tvm::ffi::TensorView scale,
      int64_t seg_idx,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(x_out)
        .verify(norm_out)
        .verify(x_in)
        .verify(res_in);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(shift).verify(scale);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        res_add_segmented_ln_mod_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(norm_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(res_in.data_ptr()),
        static_cast<const float*>(shift.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        seq_len,
        seg_idx,
        dim,
        static_cast<float>(eps));
  }

  static void run_gate_res_next_ln_mod(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView y_in,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView next_shift,
      tvm::ffi::TensorView next_scale,
      int64_t seg_idx,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(x_out)
        .verify(norm_out)
        .verify(x_in)
        .verify(y_in);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(gate).verify(next_shift).verify(next_scale);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        segmented_gate_res_next_ln_mod_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(norm_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(y_in.data_ptr()),
        static_cast<const float*>(gate.data_ptr()),
        static_cast<const float*>(next_shift.data_ptr()),
        static_cast<const float*>(next_scale.data_ptr()),
        seq_len,
        seg_idx,
        dim,
        static_cast<float>(eps));
  }

  static void run_gate_res_adain_prefix(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView adain_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView y_in,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView adain_shift,
      tvm::ffi::TensorView adain_scale,
      int64_t seg_idx,
      int64_t orig_seq_len,
      int64_t num_frames,
      double eps_adain) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto O = SymbolicSize{"orig_seq"};
    auto BF = SymbolicSize{"bf"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D}).with_dtype<bf16_t>().with_device(device).verify(x_out).verify(x_in).verify(y_in);
    TensorMatcher({B, O, D}).with_dtype<bf16_t>().with_device(device).verify(adain_out);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(gate);
    TensorMatcher({BF, D}).with_dtype<float>().with_device(device).verify(adain_shift).verify(adain_scale);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    CHECK_HOST(O.unwrap() == orig_seq_len && orig_seq_len > 0 && orig_seq_len <= seq_len);
    CHECK_HOST(num_frames > 0 && BF.unwrap() == batch * num_frames && orig_seq_len % num_frames == 0);
    const int64_t tokens_per_frame = orig_seq_len / num_frames;
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        segmented_gate_res_adain_prefix_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(adain_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(y_in.data_ptr()),
        static_cast<const float*>(gate.data_ptr()),
        static_cast<const float*>(adain_shift.data_ptr()),
        static_cast<const float*>(adain_scale.data_ptr()),
        seq_len,
        seg_idx,
        orig_seq_len,
        num_frames,
        tokens_per_frame,
        dim,
        static_cast<float>(eps_adain));
  }

  static void run_prefix_res_add_ln_mod(
      tvm::ffi::TensorView x_out,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView x_in,
      tvm::ffi::TensorView res_prefix,
      tvm::ffi::TensorView next_shift,
      tvm::ffi::TensorView next_scale,
      int64_t seg_idx,
      int64_t orig_seq_len,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto S = SymbolicSize{"seq"};
    auto D = SymbolicSize{"dim"};
    auto O = SymbolicSize{"orig_seq"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, S, D}).with_dtype<bf16_t>().with_device(device).verify(x_out).verify(norm_out).verify(x_in);
    TensorMatcher({B, O, D}).with_dtype<bf16_t>().with_device(device).verify(res_prefix);
    TensorMatcher({B, 2, D}).with_dtype<float>().with_device(device).verify(next_shift).verify(next_scale);
    const int64_t batch = B.unwrap(), seq_len = S.unwrap(), dim = D.unwrap();
    CHECK_HOST(dim > 0 && dim % kVecSize == 0) << "hidden_dim must be multiple of 8";
    CHECK_HOST(O.unwrap() == orig_seq_len && orig_seq_len > 0 && orig_seq_len <= seq_len);
    if (batch * seq_len == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch * seq_len), kBlockSize, device.unwrap())(
        prefix_res_add_segmented_ln_mod_kernel,
        static_cast<bf16_t*>(x_out.data_ptr()),
        static_cast<bf16_t*>(norm_out.data_ptr()),
        static_cast<const bf16_t*>(x_in.data_ptr()),
        static_cast<const bf16_t*>(res_prefix.data_ptr()),
        static_cast<const float*>(next_shift.data_ptr()),
        static_cast<const float*>(next_scale.data_ptr()),
        seq_len,
        seg_idx,
        orig_seq_len,
        dim,
        static_cast<float>(eps));
  }
};

}  // namespace wan_s2v_seg_resnorm
}  // namespace sglang
