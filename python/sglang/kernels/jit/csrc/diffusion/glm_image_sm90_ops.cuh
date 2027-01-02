// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 fused CUDA kernels for GLM-Image DiT:
//   1. glm_packed_qkv_qknorm_rope: fuses packed [B, T, 3*D] QKV unpack +
//      per-head FP32 LayerNorm (elementwise_affine=False) + NeoX RoPE on
//      image tokens (t >= text_seq_length) + contiguous V copy in one pass.
//   2. glm_dual_stream_ln_modulate / glm_dual_stream_resnorm_modulate:
//      vectorized uint4 single-pass dual-stream (txt/img) fused
//      [residual + gate * x -> LayerNorm -> *(1 + scale) + shift] on a
//      unified [B, T_txt + T_img, D] sequence tensor (zero cat/split copies,
//      cross-block deferred residual support).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace glm_image_sm90 {

namespace {

constexpr int kHeadDim = 128;
constexpr int kWarpsPerQkvBlock = 4;
constexpr int kQkvThreads = kWarpsPerQkvBlock * 32;
constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[wid] = val;
  }
  __syncthreads();
  val = (threadIdx.x < kNormWarps) ? smem[lane] : 0.0f;
  if (wid == 0) {
    val = warp_reduce_sum(val);
    if (lane == 0) {
      smem[0] = val;
    }
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ void apply_head_ln_optional_rope(
    const __nv_bfloat16* __restrict__ in_head,
    __nv_bfloat16* __restrict__ out_head,
    const float2* __restrict__ cos_row,
    const float2* __restrict__ sin_row,
    bool do_rope,
    float eps,
    int lane) {
  const uint32_t raw_lo = reinterpret_cast<const uint32_t*>(in_head)[lane];
  const uint32_t raw_hi = reinterpret_cast<const uint32_t*>(in_head + 64)[lane];
  const __nv_bfloat162 b_lo = *reinterpret_cast<const __nv_bfloat162*>(&raw_lo);
  const __nv_bfloat162 b_hi = *reinterpret_cast<const __nv_bfloat162*>(&raw_hi);
  const float2 f_lo = __bfloat1622float2(b_lo);
  const float2 f_hi = __bfloat1622float2(b_hi);

  const float sum = warp_reduce_sum(f_lo.x + f_lo.y + f_hi.x + f_hi.y);
  const float mean = sum * (1.0f / 128.0f);

  const float d_lo0 = f_lo.x - mean;
  const float d_lo1 = f_lo.y - mean;
  const float d_hi0 = f_hi.x - mean;
  const float d_hi1 = f_hi.y - mean;

  const float var_sum = warp_reduce_sum(d_lo0 * d_lo0 + d_lo1 * d_lo1 + d_hi0 * d_hi0 + d_hi1 * d_hi1);
  const float inv_std = rsqrtf(var_sum * (1.0f / 128.0f) + eps);

  float y_lo0 = d_lo0 * inv_std;
  float y_lo1 = d_lo1 * inv_std;
  float y_hi0 = d_hi0 * inv_std;
  float y_hi1 = d_hi1 * inv_std;

  if (do_rope) {
    const float2 c = cos_row[lane];
    const float2 s = sin_row[lane];
    const float r_lo0 = y_lo0 * c.x - y_hi0 * s.x;
    const float r_lo1 = y_lo1 * c.y - y_hi1 * s.y;
    const float r_hi0 = y_hi0 * c.x + y_lo0 * s.x;
    const float r_hi1 = y_hi1 * c.y + y_lo1 * s.y;
    y_lo0 = r_lo0;
    y_lo1 = r_lo1;
    y_hi0 = r_hi0;
    y_hi1 = r_hi1;
  }

  const __nv_bfloat162 out_lo = __floats2bfloat162_rn(y_lo0, y_lo1);
  const __nv_bfloat162 out_hi = __floats2bfloat162_rn(y_hi0, y_hi1);
  reinterpret_cast<uint32_t*>(out_head)[lane] = *reinterpret_cast<const uint32_t*>(&out_lo);
  reinterpret_cast<uint32_t*>(out_head + 64)[lane] = *reinterpret_cast<const uint32_t*>(&out_hi);
}

__global__ void glm_packed_qkv_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t seq_len,
    int64_t num_heads,
    int64_t text_seq_len,
    float eps) {
  const int64_t bt = blockIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y) * kWarpsPerQkvBlock + (threadIdx.x >> 5);
  if (h >= num_heads) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int64_t t = bt % seq_len;
  const int64_t d = num_heads * kHeadDim;
  const __nv_bfloat16* row = qkv + bt * (3 * d);
  const int64_t out_offset = (bt * num_heads + h) * kHeadDim;

  const bool do_rope = (t >= text_seq_len);
  const int64_t img_t = do_rope ? (t - text_seq_len) : 0;
  const float2* cos_row = reinterpret_cast<const float2*>(cos_table + img_t * 64);
  const float2* sin_row = reinterpret_cast<const float2*>(sin_table + img_t * 64);

  apply_head_ln_optional_rope(row + h * kHeadDim, q_out + out_offset, cos_row, sin_row, do_rope, eps, lane);
  apply_head_ln_optional_rope(row + d + h * kHeadDim, k_out + out_offset, cos_row, sin_row, do_rope, eps, lane);

  // Coalesced V copy (128 BF16 elements = 256 bytes per warp).
  const __nv_bfloat16* v_in = row + 2 * d + h * kHeadDim;
  __nv_bfloat16* v_dst = v_out + out_offset;
  reinterpret_cast<uint32_t*>(v_dst)[lane] = reinterpret_cast<const uint32_t*>(v_in)[lane];
  reinterpret_cast<uint32_t*>(v_dst + 64)[lane] = reinterpret_cast<const uint32_t*>(v_in + 64)[lane];
}

__global__ void glm_qknorm_rope_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int64_t seq_len,
    int64_t num_heads,
    int64_t text_seq_len,
    float eps) {
  const int64_t bt = blockIdx.x;
  const int64_t h = static_cast<int64_t>(blockIdx.y) * kWarpsPerQkvBlock + (threadIdx.x >> 5);
  if (h >= num_heads) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int64_t t = bt % seq_len;
  const int64_t offset = (bt * num_heads + h) * kHeadDim;

  const bool do_rope = (t >= text_seq_len);
  const int64_t img_t = do_rope ? (t - text_seq_len) : 0;
  const float2* cos_row = reinterpret_cast<const float2*>(cos_table + img_t * 64);
  const float2* sin_row = reinterpret_cast<const float2*>(sin_table + img_t * 64);

  apply_head_ln_optional_rope(q + offset, q + offset, cos_row, sin_row, do_rope, eps, lane);
  apply_head_ln_optional_rope(k + offset, k + offset, cos_row, sin_row, do_rope, eps, lane);
}

// Dual-stream single-pass LayerNorm + modulate (and optional gated residual).
// Specialized for hidden_size D = 4096 (16 BF16 elements = 2 uint4 vectors/thread).
template <bool kHasResidual, int kElemsPerThread, bool kSplitInput>
__global__ void glm_dual_stream_norm_kernel(
    const __nv_bfloat16* __restrict__ x_img,
    const __nv_bfloat16* __restrict__ x_txt,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gate_img,
    const __nv_bfloat16* __restrict__ scale_img,
    const __nv_bfloat16* __restrict__ shift_img,
    const __nv_bfloat16* __restrict__ gate_txt,
    const __nv_bfloat16* __restrict__ scale_txt,
    const __nv_bfloat16* __restrict__ shift_txt,
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ res_out,
    int64_t seq_len,
    int64_t text_seq_len,
    int64_t hidden_size,
    float eps) {
  __shared__ float smem[kNormWarps];
  constexpr int kVecs = kElemsPerThread / 8;

  const int64_t bt = blockIdx.x;
  const int64_t b = bt / seq_len;
  const int64_t t = bt % seq_len;
  const bool is_txt = (t < text_seq_len);

  const int64_t row_off = bt * hidden_size;
  const int64_t mod_off = b * hidden_size;

  const __nv_bfloat16* gate_row = (is_txt ? gate_txt : gate_img) + mod_off;
  const __nv_bfloat16* scale_row = (is_txt ? scale_txt : scale_img) + mod_off;
  const __nv_bfloat16* shift_row = (is_txt ? shift_txt : shift_img) + mod_off;

  float vals[kElemsPerThread];
  float local_sum = 0.0f;

  const __nv_bfloat16* x_row;
  if constexpr (kSplitInput) {
    const int64_t img_len = seq_len - text_seq_len;
    x_row = is_txt ? (x_txt + (b * text_seq_len + t) * hidden_size)
                   : (x_img + (b * img_len + (t - text_seq_len)) * hidden_size);
  } else {
    x_row = x_img + row_off;
  }
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
  const uint4* res_u4 = kHasResidual ? reinterpret_cast<const uint4*>(residual + row_off) : nullptr;
  const uint4* gate_u4 = kHasResidual ? reinterpret_cast<const uint4*>(gate_row) : nullptr;
  uint4* res_out_u4 = kHasResidual ? reinterpret_cast<uint4*>(res_out + row_off) : nullptr;

#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int idx = threadIdx.x + v * kNormThreads;
    const uint4 xv = x_u4[idx];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    if constexpr (kHasResidual) {
      const uint4 rv = res_u4[idx];
      const uint4 gv = gate_u4[idx];
      const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      uint4 out_rv;
      __nv_bfloat162* out_rb = reinterpret_cast<__nv_bfloat162*>(&out_rv);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __bfloat1622float2(xb[p]);
        const float2 rf = __bfloat1622float2(rb[p]);
        const float2 gf = __bfloat1622float2(gb[p]);
        const float v0 = rf.x + gf.x * xf.x;
        const float v1 = rf.y + gf.y * xf.y;
        vals[v * 8 + p * 2 + 0] = v0;
        vals[v * 8 + p * 2 + 1] = v1;
        local_sum += v0 + v1;
        out_rb[p] = __floats2bfloat162_rn(v0, v1);
      }
      res_out_u4[idx] = out_rv;
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __bfloat1622float2(xb[p]);
        vals[v * 8 + p * 2 + 0] = xf.x;
        vals[v * 8 + p * 2 + 1] = xf.y;
        local_sum += xf.x + xf.y;
      }
    }
  }

  const float mean = block_reduce_sum(local_sum, smem) / static_cast<float>(hidden_size);

  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const float d = vals[i] - mean;
    vals[i] = d;
    local_var += d * d;
  }
  const float inv_std = rsqrtf(block_reduce_sum(local_var, smem) / static_cast<float>(hidden_size) + eps);

  const uint4* scale_u4 = reinterpret_cast<const uint4*>(scale_row);
  const uint4* shift_u4 = reinterpret_cast<const uint4*>(shift_row);
  uint4* norm_out_u4 = reinterpret_cast<uint4*>(norm_out + row_off);

#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int idx = threadIdx.x + v * kNormThreads;
    const uint4 sv = scale_u4[idx];
    const uint4 shv = shift_u4[idx];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* shb = reinterpret_cast<const __nv_bfloat162*>(&shv);
    uint4 out_nv;
    __nv_bfloat162* out_nb = reinterpret_cast<__nv_bfloat162*>(&out_nv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 sf = __bfloat1622float2(sb[p]);
      const float2 shf = __bfloat1622float2(shb[p]);
      const float o0 = vals[v * 8 + p * 2 + 0] * inv_std * (1.0f + sf.x) + shf.x;
      const float o1 = vals[v * 8 + p * 2 + 1] * inv_std * (1.0f + sf.y) + shf.y;
      out_nb[p] = __floats2bfloat162_rn(o0, o1);
    }
    norm_out_u4[idx] = out_nv;
  }
}

}  // namespace

struct GlmImageSm90Ops {
  static void run_packed_qkv_qknorm_rope(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView cos_table,
      tvm::ffi::TensorView sin_table,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      int64_t text_seq_len,
      double eps) {
    using namespace host;
    const int64_t batch_size = qkv.size(0);
    const int64_t seq_len = qkv.size(1);
    const int64_t num_heads = q_out.size(2);
    const int64_t num_tokens = batch_size * seq_len;
    auto device = SymbolicDevice{};
    device.set_value(qkv.device());
    const dim3 grid(
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>((num_heads + kWarpsPerQkvBlock - 1) / kWarpsPerQkvBlock),
        1);
    LaunchKernel(grid, kQkvThreads, device.unwrap())(
        glm_packed_qkv_qknorm_rope_kernel,
        static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        static_cast<const float*>(cos_table.data_ptr()),
        static_cast<const float*>(sin_table.data_ptr()),
        static_cast<__nv_bfloat16*>(q_out.data_ptr()),
        static_cast<__nv_bfloat16*>(k_out.data_ptr()),
        static_cast<__nv_bfloat16*>(v_out.data_ptr()),
        seq_len,
        num_heads,
        text_seq_len,
        static_cast<float>(eps));
  }

  static void run_qknorm_rope_inplace(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView cos_table,
      tvm::ffi::TensorView sin_table,
      int64_t text_seq_len,
      double eps) {
    using namespace host;
    const int64_t batch_size = q.size(0);
    const int64_t seq_len = q.size(1);
    const int64_t num_heads = q.size(2);
    const int64_t num_tokens = batch_size * seq_len;
    auto device = SymbolicDevice{};
    device.set_value(q.device());
    const dim3 grid(
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>((num_heads + kWarpsPerQkvBlock - 1) / kWarpsPerQkvBlock),
        1);
    LaunchKernel(grid, kQkvThreads, device.unwrap())(
        glm_qknorm_rope_inplace_kernel,
        static_cast<__nv_bfloat16*>(q.data_ptr()),
        static_cast<__nv_bfloat16*>(k.data_ptr()),
        static_cast<const float*>(cos_table.data_ptr()),
        static_cast<const float*>(sin_table.data_ptr()),
        seq_len,
        num_heads,
        text_seq_len,
        static_cast<float>(eps));
  }

  static void run_dual_stream_ln_modulate(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView scale_img,
      tvm::ffi::TensorView shift_img,
      tvm::ffi::TensorView scale_txt,
      tvm::ffi::TensorView shift_txt,
      tvm::ffi::TensorView norm_out,
      int64_t text_seq_len,
      double eps) {
    using namespace host;
    const int64_t batch_size = x.size(0);
    const int64_t seq_len = x.size(1);
    const int64_t hidden_size = x.size(2);
    auto device = SymbolicDevice{};
    device.set_value(x.device());
    const uint32_t grid = static_cast<uint32_t>(batch_size * seq_len);
    RuntimeCheck(hidden_size == 4096, "GLM-Image SM90 dual-stream norm requires hidden_size == 4096");
    LaunchKernel(grid, kNormThreads, device.unwrap())(
        glm_dual_stream_norm_kernel<false, 16, false>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        nullptr,
        nullptr,
        static_cast<const __nv_bfloat16*>(scale_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_img.data_ptr()),
        nullptr,
        static_cast<const __nv_bfloat16*>(scale_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_txt.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        nullptr,
        seq_len,
        text_seq_len,
        hidden_size,
        static_cast<float>(eps));
  }

  static void run_dual_stream_resnorm_modulate(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gate_img,
      tvm::ffi::TensorView scale_img,
      tvm::ffi::TensorView shift_img,
      tvm::ffi::TensorView gate_txt,
      tvm::ffi::TensorView scale_txt,
      tvm::ffi::TensorView shift_txt,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView res_out,
      int64_t text_seq_len,
      double eps) {
    using namespace host;
    const int64_t batch_size = x.size(0);
    const int64_t seq_len = x.size(1);
    const int64_t hidden_size = x.size(2);
    auto device = SymbolicDevice{};
    device.set_value(x.device());
    const uint32_t grid = static_cast<uint32_t>(batch_size * seq_len);
    RuntimeCheck(hidden_size == 4096, "GLM-Image SM90 dual-stream resnorm requires hidden_size == 4096");
    LaunchKernel(grid, kNormThreads, device.unwrap())(
        glm_dual_stream_norm_kernel<true, 16, false>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_txt.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        seq_len,
        text_seq_len,
        hidden_size,
        static_cast<float>(eps));
  }
  static void run_dual_stream_resnorm_modulate_split(
      tvm::ffi::TensorView x_img,
      tvm::ffi::TensorView x_txt,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gate_img,
      tvm::ffi::TensorView scale_img,
      tvm::ffi::TensorView shift_img,
      tvm::ffi::TensorView gate_txt,
      tvm::ffi::TensorView scale_txt,
      tvm::ffi::TensorView shift_txt,
      tvm::ffi::TensorView norm_out,
      tvm::ffi::TensorView res_out,
      int64_t text_seq_len,
      double eps) {
    using namespace host;
    const int64_t batch_size = residual.size(0);
    const int64_t seq_len = residual.size(1);
    const int64_t hidden_size = residual.size(2);
    auto device = SymbolicDevice{};
    device.set_value(residual.device());
    const uint32_t grid = static_cast<uint32_t>(batch_size * seq_len);
    RuntimeCheck(hidden_size == 4096, "GLM-Image SM90 dual-stream resnorm requires hidden_size == 4096");
    LaunchKernel(grid, kNormThreads, device.unwrap())(
        glm_dual_stream_norm_kernel<true, 16, true>,
        static_cast<const __nv_bfloat16*>(x_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(x_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_img.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale_txt.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift_txt.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        seq_len,
        text_seq_len,
        hidden_size,
        static_cast<float>(eps));
  }
};

}  // namespace glm_image_sm90

}  // namespace sglang
