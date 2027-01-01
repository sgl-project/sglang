// SPDX-License-Identifier: Apache-2.0
// Custom Hopper SM90 vectorized CUDA kernels for JoyImageEditTransformer3DModel:
// 1. joy_sm90_layernorm_mod: fused ModulateWan + LayerNormScaleShift (D=4096)
// 2. joy_sm90_add_gate_layernorm_mod: fused ModulateWan + residual+gate*update
//    + LayerNormScaleShift (intra-block attn->norm2, cross-block mlp->next norm1,
//    and final block mlp->norm_out)
// 3. joy_sm90_joint_qkv_qknorm_rope: single-launch half-warp uint4 fused strided
//    QK-Norm + non-NeoX RoPE + V-copy for both image and text streams directly
//    into contiguous [B, L_img + L_txt, 32, 128] joint_q, joint_k, joint_v.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace joy_sm90 {

constexpr int kHidden = 4096;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kVecsPerThread = 2;  // 2 * 8 bf16 = 16 bf16/thread -> 256 * 16 = 4096
constexpr int kHeadDim = 128;
constexpr int kNumHeads = 32;

struct alignas(16) bf16x8 {
  __nv_bfloat16 v[8];
};

__device__ __forceinline__ bf16x8 load_bf16x8(const __nv_bfloat16* ptr) {
  bf16x8 out;
  *reinterpret_cast<uint4*>(&out) = *reinterpret_cast<const uint4*>(ptr);
  return out;
}

__device__ __forceinline__ bf16x8 ldg_bf16x8(const __nv_bfloat16* ptr) {
  bf16x8 out;
  *reinterpret_cast<uint4*>(&out) = __ldg(reinterpret_cast<const uint4*>(ptr));
  return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const bf16x8& val) {
  *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(&val);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < kWarps) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      smem[0] = total;
    }
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset, 16);
  }
  return val;
}

__device__ __forceinline__ bf16x8 load_mod_bf16x8(
    const __nv_bfloat16* __restrict__ mod_table,
    const __nv_bfloat16* __restrict__ vec,
    int64_t vec_batch_offset,
    int slot,
    int col_base,
    int vec_slot_stride) {
  const bf16x8 m = ldg_bf16x8(mod_table + slot * kHidden + col_base);
  const bf16x8 v = ldg_bf16x8(vec + vec_batch_offset + slot * vec_slot_stride + col_base);
  bf16x8 out;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out.v[i] = __float2bfloat16(__bfloat162float(m.v[i]) + __bfloat162float(v.v[i]));
  }
  return out;
}

// Kernel 1: Fused ModulateWan + LayerNormScaleShift (used for block 0 norm1)
__global__ void joy_sm90_layernorm_mod_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod_table,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out,
    int num_tokens_per_batch,
    int slot_shift,
    int vec_slot_stride,
    int64_t vec_batch_stride,
    float eps) {
  __shared__ float smem[kWarps];
  const int row = blockIdx.x;
  const int b = row / num_tokens_per_batch;
  const int64_t row_off = static_cast<int64_t>(row) * kHidden;
  const int64_t vec_b_off = static_cast<int64_t>(b) * vec_batch_stride;

  float vals[16];
  float local_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kThreads) * 8;
    const bf16x8 xv = load_bf16x8(x + row_off + col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float f = __bfloat162float(xv.v[i]);
      vals[k * 8 + i] = f;
      local_sum += f;
    }
  }
  const float mean = block_reduce_sum(local_sum, smem) * (1.0f / static_cast<float>(kHidden));

  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = vals[i] - mean;
    local_var += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum(local_var, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kThreads) * 8;
    const bf16x8 sh = load_mod_bf16x8(mod_table, vec, vec_b_off, slot_shift, col, vec_slot_stride);
    const bf16x8 sc = load_mod_bf16x8(mod_table, vec, vec_b_off, slot_shift + 1, col, vec_slot_stride);
    bf16x8 ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float n = (vals[k * 8 + i] - mean) * rstd;
      const float y = n * (1.0f + __bfloat162float(sc.v[i])) + __bfloat162float(sh.v[i]);
      ov.v[i] = __float2bfloat16(y);
    }
    store_bf16x8(out + row_off + col, ov);
  }
}

// Kernel 2: Fused ModulateWan(gate) + residual + gate*update (in-place)
//           + optional LayerNorm + optional ModulateWan(shift/scale)
template <bool kDoNorm, bool kApplyMod>
__global__ void joy_sm90_add_gate_layernorm_mod_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ gate_mod_table,
    const __nv_bfloat16* __restrict__ next_mod_table,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ norm_out,
    int num_tokens_per_batch,
    int gate_slot,
    int next_shift_slot,
    int vec_slot_stride,
    int64_t vec_batch_stride,
    float eps) {
  __shared__ float smem[kWarps];
  const int row = blockIdx.x;
  const int b = row / num_tokens_per_batch;
  const int64_t row_off = static_cast<int64_t>(row) * kHidden;
  const int64_t vec_b_off = static_cast<int64_t>(b) * vec_batch_stride;

  float vals[16];
  float local_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kThreads) * 8;
    const bf16x8 rv = load_bf16x8(residual + row_off + col);
    const bf16x8 uv = load_bf16x8(update + row_off + col);
    const bf16x8 gv = load_mod_bf16x8(gate_mod_table, vec, vec_b_off, gate_slot, col, vec_slot_stride);
    bf16x8 res_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // Exact match to torch.addcmul(residual, update, gate): FP32 product + FP32 add -> BF16
      const float prod = __fmul_rn(__bfloat162float(uv.v[i]), __bfloat162float(gv.v[i]));
      const float added = __fadd_rn(__bfloat162float(rv.v[i]), prod);
      const __nv_bfloat16 y_bf16 = __float2bfloat16(added);
      res_new.v[i] = y_bf16;
      if constexpr (kDoNorm) {
        const float yf = __bfloat162float(y_bf16);
        vals[k * 8 + i] = yf;
        local_sum += yf;
      }
    }
    store_bf16x8(residual + row_off + col, res_new);
  }

  if constexpr (!kDoNorm) {
    return;
  }

  const float mean = block_reduce_sum(local_sum, smem) * (1.0f / static_cast<float>(kHidden));
  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = vals[i] - mean;
    local_var += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum(local_var, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kThreads) * 8;
    bf16x8 ov;
    if constexpr (kApplyMod) {
      const bf16x8 sh = load_mod_bf16x8(next_mod_table, vec, vec_b_off, next_shift_slot, col, vec_slot_stride);
      const bf16x8 sc = load_mod_bf16x8(next_mod_table, vec, vec_b_off, next_shift_slot + 1, col, vec_slot_stride);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float n = (vals[k * 8 + i] - mean) * rstd;
        ov.v[i] = __float2bfloat16(n * (1.0f + __bfloat162float(sc.v[i])) + __bfloat162float(sh.v[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov.v[i] = __float2bfloat16((vals[k * 8 + i] - mean) * rstd);
      }
    }
    store_bf16x8(norm_out + row_off + col, ov);
  }
}

// Kernel 3: Single-launch half-warp uint4 fused QK-Norm + non-NeoX RoPE + V-copy
//           for BOTH img_qkv and txt_qkv directly into contiguous joint_q/k/v.
// Token-contiguous work ordering keeps Q/K/V of the same token in the same L2 wave.
template <bool kHasTxtRope>
__global__ void joy_sm90_joint_qkv_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ img_qkv,  // [B, L_img, 3 * 4096]
    const __nv_bfloat16* __restrict__ txt_qkv,  // [B, L_txt, 3 * 4096]
    const __nv_bfloat16* __restrict__ img_q_w,  // [128]
    const __nv_bfloat16* __restrict__ img_k_w,  // [128]
    const __nv_bfloat16* __restrict__ txt_q_w,  // [128]
    const __nv_bfloat16* __restrict__ txt_k_w,  // [128]
    const float* __restrict__ vis_cos_sin,      // [L_img, 128]
    const float* __restrict__ txt_cos_sin,      // [L_txt, 128] or nullptr
    __nv_bfloat16* __restrict__ joint_q,        // [B, L_tot, 32, 128]
    __nv_bfloat16* __restrict__ joint_k,        // [B, L_tot, 32, 128]
    __nv_bfloat16* __restrict__ joint_v,        // [B, L_tot, 32, 128]
    int batch_size,
    int l_img,
    int l_txt,
    float eps) {
  const int lane16 = threadIdx.x & 15;
  const int hw_in_block = threadIdx.x >> 4;
  const int64_t work_id = static_cast<int64_t>(blockIdx.x) * 16 + hw_in_block;
  const int l_tot = l_img + l_txt;
  const int64_t total_works = static_cast<int64_t>(batch_size) * l_tot * (3 * kNumHeads);
  if (work_id >= total_works) return;

  const int64_t bt = work_id / (3 * kNumHeads);
  const int kh = static_cast<int>(work_id - bt * (3 * kNumHeads));
  const int qkv_kind = kh / kNumHeads;  // 0=Q, 1=K, 2=V
  const int head = kh - qkv_kind * kNumHeads;

  const int b = static_cast<int>(bt / l_tot);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * l_tot);

  const bool is_img = (t < l_img);
  const int local_t = is_img ? t : (t - l_img);
  const int elem_off = lane16 * 8;

  const __nv_bfloat16* src_base = is_img ? (img_qkv + (static_cast<int64_t>(b) * l_img + local_t) * (3 * kHidden) +
                                            qkv_kind * kHidden + head * kHeadDim)
                                         : (txt_qkv + (static_cast<int64_t>(b) * l_txt + local_t) * (3 * kHidden) +
                                            qkv_kind * kHidden + head * kHeadDim);

  __nv_bfloat16* dst_tensor = (qkv_kind == 0) ? joint_q : ((qkv_kind == 1) ? joint_k : joint_v);
  __nv_bfloat16* dst_base = dst_tensor + (bt * kNumHeads + head) * kHeadDim;

  const bf16x8 xv = load_bf16x8(src_base + elem_off);
  if (qkv_kind == 2) {
    store_bf16x8(dst_base + elem_off, xv);
    return;
  }

  const __nv_bfloat16* w_ptr = is_img ? ((qkv_kind == 0) ? img_q_w : img_k_w) : ((qkv_kind == 0) ? txt_q_w : txt_k_w);
  const bf16x8 wv = ldg_bf16x8(w_ptr + elem_off);

  float xf[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __bfloat162float(xv.v[i]);
    xf[i] = v;
    sum_sq += v * v;
  }
  const float rstd = rsqrtf(half_warp_reduce_sum(sum_sq) * (1.0f / static_cast<float>(kHeadDim)) + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf[i] = xf[i] * rstd * __bfloat162float(wv.v[i]);
  }

  bf16x8 ov;
  if (is_img || kHasTxtRope) {
    const float* cs_row = is_img ? (vis_cos_sin + static_cast<int64_t>(local_t) * kHeadDim)
                                 : (txt_cos_sin + static_cast<int64_t>(local_t) * kHeadDim);
    const int pair_off = lane16 * 4;
    const float4 cos4 = __ldg(reinterpret_cast<const float4*>(cs_row + pair_off));
    const float4 sin4 = __ldg(reinterpret_cast<const float4*>(cs_row + (kHeadDim / 2) + pair_off));
    const float c[4] = {cos4.x, cos4.y, cos4.z, cos4.w};
    const float s[4] = {sin4.x, sin4.y, sin4.z, sin4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x0 = xf[2 * p];
      const float x1 = xf[2 * p + 1];
      const float o0 = __fadd_rn(__fmul_rn(x0, c[p]), __fmul_rn(-x1, s[p]));
      const float o1 = __fadd_rn(__fmul_rn(x1, c[p]), __fmul_rn(x0, s[p]));
      ov.v[2 * p] = __float2bfloat16(o0);
      ov.v[2 * p + 1] = __float2bfloat16(o1);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.v[i] = __float2bfloat16(xf[i]);
    }
  }
  store_bf16x8(dst_base + elem_off, ov);
}

void launch_joy_sm90_layernorm_mod(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView mod_table,
    tvm::ffi::TensorView vec,
    tvm::ffi::TensorView out,
    int64_t slot_shift,
    double eps) {
  const int b = static_cast<int>(x.size(0));
  const int l = static_cast<int>(x.size(1));
  const int rows = b * l;
  if (rows == 0) return;
  const int vec_slot_stride = (vec.size(1) == 1) ? 0 : kHidden;
  const int64_t vec_batch_stride = (vec.size(0) == 1) ? 0 : (static_cast<int64_t>(vec.size(1)) * kHidden);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(x.device());
  joy_sm90_layernorm_mod_kernel<<<rows, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(mod_table.data_ptr()),
      static_cast<const __nv_bfloat16*>(vec.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      l,
      static_cast<int>(slot_shift),
      vec_slot_stride,
      vec_batch_stride,
      static_cast<float>(eps));
}

void launch_joy_sm90_add_gate_layernorm_mod(
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView update,
    tvm::ffi::TensorView gate_mod_table,
    tvm::ffi::TensorView next_mod_table,
    tvm::ffi::TensorView vec,
    tvm::ffi::TensorView norm_out,
    int64_t gate_slot,
    int64_t next_shift_slot,
    int64_t mode,  // 0=add_gate only, 1=add_gate+norm (no mod), 2=add_gate+norm+mod
    double eps) {
  const int b = static_cast<int>(residual.size(0));
  const int l = static_cast<int>(residual.size(1));
  const int rows = b * l;
  if (rows == 0) return;
  const int vec_slot_stride = (vec.size(1) == 1) ? 0 : kHidden;
  const int64_t vec_batch_stride = (vec.size(0) == 1) ? 0 : (static_cast<int64_t>(vec.size(1)) * kHidden);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(residual.device());
  auto* res_p = static_cast<__nv_bfloat16*>(residual.data_ptr());
  const auto* upd_p = static_cast<const __nv_bfloat16*>(update.data_ptr());
  const auto* gt_p = static_cast<const __nv_bfloat16*>(gate_mod_table.data_ptr());
  const auto* nt_p = static_cast<const __nv_bfloat16*>(next_mod_table.data_ptr());
  const auto* vec_p = static_cast<const __nv_bfloat16*>(vec.data_ptr());
  auto* out_p = static_cast<__nv_bfloat16*>(norm_out.data_ptr());
  if (mode == 2) {
    joy_sm90_add_gate_layernorm_mod_kernel<true, true><<<rows, kThreads, 0, stream>>>(
        res_p,
        upd_p,
        gt_p,
        nt_p,
        vec_p,
        out_p,
        l,
        static_cast<int>(gate_slot),
        static_cast<int>(next_shift_slot),
        vec_slot_stride,
        vec_batch_stride,
        static_cast<float>(eps));
  } else if (mode == 1) {
    joy_sm90_add_gate_layernorm_mod_kernel<true, false><<<rows, kThreads, 0, stream>>>(
        res_p,
        upd_p,
        gt_p,
        nt_p,
        vec_p,
        out_p,
        l,
        static_cast<int>(gate_slot),
        static_cast<int>(next_shift_slot),
        vec_slot_stride,
        vec_batch_stride,
        static_cast<float>(eps));
  } else {
    joy_sm90_add_gate_layernorm_mod_kernel<false, false><<<rows, kThreads, 0, stream>>>(
        res_p,
        upd_p,
        gt_p,
        nt_p,
        vec_p,
        out_p,
        l,
        static_cast<int>(gate_slot),
        static_cast<int>(next_shift_slot),
        vec_slot_stride,
        vec_batch_stride,
        static_cast<float>(eps));
  }
}

void launch_joy_sm90_joint_qkv_qknorm_rope(
    tvm::ffi::TensorView img_qkv,
    tvm::ffi::TensorView txt_qkv,
    tvm::ffi::TensorView img_q_w,
    tvm::ffi::TensorView img_k_w,
    tvm::ffi::TensorView txt_q_w,
    tvm::ffi::TensorView txt_k_w,
    tvm::ffi::TensorView vis_cos_sin,
    tvm::ffi::TensorView txt_cos_sin,
    tvm::ffi::TensorView joint_q,
    tvm::ffi::TensorView joint_k,
    tvm::ffi::TensorView joint_v,
    int64_t has_txt_rope,
    double eps) {
  const int b = static_cast<int>(img_qkv.size(0));
  const int l_img = static_cast<int>(img_qkv.size(1));
  const int l_txt = static_cast<int>(txt_qkv.size(1));
  const int64_t total_works = static_cast<int64_t>(b) * (l_img + l_txt) * (3 * kNumHeads);
  if (total_works == 0) return;
  const int blocks = static_cast<int>((total_works + 15) / 16);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(img_qkv.device());
  if (has_txt_rope) {
    joy_sm90_joint_qkv_qknorm_rope_kernel<true><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(img_qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(img_q_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(img_k_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_q_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_k_w.data_ptr()),
        static_cast<const float*>(vis_cos_sin.data_ptr()),
        static_cast<const float*>(txt_cos_sin.data_ptr()),
        static_cast<__nv_bfloat16*>(joint_q.data_ptr()),
        static_cast<__nv_bfloat16*>(joint_k.data_ptr()),
        static_cast<__nv_bfloat16*>(joint_v.data_ptr()),
        b,
        l_img,
        l_txt,
        static_cast<float>(eps));
  } else {
    joy_sm90_joint_qkv_qknorm_rope_kernel<false><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(img_qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(img_q_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(img_k_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_q_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(txt_k_w.data_ptr()),
        static_cast<const float*>(vis_cos_sin.data_ptr()),
        nullptr,
        static_cast<__nv_bfloat16*>(joint_q.data_ptr()),
        static_cast<__nv_bfloat16*>(joint_k.data_ptr()),
        static_cast<__nv_bfloat16*>(joint_v.data_ptr()),
        b,
        l_img,
        l_txt,
        static_cast<float>(eps));
  }
}

}  // namespace joy_sm90
}  // namespace sglang
