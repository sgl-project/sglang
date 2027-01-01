// SPDX-License-Identifier: Apache-2.0
// Custom Hopper SM90 vectorized CUDA kernels for HunyuanVideoTransformer3DModel (D=3072, H=24, HD=128):
// 1. hunyuan_sm90_layernorm_mod: vectorized uint4 LayerNormScaleShift (D=3072, 192 threads x 16 bf16 in regs)
// 2. hunyuan_sm90_add_gate_layernorm_mod: fused residual + gate*update (in-place) + 2-pass FP32 LayerNorm
//    + next-block scale/shift across single-stream block boundaries (D=3072)
// 3. hunyuan_sm90_qkv_qknorm_rope_single: single-launch half-warp uint4 fused strided QK-Norm
//    + non-NeoX image RoPE + V-copy for MMSingleStreamBlock ([B, L_tot, 9216] -> joint q/k/v)
// 4. hunyuan_sm90_qkv_qknorm_rope_double: single-launch half-warp uint4 fused strided QK-Norm
//    + non-NeoX image RoPE + V-copy for MMDoubleStreamBlock (img_qkv + txt_qkv -> joint q/k/v)

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace hunyuan_sm90 {

constexpr int kHidden = 3072;
constexpr int kNormThreads = 192;  // 6 warps x 32 threads x 16 bf16 = 3072 elements strictly in registers
constexpr int kNormWarps = kNormThreads / 32;
constexpr int kVecsPerThread = 2;  // 2 x uint4 = 16 bf16
constexpr int kHeadDim = 128;
constexpr int kNumHeads = 24;
constexpr int kRopeThreads = 256;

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

__device__ __forceinline__ float block_reduce_sum_6w(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float total = (lane < kNormWarps) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      smem[0] = total;
    }
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset, 16);
  }
  return val;
}

// Kernel 1: LayerNormScaleShift for D=3072
__global__ void hunyuan_sm90_layernorm_mod_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,  // [B, 3072]
    const __nv_bfloat16* __restrict__ scale,  // [B, 3072]
    __nv_bfloat16* __restrict__ out,
    int l_tokens,
    int64_t mod_batch_stride,
    float eps) {
  __shared__ float smem[kNormWarps];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / l_tokens;
  const int64_t row_off = row * kHidden;
  const int64_t mod_off = b * mod_batch_stride;

  float vals[16];
  float local_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kNormThreads) * 8;
    const bf16x8 xv = load_bf16x8(x + row_off + col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float f = __bfloat162float(xv.v[i]);
      vals[k * 8 + i] = f;
      local_sum += f;
    }
  }
  const float mean = block_reduce_sum_6w(local_sum, smem) * (1.0f / static_cast<float>(kHidden));

  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = vals[i] - mean;
    local_var += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum_6w(local_var, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kNormThreads) * 8;
    const bf16x8 sh = ldg_bf16x8(shift + mod_off + col);
    const bf16x8 sc = ldg_bf16x8(scale + mod_off + col);
    bf16x8 ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float n = (vals[k * 8 + i] - mean) * rstd;
      ov.v[i] = __float2bfloat16(n * (1.0f + __bfloat162float(sc.v[i])) + __bfloat162float(sh.v[i]));
    }
    store_bf16x8(out + row_off + col, ov);
  }
}

// Kernel 2: Fused residual + gate*update (in-place) + optional LayerNormScaleShift (D=3072)
template <bool kDoNorm>
__global__ void hunyuan_sm90_add_gate_layernorm_mod_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ gate,        // [B, 3072]
    const __nv_bfloat16* __restrict__ next_shift,  // [B, 3072] or nullptr
    const __nv_bfloat16* __restrict__ next_scale,  // [B, 3072] or nullptr
    __nv_bfloat16* __restrict__ norm_out,
    int l_tokens,
    int64_t gate_batch_stride,
    int64_t next_batch_stride,
    float eps) {
  __shared__ float smem[kNormWarps];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t b = row / l_tokens;
  const int64_t row_off = row * kHidden;
  const int64_t gate_off = b * gate_batch_stride;

  float vals[16];
  float local_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kNormThreads) * 8;
    const bf16x8 rv = load_bf16x8(residual + row_off + col);
    const bf16x8 uv = load_bf16x8(update + row_off + col);
    const bf16x8 gv = ldg_bf16x8(gate + gate_off + col);
    bf16x8 res_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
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

  const float mean = block_reduce_sum_6w(local_sum, smem) * (1.0f / static_cast<float>(kHidden));
  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float d = vals[i] - mean;
    local_var += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum_6w(local_var, smem) * (1.0f / static_cast<float>(kHidden)) + eps);

  const int64_t next_off = b * next_batch_stride;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int col = (threadIdx.x + k * kNormThreads) * 8;
    const bf16x8 sh = ldg_bf16x8(next_shift + next_off + col);
    const bf16x8 sc = ldg_bf16x8(next_scale + next_off + col);
    bf16x8 ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float n = (vals[k * 8 + i] - mean) * rstd;
      ov.v[i] = __float2bfloat16(n * (1.0f + __bfloat162float(sc.v[i])) + __bfloat162float(sh.v[i]));
    }
    store_bf16x8(norm_out + row_off + col, ov);
  }
}

// Kernel 3: Single-stream QKV [B, L_tot, 9216] -> QK-Norm + img non-NeoX RoPE + V-copy -> joint_q/k/v
__global__ void hunyuan_sm90_qkv_qknorm_rope_single_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [B, L_tot, 3 * 3072]
    const __nv_bfloat16* __restrict__ q_w,  // [128]
    const __nv_bfloat16* __restrict__ k_w,  // [128]
    const float* __restrict__ cos_ptr,      // [L_img, 64]
    const float* __restrict__ sin_ptr,      // [L_img, 64]
    __nv_bfloat16* __restrict__ joint_q,    // [B, L_tot, 24, 128]
    __nv_bfloat16* __restrict__ joint_k,    // [B, L_tot, 24, 128]
    __nv_bfloat16* __restrict__ joint_v,    // [B, L_tot, 24, 128]
    int batch_size,
    int l_img,
    int l_tot,
    int64_t cos_stride,
    int64_t sin_stride,
    float eps) {
  const int lane16 = threadIdx.x & 15;
  const int hw_in_block = threadIdx.x >> 4;
  const int64_t work_id = static_cast<int64_t>(blockIdx.x) * 16 + hw_in_block;
  const int64_t total_works = static_cast<int64_t>(batch_size) * l_tot * (3 * kNumHeads);
  if (work_id >= total_works) return;

  const int64_t bt = work_id / (3 * kNumHeads);
  const int kh = static_cast<int>(work_id - bt * (3 * kNumHeads));
  const int qkv_kind = kh / kNumHeads;  // 0=Q, 1=K, 2=V
  const int head = kh - qkv_kind * kNumHeads;
  const int b = static_cast<int>(bt / l_tot);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * l_tot);
  const int elem_off = lane16 * 8;

  const __nv_bfloat16* src_base = qkv + bt * (3 * kHidden) + qkv_kind * kHidden + head * kHeadDim;
  __nv_bfloat16* dst_tensor = (qkv_kind == 0) ? joint_q : ((qkv_kind == 1) ? joint_k : joint_v);
  __nv_bfloat16* dst_base = dst_tensor + (bt * kNumHeads + head) * kHeadDim;

  const bf16x8 xv = load_bf16x8(src_base + elem_off);
  if (qkv_kind == 2) {
    store_bf16x8(dst_base + elem_off, xv);
    return;
  }

  const bf16x8 wv = ldg_bf16x8(((qkv_kind == 0) ? q_w : k_w) + elem_off);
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
  if (t < l_img) {
    const int pair_off = lane16 * 4;
    const float4 cos4 =
        __ldg(reinterpret_cast<const float4*>(cos_ptr + static_cast<int64_t>(t) * cos_stride + pair_off));
    const float4 sin4 =
        __ldg(reinterpret_cast<const float4*>(sin_ptr + static_cast<int64_t>(t) * sin_stride + pair_off));
    const float c[4] = {cos4.x, cos4.y, cos4.z, cos4.w};
    const float s[4] = {sin4.x, sin4.y, sin4.z, sin4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x0 = xf[2 * p];
      const float x1 = xf[2 * p + 1];
      ov.v[2 * p] = __float2bfloat16(fmaf(-x1, s[p], x0 * c[p]));
      ov.v[2 * p + 1] = __float2bfloat16(fmaf(x0, s[p], x1 * c[p]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.v[i] = __float2bfloat16(xf[i]);
    }
  }
  store_bf16x8(dst_base + elem_off, ov);
}

// Kernel 4: Double-stream img_qkv + txt_qkv -> QK-Norm + img non-NeoX RoPE + V-copy -> joint_q/k/v
__global__ void hunyuan_sm90_qkv_qknorm_rope_double_kernel(
    const __nv_bfloat16* __restrict__ img_qkv,  // [B, L_img, 9216]
    const __nv_bfloat16* __restrict__ txt_qkv,  // [B, L_txt, 9216]
    const __nv_bfloat16* __restrict__ img_q_w,  // [128]
    const __nv_bfloat16* __restrict__ img_k_w,  // [128]
    const __nv_bfloat16* __restrict__ txt_q_w,  // [128]
    const __nv_bfloat16* __restrict__ txt_k_w,  // [128]
    const float* __restrict__ cos_ptr,          // [L_img, 64]
    const float* __restrict__ sin_ptr,          // [L_img, 64]
    __nv_bfloat16* __restrict__ joint_q,        // [B, L_tot, 24, 128]
    __nv_bfloat16* __restrict__ joint_k,        // [B, L_tot, 24, 128]
    __nv_bfloat16* __restrict__ joint_v,        // [B, L_tot, 24, 128]
    int batch_size,
    int l_img,
    int l_txt,
    int64_t cos_stride,
    int64_t sin_stride,
    float eps) {
  const int lane16 = threadIdx.x & 15;
  const int hw_in_block = threadIdx.x >> 4;
  const int64_t work_id = static_cast<int64_t>(blockIdx.x) * 16 + hw_in_block;
  const int l_tot = l_img + l_txt;
  const int64_t total_works = static_cast<int64_t>(batch_size) * l_tot * (3 * kNumHeads);
  if (work_id >= total_works) return;

  const int64_t bt = work_id / (3 * kNumHeads);
  const int kh = static_cast<int>(work_id - bt * (3 * kNumHeads));
  const int qkv_kind = kh / kNumHeads;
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
  if (is_img) {
    const int pair_off = lane16 * 4;
    const float4 cos4 =
        __ldg(reinterpret_cast<const float4*>(cos_ptr + static_cast<int64_t>(local_t) * cos_stride + pair_off));
    const float4 sin4 =
        __ldg(reinterpret_cast<const float4*>(sin_ptr + static_cast<int64_t>(local_t) * sin_stride + pair_off));
    const float c[4] = {cos4.x, cos4.y, cos4.z, cos4.w};
    const float s[4] = {sin4.x, sin4.y, sin4.z, sin4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x0 = xf[2 * p];
      const float x1 = xf[2 * p + 1];
      ov.v[2 * p] = __float2bfloat16(fmaf(-x1, s[p], x0 * c[p]));
      ov.v[2 * p + 1] = __float2bfloat16(fmaf(x0, s[p], x1 * c[p]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.v[i] = __float2bfloat16(xf[i]);
    }
  }
  store_bf16x8(dst_base + elem_off, ov);
}

void launch_hunyuan_sm90_layernorm_mod(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView shift,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out,
    double eps) {
  const int b = static_cast<int>(x.size(0));
  const int l = static_cast<int>(x.size(1));
  const int rows = b * l;
  if (rows == 0) return;
  const int64_t mod_stride = (shift.size(0) == 1) ? 0 : kHidden;
  const cudaStream_t stream = host::LaunchKernel::resolve_device(x.device());
  hunyuan_sm90_layernorm_mod_kernel<<<rows, kNormThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(shift.data_ptr()),
      static_cast<const __nv_bfloat16*>(scale.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      l,
      mod_stride,
      static_cast<float>(eps));
}

void launch_hunyuan_sm90_add_gate_layernorm_mod(
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView update,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView next_shift,
    tvm::ffi::TensorView next_scale,
    tvm::ffi::TensorView norm_out,
    int64_t do_norm,
    double eps) {
  const int b = static_cast<int>(residual.size(0));
  const int l = static_cast<int>(residual.size(1));
  const int rows = b * l;
  if (rows == 0) return;
  const int64_t gate_stride = (gate.size(0) == 1) ? 0 : kHidden;
  const int64_t next_stride = (next_shift.size(0) == 1) ? 0 : kHidden;
  const cudaStream_t stream = host::LaunchKernel::resolve_device(residual.device());
  if (do_norm) {
    hunyuan_sm90_add_gate_layernorm_mod_kernel<true><<<rows, kNormThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(update.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<const __nv_bfloat16*>(next_shift.data_ptr()),
        static_cast<const __nv_bfloat16*>(next_scale.data_ptr()),
        static_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        l,
        gate_stride,
        next_stride,
        static_cast<float>(eps));
  } else {
    hunyuan_sm90_add_gate_layernorm_mod_kernel<false><<<rows, kNormThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(update.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        nullptr,
        nullptr,
        nullptr,
        l,
        gate_stride,
        0,
        static_cast<float>(eps));
  }
}

void launch_hunyuan_sm90_qkv_qknorm_rope_single(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView q_w,
    tvm::ffi::TensorView k_w,
    tvm::ffi::TensorView cos,
    tvm::ffi::TensorView sin,
    tvm::ffi::TensorView joint_q,
    tvm::ffi::TensorView joint_k,
    tvm::ffi::TensorView joint_v,
    int64_t l_img,
    double eps) {
  const int b = static_cast<int>(qkv.size(0));
  const int l_tot = static_cast<int>(qkv.size(1));
  const int64_t total_works = static_cast<int64_t>(b) * l_tot * (3 * kNumHeads);
  if (total_works == 0) return;
  const int blocks = static_cast<int>((total_works + 15) / 16);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(qkv.device());
  hunyuan_sm90_qkv_qknorm_rope_single_kernel<<<blocks, kRopeThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      static_cast<const __nv_bfloat16*>(q_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(k_w.data_ptr()),
      static_cast<const float*>(cos.data_ptr()),
      static_cast<const float*>(sin.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_q.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_k.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_v.data_ptr()),
      b,
      static_cast<int>(l_img),
      l_tot,
      cos.stride(0),
      sin.stride(0),
      static_cast<float>(eps));
}

void launch_hunyuan_sm90_qkv_qknorm_rope_double(
    tvm::ffi::TensorView img_qkv,
    tvm::ffi::TensorView txt_qkv,
    tvm::ffi::TensorView img_q_w,
    tvm::ffi::TensorView img_k_w,
    tvm::ffi::TensorView txt_q_w,
    tvm::ffi::TensorView txt_k_w,
    tvm::ffi::TensorView cos,
    tvm::ffi::TensorView sin,
    tvm::ffi::TensorView joint_q,
    tvm::ffi::TensorView joint_k,
    tvm::ffi::TensorView joint_v,
    double eps) {
  const int b = static_cast<int>(img_qkv.size(0));
  const int l_img = static_cast<int>(img_qkv.size(1));
  const int l_txt = static_cast<int>(txt_qkv.size(1));
  const int64_t total_works = static_cast<int64_t>(b) * (l_img + l_txt) * (3 * kNumHeads);
  if (total_works == 0) return;
  const int blocks = static_cast<int>((total_works + 15) / 16);
  const cudaStream_t stream = host::LaunchKernel::resolve_device(img_qkv.device());
  hunyuan_sm90_qkv_qknorm_rope_double_kernel<<<blocks, kRopeThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(img_qkv.data_ptr()),
      static_cast<const __nv_bfloat16*>(txt_qkv.data_ptr()),
      static_cast<const __nv_bfloat16*>(img_q_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(img_k_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(txt_q_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(txt_k_w.data_ptr()),
      static_cast<const float*>(cos.data_ptr()),
      static_cast<const float*>(sin.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_q.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_k.data_ptr()),
      static_cast<__nv_bfloat16*>(joint_v.data_ptr()),
      b,
      l_img,
      l_txt,
      cos.stride(0),
      sin.stride(0),
      static_cast<float>(eps));
}

}  // namespace hunyuan_sm90
}  // namespace sglang
