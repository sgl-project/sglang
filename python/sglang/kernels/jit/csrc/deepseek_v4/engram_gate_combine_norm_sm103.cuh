// SM103a fused Engram gate + 4-stream mHC combine + RMSNorm (+ optional MXFP8 quant).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace engram_gate_sm103 {

constexpr int32_t kHidden = 5120;
constexpr int32_t kHiddenVecs = 640;
constexpr int64_t kTileBytes = 128 * 160;
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
constexpr float kInvSqrtHidden = 0.013975424859373686f;

SGL_DEVICE uint4 ld_g128_nc(void const* const ptr) {
  uint4 val;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

SGL_DEVICE uint4 ld_g128_cs(void const* const ptr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

SGL_DEVICE void st_g128_noalloc(void* const ptr, uint4 const val) {
#if SGL_ARCH_HOPPER_OR_GREATER
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
               "r"(val.x),
               "r"(val.y),
               "r"(val.z),
               "r"(val.w));
#else
  *reinterpret_cast<uint4*>(ptr) = val;
#endif
}

SGL_DEVICE void ld_g128_nc_f4(float const* const ptr, float (&out)[4]) {
  uint4 const raw = ld_g128_nc(ptr);
  out[0] = __uint_as_float(raw.x);
  out[1] = __uint_as_float(raw.y);
  out[2] = __uint_as_float(raw.z);
  out[3] = __uint_as_float(raw.w);
}

SGL_DEVICE uint32_t cast_to_ue8m0_quant(float const amax) {
  float const normalized = __fmul_rn(amax, 1.0f / 448.0f);
  uint32_t const bits = __float_as_uint(normalized);
  uint32_t const exp = (bits >> 23) & 0xffu;
  uint32_t const mant = bits & 0x7fffffu;
  bool const bump = (mant != 0u) && !((exp == 0u) && (mant <= 0x400000u));
  return (normalized <= 0.0f) ? 0u : min(exp + static_cast<uint32_t>(bump), 254u);
}

SGL_DEVICE uint32_t pack_sf4_lanes(uint32_t const sf) {
  uint32_t const s1 = __shfl_down_sync(0xffffffffu, sf, 4);
  uint32_t const s2 = __shfl_down_sync(0xffffffffu, sf, 8);
  uint32_t const s3 = __shfl_down_sync(0xffffffffu, sf, 12);
  return (sf & 0xffu) | ((s1 & 0xffu) << 8) | ((s2 & 0xffu) << 16) | ((s3 & 0xffu) << 24);
}

template <bool kWeightFp32>
SGL_DEVICE void load_weight_vec(void const* const ptr, int32_t const elem_off, float2 (&out)[4]) {
  if constexpr (kWeightFp32) {
    float const* const fp = static_cast<float const*>(ptr) + elem_off;
    uint4 const lo = ld_g128_nc(fp);
    uint4 const hi = ld_g128_nc(fp + 4);
    out[0] = make_float2(__uint_as_float(lo.x), __uint_as_float(lo.y));
    out[1] = make_float2(__uint_as_float(lo.z), __uint_as_float(lo.w));
    out[2] = make_float2(__uint_as_float(hi.x), __uint_as_float(hi.y));
    out[3] = make_float2(__uint_as_float(hi.z), __uint_as_float(hi.w));
  } else {
    uint4 const raw = ld_g128_nc(static_cast<__nv_bfloat16 const*>(ptr) + elem_off);
    __nv_bfloat162 const* const pairs = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      out[k] = __bfloat1622float2(pairs[k]);
    }
  }
}

struct FusedParams {
  __nv_bfloat16 const* x;
  __nv_bfloat16 const* kv;
  void const* q_weight;
  void const* k_weight;
  void const* ids;
  float const* pre;
  __nv_bfloat16 const* norm_weight;
  __nv_bfloat16* residual_out;
  __nv_bfloat16* output;
  uint8_t* q;
  uint8_t* sf;
  int64_t rows;
  int64_t image_token_id;
  float gate_eps;
  float clamp_value;
  float norm_eps;
  bool ids_is_int32;
};

// Low-register 3-pass design using BF16 smem_comb[5120] (10 KB/CTA, 6 CTAs/SM on SM103a).
template <int32_t kThreads, int32_t kMinBlocks, bool kWeightFp32, bool kHasIds, bool kQuant, bool kWriteOutput>
__global__ void __launch_bounds__(kThreads, kMinBlocks)
    engram_gate_combine_norm_sm103_kernel(FusedParams const __grid_constant__ p) {
  constexpr int32_t kWarps = kThreads / 32;
  constexpr int32_t kVPT = kHiddenVecs / kThreads;

  int64_t const row = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = tid & 31;
  int32_t const warp = tid >> 5;

  device::PDLWaitPrimary<true>();

  bool is_image = false;
  if constexpr (kHasIds) {
    int64_t const tok = p.ids_is_int32 ? static_cast<int64_t>(static_cast<int32_t const*>(p.ids)[row])
                                       : static_cast<int64_t const*>(p.ids)[row];
    is_image = (tok == p.image_token_id);
  }

  float pre_v[4];
  ld_g128_nc_f4(p.pre + row * 4, pre_v);

  __nv_bfloat16 const* const x_row = p.x + row * 4 * kHidden;
  __nv_bfloat16 const* const kv_row = p.kv + row * 5 * kHidden;
  __nv_bfloat16 const* const val_row = kv_row + 4 * kHidden;
  __nv_bfloat16* const res_row = p.residual_out + row * 4 * kHidden;

  __shared__ float smem_reduce[kWarps * 3];
  __shared__ alignas(16) __nv_bfloat16 smem_comb[kHidden];

  // Pass 1: compute the 4 scalar Engram gate multipliers with minimal live registers.
  float gate_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (!is_image) {
    for (int32_t hc = 0; hc < 4; ++hc) {
      float sum_x2 = 0.0f;
      float sum_k2 = 0.0f;
      float dot_qk = 0.0f;

      __nv_bfloat16 const* const x_hc = x_row + hc * kHidden;
      __nv_bfloat16 const* const k_hc = kv_row + hc * kHidden;
      int32_t const w_hc_off = hc * kHidden;

#pragma unroll
      for (int32_t v = 0; v < kVPT; ++v) {
        int32_t const elem_off = (tid + v * kThreads) * 8;
        uint4 const xr = ld_g128_nc(x_hc + elem_off);
        uint4 const kr = ld_g128_cs(k_hc + elem_off);
        __nv_bfloat162 const* const xp = reinterpret_cast<__nv_bfloat162 const*>(&xr);
        __nv_bfloat162 const* const kp = reinterpret_cast<__nv_bfloat162 const*>(&kr);
        float2 qw[4];
        float2 kw[4];
        load_weight_vec<kWeightFp32>(p.q_weight, w_hc_off + elem_off, qw);
        load_weight_vec<kWeightFp32>(p.k_weight, w_hc_off + elem_off, kw);

#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          float2 const xf = __bfloat1622float2(xp[j]);
          float2 const kf = __bfloat1622float2(kp[j]);
          sum_x2 = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sum_x2));
          sum_k2 = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, sum_k2));
          float const w0 = qw[j].x * kw[j].x;
          float const w1 = qw[j].y * kw[j].y;
          dot_qk = fmaf(xf.x * kf.x, w0, fmaf(xf.y * kf.y, w1, dot_qk));
        }
      }

#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        sum_x2 += __shfl_xor_sync(0xffffffffu, sum_x2, off);
        sum_k2 += __shfl_xor_sync(0xffffffffu, sum_k2, off);
        dot_qk += __shfl_xor_sync(0xffffffffu, dot_qk, off);
      }

      if (lane == 0) {
        smem_reduce[warp] = sum_x2;
        smem_reduce[kWarps + warp] = sum_k2;
        smem_reduce[2 * kWarps + warp] = dot_qk;
      }
      __syncthreads();

      if (warp == 0) {
        float bx = (lane < kWarps) ? smem_reduce[lane] : 0.0f;
        float bk = (lane < kWarps) ? smem_reduce[kWarps + lane] : 0.0f;
        float bd = (lane < kWarps) ? smem_reduce[2 * kWarps + lane] : 0.0f;
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          bx += __shfl_xor_sync(0xffffffffu, bx, off);
          bk += __shfl_xor_sync(0xffffffffu, bk, off);
          bd += __shfl_xor_sync(0xffffffffu, bd, off);
        }
        if (lane == 0) {
          float const inv_q = rsqrtf(bx * kInvHidden + p.gate_eps);
          float const inv_k = rsqrtf(bk * kInvHidden + p.gate_eps);
          float const raw_gate = bd * inv_q * inv_k * kInvSqrtHidden;
          float const sg = copysignf(sqrtf(fmaxf(fabsf(raw_gate), p.clamp_value)), raw_gate);
          smem_reduce[0] = 1.0f / (1.0f + __expf(-sg));
        }
      }
      __syncthreads();
      gate_scale[hc] = smem_reduce[0];
      __syncthreads();
    }
  }

  // Pass 2: read value once, write gated residual_out (4 streams), combine into smem_comb + sum_c2.
  float sum_c2 = 0.0f;
#pragma unroll
  for (int32_t v = 0; v < kVPT; ++v) {
    int32_t const elem_off = (tid + v * kThreads) * 8;
    float2 vf[4];
    if (!is_image) {
      uint4 const vr = ld_g128_cs(val_row + elem_off);
      __nv_bfloat162 const* const vp = reinterpret_cast<__nv_bfloat162 const*>(&vr);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        vf[j] = __bfloat1622float2(vp[j]);
      }
    }

    float2 comb[4] = {
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
    };

#pragma unroll
    for (int32_t hc = 0; hc < 4; ++hc) {
      uint4 const xr = ld_g128_nc(x_row + hc * kHidden + elem_off);
      __nv_bfloat162 const* const xp = reinterpret_cast<__nv_bfloat162 const*>(&xr);
      float const phc = pre_v[hc];
      if (is_image) {
        st_g128_noalloc(res_row + hc * kHidden + elem_off, xr);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          float2 const xf = __bfloat1622float2(xp[j]);
          comb[j].x = fmaf(phc, xf.x, comb[j].x);
          comb[j].y = fmaf(phc, xf.y, comb[j].y);
        }
      } else {
        float const g = gate_scale[hc];
        uint4 out_pack;
        __nv_bfloat162* const op = reinterpret_cast<__nv_bfloat162*>(&out_pack);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          float2 const xf = __bfloat1622float2(xp[j]);
          float2 const rf = make_float2(fmaf(g, vf[j].x, xf.x), fmaf(g, vf[j].y, xf.y));
          __nv_bfloat162 const rb = __float22bfloat162_rn(rf);
          op[j] = rb;
          float2 const rbf = __bfloat1622float2(rb);
          comb[j].x = fmaf(phc, rbf.x, comb[j].x);
          comb[j].y = fmaf(phc, rbf.y, comb[j].y);
        }
        st_g128_noalloc(res_row + hc * kHidden + elem_off, out_pack);
      }
    }

    uint4 cb_pack;
    __nv_bfloat162* const cbp = reinterpret_cast<__nv_bfloat162*>(&cb_pack);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      __nv_bfloat162 const cb = __float22bfloat162_rn(comb[j]);
      cbp[j] = cb;
      float2 const cbf = __bfloat1622float2(cb);
      sum_c2 = fmaf(cbf.x, cbf.x, fmaf(cbf.y, cbf.y, sum_c2));
    }
    reinterpret_cast<uint4*>(smem_comb)[tid + v * kThreads] = cb_pack;
  }

#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sum_c2 += __shfl_xor_sync(0xffffffffu, sum_c2, off);
  }
  if (lane == 0) {
    smem_reduce[warp] = sum_c2;
  }
  __syncthreads();
  if (warp == 0) {
    float bc = (lane < kWarps) ? smem_reduce[lane] : 0.0f;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      bc += __shfl_xor_sync(0xffffffffu, bc, off);
    }
    if (lane == 0) {
      smem_reduce[0] = rsqrtf(bc * kInvHidden + p.norm_eps);
    }
  }
  __syncthreads();
  float const inv_rms = smem_reduce[0];

  // Pass 3: RMSNorm + optional BF16 output + optional FlashInfer 128x4 MXFP8 quant.
#pragma unroll
  for (int32_t v = 0; v < kVPT; ++v) {
    int32_t const vid = tid + v * kThreads;
    int32_t const elem_off = vid * 8;
    uint4 const wr = ld_g128_nc(p.norm_weight + elem_off);
    __nv_bfloat162 const* const wp = reinterpret_cast<__nv_bfloat162 const*>(&wr);
    uint4 const cb_pack = reinterpret_cast<uint4 const*>(smem_comb)[vid];
    __nv_bfloat162 const* const cbp = reinterpret_cast<__nv_bfloat162 const*>(&cb_pack);
    uint4 out_bf16;
    __nv_bfloat162* const op = reinterpret_cast<__nv_bfloat162*>(&out_bf16);
    float2 y_fp[4];
    float amax = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      float2 const wf = __bfloat1622float2(wp[j]);
      float2 const cf = __bfloat1622float2(cbp[j]);
      __nv_bfloat162 const yb = __float22bfloat162_rn(make_float2(cf.x * inv_rms * wf.x, cf.y * inv_rms * wf.y));
      op[j] = yb;
      if constexpr (kQuant) {
        y_fp[j] = __bfloat1622float2(yb);
        amax = fmaxf(amax, fmaxf(fabsf(y_fp[j].x), fabsf(y_fp[j].y)));
      }
    }
    if constexpr (kWriteOutput) {
      st_g128_noalloc(p.output + row * kHidden + elem_off, out_bf16);
    }
    if constexpr (kQuant) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      uint32_t const sf = cast_to_ue8m0_quant(amax);
      float const inv_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
      uint2 q_pack;
      __nv_fp8x2_e4m3* const qp = reinterpret_cast<__nv_fp8x2_e4m3*>(&q_pack);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        qp[j] = __nv_fp8x2_e4m3(make_float2(y_fp[j].x * inv_scale, y_fp[j].y * inv_scale));
      }
      *reinterpret_cast<uint2*>(p.q + row * kHidden + elem_off) = q_pack;
      uint32_t const sf4 = pack_sf4_lanes(sf);
      if ((vid & 15) == 0) {
        int32_t const col4 = vid >> 4;
        int64_t const tile_base = (row / 128) * kTileBytes;
        int32_t const r = static_cast<int32_t>(row & 127);
        int64_t const sf_off = tile_base + static_cast<int64_t>(col4) * 512 + (r & 31) * 16 + (r >> 5) * 4;
        *reinterpret_cast<uint32_t*>(p.sf + sf_off) = sf4;
      }
    }
  }

  if constexpr (kQuant) {
    int32_t const first_pad = static_cast<int32_t>(p.rows % 128);
    if (first_pad != 0) {
      int64_t const stride = p.rows * kThreads;
      uint32_t* const tile = reinterpret_cast<uint32_t*>(p.sf + (p.rows / 128) * kTileBytes);
      for (int64_t i = row * kThreads + tid; i < kTileBytes / 4; i += stride) {
        if ((i % 4) * 32 + (i % 128) / 4 >= first_pad) {
          tile[i] = 0u;
        }
      }
    }
  }

  device::PDLTriggerSecondary<true>();
}

template <int32_t kThreads, int32_t kMinBlocks, bool kWeightFp32, bool kHasIds>
void dispatch_quant(FusedParams const& p, bool const quant, bool const write_output, DLDevice const device) {
  host::LaunchKernel launch(dim3(static_cast<uint32_t>(p.rows)), dim3(static_cast<uint32_t>(kThreads)), device);
  launch.enable_pdl(true);
  if (quant) {
    if (write_output) {
      launch(engram_gate_combine_norm_sm103_kernel<kThreads, kMinBlocks, kWeightFp32, kHasIds, true, true>, p);
    } else {
      launch(engram_gate_combine_norm_sm103_kernel<kThreads, kMinBlocks, kWeightFp32, kHasIds, true, false>, p);
    }
  } else {
    launch(engram_gate_combine_norm_sm103_kernel<kThreads, kMinBlocks, kWeightFp32, kHasIds, false, true>, p);
  }
}

template <int32_t kThreads, int32_t kMinBlocks>
void dispatch_variants(
    FusedParams const& p,
    bool const weight_fp32,
    bool const has_ids,
    bool const quant,
    bool const write_output,
    DLDevice const device) {
  int32_t const key = (static_cast<int32_t>(weight_fp32) << 1) | static_cast<int32_t>(has_ids);
  switch (key) {
    case 0:
      dispatch_quant<kThreads, kMinBlocks, false, false>(p, quant, write_output, device);
      return;
    case 1:
      dispatch_quant<kThreads, kMinBlocks, false, true>(p, quant, write_output, device);
      return;
    case 2:
      dispatch_quant<kThreads, kMinBlocks, true, false>(p, quant, write_output, device);
      return;
    case 3:
      dispatch_quant<kThreads, kMinBlocks, true, true>(p, quant, write_output, device);
      return;
  }
}

}  // namespace engram_gate_sm103

struct EngramGateCombineNormSm103 {
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView q_weight,
      tvm::ffi::TensorView k_weight,
      tvm::ffi::Optional<tvm::ffi::TensorView> ids,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView norm_weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> output,
      tvm::ffi::Optional<tvm::ffi::TensorView> q,
      tvm::ffi::Optional<tvm::ffi::TensorView> sf,
      int64_t const image_token_id,
      float const gate_eps,
      float const clamp_value,
      float const norm_eps,
      bool const quant) {
    using namespace host;
    auto m_sym = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m_sym, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(x).verify(residual_out);
    TensorMatcher({m_sym, 5 * 5120}).with_dtype<bf16_t>().with_device(dev).verify(kv);
    TensorMatcher({m_sym, 4}).with_dtype<float>().with_device(dev).verify(pre);
    TensorMatcher({5120}).with_dtype<bf16_t>().with_device(dev).verify(norm_weight);

    int64_t const rows = m_sym.unwrap();
    if (rows == 0) {
      return;
    }

    bool const qw_fp32 = (q_weight.dtype().code == kDLFloat && q_weight.dtype().bits == 32);
    bool const kw_fp32 = (k_weight.dtype().code == kDLFloat && k_weight.dtype().bits == 32);
    bool const qw_bf16 = (q_weight.dtype().code == kDLBfloat && q_weight.dtype().bits == 16);
    bool const kw_bf16 = (k_weight.dtype().code == kDLBfloat && k_weight.dtype().bits == 16);
    RuntimeCheck((qw_fp32 && kw_fp32) || (qw_bf16 && kw_bf16), "q_weight and k_weight must match (bf16 or fp32)");
    RuntimeCheck(
        q_weight.ndim() == 2 && q_weight.size(0) == 4 && q_weight.size(1) == 5120 && q_weight.stride(0) == 5120 &&
            q_weight.stride(1) == 1 && k_weight.ndim() == 2 && k_weight.size(0) == 4 && k_weight.size(1) == 5120 &&
            k_weight.stride(0) == 5120 && k_weight.stride(1) == 1,
        "q_weight and k_weight must be contiguous [4, 5120]");

    bool const has_ids = ids.has_value();
    bool ids_is_int32 = false;
    void const* ids_ptr = nullptr;
    if (has_ids) {
      auto const idv = ids.value();
      RuntimeCheck(idv.ndim() == 1 && idv.size(0) == rows && idv.stride(0) == 1, "ids must be contiguous [rows]");
      ids_is_int32 = (idv.dtype().code == kDLInt && idv.dtype().bits == 32);
      bool const ids_is_int64 = (idv.dtype().code == kDLInt && idv.dtype().bits == 64);
      RuntimeCheck(ids_is_int32 || ids_is_int64, "ids must be int32 or int64");
      ids_ptr = idv.data_ptr();
    }

    bool const write_output = output.has_value();
    RuntimeCheck(write_output || quant, "Either output or quant must be enabled");
    __nv_bfloat16* output_ptr = nullptr;
    if (write_output) {
      auto const outv = output.value();
      TensorMatcher({rows, 5120}).with_dtype<bf16_t>().with_device(dev).verify(outv);
      CHECK_HOST(reinterpret_cast<uintptr_t>(outv.data_ptr()) % 16 == 0) << "output must be 16-byte aligned";
      output_ptr = static_cast<__nv_bfloat16*>(outv.data_ptr());
    }

    uint8_t* q_ptr = nullptr;
    uint8_t* sf_ptr = nullptr;
    if (quant) {
      RuntimeCheck(q.has_value() && sf.has_value(), "Quantized mode requires q and sf");
      auto const qv = q.value();
      auto const sfv = sf.value();
      int64_t const padded_rows = ((rows + 127) / 128) * 128;
      TensorMatcher({rows, 5120}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(qv);
      TensorMatcher({padded_rows * 160}).with_dtype<uint8_t>().with_device(dev).verify(sfv);
      CHECK_HOST(reinterpret_cast<uintptr_t>(qv.data_ptr()) % 8 == 0) << "q must be 8-byte aligned";
      CHECK_HOST(reinterpret_cast<uintptr_t>(sfv.data_ptr()) % 4 == 0) << "sf must be 4-byte aligned";
      q_ptr = static_cast<uint8_t*>(qv.data_ptr());
      sf_ptr = static_cast<uint8_t*>(sfv.data_ptr());
    }

    for (void const* const ptr : {
             x.data_ptr(),
             kv.data_ptr(),
             q_weight.data_ptr(),
             k_weight.data_ptr(),
             pre.data_ptr(),
             norm_weight.data_ptr(),
             residual_out.data_ptr(),
         }) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "tensor pointers must be 16-byte aligned";
    }

    DLDevice const device = dev.unwrap();
    engram_gate_sm103::FusedParams p{
        static_cast<__nv_bfloat16 const*>(x.data_ptr()),
        static_cast<__nv_bfloat16 const*>(kv.data_ptr()),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        ids_ptr,
        static_cast<float const*>(pre.data_ptr()),
        static_cast<__nv_bfloat16 const*>(norm_weight.data_ptr()),
        static_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        output_ptr,
        q_ptr,
        sf_ptr,
        rows,
        image_token_id,
        gate_eps,
        clamp_value,
        norm_eps,
        ids_is_int32,
    };

    if (rows <= 152) {
      engram_gate_sm103::dispatch_variants<640, 2>(p, qw_fp32, has_ids, quant, write_output, device);
    } else if (rows <= 304) {
      engram_gate_sm103::dispatch_variants<320, 3>(p, qw_fp32, has_ids, quant, write_output, device);
    } else if (rows > 912 && rows <= 1064) {
      engram_gate_sm103::dispatch_variants<160, 7>(p, qw_fp32, has_ids, quant, write_output, device);
    } else {
      engram_gate_sm103::dispatch_variants<160, 6>(p, qw_fp32, has_ids, quant, write_output, device);
    }
  }
};

}  // namespace sglang
