// SM103a decode/verify mHC post-combine-norm kernel with race-free PDL prefetch,
// Early-PDL trigger, f32x2 math, cluster-acquire reduction, and 32-bit scale stores.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace mhc_post_sm103 {

constexpr int32_t kHidden = 5120;
constexpr int32_t kHiddenVecs = 640;
constexpr int64_t kTileBytes = 128 * 160;

SGL_DEVICE uint4 ld_g128_nc(void const* const ptr) {
  uint4 val;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

SGL_DEVICE void ld_g128_nc_f4(float const* const ptr, float (&out)[4]) {
  uint4 const raw = ld_g128_nc(ptr);
  out[0] = __uint_as_float(raw.x);
  out[1] = __uint_as_float(raw.y);
  out[2] = __uint_as_float(raw.z);
  out[3] = __uint_as_float(raw.w);
}

SGL_DEVICE uint4 ld_g128_cs(void const* const ptr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

template <int32_t kStMode>
SGL_DEVICE void st_g128(void* const ptr, uint4 const val) {
#if SGL_ARCH_HOPPER_OR_GREATER
  if constexpr (kStMode == 1) {
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
                 "r"(val.x),
                 "r"(val.y),
                 "r"(val.z),
                 "r"(val.w)
                 : "memory");
    return;
  }
#endif
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
}

SGL_DEVICE uint32_t cast_to_ue8m0_quant(float const amax) {
  float const normalized = __fmul_rn(amax, 1.0f / 448.0f);
  uint32_t const bits = __float_as_uint(normalized);
  uint32_t const exp = (bits >> 23) & 0xffu;
  uint32_t const mant = bits & 0x7fffffu;
  bool const bump = (mant != 0u) && !((exp == 0u) && (mant <= 0x400000u));
  return (normalized <= 0.0f) ? 0u : min(exp + static_cast<uint32_t>(bump), 254u);
}

SGL_DEVICE float load_bf16x8_amax4(__nv_bfloat162 const* const src, float2 (&y_fp)[4]) {
  float amax = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    y_fp[k] = __bfloat1622float2(src[k]);
    amax = fmaxf(amax, fmaxf(fabsf(y_fp[k].x), fabsf(y_fp[k].y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  return amax;
}

SGL_DEVICE uint32_t pack_sf4_lanes(uint32_t const sf) {
  uint32_t const s1 = __shfl_down_sync(0xffffffffu, sf, 4);
  uint32_t const s2 = __shfl_down_sync(0xffffffffu, sf, 8);
  uint32_t const s3 = __shfl_down_sync(0xffffffffu, sf, 12);
  return (sf & 0xffu) | ((s1 & 0xffu) << 8) | ((s2 & 0xffu) << 16) | ((s3 & 0xffu) << 24);
}

template <int32_t kWarps>
SGL_DEVICE float cta_reduce_sum(float val, int32_t const tid, float* const smem_warp) {
  int32_t const lane = tid & 31;
  int32_t const warp = tid >> 5;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, off);
  }
  if (lane == 0) {
    smem_warp[warp] = val;
  }
  __syncthreads();
  float sum = (lane < kWarps) ? smem_warp[lane] : 0.0f;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  return sum;
}

struct DecodeParams {
  __nv_bfloat16 const* x;
  __nv_bfloat16 const* residual;
  __nv_bfloat16 const* weight;
  __nv_bfloat16* residual_out;
  __nv_bfloat16* output;
  float const* post;
  float const* comb;
  float const* pre;
  uint8_t* q;
  uint8_t* sf;
  int64_t rows;
  float eps;
  bool prefetch_residual;
  uint8_t* moe_x;
  uint8_t* moe_sf;
  uint8_t* moe_shared_sf;
  uint64_t moe_sf_stride_bytes;
  uint64_t moe_shared_col_stride;
  uint32_t moe_shared_block_m;
};

template <
    int32_t kThreads,
    int32_t kSplit,
    bool kQuant,
    bool kMoeQuant,
    int32_t kStMode,
    int32_t kMinBlocks,
    bool kWriteOutput = true>
__global__ void __launch_bounds__(kThreads, kMinBlocks)
    mhc_post_combine_norm_sm103_kernel(DecodeParams const __grid_constant__ p) {
  using device::math::fma_f32x2;
  using device::math::mul_f32x2;
  constexpr int32_t kVectors = kHiddenVecs / kSplit;
  constexpr int32_t kVPT = kVectors / kThreads;
  constexpr int32_t kWarps = kThreads / 32;
  constexpr bool kPrefetchWeight = (kVPT == 1);
  static_assert(
      kVPT * kSplit * kThreads == kHiddenVecs && kThreads % 32 == 0 && kVectors % 16 == 0,
      "Each thread owns kVPT 8-bf16 vectors aligned to 16-thread scale groups");

  int32_t const rank = (kSplit > 1) ? static_cast<int32_t>(blockIdx.x) : 0;
  int64_t const row = (kSplit > 1) ? static_cast<int64_t>(blockIdx.y) : static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = tid & 31;

  __shared__ float smem_warp[kWarps];
  __shared__ uint64_t smem_bar;
  __shared__ float smem_pool[kSplit * kWarps];

  if constexpr (kSplit > 1) {
    static_assert(kSplit * kWarps <= 32, "Warp-direct cluster reduction requires kSplit * kWarps <= 32");
    if (tid == 0) {
      device::ptx::mbar_init(&smem_bar, 1u);
      device::ptx::fence_barrier_init();
      device::ptx::mbar_arrive_expect_tx(&smem_bar, static_cast<uint32_t>(kSplit * kWarps * sizeof(float)));
    }
    device::ptx::bar_cluster_arrive_relaxed();
  }

  uint4 w_raw_prefetched;
  uint4 r0_prefetched, r1_prefetched, r2_prefetched, r3_prefetched;
  if constexpr (kPrefetchWeight) {
    int32_t const vid0 = rank * kVectors + tid;
    w_raw_prefetched = ld_g128_nc(p.weight + vid0 * 8);
    if (p.prefetch_residual) {
      __nv_bfloat16 const* const res_row0 = p.residual + row * 4 * kHidden + vid0 * 8;
      r0_prefetched = ld_g128_cs(res_row0 + 0 * kHidden);
      r1_prefetched = ld_g128_cs(res_row0 + 1 * kHidden);
      r2_prefetched = ld_g128_cs(res_row0 + 2 * kHidden);
      r3_prefetched = ld_g128_cs(res_row0 + 3 * kHidden);
    }
  }

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  float post_f[4], pre_f[4], c0_f[4], c1_f[4], c2_f[4], c3_f[4];
  ld_g128_nc_f4(p.post + row * 4, post_f);
  ld_g128_nc_f4(p.pre + row * 4, pre_f);
  ld_g128_nc_f4(p.comb + row * 16 + 0, c0_f);
  ld_g128_nc_f4(p.comb + row * 16 + 4, c1_f);
  ld_g128_nc_f4(p.comb + row * 16 + 8, c2_f);
  ld_g128_nc_f4(p.comb + row * 16 + 12, c3_f);

  __nv_bfloat162 val_bf16[kVPT][4];
  float2 sq2 = make_float2(0.0f, 0.0f);

#pragma unroll
  for (int32_t j = 0; j < kVPT; ++j) {
    int32_t const vid = rank * kVectors + j * kThreads + tid;
    __nv_bfloat16 const* const res_row = p.residual + row * 4 * kHidden + vid * 8;
    uint4 r0_raw, r1_raw, r2_raw, r3_raw;
    if constexpr (kPrefetchWeight) {
      if (p.prefetch_residual) {
        r0_raw = r0_prefetched;
        r1_raw = r1_prefetched;
        r2_raw = r2_prefetched;
        r3_raw = r3_prefetched;
      } else {
        r0_raw = ld_g128_cs(res_row + 0 * kHidden);
        r1_raw = ld_g128_cs(res_row + 1 * kHidden);
        r2_raw = ld_g128_cs(res_row + 2 * kHidden);
        r3_raw = ld_g128_cs(res_row + 3 * kHidden);
      }
    } else {
      r0_raw = ld_g128_cs(res_row + 0 * kHidden);
      r1_raw = ld_g128_cs(res_row + 1 * kHidden);
      r2_raw = ld_g128_cs(res_row + 2 * kHidden);
      r3_raw = ld_g128_cs(res_row + 3 * kHidden);
    }

    uint4 const x_raw = ld_g128_cs(p.x + row * kHidden + vid * 8);
    auto const* const x2_ptr = reinterpret_cast<__nv_bfloat162 const*>(&x_raw);
    auto const* const r0_ptr = reinterpret_cast<__nv_bfloat162 const*>(&r0_raw);
    auto const* const r1_ptr = reinterpret_cast<__nv_bfloat162 const*>(&r1_raw);
    auto const* const r2_ptr = reinterpret_cast<__nv_bfloat162 const*>(&r2_raw);
    auto const* const r3_ptr = reinterpret_cast<__nv_bfloat162 const*>(&r3_raw);

    float2 comb_acc[4] = {
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f),
    };
    __nv_bfloat16* const res_out_row = p.residual_out + row * 4 * kHidden + vid * 8;

#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      float2 const pv = make_float2(post_f[i], post_f[i]);
      float2 const prev = make_float2(pre_f[i], pre_f[i]);
      float2 const c0v = make_float2(c0_f[i], c0_f[i]);
      float2 const c1v = make_float2(c1_f[i], c1_f[i]);
      float2 const c2v = make_float2(c2_f[i], c2_f[i]);
      float2 const c3v = make_float2(c3_f[i], c3_f[i]);

      uint4 out_res;
      auto* const out_res2 = reinterpret_cast<__nv_bfloat162*>(&out_res);
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        float2 acc = fma_f32x2(pv, __bfloat1622float2(x2_ptr[k]), mul_f32x2(c0v, __bfloat1622float2(r0_ptr[k])));
        acc = fma_f32x2(c1v, __bfloat1622float2(r1_ptr[k]), acc);
        acc = fma_f32x2(c2v, __bfloat1622float2(r2_ptr[k]), acc);
        acc = fma_f32x2(c3v, __bfloat1622float2(r3_ptr[k]), acc);
        __nv_bfloat162 const res_bf16 = __float22bfloat162_rn(acc);
        out_res2[k] = res_bf16;
        comb_acc[k] = fma_f32x2(prev, __bfloat1622float2(res_bf16), comb_acc[k]);
      }
      st_g128<kStMode>(res_out_row + i * kHidden, out_res);
    }

#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      __nv_bfloat162 const v_bf16 = __float22bfloat162_rn(comb_acc[k]);
      val_bf16[j][k] = v_bf16;
      float2 const vf = __bfloat1622float2(v_bf16);
      sq2 = fma_f32x2(vf, vf, sq2);
    }
  }
  float inv_rms = 0.0f;
  if constexpr (kSplit > 1) {
    float warp_sq = sq2.x + sq2.y;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      warp_sq += __shfl_xor_sync(0xffffffffu, warp_sq, off);
    }
    int32_t const warp = tid >> 5;
    device::ptx::bar_cluster_wait_acquire();
    if (lane < kSplit) {
      uint32_t const dst_addr =
          device::ptx::mapa_shared(&smem_pool[rank * kWarps + warp], static_cast<uint32_t>(lane));
      uint32_t const dst_bar = device::ptx::mapa_shared(&smem_bar, static_cast<uint32_t>(lane));
      device::ptx::st_async_4B(dst_addr, warp_sq, dst_bar);
    }
    device::ptx::mbar_wait_parity_cluster(&smem_bar, 0u);
    float total_sq = (lane < kSplit * kWarps) ? smem_pool[lane] : 0.0f;
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      total_sq += __shfl_xor_sync(0xffffffffu, total_sq, off);
    }
    inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + p.eps);
  } else {
    float const cta_sq = cta_reduce_sum<kWarps>(sq2.x + sq2.y, tid, smem_warp);
    inv_rms = rsqrtf(cta_sq * (1.0f / static_cast<float>(kHidden)) + p.eps);
  }

  float2 const inv2 = make_float2(inv_rms, inv_rms);
#pragma unroll
  for (int32_t j = 0; j < kVPT; ++j) {
    int32_t const vid = rank * kVectors + j * kThreads + tid;
    uint4 const w_raw = kPrefetchWeight ? w_raw_prefetched : ld_g128_nc(p.weight + vid * 8);
    auto const* const w2_ptr = reinterpret_cast<__nv_bfloat162 const*>(&w_raw);
    uint4 out_bf16;
    auto* const out_bf16_2 = reinterpret_cast<__nv_bfloat162*>(&out_bf16);
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      float2 const wf = __bfloat1622float2(w2_ptr[k]);
      float2 const vf = __bfloat1622float2(val_bf16[j][k]);
      out_bf16_2[k] = __float22bfloat162_rn(mul_f32x2(mul_f32x2(vf, inv2), wf));
    }
    if constexpr (kWriteOutput) {
      st_g128<kStMode>(p.output + row * kHidden + vid * 8, out_bf16);
    }

    if constexpr (kQuant) {
      float2 y_fp[4];
      float const amax = load_bf16x8_amax4(out_bf16_2, y_fp);
      uint32_t const sf = cast_to_ue8m0_quant(amax);
      float const scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
      float2 const scale2 = make_float2(scale, scale);

      uint16_t packed[4];
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        float2 const qv = mul_f32x2(y_fp[k], scale2);
        float const a = fminf(fmaxf(qv.x, -448.0f), 448.0f);
        float const b = fminf(fmaxf(qv.y, -448.0f), 448.0f);
        packed[k] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(p.q + row * kHidden + vid * 8) = make_uint2(
          static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16),
          static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16));

      uint32_t const packed_sf = pack_sf4_lanes(sf);
      if ((lane & 15) == 0) {
        int32_t const g = vid >> 2;
        int64_t const off4 =
            (row / 128) * kTileBytes + static_cast<int64_t>(g / 4) * 512 + ((row % 32) * 4 + ((row / 32) % 4)) * 4;
        *reinterpret_cast<uint32_t*>(p.sf + off4) = packed_sf;
      }
    }

    if constexpr (kMoeQuant) {
      float2 y_fp[4];
      float const local_max = load_bf16x8_amax4(out_bf16_2, y_fp);
      float const absmax = fmaxf(local_max, 1.0e-10f);
      int32_t const ue8m0_exp = device::fp8::cast_to_ue8m0(absmax / device::math::FP8_E4M3_MAX);
      float const inv_scale = device::fp8::inv_scale_ue8m0(ue8m0_exp);
      float2 const inv_scale2 = make_float2(inv_scale, inv_scale);

      device::AlignedVector<fp8x2_e4m3_t, 4> qv;
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        float2 const s = mul_f32x2(y_fp[k], inv_scale2);
        qv[k] = device::fp8::pack_fp8(s.x, s.y);
      }
      qv.store(reinterpret_cast<fp8_e4m3_t*>(p.moe_x + row * kHidden), vid);

      uint32_t const packed_sf = pack_sf4_lanes(static_cast<uint32_t>(ue8m0_exp));
      if ((lane & 15) == 0) {
        int32_t const g = vid >> 2;
        *reinterpret_cast<uint32_t*>(p.moe_sf + static_cast<uint64_t>(row) * p.moe_sf_stride_bytes + g) = packed_sf;
        uint32_t const bm = p.moe_shared_block_m;
        uint32_t const t = static_cast<uint32_t>(row);
        uint32_t const m_local = t % bm;
        uint64_t const shared_row =
            static_cast<uint64_t>(t / bm) * ((bm + 127u) / 128u * 128u) +
            static_cast<uint64_t>(m_local / 128u) * 128u + static_cast<uint64_t>(m_local % 32u) * 4u +
            static_cast<uint64_t>((m_local % 128u) / 32u);
        uint64_t const off = shared_row + static_cast<uint64_t>(g / 4) * p.moe_shared_col_stride;
        *reinterpret_cast<uint32_t*>(p.moe_shared_sf + off * sizeof(int32_t)) = packed_sf;
      }
    }
  }

  if constexpr (kQuant) {
    int32_t const first_pad = static_cast<int32_t>(p.rows % 128);
    if (first_pad != 0) {
      int64_t const stride = p.rows * kSplit * kThreads;
      uint32_t* const tile = reinterpret_cast<uint32_t*>(p.sf + (p.rows / 128) * kTileBytes);
      for (int64_t i = (row * kSplit + rank) * kThreads + tid; i < kTileBytes / 4; i += stride) {
        if ((i % 4) * 32 + (i % 128) / 4 >= first_pad) {
          tile[i] = 0u;
        }
      }
    }
  }
}

template <
    int32_t kThreads,
    int32_t kSplit,
    bool kQuant,
    bool kMoeQuant,
    int32_t kStMode,
    int32_t kMinBlocks,
    bool kWriteOutput = true>
void launch_decode(DecodeParams const& p, DLDevice const device) {
  dim3 const grid = (kSplit > 1) ? dim3(static_cast<uint32_t>(kSplit), static_cast<uint32_t>(p.rows))
                                 : dim3(static_cast<uint32_t>(p.rows));
  host::LaunchKernel launch(grid, dim3(static_cast<uint32_t>(kThreads)), device);
  if constexpr (kSplit > 1) {
    launch.enable_cluster(dim3(static_cast<uint32_t>(kSplit), 1u, 1u));
  }
  launch.enable_pdl(true);
  launch(
      mhc_post_combine_norm_sm103_kernel<kThreads, kSplit, kQuant, kMoeQuant, kStMode, kMinBlocks, kWriteOutput>, p);
}

template <bool kQuant, bool kMoeQuant, bool kWriteOutput = true>
void dispatch_decode_rows(DecodeParams const& p, DLDevice const device, int64_t const num_sms) {
  if (p.rows <= 32) {
    launch_decode<128, 5, kQuant, kMoeQuant, 0, 2, kWriteOutput>(p, device);
  } else if (p.rows <= 128) {
    launch_decode<128, 5, kQuant, kMoeQuant, 1, 2, kWriteOutput>(p, device);
  } else if (p.rows <= num_sms) {
    // Launch 1 CTA/row to stay within a single wave without clusters.
    launch_decode<640, 1, kQuant, kMoeQuant, 1, 1, kWriteOutput>(p, device);
  } else if (p.rows <= 2 * num_sms) {
    launch_decode<320, 1, kQuant, kMoeQuant, 1, 1, kWriteOutput>(p, device);
  } else if (p.rows <= 640) {
    launch_decode<160, 2, kQuant, kMoeQuant, 1, 1, kWriteOutput>(p, device);
  } else {
    int64_t const waves6 = (p.rows + 6 * num_sms - 1) / (6 * num_sms);
    int64_t const waves7 = (p.rows + 7 * num_sms - 1) / (7 * num_sms);
    if (waves7 < waves6) {
      launch_decode<160, 1, kQuant, kMoeQuant, 1, 7, kWriteOutput>(p, device);
    } else {
      launch_decode<160, 1, kQuant, kMoeQuant, 1, 6, kWriteOutput>(p, device);
    }
  }
}

}  // namespace mhc_post_sm103

struct MhcPostCombineNormSm103 {
  static void run_decode(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> output,
      tvm::ffi::Optional<tvm::ffi::TensorView> q,
      tvm::ffi::Optional<tvm::ffi::TensorView> sf,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_x,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_sf,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_shared_sf,
      int64_t const moe_shared_block_m,
      float const eps,
      bool const quant,
      bool const prefetch_residual,
      int64_t const num_sms) {
    using namespace host;
    auto m_sym = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m_sym, 5120}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({m_sym, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(residual_out);
    TensorMatcher({m_sym, 4}).with_dtype<float>().with_device(dev).verify(post).verify(pre);
    TensorMatcher({m_sym, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    TensorMatcher({5120}).with_dtype<bf16_t>().with_device(dev).verify(weight);

    int64_t const rows = m_sym.unwrap();
    if (rows == 0) {
      return;
    }
    bool const write_output = output.has_value();
    RuntimeCheck(write_output || (quant && !moe_x.has_value()), "output can only be omitted for quantized non-MoE decode");
    __nv_bfloat16* output_ptr = nullptr;
    if (write_output) {
      auto const outv = output.value();
      TensorMatcher({rows, 5120}).with_dtype<bf16_t>().with_device(dev).verify(outv);
      CHECK_HOST(reinterpret_cast<uintptr_t>(outv.data_ptr()) % 16 == 0) << "output must be 16-byte aligned";
      output_ptr = static_cast<__nv_bfloat16*>(outv.data_ptr());
    }
    for (void const* const ptr : {
             x.data_ptr(),
             residual.data_ptr(),
             weight.data_ptr(),
             residual_out.data_ptr(),
             post.data_ptr(),
             pre.data_ptr(),
             comb.data_ptr(),
         }) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "tensor pointers must be 16-byte aligned";
    }

    DLDevice const device = dev.unwrap();

    mhc_post_sm103::DecodeParams p{
        static_cast<__nv_bfloat16 const*>(x.data_ptr()),
        static_cast<__nv_bfloat16 const*>(residual.data_ptr()),
        static_cast<__nv_bfloat16 const*>(weight.data_ptr()),
        static_cast<__nv_bfloat16*>(residual_out.data_ptr()),
        output_ptr,
        static_cast<float const*>(post.data_ptr()),
        static_cast<float const*>(comb.data_ptr()),
        static_cast<float const*>(pre.data_ptr()),
        nullptr,
        nullptr,
        rows,
        eps,
        prefetch_residual,
        nullptr,
        nullptr,
        nullptr,
        0u,
        0u,
        0u,
    };

    if (moe_x.has_value()) {
      RuntimeCheck(!quant, "MegaMoE input and swizzled MXFP8 output are exclusive");
      RuntimeCheck(moe_sf.has_value() && moe_shared_sf.has_value(), "MegaMoE input needs both scale buffers");
      auto const mx = moe_x.value();
      auto const ms = moe_sf.value();
      auto const ss = moe_shared_sf.value();
      auto same_dev = [&](tvm::ffi::TensorView const& tv) {
        return tv.device().device_type == device.device_type && tv.device().device_id == device.device_id;
      };
      RuntimeCheck(
          same_dev(mx) && mx.ndim() == 2 && is_type<fp8_e4m3_t>(mx.dtype()) && mx.size(0) >= rows &&
              mx.size(1) == 5120 && mx.stride(1) == 1 && mx.stride(0) == 5120,
          "MegaMoE x must be [>= rows, 5120] fp8 row-major on same device");
      RuntimeCheck(
          same_dev(ms) && ms.ndim() == 2 && is_type<int32_t>(ms.dtype()) && ms.size(0) >= rows &&
              ms.size(1) * 4 >= 160 && ms.stride(1) == 1,
          "MegaMoE x_sf must be [>= rows, >= 40] int32 on same device");
      RuntimeCheck((ms.stride(0) * 4) % 16 == 0, "MegaMoE x_sf row stride must be 16B-aligned");
      RuntimeCheck(
          same_dev(ss) && ss.ndim() == 2 && is_type<int32_t>(ss.dtype()) && moe_shared_block_m > 0 && ss.stride(0) == 1,
          "MegaMoE shared scales must be int32 column-major on same device");
      CHECK_HOST(reinterpret_cast<uintptr_t>(mx.data_ptr()) % 8 == 0) << "MegaMoE x must be 8-byte aligned";
      CHECK_HOST(reinterpret_cast<uintptr_t>(ms.data_ptr()) % 4 == 0) << "MegaMoE x_sf must be 4-byte aligned";
      CHECK_HOST(reinterpret_cast<uintptr_t>(ss.data_ptr()) % 4 == 0) << "MegaMoE shared_sf must be 4-byte aligned";
      p.moe_x = static_cast<uint8_t*>(mx.data_ptr());
      p.moe_sf = static_cast<uint8_t*>(ms.data_ptr());
      p.moe_sf_stride_bytes = static_cast<uint64_t>(ms.stride(0)) * 4u;
      p.moe_shared_sf = static_cast<uint8_t*>(ss.data_ptr());
      p.moe_shared_col_stride = static_cast<uint64_t>(ss.stride(1));
      p.moe_shared_block_m = static_cast<uint32_t>(moe_shared_block_m);
      mhc_post_sm103::dispatch_decode_rows<false, true, true>(p, device, num_sms);
      return;
    }

    if (quant) {
      RuntimeCheck(q.has_value() && sf.has_value(), "Quantized decode requires q and sf tensors");
      auto const qv = q.value();
      auto const sfv = sf.value();
      int64_t const padded_rows = ((rows + 127) / 128) * 128;
      TensorMatcher({rows, 5120}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(qv);
      TensorMatcher({padded_rows * 160}).with_dtype<uint8_t>().with_device(dev).verify(sfv);
      CHECK_HOST(reinterpret_cast<uintptr_t>(qv.data_ptr()) % 8 == 0) << "q must be 8-byte aligned";
      CHECK_HOST(reinterpret_cast<uintptr_t>(sfv.data_ptr()) % 4 == 0) << "sf must be 4-byte aligned";
      p.q = static_cast<uint8_t*>(qv.data_ptr());
      p.sf = static_cast<uint8_t*>(sfv.data_ptr());
      if (write_output) {
        mhc_post_sm103::dispatch_decode_rows<true, false, true>(p, device, num_sms);
      } else {
        mhc_post_sm103::dispatch_decode_rows<true, false, false>(p, device, num_sms);
      }
      return;
    }

    mhc_post_sm103::dispatch_decode_rows<false, false, true>(p, device, num_sms);
  }
};

}  // namespace sglang
