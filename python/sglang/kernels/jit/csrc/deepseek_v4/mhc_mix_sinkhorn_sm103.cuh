// SM100a/SM103a mHC projection (BF16x2 compensated TMA GEMM) and Sinkhorn reduction.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace mhc_mix_sm103 {

constexpr int32_t kHidden = 20480;
constexpr int32_t kSlices = 128;
constexpr int32_t kPerSlice = kHidden / kSlices;
constexpr int32_t kPaddedStride = kPerSlice + 8;
constexpr int32_t kMaxRows = 256;
constexpr int32_t kGemmWarps = 6;
constexpr int32_t kReduceWarps = 16;
constexpr uint32_t kWBytes = static_cast<uint32_t>(48 * kPaddedStride * 2);
constexpr uint32_t kSmemWBytes = (kWBytes + 127u) & ~127u;

SGL_DEVICE float rcp_fast(float const x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

SGL_DEVICE float ld_global_cg(float const* const ptr) {
  float val;
  asm("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
  return val;
}

SGL_DEVICE void ldmatrix_x2(void const* const smem_ptr, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(device::ptx::to_shared(smem_ptr)));
}

__global__ void __launch_bounds__(kGemmWarps * 32, 2) hc_gemm_tma_kernel(
    uint16_t const* __restrict__ const x_ptr,
    uint16_t const* __restrict__ const w_packed,
    float* __restrict__ const out_ptr,
    int32_t const m) {
  extern __shared__ uint8_t smem_raw[];
  uint64_t* const mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint16_t* const smem_w = reinterpret_cast<uint16_t*>(smem_raw + 128);
  uint16_t* const smem_x = reinterpret_cast<uint16_t*>(smem_raw + 128 + kSmemWBytes);

  int32_t const slice = static_cast<int32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;
  int32_t const m_pad = ((m + 15) / 16) * 16;

  // Overlap static weight TMA prefetch with any preceding PDL primary kernel.
  if (tid == 0) {
    device::ptx::mbar_init(mbar, 1u);
    device::ptx::fence_barrier_init();
    device::ptx::mbar_arrive_expect_tx(mbar, kWBytes);
    uint16_t const* const w_src = w_packed + static_cast<int64_t>(slice) * (48 * kPaddedStride);
    device::ptx::cp_async_bulk_g2s(smem_w, w_src, kWBytes, mbar);
  }

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  constexpr int32_t kVecsPerRow = kPerSlice / 8;
  constexpr int32_t kNumThreads = kGemmWarps * 32;
  int32_t const total_vecs = m * kVecsPerRow;
  int32_t const k_offset = slice * kPerSlice;
  for (int32_t idx = tid; idx < total_vecs; idx += kNumThreads) {
    int32_t const row = idx / kVecsPerRow;
    int32_t const col = (idx - row * kVecsPerRow) * 8;
    uint16_t const* const src = x_ptr + static_cast<int64_t>(row) * kHidden + k_offset + col;
    device::ptx::cp_async_16B(smem_x + row * kPaddedStride + col, src);
  }

  int32_t const pad_vecs = (m_pad - m) * kVecsPerRow;
  for (int32_t idx = tid; idx < pad_vecs; idx += kNumThreads) {
    int32_t const row = m + idx / kVecsPerRow;
    int32_t const col = (idx - (row - m) * kVecsPerRow) * 8;
    *reinterpret_cast<uint4*>(smem_x + row * kPaddedStride + col) = make_uint4(0u, 0u, 0u, 0u);
  }

  device::ptx::cp_async_wait_all();
  if (tid == 0) {
    device::ptx::mbar_wait_parity(mbar, 0u);
  }
  __syncthreads();

  int32_t const m_tiles = m_pad / 16;
  int32_t const r0 = lane >> 2;
  int32_t const r1 = r0 + 8;
  int32_t const c0_idx = (lane & 3) * 2;
  int32_t const ld_row_a = lane & 15;
  int32_t const ld_col_a = (lane >> 4) * 8;
  int32_t const ld_row_b = lane & 7;
  int32_t const ld_col_b = ((lane >> 3) & 1) * 8;

  for (int32_t mt = warp; mt < m_tiles; mt += kGemmWarps) {
    int32_t const m0 = mt * 16;
    float h[3][4] = {};
    float ml[3][4] = {};
    float2 sq0 = make_float2(0.0f, 0.0f);
    float2 sq1 = make_float2(0.0f, 0.0f);

#pragma unroll
    for (int32_t kt = 0; kt < kPerSlice; kt += 16) {
      uint32_t a[4];
      device::ptx::ldmatrix_x4(smem_x + (m0 + ld_row_a) * kPaddedStride + kt + ld_col_a, a);

      float2 const v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[0]));
      float2 const v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[2]));
      float2 const v2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[1]));
      float2 const v3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&a[3]));
      sq0 = device::math::fma_f32x2(v0, v0, sq0);
      sq0 = device::math::fma_f32x2(v1, v1, sq0);
      sq1 = device::math::fma_f32x2(v2, v2, sq1);
      sq1 = device::math::fma_f32x2(v3, v3, sq1);

#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        uint32_t b[2];
        ldmatrix_x2(smem_w + (n * 8 + ld_row_b) * kPaddedStride + kt + ld_col_b, b);
        device::ptx::mma_m16n8k16_bf16(h[n], a, b);
      }
#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        uint32_t b[2];
        ldmatrix_x2(smem_w + (24 + n * 8 + ld_row_b) * kPaddedStride + kt + ld_col_b, b);
        device::ptx::mma_m16n8k16_bf16(ml[n], a, b);
      }
    }

    float sq_r0 = sq0.x + sq0.y;
    float sq_r1 = sq1.x + sq1.y;
    sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 1);
    sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, 2);
    sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 1);
    sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, 2);

    auto store_row = [&](int32_t const row_idx, int32_t const acc_off, float const sq_val) {
      if (row_idx >= m) {
        return;
      }
      float* const dst = out_ptr + (static_cast<int64_t>(row_idx) * kSlices + slice) * 32;
#pragma unroll
      for (int32_t n = 0; n < 3; ++n) {
        dst[c0_idx + n * 8 + 0] = h[n][acc_off + 0] + ml[n][acc_off + 0];
        dst[c0_idx + n * 8 + 1] = h[n][acc_off + 1] + ml[n][acc_off + 1];
      }
      if ((lane & 3) == 0) {
        dst[24] = sq_val;
      }
    };
    store_row(m0 + r0, 0, sq_r0);
    store_row(m0 + r1, 2, sq_r1);
  }
}

SGL_DEVICE float sinkhorn_col_norm_lane(float const val, float const hc_eps) {
  constexpr uint32_t kCombMask = 0x0000ffffu;
  float cs = val + __shfl_xor_sync(kCombMask, val, 4);
  cs = cs + __shfl_xor_sync(kCombMask, cs, 8);
  return val * rcp_fast(cs + hc_eps);
}

SGL_DEVICE float sinkhorn_row_col_step_lane(float const val, float const hc_eps) {
  constexpr uint32_t kCombMask = 0x0000ffffu;
  float rs = val + __shfl_xor_sync(kCombMask, val, 1);
  rs = rs + __shfl_xor_sync(kCombMask, rs, 2);
  float const row_normed = val * rcp_fast(rs + hc_eps);
  return sinkhorn_col_norm_lane(row_normed, hc_eps);
}

__global__ void __launch_bounds__(kReduceWarps * 32) hc_reduce_sinkhorn_kernel(
    float const* __restrict__ const part,
    float const* __restrict__ const scale,
    float const* __restrict__ const base,
    float* __restrict__ const pre_out,
    float* __restrict__ const post_out,
    float* __restrict__ const comb_out,
    float const inv_k,
    float const rms_eps,
    float const hc_eps) {
  int32_t const row = static_cast<int32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = tid & 31;

  __shared__ float smem_red[kReduceWarps][32];

  // Prefetch static layer vectors into warp-0 registers while waiting on primary TMA GEMM.
  float const base_reg = (tid < 24) ? base[tid] : 0.0f;
  float const scale_reg = (tid < 3) ? scale[tid] : 0.0f;

  device::PDLWaitPrimary<true>();
  // Let the dependent kernel start its independent work during the reduction.
  device::PDLTriggerSecondary<true>();

  constexpr int32_t kSlicesPerWarp = kSlices / kReduceWarps;
  static_assert(kSlicesPerWarp == 8, "Balanced 8-way register reduction expects 8 slices/warp");
  float acc = 0.0f;
  if (lane < 25) {
    float const* const row_part = part + static_cast<int64_t>(row) * kSlices * 32 + lane;
    float v[kSlicesPerWarp];
#pragma unroll
    for (int32_t i = 0; i < kSlicesPerWarp; ++i) {
      v[i] = ld_global_cg(row_part + (warp + i * kReduceWarps) * 32);
    }
    acc = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
  }
  smem_red[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    float val = 0.0f;
    if (lane < 25) {
      static_assert(kReduceWarps == 16, "Balanced 16-way smem reduction expects 16 warps");
      float s[kReduceWarps];
#pragma unroll
      for (int32_t w = 0; w < kReduceWarps; ++w) {
        s[w] = smem_red[w][lane];
      }
      float const s01 = s[0] + s[1];
      float const s23 = s[2] + s[3];
      float const s45 = s[4] + s[5];
      float const s67 = s[6] + s[7];
      float const s89 = s[8] + s[9];
      float const sab = s[10] + s[11];
      float const scd = s[12] + s[13];
      float const sef = s[14] + s[15];
      val = ((s01 + s23) + (s45 + s67)) + ((s89 + sab) + (scd + sef));
    }

    float const sq = __shfl_sync(0xffffffffu, val, 24);
    float const inv_rms = rsqrtf(sq * inv_k + rms_eps);
    float const s_pre = __shfl_sync(0xffffffffu, scale_reg, 0) * inv_rms;
    float const s_post = __shfl_sync(0xffffffffu, scale_reg, 1) * inv_rms;
    float const s_comb = __shfl_sync(0xffffffffu, scale_reg, 2) * inv_rms;

    if (lane < 8) {
      float const s_pp = (lane < 4) ? s_pre : s_post;
      float const sig = rcp_fast(1.0f + __expf(-(val * s_pp + base_reg)));
      if (lane < 4) {
        pre_out[static_cast<int64_t>(row) * 4 + lane] = sig + hc_eps;
      } else {
        post_out[static_cast<int64_t>(row) * 4 + (lane - 4)] = 2.0f * sig;
      }
    }

    int32_t const src_lane = (lane < 16) ? (8 + lane) : 0;
    float const c_sum = __shfl_sync(0xffffffffu, val, src_lane);
    float const c_base = __shfl_sync(0xffffffffu, base_reg, src_lane);

    // One lane per entry of the row-major 4x4 matrix. XOR 1/2 walks a row and 4/8 a column.
    if (lane < 16) {
      constexpr uint32_t kCombMask = 0x0000ffffu;
      float const l = c_sum * s_comb + c_base;
      float mx = fmaxf(l, __shfl_xor_sync(kCombMask, l, 1));
      mx = fmaxf(mx, __shfl_xor_sync(kCombMask, mx, 2));
      float const e = __expf(l - mx);
      float es = e + __shfl_xor_sync(kCombMask, e, 1);
      es = es + __shfl_xor_sync(kCombMask, es, 2);
      float m_val = fmaf(e, rcp_fast(es), hc_eps);

      // Normalize columns after the row softmax, then run 19 row/column steps.
      m_val = sinkhorn_col_norm_lane(m_val, hc_eps);
#pragma unroll
      for (int32_t i = 0; i < 19; ++i) {
        m_val = sinkhorn_row_col_step_lane(m_val, hc_eps);
      }

      comb_out[static_cast<int64_t>(row) * 16 + lane] = m_val;
    }
  }
}

}  // namespace mhc_mix_sm103

struct MhcMixSinkhornSm103 {
  static void run_gemm_tma_and_reduce(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w_packed,
      tvm::ffi::TensorView part_buf,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView pre_out,
      tvm::ffi::TensorView post_out,
      tvm::ffi::TensorView comb_out,
      float const inv_k,
      float const rms_eps,
      float const hc_eps) {
    using namespace host;
    using namespace mhc_mix_sm103;

    auto m_sym = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m_sym, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({kSlices, 48, kPaddedStride}).with_dtype<bf16_t>().with_device(dev).verify(w_packed);
    TensorMatcher({3}).with_dtype<float>().with_device(dev).verify(scale);
    TensorMatcher({24}).with_dtype<float>().with_device(dev).verify(base);
    TensorMatcher({m_sym, 4}).with_dtype<float>().with_device(dev).verify(pre_out).verify(post_out);
    TensorMatcher({m_sym, 4, 4}).with_dtype<float>().with_device(dev).verify(comb_out);

    int64_t const m64 = m_sym.unwrap();
    if (m64 == 0) {
      return;
    }
    TensorMatcher({-1, kSlices, 32}).with_dtype<float>().with_device(dev).verify(part_buf);
    RuntimeCheck(m64 <= kMaxRows, "MhcMixSinkhornSm103 TMA GEMM requires num_tokens <= 256");
    RuntimeCheck(part_buf.size(0) >= m64, "part_buf must have at least num_tokens rows");
    for (void const* const ptr :
         {x.data_ptr(), w_packed.data_ptr(), pre_out.data_ptr(), post_out.data_ptr(), comb_out.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "tensor pointers must be 16-byte aligned";
    }

    int32_t const m = static_cast<int32_t>(m64);
    int32_t const m_pad = ((m + 15) / 16) * 16;
    std::size_t const smem_bytes =
        static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(m_pad * kPaddedStride * 2));
    constexpr std::size_t kMaxSmemBytes =
        static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(kMaxRows * kPaddedStride * 2));

    DLDevice const device = dev.unwrap();
    host::runtime::set_max_dynamic_smem_per_device<hc_gemm_tma_kernel>(device, kMaxSmemBytes);

    LaunchKernel(dim3(static_cast<uint32_t>(kSlices)), dim3(static_cast<uint32_t>(kGemmWarps * 32)), device, smem_bytes)
        .enable_pdl(true)(
            hc_gemm_tma_kernel,
            static_cast<uint16_t const*>(x.data_ptr()),
            static_cast<uint16_t const*>(w_packed.data_ptr()),
            static_cast<float*>(part_buf.data_ptr()),
            m);

    LaunchKernel(dim3(static_cast<uint32_t>(m)), dim3(static_cast<uint32_t>(kReduceWarps * 32)), device)
        .enable_pdl(true)(
            hc_reduce_sinkhorn_kernel,
            static_cast<float const*>(part_buf.data_ptr()),
            static_cast<float const*>(scale.data_ptr()),
            static_cast<float const*>(base.data_ptr()),
            static_cast<float*>(pre_out.data_ptr()),
            static_cast<float*>(post_out.data_ptr()),
            static_cast<float*>(comb_out.data_ptr()),
            inv_k,
            rms_eps,
            hc_eps);
  }
};

}  // namespace sglang
