// SM103a mHC projection (BF16x2 compensated TMA GEMM) and Sinkhorn reduction.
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
constexpr int32_t kTileRows = kGemmWarps * 16;
constexpr int32_t kReduceWarps = 16;
constexpr uint32_t kWBytes = static_cast<uint32_t>(48 * kPaddedStride * 2);
constexpr uint32_t kSmemWBytes = (kWBytes + 127u) & ~127u;

SGL_DEVICE float rcp_fast(float const x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

SGL_DEVICE float2 f32x2_rcp(float2 const a) {
  return make_float2(rcp_fast(a.x), rcp_fast(a.y));
}

SGL_DEVICE float ld_global_cg(float const* const ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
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
  int32_t const k_offset = slice * kPerSlice;
  int32_t const r0 = lane >> 2;
  int32_t const r1 = r0 + 8;
  int32_t const c0_idx = (lane & 3) * 2;
  int32_t const ld_row_a = lane & 15;
  int32_t const ld_col_a = (lane >> 4) * 8;
  int32_t const ld_row_b = lane & 7;
  int32_t const ld_col_b = ((lane >> 3) & 1) * 8;

  // Tile smem_x in 96-row chunks so total SMEM stays <= 48.5 KB (2 CTAs/SM on SM120).
  bool w_ready = false;
  for (int32_t m_base = 0; m_base < m; m_base += kTileRows) {
    if (m_base > 0) {
      __syncthreads();
    }
    int32_t const chunk_m = (m - m_base < kTileRows) ? (m - m_base) : kTileRows;
    int32_t const chunk_pad = ((chunk_m + 15) / 16) * 16;
    int32_t const total_vecs = chunk_m * kVecsPerRow;
    for (int32_t idx = tid; idx < total_vecs; idx += kNumThreads) {
      int32_t const row = idx / kVecsPerRow;
      int32_t const col = (idx - row * kVecsPerRow) * 8;
      uint16_t const* const src = x_ptr + static_cast<int64_t>(m_base + row) * kHidden + k_offset + col;
      device::ptx::cp_async_16B(smem_x + row * kPaddedStride + col, src);
    }

    int32_t const pad_vecs = (chunk_pad - chunk_m) * kVecsPerRow;
    for (int32_t idx = tid; idx < pad_vecs; idx += kNumThreads) {
      int32_t const row = chunk_m + idx / kVecsPerRow;
      int32_t const col = (idx - (row - chunk_m) * kVecsPerRow) * 8;
      *reinterpret_cast<uint4*>(smem_x + row * kPaddedStride + col) = make_uint4(0u, 0u, 0u, 0u);
    }

    device::ptx::cp_async_wait_all();
    if (!w_ready) {
      if (tid == 0) {
        device::ptx::mbar_wait_parity(mbar, 0u);
      }
      w_ready = true;
    }
    __syncthreads();

    if (warp < chunk_pad / 16) {
      int32_t const local_m0 = warp * 16;
      int32_t const m0 = m_base + local_m0;
      float h[3][4] = {};
      float ml[3][4] = {};
      float2 sq0 = make_float2(0.0f, 0.0f);
      float2 sq1 = make_float2(0.0f, 0.0f);

#pragma unroll
      for (int32_t kt = 0; kt < kPerSlice; kt += 16) {
        uint32_t a[4];
        device::ptx::ldmatrix_x4(smem_x + (local_m0 + ld_row_a) * kPaddedStride + kt + ld_col_a, a);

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
}

SGL_DEVICE void sinkhorn_col_norm(float2 (&mat)[4][2], float2 const eps2) {
  using device::math::add_f32x2;
  using device::math::mul_f32x2;
  float2 const cs01 = add_f32x2(add_f32x2(add_f32x2(mat[0][0], mat[1][0]), add_f32x2(mat[2][0], mat[3][0])), eps2);
  float2 const cs23 = add_f32x2(add_f32x2(add_f32x2(mat[0][1], mat[1][1]), add_f32x2(mat[2][1], mat[3][1])), eps2);
  float2 const ics01 = f32x2_rcp(cs01);
  float2 const ics23 = f32x2_rcp(cs23);
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    mat[r][0] = mul_f32x2(mat[r][0], ics01);
    mat[r][1] = mul_f32x2(mat[r][1], ics23);
  }
}

SGL_DEVICE void sinkhorn_row_col_step(float2 (&mat)[4][2], float2 const eps2, float const hc_eps) {
  using device::math::mul_f32x2;
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    float const irs = rcp_fast((mat[r][0].x + mat[r][0].y) + (mat[r][1].x + mat[r][1].y) + hc_eps);
    float2 const irs2 = make_float2(irs, irs);
    mat[r][0] = mul_f32x2(mat[r][0], irs2);
    mat[r][1] = mul_f32x2(mat[r][1], irs2);
  }
  sinkhorn_col_norm(mat, eps2);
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
  __shared__ float smem_base[24];
  __shared__ float smem_scale[3];

  if (tid < 24) {
    smem_base[tid] = base[tid];
  }
  if (tid < 3) {
    smem_scale[tid] = scale[tid];
  }

  device::PDLWaitPrimary<true>();

  float acc = 0.0f;
  if (lane < 25) {
    float const* const row_part = part + static_cast<int64_t>(row) * kSlices * 32;
#pragma unroll
    for (int32_t s = warp; s < kSlices; s += kReduceWarps) {
      acc += ld_global_cg(row_part + s * 32 + lane);
    }
  }
  smem_red[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    float val = 0.0f;
    if (lane < 25) {
#pragma unroll
      for (int32_t w = 0; w < kReduceWarps; ++w) {
        val += smem_red[w][lane];
      }
      smem_red[0][lane] = val;
    }
    __syncwarp();

    if (lane == 0) {
      float const sq = smem_red[0][24];
      float const inv_rms = rsqrtf(sq * inv_k + rms_eps);
      float const s_pre = smem_scale[0] * inv_rms;
      float const s_post = smem_scale[1] * inv_rms;
      float const s_comb = smem_scale[2] * inv_rms;

      float4 const pre_v = make_float4(
          rcp_fast(1.0f + __expf(-(smem_red[0][0] * s_pre + smem_base[0]))) + hc_eps,
          rcp_fast(1.0f + __expf(-(smem_red[0][1] * s_pre + smem_base[1]))) + hc_eps,
          rcp_fast(1.0f + __expf(-(smem_red[0][2] * s_pre + smem_base[2]))) + hc_eps,
          rcp_fast(1.0f + __expf(-(smem_red[0][3] * s_pre + smem_base[3]))) + hc_eps);
      *reinterpret_cast<float4*>(pre_out + static_cast<int64_t>(row) * 4) = pre_v;

      float4 const post_v = make_float4(
          2.0f * rcp_fast(1.0f + __expf(-(smem_red[0][4] * s_post + smem_base[4]))),
          2.0f * rcp_fast(1.0f + __expf(-(smem_red[0][5] * s_post + smem_base[5]))),
          2.0f * rcp_fast(1.0f + __expf(-(smem_red[0][6] * s_post + smem_base[6]))),
          2.0f * rcp_fast(1.0f + __expf(-(smem_red[0][7] * s_post + smem_base[7]))));
      *reinterpret_cast<float4*>(post_out + static_cast<int64_t>(row) * 4) = post_v;

      float2 const eps2 = make_float2(hc_eps, hc_eps);
      float2 mat[4][2];
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        int32_t const base_idx = 8 + r * 4;
        float const l0 = smem_red[0][base_idx + 0] * s_comb + smem_base[base_idx + 0];
        float const l1 = smem_red[0][base_idx + 1] * s_comb + smem_base[base_idx + 1];
        float const l2 = smem_red[0][base_idx + 2] * s_comb + smem_base[base_idx + 2];
        float const l3 = smem_red[0][base_idx + 3] * s_comb + smem_base[base_idx + 3];
        float const mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        float const e0 = __expf(l0 - mx);
        float const e1 = __expf(l1 - mx);
        float const e2 = __expf(l2 - mx);
        float const e3 = __expf(l3 - mx);
        float const inv_s = rcp_fast((e0 + e1) + (e2 + e3));
        float2 const inv_s2 = make_float2(inv_s, inv_s);
        mat[r][0] = device::math::fma_f32x2(make_float2(e0, e1), inv_s2, eps2);
        mat[r][1] = device::math::fma_f32x2(make_float2(e2, e3), inv_s2, eps2);
      }

      // Match upstream 20-step Sinkhorn: initial row softmax + eps, col norm, then 19 (row, col) steps.
      sinkhorn_col_norm(mat, eps2);
#pragma unroll
      for (int32_t i = 0; i < 19; ++i) {
        sinkhorn_row_col_step(mat, eps2, hc_eps);
      }

      float4* const c_dst = reinterpret_cast<float4*>(comb_out + static_cast<int64_t>(row) * 16);
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        c_dst[r] = make_float4(mat[r][0].x, mat[r][0].y, mat[r][1].x, mat[r][1].y);
      }
    }
  }

  device::PDLTriggerSecondary<true>();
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
    int32_t const smem_rows = (m_pad < kTileRows) ? m_pad : kTileRows;
    std::size_t const smem_bytes =
        static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(smem_rows * kPaddedStride * 2));
    constexpr std::size_t kMaxSmemBytes =
        static_cast<std::size_t>(128u + kSmemWBytes + static_cast<uint32_t>(kTileRows * kPaddedStride * 2));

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
