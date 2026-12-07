#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {

using namespace device;

// out[M, N] (bf16) = x[M, K] (bf16) @ (w[N, K] (fp8 e4m3) * ws)^T for M <= 8, where ws holds one
// power-of-two fp32 scale per 32x32 weight block. Weights are dequantized in registers (exact:
// a power-of-two scale on an e4m3 value fits bf16) and fed with the bf16 activations to
// mma.m16n8k16, fp32 accumulation; the activations are not quantized.
//
// A warp owns 16-row tiles (rows g and g + 8 per lane, g = lane / 4) and steps over K in 64-wide
// steps; lane quad c = lane % 4 covers the 16 contiguous k at step * 64 + c * 16. Both MMA
// operands relabel k identically inside a lane, so A and B load straight from global memory.
// A 16-row tile lies in one 32-row scale block and a lane's 16 k in one 32-k block, so each lane
// needs one scale per tile and step. Warps of a block split K; shared memory sums the partials.
//
// kXFp8: the activations arrive MXFP8-quantized by their producer, as e4m3 data plus UE8M0
// scales per 32 k in FlashInfer's 128x4 swizzled layout; they are dequantized the same way.

constexpr uint32_t kGemvMaxM = 8;
constexpr uint32_t kGemvScaleBlock = 32;

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Four e4m3 values (one u32) times a power-of-two scale -> two bf16x2 (values 0-1, 2-3).
__device__ __forceinline__ void
fp8x4_to_bf16x4_scaled(const uint32_t v, const float scale, uint32_t& lo, uint32_t& hi) {
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"(static_cast<uint16_t>(v & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"(static_cast<uint16_t>(v >> 16)));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * scale, f01.y * scale);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * scale, f23.y * scale);
  lo = *reinterpret_cast<const uint32_t*>(&b01);
  hi = *reinterpret_cast<const uint32_t*>(&b23);
}

// 256-bit streaming load (two uint4); SM120 takes the L2 evict-first hint only on 256-bit loads.
__device__ __forceinline__ void ld_stream_32B(const uint8_t* p, uint4& lo, uint4& hi) {
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
               : "l"(p));
}

__device__ __forceinline__ uint4 ld_stream_16B(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// UE8M0 scale of (row, 32-wide k block) in the 128x4 swizzled layout, for row < 128:
// 512-byte tiles of 128 rows x 4 k blocks, row-interleaved by 32.
__device__ __forceinline__ uint32_t swizzled_sf_offset(const uint32_t row, const uint32_t kb) {
  return (kb / 4) * 512 + (row % 32) * 16 + (row / 32) * 4 + kb % 4;
}

// kLaneBytes: weight bytes (= k) a lane loads per row and step, 16 (128-bit loads) or 32 (one
// 256-bit load, a whole 32-k scale block); a warp step covers 4 * kLaneBytes k.
template <uint32_t kRowTiles, uint32_t kUnroll, uint32_t kMaxWarps, bool kXFp8, uint32_t kLaneBytes>
__global__ void __launch_bounds__(kMaxWarps * 32) sm120_fp8_block_gemv_kernel(
    bf16_t* __restrict__ out,
    const void* __restrict__ x_any,
    const uint8_t* __restrict__ x_sf,
    const uint8_t* __restrict__ w,
    const float* __restrict__ ws,
    const uint32_t M,
    const uint32_t N,
    const uint32_t K,
    const uint32_t x_stride) {
  extern __shared__ float s_partial[];  // [num_warps][kRowTiles][32][4]
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t num_warps = blockDim.x / 32;
  const uint32_t g = lane / 4;
  const uint32_t c = lane % 4;
  static_assert(kLaneBytes == 16 || kLaneBytes == 32);
  constexpr uint32_t kHalves = kLaneBytes / 16;
  constexpr uint32_t kKStep = 4 * kLaneBytes;
  const uint32_t row0 = blockIdx.x * 16 * kRowTiles;
  const uint32_t num_steps = (K + kKStep - 1) / kKStep;
  const uint32_t kb_per_row = K / kGemvScaleBlock;

  float acc[kRowTiles][4];
#pragma unroll
  for (uint32_t t = 0; t < kRowTiles; ++t) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      acc[t][i] = 0.0f;
    }
  }

  const bool has_token = g < M;
  const uint32_t x_row_elems = static_cast<uint32_t>(has_token ? g : 0) * x_stride;
  const bf16_t* x_row = static_cast<const bf16_t*>(x_any) + x_row_elems;
  const uint8_t* xq_row = static_cast<const uint8_t*>(x_any) + x_row_elems;

  for (uint32_t s0 = warp; s0 < num_steps; s0 += num_warps * kUnroll) {
    uint4 wv[kUnroll][kRowTiles][2][kHalves];
    uint4 xv[kUnroll][2 * kHalves];
    float x_scale[kUnroll];
    float scale[kUnroll][kRowTiles];
    // step_live is warp-uniform and gates the mma.sync; a lane past K in the tail step
    // loads zeros and still joins the warp-wide MMA.
    bool step_live[kUnroll];
    // Issue every load of the unrolled steps before any math.
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t step = s0 + u * num_warps;
      const uint32_t k = step * kKStep + c * kLaneBytes;
      step_live[u] = step < num_steps;
      const bool valid = step_live[u] && k < K;
#pragma unroll
      for (uint32_t t = 0; t < kRowTiles; ++t) {
        const uint32_t r = row0 + t * 16 + g;
        if (valid) {
#pragma unroll
          for (uint32_t rr = 0; rr < 2; ++rr) {
            const uint8_t* src = w + static_cast<size_t>(r + 8 * rr) * K + k;
            if constexpr (kHalves == 2) {
              ld_stream_32B(src, wv[u][t][rr][0], wv[u][t][rr][1]);
            } else {
              wv[u][t][rr][0] = ld_stream_16B(src);
            }
          }
          scale[u][t] =
              __ldg(ws + static_cast<size_t>((row0 + t * 16) / kGemvScaleBlock) * kb_per_row + k / kGemvScaleBlock);
        } else {
#pragma unroll
          for (uint32_t rr = 0; rr < 2; ++rr) {
#pragma unroll
            for (uint32_t h = 0; h < kHalves; ++h)
              wv[u][t][rr][h] = make_uint4(0, 0, 0, 0);
          }
          scale[u][t] = 0.0f;
        }
      }
      if (valid && has_token) {
        if constexpr (kXFp8) {
#pragma unroll
          for (uint32_t h = 0; h < kHalves; ++h) {
            xv[u][h] = __ldg(reinterpret_cast<const uint4*>(xq_row + k + 16 * h));
          }
          const uint32_t e = __ldg(x_sf + swizzled_sf_offset(g, k / kGemvScaleBlock));
          x_scale[u] = __uint_as_float(e << 23);
        } else {
#pragma unroll
          for (uint32_t q = 0; q < 2 * kHalves; ++q) {
            xv[u][q] = __ldg(reinterpret_cast<const uint4*>(x_row + k + 8 * q));
          }
        }
      } else {
#pragma unroll
        for (uint32_t q = 0; q < 2 * kHalves; ++q)
          xv[u][q] = make_uint4(0, 0, 0, 0);
        x_scale[u] = 0.0f;
      }
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      if (!step_live[u]) continue;
#pragma unroll
      for (uint32_t h = 0; h < kHalves; ++h) {
        uint32_t xw[8];  // 8 bf16x2: k pairs 0..15 of this half of the lane's run
        if constexpr (kXFp8) {
          const uint32_t* xq = reinterpret_cast<const uint32_t*>(&xv[u][h]);
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            fp8x4_to_bf16x4_scaled(xq[j], x_scale[u], xw[2 * j], xw[2 * j + 1]);
          }
        } else {
#pragma unroll
          for (uint32_t q = 0; q < 2; ++q) {
            const uint32_t* xb = reinterpret_cast<const uint32_t*>(&xv[u][2 * h + q]);
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
              xw[4 * q + j] = xb[j];
          }
        }
#pragma unroll
        for (uint32_t t = 0; t < kRowTiles; ++t) {
          const uint32_t* w0 = reinterpret_cast<const uint32_t*>(&wv[u][t][0][h]);  // row g
          const uint32_t* w1 = reinterpret_cast<const uint32_t*>(&wv[u][t][1][h]);  // row g + 8
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            uint32_t a[4];
            fp8x4_to_bf16x4_scaled(w0[j], scale[u][t], a[0], a[2]);
            fp8x4_to_bf16x4_scaled(w1[j], scale[u][t], a[1], a[3]);
            const uint32_t b[2] = {xw[2 * j], xw[2 * j + 1]};
            mma_m16n8k16_bf16(acc[t], a, b);
          }
        }
      }
    }
  }

  // acc[t]: (row g, tokens 2c, 2c+1), (row g + 8, tokens 2c, 2c+1) of tile t.
#pragma unroll
  for (uint32_t t = 0; t < kRowTiles; ++t) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      s_partial[((warp * kRowTiles + t) * 32 + lane) * 4 + i] = acc[t][i];
    }
  }
  __syncthreads();
  for (uint32_t idx = threadIdx.x; idx < kRowTiles * 32 * 4; idx += blockDim.x) {
    float sum = 0.0f;
    for (uint32_t wi = 0; wi < num_warps; ++wi) {
      sum += s_partial[wi * kRowTiles * 32 * 4 + idx];
    }
    const uint32_t t = idx / 128;
    const uint32_t l = (idx / 4) % 32;
    const uint32_t i = idx % 4;
    const uint32_t row = row0 + t * 16 + l / 4 + (i >= 2 ? 8 : 0);
    const uint32_t token = 2 * (l % 4) + (i & 1);
    if (token < M) {
      out[static_cast<size_t>(token) * N + row] = static_cast<bf16_t>(sum);
    }
  }
}

template <uint32_t kRowTiles, uint32_t kUnroll, uint32_t kMaxWarps, uint32_t kLaneBytes>
struct Sm120Fp8BlockGemvKernel {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out,
      const int64_t num_warps) {
    run_impl<false>(x, nullptr, w, ws, out, num_warps);
  }

  static void run_fp8x(
      const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView x_sf,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out,
      const int64_t num_warps) {
    run_impl<true>(xq, &x_sf, w, ws, out, num_warps);
  }

  template <bool kXFp8>
  static void run_impl(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView* x_sf,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out,
      const int64_t num_warps) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto XS = SymbolicSize{"x_stride"};
    auto NB = SymbolicSize{"ceil(N/32)"};
    auto KB = SymbolicSize{"K/32"};
    if constexpr (kXFp8) {
      TensorMatcher({M, K})  //
          .with_strides({XS, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(x);
    } else {
      TensorMatcher({M, K})  //
          .with_strides({XS, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(x);
    }
    TensorMatcher({N, K})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w);
    TensorMatcher({NB, KB})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(ws);
    TensorMatcher({M, N})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);

    const auto m = static_cast<uint32_t>(M.unwrap());
    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    const auto x_stride = static_cast<uint32_t>(XS.unwrap());
    constexpr uint32_t kRowsPerBlock = 16 * kRowTiles;
    CHECK_HOST(m >= 1 && m <= kGemvMaxM) << "M must be in [1, " << kGemvMaxM << "], got " << m;
    CHECK_HOST(k % kGemvScaleBlock == 0) << "K must be a multiple of 32, got " << k;
    CHECK_HOST(n % kRowsPerBlock == 0) << "N must be a multiple of " << kRowsPerBlock << ", got " << n;
    CHECK_HOST(x_stride % (kXFp8 ? 16 : 8) == 0) << "x rows must be 16-byte aligned";
    const uint8_t* x_sf_ptr = nullptr;
    if constexpr (kXFp8) {
      auto SF = SymbolicSize{"sf_bytes"};
      TensorMatcher({SF}).with_dtype<uint8_t>().with_device(device).verify(*x_sf);
      const auto k_tiles = (k / kGemvScaleBlock + 3) / 4;
      CHECK_HOST(static_cast<uint64_t>(SF.unwrap()) >= static_cast<uint64_t>(k_tiles) * 512)
          << "swizzled activation scale must cover one 128-row tile";
      x_sf_ptr = static_cast<const uint8_t*>(x_sf->data_ptr());
    }
    CHECK_HOST(static_cast<uint32_t>(KB.unwrap()) == k / kGemvScaleBlock) << "weight scale must have K/32 columns";
    CHECK_HOST(static_cast<uint32_t>(NB.unwrap()) == (n + kGemvScaleBlock - 1) / kGemvScaleBlock)
        << "weight scale must have ceil(N/32) rows";
    CHECK_HOST(num_warps >= 1 && num_warps <= kMaxWarps) << "num_warps must be in [1, " << kMaxWarps << "]";

    const auto warps = static_cast<uint32_t>(num_warps);
    const size_t smem_bytes = static_cast<size_t>(warps) * kRowTiles * 32 * 4 * sizeof(float);
    LaunchKernel(n / kRowsPerBlock, 32 * warps, device.unwrap(), smem_bytes)(
        sm120_fp8_block_gemv_kernel<kRowTiles, kUnroll, kMaxWarps, kXFp8, kLaneBytes>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const void*>(x.data_ptr()),
        x_sf_ptr,
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const float*>(ws.data_ptr()),
        m,
        n,
        k,
        x_stride);
  }
};

}  // namespace sglang
