#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>
#include <utility>

namespace sglang {

namespace fp8_block_gemv {

/// Elements of one quantization block along K (the checkpoint's 128 x 128 weight blocks).
inline constexpr uint32_t kBlockK = 128;
/// Output rows of one tile: the M of the m16n8k32 MMA, which runs weights as A.
inline constexpr uint32_t kTileN = 16;
/// Activation rows of one MMA: its N.
inline constexpr uint32_t kMmaN = 8;

SGL_DEVICE float pow2(int32_t e) {
  return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

/// ceil(log2(x)) of a positive normal float, from its bits; the rule the sglang
/// per-token-group quant applies with UE8M0 scales.
SGL_DEVICE int32_t log2_ceil(float x) {
  const uint32_t bits = __float_as_uint(x);
  return static_cast<int32_t>((bits >> 23) & 0xff) - 127 + ((bits & 0x7fffff) != 0);
}

/// d += a (16 x 32, e4m3, row) * b (32 x 8, e4m3, col), fp32 accumulate.
SGL_DEVICE void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

SGL_DEVICE uint4 load_weight(const uint8_t* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

/// The epilogue of the plain GEMV: the tile's outputs go to `out` only.
struct NoEpilogue {
  SGL_DEVICE void store(uint32_t, uint32_t, bf16_t) const {}
  SGL_DEVICE void finish(uint32_t, int64_t) const {}
};

/**
 * \brief out[m, n] = sum_k x[m, k] * w[n, k] for a few rows of x, on block-FP8 weights.
 *
 * The activations are quantized per 128 along K with power-of-two (UE8M0) scales, as
 * sglang_per_token_group_quant_fp8(scale_ue8m0=True) does, so each 128 block contributes
 * (fp8 dot) * x_scale * w_scale exactly as in DeepGEMM; only the fp32 summation order differs.
 * Within a 128 block K is permuted identically for both operands so that every thread's
 * weight bytes are contiguous: quad q takes bytes [32q, 32q + 32), 8 of them per MMA k step.
 *
 * \tparam kM             Activation rows, 1..8
 * \tparam K              Reduction length, a multiple of kSplit * kNumWarps * kBlocksPerWarp * 128
 * \tparam kNumWarps      Warps per CTA; each takes kBlocksPerWarp blocks of the CTA's K range
 * \tparam kBlocksPerWarp 128 blocks per warp, all loaded before the first MMA
 * \tparam kSplit         CTAs per 16-row tile; the last to finish sums the partials in order
 * \tparam kUsePDL        Programmatic dependent launch
 * \tparam Epilogue       store(token, row, v) sees each bf16 output written to `out`; finish(n0, N)
 *                        runs once per tile, on every thread of the CTA that wrote it, after its stores
 * \param out      [kM, N] bf16, row stride ld_out
 * \param x        [kM, K] bf16, row stride ld_x
 * \param w        [N, K] fp8 e4m3, contiguous
 * \param w_sf     UE8M0 weight exponents, packed 4 per int32 along K: byte kb % 4 of
 *                 w_sf[n + (kb / 4) * sf_stride] scales block kb of row n
 * \param partial  [N / 16, kSplit, 16, 8] fp32 scratch (unused when kSplit == 1)
 * \param counter  [N / 16] int32, zero between calls (unused when kSplit == 1)
 */
template <
    uint32_t kM,
    uint32_t K,
    uint32_t kNumWarps,
    uint32_t kBlocksPerWarp,
    uint32_t kSplit,
    bool kUsePDL,
    typename Epilogue>
SGL_DEVICE void gemv_tile(
    bf16_t* __restrict__ out,
    const int64_t ld_out,
    const bf16_t* __restrict__ x,
    const int64_t ld_x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ w_sf,
    const int64_t sf_stride,
    float* __restrict__ partial,
    int32_t* __restrict__ counter,
    const Epilogue& epilogue) {
  constexpr uint32_t kKPerWarp = kBlocksPerWarp * kBlockK;
  constexpr uint32_t kKPerCta = kNumWarps * kKPerWarp;
  // +16 bytes per row keeps the 16-byte fragment loads of the 8 activation rows on
  // distinct bank groups.
  constexpr uint32_t kXRowBytes = kKPerWarp + 16;
  static_assert(K == kSplit * kKPerCta, "K must split evenly over CTAs, warps and blocks");
  static_assert(kM >= 1 && kM <= kMmaN, "1..8 activation rows");

  __shared__ __align__(16) uint8_t s_xq[kNumWarps][kM][kXRowBytes];
  __shared__ float s_xs[kNumWarps][kM][kBlocksPerWarp];
  __shared__ float s_red[kNumWarps][kTileN][kMmaN];
  __shared__ int32_t s_last;

  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t group = lane / 4;  // weight rows group, group + 8; activation row group
  const uint32_t quad = lane % 4;   // 32-byte slice of each 128 block
  const uint32_t tile = blockIdx.x / kSplit;
  const uint32_t split = blockIdx.x % kSplit;
  const uint32_t n0 = tile * kTileN;
  const uint32_t k0 = split * kKPerCta + warp * kKPerWarp;

  // The weights do not depend on the preceding kernel: issue every load of this warp
  // before waiting for it.
  uint4 wv[kBlocksPerWarp][4];
  const uint8_t* w_lo = w + static_cast<size_t>(n0 + group) * K + k0 + quad * 32;
  const uint8_t* w_hi = w_lo + static_cast<size_t>(8) * K;
#pragma unroll
  for (uint32_t j = 0; j < kBlocksPerWarp; ++j) {
    wv[j][0] = load_weight(w_lo + j * kBlockK);
    wv[j][1] = load_weight(w_lo + j * kBlockK + 16);
    wv[j][2] = load_weight(w_hi + j * kBlockK);
    wv[j][3] = load_weight(w_hi + j * kBlockK + 16);
  }
  float w_scale[kBlocksPerWarp][2];
#pragma unroll
  for (uint32_t j = 0; j < kBlocksPerWarp; ++j) {
    const uint32_t kb = (k0 + j * kBlockK) / kBlockK;
    const int64_t col = static_cast<int64_t>(kb / 4) * sf_stride;
    const uint32_t shift = (kb % 4) * 8;
    w_scale[j][0] = pow2(static_cast<int32_t>((static_cast<uint32_t>(w_sf[n0 + group + col]) >> shift) & 0xff) - 127);
    w_scale[j][1] =
        pow2(static_cast<int32_t>((static_cast<uint32_t>(w_sf[n0 + group + 8 + col]) >> shift) & 0xff) - 127);
  }

  device::PDLWaitPrimary<kUsePDL>();

  // Quantize this warp's slice of the activations: lane i holds 4 values of a block.
  // Every load is issued before the first reduction needs one.
  uint2 raw[kM][kBlocksPerWarp];
#pragma unroll
  for (uint32_t m = 0; m < kM; ++m) {
#pragma unroll
    for (uint32_t j = 0; j < kBlocksPerWarp; ++j) {
      raw[m][j] = *reinterpret_cast<const uint2*>(x + m * ld_x + k0 + j * kBlockK + lane * 4);
    }
  }
#pragma unroll
  for (uint32_t m = 0; m < kM; ++m) {
#pragma unroll
    for (uint32_t j = 0; j < kBlocksPerWarp; ++j) {
      const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[m][j].x));
      const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[m][j].y));
      float amax = fmaxf(fmaxf(fabsf(v01.x), fabsf(v01.y)), fmaxf(fabsf(v23.x), fabsf(v23.y)));
      amax = fmaxf(amax, 1e-10f);
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
      }
      const int32_t e = log2_ceil(amax * (1.0f / 448.0f));
      const float scale = pow2(-e);
      float2 q01 = {v01.x * scale, v01.y * scale};
      float2 q23 = {v23.x * scale, v23.y * scale};
      q01.x = fminf(fmaxf(q01.x, -448.0f), 448.0f);
      q01.y = fminf(fmaxf(q01.y, -448.0f), 448.0f);
      q23.x = fminf(fmaxf(q23.x, -448.0f), 448.0f);
      q23.y = fminf(fmaxf(q23.y, -448.0f), 448.0f);
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(q01, __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(q23, __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(&s_xq[warp][m][j * kBlockK + lane * 4]) = lo | (hi << 16);
      if (lane == 0) {
        s_xs[warp][m][j] = pow2(e);
      }
    }
  }
  __syncwarp();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t j = 0; j < kBlocksPerWarp; ++j) {
    uint4 xv0 = make_uint4(0, 0, 0, 0);
    uint4 xv1 = make_uint4(0, 0, 0, 0);
    if (group < kM) {
      const uint8_t* xrow = &s_xq[warp][group][j * kBlockK + quad * 32];
      xv0 = *reinterpret_cast<const uint4*>(xrow);
      xv1 = *reinterpret_cast<const uint4*>(xrow + 16);
    }
    // k step s uses bytes [8s, 8s + 8) of each thread's 32: the first word as a0 / a1 /
    // b0, the second as a2 / a3 / b1.
    const uint32_t wl[8] = {
        wv[j][0].x, wv[j][0].y, wv[j][0].z, wv[j][0].w, wv[j][1].x, wv[j][1].y, wv[j][1].z, wv[j][1].w};
    const uint32_t wh[8] = {
        wv[j][2].x, wv[j][2].y, wv[j][2].z, wv[j][2].w, wv[j][3].x, wv[j][3].y, wv[j][3].z, wv[j][3].w};
    const uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      const uint32_t a[4] = {wl[2 * s], wh[2 * s], wl[2 * s + 1], wh[2 * s + 1]};
      const uint32_t b[2] = {xw[2 * s], xw[2 * s + 1]};
      mma_e4m3(d, a, b);
    }
    // d[0], d[1]: row group, columns 2 quad, 2 quad + 1; d[2], d[3]: row group + 8.
    const uint32_t c0 = 2 * quad;
    const float xs0 = c0 < kM ? s_xs[warp][c0][j] : 0.0f;
    const float xs1 = c0 + 1 < kM ? s_xs[warp][c0 + 1][j] : 0.0f;
    acc[0] = fmaf(d[0], xs0 * w_scale[j][0], acc[0]);
    acc[1] = fmaf(d[1], xs1 * w_scale[j][0], acc[1]);
    acc[2] = fmaf(d[2], xs0 * w_scale[j][1], acc[2]);
    acc[3] = fmaf(d[3], xs1 * w_scale[j][1], acc[3]);
  }

  s_red[warp][group][2 * quad] = acc[0];
  s_red[warp][group][2 * quad + 1] = acc[1];
  s_red[warp][group + 8][2 * quad] = acc[2];
  s_red[warp][group + 8][2 * quad + 1] = acc[3];
  __syncthreads();

  // The tile's (row, column) entries, summed over the warps in order; a CTA of
  // fewer than 128 threads takes several entries per thread.
  constexpr uint32_t kThreads = kNumWarps * 32;
  constexpr uint32_t kEntries = kTileN * kMmaN;
  constexpr uint32_t kEntriesPerThread = (kEntries + kThreads - 1) / kThreads;
  const uint32_t t = threadIdx.x;
  float sum[kEntriesPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
    const uint32_t e = t + i * kThreads;
    sum[i] = 0.0f;
    if (e < kEntries) {
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w) {
        sum[i] += s_red[w][e / kMmaN][e % kMmaN];
      }
    }
  }

  if constexpr (kSplit == 1) {
#pragma unroll
    for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
      const uint32_t e = t + i * kThreads;
      if (e < kEntries && e % kMmaN < kM) {
        const bf16_t v = __float2bfloat16_rn(sum[i]);
        out[(e % kMmaN) * ld_out + n0 + e / kMmaN] = v;
        epilogue.store(e % kMmaN, e / kMmaN, v);
      }
    }
    epilogue.finish(n0, ld_out);
  } else {
    float* tile_partial = partial + static_cast<size_t>(tile) * kSplit * kEntries;
#pragma unroll
    for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
      const uint32_t e = t + i * kThreads;
      if (e < kEntries) {
        tile_partial[split * kEntries + e] = sum[i];
      }
    }
    __threadfence();
    __syncthreads();
    if (t == 0) {
      s_last = atomicAdd(counter + tile, 1) == static_cast<int32_t>(kSplit - 1);
    }
    __syncthreads();
    if (s_last) {
      __threadfence();
#pragma unroll
      for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
        const uint32_t e = t + i * kThreads;
        if (e < kEntries && e % kMmaN < kM) {
          float total = 0.0f;
#pragma unroll
          for (uint32_t s = 0; s < kSplit; ++s) {
            total += __ldcg(tile_partial + s * kEntries + e);
          }
          const bf16_t v = __float2bfloat16_rn(total);
          out[(e % kMmaN) * ld_out + n0 + e / kMmaN] = v;
          epilogue.store(e % kMmaN, e / kMmaN, v);
        }
      }
      if (t == 0) {
        counter[tile] = 0;
      }
      epilogue.finish(n0, ld_out);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fp8_block_gemv

/// fp8_block_gemv::gemv_tile writing `out` only.
template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kBlocksPerWarp, uint32_t kSplit, bool kUsePDL>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_block_gemv_kernel(
    bf16_t* __restrict__ out,
    const int64_t ld_out,
    const bf16_t* __restrict__ x,
    const int64_t ld_x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ w_sf,
    const int64_t sf_stride,
    float* __restrict__ partial,
    int32_t* __restrict__ counter) {
  fp8_block_gemv::gemv_tile<kM, K, kNumWarps, kBlocksPerWarp, kSplit, kUsePDL>(
      out, ld_out, x, ld_x, w, w_sf, sf_stride, partial, counter, fp8_block_gemv::NoEpilogue{});
}

/**
 * \brief Launch fp8_block_gemv_kernel on validated tensors.
 *
 * \param x       [kM, K] bf16, last dim contiguous, 8-byte aligned rows
 * \param w       [N, K] fp8 e4m3, contiguous
 * \param w_sf    [N, ceil(K / 512)] int32 packed UE8M0, strides (1, sf_stride)
 * \param partial [N / 16 * kSplit * 128] fp32 scratch
 * \param counter [N / 16] int32, zero-initialized
 * \param out     [kM, N] bf16, last dim contiguous
 */
template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kBlocksPerWarp, uint32_t kSplit, bool kUsePDL>
struct Fp8BlockGemv {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_sf,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView counter,
      const tvm::ffi::TensorView out) {
    verify(x, w, w_sf, partial, counter, out);
    launch(fp8_block_gemv_kernel<kM, K, kNumWarps, kBlocksPerWarp, kSplit, kUsePDL>, x, w, w_sf, partial, counter, out);
  }

  /// Check the tensors of one call (see run); returns N.
  static int64_t verify(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_sf,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView counter,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"N"};
    auto ld_x = SymbolicSize{"ld_x"};
    auto ld_out = SymbolicSize{"ld_out"};
    auto sf_k = SymbolicSize{"sf_k"};
    auto sf_stride = SymbolicSize{"sf_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kM, K}).with_strides({ld_x, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(
        x);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({N, sf_k}).with_strides({1, sf_stride}).with_dtype<int32_t>().with_device(device).verify(w_sf);
    TensorMatcher({kM, N}).with_strides({ld_out, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int64_t n = N.unwrap();
    CHECK_HOST(n % fp8_block_gemv::kTileN == 0) << "N must be a multiple of 16, got " << n;
    CHECK_HOST(sf_k.unwrap() * 4 * fp8_block_gemv::kBlockK >= K) << "w_sf covers too few K blocks";
    const int64_t tiles = n / fp8_block_gemv::kTileN;
    if constexpr (kSplit > 1) {
      TensorMatcher({tiles * kSplit * fp8_block_gemv::kTileN * fp8_block_gemv::kMmaN})
          .with_dtype<fp32_t>()
          .with_device(device)
          .verify(partial);
      TensorMatcher({tiles}).with_dtype<int32_t>().with_device(device).verify(counter);
    }
    return n;
  }

  /// Launch `kernel` over the tiles of a verified call with the GEMV's arguments, then `extra`.
  template <typename Kernel, typename... Extra>
  static void launch(
      Kernel kernel,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_sf,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView counter,
      const tvm::ffi::TensorView out,
      Extra&&... extra) {
    const int64_t tiles = w.size(0) / fp8_block_gemv::kTileN;
    host::LaunchKernel(static_cast<uint32_t>(tiles * kSplit), kNumWarps * 32, x.device())
        .enable_pdl(kUsePDL)(
            kernel,
            static_cast<bf16_t*>(out.data_ptr()),
            out.stride(0),
            static_cast<const bf16_t*>(x.data_ptr()),
            x.stride(0),
            static_cast<const uint8_t*>(w.data_ptr()),
            static_cast<const int32_t*>(w_sf.data_ptr()),
            w_sf.stride(1),
            static_cast<float*>(partial.data_ptr()),
            static_cast<int32_t*>(counter.data_ptr()),
            std::forward<Extra>(extra)...);
  }
};

}  // namespace sglang
