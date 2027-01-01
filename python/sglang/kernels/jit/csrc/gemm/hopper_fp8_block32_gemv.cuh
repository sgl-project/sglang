#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <atomic>
#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

using namespace device;

constexpr uint32_t kFp8Block32 = 32;

// Both MMA operands relabel k identically across the 32-element scale block
// (lane t holds consecutive bytes [t*8 .. t*8+7] in its two 32-bit fragments),
// so the dot product is exact without per-element shuffles.
SGL_DEVICE void mma_m16n8k32_e4m3_b32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

SGL_DEVICE uint32_t cvt_fp32x4_to_e4m3x4(float a, float b, float c, float d) {
  const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
  const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Compute exact UE8M0 power-of-two scale matching sglang_per_token_group_quant_fp8(scale_ue8m0=True).
SGL_DEVICE void ue8m0_scale_from_amax(float amax, float& scale, float& inv_scale) {
  const float raw = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  const uint32_t exp_up = (bits + 0x7FFFFFu) & 0x7F800000u;
  scale = __uint_as_float(exp_up);
  inv_scale = __uint_as_float(0x7F000000u - exp_up);
}

// Unpack a coalesced 64-byte uint4 load across quarter-warp lanes t=0..3:
// lanes t=0,1 hold 32 bytes of block kb; lanes t=2,3 hold 32 bytes of block kb+1.
// Returns the 8-byte uint2 slice [t*8 .. t*8+7] for block kb (half=0) or kb+1 (half=1).
SGL_DEVICE uint2 unpack_pair_u4(const uint4 v, const uint32_t lane, const uint32_t half) {
  const uint32_t t = lane & 3u;
  const uint32_t src = half * 2u + (t >> 1u);
  const uint32_t lo_x = warp::broadcast<4>(v.x, src);
  const uint32_t lo_y = warp::broadcast<4>(v.y, src);
  const uint32_t hi_x = warp::broadcast<4>(v.z, src);
  const uint32_t hi_y = warp::broadcast<4>(v.w, src);
  return (t & 1u) ? make_uint2(hi_x, hi_y) : make_uint2(lo_x, lo_y);
}

template <uint32_t kMaxM, uint32_t kRowTiles, uint32_t kKSplit, uint32_t kPairUnroll, bool kFusedQuant>
__global__ void __launch_bounds__(32 * kRowTiles * kKSplit) hopper_fp8_block32_gemv_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ xq,
    const float* __restrict__ xs,
    const uint8_t* __restrict__ wq,
    const float* __restrict__ ws,
    const uint32_t M,
    const uint32_t N,
    const uint32_t K,
    const uint32_t sx_stride) {
  constexpr uint32_t kWarps = kRowTiles * kKSplit;
  constexpr uint32_t kThreads = 32 * kWarps;
  constexpr uint32_t kMGroups = kMaxM / 8;
  constexpr uint32_t kBlockUnroll = 2 * kPairUnroll;  // 2 32-elem blocks per 64-byte coalesced uint4 pair
  extern __shared__ __align__(16) uint8_t smem_raw[];

  const uint32_t nkb = K / kFp8Block32;
  uint8_t* sx = smem_raw;
  float* sxs = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(kMaxM) * sx_stride);
  float* sred = sxs + static_cast<size_t>(kMaxM) * nkb;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t tile = warp / kKSplit;
  const uint32_t ks = warp % kKSplit;
  const uint32_t g = lane / 4;
  const uint32_t t = lane % 4;

  const uint32_t row_base = (blockIdx.x * kRowTiles + tile) * 16;
  const uint32_t r_lo = min(row_base + g, N - 1);
  const uint32_t r_hi = min(row_base + g + 8, N - 1);
  // 16-byte coalesced load: lanes t=0..3 read 64 consecutive bytes = 2 scale blocks!
  const uint8_t* w_lo = wq + static_cast<size_t>(r_lo) * K + t * 16;
  const uint8_t* w_hi = wq + static_cast<size_t>(r_hi) * K + t * 16;
  const uint32_t kb_per_warp = nkb / kKSplit;
  const uint32_t kb_begin = ks * kb_per_warp;
  const uint32_t kb_end = kb_begin + kb_per_warp;

  uint4 buf_a[kPairUnroll][2], buf_b[kPairUnroll][2];
  auto load = [&](uint4(&buf)[kPairUnroll][2], const uint32_t kb) {
#pragma unroll
    for (uint32_t p = 0; p < kPairUnroll; ++p) {
      const size_t koff = static_cast<size_t>(kb + 2 * p) * kFp8Block32;
      buf[p][0] = __ldcs(reinterpret_cast<const uint4*>(w_lo + koff));
      buf[p][1] = __ldcs(reinterpret_cast<const uint4*>(w_hi + koff));
    }
  };
  load(buf_a, kb_begin);

  if constexpr (kFusedQuant) {
    // Uniform warp-level loop so warp::reduce_max NEVER diverges.
    const uint32_t qw = tid / 4;
    const uint32_t qt = tid % 4;
    const uint32_t total_groups = kMaxM * nkb;
    const uint32_t stride_q = kThreads / 4;
    const uint32_t num_iters = (total_groups + stride_q - 1) / stride_q;
    for (uint32_t it = 0; it < num_iters; ++it) {
      const uint32_t grp = qw + it * stride_q;
      const bool in_bounds = grp < total_groups;
      const uint32_t m = in_bounds ? (grp / nkb) : M;
      const uint32_t kb = in_bounds ? (grp - m * nkb) : 0u;
      const bool live = in_bounds && (m < M);
      float f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float amax = 0.0f;
      if (live) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m) * K + static_cast<size_t>(kb) * kFp8Block32 + qt * 8);
        const bf16x2_t* x2 = reinterpret_cast<const bf16x2_t*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto [v0, v1] = cast<fp32x2_t>(x2[i]);
          f[2 * i] = v0;
          f[2 * i + 1] = v1;
          amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
      }
      amax = warp::reduce_max<1, 4>(amax);
      if (in_bounds) {
        if (live) {
          float scale, inv_scale;
          ue8m0_scale_from_amax(amax, scale, inv_scale);
          const uint2 qv = make_uint2(
              cvt_fp32x4_to_e4m3x4(f[0] * inv_scale, f[1] * inv_scale, f[2] * inv_scale, f[3] * inv_scale),
              cvt_fp32x4_to_e4m3x4(f[4] * inv_scale, f[5] * inv_scale, f[6] * inv_scale, f[7] * inv_scale));
          *reinterpret_cast<uint2*>(sx + static_cast<size_t>(m) * sx_stride + kb * kFp8Block32 + qt * 8) = qv;
          if (qt == 0) {
            sxs[static_cast<size_t>(m) * nkb + kb] = scale;
          }
        } else {
          *reinterpret_cast<uint2*>(sx + static_cast<size_t>(m) * sx_stride + kb * kFp8Block32 + qt * 8) =
              make_uint2(0u, 0u);
          if (qt == 0) {
            sxs[static_cast<size_t>(m) * nkb + kb] = 0.0f;
          }
        }
      }
    }
  } else {
    for (uint32_t i = tid * 16; i < kMaxM * K; i += kThreads * 16) {
      const uint32_t m = i / K;
      const uint32_t kk = i - m * K;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) {
        v = *reinterpret_cast<const uint4*>(xq + i);
      }
      *reinterpret_cast<uint4*>(sx + static_cast<size_t>(m) * sx_stride + kk) = v;
    }
    for (uint32_t i = tid; i < kMaxM * nkb; i += kThreads) {
      sxs[i] = (i / nkb < M) ? xs[i] : 0.0f;
    }
  }
  __syncthreads();

  const float* wsrow = ws + static_cast<size_t>(min(row_base, N - 1) / kFp8Block32) * nkb;

  float acc[kMGroups][4];
#pragma unroll
  for (uint32_t mg = 0; mg < kMGroups; ++mg) {
    acc[mg][0] = acc[mg][1] = acc[mg][2] = acc[mg][3] = 0.0f;
  }

  auto compute = [&](const uint4(&buf)[kPairUnroll][2], const uint32_t kb) {
#pragma unroll
    for (uint32_t p = 0; p < kPairUnroll; ++p) {
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t cur_kb = kb + 2 * p + half;
        const uint2 lo_w = unpack_pair_u4(buf[p][0], lane, half);
        const uint2 hi_w = unpack_pair_u4(buf[p][1], lane, half);
        const uint32_t a[4] = {lo_w.x, hi_w.x, lo_w.y, hi_w.y};
        const float wsc = __ldg(wsrow + cur_kb);
        const size_t xk_off = static_cast<size_t>(cur_kb) * kFp8Block32 + t * 8;
#pragma unroll
        for (uint32_t mg = 0; mg < kMGroups; ++mg) {
          const uint2 qv = *reinterpret_cast<const uint2*>(sx + static_cast<size_t>(mg * 8 + g) * sx_stride + xk_off);
          const uint32_t b[2] = {qv.x, qv.y};
          float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_m16n8k32_e4m3_b32(c, a, b);
          const float s0 = wsc * sxs[static_cast<size_t>(mg * 8 + 2 * t) * nkb + cur_kb];
          const float s1 = wsc * sxs[static_cast<size_t>(mg * 8 + 2 * t + 1) * nkb + cur_kb];
          acc[mg][0] = fmaf(c[0], s0, acc[mg][0]);
          acc[mg][1] = fmaf(c[1], s1, acc[mg][1]);
          acc[mg][2] = fmaf(c[2], s0, acc[mg][2]);
          acc[mg][3] = fmaf(c[3], s1, acc[mg][3]);
        }
      }
    }
  };

  for (uint32_t kb = kb_begin; kb < kb_end; kb += 2 * kBlockUnroll) {
    const bool has_b = kb + kBlockUnroll < kb_end;
    if (has_b) load(buf_b, kb + kBlockUnroll);
    compute(buf_a, kb);
    if (has_b) {
      if (kb + 2 * kBlockUnroll < kb_end) load(buf_a, kb + 2 * kBlockUnroll);
      compute(buf_b, kb + kBlockUnroll);
    }
  }

  if constexpr (kKSplit > 1) {
    float* slot = sred + ((ks * kRowTiles + tile) * 32 + lane) * (4 * kMGroups);
#pragma unroll
    for (uint32_t mg = 0; mg < kMGroups; ++mg) {
      slot[4 * mg + 0] = acc[mg][0];
      slot[4 * mg + 1] = acc[mg][1];
      slot[4 * mg + 2] = acc[mg][2];
      slot[4 * mg + 3] = acc[mg][3];
    }
    __syncthreads();
    if (ks != 0) {
      return;
    }
#pragma unroll
    for (uint32_t o = 1; o < kKSplit; ++o) {
      const float* other = sred + ((o * kRowTiles + tile) * 32 + lane) * (4 * kMGroups);
#pragma unroll
      for (uint32_t mg = 0; mg < kMGroups; ++mg) {
        acc[mg][0] += other[4 * mg + 0];
        acc[mg][1] += other[4 * mg + 1];
        acc[mg][2] += other[4 * mg + 2];
        acc[mg][3] += other[4 * mg + 3];
      }
    }
  }

  const uint32_t row_lo = row_base + g;
  const uint32_t row_hi = row_base + g + 8;
#pragma unroll
  for (uint32_t mg = 0; mg < kMGroups; ++mg) {
    const uint32_t m0 = mg * 8 + 2 * t;
    const uint32_t m1 = m0 + 1;
    if (m0 < M) {
      if (row_lo < N) out[static_cast<size_t>(m0) * N + row_lo] = cast<bf16_t>(acc[mg][0]);
      if (row_hi < N) out[static_cast<size_t>(m0) * N + row_hi] = cast<bf16_t>(acc[mg][2]);
    }
    if (m1 < M) {
      if (row_lo < N) out[static_cast<size_t>(m1) * N + row_lo] = cast<bf16_t>(acc[mg][1]);
      if (row_hi < N) out[static_cast<size_t>(m1) * N + row_hi] = cast<bf16_t>(acc[mg][3]);
    }
  }
}

template <uint32_t kMaxM, uint32_t kRowTiles, uint32_t kKSplit, uint32_t kPairUnroll>
struct HopperFp8Block32GemvKernel {
  static_assert(kRowTiles >= 1 && kKSplit >= 1 && kRowTiles * kKSplit <= 32, "block too large");
  static_assert(kMaxM == 8 || kMaxM == 16, "kMaxM must be 8 or 16");

  static uint32_t compute_sx_stride(uint32_t K) {
    const uint32_t rem = K & 127u;
    const uint32_t pad = (rem <= 32u) ? (32u - rem) : (160u - rem);
    return K + pad;
  }

  template <bool kFusedQuant>
  static void launch_common(
      const uint32_t m,
      const uint32_t n,
      const uint32_t k,
      const DLDevice dev,
      const bf16_t* x_bf16,
      const uint8_t* xq,
      const float* xs,
      const uint8_t* wq,
      const float* ws,
      bf16_t* out) {
    using namespace host;
    const uint32_t nkb = k / kFp8Block32;
    CHECK_HOST(m >= 1 && m <= kMaxM) << "M must be in [1, " << kMaxM << "], got " << m;
    CHECK_HOST(k % 64 == 0 && nkb % (kKSplit * 2 * kPairUnroll) == 0)
        << "K must be divisible by " << kKSplit * 2 * kPairUnroll * kFp8Block32 << ", got " << k;
    const uint32_t sx_stride = compute_sx_stride(k);
    constexpr uint32_t kMGroups = kMaxM / 8;
    const size_t smem =
        static_cast<size_t>(kMaxM) * sx_stride + static_cast<size_t>(kMaxM) * nkb * sizeof(float) +
        (kKSplit > 1 ? static_cast<size_t>(kKSplit) * kRowTiles * 32 * (4 * kMGroups) * sizeof(float) : 0);
    const uint32_t num_blocks = host::div_ceil(n, 16u * kRowTiles);
    constexpr uint32_t kThreads = 32 * kRowTiles * kKSplit;
    auto kernel = hopper_fp8_block32_gemv_kernel<kMaxM, kRowTiles, kKSplit, kPairUnroll, kFusedQuant>;
    constexpr size_t kDefaultSmemBytes = 48 * 1024;
    if (smem > kDefaultSmemBytes) {
      static std::atomic<size_t> s_smem_opt_in[runtime::kNumStaticMaxDevice]{};
      const auto dev_id = static_cast<uint32_t>(dev.device_id);
      const size_t prev =
          dev_id < runtime::kNumStaticMaxDevice ? s_smem_opt_in[dev_id].load(std::memory_order_relaxed) : 0;
      if (smem > prev) {
        runtime::set_max_dynamic_smem(kernel, smem);
        if (dev_id < runtime::kNumStaticMaxDevice) {
          size_t cur = prev;
          while (cur < smem && !s_smem_opt_in[dev_id].compare_exchange_weak(cur, smem, std::memory_order_relaxed)) {
          }
        }
      }
    }
    LaunchKernel(num_blocks, kThreads, dev, static_cast<uint32_t>(smem))(
        kernel, out, x_bf16, xq, xs, wq, ws, m, n, k, sx_stride);
  }

  static void run_bf16(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto KB = SymbolicSize{"K/32"};
    auto NB = SymbolicSize{"ceil(N/32)"};
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(wq);
    TensorMatcher({NB, KB}).with_dtype<fp32_t>().with_device(device).verify(ws);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t m = static_cast<uint32_t>(M.unwrap());
    const uint32_t n = static_cast<uint32_t>(N.unwrap());
    const uint32_t k = static_cast<uint32_t>(K.unwrap());
    CHECK_HOST(KB.unwrap() == k / kFp8Block32 && NB.unwrap() == host::div_ceil(n, kFp8Block32))
        << "weight scale shape must be (" << host::div_ceil(n, kFp8Block32) << ", " << k / kFp8Block32 << "), got ("
        << NB.unwrap() << ", " << KB.unwrap() << ")";
    launch_common<true>(
        m,
        n,
        k,
        device.unwrap(),
        static_cast<const bf16_t*>(x.data_ptr()),
        nullptr,
        nullptr,
        static_cast<const uint8_t*>(wq.data_ptr()),
        static_cast<const float*>(ws.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()));
  }

  static void run_fp8(
      const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto KB = SymbolicSize{"K/32"};
    auto NB = SymbolicSize{"ceil(N/32)"};
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(xq);
    TensorMatcher({M, KB}).with_dtype<fp32_t>().with_device(device).verify(xs);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(wq);
    TensorMatcher({NB, KB}).with_dtype<fp32_t>().with_device(device).verify(ws);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t m = static_cast<uint32_t>(M.unwrap());
    const uint32_t n = static_cast<uint32_t>(N.unwrap());
    const uint32_t k = static_cast<uint32_t>(K.unwrap());
    CHECK_HOST(KB.unwrap() == k / kFp8Block32 && NB.unwrap() == host::div_ceil(n, kFp8Block32))
        << "weight scale shape must be (" << host::div_ceil(n, kFp8Block32) << ", " << k / kFp8Block32 << "), got ("
        << NB.unwrap() << ", " << KB.unwrap() << ")";
    launch_common<false>(
        m,
        n,
        k,
        device.unwrap(),
        nullptr,
        static_cast<const uint8_t*>(xq.data_ptr()),
        static_cast<const float*>(xs.data_ptr()),
        static_cast<const uint8_t*>(wq.data_ptr()),
        static_cast<const float*>(ws.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()));
  }
};

}  // namespace sglang
