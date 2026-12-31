// Few-row BF16 batched GEMM on SM100 with PDL support:
//   out[m, h, n] = sum_k x[m, h, k] * w_t[h, n, k]
// for 1 <= M <= 16, K % 32 == 0, N % 16 == 0, where w_t is contiguous [H, N, K]
// (matching MLA's w_kc.transpose(1, 2) and w_vc.transpose(1, 2)).
//
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with an identical K
// permutation inside each 32-element chunk so every thread issues contiguous 16-byte
// non-allocating weight loads (`ld.global.nc.L1::no_allocate.v4.u32`), prefetched
// before `PDLWaitPrimary`.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/mxfp8.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../attention/glm_loop_decode_prep.cuh"
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace bf16_bmm_small_m {

inline constexpr uint32_t kChunkK = 32;  // 2 m16n8k16 k-steps = 64 bytes = 4 quads x 16 B
inline constexpr uint32_t kTileN = 16;   // M of m16n8k16 (weight output rows)
inline constexpr uint32_t kMmaN = 8;     // N of m16n8k16 (activation batch rows)

SGL_DEVICE void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE uint4 load_weight_16b(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, uint32_t kTilesPerCta, bool kUsePDL>
SGL_DEVICE void run_bf16_bmm_tiles(
    bf16_t* __restrict__ out,
    const int64_t out_s0,
    const int64_t out_s1,
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const int64_t x_s1,
    const bf16_t* __restrict__ w_t,
    const int64_t w_head_stride,
    const uint32_t num_n_groups) {
  constexpr uint32_t kKPerWarp = kChunksPerWarp * kChunkK;
  constexpr uint32_t kMTiles = (kM + kMmaN - 1) / kMmaN;
  constexpr uint32_t kMCols = kMTiles * kMmaN;
  static_assert(K == kNumWarps * kKPerWarp, "K must equal kNumWarps * kChunksPerWarp * 32");
  static_assert(kM >= 1 && kM <= 2 * kMmaN, "1..16 activation rows");
  static_assert(kTilesPerCta >= 1, "at least one output tile per CTA");

  __shared__ float s_red[kNumWarps][kTileN][kMCols];

  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t group = lane / 4;
  const uint32_t quad = lane % 4;
  const uint32_t head = blockIdx.x / num_n_groups;
  const uint32_t n_group = blockIdx.x % num_n_groups;
  const uint32_t tile_base = n_group * kTilesPerCta;
  const uint32_t k0 = warp * kKPerWarp;
  const bf16_t* w_head = w_t + static_cast<size_t>(head) * w_head_stride;

  // Prefetch tile 0 weights before waiting on the primary kernel under PDL.
  uint4 w_lo[2][kChunksPerWarp];
  uint4 w_hi[2][kChunksPerWarp];
  {
    const uint32_t n0 = tile_base * kTileN;
    const bf16_t* p_lo = w_head + static_cast<size_t>(n0 + group) * K + k0 + quad * 8;
    const bf16_t* p_hi = p_lo + static_cast<size_t>(8) * K;
#pragma unroll
    for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
      w_lo[0][c] = load_weight_16b(p_lo + c * kChunkK);
      w_hi[0][c] = load_weight_16b(p_hi + c * kChunkK);
    }
  }

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  // Load this warp's activation slice once and keep it in registers across all output tiles.
  uint4 xv[kMTiles][kChunksPerWarp];
#pragma unroll
  for (uint32_t mt = 0; mt < kMTiles; ++mt) {
    const uint32_t m_row = mt * kMmaN + group;
#pragma unroll
    for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
      if (m_row < kM) {
        xv[mt][c] = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(m_row) * x_s0 + static_cast<int64_t>(head) * x_s1 + k0 + c * kChunkK + quad * 8);
      } else {
        xv[mt][c] = make_uint4(0, 0, 0, 0);
      }
    }
  }

  constexpr uint32_t kThreads = kNumWarps * 32;
  constexpr uint32_t kEntries = kTileN * kMCols;
  constexpr uint32_t kEntriesPerThread = (kEntries + kThreads - 1) / kThreads;
  const uint32_t t = threadIdx.x;

#pragma unroll
  for (uint32_t ti = 0; ti < kTilesPerCta; ++ti) {
    const uint32_t cur = ti & 1;
    const uint32_t nxt = cur ^ 1;
    const uint32_t n0 = (tile_base + ti) * kTileN;
    if (ti + 1 < kTilesPerCta) {
      const uint32_t n_next = (tile_base + ti + 1) * kTileN;
      const bf16_t* p_lo = w_head + static_cast<size_t>(n_next + group) * K + k0 + quad * 8;
      const bf16_t* p_hi = p_lo + static_cast<size_t>(8) * K;
#pragma unroll
      for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
        w_lo[nxt][c] = load_weight_16b(p_lo + c * kChunkK);
        w_hi[nxt][c] = load_weight_16b(p_hi + c * kChunkK);
      }
    }

    float acc[kMTiles][4];
#pragma unroll
    for (uint32_t mt = 0; mt < kMTiles; ++mt) {
      acc[mt][0] = 0.0f;
      acc[mt][1] = 0.0f;
      acc[mt][2] = 0.0f;
      acc[mt][3] = 0.0f;
    }
#pragma unroll
    for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
#pragma unroll
      for (uint32_t mt = 0; mt < kMTiles; ++mt) {
        mma_bf16(acc[mt], w_lo[cur][c].x, w_hi[cur][c].x, w_lo[cur][c].y, w_hi[cur][c].y, xv[mt][c].x, xv[mt][c].y);
        mma_bf16(acc[mt], w_lo[cur][c].z, w_hi[cur][c].z, w_lo[cur][c].w, w_hi[cur][c].w, xv[mt][c].z, xv[mt][c].w);
      }
    }

    if (ti > 0) {
      __syncthreads();
    }
#pragma unroll
    for (uint32_t mt = 0; mt < kMTiles; ++mt) {
      s_red[warp][group][mt * kMmaN + 2 * quad] = acc[mt][0];
      s_red[warp][group][mt * kMmaN + 2 * quad + 1] = acc[mt][1];
      s_red[warp][group + 8][mt * kMmaN + 2 * quad] = acc[mt][2];
      s_red[warp][group + 8][mt * kMmaN + 2 * quad + 1] = acc[mt][3];
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
      const uint32_t e = t + i * kThreads;
      if (e < kEntries && e % kMCols < kM) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t w_i = 0; w_i < kNumWarps; ++w_i) {
          sum += s_red[w_i][e / kMCols][e % kMCols];
        }
        out[static_cast<int64_t>(e % kMCols) * out_s0 + static_cast<int64_t>(head) * out_s1 + n0 + e / kMCols] =
            __float2bfloat16_rn(sum);
      }
    }
  }
}

template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, uint32_t kTilesPerCta, bool kUsePDL>
__global__ void __launch_bounds__(kNumWarps * 32) bf16_bmm_small_m_kernel(
    bf16_t* __restrict__ out,
    const int64_t out_s0,
    const int64_t out_s1,
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const int64_t x_s1,
    const bf16_t* __restrict__ w_t,
    const int64_t w_head_stride,
    const uint32_t num_n_groups) {
  run_bf16_bmm_tiles<kM, K, kNumWarps, kChunksPerWarp, kTilesPerCta, kUsePDL>(
      out, out_s0, out_s1, x, x_s0, x_s1, w_t, w_head_stride, num_n_groups);
}

}  // namespace bf16_bmm_small_m

template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, uint32_t kTilesPerCta, bool kUsePDL>
struct Bf16BmmSmallM {
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w_t, const tvm::ffi::TensorView out) {
    using namespace host;
    auto H = SymbolicSize{"H"};
    auto N = SymbolicSize{"N"};
    auto x_s0 = SymbolicSize{"x_s0"};
    auto x_s1 = SymbolicSize{"x_s1"};
    auto out_s0 = SymbolicSize{"out_s0"};
    auto out_s1 = SymbolicSize{"out_s1"};
    auto w_s0 = SymbolicSize{"w_s0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kM, H, K})
        .with_strides({x_s0, x_s1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({H, N, K})
        .with_strides({w_s0, K, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w_t);
    TensorMatcher({kM, H, N}).with_strides({out_s0, out_s1, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int64_t h = H.unwrap();
    const int64_t n = N.unwrap();
    constexpr int64_t kRowsPerCta = bf16_bmm_small_m::kTileN * kTilesPerCta;
    CHECK_HOST(n % kRowsPerCta == 0) << "N must be a multiple of " << kRowsPerCta << ", got " << n;
    CHECK_HOST((x_s0.unwrap() * 2) % 16 == 0 && (x_s1.unwrap() * 2) % 16 == 0)
        << "x row/head strides must be 16-byte aligned";
    const uint32_t num_n_groups = static_cast<uint32_t>(n / kRowsPerCta);
    const uint32_t grid = static_cast<uint32_t>(h) * num_n_groups;
    host::LaunchKernel(grid, kNumWarps * 32, x.device())
        .enable_pdl(kUsePDL)(
            bf16_bmm_small_m::bf16_bmm_small_m_kernel<kM, K, kNumWarps, kChunksPerWarp, kTilesPerCta, kUsePDL>,
            static_cast<bf16_t*>(out.data_ptr()),
            out.stride(0),
            out.stride(1),
            static_cast<const bf16_t*>(x.data_ptr()),
            x.stride(0),
            x.stride(1),
            static_cast<const bf16_t*>(w_t.data_ptr()),
            w_t.stride(0),
            num_n_groups);
  }
};

namespace bf16_bmm_small_m {

// Fused W_UK batched GEMM + GLM LoopLM decode prep in one launch:
//   CTAs [0, bmm_ctas)                  run the exact W_UK bf16_bmm_small_m tiles
//   CTAs [bmm_ctas, bmm_ctas+prep_ctas) run the exact glm_loop_decode_prep warps
// Both sub-tasks read only tensors ready before W_UK (q_nope, q_pe, k_nope, k_pe,
// cos_sin, positions, loc), eliminating the standalone decode_prep launch and graph node.
template <
    uint32_t kM,
    uint32_t K,
    uint32_t kNumWarps,
    uint32_t kChunksPerWarp,
    uint32_t kTilesPerCta,
    bool kUsePDL,
    typename TLoc,
    typename TPos>
__global__ void __launch_bounds__(kNumWarps * 32) bf16_bmm_small_m_with_decode_prep_kernel(
    bf16_t* __restrict__ out,
    const int64_t out_s0,
    const int64_t out_s1,
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const int64_t x_s1,
    const bf16_t* __restrict__ w_t,
    const int64_t w_head_stride,
    const uint32_t num_n_groups,
    const uint32_t bmm_ctas,
    const __grid_constant__ glm_loop_prep::Params prep) {
  if (blockIdx.x >= bmm_ctas) {
    using namespace glm_loop_prep;
    const uint32_t warp = (blockIdx.x - bmm_ctas) * kNumWarps + threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    device::PDLWaitPrimary<kUsePDL>();
    device::PDLTriggerSecondary<kUsePDL>();
    if (warp < prep.batch) {
      const int64_t loc = static_cast<int64_t>(static_cast<const TLoc*>(prep.loc)[warp]);
      if (loc != prep.skip_loc) {
        const uint16_t rope = to_fp8x2(rotate_pair<TPos>(prep, prep.k_rope + warp * prep.stride_rope, warp, lane));
        const int4* src = reinterpret_cast<const int4*>(prep.k_nope + warp * prep.stride_nope) + lane * 2;
        uint32_t w[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int4 v = src[h];
          const bf16x2_t* b = reinterpret_cast<const bf16x2_t*>(&v);
          w[2 * h] = static_cast<uint32_t>(to_fp8x2(b[0])) | (static_cast<uint32_t>(to_fp8x2(b[1])) << 16);
          w[2 * h + 1] = static_cast<uint32_t>(to_fp8x2(b[2])) | (static_cast<uint32_t>(to_fp8x2(b[3])) << 16);
        }
        uint8_t* row = prep.kv_buffer + loc * prep.stride_buffer;
        reinterpret_cast<int4*>(row)[lane] = make_int4(w[0], w[1], w[2], w[3]);
        reinterpret_cast<uint16_t*>(row + kNope)[lane] = rope;
      }
    } else if (warp < prep.batch + prep.batch * prep.heads) {
      const uint32_t item = warp - prep.batch;
      const uint32_t token = item / prep.heads, head = item % prep.heads;
      const bf16x2_t r =
          rotate_pair<TPos>(prep, prep.q_rope + token * prep.qr_stride_0 + head * prep.qr_stride_1, token, lane);
      reinterpret_cast<bf16x2_t*>(prep.q_out + token * prep.qo_stride_0 + head * prep.qo_stride_1)[lane] = r;
    }
    return;
  }

  run_bf16_bmm_tiles<kM, K, kNumWarps, kChunksPerWarp, kTilesPerCta, kUsePDL>(
      out, out_s0, out_s1, x, x_s0, x_s1, w_t, w_head_stride, num_n_groups);
}

}  // namespace bf16_bmm_small_m

template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, uint32_t kTilesPerCta, bool kUsePDL>
struct Bf16BmmSmallMWithDecodePrep {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_t,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView kv_buffer,
      const tvm::ffi::TensorView loc,
      const tvm::ffi::TensorView k_nope,
      const tvm::ffi::TensorView k_rope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView cos_sin,
      const tvm::ffi::TensorView positions,
      int64_t axis_bits,
      int64_t skip_loc) {
    using namespace host;
    using namespace glm_loop_prep;
    auto H = SymbolicSize{"H"};
    auto N = SymbolicSize{"N"};
    auto x_s0 = SymbolicSize{"x_s0"};
    auto x_s1 = SymbolicSize{"x_s1"};
    auto out_s0 = SymbolicSize{"out_s0"};
    auto out_s1 = SymbolicSize{"out_s1"};
    auto w_s0 = SymbolicSize{"w_s0"};
    auto S_nope = SymbolicSize{"nope_stride"};
    auto S_rope = SymbolicSize{"rope_stride"};
    auto S_buf = SymbolicSize{"buffer_stride"};
    auto D_buf = SymbolicSize{"buffer_dim"};
    auto S0_qr = SymbolicSize{"q_rope_stride_0"};
    auto S1_qr = SymbolicSize{"q_rope_stride_1"};
    auto S0_qo = SymbolicSize{"q_out_stride_0"};
    auto S1_qo = SymbolicSize{"q_out_stride_1"};
    auto loc_dtype = SymbolicDType{};
    auto pos_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({kM, H, K})
        .with_strides({x_s0, x_s1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({H, N, K})
        .with_strides({w_s0, K, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w_t);
    TensorMatcher({kM, H, N}).with_strides({out_s0, out_s1, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({kM, kNope}).with_strides({S_nope, 1}).with_dtype<bf16_t>().with_device(device).verify(k_nope);
    TensorMatcher({kM, kRope}).with_strides({S_rope, 1}).with_dtype<bf16_t>().with_device(device).verify(k_rope);
    TensorMatcher({-1, D_buf})
        .with_strides({S_buf, 1})
        .with_dtype<fp8_e4m3_t, uint8_t>()
        .with_device(device)
        .verify(kv_buffer);
    TensorMatcher({kM}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device).verify(loc);
    TensorMatcher({kM, H, kRope})
        .with_strides({S0_qr, S1_qr, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_rope);
    TensorMatcher({kM, H, kRope})
        .with_strides({S0_qo, S1_qo, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_out);
    TensorMatcher({-1, kRope}).with_dtype<bf16_t>().with_device(device).verify(cos_sin);
    TensorMatcher({3, kM}).with_strides({-1, 1}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device).verify(
        positions);

    const int64_t h = H.unwrap();
    const int64_t n = N.unwrap();
    constexpr int64_t kRowsPerCta = bf16_bmm_small_m::kTileN * kTilesPerCta;
    CHECK_HOST(n % kRowsPerCta == 0) << "N must be a multiple of " << kRowsPerCta << ", got " << n;
    CHECK_HOST((x_s0.unwrap() * 2) % 16 == 0 && (x_s1.unwrap() * 2) % 16 == 0)
        << "x row/head strides must be 16-byte aligned";
    CHECK_HOST(D_buf.unwrap() >= kRow) << "kv_buffer rows hold fewer than 576 bytes";
    const auto aligned = [](const void* ptr, int64_t a) { return reinterpret_cast<uintptr_t>(ptr) % a == 0; };
    CHECK_HOST(aligned(kv_buffer.data_ptr(), 16) && S_buf.unwrap() % 16 == 0)
        << "kv_buffer rows must be 16-byte aligned";
    CHECK_HOST(aligned(k_nope.data_ptr(), 16) && (S_nope.unwrap() * 2) % 16 == 0)
        << "k_nope rows must be 16-byte aligned";
    const auto even = [](const SymbolicSize& stride) { return stride.unwrap() % 2 == 0; };
    CHECK_HOST(aligned(k_rope.data_ptr(), 4) && even(S_rope)) << "k_rope base/row-stride must be 4-byte aligned";
    CHECK_HOST(aligned(q_rope.data_ptr(), 4) && even(S0_qr) && even(S1_qr))
        << "q_rope base/strides must be 4-byte aligned";
    CHECK_HOST(aligned(q_out.data_ptr(), 4) && even(S0_qo) && even(S1_qo))
        << "q_out base/strides must be 4-byte aligned";

    const uint32_t num_n_groups = static_cast<uint32_t>(n / kRowsPerCta);
    const uint32_t bmm_ctas = static_cast<uint32_t>(h) * num_n_groups;
    const uint32_t prep_warps = kM + kM * static_cast<uint32_t>(h);
    const uint32_t prep_ctas = div_ceil(prep_warps, kNumWarps);
    const Params prep{
        .k_nope = static_cast<const bf16_t*>(k_nope.data_ptr()),
        .k_rope = static_cast<const bf16_t*>(k_rope.data_ptr()),
        .kv_buffer = static_cast<uint8_t*>(kv_buffer.data_ptr()),
        .loc = loc.data_ptr(),
        .stride_nope = S_nope.unwrap(),
        .stride_rope = S_rope.unwrap(),
        .stride_buffer = S_buf.unwrap(),
        .batch = kM,
        .skip_loc = skip_loc,
        .q_rope = static_cast<const bf16_t*>(q_rope.data_ptr()),
        .q_out = static_cast<bf16_t*>(q_out.data_ptr()),
        .heads = static_cast<uint32_t>(h),
        .qr_stride_0 = S0_qr.unwrap(),
        .qr_stride_1 = S1_qr.unwrap(),
        .qo_stride_0 = S0_qo.unwrap(),
        .qo_stride_1 = S1_qo.unwrap(),
        .cos_sin = static_cast<const bf16_t*>(cos_sin.data_ptr()),
        .positions = positions.data_ptr(),
        .positions_stride = positions.stride(0),
        .axis_bits = static_cast<uint64_t>(axis_bits),
    };

    const auto kernel = [&] {
      const bool loc32 = loc_dtype.is_type<int32_t>(), pos32 = pos_dtype.is_type<int32_t>();
      if (loc32) {
        return pos32 ? bf16_bmm_small_m::bf16_bmm_small_m_with_decode_prep_kernel<
                           kM,
                           K,
                           kNumWarps,
                           kChunksPerWarp,
                           kTilesPerCta,
                           kUsePDL,
                           int32_t,
                           int32_t>
                     : bf16_bmm_small_m::bf16_bmm_small_m_with_decode_prep_kernel<
                           kM,
                           K,
                           kNumWarps,
                           kChunksPerWarp,
                           kTilesPerCta,
                           kUsePDL,
                           int32_t,
                           int64_t>;
      }
      return pos32 ? bf16_bmm_small_m::bf16_bmm_small_m_with_decode_prep_kernel<
                         kM,
                         K,
                         kNumWarps,
                         kChunksPerWarp,
                         kTilesPerCta,
                         kUsePDL,
                         int64_t,
                         int32_t>
                   : bf16_bmm_small_m::bf16_bmm_small_m_with_decode_prep_kernel<
                         kM,
                         K,
                         kNumWarps,
                         kChunksPerWarp,
                         kTilesPerCta,
                         kUsePDL,
                         int64_t,
                         int64_t>;
    }();
    host::LaunchKernel(bmm_ctas + prep_ctas, kNumWarps * 32, x.device())
        .enable_pdl(kUsePDL)(
            kernel,
            static_cast<bf16_t*>(out.data_ptr()),
            out.stride(0),
            out.stride(1),
            static_cast<const bf16_t*>(x.data_ptr()),
            x.stride(0),
            x.stride(1),
            static_cast<const bf16_t*>(w_t.data_ptr()),
            w_t.stride(0),
            num_n_groups,
            bmm_ctas,
            prep);
  }
};

namespace bf16_bmm_small_m {

using device::mxfp8::swizzle_128x4_offset;
using device::mxfp8::ue8m0_scale_from_amax;

template <uint32_t kM, uint32_t kNumWarps, bool kCluster2>
struct SmemMxfp8 {
  float s_red[kNumWarps][kTileN][kMmaN];
  float s_out[kM][32];
};

template <uint32_t kM, uint32_t kNumWarps>
struct SmemMxfp8<kM, kNumWarps, true> {
  float s_red[kNumWarps][kTileN][kMmaN];
  float s_out[kM][kTileN];
  float s_amax[kM];
};

template <uint32_t K, uint32_t kChunksPerWarp>
SGL_DEVICE void load_weight_tile(
    const bf16_t* __restrict__ w_head,
    const uint32_t n0,
    const uint32_t k0,
    const uint32_t group,
    const uint32_t quad,
    uint4 (&w_lo)[kChunksPerWarp],
    uint4 (&w_hi)[kChunksPerWarp]) {
  const bf16_t* p_lo = w_head + static_cast<size_t>(n0 + group) * K + k0 + quad * 8;
  const bf16_t* p_hi = p_lo + static_cast<size_t>(8) * K;
#pragma unroll
  for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
    w_lo[c] = load_weight_16b(p_lo + c * kChunkK);
    w_hi[c] = load_weight_16b(p_hi + c * kChunkK);
  }
}

template <uint32_t kM, uint32_t kChunksPerWarp>
SGL_DEVICE void load_activation_slice(
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const int64_t x_s1,
    const uint32_t head,
    const uint32_t k0,
    const uint32_t group,
    const uint32_t quad,
    uint4 (&xv)[kChunksPerWarp]) {
#pragma unroll
  for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
    if (group < kM) {
      xv[c] = *reinterpret_cast<const uint4*>(
          x + static_cast<int64_t>(group) * x_s0 + static_cast<int64_t>(head) * x_s1 + k0 + c * kChunkK + quad * 8);
    } else {
      xv[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

template <uint32_t kM, uint32_t kNumWarps, uint32_t kChunksPerWarp, uint32_t kOutCols>
SGL_DEVICE void mma_reduce_tile_to_smem(
    const uint4 (&w_lo)[kChunksPerWarp],
    const uint4 (&w_hi)[kChunksPerWarp],
    const uint4 (&xv)[kChunksPerWarp],
    float (&s_red)[kNumWarps][kTileN][kMmaN],
    float (&s_out)[kM][kOutCols],
    const uint32_t warp,
    const uint32_t group,
    const uint32_t quad,
    const uint32_t col_offset,
    const bool sync_before_store) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t c = 0; c < kChunksPerWarp; ++c) {
    mma_bf16(acc, w_lo[c].x, w_hi[c].x, w_lo[c].y, w_hi[c].y, xv[c].x, xv[c].y);
    mma_bf16(acc, w_lo[c].z, w_hi[c].z, w_lo[c].w, w_hi[c].w, xv[c].z, xv[c].w);
  }

  if (sync_before_store) {
    __syncthreads();
  }
  s_red[warp][group][2 * quad] = acc[0];
  s_red[warp][group][2 * quad + 1] = acc[1];
  s_red[warp][group + 8][2 * quad] = acc[2];
  s_red[warp][group + 8][2 * quad + 1] = acc[3];
  __syncthreads();

  constexpr uint32_t kThreads = kNumWarps * 32;
  constexpr uint32_t kEntries = kTileN * kMmaN;
  constexpr uint32_t kEntriesPerThread = (kEntries + kThreads - 1) / kThreads;
  const uint32_t t = threadIdx.x;

#pragma unroll
  for (uint32_t i = 0; i < kEntriesPerThread; ++i) {
    const uint32_t e = t + i * kThreads;
    const uint32_t m_idx = e % kMmaN;
    if (e < kEntries && m_idx < kM) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t w_i = 0; w_i < kNumWarps; ++w_i) {
        sum += s_red[w_i][e / kMmaN][m_idx];
      }
      s_out[m_idx][col_offset + (e / kMmaN)] = __bfloat162float(__float2bfloat16_rn(sum));
    }
  }
}

template <uint32_t kM, uint32_t kThreads>
SGL_DEVICE void zero_swizzled_scale_tails(
    uint8_t* __restrict__ scales_out, const uint32_t g, const uint32_t n_groups, const uint32_t n_col_blocks) {
  const uint32_t t = threadIdx.x;
  for (uint32_t r = kM + t; r < 128u; r += kThreads) {
    scales_out[swizzle_128x4_offset(r, g, n_col_blocks)] = 0u;
  }
  if (g + 1 == n_groups) {
    for (uint32_t r = t; r < 128u; r += kThreads) {
      for (uint32_t pg = n_groups; pg < n_col_blocks * 4u; ++pg) {
        scales_out[swizzle_128x4_offset(r, pg, n_col_blocks)] = 0u;
      }
    }
  }
}

// Each scale-group CTA (or 2-CTA cluster when kCluster2=true) produces 32 consecutive
// output columns (2 tiles of kTileN=16) for one head, matching one MXFP8 scale group,
// and emits flattened [kM, H*N] FP8 + 128x4 swizzled UE8M0 scales.
template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, bool kUsePDL, bool kCluster2>
__global__ void __launch_bounds__(kNumWarps * 32) bf16_bmm_small_m_mxfp8_kernel(
    fp8_e4m3_t* __restrict__ q_out,
    uint8_t* __restrict__ scales_out,
    const bf16_t* __restrict__ x,
    const int64_t x_s0,
    const int64_t x_s1,
    const bf16_t* __restrict__ w_t,
    const int64_t w_head_stride,
    const uint32_t num_n_groups,
    const uint32_t n_groups,
    const uint32_t n_col_blocks) {
  constexpr uint32_t kKPerWarp = kChunksPerWarp * kChunkK;
  constexpr uint32_t kThreads = kNumWarps * 32;
  static_assert(K == kNumWarps * kKPerWarp, "K must equal kNumWarps * kChunksPerWarp * 32");
  static_assert(kM >= 1 && kM <= kMmaN, "1..8 activation rows");
  static_assert(kNumWarps >= kM, "requires at least kM warps for row-parallel quantize");

  __shared__ SmemMxfp8<kM, kNumWarps, kCluster2> smem;

  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t group = lane / 4;
  const uint32_t quad = lane % 4;
  const uint32_t cta_rank = kCluster2 ? blockIdx.x : 0u;
  const uint32_t g = kCluster2 ? blockIdx.y : blockIdx.x;
  const uint32_t head = g / num_n_groups;
  const uint32_t n_group = g % num_n_groups;
  const uint32_t k0 = warp * kKPerWarp;
  const bf16_t* w_head = w_t + static_cast<size_t>(head) * w_head_stride;
  const uint64_t total_cols = static_cast<uint64_t>(n_groups) * 32ull;

  if constexpr (!kCluster2) {
    constexpr uint32_t kTilesPerCta = 2;
    const uint32_t tile_base = n_group * kTilesPerCta;
    uint4 w_lo[2][kChunksPerWarp];
    uint4 w_hi[2][kChunksPerWarp];
    load_weight_tile<K, kChunksPerWarp>(w_head, tile_base * kTileN, k0, group, quad, w_lo[0], w_hi[0]);

    device::PDLWaitPrimary<kUsePDL>();

    uint4 xv[kChunksPerWarp];
    load_activation_slice<kM, kChunksPerWarp>(x, x_s0, x_s1, head, k0, group, quad, xv);

#pragma unroll
    for (uint32_t ti = 0; ti < kTilesPerCta; ++ti) {
      const uint32_t cur = ti & 1;
      const uint32_t nxt = cur ^ 1;
      if (ti + 1 < kTilesPerCta) {
        load_weight_tile<K, kChunksPerWarp>(
            w_head, (tile_base + ti + 1) * kTileN, k0, group, quad, w_lo[nxt], w_hi[nxt]);
      }
      mma_reduce_tile_to_smem<kM, kNumWarps, kChunksPerWarp>(
          w_lo[cur], w_hi[cur], xv, smem.s_red, smem.s_out, warp, group, quad, ti * kTileN, ti > 0);
    }
    __syncthreads();

    if (warp < kM) {
      const float val = smem.s_out[warp][lane];
      const float amax = device::warp::reduce_max(fabsf(val));
      float inv_scale = 0.0f;
      const uint8_t sf = ue8m0_scale_from_amax(amax, inv_scale);
      q_out[static_cast<uint64_t>(warp) * total_cols + static_cast<uint64_t>(g) * 32ull + lane] =
          device::cast<fp8_e4m3_t>(val * inv_scale);
      if (lane == 0) {
        scales_out[swizzle_128x4_offset(warp, g, n_col_blocks)] = sf;
      }
    }
    zero_swizzled_scale_tails<kM, kThreads>(scales_out, g, n_groups, n_col_blocks);
    device::PDLTriggerSecondary<kUsePDL>();
  } else {
    const uint32_t n0 = (n_group * 2u + cta_rank) * kTileN;
    uint4 w_lo[kChunksPerWarp];
    uint4 w_hi[kChunksPerWarp];
    load_weight_tile<K, kChunksPerWarp>(w_head, n0, k0, group, quad, w_lo, w_hi);

    device::PDLWaitPrimary<kUsePDL>();
    device::PDLTriggerSecondary<kUsePDL>();

    uint4 xv[kChunksPerWarp];
    load_activation_slice<kM, kChunksPerWarp>(x, x_s0, x_s1, head, k0, group, quad, xv);

    mma_reduce_tile_to_smem<kM, kNumWarps, kChunksPerWarp>(
        w_lo, w_hi, xv, smem.s_red, smem.s_out, warp, group, quad, 0u, false);
    __syncthreads();

    float val = 0.0f;
    if (warp < kM && lane < kTileN) {
      val = smem.s_out[warp][lane];
      float a = fabsf(val);
      a = fmaxf(a, __shfl_xor_sync(0x0000ffffu, a, 8));
      a = fmaxf(a, __shfl_xor_sync(0x0000ffffu, a, 4));
      a = fmaxf(a, __shfl_xor_sync(0x0000ffffu, a, 2));
      a = fmaxf(a, __shfl_xor_sync(0x0000ffffu, a, 1));
      if (lane == 0) {
        smem.s_amax[warp] = a;
      }
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    if (warp < kM && lane < kTileN) {
      uint32_t peer_addr;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(peer_addr)
                   : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.s_amax[warp]))), "r"(cta_rank ^ 1u));
      float peer_amax;
      asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(peer_amax) : "r"(peer_addr) : "memory");
      const float amax = fmaxf(smem.s_amax[warp], peer_amax);
      float inv_scale = 0.0f;
      const uint8_t sf = ue8m0_scale_from_amax(amax, inv_scale);
      q_out[static_cast<uint64_t>(warp) * total_cols + static_cast<uint64_t>(g) * 32ull + cta_rank * kTileN + lane] =
          device::cast<fp8_e4m3_t>(val * inv_scale);
      if (cta_rank == 0 && lane == 0) {
        scales_out[swizzle_128x4_offset(warp, g, n_col_blocks)] = sf;
      }
    }
    if (cta_rank == 0) {
      zero_swizzled_scale_tails<kM, kThreads>(scales_out, g, n_groups, n_col_blocks);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

}  // namespace bf16_bmm_small_m

template <uint32_t kM, uint32_t K, uint32_t kNumWarps, uint32_t kChunksPerWarp, bool kUsePDL, bool kCluster2 = false>
struct Bf16BmmSmallMMxfp8 {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_t,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView scales_out) {
    using namespace host;
    auto H = SymbolicSize{"H"};
    auto N = SymbolicSize{"N"};
    auto TotalCols = SymbolicSize{"TotalCols"};
    auto ScaleBytes = SymbolicSize{"ScaleBytes"};
    auto x_s0 = SymbolicSize{"x_s0"};
    auto x_s1 = SymbolicSize{"x_s1"};
    auto w_s0 = SymbolicSize{"w_s0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kM, H, K})
        .with_strides({x_s0, x_s1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({H, N, K})
        .with_strides({w_s0, K, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w_t);
    TensorMatcher({kM, TotalCols}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q_out);
    TensorMatcher({ScaleBytes}).with_dtype<uint8_t>().with_device(device).verify(scales_out);
    const int64_t h = H.unwrap();
    const int64_t n = N.unwrap();
    CHECK_HOST(n % 32 == 0) << "N must be a multiple of 32, got " << n;
    CHECK_HOST(TotalCols.unwrap() == h * n) << "q_out cols mismatch";
    CHECK_HOST((x_s0.unwrap() * 2) % 16 == 0 && (x_s1.unwrap() * 2) % 16 == 0)
        << "x row/head strides must be 16-byte aligned";
    const uint32_t num_n_groups = static_cast<uint32_t>(n / 32);
    const uint32_t n_groups = static_cast<uint32_t>(h) * num_n_groups;
    const uint32_t n_col_blocks = (n_groups + 3u) / 4u;
    CHECK_HOST(static_cast<uint64_t>(ScaleBytes.unwrap()) == 128ull * n_col_blocks * 4ull)
        << "scales_out size mismatch";
    constexpr auto kernel =
        bf16_bmm_small_m::bf16_bmm_small_m_mxfp8_kernel<kM, K, kNumWarps, kChunksPerWarp, kUsePDL, kCluster2>;
    auto launcher = host::LaunchKernel(kCluster2 ? dim3{2u, n_groups} : dim3{n_groups}, kNumWarps * 32, x.device());
    if constexpr (kCluster2) {
      launcher.config({.use_pdl = kUsePDL, .cluster_dim = dim3{2u}});
    } else {
      launcher.enable_pdl(kUsePDL);
    }
    launcher(
        kernel,
        static_cast<fp8_e4m3_t*>(q_out.data_ptr()),
        static_cast<uint8_t*>(scales_out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        x.stride(0),
        x.stride(1),
        static_cast<const bf16_t*>(w_t.data_ptr()),
        w_t.stride(0),
        num_n_groups,
        n_groups,
        n_col_blocks);
  }
};

}  // namespace sglang
