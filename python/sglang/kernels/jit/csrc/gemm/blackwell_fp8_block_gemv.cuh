#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include <cstdint>
#include <cuda.h>  // CUDA_VERSION
#include <cuda_bf16.h>

namespace sglang {
namespace blackwell_fp8_gemv {

constexpr uint32_t kBlock = 128;
constexpr uint32_t kFeatures = 16;

struct Config {
  uint32_t warps;
  uint32_t split;
  uint32_t min_ctas;
};

struct u32x8 {
  uint32_t v[8];
};

// Analytical SM10x config selector (targets >= 2 waves on 148-SM B300 / 132-SM B200
// while keeping <= 80 regs/thread and zero spills even at M = 16).
constexpr Config select_config(uint32_t n, uint32_t k_blocks, uint32_t tokens) {
  const uint32_t n_tiles = n / kFeatures;
  // Wide N already saturates all SMs with split = 1 (zero cluster DSMEM overhead).
  // For kTokens == 16 (M in [9, 16]), 4 warps/CTA with min_ctas=4 avoids register pressure
  // and halves intra-CTA partial reduction overhead (~1.22x-1.31x faster on B200).
  if (n_tiles >= 256) {
    const uint32_t max_warps = tokens > 8u ? 4u : 8u;
    const uint32_t warps = k_blocks >= max_warps ? max_warps : k_blocks;
    const uint32_t min_ctas = warps >= 8u ? 3u : 4u;
    return {warps, 1u, min_ctas};
  }
  // Narrow N (e.g. TP4/TP8 qkv_proj): split K across a portable CUDA CTA cluster (<= 8)
  // so total CTAs fill ~2-4 waves across SM10x SMs without over-splitting (e.g. N=2560
  // uses split=2 / 320 CTAs instead of split=5 / 800 CTAs).
  if (k_blocks >= 32) {
    // Prefer the largest portable cluster split (<= 8) that evenly divides k_blocks / 4
    // (zero rank imbalance across K-blocks) with 4 warps/CTA for high cluster occupancy.
    constexpr uint32_t kCands[6] = {2u, 3u, 4u, 5u, 6u, 8u};
    uint32_t best_split = 1u;
    for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t s = kCands[i];
      if (4u * s <= k_blocks && (k_blocks % (4u * s) == 0u) && n_tiles * s <= 600u) {
        best_split = s;
      }
    }
    if (best_split == 1u) {
      for (uint32_t i = 0; i < 6; ++i) {
        const uint32_t s = kCands[i];
        if (4u * s <= k_blocks && n_tiles * s <= 600u) {
          best_split = s;
        }
      }
    }
    return {4u, best_split, 4u};
  }
  if (n_tiles < 148u && k_blocks >= 8u) {
    uint32_t split = k_blocks / 4u;
    if (split > 4u) split = 4u;
    if (split < 2u) split = 2u;
    return {4u, split, 4u};
  }
  const uint32_t max_warps = tokens > 8u ? 4u : 8u;
  const uint32_t warps = k_blocks >= max_warps ? max_warps : k_blocks;
  return {warps, 1u, warps >= 8u ? 3u : 4u};
}

// Weights are immutable and streamed once per call: bypass L1 and prefetch 256B L2 sectors.
// ld.global.v8.u32 requires PTX ISA 8.8 (CUDA 12.9); older toolkits (e.g. CUDA 12.8 on SM100)
// issue the same 32 bytes as two adjacent 16-byte loads with the same cache hints.
SGL_DEVICE u32x8 load_weight_256(const void* ptr) {
  u32x8 r;
#if CUDA_VERSION >= 12090
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#else
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%8];\n\t"
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%4,%5,%6,%7}, [%8+16];\n"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#endif
  return r;
}

SGL_DEVICE uint4 load_weight_128(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}

// Activations and their scales come from the upstream producer kernel.
// Volatile asm with a memory clobber guarantees the compiler never hoists them above
// griddepcontrol.wait (PDLWaitPrimary).
SGL_DEVICE u32x8 load_act_256(const void* ptr) {
  u32x8 r;
#if CUDA_VERSION >= 12090
  asm volatile(
      "ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr)
      : "memory");
#else
  asm volatile(
      "ld.global.v4.u32 {%0,%1,%2,%3}, [%8];\n\t"
      "ld.global.v4.u32 {%4,%5,%6,%7}, [%8+16];\n"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr)
      : "memory");
#endif
  return r;
}

SGL_DEVICE uint4 load_act_128(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr)
               : "memory");
  return r;
}

SGL_DEVICE uint32_t load_act_u32(const void* ptr) {
  uint32_t r;
  asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(r) : "l"(ptr) : "memory");
  return r;
}

SGL_DEVICE void mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

SGL_DEVICE float unpack_ue8m0(uint32_t word, uint32_t kb) {
  return __uint_as_float(((word >> ((kb & 3u) * 8u)) & 0xffu) << 23u);
}

SGL_DEVICE void st_async_f32x4(uint32_t addr, const float4& v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(addr),
               "f"(v.x),
               "f"(v.y),
               "f"(v.z),
               "f"(v.w),
               "r"(bar)
               : "memory");
}

SGL_DEVICE void mbar_wait_parity_acquire_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n"
      ::"r"(device::ptx::to_shared(bar)),
      "r"(parity)
      : "memory");
}

template <
    uint32_t K,
    uint32_t N,
    uint32_t kTokens,
    uint32_t kWarps,
    uint32_t kSplit,
    bool kAligned32,
    bool kUsePDL,
    uint32_t kMinCtas>
__global__ __launch_bounds__(kWarps * 32, kMinCtas) __cluster_dims__(kSplit, 1, 1) void kernel(
    bf16_t* __restrict__ out,
    const uint8_t* __restrict__ xq,
    const uint32_t* __restrict__ xs,
    const uint8_t* __restrict__ wq,
    const uint32_t* __restrict__ ws,
    int64_t xs_sm,
    int64_t xs_sk,
    int64_t ws_sn,
    int64_t ws_sk,
    uint32_t m) {
  constexpr uint32_t kTiles = kTokens / 8;
  constexpr uint32_t kBlocks = K / kBlock;
  constexpr uint32_t kOutputs = kTokens * kFeatures;
  static_assert(kSplit * kWarps <= kBlocks, "every warp owns at least one K block");
  static_assert(N % kFeatures == 0, "N must be a multiple of 16");

  extern __shared__ __align__(16) char smem[];
  float (*partial)[kOutputs] = reinterpret_cast<float (*)[kOutputs]>(smem);
  // Placed after partial[kWarps + kSplit - 1] when kSplit > 1 so kSplit == 1 pays zero extra smem.
  uint64_t* cluster_bar =
      reinterpret_cast<uint64_t*>(smem + (kWarps + (kSplit - 1u)) * kOutputs * sizeof(float));

  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3;
  const uint32_t rank = (kSplit > 1u) ? (blockIdx.x % kSplit) : 0u;
  const uint32_t n_base = (blockIdx.x / kSplit) * kFeatures;

  if constexpr (kSplit > 1u) {
    if (rank == 0u && threadIdx.x == 0u) {
      device::ptx::mbar_init(cluster_bar, 1u);
      device::ptx::mbar_arrive_expect_tx(cluster_bar, (kSplit - 1u) * m * kFeatures * sizeof(float));
      device::ptx::fence_barrier_init();
    }
    device::ptx::bar_cluster_arrive_relaxed();
  }

  const uint32_t stride = kSplit * kWarps;
  const uint32_t first_kb = rank * kWarps + warp;
  const uint8_t* w_base = wq + static_cast<size_t>(n_base + g) * K + (kAligned32 ? t * 32 : t * 16);
  // Layout invariant: all 16 consecutive rows in each aligned N tile [n_base, n_base + 16)
  // share row n_base's UE8M0 scale (satisfied by standard 128-row block-replicated DeepGEMM
  // weight scales; arbitrary N-offset slices crossing a 128-row block boundary are invalid).
  const uint32_t* ws_row = ws + static_cast<int64_t>(n_base) * ws_sn;

  float total[kTiles][4];
#pragma unroll
  for (uint32_t tl = 0; tl < kTiles; ++tl) {
    total[tl][0] = total[tl][1] = total[tl][2] = total[tl][3] = 0.0f;
  }

  // Wait for upstream PDL producer completion before issuing any global loads so both
  // activation producers and same-stream dynamic/RL weight updates are strictly ordered.
  device::PDLWaitPrimary<kUsePDL>();

  uint32_t kb = first_kb;
#pragma unroll 1
  do {
    const size_t koff = static_cast<size_t>(kb) * kBlock;
    u32x8 w_lo, w_hi;
    if constexpr (kAligned32) {
      const uint8_t* p = w_base + koff;
      w_lo = load_weight_256(p);
      w_hi = load_weight_256(p + static_cast<size_t>(8) * K);
    } else {
      const uint8_t* p = w_base + koff;
      const uint4 a0 = load_weight_128(p);
      const uint4 a1 = load_weight_128(p + 64);
      const uint4 b0 = load_weight_128(p + static_cast<size_t>(8) * K);
      const uint4 b1 = load_weight_128(p + static_cast<size_t>(8) * K + 64);
      w_lo = {{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}};
      w_hi = {{b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w}};
    }
    const float wsc = unpack_ue8m0(__ldg(ws_row + static_cast<int64_t>(kb >> 2) * ws_sk), kb);

    const int64_t xsk_off = static_cast<int64_t>(kb >> 2) * xs_sk;
    u32x8 xv[kTiles];
    float s0[kTiles], s1[kTiles];
#pragma unroll
    for (uint32_t tl = 0; tl < kTiles; ++tl) {
      const uint32_t tok = tl * 8 + g;
      if (tok < m) {
        if constexpr (kAligned32) {
          xv[tl] = load_act_256(xq + static_cast<size_t>(tok) * K + koff + t * 32);
        } else {
          const uint8_t* xp = xq + static_cast<size_t>(tok) * K + koff + t * 16;
          const uint4 x0 = load_act_128(xp);
          const uint4 x1 = load_act_128(xp + 64);
          xv[tl] = {{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}};
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xv[tl].v[i] = 0u;
        }
      }
      const uint32_t t0 = tl * 8 + t * 2;
      const uint32_t t1 = t0 + 1;
      s0[tl] =
          (t0 < m) ? (wsc * unpack_ue8m0(load_act_u32(xs + static_cast<int64_t>(t0) * xs_sm + xsk_off), kb)) : 0.0f;
      s1[tl] =
          (t1 < m) ? (wsc * unpack_ue8m0(load_act_u32(xs + static_cast<int64_t>(t1) * xs_sm + xsk_off), kb)) : 0.0f;
    }

#pragma unroll
    for (uint32_t tl = 0; tl < kTiles; ++tl) {
      float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t a[4] = {w_lo.v[2 * j], w_hi.v[2 * j], w_lo.v[2 * j + 1], w_hi.v[2 * j + 1]};
        const uint32_t b[2] = {xv[tl].v[2 * j], xv[tl].v[2 * j + 1]};
        mma_m16n8k32_e4m3(c, a, b);
      }
      total[tl][0] = fmaf(c[0], s0[tl], total[tl][0]);
      total[tl][1] = fmaf(c[1], s1[tl], total[tl][1]);
      total[tl][2] = fmaf(c[2], s0[tl], total[tl][2]);
      total[tl][3] = fmaf(c[3], s1[tl], total[tl][3]);
    }
    kb += stride;
  } while (kb < kBlocks);

  float* mine = partial[warp];
#pragma unroll
  for (uint32_t tl = 0; tl < kTiles; ++tl) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t feat = g + (j >> 1) * 8;
      const uint32_t tok = tl * 8 + t * 2 + (j & 1);
      mine[tok * kFeatures + feat] = total[tl][j];
    }
  }
  __syncthreads();

  const auto sum_warps = [&](uint32_t i) {
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      s += partial[w][i];
    }
    return s;
  };

  if constexpr (kSplit == 1u) {
    for (uint32_t i = threadIdx.x; i < m * kFeatures; i += kWarps * 32) {
      out[static_cast<size_t>(i >> 4) * N + n_base + (i & 15u)] = device::cast<bf16_t>(sum_warps(i));
    }
  } else {
    device::ptx::bar_cluster_wait_acquire();
    if (rank != 0u) {
      // Push 16-byte float4 partial sums directly to rank 0 via st.async + mbarrier,
      // eliminating the trailing barrier.cluster.sync (MEMBAR.GPU) and letting peer CTAs exit early.
      const uint32_t num_f4 = (m * kFeatures) >> 2;
      const uint32_t dst_base = device::ptx::mapa_shared(&partial[kWarps + rank - 1u][0], 0u);
      const uint32_t bar_addr = device::ptx::mapa_shared(cluster_bar, 0u);
      for (uint32_t q = threadIdx.x; q < num_f4; q += kWarps * 32) {
        const uint32_t i0 = q << 2;
        const float4 v{sum_warps(i0), sum_warps(i0 + 1u), sum_warps(i0 + 2u), sum_warps(i0 + 3u)};
        st_async_f32x4(dst_base + i0 * sizeof(float), v, bar_addr);
      }
    } else {
      // Wait for all peer st.async transactions, then combine rank 0's local warps + peer partials
      // and emit coalesced bf16x2 stores when out is 4-byte aligned.
      mbar_wait_parity_acquire_cta(cluster_bar, 0u);
      const bool aligned4 = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;
      const uint32_t pairs = (m * kFeatures) >> 1;
      for (uint32_t pi = threadIdx.x; pi < pairs; pi += kWarps * 32) {
        const uint32_t i0 = pi << 1;
        float s0 = sum_warps(i0);
        float s1 = sum_warps(i0 + 1u);
#pragma unroll
        for (uint32_t r = 1u; r < kSplit; ++r) {
          s0 += partial[kWarps + r - 1u][i0];
          s1 += partial[kWarps + r - 1u][i0 + 1u];
        }
        const uint32_t tok = i0 >> 4;
        const uint32_t feat = i0 & 15u;
        bf16_t* dst = out + static_cast<size_t>(tok) * N + n_base + feat;
        if (aligned4) {
          *reinterpret_cast<bf16x2_t*>(dst) = __floats2bfloat162_rn(s0, s1);
        } else {
          dst[0] = device::cast<bf16_t>(s0);
          dst[1] = device::cast<bf16_t>(s1);
        }
      }
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace blackwell_fp8_gemv

/// \brief Small-M W8A8 UE8M0 block-FP8 GEMV on Blackwell (SM10x):
///   out[M, N] (bf16) = dequant(xq[M, K], xs) @ dequant(wq[N, K], ws)^T for M in [1, 16].
template <uint32_t K, uint32_t N, bool kUsePDL>
struct BlackwellFp8BlockGemvKernel {
  static_assert(K > 0 && K % 128 == 0, "K must be a positive multiple of 128");
  static_assert(N > 0 && N % 16 == 0, "N must be a positive multiple of 16");

  static void
  run(const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    constexpr uint32_t kPackedK = div_ceil(K / 128u, 4u);

    TensorMatcher({m, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(xq);
    TensorMatcher({m, kPackedK}).with_dtype<int32_t>().with_strides({-1, -1}).with_device(device).verify(xs);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(wq);
    TensorMatcher({N, kPackedK}).with_dtype<int32_t>().with_strides({-1, -1}).with_device(device).verify(ws);
    TensorMatcher({m, N}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t m_val = static_cast<uint32_t>(m.unwrap());
    CHECK_HOST(m_val >= 1u && m_val <= 16u) << "num_tokens must be in [1, 16]";
    CHECK_HOST(xs.stride(0) > 0 && xs.stride(1) > 0) << "activation scale strides must be positive";
    CHECK_HOST(ws.stride(0) > 0 && ws.stride(1) > 0) << "weight scale strides must be positive";
    const auto ranges_overlap = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
      const auto a0 = reinterpret_cast<uintptr_t>(a);
      const auto b0 = reinterpret_cast<uintptr_t>(b);
      return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
    };
    const size_t out_bytes = static_cast<size_t>(m_val) * N * sizeof(bf16_t);
    const size_t xq_bytes = static_cast<size_t>(m_val) * K;
    const size_t wq_bytes = static_cast<size_t>(N) * K;
    const size_t xs_span = (static_cast<size_t>(m_val - 1) * static_cast<size_t>(xs.stride(0)) +
                            static_cast<size_t>(kPackedK - 1) * static_cast<size_t>(xs.stride(1)) + 1u) *
                           sizeof(int32_t);
    const size_t ws_span = (static_cast<size_t>(N - 1) * static_cast<size_t>(ws.stride(0)) +
                            static_cast<size_t>(kPackedK - 1) * static_cast<size_t>(ws.stride(1)) + 1u) *
                           sizeof(int32_t);
    CHECK_HOST(
        !ranges_overlap(out.data_ptr(), out_bytes, xq.data_ptr(), xq_bytes) &&
        !ranges_overlap(out.data_ptr(), out_bytes, wq.data_ptr(), wq_bytes) &&
        !ranges_overlap(out.data_ptr(), out_bytes, xs.data_ptr(), xs_span) &&
        !ranges_overlap(out.data_ptr(), out_bytes, ws.data_ptr(), ws_span))
        << "out must not overlap xq, xs, wq, or ws";

    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(xq.data_ptr()) | reinterpret_cast<uintptr_t>(wq.data_ptr())) & 31u) == 0u;

    const auto launch = [&]<uint32_t kTokens, bool kAligned32>() {
      constexpr auto kCfg = blackwell_fp8_gemv::select_config(N, K / blackwell_fp8_gemv::kBlock, kTokens);
      constexpr size_t kSmemBytes =
          (kCfg.split == 1u ? kCfg.warps * kTokens * blackwell_fp8_gemv::kFeatures * sizeof(float)
                            : (kCfg.warps + kCfg.split - 1u) * kTokens * blackwell_fp8_gemv::kFeatures * sizeof(float) +
                                  sizeof(uint64_t));
      static_assert(kSmemBytes <= 48u * 1024u, "dynamic smem fits within static 48 KiB default");
      auto kernel =
          blackwell_fp8_gemv::kernel<K, N, kTokens, kCfg.warps, kCfg.split, kAligned32, kUsePDL, kCfg.min_ctas>;
      LaunchKernel((N / blackwell_fp8_gemv::kFeatures) * kCfg.split, kCfg.warps * 32u, device.unwrap(), kSmemBytes)
          .enable_pdl(kUsePDL)(
              kernel,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const uint8_t*>(xq.data_ptr()),
              static_cast<const uint32_t*>(xs.data_ptr()),
              static_cast<const uint8_t*>(wq.data_ptr()),
              static_cast<const uint32_t*>(ws.data_ptr()),
              xs.stride(0),
              xs.stride(1),
              ws.stride(0),
              ws.stride(1),
              m_val);
    };

    if (m_val <= 8u) {
      if (aligned32) {
        launch.template operator()<8u, true>();
      } else {
        launch.template operator()<8u, false>();
      }
    } else {
      if (aligned32) {
        launch.template operator()<16u, true>();
      } else {
        launch.template operator()<16u, false>();
      }
    }
  }
};

}  // namespace sglang
