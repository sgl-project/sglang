// Decode/verify mHC post + next combine + RMSNorm (+ optional MXFP8 or block-32 UE8M0 of the normed row).
// A row is split over a cluster of Split CTAs (blockIdx.x is the rank, blockIdx.y the row; Split 1 uses blockIdx.x);
// each thread owns kVPT 8-element vectors of the 5120 hidden columns. Split > 1 needs thread-block clusters (SM90+);
// Split 1 uses none of the cluster instructions and also runs on SM80.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

namespace device::ptx {

SGL_DEVICE void st_async_f32(uint32_t remote_addr, float x, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(remote_addr),
               "f"(x),
               "r"(remote_bar)
               : "memory");
}

SGL_DEVICE void mbar_wait_parity_acquire_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(to_shared(bar)),
      "r"(parity)
      : "memory");
}

}  // namespace device::ptx

namespace device {

/// x plus 8 elements of a bf16 row in fp32, rounded once: bitwise torch's bf16 `x + row`.
SGL_DEVICE AlignedVector<bf16x2_t, 4>
add_local_shared(AlignedVector<bf16x2_t, 4> x, const bf16_t* row, int64_t vid) {
  AlignedVector<bf16x2_t, 4> s;
  s.load(row, vid);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const auto a = cast<fp32x2_t>(x[k]);
    const auto b = cast<fp32x2_t>(s[k]);
    x[k] = cast<bf16x2_t>(fp32x2_t{__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)});
  }
  return x;
}

}  // namespace device

struct MhcPostCombineNormDecodeParams {
  const bf16_t *x, *residual, *weight;
  bf16_t *residual_out, *output;
  const float *post, *comb, *pre;
  uint8_t *q, *sf;
  int64_t rows;
  float eps;
  // MegaMoE input (fp8 rows + UE8M0 scales), written as mega_moe_pre_dispatch writes them.
  uint8_t *moe_x, *moe_sf, *moe_shared_sf;
  uint64_t moe_sf_stride_bytes, moe_shared_col_stride;
  uint32_t moe_shared_block_m;
  // Block32Quant: sf is fp32 [160, sf_col_stride] (DeepGEMM MN-major), the scale of
  // (row, block g) at sf[row + g * sf_col_stride].
  int64_t sf_col_stride;
  // Slots > 1: x is slot 0 of [Slots, rows, 5120] partials, slot s at x + s * slot_stride.
  int64_t slot_stride;
  // Slots > 1: [rows, 5120] added to the rounded slot sum, or null.
  const bf16_t* local_shared;
};

/// \tparam Slots 1 reads x; otherwise x is the fp32 sum of that many peer partials in
///         slot order, rounded once to bf16 (reduce_scatter's reduce_vec of them).
template <int Threads, int Split, bool Quant, bool MoeQuant = false, bool Block32Quant = false, int Slots = 1>
__global__ __launch_bounds__(Threads) void mhc_post_combine_norm_decode_kernel(
    const __grid_constant__ MhcPostCombineNormDecodeParams p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;
  constexpr int kVectors = 640 / Split;
  constexpr int kVPT = kVectors / Threads;
  constexpr int kWarps = Threads / 32;
  constexpr int kPool = Split * kWarps;
  constexpr bool kPrefetchWeight = Split > 1 || kVPT == 1;
  static_assert(kVPT * Threads * Split == 640 && Threads % 32 == 0 && kPool <= 32);
  static_assert(Split == 1 || SGL_ARCH_HOPPER_OR_GREATER, "Split > 1 uses thread-block clusters (SM90+)");
  static_assert(int(Quant) + int(MoeQuant) + int(Block32Quant) <= 1, "the quant epilogues are exclusive");
  // The epilogues reduce a 32-column block's amax over lanes (lane & ~3) + 0..3:
  // those own vectors 4g..4g+3 only while every rank and j offset is a multiple of 4.
  static_assert(kVectors % 4 == 0 && Threads % 4 == 0);
  constexpr int kGroups = 5120 / 32;
  constexpr int64_t kTileBytes = ((kGroups + 3) / 4) * 512;
  __shared__ float pool[kPool];
  __shared__ uint64_t bar;

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int rank = Split > 1 ? blockIdx.x : 0;
  const int64_t row = Split > 1 ? blockIdx.y : blockIdx.x;

  if constexpr (Split > 1) {
    if (tid == 0) {
      ptx::mbar_init(&bar, 1);
      ptx::mbar_arrive_expect_tx(&bar, kPool * sizeof(float));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const bf16_t* x_ptr = p.x;
  const bf16_t* residual_ptr = p.residual;
  const bf16_t* weight_ptr = p.weight;
  const float* comb_ptr = p.comb;
  const float* post_ptr = p.post;
  const float* pre_ptr = p.pre;
  __builtin_assume(__isGlobal(x_ptr));
  __builtin_assume(__isGlobal(residual_ptr));
  __builtin_assume(__isGlobal(weight_ptr));
  __builtin_assume(__isGlobal(comb_ptr));
  __builtin_assume(__isGlobal(post_ptr));
  __builtin_assume(__isGlobal(pre_ptr));

  PDLWaitPrimary<true>();
  float comb[16], post[4], pre[4];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    comb[i] = __ldg(comb_ptr + row * 16 + i);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    post[i] = __ldg(post_ptr + row * 4 + i);
    pre[i] = __ldg(pre_ptr + row * 4 + i);
  }

  V w[kVPT];
  if constexpr (kPrefetchWeight) {
#pragma unroll
    for (int j = 0; j < kVPT; ++j)
      w[j].load(weight_ptr, rank * kVectors + tid + j * Threads);
  }

  float value[kVPT][8];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kVPT; ++j) {
    const int vid = rank * kVectors + tid + j * Threads;
    V x, residual[4];
    if constexpr (Slots > 1) {
      // Peers stored these over NVLink: a system-scope load, not a cached one.
      V part[Slots];
#pragma unroll
      for (int s = 0; s < Slots; ++s)
        ptx::ld_relaxed_16B(part[s], x_ptr + s * p.slot_stride + row * 5120, vid);
      x = reduce_vec(part);
      if (p.local_shared != nullptr) x = add_local_shared(x, p.local_shared + row * 5120, vid);
    } else {
      x.load(x_ptr + row * 5120, vid);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
      residual[r].load(residual_ptr + row * 20480 + r * 5120, vid);
    float combined[8] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      V updated;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto xx = cast<fp32x2_t>(x[k]);
        const auto r0 = cast<fp32x2_t>(residual[0][k]);
        const auto r1 = cast<fp32x2_t>(residual[1][k]);
        const auto r2 = cast<fp32x2_t>(residual[2][k]);
        const auto r3 = cast<fp32x2_t>(residual[3][k]);
        float a = __fmaf_rn(post[i], xx.x, __fmul_rn(comb[i], r0.x));
        float b = __fmaf_rn(post[i], xx.y, __fmul_rn(comb[i], r0.y));
        a = __fmaf_rn(comb[4 + i], r1.x, a);
        b = __fmaf_rn(comb[4 + i], r1.y, b);
        a = __fmaf_rn(comb[8 + i], r2.x, a);
        b = __fmaf_rn(comb[8 + i], r2.y, b);
        a = __fmaf_rn(comb[12 + i], r3.x, a);
        b = __fmaf_rn(comb[12 + i], r3.y, b);
        updated[k] = cast<bf16x2_t>(fp32x2_t{a, b});
        const auto rounded = cast<fp32x2_t>(updated[k]);
        combined[2 * k] = __fmaf_rn(pre[i], rounded.x, combined[2 * k]);
        combined[2 * k + 1] = __fmaf_rn(pre[i], rounded.y, combined[2 * k + 1]);
      }
      updated.store(p.residual_out + row * 20480 + i * 5120, vid);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const auto rounded = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{combined[2 * k], combined[2 * k + 1]}));
      value[j][2 * k] = rounded.x;
      value[j][2 * k + 1] = rounded.y;
      sum = __fmaf_rn(rounded.x, rounded.x, sum);
      sum = __fmaf_rn(rounded.y, rounded.y, sum);
    }
  }

#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, offset));
  if constexpr (Split > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (lane < Split) {
      const uint32_t slot = ptx::to_shared(&pool[rank * kWarps + warp]);
      ptx::st_async_f32(ptx::mapa_shared(slot, lane), sum, ptx::mapa_shared(ptx::to_shared(&bar), lane));
    }
    ptx::mbar_wait_parity_acquire_cta(&bar, 0);
  } else {
    if (lane == 0) pool[warp] = sum;
    __syncthreads();
  }
  float total = lane < kPool ? pool[lane] : 0.f;
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, offset));
  float mean, inv_rms;
  asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(5120.f));
  asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.eps));
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
  PDLTriggerSecondary<true>();

#pragma unroll
  for (int j = 0; j < kVPT; ++j) {
    const int vid = rank * kVectors + tid + j * Threads;
    if constexpr (!kPrefetchWeight) w[j].load(weight_ptr, vid);
    V out;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const auto weight = cast<fp32x2_t>(w[j][k]);
      out[k] = cast<bf16x2_t>(fp32x2_t{
          __fmul_rn(__fmul_rn(value[j][2 * k], inv_rms), weight.x),
          __fmul_rn(__fmul_rn(value[j][2 * k + 1], inv_rms), weight.y)});
    }
    out.store(p.output + row * 5120, vid);
    if constexpr (Quant) {
      float y[8];
      float amax = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto v = cast<fp32x2_t>(out[k]);
        y[2 * k] = v.x;
        y[2 * k + 1] = v.y;
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      const float normalized = __fmul_rn(amax, 1.0f / 448.0f);
      const uint32_t bits = __float_as_uint(normalized);
      const int exponent = (bits >> 23) & 255;
      const uint32_t mantissa = bits & 0x7FFFFF;
      const bool bump = (mantissa != 0) && !((exponent == 0) && (mantissa <= 0x400000));
      const int sf = normalized <= 0.f ? 0 : min(exponent + static_cast<int>(bump), 254);
      const float scale = sf == 0 ? 0.f : __uint_as_float(static_cast<uint32_t>(254 - sf) << 23);
      uint16_t packed[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a = fminf(fmaxf(__fmul_rn(y[2 * k], scale), -448.f), 448.f);
        const float b = fminf(fmaxf(__fmul_rn(y[2 * k + 1], scale), -448.f), 448.f);
        packed[k] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(p.q + row * 5120 + vid * 8) =
          make_uint2(packed[0] | (uint32_t(packed[1]) << 16), packed[2] | (uint32_t(packed[3]) << 16));
      if (vid % 4 == 0) {
        const int g = vid / 4;
        const int64_t off =
            (row / 128) * kTileBytes + (g / 4) * 512 + ((row % 32) * 4 + ((row / 32) % 4)) * 4 + (g % 4);
        p.sf[off] = static_cast<uint8_t>(sf);
      }
    }
    if constexpr (MoeQuant) {
      using deepseek_v4::fp8::cast_to_ue8m0;
      using deepseek_v4::fp8::pack_fp8;
      float y[8];
      float local_max = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto v = cast<fp32x2_t>(out[k]);
        y[2 * k] = v.x;
        y[2 * k + 1] = v.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
      }
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 2));
      const float absmax = fmaxf(local_max, 1e-10f);
      const float raw_scale = absmax / math::FP8_E4M3_MAX;
      const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
      const float inv_scale = __uint_as_float((127u + 127u - ue8m0_exp) << 23);
      AlignedVector<fp8x2_e4m3_t, 4> qv;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        qv[k] = pack_fp8(y[2 * k] * inv_scale, y[2 * k + 1] * inv_scale);
      qv.store(reinterpret_cast<fp8_e4m3_t*>(p.moe_x + row * 5120), vid);
      if (vid % 4 == 0) {
        const int g = vid / 4;
        p.moe_sf[static_cast<uint64_t>(row) * p.moe_sf_stride_bytes + g] = static_cast<uint8_t>(ue8m0_exp);
        const uint32_t bm = p.moe_shared_block_m;
        const uint32_t t = static_cast<uint32_t>(row);
        const uint32_t m = t % bm;
        const uint64_t shared_row =
            t / bm * ((bm + 127u) / 128u * 128u) + m / 128u * 128u + m % 32u * 4u + m % 128u / 32u;
        const uint64_t off = shared_row + static_cast<uint64_t>(g / 4) * p.moe_shared_col_stride;
        p.moe_shared_sf[off * sizeof(int32_t) + g % 4] = static_cast<uint8_t>(ue8m0_exp);
      }
    }
    if constexpr (Block32Quant) {
      // The fp32 steps of _block32_act_quant_ue8m0_kernel (fp8_block32_act_quant.py), in
      // its order, on the bf16-rounded row: q and the scales are bitwise that kernel's.
      float y[8];
      float amax = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto v = cast<fp32x2_t>(out[k]);
        y[2 * k] = v.x;
        y[2 * k + 1] = v.y;
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      amax = fmaxf(amax, 1e-10f);
      // e = ceil(log2(amax / 448)); the floor keeps the product a normal fp32.
      const uint32_t bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
      const int e = static_cast<int>((bits >> 23) & 255u) - 127 + static_cast<int>((bits & 0x7FFFFFu) != 0u);
      const float scale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
      uint16_t packed[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a = fminf(fmaxf(__fmul_rn(y[2 * k], scale), -448.f), 448.f);
        const float b = fminf(fmaxf(__fmul_rn(y[2 * k + 1], scale), -448.f), 448.f);
        packed[k] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(p.q + row * 5120 + vid * 8) =
          make_uint2(packed[0] | (uint32_t(packed[1]) << 16), packed[2] | (uint32_t(packed[3]) << 16));
      if (vid % 4 == 0) {
        reinterpret_cast<float*>(p.sf)[row + static_cast<int64_t>(vid / 4) * p.sf_col_stride] =
            __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
      }
    }
  }

  if constexpr (Quant) {
    // Word i of the last 128-row tile holds tile row (i % 4) * 32 + (i % 128) / 4.
    const int first_pad = static_cast<int>(p.rows % 128);
    const int stride = static_cast<int>(p.rows) * Split * Threads;
    auto* tile = reinterpret_cast<uint32_t*>(p.sf + (p.rows / 128) * kTileBytes);
    for (int i = (static_cast<int>(row) * Split + rank) * Threads + tid; first_pad && i < kTileBytes / 4; i += stride) {
      if ((i % 4) * 32 + (i % 128) / 4 >= first_pad) tile[i] = 0;
    }
  }
}

template <int Threads, int Split>
struct MhcPostCombineNormDecode {
  static int64_t max_active_ctas(bool quant) {
    int ctas = 0;
    if (quant)
      CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &ctas, mhc_post_combine_norm_decode_kernel<Threads, Split, true>, Threads, 0));
    else
      CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &ctas, mhc_post_combine_norm_decode_kernel<Threads, Split, false>, Threads, 0));
    return ctas;
  }

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView sf,
      float eps,
      bool quant,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_x,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_sf,
      tvm::ffi::Optional<tvm::ffi::TensorView> moe_shared_sf,
      int64_t moe_shared_block_m,
      bool block32_quant) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(x).verify(output);
    TensorMatcher({m, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(residual_out);
    TensorMatcher({m, 4}).with_dtype<float>().with_device(dev).verify(post).verify(pre);
    TensorMatcher({m, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    TensorMatcher({5120}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    const int64_t rows = m.unwrap();
    const int64_t padded_rows = (rows + 127) / 128 * 128;
    if (quant) {
      TensorMatcher({m, 5120}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(q);
      TensorMatcher({padded_rows * 160}).with_dtype<uint8_t>().with_device(dev).verify(sf);
    }
    // Hardware constraint: DeepGEMM's TMA reads 16-byte scale columns, 4 fp32 rows.
    const int64_t sf_col_stride = (rows + 3) / 4 * 4;
    if (block32_quant) {
      RuntimeCheck(!quant && !moe_x.has_value(), "the block-32 UE8M0 output excludes the other quant outputs");
      TensorMatcher({m, 5120}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(q);
      TensorMatcher({160, sf_col_stride}).with_dtype<float>().with_device(dev).verify(sf);
      for (const auto* ptr : {q.data_ptr(), sf.data_ptr()}) {
        CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "block-32 outputs must be 16-byte aligned";
      }
    }
    for (const auto* ptr :
         {x.data_ptr(), residual.data_ptr(), weight.data_ptr(), residual_out.data_ptr(), output.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
    }
    if (rows == 0) return;
    CHECK_HOST(Split == 1 || rows <= 65535) << "rows go in grid.y";
    MhcPostCombineNormDecodeParams params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(residual_out.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<const float*>(pre.data_ptr()),
        quant || block32_quant ? static_cast<uint8_t*>(q.data_ptr()) : nullptr,
        quant || block32_quant ? static_cast<uint8_t*>(sf.data_ptr()) : nullptr,
        rows,
        eps,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        0,
        sf_col_stride};
    LaunchKernel launch(Split > 1 ? dim3(Split, rows) : dim3(rows), Threads, dev.unwrap());
    if (Split > 1) launch.enable_cluster(dim3(Split, 1, 1));
    launch.enable_pdl(true);
    if (moe_x.has_value()) {
      RuntimeCheck(!quant, "MegaMoE input and the swizzled MXFP8 output are exclusive");
      RuntimeCheck(moe_sf.has_value() && moe_shared_sf.has_value(), "MegaMoE input needs both scale buffers");
      const auto mx = moe_x.value();
      const auto ms = moe_sf.value();
      const auto ss = moe_shared_sf.value();
      RuntimeCheck(
          mx.size(0) >= rows && mx.size(1) == 5120 && mx.stride(1) == 1 && mx.stride(0) == 5120,
          "MegaMoE x must be [>= rows, 5120] row-major");
      RuntimeCheck(ms.size(0) >= rows && ms.size(1) * 4 >= 160 && ms.stride(1) == 1, "MegaMoE x_sf layout");
      RuntimeCheck((ms.stride(0) * 4) % 16 == 0, "MegaMoE x_sf row stride must be 16B-aligned");
      RuntimeCheck(moe_shared_block_m > 0 && ss.stride(0) == 1, "MegaMoE shared scales are column-major");
      params.moe_x = static_cast<uint8_t*>(mx.data_ptr());
      params.moe_sf = static_cast<uint8_t*>(ms.data_ptr());
      params.moe_sf_stride_bytes = static_cast<uint64_t>(ms.stride(0)) * 4;
      params.moe_shared_sf = static_cast<uint8_t*>(ss.data_ptr());
      params.moe_shared_col_stride = static_cast<uint64_t>(ss.stride(1));
      params.moe_shared_block_m = static_cast<uint32_t>(moe_shared_block_m);
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, false, true>, params);
      return;
    }
    if (block32_quant)
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, false, false, true>, params);
    else if (quant)
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, true>, params);
    else
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, false>, params);
  }
};

/// The slot consumers' optional shared rows: [rows, 5120] bf16, contiguous and
/// 16-byte aligned on the slots' device; null for None.
inline const bf16_t* check_local_shared(
    tvm::ffi::Optional<tvm::ffi::TensorView> local_shared, host::SymbolicSize& m, host::SymbolicDevice& dev) {
  using namespace host;
  if (!local_shared.has_value()) return nullptr;
  const auto ls = local_shared.value();
  TensorMatcher({m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(ls);
  CHECK_HOST(reinterpret_cast<uintptr_t>(ls.data_ptr()) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
  return static_cast<const bf16_t*>(ls.data_ptr());
}

template <int Threads, int Split, int Slots>
struct MhcPostCombineNormDecodeSlots {
  /**
   * \brief MhcPostCombineNormDecode::run with x left as the peers' partials.
   * \param slots [Slots, rows, 5120] bf16, contiguous; slot s is rank s's partial of x.
   * \param q fp8 [rows, 5120], written only with block32_quant.
   * \param sf fp32 [160, rows padded to 4], written only with block32_quant.
   * \param block32_quant Also emit the block-32 UE8M0 pair of the normed rows.
   * \param local_shared [rows, 5120] bf16 or None: added in fp32 to the rounded slot
   *        sum and rounded again, the replicated shared expert's `out += shared`.
   *
   * The other operands are MhcPostCombineNormDecode::run's. For the same
   * (Threads, Split) every output is bitwise that launch on the rank-ordered
   * fp32 sum of the slots (plus local_shared).
   */
  static void
  run(tvm::ffi::TensorView slots,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView sf,
      float eps,
      bool block32_quant,
      tvm::ffi::Optional<tvm::ffi::TensorView> local_shared) {
    using namespace host;
    static_assert(Slots > 1);
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({Slots, m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(slots);
    TensorMatcher({m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({m, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(residual_out);
    TensorMatcher({m, 4}).with_dtype<float>().with_device(dev).verify(post).verify(pre);
    TensorMatcher({m, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    TensorMatcher({5120}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    const int64_t rows = m.unwrap();
    // Hardware constraint: DeepGEMM's TMA reads 16-byte scale columns, 4 fp32 rows.
    const int64_t sf_col_stride = (rows + 3) / 4 * 4;
    if (block32_quant) {
      TensorMatcher({m, 5120}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(q);
      TensorMatcher({160, sf_col_stride}).with_dtype<float>().with_device(dev).verify(sf);
      for (const auto* ptr : {q.data_ptr(), sf.data_ptr()}) {
        CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "block-32 outputs must be 16-byte aligned";
      }
    }
    for (const auto* ptr :
         {slots.data_ptr(), residual.data_ptr(), weight.data_ptr(), residual_out.data_ptr(), output.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
    }
    const bf16_t* local_shared_ptr = check_local_shared(local_shared, m, dev);
    if (rows == 0) return;
    CHECK_HOST(Split == 1 || rows <= 65535) << "rows go in grid.y";
    MhcPostCombineNormDecodeParams params{};
    params.x = static_cast<const bf16_t*>(slots.data_ptr());
    params.residual = static_cast<const bf16_t*>(residual.data_ptr());
    params.weight = static_cast<const bf16_t*>(weight.data_ptr());
    params.residual_out = static_cast<bf16_t*>(residual_out.data_ptr());
    params.output = static_cast<bf16_t*>(output.data_ptr());
    params.post = static_cast<const float*>(post.data_ptr());
    params.comb = static_cast<const float*>(comb.data_ptr());
    params.pre = static_cast<const float*>(pre.data_ptr());
    params.q = block32_quant ? static_cast<uint8_t*>(q.data_ptr()) : nullptr;
    params.sf = block32_quant ? static_cast<uint8_t*>(sf.data_ptr()) : nullptr;
    params.rows = rows;
    params.eps = eps;
    params.sf_col_stride = sf_col_stride;
    params.slot_stride = rows * 5120;
    params.local_shared = local_shared_ptr;
    LaunchKernel launch(Split > 1 ? dim3(Split, rows) : dim3(rows), Threads, dev.unwrap());
    if (Split > 1) launch.enable_cluster(dim3(Split, 1, 1));
    launch.enable_pdl(true);
    if (block32_quant)
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, false, false, true, Slots>, params);
    else
      launch.launch(mhc_post_combine_norm_decode_kernel<Threads, Split, false, false, false, Slots>, params);
  }
};

struct MhcSlots8Params {
  const bf16_t *slots, *residual;
  bf16_t* out;
  const float *post, *comb;
  int64_t rows;
  const bf16_t* local_shared;  // [rows, 5120] added to the rounded slot sum, or null
};

inline constexpr int kMhcPeerSlots = 8;
// Arbitrary, untuned: the post has no cross-thread reduction, so any tiling writes the same bits.
inline constexpr int kMhcPostSlotsThreads = 320;
inline constexpr uint32_t kMhcSumSlotsThreads = 256;

/// The post alone (no next collapse) on the rank-ordered sum of 8 peer partials:
/// mhc_post_combine_norm_decode_kernel<..., Slots = 8>'s residual_out. One CTA per row.
template <int Threads>
__global__ __launch_bounds__(Threads) void mhc_post_slots8_kernel(const __grid_constant__ MhcSlots8Params p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;
  constexpr int kVPT = 640 / Threads;
  static_assert(kVPT * Threads == 640);
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x;

  PDLWaitPrimary<true>();
  float comb[16], post[4];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    comb[i] = __ldg(p.comb + row * 16 + i);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    post[i] = __ldg(p.post + row * 4 + i);

#pragma unroll
  for (int j = 0; j < kVPT; ++j) {
    const int vid = tid + j * Threads;
    V part[kMhcPeerSlots], residual[4];
#pragma unroll
    for (int s = 0; s < kMhcPeerSlots; ++s)
      ptx::ld_relaxed_16B(part[s], p.slots + (s * p.rows + row) * 5120, vid);
    V x = reduce_vec(part);
    if (p.local_shared != nullptr) x = add_local_shared(x, p.local_shared + row * 5120, vid);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      residual[r].load(p.residual + row * 20480 + r * 5120, vid);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      V updated;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto xx = cast<fp32x2_t>(x[k]);
        const auto r0 = cast<fp32x2_t>(residual[0][k]);
        const auto r1 = cast<fp32x2_t>(residual[1][k]);
        const auto r2 = cast<fp32x2_t>(residual[2][k]);
        const auto r3 = cast<fp32x2_t>(residual[3][k]);
        float a = __fmaf_rn(post[i], xx.x, __fmul_rn(comb[i], r0.x));
        float b = __fmaf_rn(post[i], xx.y, __fmul_rn(comb[i], r0.y));
        a = __fmaf_rn(comb[4 + i], r1.x, a);
        b = __fmaf_rn(comb[4 + i], r1.y, b);
        a = __fmaf_rn(comb[8 + i], r2.x, a);
        b = __fmaf_rn(comb[8 + i], r2.y, b);
        a = __fmaf_rn(comb[12 + i], r3.x, a);
        b = __fmaf_rn(comb[12 + i], r3.y, b);
        updated[k] = cast<bf16x2_t>(fp32x2_t{a, b});
      }
      updated.store(p.out + row * 20480 + i * 5120, vid);
    }
  }
}

/// The reduce half of the reduce-scatter alone: out = reduce_vec of the 8 slots.
template <uint32_t Threads>
__global__ __launch_bounds__(Threads) void mhc_sum_slots8_kernel(const __grid_constant__ MhcSlots8Params p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;
  PDLWaitPrimary<true>();
  const int64_t num_vecs = p.rows * 640;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vid < num_vecs; vid += stride) {
    V part[kMhcPeerSlots];
#pragma unroll
    for (int s = 0; s < kMhcPeerSlots; ++s)
      ptx::ld_relaxed_16B(part[s], p.slots + s * p.rows * 5120, vid);
    V x = reduce_vec(part);
    if (p.local_shared != nullptr) x = add_local_shared(x, p.local_shared, vid);
    x.store(p.out, vid);
  }
}

struct MhcSlots8 {
  /// The slots as [8, rows, 5120] bf16, contiguous and 16-byte aligned; returns rows.
  static int64_t check_slots(tvm::ffi::TensorView slots, host::SymbolicSize& m, host::SymbolicDevice& dev) {
    using namespace host;
    TensorMatcher({kMhcPeerSlots, m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(slots);
    CHECK_HOST(reinterpret_cast<uintptr_t>(slots.data_ptr()) % 16 == 0) << "slots must be 16-byte aligned";
    return m.unwrap();
  }

  /**
   * \brief residual_out = mhc_post(the rank-ordered sum of slots, residual, post, comb).
   * \param slots [8, rows, 5120] bf16, contiguous; slot s is rank s's partial.
   * \param residual [rows, 4, 5120] bf16.
   * \param post [rows, 4] fp32.
   * \param comb [rows, 4, 4] fp32.
   * \param residual_out [rows, 4, 5120] bf16.
   * \param local_shared [rows, 5120] bf16 or None, added to the rounded slot sum.
   */
  static void post(
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post_mix,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> local_shared) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    const int64_t rows = check_slots(slots, m, dev);
    TensorMatcher({m, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(residual_out);
    TensorMatcher({m, 4}).with_dtype<float>().with_device(dev).verify(post_mix);
    TensorMatcher({m, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    for (const auto* ptr : {residual.data_ptr(), residual_out.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
    }
    const bf16_t* local_shared_ptr = check_local_shared(local_shared, m, dev);
    if (rows == 0) return;
    const MhcSlots8Params params{
        static_cast<const bf16_t*>(slots.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<bf16_t*>(residual_out.data_ptr()),
        static_cast<const float*>(post_mix.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        rows,
        local_shared_ptr};
    LaunchKernel(dim3(rows), kMhcPostSlotsThreads, dev.unwrap())
        .enable_pdl(true)(mhc_post_slots8_kernel<kMhcPostSlotsThreads>, params);
  }

  /**
   * \brief out = the fp32 sum of the slots in slot order, rounded once to bf16.
   * \param slots [8, rows, 5120] bf16, contiguous.
   * \param out [rows, 5120] bf16.
   * \param local_shared [rows, 5120] bf16 or None, added to the rounded sum.
   */
  static void sum(
      tvm::ffi::TensorView slots, tvm::ffi::TensorView out, tvm::ffi::Optional<tvm::ffi::TensorView> local_shared) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    const int64_t rows = check_slots(slots, m, dev);
    TensorMatcher({m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(out);
    CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) << "BF16 pointers must be 16-byte aligned";
    const bf16_t* local_shared_ptr = check_local_shared(local_shared, m, dev);
    if (rows == 0) return;
    const MhcSlots8Params params{
        static_cast<const bf16_t*>(slots.data_ptr()),
        nullptr,
        static_cast<bf16_t*>(out.data_ptr()),
        nullptr,
        nullptr,
        rows,
        local_shared_ptr};
    const auto device = dev.unwrap();
    const auto num_vecs = static_cast<uint32_t>(rows * 640);
    const auto blocks =
        std::min(runtime::get_sm_count(device.device_id), div_ceil(num_vecs, kMhcSumSlotsThreads));
    LaunchKernel(blocks, kMhcSumSlotsThreads, device)
        .enable_pdl(true)(mhc_sum_slots8_kernel<kMhcSumSlotsThreads>, params);
  }
};
}  // namespace sglang
