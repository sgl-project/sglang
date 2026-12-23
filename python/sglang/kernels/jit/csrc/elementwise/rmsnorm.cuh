#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {

// Python passes the enumerator name as the template argument (`using enum` below)
enum class RMSNormMode {
  PLAIN,            // out = norm(x) * w
  FUSED_ADD,        // res = T(x + res); x = norm(res) * w
  QUANT,            // out8 = fp8(norm(x) * w / scale)
  FUSED_ADD_QUANT,  // both
};
using enum RMSNormMode;

// One row per `kThreadsPerRow` threads (whole warps, or a power-of-two slice of one warp for short
// rows), `kRowsPerCTA` rows per CTA, `kVecBytes` per access. The thread tile may over-cover the row;
// `in_bound` idles the surplus vectors.
template <typename T_, int64_t kDim_, uint32_t kVecBytes_, uint32_t kThreadsPerRow_, uint32_t kRowsPerCTA_>
struct RMSNormTile {
  using T = T_;
  static constexpr int64_t kDim = kDim_;
  static constexpr uint32_t kVecBytes = kVecBytes_;
  static constexpr uint32_t kVecElems = kVecBytes / sizeof(T);
  static constexpr uint32_t kPacks = kVecElems / 2;
  static_assert(kVecBytes == 16 || kVecBytes == 32);
  static_assert(kDim % kVecElems == 0, "hidden size must be a whole number of vectors");
  static constexpr uint32_t kNumVecs = kDim / kVecElems;

  static constexpr uint32_t kThreadsPerRow = kThreadsPerRow_;
  static_assert(
      kThreadsPerRow % device::kWarpThreads == 0 ||
          (device::kWarpThreads % kThreadsPerRow == 0 && host::is_pow2(kThreadsPerRow)),
      "a row takes whole warps or a power-of-two slice of one warp");
  static constexpr uint32_t kWarpsPerRow = host::div_ceil(kThreadsPerRow, device::kWarpThreads);
  static constexpr uint32_t kRowsPerCTA = kRowsPerCTA_;
  static constexpr uint32_t kNumThreads = kThreadsPerRow * kRowsPerCTA;
  static_assert(kNumThreads % device::kWarpThreads == 0 && kNumThreads <= 1024, "whole warps per CTA");

  static constexpr uint32_t kVecsPerThread = host::div_ceil(kNumVecs, kThreadsPerRow);
  static constexpr bool kAligned = (kVecsPerThread * kThreadsPerRow == kNumVecs);
  static_assert(kVecsPerThread <= 16, "too many vectors per thread; use more threads per row");

  SGL_DEVICE static constexpr bool in_bound(uint32_t i, uint32_t tid) {
    if constexpr (kAligned) return true;
    // only the last step can be partial
    if constexpr ((kVecsPerThread - 1) * kThreadsPerRow <= kNumVecs) {
      if (i + 1 < kVecsPerThread) return true;
    }
    return i * kThreadsPerRow + tid < kNumVecs;
  }
};

struct RMSNormParams {
  const void* __restrict__ input;
  const void* __restrict__ weight;
  void* __restrict__ output;          // PLAIN / QUANT only; the fused modes rewrite `input`
  void* __restrict__ residual;        // fused modes: residual in, x + residual out
  const float* __restrict__ scale;    // quant modes: per-tensor fp8 scale, device scalar
  const void* __restrict__ addend;    // kAddend: input = T(input + addend) before the residual add
  fp8_e4m3_t* __restrict__ g128_out;  // kG128: 1x128 fp8 of the bf16 norm output
  uint8_t* __restrict__ g128_scales;  // kG128: UE8M0 bytes, int32-packed column-major [T, D / 512]
  int64_t input_stride;
  int64_t output_stride;
  int64_t residual_stride;
  int64_t addend_stride;
  int64_t g128_stride;
  uint32_t g128_col_bytes;
  uint32_t num_tokens;
  float eps;
};

// One row tile per CTA. The row stays in registers between its two uses, the weight slice is loaded
// before `griddepcontrol.wait`, and rows spanning several warps reduce through shared memory with one
// barrier. Rows past `num_tokens` (the last packed CTA's surplus) load zeros, store nothing and still
// join the barrier.
// kG128 also writes DeepGEMM's 1x128 FP8 quant of the bf16 output (UE8M0 scales packed four to an
// int32, column-major, TMA-aligned), bit-identical to per_token_group_quant's packed16 path on it.
template <
    typename Tile,
    RMSNormMode kMode,
    bool kCastXBeforeOutMul,
    bool kUsePDL,
    bool kAddend,
    bool kG128,
    bool kMxfp8G32 = false,
    bool kSkipBf16Out = false>
__global__ __launch_bounds__(Tile::kNumThreads) void rmsnorm_kernel(const RMSNormParams __grid_constant__ params) {
  using namespace device;
  using T = typename Tile::T;
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, Tile::kPacks>;
  constexpr uint32_t kPacks = Tile::kPacks;
  constexpr uint32_t kVecsPerThread = Tile::kVecsPerThread;
  constexpr uint32_t kThreadsPerRow = Tile::kThreadsPerRow;
  constexpr uint32_t kWarpsPerRow = Tile::kWarpsPerRow;
  constexpr bool kFusedAdd = (kMode == RMSNormMode::FUSED_ADD || kMode == RMSNormMode::FUSED_ADD_QUANT);
  constexpr bool kQuant = (kMode == RMSNormMode::QUANT || kMode == RMSNormMode::FUSED_ADD_QUANT);
  constexpr float kInvDim = 1.0f / static_cast<float>(Tile::kDim);
  // `fma.rn.f32.bf16` is a Blackwell instruction; elsewhere it is a convert pair plus an FMA
  constexpr bool kMixedFMA = std::is_same_v<T, bf16_t> && SGL_ARCH_BLACKWELL_OR_GREATER;
  static_assert(sizeof(T) == 2, "fp16 / bf16 only");
  static_assert(!kAddend || kFusedAdd, "the addend joins the residual add");
  static_assert(!(kG128 && kMxfp8G32), "choose at most one block-scaled epilogue");
  static_assert(!kG128 || (!kQuant && std::is_same_v<T, bf16_t>), "the 1x128 quant reads the bf16 output");
  static_assert(!kMxfp8G32 || (!kQuant && std::is_same_v<T, bf16_t>), "the 1x32 mxfp8 quant reads the bf16 output");
  static_assert(!kSkipBf16Out || kMxfp8G32, "kSkipBf16Out requires kMxfp8G32");
  constexpr uint32_t kG128Lanes = 128 / Tile::kVecElems;
  constexpr uint32_t kG32Lanes = 32 / Tile::kVecElems;
  static_assert(!kG128 || (kThreadsPerRow % kG128Lanes == 0 && Tile::kDim % 512 == 0), "whole 128-groups per lane run");
  static_assert(
      !kMxfp8G32 || (kThreadsPerRow % kG32Lanes == 0 && Tile::kDim % 128 == 0), "whole 32-groups per lane run");

  const auto tid = threadIdx.x % kThreadsPerRow;
  const auto row_in_cta = threadIdx.x / kThreadsPerRow;
  const auto warp_in_row = tid / kWarpThreads;
  const auto lane_id = tid % kWarpThreads;
  const auto row = blockIdx.x * Tile::kRowsPerCTA + row_in_cta;
  // with one row per CTA the grid is exactly num_tokens; only packed CTAs have surplus rows
  const bool valid = Tile::kRowsPerCTA == 1 || row < params.num_tokens;

  __shared__ float s_partial[Tile::kRowsPerCTA][kWarpsPerRow];

  vec_t weight[kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (Tile::in_bound(i, tid)) {
      weight[i].load(params.weight, i * kThreadsPerRow + tid);
    } else {
      weight[i].fill(T2{});
    }
  }
  [[maybe_unused]] float scale_inv = 1.0f;
  if constexpr (kQuant) {
    scale_inv = 1.0f / params.scale[0];
  }

  PDLWaitPrimary<kUsePDL>();

  const auto input_ptr = assume_global(pointer::offset<T>(params.input, row * params.input_stride));
  vec_t x[kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (valid && Tile::in_bound(i, tid)) {
      x[i].load(input_ptr, i * kThreadsPerRow + tid);
    } else {
      x[i].fill(T2{});
    }
  }

  if constexpr (kFusedAdd) {
    const auto residual_ptr = assume_global(pointer::offset<T>(params.residual, row * params.residual_stride));
    vec_t res[kVecsPerThread];
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
      if (valid && Tile::in_bound(i, tid)) {
        res[i].load(residual_ptr, i * kThreadsPerRow + tid);
      } else {
        res[i].fill(T2{});
      }
    }
    if constexpr (kAddend) {
      const auto addend_ptr = assume_global(pointer::offset<T>(params.addend, row * params.addend_stride));
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        vec_t a;
        if (valid && Tile::in_bound(i, tid)) {
          a.load(addend_ptr, i * kThreadsPerRow + tid);
        } else {
          a.fill(T2{});
        }
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          x[i][j] = ReductionTrait<ReductionOp::SUM, T2>::reduce(x[i][j], a[j]);
        }
      }
    }
    // the residual stream is 16-bit: the packed add rounds the exact sum once (the same value as
    // f32(x) + f32(res) rounded to T) and the rounded value is what gets normalized
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        x[i][j] = ReductionTrait<ReductionOp::SUM, T2>::reduce(x[i][j], res[i][j]);
      }
      if (valid && Tile::in_bound(i, tid)) {
        x[i].store(residual_ptr, i * kThreadsPerRow + tid);
      }
    }
  }

  // two accumulation chains; on Blackwell the mixed fma squares the 16-bit value without a convert
  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
        acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        acc0 = fmaf(v.x, v.x, acc0);
        acc1 = fmaf(v.y, v.y, acc1);
      }
    }
  }
  // rows shorter than a warp reduce over their own lane slice
  constexpr uint32_t kReduceLanes = std::min(kThreadsPerRow, kWarpThreads);
  float sum = warp::reduce_sum<kReduceLanes>(acc0 + acc1);
  if constexpr (kWarpsPerRow > 1) {
    if (lane_id == 0) s_partial[row_in_cta][warp_in_row] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarpsPerRow; ++w) {
      sum += s_partial[row_in_cta][w];
    }
  }
  const float r = math::rsqrt(sum * kInvDim + params.eps);

  // `factor` multiplies the normalized product: r for bf16 output, r / scale for fp8. x * w is
  // exact in fp32, so the product-then-scale form rounds once and needs no converts; the -0 addend
  // keeps the sign of a zero product. The HF form must round x * r to T before the weight multiply.
  const float factor = kQuant ? r * scale_inv : r;
  [[maybe_unused]] const float hf_post = kQuant ? scale_inv : 1.0f;
  const auto scaled = [&](uint32_t i, uint32_t j) -> fp32x2_t {
    if constexpr (kCastXBeforeOutMul) {
      auto v = cast<fp32x2_t>(x[i][j]);
      const auto w = cast<fp32x2_t>(weight[i][j]);
      v = cast<fp32x2_t>(cast<T2>(fp32x2_t{v.x * r, v.y * r}));
      return fp32x2_t{v.x * w.x * hf_post, v.y * w.y * hf_post};
    } else if constexpr (kMixedFMA) {
      const auto& e = unpack(x[i][j]);
      const auto& g = unpack(weight[i][j]);
      return fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * factor, math::fma_f32_bf16(e[1], g[1], -0.0f) * factor};
    } else {
      const auto v = cast<fp32x2_t>(x[i][j]);
      const auto w = cast<fp32x2_t>(weight[i][j]);
      return fp32x2_t{v.x * w.x * factor, v.y * w.y * factor};
    }
  };

  if constexpr (kQuant) {
    using out_vec_t = AlignedVector<fp8x2_e4m3_t, kPacks>;
    const auto output_ptr = assume_global(pointer::offset<fp8_e4m3_t>(params.output, row * params.output_stride));
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
      out_vec_t out;
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        out[j] = cast<fp8x2_e4m3_t>(scaled(i, j));
      }
      if (valid && Tile::in_bound(i, tid)) {
        out.store(output_ptr, i * kThreadsPerRow + tid);
      }
    }
  } else {
    const auto out_base = kFusedAdd ? const_cast<void*>(params.input) : params.output;
    const auto out_stride = kFusedAdd ? params.input_stride : params.output_stride;
    const auto output_ptr = assume_global(pointer::offset<T>(out_base, row * out_stride));
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
      vec_t out;
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        out[j] = cast<T2>(scaled(i, j));
      }
      if constexpr (!kSkipBf16Out) {
        if (valid && Tile::in_bound(i, tid)) {
          out.store(output_ptr, i * kThreadsPerRow + tid);
        }
      }
      if constexpr (kG128) {
        using deepseek_v4::fp8::cast_to_ue8m0;
        using deepseek_v4::fp8::inv_scale_ue8m0;
        T2 amax2 = math::abs(out[0]);
#pragma unroll
        for (uint32_t j = 1; j < kPacks; ++j) {
          amax2 = math::max(amax2, math::abs(out[j]));
        }
        const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kG128Lanes>(amax2));
        const float amax = math::max(math::max(amax2_f.x, amax2_f.y), 1e-10f);
        const auto exp = cast_to_ue8m0(amax * (1.0f / DTypeTrait<fp8_e4m3_t>::kFloatMax));
        const float quant_scale = inv_scale_ue8m0(exp);
        const auto scale2 = cast<T2>(fp32x2_t{quant_scale, quant_scale});
        AlignedVector<fp8x2_e4m3_t, kPacks> q;
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          q[j] = static_cast<fp8x2_e4m3_t>(__hmul2(out[j], scale2));
        }
        const uint32_t hvec = i * kThreadsPerRow + tid;
        if (valid && Tile::in_bound(i, tid)) {
          q.store(params.g128_out + row * params.g128_stride, hvec);
          if (hvec % kG128Lanes == 0) {
            const uint32_t g = hvec / kG128Lanes;
            params.g128_scales[(g / 4) * params.g128_col_bytes + row * 4 + g % 4] = static_cast<uint8_t>(exp);
          }
        }
      }
      if constexpr (kMxfp8G32) {
        constexpr uint32_t kColBlocks = Tile::kDim / 128;
        T2 amax2 = math::abs(out[0]);
#pragma unroll
        for (uint32_t j = 1; j < kPacks; ++j) {
          amax2 = math::max(amax2, math::abs(out[j]));
        }
        const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kG32Lanes>(amax2));
        const float amax = math::max(amax2_f.x, amax2_f.y);
        const float normalized = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(normalized);
        const uint32_t exponent = (bits >> 23) & 0xFFu;
        const uint32_t mantissa = bits & 0x7FFFFFu;
        const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
        const uint32_t sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
        const float quant_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
        AlignedVector<fp8x2_e4m3_t, kPacks> q;
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          const auto vf = cast<fp32x2_t>(out[j]);
          q[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
        }
        const uint32_t hvec = i * kThreadsPerRow + tid;
        constexpr uint32_t kPack4Lanes = 4u * kG32Lanes;
        constexpr bool kCanPack4 =
            kThreadsPerRow >= kPack4Lanes && (kThreadsPerRow % kPack4Lanes == 0) && (kWarpThreads % kPack4Lanes == 0);
        if constexpr (kCanPack4) {
          const uint32_t base_lane = lane_id & ~(kPack4Lanes - 1u);
          const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
          const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + kG32Lanes);
          const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 2u * kG32Lanes);
          const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 3u * kG32Lanes);
          if (valid && Tile::in_bound(i, tid)) {
            q.store(params.g128_out + static_cast<int64_t>(row) * params.g128_stride, hvec);
            if (hvec % kPack4Lanes == 0) {
              const uint64_t g = hvec / kG32Lanes;
              const uint64_t r = row;
              const uint64_t tile = (r >> 7) * kColBlocks + (g >> 2);
              const uint64_t word_off = (tile << 7) + ((r & 31ull) << 2) + ((r & 127ull) >> 5);
              reinterpret_cast<uint32_t*>(params.g128_scales)[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
            }
          }
        } else if (valid && Tile::in_bound(i, tid)) {
          q.store(params.g128_out + static_cast<int64_t>(row) * params.g128_stride, hvec);
          if (hvec % kG32Lanes == 0) {
            const uint64_t g = hvec / kG32Lanes;
            const uint64_t r = row;
            const uint64_t tile = (r >> 7) * kColBlocks + (g >> 2);
            const uint64_t off = (tile << 9) + ((r & 31ull) << 4) + (((r & 127ull) >> 5) << 2) + (g & 3ull);
            params.g128_scales[off] = static_cast<uint8_t>(sf);
          }
        }
      }
    }
    if constexpr (kMxfp8G32) {
      constexpr uint32_t kColBlocks = Tile::kDim / 128;
      device::fp8::zero_padded_mxfp8_scales(
          params.g128_scales,
          params.num_tokens,
          kColBlocks,
          static_cast<uint64_t>(blockIdx.x) * Tile::kNumThreads + threadIdx.x,
          static_cast<uint64_t>(gridDim.x) * Tile::kNumThreads);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// `kVecBytes`, `kThreadsPerRow` and `kRowsPerCTA` are the schedule chosen in Python
// (`sglang.kernels.ops.layernorm.norm`), one JIT module per schedule. The fused modes rewrite
// `input` in place and ignore `output`; `scale` is the fp32 device scalar of the quant modes.
template <
    typename T,
    int64_t kDim,
    RMSNormMode kMode,
    bool kCastXBeforeOutMul,
    bool kUsePDL,
    uint32_t kVecBytes,
    uint32_t kThreadsPerRow,
    uint32_t kRowsPerCTA,
    bool kAddend = false,
    bool kG128 = false,
    bool kMxfp8G32 = false,
    bool kSkipBf16Out = false>
struct RMSNormKernel {
  static constexpr bool kFusedAdd = (kMode == RMSNormMode::FUSED_ADD || kMode == RMSNormMode::FUSED_ADD_QUANT);
  static constexpr bool kQuant = (kMode == RMSNormMode::QUANT || kMode == RMSNormMode::FUSED_ADD_QUANT);
#ifdef USE_ROCM
  static_assert(!kQuant, "fp8 quant modes are CUDA-only");
#endif
  static_assert(kVecBytes <= device::kMaxVecBytes, "vector width exceeds this arch");
  using Tile = RMSNormTile<T, kDim, kVecBytes, kThreadsPerRow, kRowsPerCTA>;
  static constexpr auto kernel =
      rmsnorm_kernel<Tile, kMode, kCastXBeforeOutMul, kUsePDL, kAddend, kG128, kMxfp8G32, kSkipBf16Out>;

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> output,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::Optional<tvm::ffi::TensorView> scale,
      const float eps) {
    run_ext(input, weight, output, residual, scale, eps, {}, {}, {});
  }

  static void run_ext(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> output,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::Optional<tvm::ffi::TensorView> scale,
      const float eps,
      const tvm::ffi::Optional<tvm::ffi::TensorView> addend,
      const tvm::ffi::Optional<tvm::ffi::TensorView> g128_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> g128_scales) {
    using namespace host;
    constexpr int64_t D = kDim;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();

    // the 32 B accesses need the base pointers and the row strides aligned
    TensorMatcher({N, D})  // input
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(input);
    TensorMatcher({D})  // weight
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(weight);

    RMSNormParams params{};
    params.input = input.data_ptr();
    params.weight = weight.data_ptr();
    params.input_stride = input.stride(0);
    params.eps = eps;
    if constexpr (kQuant) {
      CHECK_HOST(output.has_value() && scale.has_value()) << "quant modes need `output` and `scale`";
      TensorMatcher({N, D})  // fp8 output
          .with_strides({-1, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes / 2)
          .verify(output.value());
      // Static FP8 loaders produce the per-tensor scale as either [1] or 0-D.
      const auto& scale_value = scale.value();
      CHECK_HOST(scale_value.numel() == 1 && is_type<fp32_t>(scale_value.dtype()))
          << "`scale` must hold a single fp32 element";
      CHECK_HOST(
          scale_value.device().device_type == input.device().device_type &&
          scale_value.device().device_id == input.device().device_id)
          << "`scale` must be on the same device as `input`";
      params.output = output.value().data_ptr();
      params.output_stride = output.value().stride(0);
      params.scale = static_cast<const float*>(scale_value.data_ptr());
    } else if constexpr (!kFusedAdd && !kSkipBf16Out) {
      CHECK_HOST(output.has_value()) << "rmsnorm needs `output`";
      TensorMatcher({N, D})  // output
          .with_strides({-1, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes)
          .verify(output.value());
      params.output = output.value().data_ptr();
      params.output_stride = output.value().stride(0);
    }
    if constexpr (kFusedAdd) {
      CHECK_HOST(residual.has_value()) << "fused modes need `residual`";
      TensorMatcher({N, D})  // residual
          .with_strides({-1, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes)
          .verify(residual.value());
      params.residual = residual.value().data_ptr();
      params.residual_stride = residual.value().stride(0);
    }

    if constexpr (kAddend) {
      CHECK_HOST(addend.has_value()) << "module built with an addend";
      TensorMatcher({N, D})  // addend
          .with_strides({-1, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes)
          .verify(addend.value());
      params.addend = addend.value().data_ptr();
      params.addend_stride = addend.value().stride(0);
    }
    if constexpr (kG128) {
      CHECK_HOST(g128_out.has_value() && g128_scales.has_value()) << "module built with the 1x128 quant";
      TensorMatcher({N, D})  // fp8 1x128 output
          .with_strides({-1, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes / 2)
          .verify(g128_out.value());
      const auto& sf = g128_scales.value();
      const int64_t padded_rows = (N.unwrap() + 3) / 4 * 4;
      CHECK_HOST(
          sf.dim() == 2 && sf.size(0) == N.unwrap() && sf.size(1) == D / 512 && sf.stride(0) == 1 &&
          sf.stride(1) == padded_rows && sf.dtype().code == kDLInt && sf.dtype().bits == 32)
          << "g128_scales must be the TMA-aligned column-major packed UE8M0 int32 [T, D / 512] view";
      params.g128_out = static_cast<fp8_e4m3_t*>(g128_out.value().data_ptr());
      params.g128_stride = g128_out.value().stride(0);
      params.g128_scales = static_cast<uint8_t*>(sf.data_ptr());
      params.g128_col_bytes = static_cast<uint32_t>(padded_rows * 4);
    } else if constexpr (kMxfp8G32) {
      CHECK_HOST(g128_out.has_value() && g128_scales.has_value()) << "module built with the 1x32 mxfp8 quant";
      TensorMatcher({N, D})
          .with_strides({-1, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes / 2)
          .verify(g128_out.value());
      const auto& sf = g128_scales.value();
      const int64_t padded_rows = (N.unwrap() + 127) / 128 * 128;
      CHECK_HOST(
          sf.dim() == 1 && sf.size(0) == padded_rows * (D / 32) && sf.dtype().code == kDLUInt && sf.dtype().bits == 8)
          << "mxfp8 scales must be 128x4 swizzled uint8 [ceil(T, 128) * (D / 32)]";
      params.g128_out = static_cast<fp8_e4m3_t*>(g128_out.value().data_ptr());
      params.g128_stride = g128_out.value().stride(0);
      params.g128_scales = static_cast<uint8_t*>(sf.data_ptr());
    }

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    params.num_tokens = num_tokens;
    const auto num_blocks = div_ceil(num_tokens, kRowsPerCTA);
    LaunchKernel(num_blocks, Tile::kNumThreads, device_sym.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

struct DualRMSNormMxfp8G32Params {
  const void* __restrict__ q_input;
  const void* __restrict__ q_weight;
  void* __restrict__ q_output;
  fp8_e4m3_t* __restrict__ q_fp8_out;
  uint8_t* __restrict__ q_scales;
  int64_t q_input_stride;
  int64_t q_output_stride;
  int64_t q_fp8_stride;
  float q_eps;
  const void* __restrict__ k_input;
  const void* __restrict__ k_weight;
  void* __restrict__ k_output;
  int64_t k_input_stride;
  int64_t k_output_stride;
  float k_eps;
  uint32_t num_tokens;
};

template <typename TileQ, typename TileK, bool kUsePDL, bool kQuantQ = true, bool kSkipQOut = false>
__global__ __launch_bounds__(
    TileQ::kNumThreads >= TileK::kNumThreads
        ? TileQ::kNumThreads
        : TileK::
              kNumThreads) void dual_rmsnorm_mxfp8_g32_kernel(const DualRMSNormMxfp8G32Params __grid_constant__ params) {
  using namespace device;
  using T = typename TileQ::T;
  using T2 = packed_t<T>;
  constexpr uint32_t kNumThreads = TileQ::kNumThreads >= TileK::kNumThreads ? TileQ::kNumThreads : TileK::kNumThreads;
  constexpr uint32_t kMaxWarps = TileQ::kWarpsPerRow >= TileK::kWarpsPerRow ? TileQ::kWarpsPerRow : TileK::kWarpsPerRow;
  constexpr bool kMixedFMA = std::is_same_v<T, bf16_t> && SGL_ARCH_BLACKWELL_OR_GREATER;
  __shared__ float s_partial[kMaxWarps];

  const uint32_t num_tokens = params.num_tokens;
  const bool is_q = blockIdx.x < num_tokens;
  const uint32_t row = is_q ? blockIdx.x : blockIdx.x - num_tokens;
  const uint32_t tid = threadIdx.x;

  if (is_q) {
    using vec_t = AlignedVector<T2, TileQ::kPacks>;
    constexpr uint32_t kPacks = TileQ::kPacks;
    constexpr uint32_t kVecsPerThread = TileQ::kVecsPerThread;
    constexpr uint32_t kThreads = TileQ::kThreadsPerRow;
    constexpr uint32_t kWarps = TileQ::kWarpsPerRow;
    constexpr uint32_t kG32Lanes = 32 / TileQ::kVecElems;
    constexpr uint32_t kColBlocks = TileQ::kDim / 128;
    constexpr float kInvDim = 1.0f / static_cast<float>(TileQ::kDim);
    if constexpr (kQuantQ) {
      static_assert(kThreads % kG32Lanes == 0 && TileQ::kDim % 128 == 0);
    }

    vec_t weight[kVecsPerThread];
    if (tid < kThreads) {
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        if (TileQ::in_bound(i, tid)) {
          weight[i].load(params.q_weight, i * kThreads + tid);
        } else {
          weight[i].fill(T2{});
        }
      }
    }
    PDLWaitPrimary<kUsePDL>();
    if (num_tokens <= 16) PDLTriggerSecondary<kUsePDL>();

    if (tid < kThreads) {
      const auto input_ptr = assume_global(pointer::offset<T>(params.q_input, row * params.q_input_stride));
      vec_t x[kVecsPerThread];
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        if (TileQ::in_bound(i, tid)) {
          x[i].load(input_ptr, i * kThreads + tid);
        } else {
          x[i].fill(T2{});
        }
      }
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          if constexpr (kMixedFMA) {
            const auto& e = unpack(x[i][j]);
            acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
            acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
          } else {
            const auto v = cast<fp32x2_t>(x[i][j]);
            acc0 = fmaf(v.x, v.x, acc0);
            acc1 = fmaf(v.y, v.y, acc1);
          }
        }
      }
      constexpr uint32_t kReduceLanes = std::min(kThreads, kWarpThreads);
      float sum = warp::reduce_sum<kReduceLanes>(acc0 + acc1);
      if constexpr (kWarps > 1) {
        if (tid % kWarpThreads == 0) s_partial[tid / kWarpThreads] = sum;
        __syncthreads();
        sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWarps; ++w)
          sum += s_partial[w];
      }
      const float r = math::rsqrt(sum * kInvDim + params.q_eps);
      const auto output_ptr = assume_global(pointer::offset<T>(params.q_output, row * params.q_output_stride));
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        vec_t out;
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          fp32x2_t sc;
          if constexpr (kMixedFMA) {
            const auto& e = unpack(x[i][j]);
            const auto& g = unpack(weight[i][j]);
            sc = fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * r, math::fma_f32_bf16(e[1], g[1], -0.0f) * r};
          } else {
            const auto v = cast<fp32x2_t>(x[i][j]);
            const auto w = cast<fp32x2_t>(weight[i][j]);
            sc = fp32x2_t{v.x * w.x * r, v.y * w.y * r};
          }
          out[j] = cast<T2>(sc);
        }
        const uint32_t hvec = i * kThreads + tid;
        if constexpr (!kSkipQOut) {
          if (TileQ::in_bound(i, tid)) out.store(output_ptr, hvec);
        }

        if constexpr (kQuantQ) {
          T2 amax2 = math::abs(out[0]);
#pragma unroll
          for (uint32_t j = 1; j < kPacks; ++j) {
            amax2 = math::max(amax2, math::abs(out[j]));
          }
          const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kG32Lanes>(amax2));
          const float amax = math::max(amax2_f.x, amax2_f.y);
          const float normalized = amax * (1.0f / 448.0f);
          const uint32_t bits = __float_as_uint(normalized);
          const uint32_t exponent = (bits >> 23) & 0xFFu;
          const uint32_t mantissa = bits & 0x7FFFFFu;
          const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
          const uint32_t sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
          const float quant_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
          AlignedVector<fp8x2_e4m3_t, kPacks> q;
#pragma unroll
          for (uint32_t j = 0; j < kPacks; ++j) {
            const auto vf = cast<fp32x2_t>(out[j]);
            q[j] = fp8x2_e4m3_t{fp32x2_t{vf.x * quant_scale, vf.y * quant_scale}};
          }
          constexpr uint32_t kPack4Lanes = 4u * kG32Lanes;
          constexpr bool kCanPack4 =
              kThreads >= kPack4Lanes && (kThreads % kPack4Lanes == 0) && (kWarpThreads % kPack4Lanes == 0);
          if constexpr (kCanPack4) {
            const uint32_t base_lane = (tid & 31u) & ~(kPack4Lanes - 1u);
            const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, base_lane);
            const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, base_lane + kG32Lanes);
            const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, base_lane + 2u * kG32Lanes);
            const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, base_lane + 3u * kG32Lanes);
            if (TileQ::in_bound(i, tid)) {
              q.store(params.q_fp8_out + static_cast<int64_t>(row) * params.q_fp8_stride, hvec);
              if (hvec % kPack4Lanes == 0) {
                const uint64_t g = hvec / kG32Lanes;
                const uint64_t r64 = row;
                const uint64_t tile = (r64 >> 7) * kColBlocks + (g >> 2);
                const uint64_t word_off = (tile << 7) + ((r64 & 31ull) << 2) + ((r64 & 127ull) >> 5);
                reinterpret_cast<uint32_t*>(params.q_scales)[word_off] = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
              }
            }
          } else if (TileQ::in_bound(i, tid)) {
            q.store(params.q_fp8_out + static_cast<int64_t>(row) * params.q_fp8_stride, hvec);
            if (hvec % kG32Lanes == 0) {
              const uint64_t g = hvec / kG32Lanes;
              const uint64_t r64 = row;
              const uint64_t tile = (r64 >> 7) * kColBlocks + (g >> 2);
              const uint64_t off = (tile << 9) + ((r64 & 31ull) << 4) + (((r64 & 127ull) >> 5) << 2) + (g & 3ull);
              params.q_scales[off] = static_cast<uint8_t>(sf);
            }
          }
        }
      }
    } else if constexpr (kWarps > 1) {
      __syncthreads();
    }
  } else {
    using vec_t = AlignedVector<T2, TileK::kPacks>;
    constexpr uint32_t kPacks = TileK::kPacks;
    constexpr uint32_t kVecsPerThread = TileK::kVecsPerThread;
    constexpr uint32_t kThreads = TileK::kThreadsPerRow;
    constexpr uint32_t kWarps = TileK::kWarpsPerRow;
    constexpr float kInvDim = 1.0f / static_cast<float>(TileK::kDim);

    vec_t weight[kVecsPerThread];
    if (tid < kThreads) {
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        if (TileK::in_bound(i, tid)) {
          weight[i].load(params.k_weight, i * kThreads + tid);
        } else {
          weight[i].fill(T2{});
        }
      }
    }
    PDLWaitPrimary<kUsePDL>();
    if (num_tokens <= 16) PDLTriggerSecondary<kUsePDL>();

    if (tid < kThreads) {
      const auto input_ptr = assume_global(pointer::offset<T>(params.k_input, row * params.k_input_stride));
      vec_t x[kVecsPerThread];
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        if (TileK::in_bound(i, tid)) {
          x[i].load(input_ptr, i * kThreads + tid);
        } else {
          x[i].fill(T2{});
        }
      }
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          if constexpr (kMixedFMA) {
            const auto& e = unpack(x[i][j]);
            acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
            acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
          } else {
            const auto v = cast<fp32x2_t>(x[i][j]);
            acc0 = fmaf(v.x, v.x, acc0);
            acc1 = fmaf(v.y, v.y, acc1);
          }
        }
      }
      constexpr uint32_t kReduceLanes = std::min(kThreads, kWarpThreads);
      float sum = warp::reduce_sum<kReduceLanes>(acc0 + acc1);
      if constexpr (kWarps > 1) {
        if (tid % kWarpThreads == 0) s_partial[tid / kWarpThreads] = sum;
        __syncthreads();
        sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWarps; ++w)
          sum += s_partial[w];
      }
      const float r = math::rsqrt(sum * kInvDim + params.k_eps);
      const auto output_ptr = assume_global(pointer::offset<T>(params.k_output, row * params.k_output_stride));
#pragma unroll
      for (uint32_t i = 0; i < kVecsPerThread; ++i) {
        vec_t out;
#pragma unroll
        for (uint32_t j = 0; j < kPacks; ++j) {
          fp32x2_t sc;
          if constexpr (kMixedFMA) {
            const auto& e = unpack(x[i][j]);
            const auto& g = unpack(weight[i][j]);
            sc = fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * r, math::fma_f32_bf16(e[1], g[1], -0.0f) * r};
          } else {
            const auto v = cast<fp32x2_t>(x[i][j]);
            const auto w = cast<fp32x2_t>(weight[i][j]);
            sc = fp32x2_t{v.x * w.x * r, v.y * w.y * r};
          }
          out[j] = cast<T2>(sc);
        }
        if (TileK::in_bound(i, tid)) out.store(output_ptr, i * kThreads + tid);
      }
    } else if constexpr (kWarps > 1) {
      __syncthreads();
    }
  }
  if constexpr (kQuantQ) {
    constexpr uint32_t kColBlocksQ = TileQ::kDim / 128;
    device::fp8::zero_padded_mxfp8_scales(
        params.q_scales,
        num_tokens,
        kColBlocksQ,
        (static_cast<uint64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kNumThreads + tid,
        static_cast<uint64_t>(gridDim.y) * gridDim.x * kNumThreads);
  }
  if (num_tokens > 16) PDLTriggerSecondary<kUsePDL>();
}

template <
    typename T,
    int64_t kDimQ,
    int64_t kDimK,
    bool kUsePDL,
    uint32_t kVecBytes,
    uint32_t kThreadsQ,
    uint32_t kThreadsK,
    bool kSkipQOut = false>
struct DualRMSNormMxfp8G32Kernel {
  using TileQ = RMSNormTile<T, kDimQ, kVecBytes, kThreadsQ, 1>;
  using TileK = RMSNormTile<T, kDimK, kVecBytes, kThreadsK, 1>;
  static constexpr uint32_t kNumThreads =
      TileQ::kNumThreads >= TileK::kNumThreads ? TileQ::kNumThreads : TileK::kNumThreads;

  static void
  run(const tvm::ffi::TensorView q_input,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> q_output,
      const tvm::ffi::TensorView q_fp8_out,
      const tvm::ffi::TensorView q_scales,
      const float q_eps,
      const tvm::ffi::TensorView k_input,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView k_output,
      const float k_eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    TensorMatcher({N, kDimQ})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(q_input);
    TensorMatcher({kDimQ}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes).verify(q_weight);
    void* q_out_ptr = nullptr;
    int64_t q_out_stride = 0;
    if constexpr (!kSkipQOut) {
      CHECK_HOST(q_output.has_value()) << "q_output required when kSkipQOut=false";
      TensorMatcher({N, kDimQ})
          .with_strides({-1, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(kVecBytes)
          .verify(q_output.value());
      q_out_ptr = q_output.value().data_ptr();
      q_out_stride = q_output.value().stride(0);
    }
    TensorMatcher({N, kDimQ})
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes / 2)
        .verify(q_fp8_out);
    TensorMatcher({N, kDimK})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(k_input);
    TensorMatcher({kDimK}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes).verify(k_weight);
    TensorMatcher({N, kDimK})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(k_output);
    const int64_t padded_rows = (N.unwrap() + 127) / 128 * 128;
    CHECK_HOST(
        q_scales.dim() == 1 && q_scales.size(0) == padded_rows * (kDimQ / 32) && q_scales.dtype().code == kDLUInt &&
        q_scales.dtype().bits == 8)
        << "q_scales must be 128x4 swizzled uint8 [ceil(T, 128) * (D / 32)]";

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    DualRMSNormMxfp8G32Params params{};
    params.q_input = q_input.data_ptr();
    params.q_weight = q_weight.data_ptr();
    params.q_output = q_out_ptr;
    params.q_fp8_out = static_cast<fp8_e4m3_t*>(q_fp8_out.data_ptr());
    params.q_scales = static_cast<uint8_t*>(q_scales.data_ptr());
    params.q_input_stride = q_input.stride(0);
    params.q_output_stride = q_out_stride;
    params.q_fp8_stride = q_fp8_out.stride(0);
    params.q_eps = q_eps;
    params.k_input = k_input.data_ptr();
    params.k_weight = k_weight.data_ptr();
    params.k_output = k_output.data_ptr();
    params.k_input_stride = k_input.stride(0);
    params.k_output_stride = k_output.stride(0);
    params.k_eps = k_eps;
    params.num_tokens = num_tokens;

    LaunchKernel(2 * num_tokens, kNumThreads, device_sym.unwrap())
        .enable_pdl(kUsePDL)(dual_rmsnorm_mxfp8_g32_kernel<TileQ, TileK, kUsePDL, true, kSkipQOut>, params);
  }
};

template <
    typename T,
    int64_t kDimQ,
    int64_t kDimK,
    bool kUsePDL,
    uint32_t kVecBytes,
    uint32_t kThreadsQ,
    uint32_t kThreadsK>
struct DualRMSNormKernel {
  using TileQ = RMSNormTile<T, kDimQ, kVecBytes, kThreadsQ, 1>;
  using TileK = RMSNormTile<T, kDimK, kVecBytes, kThreadsK, 1>;
  static constexpr uint32_t kNumThreads =
      TileQ::kNumThreads >= TileK::kNumThreads ? TileQ::kNumThreads : TileK::kNumThreads;

  static void
  run(const tvm::ffi::TensorView q_input,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView q_output,
      const float q_eps,
      const tvm::ffi::TensorView k_input,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView k_output,
      const float k_eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    TensorMatcher({N, kDimQ})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(q_input);
    TensorMatcher({kDimQ}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes).verify(q_weight);
    TensorMatcher({N, kDimQ})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(q_output);
    TensorMatcher({N, kDimK})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(k_input);
    TensorMatcher({kDimK}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes).verify(k_weight);
    TensorMatcher({N, kDimK})
        .with_strides({-1, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(k_output);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    DualRMSNormMxfp8G32Params params{};
    params.q_input = q_input.data_ptr();
    params.q_weight = q_weight.data_ptr();
    params.q_output = q_output.data_ptr();
    params.q_input_stride = q_input.stride(0);
    params.q_output_stride = q_output.stride(0);
    params.q_eps = q_eps;
    params.k_input = k_input.data_ptr();
    params.k_weight = k_weight.data_ptr();
    params.k_output = k_output.data_ptr();
    params.k_input_stride = k_input.stride(0);
    params.k_output_stride = k_output.stride(0);
    params.k_eps = k_eps;
    params.num_tokens = num_tokens;

    LaunchKernel(2 * num_tokens, kNumThreads, device_sym.unwrap())
        .enable_pdl(kUsePDL)(dual_rmsnorm_mxfp8_g32_kernel<TileQ, TileK, kUsePDL, false>, params);
  }
};

struct RMSNormMegaG32Params {
  void* __restrict__ input;  // in: x, out: bf16 normed
  const void* __restrict__ weight;
  void* __restrict__ residual;        // in/out: residual = T(x + residual)
  fp8_e4m3_t* __restrict__ buf_x;     // [P, D]
  uint32_t* __restrict__ buf_x_sf;    // [P, D / 128] packed UE8M0 words
  int32_t* __restrict__ shared_x_sf;  // optional swizzled shared_l1_acts_sf
  int64_t input_stride;
  int64_t residual_stride;
  uint64_t buf_x_sf_stride_words;
  uint64_t shared_x_sf_col_stride;
  uint32_t num_tokens;
  uint32_t shared_block_m;
  float eps;
};

// Fused add + RMSNorm + MegaMoE group-32 FP8/UE8M0 pre-dispatch quantization.
// Uses the exact RMSNormTile schedule as fused_add_rmsnorm and the exact UE8M0
// quantization math of sigmoid_topk_mega_pre_dispatch.cuh::quantize_row so both
// the BF16 normed output and MegaMoE buffers are bit-identical to the unfused pair.
template <typename Tile, bool kUsePDL>
__global__ __launch_bounds__(Tile::kNumThreads) void fused_add_rmsnorm_mega_g32_kernel(
    const RMSNormMegaG32Params __grid_constant__ params) {
  using namespace device;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::inv_scale_ue8m0;
  using deepseek_v4::fp8::pack_fp8;
  using T = typename Tile::T;
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, Tile::kPacks>;
  static_assert(std::is_same_v<T, bf16_t>, "MegaMoE group-32 pre-quant requires bf16");
  constexpr uint32_t kPacks = Tile::kPacks;
  constexpr uint32_t kVecsPerThread = Tile::kVecsPerThread;
  constexpr uint32_t kThreadsPerRow = Tile::kThreadsPerRow;
  constexpr uint32_t kWarpsPerRow = Tile::kWarpsPerRow;
  constexpr uint32_t kG32Lanes = 32 / Tile::kVecElems;
  constexpr uint32_t kPack4Lanes = 4u * kG32Lanes;
  constexpr float kInvDim = 1.0f / static_cast<float>(Tile::kDim);
  constexpr bool kMixedFMA = SGL_ARCH_BLACKWELL_OR_GREATER;
  static_assert(
      Tile::kDim % 128 == 0 && kThreadsPerRow % kPack4Lanes == 0 && kWarpThreads % kPack4Lanes == 0,
      "MegaMoE group-32 pre-quant requires whole 4-group warp lanes");

  const uint32_t tid = threadIdx.x % kThreadsPerRow;
  const uint32_t row_in_cta = threadIdx.x / kThreadsPerRow;
  const uint32_t warp_in_row = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const uint32_t row = blockIdx.x * Tile::kRowsPerCTA + row_in_cta;
  const bool valid = Tile::kRowsPerCTA == 1 || row < params.num_tokens;

  __shared__ float s_partial[Tile::kRowsPerCTA][kWarpsPerRow];

  vec_t weight[kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (Tile::in_bound(i, tid)) {
      weight[i].load(params.weight, i * kThreadsPerRow + tid);
    } else {
      weight[i].fill(T2{});
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const auto input_ptr =
      assume_global(pointer::offset<T>(params.input, static_cast<int64_t>(row) * params.input_stride));
  const auto residual_ptr =
      assume_global(pointer::offset<T>(params.residual, static_cast<int64_t>(row) * params.residual_stride));

  vec_t x[kVecsPerThread];
  vec_t res[kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (valid && Tile::in_bound(i, tid)) {
      x[i].load(input_ptr, i * kThreadsPerRow + tid);
      res[i].load(residual_ptr, i * kThreadsPerRow + tid);
    } else {
      x[i].fill(T2{});
      res[i].fill(T2{});
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      x[i][j] = ReductionTrait<ReductionOp::SUM, T2>::reduce(x[i][j], res[i][j]);
    }
    if (valid && Tile::in_bound(i, tid)) {
      x[i].store(residual_ptr, i * kThreadsPerRow + tid);
    }
  }

  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
        acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        acc0 = fmaf(v.x, v.x, acc0);
        acc1 = fmaf(v.y, v.y, acc1);
      }
    }
  }
  constexpr uint32_t kReduceLanes = std::min(kThreadsPerRow, kWarpThreads);
  float sum = warp::reduce_sum<kReduceLanes>(acc0 + acc1);
  if constexpr (kWarpsPerRow > 1) {
    if (lane_id == 0) s_partial[row_in_cta][warp_in_row] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarpsPerRow; ++w) {
      sum += s_partial[row_in_cta][w];
    }
  }
  const float r = math::rsqrt(sum * kInvDim + params.eps);

  static_assert(
      kThreadsPerRow >= 32u && kThreadsPerRow % 32u == 0u,
      "fused_add_rmsnorm_mega_g32_kernel requires whole-warp rows");
  const uint32_t phys_lane = static_cast<uint32_t>(threadIdx.x) & 31u;
  const uint32_t base_lane = phys_lane & ~(kPack4Lanes - 1u);
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    vec_t out;
    float vals[Tile::kVecElems];
    float local_max = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      fp32x2_t sc;
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        const auto& g = unpack(weight[i][j]);
        sc = fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * r, math::fma_f32_bf16(e[1], g[1], -0.0f) * r};
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        const auto w = cast<fp32x2_t>(weight[i][j]);
        sc = fp32x2_t{v.x * w.x * r, v.y * w.y * r};
      }
      out[j] = cast<T2>(sc);
      const auto [v0, v1] = cast<fp32x2_t>(out[j]);
      vals[2 * j + 0] = v0;
      vals[2 * j + 1] = v1;
      local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
    }
    const uint32_t hvec = i * kThreadsPerRow + tid;
    if (valid && Tile::in_bound(i, tid)) {
      out.store(input_ptr, hvec);
    }

    if constexpr (kG32Lanes > 1) {
      local_max = warp::reduce_max<kG32Lanes>(local_max);
    }
    const float absmax = fmaxf(local_max, 1e-10f);
    const float raw_scale = absmax / math::FP8_E4M3_MAX;
    const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
    const float inv_scale = inv_scale_ue8m0(ue8m0_exp);

    AlignedVector<fp8x2_e4m3_t, kPacks> q_vec;
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      q_vec[j] = pack_fp8(vals[2 * j + 0] * inv_scale, vals[2 * j + 1] * inv_scale);
    }
    const uint32_t sf0 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane);
    const uint32_t sf1 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + kG32Lanes);
    const uint32_t sf2 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 2u * kG32Lanes);
    const uint32_t sf3 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 3u * kG32Lanes);
    if (valid && Tile::in_bound(i, tid)) {
      q_vec.store(params.buf_x + static_cast<uint64_t>(row) * Tile::kDim, hvec);
      if (hvec % kPack4Lanes == 0u) {
        const uint32_t g4 = hvec / kPack4Lanes;
        const uint32_t packed_sf = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        params.buf_x_sf[static_cast<uint64_t>(row) * params.buf_x_sf_stride_words + g4] = packed_sf;
        if (params.shared_x_sf != nullptr) {
          const uint32_t m = row % params.shared_block_m;
          const uint32_t shared_row = row / params.shared_block_m * ((params.shared_block_m + 127u) / 128u * 128u) +
                                      m / 128u * 128u + m % 32u * 4u + m % 128u / 32u;
          const uint64_t off = shared_row + static_cast<uint64_t>(g4) * params.shared_x_sf_col_stride;
          params.shared_x_sf[off] = static_cast<int32_t>(packed_sf);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kDim, bool kUsePDL, uint32_t kVecBytes, uint32_t kThreadsPerRow, uint32_t kRowsPerCTA>
struct FusedAddRMSNormMegaG32Kernel {
  using Tile = RMSNormTile<bf16_t, kDim, kVecBytes, kThreadsPerRow, kRowsPerCTA>;

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView buf_x,
      const tvm::ffi::TensorView buf_x_sf,
      const tvm::ffi::Optional<tvm::ffi::TensorView> shared_x_sf,
      int64_t shared_block_m,
      const float eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"padded_max"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    TensorMatcher({N, kDim})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(input);
    TensorMatcher({N, kDim})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes)
        .verify(residual);
    TensorMatcher({kDim}).with_dtype<bf16_t>().with_device(device_sym).ensure_alignment(kVecBytes).verify(weight);
    TensorMatcher({P, kDim})
        .with_dtype<int8_t, fp8_e4m3_t>()
        .with_device(device_sym)
        .ensure_alignment(kVecBytes / 2)
        .verify(buf_x);
    TensorMatcher({P, kDim / 128}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_sym).verify(buf_x_sf);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto padded_max = static_cast<uint32_t>(P.unwrap());
    CHECK_HOST(num_tokens <= padded_max) << "num_tokens exceeds MegaMoE buffer padded_max";
    if (num_tokens == 0) return;

    int32_t* shared_sf_ptr = nullptr;
    uint64_t shared_sf_stride = 0;
    if (shared_x_sf.has_value()) {
      CHECK_HOST(shared_block_m > 0) << "shared_block_m must be positive";
      auto S = SymbolicSize{"shared_sf_rows"};
      const auto& sf = shared_x_sf.value();
      TensorMatcher({S, kDim / 128}).with_strides({1, -1}).with_dtype<int32_t>().with_device(device_sym).verify(sf);
      const auto req_rows = (num_tokens + shared_block_m - 1) / shared_block_m * ((shared_block_m + 127) / 128 * 128);
      CHECK_HOST(S.unwrap() >= req_rows) << "shared_x_sf buffer too small for shared_block_m";
      CHECK_HOST(sf.stride(1) >= S.unwrap()) << "shared_x_sf columns must not overlap";
      shared_sf_ptr = static_cast<int32_t*>(sf.data_ptr());
      shared_sf_stride = static_cast<uint64_t>(sf.stride(1));
    }

    RMSNormMegaG32Params params{};
    params.input = input.data_ptr();
    params.weight = weight.data_ptr();
    params.residual = residual.data_ptr();
    params.buf_x = static_cast<fp8_e4m3_t*>(buf_x.data_ptr());
    params.buf_x_sf = static_cast<uint32_t*>(buf_x_sf.data_ptr());
    params.shared_x_sf = shared_sf_ptr;
    params.input_stride = input.stride(0);
    params.residual_stride = residual.stride(0);
    params.buf_x_sf_stride_words = static_cast<uint64_t>(buf_x_sf.stride(0));
    params.shared_x_sf_col_stride = shared_sf_stride;
    params.num_tokens = num_tokens;
    params.shared_block_m = static_cast<uint32_t>(shared_block_m);
    params.eps = eps;

    const auto num_blocks = div_ceil(num_tokens, kRowsPerCTA);
    LaunchKernel(num_blocks, Tile::kNumThreads, device_sym.unwrap())
        .enable_pdl(kUsePDL)(fused_add_rmsnorm_mega_g32_kernel<Tile, kUsePDL>, params);
  }
};

}  // namespace sglang
