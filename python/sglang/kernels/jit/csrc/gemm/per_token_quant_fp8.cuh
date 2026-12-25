// Dynamic per-token FP8 E4M3 quantization (CUDA / ROCm, fp16 / bf16 / fp32).
// Rows <= 128 KB run single-pass in registers (SM120 <= 4 KB uses two-pass warp);
// wider rows fall back to two-pass CTA with L1 carveout.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace device::per_token_quant {

inline constexpr uint32_t kTokensPerCTA = 8;
inline constexpr uint32_t kDefaultBlockSize = 256;
inline constexpr uint32_t kSM120TwoPassMaxRowBytes = 4096;
static_assert(kTokensPerCTA * kWarpThreads == kDefaultBlockSize);
#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH >= 1200 && SGL_CUDA_ARCH < 1300
inline constexpr bool kUseTwoPassNarrowWarp = true;
#else
inline constexpr bool kUseTwoPassNarrowWarp = false;
#endif

// __nv_bfloat162 / __half2 are not trivially copyable in CUDA, so std::bit_cast cannot be used.
template <typename To, typename From>
SGL_DEVICE To bit_cast(const From& src) {
  static_assert(sizeof(To) == sizeof(From));
  To dst;
  __builtin_memcpy(&dst, &src, sizeof(To));
  return dst;
}

template <typename T2>
SGL_DEVICE T2 zero_pair() {
  // __nv_bfloat162 / __half2 have uninitialized default constructors; materialize zero bits directly.
  if constexpr (sizeof(T2) == 4) {
    return bit_cast<T2>(uint32_t{0});
  } else {
    return T2{0.0f, 0.0f};
  }
}

template <typename T2>
SGL_DEVICE fp32x2_t unpack_to_fp32x2(T2 v) {
  if constexpr (std::is_same_v<T2, bf16x2_t>) {
    // BF16 shares FP32's sign and 8-bit exponent;
    // shift/mask matches cvt.f32.bf16 across all 65,536 encodings and avoids PRMT + 2x IMAD.
    const uint32_t bits = bit_cast<uint32_t>(v);
    return fp32x2_t{bit_cast<float>(bits << 16), bit_cast<float>(bits & 0xFFFF0000u)};
  } else {
    return cast<fp32x2_t>(v);
  }
}

// Pack 16-bit vectors in 64-bit words so 32-byte loads stay a single LDG.E.256 on Blackwell
// (nvcc splits uint32_t[8]).
template <typename T, uint32_t kVecSize>
struct VecStorage {
  using T2 = packed_t<T>;
  static constexpr bool kPackU64 = (sizeof(T2) == 4);
  static_assert(!kPackU64 || kVecSize % 4 == 0);
  static_assert(kPackU64 || std::is_same_v<T2, fp32x2_t>);
  using elem_t = std::conditional_t<kPackU64, uint64_t, T2>;
  using storage_t = AlignedVector<elem_t, kPackU64 ? kVecSize / 4 : kVecSize / 2>;

  SGL_DEVICE void load(const void* ptr, int64_t offset) {
    m_raw.load(ptr, offset);
  }

  SGL_DEVICE void zero() {
    m_raw.fill(elem_t{});
  }

  SGL_DEVICE T2 operator[](uint32_t j) const {
    if constexpr (kPackU64) {
      const uint64_t w = m_raw[j / 2];
      return bit_cast<T2>(static_cast<uint32_t>((j & 1) ? (w >> 32) : w));
    } else {
      return m_raw[j];
    }
  }

 private:
  storage_t m_raw;
};

template <typename T, uint32_t kVecSize>
SGL_DEVICE packed_t<T> vec_absmax(const VecStorage<T, kVecSize>& input_vec, packed_t<T> acc) {
  using T2 = packed_t<T>;
#pragma unroll
  for (uint32_t j = 0; j < kVecSize / 2; ++j) {
    const T2 v = input_vec[j];
    if constexpr (std::is_same_v<T2, fp32x2_t>) {
      acc.x = math::max(acc.x, math::abs(v.x));
      acc.y = math::max(acc.y, math::abs(v.y));
    } else if constexpr (std::is_same_v<T2, bf16x2_t>) {
      // Clear sign bits directly; __habs2 lowers to half-rate HFMA2 on bf16x2.
      acc = math::max(acc, bit_cast<T2>(bit_cast<uint32_t>(v) & 0x7FFF7FFFu));
    } else {
      acc = math::max(acc, math::abs(v));
    }
  }
  return acc;
}

template <typename T, uint32_t kVecSize>
SGL_DEVICE void
quantize_store_fp8(const VecStorage<T, kVecSize>& input_vec, float scale_inv, fp8_e4m3_t* output_ptr, int64_t offset) {
  constexpr uint32_t kPacks = kVecSize / 2;
  AlignedVector<fp8x2_e4m3_t, kPacks> output_vec;
#pragma unroll
  for (uint32_t j = 0; j < kPacks; ++j) {
    const auto v = math::mul_f32x2(unpack_to_fp32x2(input_vec[j]), fp32x2_t{scale_inv, scale_inv});
    output_vec[j] = fp8::pack_fp8(v.x, v.y);
  }
  output_vec.store(output_ptr, offset);
}

template <uint32_t kThreadsPerRow, uint32_t kRowsPerCTA, typename T2>
SGL_DEVICE float reduce_row_scale_inv(
    T2 max_pair, uint32_t row_in_cta, uint32_t tid, bool valid_row, float* __restrict__ output_s, uint32_t token_id) {
  static_assert(kThreadsPerRow % kWarpThreads == 0);
  constexpr uint32_t kWarpsPerRow = kThreadsPerRow / kWarpThreads;
  static_assert(kWarpsPerRow <= kWarpThreads);

  const auto v = unpack_to_fp32x2(max_pair);
  float max_val = warp::reduce_max(math::max(v.x, v.y));
  if constexpr (kWarpsPerRow > 1) {
    __shared__ float s_warp_max[kRowsPerCTA][kWarpsPerRow];
    const uint32_t lane_id = get_lane_id();
    if (lane_id == 0) s_warp_max[row_in_cta][tid / kWarpThreads] = max_val;
    __syncthreads();
    max_val = warp::reduce_max(lane_id < kWarpsPerRow ? s_warp_max[row_in_cta][lane_id] : 0.0f);
  }
  const float scale = max_val / math::FP8_E4M3_MAX;
  if (valid_row && tid == 0) output_s[token_id] = scale;
  return scale == 0.0f ? 0.0f : 1.0f / scale;
}

}  // namespace device::per_token_quant

// Single-pass register-cached (kMaxIters > 0) or two-pass (kMaxIters == 0) per-token FP8 quantization.
// 1-warp rows (kThreadsPerRow == 32) emit 0 barriers and 0 SMEM.
template <typename T, uint32_t kVecSize, uint32_t kThreadsPerRow, uint32_t kRowsPerCTA, uint32_t kMaxIters = 0>
__global__ void per_token_quant_fp8_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim,
    uint32_t num_tokens) {
  using namespace device;
  using namespace device::per_token_quant;
  static_assert(kVecSize % 2 == 0 && kThreadsPerRow % kWarpThreads == 0 && kThreadsPerRow * kRowsPerCTA <= 1024);
  static_assert(kMaxIters > 0 || kRowsPerCTA == 1 || kThreadsPerRow == kWarpThreads);

  const uint32_t row_in_cta = (kRowsPerCTA == 1) ? 0u : (threadIdx.x / kThreadsPerRow);
  const uint32_t tid = (kRowsPerCTA == 1) ? threadIdx.x : (threadIdx.x % kThreadsPerRow);
  const uint32_t token_id = (kRowsPerCTA == 1) ? blockIdx.x : (blockIdx.x * kRowsPerCTA + row_in_cta);
  const bool valid_row = (kRowsPerCTA == 1) || (token_id < num_tokens);

  if constexpr (kRowsPerCTA > 1 && kThreadsPerRow == kWarpThreads) {
    if (!valid_row) return;
  }

  const auto token_offset = static_cast<int64_t>(token_id) * hidden_dim;
  const auto token_input = input + token_offset;
  const auto token_output = output_q + token_offset;
  const uint32_t num_vecs = hidden_dim / kVecSize;

  if constexpr (kMaxIters > 0) {
    // On pre-Blackwell 1-row multi-iter tiers,
    // pre-zeroing OOB slots decouples load/absmax predicates so ptxas batches LDG.128 loads.
    constexpr bool kZeroFillOOB = !SGL_ARCH_BLACKWELL_OR_GREATER && kRowsPerCTA == 1 && kMaxIters >= 4;
    VecStorage<T, kVecSize> cache[kMaxIters];
#pragma unroll
    for (uint32_t c = 0; c < kMaxIters; ++c) {
      if constexpr (kZeroFillOOB) cache[c].zero();
      const uint32_t idx = tid + c * kThreadsPerRow;
      if (valid_row && idx < num_vecs) cache[c].load(token_input, idx);
    }

    auto max_pair = zero_pair<packed_t<T>>();
#pragma unroll
    for (uint32_t c = 0; c < kMaxIters; ++c) {
      if constexpr (kZeroFillOOB) {
        max_pair = vec_absmax(cache[c], max_pair);
      } else {
        const uint32_t idx = tid + c * kThreadsPerRow;
        if (valid_row && idx < num_vecs) max_pair = vec_absmax(cache[c], max_pair);
      }
    }

    const float scale_inv =
        reduce_row_scale_inv<kThreadsPerRow, kRowsPerCTA>(max_pair, row_in_cta, tid, valid_row, output_s, token_id);
#pragma unroll
    for (uint32_t c = 0; c < kMaxIters; ++c) {
      const uint32_t idx = tid + c * kThreadsPerRow;
      if (valid_row && idx < num_vecs) quantize_store_fp8(cache[c], scale_inv, token_output, idx);
    }
  } else {
    auto max_pair = zero_pair<packed_t<T>>();
    for (uint32_t i = tid; i < num_vecs; i += kThreadsPerRow) {
      VecStorage<T, kVecSize> input_vec;
      input_vec.load(token_input, i);
      max_pair = vec_absmax(input_vec, max_pair);
    }

    const float scale_inv =
        reduce_row_scale_inv<kThreadsPerRow, kRowsPerCTA>(max_pair, row_in_cta, tid, true, output_s, token_id);
    for (uint32_t i = tid; i < num_vecs; i += kThreadsPerRow) {
      VecStorage<T, kVecSize> input_vec;
      input_vec.load(token_input, i);
      quantize_store_fp8(input_vec, scale_inv, token_output, i);
    }
  }
}

template <typename T>
struct PerTokenQuantFP8Kernel {
  struct Args {
    DLDevice device;
    const T* input;
    fp8_e4m3_t* output_q;
    float* output_s;
    uint32_t hidden_dim;
    uint32_t num_tokens;

    uint64_t row_bytes() const {
      return static_cast<uint64_t>(hidden_dim) * sizeof(T);
    }
  };

  // Single-pass tier parameterized by (threads/row, rows/CTA, cached input bytes/thread).
  template <uint32_t kT, uint32_t kR, uint32_t kBytesPerThread>
  struct Tier {};

  template <uint32_t kT, uint32_t kR, typename Kernel>
  static void launch(Kernel kernel, const Args& a) {
    host::LaunchKernel(host::div_ceil(a.num_tokens, kR), kT * kR, a.device)(
        kernel, a.input, a.output_q, a.output_s, a.hidden_dim, a.num_tokens);
  }

  template <uint32_t kVecSize, uint32_t kT, uint32_t kR, uint32_t kBytesPerThread>
  static bool try_tier(Tier<kT, kR, kBytesPerThread>, const Args& a) {
    constexpr uint32_t kVecBytes = kVecSize * sizeof(T);
    static_assert(kBytesPerThread % kVecBytes == 0);
    if (a.row_bytes() > uint64_t{kT} * kBytesPerThread) return false;
    constexpr uint32_t kMaxIters = kBytesPerThread / kVecBytes;
    launch<kT, kR>(per_token_quant_fp8_kernel<T, kVecSize, kT, kR, kMaxIters>, a);
    return true;
  }

  template <uint32_t kVecSize, typename... Tiers>
  static bool launch_tiers(const Args& a) {
    return (try_tier<kVecSize>(Tiers{}, a) || ...);
  }

  template <uint32_t kVecSize>
  static void launch_vec(const Args& a) {
    using namespace host;
    using namespace device::per_token_quant;
    constexpr uint32_t kVecBytes = kVecSize * sizeof(T);
    static_assert(kVecBytes == 8 || kVecBytes == 16 || kVecBytes == 32);

    // Multi-row tiers for large batches: zero barriers on 32T x 8 rows.
    if (a.num_tokens >= runtime::get_sm_count(a.device.device_id) * 2 * kTokensPerCTA) {
      if constexpr (kUseTwoPassNarrowWarp) {
        // SM120 (GDDR7): rows <= 4 KB stay L2-resident across both passes,
        // avoiding L1-knee writeback contention in steady-state cold-L2 workloads.
        if (a.row_bytes() <= kSM120TwoPassMaxRowBytes) {
          launch<device::kWarpThreads, kTokensPerCTA>(
              per_token_quant_fp8_kernel<T, kVecSize, device::kWarpThreads, kTokensPerCTA>, a);
          return;
        }
        if constexpr (kVecBytes == 32) {
          if (launch_tiers<kVecSize, Tier<128, 2, 64>>(a)) return;
        }
      } else if constexpr (kVecBytes == 32) {
        if (launch_tiers<
                kVecSize,
                Tier<32, 8, 32>,
                Tier<32, 8, 64>,
                Tier<32, 8, 96>,
                Tier<32, 8, 128>,
                Tier<128, 2, 64>>(a)) {
          return;
        }
      } else if constexpr (kVecBytes == 16) {
        if (launch_tiers<kVecSize, Tier<32, 8, 32>, Tier<32, 8, 64>, Tier<32, 8, 96>, Tier<64, 4, 64>>(a)) return;
      } else {
        if (launch_tiers<kVecSize, Tier<32, 8, 64>, Tier<64, 4, 64>>(a)) return;
      }
    }

    // 1-row/CTA single-pass tiers: 64 B/thread up to 64 KB, 128 B/thread up to 128 KB.
    if constexpr (kVecBytes == 16) {
      if (launch_tiers<kVecSize, Tier<256, 1, 16>>(a)) return;
    }
    if (launch_tiers<kVecSize, Tier<256, 1, 32>, Tier<256, 1, 64>, Tier<512, 1, 64>, Tier<1024, 1, 64>>(a)) return;
    if constexpr (kVecBytes >= 16) {
      if (launch_tiers<kVecSize, Tier<1024, 1, 128>>(a)) return;
    }

    static constexpr auto kFallback = per_token_quant_fp8_kernel<T, kVecSize, kDefaultBlockSize, 1>;
    runtime::init_per_device(a.device, [] { runtime::set_prefer_l1_carveout(kFallback, kDefaultBlockSize); });
    launch<kDefaultBlockSize, 1>(kFallback, a);
  }

  template <uint32_t kVecSize>
  static bool try_vec(const Args& a) {
    constexpr uint32_t kInAlign = kVecSize * sizeof(T);
    if (a.hidden_dim % kVecSize != 0 || reinterpret_cast<std::uintptr_t>(a.input) % kInAlign != 0 ||
        reinterpret_cast<std::uintptr_t>(a.output_q) % kVecSize != 0) {
      return false;
    }
    launch_vec<kVecSize>(a);
    return true;
  }

  static void run(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto MOutput = SymbolicSize{"output_num_tokens"};
    auto K = SymbolicSize{"hidden_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M, K})  //
        .with_dtype<T>()
        .with_device(device)
        .ensure_alignment(4 * sizeof(T))
        .verify(input);
    TensorMatcher({MOutput, K})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(output_q);
    TensorMatcher({MOutput, 1})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(output_s);

    CHECK_HOST(M.unwrap() > 0) << "per_token_quant_fp8: num_tokens must be positive";
    CHECK_HOST(MOutput.unwrap() >= M.unwrap())
        << "per_token_quant_fp8: output buffers must have at least " << M.unwrap() << " rows, got " << MOutput.unwrap();
    CHECK_HOST(K.unwrap() > 0 && K.unwrap() % 4 == 0)
        << "per_token_quant_fp8: hidden_dim must be positive and divisible by 4, got " << K.unwrap();
    CHECK_HOST(M.unwrap() <= UINT32_MAX && K.unwrap() <= UINT32_MAX)
        << "per_token_quant_fp8: dimensions exceed uint32 indexing";

    const Args args{
        .device = device.unwrap(),
        .input = static_cast<const T*>(input.data_ptr()),
        .output_q = static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        .output_s = static_cast<float*>(output_s.data_ptr()),
        .hidden_dim = static_cast<uint32_t>(K.unwrap()),
        .num_tokens = static_cast<uint32_t>(M.unwrap()),
    };

    if constexpr (device::kMaxVecBytes == 32) {
      if (try_vec<32 / sizeof(T)>(args)) return;
    }
    if constexpr (16 / sizeof(T) > 4) {
      if (try_vec<16 / sizeof(T)>(args)) return;
    }
    launch_vec<4>(args);
  }
};

/** \brief Validate and launch dynamic per-token FP8 E4M3 quantization. */
template <typename T>
void per_token_quant_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  PerTokenQuantFP8Kernel<T>::run(input, output_q, output_s);
}

}  // namespace sglang
