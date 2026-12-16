// V4.1 MXFP4 layout-v4 row368 stores on gfx950: 448 E2M1 NoPE (UE8M0 per 32)
// at bytes 0..237, reserved 238..239 untouched, BF16 RoPE at 240..367.
//
// The SWA store keeps a fixed RMS association (pair sum, 32-lane XOR
// butterfly, eight-partial butterfly) and rotates FP32 normalized K before
// one BF16 rounding; query RoPE rounds the sine product before the cosine FMA.
// FP contraction is disabled so no unintended FMA changes a quantization tie.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>
#include <limits>

namespace sglang {

namespace dsv41_mxfp4 {

constexpr int kWidth = 512;
constexpr int kRowBytes = 368;
constexpr int kScaleOffset = 224;
constexpr int kRopeOffset = 240;

// UE8M0 code of ceil(log2(amax / 6)). An all-zero block, or one whose scale
// would be below 2^-30 (code 97), stores code 127 and zero values.
constexpr int kFlushScale = 127;
// A row with a non-finite value or a block scale above 2^30 (code 157) is
// stored as all zeros: payload 0, every scale 127 and RoPE 0. A NaN or Inf
// NoPE value always gives its block a code above 157.
constexpr int kMaxScale = 157;

__device__ inline int scale_code(uint32_t maximum) {
  return static_cast<int>((maximum >> 23) & 255) - 2 + static_cast<int>((maximum & 0x7fffffu) > 0x400000u);
}

__device__ inline uint8_t scale_from_max(uint32_t maximum) {
  const int scale = scale_code(maximum);
  return static_cast<uint8_t>(scale < 97 || scale > kMaxScale ? kFlushScale : scale);
}

__device__ inline bool bf16_nonfinite(uint16_t bits) {
  return (bits & 0x7fffu) >= 0x7f80u;
}

__device__ inline bool is_flushed(uint32_t maximum) {
  return scale_code(maximum) < 97;
}

// RMSNorm bounds |x| * rsqrt(mean(x^2) + eps) by sqrt(512) < 23, so with a
// finite sum of squares, a factor of at most 2^40 and |w| below 2^27 every
// normalized value is below 23 * 2^27 < 6 * 2^30: no block scale exceeds 2^30
// and, with cos/sin in [-1, 1], the rotated RoPE values stay finite. Only
// other rows need the all-zero check.
constexpr float kSafeWeight = 134217728.0f;  // 2^27

__device__ inline uint8_t encode(uint32_t bits, uint8_t scale) {
  const uint32_t absolute = bits & 0x7fffffffu;
  const int exponent = static_cast<int>((absolute >> 23) & 255);
  const uint32_t mantissa = (absolute & 0x7fffffu) | (exponent > 0 ? 0x800000u : 0u);
  const int power = (exponent > 0 ? exponent : 1) - static_cast<int>(scale) - 23;
  const float multiplier = std::bit_cast<float>(static_cast<uint32_t>((power < -25 ? -25 : power) + 127) << 23);
  float magnitude = power >= -25 ? __fmul_rn(static_cast<float>(mantissa), multiplier) : 0.0f;
  magnitude = magnitude > 6.0f ? 6.0f : magnitude;
  uint8_t code = static_cast<uint8_t>(magnitude > 0.25f) + static_cast<uint8_t>(magnitude >= 0.75f) +
                 static_cast<uint8_t>(magnitude > 1.25f) + static_cast<uint8_t>(magnitude >= 1.75f) +
                 static_cast<uint8_t>(magnitude > 2.5f) + static_cast<uint8_t>(magnitude >= 3.5f) +
                 static_cast<uint8_t>(magnitude > 5.0f);
  // A negative value keeps its sign bit, also when it rounds to E2M1 zero
  // (code 8), unless value / scale underflows FP32 to -0 (below 2^-150).
  const int tiny = power + 150;
  const bool nonzero =
      mantissa != 0 &&
      (tiny > 0 ||
       (tiny > -25 &&
        __fmul_rn(static_cast<float>(mantissa), std::bit_cast<float>(static_cast<uint32_t>(tiny + 127) << 23)) > 1.0f));
  if ((bits >> 31) != 0 && nonzero) code |= 8u;
  return code;
}

__device__ inline uint16_t bf16_rne(uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x40u);
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ inline float bf16_float(uint16_t bits) {
  return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

template <typename T>
__device__ inline int64_t load_index(const void* __restrict__ pointer, int64_t offset) {
  return static_cast<int64_t>(static_cast<const T*>(pointer)[offset]);
}

template <typename IndexType>
__device__ inline int64_t live_count(const void* __restrict__ active, int64_t rows) {
  if (active == nullptr) return rows;
  const int64_t count = load_index<IndexType>(active, 0);
  return count < 0 ? 0 : (count > rows ? rows : count);
}

// --- Fused SWA RMSNorm + RoPE + MXFP4 store (+ optional in-place query RoPE) ---

struct NormRopeStoreParams {
  const uint16_t* __restrict__ kv;
  const uint16_t* __restrict__ weight;
  const float* __restrict__ freq;  // [context, 64] interleaved cos/sin, in [-1, 1]
  const void* __restrict__ positions;
  const void* __restrict__ locations;
  const void* __restrict__ active;  // nullptr when absent
  uint8_t* cache;
  uint16_t* query;  // nullptr when absent
  int64_t rows, capacity, context, kv_stride, cache_stride, freq_stride, q_row_stride, q_head_stride;
  int32_t q_heads;
  float eps;
  int64_t min_slot;  // 1 for allocator (paged) locations: slot 0 is padding
};

constexpr int kNormThreads = 256;

template <typename PosT, typename LocT, typename ActiveT>
__global__ __launch_bounds__(kNormThreads) void norm_rope_store_kernel(const NormRopeStoreParams p) {
#pragma clang fp contract(off)
  const int64_t row = blockIdx.x;
  const int tx = threadIdx.x;
  // Every independent load is issued before any is consumed (row < rows, so
  // all are in bounds); the liveness and position checks follow.
  const int64_t position = load_index<PosT>(p.positions, row);
  const int64_t slot = load_index<LocT>(p.locations, row);
  const uint32_t packed = reinterpret_cast<const uint32_t*>(p.kv + row * p.kv_stride)[tx];
  const uint32_t wpacked = reinterpret_cast<const uint32_t*>(p.weight)[tx];
  if (row >= live_count<ActiveT>(p.active, p.rows)) return;
  if (position < 0 || position >= p.context) return;
  const bool write = slot >= p.min_slot && slot < p.capacity;
  // The RoPE lanes' cos/sin depend only on the position: load them before the
  // norm reduction so they are ready when the rotation runs.
  const float* frow_early = p.freq + position * p.freq_stride;
  float cos_e = 0.f, sin_e = 0.f;
  if (tx >= 224) {
    const float2 cs = reinterpret_cast<const float2*>(frow_early)[tx - 224];
    cos_e = cs.x;
    sin_e = cs.y;
  }
  const float x0 = bf16_float(static_cast<uint16_t>(packed));
  const float x1 = bf16_float(static_cast<uint16_t>(packed >> 16));
  const float w0 = bf16_float(static_cast<uint16_t>(wpacked));
  const float w1 = bf16_float(static_cast<uint16_t>(wpacked >> 16));

  float partial = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1)
    partial = __fadd_rn(partial, __shfl_xor(partial, delta, 32));
  // A large weight flags the row through the sign bit of the (non-negative)
  // RMS partial, so the flag needs no extra shared memory or barrier.
  const bool wave_risky = __any(!(fabsf(w0) < kSafeWeight) || !(fabsf(w1) < kSafeWeight));
  __shared__ float partials[8];
  if ((tx & 31) == 0) partials[tx >> 5] = wave_risky ? -partial : partial;

  // The in-place query RoPE depends only on the position, not on the KV norm:
  // run it before the block barrier so its loads overlap the reduction.
  const float* frow = p.freq + position * p.freq_stride;
  if (p.query != nullptr) {
    // Each work item owns four consecutive RoPE pairs (16 bytes) of one head.
    const int quads = p.q_heads * 8;
    for (int item = tx; item < quads; item += kNormThreads) {
      const int head = item >> 3, first = (item & 7) * 4;
      uint4* pointer =
          reinterpret_cast<uint4*>(p.query + row * p.q_row_stride + head * p.q_head_stride + 448 + first * 2);
      uint4 value = *pointer;
      const float4 f0 = reinterpret_cast<const float4*>(frow + first * 2)[0];
      const float4 f1 = reinterpret_cast<const float4*>(frow + first * 2)[1];
      const float cs[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
      uint32_t* words = reinterpret_cast<uint32_t*>(&value);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float qr = bf16_float(static_cast<uint16_t>(words[k]));
        const float qi = bf16_float(static_cast<uint16_t>(words[k] >> 16));
        const float real = fmaf(qr, cs[2 * k], -__fmul_rn(qi, cs[2 * k + 1]));
        const float imag = fmaf(qi, cs[2 * k], __fmul_rn(qr, cs[2 * k + 1]));
        words[k] = static_cast<uint32_t>(bf16_rne(std::bit_cast<uint32_t>(real))) |
                   (static_cast<uint32_t>(bf16_rne(std::bit_cast<uint32_t>(imag))) << 16);
      }
      *pointer = value;
    }
  }

  __syncthreads();
  float total[8];
  bool check_row = false;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    check_row = check_row || std::signbit(partials[g]);
    total[g] = fabsf(partials[g]);
  }
#pragma unroll
  for (int delta = 4; delta > 0; delta >>= 1) {
    float next[8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
      next[g] = __fadd_rn(total[g], total[g ^ delta]);
#pragma unroll
    for (int g = 0; g < 8; ++g)
      total[g] = next[g];
  }
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(total[0], 1.0f / 512.0f), p.eps));
  // A NaN or Inf in the row (or an overflowing sum) makes the total non-finite.
  // A factor above 2^40 only comes from a tiny eps with squares that underflow.
  check_row = check_row || !(total[0] <= 3.0e38f) || !(inv <= 1.0e12f);
  const float n0 = __fmul_rn(__fmul_rn(x0, inv), w0);
  const float n1 = __fmul_rn(__fmul_rn(x1, inv), w1);
  if (!write) return;
  uint8_t* destination = p.cache + slot * p.cache_stride;
  const uint32_t a = std::bit_cast<uint32_t>(n0), b = std::bit_cast<uint32_t>(n1);
  uint32_t maximum = (a & 0x7fffffffu) > (b & 0x7fffffffu) ? (a & 0x7fffffffu) : (b & 0x7fffffffu);
#pragma unroll
  for (int delta = 8; delta > 0; delta >>= 1) {
    const uint32_t other = __shfl_xor(maximum, delta, 16);
    maximum = maximum > other ? maximum : other;
  }
  const float cos_v = cos_e, sin_v = sin_e;
  if (!check_row) {
    // Every value of the row is finite and below 6 * 2^30: write it directly.
    if (tx < 224) {
      const uint8_t scale = scale_from_max(maximum);
      destination[tx] = is_flushed(maximum) ? 0 : encode(a, scale) | (encode(b, scale) << 4);
      if ((tx & 15) == 0) destination[kScaleOffset + (tx >> 4)] = scale;
    } else {
      const float kr = fmaf(n0, cos_v, -__fmul_rn(n1, sin_v));
      const float ki = fmaf(n0, sin_v, __fmul_rn(n1, cos_v));
      reinterpret_cast<uint32_t*>(destination + kRopeOffset)[tx - 224] =
          static_cast<uint32_t>(bf16_rne(std::bit_cast<uint32_t>(kr))) |
          (static_cast<uint32_t>(bf16_rne(std::bit_cast<uint32_t>(ki))) << 16);
    }
    return;
  }
  uint32_t word = 0;
  bool invalid;
  if (tx < 224) {
    invalid = scale_code(maximum) > kMaxScale;
  } else {
    const float kr = fmaf(n0, cos_v, -__fmul_rn(n1, sin_v));
    const float ki = fmaf(n0, sin_v, __fmul_rn(n1, cos_v));
    const uint16_t r = bf16_rne(std::bit_cast<uint32_t>(kr)), i = bf16_rne(std::bit_cast<uint32_t>(ki));
    invalid = bf16_nonfinite(r) || bf16_nonfinite(i);
    word = static_cast<uint32_t>(r) | (static_cast<uint32_t>(i) << 16);
  }
  const bool zero_row = __syncthreads_or(invalid);
  if (tx < 224) {
    const uint8_t scale = scale_from_max(maximum);
    destination[tx] = zero_row || is_flushed(maximum) ? 0 : encode(a, scale) | (encode(b, scale) << 4);
    if ((tx & 15) == 0) destination[kScaleOffset + (tx >> 4)] = zero_row ? kFlushScale : scale;
  } else {
    reinterpret_cast<uint32_t*>(destination + kRopeOffset)[tx - 224] = zero_row ? 0u : word;
  }
}

// --- Finished-value store (compressed rows): BF16/FP32 [rows, 512] ---

struct StoreParams {
  const void* __restrict__ values;
  const void* __restrict__ locations;  // nullptr: row index is the slot
  const void* __restrict__ active;     // nullptr when absent
  uint8_t* cache;
  int64_t rows, capacity, value_stride, cache_stride;
  int64_t min_slot;   // 1 for allocator (paged) locations: slot 0 is padding
  bool vector_loads;  // source rows are 16-byte aligned
};

constexpr int kStoreThreads = 64;

// One wavefront owns a row and lane l owns values 8l..8l+7: lanes 0..55 hold
// the NoPE values (four lanes per 32-value block) and lanes 56..63 the RoPE
// values. The whole row is checked with a wavefront vote before any write.
template <typename ValueT, typename LocT, typename ActiveT>
__global__ __launch_bounds__(kStoreThreads) void store_kernel(const StoreParams p) {
  const int64_t row = blockIdx.x;
  if (row >= live_count<ActiveT>(p.active, p.rows)) return;
  const int64_t slot = p.locations == nullptr ? row : load_index<LocT>(p.locations, row);
  if (slot < p.min_slot || slot >= p.capacity) return;
  const int lane = threadIdx.x;
  const ValueT* source = static_cast<const ValueT*>(p.values) + row * p.value_stride + lane * 8;
  uint8_t* destination = p.cache + slot * p.cache_stride;
  uint32_t v[8];
  if constexpr (std::is_same_v<ValueT, uint16_t>) {
    if (p.vector_loads) {
      const uint4 w = *reinterpret_cast<const uint4*>(source);
      const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[2 * k] = words[k] << 16;
        v[2 * k + 1] = words[k] & 0xffff0000u;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        v[k] = static_cast<uint32_t>(source[k]) << 16;
    }
  } else {
    if (p.vector_loads) {
      const uint4 w0 = reinterpret_cast<const uint4*>(source)[0];
      const uint4 w1 = reinterpret_cast<const uint4*>(source)[1];
      v[0] = w0.x, v[1] = w0.y, v[2] = w0.z, v[3] = w0.w;
      v[4] = w1.x, v[5] = w1.y, v[6] = w1.z, v[7] = w1.w;
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        v[k] = std::bit_cast<uint32_t>(source[k]);
    }
  }
  const bool rope = lane >= 56;
  uint32_t maximum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t absolute = v[k] & 0x7fffffffu;
    maximum = maximum > absolute ? maximum : absolute;
  }
#pragma unroll
  for (int delta = 2; delta > 0; delta >>= 1) {
    const uint32_t other = __shfl_xor(maximum, delta, 4);
    maximum = maximum > other ? maximum : other;
  }
  uint16_t rope_bits[8];
  bool invalid = false;
  if (rope) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (std::is_same_v<ValueT, uint16_t>) {
        rope_bits[k] = static_cast<uint16_t>(v[k] >> 16);
      } else {
        rope_bits[k] = bf16_rne(v[k]);
      }
      invalid = invalid || bf16_nonfinite(rope_bits[k]);
    }
  } else {
    invalid = scale_code(maximum) > kMaxScale;
  }
  const bool zero_row = __any(invalid);
  if (rope) {
    uint32_t words[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      words[k] =
          zero_row ? 0u : static_cast<uint32_t>(rope_bits[2 * k]) | (static_cast<uint32_t>(rope_bits[2 * k + 1]) << 16);
    reinterpret_cast<uint4*>(destination + kRopeOffset)[lane - 56] = make_uint4(words[0], words[1], words[2], words[3]);
  } else {
    const uint8_t scale = scale_from_max(maximum);
    uint32_t word = 0;
    if (!zero_row && !is_flushed(maximum)) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        word |= static_cast<uint32_t>(encode(v[2 * k], scale) | (encode(v[2 * k + 1], scale) << 4)) << (8 * k);
    }
    reinterpret_cast<uint32_t*>(destination)[lane] = word;
    if ((lane & 3) == 0) destination[kScaleOffset + (lane >> 2)] = zero_row ? kFlushScale : scale;
  }
}

}  // namespace dsv41_mxfp4

struct DSV41MXFP4StoreKernel {
  static void norm_rope_store(
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView freq,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView locations,
      const tvm::ffi::TensorView cache,
      const tvm::ffi::Optional<tvm::ffi::TensorView> query,
      const tvm::ffi::Optional<tvm::ffi::TensorView> active,
      const double eps,
      const bool paged) {
    using namespace host;
    using namespace dsv41_mxfp4;
    auto rows = SymbolicSize{"rows"}, capacity = SymbolicSize{"capacity"}, context = SymbolicSize{"context"};
    auto kv_stride = SymbolicSize{"kv_stride"}, cache_stride = SymbolicSize{"cache_stride"};
    auto freq_stride = SymbolicSize{"freq_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({rows, kWidth}).with_strides({kv_stride, 1}).with_dtype<bf16_t>().with_device(device_).verify(kv);
    TensorMatcher({kWidth}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({context, 64}).with_strides({freq_stride, 1}).with_dtype<fp32_t>().with_device(device_).verify(freq);
    auto pos_dtype = SymbolicDType{}, loc_dtype = SymbolicDType{};
    TensorMatcher({rows}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device_).verify(positions);
    TensorMatcher({rows}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(locations);
    TensorMatcher({capacity, kRowBytes})
        .with_strides({cache_stride, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(cache);
    RuntimeCheck(
        kv_stride.unwrap() >= kWidth && kv_stride.unwrap() % 2 == 0 &&
            reinterpret_cast<uintptr_t>(kv.data_ptr()) % 4 == 0,
        "MXFP4 SWA KV rows must not overlap and must be 4-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 4 == 0, "MXFP4 norm weights must be 4-byte aligned");
    RuntimeCheck(
        cache_stride.unwrap() % 16 == 0 && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
        "MXFP4 cache rows must be 16-byte aligned");
    RuntimeCheck(
        freq_stride.unwrap() % 4 == 0 && reinterpret_cast<uintptr_t>(freq.data_ptr()) % 16 == 0,
        "MXFP4 RoPE frequencies must be 16-byte aligned");
    RuntimeCheck(rows.unwrap() <= std::numeric_limits<int32_t>::max(), "MXFP4 store grid exceeds int32");
    NormRopeStoreParams p{};
    p.kv = static_cast<const uint16_t*>(kv.data_ptr());
    p.weight = static_cast<const uint16_t*>(weight.data_ptr());
    p.freq = static_cast<const float*>(freq.data_ptr());
    p.positions = positions.data_ptr();
    p.locations = locations.data_ptr();
    p.cache = static_cast<uint8_t*>(cache.data_ptr());
    p.rows = rows.unwrap();
    p.capacity = capacity.unwrap();
    p.context = context.unwrap();
    p.kv_stride = kv_stride.unwrap();
    p.cache_stride = cache_stride.unwrap();
    p.freq_stride = freq_stride.unwrap();
    p.eps = static_cast<float>(eps);
    p.min_slot = paged ? 1 : 0;
    if (query.has_value()) {
      auto heads = SymbolicSize{"heads"}, q_row = SymbolicSize{"q_row_stride"}, q_head = SymbolicSize{"q_head_stride"};
      const auto& q = query.value();
      TensorMatcher({rows, heads, kWidth})
          .with_strides({q_row, q_head, 1})
          .with_dtype<bf16_t>()
          .with_device(device_)
          .verify(q);
      RuntimeCheck(
          q_head.unwrap() >= kWidth && q_head.unwrap() % 8 == 0 && q_row.unwrap() % 8 == 0 &&
              q_row.unwrap() >= heads.unwrap() * q_head.unwrap() && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
          "MXFP4 fused query RoPE requires 16-byte aligned nonoverlapping BF16 [rows, heads, 512]");
      p.query = static_cast<uint16_t*>(q.data_ptr());
      p.q_row_stride = q_row.unwrap();
      p.q_head_stride = q_head.unwrap();
      p.q_heads = static_cast<int32_t>(heads.unwrap());
    }
    auto active_dtype = SymbolicDType{};
    if (active.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t, int64_t>(active_dtype).with_device(device_).verify(active.value());
      p.active = active.value().data_ptr();
    }
    if (p.rows == 0) return;
    const bool pos32 = pos_dtype.is_type<int32_t>(), loc32 = loc_dtype.is_type<int32_t>();
    const bool act32 = !active.has_value() || active_dtype.is_type<int32_t>();
    const auto device = device_.unwrap();
#define SGL_DSV41_NORM_ROPE(P, L, A)                                                \
  if (pos32 == std::is_same_v<P, int32_t> && loc32 == std::is_same_v<L, int32_t> && \
      act32 == std::is_same_v<A, int32_t>)                                          \
    return LaunchKernel(static_cast<uint32_t>(p.rows), kNormThreads, device)(norm_rope_store_kernel<P, L, A>, p);
    SGL_DSV41_NORM_ROPE(int32_t, int32_t, int32_t)
    SGL_DSV41_NORM_ROPE(int32_t, int32_t, int64_t)
    SGL_DSV41_NORM_ROPE(int32_t, int64_t, int32_t)
    SGL_DSV41_NORM_ROPE(int32_t, int64_t, int64_t)
    SGL_DSV41_NORM_ROPE(int64_t, int32_t, int32_t)
    SGL_DSV41_NORM_ROPE(int64_t, int32_t, int64_t)
    SGL_DSV41_NORM_ROPE(int64_t, int64_t, int32_t)
    SGL_DSV41_NORM_ROPE(int64_t, int64_t, int64_t)
#undef SGL_DSV41_NORM_ROPE
  }

  static void store(
      const tvm::ffi::TensorView values,
      const tvm::ffi::TensorView cache,
      const tvm::ffi::Optional<tvm::ffi::TensorView> locations,
      const tvm::ffi::Optional<tvm::ffi::TensorView> active,
      const bool paged) {
    using namespace host;
    using namespace dsv41_mxfp4;
    auto rows = SymbolicSize{"rows"}, capacity = SymbolicSize{"capacity"};
    auto value_stride = SymbolicSize{"value_stride"}, cache_stride = SymbolicSize{"cache_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto value_dtype = SymbolicDType{};
    TensorMatcher({rows, kWidth})
        .with_strides({value_stride, 1})
        .with_dtype<bf16_t, fp32_t>(value_dtype)
        .with_device(device_)
        .verify(values);
    TensorMatcher({capacity, kRowBytes})
        .with_strides({cache_stride, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(cache);
    RuntimeCheck(value_stride.unwrap() >= kWidth, "MXFP4 store source rows must not overlap");
    RuntimeCheck(
        cache_stride.unwrap() % 16 == 0 && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
        "MXFP4 cache rows must be 16-byte aligned");
    RuntimeCheck(rows.unwrap() <= std::numeric_limits<int32_t>::max(), "MXFP4 store grid exceeds int32");
    StoreParams p{};
    p.values = values.data_ptr();
    p.cache = static_cast<uint8_t*>(cache.data_ptr());
    p.rows = rows.unwrap();
    p.capacity = capacity.unwrap();
    p.value_stride = value_stride.unwrap();
    p.cache_stride = cache_stride.unwrap();
    p.min_slot = paged ? 1 : 0;
    const int64_t value_bytes = value_dtype.is_type<bf16_t>() ? 2 : 4;
    p.vector_loads =
        (p.value_stride * value_bytes) % 16 == 0 && reinterpret_cast<uintptr_t>(values.data_ptr()) % 16 == 0;
    auto loc_dtype = SymbolicDType{}, active_dtype = SymbolicDType{};
    if (locations.has_value()) {
      TensorMatcher({rows}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(locations.value());
      p.locations = locations.value().data_ptr();
    }
    if (active.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t, int64_t>(active_dtype).with_device(device_).verify(active.value());
      p.active = active.value().data_ptr();
    }
    if (p.rows == 0 || p.capacity == 0) return;
    const bool bf16 = value_dtype.is_type<bf16_t>();
    const bool loc32 = !locations.has_value() || loc_dtype.is_type<int32_t>();
    const bool act32 = !active.has_value() || active_dtype.is_type<int32_t>();
    const auto device = device_.unwrap();
#define SGL_DSV41_STORE(V, L, A)                                                    \
  if (bf16 == std::is_same_v<V, uint16_t> && loc32 == std::is_same_v<L, int32_t> && \
      act32 == std::is_same_v<A, int32_t>)                                          \
    return LaunchKernel(static_cast<uint32_t>(p.rows), kStoreThreads, device)(store_kernel<V, L, A>, p);
    SGL_DSV41_STORE(uint16_t, int32_t, int32_t)
    SGL_DSV41_STORE(uint16_t, int32_t, int64_t)
    SGL_DSV41_STORE(uint16_t, int64_t, int32_t)
    SGL_DSV41_STORE(uint16_t, int64_t, int64_t)
    SGL_DSV41_STORE(float, int32_t, int32_t)
    SGL_DSV41_STORE(float, int32_t, int64_t)
    SGL_DSV41_STORE(float, int64_t, int32_t)
    SGL_DSV41_STORE(float, int64_t, int64_t)
#undef SGL_DSV41_STORE
  }
};

}  // namespace sglang
