#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>
#include <sgl_kernel/dsa/indexer_rope.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>
#include <type_traits>

namespace sglang {

using deepseek_v4::fp8::cast_to_ue8m0;
using deepseek_v4::fp8::inv_scale_ue8m0;
using deepseek_v4::fp8::pack_fp8;

SGL_DEVICE uint8_t quant_fp4_e2m1(float x) {
  const float ax = fminf(fabsf(x), 6.0f);
  uint8_t idx = 0;
  idx += ax > 0.25f;
  idx += ax > 0.75f;
  idx += ax > 1.25f;
  idx += ax > 1.75f;
  idx += ax > 2.5f;
  idx += ax > 3.5f;
  idx += ax > 5.0f;
  if (x < 0.0f && idx != 0) idx |= 0x8;
  return idx;
}

// 8 warps per block: warp-per-(token, head) work-item dispatch (Q kernel).
// 256 threads lifts scheduler occupancy (~38% -> ~86%) on the fp8-quant path;
// math is unchanged, output is bitwise-identical.
constexpr uint32_t kFusedQBlockSize = 256;
constexpr uint32_t kFusedQNumWarps = kFusedQBlockSize / device::kWarpThreads;

// 8 warps per block: block-per-token work-item dispatch (K kernel).
constexpr uint32_t kFusedKBlockSize = 256;
constexpr uint32_t kFusedKNumWarps = kFusedKBlockSize / device::kWarpThreads;

#define Q_KERNEL __global__ __launch_bounds__(kFusedQBlockSize, 16)
#define K_KERNEL __global__ __launch_bounds__(kFusedKBlockSize, 8)

template <int64_t kRopeDim>
SGL_DEVICE device::AlignedVector<float, 4>
load_rope_first_cos_sin(const float* __restrict__ cos_sin_cache, int32_t lane_id) {
  constexpr int64_t kHalfRopeDim = kRopeDim / 2;
  const int32_t pair0 = lane_id * 2;
  const int32_t pair1 = pair0 + 1;
  device::AlignedVector<float, 4> freq;
  freq[0] = cos_sin_cache[pair0];
  freq[1] = cos_sin_cache[kHalfRopeDim + pair0];
  freq[2] = cos_sin_cache[pair1];
  freq[3] = cos_sin_cache[kHalfRopeDim + pair1];
  return freq;
}

// ============================================================================
// Q kernel: warp-per-(token, head) rmsnorm-self + RoPE + write to q_out.
// ============================================================================

struct FusedQNormRopeParams {
  const void* __restrict__ q_input;     // (B, num_q_heads, kHeadDim) DType
  void* __restrict__ q_output;          // (B, num_q_heads, kHeadDim) DType
  const float* __restrict__ freqs_cis;  // (max_pos, kRopeDim) fp32 (re/im interleaved)
  const void* __restrict__ positions;   // (B,) PosT
  int64_t q_input_stride_batch;
  int64_t q_output_stride_batch;
  uint32_t batch_size;
  uint32_t num_q_heads;
  float eps;
};

template <
    typename DType,
    int64_t kHeadDim,
    int64_t kRopeDim,
    typename PosT,
    bool kUsePDL,
    bool kApplyNorm,
    bool kOutFp8 = false>
Q_KERNEL void fused_q_norm_rope(const __grid_constant__ FusedQNormRopeParams params) {
  using namespace device;

  constexpr int64_t kMaxVecSize = 16 / sizeof(DType);
  constexpr int64_t kVecSize = std::min(kMaxVecSize, kHeadDim / kWarpThreads);
  constexpr int64_t kLocalSize = kHeadDim / (kWarpThreads * kVecSize);
  constexpr uint32_t kRopeSize = kRopeDim / kVecSize;
  static_assert(kHeadDim % (kWarpThreads * kVecSize) == 0);
  static_assert(kLocalSize * kVecSize * kWarpThreads == kHeadDim);
  static_assert(kRopeDim % kVecSize == 0);
  static_assert(kRopeSize <= kWarpThreads);
  static_assert(kRopeDim == kWarpThreads * 2, "1 (real, imag) pair per lane");

  using Storage = AlignedVector<DType, kVecSize>;
  // kOutFp8: q_output is fp8 e4m3. Each value is rounded to DType first and then cast, which is
  // what running the DType kernel and copying its output to fp8 gives, bit for bit.
#ifdef USE_ROCM
  static_assert(!kOutFp8, "fp8 output is CUDA only");
#endif
  using OutT = std::conditional_t<kOutFp8, fp8_e4m3_t, DType>;
  using OutStorage = AlignedVector<OutT, kVecSize>;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto work_id = blockIdx.x * kFusedQNumWarps + warp_id;

  const uint32_t total_works = params.batch_size * params.num_q_heads;
  if (work_id >= total_works) return;

  const uint32_t batch_id = work_id / params.num_q_heads;
  const uint32_t head_id = work_id % params.num_q_heads;
  const auto input_ptr =
      static_cast<const DType*>(params.q_input) + batch_id * params.q_input_stride_batch + head_id * kHeadDim;
  const auto output_ptr =
      static_cast<OutT*>(params.q_output) + batch_id * params.q_output_stride_batch + head_id * kHeadDim;
  const auto position = static_cast<int32_t>(static_cast<const PosT*>(params.positions)[batch_id]);

  __shared__ Storage s_rope[kFusedQNumWarps][kRopeSize];

  // Prefetch this lane's freq pair before the PDL gate so the wait happens
  // outside the dependency chain on `position`.
  const auto mem_freq = tile::Memory<fp32x2_t>{lane_id, kWarpThreads};

  PDLWaitPrimary<kUsePDL>();

  // part 1: rmsnorm-self (no weight).
  const auto gmem = tile::Memory<Storage>{lane_id, kWarpThreads};
  Storage input_vec[kLocalSize];
#pragma unroll
  for (int i = 0; i < kLocalSize; ++i) {
    input_vec[i] = gmem.load(input_ptr, i);
  }

  const auto freq = mem_freq.load(params.freqs_cis + position * kRopeDim);

  if constexpr (kApplyNorm) {
    float sum_of_squares = 0.0f;
#pragma unroll
    for (int i = 0; i < kLocalSize; ++i) {
#pragma unroll
      for (int j = 0; j < kVecSize; ++j) {
        const auto x = cast<float>(input_vec[i][j]);
        sum_of_squares += x * x;
      }
    }
    sum_of_squares = warp::reduce_sum(sum_of_squares);
    const auto norm_factor = math::rsqrt(sum_of_squares / kHeadDim + params.eps);

#pragma unroll
    for (int i = 0; i < kLocalSize; ++i) {
#pragma unroll
      for (int j = 0; j < kVecSize; ++j) {
        const auto x = cast<float>(input_vec[i][j]);
        input_vec[i][j] = cast<DType>(x * norm_factor);
      }
    }
  }

  // Stash the rope tail (last kRopeSize lanes' last tile) into shared memory;
  // write nope tiles to gmem directly.
  const bool is_rope_lane = lane_id >= kWarpThreads - kRopeSize;
#pragma unroll
  for (int i = 0; i < kLocalSize; ++i) {
    if (i == kLocalSize - 1 && is_rope_lane) {
      const auto rope_id = lane_id - (kWarpThreads - kRopeSize);
      s_rope[warp_id][rope_id] = input_vec[i];
    } else if constexpr (kOutFp8) {
      OutStorage out_vec;
#pragma unroll
      for (int j = 0; j < kVecSize; ++j) {
        out_vec[j] = static_cast<OutT>(cast<float>(input_vec[i][j]));
      }
      tile::Memory<OutStorage>{lane_id, kWarpThreads}.store(output_ptr, out_vec, i);
    } else {
      gmem.store(output_ptr, input_vec[i], i);
    }
  }
  __syncwarp();

  PDLTriggerSecondary<kUsePDL>();

  // part 2: RoPE on all 32 lanes -- one (real, imag) bf16x2 pair per lane.
  using DType2 = packed_t<DType>;
  const auto mem_elem = tile::Memory<DType2>{lane_id, kWarpThreads};
  const auto elem = mem_elem.load(s_rope[warp_id]);
  const auto [x_real, x_imag] = cast<fp32x2_t>(elem);
  const auto [freq_real, freq_imag] = freq;
#ifdef USE_ROCM
  // gfx950 batched RoPE rounds the sine product, then one fma with the cosine. Only the
  // kApplyNorm = false specialization replaces a kernel that rounded that way, so only it
  // matches it; the norm path keeps the order it has always had.
  constexpr bool kBatchedRopeOrder = !kApplyNorm;
#else
  constexpr bool kBatchedRopeOrder = false;
#endif
  fp32x2_t rotated;
  if constexpr (kBatchedRopeOrder) {
    rotated = {
        fmaf(x_real, freq_real, -__fmul_rn(x_imag, freq_imag)),
        fmaf(x_imag, freq_real, __fmul_rn(x_real, freq_imag)),
    };
  } else {
    rotated = {
        x_real * freq_real - x_imag * freq_imag,
        x_real * freq_imag + x_imag * freq_real,
    };
  }
  const auto rotated_dtype = cast<DType2>(rotated);
  if constexpr (kOutFp8) {
    const auto [out_real, out_imag] = cast<fp32x2_t>(rotated_dtype);
    AlignedVector<OutT, 2> out_pair;
    out_pair[0] = static_cast<OutT>(out_real);
    out_pair[1] = static_cast<OutT>(out_imag);
    tile::Memory<AlignedVector<OutT, 2>>{lane_id, kWarpThreads}.store(output_ptr + (kHeadDim - kRopeDim), out_pair);
  } else {
    mem_elem.store(output_ptr + (kHeadDim - kRopeDim), rotated_dtype);
  }
}

// kApplyNorm = false only rotates the rope tail while copying Q into a (padded) output.
template <typename DType, int64_t kHeadDim, int64_t kRopeDim, bool kApplyNorm, bool kUsePDL, bool kOutFp8 = false>
struct FusedQNormRopeKernel {
  using OutT = std::conditional_t<kOutFp8, fp8_e4m3_t, DType>;
  template <typename PosT>
  static constexpr auto kernel = fused_q_norm_rope<DType, kHeadDim, kRopeDim, PosT, kUsePDL, kApplyNorm, kOutFp8>;

  static void forward(
      const tvm::ffi::TensorView q_input,
      const tvm::ffi::TensorView q_output,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      float eps) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto H = SymbolicSize{"num_q_heads"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, H, kHeadDim})  //
        .with_strides({-1, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q_input);
    TensorMatcher({B, H, kHeadDim})  //
        .with_strides({-1, kHeadDim, 1})
        .with_dtype<OutT>()
        .with_device(device_)
        .verify(q_output);
    TensorMatcher({-1, kRopeDim})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(freqs_cis);
    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto num_q_heads = static_cast<uint32_t>(H.unwrap());
    if (batch_size == 0) return;

    const auto params = FusedQNormRopeParams{
        .q_input = q_input.data_ptr(),
        .q_output = q_output.data_ptr(),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .q_input_stride_batch = q_input.stride(0),
        .q_output_stride_batch = q_output.stride(0),
        .batch_size = batch_size,
        .num_q_heads = num_q_heads,
        .eps = eps,
    };
    const auto total_works = batch_size * num_q_heads;
    const auto num_blocks = div_ceil(total_works, kFusedQNumWarps);
    const auto k_int32 = kernel<int32_t>;
    const auto k_int64 = kernel<int64_t>;
    const auto k = pos_dtype.is_type<int32_t>() ? k_int32 : k_int64;
    LaunchKernel(num_blocks, kFusedQBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(k, params);
  }
};

// ============================================================================
// K kernel: block-per-token rmsnorm (with kv_weight) + RoPE + FlashMLA store.
// ============================================================================

struct FusedKNormRopeFlashMLAParams {
  const void* __restrict__ kv;          // (B, kHeadDim) DType
  const void* __restrict__ kv_weight;   // (kHeadDim,) DType
  const float* __restrict__ freqs_cis;  // (max_pos, kRopeDim) fp32
  const void* __restrict__ positions;   // (B,) PosT
  const int32_t* __restrict__ out_loc;  // (B,) int32 -> cache slot id
  uint8_t* __restrict__ kvcache;        // (npages, kPageBytes) uint8
  // Row stride for `kv` in elements. Required because the upstream caller often
  // passes `qkv_a[..., q_lora_rank:]`, a non-contiguous slice whose stride[0]
  // equals `q_lora_rank + kHeadDim` rather than `kHeadDim`.
  int64_t kv_stride_batch;
  uint32_t batch_size;
  float eps;
  // kRopeQ (ROCm): (B, num_q_heads, kHeadDim) DType; the trailing kRopeDim of every head
  // are rotated in place with this token's frequencies by the same launch.
  void* __restrict__ q = nullptr;
  int64_t q_stride_batch = 0;
  int64_t q_stride_head = 0;
  uint32_t num_q_heads = 0;
  // kQNorm (ROCm): blocks [batch_size, 2 * batch_size) RMSNorm the q_lora rows (B, kQLoraRank) DType
  // and quantize them per 32 to fp8 e4m3 with a ue8m0 scale, the operand wq_b consumes.
  const void* __restrict__ q_lora = nullptr;
  const void* __restrict__ q_weight = nullptr;
  void* __restrict__ q_norm_out = nullptr;      // (B, kQLoraRank) DType
  uint8_t* __restrict__ q_fp8_out = nullptr;    // (B, kQLoraRank) fp8 e4m3
  uint8_t* __restrict__ q_scale_out = nullptr;  // (B, kQLoraRank / 32) ue8m0
  int64_t q_lora_stride_batch = 0;
  float q_eps = 0.0f;
};

// q_lora rows of the kQNorm blocks: 8 elements a thread, so a 32-element quant group is 4 lanes.
constexpr uint32_t kQLoraRank = 1280;
constexpr uint32_t kQNormVec = 8;
constexpr uint32_t kQNormThreads = kQLoraRank / kQNormVec;

SGL_DEVICE float q_norm_shfl_xor(float value, uint32_t lane_mask) {
#ifndef USE_ROCM
  return __shfl_xor_sync(0xffffffffu, value, lane_mask);
#else
  return __shfl_xor(value, lane_mask);
#endif
}

// rmsnorm_fake_quant_row with EMIT_FP8 and WRITE_NORM: fp32 sum of squares, rstd = 1 / sqrt_rn(mean + eps),
// bf16 y = x * rstd * w, then per 32 the e4m3 codes of y / 2^e with 2^e the smallest power of two
// >= amax / 448. Only the order of the sum of squares differs from the Triton kernel.
template <typename DType>
SGL_DEVICE void q_lora_norm_quant_row(const FusedKNormRopeFlashMLAParams& params, uint32_t row) {
  using namespace device;
  static_assert(kQNormThreads % kWarpThreads == 0 && kQNormThreads <= kFusedKBlockSize);
  using Vec = AlignedVector<DType, kQNormVec>;
  __shared__ float partial_sums[kFusedKNumWarps];

  const auto tx = threadIdx.x;
  const auto warp_id = tx / kWarpThreads;
  const auto lane_id = tx % kWarpThreads;
  const bool active = tx < kQNormThreads;

  float x[kQNormVec], w[kQNormVec];
  float sum_of_squares = 0.0f;
  if (active) {
    Vec x_vec, w_vec;
    x_vec.load(static_cast<const DType*>(params.q_lora) + row * params.q_lora_stride_batch, tx);
    w_vec.load(params.q_weight, tx);
#pragma unroll
    for (uint32_t i = 0; i < kQNormVec; ++i) {
      x[i] = cast<float>(x_vec[i]);
      w[i] = cast<float>(w_vec[i]);
      sum_of_squares = fmaf(x[i], x[i], sum_of_squares);
    }
  }
  const auto warp_sum = warp::reduce_sum(sum_of_squares);
  if (lane_id == 0) partial_sums[warp_id] = warp_sum;
  __syncthreads();
  sum_of_squares = warp::reduce_sum<kFusedKNumWarps>(partial_sums[lane_id % kFusedKNumWarps]);
  // whole warps are inactive (kQNormThreads is a warp multiple), so the group shuffles below see full warps
  if (!active) return;
  const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_of_squares, float(kQLoraRank)) + params.q_eps));

  Vec y_vec;
  float y[kQNormVec];
  float amax = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kQNormVec; ++i) {
    y_vec[i] = cast<DType>(__fmul_rn(__fmul_rn(x[i], rstd), w[i]));
    y[i] = cast<float>(y_vec[i]);
    amax = fmaxf(amax, fabsf(y[i]));
  }
  y_vec.store(static_cast<DType*>(params.q_norm_out) + row * kQLoraRank, tx);

  amax = fmaxf(amax, q_norm_shfl_xor(amax, 1));
  amax = fmaxf(amax, q_norm_shfl_xor(amax, 2));
  amax = fmaxf(amax, 1e-10f);
  const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
  exp = min(max(exp, 1), 254);
  const float inv_scale = inv_scale_ue8m0(exp);  // exact: the scale is a power of two

  AlignedVector<fp8x2_e4m3_t, kQNormVec / 2> codes;
#pragma unroll
  for (uint32_t p = 0; p < kQNormVec / 2; ++p)
    codes[p] = pack_fp8(y[2 * p] * inv_scale, y[2 * p + 1] * inv_scale);
  codes.store(params.q_fp8_out + row * kQLoraRank, tx);
  if (tx % 4 == 0) params.q_scale_out[row * (kQLoraRank / 32) + tx / 4] = static_cast<uint8_t>(exp);
}

// The V4.1 K RoPE with its fma pinned, so the two K kernels below round it the same way.
SGL_DEVICE fp32x2_t v41_rope_pair(float x_real, float x_imag, float freq_real, float freq_imag) {
  return {fmaf(x_real, freq_real, -(x_imag * freq_imag)), fmaf(x_real, freq_imag, x_imag * freq_real)};
}

template <
    typename DType,
    int64_t kHeadDim,
    int64_t kRopeDim,
    typename PosT,
    int32_t kPageBits,
    deepseek_v4::KVLayout kLayout,
    bool kUsePDL,
    bool kRopeQ = false,
    bool kQNorm = false>
K_KERNEL void fused_k_norm_rope_flashmla(const __grid_constant__ FusedKNormRopeFlashMLAParams params) {
  using namespace device;
  static_assert(!(kRopeQ && kQNorm), "with kQNorm the attention ropes q");
  if constexpr (kQNorm) {
    if (blockIdx.x >= params.batch_size) {
      PDLWaitPrimary<kUsePDL>();
      return q_lora_norm_quant_row<DType>(params, blockIdx.x - params.batch_size);
    }
  }

  constexpr int64_t kVecSize = 2;
  constexpr uint32_t kRopeWarp = kFusedKNumWarps - 1;
  using Paged = deepseek_v4::PagedKV<kLayout, kPageBits>;
  static_assert(kHeadDim == kFusedKBlockSize * kVecSize);
  static_assert(kRopeDim == kWarpThreads * kVecSize);
  static_assert(kHeadDim - kRopeDim == kRopeWarp * kWarpThreads * kVecSize);
  using Storage = AlignedVector<DType, kVecSize>;
  using Float2 = AlignedVector<float, kVecSize>;

  const auto tx = threadIdx.x;
  const auto warp_id = tx / kWarpThreads;
  const auto lane_id = tx % kWarpThreads;
  const auto work_id = blockIdx.x;
  if (work_id >= params.batch_size) return;

  const auto input_ptr = static_cast<const DType*>(params.kv) + work_id * params.kv_stride_batch;
  const auto position = static_cast<int32_t>(static_cast<const PosT*>(params.positions)[work_id]);
  const auto freqs_cis = params.freqs_cis + position * kRopeDim;

  PDLWaitPrimary<kUsePDL>();
  const auto out_loc = params.out_loc[work_id];
  Float2 data, freq;

  // part 1: norm. Each thread owns one 2-elem pack (the `tx`-th).
  // Sum-of-squares is reduced block-wide via per-warp partials.
  {
    __shared__ float partial_sums[kFusedKNumWarps];

    Storage input_vec, weight_vec;
    input_vec.load(input_ptr, tx);
    weight_vec.load(params.kv_weight, tx);
    if (warp_id == kRopeWarp) freq.load(freqs_cis, lane_id);

    float sum_of_squares = 0.0f;
#pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
      const auto x = cast<float>(input_vec[i]);
      sum_of_squares = fmaf(x, x, sum_of_squares);
    }
    const auto warp_sum = warp::reduce_sum(sum_of_squares);
    if (lane_id == 0) partial_sums[warp_id] = warp_sum;
    __syncthreads();
    // Replicate the per-warp partial sums onto all lanes of one warp and
    // reduce. Every group of `kBlockItemNumWarps` lanes ends up with the
    // global sum.
    sum_of_squares = warp::reduce_sum<kFusedKNumWarps>(partial_sums[lane_id % kFusedKNumWarps]);
    const auto norm_factor = math::rsqrt(sum_of_squares / kHeadDim + params.eps);

#pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
      const auto x = cast<float>(input_vec[i]);
      const auto w = cast<float>(weight_vec[i]);
      data[i] = x * norm_factor * w;
    }
  }

  // Before the out_loc check: a row without a KV slot still ropes its query heads.
  if constexpr (kRopeQ) {
    // Query rope, pair j of head h at q[h * stride + kHeadDim - kRopeDim + 2j]: the cross product
    // is rounded, then one fma with the cosine, so the bf16 result is bitwise the Triton flat
    // rope kernel's on gfx950.
    static_assert(std::is_same_v<DType, bf16_t>, "the in-place query rope reads q as bf16 pairs");
    constexpr uint32_t kPairsPerHead = kRopeDim / 2;
    const auto q_row = static_cast<DType*>(params.q) + work_id * params.q_stride_batch + (kHeadDim - kRopeDim);
    const auto n_pairs = params.num_q_heads * kPairsPerHead;
    for (uint32_t p = tx; p < n_pairs; p += kFusedKBlockSize) {
      const auto head = p / kPairsPerHead;
      const auto pair = p % kPairsPerHead;
      auto* ptr = reinterpret_cast<bf16x2_t*>(q_row + head * params.q_stride_head) + pair;
      const auto qv = cast<fp32x2_t>(*ptr);
      const auto cos_v = freqs_cis[2 * pair];
      const auto sin_v = freqs_cis[2 * pair + 1];
      const float rot_real = -__fmul_rn(qv.y, sin_v);
      const float rot_imag = __fmul_rn(qv.x, sin_v);
      const float out_real = fmaf(qv.x, cos_v, rot_real);
      const float out_imag = fmaf(qv.y, cos_v, rot_imag);
      *ptr = cast<bf16x2_t>(fp32x2_t{out_real, out_imag});
    }
  }

  // A negative out_loc marks a slot with no KV write target (e.g. the -1
  // sentinel from the full->SWA translation for out-of-window tokens or
  // padded rows); skip the row instead of writing out of bounds. Checked
  // here, not at the load, so the out_loc prefetch overlaps the norm above.
  if (out_loc < 0) return;

  const auto row = Paged::row(params.kvcache, out_loc);

  if constexpr (kLayout != deepseek_v4::KVLayout::V4) {
    // V4.1 layouts: every dim is quantized, one scale per 32 (fp8) or 16 (fp4) values. The
    // reference rotates in bf16, so round the normed values, rotate, round again, then quantize.
    using Packed = packed_t<DType>;
    PDLTriggerSecondary<kUsePDL>();

    auto rounded = cast<fp32x2_t>(cast<Packed>(fp32x2_t{data[0], data[1]}));
    if (warp_id == kRopeWarp) {
      const auto x_real = rounded.x;
      const auto x_imag = rounded.y;
      const auto freq_real = freq[0];
      const auto freq_imag = freq[1];
      rounded = cast<fp32x2_t>(cast<Packed>(v41_rope_pair(x_real, x_imag, freq_real, freq_imag)));
    }
    const float v[2] = {rounded.x, rounded.y};
    return deepseek_v4::v41::store_row<kLayout>(row.data, row.scale, tx, v);
  }

  const auto value_ptr = row.data;

  PDLTriggerSecondary<kUsePDL>();

  // part 2: rope on warp 7 (BF16 store), per-warp UE8M0 quant + store on warps 0..6.
  if (warp_id == kRopeWarp) {
    const auto x_real = data[0];
    const auto x_imag = data[1];
    const auto freq_real = freq[0];
    const auto freq_imag = freq[1];
    data[0] = x_real * freq_real - x_imag * freq_imag;
    data[1] = x_real * freq_imag + x_imag * freq_real;
    const auto result = cast<bf16x2_t>(fp32x2_t{data[0], data[1]});
    const auto rope_ptr = value_ptr + 448;
    reinterpret_cast<bf16x2_t*>(rope_ptr)[lane_id] = result;
  } else {
    const auto x = data[0];
    const auto y = data[1];
    const auto abs_max = warp::reduce_max(fmaxf(fabs(x), fabs(y)));
    const auto scale_raw = fmaxf(1e-4f, abs_max) / math::FP8_E4M3_MAX;
    const auto scale_ue8m0 = cast_to_ue8m0(scale_raw);
    const auto inv_scale = inv_scale_ue8m0(scale_ue8m0);
    const auto result = pack_fp8(x * inv_scale, y * inv_scale);
    const auto scale_ptr = row.scale;
    reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[tx] = result;
    if (lane_id == 0) static_cast<uint8_t*>(scale_ptr)[warp_id] = scale_ue8m0;
  }
}

// The sum of squares is added in the order of `fused_k_norm_rope_flashmla` (its thread t is
// pair t % 8 of lane t / 8 here), so both kernels write bitwise-equal rows.
constexpr uint32_t kFusedKV41WarpsPerCTA = 4;
// Below this many tokens the block-per-token kernel is as fast (decode, short prefill).
constexpr uint32_t kFusedKV41MinTokens = 2048;

// HIP's __shfl_xor_sync traps if a masked lane has returned, and a returned warp idles half a wave64
SGL_DEVICE float shfl_xor_in_warp(float value, uint32_t lane_mask) {
#ifndef USE_ROCM
  return __shfl_xor_sync(0xffffffffu, value, lane_mask);
#else
  return __shfl_xor(value, lane_mask);
#endif
}

template <
    typename DType,
    int64_t kHeadDim,
    int64_t kRopeDim,
    typename PosT,
    int32_t kPageBits,
    deepseek_v4::KVLayout kLayout,
    bool kUsePDL>
__global__ __launch_bounds__(kFusedKV41WarpsPerCTA* device::kWarpThreads) void fused_k_norm_rope_flashmla_v41(
    const __grid_constant__ FusedKNormRopeFlashMLAParams params) {
  using namespace device;

  constexpr uint32_t kPerLane = kHeadDim / kWarpThreads;
  constexpr uint32_t kPairs = kPerLane / 2;
  constexpr uint32_t kRopeLane = (kHeadDim - kRopeDim) / kPerLane;
  static_assert(kLayout != deepseek_v4::KVLayout::V4);
  static_assert(kHeadDim == 512 && kRopeDim == 64 && kFusedKBlockSize == kWarpThreads * kPairs);
  using Paged = deepseek_v4::PagedKV<kLayout, kPageBits>;
  using Packed = packed_t<DType>;
  using Half = AlignedVector<DType, kPerLane / 2>;
  using Freq = AlignedVector<float, 4>;

  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto work_id = blockIdx.x * kFusedKV41WarpsPerCTA + threadIdx.x / kWarpThreads;
  if (work_id >= params.batch_size) return;

  const auto input_ptr = static_cast<const DType*>(params.kv) + work_id * params.kv_stride_batch;
  const auto position = static_cast<int32_t>(static_cast<const PosT*>(params.positions)[work_id]);

  PDLWaitPrimary<kUsePDL>();
  const auto out_loc = params.out_loc[work_id];

  Half input_vec[2], weight_vec[2];
  Freq freq[kPerLane / 4];
#pragma unroll
  for (uint32_t h = 0; h < 2; ++h) {
    input_vec[h].load(input_ptr, 2 * lane_id + h);
    weight_vec[h].load(params.kv_weight, 2 * lane_id + h);
  }
  if (lane_id >= kRopeLane) {
    const auto freqs_cis = params.freqs_cis + position * kRopeDim + (lane_id - kRopeLane) * kPerLane;
#pragma unroll
    for (uint32_t f = 0; f < kPerLane / 4; ++f)
      freq[f].load(freqs_cis, f);
  }

  float x[kPerLane], sums[kPairs];
#pragma unroll
  for (uint32_t i = 0; i < kPerLane; ++i)
    x[i] = cast<float>(input_vec[i / (kPerLane / 2)][i % (kPerLane / 2)]);
#pragma unroll
  for (uint32_t p = 0; p < kPairs; ++p) {
    float sum_of_squares = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto v = x[2 * p + i];
      sum_of_squares = fmaf(v, v, sum_of_squares);
    }
    sums[p] = sum_of_squares;
  }
  // The reference tree: in-warp masks 16, 8 (lane bits 1, 0 here), then 4, 2, 1 (the pair),
  // then across its warps masks 4, 2, 1 (lane bits 4, 3, 2).
#pragma unroll
  for (uint32_t mask = 2; mask >= 1; mask >>= 1) {
#pragma unroll
    for (uint32_t p = 0; p < kPairs; ++p)
      sums[p] += shfl_xor_in_warp(sums[p], mask);
  }
#pragma unroll
  for (uint32_t half = kPairs / 2; half >= 1; half >>= 1) {
#pragma unroll
    for (uint32_t p = 0; p < half; ++p)
      sums[p] += sums[p + half];
  }
  float sum_of_squares = sums[0];
#pragma unroll
  for (uint32_t mask = 16; mask >= 4; mask >>= 1)
    sum_of_squares += shfl_xor_in_warp(sum_of_squares, mask);
  const auto norm_factor = math::rsqrt(sum_of_squares / kHeadDim + params.eps);

  // As in the reference: round the normed values, rotate the RoPE tail, round again.
  float v[kPerLane];
#pragma unroll
  for (uint32_t p = 0; p < kPairs; ++p) {
    float data[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto w = cast<float>(weight_vec[(2 * p + i) / (kPerLane / 2)][(2 * p + i) % (kPerLane / 2)]);
      data[i] = x[2 * p + i] * norm_factor * w;
    }
    auto rounded = cast<fp32x2_t>(cast<Packed>(fp32x2_t{data[0], data[1]}));
    if (lane_id >= kRopeLane) {
      const auto x_real = rounded.x;
      const auto x_imag = rounded.y;
      const auto freq_real = freq[p / 2][2 * (p % 2)];
      const auto freq_imag = freq[p / 2][2 * (p % 2) + 1];
      rounded = cast<fp32x2_t>(cast<Packed>(v41_rope_pair(x_real, x_imag, freq_real, freq_imag)));
    }
    v[2 * p] = rounded.x;
    v[2 * p + 1] = rounded.y;
  }

  // Warp-uniform: one token per warp, so the store's lane reductions see a full warp.
  if (out_loc < 0) return;
  PDLTriggerSecondary<kUsePDL>();
  const auto row = Paged::row(params.kvcache, out_loc);
  deepseek_v4::v41::store_row<kLayout>(row.data, row.scale, lane_id, v);
}

template <
    typename DType,
    int64_t kHeadDim,
    int64_t kRopeDim,
    uint32_t kPageSize,
    deepseek_v4::KVLayout kLayout,
    bool kUsePDL>
struct FusedKNormRopeFlashMLAKernel {
  static constexpr int32_t kLogPageSize = std::countr_zero(kPageSize);
  static constexpr int64_t kPageBytes = deepseek_v4::kv_page_bytes<kLayout>(kPageSize);
  static_assert(kLayout != deepseek_v4::KVLayout::V4 || kPageBytes == host::div_ceil(584 * kPageSize, 576) * 576);
  static_assert(std::has_single_bit(kPageSize), "kPageSize must be a power of 2");
  static_assert(1 << kLogPageSize == kPageSize);
  static_assert(kHeadDim == 512 && kRopeDim == 64, "FlashMLA layout requires (512, 64)");

  template <typename PosT, bool kRopeQ, bool kQNorm = false>
  static constexpr auto kernel =
      fused_k_norm_rope_flashmla<DType, kHeadDim, kRopeDim, PosT, kLogPageSize, kLayout, kUsePDL, kRopeQ, kQNorm>;
  template <typename PosT>
  static constexpr auto kernel_v41 =
      fused_k_norm_rope_flashmla_v41<DType, kHeadDim, kRopeDim, PosT, kLogPageSize, kLayout, kUsePDL>;

  static void forward(
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kv_weight,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView kvcache,
      float eps) {
    forward_impl<false>(kv, kv_weight, freqs_cis, positions, out_loc, kvcache, eps, nullptr);
  }

  /// `forward` with the same tokens' query heads `q` (B, H, kHeadDim) roped in place (ROCm).
  static void forward_with_q(
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kv_weight,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView kvcache,
      float eps,
      const tvm::ffi::TensorView q) {
    forward_impl<true>(kv, kv_weight, freqs_cis, positions, out_loc, kvcache, eps, &q);
  }

  /// `forward` plus the same tokens' q_lora RMSNorm (q_norm_out, bf16) and its per-32 fp8 e4m3 /
  /// ue8m0 quantization (q_fp8_out, q_scale_out, both uint8) in extra blocks of the launch (ROCm).
  static void forward_with_q_norm(
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kv_weight,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView kvcache,
      float eps,
      const tvm::ffi::TensorView q_lora,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView q_norm_out,
      const tvm::ffi::TensorView q_fp8_out,
      const tvm::ffi::TensorView q_scale_out,
      float q_eps) {
    const tvm::ffi::TensorView qn[5] = {q_lora, q_weight, q_norm_out, q_fp8_out, q_scale_out};
    forward_impl<false, true>(kv, kv_weight, freqs_cis, positions, out_loc, kvcache, eps, nullptr, qn, q_eps);
  }

 private:
  template <bool kRopeQ, bool kQNorm = false>
  static void forward_impl(
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kv_weight,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView kvcache,
      float eps,
      const tvm::ffi::TensorView* q,
      const tvm::ffi::TensorView* qn = nullptr,
      float q_eps = 0.0f) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, kHeadDim})  //
        .with_strides({-1, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(kv);
    TensorMatcher({kHeadDim})  //
        .with_dtype<DType>()
        .with_device(device_)
        .verify(kv_weight);
    TensorMatcher({-1, kRopeDim})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(freqs_cis);
    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);
    TensorMatcher({B})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out_loc);
    TensorMatcher({-1, -1})  //
        .with_strides({kPageBytes, 1})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(kvcache);

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    auto params = FusedKNormRopeFlashMLAParams{
        .kv = kv.data_ptr(),
        .kv_weight = kv_weight.data_ptr(),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .out_loc = static_cast<const int32_t*>(out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .kv_stride_batch = kv.stride(0),
        .batch_size = batch_size,
        .eps = eps,
    };
    if constexpr (kRopeQ) {
      auto H = SymbolicSize{"num_q_heads"};
      TensorMatcher({B, H, kHeadDim})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(*q);
      // The rope pairs are read and written as 4-byte packs.
      RuntimeCheck(q->stride(1) % 2 == 0 && q->stride(0) % 2 == 0, "q strides must be even");
      params.q = q->data_ptr();
      params.q_stride_batch = q->stride(0);
      params.q_stride_head = q->stride(1);
      params.num_q_heads = static_cast<uint32_t>(H.unwrap());
    }
    if constexpr (kQNorm) {
      TensorMatcher({B, kQLoraRank})  //
          .with_strides({-1, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(qn[0]);
      TensorMatcher({kQLoraRank})  //
          .with_dtype<DType>()
          .with_device(device_)
          .verify(qn[1]);
      TensorMatcher({B, kQLoraRank})  //
          .with_strides({kQLoraRank, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(qn[2]);
      TensorMatcher({B, kQLoraRank})  //
          .with_strides({kQLoraRank, 1})
          .with_dtype<uint8_t>()
          .with_device(device_)
          .verify(qn[3]);
      TensorMatcher({B, kQLoraRank / 32})  //
          .with_strides({kQLoraRank / 32, 1})
          .with_dtype<uint8_t>()
          .with_device(device_)
          .verify(qn[4]);
      // the q_lora rows are read as 16-byte packs
      RuntimeCheck(
          qn[0].stride(0) % kQNormVec == 0 && reinterpret_cast<uintptr_t>(qn[0].data_ptr()) % 16 == 0,
          "q_lora rows must be 16-byte aligned");
      params.q_lora = qn[0].data_ptr();
      params.q_weight = qn[1].data_ptr();
      params.q_norm_out = qn[2].data_ptr();
      params.q_fp8_out = static_cast<uint8_t*>(qn[3].data_ptr());
      params.q_scale_out = static_cast<uint8_t*>(qn[4].data_ptr());
      params.q_lora_stride_batch = qn[0].stride(0);
      params.q_eps = q_eps;
      const auto k = pos_dtype.is_type<int32_t>() ? kernel<int32_t, false, true> : kernel<int64_t, false, true>;
      LaunchKernel(2 * batch_size, kFusedKBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(k, params);
      return;
    }
    if constexpr (kLayout != deepseek_v4::KVLayout::V4 && !kRopeQ) {
      if (batch_size >= kFusedKV41MinTokens) {
        const auto k = pos_dtype.is_type<int32_t>() ? kernel_v41<int32_t> : kernel_v41<int64_t>;
        LaunchKernel(
            div_ceil(batch_size, kFusedKV41WarpsPerCTA), kFusedKV41WarpsPerCTA * device::kWarpThreads, device_.unwrap())
            .enable_pdl(kUsePDL)(k, params);
        return;
      }
    }
    const auto k_int32 = kernel<int32_t, kRopeQ>;
    const auto k_int64 = kernel<int64_t, kRopeQ>;
    const auto k = pos_dtype.is_type<int32_t>() ? k_int32 : k_int64;
    LaunchKernel(batch_size, kFusedKBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(k, params);
  }
};

// ============================================================================
// Indexer Q kernel: warp-per-(token, head) RoPE + Hadamard + fp8 act-quant.
// ============================================================================

struct FusedQIndexerRopeHadamardQuantParams {
  const void* __restrict__ q_input;  // (B, num_heads, 128) DType
  void* __restrict__ q_fp8;          // (B, num_heads, 128) fp8_e4m3
  // weights_out[b, h] = weight[b, h] * weight_scale * q_scale[b, h].
  // q_scale is computed internally and not exposed -- the only consumer of
  // it is `weights_out`.
  const void* __restrict__ weight;  // (B, num_heads) DType
  float* __restrict__ weights_out;  // (B, num_heads) fp32 (== (B, H, 1) flat)
  float weight_scale;               // scalar c4_indexer.weight_scale
  // Template-dependent layout:
  //   kRopeFirst=false: (max_pos, 64) fp32 interleaved [cos0, sin0, ...]
  //   kRopeFirst=true : (max_pos, 64) fp32 halves [cos..., sin...]
  const float* __restrict__ rope_cache;
  const void* __restrict__ positions;  // (B,) PosT
  // Row stride for `weight` (caller passes the non-contiguous wk slice directly).
  int64_t weight_stride_batch;
  uint32_t batch_size;
  uint32_t num_heads;
};

// kNeoxStyle pairs dim d with d + 32 instead of adjacent dims (leading-dim rope only).
template <
    typename DType,
    typename PosT,
    bool kUsePDL,
    bool kRopeFirst = false,
    bool kHadamard = true,
    bool kNeoxStyle = false>
Q_KERNEL void fused_q_indexer_rope_hadamard_quant(const __grid_constant__ FusedQIndexerRopeHadamardQuantParams params) {
  static_assert(!kNeoxStyle || kRopeFirst, "NeoX rope is implemented for the leading-dim layout only");
  using namespace device;

  constexpr int64_t kHeadDim = 128;
  constexpr int64_t kRopeDim = 64;
  constexpr int64_t kVecSize = 4;
  constexpr uint32_t kRopeSize = kRopeDim / kVecSize;  // = 16
  static_assert(kHeadDim == kWarpThreads * kVecSize);
  static_assert(kRopeDim == kWarpThreads * 2);
  static_assert(kRopeSize <= kWarpThreads);

  using Storage = AlignedVector<DType, kVecSize>;
  using Float4 = AlignedVector<float, kVecSize>;
  using OutStorage = AlignedVector<fp8x2_e4m3_t, 2>;  // 4 fp8 / lane

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto work_id = blockIdx.x * kFusedQNumWarps + warp_id;
  // V4 ropes the trailing kRopeDim dims (kRopeFirst=false); V3.2 ropes the
  // leading kRopeDim dims (kRopeFirst=true). Select the owning lanes per layout.
  const bool is_rope_lane = kRopeFirst ? (lane_id < kRopeSize) : (lane_id >= kWarpThreads - kRopeSize);

  const uint32_t total_works = params.batch_size * params.num_heads;
  if (work_id >= total_works) return;

  const uint32_t batch_id = work_id / params.num_heads;
  PDLWaitPrimary<kUsePDL>();
  const auto input_ptr = static_cast<const DType*>(params.q_input) + work_id * kHeadDim;
  const auto position = static_cast<int32_t>(static_cast<const PosT*>(params.positions)[batch_id]);
  const auto rope_cache = params.rope_cache + position * kRopeDim;

  // Lane 0 prefetches the weight scalar for this (token, head) work item.
  // Weight is (B, num_heads) DType; we need one scalar per warp -- offload
  // the load to lane 0 only. The multiply + store happens once the q_scale
  // is known (part 4).
  Float4 data, freq, freq_sin;
  const uint32_t head_id = work_id - batch_id * params.num_heads;
  const auto weight_val =
      cast<float>(static_cast<const DType*>(params.weight)[batch_id * params.weight_stride_batch + head_id]);

  // part 1: load (no norm). Each lane owns a 4-elem pack.
  {
    Storage input_vec;
    input_vec.load(input_ptr, lane_id);
    if (is_rope_lane) {
      if constexpr (kNeoxStyle) {
        dsa_indexer::load_neox_cos_sin<kRopeDim>(rope_cache, lane_id, freq, freq_sin);
      } else if constexpr (kRopeFirst) {
        freq = load_rope_first_cos_sin<kRopeDim>(rope_cache, lane_id);
      } else {
        freq.load(rope_cache, lane_id - (kWarpThreads - kRopeSize));
      }
    }
#pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
      data[i] = cast<float>(input_vec[i]);
    }
  }

  // part 2: rope
  if constexpr (kNeoxStyle) {
    dsa_indexer::apply_neox_rope<kRopeSize>(data, freq, freq_sin, lane_id, is_rope_lane);
  } else if (is_rope_lane) {
    const auto x_real = data[0];
    const auto x_imag = data[1];
    const auto y_real = data[2];
    const auto y_imag = data[3];
    const auto fxr = freq[0];
    const auto fxi = freq[1];
    const auto fyr = freq[2];
    const auto fyi = freq[3];
    data[0] = x_real * fxr - x_imag * fxi;
    data[1] = x_real * fxi + x_imag * fxr;
    data[2] = y_real * fyr - y_imag * fyi;
    data[3] = y_real * fyi + y_imag * fyr;
  }

  PDLTriggerSecondary<kUsePDL>();

  // part 3: 128-point Hadamard (2 local stages + 5 cross-lane shfl_xor stages).
  // Same recipe as `fused_norm_rope_indexer`; see comments there for the
  // butterfly invariants and the early-return safety argument. V3.2 omits the
  // rotation (kHadamard=false): it is logit-preserving (H orthonormal, applied
  // to both q and k), so dropping it only trades fp8 quant accuracy.
  if constexpr (kHadamard) {
    {
      const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
      data[0] = a0 + a1;
      data[1] = a0 - a1;
      data[2] = a2 + a3;
      data[3] = a2 - a3;
    }
    {
      const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
      data[0] = a0 + a2;
      data[1] = a1 + a3;
      data[2] = a0 - a2;
      data[3] = a1 - a3;
    }
#pragma unroll
    for (uint32_t mask = 1; mask < kWarpThreads; mask <<= 1) {
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, data[i], mask, kWarpThreads);
        data[i] = (lane_id & mask) ? (other - data[i]) : (data[i] + other);
      }
    }
    const float kHadamardScale = math::rsqrt(static_cast<float>(kHeadDim));
#pragma unroll
    for (int i = 0; i < kVecSize; ++i)
      data[i] *= kHadamardScale;
  }

  {
    float local_max = math::abs(data[0]);
#pragma unroll
    for (int i = 1; i < kVecSize; ++i) {
      local_max = math::max(local_max, math::abs(data[i]));
    }
    const auto abs_max = warp::reduce_max(local_max);
    const auto scale = fmaxf(1e-4f, abs_max) / math::FP8_E4M3_MAX;
    const auto inv_scale = 1.0f / scale;
    OutStorage result;
    result[0] = pack_fp8(data[0] * inv_scale, data[1] * inv_scale);
    result[1] = pack_fp8(data[2] * inv_scale, data[3] * inv_scale);

    // q_fp8 row pointer: 128 fp8 / row = 32 OutStorage / row, one per lane.
    auto out_row = static_cast<uint8_t*>(params.q_fp8) + work_id * kHeadDim;
    result.store(out_row, lane_id);
    params.weights_out[work_id] = weight_val * params.weight_scale * scale;
  }
}

template <typename DType, bool kUsePDL, bool kRopeFirst = false, bool kHadamard = true, bool kNeoxStyle = false>
struct FusedQIndexerRopeHadamardQuantKernel {
  template <typename PosT>
  static constexpr auto kernel =
      fused_q_indexer_rope_hadamard_quant<DType, PosT, kUsePDL, kRopeFirst, kHadamard, kNeoxStyle>;

  static void forward(
      const tvm::ffi::TensorView q_input,
      const tvm::ffi::TensorView q_fp8,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView weights_out,
      double weight_scale,
      const tvm::ffi::TensorView rope_cache,
      const tvm::ffi::TensorView positions) {
    using namespace host;
    constexpr int64_t kHeadDim = 128;
    constexpr int64_t kRopeDim = 64;

    auto B = SymbolicSize{"batch_size"};
    auto H = SymbolicSize{"num_heads"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    // Caller path is `wq_b(q_lora).view(-1, H, D)` -> contiguous; the kernel
    // assumes a flat `(B*H, kHeadDim)` layout for both q_input and q_fp8.
    // Pin the head/innermost strides; assert the batch stride below.
    TensorMatcher({B, H, kHeadDim})  //
        .with_strides({-1, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q_input);
    TensorMatcher({B, H, kHeadDim})  //
        .with_strides({-1, kHeadDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .verify(q_fp8);
    TensorMatcher({B, H})  //
        .with_strides({-1, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(weight);
    TensorMatcher({B, H, 1})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(weights_out);
    TensorMatcher({-1, kRopeDim})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(rope_cache);
    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto num_heads = static_cast<uint32_t>(H.unwrap());
    if (batch_size == 0) return;

    // The kernel computes row pointers as `base + work_id * kHeadDim`, so
    // both inputs must be contiguous in (batch, head, elem) order.
    const int64_t expected_batch_stride = static_cast<int64_t>(num_heads) * kHeadDim;
    RuntimeCheck(
        q_input.stride(0) == expected_batch_stride,
        "q_input must be contiguous (B, H, kHeadDim); got stride[0]=",
        q_input.stride(0));
    RuntimeCheck(
        q_fp8.stride(0) == expected_batch_stride,
        "q_fp8 must be contiguous (B, H, kHeadDim); got stride[0]=",
        q_fp8.stride(0));

    const auto params = FusedQIndexerRopeHadamardQuantParams{
        .q_input = q_input.data_ptr(),
        .q_fp8 = q_fp8.data_ptr(),
        .weight = weight.data_ptr(),
        .weights_out = static_cast<float*>(weights_out.data_ptr()),
        .weight_scale = static_cast<float>(weight_scale),
        .rope_cache = static_cast<const float*>(rope_cache.data_ptr()),
        .positions = positions.data_ptr(),
        .weight_stride_batch = weight.stride(0),
        .batch_size = batch_size,
        .num_heads = num_heads,
    };
    const auto total_works = batch_size * num_heads;
    const auto num_blocks = div_ceil(total_works, kFusedQNumWarps);
    const auto k_int32 = kernel<int32_t>;
    const auto k_int64 = kernel<int64_t>;
    const auto k = pos_dtype.is_type<int32_t>() ? k_int32 : k_int64;
    LaunchKernel(num_blocks, kFusedQBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(k, params);
  }
};

struct FusedQIndexerRopeHadamardFp4QuantParams {
  const void* __restrict__ q_input;
  void* __restrict__ q_fp4;
  int32_t* __restrict__ q_sf;
  const void* __restrict__ weight;
  float* __restrict__ weights_out;
  float weight_scale;
  const float* __restrict__ freqs_cis;
  const void* __restrict__ positions;
  uint32_t batch_size;
  uint32_t num_heads;
};

template <typename DType, typename PosT, bool kUsePDL>
Q_KERNEL void
fused_q_indexer_rope_hadamard_fp4_quant(const __grid_constant__ FusedQIndexerRopeHadamardFp4QuantParams params) {
  using namespace device;

  constexpr int64_t kHeadDim = 128;
  constexpr int64_t kRopeDim = 64;
  constexpr int64_t kVecSize = 4;
  constexpr uint32_t kRopeSize = kRopeDim / kVecSize;
  static_assert(kHeadDim == kWarpThreads * kVecSize);
  static_assert(kRopeDim == kWarpThreads * 2);
  static_assert(kRopeSize <= kWarpThreads);

  using Storage = AlignedVector<DType, kVecSize>;
  using Float4 = AlignedVector<float, kVecSize>;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto work_id = blockIdx.x * kFusedQNumWarps + warp_id;
  const bool is_rope_lane = lane_id >= kWarpThreads - kRopeSize;

  const uint32_t total_works = params.batch_size * params.num_heads;
  if (work_id >= total_works) return;

  const uint32_t batch_id = work_id / params.num_heads;
  const auto input_ptr = static_cast<const DType*>(params.q_input) + work_id * kHeadDim;
  const auto position = static_cast<int32_t>(static_cast<const PosT*>(params.positions)[batch_id]);
  const auto freqs_cis = params.freqs_cis + position * kRopeDim;

  PDLWaitPrimary<kUsePDL>();
  Float4 data, freq;
  const auto weight_val = cast<float>(static_cast<const DType*>(params.weight)[work_id]);

  {
    Storage input_vec;
    input_vec.load(input_ptr, lane_id);
    if (is_rope_lane) freq.load(freqs_cis, lane_id - (kWarpThreads - kRopeSize));
#pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
      data[i] = cast<float>(input_vec[i]);
    }
  }

  if (is_rope_lane) {
    const auto x_real = data[0];
    const auto x_imag = data[1];
    const auto y_real = data[2];
    const auto y_imag = data[3];
    const auto fxr = freq[0];
    const auto fxi = freq[1];
    const auto fyr = freq[2];
    const auto fyi = freq[3];
    data[0] = x_real * fxr - x_imag * fxi;
    data[1] = x_real * fxi + x_imag * fxr;
    data[2] = y_real * fyr - y_imag * fyi;
    data[3] = y_real * fyi + y_imag * fyr;
#pragma unroll
    for (int i = 0; i < kVecSize; ++i)
      data[i] = cast<float>(cast<DType>(data[i]));
  }

  PDLTriggerSecondary<kUsePDL>();

  {
    {
      const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
      data[0] = a0 + a1;
      data[1] = a0 - a1;
      data[2] = a2 + a3;
      data[3] = a2 - a3;
    }
    {
      const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
      data[0] = a0 + a2;
      data[1] = a1 + a3;
      data[2] = a0 - a2;
      data[3] = a1 - a3;
    }
#pragma unroll
    for (uint32_t mask = 1; mask < kWarpThreads; mask <<= 1) {
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, data[i], mask, kWarpThreads);
        data[i] = (lane_id & mask) ? (other - data[i]) : (data[i] + other);
      }
    }
    const float kHadamardScale = math::rsqrt(static_cast<float>(kHeadDim));
#pragma unroll
    for (int i = 0; i < kVecSize; ++i)
      data[i] *= kHadamardScale;
#pragma unroll
    for (int i = 0; i < kVecSize; ++i)
      data[i] = cast<float>(cast<DType>(data[i]));
  }

  {
    float local_max = math::abs(data[0]);
#pragma unroll
    for (int i = 1; i < kVecSize; ++i) {
      local_max = math::max(local_max, math::abs(data[i]));
    }
    local_max = warp::reduce_max<8>(local_max);
    const auto scale_raw = fmaxf(1e-4f, local_max) / 6.0f;
    const auto scale_ue8m0 = static_cast<uint8_t>(cast_to_ue8m0(scale_raw));
    const auto inv_scale = inv_scale_ue8m0(scale_ue8m0);
    const uint8_t packed0 = quant_fp4_e2m1(data[0] * inv_scale) | (quant_fp4_e2m1(data[1] * inv_scale) << 4);
    const uint8_t packed1 = quant_fp4_e2m1(data[2] * inv_scale) | (quant_fp4_e2m1(data[3] * inv_scale) << 4);
    const uint16_t packed = static_cast<uint16_t>(packed0) | (static_cast<uint16_t>(packed1) << 8);
    auto out_row = static_cast<uint8_t*>(params.q_fp4) + work_id * (kHeadDim / 2);
    reinterpret_cast<uint16_t*>(out_row)[lane_id] = packed;
    if ((lane_id & 7) == 0) {
      reinterpret_cast<uint8_t*>(params.q_sf + work_id)[lane_id >> 3] = scale_ue8m0;
    }
    params.weights_out[work_id] = weight_val * params.weight_scale;
  }
}

template <typename DType, bool kUsePDL>
struct FusedQIndexerRopeHadamardFp4QuantKernel {
  template <typename PosT>
  static constexpr auto kernel = fused_q_indexer_rope_hadamard_fp4_quant<DType, PosT, kUsePDL>;

  static void forward(
      const tvm::ffi::TensorView q_input,
      const tvm::ffi::TensorView q_fp4,
      const tvm::ffi::TensorView q_sf,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView weights_out,
      double weight_scale,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions) {
    using namespace host;
    constexpr int64_t kHeadDim = 128;
    constexpr int64_t kRopeDim = 64;
    constexpr int64_t kFp4Dim = kHeadDim / 2;

    auto B = SymbolicSize{"batch_size"};
    auto H = SymbolicSize{"num_heads"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, H, kHeadDim})
        .with_strides({-1, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q_input);
    TensorMatcher({B, H, kFp4Dim})
        .with_strides({-1, kFp4Dim, 1})
        .with_dtype<int8_t>()
        .with_device(device_)
        .verify(q_fp4);
    TensorMatcher({B, H}).with_dtype<int32_t>().with_device(device_).verify(q_sf);
    TensorMatcher({B, H}).with_dtype<DType>().with_device(device_).verify(weight);
    TensorMatcher({B, H, 1}).with_dtype<float>().with_device(device_).verify(weights_out);
    TensorMatcher({-1, kRopeDim}).with_dtype<float>().with_device(device_).verify(freqs_cis);
    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device_).verify(positions);

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto num_heads = static_cast<uint32_t>(H.unwrap());
    if (batch_size == 0) return;

    const int64_t expected_q_stride = static_cast<int64_t>(num_heads) * kHeadDim;
    const int64_t expected_fp4_stride = static_cast<int64_t>(num_heads) * kFp4Dim;
    RuntimeCheck(q_input.stride(0) == expected_q_stride, "q_input must be contiguous");
    RuntimeCheck(q_fp4.stride(0) == expected_fp4_stride, "q_fp4 must be contiguous");
    RuntimeCheck(q_sf.stride(0) == static_cast<int64_t>(num_heads) && q_sf.stride(1) == 1, "q_sf must be contiguous");

    const auto params = FusedQIndexerRopeHadamardFp4QuantParams{
        .q_input = q_input.data_ptr(),
        .q_fp4 = q_fp4.data_ptr(),
        .q_sf = static_cast<int32_t*>(q_sf.data_ptr()),
        .weight = weight.data_ptr(),
        .weights_out = static_cast<float*>(weights_out.data_ptr()),
        .weight_scale = static_cast<float>(weight_scale),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .batch_size = batch_size,
        .num_heads = num_heads,
    };
    const auto total_works = batch_size * num_heads;
    const auto num_blocks = div_ceil(total_works, kFusedQNumWarps);
    const auto k_int32 = kernel<int32_t>;
    const auto k_int64 = kernel<int64_t>;
    const auto k = pos_dtype.is_type<int32_t>() ? k_int32 : k_int64;
    LaunchKernel(num_blocks, kFusedQBlockSize, device_.unwrap()).enable_pdl(kUsePDL)(k, params);
  }
};

// The JIT module names and wrappers spell the layouts as bare enumerators.
using enum deepseek_v4::KVLayout;

}  // namespace sglang
