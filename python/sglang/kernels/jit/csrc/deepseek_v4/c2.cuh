#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp4_utils.cuh>
#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>

#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>

namespace sglang {

using device::math::fast_mod_div_u32_t;

/// \brief Ratio-2 decode compressor: pair-pool, RMSNorm and the main-KV write.
///
/// `kv_input` and `kv_state` rows are `2 * kHeadDim` floats, kv then score.
/// `kv_output` is the pre-RoPE latent, for the index-K branch's `wk`.
struct Compress2DecodeParams {
  const float* __restrict__ kv_input;  // [num_tokens, 2 * kHeadDim] fp32
  /// `CompressStatePool`'s flat `KVAndScore` buffer, `[size, 2 * kHeadDim]` fp32, kv in the low
  /// half and score in the high half; a request's pending pair lives at `req * ring_size + pos % ring_size`.
  float* __restrict__ kv_state;
  bf16_t* __restrict__ kv_output;          // [num_tokens, kHeadDim] bf16, pre-RoPE
  const bf16_t* __restrict__ norm_weight;  // [kHeadDim] bf16
  const float* __restrict__ freqs_cis;     // [max_pos, kRopeDim] fp32, real/imag interleaved
  const void* __restrict__ positions;      // [num_tokens] PosT
  const int64_t* __restrict__ req;         // [num_tokens], req_pool_idx per token
  const void* __restrict__ raw_out_loc;    // [num_tokens] LocT, the FULL slot; 0 marks a padded row
  uint8_t* __restrict__ kvcache;           // [npages, kPageBytes] uint8
  fast_mod_div_u32_t ring_size;            // Positions per request slot in the pair-state ring.
  float eps;
};

/// Elements per thread; 256 threads per token measured fastest on B200 decode batches.
/// At (512, 64) it also keeps the nope/rope split warp-aligned, as the fp8 amax reduction requires.
constexpr uint32_t kC2VecSize = 2;

/// \brief Where a completing row finds its partner, and who parks a pending row.
enum class C2Mode {
  /// One row per request: the partner comes from the ring, a pending row parks there.
  Decode,
  /// `draft_len` consecutive positions per request: `blockIdx.x` is the position inside the
  /// block, `blockIdx.y` the request, and every row but the first takes its partner from the
  /// previous `kv_input` row instead of the ring.
  Verify,
  /// Arbitrary rows, paired as `_low_ratio_pair_partners` pairs them: the partner is the previous
  /// row when it is the same request's previous position, else the ring. A pending row does
  /// nothing here; `c2_prefill_store_kernel` parks the ring rows after this kernel read them.
  Prefill,
};

/// \brief grid = num_tokens (Decode, Prefill) or `draft_len x batch` (Verify),
/// block = kHeadDim / kC2VecSize.
///
/// An odd position completes a group with its even predecessor; an even one parks in the state.
///
/// The three reductions have different widths and are not interchangeable: the RMSNorm
/// statistic spans the row, an fp8 store scale 64 elements, an fp4 block 16.
///
/// kLayout is the cache's page format: V4 and V41 store the fake-quantized value; V41_FP4
/// stores the e2m1 codes and their e4m3 scales directly, so the fp4 rounding happens once.
template <
    C2Mode kMode,
    int64_t kHeadDim,
    int64_t kRopeDim,
    int32_t kPageBits,
    typename PosT,
    typename LocT,
    deepseek_v4::KVLayout kLayout,
    bool kUsePDL>
__global__ __launch_bounds__(kHeadDim / kC2VecSize) void flash_c2_decode_kernel(const Compress2DecodeParams params) {
  using namespace device;
  using deepseek_v4::KVLayout;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::inv_scale_ue8m0;
  using deepseek_v4::fp8::pack_fp8;

  constexpr uint32_t kVecSize = kC2VecSize;
  constexpr uint32_t kCTASize = kHeadDim / kVecSize;
  constexpr int64_t kStride = kHeadDim * 2;
  /// Threads covering the fp8 nope part; the rest carry the bf16 RoPE tail.
  constexpr uint32_t kNopeThreads = (kHeadDim - kRopeDim) / kVecSize;
  constexpr uint32_t kFp8Lanes = 64 / kVecSize;
  constexpr uint32_t kFp4Lanes = deepseek_v4::fp4::kCompressedKVBlockSize / kVecSize;
  using Paged = deepseek_v4::PagedKV<kLayout, kPageBits>;

  static_assert(kHeadDim == (kVecSize * kCTASize));
  static_assert(kCTASize % kWarpThreads == 0);
  static_assert(kNopeThreads % kFp8Lanes == 0, "the nope part must end on an fp8 scale block");
  static_assert(kWarpThreads % kFp8Lanes == 0 && kWarpThreads % kFp4Lanes == 0);
  static_assert(kHeadDim == 512 && kRopeDim == 64, "the FlashMLA layouts require (512, 64)");
  using fp32_vec_t = AlignedVector<float, kVecSize>;
  using bf16_vec_t = AlignedVector<bf16x2_t, kVecSize / 2>;

  const auto tx = threadIdx.x;
  // Verify gives each request a CTA column; decode a flat grid of one row each.
  const auto row = kMode == C2Mode::Verify ? blockIdx.y * gridDim.x + blockIdx.x : blockIdx.x;
  PDLWaitPrimary<kUsePDL>();
  const auto* loc_ptr = static_cast<const LocT*>(params.raw_out_loc);
  const auto* pos_ptr = static_cast<const PosT*>(params.positions);
  const auto raw_out_loc = loc_ptr[row];
  // Prefill rows are many, so a CUDA graph padding row exits before any load.
  // Decode and verify rows are few: every row issues its loads to keep more in flight.
  if constexpr (kMode == C2Mode::Prefill) {
    if (raw_out_loc == 0) return PDLTriggerSecondary<kUsePDL>();
  }
  const auto pos = pos_ptr[row];
  // Prefill leaves a pending row's latent unwritten; its index-K slot is -1, so nothing reads it.
  if constexpr (kMode == C2Mode::Prefill) {
    if ((pos & 1) == 0) return PDLTriggerSecondary<kUsePDL>();
  }
  const auto rid = params.req[row];

  fp32_vec_t kv_new, score_new;
  kv_new.load(params.kv_input + row * kStride, tx);
  score_new.load(params.kv_input + row * kStride, tx + kCTASize);

  const auto ring = static_cast<int64_t>(rid) * params.ring_size;
  const auto write_offset = static_cast<uint32_t>(pos) % params.ring_size;
  const auto read_offset = write_offset == 0 ? params.ring_size - 1 : write_offset - 1;
  const auto write_row = ring + write_offset;
  const auto read_row = ring + read_offset;

  fp32_vec_t kv_old, score_old;
  const float* partner = params.kv_state + read_row * kStride;
  if constexpr (kMode == C2Mode::Verify) {
    if (blockIdx.x != 0) partner = params.kv_input + static_cast<int64_t>(row - 1) * kStride;
  }
  if constexpr (kMode == C2Mode::Prefill) {
    if (row > 0 && params.req[row - 1] == rid && pos_ptr[row - 1] == pos - 1 && loc_ptr[row - 1] != 0) {
      partner = params.kv_input + static_cast<int64_t>(row - 1) * kStride;
    }
  }
  kv_old.load(partner, tx);
  score_old.load(partner, tx + kCTASize);

  if constexpr (kMode != C2Mode::Prefill) {
    // CUDA graph padding case
    if (raw_out_loc == 0) return PDLTriggerSecondary<kUsePDL>();
    if ((pos & 1) == 0) {
      kv_new.store(params.kv_state + write_row * kStride, tx);
      score_new.store(params.kv_state + write_row * kStride, tx + kCTASize);
      return PDLTriggerSecondary<kUsePDL>();
    }
  }

  constexpr uint32_t kNumWarps = kCTASize / kWarpThreads;
  __shared__ float s_warp_sum[kNumWarps];
  fp32_vec_t staged, freq;
  bf16_vec_t weight, out;
  weight.load(params.norm_weight, tx);
  if (tx >= kNopeThreads) freq.load(params.freqs_cis + (pos - 1) * kRopeDim, tx - kNopeThreads);

  // With two scores `exp(-|s0 - s1|)` is the whole softmax: one exp, argument
  // always <= 0, so no max-subtraction pass and no overflow.
#pragma unroll
  for (uint32_t i = 0; i < kVecSize; ++i) {
    const auto delta = score_old[i] - score_new[i];
    const auto scale = expf(-fabsf(delta));
    const auto scale_0 = delta > 0 ? 1.0f : scale;
    const auto scale_1 = delta > 0 ? scale : 1.0f;
    staged[i] = (kv_old[i] * scale_0 + kv_new[i] * scale_1) / (1.0f + scale);
  }

  // `finish` casts to bf16 before the norm, so the sum of squares must see the rounded values.
  float local_sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto packed = fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]};
    const auto [x, y] = cast<fp32x2_t>(cast<bf16x2_t>(packed));
    local_sqrsum += x * x;
    local_sqrsum += y * y;
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }
  const auto warp_sum = warp::reduce_sum(local_sqrsum);
  s_warp_sum[tx / kWarpThreads] = warp_sum;
  __syncthreads();

  float sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kNumWarps; ++i) {
    sqrsum += s_warp_sum[i];
  }
  constexpr float kInvScale = 1.0f / static_cast<float>(kHeadDim);
  const auto norm_factor = math::rsqrt(sqrsum * kInvScale + params.eps);

#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto [wx, wy] = cast<fp32x2_t>(weight[i]);
    const auto x = staged[i * 2 + 0] * norm_factor * wx;
    const auto y = staged[i * 2 + 1] * norm_factor * wy;
    out[i] = cast<bf16x2_t>(fp32x2_t{x, y});
  }
  // The pre-RoPE latent, for the index-K branch's `wk` projection. Published
  // before the trigger because that GEMM is the successor that reads it.
  out.store(params.kv_output, static_cast<int64_t>(row) * kCTASize + tx);
  PDLTriggerSecondary<kUsePDL>();

  // ---- main-KV branch: RoPE tail, fp4 fake-quant, cache store ----
  // Match finish()'s bf16 rounding before RoPE.
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto [x, y] = cast<fp32x2_t>(out[i]);
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }

  if (tx >= kNopeThreads) {
    // Match rope_tail()'s bf16 rounding before fake quantization.
    // Only odd positions reach here; the latent represents `pos - 1`.
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto x_real = staged[i * 2 + 0];
      const auto x_imag = staged[i * 2 + 1];
      const auto f_real = x_real * freq[i * 2 + 0] - x_imag * freq[i * 2 + 1];
      const auto f_imag = x_real * freq[i * 2 + 1] + x_imag * freq[i * 2 + 0];
      const auto rotated = cast<bf16x2_t>(fp32x2_t{f_real, f_imag});
      const auto [r0, r1] = cast<fp32x2_t>(rotated);
      staged[i * 2 + 0] = r0;
      staged[i * 2 + 1] = r1;
    }
  }

  const int32_t out_loc = static_cast<uint32_t>(raw_out_loc) >> 1;
  if constexpr (deepseek_v4::kv_encoding(kLayout) == KVLayout::V41_FP4) {
    // The fp4 cache takes the rotated bf16 value as is: its row quantizer is the fake quant, minus the dequant.
    const auto kv_row = Paged::row(params.kvcache, out_loc);
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  // FP4/E4M3 fake-quant over 16 elements, i.e. kFp4Lanes threads.
  {
    float amax = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      amax = fmaxf(amax, fabsf(staged[i]));
    }
    amax = warp::reduce_max<kFp4Lanes>(amax);
    const auto scale = deepseek_v4::fp4::compressed_kv_scale(amax);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto [x, y] = deepseek_v4::fp4::fake_quant_compressed_kv_x2({staged[i * 2 + 0], staged[i * 2 + 1]}, scale);
      staged[i * 2 + 0] = x;
      staged[i * 2 + 1] = y;
    }
  }

  // `raw_out_loc / ratio`; ratio 2 makes it a shift.
  const auto kv_row = Paged::row(params.kvcache, out_loc);

  if constexpr (deepseek_v4::kv_encoding(kLayout) == KVLayout::V41 || kLayout == KVLayout::UNIFORM_FP8) {
    // FP8 over the whole row, RoPE included; the layout selects the scaling.
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  const auto value_ptr = kv_row.data;

  if (tx >= kNopeThreads) {
    bf16_vec_t rope_out;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      rope_out[i] = cast<bf16x2_t>(fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]});
    }
    rope_out.store(value_ptr + (kHeadDim - kRopeDim), tx - kNopeThreads);
  } else {
    // fp8 e4m3 with one ue8m0 scale per 64 elements.
    auto abs_max = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      abs_max = fmaxf(abs_max, fabsf(staged[i]));
    }
    abs_max = warp::reduce_max<kFp8Lanes>(abs_max);
    const auto scale_ue8m0 = cast_to_ue8m0(fmaxf(1e-4f, abs_max) / math::FP8_E4M3_MAX);
    const auto inv_scale = inv_scale_ue8m0(scale_ue8m0);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[tx * (kVecSize / 2) + i] =
          pack_fp8(staged[i * 2 + 0] * inv_scale, staged[i * 2 + 1] * inv_scale);
    }
    kv_row.scale[tx / kFp8Lanes] = scale_ue8m0;
  }
}

/// \brief Prefill ring write-back, launched after `flash_c2_decode_kernel<C2Mode::Prefill>`.
///
/// Each request's last `ring_size` rows park their `| kv | score |` at `req * ring_size +
/// pos % ring_size` for a later step's first partner. It cannot run inside the pooling kernel:
/// a chunk whose first row is odd and whose last row is even reads and writes the same ring
/// slot. grid = `ring_size x num_reqs`, CTA (k, i) parks the k-th row from the end of request i,
/// one float4 per thread; those rows are consecutive positions, so their slots are distinct.
template <int64_t kHeadDim, typename PosT, typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kHeadDim / 2) void c2_prefill_store_kernel(
    const Compress2DecodeParams params,
    const int32_t* __restrict__ extend_start_loc,
    const int32_t* __restrict__ extend_seq_lens) {
  using namespace device;
  constexpr int64_t kStride = kHeadDim * 2;
  using vec_t = AlignedVector<float, 4>;
  static_assert(kStride == 4 * (kHeadDim / 2));

  // The pooling kernel reads the ring rows this one overwrites.
  PDLWaitPrimary<kUsePDL>();
  const auto bx = static_cast<int32_t>(blockIdx.x);
  const auto len = extend_seq_lens[blockIdx.y];
  const auto start_loc = extend_start_loc[blockIdx.y];
  if (bx >= len) return;
  const auto row = start_loc + (len - 1 - bx);
  const auto rid = params.req[row];
  const auto out = static_cast<const LocT*>(params.raw_out_loc)[row];
  const auto pos = static_cast<uint32_t>(static_cast<const PosT*>(params.positions)[row]);
  const auto dst_row = rid * params.ring_size + pos % params.ring_size;
  if (out == 0) return;
  vec_t buf;
  buf.load(params.kv_input + row * kStride, threadIdx.x);
  PDLTriggerSecondary<kUsePDL>();
  buf.store(params.kv_state + dst_row * kStride, threadIdx.x);
}

/// \brief CP interleave Phase-1 parameters: local/neighbor pair-pool to bf16 over symmetric
/// peer projections, before the 1/8-payload bf16 all-gather.
struct Compress2CpPoolParams {
  const int64_t* __restrict__ symm_proj_ptrs;  // [cp_size] int64 device pointers to [slot_rows, 2 * kHeadDim] fp32
  const float* __restrict__ kv_state;          // [state_rows, 2 * kHeadDim] fp32 (read-only)
  bf16_t* __restrict__ pooled_out;             // [slot_groups, kHeadDim] bf16
  const void* __restrict__ positions;          // [total_tokens] PosT
  const int64_t* __restrict__ req;             // [total_tokens] int64
  const void* __restrict__ raw_out_loc;        // [total_tokens] LocT
  const int32_t* __restrict__ group_rows_r;    // [slot_groups] int32, -1 for padding
  fast_mod_div_u32_t ring_size;
  fast_mod_div_u32_t cp_size;
};

/// \brief CP interleave Phase-2 parameters: RMSNorm, pre-RoPE latent output, RoPE and PagedKV
/// store from the rank-major gathered bf16 pooled pairs.
struct Compress2CpEpilogueParams {
  const bf16_t* __restrict__ gathered_bf16;  // [cp_size * slot_groups, kHeadDim] bf16
  bf16_t* __restrict__ kv_output;            // [out_rows, kHeadDim] bf16, pre-RoPE
  const bf16_t* __restrict__ norm_weight;    // [kHeadDim] bf16
  const float* __restrict__ freqs_cis;       // [max_pos, kRopeDim] fp32, real/imag interleaved
  const void* __restrict__ positions;        // [total_tokens] PosT
  const void* __restrict__ raw_out_loc;      // [total_tokens] LocT
  const int32_t* __restrict__ group_rows;    // [num_groups] int32
  uint8_t* __restrict__ kvcache;             // [npages, kPageBytes] uint8
  int64_t slot_groups;
  fast_mod_div_u32_t cp_size;
  float eps;
  bool compact_output;
};

/// \brief CP interleave Phase 1a: pair-pool this rank's assigned C2 completing groups directly
/// from peer symmetric FP32 projections + local `kv_state` into `[slot_groups, kHeadDim]` bf16.
/// Matches `flash_c2_decode_kernel<C2Mode::Prefill>`'s softmax + bf16 rounding bit for bit.
template <int64_t kHeadDim, typename PosT, typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kHeadDim / kC2VecSize) void c2_cp_local_pool_bf16_kernel(
    const Compress2CpPoolParams params) {
  using namespace device;
  constexpr uint32_t kVecSize = kC2VecSize;
  constexpr uint32_t kCTASize = kHeadDim / kVecSize;
  constexpr int64_t kStride = kHeadDim * 2;
  static_assert(kHeadDim == (kVecSize * kCTASize));
  static_assert(kCTASize % kWarpThreads == 0);
  using fp32_vec_t = AlignedVector<float, kVecSize>;
  using bf16_vec_t = AlignedVector<bf16x2_t, kVecSize / 2>;

  const auto tx = threadIdx.x;
  const auto slot_idx = static_cast<int64_t>(blockIdx.x);
  PDLWaitPrimary<kUsePDL>();

  auto store_zero_row = [&]() {
    bf16_vec_t zero_out;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      zero_out[i] = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
    }
    zero_out.store(params.pooled_out, slot_idx * kCTASize + tx);
  };

  const int32_t row = params.group_rows_r[slot_idx];
  if (row < 0) {
    store_zero_row();
    return PDLTriggerSecondary<kUsePDL>();
  }

  const auto* loc_ptr = static_cast<const LocT*>(params.raw_out_loc);
  const auto* pos_ptr = static_cast<const PosT*>(params.positions);
  const auto raw_out_loc = loc_ptr[row];
  if (raw_out_loc == 0) {
    store_zero_row();
    return PDLTriggerSecondary<kUsePDL>();
  }
  const auto pos = pos_ptr[row];
  if ((pos & 1) == 0) {
    store_zero_row();
    return PDLTriggerSecondary<kUsePDL>();
  }
  const auto rid = params.req[row];

  const auto* const* symm_ptrs = reinterpret_cast<const float* const*>(params.symm_proj_ptrs);
  const auto [new_local_row, new_owner] = math::div(static_cast<uint32_t>(row), params.cp_size);
  const float* new_ptr = symm_ptrs[new_owner] + static_cast<int64_t>(new_local_row) * kStride;

  fp32_vec_t kv_new, score_new;
  kv_new.load(new_ptr, tx);
  score_new.load(new_ptr, tx + kCTASize);

  const auto ring = static_cast<int64_t>(rid) * params.ring_size;
  const auto write_offset = static_cast<uint32_t>(pos) % params.ring_size;
  const auto read_offset = write_offset == 0 ? params.ring_size - 1 : write_offset - 1;
  const auto read_row = ring + read_offset;

  fp32_vec_t kv_old, score_old;
  const float* partner = params.kv_state + read_row * kStride;
  if (row > 0 && params.req[row - 1] == rid && pos_ptr[row - 1] == pos - 1 && loc_ptr[row - 1] != 0) {
    const auto [prev_local_row, prev_owner] = math::div(static_cast<uint32_t>(row - 1), params.cp_size);
    partner = symm_ptrs[prev_owner] + static_cast<int64_t>(prev_local_row) * kStride;
  }
  kv_old.load(partner, tx);
  score_old.load(partner, tx + kCTASize);

  fp32_vec_t staged;
#pragma unroll
  for (uint32_t i = 0; i < kVecSize; ++i) {
    const auto delta = score_old[i] - score_new[i];
    const auto scale = expf(-fabsf(delta));
    const auto scale_0 = delta > 0 ? 1.0f : scale;
    const auto scale_1 = delta > 0 ? scale : 1.0f;
    staged[i] = (kv_old[i] * scale_0 + kv_new[i] * scale_1) / (1.0f + scale);
  }

  bf16_vec_t pooled;
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto packed = fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]};
    pooled[i] = cast<bf16x2_t>(packed);
  }
  pooled.store(params.pooled_out, slot_idx * kCTASize + tx);
  PDLTriggerSecondary<kUsePDL>();
}

/// \brief CP interleave Phase 1b: park each request's last `ring_size` rows from symmetric
/// peer FP32 projections into `kv_state`, launched after `c2_cp_local_pool_bf16_kernel`.
template <int64_t kHeadDim, typename PosT, typename LocT, bool kUsePDL>
__global__ __launch_bounds__(kHeadDim / 2) void c2_cp_prefill_store_tail_kernel(
    const int64_t* __restrict__ symm_proj_ptrs,
    float* __restrict__ kv_state,
    const void* __restrict__ positions,
    const int64_t* __restrict__ req,
    const void* __restrict__ raw_out_loc,
    const int32_t* __restrict__ extend_start_loc,
    const int32_t* __restrict__ extend_seq_lens,
    const fast_mod_div_u32_t ring_size,
    const fast_mod_div_u32_t cp_size) {
  using namespace device;
  constexpr int64_t kStride = kHeadDim * 2;
  using vec_t = AlignedVector<float, 4>;
  static_assert(kStride == 4 * (kHeadDim / 2));

  // The pooling kernel reads the ring rows this one overwrites.
  PDLWaitPrimary<kUsePDL>();
  const auto bx = static_cast<int32_t>(blockIdx.x);
  const auto len = extend_seq_lens[blockIdx.y];
  const auto start_loc = extend_start_loc[blockIdx.y];
  if (bx >= len) return;
  const auto row = start_loc + (len - 1 - bx);
  const auto rid = req[row];
  const auto out = static_cast<const LocT*>(raw_out_loc)[row];
  const auto pos = static_cast<uint32_t>(static_cast<const PosT*>(positions)[row]);
  const auto dst_row = rid * ring_size + pos % ring_size;
  if (out == 0) return;

  const auto* const* symm_ptrs = reinterpret_cast<const float* const*>(symm_proj_ptrs);
  const auto [local_row, owner] = math::div(static_cast<uint32_t>(row), cp_size);
  vec_t buf;
  buf.load(symm_ptrs[owner] + static_cast<int64_t>(local_row) * kStride, threadIdx.x);
  PDLTriggerSecondary<kUsePDL>();
  buf.store(kv_state + dst_row * kStride, threadIdx.x);
}

/// \brief CP interleave Phase 2: RMSNorm, pre-RoPE latent publish, RoPE, and PagedKV store
/// over the `G` completed C2 groups gathered in rank-major `[cp_size * slot_groups, kHeadDim]`.
template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    int32_t kPageBits,
    typename PosT,
    typename LocT,
    deepseek_v4::KVLayout kLayout,
    bool kUsePDL>
__global__ __launch_bounds__(kHeadDim / kC2VecSize) void c2_cp_epilogue_norm_rope_store_kernel(
    const Compress2CpEpilogueParams params) {
  using namespace device;
  using deepseek_v4::KVLayout;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::inv_scale_ue8m0;
  using deepseek_v4::fp8::pack_fp8;

  constexpr uint32_t kVecSize = kC2VecSize;
  constexpr uint32_t kCTASize = kHeadDim / kVecSize;
  constexpr uint32_t kNopeThreads = (kHeadDim - kRopeDim) / kVecSize;
  constexpr uint32_t kFp8Lanes = 64 / kVecSize;
  constexpr uint32_t kFp4Lanes = deepseek_v4::fp4::kCompressedKVBlockSize / kVecSize;
  using Paged = deepseek_v4::PagedKV<kLayout, kPageBits>;

  static_assert(kHeadDim == (kVecSize * kCTASize));
  static_assert(kCTASize % kWarpThreads == 0);
  static_assert(kNopeThreads % kFp8Lanes == 0, "the nope part must end on an fp8 scale block");
  static_assert(kWarpThreads % kFp8Lanes == 0 && kWarpThreads % kFp4Lanes == 0);
  static_assert(kHeadDim == 512 && kRopeDim == 64, "the FlashMLA layouts require (512, 64)");
  using fp32_vec_t = AlignedVector<float, kVecSize>;
  using bf16_vec_t = AlignedVector<bf16x2_t, kVecSize / 2>;

  const auto tx = threadIdx.x;
  const auto g = static_cast<uint32_t>(blockIdx.x);
  PDLWaitPrimary<kUsePDL>();

  const int32_t row = params.group_rows[g];
  const int64_t dst_latent_row = params.compact_output ? static_cast<int64_t>(g) : static_cast<int64_t>(row);
  const auto* loc_ptr = static_cast<const LocT*>(params.raw_out_loc);
  const auto* pos_ptr = static_cast<const PosT*>(params.positions);
  auto maybe_store_compact_zero = [&]() {
    if (params.compact_output) {
      bf16_vec_t zero_out;
#pragma unroll
      for (uint32_t i = 0; i < kVecSize / 2; ++i) {
        zero_out[i] = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
      }
      zero_out.store(params.kv_output, dst_latent_row * kCTASize + tx);
    }
  };
  const auto raw_out_loc = loc_ptr[row];
  if (raw_out_loc == 0) {
    maybe_store_compact_zero();
    return PDLTriggerSecondary<kUsePDL>();
  }
  const auto pos = pos_ptr[row];
  if ((pos & 1) == 0) {
    maybe_store_compact_zero();
    return PDLTriggerSecondary<kUsePDL>();
  }

  const auto [slot_in_rank, owner_rank] = math::div(g, params.cp_size);
  const int64_t src_idx = static_cast<int64_t>(owner_rank) * params.slot_groups + static_cast<int64_t>(slot_in_rank);

  constexpr uint32_t kNumWarps = kCTASize / kWarpThreads;
  __shared__ float s_warp_sum[kNumWarps];
  fp32_vec_t staged, freq;
  bf16_vec_t pooled, weight, out;
  pooled.load(params.gathered_bf16, src_idx * kCTASize + tx);
  weight.load(params.norm_weight, tx);
  if (tx >= kNopeThreads) {
    freq.load(params.freqs_cis + static_cast<int64_t>(pos - 1) * kRopeDim, tx - kNopeThreads);
  }

  float local_sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto [x, y] = cast<fp32x2_t>(pooled[i]);
    local_sqrsum += x * x;
    local_sqrsum += y * y;
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }
  const auto warp_sum = warp::reduce_sum(local_sqrsum);
  s_warp_sum[tx / kWarpThreads] = warp_sum;
  __syncthreads();

  float sqrsum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kNumWarps; ++i) {
    sqrsum += s_warp_sum[i];
  }
  constexpr float kInvScale = 1.0f / static_cast<float>(kHeadDim);
  const auto norm_factor = math::rsqrt(sqrsum * kInvScale + params.eps);

#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto [wx, wy] = cast<fp32x2_t>(weight[i]);
    const auto x = staged[i * 2 + 0] * norm_factor * wx;
    const auto y = staged[i * 2 + 1] * norm_factor * wy;
    out[i] = cast<bf16x2_t>(fp32x2_t{x, y});
  }
  out.store(params.kv_output, dst_latent_row * kCTASize + tx);
  PDLTriggerSecondary<kUsePDL>();

  // ---- main-KV branch: RoPE tail, fp4 fake-quant, cache store ----
#pragma unroll
  for (uint32_t i = 0; i < kVecSize / 2; ++i) {
    const auto [x, y] = cast<fp32x2_t>(out[i]);
    staged[i * 2 + 0] = x;
    staged[i * 2 + 1] = y;
  }

  if (tx >= kNopeThreads) {
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto x_real = staged[i * 2 + 0];
      const auto x_imag = staged[i * 2 + 1];
      const auto f_real = x_real * freq[i * 2 + 0] - x_imag * freq[i * 2 + 1];
      const auto f_imag = x_real * freq[i * 2 + 1] + x_imag * freq[i * 2 + 0];
      const auto rotated = cast<bf16x2_t>(fp32x2_t{f_real, f_imag});
      const auto [r0, r1] = cast<fp32x2_t>(rotated);
      staged[i * 2 + 0] = r0;
      staged[i * 2 + 1] = r1;
    }
  }

  const int32_t out_loc = static_cast<uint32_t>(raw_out_loc) >> 1;
  if constexpr (deepseek_v4::kv_encoding(kLayout) == KVLayout::V41_FP4) {
    const auto kv_row = Paged::row(params.kvcache, out_loc);
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  {
    float amax = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      amax = fmaxf(amax, fabsf(staged[i]));
    }
    amax = warp::reduce_max<kFp4Lanes>(amax);
    const auto scale = deepseek_v4::fp4::compressed_kv_scale(amax);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      const auto [x, y] = deepseek_v4::fp4::fake_quant_compressed_kv_x2({staged[i * 2 + 0], staged[i * 2 + 1]}, scale);
      staged[i * 2 + 0] = x;
      staged[i * 2 + 1] = y;
    }
  }

  const auto kv_row = Paged::row(params.kvcache, out_loc);

  if constexpr (deepseek_v4::kv_encoding(kLayout) == KVLayout::V41 || kLayout == KVLayout::UNIFORM_FP8) {
    return deepseek_v4::v41::store_row<kLayout>(kv_row.data, kv_row.scale, tx, staged);
  }

  const auto value_ptr = kv_row.data;

  if (tx >= kNopeThreads) {
    bf16_vec_t rope_out;
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      rope_out[i] = cast<bf16x2_t>(fp32x2_t{staged[i * 2 + 0], staged[i * 2 + 1]});
    }
    rope_out.store(value_ptr + (kHeadDim - kRopeDim), tx - kNopeThreads);
  } else {
    auto abs_max = fabsf(staged[0]);
#pragma unroll
    for (uint32_t i = 1; i < kVecSize; ++i) {
      abs_max = fmaxf(abs_max, fabsf(staged[i]));
    }
    abs_max = warp::reduce_max<kFp8Lanes>(abs_max);
    const auto scale_ue8m0 = cast_to_ue8m0(fmaxf(1e-4f, abs_max) / math::FP8_E4M3_MAX);
    const auto inv_scale = inv_scale_ue8m0(scale_ue8m0);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize / 2; ++i) {
      reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[tx * (kVecSize / 2) + i] =
          pack_fp8(staged[i * 2 + 0] * inv_scale, staged[i * 2 + 1] * inv_scale);
    }
    kv_row.scale[tx / kFp8Lanes] = scale_ue8m0;
  }
}

template <int64_t kHeadDim, bool kUsePDL>
struct FlashCompress2CpPoolKernel {
  static constexpr uint32_t kBlockSize = kHeadDim / kC2VecSize;
  static_assert(kHeadDim % (4 * device::kWarpThreads) == 0, "head_dim must be a multiple of 128");

  template <typename PosT, typename LocT>
  static constexpr auto pool_kernel = c2_cp_local_pool_bf16_kernel<kHeadDim, PosT, LocT, kUsePDL>;
  template <typename PosT, typename LocT>
  static constexpr auto store_tail_kernel = c2_cp_prefill_store_tail_kernel<kHeadDim, PosT, LocT, kUsePDL>;

  static auto select_pool(const bool pos_i32, const bool loc_i32) {
    if (pos_i32) return loc_i32 ? pool_kernel<int32_t, int32_t> : pool_kernel<int32_t, int64_t>;
    return loc_i32 ? pool_kernel<int64_t, int32_t> : pool_kernel<int64_t, int64_t>;
  }

  static auto select_store_tail(const bool pos_i32, const bool loc_i32) {
    if (pos_i32) return loc_i32 ? store_tail_kernel<int32_t, int32_t> : store_tail_kernel<int32_t, int64_t>;
    return loc_i32 ? store_tail_kernel<int64_t, int32_t> : store_tail_kernel<int64_t, int64_t>;
  }

  static void run_cp_pool_and_store(
      const tvm::ffi::TensorView symm_proj_ptrs,
      const tvm::ffi::TensorView kv_state,
      const tvm::ffi::TensorView pooled_out,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView req,
      const tvm::ffi::TensorView raw_out_loc,
      const tvm::ffi::TensorView group_rows_r,
      const tvm::ffi::TensorView extend_start_loc,
      const tvm::ffi::TensorView extend_seq_lens,
      const int64_t ring_size) {
    using namespace host;
    auto W = SymbolicSize{"cp_size"};
    auto S = SymbolicSize{"slot_groups"};
    auto N = SymbolicSize{"total_tokens"};
    auto B = SymbolicSize{"num_reqs"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({W}).with_dtype<int64_t>().with_device(device_).verify(symm_proj_ptrs);
    TensorMatcher({-1, kHeadDim * 2}).with_dtype<fp32_t>().with_device(device_).verify(kv_state);
    TensorMatcher({S, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(pooled_out);

    auto pos_dtype = SymbolicDType{};
    auto loc_dtype = SymbolicDType{};
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device_).verify(positions);
    TensorMatcher({N}).with_dtype<int64_t>().with_device(device_).verify(req);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(raw_out_loc);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(group_rows_r);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(extend_start_loc);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(extend_seq_lens);

    const auto cp_size = static_cast<uint32_t>(W.unwrap());
    const auto slot_groups = static_cast<uint32_t>(S.unwrap());
    const auto total_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_reqs = static_cast<uint32_t>(B.unwrap());
    CHECK_HOST(cp_size > 0 && ring_size > 0);
    if (total_tokens == 0 && slot_groups == 0) return;

    const auto ring_div = static_cast<fast_mod_div_u32_t>(ring_size);
    const auto cp_div = static_cast<fast_mod_div_u32_t>(cp_size);
    const auto pos_i32 = pos_dtype.is_type<int32_t>();
    const auto loc_i32 = loc_dtype.is_type<int32_t>();

    if (slot_groups > 0) {
      const auto pool_params = Compress2CpPoolParams{
          .symm_proj_ptrs = static_cast<const int64_t*>(symm_proj_ptrs.data_ptr()),
          .kv_state = static_cast<const float*>(kv_state.data_ptr()),
          .pooled_out = static_cast<bf16_t*>(pooled_out.data_ptr()),
          .positions = positions.data_ptr(),
          .req = static_cast<const int64_t*>(req.data_ptr()),
          .raw_out_loc = raw_out_loc.data_ptr(),
          .group_rows_r = static_cast<const int32_t*>(group_rows_r.data_ptr()),
          .ring_size = ring_div,
          .cp_size = cp_div,
      };
      const auto k = select_pool(pos_i32, loc_i32);
      LaunchKernel(slot_groups, kBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(k, pool_params);
    }

    if (num_reqs > 0 && total_tokens > 0) {
      const auto store = select_store_tail(pos_i32, loc_i32);
      const auto grid = dim3{static_cast<uint32_t>(ring_size), num_reqs};
      LaunchKernel(grid, kHeadDim / 2, device_.unwrap())  //
          .enable_pdl(kUsePDL)(
              store,
              static_cast<const int64_t*>(symm_proj_ptrs.data_ptr()),
              static_cast<float*>(kv_state.data_ptr()),
              positions.data_ptr(),
              static_cast<const int64_t*>(req.data_ptr()),
              raw_out_loc.data_ptr(),
              static_cast<const int32_t*>(extend_start_loc.data_ptr()),
              static_cast<const int32_t*>(extend_seq_lens.data_ptr()),
              ring_div,
              cp_div);
    }
  }
};

template <int64_t kHeadDim, int64_t kRopeDim, uint32_t kPageSize, deepseek_v4::KVLayout kLayout, bool kUsePDL>
struct FlashCompress2Kernel {
  static constexpr uint32_t kBlockSize = kHeadDim / kC2VecSize;
  static constexpr int32_t kPageBits = std::bit_width(kPageSize) - 1;
  static constexpr int64_t kPageBytes = deepseek_v4::kv_page_bytes<kLayout>(kPageSize);
  static_assert(kLayout != deepseek_v4::KVLayout::V4 || kPageBytes == host::div_ceil(584ll * kPageSize, 576) * 576);
  template <C2Mode kMode, typename PosT, typename LocT>
  static constexpr auto kernel =
      flash_c2_decode_kernel<kMode, kHeadDim, kRopeDim, kPageBits, PosT, LocT, kLayout, kUsePDL>;
  template <typename PosT, typename LocT>
  static constexpr auto store_kernel = c2_prefill_store_kernel<kHeadDim, PosT, LocT, kUsePDL>;
  template <typename PosT, typename LocT>
  static constexpr auto cp_epilogue_kernel =
      c2_cp_epilogue_norm_rope_store_kernel<kHeadDim, kRopeDim, kPageBits, PosT, LocT, kLayout, kUsePDL>;

  /// \brief The (`positions`, `raw_out_loc`) dtype pair, resolved at run time.
  template <C2Mode kMode>
  static auto select(const bool pos_i32, const bool loc_i32) {
    if (pos_i32) return loc_i32 ? kernel<kMode, int32_t, int32_t> : kernel<kMode, int32_t, int64_t>;
    return loc_i32 ? kernel<kMode, int64_t, int32_t> : kernel<kMode, int64_t, int64_t>;
  }

  static auto select_store(const bool pos_i32, const bool loc_i32) {
    if (pos_i32) return loc_i32 ? store_kernel<int32_t, int32_t> : store_kernel<int32_t, int64_t>;
    return loc_i32 ? store_kernel<int64_t, int32_t> : store_kernel<int64_t, int64_t>;
  }

  static auto select_cp_epilogue(const bool pos_i32, const bool loc_i32) {
    if (pos_i32) return loc_i32 ? cp_epilogue_kernel<int32_t, int32_t> : cp_epilogue_kernel<int32_t, int64_t>;
    return loc_i32 ? cp_epilogue_kernel<int64_t, int32_t> : cp_epilogue_kernel<int64_t, int64_t>;
  }

  // The sum of squares reduces through a fixed-size shared array, so the CTA must be whole warps.
  static_assert(kHeadDim % (4 * device::kWarpThreads) == 0, "head_dim must be a multiple of 128");
  static_assert(std::has_single_bit(kPageSize), "the page/slot split needs a power-of-two page");

  /// \brief `run_decode_fusion` for a target-verify block.
  ///
  /// `draft_len` consecutive positions per request, request-major, which the
  /// grid reproduces as `draft_len x batch`.
  static void run_decode_fusion(
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_state,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView req,
      const tvm::ffi::TensorView raw_out_loc,
      const float eps,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView kvcache,
      const int64_t ring_size,
      const int64_t draft_len) {
    launch<false>(
        kv_input,
        kv_state,
        kv_output,
        norm_weight,
        positions,
        req,
        raw_out_loc,
        eps,
        ring_size,
        freqs_cis,
        kvcache,
        draft_len);
  }

  /// \brief The extend-batch pooling kernel, then the ring write-back.
  ///
  /// Rows may mix requests, prefix offsets and padding; a pending (even) row's `kv_output`
  /// row is left unwritten. `extend_start_loc` / `extend_seq_lens` are int32 `[num_reqs]`:
  /// request i owns rows `[start[i], start[i] + len[i])`; zero-length requests are skipped.
  static void run_prefill_fusion(
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_state,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView req,
      const tvm::ffi::TensorView raw_out_loc,
      const float eps,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView kvcache,
      const int64_t ring_size,
      const tvm::ffi::TensorView extend_start_loc,
      const tvm::ffi::TensorView extend_seq_lens) {
    using namespace host;
    auto B = SymbolicSize{"num_reqs"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(extend_start_loc);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(extend_seq_lens);
    const auto requests = StoreRequests{
        .extend_start_loc = static_cast<const int32_t*>(extend_start_loc.data_ptr()),
        .extend_seq_lens = static_cast<const int32_t*>(extend_seq_lens.data_ptr()),
        .num_reqs = static_cast<uint32_t>(B.unwrap()),
    };
    launch<true>(
        kv_input,
        kv_state,
        kv_output,
        norm_weight,
        positions,
        req,
        raw_out_loc,
        eps,
        ring_size,
        freqs_cis,
        kvcache,
        1,
        &requests);
  }

  /// \brief CP interleave Phase-2 epilogue over rank-major gathered bf16 pooled pairs.
  static void run_cp_epilogue(
      const tvm::ffi::TensorView gathered_bf16,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView raw_out_loc,
      const tvm::ffi::TensorView group_rows,
      const float eps,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView kvcache,
      const int64_t slot_groups,
      const int64_t cp_size,
      const bool compact_output) {
    using namespace host;
    auto N = SymbolicSize{"total_tokens"};
    auto G = SymbolicSize{"num_groups"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    CHECK_HOST(cp_size > 0 && slot_groups > 0);
    TensorMatcher({cp_size * slot_groups, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(gathered_bf16);
    TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);

    auto pos_dtype = SymbolicDType{};
    auto loc_dtype = SymbolicDType{};
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device_).verify(positions);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(raw_out_loc);
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device_).verify(group_rows);

    const int64_t expected_out_rows =
        compact_output ? static_cast<int64_t>(G.unwrap()) : static_cast<int64_t>(N.unwrap());
    TensorMatcher({expected_out_rows, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(kv_output);

    TensorMatcher({-1, kRopeDim}).with_dtype<fp32_t>().with_device(device_).verify(freqs_cis);
    TensorMatcher({-1, kPageBytes}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(device_).verify(kvcache);

    const auto num_groups = static_cast<uint32_t>(G.unwrap());
    if (num_groups == 0) return;
    CHECK_HOST(static_cast<int64_t>(num_groups) <= cp_size * slot_groups);

    const auto params = Compress2CpEpilogueParams{
        .gathered_bf16 = static_cast<const bf16_t*>(gathered_bf16.data_ptr()),
        .kv_output = static_cast<bf16_t*>(kv_output.data_ptr()),
        .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .raw_out_loc = raw_out_loc.data_ptr(),
        .group_rows = static_cast<const int32_t*>(group_rows.data_ptr()),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .slot_groups = slot_groups,
        .cp_size = static_cast<fast_mod_div_u32_t>(cp_size),
        .eps = eps,
        .compact_output = compact_output,
    };
    const auto pos_i32 = pos_dtype.is_type<int32_t>();
    const auto loc_i32 = loc_dtype.is_type<int32_t>();
    const auto k = select_cp_epilogue(pos_i32, loc_i32);
    LaunchKernel(num_groups, kBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(k, params);
  }

 private:
  struct StoreRequests {
    const int32_t* extend_start_loc;
    const int32_t* extend_seq_lens;
    uint32_t num_reqs;
  };

  /// \tparam kPrefill `C2Mode::Prefill` plus the ring write-back of `requests`; otherwise
  /// Decode, or Verify when `draft_len > 1`.
  template <bool kPrefill>
  static void launch(
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_state,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView req,
      const tvm::ffi::TensorView raw_out_loc,
      const float eps,
      const int64_t ring_size,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView kvcache,
      const int64_t draft_len,
      const StoreRequests* requests = nullptr) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({N, kHeadDim * 2}).with_dtype<fp32_t>().with_device(device_).verify(kv_input);
    TensorMatcher({-1, kHeadDim * 2}).with_dtype<fp32_t>().with_device(device_).verify(kv_state);
    // Only rows that complete a group are written.
    TensorMatcher({N, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(kv_output);
    TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
    // Metadata retains its original dtypes: the scheduler uses int64 locations,
    // while callers may also supply int32 locations and positions.
    auto pos_dtype = SymbolicDType{};
    auto loc_dtype = SymbolicDType{};
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device_).verify(positions);
    TensorMatcher({N}).with_dtype<int64_t>().with_device(device_).verify(req);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(raw_out_loc);

    // Real/imag interleaved, so the trailing dim is kRopeDim, not kRopeDim / 2.
    TensorMatcher({-1, kRopeDim}).with_dtype<fp32_t>().with_device(device_).verify(freqs_cis);
    // The pool allocates the buffer as uint8 and hands it out viewed as its
    // fp8 dtype (`get_extra_key_buffer`); both are one byte per element.
    TensorMatcher({-1, kPageBytes}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(device_).verify(kvcache);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    const auto is_verify = !kPrefill && draft_len > 1;
    CHECK_HOST(ring_size > 0 && draft_len >= 1);
    CHECK_HOST(!is_verify || num_tokens % draft_len == 0);
    CHECK_HOST(!is_verify || ring_size > draft_len)
        << "the pair-state ring (" << ring_size << ") must be wider than the draft length (" << draft_len << ")";
    const auto params = Compress2DecodeParams{
        .kv_input = static_cast<const float*>(kv_input.data_ptr()),
        .kv_state = static_cast<float*>(kv_state.data_ptr()),
        .kv_output = static_cast<bf16_t*>(kv_output.data_ptr()),
        .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .req = static_cast<const int64_t*>(req.data_ptr()),
        .raw_out_loc = raw_out_loc.data_ptr(),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .ring_size = static_cast<fast_mod_div_u32_t>(ring_size),
        .eps = eps,
    };
    // `LaunchKernel` is move-only, so each arm builds its own.
    const auto pos_i32 = pos_dtype.is_type<int32_t>();
    const auto loc_i32 = loc_dtype.is_type<int32_t>();
    if constexpr (kPrefill) {
      const auto k = select<C2Mode::Prefill>(pos_i32, loc_i32);
      LaunchKernel(num_tokens, kBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(k, params);
      if (requests->num_reqs == 0) return;
      const auto store = select_store(pos_i32, loc_i32);
      const auto grid = dim3{static_cast<uint32_t>(ring_size), requests->num_reqs};
      LaunchKernel(grid, kHeadDim / 2, device_.unwrap())  //
          .enable_pdl(kUsePDL)(store, params, requests->extend_start_loc, requests->extend_seq_lens);
    } else if (is_verify) {
      const auto block = static_cast<uint32_t>(draft_len);
      const auto k = select<C2Mode::Verify>(pos_i32, loc_i32);
      LaunchKernel(dim3{block, num_tokens / block}, kBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(k, params);
    } else {
      const auto k = select<C2Mode::Decode>(pos_i32, loc_i32);
      LaunchKernel(num_tokens, kBlockSize, device_.unwrap())  //
          .enable_pdl(kUsePDL)(k, params);
    }
  }
};

// The JIT module names and wrappers spell the layouts as bare enumerators.
using enum deepseek_v4::KVLayout;

}  // namespace sglang
