// gfx950 (MI355X) radix-select top-k, used by fast_topk() on that GPU only.
// Same contract as fast_topk.cuh (largest kTopK scores of each ragged row, indices relative to
// row_starts[b], -1 fill for short rows, order and ties at the k-th value unspecified), with
// wave64 register-resident row kernels. The deterministic mode stays on fast_topk.cuh.
// Radix-select fast top-k with the AOT fast_topk_v2 semantics: for each row b,
// select the kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b])
// and write their indices relative to row_starts[b]; order within a row is unspecified.
// Without row_starts, every row starts at 0.
#ifndef USE_ROCM
#error "fast_topk_gfx95.cuh is HIP-only; use fast_topk.cuh"
#endif
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// Each radix pass needs at most ~kTopK candidates in the threshold bin, so
// 4K entries per round (2 rounds = 8K entries = 32KB) is sufficient.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
  int32_t ncols;  // L: columns of score (every row's readable extent)
  int32_t nrows;  // B: rows; blocks >= nrows (register kernel only) are L2 prefetchers
};

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += blockDim.x) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void
radix_select_topk_smem(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[kTopK - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (pos < int(SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Register-resident fast path (rows with kTopK < length, length + 3 <= kMaxVec * 4 * kThreadsPerBlock).
//  1. every thread loads its float4 slices of the row into registers as order-preserving keys
//     (key 0 marks "no element"; no finite float maps to 0);
//  2. pivot: the kTopK-th largest of the 4*kThreadsPerBlock group maxima (group = one float4
//     lane of one thread), refined to a key prefix and rounded down -> at least kTopK row
//     elements are >= pivot (each of >= kTopK non-empty groups owns one);
//  3. compact the elements >= pivot into shared memory (block prefix scan, no hot atomics);
//  4. exact radix select over the (few) candidates with data-adaptive 8-bit windows, then emit.
// Falls back to radix_select_topk when the candidate set exceeds kCandCap.
constexpr int kWave = 64;
constexpr int kNumWaves = kThreadsPerBlock / kWave;
constexpr int kCandCap = 4096;  // keys + idx = 2 * 4096 ints = the 32KB dynamic buffer
constexpr int kCandPerThread = kCandCap / kThreadsPerBlock;
constexpr int kMaxVec = 16;
constexpr int kRegMinLength =
    4096;  // shorter rows: the shared-memory radix select is faster  // float4 per thread -> up to 65536 elements

constexpr int kFewMembers = 64;
struct RegSmem {
  int hist[3][256];  // radix passes rotate: fill p%3, zero (p+1)%3, every wave reads p%3
  uint32_t wave_max[kNumWaves];
  uint32_t wave_min[kNumWaves];
  int wave_sum[kNumWaves];
  int sel_bin;
  int sel_need;
  int sel_cnt;
  int counter;
  int tie_counter;
  int cand_total;
  int mcount;
  uint32_t mkey[kWave];
  int midx[kWave];
};

// Shift such that (key >> shift) & 0xFF covers the highest bit where lo and hi differ.
SGL_DEVICE int window_shift(uint32_t lo, uint32_t hi) {
  const uint32_t d = lo ^ hi;
  if (d == 0) return 0;
  const int hb = 31 - __clz(static_cast<int>(d));
  return hb >= 7 ? hb - 7 : 0;
}

// Bits strictly above an 8-bit window at `shift`.
SGL_DEVICE uint32_t upper_mask(int shift) {
  return shift + 8 >= 32 ? 0u : (~0u << (shift + 8));
}

// Wave-wide inclusive prefix sum / running max with DPP (row_shr 1,2,4,8 within 16-lane rows,
// then row_bcast15 / row_bcast31 across rows); all 64 lanes must be active.
SGL_DEVICE int wave_incl_sum(int v) {
  v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, false);
  v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, false);
  v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, false);
  v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, false);
  v += __builtin_amdgcn_update_dpp(0, v, 0x142, 0xa, 0xf, false);
  v += __builtin_amdgcn_update_dpp(0, v, 0x143, 0xc, 0xf, false);
  return v;
}

SGL_DEVICE uint32_t umax_(uint32_t a, int b) {
  const uint32_t u = static_cast<uint32_t>(b);
  return u > a ? u : a;
}

// Maximum over the wave (unsigned; 0 is the identity), uniform result.
SGL_DEVICE uint32_t wave_max_dpp(uint32_t v) {
  const int x = static_cast<int>(v);
  v = umax_(v, __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, false));
  v = umax_(v, __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x112, 0xf, 0xf, false));
  v = umax_(v, __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x114, 0xf, 0xf, false));
  v = umax_(v, __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x118, 0xf, 0xf, false));
  v = umax_(v, __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x142, 0xa, 0xf, false));
  v = umax_(v, __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x143, 0xc, 0xf, false));
  return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), kWave - 1));
}

struct BinSel {
  int bin, need, cnt;
};

// Any full wave: given a 256-bin histogram and need >= 1 (with sum >= need), find the largest bin b
// such that count(bins >= b) >= need. Returns (uniform) b, need - count(bins > b), count(bin b).
SGL_DEVICE BinSel select_bin_wave(const int* __restrict__ hist, int need) {
  const int lane = __lane_id();
  const int4 h = reinterpret_cast<const int4*>(hist)[lane];
  const int local = h.x + h.y + h.z + h.w;
  const int incl = wave_incl_sum(local);
  const int total = __builtin_amdgcn_readlane(incl, kWave - 1);
  const int above = total - incl;  // bins > 4*lane+3
  const int s3 = above + h.w, s2 = s3 + h.z, s1 = s2 + h.y, s0 = s1 + h.x;
  int b = -1, rem = 0, cnt = 0;
  if (s3 >= need && above < need) {
    b = 4 * lane + 3;
    rem = need - above;
    cnt = h.w;
  } else if (s2 >= need && s3 < need) {
    b = 4 * lane + 2;
    rem = need - s3;
    cnt = h.z;
  } else if (s1 >= need && s2 < need) {
    b = 4 * lane + 1;
    rem = need - s2;
    cnt = h.y;
  } else if (s0 >= need && s1 < need) {
    b = 4 * lane + 0;
    rem = need - s1;
    cnt = h.x;
  }
  const uint64_t m = __ballot(b >= 0);
  const int src = __ffsll(static_cast<long long>(m)) - 1;
  return {__builtin_amdgcn_readlane(b, src), __builtin_amdgcn_readlane(rem, src), __builtin_amdgcn_readlane(cnt, src)};
}

// Wave 0: given a 256-bin histogram and need >= 1 (with sum >= need), find the largest bin b
// such that count(bins >= b) >= need. Writes b, need - count(bins > b), count(bin b).
SGL_DEVICE void select_bin_wave0(const int* __restrict__ hist, int need, RegSmem& sm) {
  const int lane = threadIdx.x;  // caller guarantees threadIdx.x < kWave
  const int4 h = reinterpret_cast<const int4*>(hist)[lane];
  const int local = h.x + h.y + h.z + h.w;
  int suf = local;  // inclusive suffix sum over lanes
#pragma unroll
  for (int d = 1; d < kWave; d <<= 1) {
    const int v = __shfl_down(suf, d, kWave);
    if (lane + d < kWave) suf += v;
  }
  const int above = suf - local;  // bins > 4*lane+3
  const int s3 = above + h.w, s2 = s3 + h.z, s1 = s2 + h.y, s0 = s1 + h.x;
  int b = -1, rem = 0, cnt = 0;
  if (s3 >= need && above < need) {
    b = 4 * lane + 3;
    rem = need - above;
    cnt = h.w;
  } else if (s2 >= need && s3 < need) {
    b = 4 * lane + 2;
    rem = need - s3;
    cnt = h.z;
  } else if (s1 >= need && s2 < need) {
    b = 4 * lane + 1;
    rem = need - s2;
    cnt = h.y;
  } else if (s0 >= need && s1 < need) {
    b = 4 * lane + 0;
    rem = need - s1;
    cnt = h.x;
  }
  if (b >= 0) {
    sm.sel_bin = b;
    sm.sel_need = rem;
    sm.sel_cnt = cnt;
  }
}

// Histogram add aggregated over the lanes of a wave that hit the same bin (few distinct bins).
SGL_DEVICE void agg_hist_add(int* hist, int bin, bool pred) {
  uint64_t active = __ballot(pred);
  while (active) {
    const int leader = __ffsll(static_cast<long long>(active)) - 1;
    const int lb = __shfl(bin, leader, kWave);
    const uint64_t same = __ballot(pred && bin == lb);
    if (static_cast<int>(__lane_id()) == leader) ::atomicAdd(&hist[lb], __popcll(same));
    active &= ~same;
  }
}

// Emit `idx` into index[] when pred holds, wave-aggregated on a shared counter.
SGL_DEVICE void emit_wave(bool pred, int idx, int* __restrict__ index, int* counter) {
  const uint64_t mask = __ballot(pred);
  if (mask == 0) return;
  const int lane = __lane_id();
  const int leader = __ffsll(static_cast<long long>(mask)) - 1;
  int base = 0;
  if (lane == leader) base = ::atomicAdd(counter, __popcll(mask));
  base = __shfl(base, leader, kWave);
  if (pred) {
    const int off = __popcll(mask & ((uint64_t(1) << lane) - 1));
    index[base + off] = idx;
  }
}

SGL_DEVICE uint32_t wave_max_u32(uint32_t v) {
#pragma unroll
  for (int d = kWave / 2; d >= 1; d >>= 1) {
    const uint32_t o = __shfl_xor(v, d, kWave);
    v = o > v ? o : v;
  }
  return v;
}

SGL_DEVICE uint32_t wave_min_u32(uint32_t v) {
#pragma unroll
  for (int d = kWave / 2; d >= 1; d >>= 1) {
    const uint32_t o = __shfl_xor(v, d, kWave);
    v = o < v ? o : v;
  }
  return v;
}

template <int kTopK, int kVec>
SGL_DEVICE bool register_topk(
    const float* __restrict__ input,
    int* __restrict__ index,
    int row_start,
    int length,
    const float4 (&v)[kVec],
    const int a) {
  constexpr int kItems = 4 * kVec;
  constexpr int T = kThreadsPerBlock;
  __shared__ RegSmem sm;
  extern __shared__ int s_dyn[];
  int* cand_key = s_dyn;
  int* cand_idx = s_dyn + kCandCap;

  const int tx = threadIdx.x;
  const int lane = tx & (kWave - 1);
  const int wid = tx / kWave;

  // 1. the loaded float4s (aligned float4 q covers row elements 4q - a .. 4q + 3 - a)
  const float* row = input + row_start;
  //    Elements stay floats (out-of-row slots = -inf); only the group maxima become keys.
  float val[kItems];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const int e0 = (i * T + tx) * 4 - a;
    val[i * 4 + 0] = v[i].x;
    val[i * 4 + 1] = v[i].y;
    val[i * 4 + 2] = v[i].z;
    val[i * 4 + 3] = v[i].w;
    if (!(e0 >= 0 && e0 + 4 <= length)) {  // boundary / clamped vectors only
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = e0 + j;
        if (!(e >= 0 && e < length)) val[i * 4 + j] = -__builtin_inff();
      }
    }
  }

  // 2. pivot: per wave, the largest 16-bit key prefix p with >= kTopK / kNumWaves group maxima
  //    >= p (ballot counting, no shared memory); the minimum over the waves leaves at least
  //    kTopK group maxima, hence kTopK row elements, >= pivot.
  static_assert(kTopK % kNumWaves == 0, "per-wave quota");
  constexpr int kQuota = kTopK / kNumWaves;
  uint32_t gm[4];
  uint32_t tmx = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float m = val[j];
#pragma unroll
    for (int i = 1; i < kVec; ++i)
      m = fmaxf(m, val[i * 4 + j]);
    gm[j] = convert_to_uint32(m);
    tmx = gm[j] > tmx ? gm[j] : tmx;
  }
  uint32_t wp = 0;
#pragma unroll
  for (int bit = 31; bit >= 16; --bit) {
    const uint32_t cand = wp | (1u << bit);
    int cnt;
    if constexpr (kQuota <= kWave) {
      // thread maxima are distinct row elements: kQuota lanes with max >= p suffice
      cnt = __popcll(__ballot(tmx >= cand));
    } else {
      cnt = __popcll(__ballot(gm[0] >= cand)) + __popcll(__ballot(gm[1] >= cand)) + __popcll(__ballot(gm[2] >= cand)) +
            __popcll(__ballot(gm[3] >= cand));
    }
    wp = cnt >= kQuota ? cand : wp;
  }
  tmx = wave_max_dpp(tmx);
  if (lane == 0) {
    sm.wave_min[wid] = wp;
    sm.wave_max[wid] = tmx;
  }
  if (tx < 256) {
    sm.hist[0][tx] = 0;
    sm.hist[1][tx] = 0;
  }
  if (tx == 0) {
    sm.counter = 0;
    sm.tie_counter = 0;
    sm.cand_total = 0;
    sm.mcount = 0;
  }
  __syncthreads();
  uint32_t gmax = 0, pivot = 0xFFFFFFFFu;
#pragma unroll
  for (int w = 0; w < kNumWaves; ++w) {
    const uint32_t x = sm.wave_max[w], y = sm.wave_min[w];
    gmax = x > gmax ? x : gmax;
    pivot = y < pivot ? y : pivot;
  }
  // Pivot at or below -inf: the row has too few finite elements for the float compare below
  // to exclude the -inf padding -> shared-memory path. Uniform across the block.
  constexpr uint32_t kNegInfKey = 0x007FFFFFu;
  if (pivot <= kNegInfKey) return false;
  // key >= 0x80000000 (+0.0) excludes -0.0 but float >= +0.0 does not: lower that pivot to the
  // key of -0.0. Then {key(x) >= pivot} == {x >= pivot_f} for every non-NaN x.
  if (pivot == 0x80000000u) pivot = 0x7FFFFFFFu;
  const float pivot_f = __uint_as_float(pivot >= 0x80000000u ? (pivot & 0x7FFFFFFFu) : ~pivot);

  // 3. compact the indices of elements >= pivot (block exclusive scan of per-thread counts).
  //    Branch-free bitmask of the hits, then a loop over the (few) set bits.
  static_assert(kItems <= 64, "bitmask");
  //    x >= pivot_f  <=>  sign(x - pivot_f) == 0 (exact: x == pivot_f gives +0, -inf - p = -inf,
  //    differences that underflow keep their sign). Packed fp32 subtract, then one alignbit per
  //    element shifts the sign bit in: element i of chunk c lands at bit (n_c - 1 - (i - 32c)).
  typedef float f32x2 __attribute__((ext_vector_type(2)));
  constexpr int kLo = kItems < 32 ? kItems : 32;
  constexpr int kHi = kItems - kLo;
  const f32x2 p2 = {pivot_f, pivot_f};
  uint32_t mlo = 0, mhi = 0;  // sign bits (1 = miss)
#pragma unroll
  for (int i = 0; i < kItems; i += 2) {
    const f32x2 x = {val[i], val[i + 1]};
    const f32x2 d = x - p2;
    if (i < 32) {
      mlo = __builtin_amdgcn_alignbit(mlo, __float_as_uint(d.x), 31);
      mlo = __builtin_amdgcn_alignbit(mlo, __float_as_uint(d.y), 31);
    } else {
      mhi = __builtin_amdgcn_alignbit(mhi, __float_as_uint(d.x), 31);
      mhi = __builtin_amdgcn_alignbit(mhi, __float_as_uint(d.y), 31);
    }
  }
  mlo = ~mlo & (kLo == 32 ? 0xFFFFFFFFu : ((1u << kLo) - 1u));
  mhi = kHi == 0 ? 0u : (~mhi & (kHi == 32 ? 0xFFFFFFFFu : ((1u << (kHi & 31)) - 1u)));
  const int c = __popc(mlo) + __popc(mhi);
  const int incl = wave_incl_sum(c);
  // one shared atomic per wave claims the wave's slot range (no block scan, one barrier)
  int pos = 0;
  if (lane == kWave - 1) pos = ::atomicAdd(&sm.cand_total, incl);
  pos = __builtin_amdgcn_readlane(pos, kWave - 1) + incl - c;
  int shift = window_shift(pivot, gmax);
  uint32_t mask = upper_mask(shift);
  uint32_t prefix = gmax & mask;
  if (pos + c <= kCandCap) {
    // key re-read from the (cache-hot) row here, so the first radix histogram is built in
    // the compaction pass (one barrier fewer)
    while (mlo) {
      const int i = kLo - __ffs(static_cast<int>(mlo));
      mlo &= mlo - 1;
      const int ix = ((i >> 2) * T + tx) * 4 + (i & 3) - a;
      const uint32_t key = convert_to_uint32(row[ix]);
      cand_idx[pos] = ix;
      cand_key[pos] = static_cast<int>(key);
      ::atomicAdd(&sm.hist[0][(key >> shift) & 0xFF], 1);
      ++pos;
    }
    while (mhi) {
      const int i = kItems - __ffs(static_cast<int>(mhi));
      mhi &= mhi - 1;
      const int ix = ((i >> 2) * T + tx) * 4 + (i & 3) - a;
      const uint32_t key = convert_to_uint32(row[ix]);
      cand_idx[pos] = ix;
      cand_key[pos] = static_cast<int>(key);
      ::atomicAdd(&sm.hist[0][(key >> shift) & 0xFF], 1);
      ++pos;
    }
  }
  __syncthreads();
  const int total = sm.cand_total;
  if (total > kCandCap) return false;  // uniform across the block

  const auto finish = [&](auto kc_t) -> bool {
    constexpr int kC = decltype(kc_t)::value;
    // 4. exact radix select over the candidates (all in [pivot, gmax]); keys re-read from the
    //    (cache-hot) row.
    uint32_t ck[kC];
    int ci[kC];
    bool cv[kC];
#pragma unroll
    for (int k = 0; k < kC; ++k) {
      const int j = k * T + tx;
      cv[k] = j < total;
      ci[k] = cv[k] ? cand_idx[j] : 0;
    }
#pragma unroll
    for (int k = 0; k < kC; ++k) {
      const int j = k * T + tx;
      ck[k] = cv[k] ? static_cast<uint32_t>(cand_key[j]) : 0u;
    }
    int need = kTopK;
    bool exact_bin = false;
    bool few = false;
    int buf = 0;
    for (int pass = 0; pass < 5; ++pass) {
      // hist[buf] is zero here; hist[nxt] was last read before the previous pass's barrier
      const int nxt = buf == 2 ? 0 : buf + 1;
      if (pass > 0) {
#pragma unroll
        for (int k = 0; k < kC; ++k)
          if (cv[k] && (ck[k] & mask) == prefix) ::atomicAdd(&sm.hist[buf][(ck[k] >> shift) & 0xFF], 1);
        if (tx < 256) sm.hist[nxt][tx] = 0;
        __syncthreads();
      }
      const BinSel sel = select_bin_wave(sm.hist[buf], need);  // every wave, uniform result
      prefix |= static_cast<uint32_t>(sel.bin) << shift;
      mask |= 0xFFu << shift;
      need = sel.need;
      buf = nxt;
      if (sel.cnt == sel.need) {
        exact_bin = true;
        break;
      }
      if (shift == 0) break;
      if (sel.cnt <= kFewMembers) {
        few = true;
        break;
      }
      shift = shift >= 8 ? shift - 8 : 0;
    }
    // selected: (key & mask) > prefix, plus `need` of those with (key & mask) == prefix.
    // One shared-counter atomic per wave for all of its emitted candidates.
    bool take[kC];
#pragma unroll
    for (int k = 0; k < kC; ++k)
      take[k] = cv[k] && (exact_bin ? (ck[k] & mask) >= prefix : (ck[k] & mask) > prefix);
    {
      uint64_t bm[kC];
      int wn = 0;
#pragma unroll
      for (int k = 0; k < kC; ++k) {
        bm[k] = __ballot(take[k]);
        wn += __popcll(bm[k]);
      }
      int base = 0;
      if (lane == 0 && wn > 0) base = ::atomicAdd(&sm.counter, wn);
      base = __builtin_amdgcn_readlane(base, 0);
      const uint64_t lt = (uint64_t(1) << lane) - 1;
#pragma unroll
      for (int k = 0; k < kC; ++k) {
        if (take[k]) index[base + __popcll(bm[k] & lt)] = ci[k];
        base += __popcll(bm[k]);
      }
    }
    if (few) {
      // the threshold bin (<= kFewMembers keys sharing `prefix` above bit `shift`): append to shared
      // memory, then wave 0 picks its `need` largest by a ballot bit search over the low bits.
#pragma unroll
      for (int k = 0; k < kC; ++k) {
        if (cv[k] && (ck[k] & mask) == prefix) {
          const int p = ::atomicAdd(&sm.mcount, 1);
          sm.mkey[p] = ck[k];
          sm.midx[p] = ci[k];
        }
      }
      __syncthreads();
      if (wid == 0) {
        const int nm = sm.mcount;
        const bool mv = lane < nm;
        const uint32_t key = mv ? sm.mkey[lane] : 0u;
        const int idx = mv ? sm.midx[lane] : 0;
        uint32_t res = prefix;
        bool ex = false;
        for (int bit = shift - 1; bit >= 0; --bit) {
          const uint32_t cnd = res | (1u << bit);
          const int cnt = __popcll(__ballot(mv && key >= cnd));
          if (cnt >= need) {
            res = cnd;
            if (cnt == need) {
              ex = true;
              break;
            }
          }
        }
        const uint64_t lt = (uint64_t(1) << lane) - 1;
        const bool tk = mv && (ex ? key >= res : key > res);
        const uint64_t bm = __ballot(tk);
        const int nb = __popcll(bm);
        if (tk) index[kTopK - need + __popcll(bm & lt)] = idx;
        if (!ex) {
          const bool tie = mv && key == res;
          const int r = nb + __popcll(__ballot(tie) & lt);
          if (tie && r < need) index[kTopK - need + r] = idx;
        }
      }
      return true;
    }
    if (!exact_bin) {
      // ties on the full key: the first `need` (by atomic order) fill the tail of the row
#pragma unroll
      for (int k = 0; k < kC; ++k) {
        if (cv[k] && ck[k] == prefix) {
          const int p = ::atomicAdd(&sm.tie_counter, 1);
          if (p < need) index[kTopK - need + p] = ci[k];
        }
      }
    }
    return true;
  };
  if (total <= T) return finish(std::integral_constant<int, 1>{});
  if (total <= 2 * T) return finish(std::integral_constant<int, 2>{});
  return finish(std::integral_constant<int, kCandPerThread>{});
}

// Per-row selectors. Both expose radix_select_topk<kTopK>(input, index, row_start, length) for a
// row with length > kTopK; RegRow<kVec> handles kRegMinLength <= length <= its capacity
// (kVec float4 per thread) in registers, everything else with the shared-memory radix select.
struct SmemRow {
  template <int kTopK>
  SGL_DEVICE void
  radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
    if (length <= kTopK) {  // only reachable through a caller that shortened the row
      naive_topk<kTopK>(index, length);
      return;
    }
    radix_select_topk_smem<kTopK>(input, index, row_start, length);
  }
};

// Load the float4 slices of row[0, length) into registers, then the register select.
template <int kTopK, int kV>
SGL_DEVICE bool
load_register_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  constexpr int T = kThreadsPerBlock;
  const float* row = input + row_start;
  const int a = static_cast<int>((reinterpret_cast<uintptr_t>(row) >> 2) & 3);
  const float4* __restrict__ base = reinterpret_cast<const float4*>(row - a);
  const int nvec = (length + a + 3) >> 2;
  float4 w[kV];
#pragma unroll
  for (int i = 0; i < kV; ++i) {
    const int q = i * T + threadIdx.x;
    w[i] = base[q < nvec ? q : nvec - 1];
  }
  return register_topk<kTopK, kV>(input, index, row_start, length, w, a);
}

template <int kTopK, int kV, int kSmallThreads, bool kTail = false>
SGL_DEVICE void
small_register_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length);

// kShortSmall: rows shorter than kRegMinLength take the one-float4-per-thread register select
// even in the wide (kVec > 4) kernels (decode and prefill): rows have random lengths, and one short
// row on the shared-memory radix select used to be the slowest block of the call.
template <int kVec, bool kShortSmall = false>
struct RegRow {
  template <int kTopK>
  SGL_DEVICE void
  radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
    if (length <= kTopK) {  // only reachable through a caller that shortened the row
      naive_topk<kTopK>(index, length);
      return;
    }
    bool done = false;
    constexpr int T = 4 * kThreadsPerBlock;
    if (length >= kRegMinLength) {
      const int need = length + 3;
      if (need <= 2 * T)
        done = load_register_topk<kTopK, 2>(input, index, row_start, length);
      else if (kVec >= 4 && need <= 4 * T)
        done = load_register_topk<kTopK, (kVec >= 4 ? 4 : 2)>(input, index, row_start, length);
      else if (kVec >= 6 && need <= 6 * T)
        done = load_register_topk<kTopK, (kVec >= 6 ? 6 : 2)>(input, index, row_start, length);
      else if (kVec >= 8 && need <= 8 * T)
        done = load_register_topk<kTopK, (kVec >= 8 ? 8 : 2)>(input, index, row_start, length);
      else if (kVec >= 12 && need <= 12 * T)
        done = load_register_topk<kTopK, (kVec >= 12 ? 12 : 2)>(input, index, row_start, length);
      else if (kVec >= 16 && need <= 16 * T)
        done = load_register_topk<kTopK, (kVec >= 16 ? 16 : 2)>(input, index, row_start, length);
    }
    if (!done) {
      __syncthreads();
      if ((kVec <= 4 || kShortSmall) && length + 3 <= kRegMinLength) {
        // short row (length + 3 <= 4096 covers any alignment): one float4 per thread, exact register radix select
        small_register_topk<kTopK, 1, kThreadsPerBlock>(input, index, row_start, length);
      } else {
        radix_select_topk_smem<kTopK>(input, index, row_start, length);
      }
    }
  }
};

template <int kTopK, class Sel>
SGL_DEVICE void topk_row(Sel& sel, const FastTopKParams& params, int length, int row_start) {
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
  } else {
    sel.template radix_select_topk<kTopK>(score, indice, row_start, length);
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const int row_start = params.row_starts != nullptr ? params.row_starts[bid] : 0;
  const int length = params.lengths[bid];
  SmemRow sel;
  topk_row<kTopK>(sel, params, length, row_start);

  device::PDLTriggerSecondary<kUsePDL>();
}

// Same contract; launched when the score has >= kRegMinLength columns, with the register
// capacity kVec chosen on the host from the column count (bounds VGPRs / keeps occupancy for
// narrow scores).
template <int kTopK, bool kUsePDL, int kVec, bool kShortSmall = false>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_reg_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  if (static_cast<int>(blockIdx.x) >= params.nrows) {
    // L2 prefetch helper (small batches only): touch one slice of a row on an otherwise idle CU
    // so the row's selecting block reads it L2-hot. No output, no communication.
    const int extra = static_cast<int>(blockIdx.x) - params.nrows;
    const int r = extra % params.nrows;
    const int nslice = static_cast<int>(gridDim.x) / params.nrows - 1;
    const int sl = extra / params.nrows;
    // decode (no row_starts): prefetch the full width, no dependent (cold) lengths load
    const int len = params.row_starts != nullptr ? params.lengths[r] : params.ncols;
    const int rs = params.row_starts != nullptr ? params.row_starts[r] : 0;
    const float* row = params.input + static_cast<int64_t>(r) * params.input_stride + rs;
    const int a = static_cast<int>((reinterpret_cast<uintptr_t>(row) >> 2) & 3);
    const float4* __restrict__ base = reinterpret_cast<const float4*>(row - a);
    const int nvec = (len + a + 3) >> 2;
    const int per = (nvec + nslice - 1) / nslice;
    const int q0 = sl * per, q1 = min(nvec, q0 + per);
    float acc = 0.f;
    for (int q = q0 + static_cast<int>(threadIdx.x) * 4; q < q1; q += 4 * kThreadsPerBlock) {
      // one 64B line per lane
      acc += base[q].x;
    }
    asm volatile("" ::"v"(acc));
    return;
  }
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const int length = params.lengths[bid];
  const int row_start = params.row_starts != nullptr ? params.row_starts[bid] : 0;
  RegRow<kVec, kShortSmall> sel;
  topk_row<kTopK>(sel, params, length, row_start);

  device::PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------------------------
// Narrow scores (L <= kSmallMaxCols): one 256-thread block per row, the row held in registers as
// order-preserving keys (key 0 = no element), exact 8-bit radix select over the registers
// (<= 4 rounds, one barrier each, stops as soon as the threshold bin is taken whole), then a
// wave-aggregated emit. No candidate buffer; small blocks keep many rows in flight per CU.
constexpr int kSmallThreads = 256;  // large batches (many rows in flight per CU)
constexpr int kFewThreads = 512;    // small batches (row latency)

constexpr int kRep = 4;  // replicated round-0 histogram (hot top-byte bins of fp32 keys)

// Any full wave: select_bin_wave over a histogram stored as hist[bin * kRep + copy].
SGL_DEVICE BinSel select_bin_wave_rep(const int* __restrict__ hist, int need) {
  const int lane = __lane_id();
  int hb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int4* p = reinterpret_cast<const int4*>(hist + (4 * lane + j) * kRep);
    int acc = 0;
#pragma unroll
    for (int q = 0; q < kRep / 4; ++q) {
      const int4 v = p[q];
      acc += v.x + v.y + v.z + v.w;
    }
    hb[j] = acc;
  }
  const int local = hb[0] + hb[1] + hb[2] + hb[3];
  const int incl = wave_incl_sum(local);
  const int total = __builtin_amdgcn_readlane(incl, kWave - 1);
  const int above = total - incl;
  const int s3 = above + hb[3], s2 = s3 + hb[2], s1 = s2 + hb[1], s0 = s1 + hb[0];
  int b = -1, rem = 0, cnt = 0;
  if (s3 >= need && above < need) {
    b = 4 * lane + 3;
    rem = need - above;
    cnt = hb[3];
  } else if (s2 >= need && s3 < need) {
    b = 4 * lane + 2;
    rem = need - s3;
    cnt = hb[2];
  } else if (s1 >= need && s2 < need) {
    b = 4 * lane + 1;
    rem = need - s2;
    cnt = hb[1];
  } else if (s0 >= need && s1 < need) {
    b = 4 * lane + 0;
    rem = need - s1;
    cnt = hb[0];
  }
  const uint64_t m = __ballot(b >= 0);
  const int src = __ffsll(static_cast<long long>(m)) - 1;
  return {__builtin_amdgcn_readlane(b, src), __builtin_amdgcn_readlane(rem, src), __builtin_amdgcn_readlane(cnt, src)};
}

template <bool kRepOn>
struct alignas(16) SmallSmem {
  int rep[kRepOn ? 256 * kRep : 4];
  int hist[3][256];
  int counter;
  int tie_counter;
};

// kTail: the row may need up to 3 columns past the kV float4 slices (alignment slack); thread
// tx < a holds column 4*kV*kSmallThreads - a + tx as one extra scalar key.
template <int kTopK, int kV, int kSmallThreads, bool kTail>
SGL_DEVICE void
small_register_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  constexpr int kItems = 4 * kV + (kTail ? 1 : 0);
  constexpr int kVecItems = 4 * kV;
  constexpr bool kUseRep = kSmallThreads == 256;  // many-row (prefill) blocks only
  __shared__ SmallSmem<kUseRep> sm;
  const int tx = threadIdx.x;
  const float* row = input + row_start;
  const int a = static_cast<int>((reinterpret_cast<uintptr_t>(row) >> 2) & 3);
  const float4* __restrict__ base = reinterpret_cast<const float4*>(row - a);
  const int nvec = (length + a + 3) >> 2;
  float4 w[kV];
#pragma unroll
  for (int i = 0; i < kV; ++i) {
    const int q = i * kSmallThreads + tx;
    w[i] = base[q < nvec ? q : nvec - 1];
  }
  const int ctail = 4 * kV * kSmallThreads - a + tx;
  float ftail = 0.f;
  if (kTail && tx < a && ctail < length) ftail = row[ctail];
  for (int i = tx; i < 256; i += kSmallThreads)
    sm.hist[0][i] = 0;
  if constexpr (kUseRep) {
#pragma unroll
    for (int i = tx; i < 256 * kRep; i += kSmallThreads)
      sm.rep[i] = 0;
  }
  if (tx == 0) {
    sm.counter = 0;
    sm.tie_counter = 0;
  }
  uint32_t key[kItems];
#pragma unroll
  for (int i = 0; i < kV; ++i) {
    const int c0 = (i * kSmallThreads + tx) * 4 - a;
    const float f[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + j;
      const bool ok = c >= 0 && c < length;
      key[4 * i + j] = ok ? convert_to_uint32(f[j]) : 0u;
    }
  }
  if constexpr (kTail) key[kVecItems] = (tx < a && ctail < length) ? convert_to_uint32(ftail) : 0u;
  __syncthreads();

  uint32_t prefix = 0, mask = 0;
  int need = kTopK;
  bool whole = false;
#pragma unroll 1
  for (int r = 0; r < 4; ++r) {
    const int s = 24 - 8 * r;
    int* h = sm.hist[r % 3];
    if (kUseRep && r == 0) {
      int* hr = sm.rep + (tx & (kRep - 1));
#pragma unroll
      for (int k = 0; k < kItems; ++k) {
        if (key[k] != 0u) ::atomicAdd(&hr[(key[k] >> 24) * kRep], 1);
      }
    } else {
#pragma unroll
      for (int k = 0; k < kItems; ++k) {
        if (key[k] != 0u && (key[k] & mask) == prefix) ::atomicAdd(&h[(key[k] >> s) & 0xFF], 1);
      }
    }
    if (kSmallThreads >= 256 || tx < 256) {
      if (tx < 256) sm.hist[(r + 1) % 3][tx] = 0;
    }
    __syncthreads();
    const BinSel bs = (kUseRep && r == 0) ? select_bin_wave_rep(sm.rep, need) : select_bin_wave(h, need);
    prefix |= static_cast<uint32_t>(bs.bin) << s;
    mask |= 0xFFu << s;
    need = bs.need;
    if (bs.cnt == bs.need) {
      whole = true;
      break;
    }
  }
  // > prefix (on mask): kTopK - need of them; == prefix: take `need` (all of them when whole).
  const int lane = __lane_id();
  const uint64_t below = (uint64_t(1) << lane) - 1;
#pragma unroll
  for (int t = 0; t < kItems; ++t) {
    {
      const int i = t >> 2, j = t & 3;
      const uint32_t k = key[t];
      const uint32_t km = k & mask;
      const int c = t < kVecItems ? (i * kSmallThreads + tx) * 4 - a + j : ctail;
      const bool valid = k != 0u;
      const bool gt = valid && km > prefix;
      const bool eq = valid && km == prefix;
      const bool p = whole ? (gt || eq) : gt;
      emit_wave(p, c, index, &sm.counter);
      if (!whole) {
        const uint64_t m = __ballot(eq);
        if (m != 0) {
          const int leader = __ffsll(static_cast<long long>(m)) - 1;
          int b0 = 0;
          if (lane == leader) b0 = ::atomicAdd(&sm.tie_counter, __popcll(m));
          b0 = __shfl(b0, leader, kWave);
          const int pos = b0 + __popcll(m & below);
          if (eq && pos < need) index[kTopK - need + pos] = c;
        }
      }
    }
  }
}

template <int kV, int kT, bool kTail = false>
struct SmallRow {
  template <int kTopK>
  SGL_DEVICE void
  radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
    if (length <= kTopK) {  // only reachable through a caller that shortened the row
      naive_topk<kTopK>(index, length);
      return;
    }
    small_register_topk<kTopK, kV, kT, kTail>(input, index, row_start, length);
  }
};

template <int kTopK, bool kUsePDL, int kV, int kT, bool kTail = false>
__global__
__launch_bounds__(kT) void fast_topk_small_kernel(const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const int row_start = params.row_starts != nullptr ? params.row_starts[bid] : 0;
  const int length = params.lengths[bid];
  SmallRow<kV, kT, kTail> sel;
  topk_row<kTopK>(sel, params, length, row_start);
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK. Without row_starts, every row starts at 0.
 */
template <int kTopK, bool kUsePDL>
struct FastTopKGfx95Kernel {
  static constexpr uint32_t kPrefetchSlices = 11;
  static constexpr uint32_t kPrefetchMaxRows = 128;
  static constexpr uint32_t kSmallMinRows = 512;
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;
  template <int kV, int kT>
  static constexpr auto small_kernel = fast_topk_detail::fast_topk_small_kernel<kTopK, kUsePDL, kV, kT>;
  template <int kV, int kT>
  static constexpr auto small_tail_kernel = fast_topk_detail::fast_topk_small_kernel<kTopK, kUsePDL, kV, kT, true>;
  template <int kVec>
  static constexpr auto reg_kernel = fast_topk_detail::fast_topk_reg_kernel<kTopK, kUsePDL, kVec, true>;
  template <int kVec>
  static constexpr auto reg_kernel_ps = fast_topk_detail::fast_topk_reg_kernel<kTopK, kUsePDL, kVec, true>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = row_starts_ptr,
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
        .ncols = static_cast<int32_t>(L.unwrap()),
        .nrows = static_cast<int32_t>(B.unwrap()),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    const auto launch = [&](auto k) {
      LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
          .enable_pdl(kUsePDL)(k, params);
    };
    // register kernel: small batches add prefetch blocks (kPrefetch slices per row) on idle CUs
    const auto launch_reg = [&](auto k) {
      // at most ~one block per CU in total (256 CUs): 11 slices up to 21 rows, fewer above
      const uint32_t slices =
          (num_rows >= 1 && num_rows <= kPrefetchMaxRows) ? min(kPrefetchSlices, 256u / num_rows - 1u) : 0;
      LaunchKernel(
          num_rows * (1 + slices), fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
          .enable_pdl(kUsePDL)(k, params);
    };
    // Rows can only take the register path when the score has >= kRegMinLength columns; pick
    // the register capacity (float4 per thread) from the column count (+3 alignment slack).
    constexpr int64_t kCap = 4 * fast_topk_detail::kThreadsPerBlock;
    const int64_t need = static_cast<int64_t>(L.unwrap()) + 3;
    const auto launch_small = [&](auto k, int threads) {
      LaunchKernel(num_rows, threads, device.unwrap()).enable_pdl(kUsePDL)(k, params);
    };
    // narrow scores: the row in registers of one small block (kV float4 per thread). Large
    // batches use 256 threads per row, small ones one float4 per thread (512 or 1024 threads); the 3-element alignment
    // slack of a full 4096-column row only pays off on large (prefill) batches.
    constexpr int64_t kSCap = 4 * fast_topk_detail::kSmallThreads;
    constexpr int64_t kFCap = 4 * fast_topk_detail::kFewThreads;
    constexpr int kFT = fast_topk_detail::kFewThreads;
    const bool many = num_rows >= kSmallMinRows;
    const bool small = (need <= 4096 || (need <= 4096 + 3 && num_rows >= kSmallMinRows));
    const int64_t kv = (need + kSCap - 1) / kSCap;
    // many-row (prefill) scores wider than 4096 columns: the same 256-thread register select
    const bool wide = num_rows >= (kv <= 5 ? 512 : 1024) && kv <= 8;
    // full 4096-column rows: four float4 per thread plus <= 3 alignment-slack columns as a scalar tail
    if (small && many && kv == 5 && need - 3 <= 4 * kSCap)
      launch_small(small_tail_kernel<4, 256>, 256);
    else if (small && many && kv <= 1)
      launch_small(small_kernel<1, 256>, 256);
    else if (small && many && kv <= 2)
      launch_small(small_kernel<2, 256>, 256);
    else if (small && many && kv <= 3)
      launch_small(small_kernel<3, 256>, 256);
    else if (small && many && kv <= 4)
      launch_small(small_kernel<4, 256>, 256);
    else if (small && many && kv <= 5)
      launch_small(small_kernel<5, 256>, 256);
    else if (wide && kv <= 5)
      launch_small(small_kernel<5, 256>, 256);
    else if (wide && kv <= 6)
      launch_small(small_kernel<6, 256>, 256);
    else if (wide && kv <= 8)
      launch_small(small_kernel<8, 256>, 256);
    else if (small && !many && need <= kFCap)
      launch_small(small_kernel<1, kFT>, kFT);
    else if (small && !many && need <= 4096)
      launch_small(small_kernel<1, 1024>, 1024);
    else if (L.unwrap() < fast_topk_detail::kRegMinLength)
      launch(kernel);
    else if (need <= 2 * kCap)
      launch_reg(reg_kernel<2>);
    else if (need <= 4 * kCap)
      launch_reg(reg_kernel<4>);
    else if (row_starts_ptr != nullptr && need <= 6 * kCap)
      launch_reg(reg_kernel_ps<6>);
    else if (row_starts_ptr != nullptr && need <= 8 * kCap)
      launch_reg(reg_kernel_ps<8>);
    else if (row_starts_ptr != nullptr && need <= 12 * kCap)
      launch_reg(reg_kernel_ps<12>);
    else if (row_starts_ptr != nullptr)
      launch_reg(reg_kernel_ps<16>);
    else if (need <= 6 * kCap)
      launch_reg(reg_kernel<6>);
    else if (need <= 8 * kCap)
      launch_reg(reg_kernel<8>);
    else if (need <= 12 * kCap)
      launch_reg(reg_kernel<12>);
    else
      launch_reg(reg_kernel<16>);
  }
};

}  // namespace sglang
