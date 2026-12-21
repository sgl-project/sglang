// Ling CSA only. Reuse the V2 histogram and tie ranking without changing
// the ragged / paged token indexers' selection or output order.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/deepseek_v4/topk_impl.cuh>

#include <bit>
#include <cstdint>

namespace sglang {
namespace ling_csa {

namespace tk = device::topk;

struct OrderedTopK : tk::TopKRadixBase<12> {
  // One bit per block, covering 1M tokens at compression ratio 4.
  static constexpr uint32_t kWords = 8192;
  // TopKConfig::handle_tie ranks up to four warps' worth by (score, -ID).
  // Its larger radix path uses unordered atomics for the last equal keys.
  static constexpr uint32_t kRankLimit = 4 * device::kWarpSize;

  // A residual digit must leave room for both saturated ends.
  static constexpr int kResidualBits = kHistBits - 1;
  static constexpr uint32_t kRepeated = 32;  // Sentinel, never used as a shift.

  struct Smem {
    uint32_t count_gt, threshold_bin;
    uint32_t warp_sum[kNumWarps];
    alignas(16) uint32_t histogram[kHistSize];
  };

  SGL_DEVICE static uint32_t threshold_bin(uint32_t k, uint32_t n, Smem& s) {
    find_threshold(k, n, &s, [&](uint32_t bin) { s.threshold_bin = bin; });
    return s.threshold_bin;
  }

  struct Storage {
    union {
      Smem radix;
      uint32_t bits[kWords];
    };
    uint32_t sums[kNumWarps];
    // Both counters start at zero. The repeated-key path reduces
    // (~minimum, maximum) of the other keys into the same two words.
    uint32_t above, equal;
    uint32_t pivot, shift;
    tk::TieValue ties[kRankLimit];
    int32_t winners[kRankLimit];
  };

  SGL_DEVICE static uint32_t bitmap_prefix(uint32_t count, uint32_t* sums) {
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto inc = device::warp::inclusive_sum(count, lane);
    if (lane == 31) sums[warp] = inc;
    __syncthreads();
    const auto sum = sums[lane];
    return device::warp::reduce_sum(lane < warp ? sum : 0u) + inc - count;
  }

  // Assign consecutive IDs to consecutive lanes. One prefix sum covers all
  // words in the row. The order of the shared-memory atomic ORs is irrelevant.
  template <uint32_t IDsPerThread, bool Bounded = false>
  SGL_DEVICE static void
  emit_bitmap(uint32_t* bits, uint32_t words, int32_t* out, uint32_t* sums, uint32_t k = 0, uint32_t fill = 0) {
    const uint32_t tx = threadIdx.x;
    constexpr uint32_t Group = (IDsPerThread + 31) / 32;
    const uint32_t word = tx * Group;
    uint32_t masks[Group], count = 0;
    if constexpr (IDsPerThread == 4) {
      // A short row has at most four IDs per lane.
      masks[0] = tx / 8 < words ? (bits[tx / 8] >> ((tx % 8) * 4)) & 15 : 0;
      count = __popc(masks[0]);
    } else {
#pragma unroll
      for (int i = 0; i < Group; ++i) {
        masks[i] = word + i < words ? bits[word + i] : 0;
        count += __popc(masks[i]);
      }
    }
    auto slot = bitmap_prefix(count, sums);
    if constexpr (Bounded) {
      // Fill the first 'fill' clear bits as lower-score boundary ties.
      const auto before = min(fill, tx * IDsPerThread - slot);
      slot += before;
      fill -= before;
    }
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      auto mask = masks[i];
      const auto first = tx * IDsPerThread + i * 32;
      if constexpr (Bounded) {
        constexpr uint32_t Full = IDsPerThread == 4 ? 15u : 0xffffffffu;
        const auto available = __popc(Full ^ mask);
        if (fill >= available) {
          mask = Full;
          fill -= available;
        } else {
          while (fill) {
            mask |= mask + 1;
            --fill;
          }
        }
      }
      while (mask && (!Bounded || slot < k)) {
        out[slot++] = static_cast<int32_t>(first + __ffs(mask) - 1);
        mask &= mask - 1;
      }
    }
  }

  // Test a repeated pivot in a single pass. The sample only predicts
  // whether this is worth doing. All visible keys certify the answer.
  __device__ __noinline__ static bool
  repeated_select(const float* scores, uint32_t n, uint32_t k, int32_t* out, Storage& storage) {
    const uint32_t tx = threadIdx.x, lane = tx % 32;
    const auto pivot = storage.pivot;
    // Pad invisible lanes with the pivot so they add neither a bit nor
    // a candidate, including for signed zeros and NaN payloads.
    const auto pad = __uint_as_float((pivot & 0x80000000u) ? pivot ^ 0x80000000u : ~pivot);
    auto* bits = storage.bits;
    const auto words = (n + 31) / 32;
    uint32_t other_min = 0xffffffffu, other_max = 0, count = 0;
    // Eight lanes cover a bitmap word. Each writes four disjoint bits
    // into a register, so subgroup addition is equivalent to bitwise OR.
    const auto collect = [&](uint32_t id, const vec_t& v) {
      uint32_t nibble = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto key = tk::extract_exact_bin(v[j]);
        nibble |= (key != pivot) << j;
        other_min = min(other_min, key != pivot ? key : 0xffffffffu);
        other_max = max(other_max, key != pivot ? key : 0u);
      }
      count += __popc(nibble);
      const auto word = device::warp::reduce_sum<8>(nibble << ((lane % 8) * 4));
      if (lane % 8 == 0 && id < n) bits[id / 32] = word;
    };
    uint32_t start = 0;
#pragma unroll 4
    for (; start + 4 * kBlockSize <= n; start += 4 * kBlockSize) {
      vec_t vec;
      vec.load(scores, start / 4 + tx);
      collect(start + tx * 4, vec);
    }
    if (start < n) {
      vec_t tail;
      const auto id = start + tx * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        tail[j] = id + j < n ? scores[id + j] : pad;
      collect(id, tail);
    }
    count = device::warp::reduce_sum(count);
    const auto low = device::warp::reduce_min(other_min);
    const auto high = device::warp::reduce_max(other_max);
    if (lane == 0) {
      storage.sums[tx / 32] = count;
      atomicMax(&storage.above, ~low);
      atomicMax(&storage.equal, high);
    }
    __syncthreads();
    const auto other = device::warp::reduce_sum(storage.sums[lane]);
    const auto lo = ~storage.above, hi = storage.equal;
    if (other == 0) {
      for (uint32_t i = tx; i < k; i += kBlockSize)
        out[i] = static_cast<int32_t>(i);
      return true;
    }
    // Either all other keys are higher and fit, or the pivot is the
    // maximum and fills K. With exactly two keys either group can be cut.
    const bool invert = hi < pivot;
    const auto upper = invert ? n - other : other;
    if (lo != hi && !(lo > pivot && upper <= k) && !(invert && upper >= k)) return false;
    if (invert) {
      for (uint32_t i = tx; i < words; i += kBlockSize) {
        const auto valid = min(32u, n - 32 * i);
        bits[i] = ~bits[i] & (0xffffffffu >> (32 - valid));
      }
    }
    __syncthreads();
    const auto fill = k - min(upper, k);
    if (n <= 4096) {
      emit_bitmap<4, true>(bits, words, out, storage.sums, k, fill);
    } else if (words <= kBlockSize) {
      emit_bitmap<32, true>(bits, words, out, storage.sums, k, fill);
    } else if (words <= 2 * kBlockSize) {
      emit_bitmap<64, true>(bits, words, out, storage.sums, k, fill);
    } else {
      emit_bitmap<256, true>(bits, words, out, storage.sums, k, fill);
    }
    return true;
  }

  // A sliced final row may end at the last score, without float4 padding.
  template <typename F>
  SGL_DEVICE static void visit_scores(const float* scores, uint32_t n, F&& fn) {
    const auto full = n & ~3u;
    for_each_input(scores, full, fn);
    const auto id = full + threadIdx.x;
    if (id < n) fn(scores[id], id);
  }

  // A large boundary bin must never be truncated. Refine the ordered FP32 key
  // in up to three digits (12, 12, 8 bits), then compact ties in ID order.
  // Mapping keys outside the chosen prefix to the two end bins preserves the
  // rank of the k-th key and lets each pass use the same global k.
  template <bool Small = false>
  __device__ __noinline__ static void exact_select(const float* scores, uint32_t n, uint32_t k, int32_t* out, Smem& s) {
    const uint32_t tx = threadIdx.x;
    const uint32_t lane = tx % 32, warp = tx / 32;
    uint32_t key = 0, origin = 0, first_pass = 0;
    uint32_t keys[4];
    if constexpr (Small) {
      // At most four keys per lane. A certified row range lets us skip
      // constant leading digits and keep the input resident for compaction.
      uint32_t low = 0xffffffffu, high = 0;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const auto id = tx + i * kBlockSize;
        keys[i] = id < n ? tk::extract_exact_bin(scores[id]) : 0;
        if (id < n) low = min(low, keys[i]);
        high = max(high, keys[i]);
      }
      low = device::warp::reduce_min(low);
      high = device::warp::reduce_max(high);
      __syncthreads();
      if (lane == 0) {
        s.histogram[warp] = low;
        s.histogram[warp + kNumWarps] = high;
      }
      __syncthreads();
      origin = device::warp::reduce_min(s.histogram[lane]);
      const auto range = device::warp::reduce_max(s.histogram[lane + kNumWarps]) - origin;
      if (!range) {
        for (auto i = tx; i < k; i += kBlockSize)
          out[i] = static_cast<int32_t>(i);
        return;
      }
      // Build the bitmap for the row maximum. It is final if the maximum
      // fills K or every remaining score equals the observed minimum.
      __syncthreads();
      uint32_t maxima = 0;
      bool mixed = false;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const auto is_max = keys[i] == origin + range;
        const auto mask = __ballot_sync(0xffffffff, is_max);
        if (lane == 0) s.histogram[i * kNumWarps + warp] = mask;
        maxima += __popc(mask);
        mixed |= tx + i * kBlockSize < n && !is_max && keys[i] != origin;
      }
      if (lane == 0) s.warp_sum[warp] = maxima;
      const auto binary = !__syncthreads_or(mixed);
      maxima = device::warp::reduce_sum(s.warp_sum[lane]);
      if (binary || maxima >= k) {
        __syncthreads();
        return emit_bitmap<4, true>(s.histogram, (n + 31) / 32, out, s.warp_sum, k, k - min(maxima, k));
      }
      first_pass = range < kHistSize ? 2 : (range < (1u << 20) ? 1 : 0);
    }
#pragma unroll 1
    for (uint32_t pass = first_pass; pass < 3; ++pass) {
      const uint32_t shift = pass == 0 ? 20 : (pass == 1 ? 8 : 0);

      __syncthreads();
      init_histogram(s.histogram, tx);
      if (tx == 0) s.count_gt = 0;
      __syncthreads();
      const auto tally = [&](uint32_t value) {
        const auto digit = (value - origin) >> shift;
        const auto relative = digit - min(digit, key >> shift);
        atomicAdd(&s.histogram[min(relative, kHistSize - 1)], 1);
      };
      if constexpr (Small) {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i)
          if (tx + i * kBlockSize < n) tally(keys[i]);
      } else {
        visit_scores(scores, n, [&](float v, uint32_t) { tally(tk::extract_exact_bin(v)); });
      }
      __syncthreads();
      key |= threshold_bin(k, n, s) << shift;
    }
    key += origin;
    // A one-pass row fits entirely in this histogram. Otherwise the last
    // digit has only eight bits and all higher prefixes landed above 255.
    uint32_t above = 0;
    for (uint32_t i = tx; i < kHistSize; i += kBlockSize) {
      if (i > s.threshold_bin) above += s.histogram[i];
    }
    const auto warp_above = device::warp::reduce_sum(above);
    if (lane == 0) atomicAdd(&s.count_gt, warp_above);
    __syncthreads();
    uint32_t remaining = k - s.count_gt;
    uint32_t base = 0;
#pragma unroll 4
    for (uint32_t start = 0; start < (Small ? 4 * kBlockSize : n); start += kBlockSize) {
      const auto id = start + tx;
      const auto val = Small ? keys[start / kBlockSize] : (id < n ? tk::extract_exact_bin(scores[id]) : 0);
      const auto gt = __ballot_sync(0xffffffff, val > key);
      const auto eq = __ballot_sync(0xffffffff, id < n && val == key);
      // Each half holds at most 1024. One warp reduction counts both.
      if (lane == 0) s.warp_sum[warp] = (__popc(gt) << 16) | __popc(eq);
      __syncthreads();
      const auto pair = s.warp_sum[lane];
      const auto total = device::warp::reduce_sum(pair);
      const auto before = device::warp::reduce_sum(lane < warp ? pair : 0u);
      __syncthreads();
      const auto lower = (1u << lane) - 1;
      const auto tie_rank = (before & 0xffff) + __popc(eq & lower);
      if (id < n && (val > key || (val == key && tie_rank < remaining))) {
        const auto rank = (before >> 16) + __popc(gt & lower) + min(tie_rank, remaining);
        out[base + rank] = static_cast<int32_t>(id);
      }
      const auto take = min(remaining, total & 0xffff);
      base += (total >> 16) + take;
      remaining -= take;
      if (base == k) break;
    }
  }

  SGL_DEVICE static void rank_ties(const float* scores, uint32_t n, uint32_t need, Storage& storage) {
    const auto tx = threadIdx.x;
    auto* bits = storage.bits;
    if (need < storage.equal && need > 0) {
      const tk::TopKProblem problem{.in = scores, .out = storage.winners, .topk = need, .seq_len = n};
      handle_tie(storage.ties, problem, 0, storage.equal, need, nullptr);
      __syncthreads();
    }
    if (tx < need) {
      const auto id = need == storage.equal ? storage.ties[tx].idx : storage.winners[tx];
      atomicOr(&bits[id / 32], 1u << (id % 32));
    }
    __syncthreads();
  }

  // Issue independent vector loads for a full tile pair before updating
  // shared memory. A short final tile still uses the bounds-checked reader.
  template <typename F>
  SGL_DEVICE static void visit_vectors(const float* scores, uint32_t n, F&& fn) {
    constexpr uint32_t Tile = 4 * kBlockSize;
    const auto tx = threadIdx.x;
    uint32_t i = 0;
    for (; i + 2 * Tile <= n; i += 2 * Tile) {
      vec_t a, b;
      a.load(scores, i / 4 + tx);
      b.load(scores, i / 4 + tx + kBlockSize);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j)
        fn(a[j], i + tx * 4 + j);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j)
        fn(b[j], i + Tile + tx * 4 + j);
    }
    visit_scores(scores + i, n - i, [&](float v, uint32_t id) { fn(v, i + id); });
  }

  // For closely spaced scores a full FP16 bin can cover the entire row.
  // Histogram shifted FP32 keys around the sample instead. Both end bins
  // saturate, so an outlier can only force another pass, never change rank.
  __device__ __noinline__ static bool
  narrow_select(const float* scores, uint32_t n, uint32_t k, int32_t* out, Storage& storage) {
    const auto tx = threadIdx.x;
    auto& s = storage.radix;
    auto* bits = storage.bits;
    const auto words = (n + 31) / 32;
    auto shift = storage.shift;
    auto base = storage.pivot >> shift;
    // Leave slack below the sample minimum, with most headroom above
    // the maximum for unseen high scores near the top-K threshold.
    base -= min(base, kHistSize / 8);
    uint32_t threshold;
    for (;;) {
      visit_scores(scores, n, [&](float v, uint32_t) {
        const auto key = tk::extract_exact_bin(v) >> shift;
        atomicAdd(&s.histogram[min(key - min(key, base), kHistSize - 1)], 1);
      });
      __syncthreads();
      const auto bin = threshold_bin(k, n, s);
      const auto size = s.histogram[bin];
      if (bin == 0 || bin == kHistSize - 1) return false;
      threshold = (base + bin) << shift;
      // The small tie ranker compares floats. Keep keys around zero,
      // infinities and NaNs on the integer path.
      const bool normal =
          threshold >= 0x00800000u && threshold < 0xff800000u && (threshold < 0x7f800000u || threshold >= 0x80800000u);
      if (!shift || (size <= kRankLimit && normal)) break;
      // At most 11 unresolved bits. Reserve a bin on either side.
      base = threshold - 1;
      shift = 0;

      __syncthreads();
      init_histogram(s.histogram, tx);
      __syncthreads();
    }
    __syncthreads();
    for (auto i = tx; i < words; i += kBlockSize)
      bits[i] = 0;
    if (tx == 0) storage.above = 0;
    __syncthreads();
    if (shift) {
      visit_scores(scores, n, [&](float v, uint32_t id) {
        const auto digit = tk::extract_exact_bin(v) >> shift;
        if (digit > (threshold >> shift)) {
          atomicOr(&bits[id / 32], 1u << (id % 32));
          atomicAdd(&storage.above, 1);
        } else if (digit == (threshold >> shift)) {
          const auto pos = atomicAdd(&storage.equal, 1);
          storage.ties[pos] = {v, id};
        }
      });
      __syncthreads();
      rank_ties(scores, n, k - storage.above, storage);
    } else {
      // The exact cutoff may have arbitrarily many ties. Save the strictly
      // higher IDs in the output buffer until the tie bitmap is truncated.
      visit_scores(scores, n, [&](float v, uint32_t id) {
        const auto key = tk::extract_exact_bin(v);
        if (key > threshold)
          out[atomicAdd(&storage.above, 1)] = id;
        else if (key == threshold)
          atomicOr(&bits[id / 32], 1u << (id % 32));
      });
      __syncthreads();
      const auto above = storage.above;
      const auto groups = (words + kBlockSize - 1) / kBlockSize;
      const auto begin = tx * groups, end = min(words, begin + groups);
      uint32_t count = 0;
      for (uint32_t i = begin; i < end; ++i)
        count += __popc(bits[i]);
      const auto prefix = bitmap_prefix(count, storage.sums);
      auto remain = k - above - min(k - above, prefix);
      for (uint32_t i = begin; i < end; ++i) {
        auto mask = bits[i], take = static_cast<uint32_t>(__popc(mask));
        if (take > remain) {
          while (remain) {
            mask &= mask - 1;
            --remain;
          }
          bits[i] ^= mask;
        } else {
          remain -= take;
        }
      }
      __syncthreads();
      for (auto i = tx; i < above; i += kBlockSize) {
        const auto id = out[i];
        atomicOr(&bits[id / 32], 1u << (id % 32));
      }
      __syncthreads();
    }
    if (words <= 2 * kBlockSize)
      emit_bitmap<64>(bits, words, out, storage.sums);
    else
      emit_bitmap<256>(bits, words, out, storage.sums);
    return true;
  }

  SGL_DEVICE static bool try_dense(const float* scores, uint32_t n, uint32_t k, int32_t* out, Storage& storage) {
    const auto tx = threadIdx.x;
    bool dense = false;
    if (tx < 32 && n >= 32) {
      const auto sample = tk::extract_exact_bin(scores[tx < 16 ? tx : n - 32 + tx]);
      const auto high = device::warp::reduce_max(sample), low = device::warp::reduce_min(sample);
      const auto many_high = __popc(__ballot_sync(0xffffffff, sample == high));
      const auto many_low = __popc(__ballot_sync(0xffffffff, sample == low));
      // Repeated sample extrema suggest ties. A narrow sample span can
      // instead use two histogram digits. Neither test accepts a winner.
      const bool repeated = many_high >= 3 || many_low >= 16 || (many_high >= 2 && many_low >= 2);
      dense = repeated || (high - low < (1u << (2 * kResidualBits)));
      if (tx == 0) {
        storage.pivot = repeated && many_high >= 2 ? high : low;
        storage.shift = repeated ? kRepeated : max(0, 32 - __clz(high - low) - kResidualBits);
      }
    }
    if (!__syncthreads_or(dense)) return false;
    const bool ok = storage.shift == kRepeated ? repeated_select(scores, n, k, out, storage)
                                               : narrow_select(scores, n, k, out, storage);
    if (!ok) exact_select(scores, n, k, out, storage.radix);
    return true;
  }

  template <bool Small>
  SGL_DEVICE static void select(const float* scores, uint32_t n, uint32_t k, int32_t* out) {
    const auto tx = threadIdx.x;
    if (n <= k) {
      for (auto i = tx; i < k; i += kBlockSize)
        out[i] = i < n ? static_cast<int32_t>(i) : -1;
      return;
    }
    __shared__ tk::MaxSmem<Storage> scratch;
    auto& storage = *reinterpret_cast<Storage*>(&scratch);
    auto& s = storage.radix;
    if (n > kWords * 32) return exact_select(scores, n, k, out, s);
    auto* bits = storage.bits;
    const auto words = (n + 31) / 32;

    init_histogram(s.histogram, tx);
    if (tx == 0) storage.equal = storage.above = 0;
    if constexpr (Small) {
      __syncthreads();
    } else {
      if (try_dense(scores, n, k, out, storage)) return;
    }
    // At most one float4 per thread on short rows. Keep it live across
    // threshold search, including a scalar tail for the final partial vector.
    vec_t cached;
    if constexpr (Small) {
      if (tx < n / 4) cached.load(scores, tx);
    }
    const auto visit = [&](bool histogram, auto f) {
      if constexpr (Small) {
        if (tx < n / 4) {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j)
            f(cached[j], tx * 4 + j);
        }
        if (tx < n % 4) f(scores[n / 4 * 4 + tx], n / 4 * 4 + tx);
      } else if (histogram) {
        visit_vectors(scores, n, f);
      } else {
        visit_scores(scores, n, f);
      }
    };
    visit(true, [&](float v, uint32_t) { atomicAdd(&s.histogram[tk::extract_coarse_bin<kHistBits>(v)], 1); });
    __syncthreads();
    const auto cutoff = threshold_bin(k, n, s);
    // The two extreme ranges include all NaNs and infinities. Use the
    // original FP32 bit keys for them, and for bins touching signed zero.
    const bool extreme = tx < 64 && (s.histogram[tx] || s.histogram[kHistSize - 1 - tx]);
    const auto candidates = s.histogram[cutoff];
    if (__syncthreads_or(extreme) || candidates > kRankLimit || cutoff == 0x7ff || cutoff == 0x800) {
      return exact_select<Small>(scores, n, k, out, s);
    }
    const auto [lo, hi] = tk::coarse_bin_bounds<kHistBits>(cutoff);
    for (auto i = tx; i < words; i += kBlockSize)
      bits[i] = 0;
    __syncthreads();
    visit(false, [&](float v, uint32_t id) {
      if (v >= hi) {
        atomicOr(&bits[id / 32], 1u << (id % 32));
        atomicAdd(&storage.above, 1);
      } else if (v >= lo) {
        const auto pos = atomicAdd(&storage.equal, 1);
        if (pos < kRankLimit) storage.ties[pos] = {v, id};
      }
    });
    __syncthreads();
    const auto need = k - storage.above;
    // Never rank an incomplete set of threshold candidates.
    if (storage.above > k || storage.equal > kRankLimit || need > storage.equal) {
      return exact_select<Small>(scores, n, k, out, s);
    }
    rank_ties(scores, n, need, storage);
    if constexpr (Small) {
      emit_bitmap<4>(bits, words, out, storage.sums);
    } else if (words <= 2 * kBlockSize) {
      emit_bitmap<64>(bits, words, out, storage.sums);
    } else {
      emit_bitmap<256>(bits, words, out, storage.sums);
    }
  }
};

struct SelectParams {
  const float* scores;
  const int32_t* counts;
  const int32_t* visible;
  const int32_t* pages;
  const int32_t* requests;
  int32_t* out;
  int64_t score_stride, page_stride, out_stride;
  uint32_t width, k, ratio_bits, out_cols, page_rows, page_cols;
};

template <bool Small>
__global__ __launch_bounds__(OrderedTopK::kBlockSize, 2) void select_kernel(const SelectParams p) {
  const auto row = blockIdx.x;
  const auto n = min(static_cast<uint32_t>(max(0, p.counts[row])), p.width);
  __shared__ int32_t blocks[OrderedTopK::kMaxTopK];
  OrderedTopK::select<Small>(p.scores + row * p.score_stride, n, p.k, blocks);
  __syncthreads();

  // Order logical blocks before mapping to pages so cache placement cannot
  // change the sparse attention reduction order. The tail is never ranked.
  const uint32_t request = p.requests ? p.requests[row] : row;
  const auto out = p.out + row * p.out_stride;
  const auto mask = (1u << p.ratio_bits) - 1;
  const auto history = min(n, p.k) << p.ratio_bits;
  const auto end = history + (p.visible[row] & mask);
  for (uint32_t i = threadIdx.x; i < p.out_cols; i += OrderedTopK::kBlockSize) {
    int32_t slot = -1;
    if (i < end && request < p.page_rows) {
      const uint32_t block = i < history ? blocks[i >> p.ratio_bits] : n;
      const auto token = (block << p.ratio_bits) + (i & mask);
      if (token / 64 < p.page_cols) slot = p.pages[request * p.page_stride + token / 64] * 64 + token % 64;
    }
    out[i] = slot;
  }
}

inline void select(
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView visible,
    tvm::ffi::TensorView pages,
    tvm::ffi::Optional<tvm::ffi::TensorView> requests,
    tvm::ffi::TensorView out,
    uint32_t ratio) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto width = SymbolicSize{"width"};
  auto stride = SymbolicSize{"stride"};
  auto cols = SymbolicSize{"cols"};
  auto out_stride = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, width})
      .with_strides({stride, 1})
      .with_dtype<float>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(scores);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(counts).verify(visible);
  TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(pages);
  TensorMatcher({rows, cols}).with_strides({out_stride, 1}).with_dtype<int32_t>().with_device(device).verify(out);
  if (requests.has_value()) {
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(requests.value());
  } else {
    RuntimeCheck(pages.size(0) == rows.unwrap(), "expected one page table per score row");
  }
  RuntimeCheck(ratio == 2 || ratio == 4 || ratio == 8, "invalid CSA compression ratio");
  RuntimeCheck(rows.unwrap() <= INT32_MAX && width.unwrap() <= INT32_MAX / ratio, "invalid CSA score layout");
  RuntimeCheck(pages.size(0) <= INT32_MAX && pages.size(1) <= INT32_MAX, "invalid CSA page table");
  RuntimeCheck(
      cols.unwrap() % ratio == ratio - 1 && (rows.unwrap() <= 1 || out_stride.unwrap() >= cols.unwrap()),
      "invalid CSA output layout");
  const auto k = cols.unwrap() / ratio;
  RuntimeCheck(k > 0 && k <= OrderedTopK::kMaxTopK, "invalid CSA topk");
  if (rows.unwrap() == 0) return;
  const SelectParams params{
      static_cast<const float*>(scores.data_ptr()),
      static_cast<const int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(visible.data_ptr()),
      static_cast<const int32_t*>(pages.data_ptr()),
      requests.has_value() ? static_cast<const int32_t*>(requests.value().data_ptr()) : nullptr,
      static_cast<int32_t*>(out.data_ptr()),
      stride.unwrap(),
      pages.stride(0),
      out_stride.unwrap(),
      static_cast<uint32_t>(width.unwrap()),
      static_cast<uint32_t>(k),
      static_cast<uint32_t>(std::countr_zero(ratio)),
      static_cast<uint32_t>(cols.unwrap()),
      static_cast<uint32_t>(pages.size(0)),
      static_cast<uint32_t>(pages.size(1))};
  LaunchKernel(static_cast<uint32_t>(rows.unwrap()), OrderedTopK::kBlockSize, device.unwrap())
      .launch(width.unwrap() <= 4096 ? select_kernel<true> : select_kernel<false>, params);
}

}  // namespace ling_csa
}  // namespace sglang
