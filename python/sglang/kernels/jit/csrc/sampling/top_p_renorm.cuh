#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// Top-p renormalisation of fp32 probability rows, one CTA per row, same rule as FlashInfer's top_p_renorm_probs:
// the nucleus is the shortest descending prefix whose mass reaches top_p times the row's own mass, every entry >= its
// smallest value is kept (ties kept), NaN and non-positive entries never are, and the kept entries are divided by their
// sum unless that sum is <= 1e-8. top_p >= 1 keeps every positive entry.
//
// The first pass sums the row and the mass at or above a few fixed thresholds, and collects the entries >= 2^-12 (at
// most 4096 while the row's mass is <= 1). When those reach the target, as in a peaked LM row, the threshold is found
// by sorting them in shared memory and the second pass writes the output. Otherwise a radix selection on the fp32 bit
// pattern (which orders non-negative floats) narrows the boundary: an 11-bit mass histogram of bits [30:20], then the
// boundary bin's entries sorted when they fit, else its next digits [19:9] and [8:0]. The histogram skips entries below
// the largest threshold whose mass already reaches the target, since the boundary cannot be below it. Bin masses are
// exact integer sums of mantissas (every entry of a bin shares one exponent): shared-memory float atomicAdd is a
// compare-and-swap loop (ATOMS.CAST.SPIN) on SM107, integer add is native.
namespace sglang {
namespace top_p_renorm {

constexpr uint32_t kBins = 2048;
constexpr uint32_t kMaxCand = 4096;
constexpr uint32_t kUnroll = 4;
constexpr uint32_t kNoKey = 0xffffffffu;
constexpr uint32_t kFullMask = 0xffffffffu;
constexpr float kFastCut = 0x1p-12f;  // 1 / kMaxCand: no more entries than kMaxCand reach it in a row of mass <= 1
constexpr float kMidCut = 0x1p-16f;   // arbitrary; tighter histogram cutoffs for rows the fast path does not serve
constexpr float kLowCut = 0x1p-20f;

struct Params {
  const float* __restrict__ probs;
  const float* __restrict__ top_p;
  float* __restrict__ out;
  int64_t in_stride;
  int64_t out_stride;
  uint32_t vocab;
};

SGL_DEVICE uint32_t warp_min(uint32_t x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    x = min(x, __shfl_xor_sync(kFullMask, x, o));
  return x;
}

SGL_DEVICE uint32_t warp_max(uint32_t x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    x = max(x, __shfl_xor_sync(kFullMask, x, o));
  return x;
}

template <uint32_t kThreads>
struct Cta {
  static_assert(kThreads % 32 == 0 && kBins % kThreads == 0 && kMaxCand % kThreads == 0 && kThreads <= 1024);
  static constexpr uint32_t kWarps = kThreads / 32;
  static constexpr uint32_t kBinsPerThread = kBins / kThreads;
  static constexpr uint32_t kCandPerThread = kMaxCand / kThreads;

  struct Smem {
    uint32_t mant_hi[kBins];  // per bin: sum of (24-bit mantissa >> 12); < 2^31 for any row below 2^19 entries
    uint32_t mant_lo[kBins];  // per bin: sum of (mantissa & 0xfff)
    float cand[kMaxCand];
    float warp_buf[kWarps];
    float4 warp_buf4[kWarps];
    float above;  // mass of the current range's bins above the boundary bin
    float bin_mass;
    uint32_t bin;
    uint32_t ncand;
    uint32_t key;   // smallest qualifying position, by atomicMin
    uint32_t last;  // largest non-empty position, by atomicMax
  };

  /// \brief Block-wide exclusive prefix sum over threads in index order; `total` gets the block sum.
  static SGL_DEVICE float exclusive_scan(float x, float* warp_buf, float& total) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float inc = x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(kFullMask, inc, o);
      if (lane >= static_cast<uint32_t>(o)) inc += y;
    }
    if (lane == 31) warp_buf[warp] = inc;
    __syncthreads();
    if (warp == 0) {
      float w = lane < kWarps ? warp_buf[lane] : 0.0f;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(kFullMask, w, o);
        if (lane >= static_cast<uint32_t>(o)) w += y;
      }
      if (lane < kWarps) warp_buf[lane] = w;
    }
    __syncthreads();
    const float before = (warp > 0 ? warp_buf[warp - 1] : 0.0f) + inc - x;
    total = warp_buf[kWarps - 1];
    __syncthreads();
    return before;
  }

  static SGL_DEVICE float sum(float x, float* warp_buf) {
    float total;
    exclusive_scan(x, warp_buf, total);
    return total;
  }

  /// \brief Block-wide sum of four floats; every thread adds the warp partials in the same order (block-uniform).
  static SGL_DEVICE float4 sum4(float4 x, float4* warp_buf4) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      x.x += __shfl_xor_sync(kFullMask, x.x, o);
      x.y += __shfl_xor_sync(kFullMask, x.y, o);
      x.z += __shfl_xor_sync(kFullMask, x.z, o);
      x.w += __shfl_xor_sync(kFullMask, x.w, o);
    }
    if ((threadIdx.x & 31) == 0) warp_buf4[threadIdx.x >> 5] = x;
    __syncthreads();
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      const float4 y = warp_buf4[w];
      r.x += y.x, r.y += y.y, r.z += y.z, r.w += y.w;
    }
    __syncthreads();
    return r;
  }

  /// \brief Calls f(x) on every 4 entries of the row (the scalar tail one at a time, zero-padded) with warp-uniform
  /// trip counts; lanes past the end see zeros.
  template <typename F>
  static SGL_DEVICE void for_each4(const float* row, uint32_t n, bool vec, F&& f) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp_base = threadIdx.x - lane;
    const uint32_t nv = vec ? n / 4 : 0;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    for (uint32_t i0 = warp_base; i0 < nv; i0 += kUnroll * kThreads) {
      float4 x[kUnroll];
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        const uint32_t i = i0 + u * kThreads + lane;
        x[u] = i < nv ? row4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u)
        f(x[u]);
    }
    for (uint32_t i0 = 4 * nv + warp_base; i0 < n; i0 += kThreads) {
      const uint32_t i = i0 + lane;
      f(make_float4(i < n ? row[i] : 0.0f, 0.0f, 0.0f, 0.0f));
    }
  }

  template <typename F>
  static SGL_DEVICE void for_each(const float* row, uint32_t n, bool vec, F&& f) {
    for_each4(row, n, vec, [&](float4 x) {
      f(x.x);
      f(x.y);
      f(x.z);
      f(x.w);
    });
  }

  /// \brief Appends v to s.cand when `in` (warp-collective: every lane calls it); slots past kMaxCand are counted only.
  static SGL_DEVICE void append_candidate(Smem& s, bool in, float v) {
    const uint32_t m = __ballot_sync(kFullMask, in);
    if (m != 0) {
      const uint32_t lane = threadIdx.x & 31, leader = __ffs(m) - 1;
      uint32_t base = 0;
      if (lane == leader) base = atomicAdd(&s.ncand, __popc(m));
      base = __shfl_sync(kFullMask, base, leader);
      const uint32_t slot = base + __popc(m & ((1u << lane) - 1));
      if (in && slot < kMaxCand) s.cand[slot] = v;
    }
  }

  static SGL_DEVICE void clear_hist(Smem& s) {
    for (uint32_t i = threadIdx.x; i < kBins; i += kThreads)
      s.mant_hi[i] = 0, s.mant_lo[i] = 0;
  }

  static SGL_DEVICE void hist_add(Smem& s, uint32_t bin, uint32_t bits) {
    const uint32_t e = bits >> 23;
    const uint32_t m = (bits & 0x7fffffu) | (e != 0 ? 0x800000u : 0u);
    atomicAdd(&s.mant_hi[bin], m >> 12);
    atomicAdd(&s.mant_lo[bin], m & 0xfffu);
  }

  /// \brief Mass of a bin whose entries all have biased exponent e: sum(mantissa) * 2^(max(e, 1) - 150).
  static SGL_DEVICE float bin_mass(const Smem& s, uint32_t bin, uint32_t e) {
    const double total = static_cast<double>(s.mant_hi[bin]) * 4096.0 + static_cast<double>(s.mant_lo[bin]);
    const int k = static_cast<int>(e == 0 ? 1 : e) - 150;
    return static_cast<float>(total * __longlong_as_double(static_cast<long long>(k + 1023) << 52));
  }

  /// \brief Picks the boundary bin of the histogram: the highest bin where the mass accumulated from the top reaches
  /// `need`, or the lowest non-empty bin when rounding leaves every bin short. Sets s.bin, s.above, s.bin_mass.
  /// Level 0 bins are bits >> 20, so a bin's exponent is bin >> 3; deeper levels pass the range's exponent `e_fixed`.
  static SGL_DEVICE void find_boundary(Smem& s, uint32_t num_bins, bool level0, uint32_t e_fixed, float need) {
    const uint32_t t = threadIdx.x;
    // positions run downward (position q is bin num_bins-1-q); thread t holds kBinsPerThread consecutive positions
    float m[kBinsPerThread], part = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kBinsPerThread; ++j) {
      const uint32_t q = kBinsPerThread * t + j, bin = num_bins - 1 - q;
      m[j] = q < num_bins ? bin_mass(s, bin, level0 ? bin >> 3 : e_fixed) : 0.0f;
      part += m[j];
    }
    if (t == 0) s.key = kNoKey, s.last = 0;
    float binned;
    const float before = exclusive_scan(part, s.warp_buf, binned);
    uint32_t key = kNoKey, last = 0;
    float run = before;
#pragma unroll
    for (uint32_t j = 0; j < kBinsPerThread; ++j) {
      const uint32_t q = kBinsPerThread * t + j;
      if (m[j] > 0.0f) {
        last = q;
        if (run + m[j] >= need) key = min(key, q);
      }
      run += m[j];
    }
    key = warp_min(key);
    last = warp_max(last);
    if ((t & 31) == 0) {
      if (key != kNoKey) atomicMin(&s.key, key);
      atomicMax(&s.last, last);
    }
    __syncthreads();
    const uint32_t pick = s.key != kNoKey ? s.key : s.last;
    if (pick / kBinsPerThread == t) {
      float above = before;
#pragma unroll
      for (uint32_t j = 0; j < kBinsPerThread; ++j) {
        if (kBinsPerThread * t + j == pick) s.bin = num_bins - 1 - pick, s.bin_mass = m[j], s.above = above;
        above += m[j];
      }
    }
    __syncthreads();
  }

  /// \brief Sorts s.cand[0, n) in descending order, padding to a power of two with -1.
  static SGL_DEVICE void sort_desc(Smem& s, uint32_t n) {
    uint32_t n2 = 2;
    while (n2 < n)
      n2 <<= 1;
    for (uint32_t i = n + threadIdx.x; i < n2; i += kThreads)
      s.cand[i] = -1.0f;
    __syncthreads();
    for (uint32_t k = 2; k <= n2; k <<= 1) {
      for (uint32_t j = k >> 1; j > 0; j >>= 1) {
        for (uint32_t i = threadIdx.x; i < n2; i += kThreads) {
          const uint32_t ixj = i ^ j;
          if (ixj > i) {
            const float a = s.cand[i], b = s.cand[ixj];
            if ((i & k) == 0 ? a < b : a > b) s.cand[i] = b, s.cand[ixj] = a;
          }
        }
        __syncthreads();
      }
    }
  }

  /// \brief Threshold inside `nc` candidates: the value at which their descending prefix mass first reaches `need`
  /// (the smallest candidate when it never does). `kept` gets the candidates' mass at or above it.
  static SGL_DEVICE float select_in_candidates(Smem& s, uint32_t nc, float need, float& kept) {
    const uint32_t t = threadIdx.x;
    if (nc == 0) {  // only reachable when every binned entry is subnormal
      kept = 0.0f;
      return 0.0f;
    }
    sort_desc(s, nc);
    float x[kCandPerThread], part = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kCandPerThread; ++k) {
      const uint32_t idx = kCandPerThread * t + k;
      x[k] = idx < nc ? s.cand[idx] : 0.0f;
      part += x[k];
    }
    if (t == 0) s.key = kNoKey;
    float cand_total;
    float before = exclusive_scan(part, s.warp_buf, cand_total);
    uint32_t key = kNoKey;
#pragma unroll
    for (uint32_t k = 0; k < kCandPerThread; ++k) {
      const uint32_t idx = kCandPerThread * t + k;
      if (idx < nc && before + x[k] >= need) key = min(key, idx);
      before += x[k];
    }
    key = warp_min(key);
    if ((t & 31) == 0 && key != kNoKey) atomicMin(&s.key, key);
    __syncthreads();
    const float thresh = s.cand[s.key != kNoKey ? s.key : nc - 1];
    float kp = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kCandPerThread; ++k)
      kp += (kCandPerThread * t + k < nc && x[k] >= thresh) ? x[k] : 0.0f;
    kept = sum(kp, s.warp_buf);
    return thresh;
  }

  /// \brief Radix selection over the entries >= cutoff (the boundary is known to be >= cutoff). Returns the threshold;
  /// `kept` gets the mass at or above it.
  static SGL_DEVICE float
  radix_select(Smem& s, const float* row, uint32_t n, bool vec, float cutoff, float need, float& kept) {
    const uint32_t t = threadIdx.x;
    clear_hist(s);
    __syncthreads();
    for_each(row, n, vec, [&](float v) {
      if (v > 0.0f && v >= cutoff) hist_add(s, __float_as_uint(v) >> 20, __float_as_uint(v));
    });
    __syncthreads();
    float above_all = 0.0f;
    uint32_t prefix = 0;  // bits >> shift of the boundary range
    for (uint32_t level = 0;; ++level) {
      const uint32_t shift = level == 0 ? 20 : (level == 1 ? 9 : 0);
      // the exponent is bits [30:23]: prefix >> 3 after level 0, prefix >> 14 after level 1
      find_boundary(s, level == 2 ? 512 : kBins, level == 0, level == 1 ? prefix >> 3 : prefix >> 14, need);
      prefix = (level == 0 ? 0 : prefix << (level == 1 ? 11 : 9)) | s.bin;
      above_all += s.above;
      need -= s.above;
      if (level == 2) {  // every entry of this bin has the same bit pattern
        kept = above_all + s.bin_mass;
        return __uint_as_float(prefix);
      }
      // collect the boundary bin's entries; histogram the next digit of the same entries in case they overflow
      const uint32_t next_shift = level == 0 ? 9 : 0;
      const uint32_t next_mask = level == 0 ? kBins - 1 : 511;
      clear_hist(s);
      if (t == 0) s.ncand = 0;
      __syncthreads();
      for_each(row, n, vec, [&](float v) {
        const uint32_t b = __float_as_uint(v);
        const bool in = v > 0.0f && v >= cutoff && (b >> shift) == prefix;
        append_candidate(s, in, v);
        if (in) hist_add(s, (b >> next_shift) & next_mask, b);
      });
      __syncthreads();
      const uint32_t nc = s.ncand;
      if (nc <= kMaxCand) {
        float kept_bin;
        const float thresh = select_in_candidates(s, nc, need, kept_bin);
        kept = above_all + kept_bin;
        return thresh;
      }
    }
  }
};

template <bool kUsePDL, uint32_t kThreads>
__global__ __launch_bounds__(kThreads) void top_p_renorm_kernel(const __grid_constant__ Params p) {
  using C = Cta<kThreads>;
  __shared__ typename C::Smem s;
  const uint32_t t = threadIdx.x;
  const float* row = p.probs + blockIdx.x * p.in_stride;
  float* out = p.out + blockIdx.x * p.out_stride;
  const uint32_t n = p.vocab;
  const bool vec = ((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(out)) & 15) == 0;

  if (t == 0) s.ncand = 0;
  device::PDLWaitPrimary<kUsePDL>();
  const float top_p = p.top_p[blockIdx.x];
  __syncthreads();

  // row mass (.x) and the mass at or above kFastCut / kMidCut / kLowCut; the entries >= kFastCut become candidates
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accumulate = [&](float v) {
    acc.x += v > 0.0f ? v : 0.0f;
    acc.y += v >= kFastCut ? v : 0.0f;
    acc.z += v >= kMidCut ? v : 0.0f;
    acc.w += v >= kLowCut ? v : 0.0f;
  };
  C::for_each4(row, n, vec, [&](float4 x) {
    accumulate(x.x), accumulate(x.y), accumulate(x.z), accumulate(x.w);
    // fmaxf drops NaN; one vote per 4 entries, since almost none reach kFastCut
    if (__any_sync(kFullMask, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)) >= kFastCut)) {
      C::append_candidate(s, x.x >= kFastCut, x.x);
      C::append_candidate(s, x.y >= kFastCut, x.y);
      C::append_candidate(s, x.z >= kFastCut, x.z);
      C::append_candidate(s, x.w >= kFastCut, x.w);
    }
  });
  const float4 mass = C::sum4(acc, s.warp_buf4);
  const float total = mass.x, need = top_p * total;

  // block-uniform from here to the write pass
  float thresh, kept;
  if (!(total > 0.0f)) {
    thresh = __int_as_float(0x7f800000), kept = 0.0f;
  } else if (top_p >= 1.0f) {
    thresh = 0.0f, kept = total;
  } else if (mass.y >= need && s.ncand <= kMaxCand) {
    thresh = C::select_in_candidates(s, s.ncand, need, kept);
  } else {
    // entries below (1 - top_p) / (2 * vocab) sum to under (1 - top_p) / 2, so with mass >= 1/2 they cannot reach it
    const float safe_cut = total >= 0.5f ? (1.0f - top_p) * 0.5f / static_cast<float>(n) : 0.0f;
    const float cutoff = mass.z >= need ? kMidCut : (mass.w >= need ? kLowCut : safe_cut);
    thresh = C::radix_select(s, row, n, vec, cutoff, need, kept);
  }

  const float inv = kept > 1e-8f ? 1.0f / kept : 1.0f;
  auto keep = [&](float v) { return v > 0.0f && v >= thresh ? v * inv : 0.0f; };
  const uint32_t nv = vec ? n / 4 : 0;
  const auto* row4 = reinterpret_cast<const float4*>(row);
  auto* out4 = reinterpret_cast<float4*>(out);
#pragma unroll 4
  for (uint32_t i = t; i < nv; i += kThreads) {
    const float4 x = row4[i];
    out4[i] = make_float4(keep(x.x), keep(x.y), keep(x.z), keep(x.w));
  }
  for (uint32_t i = 4 * nv + t; i < n; i += kThreads)
    out[i] = keep(row[i]);
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace top_p_renorm

template <bool kUsePDL, uint32_t kThreads>
struct TopPRenormKernel {
  static constexpr auto kernel = top_p_renorm::top_p_renorm_kernel<kUsePDL, kThreads>;

  static uint32_t occupancy() {
    return host::runtime::get_blocks_per_sm(kernel, kThreads);
  }

  /// \brief out[r] = top-p renormalisation of probs[r] at top_p[r]; probs and out must not alias.
  static void run(tvm::ffi::TensorView probs, tvm::ffi::TensorView top_p, tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"num_rows"};
    auto V = SymbolicSize{"vocab_size"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({N, V})  //
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(probs);
    TensorMatcher({N})  //
        .with_strides({1})
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(top_p);
    TensorMatcher({N, V})  //
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(device_)
        .with_dtype<float>()
        .verify(out);
    const auto num_rows = static_cast<uint32_t>(N.unwrap());
    const auto vocab_size = V.unwrap();
    if (num_rows == 0) return;
    CHECK_HOST(vocab_size > 0 && vocab_size < (int64_t{1} << 31)) << "top_p_renorm: vocab_size " << vocab_size;
    const auto params = top_p_renorm::Params{
        .probs = static_cast<const float*>(probs.data_ptr()),
        .top_p = static_cast<const float*>(top_p.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .in_stride = probs.stride(0),
        .out_stride = out.stride(0),
        .vocab = static_cast<uint32_t>(vocab_size),
    };
    LaunchKernel(num_rows, kThreads, device_.unwrap()).config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
