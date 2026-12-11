// Shared-K FP8 paged MQA logits for target-verify batches on gfx950 (CDNA4).
//
// In target-verify (L = next_n, e.g. 6 or 8), all next_n verify rows of a request
// attend over the same local preshuffled index-K pages. AITER's per-row paged MQA
// launches independent CTAs per verify row, loading every 8 KiB index-K page next_n
// times (6x-8x redundant K HBM/LLC traffic and page-table lookups).
//
// Here one (kNextN/2)-wave CTA processes all next_n verify rows of a request
// together: all waves cooperatively stream each preshuffled 64-key page once into
// 8.5 KiB LDS with coalesced uint4 loads, overlapped with 32x32x64 FP8 MFMA
// scoring of the previous page (kRpw = 2 rows per wave -> <= 122 VGPRs, 0 spills).
//
// Scores use the exact same CDNA4 scaled FP8 MFMA + ReLU + weighted head sum order
// as prefill_filter_topk_hip.cuh (build with -ffp-contract=off -fno-honor-nans).
// Uses 64-bit page offsets so >2 GiB index-K caches never overflow.

#pragma once

#ifndef USE_ROCM
#error "dsa/dcp_verify_paged_mqa_logits_hip.cuh targets gfx950 (ROCm wave64)"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace dcp_verify_mqa_hip {

typedef __attribute__((__vector_size__(8 * sizeof(int)))) int i32x8;
typedef __attribute__((__vector_size__(4 * sizeof(int)))) int i32x4;
typedef __attribute__((__vector_size__(2 * sizeof(int)))) int i32x2;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f32x4;
typedef __attribute__((__vector_size__(2 * sizeof(float)))) float f32x2;
typedef __attribute__((__vector_size__(16 * sizeof(float)))) float f32x16;

constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kPageSize = 64;
constexpr int kKeyBytesPerPage = kPageSize * kDim;  // 8192 B
constexpr int kPageBytes = kKeyBytesPerPage + kPageSize * 4;  // 8448 B
constexpr int kSchedMaxReqs = 128;

union V8 {
  i32x8 v;
  i32x4 h[2];
};

__device__ __forceinline__ float xor32(float x, int lane) {
  const int v = __builtin_bit_cast(int, x);
  const i32x2 r = __builtin_amdgcn_permlane32_swap(v, v, false, false);
  return __builtin_bit_cast(float, (lane & 32) ? r[0] : r[1]);
}

__device__ __forceinline__ f32x16 mfma_fp8(const V8& a, const V8& b, f32x16 c) {
  return __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(
      a.v, b.v, c, 0, 0, 0, 0x7f7f7f7f, 0, 0x7f7f7f7f);
}

__device__ __forceinline__ void load_q_row(
    V8 (&qa)[2], const uint8_t* __restrict__ q, int row_idx, int lane) {
  const int n = lane & 31, g = lane >> 5;
  const uint8_t* qp = q + (static_cast<int64_t>(row_idx) * kHeads + n) * kDim + g * 32;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    qa[kk].h[0] = *reinterpret_cast<const i32x4*>(qp + kk * 64);
    qa[kk].h[1] = *reinterpret_cast<const i32x4*>(qp + kk * 64 + 16);
  }
}

__device__ __forceinline__ float lane_score_lds_w(
    const f32x16& acc, const float* __restrict__ s_w_row, float scale, int lane) {
#pragma clang fp contract(off)
  const int g = lane >> 5;
  const float* wp = s_w_row + g * 4;
  float s = 0.f;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const f32x4 w4 = *reinterpret_cast<const f32x4*>(wp + m * 8);
    const f32x2 w0 = __builtin_shufflevector(w4, w4, 0, 1);
    const f32x2 w1 = __builtin_shufflevector(w4, w4, 2, 3);
    const f32x2 p0 = f32x2{fmaxf(acc[4 * m + 0], 0.f), fmaxf(acc[4 * m + 1], 0.f)} * w0;
    const f32x2 p1 = f32x2{fmaxf(acc[4 * m + 2], 0.f), fmaxf(acc[4 * m + 3], 0.f)} * w1;
    s = (m == 0) ? p0[0] : (s + p0[0]);
    s = s + p0[1];
    s = s + p1[0];
    s = s + p1[1];
  }
  s = s * scale;
  return s + xor32(s, lane);
}

// 1-CTA CUDA-graph-capturable persistent schedule builder (shared across all 24 DSA layers).
// Partitions each request's local 64-key pages across num_ctas so every CTA owns one
// request and a balanced contiguous page range [page_start, page_end).
__global__ __launch_bounds__(128) void dcp_verify_mqa_schedule_kernel(
    const int32_t* __restrict__ row_lens,  // [B * next_n]
    int4* __restrict__ sched,              // [num_ctas]: (req_b, page_start, page_end, req_max_len)
    int B,
    int next_n,
    int max_seq_len,
    int num_ctas) {
  __shared__ int s_len[kSchedMaxReqs];
  __shared__ int s_pages[kSchedMaxReqs];
  __shared__ int s_ctas[kSchedMaxReqs];
  __shared__ int s_off[kSchedMaxReqs + 1];
  __shared__ int s_total_ctas;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < B) {
    int l = 0;
    const int base = tid * next_n;
    for (int r = 0; r < next_n; ++r) {
      const int rl = row_lens[base + r];
      if (rl > l) l = rl;
    }
    if (l > max_seq_len) l = max_seq_len;
    s_len[tid] = l;
    s_pages[tid] = l > 0 ? ((l + kPageSize - 1) >> 6) : 0;
  }
  __syncthreads();

  if (tid == 0) {
    int tot_p = 0;
    int act = 0;
    for (int b = 0; b < B; ++b) {
      tot_p += s_pages[b];
      if (s_pages[b] > 0) ++act;
    }

    int off = 0;
    if (tot_p > 0 && act > 0) {
      const int extra = num_ctas > act ? (num_ctas - act) : 0;
      for (int b = 0; b < B; ++b) {
        const int pb = s_pages[b];
        int cb = 0;
        if (pb > 0) {
          cb = 1 + static_cast<int>((static_cast<int64_t>(extra) * pb) / tot_p);
          if (cb > pb) cb = pb;
          if (off + cb > num_ctas) cb = num_ctas - off;
        }
        s_ctas[b] = cb;
        off += cb;
      }
      // Rebalance any leftover CTAs (from short requests hitting cb == pb or floor
      // rounding) proportionally across requests with remaining page capacity.
      if (off < num_ctas) {
        int rem_cap = 0;
        for (int b = 0; b < B; ++b) {
          rem_cap += (s_pages[b] - s_ctas[b]);
        }
        if (rem_cap > 0) {
          const int need = min(num_ctas - off, rem_cap);
          for (int b = 0; b < B && off < num_ctas; ++b) {
            const int cap = s_pages[b] - s_ctas[b];
            if (cap > 0) {
              int add = static_cast<int>((static_cast<int64_t>(need) * cap) / rem_cap);
              if (add > cap) add = cap;
              if (off + add > num_ctas) add = num_ctas - off;
              s_ctas[b] += add;
              off += add;
            }
          }
          for (int b = 0; b < B && off < num_ctas; ++b) {
            if (s_ctas[b] < s_pages[b]) {
              ++s_ctas[b];
              ++off;
            }
          }
        }
      }
      off = 0;
      for (int b = 0; b < B; ++b) {
        s_off[b] = off;
        off += s_ctas[b];
      }
    } else {
      for (int b = 0; b < B; ++b) {
        s_ctas[b] = 0;
        s_off[b] = 0;
      }
    }
    s_off[B] = off;
    s_total_ctas = off;
  }
  __syncthreads();

  const int total_ctas = s_total_ctas;
  for (int c = tid; c < num_ctas; c += 128) {
    if (c >= total_ctas) {
      sched[c] = make_int4(0, 0, 0, 0);
      continue;
    }
    int lo = 0, hi = B;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_off[mid] <= c) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int b = lo;
    const int local_c = c - s_off[b];
    const int cb = s_ctas[b];
    const int pb = s_pages[b];
    const int p0 = (local_c * pb) / cb;
    const int p1 = ((local_c + 1) * pb) / cb;
    sched[c] = make_int4(b, p0, p1, s_len[b]);
  }
}

// Shared-K preshuffled target-verify paged MQA logits kernel.
// kWaves = kNextN / 2 waves per CTA (kRpw = 2 verify rows per wave -> <= 116 VGPRs, 0 spills,
// full dual-row MFMA pipelining, 100% coalesced page loads shared across all kNextN rows).
template <int kNextN>
__global__ __launch_bounds__((kNextN / 2) * 64) void dcp_verify_paged_mqa_logits_kernel(
    const uint8_t* __restrict__ q_fp8,       // [B * kNextN, 32, 128] uint8
    const uint8_t* __restrict__ kv_cache,    // [num_pages, page_stride] uint8 (preshuffled 16x16)
    const float* __restrict__ weights,       // [B * kNextN, 32] float32
    const int32_t* __restrict__ row_lens,    // [B * kNextN] int32
    const int32_t* __restrict__ block_tables,// [B * kNextN, bt_stride] int32
    const int4* __restrict__ sched,          // [gridDim.x]
    float* __restrict__ out_logits,          // [B * kNextN, out_stride] float32
    int64_t page_stride,
    int64_t bt_stride,
    int64_t out_stride,
    int max_seq_len) {
#pragma clang fp contract(off)
  static_assert(kNextN % 2 == 0 && kNextN >= 2 && kNextN <= 8, "kNextN in {2, 4, 6, 8}");
  constexpr int kWaves = kNextN / 2;
  constexpr int kThreads = kWaves * 64;
  constexpr int kRpw = 2;
  constexpr int kVecsPerPage = kKeyBytesPerPage / 16;  // 512 x uint4
  constexpr int kLoadsPerThread = (kVecsPerPage + kThreads - 1) / kThreads;

  const int4 task = sched[blockIdx.x];
  const int req_b = task.x;
  const int page_start = task.y;
  const int page_end = task.z;
  const int req_max_len = task.w;
  if (page_start >= page_end) return;

  __shared__ alignas(16) uint8_t s_kv[kKeyBytesPerPage];
  __shared__ alignas(16) float s_scale[kPageSize];
  __shared__ alignas(16) float s_w[kNextN][kHeads];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;   // 0 .. kWaves - 1
  const int lane = tid & 63;   // 0..63
  const int n = lane & 31;
  const int g = lane >> 5;
  const int row_base = req_b * kNextN;

  // Cooperatively load weights [kNextN, 32] into LDS (<1 KiB).
  for (int idx = tid; idx < kNextN * kHeads; idx += kThreads) {
    const int r = idx >> 5;
    const int h = idx & 31;
    s_w[r][h] = weights[static_cast<int64_t>(row_base + r) * kHeads + h];
  }

  // Each wave loads its 2 verify query rows into VGPRs and caches their exact row_lens.
  V8 qa[kRpw][2];
  int rlen[kRpw];
  const int w_r0 = wave * kRpw;
#pragma unroll
  for (int r = 0; r < kRpw; ++r) {
    const int row_idx = row_base + w_r0 + r;
    load_q_row(qa[r], q_fp8, row_idx, lane);
    rlen[r] = row_lens[row_idx];
  }

  // Last verify row of request b always holds the full page table for all kNextN rows.
  const int32_t* bt = block_tables + static_cast<int64_t>(row_base + (kNextN - 1)) * bt_stride;

  // Prologue: load first page into s_kv / s_scale.
  {
    const int64_t phys0 = static_cast<int64_t>(bt[page_start]);
    const uint8_t* pbase = kv_cache + phys0 * page_stride;
    const uint4* gsrc = reinterpret_cast<const uint4*>(pbase);
    uint4* ldst = reinterpret_cast<uint4*>(s_kv);
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = i * kThreads + tid;
      if (idx < kVecsPerPage) ldst[idx] = gsrc[idx];
    }
    if (tid < kPageSize) {
      s_scale[tid] = *reinterpret_cast<const float*>(pbase + kKeyBytesPerPage + tid * 4);
    }
  }
  __syncthreads();

  // Precompute lane-invariant preshuffle LDS offsets for half=0 (keys 0..31) and half=1 (keys 32..63).
  const int tok_in_t = n & 15;
  const int sub_tile = n >> 4;  // 0 or 1
  const int b0_c0 = (g * 2) * 256 + tok_in_t * 16;
  const int b0_c1 = (g * 2 + 1) * 256 + tok_in_t * 16;
  const int b1_c0 = (4 + g * 2) * 256 + tok_in_t * 16;
  const int b1_c1 = (5 + g * 2) * 256 + tok_in_t * 16;

  const int out_limit = max_seq_len;

  for (int p = page_start; p < page_end; ++p) {
    // Overlap NEXT page global loads into VGPRs while scoring CURRENT page from LDS.
    // Explicit scalars avoid LLVM promoting an array to scratch or extra LDS.
    uint4 nk0 = {0u, 0u, 0u, 0u}, nk1 = {0u, 0u, 0u, 0u};
    uint4 nk2 = {0u, 0u, 0u, 0u}, nk3 = {0u, 0u, 0u, 0u};
    float next_sc = 0.f;
    const bool has_next = (p + 1 < page_end);
    if (has_next) {
      const int64_t next_phys = static_cast<int64_t>(bt[p + 1]);
      const uint8_t* pbase = kv_cache + next_phys * page_stride;
      const uint4* gsrc = reinterpret_cast<const uint4*>(pbase);
      if constexpr (kLoadsPerThread >= 1) {
        if (tid < kVecsPerPage) nk0 = gsrc[tid];
      }
      if constexpr (kLoadsPerThread >= 2) {
        const int idx = kThreads + tid;
        if (idx < kVecsPerPage) nk1 = gsrc[idx];
      }
      if constexpr (kLoadsPerThread >= 3) {
        const int idx = 2 * kThreads + tid;
        if (idx < kVecsPerPage) nk2 = gsrc[idx];
      }
      if constexpr (kLoadsPerThread >= 4) {
        const int idx = 3 * kThreads + tid;
        if (idx < kVecsPerPage) nk3 = gsrc[idx];
      }
      if (tid < kPageSize) {
        next_sc = *reinterpret_cast<const float*>(pbase + kKeyBytesPerPage + tid * 4);
      }
    }

    // Score both 32-key halves of current page from LDS.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok_tile_off = ((half << 1) | sub_tile) * 2048;
      V8 b0, b1;
      b0.h[0] = *reinterpret_cast<const i32x4*>(s_kv + tok_tile_off + b0_c0);
      b0.h[1] = *reinterpret_cast<const i32x4*>(s_kv + tok_tile_off + b0_c1);
      b1.h[0] = *reinterpret_cast<const i32x4*>(s_kv + tok_tile_off + b1_c0);
      b1.h[1] = *reinterpret_cast<const i32x4*>(s_kv + tok_tile_off + b1_c1);
      const float sc = s_scale[half * 32 + n];

      f32x16 acc[kRpw];
#pragma unroll
      for (int r = 0; r < kRpw; ++r) {
        const f32x16 zero = {};
        acc[r] = mfma_fp8(qa[r][0], b0, zero);
      }
#pragma unroll
      for (int r = 0; r < kRpw; ++r) {
        acc[r] = mfma_fp8(qa[r][1], b1, acc[r]);
      }

      const int key_col = p * kPageSize + half * 32 + n;
      const bool write_col = (g == 0) && (key_col < out_limit);
#pragma unroll
      for (int r = 0; r < kRpw; ++r) {
        const float v = lane_score_lds_w(acc[r], s_w[w_r0 + r], sc, lane);
        if (write_col) {
          const int row_idx = row_base + w_r0 + r;
          out_logits[static_cast<int64_t>(row_idx) * out_stride + key_col] =
              (key_col < rlen[r]) ? v : -INFINITY;
        }
      }
    }

    if (has_next) {
      __syncthreads();
      uint4* ldst = reinterpret_cast<uint4*>(s_kv);
      if constexpr (kLoadsPerThread >= 1) {
        if (tid < kVecsPerPage) ldst[tid] = nk0;
      }
      if constexpr (kLoadsPerThread >= 2) {
        const int idx = kThreads + tid;
        if (idx < kVecsPerPage) ldst[idx] = nk1;
      }
      if constexpr (kLoadsPerThread >= 3) {
        const int idx = 2 * kThreads + tid;
        if (idx < kVecsPerPage) ldst[idx] = nk2;
      }
      if constexpr (kLoadsPerThread >= 4) {
        const int idx = 3 * kThreads + tid;
        if (idx < kVecsPerPage) ldst[idx] = nk3;
      }
      if (tid < kPageSize) {
        s_scale[tid] = next_sc;
      }
      __syncthreads();
    }
  }
}

}  // namespace dcp_verify_mqa_hip

struct DcpVerifyPagedMqaHipKernel {
  static void build_schedule(
      const tvm::ffi::TensorView row_lens,
      const tvm::ffi::TensorView sched,
      const int64_t B,
      const int64_t next_n,
      const int64_t max_seq_len) {
    using namespace host;
    namespace k = dcp_verify_mqa_hip;
    RuntimeCheck(B >= 1 && B <= k::kSchedMaxReqs, "B must be in [1, 128]");
    RuntimeCheck(next_n >= 2 && next_n <= 8 && (next_n % 2 == 0), "next_n in {2, 4, 6, 8}");
    RuntimeCheck(max_seq_len >= 0, "max_seq_len >= 0");
    RuntimeCheck(row_lens.is_contiguous() && row_lens.size(0) >= B * next_n, "row_lens shape");
    RuntimeCheck(sched.ndim() == 2 && sched.size(1) == 4 && sched.is_contiguous(), "sched [num_ctas, 4]");
    const int num_ctas = static_cast<int>(sched.size(0));
    LaunchKernel(1, 128, row_lens.device())(
        k::dcp_verify_mqa_schedule_kernel,
        static_cast<const int32_t*>(row_lens.data_ptr()),
        static_cast<int4*>(sched.data_ptr()),
        static_cast<int>(B),
        static_cast<int>(next_n),
        static_cast<int>(max_seq_len),
        num_ctas);
  }

  template <int kNextN>
  static void run(
      const tvm::ffi::TensorView q_fp8,
      const tvm::ffi::TensorView kv_cache,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView row_lens,
      const tvm::ffi::TensorView block_tables,
      const tvm::ffi::TensorView sched,
      const tvm::ffi::TensorView out_logits) {
    using namespace host;
    namespace k = dcp_verify_mqa_hip;
    const int64_t rows = q_fp8.size(0);
    RuntimeCheck(
        q_fp8.ndim() == 3 && q_fp8.size(1) == k::kHeads && q_fp8.size(2) == k::kDim &&
            q_fp8.is_contiguous() && (rows % kNextN == 0),
        "q_fp8 [B*next_n, 32, 128] contiguous");
    RuntimeCheck(
        kv_cache.ndim() == 2 && kv_cache.size(1) == k::kPageBytes && kv_cache.stride(1) == 1,
        "kv_cache [num_pages, 8448] uint8");
    RuntimeCheck(
        weights.ndim() == 2 && weights.size(0) == rows && weights.size(1) == k::kHeads &&
            weights.is_contiguous(),
        "weights [rows, 32] contiguous fp32");
    RuntimeCheck(row_lens.is_contiguous() && row_lens.size(0) >= rows, "row_lens");
    RuntimeCheck(
        block_tables.ndim() == 2 && block_tables.size(0) >= rows && block_tables.stride(1) == 1,
        "block_tables [>=rows, max_blocks]");
    RuntimeCheck(sched.ndim() == 2 && sched.size(1) == 4 && sched.is_contiguous(), "sched [num_ctas, 4]");
    RuntimeCheck(
        out_logits.ndim() == 2 && out_logits.size(0) == rows && out_logits.stride(1) == 1,
        "out_logits [rows, max_seq_len]");
    if (rows == 0) return;
    const int64_t page_stride = kv_cache.size(0) > 1 ? kv_cache.stride(0) : k::kPageBytes;
    RuntimeCheck((page_stride & 15) == 0, "kv_cache page_stride must be 16-byte aligned");
    const uint32_t num_ctas = static_cast<uint32_t>(sched.size(0));
    constexpr uint32_t kThreads = static_cast<uint32_t>((kNextN / 2) * 64);
    LaunchKernel(num_ctas, kThreads, q_fp8.device())(
        k::dcp_verify_paged_mqa_logits_kernel<kNextN>,
        static_cast<const uint8_t*>(q_fp8.data_ptr()),
        static_cast<const uint8_t*>(kv_cache.data_ptr()),
        static_cast<const float*>(weights.data_ptr()),
        static_cast<const int32_t*>(row_lens.data_ptr()),
        static_cast<const int32_t*>(block_tables.data_ptr()),
        static_cast<const int4*>(sched.data_ptr()),
        static_cast<float*>(out_logits.data_ptr()),
        page_stride,
        block_tables.stride(0),
        out_logits.stride(0),
        static_cast<int>(out_logits.size(1)));
  }
};

}  // namespace sglang
