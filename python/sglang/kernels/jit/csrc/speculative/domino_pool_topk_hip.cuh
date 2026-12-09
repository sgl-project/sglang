/*
 * Copyright 2026 SGLang Team
 *
 * Register-resident 1-block-per-row deterministic BF16 radix top-K and TP
 * packed candidate pool kernels for Domino on ROCm (wave64).
 *
 * Each row is read from HBM once into registers; two 256-bin LDS histograms
 * find the k-th key and a block scan compacts the selection in index order,
 * ties at the k-th key going to the lowest index. The unpacked outputs are
 * pool_order_key values for domino_pool_hip.py's ordering pass.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace domino_pool_topk {

#ifndef __HIP_PLATFORM_AMD__
#error "speculative/domino_pool_topk_hip.cuh is a ROCm wave64 kernel"
#endif

constexpr int kThreads = 512;
constexpr int kWaveSize = 64;
constexpr int kWaves = kThreads / kWaveSize;  // 8
constexpr int kVec = 4;
constexpr int kChunk = kThreads * kVec;  // 2048 elements per chunk
constexpr uint32_t kNegInfU16 = 0xFF80u;

__device__ __forceinline__ uint32_t bf16_u16_to_sort_key(uint32_t u) {
  if (u == 0x8000u) u = 0u;
  if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
  return (u & 0x8000u) ? (u ^ 0xFFFFu) : (u ^ 0x8000u);
}

// Ascending order of these keys is (score descending, index ascending): the
// order of a stable descending sort. pool_order_ids sorts a row of them.
__device__ __forceinline__ int64_t pool_order_key(uint32_t sort_key, uint32_t index) {
  return (static_cast<int64_t>(0xFFFFu - sort_key) << 32) | static_cast<int64_t>(index);
}

// Given a 256-bin histogram in LDS and 1 <= k_rem <= sum(hist), find the unique
// bin b_cut with gt < k_rem <= gt + hist[b_cut], where gt = sum_{j > b_cut} hist[j].
// Writes results to *out_bin and *out_gt (in LDS) and synchronizes the CTA.
__device__ __forceinline__ void find_cutoff_256(
    const uint32_t* __restrict__ hist,
    uint32_t k_rem,
    uint32_t* __restrict__ s_wsum,
    uint32_t* __restrict__ out_bin,
    uint32_t* __restrict__ out_gt) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWaveSize - 1);
  const int wave = tid >> 6;

  uint32_t c = 0u;
  uint32_t inc = 0u;
  if (tid < 256) {
    c = hist[255 - tid];
    inc = c;
#pragma unroll
    for (int off = 1; off < kWaveSize; off <<= 1) {
      uint32_t n = __shfl_up(inc, off, kWaveSize);
      if (lane >= off) inc += n;
    }
    if (lane == kWaveSize - 1) {
      s_wsum[wave] = inc;
    }
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t prior = 0u;
    if (wave > 0) prior += s_wsum[0];
    if (wave > 1) prior += s_wsum[1];
    if (wave > 2) prior += s_wsum[2];
    const uint32_t ge = inc + prior;
    const uint32_t gt = ge - c;
    if (gt < k_rem && ge >= k_rem) {
      *out_bin = static_cast<uint32_t>(255 - tid);
      *out_gt = gt;
    }
  }
  __syncthreads();
}

// 512-thread block exclusive scan of uint32_t v (supports packed 16b|16b counters
// as long as each half's block sum < 65536; here max sum per chunk is 2048).
__device__ __forceinline__ uint32_t
block_excl_scan_u32(uint32_t v, uint32_t* __restrict__ s_wsum, uint32_t* __restrict__ out_total) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWaveSize - 1);
  const int wave = tid >> 6;

  uint32_t inc = v;
#pragma unroll
  for (int off = 1; off < kWaveSize; off <<= 1) {
    uint32_t n = __shfl_up(inc, off, kWaveSize);
    if (lane >= off) inc += n;
  }
  if (lane == kWaveSize - 1) {
    s_wsum[wave] = inc;
  }
  __syncthreads();

  uint32_t prior = 0u;
  uint32_t total = 0u;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const uint32_t ws = s_wsum[w];
    if (w < wave) prior += ws;
    total += ws;
  }
  *out_total = total;
  __syncthreads();
  return (inc - v) + prior;
}

template <int kMaxChunks, bool kPackF32>
__global__ void __launch_bounds__(kThreads) bf16_topk_1blk_kernel(
    const uint16_t* __restrict__ scores_u16,
    void* __restrict__ out_ptr,
    int64_t stride_s0,
    int32_t N,
    int32_t num_valid,
    int32_t K) {
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[kWaves];
  __shared__ uint32_t s_cut_bin;
  __shared__ uint32_t s_cut_gt;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t* row_ptr = scores_u16 + static_cast<int64_t>(row) * stride_s0;
  const int n_chunks = (N + kChunk - 1) / kChunk;
  const bool row_aligned8 = (reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u;

  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  // Pass 1: single coalesced HBM read into registers + coarse 8-bit LDS histogram.
  uint32_t raw_lo[kMaxChunks];
  uint32_t raw_hi[kMaxChunks];
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    raw_lo[c] = 0u;
    raw_hi[c] = 0u;
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      uint32_t r0 = kNegInfU16, r1 = kNegInfU16, r2 = kNegInfU16, r3 = kNegInfU16;
      if (row_aligned8 && base + 4 <= N) {
        const uint2 v2 = *reinterpret_cast<const uint2*>(row_ptr + base);
        r0 = v2.x & 0xFFFFu;
        r1 = v2.x >> 16;
        r2 = v2.y & 0xFFFFu;
        r3 = v2.y >> 16;
      } else {
        if (base + 0 < N) r0 = row_ptr[base + 0];
        if (base + 1 < N) r1 = row_ptr[base + 1];
        if (base + 2 < N) r2 = row_ptr[base + 2];
        if (base + 3 < N) r3 = row_ptr[base + 3];
      }
      if (base + 0 >= num_valid) r0 = kNegInfU16;
      if (base + 1 >= num_valid) r1 = kNegInfU16;
      if (base + 2 >= num_valid) r2 = kNegInfU16;
      if (base + 3 >= num_valid) r3 = kNegInfU16;

      raw_lo[c] = r0 | (r1 << 16);
      raw_hi[c] = r2 | (r3 << 16);

      if (base + 0 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(r0) >> 8], 1u);
      if (base + 1 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(r1) >> 8], 1u);
      if (base + 2 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(r2) >> 8], 1u);
      if (base + 3 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(r3) >> 8], 1u);
    }
  }
  __syncthreads();

  find_cutoff_256(s_hist, static_cast<uint32_t>(K), s_wsum, &s_cut_bin, &s_cut_gt);
  const uint32_t hi_cut = s_cut_bin;
  const uint32_t k_rem = static_cast<uint32_t>(K) - s_cut_gt;

  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

// Pass 2: fine 8-bit LDS histogram from registers (only elements in hi_cut).
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      const uint32_t r0 = raw_lo[c] & 0xFFFFu;
      const uint32_t r1 = raw_lo[c] >> 16;
      const uint32_t r2 = raw_hi[c] & 0xFFFFu;
      const uint32_t r3 = raw_hi[c] >> 16;
      if (base + 0 < N) {
        const uint32_t sk = bf16_u16_to_sort_key(r0);
        if ((sk >> 8) == hi_cut) atomicAdd(&s_hist[sk & 0xFFu], 1u);
      }
      if (base + 1 < N) {
        const uint32_t sk = bf16_u16_to_sort_key(r1);
        if ((sk >> 8) == hi_cut) atomicAdd(&s_hist[sk & 0xFFu], 1u);
      }
      if (base + 2 < N) {
        const uint32_t sk = bf16_u16_to_sort_key(r2);
        if ((sk >> 8) == hi_cut) atomicAdd(&s_hist[sk & 0xFFu], 1u);
      }
      if (base + 3 < N) {
        const uint32_t sk = bf16_u16_to_sort_key(r3);
        if ((sk >> 8) == hi_cut) atomicAdd(&s_hist[sk & 0xFFu], 1u);
      }
    }
  }
  __syncthreads();

  find_cutoff_256(s_hist, k_rem, s_wsum, &s_cut_bin, &s_cut_gt);
  const uint32_t sk_cut = (hi_cut << 8) | s_cut_bin;
  const uint32_t need_eq = k_rem - s_cut_gt;

  // Pass 3: deterministic ascending-index compaction from registers.
  uint32_t out_pos = 0u;
  uint32_t eq_taken = 0u;
  int32_t* out_i32 = kPackF32 ? (static_cast<int32_t*>(out_ptr) + static_cast<int64_t>(row) * K) : nullptr;
  int64_t* out_i64 = kPackF32 ? nullptr : (static_cast<int64_t*>(out_ptr) + static_cast<int64_t>(row) * K);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      uint32_t r[4] = {
          raw_lo[c] & 0xFFFFu,
          raw_lo[c] >> 16,
          raw_hi[c] & 0xFFFFu,
          raw_hi[c] >> 16,
      };
      uint32_t gt_mask = 0u;
      uint32_t eq_mask = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base + j < N) {
          const uint32_t sk = bf16_u16_to_sort_key(r[j]);
          if (sk > sk_cut)
            gt_mask |= (1u << j);
          else if (sk == sk_cut)
            eq_mask |= (1u << j);
        }
      }
      const uint32_t t_gt = __popc(gt_mask);
      const uint32_t t_eq = __popc(eq_mask);

      if (eq_taken >= need_eq) {
        // Only gt elements can be taken in this chunk.
        uint32_t tot_gt = 0u;
        const uint32_t gt_excl = block_excl_scan_u32(t_gt, s_wsum, &tot_gt);
        uint32_t dst = out_pos + gt_excl;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (gt_mask & (1u << j)) {
            const uint32_t off = static_cast<uint32_t>(base + j);
            if constexpr (kPackF32) {
              out_i32[dst] = static_cast<int32_t>(r[j] | ((off & 0xFFFFu) << 16));
            } else {
              out_i64[dst] = pool_order_key(bf16_u16_to_sort_key(r[j]), off);
            }
            ++dst;
          }
        }
        out_pos += tot_gt;
      } else {
        uint32_t tot_packed = 0u;
        const uint32_t excl_packed = block_excl_scan_u32((t_gt << 16) | t_eq, s_wsum, &tot_packed);
        const uint32_t tot_gt = tot_packed >> 16;
        const uint32_t tot_eq = tot_packed & 0xFFFFu;
        const uint32_t gt_excl = excl_packed >> 16;
        const uint32_t eq_excl = excl_packed & 0xFFFFu;

        if (eq_taken + tot_eq <= need_eq) {
          // Every eq in this chunk is taken alongside gt.
          const uint32_t take_mask = gt_mask | eq_mask;
          uint32_t dst = out_pos + gt_excl + eq_excl;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (take_mask & (1u << j)) {
              const uint32_t off = static_cast<uint32_t>(base + j);
              if constexpr (kPackF32) {
                out_i32[dst] = static_cast<int32_t>(r[j] | ((off & 0xFFFFu) << 16));
              } else {
                out_i64[dst] = pool_order_key(bf16_u16_to_sort_key(r[j]), off);
              }
              ++dst;
            }
          }
          out_pos += tot_gt + tot_eq;
          eq_taken += tot_eq;
        } else {
          // Boundary chunk: only eq elements with global eq_rank < need_eq are taken.
          uint32_t eq_cur = eq_taken + eq_excl;
          uint32_t take_mask = gt_mask;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (eq_mask & (1u << j)) {
              if (eq_cur < need_eq) take_mask |= (1u << j);
              ++eq_cur;
            }
          }
          uint32_t tot_take = 0u;
          const uint32_t take_excl = block_excl_scan_u32(__popc(take_mask), s_wsum, &tot_take);
          uint32_t dst = out_pos + take_excl;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (take_mask & (1u << j)) {
              const uint32_t off = static_cast<uint32_t>(base + j);
              if constexpr (kPackF32) {
                out_i32[dst] = static_cast<int32_t>(r[j] | ((off & 0xFFFFu) << 16));
              } else {
                out_i64[dst] = pool_order_key(bf16_u16_to_sort_key(r[j]), off);
              }
              ++dst;
            }
          }
          out_pos += tot_take;
          eq_taken += tot_eq;
        }
      }
    }
  }
}

template <int kMaxChunks>
__global__ void __launch_bounds__(kThreads) bf16_tp_packed_topk_1blk_kernel(
    const uint32_t* __restrict__ gathered_u32,
    int64_t* __restrict__ out_keys,
    int32_t bs,
    int32_t local_k,
    int32_t local_vocab_size,
    int32_t N,
    int32_t K) {
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[kWaves];
  __shared__ uint32_t s_cut_bin;
  __shared__ uint32_t s_cut_gt;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t rank_stride = static_cast<int64_t>(bs) * local_k;
  const int64_t row_off = static_cast<int64_t>(row) * local_k;
  const int n_chunks = (N + kChunk - 1) / kChunk;
  const bool vec4_ok = ((local_k & 3) == 0) && ((reinterpret_cast<uintptr_t>(gathered_u32) & 15u) == 0u);

  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  // Pass 1: single coalesced HBM read into registers + coarse 8-bit LDS histogram.
  uint4 vals[kMaxChunks];
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    vals[c] = make_uint4(kNegInfU16, kNegInfU16, kNegInfU16, kNegInfU16);
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      uint32_t p0 = kNegInfU16, p1 = kNegInfU16, p2 = kNegInfU16, p3 = kNegInfU16;
      if (vec4_ok && base + 4 <= N) {
        const int r = base / local_k;
        const int j = base - r * local_k;
        const uint4 v4 =
            *reinterpret_cast<const uint4*>(gathered_u32 + static_cast<int64_t>(r) * rank_stride + row_off + j);
        p0 = v4.x;
        p1 = v4.y;
        p2 = v4.z;
        p3 = v4.w;
      } else {
        auto load1 = [&](int off) -> uint32_t {
          if (off >= N) return kNegInfU16;
          const int r = off / local_k;
          const int j = off - r * local_k;
          return gathered_u32[static_cast<int64_t>(r) * rank_stride + row_off + j];
        };
        p0 = load1(base + 0);
        p1 = load1(base + 1);
        p2 = load1(base + 2);
        p3 = load1(base + 3);
      }
      vals[c] = make_uint4(p0, p1, p2, p3);
      if (base + 0 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(p0 & 0xFFFFu) >> 8], 1u);
      if (base + 1 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(p1 & 0xFFFFu) >> 8], 1u);
      if (base + 2 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(p2 & 0xFFFFu) >> 8], 1u);
      if (base + 3 < N) atomicAdd(&s_hist[bf16_u16_to_sort_key(p3 & 0xFFFFu) >> 8], 1u);
    }
  }
  __syncthreads();

  find_cutoff_256(s_hist, static_cast<uint32_t>(K), s_wsum, &s_cut_bin, &s_cut_gt);
  const uint32_t hi_cut = s_cut_bin;
  const uint32_t k_rem = static_cast<uint32_t>(K) - s_cut_gt;

  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

// Pass 2: fine 8-bit LDS histogram from registers.
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      const uint32_t p[4] = {vals[c].x, vals[c].y, vals[c].z, vals[c].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base + j < N) {
          const uint32_t sk = bf16_u16_to_sort_key(p[j] & 0xFFFFu);
          if ((sk >> 8) == hi_cut) atomicAdd(&s_hist[sk & 0xFFu], 1u);
        }
      }
    }
  }
  __syncthreads();

  find_cutoff_256(s_hist, k_rem, s_wsum, &s_cut_bin, &s_cut_gt);
  const uint32_t sk_cut = (hi_cut << 8) | s_cut_bin;
  const uint32_t need_eq = k_rem - s_cut_gt;

  // Pass 3: ascending-index compaction to the global token ids' order keys.
  uint32_t out_pos = 0u;
  uint32_t eq_taken = 0u;
  int64_t* out_row = out_keys + static_cast<int64_t>(row) * K;

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < n_chunks) {
      const int base = c * kChunk + tid * kVec;
      const uint32_t p[4] = {vals[c].x, vals[c].y, vals[c].z, vals[c].w};
      uint32_t gt_mask = 0u;
      uint32_t eq_mask = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base + j < N) {
          const uint32_t sk = bf16_u16_to_sort_key(p[j] & 0xFFFFu);
          if (sk > sk_cut)
            gt_mask |= (1u << j);
          else if (sk == sk_cut)
            eq_mask |= (1u << j);
        }
      }
      const uint32_t t_gt = __popc(gt_mask);
      const uint32_t t_eq = __popc(eq_mask);

      auto emit_mask = [&](uint32_t mask, uint32_t dst) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (mask & (1u << j)) {
            const int r = (base + j) / local_k;
            const uint32_t local_pos = (p[j] >> 16) & 0xFFFFu;
            out_row[dst] = pool_order_key(
                bf16_u16_to_sort_key(p[j] & 0xFFFFu),
                static_cast<uint32_t>(r) * static_cast<uint32_t>(local_vocab_size) + local_pos);
            ++dst;
          }
        }
      };

      if (eq_taken >= need_eq) {
        uint32_t tot_gt = 0u;
        const uint32_t gt_excl = block_excl_scan_u32(t_gt, s_wsum, &tot_gt);
        emit_mask(gt_mask, out_pos + gt_excl);
        out_pos += tot_gt;
      } else {
        uint32_t tot_packed = 0u;
        const uint32_t excl_packed = block_excl_scan_u32((t_gt << 16) | t_eq, s_wsum, &tot_packed);
        const uint32_t tot_gt = tot_packed >> 16;
        const uint32_t tot_eq = tot_packed & 0xFFFFu;
        const uint32_t gt_excl = excl_packed >> 16;
        const uint32_t eq_excl = excl_packed & 0xFFFFu;

        if (eq_taken + tot_eq <= need_eq) {
          emit_mask(gt_mask | eq_mask, out_pos + gt_excl + eq_excl);
          out_pos += tot_gt + tot_eq;
          eq_taken += tot_eq;
        } else {
          uint32_t eq_cur = eq_taken + eq_excl;
          uint32_t take_mask = gt_mask;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (eq_mask & (1u << j)) {
              if (eq_cur < need_eq) take_mask |= (1u << j);
              ++eq_cur;
            }
          }
          uint32_t tot_take = 0u;
          const uint32_t take_excl = block_excl_scan_u32(__popc(take_mask), s_wsum, &tot_take);
          emit_mask(take_mask, out_pos + take_excl);
          out_pos += tot_take;
          eq_taken += tot_eq;
        }
      }
    }
  }
}

struct DominoPoolTopKKernel {
  static void
  run_local(tvm::ffi::TensorView scores_u16, tvm::ffi::TensorView out, int64_t num_valid, int64_t K, bool pack_f32) {
    using namespace sglang::host;
    RuntimeCheck(scores_u16.ndim() == 2, "scores_u16 must be 2D");
    RuntimeCheck(scores_u16.stride(1) == 1, "scores_u16 must have unit last stride");
    RuntimeCheck(out.is_contiguous(), "out must be contiguous");
    const int64_t bs = scores_u16.size(0);
    const int64_t N = scores_u16.size(1);
    RuntimeCheck(N > 0 && N <= 32768, "N must be in (0, 32768], got ", N);
    RuntimeCheck(K > 0 && K <= N, "K must be in (0, N], got ", K);
    if (bs == 0) return;

    const auto stream = LaunchKernel::resolve_device(scores_u16.device());
    const int n_chunks = static_cast<int>((N + kChunk - 1) / kChunk);
    const auto* s_ptr = static_cast<const uint16_t*>(scores_u16.data_ptr());
    void* o_ptr = out.data_ptr();
    const int64_t stride0 = scores_u16.stride(0);

    if (pack_f32) {
      if (n_chunks <= 10) {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<10, true>,
            s_ptr,
            o_ptr,
            stride0,
            static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid),
            static_cast<int32_t>(K));
      } else {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<16, true>,
            s_ptr,
            o_ptr,
            stride0,
            static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid),
            static_cast<int32_t>(K));
      }
    } else {
      if (n_chunks <= 10) {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<10, false>,
            s_ptr,
            o_ptr,
            stride0,
            static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid),
            static_cast<int32_t>(K));
      } else {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<16, false>,
            s_ptr,
            o_ptr,
            stride0,
            static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid),
            static_cast<int32_t>(K));
      }
    }
  }

  static void run_tp_packed(
      tvm::ffi::TensorView gathered_i32,
      tvm::ffi::TensorView out_keys,
      int64_t bs,
      int64_t local_k,
      int64_t local_vocab_size,
      int64_t N,
      int64_t K) {
    using namespace sglang::host;
    RuntimeCheck(gathered_i32.is_contiguous(), "gathered_i32 must be contiguous");
    RuntimeCheck(out_keys.is_contiguous(), "out_keys must be contiguous");
    RuntimeCheck(N > 0 && N <= 32768, "N must be in (0, 32768], got ", N);
    RuntimeCheck(K > 0 && K <= N, "K must be in (0, N], got ", K);
    if (bs == 0) return;

    const auto stream = LaunchKernel::resolve_device(gathered_i32.device());
    const int n_chunks = static_cast<int>((N + kChunk - 1) / kChunk);
    const auto* g_ptr = static_cast<const uint32_t*>(gathered_i32.data_ptr());
    auto* o_ptr = static_cast<int64_t*>(out_keys.data_ptr());

    if (n_chunks <= 8) {
      LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
          bf16_tp_packed_topk_1blk_kernel<8>,
          g_ptr,
          o_ptr,
          static_cast<int32_t>(bs),
          static_cast<int32_t>(local_k),
          static_cast<int32_t>(local_vocab_size),
          static_cast<int32_t>(N),
          static_cast<int32_t>(K));
    } else {
      LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
          bf16_tp_packed_topk_1blk_kernel<16>,
          g_ptr,
          o_ptr,
          static_cast<int32_t>(bs),
          static_cast<int32_t>(local_k),
          static_cast<int32_t>(local_vocab_size),
          static_cast<int32_t>(N),
          static_cast<int32_t>(K));
    }
  }
};

}  // namespace domino_pool_topk
