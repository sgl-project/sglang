/*
 * Copyright 2026 SGLang Team
 *
 * Register-resident 1-block-per-row deterministic BF16 radix top-K and TP
 * packed candidate pool kernels for Domino on ROCm (wave64).
 *
 * Bit-for-bit identical output (including ascending-index order and lowest-index
 * tie-breaking) to the Triton kernels in domino_pool_hip.py, while reading each
 * row from HBM ONCE into registers and running LDS 256-bin histograms + packed
 * wave64 scans instead of 3 global passes of serialized Triton tl.histogram.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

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
constexpr int kChunk = kThreads * kVec;       // 2048 elements per chunk
constexpr uint32_t kNegInfU16 = 0xFF80u;

__device__ __forceinline__ uint32_t bf16_u16_to_sort_key(uint32_t u) {
  if (u == 0x8000u) u = 0u;
  if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
  return (u & 0x8000u) ? (u ^ 0xFFFFu) : (u ^ 0x8000u);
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
__device__ __forceinline__ uint32_t block_excl_scan_u32(
    uint32_t v,
    uint32_t* __restrict__ s_wsum,
    uint32_t* __restrict__ out_total) {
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
  int32_t* out_i32 =
      kPackF32 ? (static_cast<int32_t*>(out_ptr) + static_cast<int64_t>(row) * K) : nullptr;
  int64_t* out_i64 =
      kPackF32 ? nullptr : (static_cast<int64_t*>(out_ptr) + static_cast<int64_t>(row) * K);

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
          if (sk > sk_cut) gt_mask |= (1u << j);
          else if (sk == sk_cut) eq_mask |= (1u << j);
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
              out_i64[dst] = static_cast<int64_t>(off);
            }
            ++dst;
          }
        }
        out_pos += tot_gt;
      } else {
        uint32_t tot_packed = 0u;
        const uint32_t excl_packed =
            block_excl_scan_u32((t_gt << 16) | t_eq, s_wsum, &tot_packed);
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
                out_i64[dst] = static_cast<int64_t>(off);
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
          const uint32_t take_excl =
              block_excl_scan_u32(__popc(take_mask), s_wsum, &tot_take);
          uint32_t dst = out_pos + take_excl;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (take_mask & (1u << j)) {
              const uint32_t off = static_cast<uint32_t>(base + j);
              if constexpr (kPackF32) {
                out_i32[dst] = static_cast<int32_t>(r[j] | ((off & 0xFFFFu) << 16));
              } else {
                out_i64[dst] = static_cast<int64_t>(off);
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
    int64_t* __restrict__ out_ids,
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
  const bool vec4_ok = ((local_k & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(gathered_u32) & 15u) == 0u);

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
        const uint4 v4 = *reinterpret_cast<const uint4*>(
            gathered_u32 + static_cast<int64_t>(r) * rank_stride + row_off + j);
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

  // Pass 3: deterministic ascending-index compaction straight to global token ids.
  uint32_t out_pos = 0u;
  uint32_t eq_taken = 0u;
  int64_t* out_row = out_ids + static_cast<int64_t>(row) * K;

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
          if (sk > sk_cut) gt_mask |= (1u << j);
          else if (sk == sk_cut) eq_mask |= (1u << j);
        }
      }
      const uint32_t t_gt = __popc(gt_mask);
      const uint32_t t_eq = __popc(eq_mask);

      auto emit_mask = [&](uint32_t mask, uint32_t dst) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (mask & (1u << j)) {
            const int r = (base + j) / local_k;
            const int64_t local_pos = static_cast<int64_t>((p[j] >> 16) & 0xFFFFu);
            out_row[dst] =
                static_cast<int64_t>(r) * static_cast<int64_t>(local_vocab_size) + local_pos;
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
        const uint32_t excl_packed =
            block_excl_scan_u32((t_gt << 16) | t_eq, s_wsum, &tot_packed);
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
          const uint32_t take_excl =
              block_excl_scan_u32(__popc(take_mask), s_wsum, &tot_take);
          emit_mask(take_mask, out_pos + take_excl);
          out_pos += tot_take;
          eq_taken += tot_eq;
        }
      }
    }
  }
}

struct DominoPoolTopKKernel {
  static void run_local(
      tvm::ffi::TensorView scores_u16,
      tvm::ffi::TensorView out,
      int64_t num_valid,
      int64_t K,
      bool pack_f32) {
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
            s_ptr, o_ptr, stride0, static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid), static_cast<int32_t>(K));
      } else {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<16, true>,
            s_ptr, o_ptr, stride0, static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid), static_cast<int32_t>(K));
      }
    } else {
      if (n_chunks <= 10) {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<10, false>,
            s_ptr, o_ptr, stride0, static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid), static_cast<int32_t>(K));
      } else {
        LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
            bf16_topk_1blk_kernel<16, false>,
            s_ptr, o_ptr, stride0, static_cast<int32_t>(N),
            static_cast<int32_t>(num_valid), static_cast<int32_t>(K));
      }
    }
  }

  static void run_tp_packed(
      tvm::ffi::TensorView gathered_i32,
      tvm::ffi::TensorView out_ids,
      int64_t bs,
      int64_t local_k,
      int64_t local_vocab_size,
      int64_t N,
      int64_t K) {
    using namespace sglang::host;
    RuntimeCheck(gathered_i32.is_contiguous(), "gathered_i32 must be contiguous");
    RuntimeCheck(out_ids.is_contiguous(), "out_ids must be contiguous");
    RuntimeCheck(N > 0 && N <= 32768, "N must be in (0, 32768], got ", N);
    RuntimeCheck(K > 0 && K <= N, "K must be in (0, N], got ", K);
    if (bs == 0) return;

    const auto stream = LaunchKernel::resolve_device(gathered_i32.device());
    const int n_chunks = static_cast<int>((N + kChunk - 1) / kChunk);
    const auto* g_ptr = static_cast<const uint32_t*>(gathered_i32.data_ptr());
    auto* o_ptr = static_cast<int64_t*>(out_ids.data_ptr());

    if (n_chunks <= 8) {
      LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
          bf16_tp_packed_topk_1blk_kernel<8>,
          g_ptr, o_ptr, static_cast<int32_t>(bs), static_cast<int32_t>(local_k),
          static_cast<int32_t>(local_vocab_size), static_cast<int32_t>(N),
          static_cast<int32_t>(K));
    } else {
      LaunchKernel(dim3(static_cast<uint32_t>(bs)), dim3(kThreads), stream)(
          bf16_tp_packed_topk_1blk_kernel<16>,
          g_ptr, o_ptr, static_cast<int32_t>(bs), static_cast<int32_t>(local_k),
          static_cast<int32_t>(local_vocab_size), static_cast<int32_t>(N),
          static_cast<int32_t>(K));
    }
  }
};

// ---------------------------------------------------------------------------
// 1-launch 64-CTA cooperative BF16 amax + deterministic top-K + gather for
// bs=1 full-vocab Domino candidate pool (replaces all_gather->amax->sort->gather).
// Zero buffer_wbl2/buffer_inv; pure agent-scope sc1 + monotonic epochs.
// ---------------------------------------------------------------------------

constexpr int kCoopBlocks = 64;
constexpr int kCoopMaxElems = 8;  // 64 * 512 * 8 = 262,144 max vocab
constexpr int kLineU32 = 16;      // 64-byte cache line padding

constexpr int64_t kCoopOffCoarse = 0;                               // [64][256] = 16,384 u32
constexpr int64_t kCoopOffFine = kCoopOffCoarse + kCoopBlocks * 256; // [64][256] = 16,384 u32
constexpr int64_t kCoopOffCounts = kCoopOffFine + kCoopBlocks * 256; // [64][2]   =    128 u32
constexpr int64_t kCoopOffArr1 = kCoopOffCounts + 128;              // 16 u32
constexpr int64_t kCoopOffHiInfo = kCoopOffArr1 + kLineU32;         // [0]=hi_cut,[1]=gt_hi,[2]=ep
constexpr int64_t kCoopOffArr2 = kCoopOffHiInfo + kLineU32;         // 16 u32
constexpr int64_t kCoopOffLoInfo = kCoopOffArr2 + kLineU32;         // [0]=sk_cut,[1]=need_eq,[2]=ep
constexpr int64_t kCoopOffArr3 = kCoopOffLoInfo + kLineU32;         // 16 u32
constexpr int64_t kCoopOffIntEp = kCoopOffArr3 + kLineU32;          // 16 u32
constexpr int64_t kCoopWsU32 = kCoopOffIntEp + kLineU32;            // 32,992 u32 (~129 KiB)

__device__ __forceinline__ uint32_t ld_sc1_u32(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void st_sc1_u32(uint32_t* p, uint32_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void __launch_bounds__(kThreads) bf16_amax_topk_gather_1row_kernel(
    const uint16_t* __restrict__ scores_u16,  // [S, V] bf16 as uint16
    int64_t* __restrict__ out_ids,            // [K] int64
    uint16_t* __restrict__ out_scores_u16,    // [S, K] bf16 as uint16
    uint32_t* __restrict__ ws,                // [kCoopWsU32] zero-init once
    int64_t stride_s,
    int32_t S,
    int32_t V,
    int32_t K) {
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[kWaves];
  __shared__ uint32_t s_cut_bin;
  __shared__ uint32_t s_cut_gt;
  __shared__ uint32_t s_val0, s_val1;
  __shared__ uint32_t s_last;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const uint32_t int_ep = ld_sc1_u32(ws + kCoopOffIntEp) + 1u;

  const int chunk_len = (V + kCoopBlocks - 1) / kCoopBlocks;
  const int c_start = b * chunk_len;
  const int c_end = (c_start + chunk_len < V) ? (c_start + chunk_len) : V;
  const int my_len = (c_end > c_start) ? (c_end - c_start) : 0;
  const int n_e = (my_len + kThreads - 1) / kThreads;

  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  // Phase 1: single coalesced pass computing amax sort key across S rows + coarse histogram.
  uint32_t reg_sk_pair[kCoopMaxElems / 2];
  #pragma unroll
  for (int p = 0; p < kCoopMaxElems / 2; ++p) reg_sk_pair[p] = 0u;

  for (int e = 0; e < n_e; ++e) {
    const int col = c_start + e * kThreads + tid;
    uint32_t best_sk = 0u;
    if (col < c_end) {
      best_sk = bf16_u16_to_sort_key(scores_u16[col]);
      for (int s = 1; s < S; ++s) {
        const uint32_t sk = bf16_u16_to_sort_key(scores_u16[static_cast<int64_t>(s) * stride_s + col]);
        if (sk > best_sk) best_sk = sk;
      }
      atomicAdd(&s_hist[best_sk >> 8], 1u);
    }
    const int p = e >> 1;
    if ((e & 1) == 0) {
      reg_sk_pair[p] = best_sk;
    } else {
      reg_sk_pair[p] |= (best_sk << 16);
    }
  }
  __syncthreads();

  if (tid < 256) {
    st_sc1_u32(ws + kCoopOffCoarse + b * 256 + tid, s_hist[tid]);
  }
  __builtin_amdgcn_s_waitcnt(0x0f70);
  __syncthreads();

  if (tid == 0) {
    const uint32_t old = __hip_atomic_fetch_add(
        ws + kCoopOffArr1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_last = (old + 1u == int_ep * static_cast<uint32_t>(kCoopBlocks)) ? 1u : 0u;
  }
  __syncthreads();

  if (s_last) {
    if (tid < 256) {
      uint32_t acc = 0u;
      for (int r = 0; r < kCoopBlocks; ++r) {
        acc += ld_sc1_u32(ws + kCoopOffCoarse + r * 256 + tid);
      }
      s_hist[tid] = acc;
    }
    __syncthreads();
    find_cutoff_256(s_hist, static_cast<uint32_t>(K), s_wsum, &s_cut_bin, &s_cut_gt);
    if (tid == 0) {
      st_sc1_u32(ws + kCoopOffHiInfo + 0, s_cut_bin);
      st_sc1_u32(ws + kCoopOffHiInfo + 1, s_cut_gt);
      __builtin_amdgcn_s_waitcnt(0x0f70);
      st_sc1_u32(ws + kCoopOffHiInfo + 2, int_ep);
    }
  }

  // Wait for hi_cut broadcast.
  if (tid == 0) {
    while (ld_sc1_u32(ws + kCoopOffHiInfo + 2) != int_ep) {
      __builtin_amdgcn_s_sleep(1);
    }
    s_val0 = ld_sc1_u32(ws + kCoopOffHiInfo + 0);
    s_val1 = ld_sc1_u32(ws + kCoopOffHiInfo + 1);
  }
  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  const uint32_t hi_cut = s_val0;
  const uint32_t k_rem = static_cast<uint32_t>(K) - s_val1;

  // Phase 2: fine 256-bin histogram from registers (zero HBM reads!).
  for (int e = 0; e < n_e; ++e) {
    const int col = c_start + e * kThreads + tid;
    if (col < c_end) {
      const uint32_t pair = reg_sk_pair[e >> 1];
      const uint32_t sk = (e & 1) ? (pair >> 16) : (pair & 0xFFFFu);
      if ((sk >> 8) == hi_cut) {
        atomicAdd(&s_hist[sk & 0xFFu], 1u);
      }
    }
  }
  __syncthreads();

  if (tid < 256) {
    st_sc1_u32(ws + kCoopOffFine + b * 256 + tid, s_hist[tid]);
  }
  __builtin_amdgcn_s_waitcnt(0x0f70);
  __syncthreads();

  if (tid == 0) {
    const uint32_t old = __hip_atomic_fetch_add(
        ws + kCoopOffArr2, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_last = (old + 1u == int_ep * static_cast<uint32_t>(kCoopBlocks)) ? 1u : 0u;
  }
  __syncthreads();

  if (s_last) {
    if (tid < 256) {
      uint32_t acc = 0u;
      for (int r = 0; r < kCoopBlocks; ++r) {
        acc += ld_sc1_u32(ws + kCoopOffFine + r * 256 + tid);
      }
      s_hist[tid] = acc;
    }
    __syncthreads();
    find_cutoff_256(s_hist, k_rem, s_wsum, &s_cut_bin, &s_cut_gt);
    if (tid == 0) {
      const uint32_t sk_cut = (hi_cut << 8) | s_cut_bin;
      const uint32_t need_eq = k_rem - s_cut_gt;
      st_sc1_u32(ws + kCoopOffLoInfo + 0, sk_cut);
      st_sc1_u32(ws + kCoopOffLoInfo + 1, need_eq);
      __builtin_amdgcn_s_waitcnt(0x0f70);
      st_sc1_u32(ws + kCoopOffLoInfo + 2, int_ep);
    }
  }

  // Wait for sk_cut & need_eq broadcast.
  if (tid == 0) {
    while (ld_sc1_u32(ws + kCoopOffLoInfo + 2) != int_ep) {
      __builtin_amdgcn_s_sleep(1);
    }
    s_val0 = ld_sc1_u32(ws + kCoopOffLoInfo + 0);
    s_val1 = ld_sc1_u32(ws + kCoopOffLoInfo + 1);
  }
  __syncthreads();

  const uint32_t sk_cut = s_val0;
  const uint32_t need_eq = s_val1;

  // Phase 3a: count per-CTA (n_gt, n_eq) from registers and prefix-scan across 64 CTAs.
  uint32_t t_gt = 0u, t_eq = 0u;
  for (int e = 0; e < n_e; ++e) {
    const int col = c_start + e * kThreads + tid;
    if (col < c_end) {
      const uint32_t pair = reg_sk_pair[e >> 1];
      const uint32_t sk = (e & 1) ? (pair >> 16) : (pair & 0xFFFFu);
      if (sk > sk_cut) ++t_gt;
      else if (sk == sk_cut) ++t_eq;
    }
  }
  uint32_t tot_packed = 0u;
  (void)block_excl_scan_u32((t_gt << 16) | t_eq, s_wsum, &tot_packed);
  if (tid == 0) {
    st_sc1_u32(ws + kCoopOffCounts + b * 2 + 0, tot_packed >> 16);
    st_sc1_u32(ws + kCoopOffCounts + b * 2 + 1, tot_packed & 0xFFFFu);
    __builtin_amdgcn_s_waitcnt(0x0f70);
    const uint32_t old = __hip_atomic_fetch_add(
        ws + kCoopOffArr3, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t target = int_ep * static_cast<uint32_t>(kCoopBlocks);
    if (old + 1u == target) {
      st_sc1_u32(ws + kCoopOffIntEp, int_ep);
    }
    while (static_cast<int32_t>(ld_sc1_u32(ws + kCoopOffArr3) - target) < 0) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();

  // Wave 0 computes exact base_gt, total_gt, base_eq across all 64 CTAs in 1 wave.
  if (tid < kCoopBlocks) {
    const uint32_t cg = ld_sc1_u32(ws + kCoopOffCounts + tid * 2 + 0);
    const uint32_t ce = ld_sc1_u32(ws + kCoopOffCounts + tid * 2 + 1);
    uint32_t ig = cg, ie = ce;
    #pragma unroll
    for (int off = 1; off < kWaveSize; off <<= 1) {
      const uint32_t ng = __shfl_up(ig, off, kWaveSize);
      const uint32_t ne = __shfl_up(ie, off, kWaveSize);
      if (tid >= off) {
        ig += ng;
        ie += ne;
      }
    }
    if (tid == b) {
      s_val0 = ig - cg;  // base_gt
      s_val1 = ie - ce;  // base_eq
    }
    if (tid == kCoopBlocks - 1) {
      s_cut_gt = ig;     // total_gt across all 64 CTAs
    }
  }
  __syncthreads();

  uint32_t gt_pos = s_val0;
  uint32_t eq_pos = s_val1;
  const uint32_t total_gt = s_cut_gt;

  // Phase 3b: deterministic ascending-index emit + inline gather across S rows.
  for (int e = 0; e < n_e; ++e) {
    const int col = c_start + e * kThreads + tid;
    uint32_t is_gt = 0u, is_eq = 0u;
    if (col < c_end) {
      const uint32_t pair = reg_sk_pair[e >> 1];
      const uint32_t sk = (e & 1) ? (pair >> 16) : (pair & 0xFFFFu);
      if (sk > sk_cut) is_gt = 1u;
      else if (sk == sk_cut) is_eq = 1u;
    }
    uint32_t e_tot = 0u;
    const uint32_t e_excl = block_excl_scan_u32((is_gt << 16) | is_eq, s_wsum, &e_tot);
    const uint32_t e_gt_excl = e_excl >> 16;
    const uint32_t e_eq_excl = e_excl & 0xFFFFu;

    if (is_gt) {
      const uint32_t dst = gt_pos + e_gt_excl;
      out_ids[dst] = static_cast<int64_t>(col);
      for (int s = 0; s < S; ++s) {
        out_scores_u16[static_cast<int64_t>(s) * K + dst] =
            scores_u16[static_cast<int64_t>(s) * stride_s + col];
      }
    } else if (is_eq) {
      const uint32_t eq_rank = eq_pos + e_eq_excl;
      if (eq_rank < need_eq) {
        const uint32_t dst = total_gt + eq_rank;
        out_ids[dst] = static_cast<int64_t>(col);
        for (int s = 0; s < S; ++s) {
          out_scores_u16[static_cast<int64_t>(s) * K + dst] =
              scores_u16[static_cast<int64_t>(s) * stride_s + col];
        }
      }
    }
    gt_pos += (e_tot >> 16);
    eq_pos += (e_tot & 0xFFFFu);
  }
}

inline bool coop_1row_resident_ok(int dev) {
  static constexpr int kMaxDev = 16;
  static int8_t s_ok[kMaxDev] = {0};
  if (dev < 0 || dev >= kMaxDev) return false;
  if (s_ok[dev] != 0) return s_ok[dev] > 0;
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
    s_ok[dev] = -1;
    return false;
  }
  int per_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_cu, reinterpret_cast<const void*>(bf16_amax_topk_gather_1row_kernel), kThreads, 0) != hipSuccess ||
      per_cu <= 0) {
    s_ok[dev] = -1;
    return false;
  }
  const bool ok = (static_cast<long long>(per_cu) * prop.multiProcessorCount) >= kCoopBlocks;
  s_ok[dev] = ok ? 1 : -1;
  return ok;
}

struct DominoPoolCoop1RowKernel {
  static int64_t workspace_u32() { return kCoopWsU32; }
  static int64_t max_vocab() { return static_cast<int64_t>(kCoopBlocks) * kThreads * kCoopMaxElems; }
  static bool can_run(int64_t dev_idx) { return coop_1row_resident_ok(static_cast<int>(dev_idx)); }

  static void run_amax_topk_gather(
      tvm::ffi::TensorView scores_u16,      // [S, V] uint16
      tvm::ffi::TensorView out_ids,         // [K] int64
      tvm::ffi::TensorView out_scores_u16,  // [S, K] uint16
      tvm::ffi::TensorView ws,              // [kCoopWsU32] int32/u32
      int64_t K) {
    using namespace sglang::host;
    RuntimeCheck(scores_u16.ndim() == 2 && scores_u16.stride(1) == 1, "scores_u16 must be [S, V] unit-stride");
    RuntimeCheck(out_ids.is_contiguous() && out_scores_u16.is_contiguous(), "outputs must be contiguous");
    RuntimeCheck(ws.numel() >= kCoopWsU32, "coop ws too small");
    const int64_t S = scores_u16.size(0);
    const int64_t V = scores_u16.size(1);
    RuntimeCheck(S >= 1 && V > 0 && V <= max_vocab() && K > 0 && K <= V, "invalid shapes");
    const DLDevice dev = scores_u16.device();
    RuntimeCheck(coop_1row_resident_ok(dev.device_id), "coop 1-row topk requires 64 co-resident CTAs");
    const auto stream = LaunchKernel::resolve_device(dev);
    LaunchKernel(dim3(kCoopBlocks), dim3(kThreads), stream)(
        bf16_amax_topk_gather_1row_kernel,
        static_cast<const uint16_t*>(scores_u16.data_ptr()),
        static_cast<int64_t*>(out_ids.data_ptr()),
        static_cast<uint16_t*>(out_scores_u16.data_ptr()),
        static_cast<uint32_t*>(ws.data_ptr()),
        scores_u16.stride(0),
        static_cast<int32_t>(S),
        static_cast<int32_t>(V),
        static_cast<int32_t>(K));
  }
};

}  // namespace domino_pool_topk
