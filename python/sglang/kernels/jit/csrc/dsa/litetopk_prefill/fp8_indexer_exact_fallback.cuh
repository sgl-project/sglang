// Zero-host-sync GPU-conditional exact Tensor-Core (SM100 tcgen05 UMMA) fallback
// for `fp8_indexer_exact_topk`.
//
// Recomputes ONLY the rows flagged in `bad_rows[0 .. bad_count[0])` without any
// host synchronization:
//   1. `fp8_indexer_exact_fallback_umma_kernel`: all SMs split the KV tiles of up to
//      `max_slots` flagged rows using SM100 tcgen05 FP8 UMMA (exact FP32 relu(s) * w)
//      and write dense exact logits into `fb_logits[slot, key]`. Exits immediately
//      when `bad_count[0] == 0`.
//   2. `exact_dense_radix_topk_kernel`: 1 CTA per flagged slot (0 .. min(nb, max_slots))
//      runs exact 4-round 8-bit IEEE-754 radix top-k with deterministic smallest-index
//      tie-breaking and ascending bitonic sort, overwriting `out[row, :]`.
//   3. `fp8_indexer_exact_fallback_tail_kernel`: exits immediately when
//      `bad_count[0] <= max_slots`; otherwise handles any remaining flagged rows
//      `[max_slots, bad_count[0])` on-device with exact 4-round radix selection so
//      exactness holds even if every row overflows simultaneously.
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace device::fp8_indexer_fb {

template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}
template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}

// Byte offset of 16 B chunk `chunk` of row `row` in a 128 B-swizzled K-major tile.
SGL_DEVICE uint32_t sw128_off(uint32_t row, uint32_t chunk) {
  return row * 128u + ((chunk ^ (row & 7u)) << 4);
}

// Order-preserving 32-bit key for IEEE-754 float:
//   NaN -> 0 (below -inf = 0x007FFFFF), -0.0f canonicalized to +0.0f (0x80000000).
SGL_DEVICE uint32_t fp32_order_key(float v) {
  if (!(v == v)) return 0u;
  const uint32_t bits = __float_as_uint(v == 0.0f ? 0.0f : v);
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

struct WeightsReg {
  const float* w;
  SGL_DEVICE float2 pair(uint32_t j) const {
    return make_float2(w[j], w[j + 1]);
  }
};

SGL_DEVICE void reduce_part_exact(const float* acc, const WeightsReg& w, uint32_t j0, float2& sum_0, float2& sum_1) {
#pragma unroll
  for (uint32_t j = 0; j < 16; j += 4) {
    const auto a_0 = make_float2(fmaxf(acc[j], 0.0f), fmaxf(acc[j + 1], 0.0f));
    const auto a_1 = make_float2(fmaxf(acc[j + 2], 0.0f), fmaxf(acc[j + 3], 0.0f));
    sum_0 = math::fma_f32x2(a_0, w.pair(j0 + j), sum_0);
    sum_1 = math::fma_f32x2(a_1, w.pair(j0 + j + 2), sum_1);
  }
}

template <uint32_t kTopK, uint32_t kBlockSize>
SGL_DEVICE void sort_selected_ids(int32_t* ids, uint32_t tx) {
  constexpr uint32_t kHalf = kTopK / 2;
  constexpr uint32_t kPairsPerThread = (kHalf + kBlockSize - 1) / kBlockSize;
  for (uint32_t k = 2; k <= kTopK; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (uint32_t p = 0; p < kPairsPerThread; ++p) {
        const uint32_t tid = p * kBlockSize + tx;
        if (tid < kHalf) {
          const uint32_t lo = tid & (j - 1);
          const uint32_t i = ((tid - lo) << 1) | lo;
          const uint32_t partner = i | j;
          const int32_t a = ids[i];
          const int32_t b = ids[partner];
          const bool asc = (i & k) == 0;
          if ((a > b) == asc) {
            ids[i] = b;
            ids[partner] = a;
          }
        }
      }
      if (j > 32 || (j == 1 && k >= 64)) {
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
  }
}

struct ExactFallbackTensorMaps {
  CUtensorMap kv;
  CUtensorMap sf_kv;
};

struct ExactFallbackParams {
  const uint8_t* __restrict__ q;            // [rows, heads, 128] fp8_e4m3
  const float* __restrict__ weights;        // [rows, heads] fp32
  const uint8_t* __restrict__ kv;           // [keys, 128] fp8_e4m3
  const float* __restrict__ kv_scale;       // [keys] fp32
  const int32_t* __restrict__ ks;           // [rows]
  const int32_t* __restrict__ ke;           // [rows]
  const int32_t* __restrict__ out_offsets;  // nullable [rows]
  const int32_t* __restrict__ bad_rows;     // [rows]
  const int32_t* __restrict__ bad_count;    // [1]
  float* __restrict__ fb_logits;            // [max_slots, keys]
  uint32_t* __restrict__ g_hist12;          // [max_slots, 4096] (zeroed between calls)
  uint32_t* __restrict__ g_meta;            // [max_slots, 4] (pbin12, pabove12, pcnt12, 0)
  uint32_t* __restrict__ g_counters;        // [max_slots, 4] (done1, done2, emit_cnt, tie_cnt)
  int32_t* __restrict__ g_ids;              // [max_slots, kTopK]
  uint64_t* __restrict__ g_ties;            // [max_slots, 1024]
  int32_t* __restrict__ out;                // [rows, kTopK]
  int64_t out_stride;
  uint32_t num_rows;
  uint32_t num_keys;
  uint32_t max_slots;
  uint32_t slot_offset;
};

template <uint32_t kNumHeads>
struct ExactFallbackUmmaImpl {
  static_assert(kNumHeads == 32 || kNumHeads == 64, "32 or 64 index heads");
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kRowsPerWG = 128 / kNumHeads;
  static constexpr uint32_t kBlockQ = 2 * kRowsPerWG;
  static constexpr uint32_t kKeysPerThread = 2;
  static constexpr uint32_t kSplitKV = 256;
  static constexpr uint32_t kUmmaM = 128;
  static constexpr uint32_t kUmmaN = 128;
  static constexpr uint32_t kUmmaK = 32;
  static constexpr uint32_t kNumKVStages = 3;
  static constexpr uint32_t kNumTmemStages = 4;
  static constexpr uint32_t kNumTmemCols = 512;
  static constexpr uint32_t kQRows = kBlockQ * kNumHeads;  // 256
  static constexpr uint32_t kQBytes = kQRows * kHeadDim;   // 32 KB
  static constexpr uint32_t kKVBytes = kSplitKV * kHeadDim;
  static constexpr uint32_t kSFBytes = kSplitKV * 4;
  static constexpr uint32_t kNumMathWarps = 8;
  static constexpr uint32_t kNumMathThreads = 256;
  static constexpr uint32_t kNumThreads = 384;
  static constexpr uint32_t kMathRegs = 224;
  static constexpr uint32_t kSpecRegs = 56;
  using tcgen05 = ptx::TCGen05<1>;

  struct Smem {
    alignas(1024) uint8_t q[kQBytes];
    alignas(1024) uint8_t kv[kNumKVStages][kKVBytes];
    alignas(128) float sf_kv[kNumKVStages][kSplitKV];
    alignas(128) float weights[kBlockQ * kNumHeads];
    uint64_t full_kv[kNumKVStages];
    uint64_t empty_kv[kNumKVStages];
    uint64_t full_tmem[kNumTmemStages];
    uint64_t empty_tmem[kNumTmemStages];
    uint32_t row_orig[kBlockQ];
    uint32_t row_ks[kBlockQ];
    uint32_t row_len[kBlockQ];
    uint32_t kv_lo;
    uint32_t splits;
    uint32_t tmem_base;
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static_assert(kSmemBytes <= 232448, "shared memory exceeds 227 KB limit");

  template <uint32_t kStages>
  struct Ring {
    uint32_t idx = 0;
    uint32_t phase = 0;
    struct Pos {
      uint32_t idx, phase;
    };
    SGL_DEVICE Pos advance() {
      const Pos p{idx, phase};
      if (++idx == kStages) {
        idx = 0;
        phase ^= 1;
      }
      return p;
    }
    SGL_DEVICE Pos advance(uint32_t n) {
      const Pos p{idx, phase};
      for (uint32_t i = 0; i < n; ++i) {
        advance();
      }
      return p;
    }
  };

  SGL_DEVICE static void run(const ExactFallbackParams& params, const ExactFallbackTensorMaps& tmaps, Smem& smem) {
    const uint32_t total_bad = static_cast<uint32_t>(__ldg(params.bad_count));
    if (total_bad <= params.slot_offset) return;
    const uint32_t nb = min(total_bad - params.slot_offset, params.max_slots);
    if (nb == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = __shfl_sync(warp::kFullMask, tid / kWarpThreads, 0);
    const uint32_t lane_id = get_lane_id();

    if (warp_id == 8 && lane_id == 0) {
      ptx::prefetch_tensormap(&tmaps.kv);
      ptx::prefetch_tensormap(&tmaps.sf_kv);
    } else if (warp_id == 9 && lane_id == 0) {
#pragma unroll
      for (uint32_t i = 0; i < kNumKVStages; ++i) {
        ptx::mbar_init(&smem.full_kv[i], 32);
        ptx::mbar_init(&smem.empty_kv[i], kNumMathThreads);
      }
#pragma unroll
      for (uint32_t i = 0; i < kNumTmemStages; ++i) {
        ptx::mbar_init(&smem.full_tmem[i], 1);
        ptx::mbar_init(&smem.empty_tmem[i], 128);
      }
      ptx::fence_barrier_init();
    } else if (warp_id == 10) {
      tcgen05::alloc(&smem.tmem_base, kNumTmemCols);
      tcgen05::fence_before_thread_sync();
    }
    __syncthreads();
    tcgen05::fence_after_thread_sync();
    const uint32_t tmem_base = smem.tmem_base;

    if (warp_id < kNumMathWarps) {
      setmaxnreg_inc<kMathRegs>();
    } else {
      setmaxnreg_dec<kSpecRegs>();
    }

    Ring<kNumKVStages> kv_pipe;
    Ring<kNumTmemStages> tmem_pipe;
    const uint32_t wg = warp_id / 4;
    if (warp_id < kNumMathWarps) {
      tmem_pipe.advance(wg);
    }

    const uint32_t num_q_blocks = div_ceil(nb, kBlockQ);
    const auto idesc = tcgen05::make_instr_desc_f8<kUmmaM, kUmmaN>();
    const auto kv_desc0 = tcgen05::make_desc_kmajor_sw128(smem.kv[0]);
    const auto q_desc0 = tcgen05::make_desc_kmajor_sw128(smem.q);

    for (uint32_t qb = 0; qb < num_q_blocks; ++qb) {
      if (tid == 0) {
        uint32_t lo = 0xffffffffu, hi = 0;
#pragma unroll
        for (uint32_t r = 0; r < kBlockQ; ++r) {
          const uint32_t slot = qb * kBlockQ + r;
          uint32_t s = 0, e = 0, orig = 0;
          if (slot < nb) {
            orig = static_cast<uint32_t>(__ldg(params.bad_rows + params.slot_offset + slot));
            s = min(static_cast<uint32_t>(max(__ldg(params.ks + orig), 0)), params.num_keys);
            e = min(static_cast<uint32_t>(max(__ldg(params.ke + orig), 0)), params.num_keys);
            e = max(e, s);
          }
          smem.row_orig[r] = orig;
          smem.row_ks[r] = s;
          smem.row_len[r] = e - s;
          if (e > s) {
            lo = min(lo, s);
            hi = max(hi, e);
          }
        }
        if (hi == 0) {
          smem.kv_lo = 0;
          smem.splits = 0;
        } else {
          const uint32_t kv_lo_v = lo / 4 * 4;
          smem.kv_lo = kv_lo_v;
          smem.splits = div_ceil(hi - kv_lo_v, kSplitKV);
        }
      }
      __syncthreads();
      const uint32_t kv_lo = smem.kv_lo;
      const uint32_t splits = smem.splits;
      if (splits == 0) continue;

      // Load gathered Q rows (128 B swizzled) and weights into smem.
      constexpr uint32_t kTotalVecs = kQRows * 8;  // 256 * 8 = 2048 uint4s
      for (uint32_t idx = tid; idx < kTotalVecs; idx += kNumThreads) {
        const uint32_t qrow = idx >> 3;
        const uint32_t chunk = idx & 7u;
        const uint32_t r = qrow / kNumHeads;
        const uint32_t h = qrow % kNumHeads;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (qb * kBlockQ + r < nb) {
          const int64_t g_off = (static_cast<int64_t>(smem.row_orig[r]) * kNumHeads + h) * kHeadDim + chunk * 16;
          v = *reinterpret_cast<const uint4*>(params.q + g_off);
        }
        *reinterpret_cast<uint4*>(smem.q + sw128_off(qrow, chunk)) = v;
      }
      if (tid < kQRows) {
        const uint32_t r = tid / kNumHeads;
        const uint32_t h = tid % kNumHeads;
        smem.weights[tid] = (qb * kBlockQ + r < nb)
                                ? __ldg(params.weights + static_cast<int64_t>(smem.row_orig[r]) * kNumHeads + h)
                                : 0.0f;
      }
      ptx::fence_proxy_async_shared();
      __syncthreads();
      tcgen05::fence_after_thread_sync();

      const uint32_t my_tiles = (blockIdx.x < splits) ? ((splits - 1u - blockIdx.x) / gridDim.x + 1u) : 0u;

      if (my_tiles > 0) {
        if (warp_id == 8) {
#pragma unroll 1
          for (uint32_t t = blockIdx.x; t < splits; t += gridDim.x) {
            const auto [s, ph] = kv_pipe.advance();
            const auto key = static_cast<int32_t>(kv_lo + t * kSplitKV);
            if (warp::elect_one_lane()) {
              ptx::mbar_wait_parity(&smem.empty_kv[s], ph ^ 1);
              ptx::mbar_expect_tx(&smem.full_kv[s], kKVBytes + kSFBytes);
              ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.kv[s]), &tmaps.kv, 0, key, &smem.full_kv[s]);
              ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.sf_kv[s]), &tmaps.sf_kv, key, 0, &smem.full_kv[s]);
            }
            __syncwarp();
            ptx::mbar_arrive(&smem.full_kv[s]);
          }
        } else if (warp_id == 9) {
          if (warp::elect_one_lane()) {
            auto first = kv_pipe.advance();
            uint32_t s = first.idx;
            uint32_t ph = first.phase;
            ptx::mbar_wait_parity(&smem.full_kv[s], ph);
#pragma unroll 1
            for (uint32_t ti = 0; ti < my_tiles; ++ti) {
              const uint32_t cur = s;
#pragma unroll
              for (uint32_t h = 0; h < 2; ++h) {
#pragma unroll
                for (uint32_t g = 0; g < 2; ++g) {
                  const auto [ts, tph] = tmem_pipe.advance();
                  ptx::mbar_wait_parity(&smem.empty_tmem[ts], tph ^ 1);
                  tcgen05::fence_after_thread_sync();
                  const auto a_desc = kv_desc0.advance_bytes(cur * kKVBytes + h * kUmmaM * kHeadDim);
                  const auto b_desc_g = q_desc0.advance_bytes(g * kUmmaN * kHeadDim);
#pragma unroll
                  for (uint32_t k = 0; k < kHeadDim / kUmmaK; ++k) {
                    if (h == 1 && g == 1 && k == kHeadDim / kUmmaK - 1 && ti + 1 < my_tiles) {
                      const auto nxt = kv_pipe.advance();
                      s = nxt.idx;
                      ph = nxt.phase;
                      ptx::mbar_wait_parity(&smem.full_kv[s], ph);
                    }
                    tcgen05::mma_f8_ss(
                        tmem_base + ts * kUmmaN,
                        a_desc.advance_bytes(k * kUmmaK).bits,
                        b_desc_g.advance_bytes(k * kUmmaK).bits,
                        idesc.bits,
                        k);
                  }
                  tcgen05::commit(&smem.full_tmem[ts]);
                }
              }
            }
          }
        } else if (warp_id < kNumMathWarps) {
          const uint32_t tid_wg = tid % 128;
          const uint32_t taddr = tmem_base + ((warp_id % 4) * 32u << 16);
          const uint32_t row0 = wg * kRowsPerWG;
          uint32_t ks_wg[kRowsPerWG], len_wg[kRowsPerWG];
          float w_reg[kRowsPerWG][kNumHeads];
#pragma unroll
          for (uint32_t i = 0; i < kRowsPerWG; ++i) {
            ks_wg[i] = smem.row_ks[row0 + i];
            len_wg[i] = smem.row_len[row0 + i];
#pragma unroll
            for (uint32_t j = 0; j < kNumHeads; j += 4) {
              AlignedVector<float, 4> w4;
              w4.load(&smem.weights[(row0 + i) * kNumHeads + j]);
#pragma unroll
              for (uint32_t k = 0; k < 4; ++k) {
                w_reg[i][j + k] = w4[k];
              }
            }
          }
          float acc_a[16], acc_b[16];
          const auto load_part = [&](uint32_t ts, uint32_t r, uint32_t c0, float* acc) {
            tcgen05::ld_32x32b<16>(taddr + ts * kUmmaN + r * kNumHeads + c0, acc);
          };
#pragma unroll 1
          for (uint32_t t = blockIdx.x; t < splits; t += gridDim.x) {
            const auto [s, ph] = kv_pipe.advance();
            auto [ts, tph] = tmem_pipe.advance(2);
            ptx::mbar_wait_parity(&smem.full_tmem[ts], tph);
            tcgen05::fence_after_thread_sync();
            load_part(ts, 0, 0, acc_a);
            ptx::mbar_wait_parity(&smem.full_kv[s], ph);
#pragma unroll
            for (uint32_t h = 0; h < kKeysPerThread; ++h) {
              const uint32_t idx = h * 128 + tid_wg;
              const uint32_t key = kv_lo + t * kSplitKV + idx;
              const float scale = smem.sf_kv[s][idx];
              const auto next_slot = [&]() {
                tcgen05::fence_before_thread_sync();
                ptx::mbar_arrive(&smem.empty_tmem[ts]);
                if (h + 1 < kKeysPerThread) {
                  const auto nxt = tmem_pipe.advance(2);
                  ts = nxt.idx;
                  tph = nxt.phase;
                  ptx::mbar_wait_parity(&smem.full_tmem[ts], tph);
                  tcgen05::fence_after_thread_sync();
                  return true;
                }
                ptx::fence_proxy_async_shared();
                ptx::mbar_arrive(&smem.empty_kv[s]);
                return false;
              };
#pragma unroll
              for (uint32_t r = 0; r < kRowsPerWG; ++r) {
                float2 s0 = make_float2(0.0f, 0.0f);
                float2 s1 = make_float2(0.0f, 0.0f);
                bool more = true;
#pragma unroll
                for (uint32_t c = 0; c < kNumHeads; c += 32) {
                  load_part(ts, r, c + 16, acc_b);
                  reduce_part_exact(acc_a, WeightsReg{w_reg[r]}, c, s0, s1);
                  if (c + 32 < kNumHeads) {
                    load_part(ts, r, c + 32, acc_a);
                  } else if (r + 1 < kRowsPerWG) {
                    load_part(ts, r + 1, 0, acc_a);
                  } else {
                    tcgen05::wait_ld();
                    more = next_slot();
                  }
                  reduce_part_exact(acc_b, WeightsReg{w_reg[r]}, c + 16, s0, s1);
                }
                const auto sum = math::add_f32x2(s0, s1);
                const float score = (sum.x + sum.y) * scale;
                const uint32_t slot = qb * kBlockQ + row0 + r;
                if (slot < nb && (key - ks_wg[r]) < len_wg[r]) {
                  params.fb_logits[static_cast<int64_t>(slot) * params.num_keys + key] = score;
                }
                if (r + 1 == kRowsPerWG && more) load_part(ts, 0, 0, acc_a);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    tcgen05::fence_before_thread_sync();
    __syncthreads();
    if (warp_id == 0) {
      tcgen05::fence_after_thread_sync();
      tcgen05::dealloc(tmem_base, kNumTmemCols);
    }
  }
};

template <typename Impl>
__global__ void __launch_bounds__(Impl::kNumThreads, 1) fp8_indexer_exact_fallback_umma_kernel(
    const ExactFallbackParams params, const __grid_constant__ ExactFallbackTensorMaps tmaps) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Impl::run(params, tmaps, *reinterpret_cast<typename Impl::Smem*>(smem_raw));
}

inline constexpr uint32_t kSplitCTAs = 8;
inline constexpr uint32_t kFastTieCap = 1024;

struct ExactDensePass1Smem {
  uint32_t hist12[4096];
  uint32_t warp_sums[16];
  uint32_t pivot_bin;
  uint32_t pivot_above;
  uint32_t pivot_cnt;
  bool is_last;
};

template <uint32_t kTopK>
struct ExactDensePass2Smem {
  uint32_t hist2[2][256];
  uint32_t warp_sums[16];
  uint32_t match[3];
  uint32_t counter;
  uint32_t eq_counter;
  uint32_t pivot_bin;
  uint32_t pivot_above;
  uint32_t pivot_cnt;
  uint32_t emit_count;
  bool is_last;
  int32_t ids[kTopK];
};

// Pass 1 (8 CTAs per flagged row): vectorized float4 scan into per-CTA SMEM hist12,
// merged into g_hist12[slot]. The last arriving CTA computes the 12-bit pivot, writes
// g_meta[slot], resets g_counters[slot], and zeroes g_hist12[slot] for the next batch.
template <uint32_t kTopK>
__global__ void __launch_bounds__(512)
    exact_dense_radix_pass1_kernel(const __grid_constant__ ExactFallbackParams params) {
  const uint32_t total_bad = static_cast<uint32_t>(__ldg(params.bad_count));
  if (total_bad <= params.slot_offset) return;
  const uint32_t nb = min(total_bad - params.slot_offset, params.max_slots);
  const uint32_t slot = blockIdx.y;
  const uint32_t split = blockIdx.x;
  if (slot >= nb) return;

  constexpr uint32_t kThreads = 512;
  constexpr uint32_t kWarps = kThreads / 32;
  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx >> 5;
  const uint32_t lane_id = tx & 31u;

  const uint32_t row = static_cast<uint32_t>(__ldg(params.bad_rows + params.slot_offset + slot));
  const uint32_t ks_r = min(static_cast<uint32_t>(max(__ldg(params.ks + row), 0)), params.num_keys);
  const uint32_t ke_r =
      min(static_cast<uint32_t>(max(__ldg(params.ke + row), static_cast<int32_t>(ks_r))), params.num_keys);
  const uint32_t len = ke_r - ks_r;

  if (len <= kTopK) {
    if (split == 0u) {
      const int32_t off = params.out_offsets != nullptr ? __ldg(params.out_offsets + row) : 0;
      int32_t* const out = params.out + static_cast<int64_t>(row) * params.out_stride;
      for (uint32_t t = tx; t < kTopK; t += kThreads) {
        out[t] = t < len ? static_cast<int32_t>(t) + off : -1;
      }
    }
    return;
  }

  __shared__ ExactDensePass1Smem smem;
  for (uint32_t i = tx; i < 4096u; i += kThreads) {
    smem.hist12[i] = 0u;
  }
  __syncthreads();

  const float* const logits = params.fb_logits + static_cast<int64_t>(slot) * params.num_keys + ks_r;
  const uint32_t chunk = ((len + kSplitCTAs - 1u) / kSplitCTAs + 3u) & ~3u;
  const uint32_t s_lo = min(split * chunk, len);
  const uint32_t s_hi = min(s_lo + chunk, len);

  if (s_lo < s_hi) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(logits + s_lo);
    const uint32_t unaligned = static_cast<uint32_t>((addr & 15u) >> 2);
    const uint32_t lead = (unaligned == 0u) ? 0u : min(4u - unaligned, s_hi - s_lo);
    if (tx < lead) {
      const uint32_t key = fp32_order_key(__ldg(logits + s_lo + tx));
      atomicAdd(&smem.hist12[key >> 20], 1u);
    }
    const uint32_t vec_start = s_lo + lead;
    const uint32_t vec_n = (s_hi - vec_start) >> 2;
    const float4* const vptr = reinterpret_cast<const float4*>(logits + vec_start);
    for (uint32_t v = tx; v < vec_n; v += kThreads) {
      const float4 fv = __ldg(vptr + v);
      atomicAdd(&smem.hist12[fp32_order_key(fv.x) >> 20], 1u);
      atomicAdd(&smem.hist12[fp32_order_key(fv.y) >> 20], 1u);
      atomicAdd(&smem.hist12[fp32_order_key(fv.z) >> 20], 1u);
      atomicAdd(&smem.hist12[fp32_order_key(fv.w) >> 20], 1u);
    }
    const uint32_t tail_start = vec_start + (vec_n << 2);
    if (tail_start + tx < s_hi) {
      const uint32_t key = fp32_order_key(__ldg(logits + tail_start + tx));
      atomicAdd(&smem.hist12[key >> 20], 1u);
    }
  }
  __syncthreads();

  uint32_t* const gh = params.g_hist12 + static_cast<size_t>(slot) * 4096u;
  for (uint32_t b = tx; b < 4096u; b += kThreads) {
    const uint32_t c = smem.hist12[b];
    if (c != 0u) atomicAdd(gh + b, c);
  }
  __threadfence();
  __syncthreads();

  if (tx == 0) {
    smem.is_last = (atomicAdd(params.g_counters + slot * 4u + 0u, 1u) == kSplitCTAs - 1u);
  }
  __syncthreads();
  if (!smem.is_last) return;
  __threadfence();

  // Last CTA: read global hist12, clear it for the next batch, and find 12-bit pivot.
  uint32_t local_bins[8];
  uint32_t local_sum = 0;
#pragma unroll
  for (uint32_t b = 0; b < 8; ++b) {
    const uint32_t idx = 8u * tx + b;
    const uint32_t v = gh[idx];
    local_bins[b] = v;
    local_sum += v;
    if (v != 0u) gh[idx] = 0u;
  }
  const uint32_t inc12 = warp::inclusive_sum(local_sum, lane_id);
  if (lane_id == 31) smem.warp_sums[warp_id] = inc12;
  __syncthreads();

  uint32_t prefix12 = inc12;
  uint32_t total12 = 0;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    const uint32_t ws = smem.warp_sums[w];
    if (w < warp_id) prefix12 += ws;
    total12 += ws;
  }
  const uint32_t above_chunk = total12 - prefix12;
  if (above_chunk < kTopK && above_chunk + local_sum >= kTopK) {
    uint32_t suffix = above_chunk;
#pragma unroll
    for (int32_t b = 7; b >= 0; --b) {
      const uint32_t c = local_bins[b];
      if (suffix < kTopK && suffix + c >= kTopK) {
        smem.pivot_bin = 8u * tx + static_cast<uint32_t>(b);
        smem.pivot_above = suffix;
        smem.pivot_cnt = c;
      }
      suffix += c;
    }
  }
  __syncthreads();

  if (tx == 0) {
    params.g_meta[slot * 4u + 0u] = smem.pivot_bin;
    params.g_meta[slot * 4u + 1u] = smem.pivot_above;
    params.g_meta[slot * 4u + 2u] = smem.pivot_cnt;
    params.g_counters[slot * 4u + 0u] = 0u;
    params.g_counters[slot * 4u + 1u] = 0u;
    params.g_counters[slot * 4u + 2u] = 0u;
    params.g_counters[slot * 4u + 3u] = 0u;
  }
}

// Pass 2 (8 CTAs per flagged row): parallel float4 emission of >pbin12 into g_ids and
// ==pbin12 (up to kFastTieCap = 1024) into g_ties. Last CTA ranks ties via exact 2-per-thread
// radix (deterministic smallest-index tie-break), sorts ascending, and writes out[row].
// Rows with >1024 pivot ties run the exact 20-bit multi-round radix on split 0.
template <uint32_t kTopK>
__global__ void __launch_bounds__(512)
    exact_dense_radix_pass2_kernel(const __grid_constant__ ExactFallbackParams params) {
  const uint32_t total_bad = static_cast<uint32_t>(__ldg(params.bad_count));
  if (total_bad <= params.slot_offset) return;
  const uint32_t nb = min(total_bad - params.slot_offset, params.max_slots);
  const uint32_t slot = blockIdx.y;
  const uint32_t split = blockIdx.x;
  if (slot >= nb) return;

  constexpr uint32_t kThreads = 512;
  constexpr uint32_t kWarps = kThreads / 32;
  constexpr uint32_t kTiesPerThread = kFastTieCap / kThreads;  // 2
  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx >> 5;
  const uint32_t lane_id = tx & 31u;

  const uint32_t row = static_cast<uint32_t>(__ldg(params.bad_rows + params.slot_offset + slot));
  const uint32_t ks_r = min(static_cast<uint32_t>(max(__ldg(params.ks + row), 0)), params.num_keys);
  const uint32_t ke_r =
      min(static_cast<uint32_t>(max(__ldg(params.ke + row), static_cast<int32_t>(ks_r))), params.num_keys);
  const uint32_t len = ke_r - ks_r;
  if (len <= kTopK) return;

  const int32_t off = params.out_offsets != nullptr ? __ldg(params.out_offsets + row) : 0;
  int32_t* const out = params.out + static_cast<int64_t>(row) * params.out_stride;
  const float* const logits = params.fb_logits + static_cast<int64_t>(slot) * params.num_keys + ks_r;

  const uint32_t pbin12 = __ldg(params.g_meta + slot * 4u + 0u);
  const uint32_t pabove12 = __ldg(params.g_meta + slot * 4u + 1u);
  const uint32_t pcnt12 = __ldg(params.g_meta + slot * 4u + 2u);
  const bool fast_ties = (pcnt12 <= kFastTieCap);

  __shared__ ExactDensePass2Smem<kTopK> smem;

  if (fast_ties) {
    int32_t* const g_ids = params.g_ids + static_cast<size_t>(slot) * kTopK;
    uint64_t* const g_ties = params.g_ties + static_cast<size_t>(slot) * kFastTieCap;
    uint32_t* const g_emit = params.g_counters + slot * 4u + 2u;
    uint32_t* const g_tie = params.g_counters + slot * 4u + 3u;

    const auto emit_one = [&](float val, uint32_t j) {
      const uint32_t key = fp32_order_key(val);
      const uint32_t b12 = key >> 20;
      if (b12 > pbin12) {
        g_ids[atomicAdd(g_emit, 1u)] = static_cast<int32_t>(j);
      } else if (b12 == pbin12) {
        g_ties[atomicAdd(g_tie, 1u)] = (uint64_t{key} << 32) | ~uint32_t{j};
      }
    };

    const uint32_t chunk = ((len + kSplitCTAs - 1u) / kSplitCTAs + 3u) & ~3u;
    const uint32_t s_lo = min(split * chunk, len);
    const uint32_t s_hi = min(s_lo + chunk, len);
    if (s_lo < s_hi) {
      const uintptr_t addr = reinterpret_cast<uintptr_t>(logits + s_lo);
      const uint32_t unaligned = static_cast<uint32_t>((addr & 15u) >> 2);
      const uint32_t lead = (unaligned == 0u) ? 0u : min(4u - unaligned, s_hi - s_lo);
      if (tx < lead) {
        emit_one(__ldg(logits + s_lo + tx), s_lo + tx);
      }
      const uint32_t vec_start = s_lo + lead;
      const uint32_t vec_n = (s_hi - vec_start) >> 2;
      const float4* const vptr = reinterpret_cast<const float4*>(logits + vec_start);
      for (uint32_t v = tx; v < vec_n; v += kThreads) {
        const float4 fv = __ldg(vptr + v);
        const uint32_t j0 = vec_start + (v << 2);
        emit_one(fv.x, j0);
        emit_one(fv.y, j0 + 1u);
        emit_one(fv.z, j0 + 2u);
        emit_one(fv.w, j0 + 3u);
      }
      const uint32_t tail_start = vec_start + (vec_n << 2);
      if (tail_start + tx < s_hi) {
        emit_one(__ldg(logits + tail_start + tx), tail_start + tx);
      }
    }
    __threadfence();
    __syncthreads();

    if (tx == 0) {
      smem.is_last = (atomicAdd(params.g_counters + slot * 4u + 1u, 1u) == kSplitCTAs - 1u);
    }
    __syncthreads();
    if (!smem.is_last) return;
    __threadfence();

    if (tx == 0) {
      params.g_counters[slot * 4u + 1u] = 0u;
      params.g_counters[slot * 4u + 2u] = 0u;
      params.g_counters[slot * 4u + 3u] = 0u;
    }

    for (uint32_t i = tx; i < pabove12; i += kThreads) {
      smem.ids[i] = g_ids[i];
    }
    const uint32_t remain0 = kTopK - pabove12;
    int32_t* const tie_out = smem.ids + pabove12;

    if (remain0 > 0) {
      if (pcnt12 == remain0) {
        for (uint32_t i = tx; i < pcnt12; i += kThreads) {
          tie_out[i] = static_cast<int32_t>(~static_cast<uint32_t>(g_ties[i]));
        }
      } else {
        // Exact 2-per-thread CTA radix selection over up to 1024 tie keys
        // (4 rounds of 8-bit score + 4 rounds of 8-bit ~j deterministic tie-break).
        uint64_t tie[kTiesPerThread];
        uint32_t key[kTiesPerThread];
        bool active[kTiesPerThread];
#pragma unroll
        for (uint32_t p = 0; p < kTiesPerThread; ++p) {
          const uint32_t idx = p * kThreads + tx;
          active[p] = idx < pcnt12;
          tie[p] = active[p] ? g_ties[idx] : 0ull;
          key[p] = static_cast<uint32_t>(tie[p] >> 32);
        }
        uint32_t remain = remain0;
        uint32_t total = pcnt12;
        if (tx < 256u) smem.hist2[0][tx] = 0u;
        if (tx == 0) smem.counter = 0u, smem.eq_counter = 0u;
        __syncthreads();

#pragma unroll
        for (uint32_t round = 0; round < 4; ++round) {
          const uint32_t shift = 24u - 8u * round;
          uint32_t* hist = smem.hist2[round & 1u];
#pragma unroll
          for (uint32_t p = 0; p < kTiesPerThread; ++p) {
            if (active[p]) atomicAdd(&hist[(key[p] >> shift) & 0xFFu], 1u);
          }
          if (tx < 256u) smem.hist2[(round + 1u) & 1u][tx] = 0u;
          __syncthreads();
          const uint32_t cnt = tx < 256u ? hist[tx] : 0u;
          const uint32_t inc = warp::inclusive_sum(cnt, lane_id);
          if (lane_id == 31 && warp_id < 8) smem.warp_sums[warp_id] = inc;
          __syncthreads();
          if (tx < 256u) {
            uint32_t prefix = inc;
            for (uint32_t w = 0; w < warp_id; ++w)
              prefix += smem.warp_sums[w];
            const uint32_t above = total - prefix;
            if (above < remain && above + cnt >= remain) {
              smem.match[0] = tx;
              smem.match[1] = above;
              smem.match[2] = cnt;
            }
          }
          __syncthreads();
          const uint32_t bin = smem.match[0];
          remain -= smem.match[1];
          total = smem.match[2];
#pragma unroll
          for (uint32_t p = 0; p < kTiesPerThread; ++p) {
            if (active[p]) {
              const uint32_t b = (key[p] >> shift) & 0xFFu;
              if (b > bin) tie_out[atomicAdd(&smem.counter, 1u)] = static_cast<int32_t>(~static_cast<uint32_t>(tie[p]));
              active[p] = (b == bin);
            }
          }
        }

        if (remain > 0 && total > remain) {
          if (tx < 256u) smem.hist2[0][tx] = 0u;
          __syncthreads();
#pragma unroll
          for (uint32_t round = 0; round < 4; ++round) {
            const uint32_t shift = 24u - 8u * round;
            uint32_t* hist = smem.hist2[round & 1u];
#pragma unroll
            for (uint32_t p = 0; p < kTiesPerThread; ++p) {
              if (active[p]) atomicAdd(&hist[(static_cast<uint32_t>(tie[p]) >> shift) & 0xFFu], 1u);
            }
            if (tx < 256u) smem.hist2[(round + 1u) & 1u][tx] = 0u;
            __syncthreads();
            const uint32_t cnt = tx < 256u ? hist[tx] : 0u;
            const uint32_t inc = warp::inclusive_sum(cnt, lane_id);
            if (lane_id == 31 && warp_id < 8) smem.warp_sums[warp_id] = inc;
            __syncthreads();
            if (tx < 256u) {
              uint32_t prefix = inc;
              for (uint32_t w = 0; w < warp_id; ++w)
                prefix += smem.warp_sums[w];
              const uint32_t above = total - prefix;
              if (above < remain && above + cnt >= remain) {
                smem.match[0] = tx;
                smem.match[1] = above;
                smem.match[2] = cnt;
              }
            }
            __syncthreads();
            const uint32_t bin = smem.match[0];
            remain -= smem.match[1];
            total = smem.match[2];
#pragma unroll
            for (uint32_t p = 0; p < kTiesPerThread; ++p) {
              if (active[p]) {
                const uint32_t ikey = static_cast<uint32_t>(tie[p]);
                const uint32_t b = (ikey >> shift) & 0xFFu;
                if (b > bin) tie_out[atomicAdd(&smem.counter, 1u)] = static_cast<int32_t>(~ikey);
                active[p] = (b == bin);
              }
            }
            if (remain == 0) break;
          }
        }
#pragma unroll
        for (uint32_t p = 0; p < kTiesPerThread; ++p) {
          if (active[p]) {
            const uint32_t eq_slot = atomicAdd(&smem.eq_counter, 1u);
            if (eq_slot < remain) {
              tie_out[remain0 - remain + eq_slot] = static_cast<int32_t>(~static_cast<uint32_t>(tie[p]));
            }
          }
        }
      }
    }
    __syncthreads();
  } else {
    // Wide pivot bin (>1024 ties, e.g. adversarial all-zero rows): exact 20-bit radix on split 0.
    if (split != 0u) return;
    if (tx == 0) smem.emit_count = 0u;
    __syncthreads();

    if (pabove12 > 0) {
      for (uint32_t j = tx; j < len; j += kThreads) {
        const uint32_t key = fp32_order_key(__ldg(logits + j));
        if ((key >> 20) > pbin12) {
          smem.ids[atomicAdd(&smem.emit_count, 1u)] = static_cast<int32_t>(j);
        }
      }
      __syncthreads();
    }

    uint32_t remain = kTopK - pabove12;
    uint32_t prefix_val = pbin12 << 20;
    uint32_t prefix_mask = 0xFFF00000u;
    const uint32_t shifts[3] = {12u, 4u, 0u};
    const uint32_t masks[3] = {0xFFu, 0xFFu, 0x0Fu};

    for (uint32_t round = 0; round < 3 && remain > 0; ++round) {
      const uint32_t shift = shifts[round];
      const uint32_t bmask = masks[round];
      if (tx < 256u) smem.hist2[0][tx] = 0u;
      __syncthreads();

      for (uint32_t j = tx; j < len; j += kThreads) {
        const uint32_t key = fp32_order_key(__ldg(logits + j));
        if ((key & prefix_mask) == prefix_val) {
          atomicAdd(&smem.hist2[0][(key >> shift) & bmask], 1u);
        }
      }
      __syncthreads();

      const uint32_t cnt = tx < 256u ? smem.hist2[0][tx] : 0u;
      const uint32_t inc = warp::inclusive_sum(cnt, lane_id);
      if (lane_id == 31 && warp_id < 8) smem.warp_sums[warp_id] = inc;
      __syncthreads();

      if (tx < 256u) {
        uint32_t prefix = inc;
        uint32_t total = 0;
#pragma unroll
        for (uint32_t w = 0; w < 8; ++w) {
          const uint32_t ws = smem.warp_sums[w];
          if (w < warp_id) prefix += ws;
          total += ws;
        }
        const uint32_t above = total - prefix;
        if (above < remain && above + cnt >= remain) {
          smem.pivot_bin = tx;
          smem.pivot_above = above;
          smem.pivot_cnt = cnt;
        }
      }
      __syncthreads();

      const uint32_t pbin = smem.pivot_bin;
      const uint32_t pabove = smem.pivot_above;
      const uint32_t pcnt = smem.pivot_cnt;

      if (pabove > 0) {
        for (uint32_t j = tx; j < len; j += kThreads) {
          const uint32_t key = fp32_order_key(__ldg(logits + j));
          if ((key & prefix_mask) == prefix_val && ((key >> shift) & bmask) > pbin) {
            smem.ids[atomicAdd(&smem.emit_count, 1u)] = static_cast<int32_t>(j);
          }
        }
        __syncthreads();
      }

      remain -= pabove;
      prefix_val |= (pbin << shift);
      prefix_mask |= (bmask << shift);
      if (remain == 0) break;

      if (pcnt == remain) {
        for (uint32_t j = tx; j < len; j += kThreads) {
          const uint32_t key = fp32_order_key(__ldg(logits + j));
          if ((key & prefix_mask) == prefix_val) {
            smem.ids[atomicAdd(&smem.emit_count, 1u)] = static_cast<int32_t>(j);
          }
        }
        __syncthreads();
        remain = 0;
        break;
      }
    }

    for (uint32_t base = 0; base < len && remain > 0; base += kThreads) {
      const uint32_t j = base + tx;
      const bool hit = (j < len) && (fp32_order_key(__ldg(logits + j)) == prefix_val);
      const uint32_t m = __ballot_sync(warp::kFullMask, hit);
      const uint32_t lane_rank = __popc(m & ((1u << lane_id) - 1u));
      if (lane_id == 0) smem.warp_sums[warp_id] = __popc(m);
      __syncthreads();

      uint32_t w_off = 0, chunk_tot = 0;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        const uint32_t ws = smem.warp_sums[w];
        if (w < warp_id) w_off += ws;
        chunk_tot += ws;
      }
      const uint32_t local_rank = w_off + lane_rank;
      if (hit && local_rank < remain) {
        smem.ids[smem.emit_count + local_rank] = static_cast<int32_t>(j);
      }
      __syncthreads();
      if (tx == 0) smem.emit_count += min(remain, chunk_tot);
      remain = (chunk_tot >= remain) ? 0u : (remain - chunk_tot);
      __syncthreads();
    }
  }

  sort_selected_ids<kTopK, kThreads>(smem.ids, tx);
  for (uint32_t t = tx; t < kTopK; t += kThreads) {
    out[t] = smem.ids[t] + off;
  }
}

template <uint32_t kTopK>
struct ExactTailRadixSmem {
  uint32_t hist[256];
  uint32_t warp_sums[8];
  uint32_t pivot_bin;
  uint32_t pivot_above;
  uint32_t pivot_cnt;
  uint32_t emit_count;
  int32_t ids[kTopK];
};

template <uint32_t kNumHeads, uint32_t kTopK>
__global__ void __launch_bounds__(256)
    fp8_indexer_exact_fallback_tail_kernel(const __grid_constant__ ExactFallbackParams params) {
  const uint32_t total_bad = static_cast<uint32_t>(__ldg(params.bad_count));
  if (total_bad <= params.slot_offset) return;

  __shared__ ExactTailRadixSmem<kTopK> smem;
  __shared__ float s_q[kNumHeads * 128];
  __shared__ float s_w[kNumHeads];

  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx >> 5;
  const uint32_t lane_id = tx & 31u;

  for (uint32_t slot = params.slot_offset + blockIdx.x; slot < total_bad; slot += gridDim.x) {
    const uint32_t row = static_cast<uint32_t>(__ldg(params.bad_rows + slot));
    const uint32_t ks_r = min(static_cast<uint32_t>(max(__ldg(params.ks + row), 0)), params.num_keys);
    const uint32_t ke_r =
        min(static_cast<uint32_t>(max(__ldg(params.ke + row), static_cast<int32_t>(ks_r))), params.num_keys);
    const uint32_t len = ke_r - ks_r;
    const int32_t off = params.out_offsets != nullptr ? __ldg(params.out_offsets + row) : 0;
    int32_t* const out = params.out + static_cast<int64_t>(row) * params.out_stride;

    if (len <= kTopK) {
      for (uint32_t t = tx; t < kTopK; t += 256) {
        out[t] = t < len ? static_cast<int32_t>(t) + off : -1;
      }
      __syncthreads();
      continue;
    }

    const uint8_t* const q_row = params.q + static_cast<int64_t>(row) * kNumHeads * 128;
    for (uint32_t i = tx; i < kNumHeads * 128; i += 256) {
      const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q_row[i]), __NV_E4M3);
      s_q[i] = __half2float(*reinterpret_cast<const __half*>(&hr));
    }
    if (tx < kNumHeads) {
      s_w[tx] = __ldg(params.weights + static_cast<int64_t>(row) * kNumHeads + tx);
    }
    if (tx == 0) smem.emit_count = 0;
    __syncthreads();

    const auto score_of = [&](uint32_t j) -> uint32_t {
      const uint32_t key = ks_r + j;
      const uint8_t* const kv_row = params.kv + static_cast<int64_t>(key) * 128;
      float kv_f[128];
#pragma unroll 4
      for (uint32_t d = 0; d < 128; d += 4) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(kv_row + d);
        const __half2_raw lo =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
        const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
        kv_f[d + 0] = f0.x;
        kv_f[d + 1] = f0.y;
        kv_f[d + 2] = f1.x;
        kv_f[d + 3] = f1.y;
      }
      float acc_sum = 0.0f;
      for (uint32_t h = 0; h < kNumHeads; ++h) {
        float dot = 0.0f;
        const float* const qh = s_q + h * 128;
#pragma unroll 4
        for (uint32_t d = 0; d < 128; ++d) {
          dot = fmaf(qh[d], kv_f[d], dot);
        }
        acc_sum = fmaf(fmaxf(dot, 0.0f), s_w[h], acc_sum);
      }
      return fp32_order_key(acc_sum * __ldg(params.kv_scale + key));
    };

    uint32_t prefix_val = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remain = kTopK;

    for (uint32_t round = 0; round < 4; ++round) {
      const uint32_t shift = 24u - 8u * round;
      smem.hist[tx] = 0;
      __syncthreads();

      for (uint32_t j = tx; j < len; j += 256) {
        const uint32_t key = score_of(j);
        if ((key & prefix_mask) == prefix_val) {
          atomicAdd(&smem.hist[(key >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();

      const uint32_t cnt = smem.hist[tx];
      const uint32_t inc = warp::inclusive_sum(cnt, lane_id);
      if (lane_id == 31) smem.warp_sums[warp_id] = inc;
      __syncthreads();

      uint32_t prefix = inc;
      uint32_t total = 0;
#pragma unroll
      for (uint32_t w = 0; w < 8; ++w) {
        const uint32_t ws = smem.warp_sums[w];
        if (w < warp_id) prefix += ws;
        total += ws;
      }
      const uint32_t above = total - prefix;
      if (above < remain && above + cnt >= remain) {
        smem.pivot_bin = tx;
        smem.pivot_above = above;
        smem.pivot_cnt = cnt;
      }
      __syncthreads();

      const uint32_t pbin = smem.pivot_bin;
      const uint32_t pabove = smem.pivot_above;
      const uint32_t pcnt = smem.pivot_cnt;

      if (pabove > 0) {
        for (uint32_t j = tx; j < len; j += 256) {
          const uint32_t key = score_of(j);
          if ((key & prefix_mask) == prefix_val && ((key >> shift) & 0xFFu) > pbin) {
            smem.ids[atomicAdd(&smem.emit_count, 1u)] = static_cast<int32_t>(j);
          }
        }
        __syncthreads();
      }

      remain -= pabove;
      prefix_val |= (pbin << shift);
      prefix_mask |= (0xFFu << shift);
      if (remain == 0) break;

      if (pcnt == remain) {
        for (uint32_t j = tx; j < len; j += 256) {
          const uint32_t key = score_of(j);
          if ((key & prefix_mask) == prefix_val) {
            smem.ids[atomicAdd(&smem.emit_count, 1u)] = static_cast<int32_t>(j);
          }
        }
        __syncthreads();
        remain = 0;
        break;
      }
    }

    for (uint32_t base = 0; base < len && remain > 0; base += 256) {
      const uint32_t j = base + tx;
      const bool hit = (j < len) && (score_of(j) == prefix_val);
      const uint32_t m = __ballot_sync(warp::kFullMask, hit);
      const uint32_t lane_rank = __popc(m & ((1u << lane_id) - 1u));
      if (lane_id == 0) smem.warp_sums[warp_id] = __popc(m);
      __syncthreads();

      uint32_t w_off = 0, chunk_tot = 0;
#pragma unroll
      for (uint32_t w = 0; w < 8; ++w) {
        const uint32_t ws = smem.warp_sums[w];
        if (w < warp_id) w_off += ws;
        chunk_tot += ws;
      }
      const uint32_t local_rank = w_off + lane_rank;
      if (hit && local_rank < remain) {
        smem.ids[smem.emit_count + local_rank] = static_cast<int32_t>(j);
      }
      __syncthreads();
      if (tx == 0) smem.emit_count += min(remain, chunk_tot);
      remain = (chunk_tot >= remain) ? 0u : (remain - chunk_tot);
      __syncthreads();
    }

    sort_selected_ids<kTopK, 256>(smem.ids, tx);
    for (uint32_t t = tx; t < kTopK; t += 256) {
      out[t] = smem.ids[t] + off;
    }
    __syncthreads();
  }
}

}  // namespace device::fp8_indexer_fb

template <uint32_t kNumHeads, uint32_t kTopK>
struct Fp8IndexerExactFallbackKernel {
  using UmmaImpl = device::fp8_indexer_fb::ExactFallbackUmmaImpl<kNumHeads>;

  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView kv_scale,
      tvm::ffi::TensorView ks,
      tvm::ffi::TensorView ke,
      tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      tvm::ffi::TensorView bad_rows,
      tvm::ffi::TensorView bad_count,
      tvm::ffi::TensorView fb_logits,
      tvm::ffi::TensorView g_hist12,
      tvm::ffi::TensorView g_meta,
      tvm::ffi::TensorView g_counters,
      tvm::ffi::TensorView g_ids,
      tvm::ffi::TensorView g_ties,
      tvm::ffi::TensorView out,
      int64_t max_slots) {
    using namespace host;
    constexpr uint32_t kHeadDim = 128;
    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"keys"};
    auto O = SymbolicSize{"out_stride"};
    auto F = SymbolicSize{"fb_elems"};
    auto H12 = SymbolicSize{"hist12_elems"};
    auto GM = SymbolicSize{"meta_elems"};
    auto GC = SymbolicSize{"counters_elems"};
    auto GI = SymbolicSize{"ids_elems"};
    auto GT = SymbolicSize{"ties_elems"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({R, kNumHeads, kHeadDim})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({R, kNumHeads}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(weights);
    TensorMatcher({K, kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device_).ensure_alignment(16).verify(kv);
    TensorMatcher({K}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(kv_scale);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(ks).verify(ke).verify(bad_rows);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(bad_count);
    TensorMatcher({F}).with_dtype<fp32_t>().with_device(device_).verify(fb_logits);
    TensorMatcher({H12}).with_dtype<int32_t>().with_device(device_).verify(g_hist12);
    TensorMatcher({GM}).with_dtype<int32_t>().with_device(device_).verify(g_meta);
    TensorMatcher({GC}).with_dtype<int32_t>().with_device(device_).verify(g_counters);
    TensorMatcher({GI}).with_dtype<int32_t>().with_device(device_).verify(g_ids);
    TensorMatcher({GT}).with_dtype<int64_t>().with_device(device_).verify(g_ties);
    TensorMatcher({R, kTopK})
        .with_strides({O, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out);

    const int64_t num_rows = R.unwrap();
    const int64_t num_keys = K.unwrap();
    const uint32_t eff_slots = static_cast<uint32_t>(std::max<int64_t>(0, std::min<int64_t>(max_slots, num_rows)));
    CHECK_HOST(F.unwrap() >= static_cast<int64_t>(eff_slots) * num_keys)
        << "fb_logits too small for max_slots * num_keys";
    CHECK_HOST(H12.unwrap() >= static_cast<int64_t>(eff_slots) * 4096) << "g_hist12 too small";
    CHECK_HOST(GM.unwrap() >= static_cast<int64_t>(eff_slots) * 4) << "g_meta too small";
    CHECK_HOST(GC.unwrap() >= static_cast<int64_t>(eff_slots) * 4) << "g_counters too small";
    CHECK_HOST(GI.unwrap() >= static_cast<int64_t>(eff_slots) * kTopK) << "g_ids too small";
    CHECK_HOST(GT.unwrap() >= static_cast<int64_t>(eff_slots) * device::fp8_indexer_fb::kFastTieCap)
        << "g_ties too small";

    const DLDevice device = device_.unwrap();
    device::fp8_indexer_fb::ExactFallbackParams params{};
    params.q = static_cast<const uint8_t*>(q.data_ptr());
    params.weights = static_cast<const float*>(weights.data_ptr());
    params.kv = static_cast<const uint8_t*>(kv.data_ptr());
    params.kv_scale = static_cast<const float*>(kv_scale.data_ptr());
    params.ks = static_cast<const int32_t*>(ks.data_ptr());
    params.ke = static_cast<const int32_t*>(ke.data_ptr());
    params.out_offsets = nullptr;
    if (out_offsets.has_value()) {
      TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_offsets.value());
      params.out_offsets = static_cast<const int32_t*>(out_offsets.value().data_ptr());
    }
    params.bad_rows = static_cast<const int32_t*>(bad_rows.data_ptr());
    params.bad_count = static_cast<const int32_t*>(bad_count.data_ptr());
    params.fb_logits = static_cast<float*>(fb_logits.data_ptr());
    params.g_hist12 = reinterpret_cast<uint32_t*>(g_hist12.data_ptr());
    params.g_meta = reinterpret_cast<uint32_t*>(g_meta.data_ptr());
    params.g_counters = reinterpret_cast<uint32_t*>(g_counters.data_ptr());
    params.g_ids = static_cast<int32_t*>(g_ids.data_ptr());
    params.g_ties = reinterpret_cast<uint64_t*>(g_ties.data_ptr());
    params.out = static_cast<int32_t*>(out.data_ptr());
    params.out_stride = O.unwrap();
    params.num_rows = static_cast<uint32_t>(num_rows);
    params.num_keys = static_cast<uint32_t>(num_keys);
    params.max_slots = eff_slots;
    params.slot_offset = 0u;

    const auto umma_kernel = device::fp8_indexer_fb::fp8_indexer_exact_fallback_umma_kernel<UmmaImpl>;
    const auto pass1_kernel = device::fp8_indexer_fb::exact_dense_radix_pass1_kernel<kTopK>;
    const auto pass2_kernel = device::fp8_indexer_fb::exact_dense_radix_pass2_kernel<kTopK>;
    const auto tail_kernel = device::fp8_indexer_fb::fp8_indexer_exact_fallback_tail_kernel<kNumHeads, kTopK>;

    const auto num_sms = init_once([&] {
      runtime::set_max_dynamic_smem(umma_kernel, UmmaImpl::kSmemBytes);
      return runtime::get_sm_count(device.device_id);
    });

    constexpr uint32_t kMaxUmmaBatches = 64;
    uint32_t covered = 0;
    if (eff_slots > 0) {
      device::fp8_indexer_fb::ExactFallbackTensorMaps tmaps{};
      tmaps.kv = tma::make_map(
          kv.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {kHeadDim, static_cast<uint64_t>(num_keys)},
          {kHeadDim},
          {kHeadDim, UmmaImpl::kSplitKV},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
      tmaps.sf_kv = tma::make_map(
          kv_scale.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
          {static_cast<uint64_t>(num_keys), 1},
          {static_cast<uint64_t>(div_ceil(num_keys * 4, int64_t{16}) * 16)},
          {UmmaImpl::kSplitKV, 1});
      const uint32_t max_tiles = static_cast<uint32_t>(div_ceil(num_keys, int64_t{UmmaImpl::kSplitKV}));
      const uint32_t umma_grid = std::min<uint32_t>(num_sms, std::max<uint32_t>(1u, max_tiles));
      const dim3 radix_grid(device::fp8_indexer_fb::kSplitCTAs, eff_slots, 1u);
      for (uint32_t b = 0; b < kMaxUmmaBatches && covered < static_cast<uint32_t>(num_rows); ++b) {
        params.slot_offset = covered;
        LaunchKernel(umma_grid, UmmaImpl::kNumThreads, device, UmmaImpl::kSmemBytes)(umma_kernel, params, tmaps);
        LaunchKernel(radix_grid, 512, device)(pass1_kernel, params);
        LaunchKernel(radix_grid, 512, device)(pass2_kernel, params);
        covered += eff_slots;
      }
    }

    if (covered < static_cast<uint32_t>(num_rows)) {
      params.slot_offset = covered;
      const uint32_t tail_grid = std::min<uint32_t>(num_sms, static_cast<uint32_t>(num_rows) - covered);
      LaunchKernel(tail_grid, 256, device)(tail_kernel, params);
    }
  }
};

}  // namespace sglang
