// SM100 TMA warp-specialized tensor-core split-KV paged GQA decode (q_len == 1, head_dim == 128, BF16).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

namespace sglang::sm100_tma_gqa_q1 {

#if defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH >= 1000)

using device::PDLTriggerSecondary;
using device::PDLWaitPrimary;
namespace ptx = device::ptx;
namespace warp = device::warp;

inline constexpr int kHeadDim = 128;
inline constexpr int kTileN = 64;
inline constexpr int kComputeWarps = 4;
inline constexpr int kTmaWarp = 4;
inline constexpr int kNumThreads = (kComputeWarps + 1) * 32;
inline constexpr float kLog2E = 1.4426950408889634f;

SGL_DEVICE float fast_ex2_f32(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float fast_rcp_f32(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint64_t make_evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0\x3b" : "=l"(p));
  return p;
}

SGL_DEVICE void tma_load_3d_hint(
    uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6\x3b" ::"r"(dst),
      "l"(tmap),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(ptx::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4]\x3b"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

SGL_DEVICE void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4]\x3b"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

SGL_DEVICE void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}\x3b"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE uint32_t sw128_chunk_byte(uint32_t row, uint32_t chunk16) {
  return (row << 7) | ((chunk16 ^ (row & 7u)) << 4);
}

struct alignas(16) WorkItem {
  int32_t b;
  int32_t kv_h;
  int32_t start_tok;
  int32_t end_tok;
  int32_t split_id;
  int32_t num_splits;
  int32_t part_base;
  int32_t pad;
};

struct BuildParams {
  const int32_t* __restrict__ seq_lens;
  WorkItem* __restrict__ work;
  int32_t* __restrict__ done_ctr;
  int32_t* __restrict__ meta;
  int32_t bs;
  int32_t num_kv_heads;
  int32_t target_ctas;
  int32_t max_splits;
  int32_t max_part_slots;
};

template <bool kUsePDL>
__global__ void __launch_bounds__(256, 1) build_worklist_kernel(const BuildParams p) {
  const int tid = threadIdx.x;
  __shared__ uint64_t s_key[1024];
  __shared__ int32_t s_ns[1024];
  __shared__ int32_t s_bps[1024];
  __shared__ int32_t s_woff[1024];
  __shared__ int32_t s_poff[1024];
  __shared__ int32_t s_sum;
  __shared__ int32_t s_split_toks;
  if (tid == 0) {
    s_sum = 0;
  }
  const int32_t total_bh = p.bs * p.num_kv_heads;
  for (int i = tid; i < total_bh; i += 256) {
    p.done_ctr[i] = 0;
  }
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  int32_t n_pow2 = 1;
  while (n_pow2 < p.bs) {
    n_pow2 <<= 1;
  }

  int32_t local_sum = 0;
  for (int i = tid; i < n_pow2; i += 256) {
    if (i < p.bs) {
      const int32_t sl = max(0, p.seq_lens[i]);
      local_sum += sl;
      s_key[i] = ((static_cast<uint64_t>(static_cast<uint32_t>(sl)) + 1ull) << 16) |
                 static_cast<uint64_t>(65535u - static_cast<uint32_t>(i));
    } else {
      s_key[i] = 0ull;
    }
  }
  atomicAdd(&s_sum, local_sum);
  __syncthreads();

  for (int k = 2; k <= n_pow2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < n_pow2; i += 256) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const uint64_t a = s_key[i];
          const uint64_t b = s_key[ixj];
          const bool desc = ((i & k) == 0);
          if (desc ? (a < b) : (a > b)) {
            s_key[i] = b;
            s_key[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    const int32_t base_work = p.bs * p.num_kv_heads;
    const int32_t avg_sl = max(64, s_sum / max(1, p.bs));
    int32_t raw;
    if (base_work * 4 >= p.target_ctas * 3) {
      raw = max((avg_sl * 3) / 2, 256);
      raw = ((raw + 63) / 64) * 64;
    } else {
      const int32_t ns_1wave = max(1, p.target_ctas / max(1, base_work));
      const int32_t max_sl = static_cast<int32_t>((s_key[0] >> 16) - 1ull);
      raw = (max_sl + ns_1wave - 1) / ns_1wave;
      raw = ((raw + 63) / 64) * 64;
      if (raw < 64) {
        raw = 64;
      }
      if (raw > 1024) {
        raw = 1024;
      }
    }
    s_split_toks = raw;
  }
  __syncthreads();

  const int32_t split_toks = s_split_toks;
  for (int i = tid; i < p.bs; i += 256) {
    const int32_t sl = static_cast<int32_t>((s_key[i] >> 16) - 1ull);
    if (sl <= 0) {
      s_ns[i] = 1;
      s_bps[i] = 0;
    } else {
      int32_t ns = (sl + split_toks - 1) / split_toks;
      if (ns > p.max_splits) {
        ns = p.max_splits;
      }
      const int32_t blocks64 = (sl + 63) / 64;
      const int32_t bps = (blocks64 + ns - 1) / ns;
      const int32_t real_ns = (blocks64 + bps - 1) / bps;
      s_ns[i] = real_ns;
      s_bps[i] = bps;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t wcur = 0;
    int32_t pcur = 0;
    for (int i = 0; i < p.bs; ++i) {
      int32_t real_ns = s_ns[i];
      int32_t bps = s_bps[i];
      if (real_ns > 1) {
        const int32_t sl = static_cast<int32_t>((s_key[i] >> 16) - 1ull);
        const int32_t blocks64 = (sl + 63) / 64;
        const int32_t avail = p.max_part_slots - pcur;
        if (avail < p.num_kv_heads * 2) {
          real_ns = 1;
          bps = blocks64;
        } else if (p.num_kv_heads * real_ns > avail) {
          const int32_t ns = avail / p.num_kv_heads;
          bps = (blocks64 + ns - 1) / ns;
          real_ns = (blocks64 + bps - 1) / bps;
        }
        s_ns[i] = real_ns;
        s_bps[i] = bps;
      }
      s_woff[i] = wcur;
      s_poff[i] = pcur;
      wcur += real_ns * p.num_kv_heads;
      if (real_ns > 1) {
        pcur += real_ns * p.num_kv_heads;
      }
    }
    p.meta[0] = wcur;
    p.meta[1] = pcur;
  }
  __syncthreads();

  for (int i = tid; i < p.bs; i += 256) {
    const uint64_t key = s_key[i];
    const int32_t sl = static_cast<int32_t>((key >> 16) - 1ull);
    const int32_t b = static_cast<int32_t>(65535u - static_cast<uint32_t>(key & 0xFFFFu));
    const int32_t real_ns = s_ns[i];
    const int32_t bps = s_bps[i];
    const int32_t wbase = s_woff[i];
    const int32_t pbase = s_poff[i];
    if (sl <= 0) {
      for (int h = 0; h < p.num_kv_heads; ++h) {
        p.work[wbase + h] = WorkItem{b, h, 0, 0, 0, 1, 0, 0};
      }
    } else {
      int32_t cur = wbase;
      for (int s = 0; s < real_ns; ++s) {
        const int32_t st = s * bps * 64;
        const int32_t en = min(sl, (s + 1) * bps * 64);
        for (int h = 0; h < p.num_kv_heads; ++h) {
          const int32_t pb = (real_ns > 1) ? (pbase + h * real_ns) : 0;
          p.work[cur++] = WorkItem{b, h, st, en, s, real_ns, pb, 0};
        }
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <int kGqa, int kStages>
struct SmemDecode {
  alignas(1024) __nv_bfloat16 k[kStages][2][kTileN][64];
  alignas(1024) __nv_bfloat16 v[kStages][2][kTileN][64];
  alignas(16) float red_o[kComputeWarps][kGqa][kHeadDim];
  alignas(16) float red_m[kComputeWarps][kGqa];
  alignas(16) float red_l[kComputeWarps][kGqa];
  alignas(16) __nv_bfloat16 q_smem[8][kHeadDim];
  alignas(8) uint64_t k_full[kStages];
  alignas(8) uint64_t v_full[kStages];
  alignas(8) uint64_t k_empty[kStages];
  alignas(8) uint64_t v_empty[kStages];
  alignas(8) uint64_t item_ready[2];
  alignas(8) uint64_t item_done[2];
  WorkItem item[2];
  int32_t is_last;
};

struct DecodeParams {
  const __nv_bfloat16* __restrict__ q;
  const int32_t* __restrict__ page_table;
  const WorkItem* __restrict__ work;
  const int32_t* __restrict__ work_count_ptr;
  int32_t* __restrict__ done_ctr;
  float* __restrict__ part_o;
  float* __restrict__ part_lse;
  __nv_bfloat16* __restrict__ out;
  int64_t q_st_b;
  int64_t q_st_h;
  int64_t o_st_b;
  int64_t o_st_h;
  int64_t pt_st_b;
  int32_t bs;
  int32_t num_kv_heads;
  int32_t page_size;
  float sm_scale_log2;
};

template <int kGqa, int kStages, int kBlocksPerSm, bool kUsePDL>
__global__ __launch_bounds__(kNumThreads, kBlocksPerSm) void sm100_tma_gqa_q1_kernel(
    const __grid_constant__ CUtensorMap tmap_k, const __grid_constant__ CUtensorMap tmap_v, const DecodeParams p) {
  static_assert(kGqa >= 1 && kGqa <= 8);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SmemDecode<kGqa, kStages>*>(smem_raw);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  if (warp_id == kTmaWarp && lane_id == 0) {
    for (int s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.k_full[s], 1);
      ptx::mbar_init(&smem.v_full[s], 1);
      ptx::mbar_init(&smem.k_empty[s], kComputeWarps);
      ptx::mbar_init(&smem.v_empty[s], kComputeWarps);
    }
    for (int i = 0; i < 2; ++i) {
      ptx::mbar_init(&smem.item_ready[i], 1);
      ptx::mbar_init(&smem.item_done[i], kComputeWarps);
    }
    ptx::fence_barrier_init();
    ptx::prefetch_tensormap(&tmap_k);
    ptx::prefetch_tensormap(&tmap_v);
  }
  PDLWaitPrimary<kUsePDL>();
  const int32_t total_work = *p.work_count_ptr;
  if (static_cast<int32_t>(blockIdx.x) >= total_work) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  __syncthreads();

  const int32_t grid_n = static_cast<int32_t>(gridDim.x);

  if (warp_id == kTmaWarp) {
    if (warp::elect_one_lane()) {
      const uint64_t evict_first = make_evict_first_policy();
      int st = 0;
      uint32_t ph = 0;
      int ib = 0;
      uint32_t iph = 0;
      const int page_shift = __ffs(p.page_size) - 1;
      const int page_mask = p.page_size - 1;

      const int32_t bid = static_cast<int32_t>(blockIdx.x);
      for (int32_t wave = 0;; ++wave) {
        const int32_t widx = (wave & 1) ? (wave * grid_n + (grid_n - 1 - bid)) : (wave * grid_n + bid);
        if (widx >= total_work) {
          break;
        }
        ptx::mbar_wait_parity(&smem.item_done[ib], iph ^ 1u);
        const WorkItem wi = p.work[widx];
        smem.item[ib] = wi;
        ptx::mbar_arrive(&smem.item_ready[ib]);
        const int32_t* pt_row = p.page_table + static_cast<int64_t>(wi.b) * p.pt_st_b;

        for (int32_t tok = wi.start_tok; tok < wi.end_tok; tok += kTileN) {
          const int32_t page_idx = tok >> page_shift;
          const int32_t off_in_page = tok & page_mask;
          const int32_t phys_page = __ldg(pt_row + page_idx);
          const int32_t glob_tok = (phys_page << page_shift) + off_in_page;

          ptx::mbar_wait_parity(&smem.k_empty[st], ph ^ 1u);
          ptx::mbar_arrive_expect_tx(&smem.k_full[st], 2 * kTileN * 64 * 2);
          tma_load_3d_hint(
              ptx::to_shared(&smem.k[st][0][0][0]), &tmap_k, 0, wi.kv_h, glob_tok, &smem.k_full[st], evict_first);
          tma_load_3d_hint(
              ptx::to_shared(&smem.k[st][1][0][0]), &tmap_k, 64, wi.kv_h, glob_tok, &smem.k_full[st], evict_first);

          ptx::mbar_wait_parity(&smem.v_empty[st], ph ^ 1u);
          ptx::mbar_arrive_expect_tx(&smem.v_full[st], 2 * kTileN * 64 * 2);
          tma_load_3d_hint(
              ptx::to_shared(&smem.v[st][0][0][0]), &tmap_v, 0, wi.kv_h, glob_tok, &smem.v_full[st], evict_first);
          tma_load_3d_hint(
              ptx::to_shared(&smem.v[st][1][0][0]), &tmap_v, 64, wi.kv_h, glob_tok, &smem.v_full[st], evict_first);

          if (++st == kStages) {
            st = 0;
            ph ^= 1u;
          }
        }
        ib ^= 1;
        if (ib == 0) {
          iph ^= 1u;
        }
      }
      ptx::mbar_wait_parity(&smem.item_done[ib], iph ^ 1u);
      smem.item[ib].b = -1;
      ptx::mbar_arrive(&smem.item_ready[ib]);
    }
  } else {
    const int grp = lane_id >> 2;
    const int t = lane_id & 3;
    const int h0 = 2 * t;
    const int h1 = 2 * t + 1;
    const int w_tok_base = warp_id * 16;

    const uint32_t ldm_row = static_cast<uint32_t>(w_tok_base + (lane_id & 15));
    const uint32_t ldm_cbit = static_cast<uint32_t>(lane_id >> 4);
    const uint32_t vt_row = static_cast<uint32_t>(w_tok_base + ((lane_id >> 4) << 3) + (lane_id & 7));
    const uint32_t vt_cbit = static_cast<uint32_t>((lane_id >> 3) & 1);
    const int src_lo = (t << 3) | (grp >> 1);
    const int src_hi = src_lo + 4;
    const bool is_odd_h = (grp & 1) != 0;

    int st = 0;
    uint32_t ph = 0;
    int ib = 0;
    uint32_t iph = 0;

    while (true) {
      ptx::mbar_wait_parity(&smem.item_ready[ib], iph);
      const WorkItem wi = smem.item[ib];
      __syncwarp();
      if (lane_id == 0) {
        ptx::mbar_arrive(&smem.item_done[ib]);
      }
      if (wi.b < 0) {
        break;
      }

      const int qh0 = wi.kv_h * kGqa;
      const int c_tid = warp_id * 32 + lane_id;
      {
        const int r = c_tid >> 4;
        const int d8 = (c_tid & 15) * 8;
        if (r < kGqa) {
          *reinterpret_cast<uint4*>(&smem.q_smem[r][d8]) = *reinterpret_cast<const uint4*>(
              p.q + static_cast<int64_t>(wi.b) * p.q_st_b + static_cast<int64_t>(qh0 + r) * p.q_st_h + d8);
        } else {
          *reinterpret_cast<uint4*>(&smem.q_smem[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      ptx::bar_sync(1, kComputeWarps * 32);

      uint32_t b_q[8][2];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        b_q[ks][0] = *reinterpret_cast<const uint32_t*>(&smem.q_smem[grp][ks * 16 + 2 * t]);
        b_q[ks][1] = *reinterpret_cast<const uint32_t*>(&smem.q_smem[grp][ks * 16 + 2 * t + 8]);
      }

      float o_acc[8][4];
#pragma unroll
      for (int dm = 0; dm < 8; ++dm) {
        o_acc[dm][0] = 0.0f;
        o_acc[dm][1] = 0.0f;
        o_acc[dm][2] = 0.0f;
        o_acc[dm][3] = 0.0f;
      }
      float m0 = -CUDART_INF_F;
      float m1 = -CUDART_INF_F;
      float l0 = 0.0f;
      float l1 = 0.0f;

      for (int32_t tok = wi.start_tok; tok < wi.end_tok; tok += kTileN) {
        const int32_t valid_n = min(kTileN, wi.end_tok - tok);

        ptx::mbar_wait_parity(&smem.k_full[st], ph);
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        const uint32_t k_base0 = ptx::to_shared(&smem.k[st][0][0][0]);
        const uint32_t k_base1 = ptx::to_shared(&smem.k[st][1][0][0]);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, k_base0 + sw128_chunk_byte(ldm_row, ks * 2 + ldm_cbit));
          mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b_q[ks][0], b_q[ks][1]);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, k_base1 + sw128_chunk_byte(ldm_row, ks * 2 + ldm_cbit));
          mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b_q[4 + ks][0], b_q[4 + ks][1]);
        }
        if (lane_id == 0) {
          ptx::mbar_arrive(&smem.k_empty[st]);
        }

        const int t_lo = w_tok_base + grp;
        const int t_hi = t_lo + 8;
        s0 = (t_lo < valid_n) ? (s0 * p.sm_scale_log2) : -CUDART_INF_F;
        s1 = (t_lo < valid_n) ? (s1 * p.sm_scale_log2) : -CUDART_INF_F;
        s2 = (t_hi < valid_n) ? (s2 * p.sm_scale_log2) : -CUDART_INF_F;
        s3 = (t_hi < valid_n) ? (s3 * p.sm_scale_log2) : -CUDART_INF_F;

        float bm0 = fmaxf(s0, s2);
        float bm1 = fmaxf(s1, s3);
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 4));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 8));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 16));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 4));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 8));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 16));

        const float nm0 = fmaxf(m0, bm0);
        const float nm1 = fmaxf(m1, bm1);
        const float sc0 = (m0 > -1e30f) ? fast_ex2_f32(m0 - nm0) : 0.0f;
        const float sc1 = (m1 > -1e30f) ? fast_ex2_f32(m1 - nm1) : 0.0f;
        m0 = nm0;
        m1 = nm1;
        l0 *= sc0;
        l1 *= sc1;
#pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
          o_acc[dm][0] *= sc0;
          o_acc[dm][2] *= sc0;
          o_acc[dm][1] *= sc1;
          o_acc[dm][3] *= sc1;
        }

        const float p0 = (s0 > -1e30f) ? fast_ex2_f32(s0 - m0) : 0.0f;
        const float p1 = (s1 > -1e30f) ? fast_ex2_f32(s1 - m1) : 0.0f;
        const float p2 = (s2 > -1e30f) ? fast_ex2_f32(s2 - m0) : 0.0f;
        const float p3 = (s3 > -1e30f) ? fast_ex2_f32(s3 - m1) : 0.0f;

        float bs0 = p0 + p2;
        float bs1 = p1 + p3;
        bs0 += __shfl_xor_sync(0xFFFFFFFFu, bs0, 4);
        bs0 += __shfl_xor_sync(0xFFFFFFFFu, bs0, 8);
        bs0 += __shfl_xor_sync(0xFFFFFFFFu, bs0, 16);
        bs1 += __shfl_xor_sync(0xFFFFFFFFu, bs1, 4);
        bs1 += __shfl_xor_sync(0xFFFFFFFFu, bs1, 8);
        bs1 += __shfl_xor_sync(0xFFFFFFFFu, bs1, 16);
        l0 += bs0;
        l1 += bs1;

        const float pv0_0 = __shfl_sync(0xFFFFFFFFu, p0, src_lo);
        const float pv0_1 = __shfl_sync(0xFFFFFFFFu, p1, src_lo);
        const float pv1_0 = __shfl_sync(0xFFFFFFFFu, p0, src_hi);
        const float pv1_1 = __shfl_sync(0xFFFFFFFFu, p1, src_hi);
        const float pv2_0 = __shfl_sync(0xFFFFFFFFu, p2, src_lo);
        const float pv2_1 = __shfl_sync(0xFFFFFFFFu, p3, src_lo);
        const float pv3_0 = __shfl_sync(0xFFFFFFFFu, p2, src_hi);
        const float pv3_1 = __shfl_sync(0xFFFFFFFFu, p3, src_hi);
        const __nv_bfloat162 b0_bf = __floats2bfloat162_rn(is_odd_h ? pv0_1 : pv0_0, is_odd_h ? pv1_1 : pv1_0);
        const __nv_bfloat162 b1_bf = __floats2bfloat162_rn(is_odd_h ? pv2_1 : pv2_0, is_odd_h ? pv3_1 : pv3_0);
        const uint32_t bp0 = *reinterpret_cast<const uint32_t*>(&b0_bf);
        const uint32_t bp1 = *reinterpret_cast<const uint32_t*>(&b1_bf);

        ptx::mbar_wait_parity(&smem.v_full[st], ph);
        const uint32_t v_base0 = ptx::to_shared(&smem.v[st][0][0][0]);
        const uint32_t v_base1 = ptx::to_shared(&smem.v[st][1][0][0]);
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4_trans(a0, a1, a2, a3, v_base0 + sw128_chunk_byte(vt_row, dm * 2 + vt_cbit));
          mma_m16n8k16_bf16(o_acc[dm][0], o_acc[dm][1], o_acc[dm][2], o_acc[dm][3], a0, a1, a2, a3, bp0, bp1);
        }
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4_trans(a0, a1, a2, a3, v_base1 + sw128_chunk_byte(vt_row, dm * 2 + vt_cbit));
          mma_m16n8k16_bf16(
              o_acc[4 + dm][0], o_acc[4 + dm][1], o_acc[4 + dm][2], o_acc[4 + dm][3], a0, a1, a2, a3, bp0, bp1);
        }
        if (lane_id == 0) {
          ptx::mbar_arrive(&smem.v_empty[st]);
        }

        if (++st == kStages) {
          st = 0;
          ph ^= 1u;
        }
      }

      if (grp == 0) {
        if (h0 < kGqa) {
          smem.red_m[warp_id][h0] = m0;
          smem.red_l[warp_id][h0] = l0;
        }
        if (h1 < kGqa) {
          smem.red_m[warp_id][h1] = m1;
          smem.red_l[warp_id][h1] = l1;
        }
      }
#pragma unroll
      for (int dm = 0; dm < 8; ++dm) {
        if (h0 < kGqa) {
          smem.red_o[warp_id][h0][dm * 16 + grp] = o_acc[dm][0];
          smem.red_o[warp_id][h0][dm * 16 + grp + 8] = o_acc[dm][2];
        }
        if (h1 < kGqa) {
          smem.red_o[warp_id][h1][dm * 16 + grp] = o_acc[dm][1];
          smem.red_o[warp_id][h1][dm * 16 + grp + 8] = o_acc[dm][3];
        }
      }
      ptx::bar_sync(1, kComputeWarps * 32);

      const int d_lane = lane_id & 15;
      const int d_glob = d_lane * 8;
      for (int g = warp_id; g < kGqa; g += kComputeWarps) {
        if (lane_id < 16) {
          const float rm0 = smem.red_m[0][g];
          const float rm1 = smem.red_m[1][g];
          const float rm2 = smem.red_m[2][g];
          const float rm3 = smem.red_m[3][g];
          const float rl0 = smem.red_l[0][g];
          const float rl1 = smem.red_l[1][g];
          const float rl2 = smem.red_l[2][g];
          const float rl3 = smem.red_l[3][g];
          const float mg = fmaxf(fmaxf(rm0, rm1), fmaxf(rm2, rm3));
          const float s0 = (rm0 > -1e30f) ? fast_ex2_f32(rm0 - mg) : 0.0f;
          const float s1 = (rm1 > -1e30f) ? fast_ex2_f32(rm1 - mg) : 0.0f;
          const float s2 = (rm2 > -1e30f) ? fast_ex2_f32(rm2 - mg) : 0.0f;
          const float s3 = (rm3 > -1e30f) ? fast_ex2_f32(rm3 - mg) : 0.0f;
          const float lg = rl0 * s0 + rl1 * s1 + rl2 * s2 + rl3 * s3;
          const float inv_l = (lg > 0.0f) ? fast_rcp_f32(lg) : 0.0f;

          const float4 a0 = *reinterpret_cast<const float4*>(&smem.red_o[0][g][d_glob]);
          const float4 b0 = *reinterpret_cast<const float4*>(&smem.red_o[0][g][d_glob + 4]);
          const float4 a1 = *reinterpret_cast<const float4*>(&smem.red_o[1][g][d_glob]);
          const float4 b1 = *reinterpret_cast<const float4*>(&smem.red_o[1][g][d_glob + 4]);
          const float4 a2 = *reinterpret_cast<const float4*>(&smem.red_o[2][g][d_glob]);
          const float4 b2 = *reinterpret_cast<const float4*>(&smem.red_o[2][g][d_glob + 4]);
          const float4 a3 = *reinterpret_cast<const float4*>(&smem.red_o[3][g][d_glob]);
          const float4 b3 = *reinterpret_cast<const float4*>(&smem.red_o[3][g][d_glob + 4]);

          float r[8];
          r[0] = (a0.x * s0 + a1.x * s1 + a2.x * s2 + a3.x * s3) * inv_l;
          r[1] = (a0.y * s0 + a1.y * s1 + a2.y * s2 + a3.y * s3) * inv_l;
          r[2] = (a0.z * s0 + a1.z * s1 + a2.z * s2 + a3.z * s3) * inv_l;
          r[3] = (a0.w * s0 + a1.w * s1 + a2.w * s2 + a3.w * s3) * inv_l;
          r[4] = (b0.x * s0 + b1.x * s1 + b2.x * s2 + b3.x * s3) * inv_l;
          r[5] = (b0.y * s0 + b1.y * s1 + b2.y * s2 + b3.y * s3) * inv_l;
          r[6] = (b0.z * s0 + b1.z * s1 + b2.z * s2 + b3.z * s3) * inv_l;
          r[7] = (b0.w * s0 + b1.w * s1 + b2.w * s2 + b3.w * s3) * inv_l;

          if (wi.num_splits == 1) {
            uint4 pk;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pk);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              pp[i] = __floats2bfloat162_rn(r[2 * i], r[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(
                p.out + static_cast<int64_t>(wi.b) * p.o_st_b + static_cast<int64_t>(qh0 + g) * p.o_st_h + d_glob) = pk;
          } else {
            const int64_t slot = static_cast<int64_t>(wi.part_base + wi.split_id) * kGqa + g;
            float* po = p.part_o + slot * kHeadDim + d_glob;
            *reinterpret_cast<float4*>(po) = make_float4(r[0], r[1], r[2], r[3]);
            *reinterpret_cast<float4*>(po + 4) = make_float4(r[4], r[5], r[6], r[7]);
            if (d_lane == 0) {
              p.part_lse[slot] = (lg > 0.0f) ? (mg + log2f(lg)) : -CUDART_INF_F;
            }
          }
        }
      }

      if (wi.num_splits > 1) {
        asm volatile("fence.release.gpu\x3b" ::: "memory");
        ptx::bar_sync(1, kComputeWarps * 32);
        if (warp_id == 0 && lane_id == 0) {
          const int32_t bh = wi.b * p.num_kv_heads + wi.kv_h;
          int32_t prev;
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1\x3b"
                       : "=r"(prev)
                       : "l"(&p.done_ctr[bh])
                       : "memory");
          if (prev == wi.num_splits - 1) {
            asm volatile("st.release.gpu.global.s32 [%0], 0\x3b" ::"l"(&p.done_ctr[bh]) : "memory");
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        ptx::bar_sync(1, kComputeWarps * 32);
        if (smem.is_last) {
          asm volatile("fence.acquire.gpu\x3b" ::: "memory");
          const int64_t base_slot = static_cast<int64_t>(wi.part_base);
          for (int g = warp_id; g < kGqa; g += kComputeWarps) {
            if (lane_id < 16) {
              float gmax = -CUDART_INF_F;
              for (int s = 0; s < wi.num_splits; ++s) {
                gmax = fmaxf(gmax, p.part_lse[(base_slot + s) * kGqa + g]);
              }
              float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
              float den = 0.0f;
              for (int s = 0; s < wi.num_splits; ++s) {
                const float lv = p.part_lse[(base_slot + s) * kGqa + g];
                if (lv > -1e30f) {
                  const float w = fast_ex2_f32(lv - gmax);
                  den += w;
                  const float* po = p.part_o + ((base_slot + s) * kGqa + g) * kHeadDim + d_glob;
                  const float4 a = *reinterpret_cast<const float4*>(po);
                  const float4 b = *reinterpret_cast<const float4*>(po + 4);
                  acc[0] = fmaf(a.x, w, acc[0]);
                  acc[1] = fmaf(a.y, w, acc[1]);
                  acc[2] = fmaf(a.z, w, acc[2]);
                  acc[3] = fmaf(a.w, w, acc[3]);
                  acc[4] = fmaf(b.x, w, acc[4]);
                  acc[5] = fmaf(b.y, w, acc[5]);
                  acc[6] = fmaf(b.z, w, acc[6]);
                  acc[7] = fmaf(b.w, w, acc[7]);
                }
              }
              const float inv = (den > 0.0f) ? fast_rcp_f32(den) : 0.0f;
              uint4 pk;
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pk);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                pp[i] = __floats2bfloat162_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv);
              }
              *reinterpret_cast<uint4*>(
                  p.out + static_cast<int64_t>(wi.b) * p.o_st_b + static_cast<int64_t>(qh0 + g) * p.o_st_h + d_glob) =
                  pk;
            }
          }
        }
      }

      ib ^= 1;
      if (ib == 0) {
        iph ^= 1u;
      }
    }
  }

  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

#endif  // SGL_CUDA_ARCH >= 1000

template <int kGqa, int kStages, int kBlocksPerSm, bool kUsePDL = true>
struct Sm100TmaGqaQ1 {
  static size_t align256(size_t x) {
    return (x + 255) & ~size_t{255};
  }

  static int32_t max_part_slots_for_scratch(size_t scratch_bytes) {
    const size_t slot_bytes = static_cast<size_t>(kGqa) * (kHeadDim + 1) * sizeof(float);
    if (scratch_bytes <= 512 || slot_bytes == 0) {
      return 0;
    }
    return static_cast<int32_t>((scratch_bytes - 512) / slot_bytes);
  }

  static int64_t worklist_bytes(int64_t bs, int64_t num_kv_heads, int64_t max_splits) {
#if defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH >= 1000)
    size_t off = align256(64);
    off = align256(off + static_cast<size_t>(bs) * num_kv_heads * max_splits * sizeof(WorkItem));
    off = align256(off + static_cast<size_t>(bs) * num_kv_heads * sizeof(int32_t));
    return static_cast<int64_t>(off);
#else
    return 0;
#endif
  }

  static void build_worklist(
      tvm::ffi::TensorView seq_lens,
      tvm::ffi::TensorView worklist_buf,
      int64_t num_kv_heads,
      int64_t max_splits,
      int64_t scratch_bytes) {
#if defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH >= 1000)
    using namespace host;
    const int32_t bs = static_cast<int32_t>(seq_lens.size(0));
    if (bs <= 0) {
      return;
    }
    RuntimeCheck(
        static_cast<int64_t>(worklist_buf.size(0)) >= worklist_bytes(bs, num_kv_heads, max_splits),
        "worklist_buf too small");
    const DLDevice dev = seq_lens.device();
    const uint32_t sm_count = runtime::get_sm_count(dev.device_id);
    uint8_t* ws = static_cast<uint8_t*>(worklist_buf.data_ptr());
    auto meta = reinterpret_cast<int32_t*>(ws);
    size_t off = align256(64);
    auto work = reinterpret_cast<WorkItem*>(ws + off);
    off = align256(off + static_cast<size_t>(bs) * num_kv_heads * max_splits * sizeof(WorkItem));
    auto done_ctr = reinterpret_cast<int32_t*>(ws + off);
    const BuildParams bp{
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .work = work,
        .done_ctr = done_ctr,
        .meta = meta,
        .bs = bs,
        .num_kv_heads = static_cast<int32_t>(num_kv_heads),
        .target_ctas = static_cast<int32_t>(sm_count * kBlocksPerSm),
        .max_splits = static_cast<int32_t>(max_splits),
        .max_part_slots = max_part_slots_for_scratch(static_cast<size_t>(scratch_bytes)),
    };
    LaunchKernel(1, 256, dev).enable_pdl(kUsePDL)(build_worklist_kernel<kUsePDL>, bp);
#else
    RuntimeCheck(false, "Sm100TmaGqaQ1 requires SM100 or newer");
#endif
  }

  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView worklist_buf,
      tvm::ffi::TensorView scratch_buf,
      tvm::ffi::TensorView out,
      int64_t max_splits,
      double sm_scale) {
#if defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH >= 1000)
    using namespace host;
    const int32_t bs = static_cast<int32_t>(q.size(0));
    if (bs <= 0) {
      return;
    }
    const int32_t num_q_heads = static_cast<int32_t>(q.size(1));
    const int32_t num_kv_heads = static_cast<int32_t>(k_cache.size(2));
    const int32_t num_pages = static_cast<int32_t>(k_cache.size(0));
    const int32_t page_size = static_cast<int32_t>(k_cache.size(1));
    RuntimeCheck(num_q_heads == num_kv_heads * kGqa, "gqa mismatch");
    RuntimeCheck(
        static_cast<int64_t>(worklist_buf.size(0)) >= worklist_bytes(bs, num_kv_heads, max_splits),
        "worklist_buf too small");

    const DLDevice dev = q.device();
    const uint32_t sm_count = runtime::get_sm_count(dev.device_id);

    uint8_t* ws = static_cast<uint8_t*>(worklist_buf.data_ptr());
    auto meta = reinterpret_cast<int32_t*>(ws);
    size_t off = align256(64);
    auto work = reinterpret_cast<WorkItem*>(ws + off);
    off = align256(off + static_cast<size_t>(bs) * num_kv_heads * max_splits * sizeof(WorkItem));
    auto done_ctr = reinterpret_cast<int32_t*>(ws + off);

    const size_t scratch_bytes = static_cast<size_t>(scratch_buf.size(0));
    const int32_t max_part_slots = max_part_slots_for_scratch(scratch_bytes);
    uint8_t* sc = static_cast<uint8_t*>(scratch_buf.data_ptr());
    auto part_lse = reinterpret_cast<float*>(sc);
    const size_t lse_bytes = align256(static_cast<size_t>(max_part_slots) * kGqa * sizeof(float));
    auto part_o = reinterpret_cast<float*>(sc + lse_bytes);

    const uint64_t total_toks = static_cast<uint64_t>(num_pages) * static_cast<uint64_t>(page_size);
    const uint64_t k_st_h_bytes = static_cast<uint64_t>(k_cache.stride(2)) * 2u;
    const uint64_t k_st_t_bytes = static_cast<uint64_t>(k_cache.stride(1)) * 2u;
    const uint64_t v_st_h_bytes = static_cast<uint64_t>(v_cache.stride(2)) * 2u;
    const uint64_t v_st_t_bytes = static_cast<uint64_t>(v_cache.stride(1)) * 2u;
    const auto map_k = tma::make_map(
        k_cache.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {128u, static_cast<uint64_t>(num_kv_heads), total_toks},
        {k_st_h_bytes, k_st_t_bytes},
        {64u, 1u, static_cast<uint32_t>(kTileN)},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_v = tma::make_map(
        v_cache.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {128u, static_cast<uint64_t>(num_kv_heads), total_toks},
        {v_st_h_bytes, v_st_t_bytes},
        {64u, 1u, static_cast<uint32_t>(kTileN)},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

    constexpr uint32_t kSmem = sizeof(SmemDecode<kGqa, kStages>);
    constexpr auto kernel = sm100_tma_gqa_q1_kernel<kGqa, kStages, kBlocksPerSm, kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);

    const DecodeParams dp{
        .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .work = work,
        .work_count_ptr = meta,
        .done_ctr = done_ctr,
        .part_o = part_o,
        .part_lse = part_lse,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .q_st_b = q.stride(0),
        .q_st_h = q.stride(1),
        .o_st_b = out.stride(0),
        .o_st_h = out.stride(1),
        .pt_st_b = page_table.stride(0),
        .bs = bs,
        .num_kv_heads = num_kv_heads,
        .page_size = page_size,
        .sm_scale_log2 = static_cast<float>(sm_scale) * kLog2E,
    };
    const uint32_t max_work =
        static_cast<uint32_t>(bs) * static_cast<uint32_t>(num_kv_heads) * static_cast<uint32_t>(max_splits);
    const uint32_t grid = std::min(sm_count * static_cast<uint32_t>(kBlocksPerSm), std::max(1u, max_work));
    LaunchKernel(grid, kNumThreads, dev, kSmem).enable_pdl(kUsePDL)(kernel, map_k, map_v, dp);
#else
    RuntimeCheck(false, "Sm100TmaGqaQ1 requires SM100 or newer");
#endif
  }
};

}  // namespace sglang::sm100_tma_gqa_q1
