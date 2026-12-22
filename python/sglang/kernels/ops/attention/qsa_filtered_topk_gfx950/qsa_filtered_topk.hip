// QSA prefill block selection on gfx950: the exact top-512 compressed blocks of each request-relative row, found from
// the keys whose score clears a per-row threshold instead of a top-k over every score.
//
// The score of key j for row r is the sum over the 4 index heads h of relu(q[r, h] . k[j]): bf16 operands, fp32
// accumulation with the MFMA 16x16x32 bf16 instruction, the sum the TileLang relative prefill scorer computes before
// its 1/sqrt(head_dim) scale (so the scores are in the order of the served logits). Scores are >= 0, so the unsigned
// order of their bits is their float order. Launched from __init__.py on one stream, in this order:
//
//   qsa_ftk_sample_scores    every S-th key of each row (absolute key index a multiple of S) -> Slog, row-relative.
//   qsa_ftk_threshold_<NPL>  per row, Thr = the KS-th largest sample with the bits below bit 16 cleared (this only
//                            lowers it); rows with fewer than KS samples get 0, so every key passes. The row end is
//                            cut at the key count, as in the scorer and select (only written samples are read).
//   qsa_ftk_filter           scores every key of every row without storing the scores; keys scoring >= Thr are
//                            appended to the candidate list of their (row, key split), in key order.
//   qsa_ftk_select           exact top-512 of a row's <= 2048 candidates (ties at the 512th score: lowest columns), in
//                            ascending column order. Flag[row] = 1 when the candidates cannot prove the top-512:
//                            fewer than min(512, L), more than 2048, or a split overflowed its `cap` slots.
//   qsa_ftk_exact_fallback   one persistent launch: rows with Flag set (every row with `force`) are scored over all
//                            their keys into a per-block scratch row, and an exact radix top-512 rewrites their blocks.
//
// Blocks[row] holds row-relative block ids, -1 padded. No block coordinates with another: each kernel writes only its
// own rows (and its own (row, split) candidate slots), and kernel boundaries order the stages.
#include <hip/hip_runtime.h>

#include <stdint.h>

typedef __bf16 bf16x8 __attribute__((__vector_size__(8 * sizeof(__bf16))));
typedef float f32x4 __attribute__((__vector_size__(4 * sizeof(float))));

// LDS layout of a 128-dim bf16 tile staged for the MFMA operand reads. Thread `tid` (512 per block) stores the
// 16-byte chunk `tid & 15` of tile row `i * 32 + (tid >> 4)`: the two 64-dim halves sit `half` elements apart, rows
// are 64 elements wide, and the 8-element chunk index is XOR-swizzled with the row's low 3 bits, so the reads of 8
// dims from dim k for MFMA row (tid & 15), at (k >> 6) * half + group * 1024 + (tid & 15) * 64 +
// (((k >> 3) & 7) ^ (tid & 7)) * 8, are bank-conflict free. The arithmetic is kept in this form: the equivalent XOR
// form compiles differently.
__device__ __forceinline__ int tile_store_off(int tid, int i, int half) {
  return (
      (((((((tid & 15) >> 3) * half) + (i * 2048)) + ((tid >> 4) * 64)) +
        (((((tid & 127) >> 6) + ((tid & 7) >> 2)) & 1) * 32)) +
       (((((tid & 63) >> 5) + ((tid & 3) >> 1)) & 1) * 16)) +
      (((((tid & 31) >> 4) + (tid & 1)) & 1) * 8));
}
// tile_store_off(threadIdx.x, i_1, 4096): the store offset of key-tile chunk i_1.
__device__ __forceinline__ int k_lds_off(int i_1) {
  return (
      (((((((((int)threadIdx.x) & 15) >> 3) * 4096) + (i_1 * 2048)) + ((((int)threadIdx.x) >> 4) * 64)) +
        (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) +
       (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) +
      (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8));
}
__device__ __forceinline__ int cdiv(int a, int b) {
  return (a + b - 1) / b;
}
// Number of set bits of `b` below this lane.
__device__ __forceinline__ int mbcnt64(uint64_t b) {
  return __builtin_amdgcn_mbcnt_hi((uint32_t)(b >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t)b, 0));
}

#define QSA_FTK_SCORER_NAME qsa_ftk_sample_scores
#define QSA_FTK_SCORER_MODE 0
#include "qsa_filtered_topk_scorer.inc"
#undef QSA_FTK_SCORER_NAME
#undef QSA_FTK_SCORER_MODE

#define QSA_FTK_SCORER_NAME qsa_ftk_filter
#define QSA_FTK_SCORER_MODE 1
#include "qsa_filtered_topk_scorer.inc"
#undef QSA_FTK_SCORER_NAME
#undef QSA_FTK_SCORER_MODE

// One wave per row. The KS-th largest of the row's samples is at least LB = min
// over lanes of each lane's max (64 distinct samples are >= LB, and KS <= 64)
// and at most the row max M, so it shares every bit above the highest bit where
// trunc16(LB) and trunc16(M) differ: the greedy bit search starts there. NPL =
// samples per lane (<= 64 * NPL).
template <int NPL>
__device__ __forceinline__ void threshold_body(
    const int* __restrict__ Starts,
    const int* __restrict__ Ends,
    const float* __restrict__ Slog,
    float* __restrict__ Thr,
    int ws,
    int S,
    int KS,
    int rows,
    int keys) {
  const int row = blockIdx.x * 4 + (((int)threadIdx.x) >> 6), lane = ((int)threadIdx.x) & 63;
  if (row >= rows) return;
  const int st = Starts[row], en = min(Ends[row], keys);  // keys past the last one were not sampled
  const int n = max(0, cdiv(en, S) - cdiv(st, S));
  if (n < KS) {
    if (lane == 0) Thr[row] = 0.f;
    return;
  }
  const float* src = Slog + (int64_t)row * ws;
  uint32_t v[NPL];
  uint32_t lm = 0;
#pragma unroll
  for (int j = 0; j < NPL; ++j) {
    const int c = j * 64 + lane;
    v[j] = c < n ? (__float_as_uint(src[c]) & 0x7fffffffu) : 0u;
    lm = max(lm, v[j]);
  }
  uint32_t lo = lm, hi = lm;
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    lo = min(lo, (uint32_t)__shfl_xor((int)lo, d, 64));
    hi = max(hi, (uint32_t)__shfl_xor((int)hi, d, 64));
  }
  uint32_t ans = 0;
  int top = 30;
  if (KS <= 64) {
    const uint32_t a = lo & 0xffff0000u, b = hi & 0xffff0000u;
    const uint32_t x = a ^ b;
    if (x == 0) {
      top = 15;  // the answer is a
      ans = a;
    } else {
      top = 31 - __builtin_clz(x);
      ans = a & ~((2u << top) - 1u);
    }
  }
  const int nj = cdiv(n, 64);
  for (int b = top; b >= 16; --b) {
    const uint32_t c = ans | (1u << b);
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < NPL; ++j)
      if (j < nj) cnt += __popcll(__ballot(v[j] >= c));
    if (cnt >= KS) ans = c;
  }
  if (lane == 0) Thr[row] = __uint_as_float(ans);
}

#define QSA_FTK_THRESHOLD(NPL)                                                                             \
  extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(1, 256))) qsa_ftk_threshold_##NPL( \
      const int* __restrict__ Starts,                                                                      \
      const int* __restrict__ Ends,                                                                        \
      const float* __restrict__ Slog,                                                                      \
      float* __restrict__ Thr,                                                                             \
      int ws,                                                                                              \
      int S,                                                                                               \
      int KS,                                                                                              \
      int rows,                                                                                            \
      int keys) {                                                                                          \
    threshold_body<NPL>(Starts, Ends, Slog, Thr, ws, S, KS, rows, keys);                                   \
  }
QSA_FTK_THRESHOLD(16)
QSA_FTK_THRESHOLD(32)
QSA_FTK_THRESHOLD(64)

// One wave per row (4 rows per block). The split counts are prefix-summed 64 at
// a time into LDS; each candidate slot finds its split by binary search over
// that prefix, so all <= 32 candidate loads per lane are in flight together.
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(1, 256))) qsa_ftk_select(
    const int* __restrict__ Starts,
    const int* __restrict__ Ends,
    const int* __restrict__ Cnt,
    const int2* __restrict__ Cand,
    int* __restrict__ Blocks,
    int* __restrict__ Flag,
    int splits,
    int cap,
    int rows,
    int keys) {
  __attribute__((shared)) int pre[4][1028];
  const int w = ((int)threadIdx.x) >> 6, lane = ((int)threadIdx.x) & 63;
  const int row = blockIdx.x * 4 + w;
  if (row >= rows) return;
  int* const out = Blocks + (int64_t)row * 512;
  const int L = min(Ends[row], keys) - Starts[row];  // the same row length as the scorer and the fallback
  const int* cr = Cnt + (int64_t)row * splits;
  int run = 0;
  bool ovf = false;
  for (int s0 = 0; s0 < splits; s0 += 64) {
    const int s = s0 + lane;
    const int c = s < splits ? cr[s] : 0;
    ovf |= c > cap;
    int x = c;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      const int y = __shfl_up(x, d, 64);
      if (lane >= d) x += y;
    }
    if (s < splits) pre[w][s + 1] = run + x;
    run += __shfl(x, 63, 64);
  }
  if (lane == 0) pre[w][0] = 0;
  ovf = __ballot(ovf) != 0;
  const int total = run;
  const int need = min(512, max(L, 0));
  const bool bad = L > 0 && (ovf || total > 32 * 64 || total < need);
  if (lane == 0) Flag[row] = bad ? 1 : 0;
  if (L <= 0 || bad) {
    for (int i = lane; i < 512; i += 64)
      out[i] = -1;
    return;
  }
  // The prefix written by other lanes of this wave must be visible before the
  // searches read it.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  const int nj = cdiv(total, 64);
  const int2* cbase = Cand + (int64_t)row * splits * cap;
  int col[32];
  uint32_t v[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int c = j * 64 + lane;
    int2 e = make_int2(-1, 0);
    if (j < nj && c < total) {
      int lo = 0, hi = splits;  // invariant: pre[lo] <= c < pre[hi]
      while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (pre[w][mid] <= c)
          lo = mid;
        else
          hi = mid;
      }
      e = cbase[(int64_t)lo * cap + (c - pre[w][lo])];
    }
    col[j] = e.x;
    v[j] = (uint32_t)e.y & 0x7fffffffu;
  }
  // T = the 512th largest candidate score (bit search), needeq = how many
  // candidates equal to T are taken.
  uint32_t T = 0;
  int needeq = 1 << 30;
  if (total > 512) {
    for (int b = 30; b >= 0; --b) {
      const uint32_t c = T | (1u << b);
      int cnt = 0;
#pragma unroll
      for (int j = 0; j < 32; ++j)
        if (j < nj) cnt += __popcll(__ballot(v[j] >= c));
      if (cnt >= 512) T = c;
    }
    int cgt = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j)
      if (j < nj) cgt += __popcll(__ballot(col[j] >= 0 && v[j] > T));
    needeq = 512 - cgt;
  }
  int base = 0, eqbase = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    if (j < nj) {
      const bool valid = col[j] >= 0;
      bool sel;
      if (total > 512) {
        const bool eq = valid && v[j] == T;
        const uint64_t be = __ballot(eq);
        sel = (valid && v[j] > T) || (eq && eqbase + mbcnt64(be) < needeq);
        eqbase += __popcll(be);
      } else {
        sel = valid;
      }
      const uint64_t bs = __ballot(sel);
      if (sel) out[base + mbcnt64(bs)] = col[j];
      base += __popcll(bs);
    }
  }
  for (int i = base + lane; i < 512; i += 64)
    out[i] = -1;
}

// Persistent exact fallback: block b walks rows b, b + gridDim.x, ...; a row
// with Flag == 0 (and !force) costs one load. A flagged row is scored over
// every key [start, min(end, keys)) with the scorer's MFMA tile code (the row
// in tile slot 0, the other 31 slots empty: MFMA rows are independent, so the
// scores are bit for bit the scorer's) into this block's scratch row Scr[b *
// ws], then an exact 4-pass 8-bit radix select over the score bits finds the
// 512th largest score and how many scores equal to it the top-512 takes.
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(1, 512))) qsa_ftk_exact_fallback(
    const int* __restrict__ Starts,
    const int* __restrict__ Ends,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ Q,
    int keys,
    int rows,
    const int* __restrict__ Flag,
    int* __restrict__ Blocks,
    float* __restrict__ Scr,
    int ws,
    int force) {
  __attribute__((shared)) __attribute__((aligned(1024))) uint16_t q_shared[128 * 128];
  __attribute__((shared)) int hist[256];
  __attribute__((shared)) int sh[2];
  __attribute__((shared)) int wave_cnt[2][8];
  const int tid = (int)threadIdx.x;
  float* const scr = Scr + (int64_t)blockIdx.x * ws;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    if (!force && Flag[row] == 0) continue;
    const int st = Starts[row];
    const int en = min(Ends[row], keys);
    const int n = en - st;
    int* const out = Blocks + (int64_t)row * 512;
    if (n <= 0) {
      for (int i = tid; i < 512; i += 512)
        out[i] = -1;
      continue;
    }
    // Scores: the scorer with S = 1 and one key split, this row's 4 heads in
    // tile slot 0.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 v = make_uint4(0, 0, 0, 0);
      if (i == 0 && tid < 64) v = *(const uint4*)(Q + ((int64_t)row * 512 + (int64_t)tid * 8));
      const int qoff = ((tid & 15) >> 3) * 8192 + i * 2048 + (tid >> 4) * 64 +
                       ((((tid & 127) >> 6) + ((tid & 7) >> 2)) & 1) * 32 +
                       ((((tid & 63) >> 5) + ((tid & 3) >> 1)) & 1) * 16 + ((((tid & 31) >> 4) + (tid & 1)) & 1) * 8;
      *(uint4*)(q_shared + qoff) = v;
    }
    const int w = tid >> 6, g = (tid & 63) >> 4;
    const bool mine = (w == 0 && g == 0);  // tile slot (w * 4 + g) == 0
    __syncthreads();
    bf16x8 qb[4];
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
      const int k = 32 * kj + 8 * g;
      const int t = w;
      qb[kj] = *(const bf16x8*)(q_shared + (t >> 3) * 16384 +
                                (((k >> 6) * 8192) + ((t & 7) * 1024) + ((tid & 15) * 64) +
                                 ((((k >> 3) & 7) ^ (tid & 7)) * 8)));
    }
    __syncthreads();
    const int num_tiles = (n + 63) >> 6;
    uint4 kv[2];
    auto load_tile = [&](int t) {
      const int m_base = st + t * 64;
#pragma unroll
      for (int i_1 = 0; i_1 < 2; ++i_1) {
        const int key = m_base + i_1 * 32 + (tid >> 4);
        kv[i_1] = (key < keys && key >= 0) ? *(const uint4*)(K + ((int64_t)key * 128 + (int64_t)(tid & 15) * 8))
                                           : make_uint4(0, 0, 0, 0);
      }
    };
    load_tile(0);
    for (int ti = 0; ti < num_tiles; ++ti) {
      uint16_t* const k_shared = q_shared + (ti & 1) * 8192;
#pragma unroll
      for (int i_1 = 0; i_1 < 2; ++i_1)
        *(uint4*)(k_shared + k_lds_off(i_1)) = kv[i_1];
      __syncthreads();
      if (ti + 1 < num_tiles) load_tile(ti + 1);
      if (w == 0) {
        f32x4 acc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          acc[i] = (f32x4){0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kj = 0; kj < 4; ++kj) {
          const int k = 32 * kj + 8 * g;
          bf16x8 a[4];
#pragma unroll
          for (int i_3 = 0; i_3 < 4; ++i_3)
            a[i_3] = *(const bf16x8*)(k_shared + (((k >> 6) * 4096) + (i_3 * 1024) + ((tid & 15) * 64) +
                                                  ((((k >> 3) & 7) ^ (tid & 7)) * 8)));
#pragma unroll
          for (int i_4 = 0; i_4 < 4; ++i_4)
            acc[i_4] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qb[kj], a[i_4], acc[i_4], 0, 0, 0);
        }
        const int m_base = st + ti * 64;
#pragma unroll
        for (int i_8 = 0; i_8 < 4; ++i_8) {
          float red = fmaxf(acc[i_8][0], 0.f);
#pragma unroll
          for (int rv = 1; rv < 4; ++rv)
            red = red + fmaxf(acc[i_8][rv], 0.f);
          const int column = i_8 * 16 + m_base + (tid & 15) - st;
          if (mine && column < n) scr[column] = red;
        }
      }
    }
    // Wave 0 wrote the scratch row to global memory: make it visible to the
    // whole block before the select reads it.
    __threadfence_block();
    __syncthreads();
    if (n <= 512) {
      for (int i = tid; i < 512; i += 512)
        out[i] = i < n ? i : -1;
      __syncthreads();
      continue;
    }
    // Radix select, 8 bits per pass from the top: prefix ends as T (the 512th
    // largest score's bits) and krem as the number of scores equal to T that
    // the top-512 takes.
    uint32_t prefix = 0, pmask = 0;
    int krem = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) hist[tid] = 0;
      __syncthreads();
      for (int c = tid; c < n; c += 512) {
        const uint32_t u = __float_as_uint(scr[c]) & 0x7fffffffu;
        if ((u & pmask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, b = 255;
        for (; b > 0; --b) {
          if (acc + hist[b] >= krem) break;
          acc += hist[b];
        }
        sh[0] = b;
        sh[1] = krem - acc;
      }
      __syncthreads();
      prefix |= (uint32_t)sh[0] << shift;
      pmask |= 255u << shift;
      krem = sh[1];
      __syncthreads();
    }
    // Write the top-512 in ascending column order: every column scoring above
    // T, and the lowest `krem` columns scoring T (the same order and tie rule
    // as qsa_ftk_select, and the same output for the same scores on every run).
    // Per 512 columns, two block-wide prefix counts over the 8 waves' ballots:
    // first of the columns equal to T, then of the selected ones.
    const int lane = tid & 63, wv = tid >> 6;
    int eq_base = 0, out_base = 0;
    for (int c0 = 0; c0 < n; c0 += 512) {
      const int c = c0 + tid;
      const uint32_t u = c < n ? (__float_as_uint(scr[c]) & 0x7fffffffu) : 0u;
      const bool eq = c < n && u == prefix;
      const uint64_t be = __ballot(eq);
      if (lane == 0) wave_cnt[0][wv] = __popcll(be);
      __syncthreads();
      int eq_rank = eq_base + mbcnt64(be), eq_total = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int x = wave_cnt[0][k];
        eq_rank += k < wv ? x : 0;
        eq_total += x;
      }
      const bool sel = (c < n && u > prefix) || (eq && eq_rank < krem);
      const uint64_t bs = __ballot(sel);
      if (lane == 0) wave_cnt[1][wv] = __popcll(bs);
      __syncthreads();
      int pos = out_base + mbcnt64(bs), sel_total = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int x = wave_cnt[1][k];
        pos += k < wv ? x : 0;
        sel_total += x;
      }
      if (sel) out[pos] = c;
      eq_base += eq_total;
      out_base += sel_total;
      // A chunk rewrites wave_cnt[0] (wave_cnt[1]) only after its first
      // (second) barrier, which every thread reaches after it has read the
      // previous chunk's counts.
    }
    __syncthreads();
  }
}
