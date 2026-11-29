# SPDX-License-Identifier: Apache-2.0
"""``topp_accept.cuh`` of sgl-nvidia-mega 10a574c (sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "topp_accept.cuh"
SHA256 = "f820c38f3df9c96e5d5201ea5c52e66dc402b446c049938ee894ed2a7910db95"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// K3.1 DFlash sampled accept with top-p truncation and block verification, in one launch.
//
// Replaces SGLang's sampled accept on the gathered verify logits (dflash_utils.build_speculative_verify_target_probs:
// softmax(logits / T) -> flashinfer AIR top-p renorm; the dense-q scatter; reject_sampling
// chain_speculative_sampling_triton(block_verification=True or False)) with the same target distribution, the same
// acceptance rule and the same residual / bonus distribution. Random draws differ (Philox here, torch.rand there).
//
// Numerics (declared, not bitwise):
//   z = logits / T (IEEE division), m = max z, e = expf(z - m)            FP32, as SGLang's softmax
//   top-p set = {e >= e*}: e* the largest value whose mass {e >= e*} reaches top_p * sum(e) (ties at e* kept), as
//     flashinfer's AIR top-p (keep probs >= threshold). Each radix bin's mass is an exact integer sum of the
//     significands of one binade (u32 halves in SMEM, combined over the cluster in u64), converted to FP32 for the
//     scan against top_p * S (S an FP32 tree sum), as flashinfer's deterministic AIR top-p; every CTA of a row
//     picks the same e*. Only tokens with e >= (1 - top_p) S / (2 V) take part: those below hold at most half the
//     mass outside the set, so e* is above them.
//   p(x) = e(x) / S_K over the top-p set (S_K its exact mass, rounded to FP32)
//   q is the draft's sparse q (candidate ids, probs); duplicates count once (as a dense scatter would)
//   block verification (arXiv 2403.10444 Alg. 2, as SGLang's kernel): a_i = min(a_{i-1} p_{i-1}(X_i) / q_{i-1}(X_i), 1),
//     h_i = R_i / (R_i + 1 - a_i) with R_i = sum_x max(a_i p_i(x) - q_i(x), 0), h_gamma = a_gamma;
//     tau = the largest i with coin_i < h_i; bonus ~ max(a_tau p_tau - q_tau, 0) (a_0 = 1), or p_gamma when tau = gamma
//   per-token (block_verification = 0): accept X_i while coin_i * q < p; bonus ~ max(p_tau - q_tau, 0) or p_gamma
//   bonus draw: exponential race argmin_x Exp_x / w(x) (exact sampling from w / sum w); the non-candidate part of the
//     residual is a_tau * p_tau, so its race winner does not depend on a_tau and is found by the row's own cluster.
//   Degenerate residual (every weight zero): token vocab - 1, as SGLang's kernel.
//
// Grid: rows x C CTAs, one cluster of C (16 where the rows fit two CTAs per SM, else 8) per verify row (row =
// request * Q + j); each CTA holds V / C of the row's e in SMEM. The C CTAs of a row meet through DSMEM (max, radix
// histograms, race partials). The last CTA of a request to finish (a global arrival counter, no spinning) decides tau
// and the bonus from the rows' records, and writes the committed block (the drafts shifted left, the bonus at tau)
// and its length where the caller asks for them.
//
// Rank-invariant: every reduction runs in a fixed order (radix masses are exact integer sums; the race scans the
// slice in thread order; a repeated candidate id is claimed by its lowest index), so ranks that hold the same gathered
// logits, draft block, candidates, q and Philox offset decide the same tau and bonus, bit for bit, without a
// broadcast.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>

#include <cfloat>
#include <climits>
#include <cstdint>

#ifndef K31_TOPP_PROFILE
#define K31_TOPP_PROFILE 0
#endif

// The profiling build gets its own namespace: both builds may load into one process.
#if K31_TOPP_PROFILE
namespace k31_topp_accept_prof {
#else
namespace k31_topp_accept {
#endif

namespace cg = cooperative_groups;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxQ = 32;
constexpr int kList = 4096;  // per CTA: the tokens at or above the top-p floor, for the passes after the first
// A claimed candidate's SMEM word is kClaim - k (k its index in the row's candidates, < 2^12): a NaN, so every
// compare fails; atomicMax over the claims leaves the lowest index, the claim of a repeated id.
constexpr uint32_t kClaim = 0xFFFFFFFFu;
constexpr uint32_t kRaceTag = 0x52414345u, kCoinTag = 0x434F494Eu;

// One verify row's record (32 B), written by its cluster and read by its request's decider.
struct RowOut {
  float sk;      // top-p mass, sum of e over the set
  float nc;      // its part outside the draft row's candidates
  float rmin;    // min over the set's non-candidates of Exp(1) / e (inf: none)
  int32_t rarg;  // that token
  float ex;      // e of the row's next draft token if in the set, else 0
  float qx;      // q of that token (0 when it is not a candidate)
  float thr;     // e*, the top-p threshold
  int32_t pad;
};

struct Params {
  const float* logits;  // [rows, ld], FP32
  int64_t ld;
  int vocab, slice, q_width, k, bs, block_verification;
  int vec4;
  const float* temps;   // [bs]
  const float* top_ps;  // [bs], or null: keep every token
  const int64_t* tokens;  // draft block [bs, Q]: the bonus, then the drafts
  int64_t tok_sb;
  const int64_t* ids;  // [bs, Q - 1, K] candidate ids
  int64_t ids_sb, ids_sj;
  const float* q;  // [bs, Q - 1, K]
  int64_t q_sb, q_sj;
  int32_t* accept_len;  // [bs]
  int64_t* bonus;       // [bs]
  int64_t* out_tokens;  // [bs, Q] or null: the committed block (drafts shifted left, the bonus at tau, 0 after)
  int32_t* commit_lens; // [bs] or null: tau + 1
  RowOut* rows_out;     // [rows]
  float* cand_e;        // [rows, K] float4 records: (e if in the set / 0 / -1 for a repeated id, Exp(1), q, token)
  uint32_t* counters;   // [0] requests decided, [1] call offset, [2 + b] arrivals of request b (self-resetting)
  uint64_t seed;
  unsigned long long* prof;  // K31_TOPP_PROFILE builds: phase end times (globaltimer ns) of row 0's CTA 0
};

struct __align__(16) Shared {
  // A radix bin's exact mass as two u32 sums of its significands' low / high 12 bits (native SMEM atomics;
  // 2^20 elements of 12 bits fit a u32).
  uint2 hist[256];    // {low, high} 12-bit significand sums of this CTA's tokens at the current level
  uint2 tot[2][256];  // the same over the cluster (level parity): every CTA adds its nonzero bins into every CTA's
  float massd[256];
  float red_f[kWarps];
  int red_i[kWarps];
  float part_max, part_sum, part_nc, part_min;
  int part_arg;
  float m, thr;
  float base, target, sk;
  uint32_t prefix;
  int qk, last, tau;
  int64_t bonus;
  float scale;
  float a[kMaxQ], coin[kMaxQ], resid[kMaxQ], rscale[kMaxQ], race_v[kMaxQ];
  int race_t[kMaxQ];
  bool need_r[kMaxQ], need_race[kMaxQ];
  uint32_t list_n;
  int list[kList];
  float r_inv[kMaxQ], r_sk[kMaxQ], r_nc[kMaxQ], r_min[kMaxQ], r_ex[kMaxQ], r_qx[kMaxQ];
  int r_arg[kMaxQ];
};

__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}

// Exp(1) from 32 random bits: -log(1 - v), v = (x + 1/2) 2^-32 (exact near v = 0, where the race is decided).
__device__ __forceinline__ float exp1(uint32_t x) {
  const float v = fmaf(__uint2float_rn(x), 0x1p-32f, 0x1p-33f);
  return -log1pf(-v);
}

// A coin in [0, 1) with torch.rand's 24-bit grid.
__device__ __forceinline__ float coin24(uint32_t x) { return static_cast<float>(x >> 8) * 0x1p-24f; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// (value, token) minimum; ties go to the lower token.
__device__ __forceinline__ void warp_argmin(float& v, int& t) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int ot = __shfl_xor_sync(0xffffffffu, t, o);
    if (ov < v || (ov == v && ot < t)) {
      v = ov;
      t = ot;
    }
  }
}

// Block reductions; the result is valid in thread 0.
__device__ __forceinline__ float block_sum(float v, Shared& sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh.red_f[warp] = v;
  __syncthreads();
  float r = 0.f;
  if (warp == 0) r = warp_sum(lane < kWarps ? sh.red_f[lane] : 0.f);
  return r;
}
__device__ __forceinline__ float block_max(float v, Shared& sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh.red_f[warp] = v;
  __syncthreads();
  float r = -INFINITY;
  if (warp == 0) r = warp_max(lane < kWarps ? sh.red_f[lane] : -INFINITY);
  return r;
}
__device__ __forceinline__ void block_argmin(float& v, int& t, Shared& sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  warp_argmin(v, t);
  __syncthreads();
  if (lane == 0) {
    sh.red_f[warp] = v;
    sh.red_i[warp] = t;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < kWarps ? sh.red_f[lane] : INFINITY;
    t = lane < kWarps ? sh.red_i[lane] : INT_MAX;
    warp_argmin(v, t);
  }
}

// Integer significand of a non-negative float: its value is sig * 2^(max(binade, 1) - 150).
__device__ __forceinline__ uint32_t significand(uint32_t bits) {
  return (bits & 0x7FFFFFu) | ((bits >> 23) ? 0x800000u : 0u);
}

// Warp 0: of the bins in descending order, the first whose cumulative mass (from sh.base) reaches sh.target, else
// the lowest bin with mass (rounding of a top_p near 1: keep every token with mass). Writes sh.prefix / sh.base,
// and sh.sk = mass of every kept bin, which at the last level is the top-p mass. FP32 scan of the bins' exact sums
// (as flashinfer's deterministic AIR top-p); the same in every CTA of the row.
template <int NB>
__device__ __forceinline__ void select_bin(Shared& sh, int digit_bits) {
  constexpr int kPer = NB / 32;
  const int lane = threadIdx.x & 31;
  const float base = sh.base, target = sh.target;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < kPer; ++k) s += sh.massd[NB - 1 - lane * kPer - k];
  float incl = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  float excl = __shfl_up_sync(0xffffffffu, incl, 1);
  if (lane == 0) excl = 0.f;
  float cum = base + excl, before = 0.f, before_low = 0.f;
  int found = -1, low = -1;
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int d = NB - 1 - lane * kPer - k;
    const float mk = sh.massd[d];
    if (mk > 0.f) {
      if (found < 0 && cum + mk >= target) {
        found = d;
        before = cum;
      }
      low = d;
      before_low = cum;
    }
    cum += mk;
  }
  int d;
  float b;
  const unsigned hit = __ballot_sync(0xffffffffu, found >= 0);
  if (hit) {
    const int src = __ffs(hit) - 1;
    d = __shfl_sync(0xffffffffu, found, src);
    b = __shfl_sync(0xffffffffu, before, src);
  } else {
    const unsigned any = __ballot_sync(0xffffffffu, low >= 0);
    const int src = any ? 31 - __clz(any) : 0;
    d = __shfl_sync(0xffffffffu, low, src);
    b = __shfl_sync(0xffffffffu, before_low, src);
    if (!any) {
      d = 0;
      b = base;
    }
  }
  if (lane == 0) {
    sh.prefix = (sh.prefix << digit_bits) | static_cast<uint32_t>(d);
    sh.base = b;
    sh.sk = b + sh.massd[d];
  }
}

#if K31_TOPP_PROFILE
#define DPROF(slot)                                                                        \
  if (p.prof != nullptr && threadIdx.x == 0 && b == 0) {                                   \
    unsigned long long t_;                                                                 \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                 \
    p.prof[slot] = t_;                                                                     \
  }
#define PROF(slot)                                                                         \
  if (p.prof != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {                          \
    unsigned long long t_;                                                                 \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                 \
    p.prof[slot] = t_;                                                                     \
  }
#else
#define PROF(slot)
#define DPROF(slot)
#endif

// Rows a decision may sample its bonus from, and their residual scale; each row's (R, race) over its candidates.
template <int C>
__device__ void decide(const Params& p, Shared& sh, int b, uint32_t offset) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int Q = p.q_width, gamma = Q - 1, K = p.k;
  const int r0 = b * Q;
  const uint2 key = make_uint2(static_cast<uint32_t>(p.seed), static_cast<uint32_t>(p.seed >> 32));
  // kMaxQ x kWarps words each (2 KB), in the token list's 16 KB (no peer reads this CTA's SMEM any more)
  float(*part_r)[kWarps] = reinterpret_cast<float(*)[kWarps]>(&sh.list[0]);
  float(*part_v)[kWarps] = reinterpret_cast<float(*)[kWarps]>(&sh.list[kMaxQ * kWarps]);
  int(*part_t)[kWarps] = reinterpret_cast<int(*)[kWarps]>(&sh.list[2 * kMaxQ * kWarps]);
  // The rows' records, written by other SMs: read through L2.
  if (tid < Q) {
    const RowOut* ro = p.rows_out + r0 + tid;
    sh.r_sk[tid] = __ldcg(&ro->sk);
    sh.r_nc[tid] = __ldcg(&ro->nc);
    sh.r_min[tid] = __ldcg(&ro->rmin);
    sh.r_arg[tid] = __ldcg(&ro->rarg);
    sh.r_ex[tid] = __ldcg(&ro->ex);
    sh.r_qx[tid] = __ldcg(&ro->qx);
    sh.r_inv[tid] = 1.f / sh.r_sk[tid];  // p = e * (1 / S_K), as flashinfer's renorm applies its norm
  } else if (tid >= 32 && tid < 32 + gamma) {
    const int i = tid - 31;  // step 1..gamma
    sh.coin[i] = coin24(philox(make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(b), offset, kCoinTag), key).x);
  }
  __syncthreads();
  if (tid == 0) {
    // a_i (block) and the per-token tau; which rows need R (block) and a race, at what scale.
    float a = 1.f;
    sh.a[0] = 1.f;
    int tau_pt = 0;
    bool run = true;
    for (int i = 1; i <= gamma; ++i) {
      const float pp = sh.r_ex[i - 1] * sh.r_inv[i - 1];
      const float qq = sh.r_qx[i - 1];
      const bool ok = qq > 0.f && qq <= 1.f;
      a = ok ? fminf(a * pp / qq, 1.f) : 0.f;
      sh.a[i] = a;
      run = run && ok && sh.coin[i] * qq < pp;
      if (run) tau_pt = i;
    }
    for (int j = 0; j < gamma; ++j) {
      const float aj = sh.a[j];
      if (p.block_verification) {
        sh.need_r[j] = j >= 1 && sh.coin[j] < aj && aj > 0.f && aj < 1.f;
        sh.need_race[j] = j == 0 || sh.coin[j] < aj;
        sh.rscale[j] = aj;
      } else {
        sh.need_r[j] = false;
        sh.need_race[j] = j == tau_pt;
        sh.rscale[j] = 1.f;
      }
    }
    sh.tau = tau_pt;
  }
  __syncthreads();
  DPROF(21);
  // Every row in one pass: w_c = max(s_j * e_c / S_K - q_c, 0) feeds R_j (sum) and the row's candidate race
  // (min Exp_c / w_c, the Exp drawn by the row's cluster); eight rows' loads in flight together.
  for (int j0 = 0; j0 < gamma; j0 += 8) {
    float acc[8], best[8];
    int tok[8];
    uint32_t active = 0u;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      acc[u] = 0.f;
      best[u] = INFINITY;
      tok[u] = INT_MAX;
      const int j = j0 + u;
      if (j < gamma && (sh.need_r[j] || sh.need_race[j])) active |= 1u << u;
    }
    for (int k = tid; k < K; k += kThreads) {
      // every row's record first (predicated), then the arithmetic
      float4 c[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int j = j0 + u;
        c[u] = (active >> u) & 1u ? __ldcg(reinterpret_cast<const float4*>(p.cand_e) + (r0 + j) * K + k)
                                  : make_float4(-1.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int j = j0 + u;
        if (c[u].x >= 0.f) {
          const float w = fmaxf(sh.rscale[j] * (c[u].x * sh.r_inv[j]) - c[u].z, 0.f);
          acc[u] += w;
          if (w > 0.f) {
            const float v = __fdividef(c[u].y, w);
            const int t = __float_as_int(c[u].w);
            if (v < best[u] || (v == best[u] && t < tok[u])) {
              best[u] = v;
              tok[u] = t;
            }
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      // `active` is the same in every thread: an inactive row's (zero) partials need no reduction
      if (!((active >> u) & 1u)) continue;
      const float r = warp_sum(acc[u]);
      warp_argmin(best[u], tok[u]);
      if (lane == 0) {
        part_r[j0 + u][warp] = r;
        part_v[j0 + u][warp] = best[u];
        part_t[j0 + u][warp] = tok[u];
      }
    }
  }
  __syncthreads();
  if (tid < gamma && (sh.need_r[tid] || sh.need_race[tid])) {
    const int j = tid;
    float r = 0.f, bv = INFINITY;
    int bt = INT_MAX;
    for (int w = 0; w < kWarps; ++w) {
      r += part_r[j][w];
      const float v = part_v[j][w];
      const int t = part_t[j][w];
      if (v < bv || (v == bv && t < bt)) {
        bv = v;
        bt = t;
      }
    }
    sh.resid[j] = sh.rscale[j] * (sh.r_nc[j] * sh.r_inv[j]) + r;
    sh.race_v[j] = bv;
    sh.race_t[j] = bt;
  }
  __syncthreads();
  DPROF(22);
  if (tid == 0) {
    int tau = sh.tau;
    if (p.block_verification) {
      tau = 0;
      for (int i = gamma; i >= 1; --i) {
        const float ai = sh.a[i];
        if (sh.coin[i] < ai) {
          float h = ai;
          if (i < gamma && ai > 0.f && ai < 1.f) {
            const float r = sh.resid[i];
            h = r / (r + 1.f - ai);
          }
          if (sh.coin[i] < h) {
            tau = i;
            break;
          }
        }
      }
    }
    int64_t token;
    if (tau == gamma) {
      token = sh.r_arg[gamma];
    } else {
      // The candidates' race against the row's non-candidate race, scaled by S_K / s (weights s * e / S_K).
      const float vnc = sh.r_min[tau] * (sh.r_sk[tau] / sh.rscale[tau]);
      const float vc = sh.race_v[tau];
      token = vnc < vc ? sh.r_arg[tau] : (vc < INFINITY ? sh.race_t[tau] : p.vocab - 1);
    }
    p.accept_len[b] = tau;
    p.bonus[b] = token;
    if (p.commit_lens != nullptr) p.commit_lens[b] = tau + 1;
    sh.tau = tau;
    sh.bonus = token;
    p.counters[2 + b] = 0u;
    DPROF(23);
    __threadfence();
    // The last decision of the call advances the offset: every CTA read it before it arrived.
    const uint32_t done = atomicAdd(&p.counters[0], 1u);
    if (done == static_cast<uint32_t>(p.bs - 1)) {
      p.counters[0] = 0u;
      p.counters[1] = offset + 1u;
    }
  }
  if (p.out_tokens != nullptr) {
    // As the stock commit: the block's drafts shifted left, 0 in the last slot, the bonus at tau (one thread each).
    __syncthreads();
    if (tid < Q) {
      const int64_t v = tid == sh.tau ? sh.bonus : (tid < gamma ? p.tokens[b * p.tok_sb + tid + 1] : 0);
      p.out_tokens[static_cast<int64_t>(b) * Q + tid] = v;
    }
  }
}


template <int C>
__global__ void __launch_bounds__(kThreads, 2) topp_accept_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Shared& sh = *reinterpret_cast<Shared*>(smem_raw);
  float* e = reinterpret_cast<float*>(smem_raw + sizeof(Shared));
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int tid = threadIdx.x;
  const int row = blockIdx.x / C;
  const int b = row / p.q_width, j = row - b * p.q_width;
  const int gamma = p.q_width - 1, K = p.k;
  const bool draft_row = j < gamma;
  const int lo = rank * p.slice;
  const int n = max(0, min(p.slice, p.vocab - lo));
  const uint32_t offset = *reinterpret_cast<volatile const uint32_t*>(p.counters + 1);
  const uint2 key = make_uint2(static_cast<uint32_t>(p.seed), static_cast<uint32_t>(p.seed >> 32));
  PROF(0);

  for (int i = tid; i < 2 * 256; i += kThreads) {
    (&sh.tot[0][0])[i] = make_uint2(0u, 0u);  // peers add into it only after the first cluster barrier
    if (i < 256) sh.hist[i] = make_uint2(0u, 0u);
  }
  if (tid == 0) {
    sh.prefix = 0u;
    sh.base = 0.f;
    sh.list_n = 0u;
  }
  const float temp = p.temps[b];
  const float top_p = p.top_ps != nullptr ? p.top_ps[b] : 1.f;
  const bool truncate = top_p < 1.f;

  // z = logits / T into SMEM; the row max.
  const float* src = p.logits + static_cast<int64_t>(row) * p.ld + lo;
  float mx = -INFINITY;
  int done = 0;
  if (p.vec4) {
    const int n4 = n >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* e4 = reinterpret_cast<float4*>(e);
    for (int i = tid; i < n4; i += kThreads) {
      float4 v = src4[i];
      v.x = __fdiv_rn(v.x, temp);
      v.y = __fdiv_rn(v.y, temp);
      v.z = __fdiv_rn(v.z, temp);
      v.w = __fdiv_rn(v.w, temp);
      e4[i] = v;
      mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    done = n4 << 2;
  }
  for (int i = done + tid; i < n; i += kThreads) {
    const float z = __fdiv_rn(src[i], temp);
    e[i] = z;
    mx = fmaxf(mx, z);
  }
  mx = block_max(mx, sh);
  if (tid == 0) sh.part_max = mx;
  cluster.sync();
  if (tid < 32) {
    // lane r reads rank r's partial; a fixed butterfly over the ranks (the same in every CTA)
    float m = tid < C ? *cluster.map_shared_rank(&sh.part_max, tid) : -INFINITY;
    m = warp_max(m);
    if (tid == 0) sh.m = (m == -INFINITY) ? 0.f : m;
  }
  __syncthreads();
  const float m = sh.m;
  PROF(1);

  // e = exp(z - m) and the row's sum S (thread order, then warp / CTA / cluster trees: the same in every CTA).
  float local = 0.f;
#pragma unroll 4
  for (int i = tid; i < n; i += kThreads) {
    float v = expf(e[i] - m);
    if (!(v >= 0.f)) v = 0.f;
    e[i] = v;
    local += v;
  }
  local = block_sum(local, sh);
  if (tid == 0) sh.part_sum = local;
  cluster.sync();
  if (tid < 32) {
    float s = tid < C ? *cluster.map_shared_rank(&sh.part_sum, tid) : 0.f;
    s = warp_sum(s);
    if (tid == 0) sh.sk = s;
  }
  __syncthreads();
  const float total = static_cast<float>(sh.sk);
  PROF(2);
  float thr = 0.f;
  float sk = total;
  if (truncate) {
    // The boundary e* is at least floor = (1 - top_p) S / (2 V): the tokens below it hold at most half the mass
    // outside the top-p set. The radix (four levels over e's bits [30:23] [22:15] [14:7] [6:0], exact masses)
    // runs on the tokens at or above it; every CTA of the row picks the same bins. The masses are integer sums,
    // so the order of the SMEM atomics (and of the list) does not change them.
    const float floor_e = 0.5f * (1.f - top_p) * total / static_cast<float>(p.vocab);
    if (tid == 0) sh.target = top_p * total;
    uint32_t binade = 0u;
    for (int level = 0; level < 4; ++level) {
      const int pshift = level == 0 ? 31 : level == 1 ? 23 : level == 2 ? 15 : 7;
      const int dshift = level == 0 ? 23 : level == 1 ? 15 : level == 2 ? 7 : 0;
      const uint32_t dmask = level == 3 ? 0x7Fu : 0xFFu;
      const uint32_t prefix = level == 0 ? 0u : sh.prefix;
      const uint32_t listed = sh.list_n;
      if (level > 0 && listed <= static_cast<uint32_t>(kList)) {
        // the first level listed every token at or above the floor
        for (int l = tid; l < static_cast<int>(listed); l += kThreads) {
          const uint32_t bits = __float_as_uint(e[sh.list[l]]);
          if ((bits >> pshift) == prefix) {
            const uint32_t sig = significand(bits);
            const uint32_t d = (bits >> dshift) & dmask;
            atomicAdd(&sh.hist[d].x, sig & 0xFFFu);
            atomicAdd(&sh.hist[d].y, sig >> 12);
          }
        }
      } else {
        for (int i0 = tid; i0 < n; i0 += 8 * kThreads) {
          float v[8];
#pragma unroll
          for (int u = 0; u < 8; ++u) v[u] = i0 + u * kThreads < n ? e[i0 + u * kThreads] : 0.f;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const uint32_t bits = __float_as_uint(v[u]);
            if (v[u] >= floor_e && v[u] > 0.f && (bits >> pshift) == prefix) {
              const uint32_t sig = significand(bits);
              const uint32_t d = (bits >> dshift) & dmask;
              atomicAdd(&sh.hist[d].x, sig & 0xFFFu);
              atomicAdd(&sh.hist[d].y, sig >> 12);
              if (level == 0) {
                const uint32_t slot = atomicAdd(&sh.list_n, 1u);
                if (slot < static_cast<uint32_t>(kList)) sh.list[slot] = i0 + u * kThreads;
              }
            }
          }
        }
      }
      const int nb = level == 3 ? 128 : 256;
      __syncthreads();
      {
        // Push this CTA's nonzero bins into every CTA's totals (integer adds: the order does not matter), so after
        // the barrier each CTA reads its own SMEM. Each bin's C ranks are split over kThreads / nb threads.
        constexpr int kSplit = kThreads / 256;
        const int t = tid % 256, part = tid / 256;
        const uint2 h = t < nb ? sh.hist[t] : make_uint2(0u, 0u);
        if (h.x | h.y) {
#pragma unroll
          for (int r = part; r < C; r += kSplit) {
            uint2* dst = cluster.map_shared_rank(&sh.tot[level & 1][t], r);
            atomicAdd(&dst->x, h.x);
            atomicAdd(&dst->y, h.y);
          }
        }
        __syncthreads();
        // the local bins again empty for the next level
        if (tid < 256) sh.hist[tid] = make_uint2(0u, 0u);
      }
      PROF(16 + level);
      cluster.sync();
      PROF(9 + 2 * level);
      for (int t = tid; t < nb; t += kThreads) {
        const uint2 h = sh.tot[level & 1][t];
        const unsigned long long tot =
            static_cast<unsigned long long>(h.x) + (static_cast<unsigned long long>(h.y) << 12);
        const int ex = level == 0 ? t : static_cast<int>(binade);
        sh.massd[t] = ldexpf(static_cast<float>(tot), max(ex, 1) - 150);
        // read: empty again before any peer adds level + 2 into it (behind the next level's barrier)
        sh.tot[level & 1][t] = make_uint2(0u, 0u);
      }
      __syncthreads();
      if (tid < 32) {
        if (level == 3) {
          select_bin<128>(sh, 7);
        } else {
          select_bin<256>(sh, 8);
        }
      }
      __syncthreads();
      if (level == 0) binade = sh.prefix;
      PROF(8 + 2 * level);
    }
    thr = __uint_as_float(sh.prefix);
    sk = static_cast<float>(sh.sk);
  }
  PROF(3);

  RowOut* ro = p.rows_out + row;
  if (draft_row) {
    // The next draft token's e (its owner CTA), then the candidates claimed out of the race; the claim of the
    // draft token itself records its q. Three passes, each over the CTA's own candidates: read e, claim (the
    // lowest index of a repeated id wins: atomicMax of kClaim - k), record.
    const int64_t x = p.tokens[b * p.tok_sb + j + 1];
    const int64_t* idrow = p.ids + b * p.ids_sb + j * p.ids_sj;
    const float* qrow = p.q + b * p.q_sb + j * p.q_sj;
    if (tid == 0) {
      if (x >= lo && x < lo + n) {
        const float ev = e[x - lo];
        ro->ex = ev >= thr ? ev : 0.f;
        ro->qx = 0.f;
      } else if (rank == 0 && (x < 0 || x >= p.vocab)) {
        ro->ex = 0.f;
        ro->qx = 0.f;
      }
    }
    float4* ce = reinterpret_cast<float4*>(p.cand_e) + static_cast<int64_t>(row) * K;
    constexpr int kPer = 8;  // candidates per thread held in registers (K <= kPer * kThreads)
    int64_t cs[kPer];
    float ev[kPer];
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int k = tid + u * kThreads;
      cs[u] = k < K ? idrow[k] : -2;
      ev[u] = cs[u] >= lo && cs[u] < lo + n ? e[cs[u] - lo] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int k = tid + u * kThreads;
      if (cs[u] >= lo && cs[u] < lo + n) atomicMax(reinterpret_cast<uint32_t*>(e + (cs[u] - lo)), kClaim - k);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int k = tid + u * kThreads;
      const int64_t c = cs[u];
      if (c >= lo && c < lo + n) {
        float4 rec = make_float4(-1.f, 0.f, 0.f, 0.f);
        if (reinterpret_cast<const uint32_t*>(e)[c - lo] == kClaim - k) {
          float qk = qrow[k];
          qk = (qk >= 0.f && qk <= 1.f) ? qk : 0.f;
          rec = make_float4(
              ev[u] >= thr ? ev[u] : 0.f,
              exp1(philox(make_uint4(static_cast<uint32_t>(c), static_cast<uint32_t>(row), offset, kRaceTag), key).x),
              qk, __int_as_float(static_cast<int>(c)));
          if (c == x) ro->qx = qrow[k];
        }
        ce[k] = rec;
      } else if (rank == 0 && c != -2 && (c < 0 || c >= p.vocab)) {
        ce[k] = make_float4(-1.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
  }
  PROF(4);

  // The race over the set's unclaimed tokens (claimed words are NaN) and their mass: the CTA's slice in thread
  // order, so the partial sums (and the winner, ties to the lower token) do not depend on scheduling.
  float best = INFINITY;
  int arg = INT_MAX;
  float nc = 0.f;
  for (int i0 = tid; i0 < n; i0 += 4 * kThreads) {
    float evs[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) evs[u] = i0 + u * kThreads < n ? e[i0 + u * kThreads] : 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float v = evs[u];
      if (v >= thr && v > 0.f) {
        const uint32_t t = static_cast<uint32_t>(lo + i0 + u * kThreads);
        const float r = __fdividef(exp1(philox(make_uint4(t, static_cast<uint32_t>(row), offset, kRaceTag), key).x), v);
        if (r < best || (r == best && static_cast<int>(t) < arg)) {
          best = r;
          arg = static_cast<int>(t);
        }
        nc += v;
      }
    }
  }
  nc = block_sum(nc, sh);
  block_argmin(best, arg, sh);
  if (tid == 0) {
    sh.part_nc = nc;
    sh.part_min = best;
    sh.part_arg = arg;
  }
  cluster.sync();
  if (rank == 0 && tid < 32) {
    float nct = tid < C ? *cluster.map_shared_rank(&sh.part_nc, tid) : 0.f;
    float bt = tid < C ? *cluster.map_shared_rank(&sh.part_min, tid) : INFINITY;
    int at = tid < C ? *cluster.map_shared_rank(&sh.part_arg, tid) : INT_MAX;
    nct = warp_sum(nct);
    warp_argmin(bt, at);
    if (tid == 0) {
      ro->sk = sk;
      ro->nc = nct;
      ro->rmin = bt;
      ro->rarg = at;
      ro->thr = thr;
    }
  }
  PROF(5);
  // Every CTA's records out before it arrives; no CTA leaves while a peer may read its SMEM.
  __threadfence();
  cluster.sync();
  if (tid == 0) {
    const uint32_t arrived = atomicAdd(&p.counters[2 + b], 1u);
    sh.last = arrived == static_cast<uint32_t>(C * p.q_width - 1);
  }
  __syncthreads();
  PROF(20);
  if (!sh.last) return;
  __threadfence();
#if K31_TOPP_PROFILE
  if (p.prof != nullptr && threadIdx.x == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));
    atomicMax(p.prof + 6, t_);
  }
#endif
  decide<C>(p, sh, b, offset);
#if K31_TOPP_PROFILE
  if (p.prof != nullptr && threadIdx.x == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));
    atomicMax(p.prof + 7, t_);
  }
#endif
}

inline bool is_type(const tvm::ffi::TensorView& t, DLDataTypeCode code, int bits) {
  return t.dtype().code == code && t.dtype().bits == bits && t.dtype().lanes == 1;
}

struct Binding {
  // logits [rows, >= vocab] FP32 (unit column stride); temps [bs] FP32; top_ps [bs] FP32 or empty (keep all);
  // tokens [bs, Q] int64; ids / q [bs, Q - 1, K] int64 / FP32 (unit last stride); accept_len [bs] int32;
  // bonus [bs] int64; out_tokens [bs, Q] int64 and commit_lens [bs] int32, or empty (not written); rows_out
  // [>= rows, 8] int32; cand_e [>= rows * K] FP32; counters [>= 2 + bs] int32 (zeroed once; the kernel leaves them
  // reset); smem: the dynamic SMEM to request per CTA (at least what the slice needs).
  static void run(const tvm::ffi::TensorView logits, const tvm::ffi::TensorView temps,
                  const tvm::ffi::TensorView top_ps, const tvm::ffi::TensorView tokens, const tvm::ffi::TensorView ids,
                  const tvm::ffi::TensorView q, const tvm::ffi::TensorView accept_len,
                  const tvm::ffi::TensorView bonus, const tvm::ffi::TensorView out_tokens,
                  const tvm::ffi::TensorView commit_lens, const tvm::ffi::TensorView rows_out,
                  const tvm::ffi::TensorView cand_e, const tvm::ffi::TensorView counters, const int64_t vocab,
                  const int64_t seed, const int64_t block_verification, const int64_t cluster, const int64_t smem,
                  const tvm::ffi::TensorView prof) {
    using namespace sglang::host;
    RuntimeCheck(is_type(logits, kDLFloat, 32) && logits.dim() == 2 && logits.stride(1) == 1, "logits [rows, V] FP32");
    RuntimeCheck(tokens.dim() == 2 && is_type(tokens, kDLInt, 64) && tokens.stride(1) == 1, "tokens [bs, Q] int64");
    const int64_t bs = tokens.size(0), Q = tokens.size(1), rows = bs * Q;
    RuntimeCheck(Q >= 2 && Q <= kMaxQ, "block width 2..32");
    RuntimeCheck(logits.size(0) == rows && logits.size(1) >= vocab && vocab > 0, "logits rows = bs * Q, >= vocab cols");
    RuntimeCheck(ids.dim() == 3 && is_type(ids, kDLInt, 64) && ids.size(0) == bs && ids.size(1) == Q - 1 &&
                     ids.stride(2) == 1,
                 "candidate ids [bs, Q - 1, K] int64");
    const int64_t K = ids.size(2);
    RuntimeCheck(K >= 1, "at least one candidate");
    RuntimeCheck(q.dim() == 3 && is_type(q, kDLFloat, 32) && q.size(0) == bs && q.size(1) == Q - 1 && q.size(2) == K &&
                     q.stride(2) == 1,
                 "q [bs, Q - 1, K] FP32");
    RuntimeCheck(temps.dim() == 1 && is_type(temps, kDLFloat, 32) && temps.size(0) >= bs && temps.stride(0) == 1,
                 "temperatures [bs] FP32");
    const bool has_top_p = top_ps.numel() > 0;
    RuntimeCheck(!has_top_p || (top_ps.dim() == 1 && is_type(top_ps, kDLFloat, 32) && top_ps.size(0) >= bs &&
                                top_ps.stride(0) == 1),
                 "top_ps [bs] FP32 or empty");
    RuntimeCheck(is_type(accept_len, kDLInt, 32) && accept_len.numel() >= bs, "accept_len [bs] int32");
    RuntimeCheck(is_type(bonus, kDLInt, 64) && bonus.numel() >= bs, "bonus [bs] int64");
    const bool fused_commit = out_tokens.numel() > 0;
    RuntimeCheck(!fused_commit || (is_type(out_tokens, kDLInt, 64) && out_tokens.numel() >= rows &&
                                   is_type(commit_lens, kDLInt, 32) && commit_lens.numel() >= bs),
                 "out_tokens [bs, Q] int64 with commit_lens [bs] int32, or both empty");
    RuntimeCheck(is_type(rows_out, kDLInt, 32) && rows_out.numel() >= rows * 8, "rows_out [rows, 8] int32");
    RuntimeCheck(K <= 8 * kThreads, "at most 4096 candidates");
    RuntimeCheck(is_type(cand_e, kDLFloat, 32) && cand_e.numel() >= rows * K * 4, "cand_e [rows * K * 4] FP32");
    RuntimeCheck(is_type(counters, kDLInt, 32) && counters.numel() >= 2 + bs, "counters [2 + bs] int32");
    RuntimeCheck(cluster == 8 || cluster == 16, "cluster 8 or 16");
    const int64_t slice = ((vocab + cluster - 1) / cluster + 3) / 4 * 4;
    size_t bytes = sizeof(Shared) + static_cast<size_t>(slice) * sizeof(float);
    RuntimeCheck(bytes <= 227 * 1024, "vocab slice exceeds SMEM; use a larger cluster");
    if (static_cast<size_t>(smem) > bytes) bytes = static_cast<size_t>(smem);
    RuntimeCheck(bytes <= 227 * 1024, "requested SMEM exceeds 227 KB");
    const auto* lp = static_cast<const float*>(logits.data_ptr());
    Params p{};
    p.logits = lp;
    p.ld = logits.stride(0);
    p.vocab = static_cast<int>(vocab);
    p.slice = static_cast<int>(slice);
    p.q_width = static_cast<int>(Q);
    p.k = static_cast<int>(K);
    p.bs = static_cast<int>(bs);
    p.block_verification = block_verification != 0;
    p.vec4 = (reinterpret_cast<uintptr_t>(lp) % 16 == 0) && (p.ld % 4 == 0);
    p.temps = static_cast<const float*>(temps.data_ptr());
    p.top_ps = has_top_p ? static_cast<const float*>(top_ps.data_ptr()) : nullptr;
    p.tokens = static_cast<const int64_t*>(tokens.data_ptr());
    p.tok_sb = tokens.stride(0);
    p.ids = static_cast<const int64_t*>(ids.data_ptr());
    p.ids_sb = ids.stride(0);
    p.ids_sj = ids.stride(1);
    p.q = static_cast<const float*>(q.data_ptr());
    p.q_sb = q.stride(0);
    p.q_sj = q.stride(1);
    p.accept_len = static_cast<int32_t*>(accept_len.data_ptr());
    p.bonus = static_cast<int64_t*>(bonus.data_ptr());
    p.out_tokens = fused_commit ? static_cast<int64_t*>(out_tokens.data_ptr()) : nullptr;
    p.commit_lens = fused_commit ? static_cast<int32_t*>(commit_lens.data_ptr()) : nullptr;
    p.rows_out = static_cast<RowOut*>(rows_out.data_ptr());
    p.cand_e = static_cast<float*>(cand_e.data_ptr());
    p.counters = static_cast<uint32_t*>(counters.data_ptr());
    p.seed = static_cast<uint64_t>(seed);
    p.prof = prof.numel() >= 24 ? static_cast<unsigned long long*>(prof.data_ptr()) : nullptr;
    const dim3 grid(static_cast<unsigned>(rows * cluster));
    if (cluster == 8) {
      launch<8>(p, grid, bytes, logits.device());
    } else {
      launch<16>(p, grid, bytes, logits.device());
    }
  }

  template <int C>
  static void configure(size_t bytes) {
    using namespace sglang::host;
    auto kernel = &topp_accept_kernel<C>;
    static size_t configured = 0;
    if (configured < bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      if (C > 8) CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      configured = bytes;
    }
  }

  template <int C>
  static void launch(const Params& p, dim3 grid, size_t bytes, DLDevice device) {
    using namespace sglang::host;
    configure<C>(bytes);
    LaunchKernel(grid, kThreads, device, bytes).config({.cluster_dim = dim3(C, 1, 1)})(kernel_of<C>(), p);
  }

  template <int C>
  static auto kernel_of() {
    return &topp_accept_kernel<C>;
  }

  // How many clusters of `cluster` CTAs with `smem` bytes of dynamic SMEM each the device holds at once (0: that
  // cluster size cannot launch). Host only; called once at build.
  static int64_t max_clusters(const int64_t cluster, const int64_t smem) {
    using namespace sglang::host;
    RuntimeCheck(cluster == 8 || cluster == 16, "cluster 8 or 16");
    const size_t bytes = static_cast<size_t>(smem);
    cudaLaunchConfig_t config{};
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = static_cast<unsigned>(cluster);
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    config.gridDim = dim3(static_cast<unsigned>(cluster), 1, 1);
    config.blockDim = dim3(kThreads, 1, 1);
    config.dynamicSmemBytes = bytes;
    config.attrs = &attr;
    config.numAttrs = 1;
    int clusters = 0;
    cudaError_t err;
    if (cluster == 8) {
      configure<8>(bytes);
      err = cudaOccupancyMaxActiveClusters(&clusters, kernel_of<8>(), &config);
    } else {
      configure<16>(bytes);
      err = cudaOccupancyMaxActiveClusters(&clusters, kernel_of<16>(), &config);
    }
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    return clusters;
  }

  // The dynamic SMEM a launch of `cluster` CTAs needs for a `vocab`-token row (before any requested floor).
  static int64_t smem_bytes(const int64_t vocab, const int64_t cluster) {
    const int64_t slice = ((vocab + cluster - 1) / cluster + 3) / 4 * 4;
    return static_cast<int64_t>(sizeof(Shared)) + slice * static_cast<int64_t>(sizeof(float));
  }
};

}  // namespace k31_topp_accept(_prof)
'''
