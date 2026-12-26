// DeepSeek-V4 TP router K2: decode moe sort + sorted/swizzled a1_scale placement + moe_buf zeroing, M <= 292.
// Bit-identical replacement of route_lane._route_k2 (HAS_PAD=False, BM=32, TOPK=6, 1 shared slot, NE=385).
//
// grid = G_SORT (= 28 / YPW * PARTS) sort WGs + G_ZERO zero WGs, NT threads each. Sort WG g owns the e8m0 8-group
// chunks y8 in [yc*YPW, (yc+1)*YPW), yc = g % (28 / YPW), of every scale row for its PART of the row pairs, and only
// stages comp[:, 8*y8 : 8*y8+8]. Every sort WG redundantly builds the routing table in LDS (P = M*7 <= 2044 pairs);
// every phase is a short dependent chain (the kernel is latency bound: ~8 cycles per dependent VALU op, ~70 per LDS
// round trip):
//   phase 1  per-expert token bitmaps (LDS atomicOr) + counts (shared expert: count M preset, rank = token)
//   phase 2  wave 0: exclusive DPP scans of the 32-padded block counts and of the row pairs per expert
//   phase 3  item (expert, k < 32): sorted_expert_ids of block k + block-tail pad rows ((7 << 24) | M, 0.0)
//            per pair: stable rank = #tokens < t routed to e (bitmap prefix popcount) -> dest row; sorted_ids /
//            sorted_weights (pairs p % G_SORT == g); row-pair table: the pair at tile row j < 16 is the low row of
//            row pair rpo[e] + 16*(rank/32) + j, the pair at row j >= 16 the high row of pair ... + j - 16.
//   phase 4  per row pair (this WG's part), per y8 chunk, q < 4: one dword [row j grp 8y8+q, row j+16 grp 8y8+q,
//            row j grp 8y8+4+q, row j+16 grp 8y8+4+q] (rows of weight-0 pairs and pad rows -> 0; pad rows are
//            undefined in the contract); consecutive lanes = consecutive row pairs of a tile = contiguous dwords.
//   zero WGs: moe_buf = 0 (16 B stores).
// A duplicate (token, expert) among the routed slots (never produced by top-k / hash routing) is detected in phase 1
// and switches every WG to a brute-force stable rank, so the result stays exact.
#include <hip/hip_runtime.h>
#include <stdint.h>


#define TOPK 6
#define WIDTH 7
#define NE 385
#define BM 32
#define NGRP 224              // e8m0 groups per row (7168 / 32) == SCALEN_PAD
#define CHUNKS (NGRP / 8)     // 28 8-group chunks per row
#define MAXM 292
#define NW ((MAXM + 31) / 32) // bitmap words per expert (10)
#define MAXP (MAXM * WIDTH)   // 2044
#define MAXRP (MAXP + 16)
#define NOPAIR 0xFFFFu
#define ZFLAG 0x8000u         // row-pair entry: weight-0 pair (scale row -> 0)

__device__ __forceinline__ int wave_incl_scan(int x) {
  x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, false);  // row_shr:1
  x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, false);  // row_shr:2
  x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, false);  // row_shr:4
  x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, false);  // row_shr:8
  x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xa, 0xf, false);  // row_bcast:15
  x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xc, 0xf, false);  // row_bcast:31
  return x;
}

template <int NT, int YPW, int PARTS>
__device__ __forceinline__ void k2_body(const int* __restrict__ ids, const float* __restrict__ w,
                                        const uint8_t* __restrict__ comp, int* __restrict__ sorted_ids,
                                        float* __restrict__ sorted_w, int* __restrict__ sorted_eid,
                                        int* __restrict__ nvalid, uint8_t* __restrict__ scale, int M) {
  constexpr int NYC = CHUNKS / YPW;
  constexpr int GS = NYC * PARTS;
  __shared__ uint32_t s_mask[NE * NW];
  __shared__ int s_cnt[512];
  __shared__ int s_bb[512];
  __shared__ int s_rpo[512];
  __shared__ int16_t s_ids[MAXP];
  __shared__ float s_w[MAXP];
  __shared__ uint32_t s_rp0[MAXRP];     // low row: dest << 16 | pair (| ZFLAG)
  __shared__ uint16_t s_rp1[MAXRP];     // high row: pair (| ZFLAG) or NOPAIR
  __shared__ int s_misc[4];             // 0: dup flag, 1: row pairs
  __shared__ uint2 s_comp[MAXM * YPW];

  const int tid = threadIdx.x;
  const int g = blockIdx.x;
  const int part = g / NYC;
  const int y0 = (g - part * NYC) * YPW;
  const int P = M * WIDTH;
  // ---- phase 0: stage ids / w / this WG's comp chunks (all global loads issued before the first wait)
  {
    constexpr int CPT = (MAXM * YPW + NT - 1) / NT;
    constexpr int PPT = (MAXP + NT - 1) / NT;
    const int nc = M * YPW;
    uint2 cv[CPT];
    int iv[PPT];
    float wv[PPT];
    const uint2* comp8 = reinterpret_cast<const uint2*>(comp);
#pragma unroll
    for (int k = 0; k < PPT; ++k) {
      const int p = tid + k * NT;
      iv[k] = p < P ? ids[p] : 0;
      wv[k] = p < P ? w[p] : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
      const int i = tid + k * NT;
      const int t = i / YPW;
      cv[k] = i < nc ? comp8[t * CHUNKS + y0 + (i - t * YPW)] : make_uint2(0u, 0u);
    }
    for (int i = tid; i < NE * NW; i += NT) s_mask[i] = 0u;
    for (int i = tid; i < 512; i += NT) s_cnt[i] = (i == NE - 1) ? M : 0;
    for (int i = tid; i < MAXRP; i += NT) s_rp1[i] = NOPAIR;
    if (tid == 0) s_misc[0] = 0;
#pragma unroll
    for (int k = 0; k < PPT; ++k) {
      const int p = tid + k * NT;
      if (p < P) {
        s_ids[p] = (int16_t)iv[k];
        s_w[p] = wv[k];
      }
    }
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
      const int i = tid + k * NT;
      if (i < nc) s_comp[i] = cv[k];
    }
  }
  __syncthreads();
  // ---- phase 1: token bitmaps per routed expert + counts
  {
    int dup = 0;
    for (int p = tid; p < P; p += NT) {
      const int t = p / WIDTH;
      if (p - t * WIDTH < TOPK) {
        const int e = s_ids[p];
        const uint32_t bit = 1u << (t & 31);
        const uint32_t old = atomicOr(&s_mask[e * NW + (t >> 5)], bit);
        dup |= (old & bit) != 0u;
        atomicAdd(&s_cnt[e], 1);
      }
    }
    if (dup) s_misc[0] = 1;
  }
  __syncthreads();
  // ---- phase 2: blocks / row pairs per expert -> exclusive scans (wave 0, 7 experts per lane)
  if (tid < 64) {
    int cn[7];
#pragma unroll
    for (int k = 0; k < 7; ++k) cn[k] = s_cnt[tid * 7 + k];   // 0 for e >= NE
    int c[7], d[7];
    int loc = 0, locr = 0;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      const int cnt = cn[k];
      const int rm = cnt & (BM - 1);
      c[k] = (cnt + BM - 1) >> 5;
      d[k] = (cnt >> 5) * 16 + (rm < 16 ? rm : 16);   // row pairs (rows j < 16 that are valid)
      loc += c[k];
      locr += d[k];
    }
    const int inc = wave_incl_scan(loc);
    const int incr = wave_incl_scan(locr);
    int run = inc - loc, runr = incr - locr;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      s_bb[tid * 7 + k] = run;
      s_rpo[tid * 7 + k] = runr;
      run += c[k];
      runr += d[k];
    }
    if (tid == 63) {
      s_misc[1] = incr;
      if (g == 0) {
        nvalid[0] = inc * BM;
        nvalid[1] = M;
      }
    }
  }
  __syncthreads();
  const int any_dup = s_misc[0];
  // ---- phase 3a: sorted_expert_ids + block-tail pad rows, item (expert e, k < 32)
  {
    const int pad_val = (WIDTH << 24) | M;
    for (int i = g * NT + tid; i < NE * BM; i += GS * NT) {
      const int e = i >> 5;
      const int k = i & (BM - 1);
      const int cnt = s_cnt[e];
      const int bb = s_bb[e];
      const int nb = (cnt + BM - 1) >> 5;
      const int rm = cnt & (BM - 1);
      if (k < nb) sorted_eid[bb + k] = e;
      if (rm && k >= rm) {
        const int r = (bb + nb - 1) * BM + k;
        sorted_ids[r] = pad_val;
        sorted_w[r] = 0.0f;
      }
    }
  }
  // ---- phase 3b: per pair: stable rank -> dest -> sorted_ids / weights; row-pair table
  for (int p = tid; p < P; p += NT) {
    const int t = p / WIDTH;
    const int l = p - t * WIDTH;
    const int e = s_ids[p];
    const float wp = s_w[p];
    const int bb = s_bb[e];
    const int rpo = s_rpo[e];
    int rank;
    if (l >= TOPK) {
      rank = t;
    } else if (!any_dup) {
      const uint32_t* mk = &s_mask[e * NW];
      const int wt = t >> 5;
      rank = __popc(mk[wt] & ((1u << (t & 31)) - 1u));
      if (wt) {
        uint32_t v[NW];
#pragma unroll
        for (int q = 0; q < NW; ++q) v[q] = mk[q];
#pragma unroll
        for (int q = 0; q < NW; ++q) rank += q < wt ? __popc(v[q]) : 0;
      }
    } else {
      rank = 0;
      for (int q = 0; q < p; ++q) {
        const int tq = q / WIDTH;
        rank += (q - tq * WIDTH) < TOPK && s_ids[q] == e;
      }
    }
    const int dest = bb * BM + rank;
    if (p % GS == g) {
      sorted_ids[dest] = (l << 24) | t;
      sorted_w[dest] = wp;
    }
    const int j = rank & (BM - 1);
    const uint32_t pz = (uint32_t)p | (wp == 0.0f ? ZFLAG : 0u);
    const int idx = rpo + (rank >> 5) * 16 + (j & 15);
    if (j < 16)
      s_rp0[idx] = ((uint32_t)dest << 16) | pz;
    else
      s_rp1[idx] = (uint16_t)pz;
  }
  __syncthreads();
  // ---- phase 4: scale dwords of this WG's chunks for its part of the row pairs
  {
    const int nrp = s_misc[1];
    const int i0 = (nrp * part) / PARTS;
    const int i1 = (nrp * (part + 1)) / PARTS;
    for (int i = i0 + tid; i < i1; i += NT) {
      const uint32_t e0 = s_rp0[i];
      const uint32_t e1 = s_rp1[i];
      const int r0 = (int)(e0 >> 16);
      const bool z0 = (e0 & ZFLAG) != 0u;
      const bool z1 = (e1 & ZFLAG) != 0u;    // also NOPAIR
      const int t0 = (int)(e0 & 0x7FFFu) / WIDTH;
      const int t1 = z1 ? 0 : (int)e1 / WIDTH;
      uint32_t* dst =
          reinterpret_cast<uint32_t*>(scale + (size_t)(r0 >> 5) * (NGRP * 32) + y0 * 256 + (r0 & 15) * 4);
#pragma unroll
      for (int yl = 0; yl < YPW; ++yl) {
        const uint2 a = z0 ? make_uint2(0u, 0u) : s_comp[t0 * YPW + yl];
        const uint2 c = z1 ? make_uint2(0u, 0u) : s_comp[t1 * YPW + yl];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          // dword q = a[q] | c[q] << 8 | a[q+4] << 16 | c[q+4] << 24
          const uint32_t lo = __builtin_amdgcn_perm(c.x, a.x, 0x0c0c0400u | ((4 + q) << 8) | q);
          const uint32_t hi = __builtin_amdgcn_perm(c.y, a.y, 0x0c0c0400u | ((4 + q) << 8) | q);
          dst[yl * 64 + q * 16] = lo | (hi << 16);
        }
      }
    }
  }
}

template <int NT>
__device__ __forceinline__ void zero_body(uint4* __restrict__ buf, int n16, int wg, int nwg) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int i = wg * NT + threadIdx.x; i < n16; i += nwg * NT) buf[i] = z;
}

#define DEF_K2(NT, YPW, PARTS)                                                                                  \
  extern "C" __global__ void __launch_bounds__(NT) hip_route_k2_##NT##_##YPW##_##PARTS(                         \
      const int* __restrict__ ids, const float* __restrict__ w, const uint8_t* __restrict__ comp,               \
      int* __restrict__ sorted_ids, float* __restrict__ sorted_w, int* __restrict__ sorted_eid,                 \
      int* __restrict__ nvalid, uint8_t* __restrict__ scale, uint4* __restrict__ moe_buf, int M, int n16) {     \
    constexpr int GS = (CHUNKS / YPW) * PARTS;                                                                  \
    if ((int)blockIdx.x >= GS) {                                                                                \
      zero_body<NT>(moe_buf, n16, blockIdx.x - GS, gridDim.x - GS);                                            \
      return;                                                                                                   \
    }                                                                                                           \
    k2_body<NT, YPW, PARTS>(ids, w, comp, sorted_ids, sorted_w, sorted_eid, nvalid, scale, M);                 \
  }

DEF_K2(1024, 1, 4)
DEF_K2(1024, 1, 8)
