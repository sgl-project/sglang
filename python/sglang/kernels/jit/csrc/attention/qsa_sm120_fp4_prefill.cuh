// Qwen4 QSA SM120 In-Place FP4-Pool Tile-Union Sparse Prefill Kernels.
//
// Algorithmic & architectural lineage:
//   - Two-limb shared-scale NVFP4 query decomposition (ZenMargin: wrencanfly/ZenMargin)
//     for native SM120 block-scaled mma.sync.m16n8k64.kind::mxf4nvf4 QK^T.
//   - Rounded-P FP8 softmax denominator normalization (ZenAttention: wrencanfly/ZenAttention)
//     with SM120 full-rate mma.sync.m16n8k32.f16.e4m3.e4m3.f16 PV (optional FP8-PV mode)
//     plus Exact-V FP16 PV mode (~0.3% lossless relative L2 error).
//   - Tile-union 4-token block deduplication over G=8 query rows (following SGLang PR #55526),
//     implemented end-to-end in CUDA with split-K merge and in-place FP4 per-row fallback.
//
// Self-contained CUDA header: requires only standard CUDA FP4/FP8/FP16/BF16 headers.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang {
namespace qsa_sm120_fp4 {

constexpr int kHD = 256;
constexpr int kHQ = 16;
constexpr int kHKV = 2;
constexpr int kGRP = 8;
constexpr int kG = 8;
constexpr int kBLK = 4;
constexpr int kKVRow = 144;         // 128 B FP4 codes + 16 B UE4M3 scales (9 * 16 B -> 0-conflict ldmatrix)
constexpr int kVBStrideFP16 = 264;  // 256 + 8 halves = 528 B (0-conflict ldmatrix.trans)
constexpr int kWideOverlapInv = 7;

// ---------------------------------------------------------------------------
// Low-level SM120 PTX primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void
mma_fp4(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, float (&d)[4]) {
  const uint16_t zero = 0;
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
      ".f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(zero), "h"(zero), "r"(sb));
}

__device__ __forceinline__ void mma_e4m3_f16acc(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t (&d)[2]) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_f16acc(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t (&d)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float e2m1_val(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const float mf = static_cast<float>(m);
  const float mag = m < 4 ? mf * 0.5f : (m < 6 ? mf - 2.0f : mf * 2.0f - 8.0f);
  return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t two_bytes) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_bytes));
  return out;
}

__device__ __forceinline__ uint16_t f16x2_to_e4m3x2(uint32_t h2) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
  return out;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t out;
  asm("{\n\t.reg .b8 t;\n\tcvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\tcvt.u32.u8 %0, t;\n\t}"
      : "=r"(out)
      : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t word, uint32_t (&h)[4]) {
  asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
      : "r"(word));
}

__device__ __forceinline__ uint32_t transpose4x4_u8(uint32_t x, int t) {
  const uint32_t p = __shfl_xor_sync(0xffffffffu, x, 1);
  const uint32_t s1 = (t & 1) ? __byte_perm(p, x, 0x7362u) : __byte_perm(x, p, 0x5140u);
  const uint32_t q = __shfl_xor_sync(0xffffffffu, s1, 2);
  return (t & 2) ? __byte_perm(q, s1, 0x7632u) : __byte_perm(s1, q, 0x5410u);
}

// ---------------------------------------------------------------------------
// Ragged batch locator helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void
locate_tile(const int32_t* __restrict__ cu_q, int n_req, int tile, int& out_b, int& out_toff) {
  int toff = 0;
  for (int b = 0; b < n_req; ++b) {
    const int ql = cu_q[b + 1] - cu_q[b];
    const int nt = (ql + kG - 1) / kG;
    if (tile < toff + nt) {
      out_b = b;
      out_toff = toff;
      return;
    }
    toff += nt;
  }
  out_b = n_req - 1;
  out_toff = toff;
}

__device__ __forceinline__ void
locate_row(const int32_t* __restrict__ cu_q, int n_req, int row, int& out_b, int& out_toff) {
  int toff = 0;
  for (int b = 0; b < n_req; ++b) {
    const int s = cu_q[b];
    const int e = cu_q[b + 1];
    if (row < e) {
      out_b = b;
      out_toff = toff;
      return;
    }
    toff += (e - s + kG - 1) / kG;
  }
  out_b = n_req - 1;
  out_toff = toff;
}

// ---------------------------------------------------------------------------
// 1. CUDA Tile-Union Builder: wide -> scatter -> compact
// ---------------------------------------------------------------------------

__global__ void qsa_wide_kernel(
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ cu_q,
    int32_t* __restrict__ tinfo,
    int32_t* __restrict__ counter,
    int n_req,
    int topk) {
  const int tile = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31
  int b = 0, toff = 0;
  locate_tile(cu_q, n_req, tile, b, toff);
  const int q0 = cu_q[b];
  const int q_len = cu_q[b + 1] - q0;
  const int j0 = (tile - toff) * kG;
  if (lane == 0) {
    tinfo[2 * tile] = b;
    tinfo[2 * tile + 1] = j0;
  }
  const int last = min(q_len - j0, kG) - 1;
  const int pr = lane >> 4;  // 0 or 1
  const int s = lane & 15;
  const int ra = q0 + j0 + min(4 * pr, last);
  const int rb = q0 + j0 + min(4 * pr + 1, last);
  const int stride_s = max(1, topk / 16);
  const int off_s = s * stride_s;
  const int32_t sa = (off_s < topk) ? idx[static_cast<int64_t>(ra) * topk + off_s] : -1;
  const bool sva = (sa >= 0);
  const int32_t ba = sva ? (sa >> 2) : -7;

  const uint32_t hmask = pr ? 0xffff0000u : 0x0000ffffu;
  const int base_lane = pr * 16;
  const int32_t* rb_ptr = idx + static_cast<int64_t>(rb) * topk;
  bool found = false;
  for (int c0 = 0; c0 < topk; c0 += 64) {
    const int e_off = c0 + 4 * s;
    const int32_t eb = (e_off < topk) ? rb_ptr[e_off] : -1;
    const int32_t bb = (eb >= 0) ? (eb >> 2) : -9;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int32_t other = __shfl_sync(hmask, bb, base_lane + k);
      if (other == ba) found = true;
    }
  }
  const int hit = __popc(__ballot_sync(0xffffffffu, found && sva));
  const int nval = __popc(__ballot_sync(0xffffffffu, sva));
  if (lane == 0 && hit * kWideOverlapInv < nval) {
    atomicAdd(counter, 1);
  }
}

__global__ void qsa_scatter_kernel(
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    uint32_t* __restrict__ bitmap,
    const int32_t* __restrict__ counter,
    int n_req,
    int n_tiles,
    int nb,
    int topk) {
  if (*counter * 2 >= n_tiles) return;
  const int row = blockIdx.x;
  int b = 0, toff = 0;
  locate_row(cu_q, n_req, row, b, toff);
  const int q0 = cu_q[b];
  const int q_len = cu_q[b + 1] - q0;
  const int j = row - q0;
  const int pos = kv_lens[b] - q_len + j;
  const int tile = toff + (j >> 3);
  const int rbit = (j & 7) * 4;
  uint32_t* bm_row = bitmap + static_cast<int64_t>(tile) * nb;
  const int32_t* irow = idx + static_cast<int64_t>(row) * topk;

  const int n_grp = (topk + 3) >> 2;
  for (int g4 = threadIdx.x; g4 < n_grp; g4 += blockDim.x) {
    const int base = g4 * 4;
    int32_t e0 = irow[base];
    int32_t e1 = (base + 1 < topk) ? irow[base + 1] : -1;
    int32_t e2 = (base + 2 < topk) ? irow[base + 2] : -1;
    int32_t e3 = (base + 3 < topk) ? irow[base + 3] : -1;
    const bool ok0 = (e0 >= 0 && e0 <= pos);
    const bool ok1 = (e1 >= 0 && e1 <= pos);
    const bool ok2 = (e2 >= 0 && e2 <= pos);
    const bool ok3 = (e3 >= 0 && e3 <= pos);
    if (ok0 && ok1 && ok2 && ok3) {
      const int b0 = e0 >> 2;
      if (b0 == (e1 >> 2) && b0 == (e2 >> 2) && b0 == (e3 >> 2)) {
        const uint32_t bits = (1u << (rbit + (e0 & 3))) | (1u << (rbit + (e1 & 3))) | (1u << (rbit + (e2 & 3))) |
                              (1u << (rbit + (e3 & 3)));
        atomicOr(&bm_row[b0], bits);
        continue;
      }
    }
    if (ok0) atomicOr(&bm_row[e0 >> 2], 1u << (rbit + (e0 & 3)));
    if (ok1) atomicOr(&bm_row[e1 >> 2], 1u << (rbit + (e1 & 3)));
    if (ok2) atomicOr(&bm_row[e2 >> 2], 1u << (rbit + (e2 & 3)));
    if (ok3) atomicOr(&bm_row[e3 >> 2], 1u << (rbit + (e3 & 3)));
  }
}

__global__ void qsa_compact_kernel(
    uint32_t* __restrict__ bitmap,
    int32_t* __restrict__ uid,
    int32_t* __restrict__ umask,
    int32_t* __restrict__ ucnt,
    const int32_t* __restrict__ tinfo,
    int32_t* __restrict__ counter,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    int n_tiles,
    int nb,
    int ucap,
    int wide_blocks) {
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int w = tid >> 5;
  const int lane = tid & 31;

  if (*counter * 2 >= n_tiles) {
    if (tid == 0) ucnt[tile] = wide_blocks + 1;
    return;
  }

  const int b = tinfo[2 * tile];
  const int j0 = tinfo[2 * tile + 1];
  const int q0 = cu_q[b];
  const int q_len = cu_q[b + 1] - q0;
  const int kv_len = kv_lens[b];
  const int kv_last = kv_len - 1;
  const int p_last = kv_len - q_len + min(q_len, j0 + kG) - 1;
  const int nb_tile = (p_last >= 0) ? (p_last / 4 + 1) : 0;

  uint32_t* bm_row = bitmap + static_cast<int64_t>(tile) * nb;
  int32_t* uid_row = uid + static_cast<int64_t>(tile) * ucap;
  int32_t* umask_row = umask + static_cast<int64_t>(tile) * ucap;

  __shared__ int warp_cnt[8];
  int total = 0;
  for (int c0 = 0; c0 < nb_tile; c0 += 256) {
    const int idx = c0 + tid;
    const uint32_t word = (idx < nb_tile) ? bm_row[idx] : 0u;
    if (word != 0u) bm_row[idx] = 0u;  // Always re-zero persistent bitmap!
    const uint32_t mask = __ballot_sync(0xffffffffu, word != 0u);
    const int w_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) warp_cnt[w] = __popc(mask);
    __syncthreads();

    int prefix = 0;
    int chunk_tot = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = warp_cnt[k];
      if (k < w) prefix += c;
      chunk_tot += c;
    }
    if (word != 0u) {
      const int pos = total + prefix + w_off;
      if (pos < ucap) {
        const int base = idx * 4;
        const int d = min(max(base + 3 - kv_last, 0), base);
        uid_row[pos] = base - d;
        umask_row[pos] = static_cast<int32_t>(word << d);
      }
    }
    total += chunk_tot;
    __syncthreads();
  }

  if (tid == 0) {
    const bool wide = (total > ucap) || (total > wide_blocks);
    ucnt[tile] = wide ? (wide_blocks + 1) : total;
    if (wide) atomicAdd(counter + 1, 1);
  }
  if (total == 0) {
    const int rows = min(q_len - j0, kG);
    const int elems = rows * kHQ * kHD;
    __nv_bfloat16* o_tile = out + static_cast<int64_t>(q0 + j0) * (kHQ * kHD);
    const __nv_bfloat16 z = __float2bfloat16(0.0f);
    for (int e = tid; e < elems; e += 256) {
      o_tile[e] = z;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Shared Q-packing & QK helpers (ZenMargin two-limb NVFP4 Q)
// ---------------------------------------------------------------------------

struct AttnArgs {
  const __nv_bfloat16* q;
  const uint8_t *kc, *ks, *vc, *vs;
  const int32_t *uid, *umask, *ucnt, *tinfo, *cu_q, *kv_lens, *r2t, *req_idx;
  __nv_bfloat16* out;
  float* part_acc;  // [n_tiles, HKV, nsplit, 64, HD] (unused when nsplit == 1)
  float* part_ml;   // [n_tiles, HKV, nsplit, 64, 2]  (unused when nsplit == 1)
  int r2t_stride, ucap, n_tiles, wide_blocks, nsplit;
  float qk_scale;  // softmax_scale * log2(e)
};

__device__ __forceinline__ void pack_q_cta_128(
    const __nv_bfloat16* __restrict__ q_ptr, uint8_t* __restrict__ smem, int q0, int q_len, int j0, int gk, int tid) {
  uint8_t* qc_s = smem;
  uint8_t* qs_s = smem + 16384;
  float* qg_s = reinterpret_cast<float*>(smem + 18432);
  const int blk = tid & 15;
  const int row_base = tid >> 4;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r_loc = it * 8 + row_base;
    const int tok = j0 + (r_loc >> 3);
    const int head = gk * kGRP + (r_loc & 7);
    if (tok < q_len) {
      const int64_t grow = static_cast<int64_t>(q0 + tok) * kHQ + head;
      float x[16];
      const uint4* src = reinterpret_cast<const uint4*>(q_ptr + grow * kHD + blk * 16);
      const uint4 u0 = src[0], u1 = src[1];
      const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
      }
      float am = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        am = fmaxf(am, fabsf(x[i]));
#pragma unroll
      for (int o = 1; o < 16; o <<= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
      const float g = fmaxf(am * (1.0f / (6.0f * 448.0f)), 1e-30f);
      const float ig = 1.0f / g;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        x[i] *= ig;
#pragma unroll
      for (int limb = 0; limb < 2; ++limb) {
        float bm = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          bm = fmaxf(bm, fabsf(x[i]));
        const __nv_fp8_e4m3 sc8(fminf(bm * (1.0f / 6.0f), 448.0f));
        const float sc = static_cast<float>(sc8);
        const float is = sc > 0.f ? 1.0f / sc : 0.f;
        uint32_t code[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          code[i] = f32x2_to_e2m1x2(x[2 * i] * is, x[2 * i + 1] * is);
        uint8_t* dc = qc_s + r_loc * 256 + limb * 128 + blk * 8;
        *reinterpret_cast<uint2*>(dc) = make_uint2(
            code[0] | (code[1] << 8) | (code[2] << 16) | (code[3] << 24),
            code[4] | (code[5] << 8) | (code[6] << 16) | (code[7] << 24));
        qs_s[r_loc * 32 + limb * 16 + blk] = *reinterpret_cast<const uint8_t*>(&sc8);
        if (limb == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            x[2 * i] -= e2m1_val(code[i] & 15u) * sc;
            x[2 * i + 1] -= e2m1_val(code[i] >> 4) * sc;
          }
        }
      }
      if (blk == 0) qg_s[r_loc] = g;
    } else {
      *reinterpret_cast<uint2*>(qc_s + r_loc * 256 + blk * 8) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(qc_s + r_loc * 256 + 128 + blk * 8) = make_uint2(0u, 0u);
      qs_s[r_loc * 32 + blk] = 0u;
      qs_s[r_loc * 32 + 16 + blk] = 0u;
      if (blk == 0) qg_s[r_loc] = 0.f;
    }
  }
}

__device__ __forceinline__ void load_q_frags(
    const uint8_t* __restrict__ smem,
    int rU,
    int rL,
    int tq,
    uint32_t (&qf)[2][4][4],
    uint32_t (&qsc)[2][4],
    float& sU,
    float& sL,
    float qk_scale) {
  const uint8_t* qc_s = smem;
  const uint8_t* qs_s = smem + 16384;
#pragma unroll
  for (int limb = 0; limb < 2; ++limb)
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint8_t* pu = qc_s + rU * 256 + limb * 128 + kb * 32 + tq * 4;
      const uint8_t* pl = qc_s + rL * 256 + limb * 128 + kb * 32 + tq * 4;
      qf[limb][kb][0] = *reinterpret_cast<const uint32_t*>(pu);
      qf[limb][kb][1] = *reinterpret_cast<const uint32_t*>(pl);
      qf[limb][kb][2] = *reinterpret_cast<const uint32_t*>(pu + 16);
      qf[limb][kb][3] = *reinterpret_cast<const uint32_t*>(pl + 16);
      const uint8_t* su = qs_s + rU * 32 + limb * 16 + kb * 4;
      const uint8_t* sl = qs_s + rL * 32 + limb * 16 + kb * 4;
      qsc[limb][kb] = tq == 0   ? *reinterpret_cast<const uint32_t*>(su)
                      : tq == 1 ? *reinterpret_cast<const uint32_t*>(sl)
                                : 0u;
    }
  const float* qg_s = reinterpret_cast<const float*>(smem + 18432);
  sU = qg_s[rU] * qk_scale;
  sL = qg_s[rL] * qk_scale;
}

template <int N_NT>
__device__ __forceinline__ void qk_ldsm(
    const uint32_t (&qf)[2][4][4],
    const uint32_t (&qsc)[2][4],
    const uint8_t* __restrict__ raw_k_buf,
    const uint32_t* __restrict__ mw,
    int st_blk0,
    int ucnt,
    int shU,
    int shL,
    float sU,
    float sL,
    int lane,
    float (&s)[N_NT][4],
    float& mxU,
    float& mxL) {
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t k_base = smem_u32(raw_k_buf) + (lane & 7) * kKVRow + (lane >> 3) * 16;
#pragma unroll
  for (int nt = 0; nt < N_NT; ++nt) {
    uint32_t kf[4];
    const uint4 cur_sc = *reinterpret_cast<const uint4*>(raw_k_buf + (nt * 8 + g) * kKVRow + 128);
    ldsm_x4(k_base + nt * (8 * kKVRow), kf);
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    mma_fp4(qf[0][0], kf[0], kf[1], qsc[0][0], cur_sc.x, s[nt]);
    mma_fp4(qf[1][0], kf[0], kf[1], qsc[1][0], cur_sc.x, s[nt]);
    mma_fp4(qf[0][1], kf[2], kf[3], qsc[0][1], cur_sc.y, s[nt]);
    mma_fp4(qf[1][1], kf[2], kf[3], qsc[1][1], cur_sc.y, s[nt]);
    ldsm_x4(k_base + nt * (8 * kKVRow) + 64u, kf);
    mma_fp4(qf[0][2], kf[0], kf[1], qsc[0][2], cur_sc.z, s[nt]);
    mma_fp4(qf[1][2], kf[0], kf[1], qsc[1][2], cur_sc.z, s[nt]);
    mma_fp4(qf[0][3], kf[2], kf[3], qsc[0][3], cur_sc.w, s[nt]);
    mma_fp4(qf[1][3], kf[2], kf[3], qsc[1][3], cur_sc.w, s[nt]);

    const int blk = 2 * nt + (tq >> 1);
    const uint32_t wd = (st_blk0 + blk < ucnt) ? mw[blk] : 0u;
    const int bit0 = (tq & 1) * 2;
    s[nt][0] = ((wd >> (shU + bit0)) & 1u) ? s[nt][0] * sU : -INFINITY;
    s[nt][1] = ((wd >> (shU + bit0 + 1)) & 1u) ? s[nt][1] * sU : -INFINITY;
    s[nt][2] = ((wd >> (shL + bit0)) & 1u) ? s[nt][2] * sL : -INFINITY;
    s[nt][3] = ((wd >> (shL + bit0 + 1)) & 1u) ? s[nt][3] * sL : -INFINITY;
    mxU = fmaxf(mxU, fmaxf(s[nt][0], s[nt][1]));
    mxL = fmaxf(mxL, fmaxf(s[nt][2], s[nt][3]));
  }
}

__device__ __forceinline__ void
dequant_v32_fp8_64(const uint8_t* __restrict__ raw_v32, uint8_t* __restrict__ vb_cur, int col16_off, int w, int lane) {
  const int kc = col16_off + (w >> 1);
  const int ch_h = w & 1;
  const int k_in = (lane & 7) | ((lane >> 4) << 3);
  const int sub = (lane >> 3) & 1;
  const int q4 = ((lane >> 4) << 1) | ((lane >> 2) & 1);
  const int t4 = lane & 3;
  const int ch_off = ((t4 & 2) >> 1) | ((t4 & 1) << 1);
  const uint8_t* vr = raw_v32 + ((w >> 1) * 16 + k_in) * kKVRow;
  const __half2 half_vscale = __floats2half2_rn(0.5f, 0.5f);

  auto write_q = [&](uint32_t word, int ch_blk, int q) {
    const uint32_t tr = transpose4x4_u8(word, t4);
    const int ch = ch_blk + q * 4 + ch_off;
    const int sw = kc ^ ((ch >> 1) & 3);
    *reinterpret_cast<uint32_t*>(vb_cur + ch * 64 + (sw << 4) + q4 * 4) = tr;
  };

#pragma unroll
  for (int b_it = 0; b_it < 4; ++b_it) {
    const int blk = 2 * b_it + sub;
    const uint8_t sb = vr[128 + ch_h * 8 + blk];
    const uint32_t sc_raw = e4m3x2_to_f16x2(static_cast<uint16_t>(sb) | (static_cast<uint16_t>(sb) << 8));
    const __half2 sc2 = __hmul2(*reinterpret_cast<const __half2*>(&sc_raw), half_vscale);
    const uint2 wv = *reinterpret_cast<const uint2*>(vr + ch_h * 64 + blk * 8);
    uint32_t h0[4], h1[4];
    e2m1x8_to_f16x8(wv.x, h0);
    e2m1x8_to_f16x8(wv.y, h1);
    auto conv_pair = [&](uint32_t a, uint32_t b) -> uint32_t {
      __half2 r0 = __hmul2(*reinterpret_cast<__half2*>(&a), sc2);
      __half2 r1 = __hmul2(*reinterpret_cast<__half2*>(&b), sc2);
      uint16_t e0 = f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&r0));
      uint16_t e1 = f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&r1));
      return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    };
    const uint32_t c0 = conv_pair(h0[0], h0[1]);
    const uint32_t c1 = conv_pair(h0[2], h0[3]);
    const uint32_t c2 = conv_pair(h1[0], h1[1]);
    const uint32_t c3 = conv_pair(h1[2], h1[3]);
    const int ch_blk = ch_h * 128 + blk * 16;
    write_q(sub ? c1 : c0, ch_blk, sub ? 1 : 0);
    write_q(sub ? c0 : c1, ch_blk, sub ? 0 : 1);
    write_q(sub ? c3 : c2, ch_blk, sub ? 3 : 2);
    write_q(sub ? c2 : c3, ch_blk, sub ? 2 : 3);
  }
}

__device__ __forceinline__ uint32_t pack_p_reg(uint16_t e0, uint16_t e1, int lane) {
  const int tq = lane & 3;
  const uint32_t src_val = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
  const int src_a = (lane & ~3) | ((tq & 1) * 2);
  const uint32_t va = __shfl_sync(0xffffffffu, src_val, src_a);
  const uint32_t vb = __shfl_sync(0xffffffffu, src_val, src_a + 1);
  return (tq & 2) ? __byte_perm(va, vb, 0x7632u) : __byte_perm(va, vb, 0x5410u);
}

// ---------------------------------------------------------------------------
// 3A. Champion FP8-PV Union Attention (4w, BN=64, 36.4 KB -> 2 CTAs/SM, 2 syncs/64 keys)
//     P_SCALE = 16.0 (m - 4.0f), V_SCALE = 0.5 (overflow-safe up to |V| = 128),
//     ZenAttention rounded-P softmax denominator.
// ---------------------------------------------------------------------------

struct SmemFP8 {
  static constexpr int BN = 64;
  static constexpr int SMEM_RK = BN * kKVRow;    // 9,216 B
  static constexpr int SMEM_RV = BN * kKVRow;    // 9,216 B
  static constexpr int SMEM_VB = kHD * BN;       // 16,384 B
  static constexpr int SMEM_MEM = (BN / 4) * 4;  // 64 B
  static constexpr int SMEM_SLOT = 3 * BN * 8;   // 1,536 B
  static constexpr int OFF_RV = SMEM_RK;
  static constexpr int OFF_VB = OFF_RV + SMEM_RV;
  static constexpr int OFF_MEM = OFF_VB + SMEM_VB;
  static constexpr int OFF_SLOT = OFF_MEM + SMEM_MEM;
  static constexpr int SMEM_TOTAL = OFF_SLOT + SMEM_SLOT;  // 36,416 B <= 49.5 KB
};

template <bool SPLIT>
__global__ void __launch_bounds__(128, 2) union_attn_fp8_kernel(AttnArgs a) {
  constexpr int BN = SmemFP8::BN;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* raw_k = smem;
  uint8_t* raw_v = smem + SmemFP8::OFF_RV;
  uint8_t* vb = smem + SmemFP8::OFF_VB;
  uint32_t* memw = reinterpret_cast<uint32_t*>(smem + SmemFP8::OFF_MEM);
  int64_t* sslot = reinterpret_cast<int64_t*>(smem + SmemFP8::OFF_SLOT);

  const int tile = a.n_tiles - 1 - blockIdx.x;
  const int gk = blockIdx.y;
  const int sp = SPLIT ? blockIdx.z : 0;
  const int ucnt = a.ucnt[tile];
  if (ucnt == 0 || ucnt > a.wide_blocks) return;

  const int n_tok = ucnt * 4;
  const int nst = (n_tok + BN - 1) / BN;
  const int st_per_sp = SPLIT ? (nst + a.nsplit - 1) / a.nsplit : nst;
  const int st0 = SPLIT ? sp * st_per_sp : 0;
  const int st1 = SPLIT ? min(nst, st0 + st_per_sp) : nst;

  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int rU = 16 * w + g, rL = rU + 8;

  if constexpr (SPLIT) {
    if (st0 >= st1) {
      if (tq == 0) {
        const int64_t pid = (static_cast<int64_t>(tile) * kHKV + gk) * a.nsplit + sp;
        float* ml = a.part_ml + pid * (64 * 2);
        ml[rU * 2] = -1.0e30f;
        ml[rU * 2 + 1] = 0.f;
        ml[rL * 2] = -1.0e30f;
        ml[rL * 2 + 1] = 0.f;
      }
      return;
    }
  }

  const int b = a.tinfo[2 * tile], j0 = a.tinfo[2 * tile + 1];
  const int q0 = a.cu_q[b], q_len = a.cu_q[b + 1] - q0;
  const int kv_last = a.kv_lens[b] - 1;
  const int32_t* r2t = a.r2t + static_cast<int64_t>(a.req_idx[b]) * a.r2t_stride;
  const int32_t* uid = a.uid + static_cast<int64_t>(tile) * a.ucap;
  const int32_t* umask = a.umask + static_cast<int64_t>(tile) * a.ucap;

  pack_q_cta_128(a.q, smem, q0, q_len, j0, gk, tid);
  __syncthreads();

  const int tokU = j0 + 2 * w, tokL = tokU + 1;
  const bool okU = tokU < q_len, okL = tokL < q_len;
  const int head = gk * kGRP + g;
  const int64_t rowU = static_cast<int64_t>(q0 + tokU) * kHQ + head;
  const int64_t rowL = static_cast<int64_t>(q0 + tokL) * kHQ + head;
  uint32_t qf[2][4][4], qsc[2][4];
  float sU, sL;
  load_q_frags(smem, rU, rL, tq, qf, qsc, sU, sL, a.qk_scale);
  const int shU = (2 * w) * 4, shL = (2 * w + 1) * 4;
  __syncthreads();

  auto uid_of = [&](int st) -> int {
    const int e = st * BN + tid;
    if (e >= n_tok) return 0;
    const int pos = uid[e >> 2] + (e & 3);
    return pos <= kv_last ? pos : kv_last;
  };
  auto copy_k = [&](int st) {
    const int64_t* sl = sslot + (st % 3) * BN;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int item = tid + 128 * k, i = item >> 3, c = item & 7;
      cp_async16(raw_k + i * kKVRow + c * 16, a.kc + (sl[i] * kHKV + gk) * (kHD / 2) + c * 16);
    }
    if (tid < BN) {
      cp_async16(raw_k + tid * kKVRow + 128, a.ks + (sl[tid] * kHKV + gk) * (kHD / 16));
    } else if (tid < BN + BN / 16) {
      const int x = tid - BN;
      const int blk0 = st * (BN / 4) + x * 4;
      if ((reinterpret_cast<uintptr_t>(umask + blk0) & 15u) == 0u && blk0 + 4 <= a.ucap) {
        cp_async16(memw + x * 4, umask + blk0);
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u)
          memw[x * 4 + u] = (blk0 + u < ucnt) ? static_cast<uint32_t>(umask[blk0 + u]) : 0u;
      }
    }
  };
  auto copy_v = [&](int st) {
    const int64_t* sl = sslot + (st % 3) * BN;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int item = tid + 128 * k, i = item >> 3, c = item & 7;
      cp_async16(raw_v + i * kKVRow + c * 16, a.vc + (sl[i] * kHKV + gk) * (kHD / 2) + c * 16);
    }
    if (tid < BN) {
      cp_async16(raw_v + tid * kKVRow + 128, a.vs + (sl[tid] * kHKV + gk) * (kHD / 16));
    }
  };

  constexpr int NT = kHD / 8;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  float mU = -1.0e30f, mL = -1.0e30f, lU = 0.f, lL = 0.f;

  int pos_n = 0;
  if (tid < BN) {
    sslot[(st0 % 3) * BN + tid] = r2t[uid_of(st0)];
    if (st0 + 1 < st1) sslot[((st0 + 1) % 3) * BN + tid] = r2t[uid_of(st0 + 1)];
    pos_n = (st0 + 2 < st1) ? uid_of(st0 + 2) : 0;
  }
  __syncthreads();
  copy_k(st0);
  copy_v(st0);
  cp_async_commit();

  const int ch_in_16 = ((lane >> 4) * 8) + (lane & 7);
  const int c16_in_32 = (lane >> 3) & 1;
  const int sw_base = (ch_in_16 >> 1) & 3;
  const uint32_t vb_u32 = smem_u32(vb);
  const uint32_t addr_k0 = vb_u32 + ch_in_16 * 64 + ((c16_in_32 ^ sw_base) << 4);
  const uint32_t addr_k1 = vb_u32 + ch_in_16 * 64 + (((2 + c16_in_32) ^ sw_base) << 4);

  for (int st = st0; st < st1; ++st) {
    cp_async_wait<0>();
    __syncthreads();  // S1

    dequant_v32_fp8_64(raw_v, vb, 0, w, lane);
    dequant_v32_fp8_64(raw_v + 32 * kKVRow, vb, 2, w, lane);

    float s[8][4];
    float mxU = -1.0e30f, mxL = -1.0e30f;
    qk_ldsm<8>(qf, qsc, raw_k, memw, st * (BN / 4), ucnt, shU, shL, sU, sL, lane, s, mxU, mxL);
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 1));
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 2));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 1));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 2));
    const float nmU = fmaxf(mU, mxU), nmL = fmaxf(mL, mxL);
    const float alU = exp2f(mU - nmU), alL = exp2f(mL - nmL);
    mU = nmU;
    mL = nmL;
    // P_SCALE = 16.0 (m - 4.0f), V_SCALE = 0.5 -> FP16 acc overflow-safe up to |V| = 128
    const float mU4 = mU - 4.0f, mL4 = mL - 4.0f;
    float psU = 0.f, psL = 0.f;
    auto make_pa_half = [&](int base_nt, uint32_t (&pa)[4]) {
      uint16_t eU[4], eL[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int nt = base_nt + k;
        eU[k] = f32x2_to_e4m3x2(exp2f(s[nt][0] - mU4), exp2f(s[nt][1] - mU4));
        eL[k] = f32x2_to_e4m3x2(exp2f(s[nt][2] - mL4), exp2f(s[nt][3] - mL4));
        const uint32_t hU = e4m3x2_to_f16x2(eU[k]), hL = e4m3x2_to_f16x2(eL[k]);
        const float2 fU = __half22float2(*reinterpret_cast<const __half2*>(&hU));
        const float2 fL = __half22float2(*reinterpret_cast<const __half2*>(&hL));
        psU += fU.x + fU.y;
        psL += fL.x + fL.y;
      }
      pa[0] = pack_p_reg(eU[0], eU[1], lane);
      pa[1] = pack_p_reg(eL[0], eL[1], lane);
      pa[2] = pack_p_reg(eU[2], eU[3], lane);
      pa[3] = pack_p_reg(eL[2], eL[3], lane);
    };
    uint32_t pa0[4], pa1[4];
    make_pa_half(0, pa0);
    make_pa_half(4, pa1);

    lU = lU * alU + psU;
    lL = lL * alL + psL;
    if (__any_sync(0xffffffffu, alU != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][0] *= alU;
        acc[n][1] *= alU;
      }
    }
    if (__any_sync(0xffffffffu, alL != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][2] *= alL;
        acc[n][3] *= alL;
      }
    }

    __syncthreads();  // S2

    if (tid < BN) {
      const int ahead = st + 2;
      if (ahead < st1) sslot[(ahead % 3) * BN + tid] = r2t[pos_n];
      pos_n = (ahead + 1 < st1) ? uid_of(ahead + 1) : 0;
    }
    if (st + 1 < st1) {
      copy_k(st + 1);
      copy_v(st + 1);
      cp_async_commit();
    }

    uint32_t vf0[4];
    ldsm_x4(addr_k0, vf0);
#pragma unroll
    for (int jp = 0; jp < NT / 2; ++jp) {
      uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
      uint32_t vf1[4];
      ldsm_x4(addr_k1 + jp * 1024u, vf1);
      mma_e4m3_f16acc(pa0, vf0[0], vf0[1], d0);
      mma_e4m3_f16acc(pa0, vf0[2], vf0[3], d1);
      if (jp + 1 < NT / 2) ldsm_x4(addr_k0 + (jp + 1) * 1024u, vf0);
      mma_e4m3_f16acc(pa1, vf1[0], vf1[1], d0);
      mma_e4m3_f16acc(pa1, vf1[2], vf1[3], d1);
      const float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&d0[0]));
      const float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&d0[1]));
      const float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&d1[0]));
      const float2 b1 = __half22float2(*reinterpret_cast<__half2*>(&d1[1]));
      acc[2 * jp][0] += a0.x;
      acc[2 * jp][1] += a0.y;
      acc[2 * jp][2] += a1.x;
      acc[2 * jp][3] += a1.y;
      acc[2 * jp + 1][0] += b0.x;
      acc[2 * jp + 1][1] += b0.y;
      acc[2 * jp + 1][2] += b1.x;
      acc[2 * jp + 1][3] += b1.y;
    }
  }

  lU += __shfl_xor_sync(0xffffffffu, lU, 1);
  lU += __shfl_xor_sync(0xffffffffu, lU, 2);
  lL += __shfl_xor_sync(0xffffffffu, lL, 1);
  lL += __shfl_xor_sync(0xffffffffu, lL, 2);
  if constexpr (SPLIT) {
    const int64_t pid = (static_cast<int64_t>(tile) * kHKV + gk) * a.nsplit + sp;
    float* pa_out = a.part_acc + pid * (64 * kHD);
    float* ml_out = a.part_ml + pid * (64 * 2);
    if (tq == 0) {
      ml_out[rU * 2] = mU;
      ml_out[rU * 2 + 1] = lU;
      ml_out[rL * 2] = mL;
      ml_out[rL * 2 + 1] = lL;
    }
    // Scale partial acc by 2.0f to undo V_SCALE = 0.5 so merge kernel is shared with Exact-V!
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int ch = n * 8 + tq * 2;
      if (okU) {
        pa_out[rU * kHD + ch] = acc[n][0] * 2.0f;
        pa_out[rU * kHD + ch + 1] = acc[n][1] * 2.0f;
      }
      if (okL) {
        pa_out[rL * kHD + ch] = acc[n][2] * 2.0f;
        pa_out[rL * kHD + ch + 1] = acc[n][3] * 2.0f;
      }
    }
  } else {
    const float iU = lU > 0.f ? 2.0f / lU : 0.f;
    const float iL = lL > 0.f ? 2.0f / lL : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int ch = n * 8 + tq * 2;
      if (okU) *reinterpret_cast<uint32_t*>(a.out + rowU * kHD + ch) = pack_bf16(acc[n][0] * iU, acc[n][1] * iU);
      if (okL) *reinterpret_cast<uint32_t*>(a.out + rowL * kHD + ch) = pack_bf16(acc[n][2] * iL, acc[n][3] * iL);
    }
  }
}

// ---------------------------------------------------------------------------
// 3B. Champion Exact-V Union Attention (4w, BN=32, NBUF=3, 45.9 KB -> 2 CTAs/SM, 0 spills)
//     Exact FP16 V dequant + m16n8k16 FP16 PV (~0.26-0.33% rel L2 error, lossless).
// ---------------------------------------------------------------------------

struct SmemExact {
  static constexpr int BN = 32;
  static constexpr int NBUF = 3;
  static constexpr int SMEM_RK = NBUF * BN * kKVRow;      // 13,824 B
  static constexpr int SMEM_RV = NBUF * BN * kKVRow;      // 13,824 B
  static constexpr int SMEM_VB = BN * kVBStrideFP16 * 2;  // 16,896 B
  static constexpr int SMEM_MEM = NBUF * (BN / 4) * 4;    // 96 B
  static constexpr int SMEM_SLOT = (NBUF + 2) * BN * 8;   // 1,280 B
  static constexpr int OFF_RV = SMEM_RK;
  static constexpr int OFF_VB = OFF_RV + SMEM_RV;
  static constexpr int OFF_MEM = OFF_VB + SMEM_VB;
  static constexpr int OFF_SLOT = OFF_MEM + SMEM_MEM;
  static constexpr int SMEM_TOTAL = OFF_SLOT + SMEM_SLOT;  // 45,920 B <= 49.5 KB
};

template <bool SPLIT>
__global__ void __launch_bounds__(128, 2) union_attn_exact_kernel(AttnArgs a) {
  constexpr int BN = SmemExact::BN;
  constexpr int NBUF = SmemExact::NBUF;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* raw_k = smem;
  uint8_t* raw_v = smem + SmemExact::OFF_RV;
  __half* vb = reinterpret_cast<__half*>(smem + SmemExact::OFF_VB);
  uint32_t* memw = reinterpret_cast<uint32_t*>(smem + SmemExact::OFF_MEM);
  int64_t* sslot = reinterpret_cast<int64_t*>(smem + SmemExact::OFF_SLOT);

  const int tile = a.n_tiles - 1 - blockIdx.x;
  const int gk = blockIdx.y;
  const int sp = SPLIT ? blockIdx.z : 0;
  const int ucnt = a.ucnt[tile];
  if (ucnt == 0 || ucnt > a.wide_blocks) return;

  const int n_tok = ucnt * 4;
  const int nst = (n_tok + BN - 1) / BN;
  const int st_per_sp = SPLIT ? (nst + a.nsplit - 1) / a.nsplit : nst;
  const int st0 = SPLIT ? sp * st_per_sp : 0;
  const int st1 = SPLIT ? min(nst, st0 + st_per_sp) : nst;

  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int rU = 16 * w + g, rL = rU + 8;

  if constexpr (SPLIT) {
    if (st0 >= st1) {
      if (tq == 0) {
        const int64_t pid = (static_cast<int64_t>(tile) * kHKV + gk) * a.nsplit + sp;
        float* ml = a.part_ml + pid * (64 * 2);
        ml[rU * 2] = -1.0e30f;
        ml[rU * 2 + 1] = 0.f;
        ml[rL * 2] = -1.0e30f;
        ml[rL * 2 + 1] = 0.f;
      }
      return;
    }
  }

  const int b = a.tinfo[2 * tile], j0 = a.tinfo[2 * tile + 1];
  const int q0 = a.cu_q[b], q_len = a.cu_q[b + 1] - q0;
  const int kv_last = a.kv_lens[b] - 1;
  const int32_t* r2t = a.r2t + static_cast<int64_t>(a.req_idx[b]) * a.r2t_stride;
  const int32_t* uid = a.uid + static_cast<int64_t>(tile) * a.ucap;
  const int32_t* umask = a.umask + static_cast<int64_t>(tile) * a.ucap;

  pack_q_cta_128(a.q, smem, q0, q_len, j0, gk, tid);
  __syncthreads();

  const int tokU = j0 + 2 * w, tokL = tokU + 1;
  const bool okU = tokU < q_len, okL = tokL < q_len;
  const int head = gk * kGRP + g;
  const int64_t rowU = static_cast<int64_t>(q0 + tokU) * kHQ + head;
  const int64_t rowL = static_cast<int64_t>(q0 + tokL) * kHQ + head;
  uint32_t qf[2][4][4], qsc[2][4];
  float sU, sL;
  load_q_frags(smem, rU, rL, tq, qf, qsc, sU, sL, a.qk_scale);
  const int shU = (2 * w) * 4, shL = (2 * w + 1) * 4;
  __syncthreads();

  auto uid_of = [&](int st) -> int {
    const int e = st * BN + tid;
    if (e >= n_tok) return 0;
    const int pos = uid[e >> 2] + (e & 3);
    return pos <= kv_last ? pos : kv_last;
  };
  auto copy_stage = [&](int st, int buf) {
    const int64_t* sl = sslot + (st % (NBUF + 2)) * BN;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int item = tid + 128 * k, row = item >> 3, c = item & 7, i = row >> 1, part = row & 1;
      cp_async16(
          (part ? raw_v : raw_k) + (buf * BN + i) * kKVRow + c * 16,
          (part ? a.vc : a.kc) + (sl[i] * kHKV + gk) * (kHD / 2) + c * 16);
    }
    if (tid < 2 * BN) {
      const int i = tid >> 1, part = tid & 1;
      cp_async16(
          (part ? raw_v : raw_k) + (buf * BN + i) * kKVRow + 128,
          (part ? a.vs : a.ks) + (sl[i] * kHKV + gk) * (kHD / 16));
    } else if (tid < 2 * BN + BN / 16) {
      const int x = tid - 2 * BN;
      const int blk0 = st * (BN / 4) + x * 4;
      if ((reinterpret_cast<uintptr_t>(umask + blk0) & 15u) == 0u && blk0 + 4 <= a.ucap) {
        cp_async16(memw + buf * (BN / 4) + x * 4, umask + blk0);
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u)
          memw[buf * (BN / 4) + x * 4 + u] = (blk0 + u < ucnt) ? static_cast<uint32_t>(umask[blk0 + u]) : 0u;
      }
    }
  };

  constexpr int NT = kHD / 8;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  float mU = -1.0e30f, mL = -1.0e30f, lU = 0.f, lL = 0.f;

  int pos_n = 0;
  if (tid < BN) {
#pragma unroll
    for (int k = 0; k < NBUF; ++k)
      if (st0 + k < st1) sslot[((st0 + k) % (NBUF + 2)) * BN + tid] = r2t[uid_of(st0 + k)];
    pos_n = (st0 + NBUF < st1) ? uid_of(st0 + NBUF) : 0;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < NBUF - 1; ++k) {
    if (st0 + k < st1) copy_stage(st0 + k, (st0 + k) % NBUF);
    cp_async_commit();
  }

  const int mi = lane >> 3, r_ld = lane & 7;
  const __half* vbase = vb + ((mi & 1) * 8 + r_ld) * kVBStrideFP16 + (mi >> 1) * 8;

  for (int st = st0; st < st1; ++st) {
    const int buf = st % NBUF;
    if (tid < BN) {
      const int ahead = st + NBUF;
      if (ahead < st1) sslot[(ahead % (NBUF + 2)) * BN + tid] = r2t[pos_n];
      pos_n = (ahead + 1 < st1) ? uid_of(ahead + 1) : 0;
    }
    if (st + NBUF - 1 < st1) copy_stage(st + NBUF - 1, (st + NBUF - 1) % NBUF);
    cp_async_commit();
    cp_async_wait<NBUF - 1>();
    __syncthreads();  // S1

    {
      const int i = w * 8 + (lane & 7);
      const int sub = (lane >> 3) & 1;
      const int ch_h = lane >> 4;
      const uint8_t* vr = raw_v + (buf * BN + i) * kKVRow;
      __half* dst_base = vb + i * kVBStrideFP16 + ch_h * 128;
#pragma unroll
      for (int b_it = 0; b_it < 4; ++b_it) {
        const int blk = 2 * b_it + sub;
        const uint8_t sb = vr[128 + ch_h * 8 + blk];
        const uint32_t sc_pair = e4m3x2_to_f16x2(static_cast<uint16_t>(sb) | (static_cast<uint16_t>(sb) << 8));
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc_pair);
        const uint2 wv = *reinterpret_cast<const uint2*>(vr + ch_h * 64 + blk * 8);
        uint32_t h0[4], h1[4];
        e2m1x8_to_f16x8(wv.x, h0);
        e2m1x8_to_f16x8(wv.y, h1);
        uint32_t o0[4], o1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          __half2 r0 = __hmul2(*reinterpret_cast<__half2*>(&h0[j]), sc2);
          __half2 r1 = __hmul2(*reinterpret_cast<__half2*>(&h1[j]), sc2);
          o0[j] = *reinterpret_cast<uint32_t*>(&r0);
          o1[j] = *reinterpret_cast<uint32_t*>(&r1);
        }
        *reinterpret_cast<uint4*>(dst_base + blk * 16) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(dst_base + blk * 16 + 8) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
      }
    }

    float s[4][4];
    float mxU = -1.0e30f, mxL = -1.0e30f;
    qk_ldsm<4>(
        qf,
        qsc,
        raw_k + buf * BN * kKVRow,
        memw + buf * (BN / 4),
        st * (BN / 4),
        ucnt,
        shU,
        shL,
        sU,
        sL,
        lane,
        s,
        mxU,
        mxL);
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 1));
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 2));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 1));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 2));
    const float nmU = fmaxf(mU, mxU), nmL = fmaxf(mL, mxL);
    const float alU = exp2f(mU - nmU), alL = exp2f(mL - nmL);
    mU = nmU;
    mL = nmL;
    float psU = 0.f, psL = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - mU);
      s[nt][1] = exp2f(s[nt][1] - mU);
      s[nt][2] = exp2f(s[nt][2] - mL);
      s[nt][3] = exp2f(s[nt][3] - mL);
      psU += s[nt][0] + s[nt][1];
      psL += s[nt][2] + s[nt][3];
    }
    lU = lU * alU + psU;
    lL = lL * alL + psL;
    if (__any_sync(0xffffffffu, alU != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][0] *= alU;
        acc[n][1] *= alU;
      }
    }
    if (__any_sync(0xffffffffu, alL != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][2] *= alL;
        acc[n][3] *= alL;
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pa[kk][0] = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_f16(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
    __syncthreads();  // S2

    uint32_t vf0[4];
    ldsm_x4_trans(smem_u32(vbase), vf0);
#pragma unroll
    for (int jp = 0; jp < NT / 2; ++jp) {
      uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
      uint32_t vf1[4];
      ldsm_x4_trans(smem_u32(vbase + 16 * kVBStrideFP16 + jp * 16), vf1);
      mma_f16_f16acc(pa[0], vf0[0], vf0[1], d0);
      mma_f16_f16acc(pa[0], vf0[2], vf0[3], d1);
      if (jp + 1 < NT / 2) ldsm_x4_trans(smem_u32(vbase + (jp + 1) * 16), vf0);
      mma_f16_f16acc(pa[1], vf1[0], vf1[1], d0);
      mma_f16_f16acc(pa[1], vf1[2], vf1[3], d1);
      const float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&d0[0]));
      const float2 a1 = __half22float2(*reinterpret_cast<__half2*>(&d0[1]));
      const float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&d1[0]));
      const float2 b1 = __half22float2(*reinterpret_cast<__half2*>(&d1[1]));
      acc[2 * jp][0] += a0.x;
      acc[2 * jp][1] += a0.y;
      acc[2 * jp][2] += a1.x;
      acc[2 * jp][3] += a1.y;
      acc[2 * jp + 1][0] += b0.x;
      acc[2 * jp + 1][1] += b0.y;
      acc[2 * jp + 1][2] += b1.x;
      acc[2 * jp + 1][3] += b1.y;
    }
    __syncthreads();  // S3
  }

  lU += __shfl_xor_sync(0xffffffffu, lU, 1);
  lU += __shfl_xor_sync(0xffffffffu, lU, 2);
  lL += __shfl_xor_sync(0xffffffffu, lL, 1);
  lL += __shfl_xor_sync(0xffffffffu, lL, 2);
  if constexpr (SPLIT) {
    const int64_t pid = (static_cast<int64_t>(tile) * kHKV + gk) * a.nsplit + sp;
    float* pa_out = a.part_acc + pid * (64 * kHD);
    float* ml_out = a.part_ml + pid * (64 * 2);
    if (tq == 0) {
      ml_out[rU * 2] = mU;
      ml_out[rU * 2 + 1] = lU;
      ml_out[rL * 2] = mL;
      ml_out[rL * 2 + 1] = lL;
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int ch = n * 8 + tq * 2;
      if (okU) {
        pa_out[rU * kHD + ch] = acc[n][0];
        pa_out[rU * kHD + ch + 1] = acc[n][1];
      }
      if (okL) {
        pa_out[rL * kHD + ch] = acc[n][2];
        pa_out[rL * kHD + ch + 1] = acc[n][3];
      }
    }
  } else {
    const float iU = lU > 0.f ? 1.f / lU : 0.f;
    const float iL = lL > 0.f ? 1.f / lL : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int ch = n * 8 + tq * 2;
      if (okU) *reinterpret_cast<uint32_t*>(a.out + rowU * kHD + ch) = pack_bf16(acc[n][0] * iU, acc[n][1] * iU);
      if (okL) *reinterpret_cast<uint32_t*>(a.out + rowL * kHD + ch) = pack_bf16(acc[n][2] * iL, acc[n][3] * iL);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Split-K Merge Kernel (shared by FP8-PV and Exact-V)
//    Grid: (n_tiles, HKV, 8), Block: 256 (8 warps = 8 heads, 32 lanes = 8 ch/lane)
// ---------------------------------------------------------------------------

__global__ void qsa_merge_kernel(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_ml,
    const int32_t* __restrict__ ucnt,
    const int32_t* __restrict__ tinfo,
    const int32_t* __restrict__ cu_q,
    __nv_bfloat16* __restrict__ out,
    int nsplit,
    int wide_blocks) {
  const int tile = blockIdx.x;
  const int gk = blockIdx.y;
  const int tok_in = blockIdx.z;  // 0..7
  const int cnt = ucnt[tile];
  if (cnt == 0 || cnt > wide_blocks) return;
  const int b = tinfo[2 * tile];
  const int j0 = tinfo[2 * tile + 1];
  const int q0 = cu_q[b];
  const int q_len = cu_q[b + 1] - q0;
  const int tok = j0 + tok_in;
  if (tok >= q_len) return;

  const int w = threadIdx.x >> 5;     // 0..7 head in group
  const int lane = threadIdx.x & 31;  // 0..31 -> 8 channels
  const int r_loc = tok_in * kGRP + w;
  const int64_t base_pid = (static_cast<int64_t>(tile) * kHKV + gk) * nsplit;

  float m_max = -1.0e30f;
  for (int sp = 0; sp < nsplit; ++sp) {
    const float m_sp = part_ml[(base_pid + sp) * (64 * 2) + r_loc * 2];
    m_max = fmaxf(m_max, m_sp);
  }

  float l_tot = 0.f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int sp = 0; sp < nsplit; ++sp) {
    const int64_t pid = base_pid + sp;
    const float m_sp = part_ml[pid * (64 * 2) + r_loc * 2];
    const float l_sp = part_ml[pid * (64 * 2) + r_loc * 2 + 1];
    if (l_sp <= 0.f) continue;
    const float w_sp = exp2f(m_sp - m_max);
    l_tot += w_sp * l_sp;
    const float* pa = part_acc + pid * (64 * kHD) + r_loc * kHD;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      acc[k] += w_sp * pa[k * 32 + lane];
    }
  }

  const float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.f;
  __nv_bfloat16* dst = out + (static_cast<int64_t>(q0 + tok) * kHQ + gk * kGRP + w) * kHD;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    dst[k * 32 + lane] = __float2bfloat16(acc[k] * inv_l);
  }
}

// ---------------------------------------------------------------------------
// 5. In-Place FP4 Per-Row Fallback Kernel (direct tiny calls & wide tiles)
//    Grid: (T, HKV), Block: 128 (4 warps x 2 heads = 8 heads)
//    Exact FP32 Q*K and P*V over dequantized FP4 KV pool (0 BF16 unpack buffer).
// ---------------------------------------------------------------------------

template <bool ALL_ROWS>
__global__ void qsa_row_fp4_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ ks,
    const uint8_t* __restrict__ vc,
    const uint8_t* __restrict__ vs,
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ r2t,
    const int32_t* __restrict__ req_idx,
    const int32_t* __restrict__ counter,
    const int32_t* __restrict__ ucnt,
    __nv_bfloat16* __restrict__ out,
    int r2t_stride,
    int n_req,
    int n_tiles,
    int topk,
    int wide_blocks,
    float qk_scale) {
  if constexpr (!ALL_ROWS) {
    if (counter[0] * 2 < n_tiles && counter[1] == 0) return;
  }
  const int row = blockIdx.x;
  const int gk = blockIdx.y;
  int b = 0, toff = 0;
  locate_row(cu_q, n_req, row, b, toff);
  const int q0 = cu_q[b];
  const int q_len = cu_q[b + 1] - q0;
  const int j = row - q0;

  if constexpr (!ALL_ROWS) {
    const int tile = toff + (j >> 3);
    if (counter[0] * 2 < n_tiles && ucnt[tile] <= wide_blocks) return;
  }

  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int pos_max = kv_lens[b] - q_len + j;
  const int32_t* r2t_row = r2t + static_cast<int64_t>(req_idx[b]) * r2t_stride;
  const int32_t* irow = idx + static_cast<int64_t>(row) * topk;

  // Each warp owns 2 heads (h0 = 2*w, h1 = 2*w+1); each lane owns 8 channels: lane*8 .. lane*8+7
  const int ch0 = lane * 8;
  float q0_reg[8], q1_reg[8];
  const __nv_bfloat16* qp0 = q_ptr + (static_cast<int64_t>(row) * kHQ + gk * kGRP + 2 * w) * kHD + ch0;
  const __nv_bfloat16* qp1 = qp0 + kHD;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    q0_reg[c] = __bfloat162float(qp0[c]) * qk_scale;
    q1_reg[c] = __bfloat162float(qp1[c]) * qk_scale;
  }

  float acc0[8] = {0.f}, acc1[8] = {0.f};
  float m0 = -1.0e30f, l0 = 0.f;
  float m1 = -1.0e30f, l1 = 0.f;

  // Shared memory staging for 16 keys: K (16x256 f16 = 8 KB) + V (16x256 f16 = 8 KB) + valid[16]
  constexpr int KBLK = 16;
  __shared__ __half sk[KBLK][kHD];
  __shared__ __half sv[KBLK][kHD];
  __shared__ int64_t sslots[KBLK];
  __shared__ uint8_t svalid[KBLK];

  // Cooperative dequant of 16 keys: 128 threads = 16 keys x 8 groups of 32 dims (each thread = 16 dims = 1 scale blk?
  // Wait: 16 keys x 16 scale-blocks = 256 blocks -> 2 blocks per thread!)
  for (int base = 0; base < topk; base += KBLK) {
    if (tid < KBLK) {
      const int e_idx = base + tid;
      const int32_t p = (e_idx < topk) ? irow[e_idx] : -1;
      const bool ok = (p >= 0 && p <= pos_max);
      svalid[tid] = ok ? 1 : 0;
      sslots[tid] = ok ? static_cast<int64_t>(r2t_row[p]) : 0;
    }
    __syncthreads();

    // Check if any key in this 16-key chunk is valid
    bool has_any = false;
#pragma unroll
    for (int k = 0; k < KBLK; ++k)
      if (svalid[k]) has_any = true;
    if (!has_any) {
      __syncthreads();
      continue;
    }

    // 128 threads dequant 16 keys x 16 blocks (2 blocks/thread)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int id = tid + it * 128;
      const int ki = id >> 4;   // 0..15 key
      const int blk = id & 15;  // 0..15 block of 16 dims
      if (svalid[ki]) {
        const int64_t sl = sslots[ki] * kHKV + gk;
        const uint8_t ksb = ks[sl * 16 + blk];
        const uint8_t vsb = vs[sl * 16 + blk];
        const uint32_t ksc_p = e4m3x2_to_f16x2(static_cast<uint16_t>(ksb) | (static_cast<uint16_t>(ksb) << 8));
        const uint32_t vsc_p = e4m3x2_to_f16x2(static_cast<uint16_t>(vsb) | (static_cast<uint16_t>(vsb) << 8));
        const __half2 ksc2 = *reinterpret_cast<const __half2*>(&ksc_p);
        const __half2 vsc2 = *reinterpret_cast<const __half2*>(&vsc_p);
        const uint2 kw = *reinterpret_cast<const uint2*>(kc + sl * 128 + blk * 8);
        const uint2 vw = *reinterpret_cast<const uint2*>(vc + sl * 128 + blk * 8);
        uint32_t kh0[4], kh1[4], vh0[4], vh1[4];
        e2m1x8_to_f16x8(kw.x, kh0);
        e2m1x8_to_f16x8(kw.y, kh1);
        e2m1x8_to_f16x8(vw.x, vh0);
        e2m1x8_to_f16x8(vw.y, vh1);
        uint32_t ko0[4], ko1[4], vo0[4], vo1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          __half2 kr0 = __hmul2(*reinterpret_cast<__half2*>(&kh0[m]), ksc2);
          __half2 kr1 = __hmul2(*reinterpret_cast<__half2*>(&kh1[m]), ksc2);
          __half2 vr0 = __hmul2(*reinterpret_cast<__half2*>(&vh0[m]), vsc2);
          __half2 vr1 = __hmul2(*reinterpret_cast<__half2*>(&vh1[m]), vsc2);
          ko0[m] = *reinterpret_cast<uint32_t*>(&kr0);
          ko1[m] = *reinterpret_cast<uint32_t*>(&kr1);
          vo0[m] = *reinterpret_cast<uint32_t*>(&vr0);
          vo1[m] = *reinterpret_cast<uint32_t*>(&vr1);
        }
        *reinterpret_cast<uint4*>(&sk[ki][blk * 16]) = make_uint4(ko0[0], ko0[1], ko0[2], ko0[3]);
        *reinterpret_cast<uint4*>(&sk[ki][blk * 16 + 8]) = make_uint4(ko1[0], ko1[1], ko1[2], ko1[3]);
        *reinterpret_cast<uint4*>(&sv[ki][blk * 16]) = make_uint4(vo0[0], vo0[1], vo0[2], vo0[3]);
        *reinterpret_cast<uint4*>(&sv[ki][blk * 16 + 8]) = make_uint4(vo1[0], vo1[1], vo1[2], vo1[3]);
      }
    }
    __syncthreads();

    // Each warp computes exact dot products & online softmax over the valid keys
    for (int ki = 0; ki < KBLK; ++ki) {
      if (!svalid[ki]) continue;
      float d0 = 0.f, d1 = 0.f;
      const uint4 ku = *reinterpret_cast<const uint4*>(&sk[ki][ch0]);
      const uint32_t kw[4] = {ku.x, ku.y, ku.z, ku.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kw[c]));
        d0 += q0_reg[2 * c] * kf.x + q0_reg[2 * c + 1] * kf.y;
        d1 += q1_reg[2 * c] * kf.x + q1_reg[2 * c + 1] * kf.y;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
      }
      const float nm0 = fmaxf(m0, d0), nm1 = fmaxf(m1, d1);
      const float al0 = exp2f(m0 - nm0), al1 = exp2f(m1 - nm1);
      const float p0 = exp2f(d0 - nm0), p1 = exp2f(d1 - nm1);
      m0 = nm0;
      m1 = nm1;
      l0 = l0 * al0 + p0;
      l1 = l1 * al1 + p1;
      const uint4 vu = *reinterpret_cast<const uint4*>(&sv[ki][ch0]);
      const uint32_t vw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vw[c]));
        acc0[2 * c] = acc0[2 * c] * al0 + p0 * vf.x;
        acc0[2 * c + 1] = acc0[2 * c + 1] * al0 + p0 * vf.y;
        acc1[2 * c] = acc1[2 * c] * al1 + p1 * vf.x;
        acc1[2 * c + 1] = acc1[2 * c + 1] * al1 + p1 * vf.y;
      }
    }
    __syncthreads();
  }

  const float i0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
  const float i1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
  __nv_bfloat16* op0 = out + (static_cast<int64_t>(row) * kHQ + gk * kGRP + 2 * w) * kHD + ch0;
  __nv_bfloat16* op1 = op0 + kHD;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<uint32_t*>(op0 + 2 * c) = pack_bf16(acc0[2 * c] * i0, acc0[2 * c + 1] * i0);
    *reinterpret_cast<uint32_t*>(op1 + 2 * c) = pack_bf16(acc1[2 * c] * i1, acc1[2 * c + 1] * i1);
  }
}

// ---------------------------------------------------------------------------
// 6. Unified C++ Host Launch Pipeline (zero host sync!)
// ---------------------------------------------------------------------------

inline void launch_qsa_fp4_prefill_sm120(
    const __nv_bfloat16* q,
    const uint8_t* kc,
    const uint8_t* ks,
    const uint8_t* vc,
    const uint8_t* vs,
    const int32_t* idx,
    const int32_t* cu_q,
    const int32_t* kv_lens,
    const int32_t* r2t,
    const int32_t* req_idx,
    __nv_bfloat16* out,
    uint32_t* bitmap,
    int32_t* uid,
    int32_t* umask,
    int32_t* ucnt,
    int32_t* tinfo,
    int32_t* counter,
    float* part_acc,
    float* part_ml,
    int num_tokens,
    int num_requests,
    int n_tiles,
    int nb,
    int ucap,
    int topk,
    int r2t_stride,
    int wide_blocks,
    int nsplit,
    float qk_scale,
    bool direct,
    bool use_fp8_pv,
    cudaStream_t stream) {
  if (num_tokens == 0) return;

  if (direct) {
    qsa_row_fp4_kernel<true><<<dim3(num_tokens, kHKV), 128, 0, stream>>>(
        q,
        kc,
        ks,
        vc,
        vs,
        idx,
        cu_q,
        kv_lens,
        r2t,
        req_idx,
        counter,
        ucnt,
        out,
        r2t_stride,
        num_requests,
        n_tiles,
        topk,
        wide_blocks,
        qk_scale);
    return;
  }

  // 1. Reset wide & overflow counters [2] and build tile union in CUDA (no host sync)
  cudaMemsetAsync(counter, 0, 2 * sizeof(int32_t), stream);
  qsa_wide_kernel<<<n_tiles, 32, 0, stream>>>(idx, cu_q, tinfo, counter, num_requests, topk);
  qsa_scatter_kernel<<<num_tokens, 128, 0, stream>>>(
      idx, cu_q, kv_lens, bitmap, counter, num_requests, n_tiles, nb, topk);
  qsa_compact_kernel<<<n_tiles, 256, 0, stream>>>(
      bitmap, uid, umask, ucnt, tinfo, counter, out, cu_q, kv_lens, n_tiles, nb, ucap, wide_blocks);

  // 2. Launch SM120 FP4 union attention (+ split-K merge when nsplit > 1)
  AttnArgs a;
  a.q = q;
  a.kc = kc;
  a.ks = ks;
  a.vc = vc;
  a.vs = vs;
  a.uid = uid;
  a.umask = umask;
  a.ucnt = ucnt;
  a.tinfo = tinfo;
  a.cu_q = cu_q;
  a.kv_lens = kv_lens;
  a.r2t = r2t;
  a.req_idx = req_idx;
  a.out = out;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.r2t_stride = r2t_stride;
  a.ucap = ucap;
  a.n_tiles = n_tiles;
  a.wide_blocks = wide_blocks;
  a.nsplit = nsplit;
  a.qk_scale = qk_scale;

  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t dev_bit = 1u << (dev & 31);
  static uint32_t attr_fp8_0 = 0, attr_fp8_1 = 0, attr_ex_0 = 0, attr_ex_1 = 0;
  if (use_fp8_pv) {
    constexpr int smem = SmemFP8::SMEM_TOTAL;
    if (nsplit <= 1) {
      if (!(attr_fp8_0 & dev_bit)) {
        cudaFuncSetAttribute(union_attn_fp8_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_fp8_0 |= dev_bit;
      }
      union_attn_fp8_kernel<false><<<dim3(n_tiles, kHKV), 128, smem, stream>>>(a);
    } else {
      if (!(attr_fp8_1 & dev_bit)) {
        cudaFuncSetAttribute(union_attn_fp8_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_fp8_1 |= dev_bit;
      }
      union_attn_fp8_kernel<true><<<dim3(n_tiles, kHKV, nsplit), 128, smem, stream>>>(a);
      qsa_merge_kernel<<<dim3(n_tiles, kHKV, kG), 256, 0, stream>>>(
          part_acc, part_ml, ucnt, tinfo, cu_q, out, nsplit, wide_blocks);
    }
  } else {
    constexpr int smem = SmemExact::SMEM_TOTAL;
    if (nsplit <= 1) {
      if (!(attr_ex_0 & dev_bit)) {
        cudaFuncSetAttribute(union_attn_exact_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_ex_0 |= dev_bit;
      }
      union_attn_exact_kernel<false><<<dim3(n_tiles, kHKV), 128, smem, stream>>>(a);
    } else {
      if (!(attr_ex_1 & dev_bit)) {
        cudaFuncSetAttribute(union_attn_exact_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_ex_1 |= dev_bit;
      }
      union_attn_exact_kernel<true><<<dim3(n_tiles, kHKV, nsplit), 128, smem, stream>>>(a);
      qsa_merge_kernel<<<dim3(n_tiles, kHKV, kG), 256, 0, stream>>>(
          part_acc, part_ml, ucnt, tinfo, cu_q, out, nsplit, wide_blocks);
    }
  }

  // 3. Zero-sync rescue for any wide tiles or per-row calls (<5 us no-op when no wide tiles)
  qsa_row_fp4_kernel<false><<<dim3(num_tokens, kHKV), 128, 0, stream>>>(
      q,
      kc,
      ks,
      vc,
      vs,
      idx,
      cu_q,
      kv_lens,
      r2t,
      req_idx,
      counter,
      ucnt,
      out,
      r2t_stride,
      num_requests,
      n_tiles,
      topk,
      wide_blocks,
      qk_scale);
}

inline void qsa_fp4_prefill_sm120_tvm(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kc,
    tvm::ffi::TensorView ks,
    tvm::ffi::TensorView vc,
    tvm::ffi::TensorView vs,
    tvm::ffi::TensorView idx,
    tvm::ffi::TensorView cu_q,
    tvm::ffi::TensorView kv_lens,
    tvm::ffi::TensorView r2t,
    tvm::ffi::TensorView req_idx,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView bitmap,
    tvm::ffi::TensorView uid,
    tvm::ffi::TensorView umask,
    tvm::ffi::TensorView ucnt,
    tvm::ffi::TensorView tinfo,
    tvm::ffi::TensorView counter,
    tvm::ffi::TensorView part_acc,
    tvm::ffi::TensorView part_ml,
    int64_t n_tiles,
    int64_t nb,
    int64_t ucap,
    int64_t wide_blocks,
    int64_t nsplit,
    double qk_scale,
    bool direct,
    bool use_fp8_pv) {
  using namespace host;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto slots = SymbolicSize{"slots"};
  auto topk = SymbolicSize{"topk"};
  auto num_reqs = SymbolicSize{"num_reqs"};
  auto max_reqs = SymbolicSize{"max_reqs"};
  auto r2t_cols = SymbolicSize{"r2t_cols"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({num_tokens, kHQ, kHD}).with_dtype<bf16_t>().with_device(device).verify(q);
  TensorMatcher({num_tokens, kHQ, kHD}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({slots, kHKV, kHD / 2}).with_dtype<uint8_t>().with_device(device).verify(kc);
  TensorMatcher({slots, kHKV, kHD / 2}).with_dtype<uint8_t>().with_device(device).verify(vc);
  TensorMatcher({slots, kHKV, kHD / 16}).with_dtype<uint8_t>().with_device(device).verify(ks);
  TensorMatcher({slots, kHKV, kHD / 16}).with_dtype<uint8_t>().with_device(device).verify(vs);
  TensorMatcher({num_tokens, topk}).with_dtype<int32_t>().with_device(device).verify(idx);
  TensorMatcher({num_reqs}).with_dtype<int32_t>().with_device(device).verify(kv_lens);
  TensorMatcher({num_reqs}).with_dtype<int32_t>().with_device(device).verify(req_idx);
  TensorMatcher({max_reqs, r2t_cols}).with_dtype<int32_t>().with_device(device).verify(r2t);

  const int64_t T = num_tokens.unwrap();
  const int64_t B = num_reqs.unwrap();
  const int64_t K = topk.unwrap();
  RuntimeCheck(cu_q.dim() == 1 && cu_q.size(0) == B + 1, "cu_q must have shape [B + 1]");
  RuntimeCheck(r2t.stride(1) == 1, "req_to_token must be row-contiguous");

  const cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  launch_qsa_fp4_prefill_sm120(
      static_cast<const __nv_bfloat16*>(q.data_ptr()),
      static_cast<const uint8_t*>(kc.data_ptr()),
      static_cast<const uint8_t*>(ks.data_ptr()),
      static_cast<const uint8_t*>(vc.data_ptr()),
      static_cast<const uint8_t*>(vs.data_ptr()),
      static_cast<const int32_t*>(idx.data_ptr()),
      static_cast<const int32_t*>(cu_q.data_ptr()),
      static_cast<const int32_t*>(kv_lens.data_ptr()),
      static_cast<const int32_t*>(r2t.data_ptr()),
      static_cast<const int32_t*>(req_idx.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<uint32_t*>(bitmap.data_ptr()),
      static_cast<int32_t*>(uid.data_ptr()),
      static_cast<int32_t*>(umask.data_ptr()),
      static_cast<int32_t*>(ucnt.data_ptr()),
      static_cast<int32_t*>(tinfo.data_ptr()),
      static_cast<int32_t*>(counter.data_ptr()),
      part_acc.numel() > 0 ? static_cast<float*>(part_acc.data_ptr()) : nullptr,
      part_ml.numel() > 0 ? static_cast<float*>(part_ml.data_ptr()) : nullptr,
      static_cast<int>(T),
      static_cast<int>(B),
      static_cast<int>(n_tiles),
      static_cast<int>(nb),
      static_cast<int>(ucap),
      static_cast<int>(K),
      static_cast<int>(r2t.stride(0)),
      static_cast<int>(wide_blocks),
      static_cast<int>(nsplit),
      static_cast<float>(qk_scale),
      direct,
      use_fp8_pv,
      stream);
}

}  // namespace qsa_sm120_fp4
}  // namespace sglang
