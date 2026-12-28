// FP8 sparse MLA decode for DSA (nope-only latent 512, FP8 E4M3 Q and KV, 8 or 16 heads per rank) with the FP8 P
// quantization of trtllm-gen's sparse MLA decode: per 128-token KV tile, P = e4m3_rn_satfinite(ex2(fma(s,
// scale_log2, log2(448) - m * scale_log2))) with m the tile's own max score, l = the sum of unquantized P, PV as FP8
// P x FP8 V products accumulated in FP32 (FP8 -> FP16 is exact; mma.sync f16 with FP32 accumulation).
// Not bitwise equal to trtllm-gen (accumulation order), at its error level.
//
// decode_splits: grid (splits, rows), one CTA per (row, kTokens columns of the top-k table). For row r, split c:
//   s[h, j]  = q[r, h, :] . kv[slot_j, :]               valid j: j < min(len[r], cols) and 0 <= slot_j < num_slots
//   partial[r, c, h, :] = sum_t alpha_t sum_{j in t} pq[h, j] kv[slot_j, :]   (FP32, unnormalized)
//   stats[r, c, h] = (m, l), m in raw score units
// merge: out[r, h, :] = bf16(sum_c w_c U_c / sum_c w_c l_c), w_c = ex2((m_c - M) * scale_log2), M = max_c m_c.
// merge_w_uv: the merge fused with the W_UV projection, out[r, h*256 + v] = bf16(sum_d bf16(merged)[d] W[h, d, v]):
//   kCluster: grid (8 latent chunks, heads), cluster 8 per head, split-K over the chunks reduced in DSMEM in rank
//   order; per row: grid (4 v slices of 64, heads, rows), full K per CTA. The two are bitwise equal.
//
// Adapted from sgl-nvidia-mega kimi_k31/dsa/sparse_mla6.cuh.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {

namespace fp8_sparse_mla {

constexpr int kDim = 512;          // latent (kv_lora_rank)
constexpr int kVDim = 256;         // v_head_dim
constexpr int kPitch = kDim + 16;  // SMEM row bytes: 8 consecutive rows hit 8 distinct 16-byte bank groups
constexpr int kWarps = 8;          // decode_splits CTA warps
constexpr int kMaxSplits = 17;     // 2176 columns at 128 tokens per split (top-k 2048 plus the padding)
constexpr float kPScale = 448.0f;  // FP8 E4M3 max: P is scaled to the full E4M3 range before quantization

struct Params {
  const uint8_t* q;         // [rows, heads, 512] FP8 E4M3 (row stride q_stride bytes)
  const uint8_t* kv;        // [num_slots, 512] FP8 E4M3
  const int32_t* selected;  // [rows, cols] slots, -1 = none (row stride sel_stride)
  const int32_t* lengths;   // [rows] valid columns
  float* partial;           // [rows, splits, heads, 512] FP32
  float2* stats;            // [rows, splits, heads] (m, l)
  int64_t q_stride, sel_stride, num_slots;
  int cols, splits;
  float scale_log2, p_scale;
};

namespace ptx {

SGL_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void cp_async_cg_16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
SGL_DEVICE void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
// One whole KV row into SMEM, completion counted on `bar` in bytes.
SGL_DEVICE void cp_async_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_addr(bar))
      : "memory");
}
SGL_DEVICE int ld_global_cg(const int32_t* p) {
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
SGL_DEVICE void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
SGL_DEVICE void mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE void
mma_m16n8k16_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
SGL_DEVICE float4 ld_shared_cluster_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}
SGL_DEVICE uint32_t mapa_shared_cluster(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

}  // namespace ptx

// ldmatrix.trans b16 word of FP8 V = (V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]) -> FP16 A words of dims d, d+1
// at tokens (k, k+1). Exact.
SGL_DEVICE void fp8_pairs_to_f16(uint32_t word, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b32 t; .reg .b16 a, b;\n"
      "prmt.b32 t, %2, 0, 0x3120;\n"
      "mov.b32 {a, b}, t;\n"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n"
      "cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(word));
}
// e4m3(x) rounded to nearest even, saturated to +-448, returned as the FP32 value (exactly representable in FP16).
SGL_DEVICE float quantize_e4m3(float x) {
  uint16_t b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(0.f), "f"(x));
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b));
  return __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xffffu)));
}

template <int kTokens, int kHeads>
struct DecodeSmem {
  static constexpr int kPPitch = kTokens * 2 + 16;  // FP16 P row bytes
  uint8_t kv[kTokens][kPitch];
  uint8_t q[kHeads][kPitch];
  uint8_t p[kHeads][kPPitch];
  int32_t slot[kTokens];
  float max[kWarps][kHeads];
  float sum[kWarps][kHeads];
  uint64_t bar[16];  // kBulkGather: one mbarrier per (warp, 16-row m-tile)
};

// kWarps warps gather and score kTokens / kWarps tokens each; every warp then runs P.V for 512 / kWarps latent dims.
// kBulkGather: each KV row is one 512 B cp.async.bulk instead of 32 x 16 B cp.async, and QK of an m-tile waits only
// for its own 16 rows; the per-accumulator k order is unchanged, so the result is bitwise equal.
template <int kTokens, int kHeads, bool kBulkGather>
__global__ void __launch_bounds__(32 * kWarps, 1) decode_splits_kernel(const __grid_constant__ Params p) {
  constexpr int W = kWarps;
  static_assert(kTokens % (16 * W) == 0, "16-token m-tiles per warp");
  constexpr int kThreads = 32 * W, kTw = kTokens / W, kMt = kTw / 16;
  constexpr int kNt = kHeads / 8;  // 8-head n-tiles
  static_assert(kHeads == 8 || kHeads == 16, "8 or 16 heads per rank");
  constexpr int kDw = kDim / W;  // latent dims per warp in P.V
  constexpr int kJ = kDw / 32;   // 32-dim blocks per warp
  constexpr int kTiles = (kTokens + 127) / 128;
  static_assert(kTiles <= 2, "at most 2 KV tiles of 128 per split");
  static_assert(W * kMt <= 16, "at most 16 m-tile barriers");
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& s = *reinterpret_cast<DecodeSmem<kTokens, kHeads>*>(smem_raw);
  const int split = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  if constexpr (kBulkGather) {
    if (tid < W * kMt) device::ptx::mbar_init(&s.bar[tid], 1);
    if (tid == 0) device::ptx::fence_barrier_init();
  }

  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();

  const int32_t* sel = p.selected + row * p.sel_stride + split * kTokens;
  constexpr int kSlotsPerThread = (kTokens + kThreads - 1) / kThreads;
  int slots_r[kSlotsPerThread];
#pragma unroll
  for (int i = 0; i < kSlotsPerThread; ++i) {  // issued together with the length load
    const int j = tid + i * kThreads, col = split * kTokens + j;
    slots_r[i] = (j < kTokens && col < p.cols) ? ptx::ld_global_cg(sel + j) : -1;
  }
  const int len = min(ptx::ld_global_cg(p.lengths + row), p.cols);
#pragma unroll
  for (int i = 0; i < kSlotsPerThread; ++i) {
    const int j = tid + i * kThreads, col = split * kTokens + j, slot = slots_r[i];
    if (j < kTokens) s.slot[j] = (col < len && slot >= 0 && slot < p.num_slots) ? slot : -1;
  }
  const uint8_t* q = p.q + row * p.q_stride;
  for (int c = tid; c < kHeads * (kDim / 16); c += kThreads) {
    ptx::cp_async_cg_16(&s.q[c / (kDim / 16)][(c % (kDim / 16)) * 16], q + c * 16);
  }
  __syncthreads();
  if constexpr (kBulkGather) {
    ptx::cp_async_commit_group();  // the Q rows
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = warp * kTw + mt * 16;
      const int slot = lane < 16 ? s.slot[r0 + lane] : -1;
      const unsigned vm = __ballot_sync(0xffffffffu, slot >= 0);
      if (lane == 0) device::ptx::mbar_arrive_expect_tx(&s.bar[warp * kMt + mt], 512u * __popc(vm));
      __syncwarp();
      if (slot >= 0) {
        ptx::cp_async_bulk_g2s(
            &s.kv[r0 + lane][0], p.kv + static_cast<int64_t>(slot) * kDim, 512u, &s.bar[warp * kMt + mt]);
      }
      // rows without a slot: zeroed with generic stores, ordered by the __syncthreads below
#pragma unroll
      for (int i = 0; i < 16 * (kDim / 16) / 32; ++i) {
        const int c = lane + 32 * i, r = c / (kDim / 16), col = (c % (kDim / 16)) * 16;
        if (!((vm >> r) & 1u)) *reinterpret_cast<uint4*>(&s.kv[r0 + r][col]) = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = warp * kTw + mt * 16;
#pragma unroll
      for (int i = 0; i < 16 * (kDim / 16) / 32; ++i) {
        const int c = lane + 32 * i, r = r0 + c / (kDim / 16), col = (c % (kDim / 16)) * 16;
        const int slot = s.slot[r];
        if (slot >= 0) {
          ptx::cp_async_cg_16(&s.kv[r][col], p.kv + static_cast<int64_t>(slot) * kDim + col);
        } else {
          *reinterpret_cast<uint4*>(&s.kv[r][col]) = make_uint4(0, 0, 0, 0);
        }
      }
      ptx::cp_async_commit_group();
    }
  }

  // S^T = K Q^T per m-tile: A = 16 KV rows x 32 bytes, B = Q^T (n-tile nt: heads 8*nt .. 8*nt+7).
  float acc[kMt][2][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      acc[mt][0][e] = acc[mt][1][e] = 0.f;
  ptx::cp_async_wait_all();
  __syncthreads();
  if constexpr (kBulkGather) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      device::ptx::mbar_wait_parity(&s.bar[warp * kMt + mt], 0);
      const uint8_t* a_row = &s.kv[warp * kTw + mt * 16 + (lane % 8) + 8 * ((lane / 8) & 1)][16 * (lane / 16)];
#pragma unroll
      for (int ks = 0; ks < kDim / 32; ++ks) {
        uint32_t qb[2][2];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          qb[nt][0] = *reinterpret_cast<const uint32_t*>(&s.q[8 * nt + g][32 * ks + 4 * t]);
          qb[nt][1] = *reinterpret_cast<const uint32_t*>(&s.q[8 * nt + g][32 * ks + 16 + 4 * t]);
        }
        uint32_t a[4];
        ptx::ldmatrix_x4(a, ptx::smem_addr(a_row + 32 * ks));
        ptx::mma_m16n8k32_e4m3(acc[mt][0], a, qb[0][0], qb[0][1]);
        if constexpr (kNt > 1) ptx::mma_m16n8k32_e4m3(acc[mt][1], a, qb[1][0], qb[1][1]);
      }
    }
  } else {
    uint32_t qb[2][2];
#pragma unroll
    for (int ks = 0; ks < kDim / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        qb[nt][0] = *reinterpret_cast<const uint32_t*>(&s.q[8 * nt + g][32 * ks + 4 * t]);
        qb[nt][1] = *reinterpret_cast<const uint32_t*>(&s.q[8 * nt + g][32 * ks + 16 + 4 * t]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const uint8_t* a_row = &s.kv[warp * kTw + mt * 16 + (lane % 8) + 8 * ((lane / 8) & 1)][16 * (lane / 16)];
        uint32_t a[4];
        ptx::ldmatrix_x4(a, ptx::smem_addr(a_row + 32 * ks));
        ptx::mma_m16n8k32_e4m3(acc[mt][0], a, qb[0][0], qb[0][1]);
        if constexpr (kNt > 1) ptx::mma_m16n8k32_e4m3(acc[mt][1], a, qb[1][0], qb[1][1]);
      }
    }
  }

  // Per-thread values: m-tile mt, n-tile nt, element e: token r = warp*kTw + mt*16 + g + 8*(e>>1),
  // head = 8*nt + 2*t + (e&1). Raw scores; the max is taken on raw scores.
  float sc[kMt][2][4];
  float mx[2][2];  // [nt][e&1]
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
    mx[nt][0] = mx[nt][1] = -INFINITY;
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int r = warp * kTw + mt * 16 + g;
    const bool v0 = s.slot[r] >= 0, v1 = s.slot[r + 8] >= 0;
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool v = (e >> 1) ? v1 : v0;
        const float x = v ? acc[mt][nt][e] : -INFINITY;
        sc[mt][nt][e] = x;
        mx[nt][e & 1] = fmaxf(mx[nt][e & 1], x);
      }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k)
        mx[nt][k] = fmaxf(mx[nt][k], __shfl_xor_sync(0xffffffffu, mx[nt][k], o));
  if (g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      s.max[warp][8 * nt + 2 * t] = mx[nt][0];
      s.max[warp][8 * nt + 2 * t + 1] = mx[nt][1];
    }
  }
  __syncthreads();
  // Tile maxima: tile k covers warps [k*W/kTiles, (k+1)*W/kTiles) (128 tokens); each tile uses its own max.
  constexpr int kWpt = W / kTiles;
  const int my_tile = warp / kWpt;
  float tile_max[kTiles][2][2];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int h = 8 * nt + 2 * t + k;
#pragma unroll
      for (int tl = 0; tl < kTiles; ++tl) {
        float tm = -INFINITY;
#pragma unroll
        for (int w = tl * kWpt; w < (tl + 1) * kWpt; ++w)
          tm = fmaxf(tm, s.max[w][h]);
        tile_max[tl][nt][k] = tm;
      }
    }
  float ls[2][2];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
    ls[nt][0] = ls[nt][1] = 0.f;
  __half* ph = reinterpret_cast<__half*>(&s.p[0][0]);
  constexpr int kPh = DecodeSmem<kTokens, kHeads>::kPPitch / 2;
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float m = tile_max[0][nt][k];
#pragma unroll
      for (int tl = 1; tl < kTiles; ++tl)
        if (my_tile == tl) m = tile_max[tl][nt][k];
      const float u = m == -INFINITY ? 0.f : m;
      // P * p_scale = ex2(s * scale - m * scale + log2(p_scale)): the scale folded into the bias, as trtllm-gen
      const float nmu = fmaf(-u, p.scale_log2, log2f(p.p_scale));
      const int h = 8 * nt + 2 * t + k;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int e = 2 * hi + k;
          const int r = warp * kTw + mt * 16 + g + 8 * hi;
          const float ps = ptx::ex2_approx_ftz(fmaf(sc[mt][nt][e], p.scale_log2, nmu));
          ls[nt][k] += ps;
          ph[h * kPh + r] = __float2half_rn(quantize_e4m3(ps));
        }
    }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k)
        ls[nt][k] += __shfl_xor_sync(0xffffffffu, ls[nt][k], o);
  if (g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      s.sum[warp][8 * nt + 2 * t] = ls[nt][0];
      s.sum[warp][8 * nt + 2 * t + 1] = ls[nt][1];
    }
  }
  __syncthreads();

  // U^T = V^T P^T per tile: warp w, latent dims [kDw*w, kDw*w + kDw); n-tiles = 8-head groups.
  float o[kTiles][kJ][2][2][4];  // [tile][j][hb][nt][e]
#pragma unroll
  for (int tl = 0; tl < kTiles; ++tl)
#pragma unroll
    for (int j = 0; j < kJ; ++j)
#pragma unroll
      for (int hb = 0; hb < 2; ++hb)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            o[tl][j][hb][nt][e] = 0.f;
  if constexpr (kBulkGather) {
#pragma unroll
    for (int b = 0; b < W * kMt; ++b)
      device::ptx::mbar_wait_parity(&s.bar[b], 0);
  }
  const uint8_t* v_row = &s.kv[(lane % 8) + 8 * ((lane / 8) & 1)][kDw * warp + 16 * (lane / 16)];
#pragma unroll
  for (int kk = 0; kk < kTokens / 16; ++kk) {
    const int tl = (kk * 16) / 128;
    uint32_t b[2][2];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      b[nt][0] = *reinterpret_cast<const uint32_t*>(&s.p[8 * nt + g][(16 * kk + 2 * t) * 2]);
      b[nt][1] = *reinterpret_cast<const uint32_t*>(&s.p[8 * nt + g][(16 * kk + 8 + 2 * t) * 2]);
    }
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
      uint32_t r[4];
      ptx::ldmatrix_x4_trans(r, ptx::smem_addr(v_row + 16 * kk * kPitch + 32 * j));
      uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
      fp8_pairs_to_f16(r[0], a0, a1);
      fp8_pairs_to_f16(r[1], a2, a3);
      fp8_pairs_to_f16(r[2], c0, c1);
      fp8_pairs_to_f16(r[3], c2, c3);
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        ptx::mma_m16n8k16_f16(o[tl][j][0][nt], a0, a1, a2, a3, b[nt][0], b[nt][1]);
        ptx::mma_m16n8k16_f16(o[tl][j][1][nt], c0, c1, c2, c3, b[nt][0], b[nt][1]);
      }
    }
  }

  // Combine tiles (alpha_t = ex2((m_t - m) * scale_log2), m = the max over tiles) and write.
  const int64_t base = (static_cast<int64_t>(row) * p.splits + split) * kHeads;
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int h = 8 * nt + 2 * t + k;
      float alpha[kTiles];
      float mlast = tile_max[kTiles - 1][nt][k];
#pragma unroll
      for (int tl = 0; tl < kTiles - 1; ++tl)
        mlast = fmaxf(mlast, tile_max[tl][nt][k]);
      float l = 0.f;
#pragma unroll
      for (int tl = 0; tl < kTiles; ++tl) {
        const float mtl = tile_max[tl][nt][k];
        float a = 1.f;
        if constexpr (kTiles > 1) {
          a = (mtl == -INFINITY) ? 0.f : ptx::ex2_approx_ftz((mtl - mlast) * p.scale_log2);
        }
        alpha[tl] = a;
        float lt = 0.f;
#pragma unroll
        for (int w = tl * kWpt; w < (tl + 1) * kWpt; ++w)
          lt += s.sum[w][h];
        l = (tl == 0) ? lt * a : l + lt * a;  // l = sum_t alpha_t l_t, tile order
      }
#pragma unroll
      for (int j = 0; j < kJ; ++j)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          const int dim = kDw * warp + 32 * j + 16 * hb + 2 * g;
          float v0 = 0.f, v1 = 0.f;
#pragma unroll
          for (int tl = 0; tl < kTiles; ++tl) {
            v0 += alpha[tl] * o[tl][j][hb][nt][k];
            v1 += alpha[tl] * o[tl][j][hb][nt][k + 2];
          }
          *reinterpret_cast<float2*>(p.partial + (base + h) * kDim + dim) = make_float2(v0, v1);
        }
      if (g == 0 && warp == 0) p.stats[base + h] = make_float2(mlast, l);
    }
}

// Merges NV consecutive latent values at d over the splits of (row, head) (base = row * splits * heads + h). KS is a
// compile-time split bound (9 for 256 tokens per split, 17 for 128); every load is issued unconditionally (invalid
// splits read split 0 and get weight 0), so all stats and partial loads are in flight at once.
template <int NV, int KS>
SGL_DEVICE float merge_vals(
    const float* partial,
    const float2* stats,
    int64_t base,
    int splits,
    int d,
    float scale_log2,
    float (&acc)[NV],
    int heads) {
  float2 st[KS];
#pragma unroll
  for (int c = 0; c < KS; ++c)
    st[c] = stats[base + (c < splits ? c : 0) * heads];
  float M = -INFINITY;
#pragma unroll
  for (int c = 0; c < KS; ++c)
    if (c < splits) M = fmaxf(M, st[c].x);
#pragma unroll
  for (int e = 0; e < NV; ++e)
    acc[e] = 0.f;
  float den = 0.f;
  float4 u[KS][NV / 4];
#pragma unroll
  for (int c = 0; c < KS; ++c) {
    const float* pp = partial + (base + (c < splits ? c : 0) * heads) * kDim + d;
#pragma unroll
    for (int e = 0; e < NV / 4; ++e)
      u[c][e] = *reinterpret_cast<const float4*>(pp + 4 * e);
  }
  if (M == -INFINITY) return 0.f;
#pragma unroll
  for (int c = 0; c < KS; ++c) {
    const bool ok = c < splits && st[c].x != -INFINITY;
    if (ok) {
      const float w = ptx::ex2_approx_ftz((st[c].x - M) * scale_log2);
#pragma unroll
      for (int e = 0; e < NV / 4; ++e) {
        acc[4 * e] += w * u[c][e].x;
        acc[4 * e + 1] += w * u[c][e].y;
        acc[4 * e + 2] += w * u[c][e].z;
        acc[4 * e + 3] += w * u[c][e].w;
      }
      den += w * st[c].y;
    }
  }
  return den;
}

struct MergeParams {
  const float* partial;
  const float2* stats;
  const __nv_bfloat16* w;  // merge_w_uv: [heads, 512, 256] BF16, v- or d-contiguous
  __nv_bfloat16* out;      // merge: [rows, heads*512]; merge_w_uv: [rows, heads*256] (row stride out_stride)
  int64_t out_stride;
  int rows, splits, heads;
  float scale_log2;
};

// One CTA per (head, row); 64 threads x 8 dims.
template <int KS>
__global__ void __launch_bounds__(128) merge_kernel(const __grid_constant__ MergeParams p) {
  const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  const int64_t base = static_cast<int64_t>(row) * p.splits * p.heads + h;
  float acc[8];
  const float den =
      tid < 64 ? merge_vals<8, KS>(p.partial, p.stats, base, p.splits, 8 * tid, p.scale_log2, acc, p.heads) : 0.f;
  if (tid < 64) {
    const float sc = den > 0.f ? 1.f / den : 0.f;
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      ob[e] = __floats2bfloat162_rn(acc[2 * e] * sc, acc[2 * e + 1] * sc);
    *reinterpret_cast<uint4*>(p.out + row * p.out_stride + h * kDim + 8 * tid) = o;
  }
}

constexpr int kChunk = 64, kWPitch = kVDim + 8, kAPitch = kChunk + 8, kRowAPitch = kDim + 8;

// merge_w_uv, cluster form. Grid (8 latent chunks of 64, heads), cluster (8, 1, 1) = one head; 128 threads.
// CTA (k, h): its W_UV slice w[h, 64k:64k+64, :] -> SMEM before the PDL wait (weights only); the merged latent of the
// chunk (= merge, bit-identical), rounded to BF16 as the stock bmm reads it; Y_k = A . W in mma bf16 with FP32
// accumulation; cluster sync; CTA k reduces v in [32k, 32k+32) over the 8 chunks in rank order (DSMEM).
// MT: 16-row m-tiles (rows <= 16 * MT). WT = 0: W [h][d][v] (v contiguous); WT = 1: [h][v][d] (d contiguous).
template <int MT, int WT>
struct ClusterSmem {
  __nv_bfloat16 w[WT ? kVDim : kChunk][WT ? kAPitch : kWPitch];
  __nv_bfloat16 a[16 * MT][kAPitch];
  float y[16 * MT][kVDim];
};

template <int MT, int WT, int KS>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(128)
    merge_w_uv_cluster_kernel(const __grid_constant__ MergeParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& s = *reinterpret_cast<ClusterSmem<MT, WT>*>(smem_raw);
  const int k = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  device::PDLTriggerSecondary<true>();
  if constexpr (WT == 0) {
    const __nv_bfloat16* wsrc = p.w + (static_cast<int64_t>(h) * kDim + kChunk * k) * kVDim;
#pragma unroll
    for (int i = 0; i < kChunk * kVDim / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kVDim / 8), col = (c % (kVDim / 8)) * 8;
      ptx::cp_async_cg_16(&s.w[r][col], wsrc + r * kVDim + col);
    }
  } else {
    const __nv_bfloat16* wsrc = p.w + static_cast<int64_t>(h) * kDim * kVDim + kChunk * k;
#pragma unroll
    for (int i = 0; i < kChunk * kVDim / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kChunk / 8), col = (c % (kChunk / 8)) * 8;
      ptx::cp_async_cg_16(&s.w[r][col], wsrc + static_cast<int64_t>(r) * kDim + col);
    }
  }
  ptx::cp_async_commit_group();
  device::PDLWaitPrimary<true>();
  // merge: thread -> (row tid/8 (+16 m), 8 dims at 8*(tid%8))
  const int dl = 8 * (tid % 8), d = kChunk * k + dl;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = tid / 8 + 16 * m;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float den = 0.f;
    if (r < p.rows) {
      const int64_t base = static_cast<int64_t>(r) * p.splits * p.heads + h;
      den = merge_vals<8, KS>(p.partial, p.stats, base, p.splits, d, p.scale_log2, acc, p.heads);
    }
    const float sc = den > 0.f ? 1.f / den : 0.f;
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      ob[e] = __floats2bfloat162_rn(acc[2 * e] * sc, acc[2 * e + 1] * sc);
    *reinterpret_cast<uint4*>(&s.a[r][dl]) = o;
  }
  ptx::cp_async_wait_all();
  __syncthreads();
  // Y_k = A (rows x 64) . W (64 x 256): warp w -> v [64w, 64w+64) = 8 n-tiles
  float acc[MT][8][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[m][n][e] = 0.f;
  const int mi = lane / 8, lr = lane % 8;
#pragma unroll
  for (int ks = 0; ks < kChunk / 16; ++ks) {
    uint32_t b[8][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t r4[4];
      if constexpr (WT == 0) {
        ptx::ldmatrix_x4_trans(
            r4, ptx::smem_addr(&s.w[16 * ks + (mi & 1) * 8 + lr][64 * warp + 16 * np + (mi >> 1) * 8]));
      } else {
        ptx::ldmatrix_x4(r4, ptx::smem_addr(&s.w[64 * warp + 16 * np + (mi >> 1) * 8 + lr][16 * ks + (mi & 1) * 8]));
      }
      b[2 * np][0] = r4[0];
      b[2 * np][1] = r4[1];
      b[2 * np + 1][0] = r4[2];
      b[2 * np + 1][1] = r4[3];
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a[4];
      ptx::ldmatrix_x4(a, ptx::smem_addr(&s.a[16 * m + (mi & 1) * 8 + lr][16 * ks + (mi >> 1) * 8]));
#pragma unroll
      for (int n = 0; n < 8; ++n)
        ptx::mma_m16n8k16_bf16(acc[m][n], a, b[n][0], b[n][1]);
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int v = 64 * warp + 8 * n + 2 * t;
      *reinterpret_cast<float2*>(&s.y[16 * m + g][v]) = make_float2(acc[m][n][0], acc[m][n][1]);
      *reinterpret_cast<float2*>(&s.y[16 * m + g + 8][v]) = make_float2(acc[m][n][2], acc[m][n][3]);
    }
  device::ptx::bar_cluster_sync();
  // reduce v in [32k, 32k+32): thread -> (row tid/8 (+16 m), 4 values at 32k + 4*(tid%8))
  const int v0 = 32 * k + 4 * (tid % 8);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = tid / 8 + 16 * m;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint32_t local = ptx::smem_addr(&s.y[r][v0]);
#pragma unroll
    for (int rk = 0; rk < 8; ++rk) {
      const float4 x = ptx::ld_shared_cluster_v4(ptx::mapa_shared_cluster(local, rk));
      sum.x += x.x;
      sum.y += x.y;
      sum.z += x.z;
      sum.w += x.w;
    }
    if (r < p.rows) {
      __nv_bfloat16* o = p.out + r * p.out_stride + h * kVDim + v0;
      *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(sum.x, sum.y);
      *reinterpret_cast<__nv_bfloat162*>(o + 2) = __floats2bfloat162_rn(sum.z, sum.w);
    }
  }
  device::ptx::bar_cluster_sync();  // no CTA leaves while a peer may still read its SMEM
}

// merge_w_uv, per-row form: no cluster, no split-K. Grid (256 / kVs v slices, heads, rows), 128 threads.
// CTA (j, h, r): w[h, :, kVs*j : kVs*j + kVs] -> SMEM before the PDL wait; thread t merges latent dims [4t, 4t+4) of
// (r, h) (merge_vals' per-value expressions) into BF16 A row 0 (the other rows of the m16 tile read a zero row);
// per 64-dim chunk an m16n8k16 chain from 0, out = bf16(((0 + Y0) + Y1) .. + Y7): the cluster form's rank-order
// reduce, so the result is bitwise equal to it.
constexpr int kVs = 64;
template <int WT>
struct PerRowSmem {
  __nv_bfloat16 w[WT ? kVs : kDim][WT ? kRowAPitch : kVs + 8];
  __nv_bfloat16 a[2][kRowAPitch];  // row 0: the merged latent, row 1: zeros
};

template <int WT, int KS>
__global__ void __launch_bounds__(128) merge_w_uv_per_row_kernel(const __grid_constant__ MergeParams p) {
  constexpr int kNtw = kVs / 32;  // 8-wide n-tiles per warp
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& s = *reinterpret_cast<PerRowSmem<WT>*>(smem_raw);
  const int j = blockIdx.x, h = blockIdx.y, r = blockIdx.z, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  device::PDLTriggerSecondary<true>();
  if constexpr (WT == 0) {
    const __nv_bfloat16* wsrc = p.w + static_cast<int64_t>(h) * kDim * kVDim + kVs * j;
#pragma unroll
    for (int i = 0; i < kDim * kVs / 8 / 128; ++i) {
      const int c = tid + 128 * i, rr = c / (kVs / 8), col = (c % (kVs / 8)) * 8;
      ptx::cp_async_cg_16(&s.w[rr][col], wsrc + static_cast<int64_t>(rr) * kVDim + col);
    }
  } else {
    const __nv_bfloat16* wsrc = p.w + (static_cast<int64_t>(h) * kVDim + kVs * j) * kDim;
#pragma unroll
    for (int i = 0; i < kDim * kVs / 8 / 128; ++i) {
      const int c = tid + 128 * i, rr = c / (kDim / 8), col = (c % (kDim / 8)) * 8;
      ptx::cp_async_cg_16(&s.w[rr][col], wsrc + static_cast<int64_t>(rr) * kDim + col);
    }
  }
  ptx::cp_async_commit_group();
  for (int c = tid; c < kRowAPitch / 8; c += 128)
    *reinterpret_cast<uint4*>(&s.a[1][8 * c]) = make_uint4(0, 0, 0, 0);
  device::PDLWaitPrimary<true>();
  {
    float acc[4];
    const int64_t base = static_cast<int64_t>(r) * p.splits * p.heads + h;
    const float den = merge_vals<4, KS>(p.partial, p.stats, base, p.splits, 4 * tid, p.scale_log2, acc, p.heads);
    const float sc = den > 0.f ? 1.f / den : 0.f;
    __nv_bfloat162 o2[2] = {
        __floats2bfloat162_rn(acc[0] * sc, acc[1] * sc), __floats2bfloat162_rn(acc[2] * sc, acc[3] * sc)};
    *reinterpret_cast<uint2*>(&s.a[0][4 * tid]) = *reinterpret_cast<uint2*>(o2);
  }
  ptx::cp_async_wait_all();
  __syncthreads();
  const int mi = lane / 8, lr = lane % 8;
  const int arow = ((mi & 1) * 8 + lr) == 0 ? 0 : 1;
  float sum[kNtw][4];
#pragma unroll
  for (int n = 0; n < kNtw; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      sum[n][e] = 0.f;
#pragma unroll
  for (int k = 0; k < kDim / kChunk; ++k) {
    float acc[kNtw][4];
#pragma unroll
    for (int n = 0; n < kNtw; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[n][e] = 0.f;
#pragma unroll
    for (int kp = 0; kp < kChunk / 32; ++kp) {
      const int d0 = kChunk * k + 32 * kp;
      uint32_t a[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q)
        ptx::ldmatrix_x4(a[q], ptx::smem_addr(&s.a[arow][d0 + 16 * q + (mi >> 1) * 8]));
#pragma unroll
      for (int n = 0; n < kNtw; ++n) {
        const int v0 = 8 * (kNtw * warp + n);
        uint32_t r4[4];
        if constexpr (WT == 0) {
          ptx::ldmatrix_x4_trans(r4, ptx::smem_addr(&s.w[d0 + 8 * mi + lr][v0]));
        } else {
          ptx::ldmatrix_x4(r4, ptx::smem_addr(&s.w[v0 + lr][d0 + 8 * mi]));
        }
#pragma unroll
        for (int q = 0; q < 2; ++q)
          ptx::mma_m16n8k16_bf16(acc[n], a[q], r4[2 * q], r4[2 * q + 1]);
      }
    }
#pragma unroll
    for (int n = 0; n < kNtw; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        sum[n][e] += acc[n][e];
  }
  if (g == 0) {
#pragma unroll
    for (int n = 0; n < kNtw; ++n) {
      const int v = h * kVDim + kVs * j + 8 * (kNtw * warp + n) + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(p.out + r * p.out_stride + v) = __floats2bfloat162_rn(sum[n][0], sum[n][1]);
    }
  }
}

inline void check_partials(
    const tvm::ffi::TensorView partial, const tvm::ffi::TensorView stats, int64_t rows, int64_t splits, int64_t heads) {
  using namespace host;
  CHECK_HOST(splits >= 1 && splits <= kMaxSplits) << "fp8 sparse mla: 1 to " << kMaxSplits << " splits, got " << splits;
  CHECK_HOST(partial.ndim() == 1 && partial.size(0) >= rows * splits * heads * kDim) << "partial: flat FP32, too small";
  CHECK_HOST(stats.ndim() == 1 && stats.size(0) >= rows * splits * heads * 2) << "stats: flat FP32, too small";
}

// W_UV [heads, 512, 256] BF16, v-contiguous (false) or d-contiguous (true).
inline bool w_uv_d_contiguous(const tvm::ffi::TensorView w) {
  using namespace host;
  CHECK_HOST(w.ndim() == 3 && w.size(1) == kDim && w.size(2) == kVDim && w.stride(0) == kDim * kVDim)
      << "w_uv: [heads, 512, 256] BF16";
  const bool wt = w.stride(1) == 1 && w.stride(2) == kDim;
  CHECK_HOST(wt || (w.stride(2) == 1 && w.stride(1) == kVDim)) << "w_uv: v- or d-contiguous";
  return wt;
}

}  // namespace fp8_sparse_mla

template <int64_t kHeads, int64_t kTokens, bool kBulkGather>
struct Fp8SparseMlaDecodeSplits {
  static constexpr auto kernel =
      fp8_sparse_mla::decode_splits_kernel<static_cast<int>(kTokens), static_cast<int>(kHeads), kBulkGather>;
  static constexpr size_t kSmemBytes =
      sizeof(fp8_sparse_mla::DecodeSmem<static_cast<int>(kTokens), static_cast<int>(kHeads)>);

  /// \brief Split partials of the sparse MLA decode; fp8_sparse_mla_decode.py holds the contract.
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView selected,
      tvm::ffi::TensorView lengths,
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView stats,
      double scale_log2) {
    using namespace host;
    using fp8_sparse_mla::kDim;
    const int64_t rows = selected.size(0), cols = selected.size(1);
    const int64_t splits = div_ceil(cols, kTokens);
    CHECK_HOST(rows >= 1 && rows <= 65535) << "fp8 sparse mla: rows " << rows;
    CHECK_HOST(selected.ndim() == 2 && selected.stride(1) == 1) << "selected: [rows, cols] int32";
    CHECK_HOST(lengths.ndim() == 1 && lengths.size(0) >= rows) << "lengths: [rows] int32";
    CHECK_HOST(kv.ndim() == 1 && kv.stride(0) == 1 && kv.size(0) % kDim == 0) << "kv: flat uint8 [slots * 512]";
    CHECK_HOST(
        q.ndim() == 2 && q.size(0) == rows && q.size(1) == kHeads * kDim && q.stride(1) == 1 && q.stride(0) % 16 == 0)
        << "q: [rows, heads * 512] uint8";
    fp8_sparse_mla::check_partials(partial, stats, rows, splits, kHeads);
    const auto params = fp8_sparse_mla::Params{
        .q = static_cast<const uint8_t*>(q.data_ptr()),
        .kv = static_cast<const uint8_t*>(kv.data_ptr()),
        .selected = static_cast<const int32_t*>(selected.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .partial = static_cast<float*>(partial.data_ptr()),
        .stats = static_cast<float2*>(stats.data_ptr()),
        .q_stride = q.stride(0),
        .sel_stride = selected.stride(0),
        .num_slots = kv.size(0) / kDim,
        .cols = static_cast<int>(cols),
        .splits = static_cast<int>(splits),
        .scale_log2 = static_cast<float>(scale_log2),
        .p_scale = fp8_sparse_mla::kPScale,
    };
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)));
    LaunchKernel(
        dim3(static_cast<unsigned>(splits), static_cast<unsigned>(rows)),
        32 * fp8_sparse_mla::kWarps,
        kv.device(),
        kSmemBytes)
        .enable_pdl()(kernel, params);
  }
};

struct Fp8SparseMlaMerge {
  static fp8_sparse_mla::MergeParams make_params(
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView stats,
      const tvm::ffi::TensorView* w,
      tvm::ffi::TensorView out,
      int64_t splits,
      int64_t heads,
      double scale_log2) {
    using namespace host;
    const int64_t rows = out.size(0);
    CHECK_HOST(rows >= 1 && rows <= 65535) << "fp8 sparse mla merge: rows " << rows;
    CHECK_HOST(heads == 8 || heads == 16) << "fp8 sparse mla merge: 8 or 16 heads, got " << heads;
    fp8_sparse_mla::check_partials(partial, stats, rows, splits, heads);
    return fp8_sparse_mla::MergeParams{
        .partial = static_cast<const float*>(partial.data_ptr()),
        .stats = static_cast<const float2*>(stats.data_ptr()),
        .w = w == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(w->data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .out_stride = out.stride(0),
        .rows = static_cast<int>(rows),
        .splits = static_cast<int>(splits),
        .heads = static_cast<int>(heads),
        .scale_log2 = static_cast<float>(scale_log2),
    };
  }

  /// \brief Split merge into the BF16 latent out [rows, heads * 512].
  static void merge(
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView out,
      int64_t splits,
      double scale_log2) {
    using namespace host;
    using fp8_sparse_mla::kDim;
    const int64_t heads = out.size(1) / kDim;
    CHECK_HOST(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) == heads * kDim) << "out: [rows, heads * 512] bf16";
    const auto params = make_params(partial, stats, nullptr, out, splits, heads, scale_log2);
    const auto kernel = splits <= 9 ? fp8_sparse_mla::merge_kernel<9> : fp8_sparse_mla::merge_kernel<17>;
    LaunchKernel(dim3(static_cast<unsigned>(heads), static_cast<unsigned>(params.rows)), 128, out.device())
        .enable_pdl()(kernel, params);
  }

  /// \brief Split merge fused with W_UV into out [rows, heads * 256] (the o_proj input), cluster split-K form.
  static void merge_w_uv_cluster(
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView out,
      int64_t splits,
      double scale_log2) {
    using namespace host;
    using namespace fp8_sparse_mla;
    const bool wt = w_uv_d_contiguous(w);
    const int64_t heads = w.size(0);
    CHECK_HOST(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) == heads * kVDim)
        << "out: [rows, heads * 256] bf16";
    CHECK_HOST(out.size(0) <= 32) << "merge_w_uv cluster form: rows 1-32";
    const auto params = make_params(partial, stats, &w, out, splits, heads, scale_log2);
    const auto go = [&](auto kernel, size_t bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(dim3(8, static_cast<unsigned>(heads)), 128, out.device(), bytes).enable_pdl()(kernel, params);
    };
    const bool s9 = splits <= 9;
    if (params.rows <= 16) {
      if (wt)
        s9 ? go(merge_w_uv_cluster_kernel<1, 1, 9>, sizeof(ClusterSmem<1, 1>))
           : go(merge_w_uv_cluster_kernel<1, 1, 17>, sizeof(ClusterSmem<1, 1>));
      else
        s9 ? go(merge_w_uv_cluster_kernel<1, 0, 9>, sizeof(ClusterSmem<1, 0>))
           : go(merge_w_uv_cluster_kernel<1, 0, 17>, sizeof(ClusterSmem<1, 0>));
    } else {
      if (wt)
        s9 ? go(merge_w_uv_cluster_kernel<2, 1, 9>, sizeof(ClusterSmem<2, 1>))
           : go(merge_w_uv_cluster_kernel<2, 1, 17>, sizeof(ClusterSmem<2, 1>));
      else
        s9 ? go(merge_w_uv_cluster_kernel<2, 0, 9>, sizeof(ClusterSmem<2, 0>))
           : go(merge_w_uv_cluster_kernel<2, 0, 17>, sizeof(ClusterSmem<2, 0>));
    }
  }

  /// \brief Split merge fused with W_UV into out [rows, heads * 256], one CTA per (v slice, head, row).
  static void merge_w_uv_per_row(
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView out,
      int64_t splits,
      double scale_log2) {
    using namespace host;
    using namespace fp8_sparse_mla;
    const bool wt = w_uv_d_contiguous(w);
    const int64_t heads = w.size(0);
    CHECK_HOST(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) == heads * kVDim)
        << "out: [rows, heads * 256] bf16";
    const auto params = make_params(partial, stats, &w, out, splits, heads, scale_log2);
    const auto go = [&](auto kernel, size_t bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(
          dim3(static_cast<unsigned>(kVDim / kVs), static_cast<unsigned>(heads), static_cast<unsigned>(params.rows)),
          128,
          out.device(),
          bytes)
          .enable_pdl()(kernel, params);
    };
    const bool s9 = splits <= 9;
    if (wt)
      s9 ? go(merge_w_uv_per_row_kernel<1, 9>, sizeof(PerRowSmem<1>))
         : go(merge_w_uv_per_row_kernel<1, 17>, sizeof(PerRowSmem<1>));
    else
      s9 ? go(merge_w_uv_per_row_kernel<0, 9>, sizeof(PerRowSmem<0>))
         : go(merge_w_uv_per_row_kernel<0, 17>, sizeof(PerRowSmem<0>));
  }
};

}  // namespace sglang
