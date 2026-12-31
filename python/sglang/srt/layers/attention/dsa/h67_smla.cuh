// SPDX-License-Identifier: Apache-2.0
// H67: GLM-5.3-Flash sparse MLA decode core (TP4: 16 heads, nope-only latent 512, FP8 E4M3 Q and KV, top-k page
// table [rows, cols] of token slots from the DSA top-k, -1 = none) that reproduces trtllm-gen's FP8 P: per
// 128-token KV tile, P = e4m3_rn_satfinite(ex2(s * scale_log2 - m) * p_scale) with m the running max over the CTA's
// tiles (flag bit 2) or the split max, PV with FP8 P x FP8 V products in FP32 (FP8 -> FP16 is exact, mma.sync f16
// with FP32 accumulation: same products, accumulation order only).
// Adapted from sgl-nvidia-mega kimi_k31/dsa/sparse_mla6.cuh (K3.1, <= 8 heads, 576 B rows, FP16 P).
//
// Per query row r and split c (table columns [c*T, c*T+T)):
//   s[h, j]  = q[r, h, :] . kv[slot_j, :]                        FP8 x FP8 -> FP32 (mma.sync e4m3, FP32 acc)
//   valid j  : j < min(len[r], cols) and slot_j >= 0             (else the KV row is zeroed and s = -inf)
//   x[h, j]  = s * scale_log2 (bit 0: fma(s, scale_log2, -m) form, see below)
//   m        : tile max (bit 2: tile t of the split uses max over tiles 0..t; else the split max)
//   p[h, j]  = ex2.approx.ftz(x - m)
//   pq[h, j] = e4m3(p * p_scale) (bit 4: no quantization, FP16 P: the K3.1 reference variant)
//   l[h]     = sum_j (bit 1: pq ; else p * p_scale), FP32, tiles combined with alpha = ex2(m_t - m_last)
//   U[h, :]  = sum_j pq[h, j] * kv[slot_j, :]                    (unnormalized, FP32)
// Written: partial[r, c, h, :] = U (FP32) or (bit 3) bf16(U / l), stats[r, c, h] = (m, l).
// h67_merge: M = max_c m_c, w_c = ex2(m_c - M); out = sum_c w_c U_c / sum_c w_c l_c * out_scale -> BF16
//   (bit 3: sum_c w_c l_c bf16(U_c / l_c) / sum_c w_c l_c).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace h67_smla {

constexpr int kHeads = 16, kDim = 512;
constexpr int kPitch = kDim + 16;  // SMEM row bytes: 8 consecutive rows hit 8 distinct 16-byte bank groups

struct Params {
  const uint8_t* q;         // [rows, 16, 512] FP8 E4M3 (row stride q_stride bytes)
  const uint8_t* kv;        // [slots, 512] FP8 E4M3 (the pool viewed flat)
  const int32_t* selected;  // [rows, cols] slots, -1 = none (row stride sel_stride)
  const int32_t* lengths;   // [rows] valid columns
  float* partial;           // [rows, C, 16, 512] FP32 (bit 3: BF16 in the first half of each row's FP32 slots)
  float2* stats;            // [rows, C, 16] (m, l)
  int64_t q_stride, sel_stride, num_slots;
  int cols, splits, flags;
  float scale_log2, p_scale;
  unsigned long long* dbg;  // optional per-CTA timestamps [rows*splits][8] (globaltimer, ns)
  // Optional L2 prefetch of up to two static regions (the layer's o_proj and W_UV weights), spread over the CTAs and
  // issued before griddepcontrol.wait (weights are not predecessor data): they stream while the top-k finishes.
  const uint8_t* pf[2];
  int64_t pf_bytes[2];
  // H138 CM (cluster merge, run_cm): the row's splits form one cluster; the merged BF16 latent [rows, NH*512]
  // (= h67_merge's output, bit-identical) is written here instead of partial/stats.
  __nv_bfloat16* cm_out;
  int64_t cm_stride;
  float out_scale;
};
// H138 CM: per-CTA unnormalized partial and stats kept in SMEM for the in-cluster merge (DSMEM).
template <int NH>
struct CmSmem {
  float u[NH][512];
  float2 st[NH];
};
__device__ __forceinline__ void cm_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cm_map(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ float4 cm_ld4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float2 cm_ld2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

template <int T, int W, int NH = 16>
struct Smem {
  static constexpr int kPPitch = T * 2 + 16;  // FP16 P row bytes
  uint8_t kv[T][kPitch];
  uint8_t q[NH][kPitch];
  uint8_t p[NH][kPPitch];
  int32_t slot[T];
  float max[W][NH];
  float sum[W][NH];
  uint64_t bar[16];  // H121 B1 (flag 512): one mbarrier per (warp, 16-row m-tile) for the bulk KV row gather
};
template <int T, int W, int NH>
constexpr int cm_offset() { return (static_cast<int>(sizeof(Smem<T, W, NH>)) + 127) / 128 * 128; }

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// H121 B1: bulk (TMA-unit) copies of whole 512 B KV rows into SMEM, completion counted on an mbarrier.
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint64_t* b) {
  asm volatile(
      "{\n.reg .pred P;\nH121_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n"
      "@!P bra H121_WAIT;\n}" ::"r"(smem_addr(b))
      : "memory");
}
__device__ __forceinline__ void bulk_row(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(dst)),
      "l"(src), "r"(bytes), "r"(smem_addr(b))
      : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ int ld_coherent(const int32_t* p) {
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// ldmatrix.trans b16 word of FP8 V = (V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]) -> FP16 A words of dims d, d+1
// at tokens (k, k+1). Exact.
__device__ __forceinline__ void fp8_pairs_to_f16(uint32_t word, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b32 t; .reg .b16 a, b;\n"
      "prmt.b32 t, %2, 0, 0x3120;\n"
      "mov.b32 {a, b}, t;\n"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n"
      "cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(word));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// e4m3(x) rounded to nearest even, saturated to +-448, returned as the FP32 value (exactly representable in FP16).
__device__ __forceinline__ float q_e4m3(float x) {
  uint16_t b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(0.f), "f"(x));
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b));
  return __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xffffu)));
}

// W warps gather and score T / W tokens each (multiple of 16); every warp then runs P.V for 512 / W latent dims.
#if SGLANG_GLM53_TP_C1 == 8
template <int T, int W, int MB = 1, int NH = 16, bool CM = false, bool Direct = false, bool Reg = false, bool TP8 = false>
#elif SGLANG_GLM53_TP_C1 == 16
template <int T, int W, int MB = 1, int NH = 16, bool CM = false, bool Direct = false, bool Reg = false,
          int Pitch = (Direct && NH == 8) ? 16 : NH>
#else
template <int T, int W, int MB = 1, int NH = 16, bool CM = false, bool Direct = false, bool Reg = false>
#endif
__global__ void __launch_bounds__(32 * W, MB) h67_smla_kernel(const __grid_constant__ Params p) {
  static_assert(W == 4 || W == 8 || W == 16, "4, 8 or 16 warps");
  static_assert(T % (16 * W) == 0, "16-token m-tiles per warp");
  constexpr int kThreads = 32 * W, kTw = T / W, kMt = kTw / 16;
  constexpr int kNt = NH / 8;  // 8-head n-tiles: 2 at TP4 (16 heads/rank), 1 at TP8
  static_assert(NH == 8 || NH == 16, "8 or 16 heads per rank");
  constexpr int kDw = kDim / W;  // latent dims per warp in P.V (64 or 32)
  constexpr int kJ = kDw / 32;   // 32-dim blocks per warp (2 or 1)
  constexpr int kTiles = (T + 127) / 128;
  static_assert(kTiles <= 2, "at most 2 KV tiles of 128 per split");
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem<T, W, NH>& s = *reinterpret_cast<Smem<T, W, NH>*>(smem_raw);
  CmSmem<NH>& cm = *reinterpret_cast<CmSmem<NH>*>(smem_raw + cm_offset<T, W, NH>());
  const int split = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
#if SGLANG_GLM53_TP_C1 == 8
  static_assert(!Direct || ((NH == 16 || NH == 8) && W == 8 && (T == 128 || (TP8 && T == 256 && Reg)) && !CM));
#else
  static_assert(!Direct || ((NH == 16 || NH == 8) && W == 8 && T == 128 && !CM));
#endif
  static_assert(!Reg || Direct);
#if SGLANG_GLM53_TP_C1 == 8
  static_assert(!TP8 || (Direct && NH == 8));
  constexpr bool Split = Direct && NH == 8 && !TP8;
#elif SGLANG_GLM53_TP_C1 == 16
  // NH is the tensor-core tile height. Pitch is the number of physical heads
  // per split. TP4 can populate a 16-head pitch with two independent 8-head CTAs.
  static_assert(Pitch == NH || (Direct && NH == 8 && (Pitch == 4 || Pitch == 16)));
  constexpr bool Split = Pitch > NH;
#else
  constexpr bool Split = Direct && NH == 8;
#endif
  const int head0 = Split ? 8 * blockIdx.z : 0;
  int reg_slot = -1;
  unsigned reg_mask = 0;
  const int flags = Direct ? 609 : p.flags;
  const bool f_fma = flags & 1, f_lq = flags & 2, f_run = flags & 4, f_bfp = flags & 8, f_nq = flags & 16;
  const bool f_own = flags & 32, f_fold = flags & 64;
  unsigned long long* dbg = p.dbg && !head0 ? p.dbg + 8 * (static_cast<int64_t>(row) * p.splits + split) : nullptr;
  if (dbg && tid == 0) dbg[0] = gtimer();
  const bool f_bulk = flags & 512;
  static_assert(W * kMt <= 16, "B1: at most 16 m-tile barriers");
  if constexpr (Direct) {
#if SGLANG_GLM53_TP_C1 == 8
    if (lane == 0 || (kMt == 2 && lane == 16)) {
      mbar_init(&s.bar[warp * kMt + (lane / 16)], 1);
#else
    if (lane == 0) {
      mbar_init(&s.bar[warp], 1);
#endif
      mbar_init_fence();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
  } else {
    if (f_bulk && tid < W * kMt) mbar_init(&s.bar[tid], 1);
    if (f_bulk && tid == 0) mbar_init_fence();
  }

  pdl_trigger();
  if (!head0 && (p.pf_bytes[0] > 0 || p.pf_bytes[1] > 0)) {
    // CTA c of n prefetches [c*chunk, (c+1)*chunk) of each region, 32 KB per thread-issued request.
    const int64_t n = static_cast<int64_t>(gridDim.x) * gridDim.y, c = static_cast<int64_t>(row) * gridDim.x + split;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t total = p.pf_bytes[r];
      if (total <= 0) continue;
      const int64_t chunk = ((total + n - 1) / n + 15) / 16 * 16;
      const int64_t lo = c * chunk, hi = min(total, lo + chunk);
      for (int64_t a = lo + static_cast<int64_t>(tid) * 32768; a < hi; a += static_cast<int64_t>(kThreads) * 32768) {
        const int64_t b = min(hi - a, static_cast<int64_t>(32768));
        if (b >= 16) prefetch_l2(p.pf[r] + a, static_cast<uint32_t>(b & ~15ll));
      }
    }
  }
  pdl_wait();
  if (dbg && tid == 0) dbg[1] = gtimer();

  const int32_t* sel = p.selected + row * p.sel_stride + split * T;
  const uint8_t* q = p.q + row * p.q_stride + head0 * kDim;
  if constexpr (Direct) {
#if SGLANG_GLM53_TP_C1 == 8
    // The same warp reads 16 or 32 slots, validates them, and issues their bulk
#else
    // The same warp reads 16 slots, validates them, and issues their bulk
#endif
    // copies. Start Q movement before waiting for the page table.
#if SGLANG_GLM53_TP_C1 == 8
    const int j = warp * kTw + lane, col = split * T + j;
    const int raw = (lane < kTw && col < p.cols) ? ld_coherent(sel + j) : -1;
#else
    const int j = warp * 16 + lane, col = split * T + j;
    const int raw = (lane < 16 && col < p.cols) ? ld_coherent(sel + j) : -1;
#endif
    const int len = ld_coherent(p.lengths + row);
#pragma unroll
#if SGLANG_GLM53_TP_C1 == 16
    for (int c = tid; c < NH * (kDim / 16); c += kThreads) {
      auto* dst = &s.q[c / (kDim / 16)][(c % (kDim / 16)) * 16];
      if (Pitch >= NH || c < Pitch * (kDim / 16)) cp_async16(dst, q + c * 16);
      else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
#else
    for (int c = tid; c < NH * (kDim / 16); c += kThreads)
      cp_async16(&s.q[c / (kDim / 16)][(c % (kDim / 16)) * 16], q + c * 16);
#endif
    reg_slot = col < len && raw >= 0 && raw < p.num_slots ? raw : -1;
    if constexpr (!Reg) {
      if (lane < 16) s.slot[j] = reg_slot;
    }
    __syncwarp();
  } else {
    int slots_r[(T + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (T + kThreads - 1) / kThreads; ++i) {  // issued together with the length load
      const int j = tid + i * kThreads, col = split * T + j;
      slots_r[i] = (j < T && col < p.cols) ? ld_coherent(sel + j) : -1;
    }
    const int len = min(ld_coherent(p.lengths + row), p.cols);
#pragma unroll
    for (int i = 0; i < (T + kThreads - 1) / kThreads; ++i) {
      const int j = tid + i * kThreads, col = split * T + j, slot = slots_r[i];
      if (j < T) s.slot[j] = (col < len && slot >= 0 && slot < p.num_slots) ? slot : -1;
    }
    for (int c = tid; c < NH * (kDim / 16); c += kThreads) {
      cp_async16(&s.q[c / (kDim / 16)][(c % (kDim / 16)) * 16], q + c * 16);
    }
    __syncthreads();
  }
#if SGLANG_GLM53_TP_C1 == 8
  if constexpr (Direct && T == 256) {
    // One slot per lane. Two 16-row barriers allow QK on the first half
    // to overlap outstanding copies on the second half.
    cp_async_commit();
    constexpr unsigned full = 0xffffffffu;
    reg_mask = __ballot_sync(full, reg_slot >= 0);
    const int part = lane / 16;
    const unsigned vm = (reg_mask >> (16 * part)) & 0xffffu;
    auto* barrier = &s.bar[warp * 2 + part];
    if (lane == 16 * part) mbar_expect_tx(barrier, 512u * __popc(vm));
    __syncwarp();
    const int r0 = warp * 32;
    if (reg_slot >= 0)
      bulk_row(&s.kv[r0 + lane][0], p.kv + static_cast<int64_t>(reg_slot) * kDim, 512u, barrier);
    if (reg_mask != full) {
      for (unsigned mask = ~reg_mask; mask; mask &= mask - 1) {
        const int r = __ffs(mask) - 1;
        *reinterpret_cast<uint4*>(&s.kv[r0 + r][16 * lane]) = make_uint4(0, 0, 0, 0);
      }
    }
  } else if (f_bulk) {
#else
  if (f_bulk) {
#endif
    cp_async_commit();  // the Q group
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = warp * kTw + mt * 16;
      const int slot = Reg ? reg_slot : (lane < 16 ? s.slot[r0 + lane] : -1);
      const unsigned vm = __ballot_sync(0xffffffffu, slot >= 0);
      if constexpr (Reg) reg_mask = vm;
      if (lane == 0) mbar_expect_tx(&s.bar[warp * kMt + mt], 512u * __popc(vm));
      __syncwarp();
      if (slot >= 0) bulk_row(&s.kv[r0 + lane][0], p.kv + static_cast<int64_t>(slot) * kDim, 512u, &s.bar[warp * kMt + mt]);
      // Omit the sixteen per-row checks on the common full tile.
      if (!Reg || vm != 0xffffu) {
#pragma unroll
        for (int i = 0; i < 16 * (kDim / 16) / 32; ++i) {
          const int c = lane + 32 * i, r = c / (kDim / 16), col = (c % (kDim / 16)) * 16;
          if (!((vm >> r) & 1u)) *reinterpret_cast<uint4*>(&s.kv[r0 + r][col]) = make_uint4(0, 0, 0, 0);
        }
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
        cp_async16(&s.kv[r][col], p.kv + static_cast<int64_t>(slot) * kDim + col);
      } else {
        *reinterpret_cast<uint4*>(&s.kv[r][col]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  }
  }

  // S^T = K Q^T per m-tile: A = 16 KV rows x 32 bytes, B = Q^T (n-tile 0: heads 0-7, n-tile 1: heads 8-15).
  float acc[kMt][2][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[mt][0][e] = acc[mt][1][e] = 0.f;
  cp_async_wait<0>();
  __syncthreads();
  if (dbg && tid == 0) dbg[2] = gtimer();
  if (f_bulk) {
    // H121 B1: m-tile outer, each waits for its own 16 rows only; per accumulator the ks order is unchanged
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      mbar_wait0(&s.bar[warp * kMt + mt]);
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
        ldsm_x4(a, a_row + 32 * ks);
        mma_e4m3(acc[mt][0], a, qb[0][0], qb[0][1]);
        if constexpr (kNt > 1) mma_e4m3(acc[mt][1], a, qb[1][0], qb[1][1]);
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
        ldsm_x4(a, a_row + 32 * ks);
        mma_e4m3(acc[mt][0], a, qb[0][0], qb[0][1]);
        if constexpr (kNt > 1) mma_e4m3(acc[mt][1], a, qb[1][0], qb[1][1]);
      }
    }
  }

  // Per-thread values: m-tile mt, n-tile nt, element e: token r = warp*kTw + mt*16 + g + 8*(e>>1),
  // head = 8*nt + 2*t + (e&1).
  float sc[kMt][2][4];
  float mx[2][2];  // [nt][e&1]
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) mx[nt][0] = mx[nt][1] = -INFINITY;
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int r = warp * kTw + mt * 16 + g;
#if SGLANG_GLM53_TP_C1 == 8
    const bool v0 = Reg ? ((reg_mask >> (16 * mt + g)) & 1u) : s.slot[r] >= 0;
    const bool v1 = Reg ? ((reg_mask >> (16 * mt + g + 8)) & 1u) : s.slot[r + 8] >= 0;
#else
    const bool v0 = Reg ? ((reg_mask >> g) & 1u) : s.slot[r] >= 0;
    const bool v1 = Reg ? ((reg_mask >> (g + 8)) & 1u) : s.slot[r + 8] >= 0;
#endif
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool v = (e >> 1) ? v1 : v0;
        // f_fma: keep the raw score; the max is taken on raw scores and x = fma(s, scale, -m*scale).
        const float x = v ? (f_fma ? acc[mt][nt][e] : acc[mt][nt][e] * p.scale_log2) : -INFINITY;
        sc[mt][nt][e] = x;
        mx[nt][e & 1] = fmaxf(mx[nt][e & 1], x);
      }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k) mx[nt][k] = fmaxf(mx[nt][k], __shfl_xor_sync(0xffffffffu, mx[nt][k], o));
  if (g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      s.max[warp][8 * nt + 2 * t] = mx[nt][0];
      s.max[warp][8 * nt + 2 * t + 1] = mx[nt][1];
    }
  }
  __syncthreads();
  // Tile maxima: tile k covers warps [k*W/kTiles, (k+1)*W/kTiles) (128 tokens).
  constexpr int kWpt = W / kTiles;
  const int my_tile = warp / kWpt;
  float mt_max[kTiles][2][2];  // running max at tile k (f_run) or the split max, raw/scaled units as x
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int h = 8 * nt + 2 * t + k;
      float run = -INFINITY;
#pragma unroll
      for (int tl = 0; tl < kTiles; ++tl) {
        float tm = -INFINITY;
#pragma unroll
        for (int w = tl * kWpt; w < (tl + 1) * kWpt; ++w) tm = fmaxf(tm, s.max[w][h]);
        run = fmaxf(run, tm);
        mt_max[tl][nt][k] = f_own ? tm : run;  // own: each 128-token tile uses its own max (trtllm-gen)
      }
      if (!f_run && !f_own) {
#pragma unroll
        for (int tl = 0; tl < kTiles; ++tl) mt_max[tl][nt][k] = run;  // split max for every tile
      }
    }
  // exponent base per (nt, k) for this warp's tile, in the same units as x
  float ls[2][2];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) ls[nt][0] = ls[nt][1] = 0.f;
  __half* ph = reinterpret_cast<__half*>(&s.p[0][0]);
  constexpr int kPh = Smem<T, W, NH>::kPPitch / 2;
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float m = mt_max[0][nt][k];
#pragma unroll
      for (int tl = 1; tl < kTiles; ++tl)
        if (my_tile == tl) m = mt_max[tl][nt][k];
      const float u = m == -INFINITY ? 0.f : m;
      // f_fold: P * p_scale = ex2(x - m + log2(p_scale)) (trtllm-gen: FFMA2 with the scale folded into the bias)
      const float lsc = f_fold ? log2f(p.p_scale) : 0.f;
      const float nmu = f_fma ? fmaf(-u, p.scale_log2, lsc) : lsc - u;
      const int h = 8 * nt + 2 * t + k;
#if SGLANG_GLM53_TP_C1 == 8
      // The optimized single-tile conversion only covers 16 KV entries.
      // For 32-entry warps retain the original ordered softmax accumulation.
      if constexpr (Direct && kMt == 1) {
#else
      if constexpr (Direct) {
#endif
        const float lo = ex2(fmaf(sc[0][nt][k], p.scale_log2, nmu));
        const float hi = ex2(fmaf(sc[0][nt][k + 2], p.scale_log2, nmu));
        ls[nt][k] = lo + hi;
        // Round the pair together. Keep the original FP16 P.V dot product.
        uint16_t pair;
        uint32_t half2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(half2) : "h"(pair));
        const int i = h * kPh + warp * 16 + g;
        ph[i] = __ushort_as_half(half2);
        ph[i + 8] = __ushort_as_half(half2 >> 16);
      } else {
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int e = 2 * hi + k;
            const int r = warp * kTw + mt * 16 + g + 8 * hi;
            const float x = sc[mt][nt][e];
            const float pr = ex2(f_fma ? fmaf(x, p.scale_log2, nmu) : x + nmu);
            const float ps = f_fold ? pr : pr * p.p_scale;
            const float pq = f_nq ? ps : q_e4m3(ps);
            ls[nt][k] += f_lq ? pq : ps;
            ph[h * kPh + r] = __float2half_rn(pq);
          }
      }
    }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k) ls[nt][k] += __shfl_xor_sync(0xffffffffu, ls[nt][k], o);
  if (g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      s.sum[warp][8 * nt + 2 * t] = ls[nt][0];
      s.sum[warp][8 * nt + 2 * t + 1] = ls[nt][1];
    }
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[3] = gtimer();

  // U^T = V^T P^T per tile: warp w, latent dims [kDw*w, kDw*w + kDw); n-tiles = heads 0-7 / 8-15.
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
          for (int e = 0; e < 4; ++e) o[tl][j][hb][nt][e] = 0.f;
  // In Direct mode all eight issuing warps have already acquired their
  // own tile before both CTA-wide barriers preceding P.V.
  if (f_bulk && !Direct) {
#pragma unroll
    for (int b = 0; b < W * kMt; ++b) mbar_wait0(&s.bar[b]);
  }
  const uint8_t* v_row = &s.kv[(lane % 8) + 8 * ((lane / 8) & 1)][kDw * warp + 16 * (lane / 16)];
#pragma unroll
  for (int kk = 0; kk < T / 16; ++kk) {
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
      ldsm_x4_trans(r, v_row + 16 * kk * kPitch + 32 * j);
      uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
      fp8_pairs_to_f16(r[0], a0, a1);
      fp8_pairs_to_f16(r[1], a2, a3);
      fp8_pairs_to_f16(r[2], c0, c1);
      fp8_pairs_to_f16(r[3], c2, c3);
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        mma_f16(o[tl][j][0][nt], a0, a1, a2, a3, b[nt][0], b[nt][1]);
        mma_f16(o[tl][j][1][nt], c0, c1, c2, c3, b[nt][0], b[nt][1]);
      }
    }
  }

  // Combine tiles (alpha_t = ex2(m_t - m_last) with the running max; 1 otherwise) and write.
#if SGLANG_GLM53_TP_C1 == 16
  // Keep [row, split, Pitch, 512] partial and [row, split, Pitch, 2] stats layouts.
  const int64_t base = (static_cast<int64_t>(row) * p.splits + split) * Pitch + head0;
#else
  // Keep the same [row, split, 16, 512] partial and [row, split, 16, 2] stats layouts.
  const int64_t base = (static_cast<int64_t>(row) * p.splits + split) * (Split ? 16 : NH) + head0;
#endif
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int h = 8 * nt + 2 * t + k;
#if SGLANG_GLM53_TP_C1 == 16
      if (Pitch < NH && h >= Pitch) continue;
#endif
      float alpha[kTiles];
      float mlast = mt_max[kTiles - 1][nt][k];
      if (f_own) {
#pragma unroll
        for (int tl = 0; tl < kTiles - 1; ++tl) mlast = fmaxf(mlast, mt_max[tl][nt][k]);
      }
      float l = 0.f;
#pragma unroll
      for (int tl = 0; tl < kTiles; ++tl) {
        const float mtl = mt_max[tl][nt][k];
        float a = 1.f;
        if (kTiles > 1 && (f_run || f_own)) {
          a = (mtl == -INFINITY) ? 0.f : ex2(f_fma ? (mtl - mlast) * p.scale_log2 : mtl - mlast);
        }
        alpha[tl] = a;
        float lt = 0.f;
#pragma unroll
        for (int w = tl * kWpt; w < (tl + 1) * kWpt; ++w) lt += s.sum[w][h];
        l = (tl == 0) ? lt * a : l + lt * a;  // l = sum_t alpha_t l_t, tile order
      }
      const float inv_l = l > 0.f ? 1.f / l : 0.f;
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
          if constexpr (CM) {
            *reinterpret_cast<float2*>(&cm.u[h][dim]) = make_float2(v0, v1);
          } else if (f_bfp) {
            __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(p.partial + (base + h) * kDim);
            *reinterpret_cast<__nv_bfloat162*>(pb + dim) = __floats2bfloat162_rn(v0 * inv_l, v1 * inv_l);
          } else {
            *reinterpret_cast<float2*>(p.partial + (base + h) * kDim + dim) = make_float2(v0, v1);
          }
        }
      if (g == 0 && warp == 0) {
        // m in x units (raw score when f_fma: scaled at merge)
        if constexpr (CM) cm.st[h] = make_float2(mlast, l);
        else p.stats[base + h] = make_float2(mlast, l);
      }
    }
  if (dbg && tid == 0) dbg[4] = gtimer();
  if constexpr (CM) {
    // H138: the row's S = gridDim.x splits are one cluster (rank = split). After the cluster barrier, CTA c merges
    // groups of 4 latent values (h, 4q) for g = c, c + S, ... over the S splits' SMEM partials (DSMEM), in split
    // order with h67 merge_vals' exact expression forms, and writes bf16(acc * out_scale / den).
    cm_cluster_sync();
    const int S = gridDim.x;
    const bool cf_fma = p.flags & 1;
    constexpr int kGroups = NH * (kDim / 4);
    for (int gi = split + S * tid; gi < kGroups; gi += S * kThreads) {
      const int h = gi / (kDim / 4), d0 = 4 * (gi % (kDim / 4));
      const uint32_t ust = smem_addr(&cm.st[h]), uu = smem_addr(&cm.u[h][d0]);
      float2 st[16];
      float4 u[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        if (c < S) {
          st[c] = cm_ld2(cm_map(ust, c));
          u[c] = cm_ld4(cm_map(uu, c));
        }
      }
      float M = -INFINITY;
#pragma unroll
      for (int c = 0; c < 16; ++c)
        if (c < S) M = fmaxf(M, st[c].x);
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      float den = 0.f;
      if (M != -INFINITY) {
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const bool ok = c < S && st[c].x != -INFINITY;
          if (ok) {
            const float w = ex2(cf_fma ? (st[c].x - M) * p.scale_log2 : st[c].x - M);
            acc[0] += w * u[c].x; acc[1] += w * u[c].y;
            acc[2] += w * u[c].z; acc[3] += w * u[c].w;
            den += w * st[c].y;
          }
        }
      }
      const float sc = den > 0.f ? p.out_scale / den : 0.f;
      __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(acc[0] * sc, acc[1] * sc), __floats2bfloat162_rn(acc[2] * sc, acc[3] * sc)};
      *reinterpret_cast<uint2*>(p.cm_out + row * p.cm_stride + h * kDim + d0) = *reinterpret_cast<uint2*>(o2);
    }
    if (dbg && tid == 0) dbg[5] = gtimer();
    cm_cluster_sync();  // no CTA leaves while a peer may still read its SMEM
  }
}

// Merge NV consecutive latent values at d over the splits of (row, head) (base = row * splits * 16 + h): all stats
// loads first, then all partial loads (unrolled to kMaxSplits, predicated): no serial L2 round trips.
constexpr int kMaxSplits = 17;
// KS: compile-time split bound (9 for T256, 17 for T128). Every load is issued unconditionally (invalid splits read
// split 0 and get weight 0), so all KS stats and KS * NV/4 partial loads are in flight at once.
template <int NV, int KS>
__device__ __forceinline__ float merge_vals(const float* partial, const float2* stats, int64_t base, int splits, int d,
                                            bool f_fma, bool f_bfp, float scale_log2, float (&acc)[NV], int nh) {
  float2 st[KS];
#pragma unroll
  for (int c = 0; c < KS; ++c) st[c] = stats[base + (c < splits ? c : 0) * nh];
  float M = -INFINITY;
#pragma unroll
  for (int c = 0; c < KS; ++c)
    if (c < splits) M = fmaxf(M, st[c].x);
#pragma unroll
  for (int e = 0; e < NV; ++e) acc[e] = 0.f;
  float den = 0.f;
  if (f_bfp) {
    uint4 u[KS][NV / 8 > 0 ? NV / 8 : 1];  // NV 4 (H138): FP32 partials only
#pragma unroll
    for (int c = 0; c < KS; ++c) {
      const __nv_bfloat16* pb =
          reinterpret_cast<const __nv_bfloat16*>(partial + (base + (c < splits ? c : 0) * nh) * kDim) + d;
#pragma unroll
      for (int e = 0; e < NV / 8; ++e) u[c][e] = *reinterpret_cast<const uint4*>(pb + 8 * e);
    }
    if (M == -INFINITY) return 0.f;
#pragma unroll
    for (int c = 0; c < KS; ++c) {
      const bool ok = c < splits && st[c].x != -INFINITY;
      const float w = ok ? ex2(f_fma ? (st[c].x - M) * scale_log2 : st[c].x - M) : 0.f;
      const float wl = w * st[c].y;
#pragma unroll
      for (int e = 0; e < NV / 8; ++e) {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u[c][e]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(b2[i]);
          if (ok) {
            acc[8 * e + 2 * i] += wl * f.x;
            acc[8 * e + 2 * i + 1] += wl * f.y;
          }
        }
      }
      if (ok) den += wl;
    }
  } else {
    float4 u[KS][NV / 4];
#pragma unroll
    for (int c = 0; c < KS; ++c) {
      const float* pp = partial + (base + (c < splits ? c : 0) * nh) * kDim + d;
#pragma unroll
      for (int e = 0; e < NV / 4; ++e) u[c][e] = *reinterpret_cast<const float4*>(pp + 4 * e);
    }
    if (M == -INFINITY) return 0.f;
#pragma unroll
    for (int c = 0; c < KS; ++c) {
      const bool ok = c < splits && st[c].x != -INFINITY;
      if (ok) {  // same per-split order and roundings as before: acc += w * u, den += w * l
        const float w = ex2(f_fma ? (st[c].x - M) * scale_log2 : st[c].x - M);
#pragma unroll
        for (int e = 0; e < NV / 4; ++e) {
          acc[4 * e] += w * u[c][e].x; acc[4 * e + 1] += w * u[c][e].y;
          acc[4 * e + 2] += w * u[c][e].z; acc[4 * e + 3] += w * u[c][e].w;
        }
        den += w * st[c].y;
      }
    }
  }
  return den;
}

struct MergeParams {
  const float* partial;
  const float2* stats;
  __nv_bfloat16* out;  // [rows, 16, 512] (row stride out_stride elements)
  int64_t out_stride;
  int splits, flags;
  float out_scale, scale_log2;
  int heads;
};

// One CTA per (head, row), 128 threads x 4 dims.
template <int KS, int NV = 8>
__global__ void __launch_bounds__(128) h67_merge_kernel(const __grid_constant__ MergeParams p) {
  const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const bool f_fma = p.flags & 1, f_bfp = p.flags & 8;
  pdl_trigger();
  pdl_wait();
  const int64_t base = static_cast<int64_t>(row) * p.splits * p.heads + h;
  if constexpr (NV == 4) {
    // H138 (merge flag 4096, FP32 partials): 128 threads x 4 dims, same per-value expressions (bit-identical)
    float acc4[4];
    const float den = merge_vals<4, KS>(p.partial, p.stats, base, p.splits, 4 * tid, f_fma, false, p.scale_log2, acc4, p.heads);
    const float sc = den > 0.f ? p.out_scale / den : 0.f;
    __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(acc4[0] * sc, acc4[1] * sc), __floats2bfloat162_rn(acc4[2] * sc, acc4[3] * sc)};
    *reinterpret_cast<uint2*>(p.out + row * p.out_stride + h * kDim + 4 * tid) = *reinterpret_cast<uint2*>(o2);
    return;
  }
  float acc[8];
  // 64 threads x 8 dims (bf16 partials need 8-wide loads)
  const float den = tid < 64 ? merge_vals<8, KS>(p.partial, p.stats, base, p.splits, 8 * tid, f_fma, f_bfp, p.scale_log2, acc, p.heads) : 0.f;
  if (tid < 64) {
    const float sc = den > 0.f ? p.out_scale / den : 0.f;
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int e = 0; e < 4; ++e) ob[e] = __floats2bfloat162_rn(acc[2 * e] * sc, acc[2 * e + 1] * sc);
    *reinterpret_cast<uint4*>(p.out + row * p.out_stride + h * kDim + 8 * tid) = o;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// h67_mvc: split merge + W_UV (the absorbed value projection) in one kernel, the o_proj input as output.
// Grid (8 latent chunks of 64, 16 heads), cluster (8, 1, 1) = one head; 128 threads. CTA (k, h):
//   pre-wait: its W_UV slice w[h, 64k:64k+64, 0:256] (BF16, 32 KB) -> SMEM (weights only; no predecessor data)
//   O[r, h, d] = bf16(sum_c w_c U_c[d] / sum_c w_c l_c * out_scale)  for d in the chunk (= h67_merge, bit-identical)
//   Y_k[r, v]  = sum_{d in chunk} O[r, h, d] * w[h, d, v]             (mma.sync bf16, FP32 accumulation)
//   cluster sync; CTA k reduces v in [32k, 32k+32) over the 8 chunks in rank order (DSMEM) -> bf16 out[r, h*256+v]
// Same roundings as stock (BF16 latent, FP32-accumulated BF16 bmm output); accumulation order only.
struct MvcParams {
  const float* partial;
  const float2* stats;
  const __nv_bfloat16* w;  // [16, 512, 256] BF16 (v contiguous)
  __nv_bfloat16* out;      // [rows, 4096] (row stride out_stride)
  int64_t out_stride;
  int rows, splits, flags;
  float out_scale, scale_log2;
  unsigned long long* dbg;  // optional [16*8][8] globaltimer stamps
  int heads;
};

constexpr int kV = 256, kChunk = 64, kWPitch = kV + 8, kAPitch = kChunk + 8;

template <int MT, int WT>
struct MvcSmem {
  // WT = 0: w[d][v] (v contiguous); WT = 1: w[v][d] (d contiguous, the transposed-view layout)
  __nv_bfloat16 w[WT ? kV : kChunk][WT ? kAPitch : kWPitch];
  __nv_bfloat16 a[16 * MT][kAPitch];
  float y[16 * MT][kV];
};

__device__ __forceinline__ void ldsm_x4_p(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans_p(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_map(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}

template <int MT, int WT, int KS>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(128) h67_mvc_kernel(const __grid_constant__ MvcParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  MvcSmem<MT, WT>& s = *reinterpret_cast<MvcSmem<MT, WT>*>(smem_raw);
  const int k = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  const bool f_fma = p.flags & 1, f_bfp = p.flags & 8;
  unsigned long long* dbg = p.dbg ? p.dbg + 8 * (h * 8 + k) : nullptr;
  if (dbg && tid == 0) dbg[0] = gtimer();
  pdl_trigger();
  if constexpr (WT == 0) {
    // W slice: 64 rows (d) x 512 B (v)
    const __nv_bfloat16* wsrc = p.w + (static_cast<int64_t>(h) * kDim + kChunk * k) * kV;
#pragma unroll
    for (int i = 0; i < kChunk * kV / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kV / 8), col = (c % (kV / 8)) * 8;
      cp_async16(&s.w[r][col], wsrc + r * kV + col);
    }
  } else {
    // W slice: 256 rows (v) x 128 B (d chunk); physical [h][v][512]
    const __nv_bfloat16* wsrc = p.w + static_cast<int64_t>(h) * kDim * kV + kChunk * k;
#pragma unroll
    for (int i = 0; i < kChunk * kV / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kChunk / 8), col = (c % (kChunk / 8)) * 8;
      cp_async16(&s.w[r][col], wsrc + static_cast<int64_t>(r) * kDim + col);
    }
  }
  cp_async_commit();
  pdl_wait();
  if (dbg && tid == 0) dbg[1] = gtimer();
  // merge: thread -> (row tid/8 (+16 m), 8 dims at 8*(tid%8))
  const int dl = 8 * (tid % 8), d = kChunk * k + dl;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = tid / 8 + 16 * m;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float den = 0.f;
    if (r < p.rows) {
      const int64_t base = static_cast<int64_t>(r) * p.splits * p.heads + h;
      den = merge_vals<8, KS>(p.partial, p.stats, base, p.splits, d, f_fma, f_bfp, p.scale_log2, acc, p.heads);
    }
    const float sc = den > 0.f ? p.out_scale / den : 0.f;
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int e = 0; e < 4; ++e) ob[e] = __floats2bfloat162_rn(acc[2 * e] * sc, acc[2 * e + 1] * sc);
    *reinterpret_cast<uint4*>(&s.a[r][dl]) = o;
  }
  if (dbg && tid == 0) dbg[2] = gtimer();
  cp_async_wait<0>();
  __syncthreads();
  if (dbg && tid == 0) dbg[3] = gtimer();
  // Y_k = A (rows x 64) . W (64 x 256): warp w -> v [64w, 64w+64) = 8 n-tiles
  float acc[MT][8][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.f;
  const int mi = lane / 8, lr = lane % 8;
#pragma unroll
  for (int ks = 0; ks < kChunk / 16; ++ks) {
    uint32_t b[8][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t r4[4];
      if constexpr (WT == 0) {
        ldsm_x4_trans_p(r4, smem_addr(&s.w[16 * ks + (mi & 1) * 8 + lr][64 * warp + 16 * np + (mi >> 1) * 8]));
      } else {
        ldsm_x4_p(r4, smem_addr(&s.w[64 * warp + 16 * np + (mi >> 1) * 8 + lr][16 * ks + (mi & 1) * 8]));
      }
      b[2 * np][0] = r4[0]; b[2 * np][1] = r4[1]; b[2 * np + 1][0] = r4[2]; b[2 * np + 1][1] = r4[3];
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a[4];
      ldsm_x4_p(a, smem_addr(&s.a[16 * m + (mi & 1) * 8 + lr][16 * ks + (mi >> 1) * 8]));
#pragma unroll
      for (int n = 0; n < 8; ++n) mma_bf16(acc[m][n], a, b[n][0], b[n][1]);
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
  if (dbg && tid == 0) dbg[4] = gtimer();
  cluster_sync_all();
  if (dbg && tid == 0) dbg[5] = gtimer();
  // reduce v in [32k, 32k+32): thread -> (row tid/8 (+16 m), 4 values at 32k + 4*(tid%8))
  const int v0 = 32 * k + 4 * (tid % 8);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = tid / 8 + 16 * m;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint32_t local = smem_addr(&s.y[r][v0]);
#pragma unroll
    for (int rk = 0; rk < 8; ++rk) {
      const float4 x = ld_dsmem_f4(cluster_map(local, rk));
      sum.x += x.x; sum.y += x.y; sum.z += x.z; sum.w += x.w;
    }
    if (r < p.rows) {
      __nv_bfloat16* o = p.out + r * p.out_stride + h * kV + v0;
      *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(sum.x, sum.y);
      *reinterpret_cast<__nv_bfloat162*>(o + 2) = __floats2bfloat162_rn(sum.z, sum.w);
    }
  }
  if (dbg && tid == 0) dbg[6] = gtimer();
  cluster_sync_all();
  if (dbg && tid == 0) dbg[7] = gtimer();
}

// ---------------------------------------------------------------------------------------------------------------
// H138 h67_uv: W_UV on the merged BF16 latent written by the CM core (no merge, no cluster). Grid (8 v-slices of 32,
// heads), 128 threads; warp w -> v in [32j + 8w, 32j + 8w + 8). Pre-wait: w[h, :, 32j:32j+32] -> SMEM. Then the
// latent O[r, h, :] (rows <= 16; zero rows above) -> SMEM, and per 64-dim chunk k: Y_k = mma chain over its 4
// k-steps from 0 (= h67_mvc's per-CTA Y_k), out = bf16(((0 + Y_0) + Y_1) + ... + Y_7) (= h67_mvc's rank-order
// DSMEM reduce). Bit-identical to h67_mvc.
struct UvParams {
  const __nv_bfloat16* a;  // [rows, heads*512] BF16 (row stride a_stride)
  const __nv_bfloat16* w;  // [heads, 512, 256] BF16
  __nv_bfloat16* out;      // [rows, heads*256] (row stride out_stride)
  int64_t a_stride, out_stride;
  int rows;
  unsigned long long* dbg;  // optional [heads*8][8] globaltimer stamps
};
constexpr int kUvV = 32, kUvWPitch = kUvV + 8, kUvAPitch = kDim + 8;
template <int WT>
struct UvSmem {
  __nv_bfloat16 w[WT ? kUvV : kDim][WT ? kUvAPitch : kUvWPitch];
  __nv_bfloat16 a[16][kUvAPitch];
};
template <int WT>
__global__ void __launch_bounds__(128) h67_uv_kernel(const __grid_constant__ UvParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  UvSmem<WT>& s = *reinterpret_cast<UvSmem<WT>*>(smem_raw);
  const int j = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  unsigned long long* dbg = p.dbg ? p.dbg + 8 * (h * 8 + j) : nullptr;
  if (dbg && tid == 0) dbg[0] = gtimer();
  pdl_trigger();
  if constexpr (WT == 0) {
    // 512 rows (d) x 64 B (v slice); physical [h][d][256]
    const __nv_bfloat16* wsrc = p.w + static_cast<int64_t>(h) * kDim * kV + kUvV * j;
#pragma unroll
    for (int i = 0; i < kDim * kUvV / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kUvV / 8), col = (c % (kUvV / 8)) * 8;
      cp_async16(&s.w[r][col], wsrc + static_cast<int64_t>(r) * kV + col);
    }
  } else {
    // 32 rows (v) x 1 KB (d); physical [h][v][512]
    const __nv_bfloat16* wsrc = p.w + (static_cast<int64_t>(h) * kV + kUvV * j) * kDim;
#pragma unroll
    for (int i = 0; i < kDim * kUvV / 8 / 128; ++i) {
      const int c = tid + 128 * i, r = c / (kDim / 8), col = (c % (kDim / 8)) * 8;
      cp_async16(&s.w[r][col], wsrc + static_cast<int64_t>(r) * kDim + col);
    }
  }
  cp_async_commit();
  pdl_wait();
  if (dbg && tid == 0) dbg[1] = gtimer();
  // latent rows: 16 x 64 chunks of 16 B
#pragma unroll
  for (int i = 0; i < 16 * (kDim / 8) / 128; ++i) {
    const int c = tid + 128 * i, r = c / (kDim / 8), col = (c % (kDim / 8)) * 8;
    if (r < p.rows) cp_async16(&s.a[r][col], p.a + r * p.a_stride + h * kDim + col);
    else *reinterpret_cast<uint4*>(&s.a[r][col]) = make_uint4(0, 0, 0, 0);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  if (dbg && tid == 0) dbg[2] = gtimer();
  const int mi = lane / 8, lr = lane % 8;
  float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kDim / kChunk; ++k) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kp = 0; kp < kChunk / 32; ++kp) {  // two 16-deep k-steps per x4 B load
      const int d0 = kChunk * k + 32 * kp;
      uint32_t r4[4];
      if constexpr (WT == 0) {
        ldsm_x4_trans_p(r4, smem_addr(&s.w[d0 + 8 * mi + lr][8 * warp]));
      } else {
        ldsm_x4_p(r4, smem_addr(&s.w[8 * warp + lr][d0 + 8 * mi]));
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t a[4];
        ldsm_x4_p(a, smem_addr(&s.a[(mi & 1) * 8 + lr][d0 + 16 * q + (mi >> 1) * 8]));
        mma_bf16(acc, a, r4[2 * q], r4[2 * q + 1]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sum[e] += acc[e];
  }
  const int v = h * kV + kUvV * j + 8 * warp + 2 * t;
  if (g < p.rows)
    *reinterpret_cast<__nv_bfloat162*>(p.out + g * p.out_stride + v) = __floats2bfloat162_rn(sum[0], sum[1]);
  if (g + 8 < p.rows)
    *reinterpret_cast<__nv_bfloat162*>(p.out + (g + 8) * p.out_stride + v) = __floats2bfloat162_rn(sum[2], sum[3]);
  if (dbg && tid == 0) dbg[3] = gtimer();
}

// ---------------------------------------------------------------------------------------------------------------
// H138 h67_muv: split merge + W_UV in one kernel with no cluster and no split-K: grid (256/VS v-slices, heads, rows),
// 128 threads. CTA (j, h, r): pre-wait w[h, :, VS*j : VS*j+VS] -> SMEM; then thread t merges latent dims [4t, 4t+4)
// of (r, h) from the FP32 partials (merge_vals<4>: h67_merge's per-value expressions) -> BF16 A row 0 (rows 1-15 of
// the m16 tile read a zero row); per 64-dim chunk an m16n8k16 chain from 0, out = bf16(((0+Y0)+Y1)..+Y7) for row 0.
// Bit-identical to h67_mvc (each mma output element depends only on its own row and column).
struct MuvParams {
  const float* partial;
  const float2* stats;
  const __nv_bfloat16* w;  // [heads, 512, 256] BF16
  __nv_bfloat16* out;      // [rows, heads*256] (row stride out_stride)
  int64_t out_stride;
  int splits, flags;
  float out_scale, scale_log2;
  int heads;
};
// Six-query TP4 has exactly 17 splits. Distribute the summary statistics
// and exp2 over one warp instead of evaluating all 17 in each thread.
// Keep the sum over K tiles in ascending order, including skipped entries.
#if SGLANG_GLM53_TP_C1 == 8 || SGLANG_GLM53_TP_C1 == 16
template<int NH = 16>
#endif
__device__ __forceinline__ float merge17(const MuvParams& p, int base, int d, float (&acc)[4]) {
#if SGLANG_GLM53_TP_C1 == 8 || SGLANG_GLM53_TP_C1 == 16
  constexpr int NS = 17;
#else
  constexpr int NH = 16, NS = 17;
#endif
  const int lane = threadIdx.x % 32;
  const float2 st = lane < NS ? p.stats[base + lane * NH] : make_float2(-INFINITY, 0.f);
  float4 val[NS];
#pragma unroll
  for (int c = 0; c < NS; ++c) {
    const float* src = p.partial + (base + c * NH) * kDim + d;
    // Keep every independent L2 read in flight before the warp reduction.
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(val[c].x), "=f"(val[c].y), "=f"(val[c].z), "=f"(val[c].w)
                 : "l"(src) : "memory");
  }
  __syncwarp();
  float mx = st.x;
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, bit));
  float weight = st.x == -INFINITY ? -1.f : ex2((st.x - mx) * p.scale_log2);
  float den = 0.f;
  acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
  for (int c = 0; c < NS; ++c) {
    const float w = __shfl_sync(0xffffffffu, weight, c);
    const float l = __shfl_sync(0xffffffffu, st.y, c);
    if (w >= 0.f) {
      acc[0] += w * val[c].x;
      acc[1] += w * val[c].y;
      acc[2] += w * val[c].z;
      acc[3] += w * val[c].w;
      den += w * l;
    }
  }
  return den;
#if SGLANG_GLM53_C1
}

#if SGLANG_GLM53_TP_C1 == 4
// Exact split order, fixed physical pitches for GLM Flash TP4.
#else
// Exact split order, fixed physical pitches for GLM Flash.
#endif
// Tail and all-masked splits produce a finite zero numerator.
#if SGLANG_GLM53_TP_C1 == 4
template<int S>
#else
template<int S, int NH = 16>
#endif
__device__ __forceinline__ float tp4_fold(const MuvParams& p, int base, int d, float (&acc)[4]) {
  const int lane = threadIdx.x % 32;
#if SGLANG_GLM53_TP_C1 == 4
  const float2 st = lane < S ? p.stats[base + lane*16] : make_float2(-INFINITY, 0.f);
#else
  const float2 st = lane < S ? p.stats[base + lane*NH] : make_float2(-INFINITY, 0.f);
#endif
  float mx = st.x;
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, bit));
  const float scale = st.x == -INFINITY ? 0.f : ex2((st.x - mx) * p.scale_log2);
  float den = 0.f;
  float2 a = make_float2(0.f, 0.f), b = a;
  // Keep one group of adjacent splits in flight. The second half
  // is issued as the first vector accumulators are consumed.
#pragma unroll
  for (int tile = 0; tile < S; tile += 9) {
    float4 val[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      if (tile + i < S) {
#if SGLANG_GLM53_TP_C1 == 4
        const float* src = p.partial + (base + (tile + i) * 16) * kDim + d;
#else
        const float* src = p.partial + (base + (tile + i) * NH) * kDim + d;
#endif
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(val[i].x), "=f"(val[i].y), "=f"(val[i].z), "=f"(val[i].w)
            : "l"(src) : "memory");
      }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      if (tile + i < S) {
        const float w = __shfl_sync(0xffffffffu, scale, tile + i);
        const float l = __shfl_sync(0xffffffffu, st.y, tile + i);
        const auto w2 = make_float2(w, w);
        a = __ffma2_rn(w2, make_float2(val[i].x, val[i].y), a);
        b = __ffma2_rn(w2, make_float2(val[i].z, val[i].w), b);
        den += w * l;
      }
    }
  }
  acc[0] = a.x; acc[1] = a.y; acc[2] = b.x; acc[3] = b.y;
  return den;
}

// The immutable W_UV is laid out once in m16n8k16 B-fragment order.
// One warp then reads 8 output columns via 16 coalesced uint4 loads.
// Predicated reads before the grid dependency wait only touch W_UV,
// never the predecessor's partials or softmax statistics.
#if SGLANG_GLM53_TP_C1 == 4
template<int R, int VS, int Merge>
#elif SGLANG_GLM53_TP_C1 == 8
template<int R, int VS, int Merge, int NH = 16, int S = 17>
#else
template<int R, int VS, int Merge, int NH = 16>
#endif
__global__ void __launch_bounds__(128 * R > 4 * VS ? 128 * R : 4 * VS)
h67_reg_muv(const __grid_constant__ MuvParams p) {
  static_assert(VS == 32 || VS == 64);
  static_assert(R >= 1 && R <= 3);
#if SGLANG_GLM53_TP_C1 == 8
  static_assert((NH == 8 || NH == 16) && (S == 17 || (S == 9 && Merge == 1)));
#endif
  __shared__ __align__(128) __nv_bfloat16 a[R+1][kUvAPitch];
  const int j = blockIdx.x, h = blockIdx.y, r = blockIdx.z * R;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int row = tid / 128, x = tid % 128;
  const int g = lane / 4, t = lane % 4;
  pdl_trigger();
  constexpr int NK = kDim / 32;
  uint4 b[NK];
  if (warp < VS / 8) {
    const int tile = (kV * h + VS * j) / 8 + warp;
    const uint4* w = reinterpret_cast<const uint4*>(p.w) + tile * NK * 32 + lane;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(b[k].x), "=r"(b[k].y), "=r"(b[k].z), "=r"(b[k].w)
                   : "l"(w + k * 32) : "memory");
    }
  }
  if (tid < kUvAPitch / 8) *reinterpret_cast<uint4*>(&a[R][8 * tid]) = make_uint4(0,0,0,0);
  pdl_wait();
  if (row < R) {
#if SGLANG_GLM53_TP_C1 == 4
    const int base = (r + row) * 17 * 16 + h;
#elif SGLANG_GLM53_TP_C1 == 8
    const int base = (r + row) * S * NH + h;
#else
    const int base = (r + row) * 17 * NH + h;
#endif
    float v[4], den;
#if SGLANG_GLM53_TP_C1 == 4
    if constexpr (Merge == 0) den = merge17(p, base, 4 * x, v);
    else if constexpr (Merge == 1) den = tp4_fold<17>(p, base, 4 * x, v);
    else den = merge_vals<4,17>(p.partial, p.stats, base, 17, 4 * x, true, false, p.scale_log2, v, 16);
#elif SGLANG_GLM53_TP_C1 == 8
    if constexpr (Merge == 0) den = merge17<NH>(p, base, 4 * x, v);
    else if constexpr (Merge == 1) den = tp4_fold<S, NH>(p, base, 4 * x, v);
    else den = merge_vals<4,S>(p.partial, p.stats, base, S, 4 * x, true, false, p.scale_log2, v, NH);
#else
    if constexpr (Merge == 0) den = merge17<NH>(p, base, 4 * x, v);
    else if constexpr (Merge == 1) den = tp4_fold<17, NH>(p, base, 4 * x, v);
    else den = merge_vals<4,17>(p.partial, p.stats, base, 17, 4 * x, true, false, p.scale_log2, v, NH);
#endif
    const float sc = den > 0.f ? p.out_scale / den : 0.f;
    __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(v[0]*sc,v[1]*sc),
                            __floats2bfloat162_rn(v[2]*sc,v[3]*sc)};
    *reinterpret_cast<uint2*>(&a[row][4*x]) = *reinterpret_cast<uint2*>(o2);
  }
  __syncthreads();
  if (warp >= VS / 8) return;
  // Full-warp matrix loads. The first R rows contain merged latents.
  // The remaining rows map to the same read-only zero row.
  const int mi = lane / 8, lr = lane % 8, ar = min((mi & 1) * 8 + lr, R);
  float sx=0.f, sy=0.f;
#pragma unroll
  for (int c=0; c<kDim / kChunk; ++c) {
    float acc[4] = {};
#pragma unroll
    for (int i=0; i<kChunk/32; ++i) {
      const int k = c*(kChunk/32)+i;
      uint32_t a0[4], a1[4];
      ldsm_x4_p(a0, smem_addr(&a[ar][32*k + (mi >> 1)*8]));
      ldsm_x4_p(a1, smem_addr(&a[ar][32*k + (mi >> 1)*8 + 16]));
      mma_bf16(acc, a0, b[k].x, b[k].y);
      mma_bf16(acc, a1, b[k].z, b[k].w);
    }
    sx += acc[0];
    sy += acc[1];
  }
  if (g < R) {
    const int v = h * kV + VS * j + 8 * warp + 2 * t;
    *reinterpret_cast<__nv_bfloat162*>(p.out + (r+g)*p.out_stride + v) = __floats2bfloat162_rn(sx,sy);
  }
#endif
}

// TP4 six-row verify: load each 64x512 weight slice once for R rows.
// Each 128-thread group merges one latent row. All 8 projection warps
// use all R live rows in their MMA tile, retaining the original split order.
template <int VS, int WT, int R = 1>
struct MuvSmem {
  __nv_bfloat16 w[WT ? VS : kDim][WT ? kUvAPitch : VS + 8];
  __nv_bfloat16 a[R + 1][kUvAPitch];  // R merged latents, then the zero row
};
template <int VS, int WT, int KS, int R = 1, bool WM = false>
__global__ void __launch_bounds__(128 * R) h67_muv_kernel(const __grid_constant__ MuvParams p) {
  static_assert(VS == 32 || VS == 64, "v slice 32 or 64");
  static_assert(R == 1 || ((R == 2 || R == 3) && WT == 1 && VS == 64));
  constexpr int kNtw = R == 1 ? VS / 32 : 1;  // 8-wide n-tiles per warp
  extern __shared__ __align__(128) uint8_t smem_raw[];
  MuvSmem<VS, WT, R>& s = *reinterpret_cast<MuvSmem<VS, WT, R>*>(smem_raw);
  const int j = blockIdx.x, h = blockIdx.y, r = blockIdx.z * R, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int row = tid / 128, x = tid % 128;
  const int g = lane / 4, t = lane % 4;
  const bool f_fma = p.flags & 1;
  pdl_trigger();
  if constexpr (WT == 0) {
    const __nv_bfloat16* wsrc = p.w + static_cast<int64_t>(h) * kDim * kV + VS * j;
#pragma unroll
    for (int i = 0; i < kDim * VS / 8 / 128; ++i) {
      const int c = tid + 128 * i, rr = c / (VS / 8), col = (c % (VS / 8)) * 8;
      cp_async16(&s.w[rr][col], wsrc + static_cast<int64_t>(rr) * kV + col);
    }
  } else {
    const __nv_bfloat16* wsrc = p.w + (static_cast<int64_t>(h) * kV + VS * j) * kDim;
#pragma unroll
    for (int c = tid; c < kDim * VS / 8; c += 128 * R) {
      const int rr = c / (kDim / 8), col = (c % (kDim / 8)) * 8;
      cp_async16(&s.w[rr][col], wsrc + static_cast<int64_t>(rr) * kDim + col);
    }
  }
  cp_async_commit();
  for (int c = tid; c < kUvAPitch / 8; c += 128 * R) *reinterpret_cast<uint4*>(&s.a[R][8 * c]) = make_uint4(0, 0, 0, 0);
  pdl_wait();
  {
    float acc[4];
    const int64_t base = static_cast<int64_t>(r + row) * p.splits * p.heads + h;
    const float den = WM ? merge17(p, static_cast<int>(base), 4 * x, acc)
                         : merge_vals<4, KS>(p.partial, p.stats, base, p.splits, 4 * x, f_fma, false, p.scale_log2, acc, p.heads);
    const float sc = den > 0.f ? p.out_scale / den : 0.f;
    __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(acc[0] * sc, acc[1] * sc), __floats2bfloat162_rn(acc[2] * sc, acc[3] * sc)};
    *reinterpret_cast<uint2*>(&s.a[row][4 * x]) = *reinterpret_cast<uint2*>(o2);
  }
  cp_async_wait<0>();
  __syncthreads();
  // In R=3 the last four warps only participate in the merge.
  // There are no CTA barriers or dependent shared-memory stores below.
  if (warp >= VS / (8 * kNtw)) return;
  const int mi = lane / 8, lr = lane % 8;
  const int arow = min((mi & 1) * 8 + lr, R);
  float sum[kNtw][4];
#pragma unroll
  for (int n = 0; n < kNtw; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) sum[n][e] = 0.f;
#pragma unroll
  for (int k = 0; k < kDim / kChunk; ++k) {
    float acc[kNtw][4];
#pragma unroll
    for (int n = 0; n < kNtw; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
#pragma unroll
    for (int kp = 0; kp < kChunk / 32; ++kp) {
      const int d0 = kChunk * k + 32 * kp;
      uint32_t a[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q) ldsm_x4_p(a[q], smem_addr(&s.a[arow][d0 + 16 * q + (mi >> 1) * 8]));
#pragma unroll
      for (int n = 0; n < kNtw; ++n) {
        const int v0 = 8 * (kNtw * warp + n);
        uint32_t r4[4];
        if constexpr (WT == 0) {
          ldsm_x4_trans_p(r4, smem_addr(&s.w[d0 + 8 * mi + lr][v0]));
        } else {
          ldsm_x4_p(r4, smem_addr(&s.w[v0 + lr][d0 + 8 * mi]));
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) mma_bf16(acc[n], a[q], r4[2 * q], r4[2 * q + 1]);
      }
    }
#pragma unroll
    for (int n = 0; n < kNtw; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) sum[n][e] += acc[n][e];
  }
  if (g < R) {
#pragma unroll
    for (int n = 0; n < kNtw; ++n) {
      const int v = h * kV + VS * j + 8 * (kNtw * warp + n) + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(p.out + (r + g) * p.out_stride + v) = __floats2bfloat162_rn(sum[n][0], sum[n][1]);
    }
  }
}

}  // namespace h67_smla

#ifndef H67_SMLA_DEVICE_ONLY
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace h67_smla {

struct Binding {
  template <int NH, typename F>
  static void with_kernel_h(const int64_t tokens, const int64_t warps, F&& f, const int64_t flags) {
    using namespace sglang::host;
    if (flags & 128) {  // 2 CTAs per SM (launch bounds min blocks 2)
      if (tokens == 128 && warps == 8) return f(h67_smla_kernel<128, 8, 2, NH>, sizeof(Smem<128, 8, NH>), 8);
      if (tokens == 128 && warps == 4) return f(h67_smla_kernel<128, 4, 2, NH>, sizeof(Smem<128, 4, NH>), 4);
    }
    if (tokens == 128 && warps == 8) return f(h67_smla_kernel<128, 8, 1, NH>, sizeof(Smem<128, 8, NH>), 8);
    if (tokens == 128 && warps == 4) return f(h67_smla_kernel<128, 4, 1, NH>, sizeof(Smem<128, 4, NH>), 4);
    if (tokens == 256 && warps == 8) return f(h67_smla_kernel<256, 8, 1, NH>, sizeof(Smem<256, 8, NH>), 8);
    if (tokens == 256 && warps == 16) return f(h67_smla_kernel<256, 16, 1, NH>, sizeof(Smem<256, 16, NH>), 16);
    RuntimeCheck(false, "h67 smla: (tokens, warps) in (128,8) (128,4) (256,8) (256,16), got ", tokens, ", ", warps);
  }
  template <typename F>
  static void with_kernel(const int64_t tokens, const int64_t warps, F&& f, const int64_t flags = 0,
                          const int64_t heads = kHeads) {
    using namespace sglang::host;
#if SGLANG_GLM53_TP_C1 == 16
    if (flags == (609 | 4194304)) {
      RuntimeCheck(heads == 4 && tokens == 128 && warps == 8, "TP16 direct: invalid launch");
      return f(h67_smla_kernel<128, 8, 1, 8, false, true, true, 4>, sizeof(Smem<128, 8, 8>), 8);
    }
#endif
    RuntimeCheck(heads == 8 || heads == 16, "h67 smla: 8 or 16 heads per rank, got ", heads);
#if SGLANG_GLM53_TP_C1 == 8
    if (heads == 8 && flags == (609 | 4194304) && tokens == 256 && warps == 8)
      return f(h67_smla_kernel<256, 8, 1, 8, false, true, true, true>, sizeof(Smem<256, 8, 8>), 8);
    if (heads == 8 && flags == (609 | 4194304) && tokens == 128 && warps == 8)
      return f(h67_smla_kernel<128, 8, 1, 8, false, true, true, true>, sizeof(Smem<128, 8, 8>), 8);
#endif
    if (heads == 16 && flags == (609 | 65536 | 131072) && tokens == 128 && warps == 8)
      return f(h67_smla_kernel<128, 8, 1, 8, false, true, false>, sizeof(Smem<128, 8, 8>), 8);
    if (heads == 16 && flags == (609 | 65536 | 262144) && tokens == 128 && warps == 8)
      return f(h67_smla_kernel<128, 8, 1, 16, false, true, true>, sizeof(Smem<128, 8, 16>), 8);
    if (heads == 16 && flags == (609 | 65536 | 393216) && tokens == 128 && warps == 8)
      return f(h67_smla_kernel<128, 8, 1, 8, false, true, true>, sizeof(Smem<128, 8, 8>), 8);
    if (heads == 16 && flags == (609 | 65536) && tokens == 128 && warps == 8)
      return f(h67_smla_kernel<128, 8, 1, 16, false, true>, sizeof(Smem<128, 8, 16>), 8);
    if (heads == 8) return with_kernel_h<8>(tokens, warps, f, flags);
    return with_kernel_h<16>(tokens, warps, f, flags);
  }

  static void run(const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv, const tvm::ffi::TensorView selected,
                  const tvm::ffi::TensorView lengths, const tvm::ffi::TensorView partial,
                  const tvm::ffi::TensorView stats, const double scale_log2, const double p_scale,
                  const int64_t tokens, const int64_t warps, const int64_t flags, const int64_t dbg_ptr,
                  const int64_t pf0, const int64_t pf0_bytes, const int64_t pf1, const int64_t pf1_bytes) {
    using namespace sglang::host;
    const int64_t rows = selected.size(0);
    const int64_t cols = selected.size(1);
    const int64_t splits = (cols + tokens - 1) / tokens;
    const int64_t heads = q.size(1) / kDim;  // q [rows, heads * 512] bytes
    RuntimeCheck(rows >= 1 && rows <= 65535, "rows");
    RuntimeCheck(splits <= kMaxSplits, "at most 17 splits");
    RuntimeCheck(selected.stride(1) == 1, "selected [rows, cols] int32");
    RuntimeCheck(kv.ndim() == 1 && kv.stride(0) == 1 && kv.size(0) % kDim == 0, "kv pool: flat uint8 [slots * 512]");
    RuntimeCheck(q.size(1) % kDim == 0, "q row = heads * 512 bytes");
    RuntimeCheck(partial.size(0) >= rows * splits * heads * kDim, "partial size");
    RuntimeCheck(stats.size(0) >= rows * splits * heads * 2, "stats size");
    RuntimeCheck(q.ndim() == 2 && q.stride(1) == 1 && q.stride(0) % 16 == 0, "query rows");
    Params p{static_cast<const uint8_t*>(q.data_ptr()),
             static_cast<const uint8_t*>(kv.data_ptr()),
             static_cast<const int32_t*>(selected.data_ptr()),
             static_cast<const int32_t*>(lengths.data_ptr()),
             static_cast<float*>(partial.data_ptr()),
             static_cast<float2*>(stats.data_ptr()),
             q.stride(0),
             selected.stride(0),
             kv.size(0) / kDim,
             static_cast<int>(cols),
             static_cast<int>(splits),
             static_cast<int>(flags),
             static_cast<float>(scale_log2),
             static_cast<float>(p_scale),
             reinterpret_cast<unsigned long long*>(dbg_ptr),
             {reinterpret_cast<const uint8_t*>(pf0), reinterpret_cast<const uint8_t*>(pf1)},
             {pf0_bytes, pf1_bytes}};
    with_kernel(tokens, warps, [&](auto kernel, size_t bytes, int w) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      const bool split_heads = heads == 16 && tokens == 128 && warps == 8 &&
          (flags == (609 | 65536 | 131072) || flags == (609 | 65536 | 393216));
      LaunchKernel(dim3(static_cast<unsigned>(splits), static_cast<unsigned>(rows), split_heads ? 2 : 1), 32 * w, kv.device(), bytes)
          .config({.use_pdl = true})(kernel, p);
    }, flags, heads);
  }

  // info[0..4] = regs, local bytes, max CTAs per SM at its smem, smem bytes, max threads
  static void info(const tvm::ffi::TensorView out, const int64_t tokens, const int64_t warps, const int64_t flags) {
    const int64_t heads = (flags & 256) ? 8 : 16;
    using namespace sglang::host;
    with_kernel(tokens, warps, [&](auto kernel, size_t bytes, int w) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      cudaFuncAttributes a;
      CHECK_CUDA(cudaFuncGetAttributes(&a, kernel));
      int nb = 0;
      CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 32 * w, bytes));
      int64_t v[5] = {a.numRegs, static_cast<int64_t>(a.localSizeBytes), nb, static_cast<int64_t>(bytes),
                      a.maxThreadsPerBlock};
      CHECK_CUDA(cudaMemcpy(out.data_ptr(), v, sizeof(v), cudaMemcpyHostToDevice));
    }, flags, heads);
  }

  static void merge(const tvm::ffi::TensorView partial, const tvm::ffi::TensorView stats,
                    const tvm::ffi::TensorView out, const int64_t rows, const int64_t splits, const double out_scale,
                    const double scale_log2, const int64_t flags) {
    using namespace sglang::host;
    const int64_t heads = out.size(1) / kDim;  // out [rows, heads * 512]
    RuntimeCheck(out.ndim() == 2 && out.stride(1) == 1 && (heads == 8 || heads == 16) && out.size(1) == heads * kDim,
                 "out [rows, heads*512] bf16, 8 or 16 heads");
    MergeParams p{static_cast<const float*>(partial.data_ptr()),
                  static_cast<const float2*>(stats.data_ptr()),
                  static_cast<__nv_bfloat16*>(out.data_ptr()),
                  out.stride(0),
                  static_cast<int>(splits),
                  static_cast<int>(flags),
                  static_cast<float>(out_scale),
                  static_cast<float>(scale_log2),
                  static_cast<int>(heads)};
    RuntimeCheck(splits >= 1 && splits <= kMaxSplits, "merge splits");
    if ((flags & 4096) && !(flags & 8)) {
      auto k = splits <= 9 ? h67_merge_kernel<9, 4> : h67_merge_kernel<17, 4>;
      LaunchKernel(dim3(static_cast<unsigned>(heads), static_cast<unsigned>(rows)), 128, out.device(), 0)
          .config({.use_pdl = true})(k, p);
      return;
    }
    if (splits <= 9) {
      LaunchKernel(dim3(static_cast<unsigned>(heads), static_cast<unsigned>(rows)), 128, out.device(), 0)
          .config({.use_pdl = true})(h67_merge_kernel<9>, p);
    } else {
      LaunchKernel(dim3(static_cast<unsigned>(heads), static_cast<unsigned>(rows)), 128, out.device(), 0)
          .config({.use_pdl = true})(h67_merge_kernel<17>, p);
    }
  }
  // H138: CM core (cluster merge over the row's splits, T 256 W 8) -> merged BF16 latent out [rows, heads*512]
  static void run_cm(const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv, const tvm::ffi::TensorView selected,
                     const tvm::ffi::TensorView lengths, const tvm::ffi::TensorView out, const double scale_log2,
                     const double p_scale, const double out_scale, const int64_t flags, const int64_t dbg_ptr) {
    using namespace sglang::host;
    const int64_t rows = selected.size(0), cols = selected.size(1);
    constexpr int64_t tokens = 256;
    const int64_t splits = (cols + tokens - 1) / tokens;
    const int64_t heads = q.size(1) / kDim;
    RuntimeCheck(rows >= 1 && rows <= 65535, "rows");
    RuntimeCheck(splits >= 1 && splits <= 16, "cm: at most 16 splits (one cluster per row)");
    RuntimeCheck(!(flags & 8), "cm: FP32 partials only");
    RuntimeCheck(selected.stride(1) == 1, "selected [rows, cols] int32");
    RuntimeCheck(kv.ndim() == 1 && kv.stride(0) == 1 && kv.size(0) % kDim == 0, "kv pool: flat uint8 [slots * 512]");
    RuntimeCheck(q.ndim() == 2 && q.stride(1) == 1 && q.stride(0) % 16 == 0 && q.size(1) % kDim == 0, "query rows");
    RuntimeCheck(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) == heads * kDim && out.size(0) >= rows, "cm out");
    Params p{};
    p.q = static_cast<const uint8_t*>(q.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.selected = static_cast<const int32_t*>(selected.data_ptr());
    p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
    p.q_stride = q.stride(0);
    p.sel_stride = selected.stride(0);
    p.num_slots = kv.size(0) / kDim;
    p.cols = static_cast<int>(cols);
    p.splits = static_cast<int>(splits);
    p.flags = static_cast<int>(flags);
    p.scale_log2 = static_cast<float>(scale_log2);
    p.p_scale = static_cast<float>(p_scale);
    p.dbg = reinterpret_cast<unsigned long long*>(dbg_ptr);
    p.cm_out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.cm_stride = out.stride(0);
    p.out_scale = static_cast<float>(out_scale);
    auto go = [&](auto kernel, size_t bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      LaunchKernel(dim3(static_cast<unsigned>(splits), static_cast<unsigned>(rows)), 256, kv.device(), bytes)
          .config({.use_pdl = true, .cluster_dim = dim3(static_cast<unsigned>(splits), 1, 1)})(kernel, p);
    };
    RuntimeCheck(heads == 8 || heads == 16, "cm: 8 or 16 heads");
    if (heads == 8) go(h67_smla_kernel<256, 8, 1, 8, true>, cm_offset<256, 8, 8>() + sizeof(CmSmem<8>));
    else go(h67_smla_kernel<256, 8, 1, 16, true>, cm_offset<256, 8, 16>() + sizeof(CmSmem<16>));
  }
  // H138: W_UV on the CM core's merged latent a [rows, heads*512] -> out [rows, heads*256] (bit-identical to mvc)
  static void uv(const tvm::ffi::TensorView a, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out,
                 const int64_t rows, const int64_t dbg_ptr) {
    using namespace sglang::host;
    RuntimeCheck(rows >= 1 && rows <= 16, "uv rows 1-16");
    const int64_t heads = w.size(0);
    RuntimeCheck(heads == 8 || heads == 16, "w_uv: 8 or 16 heads");
    RuntimeCheck(a.ndim() == 2 && a.stride(1) == 1 && a.size(1) == heads * kDim && a.stride(0) % 8 == 0, "uv a");
    RuntimeCheck(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) >= heads * kV, "out [rows, heads*256] bf16");
    RuntimeCheck(w.ndim() == 3 && w.size(1) == kDim && w.size(2) == kV && w.stride(0) == kDim * kV, "w_uv [h, 512, 256]");
    const bool wt = w.stride(1) == 1 && w.stride(2) == kDim;
    RuntimeCheck(wt || (w.stride(2) == 1 && w.stride(1) == kV), "w_uv: v- or d-contiguous");
    UvParams p{static_cast<const __nv_bfloat16*>(a.data_ptr()), static_cast<const __nv_bfloat16*>(w.data_ptr()),
               static_cast<__nv_bfloat16*>(out.data_ptr()), a.stride(0), out.stride(0), static_cast<int>(rows),
               reinterpret_cast<unsigned long long*>(dbg_ptr)};
    auto go = [&](auto kernel, size_t bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(dim3(8, static_cast<unsigned>(heads)), 128, out.device(), bytes).config({.use_pdl = true})(kernel, p);
    };
    if (wt) go(h67_uv_kernel<1>, sizeof(UvSmem<1>));
    else go(h67_uv_kernel<0>, sizeof(UvSmem<0>));
  }
  // H138: h67_muv (merge + W_UV per (v slice, head, row)); vs = 32 or 64
  static void muv(const tvm::ffi::TensorView partial, const tvm::ffi::TensorView stats, const tvm::ffi::TensorView w,
                  const tvm::ffi::TensorView out, const int64_t rows, const int64_t splits, const double out_scale,
                  const double scale_log2, const int64_t flags, const int64_t vs) {
    using namespace sglang::host;
    RuntimeCheck(rows >= 1 && rows <= 65535, "muv rows");
    RuntimeCheck(!(flags & 8), "muv: FP32 partials only");
    const int64_t heads = w.size(0);
#if SGLANG_GLM53_TP_C1 == 16
    RuntimeCheck((heads == 4 && (rows == 1 || rows == 6) && splits == 17 && (flags & ~4194304) == 609) ||
                 heads == 8 || heads == 16, "muv: 4, 8 or 16 heads");
#else
    RuntimeCheck(heads == 8 || heads == 16, "w_uv: 8 or 16 heads");
#endif
    RuntimeCheck(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) >= heads * kV, "out [rows, heads*256] bf16");
    RuntimeCheck(w.ndim() == 3 && w.size(1) == kDim && w.size(2) == kV && w.stride(0) == kDim * kV, "w_uv [h, 512, 256]");
    const bool wt = w.stride(1) == 1 && w.stride(2) == kDim;
    RuntimeCheck(wt || (w.stride(2) == 1 && w.stride(1) == kV), "w_uv: v- or d-contiguous");
    RuntimeCheck(splits >= 1 && splits <= kMaxSplits, "muv splits");
    RuntimeCheck(vs == 32 || vs == 64, "muv vs 32 or 64");
    MuvParams p{static_cast<const float*>(partial.data_ptr()), static_cast<const float2*>(stats.data_ptr()),
                static_cast<const __nv_bfloat16*>(w.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0), static_cast<int>(splits), static_cast<int>(flags), static_cast<float>(out_scale),
                static_cast<float>(scale_log2), static_cast<int>(heads)};
#if SGLANG_GLM53_C1
    // W_UV arrives in BF16 B-fragment order. Never dispatch a regular
    // projection on this buffer, even for malformed direct FFI calls.
#if SGLANG_GLM53_TP_C1 == 8
    if (flags & 4194304) {
      RuntimeCheck(flags == (609 | 4194304) && wt && heads == 8 &&
                   ((splits == 17 && rows == 1 && vs == 64) || (splits == 9 && rows == 6 && vs == 32)),
                   "TP8 packed MUV requires 1 row / 17 splits or 6 rows / 9 splits");
      RuntimeCheck(partial.size(0) >= rows * splits * heads * kDim && stats.size(0) >= rows * splits * heads * 2,
                   "TP8 MUV workspace too small");
      if (rows == 1) {
        LaunchKernel(dim3(4, 8, 1), 256, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<1, 64, 0, 8>, p);
      } else {
        LaunchKernel(dim3(8, 8, 2), 384, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<3, 32, 1, 8, 9>, p);
      }
      return;
    }
#elif SGLANG_GLM53_TP_C1 == 16
    RuntimeCheck(heads != 4 || wt, "TP16 MUV requires transposed weights");
    if (flags & 4194304) {
      RuntimeCheck(flags == (609 | 4194304) && wt && heads == 4 && splits == 17 &&
                   ((rows == 1 && vs == 64) || (rows == 6 && vs == 64)),
                   "TP16 MUV requires one or six rows and 17 splits");
      RuntimeCheck(partial.size(0) >= rows * splits * heads * kDim && stats.size(0) >= rows * splits * heads * 2,
                   "TP16 MUV workspace too small");
      if (rows == 1) {
        LaunchKernel(dim3(4, 4, 1), 256, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<1, 64, 0, 4>, p);
      } else {
        LaunchKernel(dim3(4, 4, 2), 384, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<3, 64, 1, 4>, p);
      }
      return;
    }
#endif
    if (flags & 2097152) {
      RuntimeCheck(heads == 16 && wt && vs == 64 && splits == 17 && (rows == 1 || rows == 6),
                   "packed MUV requires TP4 with one or six rows and 17 splits");
      if (rows == 1) {
        LaunchKernel(dim3(4, 16, 1), 256, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<1, 64, 0>, p);
      } else {
        LaunchKernel(dim3(4, 16, 2), 384, out.device(), 0)
            .config({.use_pdl = true})(h67_reg_muv<3, 64, 1>, p);
      }
      return;
    }
#endif
    // The new flags are local to the MUV epilogue. Other shapes keep
    // the one-row kernel, including draft decode and short prefill.
    if (heads == 16 && (rows == 6 || rows == 1) && wt && vs == 64 && splits == 17 && (flags & 32768) && (flags & 1)) {
      auto grouped = [&]<int R>() {
        auto kernel = h67_muv_kernel<64, 1, 17, R, true>;
        constexpr size_t bytes = sizeof(MuvSmem<64, 1, R>);
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        LaunchKernel(dim3(4, 16, static_cast<unsigned>(rows) / R), 128 * R, out.device(), bytes).config({.use_pdl = true})(kernel, p);
      };
      if (rows == 6 && (flags & 16384)) grouped.template operator()<3>();
      else if (rows == 6 && (flags & 8192)) grouped.template operator()<2>();
      else grouped.template operator()<1>();
      return;
    }
// The new flags are local to the MUV epilogue. Other shapes keep
    // the one-row kernel, including draft decode and short prefill.
    if (heads == 16 && rows == 6 && wt && vs == 64 && splits == 17 && (flags & (8192 | 16384))) {
      auto grouped = [&]<int R>() {
        auto kernel = h67_muv_kernel<64, 1, 17, R>;
        constexpr size_t bytes = sizeof(MuvSmem<64, 1, R>);
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        LaunchKernel(dim3(4, 16, 6 / R), 128 * R, out.device(), bytes).config({.use_pdl = true})(kernel, p);
      };
      if (flags & 16384) grouped.template operator()<3>();
      else grouped.template operator()<2>();
      return;
    }
    auto go = [&](auto kernel, size_t bytes, int nv) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(dim3(static_cast<unsigned>(kV / nv), static_cast<unsigned>(heads), static_cast<unsigned>(rows)), 128,
                   out.device(), bytes).config({.use_pdl = true})(kernel, p);
    };
    const bool s9 = splits <= 9;
#define H138_MUV(VS_, WT_) go(s9 ? h67_muv_kernel<VS_, WT_, 9> : h67_muv_kernel<VS_, WT_, 17>, sizeof(MuvSmem<VS_, WT_>), VS_)
    if (vs == 32) { if (wt) H138_MUV(32, 1); else H138_MUV(32, 0); }
    else { if (wt) H138_MUV(64, 1); else H138_MUV(64, 0); }
#undef H138_MUV
  }
  static void mvc(const tvm::ffi::TensorView partial, const tvm::ffi::TensorView stats, const tvm::ffi::TensorView w,
                  const tvm::ffi::TensorView out, const int64_t rows, const int64_t splits, const double out_scale,
                  const double scale_log2, const int64_t flags, const int64_t dbg_ptr) {
    using namespace sglang::host;
    RuntimeCheck(rows >= 1 && rows <= 32, "mvc rows 1-32");
    const int64_t heads = w.size(0);
    RuntimeCheck(heads == 8 || heads == 16, "w_uv: 8 or 16 heads");
    RuntimeCheck(out.ndim() == 2 && out.stride(1) == 1 && out.size(1) >= heads * kV, "out [rows, heads*256] bf16");
    RuntimeCheck(w.ndim() == 3 && w.size(1) == kDim && w.size(2) == kV &&
                     w.stride(0) == kDim * kV, "w_uv [16, 512, 256]");
    const bool wt = w.stride(1) == 1 && w.stride(2) == kDim;
    RuntimeCheck(wt || (w.stride(2) == 1 && w.stride(1) == kV), "w_uv: v- or d-contiguous");
    MvcParams p{static_cast<const float*>(partial.data_ptr()),
                static_cast<const float2*>(stats.data_ptr()),
                static_cast<const __nv_bfloat16*>(w.data_ptr()),
                static_cast<__nv_bfloat16*>(out.data_ptr()),
                out.stride(0),
                static_cast<int>(rows),
                static_cast<int>(splits),
                static_cast<int>(flags),
                static_cast<float>(out_scale),
                static_cast<float>(scale_log2),
                reinterpret_cast<unsigned long long*>(dbg_ptr),
                static_cast<int>(heads)};
    auto go = [&](auto kernel, size_t bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(dim3(8, static_cast<unsigned>(heads)), 128, out.device(), bytes).config({.use_pdl = true})(kernel, p);
    };
    RuntimeCheck(splits >= 1 && splits <= kMaxSplits, "mvc splits");
    const bool s9 = splits <= 9;
    if (rows <= 16) {
      if (wt) s9 ? go(h67_mvc_kernel<1, 1, 9>, sizeof(MvcSmem<1, 1>)) : go(h67_mvc_kernel<1, 1, 17>, sizeof(MvcSmem<1, 1>));
      else s9 ? go(h67_mvc_kernel<1, 0, 9>, sizeof(MvcSmem<1, 0>)) : go(h67_mvc_kernel<1, 0, 17>, sizeof(MvcSmem<1, 0>));
    } else {
      if (wt) s9 ? go(h67_mvc_kernel<2, 1, 9>, sizeof(MvcSmem<2, 1>)) : go(h67_mvc_kernel<2, 1, 17>, sizeof(MvcSmem<2, 1>));
      else s9 ? go(h67_mvc_kernel<2, 0, 9>, sizeof(MvcSmem<2, 0>)) : go(h67_mvc_kernel<2, 0, 17>, sizeof(MvcSmem<2, 0>));
    }
  }
};

}  // namespace h67_smla
#endif
