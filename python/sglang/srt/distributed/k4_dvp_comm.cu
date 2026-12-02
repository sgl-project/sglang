// SPDX-License-Identifier: Apache-2.0
//
// k4_dvp_comm.cu: NVSwitch Multicast / Sentinel One-Shot Collectives for:
//   1. k4_dvp_all_gather: 1-hop NVSwitch multimem.st sentinel one-shot AllGather (Draft LM head + Dense MLP)
//   2. k4_dvp_draft_argmax_a2a: Fused local-shard FP32 argmax + 1-shot unicast sentinel A2A of
//      8-byte (val, global_id) pairs + exact tie-breaking (lowest vocab id) final reduce ->
//      eliminates _draft_topk1_shard_partials + 2x memcpy + all_reduce_2shot_pull + finalize!
//   3. k4_dvp_reduce_scatter_bf16: NVSwitch hardware multimem.ld_reduce (FP32-accumulated BF16)
//      ReduceScatter for Dense Layers 0, 1, 2 on DEP16!
//
// Precision invariants: BF16 weights/activations untouched, FP32 argmax exact with ties-to-lowest-id,
// FP32-accumulated BF16 ReduceScatter, CUDA-graph safe (pure device-side stage state).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace k4_dvp {

constexpr uint32_t kSentinel = 0xFFFFFFFFu;
constexpr uint32_t kSanitized = 0x7FFFFFFFu;
constexpr int kAgThreads = 128;
constexpr int kArgmaxThreads = 256;
constexpr int kRsThreads = 256;
constexpr int kSrcPerGroup = 8;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 sanitize_v4(uint4 v) {
  v.x = v.x == kSentinel ? kSanitized : v.x;
  v.y = v.y == kSentinel ? kSanitized : v.y;
  v.z = v.z == kSentinel ? kSanitized : v.z;
  v.w = v.w == kSentinel ? kSanitized : v.w;
  return v;
}

__device__ __forceinline__ bool landed_v4(uint4 v) {
  return v.x != kSentinel && v.y != kSentinel && v.z != kSentinel && v.w != kSentinel;
}

__device__ __forceinline__ uint4 ld_volatile_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 ld_volatile_v2(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_multimem_v4(uint4* mc, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mc), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_remote_v4(uint4* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_volatile_v2(uint2* p, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint4 multimem_ld_reduce_bf16_v4(const uint4* mc) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(mc)
      : "memory");
#else
  asm volatile("trap;");
#endif
  return v;
}

__device__ __forceinline__ void multimem_red_add_u32_rel(uint32_t* mc, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(mc), "r"(val) : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void finish_stage(uint32_t* state, int stage, uint32_t received_pkts) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t const total = gridDim.x * gridDim.y;
    __threadfence();
    uint32_t const old = atomicAdd(&state[1], 1u);
    if (old == total - 1u) {
      state[2 + stage] = received_pkts;
      state[0] = (stage + 1) % 3;
      state[1] = 0u;
      __threadfence();
    }
  }
}

// ---------------------------------------------------------------------------
// 1. NVSwitch Multicast Sentinel One-Shot AllGather (k4_dvp_ag_kernel)
// ---------------------------------------------------------------------------
struct AgParams {
  const uint4* in;
  uint4* out;
  uint4* mc;
  uint4* local;
  uint32_t* state;  // [0]=stage, [1]=arrivals, [2..4]=dirty pkts per stage
  int64_t stage_pkts;
  int n_pkt, rank, world, use_mc;
  const uint64_t* peers;
};

__global__ void __launch_bounds__(kAgThreads) dvp_ag_kernel(AgParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  uint4* const cur_local = a.local + stage * a.stage_pkts;
  uint4* const dirty_local = a.local + dirty * a.stage_pkts;

  int const p = blockIdx.x * kAgThreads + threadIdx.x;
  int const g = blockIdx.y;
  uint4 mine = make_uint4(0, 0, 0, 0);
  if (p < a.n_pkt) {
    mine = a.in[p];
    if (g == 0) {
      int64_t const off = stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.n_pkt + p;
      uint4 const s = sanitize_v4(mine);
      if (a.use_mc) {
        st_multimem_v4(a.mc + off, s);
      } else {
        for (int r = 0; r < a.world; ++r) {
          if (r != a.rank) st_remote_v4(reinterpret_cast<uint4*>(a.peers[r]) + off, s);
        }
      }
    }
  }
  // Re-arm the stage from two calls ago while peer packets fly over NVSwitch.
  {
    int64_t const tid =
        (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kAgThreads + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * gridDim.y * kAgThreads;
    uint4 const sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int64_t i = tid; i < dirty_n; i += stride) dirty_local[i] = sent;
  }
  if (p < a.n_pkt) {
    int const s0 = g * kSrcPerGroup;
    uint4 v[kSrcPerGroup];
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s < a.world && s != a.rank)
        v[j] = ld_volatile_v4(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
    }
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s >= a.world) continue;
      uint4* const dst = a.out + static_cast<int64_t>(s) * a.n_pkt + p;
      if (s == a.rank) {
        *dst = mine;
        continue;
      }
      uint4 x = v[j];
      while (!landed_v4(x))
        x = ld_volatile_v4(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
      *dst = x;
    }
  }
  finish_stage(a.state, stage, static_cast<uint32_t>(a.world) * a.n_pkt);
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2. Fused Local-Shard Argmax + 1-Shot Sentinel A2A + Exact Final Reduce
//    Input:  logits [world * bs, local_width] (BF16), row-major
//    Output: out_ids [bs] (int64) and out_vals [bs] (fp32)
//            Exact FP32 argmax; NaN treated as -inf; ties broken to lowest global vocab id!
// ---------------------------------------------------------------------------
struct ArgmaxA2aParams {
  const __nv_bfloat16* logits;  // [world * bs, local_width]
  int64_t* out_ids;             // [bs]
  float* out_vals;              // [bs] (or nullptr)
  uint2* local;                 // this rank's stage-0 uint2 buffer (8 bytes per (src, row))
  const uint64_t* peers;        // peer stage-0 addresses
  uint32_t* state;              // [0]=stage, [1]=arrivals, [2..4]=dirty uint2 count
  int64_t stage_pairs;          // uint2 entries per stage
  int bs, local_width, valid_width, id_base;
  int rank, world;
  float logit_scale;
};

__device__ __forceinline__ void better_pair(float& bv, int& bi, float v, int i) {
  // Treat NaN as -inf so non-NaN always beats NaN; ties break to strictly smaller id.
  bool const v_ok = !isnan(v);
  bool const b_ok = !isnan(bv);
  if (v_ok && (!b_ok || v > bv || (v == bv && i < bi))) {
    bv = v;
    bi = i;
  }
}

__global__ void __launch_bounds__(kArgmaxThreads) dvp_draft_argmax_a2a_kernel(ArgmaxA2aParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  uint2* const cur_local = a.local + stage * a.stage_pairs;
  uint2* const dirty_local = a.local + dirty * a.stage_pairs;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  constexpr int kWarps = kArgmaxThreads / 32;
  __shared__ float s_val[kWarps];
  __shared__ int s_idx[kWarps];

  int const total_rows = a.world * a.bs;
  int64_t const stage_off = static_cast<int64_t>(stage) * a.stage_pairs;
  float const scale = a.logit_scale;

  // Phase 1: Every CTA processes its assigned rows in [0, world * bs) and pushes 8-byte
  // (val_bits, global_id) directly to peer target_rank's slot [rank * bs + r].
  for (int row_g = blockIdx.x; row_g < total_rows; row_g += gridDim.x) {
    const __nv_bfloat16* const row_ptr = a.logits + static_cast<int64_t>(row_g) * a.local_width;
    float bv = -FLT_MAX;
    int bi = 0x7FFFFFFF;
    bool has_valid = false;

    int const vw = a.valid_width;
    int const vec_end = (vw / 8) * 8;
    // Vectorized 16-byte (8x bf16) scan
    for (int col = tid * 8; col < vec_end; col += kArgmaxThreads * 8) {
      uint4 const raw = *reinterpret_cast<const uint4*>(row_ptr + col);
      const __nv_bfloat162* const p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 const f = __bfloat1622float2(p2[j]);
        float const v0 = f.x * scale;
        float const v1 = f.y * scale;
        int const c0 = col + 2 * j;
        if (!isnan(v0)) {
          if (!has_valid || v0 > bv || (v0 == bv && c0 < bi)) {
            bv = v0;
            bi = c0;
            has_valid = true;
          }
        }
        int const c1 = c0 + 1;
        if (!isnan(v1)) {
          if (!has_valid || v1 > bv || (v1 == bv && c1 < bi)) {
            bv = v1;
            bi = c1;
            has_valid = true;
          }
        }
      }
    }
    // Tail scalar columns
    for (int col = vec_end + tid; col < vw; col += kArgmaxThreads) {
      float const v = __bfloat162float(row_ptr[col]) * scale;
      if (!isnan(v)) {
        if (!has_valid || v > bv || (v == bv && col < bi)) {
          bv = v;
          bi = col;
          has_valid = true;
        }
      }
    }
    if (!has_valid) {
      bv = -INFINITY;
      bi = 0;
    }

    // Warp reduction
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float const ov = __shfl_down_sync(0xffffffffu, bv, offset);
      int const oi = __shfl_down_sync(0xffffffffu, bi, offset);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = bv;
      s_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
      float wv = (lane < kWarps) ? s_val[lane] : -INFINITY;
      int wi = (lane < kWarps) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xffffffffu, wv, offset);
        int const oi = __shfl_down_sync(0xffffffffu, wi, offset);
        if (ov > wv || (ov == wv && oi < wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        int const target_rank = row_g / a.bs;
        int const local_row = row_g % a.bs;
        uint32_t vbits = __float_as_uint(wv);
        if (vbits == kSentinel) vbits = kSanitized;
        uint32_t const gid = static_cast<uint32_t>(a.id_base + wi);
        uint2 const pkt = make_uint2(vbits, gid);
        uint2* const dst = reinterpret_cast<uint2*>(a.peers[target_rank]) + stage_off +
                           static_cast<int64_t>(a.rank) * a.bs + local_row;
        st_volatile_v2(dst, pkt);
      }
    }
    __syncthreads();
  }

  // Re-arm dirty stage from two calls ago
  {
    int64_t const gtid = static_cast<int64_t>(blockIdx.x) * kArgmaxThreads + tid;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * kArgmaxThreads;
    uint2 const sent = make_uint2(kSentinel, kSentinel);
    for (int64_t i = gtid; i < dirty_n; i += stride) dirty_local[i] = sent;
  }

  // Phase 2: CTAs poll all `world` incoming (val, gid) pairs for their own rows,
  // reduce in 1 warp, and store exact argmax!
  // Deadlock-free proof: EVERY CTA has already completed its Phase 1 push loop above!
  if (tid < 32) {
    for (int r = static_cast<int>(blockIdx.x); r < a.bs; r += static_cast<int>(gridDim.x)) {
      float bv = -INFINITY;
      int bi = 0x7FFFFFFF;
      for (int src = lane; src < a.world; src += 32) {
        uint2 const* const addr = cur_local + static_cast<int64_t>(src) * a.bs + r;
        uint2 pkt = ld_volatile_v2(addr);
        while (pkt.x == kSentinel || pkt.y == kSentinel) pkt = ld_volatile_v2(addr);
        float const v = __uint_as_float(pkt.x);
        int const gid = static_cast<int>(pkt.y);
        if (v > bv || (v == bv && gid < bi)) {
          bv = v;
          bi = gid;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xffffffffu, bv, offset);
        int const oi = __shfl_down_sync(0xffffffffu, bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        a.out_ids[r] = static_cast<int64_t>(bi == 0x7FFFFFFF ? 0 : bi);
        if (a.out_vals != nullptr) a.out_vals[r] = bv;
      }
    }
  }

  pdl_trigger();
  finish_stage(a.state, stage, static_cast<uint32_t>(a.world) * a.bs);
}

// ---------------------------------------------------------------------------
// 2b. Production Fused Draft Argmax Partials A2A (DEP16 attn_tp=1 & EP=32 attn_tp=4)
//     Emits SGLang's exact [num_rows, 4] fp32 partial ABI ([hi16, lo16, best_idx, first_nan])
//     using 16-byte aligned uint4 sentinel one-shot A2A packets. Zero edits needed in eagle_worker_v2!
// ---------------------------------------------------------------------------
struct ArgmaxPartialsA2aParams {
  const __nv_bfloat16* logits;  // [world * chunk, local_width]
  float* out_partials;          // [num_rows, 4] fp32
  uint4* local;                 // this rank's stage-0 uint4 buffer (16B per (src, row))
  const uint64_t* peers;        // peer stage-0 addresses
  uint32_t* state;              // [0]=stage, [1]=arrivals, [2..4]=dirty uint4 count
  int64_t stage_pkts;           // uint4 entries per stage
  int num_rows, chunk, attn_tp_size, attn_dp_size;
  int local_width, valid_width, id_base;
  int rank, world;
  float logit_scale;
};

__global__ void __launch_bounds__(kArgmaxThreads)
dvp_draft_argmax_partials_a2a_kernel(ArgmaxPartialsA2aParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  uint4* const cur_local = a.local + stage * a.stage_pkts;
  uint4* const dirty_local = a.local + dirty * a.stage_pkts;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  constexpr int kWarps = kArgmaxThreads / 32;
  __shared__ float s_val[kWarps];
  __shared__ int s_idx[kWarps];
  __shared__ int s_nan[kWarps];

  int const total_real = a.attn_dp_size * a.num_rows;
  int const dp_stride = a.attn_tp_size * a.chunk;
  int64_t const stage_off = static_cast<int64_t>(stage) * a.stage_pkts;
  float const scale = a.logit_scale;

  // Phase 1: Reduce each real DP row on this rank's vocab shard & unicast 16B packet to
  // every rank in the owning DP group (1 peer for DEP16, 4 peers for EP=32).
  for (int idx = blockIdx.x; idx < total_real; idx += gridDim.x) {
    int const dp_g = idx / a.num_rows;
    int const r = idx % a.num_rows;
    int const row_g = dp_g * dp_stride + r;
    const __nv_bfloat16* const row_ptr = a.logits + static_cast<int64_t>(row_g) * a.local_width;

    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    int bnan = 0x7FFFFFFF;

    int const vw = a.valid_width;
    int const vec_end = (vw / 8) * 8;
    for (int col = tid * 8; col < vec_end; col += kArgmaxThreads * 8) {
      uint4 const raw = *reinterpret_cast<const uint4*>(row_ptr + col);
      const __nv_bfloat162* const p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 const f = __bfloat1622float2(p2[j]);
        float v0 = f.x * scale;
        int const c0 = col + 2 * j;
        if (isnan(v0)) {
          if (c0 < bnan) bnan = c0;
          v0 = -1e30f;
        }
        if (v0 > bv || (v0 == bv && c0 < bi)) {
          bv = v0;
          bi = c0;
        }
        float v1 = f.y * scale;
        int const c1 = c0 + 1;
        if (isnan(v1)) {
          if (c1 < bnan) bnan = c1;
          v1 = -1e30f;
        }
        if (v1 > bv || (v1 == bv && c1 < bi)) {
          bv = v1;
          bi = c1;
        }
      }
    }
    for (int col = vec_end + tid; col < vw; col += kArgmaxThreads) {
      float v = __bfloat162float(row_ptr[col]) * scale;
      if (isnan(v)) {
        if (col < bnan) bnan = col;
        v = -1e30f;
      }
      if (v > bv || (v == bv && col < bi)) {
        bv = v;
        bi = col;
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float const ov = __shfl_down_sync(0xffffffffu, bv, offset);
      int const oi = __shfl_down_sync(0xffffffffu, bi, offset);
      int const on = __shfl_down_sync(0xffffffffu, bnan, offset);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
      if (on < bnan) bnan = on;
    }
    if (lane == 0) {
      s_val[warp] = bv;
      s_idx[warp] = bi;
      s_nan[warp] = bnan;
    }
    __syncthreads();

    if (warp == 0) {
      float wv = (lane < kWarps) ? s_val[lane] : -INFINITY;
      int wi = (lane < kWarps) ? s_idx[lane] : 0x7FFFFFFF;
      int wn = (lane < kWarps) ? s_nan[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xffffffffu, wv, offset);
        int const oi = __shfl_down_sync(0xffffffffu, wi, offset);
        int const on = __shfl_down_sync(0xffffffffu, wn, offset);
        if (ov > wv || (ov == wv && oi < wi)) {
          wv = ov;
          wi = oi;
        }
        if (on < wn) wn = on;
      }
      if (lane == 0) {
        uint32_t vbits = __float_as_uint(wv);
        if (vbits == kSentinel) vbits = kSanitized;
        uint32_t const gid = (wi == 0x7FFFFFFF) ? 0x7FFFFFFFu : static_cast<uint32_t>(a.id_base + wi);
        uint32_t const gnan = (wn == 0x7FFFFFFF) ? 0x7FFFFFFFu : static_cast<uint32_t>(a.id_base + wn);
        uint4 const pkt = make_uint4(vbits, gid, gnan, 0u);
        int const peer_base = dp_g * a.attn_tp_size;
        for (int t = 0; t < a.attn_tp_size; ++t) {
          uint4* const dst = reinterpret_cast<uint4*>(a.peers[peer_base + t]) + stage_off +
                             static_cast<int64_t>(a.rank) * a.num_rows + r;
          st_remote_v4(dst, pkt);
        }
      }
    }
    __syncthreads();
  }

  // Re-arm dirty stage from two calls ago
  {
    int64_t const gtid = static_cast<int64_t>(blockIdx.x) * kArgmaxThreads + tid;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * kArgmaxThreads;
    uint4 const sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int64_t i = gtid; i < dirty_n; i += stride) dirty_local[i] = sent;
  }

  // Phase 2: Poll all `world` incoming packets for this rank's own `num_rows` rows,
  // reduce in 1 warp, and emit SGLang's 4-float partial tuple [hi16, lo16, best_idx, first_nan].
  if (tid < 32) {
    for (int r = static_cast<int>(blockIdx.x); r < a.num_rows; r += static_cast<int>(gridDim.x)) {
      float bv = -INFINITY;
      int bi = 0x7FFFFFFF;
      int bnan = 0x7FFFFFFF;
      for (int src = lane; src < a.world; src += 32) {
        uint4 const* const addr = cur_local + static_cast<int64_t>(src) * a.num_rows + r;
        uint4 pkt = ld_volatile_v4(addr);
        while (!landed_v4(pkt)) pkt = ld_volatile_v4(addr);
        float const v = __uint_as_float(pkt.x);
        int const gid = static_cast<int>(pkt.y);
        int const gnan = static_cast<int>(pkt.z);
        if (v > bv || (v == bv && gid < bi)) {
          bv = v;
          bi = gid;
        }
        if (gnan < bnan) bnan = gnan;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        float const ov = __shfl_down_sync(0xffffffffu, bv, offset);
        int const oi = __shfl_down_sync(0xffffffffu, bi, offset);
        int const on = __shfl_down_sync(0xffffffffu, bnan, offset);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
        if (on < bnan) bnan = on;
      }
      if (lane == 0) {
        uint32_t const bits = __float_as_uint(bv);
        float* const o = a.out_partials + static_cast<int64_t>(r) * 4;
        o[0] = static_cast<float>(bits >> 16);
        o[1] = static_cast<float>(bits & 0xFFFFu);
        o[2] = static_cast<float>(bi == 0x7FFFFFFF ? 0 : bi);
        o[3] = (bnan == 0x7FFFFFFF) ? -1.0f : static_cast<float>(bnan);
      }
    }
  }

  finish_stage(a.state, stage, static_cast<uint32_t>(a.world) * a.num_rows);
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// 3. NVSwitch Hardware Multicast BF16 ReduceScatter (k4_dvp_rs_bf16_kernel)
//    Input:  [world * slice_pkts] uint4 (bf16x8)
//    Output: [slice_pkts] uint4 (bf16x8), FP32-accumulated NVSwitch multimem.ld_reduce!
//    3-stage barriered symmetric buffer, 100% CUDA-graph safe, co-resident grid (<= SMs).
// ---------------------------------------------------------------------------
struct RsParams {
  const uint4* in;
  uint4* out;
  uint4* mc;              // multicast alias of RS stage 0
  uint4* local;           // local unicast alias of RS stage 0
  uint32_t* mc_barrier;   // multicast alias of barrier words [3]
  uint32_t* loc_barrier;  // local unicast alias of barrier words [3]
  uint32_t* state;        // [0]=stage (0..2), [1]=gen, [2]=local_arrived_p1, [3]=local_ready_gen, [4]=local_arrived_p2
  int64_t stage_pkts;
  int slice_pkts;
  int rank, world;
};

__global__ void __launch_bounds__(kRsThreads) dvp_rs_bf16_kernel(RsParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  uint32_t const gen = (*reinterpret_cast<volatile uint32_t*>(&a.state[1])) + 1u;
  int64_t const gtid = static_cast<int64_t>(blockIdx.x) * kRsThreads + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * kRsThreads;
  int64_t const total_pkts = static_cast<int64_t>(a.world) * a.slice_pkts;

  // Phase 1: copy local input into this rank's symmetric buffer for current stage
  uint4* const dst_stage = a.local + stage * a.stage_pkts;
  for (int64_t i = gtid; i < total_pkts; i += stride) {
    dst_stage[i] = a.in[i];
  }

  // Grid + Cross-GPU NVSwitch Barrier (gridDim.x <= SMs -> 100% co-resident, deadlock-free!)
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    uint32_t const arrived = atomicAdd(&a.state[2], 1u) + 1u;
    if (arrived == gridDim.x) {
      a.state[2] = 0u;
      // Signal all GPUs via 1 multicast atomic add!
      multimem_red_add_u32_rel(a.mc_barrier + stage, 1u);
      // Wait until all `world` GPUs have signaled this stage (monotonic count)
      uint32_t const target = ((gen + 2u - static_cast<uint32_t>(stage)) / 3u) *
                              static_cast<uint32_t>(a.world);
      // Simpler exact formula: count how many times `stage` has been used including `gen`
      // gen = 1 -> stage 0 (use 1); gen = 2 -> stage 1 (use 1); gen = 3 -> stage 2 (use 1);
      // gen = 4 -> stage 0 (use 2): use_count = (gen - 1) / 3 + 1.
      uint32_t const target_cnt = (((gen - 1u) / 3u) + 1u) * static_cast<uint32_t>(a.world);
      (void)target;
      while (ld_acquire_sys_u32(a.loc_barrier + stage) < target_cnt) {
      }
      st_release_gpu_u32(&a.state[3], gen);
    } else {
      while (ld_acquire_gpu_u32(&a.state[3]) < gen) {
      }
    }
  }
  __syncthreads();

  // Phase 2: NVSwitch hardware FP32-accumulated BF16 multimem.ld_reduce on THIS rank's slice!
  uint4 const* const mc_slice =
      a.mc + stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.slice_pkts;
  for (int64_t i = gtid; i < a.slice_pkts; i += stride) {
    a.out[i] = multimem_ld_reduce_bf16_v4(mc_slice + i);
  }
  // Last CTA advances stage & gen
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t const done = atomicAdd(&a.state[4], 1u) + 1u;
    if (done == gridDim.x) {
      a.state[4] = 0u;
      a.state[0] = (stage + 1) % 3;
      a.state[1] = gen;
      __threadfence();
    }
  }
  pdl_trigger();
}

template <typename Kernel, typename Params>
void launch_ex(Kernel kernel, dim3 grid, int threads, Params const& p, bool pdl,
               cudaStream_t stream, char const* name) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << name << " launch failed: " << cudaGetErrorString(err);
}

}  // namespace k4_dvp

void k4_dvp_all_gather(TensorView inp, TensorView out, int64_t mc_base, int64_t local_base,
                       TensorView state, int64_t stage_bytes, int64_t rank, int64_t world,
                       int64_t nbytes, TensorView peers, bool use_mc, bool pdl) {
  TVM_FFI_ICHECK(nbytes % 16 == 0 && nbytes > 0);
  TVM_FFI_ICHECK(nbytes * world <= stage_bytes);
  k4_dvp::AgParams a{};
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.mc = reinterpret_cast<uint4*>(mc_base);
  a.local = reinterpret_cast<uint4*>(local_base);
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.n_pkt = static_cast<int>(nbytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.use_mc = use_mc ? 1 : 0;
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  dim3 grid((a.n_pkt + k4_dvp::kAgThreads - 1) / k4_dvp::kAgThreads,
            (a.world + k4_dvp::kSrcPerGroup - 1) / k4_dvp::kSrcPerGroup);
  k4_dvp::launch_ex(k4_dvp::dvp_ag_kernel, grid, k4_dvp::kAgThreads, a, pdl, get_current_stream(),
                    "k4_dvp_all_gather");
}

void k4_dvp_draft_argmax_a2a(TensorView logits, TensorView out_ids, TensorView out_vals,
                             int64_t local_base, TensorView peers, TensorView state,
                             int64_t stage_bytes, int64_t bs, int64_t vocab_size, int64_t rank,
                             int64_t world, double logit_scale, int64_t max_ctas, bool pdl) {
  TVM_FFI_ICHECK(logits.ndim() == 2 && logits.size(0) == bs * world);
  int64_t const local_width = logits.size(1);
  int64_t const id_base = rank * local_width;
  int64_t const valid_width =
      std::max<int64_t>(0, std::min<int64_t>(local_width, vocab_size - id_base));
  TVM_FFI_ICHECK(bs * world * 8 <= stage_bytes);
  k4_dvp::ArgmaxA2aParams a{};
  a.logits = static_cast<const __nv_bfloat16*>(logits.data_ptr());
  a.out_ids = static_cast<int64_t*>(out_ids.data_ptr());
  a.out_vals = out_vals.size(0) >= bs ? static_cast<float*>(out_vals.data_ptr()) : nullptr;
  a.local = reinterpret_cast<uint2*>(local_base);
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pairs = stage_bytes / 8;
  a.bs = static_cast<int>(bs);
  a.local_width = static_cast<int>(local_width);
  a.valid_width = static_cast<int>(valid_width);
  a.id_base = static_cast<int>(id_base);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.logit_scale = static_cast<float>(logit_scale);
  int grid = static_cast<int>(std::min<int64_t>(bs * world, max_ctas));
  if (grid < static_cast<int>(bs)) grid = static_cast<int>(bs);
  k4_dvp::launch_ex(k4_dvp::dvp_draft_argmax_a2a_kernel, dim3(grid), k4_dvp::kArgmaxThreads, a, pdl,
                    get_current_stream(), "k4_dvp_draft_argmax_a2a");
}

void k4_dvp_reduce_scatter_bf16(TensorView inp, TensorView out, int64_t mc_base, int64_t local_base,
                                int64_t mc_barrier, int64_t loc_barrier, TensorView state,
                                int64_t stage_bytes, int64_t rank, int64_t world,
                                int64_t slice_bytes, int64_t ctas, bool pdl) {
  TVM_FFI_ICHECK(slice_bytes % 16 == 0 && slice_bytes > 0);
  TVM_FFI_ICHECK(slice_bytes * world <= stage_bytes);
  k4_dvp::RsParams a{};
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.mc = reinterpret_cast<uint4*>(mc_base);
  a.local = reinterpret_cast<uint4*>(local_base);
  a.mc_barrier = reinterpret_cast<uint32_t*>(mc_barrier);
  a.loc_barrier = reinterpret_cast<uint32_t*>(loc_barrier);
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.slice_pkts = static_cast<int>(slice_bytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  int const grid = static_cast<int>(std::max<int64_t>(1, ctas));
  k4_dvp::launch_ex(k4_dvp::dvp_rs_bf16_kernel, dim3(grid), k4_dvp::kRsThreads, a, pdl,
                    get_current_stream(), "k4_dvp_reduce_scatter_bf16");
}

void k4_dvp_draft_argmax_partials_a2a(TensorView logits, TensorView out_partials,
                                      int64_t local_base, TensorView peers, TensorView state,
                                      int64_t stage_bytes, int64_t num_rows, int64_t chunk,
                                      int64_t attn_tp_size, int64_t attn_dp_size,
                                      int64_t vocab_shard_rank, int64_t vocab_size, int64_t rank,
                                      int64_t world, double logit_scale, int64_t max_ctas,
                                      bool pdl) {
  TVM_FFI_ICHECK(logits.ndim() == 2 && logits.size(0) == world * chunk);
  TVM_FFI_ICHECK(out_partials.ndim() == 2 && out_partials.size(0) == num_rows &&
                 out_partials.size(1) == 4);
  int64_t const local_width = logits.size(1);
  int64_t const id_base = vocab_shard_rank * local_width;
  int64_t const valid_width =
      std::max<int64_t>(0, std::min<int64_t>(local_width, vocab_size - id_base));
  TVM_FFI_ICHECK(num_rows * world * 16 <= stage_bytes);
  k4_dvp::ArgmaxPartialsA2aParams a{};
  a.logits = static_cast<const __nv_bfloat16*>(logits.data_ptr());
  a.out_partials = static_cast<float*>(out_partials.data_ptr());
  a.local = reinterpret_cast<uint4*>(local_base);
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.num_rows = static_cast<int>(num_rows);
  a.chunk = static_cast<int>(chunk);
  a.attn_tp_size = static_cast<int>(attn_tp_size);
  a.attn_dp_size = static_cast<int>(attn_dp_size);
  a.local_width = static_cast<int>(local_width);
  a.valid_width = static_cast<int>(valid_width);
  a.id_base = static_cast<int>(id_base);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.logit_scale = static_cast<float>(logit_scale);
  int grid = static_cast<int>(std::min<int64_t>(attn_dp_size * num_rows, max_ctas));
  if (grid < static_cast<int>(num_rows)) grid = static_cast<int>(num_rows);
  k4_dvp::launch_ex(k4_dvp::dvp_draft_argmax_partials_a2a_kernel, dim3(grid),
                    k4_dvp::kArgmaxThreads, a, pdl, get_current_stream(),
                    "k4_dvp_draft_argmax_partials_a2a");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_dvp_all_gather, k4_dvp_all_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_dvp_draft_argmax_a2a, k4_dvp_draft_argmax_a2a);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_dvp_draft_argmax_partials_a2a, k4_dvp_draft_argmax_partials_a2a);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_dvp_reduce_scatter_bf16, k4_dvp_reduce_scatter_bf16);
