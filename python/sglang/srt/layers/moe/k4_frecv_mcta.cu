// SPDX-License-Identifier: Apache-2.0
//
// k4_frecv_mcta.cu: Multi-CTA Routing + Direct-Land NVFP4 Sentinel One-Shot Dispatch (Target L2).
//
// Fixes the single-CTA route_cta_lean bottleneck on DEP16 (ep=16, T=140..200, 25,600 entries)
// by parallelizing routing across R cooperative CTAs (e.g. R=16: 1 CTA per source rank, or
// general R | ep), AND supports kThreads=256 (blocks_per_token=1 for H=6144 -> 216 vectors in
// ONE CTA per token, eliminating half the data CTAs and all duplicate D4 ids polling!).
//
// Co-residency & Deadlock-Freedom Proof (GB300 / SM103, 152 SMs):
//   - For THREADS=256, H=6144 (pay=192 + sf=24 = 216 vecs): blocks_per_token = 1.
//     Total grid at T=200, R=16: 200 + 16 = 216 CTAs.
//     Max active CTAs on GB300 (>= 4-6 CTAs/SM * 152 SMs = 608-912 CTAs) >> 216 -> 100% Wave-0!
//   - For THREADS=128, H=6144: blocks_per_token = 2.
//     Total grid at T=200, R=16: 400 + 16 = 416 CTAs << 1,216 max active CTAs -> 100% Wave-0!
//   - Routing CTAs sit at blockIdx.x in [0, R) so they always launch immediately in Wave 0.
//   - Each routing CTA r owns a strictly disjoint set of source ranks (src = r, r+R, ...) and
//     a strictly disjoint slice of p.s_list (zero global atomic contention on list append!).
//   - Epoch-tagged release/acquire on p.scratch[kReady] == epoch + 1 is 100% CUDA-graph safe.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace k4_frecv {

constexpr int kMaxRanks = 64;
constexpr int kMaxLocal = 128;
constexpr uint32_t kIdsSentinel = 0x88888888u;
constexpr uint32_t kDataSentinel = 0xFFFFFFFFu;
constexpr uint32_t kFp4Sentinel = 0x88888888u;

// FlashInfer RoundStateWord
constexpr int kEpoch = 0;
constexpr int kFinishedCombineBlocks = 1;
constexpr int kTimeoutReported = 2;

// Multi-CTA routing scratch layout (320 int32 words, zero-initialized once at allocation)
// Sized for kMaxLocal=128 (DEP4 num_local=72, DEP8 num_local=36, DEP16 num_local=18, EP=32 num_local=9).
constexpr int kCount = 0;    // [128] atomic expert counts (reset to 0 by last routing CTA)
constexpr int kDone = 128;   // [1]   finished-counting CTA counter (reset to 0 by last CTA)
constexpr int kReady = 129;  // [1]   published epoch + 1 tag (monotonic release/acquire)
constexpr int kOff = 160;    // [128] per-local-expert starting permuted row (coff[e] << tile_log2)
constexpr int kScratchWords = 320;

struct DispatchParams {
  uint8_t* fi_ws0;
  int64_t fi_stride;
  int64_t ids_offset, ids_set_bytes, weights_offset;
  int32_t* round_state;
  uint64_t* recv_source_mask;
  int32_t* topk_target_ranks;
  uint8_t* fr_ws0;
  int64_t fr_stride;
  int64_t pay_offset, scale_offset;
  const uint8_t* hs;
  const uint8_t* hs_scale;
  const int32_t* ids_in;
  const uint32_t* w_in;
  int32_t* recv_ids;
  uint32_t* recv_w;
  uint64_t* rearm_mask;
  int32_t* scratch;  // [kScratchWords]
  int32_t* s_total;
  int32_t* s_e2p;
  int32_t* s_p2t;
  uint32_t* s_w;
  int32_t* s_ntpe;
  int32_t* s_cta_batch;
  int32_t* s_cta_mn;
  int32_t* s_nne;
  int64_t s_p2t_cap, s_cta_cap;
  int has_slot, tile_log2;
  int p2_expanded;
  int route_ctas;    // R >= 1 (R divides ep_size)
  int32_t* s_list;   // [2 * ep * T * K] partitioned into R disjoint slices
  int ep_size, ep_rank, T, n_local_tokens;
  int num_experts, experts_per_rank, local_offset, num_local;
  int32_t invalid_id;
  int payload_vectors, scale_vectors, payload_row_bytes, scale_row_bytes, blocks_per_token;
  int64_t timeout_cycles;
};

struct CloseParams {
  uint8_t* fi_ws0;
  int64_t fi_stride;
  int64_t ids_offset, ids_set_bytes;
  int32_t* round_state;
  uint8_t* fr_ws0;
  int64_t fr_stride;
  int64_t pay_offset, scale_offset;
  const uint64_t* rearm_mask;
  int ep_size, ep_rank, T;
  int payload_vectors, scale_vectors, payload_row_bytes, scale_row_bytes;
};

__device__ __forceinline__ uint4 ld_volatile_v4(void const* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ int ld_volatile_int(int const* ptr) {
  int v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ int ld_acquire_gpu(int const* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_gpu(int* ptr, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_volatile_v4(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_v4(void* ptr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_cg_v4(void* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void griddep_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void griddep_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint4 splat(uint32_t w) { return make_uint4(w, w, w, w); }

__device__ __forceinline__ bool arrived(uint4 v, uint32_t s) {
  return v.x != s && v.y != s && v.z != s && v.w != s;
}

__device__ __forceinline__ int pop_lowest(uint64_t& m) {
  int const r = __ffsll(static_cast<long long>(m)) - 1;
  m &= m - 1;
  return r;
}

__device__ __forceinline__ uint32_t canon_fp4x8(uint32_t w) {
  uint32_t const mag = w & 0x77777777u;
  uint32_t const nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111u;
  return w & (0x77777777u | (nonzero << 3));
}

__device__ __forceinline__ uint32_t canon_word(uint32_t w) {
  return w == kDataSentinel ? 0x7FFFFFFFu : w;
}

[[noreturn]] static __device__ __noinline__ void report_and_trap(int32_t* round_state, int ep_rank,
                                                                 char const* what) {
  if (atomicExch(round_state + kTimeoutReported, 1) == 0)
    printf("k4_frecv sentinel transport: rank %d %s\n", ep_rank, what);
  __threadfence_system();
  __trap();
}

__device__ __forceinline__ void list_ranks(uint64_t mask, int* list, int* n) {
  int const lane = threadIdx.x;
  uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
  uint32_t const below = (1u << lane) - 1u;
  if ((low >> lane) & 1u) list[__popc(low & below)] = lane;
  if ((high >> lane) & 1u) list[__popc(low) + __popc(high & below)] = 32 + lane;
  if (lane == 0) *n = __popc(low) + __popc(high);
}

// Cooperative multi-CTA routing (R CTAs, blockIdx.x in [0, R)).
// CTA r handles source ranks src = r, r + R, ... (for ep=16, R=16: strictly 1 rank per CTA!).
template <int TOPK, int THREADS>
__device__ __forceinline__ void route_cta_mcta(DispatchParams const& p, int const r) {
  constexpr int IDV = (TOPK + 3) / 4;
  constexpr int ROWB = 16 * IDV;
  constexpr int VPT = (THREADS >= 256) ? 4 : 8;

  __shared__ int s_cnt[kMaxLocal];
  __shared__ int s_base[kMaxLocal];
  __shared__ int s_off[kMaxLocal + 1];
  __shared__ int s_set, s_target_ready, s_nloc, s_is_last;

  int const tid = threadIdx.x, lane = tid & 31;
  int const ep = p.ep_size, me = p.ep_rank, T = p.T;
  int const R = p.route_ctas;
  int const ranks_per_cta = ep / R;  // R divides ep exactly

  griddep_wait();
  if (tid < kMaxLocal) {
    s_cnt[tid] = 0;
    s_base[tid] = 0;
  }
  if (tid == 0) {
    int const epoch = ld_volatile_int(p.round_state + kEpoch);
    s_set = epoch & 1;
    s_target_ready = epoch + 1;
    s_nloc = 0;
    s_is_last = 0;
  }
  __syncthreads();

  int const set = s_set;
  int const target_ready = s_target_ready;
  uint8_t const* const ids_rows =
      p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset + set * p.ids_set_bytes;
  uint32_t const inv = static_cast<uint32_t>(p.invalid_id);

  // Private disjoint slice of s_list for CTA r: capacity = 2 * ranks_per_cta * T * TOPK ints.
  int32_t* const my_list =
      p.s_list + static_cast<int64_t>(r) * (2 * ranks_per_cta * T * TOPK);

  int const items = ranks_per_cta * T * IDV;
  long long const wait_start = clock64();
  bool timed_out = false;

  for (int base = 0; base < items && !timed_out; base += THREADS * VPT) {
    uint4 vals[VPT];
    uint32_t pending = 0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      int const i = base + j * THREADS + tid;
      vals[j] = splat(inv);
      if (i >= items) continue;
      int const local_r = i / (T * IDV);
      int const src = r + local_r * R;
      int const t = (i / IDV) % T;
      int const v = i % IDV;
      if (src == me) {
        if (t < p.n_local_tokens) {
          uint32_t w[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            int const k = 4 * v + q;
            w[q] =
                k < TOPK ? static_cast<uint32_t>(p.ids_in[static_cast<int64_t>(t) * TOPK + k]) : inv;
          }
          vals[j] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      } else {
        pending |= 1u << j;
      }
    }
    for (int spins = 1; pending; ++spins) {
      uint4 got[VPT];
#pragma unroll
      for (int j = 0; j < VPT; ++j) {
        if (!((pending >> j) & 1u)) continue;
        int const i = base + j * THREADS + tid;
        int const local_r = i / (T * IDV);
        int const src = r + local_r * R;
        int const t = (i / IDV) % T;
        int const v = i % IDV;
        got[j] = ld_volatile_v4(ids_rows + (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16);
      }
#pragma unroll
      for (int j = 0; j < VPT; ++j) {
        if (((pending >> j) & 1u) && arrived(got[j], kIdsSentinel)) {
          vals[j] = got[j];
          pending &= ~(1u << j);
        }
      }
      if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
        timed_out = true;
        break;
      }
    }
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      int const i = base + j * THREADS + tid;
      if (i >= items) continue;
      int const local_r = i / (T * IDV);
      int const src = r + local_r * R;
      int const t = (i / IDV) % T;
      int const v = i % IDV;
      uint32_t const w[4] = {vals[j].x, vals[j].y, vals[j].z, vals[j].w};
      int64_t const ent0 = (static_cast<int64_t>(src) * T + t) * TOPK + 4 * v;
      if constexpr (TOPK % 4 == 0) {
        *reinterpret_cast<int4*>(p.s_e2p + ent0) = make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int const k = 4 * v + q;
        if (k >= TOPK) continue;
        if constexpr (TOPK % 4 != 0) p.s_e2p[ent0 + q] = -1;
        int const le = static_cast<int>(w[q]) - p.local_offset;
        if (w[q] != kIdsSentinel && le >= 0 && le < p.num_local) {
          int const lrank = atomicAdd(&s_cnt[le], 1);
          int const at = atomicAdd(&s_nloc, 1);
          my_list[2 * at] = static_cast<int>(ent0 + q);
          my_list[2 * at + 1] = (le << 24) | lrank;
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer ids (k4_frecv route)");
  __syncthreads();

  int const tile_log2 = p.tile_log2;

  if (R == 1) {
    // Fast single-CTA path (zero global scratch traffic), 4-chunk warp scan covering 0..127
    if (tid < 32) {
      int const c0 = lane < p.num_local ? s_cnt[lane] : 0;
      int const c1 = lane + 32 < p.num_local ? s_cnt[lane + 32] : 0;
      int const c2 = lane + 64 < p.num_local ? s_cnt[lane + 64] : 0;
      int const c3 = lane + 96 < p.num_local ? s_cnt[lane + 96] : 0;
      int const k0 = (c0 + (1 << tile_log2) - 1) >> tile_log2;
      int const k1 = (c1 + (1 << tile_log2) - 1) >> tile_log2;
      int const k2 = (c2 + (1 << tile_log2) - 1) >> tile_log2;
      int const k3 = (c3 + (1 << tile_log2) - 1) >> tile_log2;
      int i0 = k0, i1 = k1, i2 = k2, i3 = k3;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int const v0 = __shfl_up_sync(0xffffffffu, i0, d);
        int const v1 = __shfl_up_sync(0xffffffffu, i1, d);
        int const v2 = __shfl_up_sync(0xffffffffu, i2, d);
        int const v3 = __shfl_up_sync(0xffffffffu, i3, d);
        if (lane >= d) {
          i0 += v0;
          i1 += v1;
          i2 += v2;
          i3 += v3;
        }
      }
      int const tot0 = __shfl_sync(0xffffffffu, i0, 31);
      int const tot1 = tot0 + __shfl_sync(0xffffffffu, i1, 31);
      int const tot2 = tot1 + __shfl_sync(0xffffffffu, i2, 31);
      s_off[lane] = i0 - k0;
      s_off[lane + 32] = tot0 + i1 - k1;
      s_off[lane + 64] = tot1 + i2 - k2;
      s_off[lane + 96] = tot2 + i3 - k3;
      if (lane == 31) {
        int const total = tot2 + i3;
        s_off[kMaxLocal] = total;
        *p.s_nne = total;
        *p.s_total = total << tile_log2;
      }
    }
    __syncthreads();
    int const total = s_off[kMaxLocal];
    for (int c = tid; c < total; c += THREADS) {
      int e = 0;
      while (e + 1 < p.num_local && s_off[e + 1] <= c) ++e;
      int const lim1 = (c + 1) << tile_log2;
      int const lim = min(lim1, (s_off[e] << tile_log2) + s_cnt[e]);
      if (c < p.s_cta_cap) {
        p.s_cta_batch[c] = e;
        p.s_cta_mn[c] = lim;
      }
      for (int row = lim; row < lim1; ++row)
        if (row < p.s_p2t_cap) p.s_p2t[row] = -1;
    }
    for (int e = tid; e < p.num_experts; e += THREADS) {
      int const le = e - p.local_offset;
      p.s_ntpe[e] = (le >= 0 && le < p.num_local) ? s_cnt[le] : 0;
    }
    int const nloc = s_nloc;
    for (int i = tid; i < nloc; i += THREADS) {
      int const ent = my_list[2 * i];
      int const code = my_list[2 * i + 1];
      int const perm = (s_off[code >> 24] << tile_log2) + (code & 0xFFFFFF);
      p.s_e2p[ent] = perm;
      if (perm < p.s_p2t_cap) p.s_p2t[perm] = p.p2_expanded ? ent : ent / TOPK;
    }
    return;
  }

  // Multi-CTA Phase 2: aggregate per-CTA counts into global scratch[kCount]
  if (tid < p.num_local) {
    int const c = s_cnt[tid];
    s_base[tid] = (c > 0) ? atomicAdd(p.scratch + kCount + tid, c) : 0;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int const prev = atomicAdd(p.scratch + kDone, 1);
    s_is_last = (prev == R - 1) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    // Load global totals & immediately reset kCount/kDone for the next round!
    if (tid < p.num_local) {
      s_cnt[tid] = p.scratch[kCount + tid];
      p.scratch[kCount + tid] = 0;
    }
    if (tid == 0) p.scratch[kDone] = 0;
    __syncthreads();

    if (tid < 32) {
      int const c0 = lane < p.num_local ? s_cnt[lane] : 0;
      int const c1 = lane + 32 < p.num_local ? s_cnt[lane + 32] : 0;
      int const c2 = lane + 64 < p.num_local ? s_cnt[lane + 64] : 0;
      int const c3 = lane + 96 < p.num_local ? s_cnt[lane + 96] : 0;
      int const k0 = (c0 + (1 << tile_log2) - 1) >> tile_log2;
      int const k1 = (c1 + (1 << tile_log2) - 1) >> tile_log2;
      int const k2 = (c2 + (1 << tile_log2) - 1) >> tile_log2;
      int const k3 = (c3 + (1 << tile_log2) - 1) >> tile_log2;
      int i0 = k0, i1 = k1, i2 = k2, i3 = k3;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int const v0 = __shfl_up_sync(0xffffffffu, i0, d);
        int const v1 = __shfl_up_sync(0xffffffffu, i1, d);
        int const v2 = __shfl_up_sync(0xffffffffu, i2, d);
        int const v3 = __shfl_up_sync(0xffffffffu, i3, d);
        if (lane >= d) {
          i0 += v0;
          i1 += v1;
          i2 += v2;
          i3 += v3;
        }
      }
      int const tot0 = __shfl_sync(0xffffffffu, i0, 31);
      int const tot1 = tot0 + __shfl_sync(0xffffffffu, i1, 31);
      int const tot2 = tot1 + __shfl_sync(0xffffffffu, i2, 31);
      int const o0 = i0 - k0;
      int const o1 = tot0 + i1 - k1;
      int const o2 = tot1 + i2 - k2;
      int const o3 = tot2 + i3 - k3;
      s_off[lane] = o0;
      s_off[lane + 32] = o1;
      s_off[lane + 64] = o2;
      s_off[lane + 96] = o3;
      if (lane < p.num_local) p.scratch[kOff + lane] = o0 << tile_log2;
      if (lane + 32 < p.num_local) p.scratch[kOff + lane + 32] = o1 << tile_log2;
      if (lane + 64 < p.num_local) p.scratch[kOff + lane + 64] = o2 << tile_log2;
      if (lane + 96 < p.num_local) p.scratch[kOff + lane + 96] = o3 << tile_log2;
      if (lane == 31) {
        int const total = tot2 + i3;
        s_off[kMaxLocal] = total;
        *p.s_nne = total;
        *p.s_total = total << tile_log2;
      }
    }
    __threadfence();
    __syncthreads();
    // Publish offsets immediately so peer routing CTAs wake up while last CTA writes CTA maps/ntpe!
    if (tid == 0) st_release_gpu(p.scratch + kReady, target_ready);

    int const total = s_off[kMaxLocal];
    for (int c = tid; c < total; c += THREADS) {
      int e = 0;
      while (e + 1 < p.num_local && s_off[e + 1] <= c) ++e;
      int const lim1 = (c + 1) << tile_log2;
      int const lim = min(lim1, (s_off[e] << tile_log2) + s_cnt[e]);
      if (c < p.s_cta_cap) {
        p.s_cta_batch[c] = e;
        p.s_cta_mn[c] = lim;
      }
      for (int row = lim; row < lim1; ++row)
        if (row < p.s_p2t_cap) p.s_p2t[row] = -1;
    }
    for (int e = tid; e < p.num_experts; e += THREADS) {
      int const le = e - p.local_offset;
      p.s_ntpe[e] = (le >= 0 && le < p.num_local) ? s_cnt[le] : 0;
    }
    // Convert s_off to row offsets for unified Phase 3 scatter below
    __syncthreads();
    if (tid < p.num_local) s_off[tid] <<= tile_log2;
    __syncthreads();
  } else {
    // Wait for last routing CTA to publish offsets
    if (tid == 0) {
      for (int spins = 1;; ++spins) {
        if (ld_acquire_gpu(p.scratch + kReady) == target_ready) break;
        if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
    }
    if (timed_out)
      report_and_trap(p.round_state, me, "timed out waiting for route_cta_mcta publish");
    __syncthreads();
    if (tid < p.num_local) s_off[tid] = p.scratch[kOff + tid];
    __syncthreads();
  }

  // Multi-CTA Phase 3: each routing CTA scatters ONLY its own local entries (~100 items!)
  int const nloc = s_nloc;
  for (int i = tid; i < nloc; i += THREADS) {
    int const ent = my_list[2 * i];
    int const code = my_list[2 * i + 1];
    int const le = code >> 24;
    int const perm = s_off[le] + s_base[le] + (code & 0xFFFFFF);
    p.s_e2p[ent] = perm;
    if (perm < p.s_p2t_cap) p.s_p2t[perm] = p.p2_expanded ? ent : ent / TOPK;
  }
}

template <int TOPK, int THREADS>
__global__ void __launch_bounds__(THREADS) frecvDispatchKernel(DispatchParams const p) {
  constexpr int IDV = (TOPK + 3) / 4;
  constexpr int ROWB = 16 * IDV;

  // Routing CTAs occupy blockIdx.x in [0, p.route_ctas) -> always Wave-0 co-resident!
  int const r_ctas = p.has_slot ? p.route_ctas : 0;
  if (static_cast<int>(blockIdx.x) < r_ctas) {
    route_cta_mcta<TOPK, THREADS>(p, static_cast<int>(blockIdx.x));
    __syncthreads();
    griddep_launch();
    return;
  }

  int const blk = static_cast<int>(blockIdx.x) - r_ctas;
  int const tid = threadIdx.x, lane = tid & 31;
  int const t = blk / p.blocks_per_token;
  int const chunk = blk % p.blocks_per_token;
  int const vec = chunk * THREADS + tid;
  int const row_vectors = p.payload_vectors + p.scale_vectors;
  int const ep = p.ep_size, me = p.ep_rank, T = p.T;

  __shared__ unsigned long long s_target_mask, s_mask;
  __shared__ int s_set, s_nsrc;
  __shared__ __align__(16) uint32_t s_ids_row[4 * IDV];
  __shared__ __align__(16) uint32_t s_w_row[4 * IDV];
  __shared__ int s_src[kMaxRanks];

  griddep_wait();
  bool const tok = t < p.n_local_tokens;
  if (tid < 32) {
    int epoch = 0;
    if (lane == 0) epoch = ld_volatile_int(p.round_state + kEpoch);
    uint32_t weight = 0;
    if (chunk == 0 && tok && lane < TOPK) weight = p.w_in[static_cast<int64_t>(t) * TOPK + lane];
    int expert = -1, rank = -1;
    if (tok && lane < TOPK) {
      expert = p.ids_in[static_cast<int64_t>(t) * TOPK + lane];
      rank = (expert >= 0 && expert < p.num_experts) ? expert / p.experts_per_rank : -1;
    }
    uint32_t const same = __match_any_sync(0xffffffffu, rank);
    int const target_rank = (rank >= 0 && __ffs(same) - 1 == lane) ? rank : -1;
    uint32_t const lo = __reduce_or_sync(0xffffffffu, rank >= 0 && rank < 32 ? 1u << rank : 0u);
    uint32_t const hi = __reduce_or_sync(0xffffffffu, rank >= 32 ? 1u << (rank - 32) : 0u);
    uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
    if (lane < 4 * IDV) {
      uint32_t const id = static_cast<uint32_t>(expert);
      s_ids_row[lane] = lane < TOPK ? (id == kIdsSentinel ? inv : id) : inv;
      s_w_row[lane] = lane < TOPK ? canon_word(weight) : 0u;
    }
    if (chunk == 0 && tok && lane < TOPK)
      p.topk_target_ranks[static_cast<int64_t>(t) * TOPK + lane] = target_rank;
    if (lane == 0) {
      s_set = epoch & 1;
      s_target_mask =
          static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
      s_mask = 0ull;
    }
  }
  __syncthreads();
  uint64_t const tm = s_target_mask;
  int const set = s_set;
  int64_t const my_row = static_cast<int64_t>(me) * T + t;

  // D3: send ids + weights before payload (ring-rotated across peers to eliminate NVLink incast).
  if (chunk == 0) {
    uint4 const no_target = splat(static_cast<uint32_t>(p.invalid_id));
    int64_t const land = (static_cast<int64_t>(t) * ep + me) * ROWB;
    int const rot_d3 = (me + t) % ep;
    for (int item = tid; item < ep * IDV; item += THREADS) {
      int const raw_peer = item / IDV, v = item % IDV;
      int const peer = (raw_peer + rot_d3) % ep;
      bool const is_target = (tm >> peer) & 1ull;
      uint4 const ids = is_target ? reinterpret_cast<uint4 const*>(s_ids_row)[v] : no_target;
      if (peer == me) {
        uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
        uint4 const wv = reinterpret_cast<uint4 const*>(s_w_row)[v];
        uint32_t const wwords[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          int const k = 4 * v + q;
          if (k >= TOPK) continue;
          p.recv_ids[my_row * TOPK + k] = static_cast<int32_t>(words[q]);
          if (is_target) {
            p.recv_w[my_row * TOPK + k] = wwords[q];
            if (p.has_slot) p.s_w[my_row * TOPK + k] = wwords[q];
          }
        }
        continue;
      }
      uint8_t* const pw = p.fi_ws0 + static_cast<int64_t>(peer) * p.fi_stride + land + v * 16;
      st_relaxed_sys_v4(pw + p.ids_offset + set * p.ids_set_bytes, ids);
      if (is_target)
        st_relaxed_sys_v4(pw + p.weights_offset, reinterpret_cast<uint4 const*>(s_w_row)[v]);
    }
  }

  // D2: push canonical NVFP4 payload + scales directly into targets' frecv landing buffer.
  // Ring-rotate destination order by (me + t) so all EP ranks spread NVLink traffic uniformly
  // across destinations (eliminates 16-to-1 / 32-to-1 NVLink RX incast!).
  if (tm && vec < row_vectors) {
    bool const pay = vec < p.payload_vectors;
    uint4 v;
    int64_t off;
    if (pay) {
      v = *reinterpret_cast<uint4 const*>(p.hs + static_cast<int64_t>(t) * p.payload_row_bytes +
                                          vec * 16);
      v = make_uint4(canon_fp4x8(v.x), canon_fp4x8(v.y), canon_fp4x8(v.z), canon_fp4x8(v.w));
      off = p.pay_offset + my_row * p.payload_row_bytes + vec * 16;
    } else {
      int const sv = vec - p.payload_vectors;
      v = *reinterpret_cast<uint4 const*>(p.hs_scale + static_cast<int64_t>(t) * p.scale_row_bytes +
                                          sv * 16);
      v = make_uint4(canon_word(v.x), canon_word(v.y), canon_word(v.z), canon_word(v.w));
      off = p.scale_offset + my_row * p.scale_row_bytes + sv * 16;
    }
    int const rot = (me + t) % ep;
    uint64_t const ep_mask = (ep == 64) ? ~0ull : ((1ull << ep) - 1ull);
    uint64_t m_rot = (rot == 0) ? tm : (((tm >> rot) | (tm << (ep - rot))) & ep_mask);
    for (; m_rot;) {
      int const d = pop_lowest(m_rot);
      int const dst_r = (d + rot >= ep) ? (d + rot - ep) : (d + rot);
      uint8_t* const dst = p.fr_ws0 + static_cast<int64_t>(dst_r) * p.fr_stride + off;
      if (dst_r == me) {
        *reinterpret_cast<uint4*>(dst) = v;
      } else {
        st_relaxed_sys_v4(dst, v);
      }
    }
  }

  // D4: poll peer ids rows.
  if (tid == 0 && ((tm >> me) & 1ull)) atomicOr(&s_mask, 1ull << me);
  bool timed_out = false;
  long long const wait_start = clock64();
  if (tid < ep * IDV) {
    int const src = tid / IDV, v = tid % IDV;
    if (src != me) {
      uint8_t const* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride +
                                  p.ids_offset + set * p.ids_set_bytes +
                                  (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16;
      uint4 ids;
      for (int spins = 1;; ++spins) {
        ids = ld_volatile_v4(addr);
        if (arrived(ids, kIdsSentinel)) break;
        if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
      if (!timed_out) {
        uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
        if (ids.x != inv || ids.y != inv || ids.z != inv || ids.w != inv)
          atomicOr(&s_mask, 1ull << src);
        uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
        int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          int const k = 4 * v + q;
          if (k >= TOPK) continue;
          if (chunk == 0) p.recv_ids[row * TOPK + k] = static_cast<int32_t>(words[q]);
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer ids (k4_frecv dispatch)");
  __syncthreads();
  uint64_t const mask = s_mask;
  if (chunk == 0 && tid == 0) {
    p.recv_source_mask[t] = mask;
    p.rearm_mask[t] = mask;
  }
  if (tid < 32) list_ranks(mask & ~(1ull << me), s_src, &s_nsrc);
  __syncthreads();
  int const nsrc = s_nsrc;

  // D6: poll, copy and re-arm weights rows.
  if (chunk == 0 && tid < nsrc * IDV) {
    int const src = s_src[tid / IDV], v = tid % IDV;
    uint8_t* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.weights_offset +
                          (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16;
    uint4 w;
    for (int spins = 1;; ++spins) {
      w = ld_volatile_v4(addr);
      if (arrived(w, kDataSentinel)) break;
      if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
        timed_out = true;
        break;
      }
    }
    if (!timed_out) {
      uint32_t const words[4] = {w.x, w.y, w.z, w.w};
      int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int const k = 4 * v + q;
        if (k >= TOPK) continue;
        p.recv_w[row * TOPK + k] = words[q];
        if (p.has_slot) p.s_w[row * TOPK + k] = words[q];
      }
      st_volatile_v4(addr, splat(kDataSentinel));
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer weights (k4_frecv dispatch)");

  // D5: poll landed NVFP4 payload + scale rows in-place.
  if (vec < row_vectors && nsrc > 0) {
    bool const pay = vec < p.payload_vectors;
    int64_t const rb = pay ? p.payload_row_bytes : p.scale_row_bytes;
    uint8_t const* const col =
        p.fr_ws0 + static_cast<int64_t>(me) * p.fr_stride +
        (pay ? p.pay_offset + static_cast<int64_t>(vec) * 16
             : p.scale_offset + static_cast<int64_t>(vec - p.payload_vectors) * 16);
    uint32_t const sentinel = pay ? kFp4Sentinel : kDataSentinel;
    for (int first = 0; first < nsrc && !timed_out; first += 8) {
      int const n = min(8, nsrc - first);
      uint8_t const* addr[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        addr[j] = j < n ? col + (static_cast<int64_t>(s_src[first + j]) * T + t) * rb : col;
      uint32_t pending = (1u << n) - 1u;
      for (int spins = 1; pending; ++spins) {
        uint4 v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if ((pending >> j) & 1u) v[j] = ld_volatile_v4(addr[j]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (((pending >> j) & 1u) && arrived(v[j], sentinel)) pending &= ~(1u << j);
        if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer rows (k4_frecv dispatch)");
  griddep_launch();
}

template <int TOPK, int THREADS>
__global__ void __launch_bounds__(THREADS) frecvCloseKernel(CloseParams const p) {
  constexpr int IDV = (TOPK + 3) / 4;
  constexpr int ROWB = 16 * IDV;
  int const tid = threadIdx.x;
  __shared__ int s_set;
  griddep_wait();
  if (tid == 0) s_set = ld_volatile_int(p.round_state + kEpoch) & 1;
  __syncthreads();
  uint8_t* const ids_rows = p.fi_ws0 + static_cast<int64_t>(p.ep_rank) * p.fi_stride +
                            p.ids_offset + s_set * p.ids_set_bytes;
  uint8_t* const fr = p.fr_ws0 + static_cast<int64_t>(p.ep_rank) * p.fr_stride;
  int const rv = p.payload_vectors + p.scale_vectors;
  for (int t = static_cast<int>(blockIdx.x); t < p.T; t += static_cast<int>(gridDim.x)) {
    for (int item = tid; item < p.ep_size * IDV; item += THREADS) {
      int const src = item / IDV, v = item % IDV;
      if (src == p.ep_rank) continue;
      st_cg_v4(ids_rows + (static_cast<int64_t>(t) * p.ep_size + src) * ROWB + v * 16,
               splat(kIdsSentinel));
    }
    for (uint64_t m = p.rearm_mask[t]; m;) {
      int64_t const row = static_cast<int64_t>(pop_lowest(m)) * p.T + t;
      for (int v = tid; v < rv; v += THREADS) {
        if (v < p.payload_vectors) {
          st_cg_v4(fr + p.pay_offset + row * p.payload_row_bytes + v * 16, splat(kFp4Sentinel));
        } else {
          st_cg_v4(
              fr + p.scale_offset + row * p.scale_row_bytes + (v - p.payload_vectors) * 16,
              splat(kDataSentinel));
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    int const prev = atomicAdd(p.round_state + kFinishedCombineBlocks, 1);
    if (prev == static_cast<int>(gridDim.x) - 1) {
      atomicExch(p.round_state + kFinishedCombineBlocks, 0);
      atomicAdd(p.round_state + kEpoch, 1);
    }
  }
  griddep_launch();
}

template <int THREADS, typename Kernel, typename Params>
void launch(Kernel kernel, Params const& p, int grid, bool pdl, cudaStream_t stream,
            char const* name) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(THREADS);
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

}  // namespace k4_frecv

namespace {
int64_t numel_of(TensorView t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  return n;
}
}  // namespace

int64_t k4_frecv_max_active_blocks(int64_t threads) {
  int max_blocks = 0;
  if (threads == 256) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, k4_frecv::frecvDispatchKernel<8, 256>, 256, 0);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, k4_frecv::frecvDispatchKernel<8, 128>, 128, 0);
  }
  int sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return static_cast<int64_t>(max_blocks) * static_cast<int64_t>(sms);
}

void k4_frecv_dispatch(TensorView hs, TensorView hs_scale, TensorView ids_in, TensorView w_in,
                       TensorView fi_ws, int64_t ids_offset, int64_t ids_set_bytes,
                       int64_t weights_offset, int64_t state_offset, int64_t mask_offset,
                       int64_t ttr_offset, TensorView fr_ws, int64_t pay_offset,
                       int64_t scale_offset, TensorView recv_ids, TensorView recv_w,
                       TensorView rearm_mask, TensorView scratch, Optional<TensorView> s_total,
                       Optional<TensorView> s_e2p, Optional<TensorView> s_p2t,
                       Optional<TensorView> s_w, Optional<TensorView> s_ntpe,
                       Optional<TensorView> s_cta_batch, Optional<TensorView> s_cta_mn,
                       Optional<TensorView> s_nne, int64_t tile_n, int64_t ep_rank,
                       int64_t tokens_per_rank, int64_t num_experts, int64_t local_offset,
                       int64_t num_local, int64_t invalid_id, int64_t timeout_cycles, bool pdl,
                       int64_t slot_flags, Optional<TensorView> s_list, int64_t route_ctas,
                       int64_t threads) {
  using namespace k4_frecv;
  TVM_FFI_ICHECK(fi_ws.ndim() == 2 && fr_ws.ndim() == 2 && fi_ws.size(0) == fr_ws.size(0));
  int64_t const ep = fi_ws.size(0);
  int64_t const n = ids_in.size(0);
  int64_t const topk = ids_in.size(1);
  int64_t const T = tokens_per_rank;
  int const thr = (threads == 256) ? 256 : 128;
  TVM_FFI_ICHECK(ep > 0 && ep <= kMaxRanks && ep_rank >= 0 && ep_rank < ep);
  TVM_FFI_ICHECK(topk == 8 || topk == 6 || topk == 4);
  TVM_FFI_ICHECK(ep * ((topk + 3) / 4) <= thr);
  TVM_FFI_ICHECK(n <= T && T > 0);
  TVM_FFI_ICHECK(num_local > 0 && num_local <= kMaxLocal)
      << "k4_frecv: num_local=" << num_local << " exceeds kMaxLocal=" << kMaxLocal;
  TVM_FFI_ICHECK(numel_of(scratch) >= kScratchWords && scratch.dtype() == dl_int32);
  TVM_FFI_ICHECK(route_ctas >= 1 && ep % route_ctas == 0)
      << "k4_frecv: route_ctas=" << route_ctas << " must divide ep=" << ep;

  int64_t const payload_row_bytes = hs.size(1);
  int64_t const scale_row_bytes = hs_scale.size(1);
  TVM_FFI_ICHECK(payload_row_bytes % 16 == 0 && scale_row_bytes % 16 == 0);

  DispatchParams p{};
  p.fi_ws0 = static_cast<uint8_t*>(fi_ws.data_ptr());
  p.fi_stride = fi_ws.stride(0);
  p.ids_offset = ids_offset;
  p.ids_set_bytes = ids_set_bytes;
  p.weights_offset = weights_offset;
  uint8_t* const mine = p.fi_ws0 + ep_rank * p.fi_stride;
  p.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
  p.recv_source_mask = reinterpret_cast<uint64_t*>(mine + mask_offset);
  p.topk_target_ranks = reinterpret_cast<int32_t*>(mine + ttr_offset);
  p.fr_ws0 = static_cast<uint8_t*>(fr_ws.data_ptr());
  p.fr_stride = fr_ws.stride(0);
  p.pay_offset = pay_offset;
  p.scale_offset = scale_offset;
  p.hs = static_cast<uint8_t const*>(hs.data_ptr());
  p.hs_scale = static_cast<uint8_t const*>(hs_scale.data_ptr());
  p.ids_in = static_cast<int32_t const*>(ids_in.data_ptr());
  p.w_in = static_cast<uint32_t const*>(w_in.data_ptr());
  p.recv_ids = static_cast<int32_t*>(recv_ids.data_ptr());
  p.recv_w = static_cast<uint32_t*>(recv_w.data_ptr());
  p.rearm_mask = static_cast<uint64_t*>(rearm_mask.data_ptr());
  p.scratch = static_cast<int32_t*>(scratch.data_ptr());
  bool const has_slot = s_total.has_value();
  p.has_slot = has_slot ? 1 : 0;
  p.route_ctas = has_slot ? static_cast<int>(route_ctas) : 0;
  if (has_slot) {
    TVM_FFI_ICHECK(s_e2p.has_value() && s_p2t.has_value() && s_w.has_value() &&
                   s_ntpe.has_value() && s_cta_batch.has_value() && s_cta_mn.has_value() &&
                   s_nne.has_value() && s_list.has_value());
    TVM_FFI_ICHECK(numel_of(s_list.value()) >= 2 * ep * T * topk);
    p.s_total = static_cast<int32_t*>(s_total.value().data_ptr());
    p.s_e2p = static_cast<int32_t*>(s_e2p.value().data_ptr());
    p.s_p2t = static_cast<int32_t*>(s_p2t.value().data_ptr());
    p.s_w = static_cast<uint32_t*>(s_w.value().data_ptr());
    p.s_ntpe = static_cast<int32_t*>(s_ntpe.value().data_ptr());
    p.s_cta_batch = static_cast<int32_t*>(s_cta_batch.value().data_ptr());
    p.s_cta_mn = static_cast<int32_t*>(s_cta_mn.value().data_ptr());
    p.s_nne = static_cast<int32_t*>(s_nne.value().data_ptr());
    p.s_list = static_cast<int32_t*>(s_list.value().data_ptr());
    p.s_p2t_cap = numel_of(s_p2t.value());
    p.s_cta_cap = std::min(numel_of(s_cta_batch.value()), numel_of(s_cta_mn.value()));
    int tile_log2 = 0;
    while ((int64_t(1) << tile_log2) < tile_n) ++tile_log2;
    p.tile_log2 = tile_log2;
    p.p2_expanded = (slot_flags & 1) ? 1 : 0;
  }
  p.ep_size = static_cast<int>(ep);
  p.ep_rank = static_cast<int>(ep_rank);
  p.T = static_cast<int>(T);
  p.n_local_tokens = static_cast<int>(n);
  p.num_experts = static_cast<int>(num_experts);
  p.experts_per_rank = static_cast<int>(num_experts / ep);
  p.local_offset = static_cast<int>(local_offset);
  p.num_local = static_cast<int>(num_local);
  p.invalid_id = static_cast<int32_t>(invalid_id);
  p.payload_row_bytes = static_cast<int>(payload_row_bytes);
  p.scale_row_bytes = static_cast<int>(scale_row_bytes);
  p.payload_vectors = static_cast<int>(payload_row_bytes / 16);
  p.scale_vectors = static_cast<int>(scale_row_bytes / 16);
  p.blocks_per_token = (p.payload_vectors + p.scale_vectors + thr - 1) / thr;
  p.timeout_cycles = timeout_cycles;

  cudaStream_t const stream = get_current_stream();
  int const grid = static_cast<int>(T) * p.blocks_per_token + p.route_ctas;
  if (thr == 256) {
    switch (topk) {
      case 8:
        launch<256>(frecvDispatchKernel<8, 256>, p, grid, pdl, stream, "k4_frecv_dispatch_256");
        break;
      case 6:
        launch<256>(frecvDispatchKernel<6, 256>, p, grid, pdl, stream, "k4_frecv_dispatch_256");
        break;
      default:
        launch<256>(frecvDispatchKernel<4, 256>, p, grid, pdl, stream, "k4_frecv_dispatch_256");
        break;
    }
  } else {
    switch (topk) {
      case 8:
        launch<128>(frecvDispatchKernel<8, 128>, p, grid, pdl, stream, "k4_frecv_dispatch_128");
        break;
      case 6:
        launch<128>(frecvDispatchKernel<6, 128>, p, grid, pdl, stream, "k4_frecv_dispatch_128");
        break;
      default:
        launch<128>(frecvDispatchKernel<4, 128>, p, grid, pdl, stream, "k4_frecv_dispatch_128");
        break;
    }
  }
}

void k4_frecv_close(TensorView fi_ws, int64_t ids_offset, int64_t ids_set_bytes,
                    int64_t state_offset, TensorView fr_ws, int64_t pay_offset,
                    int64_t scale_offset, TensorView rearm_mask, int64_t ep_rank,
                    int64_t tokens_per_rank, int64_t top_k, int64_t payload_row_bytes,
                    int64_t scale_row_bytes, bool pdl, int64_t threads) {
  using namespace k4_frecv;
  CloseParams p{};
  p.fi_ws0 = static_cast<uint8_t*>(fi_ws.data_ptr());
  p.fi_stride = fi_ws.stride(0);
  p.ids_offset = ids_offset;
  p.ids_set_bytes = ids_set_bytes;
  p.round_state = reinterpret_cast<int32_t*>(p.fi_ws0 + ep_rank * p.fi_stride + state_offset);
  p.fr_ws0 = static_cast<uint8_t*>(fr_ws.data_ptr());
  p.fr_stride = fr_ws.stride(0);
  p.pay_offset = pay_offset;
  p.scale_offset = scale_offset;
  p.rearm_mask = static_cast<uint64_t const*>(rearm_mask.data_ptr());
  p.ep_size = static_cast<int>(fi_ws.size(0));
  p.ep_rank = static_cast<int>(ep_rank);
  p.T = static_cast<int>(tokens_per_rank);
  p.payload_row_bytes = static_cast<int>(payload_row_bytes);
  p.scale_row_bytes = static_cast<int>(scale_row_bytes);
  p.payload_vectors = static_cast<int>(payload_row_bytes / 16);
  p.scale_vectors = static_cast<int>(scale_row_bytes / 16);
  cudaStream_t stream = get_current_stream();
  // Full T CTAs with st.global.cg finishes local L2 rearm in ~3-4 us (before qkv_a GEMM starts),
  // avoiding prolonged HBM bandwidth contention that stretched qkv_a when grid was capped at 32.
  int const grid = static_cast<int>(tokens_per_rank);
  if (threads == 256) {
    switch (top_k) {
      case 8:
        launch<256>(frecvCloseKernel<8, 256>, p, grid, pdl, stream, "k4_frecv_close_256");
        break;
      case 6:
        launch<256>(frecvCloseKernel<6, 256>, p, grid, pdl, stream, "k4_frecv_close_256");
        break;
      default:
        launch<256>(frecvCloseKernel<4, 256>, p, grid, pdl, stream, "k4_frecv_close_256");
        break;
    }
  } else {
    switch (top_k) {
      case 8:
        launch<128>(frecvCloseKernel<8, 128>, p, grid, pdl, stream, "k4_frecv_close_128");
        break;
      case 6:
        launch<128>(frecvCloseKernel<6, 128>, p, grid, pdl, stream, "k4_frecv_close_128");
        break;
      default:
        launch<128>(frecvCloseKernel<4, 128>, p, grid, pdl, stream, "k4_frecv_close_128");
        break;
    }
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_frecv_max_active_blocks, k4_frecv_max_active_blocks);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_frecv_dispatch, k4_frecv_dispatch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k4_frecv_close, k4_frecv_close);
