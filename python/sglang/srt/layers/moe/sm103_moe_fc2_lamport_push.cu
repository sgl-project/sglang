// SPDX-License-Identifier: Apache-2.0
//
// sm103_moe_fc2_lamport_push.cu:
//   Fused MoeFinalizeKernel + one-shot sentinel/Lamport BF16 combine + optional shared-expert add,
//   with `skip_single` support for FC2-epilogue direct NVLink Lamport combine push,
//   plus the one-wave `sm103_fc2_push_fin_push_wave` kernel for small/medium T.
//
// Lossless BF16 combine invariants:
//   - FP32 FMA accumulation in ascending top-k slot order, single BF16 round.
//   - Engages only on target NVFP4 CuteDSL layers (preserves pure-BF16 draft layers).
//
// Landing protocol invariants (matching k1_moex_tail.cu):
//   1. recv_source_mask[t] (uint64 at mask_offset of this rank's workspace slice):
//      bit s = 1 iff source rank s sent its token slot t to this rank.
//   2. For receive row r = s * T + t, idx[r][0..TOPK) holds permuted GEMM2 row index (-1 = not local),
//      and weights[r][0..TOPK) holds routing weights (fp32 or bf16).
//   3. Remote partial for source s != ep_rank goes to:
//        ws0 + s * ws_stride + combine_offset + (ep_rank * T + t) * H * 2
//      via 16-byte volatile global vector store with 0xFFFF -> 0x7FFF bf16 lane canonicalization.
//   4. Own partial for source s == ep_rank goes raw to:
//        own_out + (ep_rank * T + t) * H * 2
//   5. Direct FC2 epilogue push (`skip_single=1`): the CuTeDSL FC2 epilogue already pushed
//      (rules 2-4) every receive row whose source bit is set in recv_source_mask[t] AND whose
//      idx[r][0..TOPK) has EXACTLY ONE valid entry (`count == 1`), and skipped writing its dense
//      permuted GEMM2 row. This kernel skips those exact rows (no load, no FMA, no store) and
//      handles all remaining rows: multi-k rows (`count >= 2`), zero-k masked rows (`count == 0`,
//      pushing zeros), resetting `recv_source_mask[t] = 0ull`, and FULL receive/reduce + optional
//      folded shared-expert add.
//      Only valid with KSPLIT == 1 (under KSPLIT > 1, adding group 1's +0.f turns -0.0 into +0.0).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace sm103_fc2_push {

constexpr int kVecThreads = 128;  // 16-byte vectors per CTA (1024 bf16)
constexpr int kSourceLanes = 4;
constexpr int kMaxRanks = 64;
constexpr int kMaxTopK = 8;
constexpr int kSrcPerRound = 2;          // sources per source lane per round (loads in flight)
constexpr int kWaveEntriesPerRound = 16; // GEMM2 row loads in flight per thread (one-wave)
constexpr uint32_t kCombineSentinel = 0xFFFFFFFFu;
constexpr int kTimeoutReportedWord = 2;

struct CombineParams {
  uint8_t* my_combine_landing;
  uint8_t const* expert_output;
  int32_t const* topk_target_ranks;
  int32_t* round_state;
  int ep_size;
  int ep_rank;
  int top_k;
  int local_num_tokens;
  int max_tokens_per_rank;
  int hidden_size;
  int64_t timeout_cycles;
};

struct Params {
  const uint8_t* rows;       // GEMM2 output [P, row_stride] bf16
  int64_t row_stride_bytes;
  const void* weights;       // [ep * T, topk] fp32 or bf16
  int weights_fp32;
  const int32_t* idx;        // [ep * T, topk] int32 (expanded_idx_to_permuted_idx)
  uint8_t* own_out;          // combine input buffer [ep * T, H] bf16
  uint8_t* ws0;              // rank 0's workspace slice (every rank's slice is mapped here)
  int64_t ws_stride;         // bytes between rank slices
  int64_t combine_offset;    // Lamport/sentinel combine landing region
  uint64_t* recv_source_mask;  // this rank's [T]
  int32_t* counters;         // [>= T], zero between kernels
  uint8_t* dry_out;          // DRY: every row goes here instead
  int ep_size, ep_rank, T, H, topk, blocks_per_token;
  int skip_single;           // single-local-expert rows were pushed by FC2 epilogue; skip here
  // FULL: receive and reduce this rank's tokens via sentinel one-shot combine.
  uint8_t* output;
  const uint8_t* shared;  // FULL: optional [>= local_num_tokens, H] bf16 shared-expert output
  int64_t shared_stride_bytes;
  int local_num_tokens;
  CombineParams cp;
};

__device__ __forceinline__ uint4 load_volatile(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void store_volatile(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ bool combine_arrived(uint4 v) {
  return v.x != kCombineSentinel && v.y != kCombineSentinel && v.z != kCombineSentinel &&
         v.w != kCombineSentinel;
}

[[noreturn]] static __device__ __noinline__ void report_and_trap(int32_t* round_state, int ep_rank,
                                                                 char const* what) {
  if (atomicExch(round_state + kTimeoutReportedWord, 1) == 0)
    printf("sm103_fc2_push combine: rank %d %s\n", ep_rank, what);
  __threadfence_system();
  __trap();
}

__device__ __forceinline__ void list_target_ranks(CombineParams const& cp, int t, int top_k,
                                                  int* s_tsrc, int* s_tn) {
  int const lane = threadIdx.x;
  int const r =
      (lane < top_k) ? cp.topk_target_ranks[static_cast<int64_t>(t) * top_k + lane] : -1;
  uint32_t const valid = __ballot_sync(0xffffffffu, r >= 0);
  if (r >= 0) {
    uint32_t const below = (1u << lane) - 1u;
    s_tsrc[__popc(valid & below)] = r;
  }
  if (lane == 0) *s_tn = __popc(valid);
}

__device__ __forceinline__ uint4 load_vec(const void* ptr) {
  return *reinterpret_cast<uint4 const*>(ptr);
}

__device__ __forceinline__ uint32_t canon_lanes(uint32_t word) {
  if ((word & 0xFFFFu) == 0xFFFFu) word = (word & 0xFFFF0000u) | 0x7FFFu;
  if ((word >> 16) == 0xFFFFu) word = (word & 0x0000FFFFu) | 0x7FFF0000u;
  return word;
}

__device__ __forceinline__ uint4 canon(uint4 v) {
  return make_uint4(canon_lanes(v.x), canon_lanes(v.y), canon_lanes(v.z), canon_lanes(v.w));
}

template <int TOPK>
__device__ __forceinline__ bool one_valid_k(int const (&idx)[TOPK]) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) c += idx[k] >= 0 ? 1 : 0;
  return c == 1;
}

__device__ __forceinline__ void unpack(uint4 v, float (&f)[8]) {
  uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack(float const (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void receive_and_write_output(Params const& p, int t, int vec,
                                                         int const* s_tsrc, int tn,
                                                         bool& timed_out) {
  int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
  long long const wait_start = clock64();
  uint4 const sentinel =
      make_uint4(kCombineSentinel, kCombineSentinel, kCombineSentinel, kCombineSentinel);
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
  for (int i = 0; i < tn && !timed_out; ++i) {
    int const r = s_tsrc[i];
    int64_t const row_off = (static_cast<int64_t>(r) * p.T + t) * row_bytes + vec * 16;
    uint4 got;
    if (r == p.ep_rank) {
      got = load_vec(p.cp.expert_output + row_off);
    } else {
      uint8_t* const addr = p.cp.my_combine_landing + row_off;
      for (int spins = 1;; ++spins) {
        got = load_volatile(addr);
        if (combine_arrived(got)) break;
        if ((spins & 63) == 0 && clock64() - wait_start > p.cp.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
      if (!timed_out) store_volatile(addr, sentinel);
    }
    if (!timed_out) {
      float x[8];
      unpack(got, x);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = __fadd_rn(acc[e], x[e]);
    }
  }
  if (!timed_out) {
    uint4 routed = (tn > 0) ? pack(acc) : make_uint4(0u, 0u, 0u, 0u);
    if (p.shared != nullptr) {
      uint4 const sh = *reinterpret_cast<uint4 const*>(
          p.shared + static_cast<int64_t>(t) * p.shared_stride_bytes + vec * 16);
      float a[8], b[8];
      unpack(routed, a);
      unpack(sh, b);
#pragma unroll
      for (int e = 0; e < 8; ++e) a[e] = __fadd_rn(b[e], a[e]);
      routed = pack(a);
    }
    *reinterpret_cast<uint4*>(p.output + (static_cast<int64_t>(t) * p.H) * 2 + vec * 16) = routed;
  }
}

// ---------------------------------------------------------------------------
// 4-lane finPushKernel (handles arbitrary T; supports DRY, FULL, skip_single)
// ---------------------------------------------------------------------------
template <int TOPK, int KSPLIT, bool DRY, bool FULL>
__global__ void __launch_bounds__(kVecThreads) finPushKernel(Params p) {
  // blockIdx.x = (t * blocks_per_token + chunk) * kSourceLanes + lane
  int const lane = blockIdx.x % kSourceLanes;
  int const chunk = (blockIdx.x / kSourceLanes) % p.blocks_per_token;
  int const t = blockIdx.x / (kSourceLanes * p.blocks_per_token);
  int const tid = threadIdx.x;
  int const vec = chunk * kVecThreads + tid;
  bool const active = vec * 8 < p.H;
  constexpr int kMaxPerLane = kMaxRanks / kSourceLanes;

  __shared__ int s_src[kMaxPerLane];
  __shared__ int s_n;
  __shared__ int s_idx[kMaxPerLane][TOPK];
  __shared__ float s_w[kMaxPerLane][TOPK];

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // Prologue (before PDL wait): routing metadata was ready before GEMM1 started.
  if (tid < 32) {
    uint64_t const all = p.recv_source_mask[t];
    bool const own = (all >> p.ep_rank) & 1ull;
    uint64_t const mask = all & ~(1ull << p.ep_rank);
    int const first = own ? 1 : 0;
    uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
    uint32_t const below = (1u << tid) - 1u;
    if ((low >> tid) & 1u) {
      int const j = first + __popc(low & below);
      if (j % kSourceLanes == lane) s_src[j / kSourceLanes] = tid;
    }
    if ((high >> tid) & 1u) {
      int const j = first + __popc(low) + __popc(high & below);
      if (j % kSourceLanes == lane) s_src[j / kSourceLanes] = 32 + tid;
    }
    if (tid == 0) {
      if (own && lane == 0) s_src[0] = p.ep_rank;
      int const total = first + __popc(low) + __popc(high);
      s_n = total > lane ? (total - lane + kSourceLanes - 1) / kSourceLanes : 0;
    }
  }
  __syncthreads();
  int const n = s_n;
  for (int i = tid; i < n * TOPK; i += kVecThreads) {
    int const j = i / TOPK, k = i % TOPK;
    int64_t const r = static_cast<int64_t>(s_src[j]) * p.T + t;
    s_idx[j][k] = p.idx[r * TOPK + k];
    s_w[j][k] = p.weights_fp32
                    ? static_cast<float const*>(p.weights)[r * TOPK + k]
                    : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
  }
  __syncthreads();

  // Wait for GEMM2 output (and all FC2-epilogue direct Lamport pushes).
  asm volatile("griddepcontrol.wait;" ::: "memory");

  if (active) {
    int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
    for (int j0 = 0; j0 < n; j0 += kSrcPerRound) {
      uint4 v[kSrcPerRound][TOPK];
      bool skip[kSrcPerRound];
#pragma unroll
      for (int q = 0; q < kSrcPerRound; ++q) {
        int const j = j0 + q;
        skip[q] = j >= n || (p.skip_single && one_valid_k<TOPK>(s_idx[j]));
      }
      // Every load of the round in flight before any FMA.
#pragma unroll
      for (int q = 0; q < kSrcPerRound; ++q) {
        int const j = j0 + q;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          int const pi = skip[q] ? -1 : s_idx[j][k];
          if (pi >= 0)
            v[q][k] = load_vec(p.rows + static_cast<int64_t>(pi) * p.row_stride_bytes + vec * 16);
        }
      }
#pragma unroll
      for (int q = 0; q < kSrcPerRound; ++q) {
        int const j = j0 + q;
        if (skip[q]) continue;
        float total[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) total[e] = 0.f;
#pragma unroll
        for (int g = 0; g < KSPLIT; ++g) {
          float acc[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
          for (int k = g; k < TOPK; k += KSPLIT) {
            if (s_idx[j][k] < 0) continue;
            float x[8];
            unpack(v[q][k], x);
            float const w = s_w[j][k];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = __fmaf_rn(w, x[e], acc[e]);
          }
          if (g == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) total[e] = acc[e];
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) total[e] = __fadd_rn(total[e], acc[e]);
          }
        }
        uint4 const out = pack(total);
        int const s = s_src[j];
        if constexpr (DRY) {
          *reinterpret_cast<uint4*>(p.dry_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                    vec * 16) = out;
        } else if (s == p.ep_rank) {
          *reinterpret_cast<uint4*>(p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                    vec * 16) = out;
        } else {
          uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride + p.combine_offset +
                               (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes + vec * 16;
          store_volatile(dst, canon(out));
        }
      }
    }
  }

  if constexpr (FULL) {
    __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
    __shared__ int s_tn;
    if (lane == 0 && t < p.local_num_tokens) {
      if (tid < 32) list_target_ranks(p.cp, t, TOPK, s_tsrc, &s_tn);
      __syncthreads();
      bool timed_out = false;
      if (active) receive_and_write_output(p, t, vec, s_tsrc, s_tn, timed_out);
      if (timed_out)
        report_and_trap(p.cp.round_state, p.ep_rank, "timed out waiting for a peer (4lane)");
    }
  }

  if constexpr (!DRY) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      int const prev = atomicAdd(p.counters + t, 1);
      if (prev == p.blocks_per_token * kSourceLanes - 1) {
        p.recv_source_mask[t] = 0ull;
        p.counters[t] = 0;
      }
    }
  }
}

template <int TOPK, int KSPLIT>
void launch(Params const& p, bool dry, bool full, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.T * p.blocks_per_token * kSourceLanes);
  cfg.blockDim = dim3(kVecThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err =
      dry    ? cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, true, false>, p)
      : full ? cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, false, true>, p)
             : cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, false, false>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "sm103_fc2_push_fin_push launch failed: " << cudaGetErrorString(err);
}

// ---------------------------------------------------------------------------
// One-wave finPushWaveKernel (grid = T * blocks_per_token, <= 4 CTAs/SM):
//   Every CTA handles all remaining (multi-k / zero-k) sources of slot t, then
//   performs sentinel/Lamport combine receive + optional folded shared add.
// ---------------------------------------------------------------------------
template <int TOPK>
__global__ void __launch_bounds__(kVecThreads, 4) finPushWaveKernel(Params p) {
  int const chunk = blockIdx.x % p.blocks_per_token;
  int const t = blockIdx.x / p.blocks_per_token;
  int const tid = threadIdx.x;
  int const vec = chunk * kVecThreads + tid;
  bool const active = vec * 8 < p.H;
  constexpr int kMaxEntries = kMaxRanks * TOPK;
  constexpr unsigned kFull = 0xFFFFFFFFu;

  __shared__ int s_idx[kMaxRanks * TOPK];
  __shared__ float s_w[kMaxRanks * TOPK];
  __shared__ int s_src[kMaxRanks];
  __shared__ int s_ent_row[kMaxEntries];
  __shared__ float s_ent_w[kMaxEntries];
  __shared__ int s_ent_tag[kMaxEntries];  // source rank | 0x100 on source's last entry
  __shared__ uint64_t s_mask;
  __shared__ int s_ne;
  __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
  __shared__ int s_tn;
  __shared__ bool s_last;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  bool const receives = t < p.local_num_tokens;

  // Prologue (before PDL wait): routing metadata was ready before GEMM1 started.
  for (int i = tid; i < p.ep_size * TOPK; i += kVecThreads) {
    int const s = i / TOPK, k = i % TOPK;
    int64_t const r = static_cast<int64_t>(s) * p.T + t;
    s_idx[i] = p.idx[r * TOPK + k];
    s_w[i] = p.weights_fp32
                 ? static_cast<float const*>(p.weights)[r * TOPK + k]
                 : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
  }
  if (tid == 32) s_mask = p.recv_source_mask[t];
  if (tid < 32 && receives) list_target_ranks(p.cp, t, TOPK, s_tsrc, &s_tn);
  __syncthreads();

  if (tid == 32) s_last = atomicAdd(p.counters + t, 1) == p.blocks_per_token - 1;

  // Warp 0 builds source list (own first, then ascending) and compact entry list.
  if (tid < 32) {
    uint64_t const all = s_mask;
    bool const own = (all >> p.ep_rank) & 1ull;
    uint64_t const others = all & ~(1ull << p.ep_rank);
    int const first = own ? 1 : 0;
    uint32_t const low = static_cast<uint32_t>(others), high = static_cast<uint32_t>(others >> 32);
    uint32_t const below = (1u << tid) - 1u;
    if ((low >> tid) & 1u) s_src[first + __popc(low & below)] = tid;
    if ((high >> tid) & 1u) s_src[first + __popc(low) + __popc(high & below)] = 32 + tid;
    if (tid == 0 && own) s_src[0] = p.ep_rank;
    int const n = first + __popc(low) + __popc(high);
    __syncwarp();

    int cnt[2], base[2];
    int total = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int const j = h * 32 + tid;
      int c = 0;
      if (j < n) {
        int const s = s_src[j];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) c += s_idx[s * TOPK + k] >= 0 ? 1 : 0;
        // Single-k row already pushed by FC2 epilogue (0 entries); otherwise >= 1 entry.
        c = (p.skip_single && c == 1) ? 0 : (c > 0 ? c : 1);
      }
      int x = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int const y = __shfl_up_sync(kFull, x, o);
        if (tid >= o) x += y;
      }
      cnt[h] = c;
      base[h] = total + x - c;
      total += __shfl_sync(kFull, x, 31);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int const j = h * 32 + tid;
      if (j < n && cnt[h] > 0) {
        int const s = s_src[j];
        int e = base[h];
        int const last = base[h] + cnt[h] - 1;
        bool any = false;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          int const r = s_idx[s * TOPK + k];
          if (r >= 0) {
            s_ent_row[e] = r;
            s_ent_w[e] = s_w[s * TOPK + k];
            s_ent_tag[e] = s | (e == last ? 0x100 : 0);
            ++e;
            any = true;
          }
        }
        if (!any) {
          s_ent_row[e] = -1;
          s_ent_w[e] = 0.f;
          s_ent_tag[e] = s | 0x100;
        }
      }
    }
    if (tid == 0) s_ne = total;
  }
  __syncthreads();

  // Wait for GEMM2 output (and all FC2-epilogue direct Lamport pushes).
  asm volatile("griddepcontrol.wait;" ::: "memory");

  int const num_entries = s_ne;
  if (active) {
    int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    for (int e0 = 0; e0 < num_entries; e0 += kWaveEntriesPerRound) {
      uint4 v[kWaveEntriesPerRound];
#pragma unroll
      for (int i = 0; i < kWaveEntriesPerRound; ++i) {
        int const r = e0 + i < num_entries ? s_ent_row[e0 + i] : -1;
        if (r >= 0)
          v[i] = load_vec(p.rows + static_cast<int64_t>(r) * p.row_stride_bytes + vec * 16);
      }
#pragma unroll
      for (int i = 0; i < kWaveEntriesPerRound; ++i) {
        int const e = e0 + i;
        if (e < num_entries) {
          if (s_ent_row[e] >= 0) {
            float x[8];
            unpack(v[i], x);
            float const w = s_ent_w[e];
#pragma unroll
            for (int el = 0; el < 8; ++el) acc[el] = __fmaf_rn(w, x[el], acc[el]);
          }
          int const tag = s_ent_tag[e];
          if (tag & 0x100) {
            uint4 const out = pack(acc);
            int const s = tag & 0xFF;
            if (s == p.ep_rank) {
              *reinterpret_cast<uint4*>(p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                        vec * 16) = out;
            } else {
              uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride +
                                   p.combine_offset +
                                   (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes +
                                   vec * 16;
              store_volatile(dst, canon(out));
            }
#pragma unroll
            for (int el = 0; el < 8; ++el) acc[el] = 0.f;
          }
        }
      }
    }
  }

  if (receives) {
    bool timed_out = false;
    if (active) receive_and_write_output(p, t, vec, s_tsrc, s_tn, timed_out);
    if (timed_out)
      report_and_trap(p.cp.round_state, p.ep_rank, "timed out waiting for a peer (wave)");
  }

  if (tid == 32 && s_last) {
    p.recv_source_mask[t] = 0ull;
    p.counters[t] = 0;
  }
}

template <int TOPK>
void launch_wave(Params const& p, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.T * p.blocks_per_token);
  cfg.blockDim = dim3(kVecThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, finPushWaveKernel<TOPK>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "sm103_fc2_push_fin_push_wave launch failed: " << cudaGetErrorString(err);
}

}  // namespace sm103_fc2_push

void sm103_fc2_push_fin_push(TensorView rows, TensorView weights, TensorView idx,
                             TensorView own_out, TensorView workspace, int64_t combine_offset,
                             int64_t mask_offset, TensorView counters, int64_t ep_rank,
                             int64_t ep_size, int64_t tokens_per_rank, int64_t ksplit,
                             TensorView dry_out, bool dry, bool pdl, TensorView output,
                             int64_t local_num_tokens, bool full, int64_t state_offset,
                             int64_t topk_target_ranks_offset, int64_t timeout_cycles,
                             Optional<TensorView> shared, bool skip_single) {
  CHECK_CUDA(rows);
  CHECK_INPUT(idx);
  CHECK_INPUT(weights);
  CHECK_INPUT(own_out);
  CHECK_INPUT(counters);
  TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && own_out.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
  TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
  int64_t const H = own_out.size(1);
  int64_t const topk = idx.size(1);
  TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
  TVM_FFI_ICHECK(ep_size > 0 && ep_size <= sm103_fc2_push::kMaxRanks && ep_rank >= 0 &&
                 ep_rank < ep_size);
  TVM_FFI_ICHECK(idx.size(0) == ep_size * tokens_per_rank && own_out.size(0) == idx.size(0));
  TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);
  TVM_FFI_ICHECK(!(skip_single && dry))
      << "sm103_fc2_push: skip_single and dry are mutually exclusive";
  TVM_FFI_ICHECK(!(skip_single && ksplit > 1))
      << "sm103_fc2_push: skip_single requires ksplit == 1 for bit-exact -0.0 parity";

  sm103_fc2_push::Params p{};
  p.rows = static_cast<uint8_t const*>(rows.data_ptr());
  p.row_stride_bytes = rows.stride(0) * 2;
  p.weights = weights.data_ptr();
  p.weights_fp32 = weights.dtype() == dl_float32;
  p.idx = static_cast<int32_t const*>(idx.data_ptr());
  p.own_out = static_cast<uint8_t*>(own_out.data_ptr());
  p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.ws_stride = workspace.stride(0);
  p.combine_offset = combine_offset;
  p.recv_source_mask = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(workspace.data_ptr()) +
                                                   ep_rank * workspace.stride(0) + mask_offset);
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.dry_out = static_cast<uint8_t*>(dry_out.data_ptr());
  p.ep_size = static_cast<int>(ep_size);
  p.ep_rank = static_cast<int>(ep_rank);
  p.T = static_cast<int>(tokens_per_rank);
  p.H = static_cast<int>(H);
  p.topk = static_cast<int>(topk);
  p.blocks_per_token = static_cast<int>(H / 1024);
  p.skip_single = skip_single ? 1 : 0;
  p.output = static_cast<uint8_t*>(output.data_ptr());
  p.local_num_tokens = static_cast<int>(local_num_tokens);
  p.shared = nullptr;
  if (shared.has_value()) {
    TensorView const& sh = shared.value();
    TVM_FFI_ICHECK(full && sh.dtype() == dl_bfloat16 && sh.ndim() == 2 &&
                   sh.size(0) >= local_num_tokens && sh.size(1) == own_out.size(1) &&
                   sh.stride(1) == 1)
        << "sm103_fc2_push: shared must be [>= local_num_tokens, H] bf16 row-major (FULL only)";
    p.shared = static_cast<uint8_t const*>(sh.data_ptr());
    p.shared_stride_bytes = sh.stride(0) * 2;
  }
  if (full) {
    TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 &&
                   output.size(0) == local_num_tokens && output.size(1) == H &&
                   output.stride(1) == 1 && output.stride(0) == H)
        << "sm103_fc2_push FULL: output must be contiguous [local_num_tokens, H] bf16";
    TVM_FFI_ICHECK(local_num_tokens <= tokens_per_rank);
    sm103_fc2_push::CombineParams& cp = p.cp;
    uint8_t* const mine = p.ws0 + ep_rank * p.ws_stride;
    cp.my_combine_landing = mine + combine_offset;
    cp.expert_output = p.own_out;
    cp.topk_target_ranks = reinterpret_cast<int32_t const*>(mine + topk_target_ranks_offset);
    cp.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
    cp.ep_size = p.ep_size;
    cp.ep_rank = p.ep_rank;
    cp.top_k = static_cast<int>(topk);
    cp.local_num_tokens = p.local_num_tokens;
    cp.max_tokens_per_rank = p.T;
    cp.hidden_size = p.H;
    cp.timeout_cycles = timeout_cycles;
  }
  cudaStream_t stream = get_current_stream();
  bool const ks2 = ksplit > 1;
  switch (topk) {
    case 8:
      ks2 ? sm103_fc2_push::launch<8, 2>(p, dry, full, pdl, stream)
          : sm103_fc2_push::launch<8, 1>(p, dry, full, pdl, stream);
      break;
    case 6:
      ks2 ? sm103_fc2_push::launch<6, 2>(p, dry, full, pdl, stream)
          : sm103_fc2_push::launch<6, 1>(p, dry, full, pdl, stream);
      break;
    case 4:
      sm103_fc2_push::launch<4, 1>(p, dry, full, pdl, stream);
      break;
    case 2:
      sm103_fc2_push::launch<2, 1>(p, dry, full, pdl, stream);
      break;
    case 1:
      sm103_fc2_push::launch<1, 1>(p, dry, full, pdl, stream);
      break;
    default:
      TVM_FFI_ICHECK(false) << "sm103_fc2_push_fin_push: unsupported top_k " << topk;
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm103_fc2_push_fin_push, sm103_fc2_push_fin_push);

void sm103_fc2_push_fin_push_wave(TensorView rows, TensorView weights, TensorView idx,
                                  TensorView own_out, TensorView workspace, int64_t combine_offset,
                                  int64_t mask_offset, TensorView counters, int64_t ep_rank,
                                  int64_t ep_size, int64_t tokens_per_rank, int64_t ksplit,
                                  bool pdl, TensorView output, int64_t local_num_tokens,
                                  int64_t state_offset, int64_t topk_target_ranks_offset,
                                  int64_t timeout_cycles, Optional<TensorView> shared,
                                  bool skip_single) {
  CHECK_CUDA(rows);
  CHECK_INPUT(idx);
  CHECK_INPUT(weights);
  CHECK_INPUT(own_out);
  CHECK_INPUT(counters);
  TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && own_out.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
  TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
  TVM_FFI_ICHECK(ksplit == 1) << "sm103_fc2_push_fin_push_wave: requires ksplit == 1";
  int64_t const H = own_out.size(1);
  int64_t const topk = idx.size(1);
  TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
  TVM_FFI_ICHECK(ep_size > 0 && ep_size <= sm103_fc2_push::kMaxRanks && ep_rank >= 0 &&
                 ep_rank < ep_size);
  TVM_FFI_ICHECK(idx.size(0) == ep_size * tokens_per_rank && own_out.size(0) == idx.size(0));
  TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);
  TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 &&
                 output.size(0) == local_num_tokens && output.size(1) == H &&
                 output.stride(1) == 1 && output.stride(0) == H)
      << "sm103_fc2_push_fin_push_wave: output must be contiguous [local_num_tokens, H] bf16";
  TVM_FFI_ICHECK(local_num_tokens <= tokens_per_rank);
  int sms = 0;
  {
    int dev = 0;
    TVM_FFI_ICHECK(cudaGetDevice(&dev) == cudaSuccess);
    TVM_FFI_ICHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) ==
                   cudaSuccess);
  }
  TVM_FFI_ICHECK(tokens_per_rank * (H / 1024) <= 4 * static_cast<int64_t>(sms))
      << "sm103_fc2_push_fin_push_wave: grid " << tokens_per_rank * (H / 1024)
      << " exceeds 4 CTAs/SM (" << sms << " SMs)";

  sm103_fc2_push::Params p{};
  p.rows = static_cast<uint8_t const*>(rows.data_ptr());
  p.row_stride_bytes = rows.stride(0) * 2;
  p.weights = weights.data_ptr();
  p.weights_fp32 = weights.dtype() == dl_float32;
  p.idx = static_cast<int32_t const*>(idx.data_ptr());
  p.own_out = static_cast<uint8_t*>(own_out.data_ptr());
  p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.ws_stride = workspace.stride(0);
  p.combine_offset = combine_offset;
  p.recv_source_mask = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(workspace.data_ptr()) +
                                                   ep_rank * workspace.stride(0) + mask_offset);
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.dry_out = nullptr;
  p.ep_size = static_cast<int>(ep_size);
  p.ep_rank = static_cast<int>(ep_rank);
  p.T = static_cast<int>(tokens_per_rank);
  p.H = static_cast<int>(H);
  p.topk = static_cast<int>(topk);
  p.blocks_per_token = static_cast<int>(H / 1024);
  p.skip_single = skip_single ? 1 : 0;
  p.output = static_cast<uint8_t*>(output.data_ptr());
  p.local_num_tokens = static_cast<int>(local_num_tokens);
  p.shared = nullptr;
  if (shared.has_value()) {
    TensorView const& sh = shared.value();
    TVM_FFI_ICHECK(sh.dtype() == dl_bfloat16 && sh.ndim() == 2 &&
                   sh.size(0) >= local_num_tokens && sh.size(1) == own_out.size(1) &&
                   sh.stride(1) == 1)
        << "sm103_fc2_push_fin_push_wave: shared must be [>= local_num_tokens, H] bf16 row-major";
    p.shared = static_cast<uint8_t const*>(sh.data_ptr());
    p.shared_stride_bytes = sh.stride(0) * 2;
  }
  {
    sm103_fc2_push::CombineParams& cp = p.cp;
    uint8_t* const mine = p.ws0 + ep_rank * p.ws_stride;
    cp.my_combine_landing = mine + combine_offset;
    cp.expert_output = p.own_out;
    cp.topk_target_ranks = reinterpret_cast<int32_t const*>(mine + topk_target_ranks_offset);
    cp.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
    cp.ep_size = p.ep_size;
    cp.ep_rank = p.ep_rank;
    cp.top_k = static_cast<int>(topk);
    cp.local_num_tokens = p.local_num_tokens;
    cp.max_tokens_per_rank = p.T;
    cp.hidden_size = p.H;
    cp.timeout_cycles = timeout_cycles;
  }
  cudaStream_t stream = get_current_stream();
  switch (topk) {
    case 8:
      sm103_fc2_push::launch_wave<8>(p, pdl, stream);
      break;
    case 6:
      sm103_fc2_push::launch_wave<6>(p, pdl, stream);
      break;
    case 4:
      sm103_fc2_push::launch_wave<4>(p, pdl, stream);
      break;
    case 2:
      sm103_fc2_push::launch_wave<2>(p, pdl, stream);
      break;
    case 1:
      sm103_fc2_push::launch_wave<1>(p, pdl, stream);
      break;
    default:
      TVM_FFI_ICHECK(false) << "sm103_fc2_push_fin_push_wave: unsupported top_k " << topk;
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm103_fc2_push_fin_push_wave, sm103_fc2_push_fin_push_wave);
