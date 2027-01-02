#pragma once

// Fused {all-reduce + scattered short-conv} for Inkling (--enable-scattered-sconv
// with SGLANG_OPT_USE_INKLING_FUSED_AR_SCONV): the v3/v3b two-shot multimem
// all-reduce (inkling_all_reduce.cuh) with its slice partition changed from the
// flat vec range to a per-rank HIDDEN-CHANNEL shard, and the EPILOGUE SEAM
// filled in by the extend-style causal short-conv.
//
// The two-shot structure maps 1:1 onto the scattered-sconv chain
//   all_gather(sconv_shard(reduce_scatter(x)))  ==  this kernel:
//   * reduce phase  == reduce_scatter: rank r `multimem.ld_reduce`s its channel
//     columns [r*Hc, (r+1)*Hc) for every token (the switch sums all peers);
//   * epilogue      == sconv on the shard: the conv along tokens is fully local
//     to the rank (channelwise conv + channel shard => each rank owns the full
//     token history of its channels; conv-state cache and weights are sharded);
//   * broadcast     == all_gather: `multimem.st` of the POST-conv values into
//     the OUT region reassembles [T, H] on every rank.
//
// OUT-OF-PLACE: broadcasts land in a dedicated OUT region, NOT the input
// slices, because the conv taps of later tokens re-read the *reduced pre-conv*
// values of earlier tokens (in-place would clobber them). One OUT region (no
// A/B) is safe for the same reason in-place v3 is: this kernel keeps BOTH
// barriers, so the next fused call's ENTRY barrier proves every peer's
// consumers (which run before that call on the peer's stream) already read the
// previous OUT contents.
//
// This file holds a family of kernels for the same {reduce, conv, broadcast}
// chain, tuned for different shapes -- the primary (chunked/tiled) kernel
// below, plus streaming and column-decode variants further down, each with its
// own design comment at its definition.
//
// Cross-token conv taps: taps that precede a token's SEQUENCE start come from
// the (sharded) conv-state cache gated by cache_mask -- exactly the prefix
// semantics of causal_conv1d.cuh. The reduced pre-conv x is also stored to a
// LOCAL [T, Hc] scratch, consumed in-kernel by the fused cache-update /
// prefix-cache track (Phase 3) -- there is no separate kernel call.
//
// Numerics: `multimem.ld_reduce` rounds to bf16 in the switch -- identical to
// the unfused torch reduce_scatter_out staging; conv accumulates in fp32 over
// those bf16 values and rounds once at the broadcast store, matching the
// unfused {RS -> causal_conv1d -> AG} chain bit-for-bit. bf16-only.

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "inkling_ar_barrier.cuh"
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace sglang {

constexpr uint32_t kSsVecElems = 8;  // bf16x8 = 16 B
constexpr int kSsPadSlot = -1;
constexpr uint32_t kSsMaxHcW = 6144;      // smem weight stage capacity (Hc * W)
constexpr uint32_t kSsTileElems = 17920;  // smem tile capacity (35 KB; 48 KB static limit incl. weights)

struct ArScatteredSconvParams {
  const void* __restrict__ mc_in;       // multicast base of [T, H] partial sums
  void* __restrict__ mc_out;            // multicast base of the [T, H] OUT region
  void* __restrict__ x_scratch;         // LOCAL [T, Hc] reduced pre-conv x
  void* __restrict__ cache;             // [slots, W-1, Hc] sharded conv cache (in-place)
  const void* __restrict__ safe_idx;    // int64 [B] clamped cache slots
  const void* __restrict__ cache_mask;  // bool  [B] has_initial_state & valid
  const void* __restrict__ ci;          // int32 [B] raw cache slots (PAD == -1)
  const void* __restrict__ has_init;    // bool  [B]
  const void* __restrict__ cu;          // int64 [B+1] query_start_loc
  const void* __restrict__ si;          // int32 [T] token -> sequence index
  const void* __restrict__ weight;      // bf16 [Hc, W] sharded depthwise taps
  const void* __restrict__ track_rows;  // int64 [B, W-1] gather rows (or null)
  const void* __restrict__ track_mask;  // bool  [B]      (or null)
  const void* __restrict__ track_dst;   // int64 [B]      (or null)
  // Fused add+RMSNorm tail (decode/verify): consumes the gathered OUT rows
  // locally after the exit barrier. norm_gamma == null -> phase skipped.
  const void* __restrict__ out_local;   // this rank's [T, H] view of OUT
  const void* __restrict__ norm_gamma;  // bf16 [H] (or null)
  void* __restrict__ norm_residual;     // bf16 [T, H] in/out (residual' = out + residual)
  void* __restrict__ norm_out;          // bf16 [T, H] normed hidden
  void* const* __restrict__ flag_ptrs;
  uint32_t* __restrict__ state;
  int64_t cache_stride_slot;
  int64_t cache_stride_w;
  int64_t track_dst_stride;
  float norm_eps;
  uint32_t rank;
  uint32_t T;
  uint32_t H;   // full hidden (row stride of mc_in / mc_out)
  uint32_t Hc;  // per-rank channel shard (row stride of x_scratch)
  uint32_t B;
  uint32_t chunk_rows;        // token rows per CTA chunk
  uint32_t cvec_chunks;       // cvec-range splits per token chunk
  uint32_t track_from_cache;  // decode: track = post-update window (nv), not scratch gathers
  uint32_t use_tile;          // chunked mode: stage tiles in smem, not global scratch
  uint32_t need_scratch;      // verify consumes x_scratch externally -> keep writing it
  // FULL-WIDTH mode (non-scattered sconv): cache is the replicated
  // [slots, W-1, H] tensor. Conv taps read this rank's columns at
  // cache_col0 (= rank * Hc); phase 3 updates ALL H columns on every rank
  // (window rows re-ld_reduced full-width -- B * (W-1) rows, negligible) so
  // the replicated cache stays coherent for full-width consumers (decode).
  uint32_t cache_col0;   // column offset of this rank's shard in the cache
  uint32_t full_update;  // phase 3 spans all H columns (replicated cache)
};

// Fused add+RMSNorm tail, shared by the chunked and streaming kernels. Works
// under BOTH exit barrier modes: each block's exit acquire made its
// peer-block's remote writes visible in the local memory hierarchy; the
// gpu-scope grid_local_sync (per-block mode) propagates that visibility to
// every local block, so any block may then read any full OUT row (the same
// reasoning that lets post-kernel consumers read OUT after a per-block exit
// barrier). One block per token row: residual' = OUT + residual (written back
// to norm_residual), norm_out = residual' * rsqrt(mean(residual'^2) + eps)
// * gamma -- flashinfer FusedAddRMSNorm semantics. No per-thread value stash:
// pass 2 re-reads the just-written bf16 residual (register pressure would
// otherwise spill the conv phases).
__device__ __forceinline__ void ss_fused_norm_tail(const ArScatteredSconvParams& p) {
  const auto* outp = static_cast<const __nv_bfloat16*>(p.out_local);
  const auto* gamma = static_cast<const __nv_bfloat16*>(p.norm_gamma);
  auto* resid = static_cast<__nv_bfloat16*>(p.norm_residual);
  auto* nout = static_cast<__nv_bfloat16*>(p.norm_out);
  const uint32_t hvecs = p.H / kSsVecElems;
  __shared__ float red[32];
  for (uint32_t r = blockIdx.x; r < p.T; r += gridDim.x) {
    const int64_t base = static_cast<int64_t>(r) * p.H;
    float ssq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hvecs; i += blockDim.x) {
      const uint32_t c = i * kSsVecElems;
      const uint4 ov = *reinterpret_cast<const uint4*>(outp + base + c);
      const uint4 rv = *reinterpret_cast<const uint4*>(resid + base + c);
      const auto* oh = reinterpret_cast<const __nv_bfloat16*>(&ov);
      const auto* rh = reinterpret_cast<const __nv_bfloat16*>(&rv);
      __nv_bfloat16 sb[kSsVecElems];
#pragma unroll
      for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
        const float v = __bfloat162float(oh[j]) + __bfloat162float(rh[j]);
        ssq += v * v;
        sb[j] = __float2bfloat16(v);
      }
      *reinterpret_cast<uint4*>(resid + base + c) = *reinterpret_cast<const uint4*>(sb);
    }
    // Block-reduce ssq (warp shuffle + one shared round).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ssq += __shfl_down_sync(0xffffffffu, ssq, off);
    }
    if ((threadIdx.x & 31u) == 0) red[threadIdx.x >> 5] = ssq;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
      }
      if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float rms = rsqrtf(red[0] / static_cast<float>(p.H) + p.norm_eps);
    for (uint32_t i = threadIdx.x; i < hvecs; i += blockDim.x) {
      const uint32_t c = i * kSsVecElems;
      const uint4 sv = *reinterpret_cast<const uint4*>(resid + base + c);
      const uint4 gv = *reinterpret_cast<const uint4*>(gamma + c);
      const auto* sh = reinterpret_cast<const __nv_bfloat16*>(&sv);
      const auto* gh = reinterpret_cast<const __nv_bfloat16*>(&gv);
      __nv_bfloat16 ob[kSsVecElems];
#pragma unroll
      for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
        ob[j] = __float2bfloat16(__bfloat162float(sh[j]) * rms * __bfloat162float(gh[j]));
      }
      *reinterpret_cast<uint4*>(nout + base + c) = *reinterpret_cast<const uint4*>(ob);
    }
    __syncthreads();  // red[] reuse across rows
  }
}

template <typename DType, uint32_t kNumGPU, int W, bool USE_SILU, bool USE_RESIDUAL, bool kPerBlockBarrier>
__global__
__launch_bounds__(1024, 1) void inkling_ar_scattered_sconv_kernel(const __grid_constant__ ArScatteredSconvParams p) {
  static_assert(std::is_same_v<DType, __nv_bfloat16>, "multimem path is bf16-only");
  constexpr int W1 = W - 1;

  // ---- Weight staging: the [Hc, W] taps into smem BEFORE the entry
  // barrier, so the global loads complete under the barrier spin. Stage B
  // otherwise re-loads every channel's taps per (token, cvec) item.
  __shared__ alignas(16) __nv_bfloat16 smem_w[kSsMaxHcW];
  // Tile stage: the reduced (halo + tile) lives in smem in chunked mode --
  // the global x_scratch round-trip (plus its 4x tap-read amplification,
  // ~60 MB/site at T=4096) was eating the fusion's HBM savings vs the
  // unfused chain. Phase 3 re-ld_reduces its few rows instead.
  __shared__ alignas(16) __nv_bfloat16 smem_x[kSsTileElems];
  // Below ~8K tokens the per-block copy outweighs the stage-B savings
  // (little barrier spin to hide it under); read taps from global there.
  const bool use_smw = p.T >= 8192;
  if (use_smw) {
    const auto* wg = static_cast<const __nv_bfloat16*>(p.weight);
    const uint32_t nw = p.Hc * W;
    for (uint32_t i = threadIdx.x; i < nw; i += blockDim.x)
      smem_w[i] = wg[i];
    __syncthreads();  // smem_w visible to the whole block
  }

  // ---- ENTRY barrier: all peers' producer partials are visible ----
  if constexpr (kPerBlockBarrier) {
    inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);
  } else {
    inkling_ar::grid_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank, 0, /*publish_writes=*/false);
  }

  const uint32_t stride = gridDim.x * blockDim.x;
  const auto* si = static_cast<const int32_t*>(p.si);
  const auto* cu = static_cast<const int64_t*>(p.cu);
  const auto* safe_idx = static_cast<const int64_t*>(p.safe_idx);
  const auto* cmask = static_cast<const bool*>(p.cache_mask);
  const auto* cache = static_cast<const __nv_bfloat16*>(p.cache);
  const auto* mc_in = static_cast<const __nv_bfloat16*>(p.mc_in);
  auto* mc_out = static_cast<__nv_bfloat16*>(p.mc_out);
  auto* scratch = static_cast<__nv_bfloat16*>(p.x_scratch);

  // PIPELINED CHUNK design (single grid sync). The conv's only cross-thread
  // dependency is W-1 token rows backward, so each CTA owns a contiguous
  // (token-chunk x cvec-range) tile: stage A ld_reduces the tile plus its own
  // W-1 halo rows into the shared scratch (all loads independent), a CTA-local
  // __syncthreads publishes them, and stage B convolves + broadcasts. CTAs
  // never wait on each other -- one CTA's broadcast overlaps the next CTA's
  // reduce, restoring the reduce<->broadcast pipelining a global drain would
  // forfeit. Halo rows overlap neighbouring chunks' main rows; both write the
  // same ld_reduce value to the same scratch slot (benign). The single
  // grid_local_sync below only fences the (tiny) phase-3 cache update.
  const uint32_t cvecs = p.Hc / kSsVecElems;
  const uint32_t token_chunks = (p.T + p.chunk_rows - 1) / p.chunk_rows;
  const uint32_t total_chunks = token_chunks * p.cvec_chunks;
  const uint32_t cvec_per = (cvecs + p.cvec_chunks - 1) / p.cvec_chunks;
  const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;

  for (uint32_t chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x) {
    const uint32_t tc = chunk / p.cvec_chunks;
    const uint32_t cc = chunk % p.cvec_chunks;
    const uint32_t t0 = tc * p.chunk_rows;
    const uint32_t t1 = min(t0 + p.chunk_rows, p.T);
    const uint32_t c0 = min(cc * cvec_per, cvecs);
    const uint32_t c1 = min(c0 + cvec_per, cvecs);
    const uint32_t ncv = c1 - c0;
    if (ncv == 0) continue;
    const uint32_t h0 = t0 > W1 ? t0 - W1 : 0;  // include halo rows

    // ---- Stage A: independent ld_reduces of (halo + tile) into the smem
    // tile (chunked mode) or global scratch (zero-halo / verify) ----
    const uint32_t ncv8 = ncv * kSsVecElems;  // smem tile row stride (elems)
    {
      const uint32_t rows = t1 - h0;
      const uint32_t items = rows * ncv;
      for (uint32_t i = threadIdx.x; i < items; i += blockDim.x) {
        const uint32_t t = h0 + i / ncv;
        const uint32_t cv = i % ncv;
        const uint32_t lc = (c0 + cv) * kSsVecElems;
        const __nv_bfloat16* addr = mc_in + static_cast<int64_t>(t) * p.H + p.rank * p.Hc + lc;
        uint4 v;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(addr));
        if (p.use_tile) {
          *reinterpret_cast<uint4*>(smem_x + (t - h0) * ncv8 + cv * kSsVecElems) = v;
          if (p.need_scratch && t >= t0) {
            *reinterpret_cast<uint4*>(scratch + static_cast<int64_t>(t) * p.Hc + lc) = v;
          }
        } else {
          *reinterpret_cast<uint4*>(scratch + static_cast<int64_t>(t) * p.Hc + lc) = v;
        }
      }
    }
    __syncthreads();  // CTA-local: this chunk's scratch rows are visible

    // ---- Stage B: conv from scratch + broadcast ----
    {
      const uint32_t rows = t1 - t0;
      const uint32_t items = rows * ncv;
      for (uint32_t i = threadIdx.x; i < items; i += blockDim.x) {
        const uint32_t t = t0 + i / ncv;
        const uint32_t lc = (c0 + i % ncv) * kSsVecElems;
        const uint32_t col = p.rank * p.Hc + lc;
        const int s = si[t];
        const int64_t bos = cu[s];
        const bool cm = cmask[s];
        const int64_t cache_base = safe_idx[s] * p.cache_stride_slot + p.cache_col0 + lc;
        const uint32_t cv8 = lc - c0 * kSsVecElems;  // smem col offset (elems)
        const uint4 xt = p.use_tile ? *reinterpret_cast<const uint4*>(smem_x + (t - h0) * ncv8 + cv8)
                                    : *reinterpret_cast<const uint4*>(scratch + static_cast<int64_t>(t) * p.Hc + lc);

        uint4 taps[W1];
#pragma unroll
        for (int k = 0; k < W1; ++k) {
          const int64_t pos = static_cast<int64_t>(t) - (W1 - k);
          if (pos >= bos) {
            taps[k] = p.use_tile ? *reinterpret_cast<const uint4*>(smem_x + (pos - h0) * ncv8 + cv8)
                                 : *reinterpret_cast<const uint4*>(scratch + pos * p.Hc + lc);
          } else {
            const int64_t prow = pos - bos + W1;  // prefix row in [0, W1)
            taps[k] = cm ? *reinterpret_cast<const uint4*>(&cache[cache_base + prow * p.cache_stride_w])
                         : make_uint4(0, 0, 0, 0);
          }
        }

        // Taps from the smem stage: one 8B vector per channel at W == 4
        // (vs 32 scalar global loads), converted at use.
        const auto* wsrc = use_smw ? smem_w : static_cast<const __nv_bfloat16*>(p.weight);
        uint2 wraw[kSsVecElems];
#pragma unroll
        for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
          if constexpr (W == 4) {
            wraw[j] = *reinterpret_cast<const uint2*>(&wsrc[(lc + j) * W]);
          }
        }
        const auto wt = [&](int j, int w) -> float {
          if constexpr (W == 4) {
            return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wraw[j])[w]);
          } else {
            return __bfloat162float(wsrc[(lc + j) * W + w]);
          }
        };
        const auto* xh = reinterpret_cast<const __nv_bfloat16*>(&xt);
        __nv_bfloat162 yb[4];
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
          float yj[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int j = 2 * j2 + h;
            const float xj = __bfloat162float(xh[j]);
            float acc = xj * wt(j, W1);
#pragma unroll
            for (int k = 0; k < W1; ++k) {
              const float tap = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&taps[k])[j]);
              acc += tap * wt(j, k);
            }
            if constexpr (USE_SILU) acc = device::activation::silu(acc);
            if constexpr (USE_RESIDUAL) acc += xj;
            yj[h] = acc;
          }
          yb[j2] = __floats2bfloat162_rn(yj[0], yj[1]);
        }

        __nv_bfloat16* addr = mc_out + static_cast<int64_t>(t) * p.H + col;
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(addr),
                     "r"(reinterpret_cast<const uint32_t*>(yb)[0]),
                     "r"(reinterpret_cast<const uint32_t*>(yb)[1]),
                     "r"(reinterpret_cast<const uint32_t*>(yb)[2]),
                     "r"(reinterpret_cast<const uint32_t*>(yb)[3])
                     : "memory");
      }
    }
    __syncthreads();  // don't start the next chunk's stage A over this scratch... (regions disjoint; kept for clarity)
  }

  // ---- EXIT barrier first: peers' consumers wait only on the broadcasts,
  // not on our rank-local cache update (phase 3 below reads only local
  // scratch/metadata and writes the rank-sharded cache). ----
  if constexpr (kPerBlockBarrier) {
    inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);
  } else {
    inkling_ar::grid_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank, 1, /*publish_writes=*/true);
  }
  // WAR fence before phase 3 overwrites cache prefix rows that other local
  // blocks' stage-B taps may still be reading; the grid exit barrier already
  // grid-joins local blocks, so only the per-block mode needs it. It also
  // provides the cross-block visibility the norm phase relies on.
  if constexpr (kPerBlockBarrier) {
    inkling_ar::grid_local_sync(p.state);
  }

  // ---- Phase 3: fused update_sconv_cache + prefix-cache track. All source
  // rows live in the LOCAL x_scratch (it holds every token of the shard), so
  // this is pure local traffic. One thread owns all W-1 rows of one
  // (sequence, channel-vec) pair -- RAW-safe load-all-then-store, mirroring
  // the standalone kernel.
  {
    auto* wcache = static_cast<__nv_bfloat16*>(p.cache);
    const auto* cip = static_cast<const int32_t*>(p.ci);
    const auto* hinit = static_cast<const bool*>(p.has_init);
    // Full-width mode spans all H columns (replicated cache -- every rank
    // re-reduces the window rows full-width); scattered spans the shard.
    const uint32_t ucv = p.full_update ? p.H / kSsVecElems : cvecs;
    const uint32_t items3 = p.B * ucv;
    for (uint32_t it = gtid; it < items3; it += stride) {
      const uint32_t b = it / ucv;
      const uint32_t lc = (it % ucv) * kSsVecElems;
      const uint32_t ccol = p.full_update ? lc : p.cache_col0 + lc;
      const uint32_t mcol = p.full_update ? lc : p.rank * p.Hc + lc;
      const int slot = cip[b];
      const int64_t qlen = cu[b + 1] - cu[b];
      const bool updated = slot != kSsPadSlot && qlen > 0;
      uint4 nv_reg[W1];  // post-update window, reused by from-cache tracking
      if (updated) {
        const bool hs = hinit[b];
        const int64_t cb = static_cast<int64_t>(slot) * p.cache_stride_slot + ccol;
        uint4 old_reg[W1];
#pragma unroll
        for (int w = 0; w < W1; ++w) {
          old_reg[w] = *reinterpret_cast<const uint4*>(&wcache[cb + w * p.cache_stride_w]);
        }
        const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int w = 0; w < W1; ++w) {
          uint4 nv;
          if (qlen >= W1 - w) {
            const int64_t row = cu[b + 1] - W1 + w;
            if (p.full_update || (p.use_tile && !p.need_scratch)) {
              // Full-width columns never live in the local scratch; tiles
              // are per-CTA and scratch wasn't written. Re-reduce from the
              // pristine multicast input (bit-identical on a fixed
              // NVSwitch topology).
              const __nv_bfloat16* a3 = mc_in + row * p.H + mcol;
              asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                           : "=r"(nv.x), "=r"(nv.y), "=r"(nv.z), "=r"(nv.w)
                           : "l"(a3));
            } else {
              nv = *reinterpret_cast<const uint4*>(scratch + row * p.Hc + lc);
            }
          } else {
            uint4 shift = zero;
#pragma unroll
            for (int src = 0; src < W1; ++src) {
              if (src == w + qlen) shift = old_reg[src];
            }
            nv = hs ? shift : zero;
          }
          nv_reg[w] = nv;
          *reinterpret_cast<uint4*>(&wcache[cb + w * p.cache_stride_w]) = nv;
        }
      }
      if (p.track_mask != nullptr) {
        const auto* tmask = static_cast<const bool*>(p.track_mask);
        if (tmask[b]) {
          const int64_t dst = static_cast<const int64_t*>(p.track_dst)[static_cast<int64_t>(b) * p.track_dst_stride];
          const int64_t db = dst * p.cache_stride_slot + ccol;
          if (p.track_from_cache) {
            // Decode: snapshot the post-update window (mirrors the unfused
            // fused_causal_conv1d_update_decode track-copy semantics).
            if (updated) {
#pragma unroll
              for (int w = 0; w < W1; ++w) {
                *reinterpret_cast<uint4*>(&wcache[db + w * p.cache_stride_w]) = nv_reg[w];
              }
            }
          } else {
            const auto* trows = static_cast<const int64_t*>(p.track_rows);
#pragma unroll
            for (int w = 0; w < W1; ++w) {
              const int64_t row = trows[static_cast<int64_t>(b) * W1 + w];
              uint4 nv;
              if (p.full_update || (p.use_tile && !p.need_scratch)) {
                const __nv_bfloat16* a4 = mc_in + row * p.H + mcol;
                asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                             : "=r"(nv.x), "=r"(nv.y), "=r"(nv.z), "=r"(nv.w)
                             : "l"(a4));
              } else {
                nv = *reinterpret_cast<const uint4*>(scratch + row * p.Hc + lc);
              }
              *reinterpret_cast<uint4*>(&wcache[db + w * p.cache_stride_w]) = nv;
            }
          }
        }
      }
    }
  }

  // ---- Fused add+RMSNorm tail (decode/verify/extend). See ss_fused_norm_tail.
  if (p.norm_gamma != nullptr) {
    ss_fused_norm_tail(p);
  }
}

// Occupancy cap (same rationale as inkling_all_reduce.cuh: the grid barrier
// requires all blocks co-resident). Cached per (kernel, block_size, device).
template <typename Kernel>
uint32_t ss_max_resident_blocks(Kernel kernel, uint32_t block_size, DLDevice device) {
  const auto key = std::tuple{reinterpret_cast<const void*>(kernel), block_size, device.device_id};
  return host::init_once(key, [&] {
    const auto sm_count = host::runtime::get_sm_count(device.device_id);
    const auto bps = host::runtime::get_blocks_per_sm(kernel, block_size);
    CHECK_HOST(bps > 0) << block_size;
    return sm_count * bps;
  });
}

// ---------------------------------------------------------------------------
// STREAMING rolling-window variant: v3's exact per-element dataflow
// (ld_reduce -> st, no staging, full memory-level parallelism) with the conv
// carried in registers. Each thread walks a token range down ONE cvec column
// holding the last W-1 reduced vectors; every step is
//   v = ld_reduce(x[t, col]); y = conv(regs, v); st(out[t, col], y); shift.
// Warm-up re-reduces the W-1 halo rows once per walk (+ (W-1)/L remote
// traffic). No smem tile, no __syncthreads, no x_scratch, no A/B phases --
// this removes the stage split that serialized the reduce/broadcast streams.
// ---------------------------------------------------------------------------

template <typename DType, uint32_t kNumGPU, int W, bool USE_SILU, bool USE_RESIDUAL, bool kPerBlockBarrier>
__global__
__launch_bounds__(1024, 1) void inkling_ar_stream_sconv_kernel(const __grid_constant__ ArScatteredSconvParams p) {
  static_assert(std::is_same_v<DType, __nv_bfloat16>, "multimem path is bf16-only");
  constexpr int W1 = W - 1;

  if constexpr (kPerBlockBarrier) {
    inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);
  } else {
    inkling_ar::grid_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank, 0, false);
  }

  const auto* si = static_cast<const int32_t*>(p.si);
  const auto* cu = static_cast<const int64_t*>(p.cu);
  const auto* safe_idx = static_cast<const int64_t*>(p.safe_idx);
  const auto* cmask = static_cast<const bool*>(p.cache_mask);
  const auto* cache = static_cast<const __nv_bfloat16*>(p.cache);
  const auto* wp = static_cast<const __nv_bfloat16*>(p.weight);
  const auto* mc_in = static_cast<const __nv_bfloat16*>(p.mc_in);
  auto* mc_out = static_cast<__nv_bfloat16*>(p.mc_out);
  auto* scratch = static_cast<__nv_bfloat16*>(p.x_scratch);

  const uint32_t cvecs = p.Hc / kSsVecElems;
  const uint32_t L = p.chunk_rows;  // walk length (tokens per thread-walk)
  const uint32_t walks_t = (p.T + L - 1) / L;
  const uint32_t total = walks_t * cvecs;
  const uint32_t gstride = gridDim.x * blockDim.x;
  const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;

  for (uint32_t wk = gtid; wk < total; wk += gstride) {
    const uint32_t tw = wk / cvecs;  // token-walk index
    const uint32_t cv = wk % cvecs;
    const uint32_t lc = cv * kSsVecElems;     // column offset in the shard
    const uint32_t col = p.rank * p.Hc + lc;  // global column
    const uint32_t tw0 = tw * L;
    const uint32_t tw1 = min(tw0 + L, p.T);

    // Load the walk's tap window: re-reduce the W-1 halo rows (rows < tw0)
    // where they exist; sequence-prefix rows come from the cache below.
    uint4 taps[W1];  // taps[k] = reduced x at row t - (W1 - k)
#pragma unroll
    for (int k = 0; k < W1; ++k) {
      const int64_t pos = static_cast<int64_t>(tw0) - (W1 - k);
      if (pos >= 0) {
        const __nv_bfloat16* a = mc_in + pos * p.H + col;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(taps[k].x), "=r"(taps[k].y), "=r"(taps[k].z), "=r"(taps[k].w)
                     : "l"(a));
      } else {
        taps[k] = make_uint4(0, 0, 0, 0);
      }
    }

    // Per-channel taps as packed bf16x4 (8B) loads.
    uint2 wraw[kSsVecElems];
#pragma unroll
    for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
      if constexpr (W == 4) {
        wraw[j] = *reinterpret_cast<const uint2*>(&wp[(lc + j) * W]);
      }
    }
    const auto wt = [&](int j, int w) -> float {
      if constexpr (W == 4) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wraw[j])[w]);
      } else {
        return __bfloat162float(wp[(lc + j) * W + w]);
      }
    };

    for (uint32_t t = tw0; t < tw1; ++t) {
      const int sq = si[t];
      const int64_t bos = cu[sq];
      uint4 v;
      const __nv_bfloat16* a = mc_in + static_cast<int64_t>(t) * p.H + col;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(a));
      if (p.need_scratch) {
        *reinterpret_cast<uint4*>(scratch + static_cast<int64_t>(t) * p.Hc + lc) = v;
      }

      // Sequence-prefix taps override the rolling window near bos.
      const bool cm = cmask[sq];
      const int64_t cb = safe_idx[sq] * p.cache_stride_slot + p.cache_col0 + lc;
      uint4 tp[W1];
#pragma unroll
      for (int k = 0; k < W1; ++k) {
        const int64_t pos = static_cast<int64_t>(t) - (W1 - k);
        if (pos >= bos) {
          tp[k] = taps[k];
        } else {
          const int64_t prow = pos - bos + W1;
          tp[k] = cm ? *reinterpret_cast<const uint4*>(&cache[cb + prow * p.cache_stride_w]) : make_uint4(0, 0, 0, 0);
        }
      }

      const auto* xh = reinterpret_cast<const __nv_bfloat16*>(&v);
      __nv_bfloat162 yb[4];
#pragma unroll
      for (int j2 = 0; j2 < 4; ++j2) {
        float yj[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int j = 2 * j2 + hh;
          const float xj = __bfloat162float(xh[j]);
          float acc = xj * wt(j, W1);
#pragma unroll
          for (int k = 0; k < W1; ++k) {
            const float tap = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&tp[k])[j]);
            acc += tap * wt(j, k);
          }
          if constexpr (USE_SILU) acc = device::activation::silu(acc);
          if constexpr (USE_RESIDUAL) acc += xj;
          yj[hh] = acc;
        }
        yb[j2] = __floats2bfloat162_rn(yj[0], yj[1]);
      }
      __nv_bfloat16* ao = mc_out + static_cast<int64_t>(t) * p.H + col;
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(ao),
                   "r"(reinterpret_cast<const uint32_t*>(yb)[0]),
                   "r"(reinterpret_cast<const uint32_t*>(yb)[1]),
                   "r"(reinterpret_cast<const uint32_t*>(yb)[2]),
                   "r"(reinterpret_cast<const uint32_t*>(yb)[3])
                   : "memory");

      // Shift the rolling window.
#pragma unroll
      for (int k = 0; k < W1 - 1; ++k)
        taps[k] = taps[k + 1];
      taps[W1 - 1] = v;
    }
  }

  // Exit barrier + phase 3 + norm tail: identical to the chunked kernel.
  if constexpr (kPerBlockBarrier) {
    inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);
  } else {
    inkling_ar::grid_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank, 1, true);
  }
  if constexpr (kPerBlockBarrier) {
    inkling_ar::grid_local_sync(p.state);
  }
  {
    auto* wcache = static_cast<__nv_bfloat16*>(p.cache);
    const auto* cip = static_cast<const int32_t*>(p.ci);
    const auto* hinit = static_cast<const bool*>(p.has_init);
    // Full-width mode spans all H columns (replicated cache); see the
    // chunked kernel's phase 3.
    const uint32_t ucv = p.full_update ? p.H / kSsVecElems : cvecs;
    const uint32_t items3 = p.B * ucv;
    for (uint32_t it = gtid; it < items3; it += gstride) {
      const uint32_t b = it / ucv;
      const uint32_t lc = (it % ucv) * kSsVecElems;
      const uint32_t ccol = p.full_update ? lc : p.cache_col0 + lc;
      const uint32_t mcol = p.full_update ? lc : p.rank * p.Hc + lc;
      const int slot = cip[b];
      const int64_t qlen = cu[b + 1] - cu[b];
      const bool updated = slot != kSsPadSlot && qlen > 0;
      uint4 nv_reg[W1];
      if (updated) {
        const bool hs = hinit[b];
        const int64_t cb = static_cast<int64_t>(slot) * p.cache_stride_slot + ccol;
        uint4 old_reg[W1];
#pragma unroll
        for (int w = 0; w < W1; ++w) {
          old_reg[w] = *reinterpret_cast<const uint4*>(&wcache[cb + w * p.cache_stride_w]);
        }
        const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int w = 0; w < W1; ++w) {
          uint4 nv;
          if (qlen >= W1 - w) {
            const int64_t row = cu[b + 1] - W1 + w;
            const __nv_bfloat16* a3 = mc_in + row * p.H + mcol;
            asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                         : "=r"(nv.x), "=r"(nv.y), "=r"(nv.z), "=r"(nv.w)
                         : "l"(a3));
          } else {
            uint4 shift = zero;
#pragma unroll
            for (int src = 0; src < W1; ++src) {
              if (src == w + qlen) shift = old_reg[src];
            }
            nv = hs ? shift : zero;
          }
          nv_reg[w] = nv;
          *reinterpret_cast<uint4*>(&wcache[cb + w * p.cache_stride_w]) = nv;
        }
      }
      if (p.track_mask != nullptr) {
        const auto* tmask = static_cast<const bool*>(p.track_mask);
        if (tmask[b]) {
          const int64_t dst = static_cast<const int64_t*>(p.track_dst)[static_cast<int64_t>(b) * p.track_dst_stride];
          const int64_t db = dst * p.cache_stride_slot + ccol;
          if (p.track_from_cache) {
            if (updated) {
#pragma unroll
              for (int w = 0; w < W1; ++w) {
                *reinterpret_cast<uint4*>(&wcache[db + w * p.cache_stride_w]) = nv_reg[w];
              }
            }
          } else {
            const auto* trows = static_cast<const int64_t*>(p.track_rows);
#pragma unroll
            for (int w = 0; w < W1; ++w) {
              const int64_t row = trows[static_cast<int64_t>(b) * W1 + w];
              uint4 nv;
              const __nv_bfloat16* a4 = mc_in + row * p.H + mcol;
              asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                           : "=r"(nv.x), "=r"(nv.y), "=r"(nv.z), "=r"(nv.w)
                           : "l"(a4));
              *reinterpret_cast<uint4*>(&wcache[db + w * p.cache_stride_w]) = nv;
            }
          }
        }
      }
    }
  }

  if (p.norm_gamma != nullptr) {
    ss_fused_norm_tail(p);
  }
}

template <typename DType, uint32_t kNumGPU, int W, bool USE_SILU, bool USE_RESIDUAL>
struct ArScatteredSconvKernel {
  static_assert(kNumGPU >= 1 && kNumGPU <= 32, "kNumGPU must be in [1, 32]");
  static_assert(W >= 2, "conv kernel width W must be >= 2");

  static void
  run(tvm::ffi::TensorView in_buffer,   // this rank's [T, H] view of the input symm region
      tvm::ffi::TensorView x_scratch,   // LOCAL [T, Hc] bf16
      tvm::ffi::TensorView cache,       // [slots, W-1, Hc] (or [slots, W-1, H] when full_update) bf16
      tvm::ffi::TensorView safe_idx,    // int64 [B]
      tvm::ffi::TensorView cache_mask,  // bool [B]
      tvm::ffi::TensorView ci,          // int32 [B] raw slots (PAD == -1)
      tvm::ffi::TensorView has_init,    // bool [B]
      tvm::ffi::TensorView cu,          // int64 [B+1]
      tvm::ffi::TensorView si,          // int32 [>= T]
      tvm::ffi::TensorView weight,      // bf16 [Hc, W]
      tvm::ffi::TensorView track_rows,  // int64 [B, W-1] (numel 0 -> no track-by-rows)
      tvm::ffi::TensorView track_mask,  // bool [B] (numel 0 -> no tracking at all)
      tvm::ffi::TensorView track_dst,   // int64 [B] (possibly strided)
      tvm::ffi::Optional<tvm::ffi::TensorView> out_local,      // this rank's [T, H] view of OUT (norm reads)
      tvm::ffi::Optional<tvm::ffi::TensorView> norm_gamma,     // bf16 [H] (nullopt -> no fused norm)
      tvm::ffi::Optional<tvm::ffi::TensorView> norm_residual,  // bf16 [T, H] in/out
      tvm::ffi::Optional<tvm::ffi::TensorView> norm_out,       // bf16 [T, H]
      uintptr_t mc_in,
      uintptr_t mc_out,
      uintptr_t flag_ptrs_dev,
      uintptr_t state_ptr,
      int32_t rank,
      int32_t nb_override,
      int32_t bs_override,
      bool per_block_barrier,
      bool track_from_cache,
      float norm_eps,
      bool need_scratch,
      bool use_stream,
      int32_t stream_walk,
      bool full_update,
      int32_t cache_col0) {
    using namespace host;
    auto T_sym = SymbolicSize{"T"};
    auto H_sym = SymbolicSize{"H"};
    auto Hc_sym = SymbolicSize{"Hc"};
    auto B_sym = SymbolicSize{"B"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T_sym, H_sym})  //
        .with_dtype<DType>()
        .with_device(dev)
        .verify(in_buffer);
    TensorMatcher({T_sym, Hc_sym})  //
        .with_dtype<DType>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(x_scratch);

    const auto t_val = T_sym.unwrap();
    const auto h_val = H_sym.unwrap();
    const auto hc_val = Hc_sym.unwrap();
    CHECK_HOST(hc_val > 0 && hc_val % kSsVecElems == 0) << hc_val;
    CHECK_HOST(hc_val * kNumGPU == h_val) << hc_val << ' ' << h_val;
    CHECK_HOST(hc_val * W <= kSsMaxHcW) << hc_val * W;

    if (full_update) {
      // Non-scattered mode: the replicated [slots, W-1, H] cache. Conv taps
      // read this rank's columns at cache_col0; phase 3 updates all H.
      TensorMatcher({-1, W - 1, H_sym})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(16)
          .verify(cache);
      CHECK_HOST(cache_col0 >= 0 && cache_col0 % kSsVecElems == 0 && cache_col0 + hc_val <= h_val)
          << cache_col0 << ' ' << hc_val << ' ' << h_val;
      CHECK_HOST(!need_scratch);
    } else {
      TensorMatcher({-1, W - 1, Hc_sym})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(16)
          .verify(cache);
      CHECK_HOST(cache_col0 == 0) << cache_col0;
    }

    TensorMatcher({B_sym})  //
        .with_dtype<int64_t>()
        .with_device(dev)
        .verify(safe_idx);
    TensorMatcher({B_sym})  //
        .with_dtype(DLDataType{kDLBool, 8, 1})
        .with_device(dev)
        .verify(cache_mask)
        .verify(has_init);
    TensorMatcher({B_sym})  //
        .with_dtype<int32_t>()
        .with_device(dev)
        .verify(ci);
    const auto b_val = B_sym.unwrap();
    TensorMatcher({b_val + 1})  //
        .with_dtype<int64_t>()
        .with_device(dev)
        .verify(cu);
    TensorMatcher({-1})  //
        .with_dtype<int32_t>()
        .with_device(dev)
        .verify(si);
    CHECK_HOST(si.size(0) >= t_val) << si.size(0) << ' ' << t_val;
    if constexpr (W == 4) {
      TensorMatcher({Hc_sym, W})  //
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(weight);
    } else {
      TensorMatcher({Hc_sym, W})  //
          .with_dtype<DType>()
          .with_device(dev)
          .verify(weight);
    }

    // Track: mask numel > 0 turns tracking on; rows are required only for the
    // extend (gather) mode. Decode passes empty rows + track_from_cache.
    const auto do_track = track_mask.numel() > 0;
    if (do_track) {
      TensorMatcher({B_sym})  //
          .with_dtype(DLDataType{kDLBool, 8, 1})
          .with_device(dev)
          .verify(track_mask);
      TensorMatcher({B_sym})  //
          .with_strides({-1})
          .with_dtype<int64_t>()
          .with_device(dev)
          .verify(track_dst);
      if (!track_from_cache) {
        TensorMatcher({B_sym, W - 1})  //
            .with_dtype<int64_t>()
            .with_device(dev)
            .verify(track_rows);
      }
    }

    const auto do_norm = norm_gamma.has_value();
    if (do_norm) {
      CHECK_HOST(out_local.has_value() && norm_residual.has_value() && norm_out.has_value());
      TensorMatcher({H_sym})  //
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(16)
          .verify(norm_gamma.value());
      TensorMatcher({T_sym, H_sym})  //
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(16)
          .verify(out_local.value())
          .verify(norm_residual.value())
          .verify(norm_out.value());
    }

    CHECK_HOST(mc_in != 0 && mc_in % 16 == 0) << mc_in;
    CHECK_HOST(mc_out != 0 && mc_out % 16 == 0) << mc_out;
    CHECK_HOST(flag_ptrs_dev != 0 && flag_ptrs_dev % alignof(void*) == 0) << flag_ptrs_dev;
    CHECK_HOST(state_ptr != 0 && state_ptr % alignof(uint32_t) == 0) << state_ptr;
    CHECK_HOST(rank >= 0 && rank < static_cast<int32_t>(kNumGPU)) << rank;
    CHECK_HOST(nb_override >= 0) << nb_override;
    CHECK_HOST(bs_override == 0 || (bs_override >= 32 && bs_override <= 1024 && bs_override % 32 == 0)) << bs_override;
    CHECK_HOST(stream_walk >= 0) << stream_walk;

    if (t_val == 0) return;
    CHECK_HOST(b_val > 0);
    CHECK_HOST(cache.size(0) >= 1);

    const auto params = ArScatteredSconvParams{
        .mc_in = reinterpret_cast<const void*>(mc_in),
        .mc_out = reinterpret_cast<void*>(mc_out),
        .x_scratch = x_scratch.data_ptr(),
        .cache = cache.data_ptr(),
        .safe_idx = safe_idx.data_ptr(),
        .cache_mask = cache_mask.data_ptr(),
        .ci = ci.data_ptr(),
        .has_init = has_init.data_ptr(),
        .cu = cu.data_ptr(),
        .si = si.data_ptr(),
        .weight = weight.data_ptr(),
        .track_rows = do_track && !track_from_cache ? track_rows.data_ptr() : nullptr,
        .track_mask = do_track ? track_mask.data_ptr() : nullptr,
        .track_dst = do_track ? track_dst.data_ptr() : nullptr,
        .out_local = do_norm ? out_local.value().data_ptr() : nullptr,
        .norm_gamma = do_norm ? norm_gamma.value().data_ptr() : nullptr,
        .norm_residual = do_norm ? norm_residual.value().data_ptr() : nullptr,
        .norm_out = do_norm ? norm_out.value().data_ptr() : nullptr,
        .flag_ptrs = reinterpret_cast<void* const*>(flag_ptrs_dev),
        .state = reinterpret_cast<uint32_t*>(state_ptr),
        .cache_stride_slot = cache.stride(0),
        .cache_stride_w = cache.stride(1),
        .track_dst_stride = do_track ? track_dst.stride(0) : 0,
        .norm_eps = norm_eps,
        .rank = static_cast<uint32_t>(rank),
        .T = static_cast<uint32_t>(t_val),
        .H = static_cast<uint32_t>(h_val),
        .Hc = static_cast<uint32_t>(hc_val),
        .B = static_cast<uint32_t>(b_val),
        .chunk_rows = 1,
        .cvec_chunks = 1,
        .track_from_cache = track_from_cache ? 1u : 0u,
        .use_tile = 0,
        .need_scratch = 1,
        .cache_col0 = static_cast<uint32_t>(cache_col0),
        .full_update = full_update ? 1u : 0u,
    };

    const auto device = dev.unwrap();
    const auto block_size = bs_override > 0 ? static_cast<uint32_t>(bs_override) : 256u;
    const auto cvecs = params.Hc / kSsVecElems;
    const auto launch = [&](auto kernel) {
      uint32_t cap = ss_max_resident_blocks(kernel, block_size, device);
      if (per_block_barrier) cap = min(cap, inkling_ar::kMaxBarrierBlocks);
      if (nb_override > 0) cap = min(static_cast<uint32_t>(nb_override), cap);
      // Chunk geometry. Small T: ONE token chunk (zero halo) split across the
      // cvec range only -- cvec splits carry no halo and no dependency. Large
      // T: token chunks sized for a small halo fraction AND >= ~3 chunks per
      // CTA, so CTAs drift out of phase and one CTA's broadcast overlaps
      // another's reduce (simultaneous single-chunk CTAs would keep the
      // reduce/broadcast phases globally aligned).
      const uint32_t min_rows = 16u * (W - 1);  // halo overhead <= ~6%
      uint32_t chunk_rows;
      if (params.T <= 2u * min_rows * max(1u, cap / cvecs)) {
        chunk_rows = params.T;  // zero-halo mode: parallelism from cvec splits
      } else {
        chunk_rows = max(min_rows, host::div_ceil(params.T, 3u * cap));
      }
      const uint32_t token_chunks = host::div_ceil(params.T, chunk_rows);
      const uint32_t cvec_chunks =
          max(1u,
              min(cvecs,
                  max(cap / max(1u, token_chunks),
                      host::div_ceil(cvecs * min(chunk_rows, params.T) * 2u, block_size * max(1u, token_chunks)))));
      // Smem-tile mode for the chunked path: cap the per-chunk cvec range so
      // (chunk_rows + W-1) rows fit the 48 KB tile; zero-halo (small T) keeps
      // the global-scratch path (its traffic is negligible there).
      uint32_t cvec_chunks2 = cvec_chunks;
      // Tile mode only where the scratch traffic dominates (the forced
      // finer cvec split makes waves ragged at mid T; see T=4096 spot).
      bool use_tile = chunk_rows < params.T && params.T >= 8192;
      if (use_tile) {
        const uint32_t max_cvec8 = kSsTileElems / (chunk_rows + W - 1);
        const uint32_t max_cv = max_cvec8 / kSsVecElems;
        if (max_cv == 0) {
          use_tile = false;
        } else {
          cvec_chunks2 = max(cvec_chunks, host::div_ceil(cvecs, max_cv));
        }
      }
      auto pp = params;
      pp.chunk_rows = chunk_rows;
      pp.cvec_chunks = cvec_chunks2;
      pp.use_tile = use_tile ? 1u : 0u;
      pp.need_scratch = need_scratch ? 1u : 0u;
      const uint32_t num_blocks = min(cap, token_chunks * cvec_chunks2);
      LaunchKernel(num_blocks, block_size, device)(kernel, pp);
    };
    if (use_stream) {
      // Streaming rolling-window path: one walk of L tokens per thread down a
      // cvec column; nb/bs set the walk length (L = ceil(T*cvecs/threads)).
      const auto launch_stream = [&](auto kernel) {
        uint32_t cap = ss_max_resident_blocks(kernel, block_size, device);
        if (per_block_barrier) cap = min(cap, inkling_ar::kMaxBarrierBlocks);
        if (nb_override > 0) cap = min(static_cast<uint32_t>(nb_override), cap);
        const uint32_t threads = cap * block_size;
        const uint32_t L =
            stream_walk > 0 ? static_cast<uint32_t>(stream_walk) : max(48u, host::div_ceil(params.T * cvecs, threads));
        const uint32_t walks = host::div_ceil(params.T, L) * cvecs;
        const uint32_t nblk = min(cap, host::div_ceil(walks, block_size));
        auto pp = params;
        pp.chunk_rows = L;
        pp.use_tile = 0;
        pp.need_scratch = need_scratch ? 1u : 0u;
        LaunchKernel(nblk, block_size, device)(kernel, pp);
      };
      if (per_block_barrier) {
        launch_stream(inkling_ar_stream_sconv_kernel<DType, kNumGPU, W, USE_SILU, USE_RESIDUAL, true>);
      } else {
        launch_stream(inkling_ar_stream_sconv_kernel<DType, kNumGPU, W, USE_SILU, USE_RESIDUAL, false>);
      }
      return;
    }
    if (per_block_barrier) {
      launch(inkling_ar_scattered_sconv_kernel<DType, kNumGPU, W, USE_SILU, USE_RESIDUAL, true>);
    } else {
      launch(inkling_ar_scattered_sconv_kernel<DType, kNumGPU, W, USE_SILU, USE_RESIDUAL, false>);
    }
  }
};

// ---------------------------------------------------------------------------
// COLUMN DECODE V2: dedicated small-batch {two-shot AR + sharded sconv +
// add-RMSNorm}. Pure column design (no window replication) pays exactly two
// cross-rank rounds; this kernel strips everything else: ONE BLOCK PER TOKEN
// ROW with block-scoped barriers (block t <-> peer block t), all metadata /
// cache-window / weight / residual loads issued BEFORE the entry barrier so
// they land under the barrier spin, conv from registers, inline cache
// shift-update (+ track), then the full-row norm after the exit barrier.
// Decode rows are single-token sequences: every tap is cache prefix (no
// si/cu).
// ---------------------------------------------------------------------------

struct ColDecodeParams {
  const void* __restrict__ mc_in;      // multicast base of [T, H] partials
  void* __restrict__ mc_out;           // multicast base of the [T, H] OUT region
  const void* __restrict__ out_local;  // this rank's [T, H] OUT view
  void* const* __restrict__ flag_ptrs;
  uint32_t* __restrict__ state;
  void* __restrict__ cache;                // [pool, W-1, Hc] shard, in-place
  const void* __restrict__ cache_indices;  // int32 [T] (PAD == -1)
  const void* __restrict__ cache_mask;     // bool  [T]
  const void* __restrict__ weight;         // bf16 [Hc, W] shard
  const void* __restrict__ track_mask;     // bool  [T] (or null)
  const void* __restrict__ track_dst;      // int64 [T] (or null)
  const void* __restrict__ residual_in;    // [T, H]
  void* __restrict__ residual_out;         // [T, H]
  void* __restrict__ hs_out;               // [T, H]
  const void* __restrict__ norm_weight;    // [H]
  float eps;
  int64_t cache_stride_slot;
  int64_t cache_stride_w;
  int64_t track_dst_stride;
  uint32_t rank;
  uint32_t T;
  uint32_t H;
  uint32_t Hc;
};

template <typename DType, uint32_t kNumGPU, int W, bool USE_SILU, bool USE_RESIDUAL, int VPT>
__global__ __launch_bounds__(1024, 1) void inkling_ar_col_decode_kernel(const __grid_constant__ ColDecodeParams p) {
  static_assert(std::is_same_v<DType, __nv_bfloat16>, "multimem path is bf16-only");
  constexpr int W1 = W - 1;
  const uint32_t t = blockIdx.x;
  const uint32_t vecs = p.H / kSsVecElems;    // full-row vecs (norm)
  const uint32_t ovecs = p.Hc / kSsVecElems;  // own-shard vecs (reduce/conv)

  // Full-row lane map (norm) and own-shard lane map (reduce/conv).
  uint32_t c0[VPT];
  bool act[VPT];
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    const uint32_t v = threadIdx.x + i * blockDim.x;
    act[i] = v < vecs;
    c0[i] = (act[i] ? v : 0) * kSsVecElems;
  }
  const uint32_t ov = threadIdx.x;  // one own-vec per thread (ovecs <= blockDim)
  const bool own = ov < ovecs;
  const uint32_t olc = (own ? ov : 0) * kSsVecElems;

  // ---- 0. prefetch: everything independent of peers' partials ----
  const int ci = static_cast<const int32_t*>(p.cache_indices)[t];
  const bool valid = ci != kSsPadSlot;
  const int slot = valid ? ci : 0;
  const float cm = static_cast<const bool*>(p.cache_mask)[t] ? 1.0f : 0.0f;
  auto* cp = static_cast<__nv_bfloat16*>(p.cache);
  const auto* wp = static_cast<const __nv_bfloat16*>(p.weight);
  uint4 hist[W1];
  if (own) {
    const int64_t cb = static_cast<int64_t>(slot) * p.cache_stride_slot + olc;
#pragma unroll
    for (int w = 0; w < W1; ++w) {
      hist[w] = *reinterpret_cast<const uint4*>(&cp[cb + w * p.cache_stride_w]);
    }
  }
  // taps: uint2 per channel at W==4; per-thread 8 channels -> 8 uint2 loads
  uint2 wr8[kSsVecElems];
#pragma unroll
  for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
    if (own) {
      if constexpr (W == 4) {
        wr8[j] = *reinterpret_cast<const uint2*>(&wp[(olc + j) * W]);
      }
    }
  }
  uint4 res_raw[VPT];
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    if (act[i]) {
      res_raw[i] = *reinterpret_cast<const uint4*>(
          static_cast<const __nv_bfloat16*>(p.residual_in) + static_cast<int64_t>(t) * p.H + c0[i]);
    }
  }
  device::PDLWaitPrimary<true>();

  // ---- 1. entry: peers' producer partials visible (block t <-> peer t) ----
  inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);

  // ---- 2. reduce own columns + conv from registers + broadcast ----
  const auto* mc_in = static_cast<const __nv_bfloat16*>(p.mc_in);
  auto* mc_out = static_cast<__nv_bfloat16*>(p.mc_out);
  uint4 xb;
  if (own) {
    const __nv_bfloat16* a = mc_in + static_cast<int64_t>(t) * p.H + p.rank * p.Hc + olc;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w)
                 : "l"(a));
    const auto* xh = reinterpret_cast<const __nv_bfloat16*>(&xb);
    __nv_bfloat162 yb[4];
#pragma unroll
    for (int j2 = 0; j2 < 4; ++j2) {
      float yj[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int j = 2 * j2 + hh;
        const float xj = __bfloat162float(xh[j]);
        const auto wt = [&](int w) -> float {
          if constexpr (W == 4) {
            return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wr8[j])[w]);
          } else {
            return __bfloat162float(wp[(olc + j) * W + w]);
          }
        };
        float acc = xj * wt(W1);
#pragma unroll
        for (int k = 0; k < W1; ++k) {
          const float tap = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&hist[k])[j]);
          acc += tap * cm * wt(k);
        }
        if constexpr (USE_SILU) acc = device::activation::silu(acc);
        if constexpr (USE_RESIDUAL) acc += xj;
        yj[hh] = acc;
      }
      yb[j2] = __floats2bfloat162_rn(yj[0], yj[1]);
    }
    __nv_bfloat16* ao = mc_out + static_cast<int64_t>(t) * p.H + p.rank * p.Hc + olc;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(ao),
                 "r"(reinterpret_cast<const uint32_t*>(yb)[0]),
                 "r"(reinterpret_cast<const uint32_t*>(yb)[1]),
                 "r"(reinterpret_cast<const uint32_t*>(yb)[2]),
                 "r"(reinterpret_cast<const uint32_t*>(yb)[3])
                 : "memory");

    // ---- 3. inline cache shift-update (+ decode track snapshot) ----
    if (valid) {
      const int64_t cb = static_cast<int64_t>(slot) * p.cache_stride_slot + olc;
      const uint4 zero = make_uint4(0, 0, 0, 0);
      uint4 nv[W1];
#pragma unroll
      for (int w = 0; w < W1; ++w) {
        nv[w] = (w < W1 - 1) ? ((cm != 0.0f) ? hist[w + 1] : zero) : xb;
        *reinterpret_cast<uint4*>(&cp[cb + w * p.cache_stride_w]) = nv[w];
      }
      if (p.track_mask != nullptr && static_cast<const bool*>(p.track_mask)[t]) {
        const int64_t dst = static_cast<const int64_t*>(p.track_dst)[static_cast<int64_t>(t) * p.track_dst_stride];
        const int64_t db = dst * p.cache_stride_slot + olc;
#pragma unroll
        for (int w = 0; w < W1; ++w) {
          *reinterpret_cast<uint4*>(&cp[db + w * p.cache_stride_w]) = nv[w];
        }
      }
    }
  }

  // ---- 4. exit: all ranks' row-t broadcasts landed locally ----
  inkling_ar::block_system_barrier<kNumGPU>(p.state, p.flag_ptrs, p.rank);

  // ---- 5. full-row add+RMSNorm (flashinfer semantics) ----
  const auto* outp = static_cast<const __nv_bfloat16*>(p.out_local);
  float r[VPT][kSsVecElems];
  float sumsq = 0.0f;
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    if (!act[i]) continue;
    const uint4 ov4 = *reinterpret_cast<const uint4*>(outp + static_cast<int64_t>(t) * p.H + c0[i]);
    const auto* oh = reinterpret_cast<const __nv_bfloat16*>(&ov4);
    const auto* rh = reinterpret_cast<const __nv_bfloat16*>(&res_raw[i]);
#pragma unroll
    for (int j = 0; j < static_cast<int>(kSsVecElems); ++j) {
      const float v = __bfloat162float(oh[j]) + __bfloat162float(rh[j]);
      r[i][j] = v;
      sumsq += v * v;
    }
  }
  __shared__ float s_warp[32];
  __shared__ float s_inv;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sumsq += __shfl_down_sync(~0u, sumsq, off);
  if (lane == 0) s_warp[warp] = sumsq;
  __syncthreads();
  if (warp == 0) {
    const uint32_t nwarps = (blockDim.x + 31u) >> 5;
    float total = (lane < nwarps && lane < 32u) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      total += __shfl_down_sync(~0u, total, off);
    if (lane == 0) s_inv = rsqrtf(total / static_cast<float>(p.H) + p.eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const auto* gw = static_cast<const __nv_bfloat16*>(p.norm_weight);
  auto* ro = static_cast<__nv_bfloat16*>(p.residual_out) + static_cast<int64_t>(t) * p.H;
  auto* ho = static_cast<__nv_bfloat16*>(p.hs_out) + static_cast<int64_t>(t) * p.H;
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    if (!act[i]) continue;
    __nv_bfloat162 rr[4], hh2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g0 = __bfloat162float(gw[c0[i] + 2 * j]);
      const float g1 = __bfloat162float(gw[c0[i] + 2 * j + 1]);
      rr[j] = __floats2bfloat162_rn(r[i][2 * j], r[i][2 * j + 1]);
      hh2[j] = __floats2bfloat162_rn(r[i][2 * j] * inv * g0, r[i][2 * j + 1] * inv * g1);
    }
    *reinterpret_cast<uint4*>(ro + c0[i]) = *reinterpret_cast<const uint4*>(rr);
    *reinterpret_cast<uint4*>(ho + c0[i]) = *reinterpret_cast<const uint4*>(hh2);
  }
}

template <typename DType, uint32_t kNumGPU, int W, bool USE_SILU, bool USE_RESIDUAL>
struct ColDecodeKernel {
  template <int VPT>
  static void launch(const ColDecodeParams& params, uint32_t t_num, uint32_t block, DLDevice dev) {
    using namespace host;
    constexpr auto kernel = inkling_ar_col_decode_kernel<DType, kNumGPU, W, USE_SILU, USE_RESIDUAL, VPT>;
    LaunchKernel(dim3{t_num}, dim3{block}, dev)(kernel, params);
  }

  static void
  run(tvm::ffi::TensorView in_buffer,  // [T, H] view of the input symm region
      tvm::ffi::TensorView out_local,  // [T, H] view of the OUT symm region
      tvm::ffi::TensorView residual_in,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView hs_out,
      tvm::ffi::TensorView norm_weight,
      float eps,
      tvm::ffi::TensorView cache,          // [pool, W-1, Hc] shard
      tvm::ffi::TensorView cache_indices,  // int32 [T]
      tvm::ffi::TensorView cache_mask,     // bool [T]
      tvm::ffi::TensorView weight,         // bf16 [Hc, W] shard
      tvm::ffi::TensorView track_mask,     // bool [T] (numel 0 -> off)
      tvm::ffi::TensorView track_dst,      // int64 [T] (possibly strided)
      uintptr_t mc_in,
      uintptr_t mc_out,
      uintptr_t flag_ptrs_dev,
      uintptr_t state_ptr,
      int32_t rank,
      int32_t vecs_per_thread) {
    using namespace host;
    auto T_sym = SymbolicSize{"T"};
    auto H_sym = SymbolicSize{"H"};
    auto Hc_sym = SymbolicSize{"Hc"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T_sym, H_sym})  //
        .with_dtype<DType>()
        .with_device(dev)
        .verify(in_buffer);
    TensorMatcher({T_sym, H_sym})  //
        .with_dtype<DType>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(out_local)
        .verify(residual_in)
        .verify(residual_out)
        .verify(hs_out);
    TensorMatcher({H_sym})  //
        .with_dtype<DType>()
        .with_device(dev)
        .verify(norm_weight);
    TensorMatcher({-1, W - 1, Hc_sym})  //
        .with_strides({-1, -1, 1})
        .with_dtype<DType>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(cache);
    TensorMatcher({T_sym})  //
        .with_dtype<int32_t>()
        .with_device(dev)
        .verify(cache_indices);
    TensorMatcher({T_sym})  //
        .with_dtype(DLDataType{kDLBool, 8, 1})
        .with_device(dev)
        .verify(cache_mask);
    if constexpr (W == 4) {
      TensorMatcher({Hc_sym, W})  //
          .with_dtype<DType>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(weight);
    } else {
      TensorMatcher({Hc_sym, W})  //
          .with_dtype<DType>()
          .with_device(dev)
          .verify(weight);
    }

    const auto do_track = track_mask.numel() > 0;
    if (do_track) {
      TensorMatcher({T_sym})  //
          .with_dtype(DLDataType{kDLBool, 8, 1})
          .with_device(dev)
          .verify(track_mask);
      TensorMatcher({T_sym})  //
          .with_strides({-1})
          .with_dtype<int64_t>()
          .with_device(dev)
          .verify(track_dst);
    }

    const auto t_val = T_sym.unwrap();
    const auto h_val = H_sym.unwrap();
    const auto hc_val = Hc_sym.unwrap();
    CHECK_HOST(hc_val > 0 && hc_val % kSsVecElems == 0) << hc_val;
    CHECK_HOST(hc_val * kNumGPU == h_val) << hc_val << ' ' << h_val;
    CHECK_HOST(t_val >= 1 && t_val <= inkling_ar::kMaxBarrierBlocks) << t_val;
    CHECK_HOST(cache.size(0) >= 1);
    CHECK_HOST(mc_in != 0 && mc_in % 16 == 0) << mc_in;
    CHECK_HOST(mc_out != 0 && mc_out % 16 == 0) << mc_out;
    CHECK_HOST(flag_ptrs_dev != 0 && flag_ptrs_dev % alignof(void*) == 0) << flag_ptrs_dev;
    CHECK_HOST(state_ptr != 0 && state_ptr % alignof(uint32_t) == 0) << state_ptr;
    CHECK_HOST(rank >= 0 && rank < static_cast<int32_t>(kNumGPU)) << rank;
    CHECK_HOST(vecs_per_thread >= 0) << vecs_per_thread;
    const auto vpt = vecs_per_thread > 0 ? vecs_per_thread : 1;
    CHECK_HOST(vpt == 1 || vpt == 2 || vpt == 3 || vpt == 4) << vpt;

    const auto vecs = h_val / kSsVecElems;
    const auto ovecs = hc_val / kSsVecElems;
    const auto req_threads = host::div_ceil(vecs, vpt);
    CHECK_HOST(req_threads <= 1024) << vecs << ' ' << vpt;
    const auto block = static_cast<uint32_t>(host::div_ceil(req_threads, 32) * 32);
    // Own-shard lanes use one vec per thread: block must cover Hc/8.
    CHECK_HOST(block >= ovecs) << block << ' ' << ovecs;

    const auto params = ColDecodeParams{
        .mc_in = reinterpret_cast<const void*>(mc_in),
        .mc_out = reinterpret_cast<void*>(mc_out),
        .out_local = out_local.data_ptr(),
        .flag_ptrs = reinterpret_cast<void* const*>(flag_ptrs_dev),
        .state = reinterpret_cast<uint32_t*>(state_ptr),
        .cache = cache.data_ptr(),
        .cache_indices = cache_indices.data_ptr(),
        .cache_mask = cache_mask.data_ptr(),
        .weight = weight.data_ptr(),
        .track_mask = do_track ? track_mask.data_ptr() : nullptr,
        .track_dst = do_track ? track_dst.data_ptr() : nullptr,
        .residual_in = residual_in.data_ptr(),
        .residual_out = residual_out.data_ptr(),
        .hs_out = hs_out.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .eps = eps,
        .cache_stride_slot = cache.stride(0),
        .cache_stride_w = cache.stride(1),
        .track_dst_stride = do_track ? track_dst.stride(0) : 0,
        .rank = static_cast<uint32_t>(rank),
        .T = static_cast<uint32_t>(t_val),
        .H = static_cast<uint32_t>(h_val),
        .Hc = static_cast<uint32_t>(hc_val),
    };
    const auto device = dev.unwrap();
    switch (vpt) {
      case 1:
        launch<1>(params, params.T, block, device);
        break;
      case 2:
        launch<2>(params, params.T, block, device);
        break;
      case 3:
        launch<3>(params, params.T, block, device);
        break;
      case 4:
        launch<4>(params, params.T, block, device);
        break;
      default:
        SGL_PANIC << vpt;
    }
  }
};

}  // namespace sglang
