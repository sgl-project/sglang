// Kimi-K3.1 gfx950 TP8 post-MoE junction on HIP IPC peer memory, two launches in place of the
// [latent | shared] all-reduce, the latent RMSNorm and the LL all-gather of the attention read:
//
// pull: every rank reads every peer's flat [rows x 3584 latent | rows x 7168 shared] bf16 MoE
//   partials (same offset in each rank's pool) and reduces, in fp32 in source order 0..7 with
//   one bf16 rounding, its 448-column latent chunk of every row (into its IPC red region, with
//   the row's partial sum of squares) and its 896-column shared slice; after a cross-rank
//   barrier, one wave per row sums the 8 partial sums (fixed order, so every rank gets the same
//   rstd) and writes the RMSNorm'd latent bf16((x * rstd) * w), aiter rmsnorm2d_fwd's formula.
// gather: k3_attn_res_read's partials-mode read (attn_res/read_hip.cuh) with the LL push replaced
//   by a pull: each rank stores its finished 896-column slice of row t into its own IPC stream
//   scratch [2 parities][384][896] bf16, raises one flag per peer, and the peers read the slice.
//
// Every rank must launch the same sequence of row counts. Per-block (pull) and per-row (gather)
// epochs are rank-local and agree across ranks under that rule; the barriers over the same work
// split order every cross-call reuse of the pool, red and scratch regions.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#ifndef USE_ROCM
#error "kimi_k3/comm/moe_ar_junction_hip.cuh is a wave64 (ROCm) kernel"
#endif

namespace sglang {
namespace k3_moe_ar_junction {

inline constexpr int kWorld = 8, kL = 3584, kH = 7168, kSlice = 896, kMaxBlocks = 256, kMaxRows = 384;
inline constexpr int kShPacks = kSlice / 8;       // 112 packs of 8 bf16 per row of a slice
inline constexpr int kChPacks = kL / kWorld / 8;  // 56 packs of one row's latent chunk
inline constexpr int kPullThreads = 512;
// rows of the peers table (host side): pool, red, pull flags, gather scratch, gather flags
inline constexpr int kPeerTables = 5;

typedef uint4 pack_t;
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------- pull: latent AR + norm, shared RS

struct Peers {
  const char* src[kWorld];  // peer's partials buffer (same offset in each rank's IPC pool)
  char* red[kWorld];        // peer's reduced latent chunk [max_rows * 448] bf16, then sumsq fp32
  char* f[kWorld];          // peer's flag region
};

SGL_DEVICE pack_t ntload(const pack_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  pack_t r;
  r.x = v.x;
  r.y = v.y;
  r.z = v.z;
  r.w = v.w;
  return r;
}

SGL_DEVICE uint16_t f2bf(float f) {  // round to nearest even (no NaN inputs)
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

SGL_DEVICE void acc(float* a, const pack_t& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a[2 * i] += __uint_as_float(w[i] << 16);
    a[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u);
  }
}

SGL_DEVICE pack_t pk(const float* a) {
  pack_t r;
  r.x = uint32_t(f2bf(a[0])) | (uint32_t(f2bf(a[1])) << 16);
  r.y = uint32_t(f2bf(a[2])) | (uint32_t(f2bf(a[3])) << 16);
  r.z = uint32_t(f2bf(a[4])) | (uint32_t(f2bf(a[5])) << 16);
  r.w = uint32_t(f2bf(a[6])) | (uint32_t(f2bf(a[7])) << 16);
  return r;
}

SGL_DEVICE void xbar(const Peers& P, uint32_t* self_flags, int rank, uint32_t epoch) {
  __syncthreads();
  if (threadIdx.x < kWorld) {
    uint32_t* peer = reinterpret_cast<uint32_t*>(P.f[threadIdx.x]) + blockIdx.x * kWorld + rank;
    __scoped_atomic_store_n(peer, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    uint32_t* mine = self_flags + blockIdx.x * kWorld + threadIdx.x;
    while (__scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < epoch) {
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
  }
  __syncthreads();
}

SGL_DEVICE float wsum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 64);
  return v;
}

__global__ void __launch_bounds__(kPullThreads, 1) pull_kernel(
    Peers P,
    int rank,
    int rows,
    pack_t* __restrict__ shared_out,
    pack_t* __restrict__ latent_out,
    uint32_t* __restrict__ counter,
    const pack_t* __restrict__ lat_w,
    float eps,
    int sq_off) {
  const int nsh = rows * kShPacks;
  const int stride = gridDim.x * blockDim.x;
  const int64_t sh_base = int64_t(rows) * (kL / 8);
  const int lane = threadIdx.x & 63;
  const int gw = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6), nw = gridDim.x * (blockDim.x >> 6);
  uint32_t* self_flags = reinterpret_cast<uint32_t*>(P.f[rank]);
  __shared__ uint32_t s_epoch;
  if (threadIdx.x == 0) s_epoch = counter[blockIdx.x];
  __syncthreads();
  const uint32_t e0 = s_epoch;
  xbar(P, self_flags, rank, e0 + 1);
  pack_t* my_red = reinterpret_cast<pack_t*>(P.red[rank]);
  float* my_sq = reinterpret_cast<float*>(P.red[rank] + sq_off);
  for (int t = gw; t < rows; t += nw) {
    float ss = 0.f;
    if (lane < kChPacks) {
      const int64_t off = int64_t(t) * (kL / 8) + rank * kChPacks + lane;
      pack_t v[kWorld];
#pragma unroll
      for (int s = 0; s < kWorld; ++s)
        v[s] = ntload(reinterpret_cast<const pack_t*>(P.src[s]) + off);
      float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < kWorld; ++s)
        acc(a, v[s]);
      const pack_t r = pk(a);
      my_red[t * kChPacks + lane] = r;
      const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float lo = __uint_as_float(w[q] << 16), hi = __uint_as_float(w[q] & 0xffff0000u);
        ss += lo * lo;
        ss += hi * hi;
      }
    }
    ss = wsum(ss);
    if (lane == 0) my_sq[t] = ss;
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nsh; i += stride) {
    const int t = i / kShPacks, c = i - t * kShPacks;
    const int64_t off = sh_base + int64_t(t) * (kH / 8) + rank * kShPacks + c;
    pack_t v[kWorld];
#pragma unroll
    for (int s = 0; s < kWorld; ++s)
      v[s] = ntload(reinterpret_cast<const pack_t*>(P.src[s]) + off);
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < kWorld; ++s)
      acc(a, v[s]);
    shared_out[off - sh_base] = pk(a);
  }
  xbar(P, self_flags, rank, e0 + 2);
  for (int t = gw; t < rows; t += nw) {
    float ss = lane < kWorld ? reinterpret_cast<const float*>(P.red[lane] + sq_off)[t] : 0.f;
    // fixed order (ranks 0..7) so every rank gets the same rstd bit for bit
    float tot = 0.f;
#pragma unroll
    for (int j = 0; j < kWorld; ++j)
      tot += __shfl(ss, j, 64);
    const float rs = rsqrtf(tot / float(kL) + eps);
    pack_t v[kWorld - 1];
#pragma unroll
    for (int k = 0; k < kWorld - 1; ++k) {  // 7 x 64 = 448 packs = 8 chunks x 56
      const int idx = k * 64 + lane, j = idx / kChPacks, c = idx - j * kChPacks;
      v[k] = reinterpret_cast<const pack_t*>(P.red[j])[t * kChPacks + c];
    }
#pragma unroll
    for (int k = 0; k < kWorld - 1; ++k) {
      const int idx = k * 64 + lane;
      const pack_t wp = lat_w[idx];
      const uint32_t x[4] = {v[k].x, v[k].y, v[k].z, v[k].w}, w[4] = {wp.x, wp.y, wp.z, wp.w};
      float a[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a[2 * q] = (__uint_as_float(x[q] << 16) * rs) * __uint_as_float(w[q] << 16);
        a[2 * q + 1] = (__uint_as_float(x[q] & 0xffff0000u) * rs) * __uint_as_float(w[q] & 0xffff0000u);
      }
      latent_out[int64_t(t) * (kL / 8) + idx] = pk(a);
    }
  }
  if (threadIdx.x == 0) counter[blockIdx.x] = e0 + 2;
}

// ---------------------------------------------------------------- gather: pull all-gather + read

inline constexpr int kVec = 8, kThreads = kH / kVec, kWave = 64, kWaves = kThreads / kWave;
inline constexpr int kSliceThreads = kSlice / kVec, kTailSplits = 7, kTailK = kL;

struct GParams {
  uint16_t* bank;
  const float4* cw;
  const float4* ow;
  uint4* prefix_out;
  uint4* out;
  const uint4* scr[kWorld];  // every rank's stream scratch [2][kMaxRows][kSlice] bf16
  uint32_t* flg[kWorld];     // every rank's flags [kMaxRows][kWorld] (uncached)
  int32_t* epochs;           // [kMaxRows], rank-local
  int64_t bank_stride_t, bank_stride_b;
  int32_t nvb_write, rank;
  float score_eps, out_eps;
  const float* tail_part;       // [7, T, 896] fp32
  const float* tail_sq;         // [7, T] fp32
  const uint16_t* tail_shared;  // [T, H] (row stride tail_stride)
  const uint16_t* tail_prefix;  // or null
  int64_t tail_stride;
  float tail_eps;
};

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}
SGL_DEVICE uint32_t bf16_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
SGL_DEVICE uint32_t pack_bf16(float lo, float hi) {
  return bf16_bits(lo) | (bf16_bits(hi) << 16);
}
SGL_DEVICE void unpack8(const uint4& v, float (&f)[kVec]) {
  f[0] = bf16_lo(v.x), f[1] = bf16_hi(v.x), f[2] = bf16_lo(v.y), f[3] = bf16_hi(v.y);
  f[4] = bf16_lo(v.z), f[5] = bf16_hi(v.z), f[6] = bf16_lo(v.w), f[7] = bf16_hi(v.w);
}
SGL_DEVICE uint4 pack8(const float (&f)[kVec]) {
  return make_uint4(pack_bf16(f[0], f[1]), pack_bf16(f[2], f[3]), pack_bf16(f[4], f[5]), pack_bf16(f[6], f[7]));
}
template <int kCtrl>
SGL_DEVICE float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), kCtrl, 0xf, 0xf, false));
}
SGL_DEVICE float wave_sum(float v) {
  v += dpp<0xb1>(v);
  v += dpp<0x4e>(v);
  v += dpp<0x141>(v);
  v += dpp<0x140>(v);
  const int bits = __float_as_int(v);
  return (__int_as_float(__builtin_amdgcn_readlane(bits, 0)) + __int_as_float(__builtin_amdgcn_readlane(bits, 16))) +
         (__int_as_float(__builtin_amdgcn_readlane(bits, 32)) + __int_as_float(__builtin_amdgcn_readlane(bits, 48)));
}
SGL_DEVICE void load_fp32x8(const float4* src, float (&f)[kVec]) {
  const float4 a = src[0], b = src[1];
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w;
  f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}
SGL_DEVICE void lds_barrier() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0xc07f);  // lgkmcnt(0) only
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

template <int kNvb>
struct Read {
  static constexpr int kSlots = 2 * kNvb + 2;
  struct Shared {
    uint4 bank[kNvb][kThreads];
    float part[kWaves][kSlots];
    float weight[kNvb + 1];
    float sq[kWaves];
  };
  uint4 bank[kNvb];
  float cw[kVec], ow[kVec];

  __device__ void load(const GParams& p, int t, int tid) {
    const uint16_t* row = p.bank + t * p.bank_stride_t + tid * kVec;
#pragma unroll
    for (int r = 0; r < kNvb; ++r)
      bank[r] = *reinterpret_cast<const uint4*>(row + r * p.bank_stride_b);
    load_fp32x8(p.cw + 2 * tid, cw);
    load_fp32x8(p.ow + 2 * tid, ow);
  }
  __device__ void store_partials(Shared& s, int slot, const float (&f)[kVec], int wave, int lane) const {
    float dot = 0.f, sq = 0.f;
#pragma unroll
    for (int e = 0; e < kVec; ++e)
      dot += f[e] * cw[e], sq += f[e] * f[e];
    dot = wave_sum(dot);
    sq = wave_sum(sq);
    if (lane == 0) s.part[wave][2 * slot] = dot, s.part[wave][2 * slot + 1] = sq;
  }
  __device__ void score_bank(Shared& s, int tid, int wave, int lane) const {
#pragma unroll
    for (int r = 0; r < kNvb; ++r) {
      float f[kVec];
      unpack8(bank[r], f);
      store_partials(s, r, f, wave, lane);
      s.bank[r][tid] = bank[r];
    }
  }
  __device__ uint4 finish(Shared& s, const GParams& p, const float (&prefix)[kVec], int tid, int wave, int lane) const {
    store_partials(s, kNvb, prefix, wave, lane);
    lds_barrier();
    if (wave == 0) {
      const bool live = lane <= kNvb;
      float score = -INFINITY;
      if (live) {
        float dot = 0.f, sq = 0.f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w)
          dot += s.part[w][2 * lane], sq += s.part[w][2 * lane + 1];
        score = dot / sqrtf(sq / kH + p.score_eps);
      }
      float m = score;
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
        m = fmaxf(m, __shfl_xor(m, offset, kWave));
      const float e = live ? __expf(score - m) : 0.f;
      float denom = e;
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
        denom += __shfl_xor(denom, offset, kWave);
      if (live) s.weight[lane] = e * (1.0f / denom);
    }
    lds_barrier();
    float mix[kVec];
    const float wp = s.weight[kNvb];
#pragma unroll
    for (int e = 0; e < kVec; ++e)
      mix[e] = prefix[e] * wp;
#pragma unroll
    for (int r = 0; r < kNvb; ++r) {
      float f[kVec];
      unpack8(s.bank[r][tid], f);
      const float w = s.weight[r];
#pragma unroll
      for (int e = 0; e < kVec; ++e)
        mix[e] += w * f[e];
    }
    float sq = 0.f;
#pragma unroll
    for (int e = 0; e < kVec; ++e)
      sq += mix[e] * mix[e];
    sq = wave_sum(sq);
    if (lane == 0) s.sq[wave] = sq;
    lds_barrier();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w)
      total += s.sq[w];
    const float scale = 1.0f / sqrtf(total / kH + p.out_eps);
#pragma unroll
    for (int e = 0; e < kVec; ++e)
      mix[e] = mix[e] * scale * ow[e];
    return pack8(mix);
  }
};

SGL_DEVICE uint4 finish_tail(const GParams& p, int t, int rows, int slice_vec) {
  float proj[kVec], shared[kVec], prefix[kVec];
  float acc8[kVec] = {};
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < kTailSplits; ++k) {
    const float4* part =
        reinterpret_cast<const float4*>(p.tail_part + (static_cast<int64_t>(k) * rows + t) * kSlice + slice_vec * kVec);
    const float4 a = part[0], b = part[1];
    acc8[0] += a.x, acc8[1] += a.y, acc8[2] += a.z, acc8[3] += a.w;
    acc8[4] += b.x, acc8[5] += b.y, acc8[6] += b.z, acc8[7] += b.w;
    sq += p.tail_sq[k * rows + t];
  }
  const float inv_rms = 1.0f / sqrtf(sq / kTailK + p.tail_eps);
#pragma unroll
  for (int e = 0; e < kVec; ++e)
    proj[e] = acc8[e] * inv_rms;
  unpack8(pack8(proj), proj);
  const int64_t col = static_cast<int64_t>(t) * p.tail_stride + p.rank * kSlice + slice_vec * kVec;
  const uint4 sv = *reinterpret_cast<const uint4*>(p.tail_shared + col);
  uint4 rv = make_uint4(0, 0, 0, 0);
  if (p.tail_prefix) rv = *reinterpret_cast<const uint4*>(p.tail_prefix + col);
  unpack8(sv, shared);
  unpack8(rv, prefix);
#pragma unroll
  for (int e = 0; e < kVec; ++e)
    proj[e] = proj[e] + shared[e] + (p.tail_prefix ? prefix[e] : 0.f);
  return pack8(proj);
}

// system-coherent load (bypasses this device's caches: the peer rewrote the slot since we last read it)
SGL_DEVICE uint4 sysload4(const uint4* q) {
  u32x4 v;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(q) : "memory");
  return make_uint4(v.x, v.y, v.z, v.w);
}

// Reuse: rank A rewrites slot (t, parity) two calls later; by then A has seen B's flag of the next
// call for row t, which B raises only after its kernel for this call (and its reads of A's slot)
// completed. One workgroup per row, as the served read.
template <int kNvb>
__global__ __launch_bounds__(kThreads, 1) void gather_kernel(const GParams p) {
  using R = Read<kNvb>;
  __shared__ typename R::Shared smem;
  const int t = blockIdx.x, tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
  const uint32_t flag = static_cast<uint32_t>(p.epochs[t]) + 1u;
  const int64_t slot = (static_cast<int64_t>(flag & 1u) * kMaxRows + t) * kSliceThreads;
  const int64_t row_vec = static_cast<int64_t>(t) * kThreads + tid;
  const int src = tid / kSliceThreads, slice_vec = tid % kSliceThreads;
  const bool mine = src == p.rank;
  uint4 pv = make_uint4(0, 0, 0, 0);
  if (mine) {
    pv = finish_tail(p, t, static_cast<int>(gridDim.x), slice_vec);
    u32x4 v = {pv.x, pv.y, pv.z, pv.w};
    __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(const_cast<uint4*>(p.scr[p.rank]) + slot + slice_vec));
    // the writer waves complete their own slice stores at system scope: wave 0 raises the flags, and the
    // workgroup barrier below does not wait for other waves' stores
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  }
  R read;
  read.load(p, t, tid);
  __syncthreads();
  if (tid < kWorld && tid != p.rank) {
    // release, as AITER's end_sync publishes data: the peers read the slice once they see the flag
    __hip_atomic_store(p.flg[tid] + t * kWorld + p.rank, flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  read.score_bank(smem, tid, wave, lane);
  if (tid < kWorld && tid != p.rank) {
    const uint32_t* f = p.flg[p.rank] + t * kWorld + tid;
    // no acquire fence (it would invalidate L2 per row): the slice reads below are sc0 sc1 loads of
    // uncached memory, issued after this poll through the barrier and the asm's memory clobber
    while (static_cast<int32_t>(__scoped_atomic_load_n(f, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - flag) < 0) {
    }
  }
  lds_barrier();
  if (!mine) {
    // constant indices only: a runtime index into the kernarg array becomes a vector load
    const uint4* s;
    switch (src) {
      case 0:
        s = p.scr[0];
        break;
      case 1:
        s = p.scr[1];
        break;
      case 2:
        s = p.scr[2];
        break;
      case 3:
        s = p.scr[3];
        break;
      case 4:
        s = p.scr[4];
        break;
      case 5:
        s = p.scr[5];
        break;
      case 6:
        s = p.scr[6];
        break;
      default:
        s = p.scr[7];
        break;
    }
    pv = sysload4(s + slot + slice_vec);
  }
  p.prefix_out[row_vec] = pv;
  if (p.nvb_write >= 0)
    *reinterpret_cast<uint4*>(p.bank + t * p.bank_stride_t + p.nvb_write * p.bank_stride_b + tid * kVec) = pv;
  float row[kVec];
  unpack8(pv, row);
  p.out[row_vec] = read.finish(smem, p, row, tid, wave, lane);
  if (tid == 0) p.epochs[t] = static_cast<int32_t>(flag);
}

// ---------------------------------------------------------------- host

struct K3MoeArJunctionKernel {
  // peers: CPU int64 [5, 8], every rank's base address of the pool, red, pull flags, gather
  // scratch and gather flags regions (k3_moe_ar_junction_hip.JunctionComm).
  static const int64_t* peer_table(const tvm::ffi::TensorView peers) {
    using namespace host;
    TensorMatcher({kPeerTables, kWorld}).with_dtype<int64_t>().with_device<kDLCPU>().verify(peers);
    return static_cast<const int64_t*>(peers.data_ptr());
  }

  // The partials at byte offset pool_offset of every rank's pool -> this rank's shared slice
  // (shared_out [T, H], only columns [rank * 896, (rank + 1) * 896) written) and the RMSNorm'd
  // latent (latent_out [T, 3584]).
  static void pull(
      const tvm::ffi::TensorView peers,
      int64_t pool_offset,
      int64_t rank,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView latent_out,
      const tvm::ffi::TensorView counter,
      int64_t num_blocks,
      const tvm::ffi::TensorView lat_w,
      double eps,
      int64_t sq_offset) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLROCM>();
    TensorMatcher({T, kH}).with_dtype<bf16_t>().with_device(device).verify(shared_out);
    TensorMatcher({T, kL}).with_dtype<bf16_t>().with_device(device).verify(latent_out);
    TensorMatcher({kL}).with_dtype<bf16_t>().with_device(device).verify(lat_w);
    TensorMatcher({kMaxBlocks}).with_dtype<int32_t>().with_device(device).verify(counter);
    const int64_t rows = T.unwrap();
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "the pull takes 1-", kMaxRows, " rows");
    RuntimeCheck(num_blocks >= 1 && num_blocks <= kMaxBlocks, "the pull takes 1-", kMaxBlocks, " blocks");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank out of range");
    const int64_t* table = peer_table(peers);
    Peers P;
    for (int i = 0; i < kWorld; ++i) {
      P.src[i] = reinterpret_cast<const char*>(table[0 * kWorld + i] + pool_offset);
      P.red[i] = reinterpret_cast<char*>(table[1 * kWorld + i]);
      P.f[i] = reinterpret_cast<char*>(table[2 * kWorld + i]);
    }
    LaunchKernel(static_cast<uint32_t>(num_blocks), kPullThreads, device.unwrap())(
        pull_kernel,
        P,
        static_cast<int>(rank),
        static_cast<int>(rows),
        static_cast<pack_t*>(shared_out.data_ptr()),
        static_cast<pack_t*>(latent_out.data_ptr()),
        static_cast<uint32_t*>(counter.data_ptr()),
        static_cast<const pack_t*>(lat_w.data_ptr()),
        static_cast<float>(eps),
        static_cast<int>(sq_offset));
  }

  // k3_attn_res_read's partials mode over the pull scratch: part [7, T, 896] fp32, sq [7, T]
  // fp32, shared / prefix [T, H] with the same row stride; out / stream [T, H].
  static void gather(
      const tvm::ffi::TensorView peers,
      int64_t rank,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView sq,
      const tvm::ffi::TensorView shared,
      const tvm::ffi::TensorView prefix,
      bool has_prefix,
      double tail_eps,
      const tvm::ffi::TensorView bank,
      int64_t nvb,
      bool write_bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      double score_eps,
      double out_eps,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView stream) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto NB = SymbolicSize{"num_blocks"};
    auto S = SymbolicSize{"tail_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLROCM>();
    TensorMatcher({T, kH}).with_dtype<bf16_t>().with_device(device).verify(stream).verify(out);
    TensorMatcher({T, NB, kH}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(bank);
    TensorMatcher({kH}).with_dtype<float>().with_device(device).verify(cw).verify(ow);
    TensorMatcher({kTailSplits, T, kSlice}).with_dtype<float>().with_device(device).verify(part);
    TensorMatcher({kTailSplits, T}).with_dtype<float>().with_device(device).verify(sq);
    TensorMatcher({T, kH}).with_dtype<bf16_t>().with_device(device).with_strides({S, 1}).verify(shared);
    if (has_prefix) {
      TensorMatcher({T, kH}).with_dtype<bf16_t>().with_device(device).with_strides({S, 1}).verify(prefix);
    }
    TensorMatcher({kMaxRows}).with_dtype<int32_t>().with_device(device).verify(epochs);
    RuntimeCheck(S.unwrap() % kVec == 0, "tail rows must be 16-byte aligned");
    const int64_t rows = T.unwrap();
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "the pull gather takes 1-", kMaxRows, " rows");
    RuntimeCheck(1 <= nvb && nvb <= 8 && nvb <= NB.unwrap(), "the pull gather takes 1-8 bank rows");
    RuntimeCheck(!write_bank || nvb < NB.unwrap(), "bank write needs a free row");
    RuntimeCheck(bank.stride(0) % kVec == 0 && bank.stride(1) % kVec == 0, "bank rows must be 16-byte aligned");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank out of range");
    const int64_t* table = peer_table(peers);
    GParams p{};
    p.bank = static_cast<uint16_t*>(bank.data_ptr());
    p.cw = static_cast<const float4*>(cw.data_ptr());
    p.ow = static_cast<const float4*>(ow.data_ptr());
    p.prefix_out = static_cast<uint4*>(stream.data_ptr());
    p.out = static_cast<uint4*>(out.data_ptr());
    for (int i = 0; i < kWorld; ++i) {
      p.scr[i] = reinterpret_cast<const uint4*>(table[3 * kWorld + i]);
      p.flg[i] = reinterpret_cast<uint32_t*>(table[4 * kWorld + i]);
    }
    p.epochs = static_cast<int32_t*>(epochs.data_ptr());
    p.bank_stride_t = bank.stride(0);
    p.bank_stride_b = bank.stride(1);
    p.nvb_write = write_bank ? static_cast<int32_t>(nvb) : -1;
    p.rank = static_cast<int32_t>(rank);
    p.score_eps = static_cast<float>(score_eps);
    p.out_eps = static_cast<float>(out_eps);
    p.tail_part = static_cast<const float*>(part.data_ptr());
    p.tail_sq = static_cast<const float*>(sq.data_ptr());
    p.tail_shared = static_cast<const uint16_t*>(shared.data_ptr());
    p.tail_prefix = has_prefix ? static_cast<const uint16_t*>(prefix.data_ptr()) : nullptr;
    p.tail_stride = S.unwrap();
    p.tail_eps = static_cast<float>(tail_eps);
    const DLDevice dev = device.unwrap();
    const auto n = static_cast<uint32_t>(rows);
    switch (nvb) {
      case 1:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<1>, p);
      case 2:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<2>, p);
      case 3:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<3>, p);
      case 4:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<4>, p);
      case 5:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<5>, p);
      case 6:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<6>, p);
      case 7:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<7>, p);
      default:
        return LaunchKernel(n, kThreads, dev)(gather_kernel<8>, p);
    }
  }
};

}  // namespace k3_moe_ar_junction
}  // namespace sglang
