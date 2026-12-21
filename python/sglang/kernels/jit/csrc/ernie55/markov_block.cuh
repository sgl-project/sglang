// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "markov_step.cuh"

namespace sglang::ernie55 {

// Tuning limits for persistent multi-step DSpark Markov greedy draft block.
struct MarkovBlockConfig : MarkovStepConfig {
  static constexpr uint32_t kMaxTilesPerWarp = 4;
  static constexpr uint32_t kMaxWorld = 8;
};

template <uint32_t kWorld>
struct MarkovBlockParams {
  const uint4* __restrict__ w1;
  const uint4* __restrict__ w2;
  const void* __restrict__ base;
  const int64_t* __restrict__ first_prev;
  const bf16_t* __restrict__ mm_ranges;
  const bf16_t* __restrict__ mm_ts;
  int64_t* __restrict__ tokens;
  unsigned long long* slot;
  unsigned int* counter;
  uint8_t* push_ws[kWorld];
  int64_t* push_epoch;
  int64_t push_stride;
  int64_t base_row_stride;
  int64_t base_step_stride;
  int64_t tokens_row_stride;
  uint32_t org_width;
  uint32_t vocab_start;
  uint32_t bs;
  uint32_t rank;
  uint32_t gamma;
  uint32_t rows_per_cta;
};

__device__ __forceinline__ uint4 ld_relaxed_sys(const void* addr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys(void* addr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(addr),
               "r"(v.x),
               "r"(v.y),
               "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ bool entry_ready(uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) ok &= (w[i] & 0xFFFFu) != 0 && (w[i] >> 16) != 0;
  return ok;
}

__device__ __forceinline__ unsigned long long decode_u4(uint4 v) {
  const uint16_t h[5] = {
      static_cast<uint16_t>(v.x),
      static_cast<uint16_t>(v.x >> 16),
      static_cast<uint16_t>(v.y),
      static_cast<uint16_t>(v.y >> 16),
      static_cast<uint16_t>(v.z)};
  unsigned long long r = 0;
#pragma unroll
  for (int i = 0; i < 5; ++i) r |= static_cast<unsigned long long>(h[i] & 0x7FFFu) << (15 * i);
  return r;
}

__device__ __forceinline__ uint4 encode_u4(unsigned long long v) {
  uint16_t h[MarkovBlockConfig::kHalves];
#pragma unroll
  for (int i = 0; i < 5; ++i) h[i] = static_cast<uint16_t>(((v >> (15 * i)) & 0x7FFFu) | 0x8000u);
#pragma unroll
  for (int i = 5; i < 8; ++i) h[i] = 0x8000u;
  return uint4{
      h[0] | (static_cast<uint32_t>(h[1]) << 16),
      h[2] | (static_cast<uint32_t>(h[3]) << 16),
      h[4] | (static_cast<uint32_t>(h[5]) << 16),
      h[6] | (static_cast<uint32_t>(h[7]) << 16)};
}

template <uint32_t kWorld>
__device__ __forceinline__ void poll_prev(
    const MarkovBlockParams<kWorld>& p, uint32_t phase, uint32_t lane, int64_t* sprev) {
  const uint8_t* region = p.push_ws[p.rank] + static_cast<int64_t>(phase) * p.push_stride * kWorld;
  unsigned long long v = 0;
  const uint32_t n = kWorld * p.bs;
  const uint32_t s = lane / p.bs, row = lane - s * p.bs;
  if (lane < n) {
    const uint8_t* a = region + static_cast<int64_t>(s) * p.push_stride + row * 16;
    uint4 e;
    do {
      e = ld_relaxed_sys(a);
    } while (!entry_ready(e));
    v = decode_u4(e);
  }
  for (uint32_t o = 1; o < kWorld; ++o) {
    const unsigned long long w = __shfl_sync(0xFFFFFFFFu, v, (lane + o * p.bs) & 31);
    if (lane + o * p.bs < n && w > v) v = w;
  }
  if (lane < p.bs) sprev[lane] = v == 0 ? 0 : static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(v));
}

template <uint32_t kWorld>
__device__ __forceinline__ void clear_region(const MarkovBlockParams<kWorld>& p, uint32_t phase, uint32_t tid) {
  uint8_t* region = p.push_ws[p.rank] + static_cast<int64_t>(phase) * p.push_stride * kWorld;
  if (tid < kWorld * p.bs) {
    const uint32_t s = tid / p.bs, row = tid - s * p.bs;
    st_relaxed_sys(region + static_cast<int64_t>(s) * p.push_stride + row * 16, uint4{0, 0, 0, 0});
  }
}

// Persistent DSpark Markov greedy draft block exchanging per-step argmax over Lamport push slots.
template <typename BaseT, uint32_t kWorld, bool kUsePDL>
__global__ __launch_bounds__(MarkovBlockConfig::kThreads, 1) void markov_block_kernel(
    const __grid_constant__ MarkovBlockParams<kWorld> p) {
  using Cfg = MarkovBlockConfig;
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ unsigned long long red[Cfg::kWarps][8];
  __shared__ int64_t sprev[8];
  __shared__ uint4 sent[8];
  __shared__ bool last_cta;
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t g = lane >> 2, tig = lane & 3;
  const uint32_t rpc = p.rows_per_cta;
  const uint32_t row0 = blockIdx.x * rpc;
  const uint32_t rows_here = min(rpc, p.org_width > row0 ? p.org_width - row0 : 0u);
  const uint32_t n_tiles = (rows_here + 15) / 16;
  const bool use_mm = p.mm_ranges != nullptr && p.mm_ts != nullptr;
  float mm_r[4] = {0.f, 0.f, 0.f, 0.f};
  float mm_t[4] = {0.f, 0.f, 0.f, 0.f};
  load_multimax_params(p.mm_ranges, p.mm_ts, mm_r, mm_t);

  {
    const char* src = reinterpret_cast<const char*>(p.w2) + static_cast<size_t>(row0) * 512;
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    for (uint32_t i = tid; i < rows_here * 32; i += Cfg::kThreads) {
      const uint32_t r = i >> 5, c = i & 31;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s_base + r * Cfg::kSmemRowBytes + c * 16),
                   "l"(src + static_cast<size_t>(i) * 16));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }

  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(*p.push_epoch) >> 32);
  const uint32_t* wsm = reinterpret_cast<const uint32_t*>(smem);
  const bool col_live[2] = {tig * 2 < p.bs, tig * 2 + 1 < p.bs};

  for (uint32_t k = 0; k < p.gamma; ++k) {
    float bv[Cfg::kMaxTilesPerWarp][2][2];
#pragma unroll
    for (uint32_t i = 0; i < Cfg::kMaxTilesPerWarp; ++i) {
      const uint32_t t = warp + i * Cfg::kWarps;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t lr = t * 16 + g + h * 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          bv[i][h][j] = 0.f;
          if (t < n_tiles && lr < rows_here && col_live[j])
            bv[i][h][j] = load_base<BaseT>(
                p.base,
                static_cast<int64_t>(tig * 2 + j) * p.base_row_stride + static_cast<int64_t>(k) * p.base_step_stride +
                    row0 + lr);
        }
      }
    }

    if (warp == 0) {
      if (k == 0) {
        if (lane < p.bs) sprev[lane] = __ldg(p.first_prev + lane);
      } else {
        poll_prev(p, (c0 + k - 1) & 1u, lane, sprev);
      }
    }
    __syncthreads();
    const int64_t prev = g < p.bs ? sprev[g] : 0;
    if (k > 0 && blockIdx.x == 0 && warp == 0 && tig == 0 && g < p.bs) p.tokens[g * p.tokens_row_stride + k - 1] = prev;

    uint32_t bfrag[16][2];
    {
      const uint32_t* w1r = reinterpret_cast<const uint32_t*>(p.w1) + static_cast<size_t>(prev) * (Cfg::kRank / 2);
      const bool live = g < p.bs;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        bfrag[kk][0] = live ? __ldg(w1r + kk * 8 + tig) : 0u;
        bfrag[kk][1] = live ? __ldg(w1r + kk * 8 + 4 + tig) : 0u;
      }
    }
    if (k == 0) {
      asm volatile("cp.async.wait_all;\n" ::);
      __syncthreads();
    }

    unsigned long long best[2] = {0ull, 0ull};
#pragma unroll
    for (uint32_t i = 0; i < Cfg::kMaxTilesPerWarp; ++i) {
      const uint32_t t = warp + i * Cfg::kWarps;
      if (t >= n_tiles) break;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t* ra = wsm + (t * 16 + g) * Cfg::kSmemRowWords + tig;
      const uint32_t* rb = ra + 8 * Cfg::kSmemRowWords;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const uint32_t a[4] = {ra[kk * 8], rb[kk * 8], ra[kk * 8 + 4], rb[kk * 8 + 4]};
        mma_bf16_16816(c, a, bfrag[kk][0], bfrag[kk][1]);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t lr = t * 16 + g + h * 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if (lr < rows_here && col_live[j]) {
            const float bias = __bfloat162float(__float2bfloat16_rn(c[h * 2 + j]));
            const float val = apply_multimax_f32(bv[i][h][j] + bias, use_mm, mm_r, mm_t);
            const unsigned long long key = pack_key(val, p.vocab_start + row0 + lr);
            best[j] = key > best[j] ? key : best[j];
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {
        const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, best[j], off);
        best[j] = o > best[j] ? o : best[j];
      }
    }
    if (g == 0) {
      red[warp][tig * 2] = best[0];
      red[warp][tig * 2 + 1] = best[1];
    }
    __syncthreads();
    unsigned long long* slot = p.slot + (k & 1u) * 8;
    if (tid < p.bs) {
      unsigned long long m = 0;
#pragma unroll
      for (uint32_t w = 0; w < Cfg::kWarps; ++w) m = red[w][tid] > m ? red[w][tid] : m;
      if (m != 0) atomicMax(slot + tid, m);
      __threadfence();
    }
    __syncthreads();
    if (tid == 0) last_cta = atomicAdd(p.counter + (k & 1u), 1u) == gridDim.x - 1;
    __syncthreads();
    if (last_cta) {
      __threadfence();
      if (tid < p.bs) sent[tid] = encode_u4(atomicExch(slot + tid, 0ull));
      if (tid == 0) atomicExch(p.counter + (k & 1u), 0u);
      if (k > 0) clear_region(p, (c0 + k - 1) & 1u, tid);
      __threadfence_system();
      __syncthreads();
      if (tid < kWorld * p.bs) {
        const uint32_t dst = tid / p.bs, row = tid - dst * p.bs;
        uint8_t* a = p.push_ws[dst] + static_cast<int64_t>((c0 + k) & 1u) * p.push_stride * kWorld +
                     static_cast<int64_t>(p.rank) * p.push_stride + row * 16;
        st_relaxed_sys(a, sent[row]);
      }
    }
  }

  if (blockIdx.x == 0) {
    if (warp == 0) {
      poll_prev(p, (c0 + p.gamma - 1) & 1u, lane, sprev);
      __syncwarp();
      if (lane < p.bs) p.tokens[lane * p.tokens_row_stride + p.gamma - 1] = sprev[lane];
      clear_region(p, (c0 + p.gamma - 1) & 1u, lane);
      __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(p.push_epoch), static_cast<unsigned long long>(p.gamma) << 32);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kWorld, bool kUsePDL>
struct MarkovBlock {
  using Cfg = MarkovBlockConfig;

  template <typename BaseT>
  static int max_active(uint32_t smem) {
    static const bool once = [] {
      int dev = 0, optin = 0;
      host::RuntimeDeviceCheck(cudaGetDevice(&dev));
      host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(
          markov_block_kernel<BaseT, kWorld, kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - 2048));
      return true;
    }();
    (void)once;
    int n = 0;
    host::RuntimeDeviceCheck(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, markov_block_kernel<BaseT, kWorld, kUsePDL>, Cfg::kThreads, smem));
    return n;
  }

  static void run(
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView push_epoch,
      int64_t push_stride,
      int64_t rank,
      tvm::ffi::TensorView w1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView first_prev,
      tvm::ffi::TensorView tokens,
      tvm::ffi::TensorView slot,
      tvm::ffi::TensorView counter,
      tvm::ffi::TensorView mm_ranges,
      tvm::ffi::TensorView mm_ts,
      bool use_multimax,
      int64_t vocab_start,
      int64_t rows_per_cta) {
    using namespace host;
    RuntimeCheck(peer_ptrs.numel() == static_cast<int64_t>(kWorld), "markov_block: world size mismatch");
    const uint32_t bs = static_cast<uint32_t>(base.size(0));
    const uint32_t gamma = static_cast<uint32_t>(base.size(1));
    const uint32_t org_width = static_cast<uint32_t>(w2.size(0));
    RuntimeCheck(bs >= 1 && bs <= Cfg::kMaxBs && bs * kWorld <= 32, "markov_block: bs * world must be <= 32");
    RuntimeCheck(gamma >= 1 && tokens.size(0) == bs && tokens.size(1) == gamma, "markov_block: tokens shape");
    RuntimeCheck(w1.size(1) == Cfg::kRank && w2.size(1) == Cfg::kRank, "markov_block: rank must be 256");
    RuntimeCheck(w1.IsContiguous() && w2.IsContiguous(), "markov_block: weights must be contiguous");
    RuntimeCheck(is_type<bf16_t>(w1.dtype()) && is_type<bf16_t>(w2.dtype()), "markov_block: bf16 weights");
    RuntimeCheck(base.stride(2) == 1 && base.size(2) >= org_width, "markov_block: base layout");
    RuntimeCheck(push_stride >= static_cast<int64_t>(bs) * 16, "markov_block: push slot too small");
    RuntimeCheck(slot.numel() >= 16 && counter.numel() >= 2, "markov_block: workspace");
    const uint32_t rpc = static_cast<uint32_t>(rows_per_cta);
    RuntimeCheck(
        rpc > 0 && rpc % 16 == 0 && rpc <= Cfg::kMaxTilesPerWarp * Cfg::kWarps * 16, "markov_block: rows_per_cta");
    const uint32_t n_ctas = (org_width + rpc - 1) / rpc;
    const uint32_t smem = rpc * Cfg::kSmemRowBytes;

    MarkovBlockParams<kWorld> p{};
    p.w1 = static_cast<const uint4*>(w1.data_ptr());
    p.w2 = static_cast<const uint4*>(w2.data_ptr());
    p.base = base.data_ptr();
    p.first_prev = static_cast<const int64_t*>(first_prev.data_ptr());
    p.mm_ranges = use_multimax ? static_cast<const bf16_t*>(mm_ranges.data_ptr()) : nullptr;
    p.mm_ts = use_multimax ? static_cast<const bf16_t*>(mm_ts.data_ptr()) : nullptr;
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.slot = static_cast<unsigned long long*>(slot.data_ptr());
    p.counter = static_cast<unsigned int*>(counter.data_ptr());
    const auto* ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr());
    for (uint32_t i = 0; i < kWorld; ++i) p.push_ws[i] = reinterpret_cast<uint8_t*>(ptrs[i]);
    p.push_epoch = static_cast<int64_t*>(push_epoch.data_ptr());
    p.push_stride = push_stride;
    p.base_row_stride = base.stride(0);
    p.base_step_stride = base.stride(1);
    p.tokens_row_stride = tokens.stride(0);
    p.org_width = org_width;
    p.vocab_start = static_cast<uint32_t>(vocab_start);
    p.bs = bs;
    p.rank = static_cast<uint32_t>(rank);
    p.gamma = gamma;
    p.rows_per_cta = rpc;

    int dev = 0, sms = 0;
    RuntimeDeviceCheck(cudaGetDevice(&dev));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const auto device = base.device();
    if (is_type<float>(base.dtype())) {
      const int act = max_active<float>(smem);
      RuntimeCheck(
          act >= 1 && static_cast<int64_t>(n_ctas) <= static_cast<int64_t>(act) * sms,
          "markov_block: grid is not co-resident");
      LaunchKernel(n_ctas, Cfg::kThreads, device, smem)
          .enable_pdl(kUsePDL)(markov_block_kernel<float, kWorld, kUsePDL>, p);
    } else {
      RuntimeCheck(is_type<bf16_t>(base.dtype()), "markov_block: base must be bf16 or fp32");
      const int act = max_active<bf16_t>(smem);
      RuntimeCheck(
          act >= 1 && static_cast<int64_t>(n_ctas) <= static_cast<int64_t>(act) * sms,
          "markov_block: grid is not co-resident");
      LaunchKernel(n_ctas, Cfg::kThreads, device, smem)
          .enable_pdl(kUsePDL)(markov_block_kernel<bf16_t, kWorld, kUsePDL>, p);
    }
  }
};

}  // namespace sglang::ernie55
