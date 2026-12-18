// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <bit>
#include <cstdint>
#include <type_traits>

namespace sglang::ernie55 {

// Tile and shared-memory tuning constants for DSpark Markov greedy draft step.
struct MarkovStepConfig {
  static constexpr uint32_t kRank = 256;
  static constexpr uint32_t kWarps = 8;
  static constexpr uint32_t kRowsPerWarp = 16;
  static constexpr uint32_t kRowsPerCta = kWarps * kRowsPerWarp;
  static constexpr uint32_t kThreads = kWarps * 32;
  static constexpr uint32_t kHalves = 8;
  static constexpr uint32_t kMaxBs = 8;
  static constexpr int64_t kMaxSmem = 192 * 1024;
  static constexpr uint32_t kSmemRowWords = 132;
  static constexpr uint32_t kSmemRowBytes = kSmemRowWords * 4;
};

struct MarkovStepParams {
  const uint4* __restrict__ w1;
  const uint4* __restrict__ w2;
  const void* __restrict__ base;
  const int64_t* __restrict__ first_prev;
  const uint16_t* __restrict__ gathered;
  const bf16_t* __restrict__ mm_ranges;
  const bf16_t* __restrict__ mm_ts;
  int64_t* __restrict__ tokens;
  unsigned long long* __restrict__ slot;
  unsigned int* __restrict__ counter;
  uint16_t* __restrict__ local;
  int64_t base_row_stride;
  int64_t tokens_row_stride;
  uint32_t org_width;
  uint32_t vocab_start;
  uint32_t bs;
  uint32_t world;
  uint32_t step;
  uint32_t n_ctas;
};

__device__ __forceinline__ uint32_t orderable(float key) {
  const uint32_t b = __float_as_uint(key);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ unsigned long long decode_entry(const uint16_t* p) {
  unsigned long long v = 0;
#pragma unroll
  for (int i = 0; i < 5; ++i) v |= static_cast<unsigned long long>(p[i] & 0x7FFFu) << (15 * i);
  return v;
}

__device__ __forceinline__ void encode_entry(uint16_t* p, unsigned long long v) {
  uint16_t h[MarkovStepConfig::kHalves];
#pragma unroll
  for (int i = 0; i < 5; ++i) h[i] = static_cast<uint16_t>(((v >> (15 * i)) & 0x7FFFu) | 0x8000u);
#pragma unroll
  for (int i = 5; i < 8; ++i) h[i] = 0x8000u;
  uint4 out;
  out.x = h[0] | (static_cast<uint32_t>(h[1]) << 16);
  out.y = h[2] | (static_cast<uint32_t>(h[3]) << 16);
  out.z = h[4] | (static_cast<uint32_t>(h[5]) << 16);
  out.w = h[6] | (static_cast<uint32_t>(h[7]) << 16);
  *reinterpret_cast<uint4*>(p) = out;
}

__device__ __forceinline__ unsigned long long warp_max_u64(unsigned long long v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    v = o > v ? o : v;
  }
  return v;
}

__device__ __forceinline__ int64_t prev_token(const MarkovStepParams& p, uint32_t row, uint32_t lane) {
  unsigned long long v = 0;
  if (lane < p.world) v = decode_entry(p.gathered + (static_cast<size_t>(lane) * p.bs + row) * MarkovStepConfig::kHalves);
  v = warp_max_u64(v);
  return v == 0 ? 0 : static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(v));
}

template <typename BaseT>
__device__ __forceinline__ float load_base(const void* base, int64_t off) {
  if constexpr (std::is_same_v<BaseT, float>) {
    return __ldg(static_cast<const float*>(base) + off);
  } else {
    const uint16_t h = __ldg(static_cast<const unsigned short*>(base) + off);
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
  }
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_multimax_params(
    const bf16_t* ranges_ptr, const bf16_t* ts_ptr, float (&r)[4], float (&t)[4]) {
  if (ranges_ptr == nullptr || ts_ptr == nullptr) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r[i] = static_cast<float>(ranges_ptr[i]);
    t[i] = static_cast<float>(ts_ptr[i]);
  }
}

__device__ __forceinline__ float apply_multimax_f32(
    float x, bool enabled, const float (&r)[4], const float (&t)[4]) {
  if (!enabled) return x;
  const float l0 = isnan(x) ? x : fmaxf(r[0] - x, 0.0f);
  const float u1 = isnan(x) ? x : fmaxf(x - r[1], 0.0f);
  const float l2 = isnan(x) ? x : fmaxf(r[2] - x, 0.0f);
  const float u3 = isnan(x) ? x : fmaxf(x - r[3], 0.0f);
  float out = x + t[0] * l0;
  out = out + t[1] * u1;
  out = out + t[2] * (l2 * l2);
  out = out + t[3] * (u3 * u3);
  return out;
}

__device__ __forceinline__ unsigned long long pack_key(float key, uint32_t gid) {
  const float k = key == 0.0f ? 0.0f : key;
  return (static_cast<unsigned long long>(orderable(k)) << 32) | (0xFFFFFFFFu - gid);
}

// One greedy DSpark Markov draft step over this rank's vocab shard.
template <typename BaseT, bool kUsePDL>
__global__ __launch_bounds__(MarkovStepConfig::kThreads, 3) void markov_step_kernel(
    const __grid_constant__ MarkovStepParams p, const uint32_t rows_per_cta, uint16_t* bias_out) {
  using Cfg = MarkovStepConfig;
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ unsigned long long red[Cfg::kWarps][8];
  __shared__ bool last_cta;
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t g = lane >> 2, tig = lane & 3;
  const uint32_t row0 = blockIdx.x * rows_per_cta;
  const uint32_t rows_here = min(rows_per_cta, p.org_width > row0 ? p.org_width - row0 : 0u);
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

  int64_t prev = 0;
  if (p.step == 0) {
    if (g < p.bs) prev = __ldg(p.first_prev + g);
  } else {
    for (uint32_t n = 0; n < p.bs; ++n) {
      const int64_t t = prev_token(p, n, lane);
      if (n == g) prev = t;
    }
    if (blockIdx.x == 0 && warp == 0 && tig == 0 && g < p.bs) p.tokens[g * p.tokens_row_stride + p.step - 1] = prev;
  }
  device::PDLTriggerSecondary<kUsePDL>();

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

  asm volatile("cp.async.wait_all;\n" ::);
  __syncthreads();

  unsigned long long best[2] = {0ull, 0ull};
  const uint32_t* wsm = reinterpret_cast<const uint32_t*>(smem);
  const uint32_t n_tiles = (rows_here + 15) / 16;
  for (uint32_t t = warp; t < n_tiles; t += Cfg::kWarps) {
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
      const uint32_t v = row0 + lr;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t n = tig * 2 + j;
        if (lr < rows_here && n < p.bs) {
          const __nv_bfloat16 bb = __float2bfloat16_rn(c[h * 2 + j]);
          const float bias = __bfloat162float(bb);
          if (bias_out != nullptr) bias_out[static_cast<size_t>(n) * p.org_width + v] = __bfloat16_as_ushort(bb);
          const float raw = load_base<BaseT>(p.base, static_cast<int64_t>(n) * p.base_row_stride + v) + bias;
          const float key = apply_multimax_f32(raw, use_mm, mm_r, mm_t);
          const unsigned long long k = pack_key(key, p.vocab_start + v);
          best[j] = k > best[j] ? k : best[j];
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
  if (tid < p.bs) {
    unsigned long long m = 0;
#pragma unroll
    for (uint32_t w = 0; w < Cfg::kWarps; ++w) m = red[w][tid] > m ? red[w][tid] : m;
    if (m != 0) atomicMax(p.slot + tid, m);
    __threadfence();
  }
  __syncthreads();
  if (tid == 0) last_cta = atomicAdd(p.counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last_cta) return;
  __threadfence();
  if (tid < p.bs) {
    const unsigned long long m = atomicExch(p.slot + tid, 0ull);
    encode_entry(p.local + tid * Cfg::kHalves, m);
  }
  if (tid == 0) atomicExch(p.counter, 0u);
}

template <bool kUsePDL>
__global__ void markov_final_kernel(const __grid_constant__ MarkovStepParams p) {
  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t lane = threadIdx.x;
  for (uint32_t n = 0; n < p.bs; ++n) {
    const int64_t t = prev_token(p, n, lane);
    if (lane == 0) p.tokens[n * p.tokens_row_stride + p.step - 1] = t;
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MarkovStep {
  using Cfg = MarkovStepConfig;

  template <typename BaseT>
  static void set_smem(uint32_t bytes) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        markov_step_kernel<BaseT, kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
  }

  static void run(
      tvm::ffi::TensorView w1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView first_prev,
      tvm::ffi::TensorView gathered,
      tvm::ffi::TensorView tokens,
      tvm::ffi::TensorView slot,
      tvm::ffi::TensorView counter,
      tvm::ffi::TensorView local,
      tvm::ffi::TensorView bias_out,
      tvm::ffi::TensorView mm_ranges,
      tvm::ffi::TensorView mm_ts,
      bool use_multimax,
      int64_t vocab_start,
      int64_t step,
      int64_t world,
      int64_t rows_per_cta,
      bool debug_bias) {
    using namespace host;
    const uint32_t bs = static_cast<uint32_t>(base.size(0));
    const uint32_t org_width = static_cast<uint32_t>(w2.size(0));
    RuntimeCheck(bs >= 1 && bs <= Cfg::kMaxBs, "markov_step: bs must be in [1, 8]");
    RuntimeCheck(w1.size(1) == Cfg::kRank && w2.size(1) == Cfg::kRank, "markov_step: rank must be 256");
    RuntimeCheck(w1.IsContiguous() && w2.IsContiguous(), "markov_step: weights must be contiguous");
    RuntimeCheck(is_type<bf16_t>(w1.dtype()) && is_type<bf16_t>(w2.dtype()), "markov_step: bf16 weights");
    RuntimeCheck(base.stride(1) == 1 && base.size(1) >= org_width, "markov_step: base layout");
    RuntimeCheck(
        rows_per_cta > 0 && rows_per_cta % 16 == 0 && rows_per_cta * Cfg::kSmemRowBytes <= Cfg::kMaxSmem,
        "markov_step: rows_per_cta must be a positive multiple of 16 within smem");
    RuntimeCheck(step >= 0 && step <= tokens.size(1), "markov_step: step out of range");
    RuntimeCheck(local.numel() == static_cast<int64_t>(bs) * Cfg::kHalves, "markov_step: local shape");
    MarkovStepParams p{};
    p.w1 = static_cast<const uint4*>(w1.data_ptr());
    p.w2 = static_cast<const uint4*>(w2.data_ptr());
    p.base = base.data_ptr();
    p.first_prev = static_cast<const int64_t*>(first_prev.data_ptr());
    p.gathered = static_cast<const uint16_t*>(gathered.data_ptr());
    p.mm_ranges = use_multimax ? static_cast<const bf16_t*>(mm_ranges.data_ptr()) : nullptr;
    p.mm_ts = use_multimax ? static_cast<const bf16_t*>(mm_ts.data_ptr()) : nullptr;
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.slot = static_cast<unsigned long long*>(slot.data_ptr());
    p.counter = static_cast<unsigned int*>(counter.data_ptr());
    p.local = static_cast<uint16_t*>(local.data_ptr());
    p.base_row_stride = base.stride(0);
    p.tokens_row_stride = tokens.stride(0);
    p.org_width = org_width;
    p.vocab_start = static_cast<uint32_t>(vocab_start);
    p.bs = bs;
    p.world = static_cast<uint32_t>(world);
    p.step = static_cast<uint32_t>(step);
    const uint32_t rpc = static_cast<uint32_t>(rows_per_cta);
    p.n_ctas = (org_width + rpc - 1) / rpc;
    const uint32_t smem = rpc * Cfg::kSmemRowBytes;
    uint16_t* bias_ptr = debug_bias ? static_cast<uint16_t*>(bias_out.data_ptr()) : nullptr;
    const auto device = base.device();
    if (step == tokens.size(1)) {
      LaunchKernel(1, 32, device).enable_pdl(kUsePDL)(markov_final_kernel<kUsePDL>, p);
      return;
    }
    if (is_type<float>(base.dtype())) {
      static const bool once = (set_smem<float>(Cfg::kMaxSmem), true);
      (void)once;
      LaunchKernel(p.n_ctas, Cfg::kThreads, device, smem)
          .enable_pdl(kUsePDL)(markov_step_kernel<float, kUsePDL>, p, rpc, bias_ptr);
    } else {
      RuntimeCheck(is_type<bf16_t>(base.dtype()), "markov_step: base must be bf16 or fp32");
      static const bool once = (set_smem<bf16_t>(Cfg::kMaxSmem), true);
      (void)once;
      LaunchKernel(p.n_ctas, Cfg::kThreads, device, smem)
          .enable_pdl(kUsePDL)(markov_step_kernel<bf16_t, kUsePDL>, p, rpc, bias_ptr);
    }
  }
};

}  // namespace sglang::ernie55
