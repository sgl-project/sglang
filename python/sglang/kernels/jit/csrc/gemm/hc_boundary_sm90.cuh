// SPDX-License-Identifier: Apache-2.0
// SM90 (Hopper) deterministic fused gated hyper-connection kernels:
//   - Decode layer boundary (M = 1..16): 4 streams x 2048 hidden, rank 256.
//   - Prefill/general combine + Gemma RMSNorm (M >= 1): single-pass HBM write.
//
// Boundary math (previous combine followed by this stage's mix):
//   x      = bf16(R + 2 * sigmoid(g_prev / 4) * y)             [when COMBINE]
//   normed = bf16(x * rsqrt(mean_s(x^2) + eps) * (1 + w))      [when NORM]
//   t      = bf16(silu((normed @ down^T) / 4))
//   g      = normed @ inject^T                    (fp32, this stage's gate dots)
//   mixed  = bf16(sum_s(sigmoid(t @ up^T)_s * normed_s) / 4)
//
// SM90 specifics:
//   - 128-bit .v4.b32 PTX loads/stores (never PTX 8.8 .v8.b32).
//   - R = 2 rank rows/CTA -> 130 CTAs on 132 H200 SMs (R = 4 at M = 4 saves 0.82 us/site).
//   - kEarlyM1 = 4 early weight chunks before PDL wait avoids >128 reg/thread spills.
//   - Fixed binary-tree FP32 reductions with zero atomicAdd guarantee bitwise determinism.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>

namespace sglang::hc_boundary_sm90 {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 256;
constexpr int kInject = kStreams;
constexpr int kMaxRows = 16;

// Each lane loads 16 BF16 values (32 bytes = two 128-bit .v4.b32 ops).
// Four lanes span 64 BF16 elements (one m16n8k16 group width across 4 k-steps).
constexpr int kVector = 16;
constexpr int kSpan = 4 * kVector;
constexpr float kInvStreams = 1.0f / static_cast<float>(kStreams);
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
constexpr uint32_t kFull = 0xffffffffu;

// Down projection: 16 warps, each reducing 512 input columns (8 chunks of 64).
constexpr int kSlices = 16;
constexpr int kDownThreads = kSlices * 32;
constexpr int kDownChunks = kWidth / kSlices / kSpan;
constexpr int kLowMRowsPerBlock = 2;
constexpr int kDownBlocks = kRank / kLowMRowsPerBlock;
constexpr int kInjectBlocks = kInject / kLowMRowsPerBlock;
constexpr int kStreamThreads = kHidden / kVector;

// Tiled normalization: one CTA per (row, stream), 128 threads x 16 = 2048.
constexpr int kNormThreads = kHidden / kVector;
constexpr int kPrefetchStep = 256;
constexpr int kWeightBytes = kRank * kWidth * static_cast<int>(sizeof(bf16));

// Up projection: 4 warps, each producing 2 output columns (256 CTAs total).
constexpr int kUpWarps = 4;
constexpr int kUpChunks = kRank / kSpan;

constexpr int kTileRankRows = 2;
constexpr int kEarlyM1 = 4;

struct alignas(16) u32x4 {
  uint32_t v[4];
};

struct alignas(16) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x4 load_vec4(void const* ptr) {
  u32x4 r;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr)
               : "memory");
  return r;
}

__device__ __forceinline__ u32x4 load_vec4_ro(void const* ptr) {
  u32x4 r;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr)
               : "memory");
  return r;
}

__device__ __forceinline__ void store_vec4(void* ptr, u32x4 const& r) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3])
               : "memory");
}

// SM90-native 128-bit vector loads/stores (never emit .v8.b32 on Hopper).
#define HC_SM90_LOAD(QUAL, r, ptr)                                                                                     \
  asm volatile(                                                                                                        \
      "ld.global" QUAL                                                                                                 \
      ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                                                                            \
      "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                                                            \
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) \
      : "l"(ptr)                                                                                                       \
      : "memory")

#define HC_SM90_STORE(r, ptr)                        \
  asm volatile(                                      \
      "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n\t" \
      "st.global.v4.b32 [%0+16], {%5, %6, %7, %8};"  \
      :                                              \
      : "l"(ptr),                                    \
        "r"(r.v[0]),                                 \
        "r"(r.v[1]),                                 \
        "r"(r.v[2]),                                 \
        "r"(r.v[3]),                                 \
        "r"(r.v[4]),                                 \
        "r"(r.v[5]),                                 \
        "r"(r.v[6]),                                 \
        "r"(r.v[7])                                  \
      : "memory")

__device__ __forceinline__ u32x8 load_weight(void const* ptr) {
  u32x8 r;
  HC_SM90_LOAD(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// Coherent variant issued before a PDL wait so ptxas does not sink the load
// across griddepcontrol.wait.
__device__ __forceinline__ u32x8 load_weight_now(void const* ptr) {
  u32x8 r;
  HC_SM90_LOAD(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load_value(void const* ptr) {
  u32x8 r;
  HC_SM90_LOAD("", r, ptr);
  return r;
}

__device__ __forceinline__ void store_value(void* ptr, u32x8 const& r) {
  HC_SM90_STORE(r, ptr);
}

__device__ __forceinline__ void prefetch_l2(void const* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr) : "memory");
}

__device__ __forceinline__ float low_value(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_value(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid(float value) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
}

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f / (1.0f + expf(-dot / static_cast<float>(kStreams)));
}

// Low-M m16n8k16 step (A rows 8..15 are zero).
__device__ __forceinline__ void mma16_low(float (&acc)[4], u32x8 const& a, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a.v[2 * i]), "r"(0u), "r"(a.v[2 * i + 1]), "r"(b.v[2 * i]), "r"(b.v[2 * i + 1]));
  }
}

// Tiled m16n8k16 step (A rows 0..7 in low, A rows 8..15 in high).
__device__ __forceinline__ void mma16_tile(float (&acc)[4], u32x8 const& low, u32x8 const& high, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[2 * i]),
          "r"(high.v[2 * i]),
          "r"(low.v[2 * i + 1]),
          "r"(high.v[2 * i + 1]),
          "r"(b.v[2 * i]),
          "r"(b.v[2 * i + 1]));
  }
}

}  // namespace

// --- Low-M fused boundary / norm / down (+ optional inject) kernel ---

template <int M, bool COMBINE, bool NORM, int EARLY, bool PDL>
__global__ void __launch_bounds__(kDownThreads) boundary_down_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ normed,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    float eps) {
  static_assert(!COMBINE || NORM, "COMBINE requires NORM to recompute RMSNorm on combined streams");
  extern __shared__ u32x8 s_value[];
  __shared__ float s_square[M][kSlices];
  __shared__ float2 s_part[kSlices][M];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = (inject != nullptr) && (blockIdx.x >= kDownBlocks);
  int const first = (is_inject ? blockIdx.x - kDownBlocks : blockIdx.x) * kLowMRowsPerBlock;
  bf16 const* weight = is_inject ? inject : down;

  u32x8 w[kDownChunks];
  int const w_offset = (first + group) * kWidth + warp * (kDownChunks * kSpan) + quarter * kVector;
#pragma unroll
  for (int c = 0; c < EARLY; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight_now(weight + (w_offset + c * kSpan)) : u32x8{};
  }
  u32x8 scale = {};
  if constexpr (NORM) {
    scale = load_weight_now(norm_w + tid * kVector);
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  int const stream = tid / kStreamThreads;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    u32x8 value = load_value(x + static_cast<int64_t>(m) * kWidth + tid * kVector);
    if constexpr (COMBINE) {
      u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + (tid % kStreamThreads) * kVector);
      float const a = gate_scale(gate_in[m * kInject + stream]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t const r = value.v[i];
        uint32_t const b = block.v[i];
        __nv_bfloat162 const rounded =
            __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
        __nv_bfloat162_raw const raw = rounded;
        value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
      }
      if (blockIdx.x == 0) {
        store_value(x_out + static_cast<int64_t>(m) * kWidth + tid * kVector, value);
      }
    }
    if constexpr (NORM) {
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float const a = low_value(value.v[i]);
        float const b = high_value(value.v[i]);
        sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
      }
      if (lane == 0) s_square[m][warp] = sum;
    }
    s_value[m * (kWidth / kVector) + tid] = value;
  }
  if constexpr (NORM) {
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float const* part = s_square[m] + (warp & ~3);
      float const total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
      float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
      u32x8 value = s_value[m * (kWidth / kVector) + tid];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t const pair = value.v[i];
        __nv_bfloat162 const rounded = __floats2bfloat162_rn(
            __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
            __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
        __nv_bfloat162_raw const raw = rounded;
        value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
      }
      if (blockIdx.x == 0) {
        store_value(normed + static_cast<int64_t>(m) * kWidth + tid * kVector, value);
      }
      s_value[m * (kWidth / kVector) + tid] = value;
    }
  }
#pragma unroll
  for (int c = EARLY; c < kDownChunks; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight(weight + (w_offset + c * kSpan)) : u32x8{};
  }
  __syncthreads();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int const a_offset = group * (kWidth / kVector) + warp * (kDownChunks * 4) + quarter;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    u32x8 const a = group < M ? s_value[a_offset + c * 4] : u32x8{};
    mma16_low(acc, a, w[c]);
  }
  bool const owner = group < M && quarter == 0;
  if (owner) s_part[warp][group] = make_float2(acc[0], acc[1]);
  __syncthreads();

  if (warp == 0 && owner) {
    float2 sum[kSlices];
#pragma unroll
    for (int s = 0; s < kSlices; ++s) {
      sum[s] = s_part[s][group];
    }
#pragma unroll
    for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
      }
    }
    if (is_inject) {
      gate_out[group * kInject + first] = sum[0].x;
      gate_out[group * kInject + first + 1] = sum[0].y;
    } else {
      float const a = __fmul_rn(sum[0].x, kInvStreams);
      float const b = __fmul_rn(sum[0].y, kInvStreams);
      t[group * kRank + first] = __float2bfloat16_rn(__fmul_rn(a, sigmoid(a)));
      t[group * kRank + first + 1] = __float2bfloat16_rn(__fmul_rn(b, sigmoid(b)));
    }
  }
}

// --- Low-M up projection + sigmoid gate + 4-branch mean ---

template <int M, bool PREFETCH, bool PDL>
__global__ void __launch_bounds__(kUpWarps * 32) up_mix_lowm_kernel(
    bf16 const* __restrict__ t, bf16 const* __restrict__ up, bf16 const* __restrict__ normed, bf16* __restrict__ out) {
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const base = (blockIdx.x * kUpWarps + (tid >> 5)) * 2;
  int const source = (group & 3) * kHidden + base + (group >> 2);

  u32x8 w[kUpChunks];
  bf16 const* w_ptr = up + static_cast<int64_t>(source) * kRank + quarter * kVector;
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    w[c] = PREFETCH ? load_weight_now(w_ptr + c * kSpan) : load_weight(w_ptr + c * kSpan);
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  bool const active = group < M;
  int const column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float first = 0.0f;
  float second = 0.0f;
  if (active) {
    bf16 const* row = normed + static_cast<int64_t>(group) * kWidth + column;
    first = __bfloat162float(row[stream * kHidden]);
    second = __bfloat162float(row[(stream + 1) * kHidden]);
  }
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    u32x8 const a = active ? load_value(t + group * kRank + c * kSpan + quarter * kVector) : u32x8{};
    mma16_low(acc, a, w[c]);
  }
  float mixed = __fadd_rn(__fmul_rn(sigmoid(acc[0]), first), __fmul_rn(sigmoid(acc[1]), second));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  if (active && (quarter & 1) == 0) {
    out[group * kHidden + column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
}

// --- Standalone combine for terminal or non-fusible sites: grid (M, 8) ---

template <bool PDL>
__global__ void __launch_bounds__(128) boundary_apply_kernel(
    bf16 const* __restrict__ y, bf16 const* __restrict__ r, float const* __restrict__ gate, bf16* __restrict__ out) {
  constexpr int kPerBlock = kWidth / 8;
  int const m = blockIdx.x;
  int const col = blockIdx.y * kPerBlock + threadIdx.x * 8;
  int const stream = col / kHidden;
  device::PDLWaitPrimary<PDL>();
  float const a = gate_scale(gate[m * kInject + stream]);
  uint4 const rv = *reinterpret_cast<uint4 const*>(r + static_cast<int64_t>(m) * kWidth + col);
  uint4 const yv = *reinterpret_cast<uint4 const*>(y + static_cast<int64_t>(m) * kHidden + col % kHidden);
  uint32_t const* rp = reinterpret_cast<uint32_t const*>(&rv);
  uint32_t const* yp = reinterpret_cast<uint32_t const*>(&yv);
  uint4 ov;
  uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 const rounded =
        __floats2bfloat162_rn(low_value(rp[i]) + a * low_value(yp[i]), high_value(rp[i]) + a * high_value(yp[i]));
    __nv_bfloat162_raw const raw = rounded;
    op[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kWidth + col) = ov;
  device::PDLTriggerSecondary<PDL>();
}

// --- Tiled path (M = 2..16) and general combine+norm (M >= 1) ---

template <bool COMBINE, bool PREFETCH, bool PDL>
__global__ void __launch_bounds__(kNormThreads) boundary_norm_tile_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ up,
    bf16* __restrict__ normed,
    float eps) {
  __shared__ float s_square[kNormThreads / 32];
  int const tid = threadIdx.x;
  int const m = blockIdx.x / kStreams;
  int const stream = blockIdx.x % kStreams;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVector;
  u32x8 const scale = load_weight_now(norm_w + stream * kHidden + tid * kVector);
  if constexpr (PREFETCH) {
    int const threads = gridDim.x * kNormThreads;
    int const begin = (blockIdx.x * kNormThreads + tid) * kPrefetchStep;
    for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
      prefetch_l2(reinterpret_cast<char const*>(down) + at);
      prefetch_l2(reinterpret_cast<char const*>(up) + at);
    }
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  u32x8 value = load_value(x + offset);
  if constexpr (COMBINE) {
    u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + tid * kVector);
    float const a = gate_scale(gate_in[static_cast<int64_t>(m) * kInject + stream]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
      __nv_bfloat162_raw const raw = rounded;
      value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store_value(x_out + offset, value);
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_value(value.v[i]);
    float const b = high_value(value.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, distance));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();
  float const total = __fadd_rn(__fadd_rn(s_square[0], s_square[2]), __fadd_rn(s_square[1], s_square[3]));
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  store_value(normed + offset, value);
}

// Tiled down projection + optional inject CTAs.
// R = 2 -> 128 down CTAs + 2 inject CTAs = 130 CTAs (fits 132 H200 SMs in 1 wave).
// R = 4 -> 64 down CTAs + 1 inject CTA = 65 CTAs.
template <int R, bool FULL_LOW, bool HIGH, bool WAIT_PRIMARY, bool TRIGGER_SECONDARY>
__global__ void __launch_bounds__(kDownThreads) boundary_down_tile_kernel(
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    int rows) {
  static_assert(kRank % R == 0 && kInject % R == 0 && R % 2 == 0 && R <= 8);
  static_assert(kDownChunks == 8);
  constexpr int kDownTileBlocks = kRank / R;
  __shared__ float2 s_part[kSlices][HIGH ? kMaxRows : 8][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = (inject != nullptr) && (blockIdx.x >= kDownTileBlocks);
  int const first = (is_inject ? blockIdx.x - kDownTileBlocks : blockIdx.x) * R;
  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;

  u32x8 w[kDownChunks / 2];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = (is_inject ? inject : down) + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownChunks / 2; ++c) {
    if constexpr (WAIT_PRIMARY) {
      w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
    } else {
      w[c] = group < R ? load_weight(w_ptr + c * kSpan) : u32x8{};
    }
  }
  device::PDLTriggerSecondary<TRIGGER_SECONDARY>();
  device::PDLWaitPrimary<WAIT_PRIMARY>();

  bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? group : 0) * kWidth + column;
  bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (group + 8) : 0) * kWidth + column;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    u32x8 low[2];
    u32x8 high[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int const chunk = pair * 2 + i;
      low[i] = has_low ? load_value(low_ptr + chunk * kSpan) : u32x8{};
      if constexpr (HIGH) {
        high[i] = has_high ? load_value(high_ptr + chunk * kSpan) : u32x8{};
      } else {
        high[i] = u32x8{};
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int const slot = pair * 2 + i;
      mma16_tile(acc, low[i], high[i], w[slot]);
      w[slot] = group < R ? load_weight(w_ptr + (slot + kDownChunks / 2) * kSpan) : u32x8{};
    }
  }
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    u32x8 low[2];
    u32x8 high[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int const chunk = kDownChunks / 2 + pair * 2 + i;
      low[i] = has_low ? load_value(low_ptr + chunk * kSpan) : u32x8{};
      if constexpr (HIGH) {
        high[i] = has_high ? load_value(high_ptr + chunk * kSpan) : u32x8{};
      } else {
        high[i] = u32x8{};
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int const slot = pair * 2 + i;
      mma16_tile(acc, low[i], high[i], w[slot]);
    }
  }
  if (2 * quarter < R) {
    if (has_low) s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
    if constexpr (HIGH) {
      if (has_high) s_part[warp][group + 8][quarter] = make_float2(acc[2], acc[3]);
    }
  }
  __syncthreads();

  if (tid < rows * (R / 2)) {
    int const row = tid / (R / 2);
    int const pair = tid % (R / 2);
    float2 sum[kSlices];
#pragma unroll
    for (int s = 0; s < kSlices; ++s) {
      sum[s] = s_part[s][row][pair];
    }
#pragma unroll
    for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
      }
    }
    if (is_inject) {
      // Include `first` so R=2 writes columns [0,1] on CTA 128 and [2,3] on CTA 129.
      gate_out[row * kInject + first + 2 * pair] = sum[0].x;
      gate_out[row * kInject + first + 2 * pair + 1] = sum[0].y;
    } else {
      float const a = __fmul_rn(sum[0].x, kInvStreams);
      float const b = __fmul_rn(sum[0].y, kInvStreams);
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
      *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
    }
  }
}

template <bool FULL_LOW, bool HIGH, bool PDL>
__global__ void __launch_bounds__(kUpWarps * 32) up_mix_tile_kernel(
    bf16 const* __restrict__ t,
    bf16 const* __restrict__ up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const base = (blockIdx.x * kUpWarps + (tid >> 5)) * 2;
  int const source = (group & 3) * kHidden + base + (group >> 2);

  u32x8 w[kUpChunks];
  bf16 const* w_ptr = up + static_cast<int64_t>(source) * kRank + quarter * kVector;
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    w[c] = load_weight_now(w_ptr + c * kSpan);
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;
  int const column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  bf16 const* t_low = t + static_cast<int64_t>(has_low ? group : 0) * kRank + quarter * kVector;
  bf16 const* t_high = t + static_cast<int64_t>(has_high ? (group + 8) : 0) * kRank + quarter * kVector;
  float value[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  if (has_low) {
    bf16 const* row = normed + static_cast<int64_t>(group) * kWidth + column;
    value[0][0] = __bfloat162float(row[stream * kHidden]);
    value[0][1] = __bfloat162float(row[(stream + 1) * kHidden]);
  }
  if constexpr (HIGH) {
    if (has_high) {
      bf16 const* row = normed + static_cast<int64_t>(group + 8) * kWidth + column;
      value[1][0] = __bfloat162float(row[stream * kHidden]);
      value[1][1] = __bfloat162float(row[(stream + 1) * kHidden]);
    }
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    u32x8 low[kUpChunks / 2];
    u32x8 high[kUpChunks / 2];
#pragma unroll
    for (int c = 0; c < kUpChunks / 2; ++c) {
      int const chunk = half * (kUpChunks / 2) + c;
      low[c] = has_low ? load_value(t_low + chunk * kSpan) : u32x8{};
      if constexpr (HIGH) {
        high[c] = has_high ? load_value(t_high + chunk * kSpan) : u32x8{};
      } else {
        high[c] = u32x8{};
      }
    }
#pragma unroll
    for (int c = 0; c < kUpChunks / 2; ++c) {
      mma16_tile(acc, low[c], high[c], w[half * (kUpChunks / 2) + c]);
    }
  }
  float mixed = __fadd_rn(__fmul_rn(sigmoid(acc[0]), value[0][0]), __fmul_rn(sigmoid(acc[1]), value[0][1]));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  bool const writer = (quarter & 1) == 0;
  if (has_low && writer) {
    out[group * kHidden + column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
  if constexpr (HIGH) {
    float upper = __fadd_rn(__fmul_rn(sigmoid(acc[2]), value[1][0]), __fmul_rn(sigmoid(acc[3]), value[1][1]));
    upper = __fadd_rn(upper, __shfl_xor_sync(kFull, upper, 1));
    if (has_high && writer) {
      out[(group + 8) * kHidden + column] = __float2bfloat16_rn(__fmul_rn(upper, kInvStreams));
    }
  }
}

namespace {

struct BoundaryOperands {
  bf16 const* x;
  bf16 const* y;
  float const* gate_in;
  bf16* x_out;
  bf16 const* norm_w;
  bf16 const* down;
  bf16 const* up;
  bf16 const* inject;
  bf16* normed;
  bf16* t;
  float* gate_out;
  bf16* out;
  float eps;
  int rows;
  DLDevice device;
};

template <int M, bool COMBINE, bool NORM, int EARLY, bool PREFETCH_UP, bool PDL>
inline void launch_lowm(BoundaryOperands const& o) {
  auto const down_fn = boundary_down_kernel<M, COMBINE, NORM, EARLY, PDL>;
  constexpr int shared = M * kWidth * static_cast<int>(sizeof(bf16));
  if constexpr (M > 1) {
    host::RuntimeDeviceCheck(::cudaFuncSetAttribute(down_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
  }
  int const blocks = kDownBlocks + (o.inject != nullptr ? kInjectBlocks : 0);
  host::LaunchKernel(blocks, kDownThreads, o.device, shared)
      .enable_pdl(PDL)(
          down_fn, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.inject, o.normed, o.t, o.gate_out, o.eps);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(PDL)(
          up_mix_lowm_kernel<M, PREFETCH_UP, PDL>,
          static_cast<bf16 const*>(o.t),
          o.up,
          static_cast<bf16 const*>(o.normed),
          o.out);
}

template <int R, bool COMBINE, bool NORM, bool FULL_LOW, bool HIGH>
inline void launch_tile(BoundaryOperands const& o) {
  bf16 const* normed = o.normed;
  if constexpr (NORM) {
    host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)
        .enable_pdl(true)(
            boundary_norm_tile_kernel<COMBINE, true, true>,
            o.x,
            o.y,
            o.gate_in,
            o.x_out,
            o.norm_w,
            o.down,
            o.up,
            o.normed,
            o.eps);
  }
  int const blocks = kRank / R + (o.inject != nullptr ? kInject / R : 0);
  host::LaunchKernel(blocks, kDownThreads, o.device)
      .enable_pdl(true)(
          boundary_down_tile_kernel<R, FULL_LOW, HIGH, NORM, true>, normed, o.down, o.inject, o.t, o.gate_out, o.rows);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(true)(
          up_mix_tile_kernel<FULL_LOW, HIGH, true>, static_cast<bf16 const*>(o.t), o.up, normed, o.out, o.rows);
}

template <bool COMBINE, bool NORM>
inline void dispatch_rows(BoundaryOperands const& o) {
  if (o.rows == 1) {
    return launch_lowm<1, COMBINE, NORM, kEarlyM1, true, true>(o);
  }
  // Cold-L2 H200 ablation: R=4 saves 0.82 us/site at M=4 with 0 B spill; R=2 wins at M=2,8,16.
  if (o.rows == 4) {
    return launch_tile<4, COMBINE, NORM, false, false>(o);
  }
  if (o.rows < 8) {
    return launch_tile<kTileRankRows, COMBINE, NORM, false, false>(o);
  }
  if (o.rows == 8) {
    return launch_tile<kTileRankRows, COMBINE, NORM, true, false>(o);
  }
  return launch_tile<kTileRankRows, COMBINE, NORM, true, true>(o);
}

}  // namespace

// x: [M, 8192] hyper input, or with combine the previous residual R.
// y: [M, 2048] previous block output and gate_in: [M, 4] previous gate dots
// (combine only; pass combine = 0 and any tensors otherwise).
// inject: [4, 8192] this stage's inject weight, or has_inject = 0 to skip.
inline void hc_boundary(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate_in,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView gate_out,
    tvm::ffi::TensorView out,
    double eps,
    int64_t combine,
    int64_t has_inject) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x)
      .verify(normed)
      .verify(x_out);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_boundary_sm90: unsupported row count");
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  if (combine) {
    TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(y);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_in);
  }
  if (has_inject) {
    TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(inject);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_out);
  }
  BoundaryOperands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      combine ? static_cast<bf16 const*>(y.data_ptr()) : nullptr,
      combine ? static_cast<float const*>(gate_in.data_ptr()) : nullptr,
      static_cast<bf16*>(x_out.data_ptr()),
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };
  if (combine) {
    dispatch_rows<true, true>(o);
  } else {
    dispatch_rows<false, true>(o);
  }
}

// out = bf16(R + 2 * sigmoid(gate / 4) * y) for M = 1..16 rows.
inline void
hc_boundary_apply(tvm::ffi::TensorView y, tvm::ffi::TensorView r, tvm::ffi::TensorView gate, tvm::ffi::TensorView out) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(r).verify(out);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(y);
  TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate);
  host::LaunchKernel(dim3(static_cast<unsigned>(rows.unwrap()), 8, 1), 128, device.unwrap())
      .enable_pdl(true)(
          boundary_apply_kernel<true>,
          static_cast<bf16 const*>(y.data_ptr()),
          static_cast<bf16 const*>(r.data_ptr()),
          static_cast<float const*>(gate.data_ptr()),
          static_cast<bf16*>(out.data_ptr()));
}

// Single-kernel fused prefill gate-dot + combine + next per-branch Gemma RMSNorm.
// 1 CTA (256 threads, 8 BF16/thread) per row: reads normed_prev, x, y once each and
// writes combined + next_normed in one streaming pass (544 MB vs 672 MB unfused at M=8192).
__global__ void __launch_bounds__(256) hc_combine_norm_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    bf16 const* __restrict__ normed_prev,
    bf16 const* __restrict__ inject_w,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16* __restrict__ normed,
    float eps) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  constexpr int kVec = 8;

  __shared__ float s_gate[kStreams][kWarps];
  __shared__ float a_shared[kStreams];
  __shared__ float s_rms[kStreams][kWarps];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int64_t const row = static_cast<int64_t>(blockIdx.x);
  int64_t const row_wide = row * kWidth;
  int64_t const col = static_cast<int64_t>(tid) * kVec;

  // Phase 1: load normed_prev[row] once into registers and reduce all 4 gate dots.
  u32x4 n_vec[kStreams];
#pragma unroll
  for (int b = 0; b < kStreams; ++b) {
    n_vec[b] = load_vec4(normed_prev + row_wide + static_cast<int64_t>(b) * kHidden + col);
  }
#pragma unroll
  for (int c = 0; c < kStreams; ++c) {
    float sum = 0.0f;
    int64_t const w_base = static_cast<int64_t>(c) * kWidth + col;
#pragma unroll
    for (int b = 0; b < kStreams; ++b) {
      u32x4 const w = load_vec4_ro(inject_w + w_base + static_cast<int64_t>(b) * kHidden);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sum += low_value(n_vec[b].v[i]) * low_value(w.v[i]) + high_value(n_vec[b].v[i]) * high_value(w.v[i]);
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      sum += __shfl_xor_sync(kFull, sum, d);
    }
    if (lane == 0) s_gate[c][warp] = sum;
  }
  __syncthreads();
  if (tid < kStreams) {
    float const total = ((s_gate[tid][0] + s_gate[tid][4]) + (s_gate[tid][2] + s_gate[tid][6])) +
                        ((s_gate[tid][1] + s_gate[tid][5]) + (s_gate[tid][3] + s_gate[tid][7]));
    a_shared[tid] = gate_scale(total);
  }
  __syncthreads();

  // Phase 2: load y[row] once; combine + in-register Gemma RMSNorm per branch.
  u32x4 const y_vec = load_vec4(y + row * kHidden + col);
#pragma unroll
  for (int b = 0; b < kStreams; ++b) {
    float const a = a_shared[b];
    int64_t const branch_off = static_cast<int64_t>(b) * kHidden + col;
    u32x4 const r_vec = load_vec4(x + row_wide + branch_off);
    u32x4 const nw_vec = load_vec4_ro(norm_w + branch_off);
    u32x4 c_vec;
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(
          low_value(r_vec.v[i]) + a * low_value(y_vec.v[i]), high_value(r_vec.v[i]) + a * high_value(y_vec.v[i]));
      __nv_bfloat162_raw const raw = rounded;
      uint32_t const packed = (uint32_t{raw.y} << 16) | raw.x;
      c_vec.v[i] = packed;
      float const c0 = low_value(packed);
      float const c1 = high_value(packed);
      sq += c0 * c0 + c1 * c1;
    }
    store_vec4(x_out + row_wide + branch_off, c_vec);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      sq += __shfl_xor_sync(kFull, sq, d);
    }
    if (lane == 0) s_rms[b][warp] = sq;
    __syncthreads();
    float const total_sq = ((s_rms[b][0] + s_rms[b][4]) + (s_rms[b][2] + s_rms[b][6])) +
                           ((s_rms[b][1] + s_rms[b][5]) + (s_rms[b][3] + s_rms[b][7]));
    float const factor = rsqrtf(total_sq * kInvHidden + eps);
    u32x4 n_out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(
          low_value(c_vec.v[i]) * factor * (1.0f + low_value(nw_vec.v[i])),
          high_value(c_vec.v[i]) * factor * (1.0f + high_value(nw_vec.v[i])));
      __nv_bfloat162_raw const raw = rounded;
      n_out.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store_vec4(normed + row_wide + branch_off, n_out);
  }
}

// Fused gate-dot + combine + next per-branch Gemma RMSNorm for any row count M >= 1:
//   g[m, c] = dot(normed_prev[m], inject_w[c])
//   x_out   = bf16(x + 2 * sigmoid(g / 4) * y)
//   normed  = bf16(x_out * rsqrt(mean_s(x_out^2) + eps) * (1 + norm_w))
inline void hc_combine_norm(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView normed_prev,
    tvm::ffi::TensorView inject_w,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView normed,
    double eps) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x)
      .verify(normed_prev)
      .verify(x_out)
      .verify(normed);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1, "hc_boundary_sm90::hc_combine_norm: rows must be >= 1");
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(y);
  TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(inject_w);
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::LaunchKernel(m, 256, device.unwrap())(
      hc_combine_norm_kernel,
      static_cast<bf16 const*>(x.data_ptr()),
      static_cast<bf16 const*>(y.data_ptr()),
      static_cast<bf16 const*>(normed_prev.data_ptr()),
      static_cast<bf16 const*>(inject_w.data_ptr()),
      static_cast<bf16*>(x_out.data_ptr()),
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<float>(eps));
}

// Standalone norm + mix (no combine, no inject).
inline void hc_norm_mix(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    double eps) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(x).verify(normed);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_boundary_sm90: unsupported row count");
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  BoundaryOperands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      nullptr,
      nullptr,
      nullptr,
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };
  dispatch_rows<false, true>(o);
}

// Standalone pre-normalized mix (no combine, no norm, no inject).
inline void hc_mix(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(normed);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_boundary_sm90: unsupported row count");
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  BoundaryOperands const o{
      static_cast<bf16 const*>(normed.data_ptr()),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      nullptr,
      static_cast<bf16*>(out.data_ptr()),
      0.0f,
      m,
      normed.device(),
  };
  dispatch_rows<false, false>(o);
}

}  // namespace sglang::hc_boundary_sm90
