// SPDX-License-Identifier: Apache-2.0
// SM120 deterministic gated hyper-connection mix with optional fused grouped
// Gemma RMSNorm for M = 1..16 rows (4 streams x 2048 hidden, rank 256).
//
// Computes:
//   normed = bf16(x * rsqrt(mean_g(x^2) + eps) * (1 + w))   [when fused]
//   t      = bf16(silu((normed @ down^T) / 4))
//   gate   = sigmoid(t @ up^T)
//   mixed  = bf16(sum_g(gate_g * normed_g) / 4)
//
// Two specialized PDL-chained paths cover the full small-batch envelope:
//   M = 1..4:  fused norm+down kernel + up_mix kernel (2 launches).
//   M = 5..16: shared norm kernel + 16-row tiled down kernel + up_mix kernel
//              (3 launches; weights streamed once across the entire tile).
//
// Both projections accumulate in FP32 on m16n8k16 tensor cores and every
// cross-warp reduction uses one fixed tree order, so repeated launches agree
// bit for bit and each row is independent of other rows in its batch. The
// fused normalization matches grouped_gemma_rmsnorm bit-identically.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda.h>  // CUDA_VERSION
#include <cuda_bf16.h>

namespace sglang::hc_mix_sm120 {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 256;
constexpr int kMaxRows = 16;
// A lane loads 16 BF16 values (32 bytes) at a time; four lanes span 64.
constexpr int kVector = 16;
constexpr int kSpan = 4 * kVector;
constexpr float kInvStreams = 1.0f / static_cast<float>(kStreams);
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
constexpr uint32_t kFull = 0xffffffffu;

// Down projection: 16 warps, each projecting 512 input columns.
constexpr int kSlices = 16;
constexpr int kDownThreads = kSlices * 32;
constexpr int kDownChunks = kWidth / kSlices / kSpan;
// Low-M down CTA owns 2 rank rows; tiled down CTA owns 4 rank rows.
constexpr int kLowMRowsPerBlock = 2;
constexpr int kTileRankRows = 4;

// Tiled normalization: one CTA per (row, stream), 128 threads x 16 values = 2048.
constexpr int kNormThreads = kHidden / kVector;
constexpr int kPrefetchStep = 256;
constexpr int kWeightBytes = kRank * kWidth * static_cast<int>(sizeof(bf16));

// Up projection: 4 warps, each producing 2 output columns.
constexpr int kUpWarps = 4;
constexpr int kUpChunks = kRank / kSpan;

struct alignas(32) u32x8 {
  uint32_t v[8];
};

// One 32-byte access per lane. .v8.b32 needs PTX ISA 8.8 (CUDA 12.9); older
// toolkits issue the same bytes as two 16-byte accesses with the same qualifiers.
#if CUDA_VERSION >= 12090
#define HC_MIX_SM120_LOAD(QUAL, r, ptr)                                                                                \
  asm volatile(                                                                                                        \
      "ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"                                               \
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) \
      : "l"(ptr)                                                                                                       \
      : "memory")
#define HC_MIX_SM120_STORE(r, ptr)                                        \
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" \
               :                                                          \
               : "l"(ptr),                                                \
                 "r"(r.v[0]),                                             \
                 "r"(r.v[1]),                                             \
                 "r"(r.v[2]),                                             \
                 "r"(r.v[3]),                                             \
                 "r"(r.v[4]),                                             \
                 "r"(r.v[5]),                                             \
                 "r"(r.v[6]),                                             \
                 "r"(r.v[7])                                              \
               : "memory")
#else
#define HC_MIX_SM120_LOAD(QUAL, r, ptr)                                                                                \
  asm volatile(                                                                                                        \
      "ld.global" QUAL                                                                                                 \
      ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                                                                            \
      "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                                                            \
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) \
      : "l"(ptr)                                                                                                       \
      : "memory")
#define HC_MIX_SM120_STORE(r, ptr)                   \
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
#endif

__device__ __forceinline__ u32x8 load_weight(void const* ptr) {
  u32x8 r;
  HC_MIX_SM120_LOAD(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// Coherent variant issued before a PDL wait so ptxas does not sink the load
// across the wait.
__device__ __forceinline__ u32x8 load_weight_now(void const* ptr) {
  u32x8 r;
  HC_MIX_SM120_LOAD(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load_value(void const* ptr) {
  u32x8 r;
  HC_MIX_SM120_LOAD("", r, ptr);
  return r;
}

__device__ __forceinline__ void prefetch_l2(void const* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr) : "memory");
}

__device__ __forceinline__ void store_value(void* ptr, u32x8 const& r) {
  HC_MIX_SM120_STORE(r, ptr);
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

// --- Low-M (M = 1..4) kernels ---

template <int M, bool NORM, int EARLY, bool PDL>
__global__ void __launch_bounds__(kDownThreads) norm_down_lowm_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16* __restrict__ normed,
    bf16* __restrict__ t,
    float eps) {
  extern __shared__ u32x8 s_value[];
  __shared__ float s_square[M][kSlices];
  __shared__ float2 s_part[kSlices][M];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const first = blockIdx.x * kLowMRowsPerBlock;

  u32x8 w[kDownChunks];
  int const w_offset = (first + group) * kWidth + warp * (kDownChunks * kSpan) + quarter * kVector;
#pragma unroll
  for (int c = 0; c < EARLY; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight(down + (w_offset + c * kSpan)) : u32x8{};
  }
  device::PDLTriggerSecondary<PDL>();

  u32x8 value[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    value[m] = load_value(x + static_cast<int64_t>(m) * kWidth + tid * kVector);
  }
  u32x8 scale = {};
  if constexpr (NORM) {
    scale = load_weight(norm_w + tid * kVector);
  }
#pragma unroll
  for (int c = EARLY; c < kDownChunks; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight(down + (w_offset + c * kSpan)) : u32x8{};
  }

  if constexpr (NORM) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float const a = low_value(value[m].v[i]);
        float const b = high_value(value[m].v[i]);
        sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
      }
      if (lane == 0) s_square[m][warp] = sum;
    }
    __syncthreads();
    float gain[kVector];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      gain[2 * i] = __fadd_rn(1.0f, low_value(scale.v[i]));
      gain[2 * i + 1] = __fadd_rn(1.0f, high_value(scale.v[i]));
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float const* part = s_square[m] + (warp & ~3);
      float const total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
      float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t const pair = value[m].v[i];
        __nv_bfloat162 const rounded = __floats2bfloat162_rn(
            __fmul_rn(__fmul_rn(low_value(pair), factor), gain[2 * i]),
            __fmul_rn(__fmul_rn(high_value(pair), factor), gain[2 * i + 1]));
        __nv_bfloat162_raw const raw = rounded;
        value[m].v[i] = (uint32_t{raw.y} << 16) | raw.x;
      }
      if (blockIdx.x == 0) {
        store_value(normed + static_cast<int64_t>(m) * kWidth + tid * kVector, value[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    s_value[m * (kWidth / kVector) + tid] = value[m];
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
    float const a = __fmul_rn(sum[0].x, kInvStreams);
    float const b = __fmul_rn(sum[0].y, kInvStreams);
    t[group * kRank + first] = __float2bfloat16_rn(__fmul_rn(a, sigmoid(a)));
    t[group * kRank + first + 1] = __float2bfloat16_rn(__fmul_rn(b, sigmoid(b)));
  }
}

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
  // The next projection starts streaming its weights; it still waits for this grid.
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

// --- Tiled (M = 5..16) kernels ---

template <bool PDL, bool PREFETCH>
__global__ void __launch_bounds__(kNormThreads) norm_tile_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ up,
    bf16* __restrict__ normed,
    float eps) {
  __shared__ float s_square[kNormThreads / 32];
  device::PDLTriggerSecondary<PDL>();

  int const tid = threadIdx.x;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVector;
  u32x8 const scale = load_weight(norm_w + (blockIdx.x % kStreams) * kHidden + tid * kVector);
  u32x8 value = load_value(x + offset);
  if constexpr (PREFETCH) {
    int const threads = gridDim.x * kNormThreads;
    int const begin = (blockIdx.x * kNormThreads + tid) * kPrefetchStep;
    char const* bytes = reinterpret_cast<char const*>(down);
    for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
      prefetch_l2(bytes + at);
    }
    bytes = reinterpret_cast<char const*>(up);
    for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
      prefetch_l2(bytes + at);
    }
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

template <bool FULL_LOW, bool HIGH, bool WAIT_PRIMARY, bool TRIGGER_SECONDARY>
__global__ void __launch_bounds__(kDownThreads)
    down_tile_kernel(bf16 const* __restrict__ normed, bf16 const* __restrict__ down, bf16* __restrict__ t, int rows) {
  constexpr int R = kTileRankRows;
  __shared__ float2 s_part[kSlices][HIGH ? kMaxRows : 8][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const first = blockIdx.x * R;
  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;

  device::PDLTriggerSecondary<TRIGGER_SECONDARY>();
  u32x8 w[kDownChunks];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = down + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    if constexpr (WAIT_PRIMARY) {
      w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
    } else {
      w[c] = group < R ? load_weight(w_ptr + c * kSpan) : u32x8{};
    }
  }
  device::PDLWaitPrimary<WAIT_PRIMARY>();

  bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? group : 0) * kWidth + column;
  bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (group + 8) : 0) * kWidth + column;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    u32x8 low[kDownChunks / 2];
    u32x8 high[kDownChunks / 2];
#pragma unroll
    for (int c = 0; c < kDownChunks / 2; ++c) {
      int const chunk = half * (kDownChunks / 2) + c;
      low[c] = has_low ? load_value(low_ptr + chunk * kSpan) : u32x8{};
      if constexpr (HIGH) {
        high[c] = has_high ? load_value(high_ptr + chunk * kSpan) : u32x8{};
      } else {
        high[c] = u32x8{};
      }
    }
#pragma unroll
    for (int c = 0; c < kDownChunks / 2; ++c) {
      mma16_tile(acc, low[c], high[c], w[half * (kDownChunks / 2) + c]);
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
    float const a = __fmul_rn(sum[0].x, kInvStreams);
    float const b = __fmul_rn(sum[0].y, kInvStreams);
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
    *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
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
  // The next projection starts streaming its weights; it still waits for this grid.
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;
  int const column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  bf16 const* t_low = t + static_cast<int64_t>(has_low ? group : 0) * kRank + quarter * kVector;
  bf16 const* t_high = t + static_cast<int64_t>(has_high ? (group + 8) : 0) * kRank + quarter * kVector;
  u32x8 low[kUpChunks];
  u32x8 high[kUpChunks];
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    low[c] = has_low ? load_value(t_low + c * kSpan) : u32x8{};
    if constexpr (HIGH) {
      high[c] = has_high ? load_value(t_high + c * kSpan) : u32x8{};
    } else {
      high[c] = u32x8{};
    }
  }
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
  for (int c = 0; c < kUpChunks; ++c) {
    mma16_tile(acc, low[c], high[c], w[c]);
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

struct Operands {
  bf16 const* x;
  bf16 const* norm_w;
  bf16 const* down;
  bf16 const* up;
  bf16* normed;
  bf16* t;
  bf16* out;
  float eps;
  int rows;
  DLDevice device;
};

template <int M, bool NORM, int EARLY, bool PREFETCH_UP, bool PDL>
inline void launch_lowm(Operands const& o) {
  constexpr auto down_fn = norm_down_lowm_kernel<M, NORM, EARLY, PDL>;
  constexpr int shared = M * kWidth * static_cast<int>(sizeof(bf16));
  // One row (16 KiB) fits the default limit next to the static shared memory;
  // from 3 rows (48 KiB) the launch needs the opt-in.
  if constexpr (M > 1) {
    host::runtime::set_max_dynamic_smem_per_device<down_fn>(o.device, shared);
  }
  host::LaunchKernel(kRank / kLowMRowsPerBlock, kDownThreads, o.device, shared)(
      down_fn, o.x, o.norm_w, o.down, o.normed, o.t, o.eps);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(PDL)(
          up_mix_lowm_kernel<M, PREFETCH_UP, PDL>,
          static_cast<bf16 const*>(o.t),
          o.up,
          static_cast<bf16 const*>(o.normed),
          o.out);
}

template <bool NORM, bool FULL_LOW, bool HIGH, bool PDL>
inline void launch_tile(Operands const& o, bool prefetch) {
  bf16 const* normed = o.normed;
  bf16 const* t = o.t;
  if constexpr (NORM) {
    if (prefetch) {
      host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)(
          norm_tile_kernel<PDL, true>, o.x, o.norm_w, o.down, o.up, o.normed, o.eps);
    } else {
      host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)(
          norm_tile_kernel<PDL, false>, o.x, o.norm_w, o.down, o.up, o.normed, o.eps);
    }
    host::LaunchKernel(kRank / kTileRankRows, kDownThreads, o.device)
        .enable_pdl(PDL)(down_tile_kernel<FULL_LOW, HIGH, PDL, PDL>, normed, o.down, o.t, o.rows);
  } else {
    host::LaunchKernel(kRank / kTileRankRows, kDownThreads, o.device)(
        down_tile_kernel<FULL_LOW, HIGH, false, PDL>, normed, o.down, o.t, o.rows);
  }
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(PDL)(up_mix_tile_kernel<FULL_LOW, HIGH, PDL>, t, o.up, normed, o.out, o.rows);
}

template <bool NORM>
inline void dispatch(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView const* norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    float eps,
    bool use_pdl,
    bool use_prefetch) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  if constexpr (NORM) {
    TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(x).verify(normed);
    TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(*norm_w);
  } else {
    TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(x);
  }
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);

  const auto m = rows.unwrap();
  CHECK_HOST(m >= 1 && m <= kMaxRows) << m;

  Operands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      NORM ? static_cast<bf16 const*>(norm_w->data_ptr()) : nullptr,
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      eps,
      static_cast<int>(m),
      device.unwrap(),
  };

  if (m == 1) {
    if (use_pdl) {
      launch_lowm<1, NORM, kDownChunks, true, true>(o);
    } else {
      launch_lowm<1, NORM, kDownChunks, false, false>(o);
    }
  } else if (m == 2) {
    if (use_pdl) {
      launch_lowm<2, NORM, kDownChunks / 2, false, true>(o);
    } else {
      launch_lowm<2, NORM, kDownChunks / 2, false, false>(o);
    }
  } else if (m == 3) {
    if (use_pdl) {
      launch_lowm<3, NORM, kDownChunks / 4, false, true>(o);
    } else {
      launch_lowm<3, NORM, kDownChunks / 4, false, false>(o);
    }
  } else if (m == 4) {
    if (use_pdl) {
      launch_lowm<4, NORM, kDownChunks / 4, false, true>(o);
    } else {
      launch_lowm<4, NORM, kDownChunks / 4, false, false>(o);
    }
  } else if (m < 8) {
    if (use_pdl) {
      launch_tile<NORM, false, false, true>(o, use_prefetch);
    } else {
      launch_tile<NORM, false, false, false>(o, use_prefetch);
    }
  } else if (m == 8) {
    if (use_pdl) {
      launch_tile<NORM, true, false, true>(o, use_prefetch);
    } else {
      launch_tile<NORM, true, false, false>(o, use_prefetch);
    }
  } else {
    if (use_pdl) {
      launch_tile<NORM, true, true, true>(o, use_prefetch);
    } else {
      launch_tile<NORM, true, true, false>(o, use_prefetch);
    }
  }
}

}  // namespace

// Function templates defer instantiation so headers that only reuse shared
// device kernels (e.g. hc_boundary_sm120.cuh) do not compile unused cubins.
template <int = 0>
inline void hc_norm_mix(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    float eps,
    bool pdl,
    bool prefetch) {
  dispatch<true>(x, &norm_w, down, up, normed, t, out, eps, pdl, prefetch);
}

template <int = 0>
inline void hc_mix(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    bool pdl) {
  dispatch<false>(normed, nullptr, down, up, normed, t, out, 0.0f, pdl, false);
}

}  // namespace sglang::hc_mix_sm120
