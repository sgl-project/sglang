// SPDX-License-Identifier: Apache-2.0
// SM120 fused gated hyper-connection layer boundary for M = 1..16 rows
// (4 streams x 2048 hidden, rank 256).
//
// One boundary is the previous stage's combine followed by this stage's mix:
//   x      = bf16(R + 2 * sigmoid(g_prev / 4) * y)             [when COMBINE]
//   normed = bf16(x * rsqrt(mean_s(x^2) + eps) * (1 + w))
//   t      = bf16(silu((normed @ down^T) / 4))
//   g      = normed @ inject^T                    (fp32, this stage's gate dots)
//   mixed  = bf16(sum_s(sigmoid(t @ up^T)_s * normed_s) / 4)
//
// Kernel 1 (PDL) issues its weight loads before waiting on the producer of y,
// then does combine + norm + down (+ 4 inject rows in two extra CTAs). Kernel 2
// is hc_mix_sm120's up_mix_lowm kernel. The gate dots replace the separate
// hc_combine launch: the next boundary's kernel 1 applies them.

#pragma once

#include <tvm/ffi/optional.h>

#include "hc_mix_sm120.cuh"

namespace sglang::hc_boundary_sm120 {

namespace {

using namespace sglang::hc_mix_sm120;
using bf16 = __nv_bfloat16;

constexpr int kInject = kStreams;
constexpr int kDownBlocks = kRank / kLowMRowsPerBlock;
constexpr int kInjectBlocks = kInject / kLowMRowsPerBlock;
constexpr int kStreamThreads = kHidden / kVector;

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f / (1.0f + expf(-dot / static_cast<float>(kStreams)));
}

}  // namespace

template <int M, bool COMBINE, int EARLY, bool PDL>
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
  extern __shared__ u32x8 s_value[];
  __shared__ float s_square[M][kSlices];
  __shared__ float2 s_part[kSlices][M];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = blockIdx.x >= kDownBlocks;
  int const first = (is_inject ? blockIdx.x - kDownBlocks : blockIdx.x) * kLowMRowsPerBlock;
  bf16 const* weight = is_inject ? inject : down;

  u32x8 w[kDownChunks];
  int const w_offset = (first + group) * kWidth + warp * (kDownChunks * kSpan) + quarter * kVector;
#pragma unroll
  for (int c = 0; c < EARLY; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight_now(weight + (w_offset + c * kSpan)) : u32x8{};
  }
  u32x8 const scale = load_weight_now(norm_w + tid * kVector);
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();

  int const stream = tid / kStreamThreads;
  // Rows are staged in shared memory so one row at a time is live in registers.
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
    s_value[m * (kWidth / kVector) + tid] = value;
  }
#pragma unroll
  for (int c = EARLY; c < kDownChunks; ++c) {
    w[c] = group < kLowMRowsPerBlock ? load_weight(weight + (w_offset + c * kSpan)) : u32x8{};
  }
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

// Standalone combine for a stage whose next read cannot take it: grid (M, 8).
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

// --- 5..16 rows: one CTA per (row, stream) combines and normalizes ---

template <bool COMBINE>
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
  // Pull this boundary's projection weights into L2 while the producer drains.
  int const threads = gridDim.x * kNormThreads;
  int const begin = (blockIdx.x * kNormThreads + tid) * kPrefetchStep;
  for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
    prefetch_l2(reinterpret_cast<char const*>(down) + at);
    prefetch_l2(reinterpret_cast<char const*>(up) + at);
  }
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();

  u32x8 value = load_value(x + offset);
  if constexpr (COMBINE) {
    u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + tid * kVector);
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

// down_tile_kernel plus one CTA past the rank rows for the 4 inject rows, whose
// raw dots go to gate_out.
template <bool FULL_LOW, bool HIGH>
__global__ void __launch_bounds__(kDownThreads) boundary_down_tile_kernel(
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    int rows) {
  constexpr int R = kTileRankRows;
  static_assert(R == kInject);
  __shared__ float2 s_part[kSlices][HIGH ? kMaxRows : 8][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = blockIdx.x == kRank / R;
  int const first = is_inject ? 0 : blockIdx.x * R;
  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;

  u32x8 w[kDownChunks];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = (is_inject ? inject : down) + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
  }
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();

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
    if (is_inject) {
      gate_out[row * kInject + 2 * pair] = sum[0].x;
      gate_out[row * kInject + 2 * pair + 1] = sum[0].y;
    } else {
      float const a = __fmul_rn(sum[0].x, kInvStreams);
      float const b = __fmul_rn(sum[0].y, kInvStreams);
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
      *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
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

template <bool COMBINE, bool FULL_LOW, bool HIGH>
inline void launch_boundary_tile(BoundaryOperands const& o) {
  host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)
      .enable_pdl(true)(
          boundary_norm_tile_kernel<COMBINE>, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.up, o.normed, o.eps);
  int const blocks = kRank / kTileRankRows + (o.inject != nullptr ? 1 : 0);
  host::LaunchKernel(blocks, kDownThreads, o.device)
      .enable_pdl(true)(
          boundary_down_tile_kernel<FULL_LOW, HIGH>,
          static_cast<bf16 const*>(o.normed),
          o.down,
          o.inject,
          o.t,
          o.gate_out,
          o.rows);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(true)(
          up_mix_tile_kernel<FULL_LOW, HIGH, true>,
          static_cast<bf16 const*>(o.t),
          o.up,
          static_cast<bf16 const*>(o.normed),
          o.out,
          o.rows);
}

// Measured on RTX PRO 6000: the tile path is faster from 2 rows (4 rows 9.3 vs 13.1 us).
constexpr int kTileMinRows = 2;

template <bool COMBINE>
inline void dispatch_boundary_tile(BoundaryOperands const& o) {
  if (o.rows < 8) return launch_boundary_tile<COMBINE, false, false>(o);
  if (o.rows == 8) return launch_boundary_tile<COMBINE, true, false>(o);
  return launch_boundary_tile<COMBINE, true, true>(o);
}

template <int M, bool COMBINE, int EARLY>
inline void launch_boundary(BoundaryOperands const& o) {
  constexpr auto down_fn = boundary_down_kernel<M, COMBINE, EARLY, true>;
  constexpr int shared = M * kWidth * static_cast<int>(sizeof(bf16));
  // One row (16 KiB) fits the default limit next to the static shared memory;
  // from 3 rows (48 KiB) the launch needs the opt-in.
  if constexpr (M > 1) {
    host::runtime::set_max_dynamic_smem_per_device<down_fn>(o.device, shared);
  }
  int const blocks = kDownBlocks + (o.inject != nullptr ? kInjectBlocks : 0);
  host::LaunchKernel(blocks, kDownThreads, o.device, shared)
      .enable_pdl(true)(
          down_fn, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.inject, o.normed, o.t, o.gate_out, o.eps);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(true)(
          up_mix_lowm_kernel < M,
          M == 1,
          true >
          , static_cast<bf16 const*>(o.t), o.up, static_cast<bf16 const*>(o.normed), o.out);
}

}  // namespace

// x: [M, 8192] hyper input, or with combine the previous residual R.
// y: [M, 2048] previous block output, gate_in: [M, 4] previous gate dots, and
// x_out: [M, 8192] combined residual (provide all three together, or all None).
// inject: [4, 8192] this stage's inject weight and gate_out: [M, 4] fp32
// (provide both together, or both None).
inline void hc_boundary(
    tvm::ffi::TensorView x,
    tvm::ffi::Optional<tvm::ffi::TensorView> y,
    tvm::ffi::Optional<tvm::ffi::TensorView> gate_in,
    tvm::ffi::Optional<tvm::ffi::TensorView> x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::Optional<tvm::ffi::TensorView> inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::Optional<tvm::ffi::TensorView> gate_out,
    tvm::ffi::TensorView out,
    float eps) {
  using host::TensorMatcher;
  const auto has_combine = y.has_value() || gate_in.has_value() || x_out.has_value();
  CHECK_HOST(!has_combine || (y.has_value() && gate_in.has_value() && x_out.has_value()));
  const auto has_inject = inject.has_value() || gate_out.has_value();
  CHECK_HOST(!has_inject || (inject.has_value() && gate_out.has_value()));

  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(x).verify(normed);
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  if (has_combine) {
    TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(x_out.value());
    TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(y.value());
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_in.value());
  }
  if (has_inject) {
    TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(inject.value());
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_out.value());
  }

  const auto m = rows.unwrap();
  CHECK_HOST(m >= 1 && m <= kMaxRows) << m;

  BoundaryOperands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      has_combine ? static_cast<bf16 const*>(y.value().data_ptr()) : nullptr,
      has_combine ? static_cast<float const*>(gate_in.value().data_ptr()) : nullptr,
      has_combine ? static_cast<bf16*>(x_out.value().data_ptr()) : nullptr,
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      has_inject ? static_cast<bf16 const*>(inject.value().data_ptr()) : nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      has_inject ? static_cast<float*>(gate_out.value().data_ptr()) : nullptr,
      static_cast<bf16*>(out.data_ptr()),
      eps,
      static_cast<int>(m),
      device.unwrap(),
  };
  if (m >= kTileMinRows) {
    has_combine ? dispatch_boundary_tile<true>(o) : dispatch_boundary_tile<false>(o);
  } else if (has_combine) {
    launch_boundary<1, true, kDownChunks>(o);
  } else {
    launch_boundary<1, false, kDownChunks>(o);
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

  const auto num_rows = rows.unwrap();
  if (num_rows == 0) return;
  host::LaunchKernel(dim3(static_cast<unsigned>(num_rows), 8, 1), 128, device.unwrap())
      .enable_pdl(true)(
          boundary_apply_kernel<true>,
          static_cast<bf16 const*>(y.data_ptr()),
          static_cast<bf16 const*>(r.data_ptr()),
          static_cast<float const*>(gate.data_ptr()),
          static_cast<bf16*>(out.data_ptr()));
}

}  // namespace sglang::hc_boundary_sm120
