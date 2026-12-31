// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash NextN, SM103. C1 uses a single row, C61 accepts up to eight.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace device::nextn_bf16 {

constexpr int H = 4096;
#if SGLANG_GLM53_TP_C1 >= 8
#ifndef SGL_NEXTN_BF16_INTERMEDIATE
#define SGL_NEXTN_BF16_INTERMEDIATE 512
#endif
constexpr int I = SGL_NEXTN_BF16_INTERMEDIATE;
static_assert(I == 512 || I == 256 || I == 128);
#else
constexpr int I = 512;
#endif
constexpr int E = 288;
constexpr int K = 8;
constexpr int Slots = K + 1;
constexpr unsigned Mask = 0xffffffffu;

SGL_DEVICE float sum_warp(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    x += __shfl_xor_sync(Mask, x, d);
  return x;
}

// Score ordering includes negative correction biases and treats signed zeros as ties.
// NaNs sort with -inf. Zero is reserved for an already selected expert.
SGL_DEVICE unsigned order_key(float x) {
  const unsigned u = isnan(x) ? 0xff800000u : (x == 0.f ? 0u : __float_as_uint(x));
  return u >> 31 ? ~u : (u ^ 0x80000000u);
}

SGL_DEVICE float sigmoid(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(t, .5f, .5f);
}

// Mirror the GLM5 Next SM103 selector. Rank by corrected scores but normalize
// the original scores. A tie falls to the lowest global expert ID.
__global__ void route8(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float scale,
    int* __restrict__ ids,
    float* __restrict__ weights) {
  const int lane = threadIdx.x;
#if !SGLANG_GLM53_C1
  const int token = blockIdx.x;
  const int rows = gridDim.x;
#endif
  constexpr int n = E / 32;
  float b[n], score[n];
  unsigned key[n];
#pragma unroll
  for (int i = 0; i < n; ++i)
    b[i] = bias[lane + i * 32];
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
#pragma unroll
  for (int i = 0; i < n; ++i) {
#if SGLANG_GLM53_C1
    score[i] = sigmoid(logits[lane + i * 32]);
#else
    score[i] = sigmoid(logits[token * E + lane + i * 32]);
#endif
    key[i] = order_key(score[i] + b[i]);
  }
  int winner = 0;
#pragma unroll 1
  for (int round = 0; round < K; ++round) {
    unsigned best = 0;
#pragma unroll
    for (int i = 0; i < n; ++i)
      best = max(best, key[i]);
    const unsigned top = __reduce_max_sync(Mask, best);
    int id = E;
#pragma unroll
    for (int i = n - 1; i >= 0; --i)
      if (key[i] == top) id = lane + i * 32;
    const int selected = __reduce_min_sync(Mask, id);
#pragma unroll
    for (int i = 0; i < n; ++i)
      if (selected == lane + i * 32) key[i] = 0;
    if (lane == round) winner = selected;
  }
  float s = 0;
#pragma unroll
  for (int i = 0; i < n; ++i) {
    float v = __shfl_sync(Mask, score[i], winner & 31);
    if (lane < K && (winner >> 5) == i) s = v;
  }
  const float total = sum_warp(s);
  if (lane < K) {
#if SGLANG_GLM53_C1
    ids[lane] = winner;
    ids[K + lane] = lane;  // identity FC2 row mapping, no graph kernel for arange
    weights[lane] = __bfloat162float(__float2bfloat16_rn(__fdividef(scale * s, total + 1e-20f)));
#else
    const int index = token * K + lane;
    ids[index] = winner;
    ids[rows * K + index] = index;  // global identity map for deferred finalize
    weights[index] = __bfloat162float(__float2bfloat16_rn(__fdividef(scale * s, total + 1e-20f)));
#endif
  }
}

struct Params {
  const bf16_t* x;
  const bf16_t* w13;
  const bf16_t* w2;
  const bf16_t* shared13;
  const bf16_t* shared2;
  const int* ids;

  bf16_t* act;
  bf16_t* out;
};

// One operand fragment per lane. All four lanes of a group cover one 128 B chunk.
// Both operands see the same permutation of K, letting each lane read 32 B.
struct alignas(32) Frag {
  uint32_t w[8];
};

SGL_DEVICE Frag load16(const bf16_t* p) {
  return *reinterpret_cast<const Frag*>(p);
}

SGL_DEVICE void dot64(float (&c)[4], const Frag& w0, const Frag& w1, const Frag& x) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(w0.w[i]), "r"(w1.w[i]), "r"(w0.w[i + 1]), "r"(w1.w[i + 1]), "r"(x.w[i]), "r"(x.w[i + 1]));
  }
}

// Each physical run of 16 rows contains 8 up rows followed by their gates.
// Split the 64 K blocks across W warps. The one token fills all 8 B columns.
// Give ptxas a register budget for two resident 16-warp CTAs on SM103.
template <int W, bool Early>
#if defined(SGL_NEXTN_TP4_M1_SCHEDULE)
__global__ __launch_bounds__(W * 32, 2)
#else
__global__ __launch_bounds__(W * 32)
#endif
void gate_mma(const __grid_constant__ Params p) {
#if SGLANG_GLM53_C1
  const int slot = Early ? (blockIdx.y == 0 ? K : int(blockIdx.y) - 1) : int(blockIdx.y);
#else
  // All dense slots come first. Their projection is independent of the
  // router and they can share cached weights. In both intermediate buffers,
  // rows [0, 8*M) are routed token-major and [8*M, 9*M) are shared.
  const int rows = gridDim.y / Slots;
  const int y = blockIdx.y;
  const int slot = Early ? (y < rows ? rows * K + y : y - rows) : y;
#endif
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int k = (lane & 3) * 16;
  const int phys = blockIdx.x * 16 + group;
  const int row = (blockIdx.x >> 1) * 16 + group * 2 + (blockIdx.x & 1);
#if SGLANG_GLM53_C1
  const bool shared = slot == K;
#else
  const bool shared = slot >= rows * K;
  const int token = shared ? slot - rows * K : slot / K;
#endif
  // When Early=true the dense slot launches first. The common x is
  // independent of route8, which waits on the earlier gate projection.
  if (!(Early && shared)) {
    PDLWaitPrimary<true>();
    PDLTriggerSecondary<true>();
  }
  const int expert = shared ? 0 : p.ids[slot];
  const bf16_t* up = shared ? p.shared13 + (row + I) * H + k : p.w13 + expert * (2 * I * H) + phys * 64 + k;
  const bf16_t* gate = shared ? up - I * H : up + 8 * 64;
  const int stride = shared ? 64 : 2 * I * 64;
  float c[4] = {};
#pragma unroll 4
  for (int i = warp; i < H / 64; i += W) {
#if SGLANG_GLM53_C1
    dot64(c, load16(up + i * stride), load16(gate + i * stride), load16(p.x + i * 64 + k));
#else
    dot64(c, load16(up + i * stride), load16(gate + i * stride), load16(p.x + token * H + i * 64 + k));
#endif
  }
  if (Early && shared) {
    // Down must see the route IDs before starting its W2 prefetch.
    PDLWaitPrimary<true>();
    PDLTriggerSecondary<true>();
  }
  __shared__ float2 part[W][8];
  if ((lane & 3) == 0) part[warp][group] = {c[0], c[2]};
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float u = 0, g = 0;
#pragma unroll
    for (int j = 0; j < W; ++j) {
      u += part[j][lane].x;
      g += part[j][lane].y;
    }
    if (shared) {
      u = __bfloat162float(__float2bfloat16_rn(u));
      g = __bfloat162float(__float2bfloat16_rn(g));
    }
    u = fminf(10.f, fmaxf(-10.f, u));
    g = fminf(10.f, g);
    int dest = (blockIdx.x >> 1) * 16 + lane * 2 + (blockIdx.x & 1);
    p.act[slot * I + dest] = __float2bfloat16_rn(u * (g / (1.f + __expf(-g))));
  }
}

#if defined(SGL_NEXTN_TP4_M1_SCHEDULE)
#if SGLANG_GLM53_TP_C1 == 16
constexpr int DownGroups = I == 128 ? 2 : 1;
#else
constexpr int DownGroups = 1;
#endif
#else
constexpr int DownGroups = 4;
#endif

// Each group emits the 16 logical rows corresponding
// to 16 physically contiguous rows. Two cooperating warps can split the K loop.
template <int S>
__global__ __launch_bounds__(DownGroups * 32 * S) void down_rows_mma(const __grid_constant__ Params p) {
  constexpr int groups = DownGroups;
  const int slot = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int team = warp / S;
  const int split = warp % S;
  const int block = blockIdx.x * groups + team;
  const int group = lane >> 2;
  const int k = (lane & 3) * 16;
  const int phys = block * 16 + group;
  const int r = (block >> 1) * 32 + group * 4 + (block & 1) * 2;
#if SGLANG_GLM53_C1
  const bool shared = slot == K;
#else
  const bool shared = slot >= (gridDim.y / Slots) * K;
#endif
  const int expert = shared ? 0 : p.ids[slot];
  const auto* w = shared ? p.shared2 + r * I + k : p.w2 + expert * (H * I) + phys * 64 + k;
  const int stride = shared ? 64 : H * 64;
#if SGLANG_GLM53_TP_C1 >= 8
  static_assert(I % (64 * S) == 0);
  constexpr int T = I / (64 * S);
#else
  constexpr int T = 8 / S;
#endif
  Frag a[T], b[T];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int j = split + t * S;
    a[t] = load16(w + j * stride);
#if SGLANG_GLM53_TP_C1 >= 8
    // Dense: adjacent logical rows. Packed: 8 physical rows of 64 BF16.
    // The two offsets coincide only for TP4.
    b[t] = load16(w + j * stride + (shared ? I : 8 * 64));
#else
    b[t] = load16(w + j * stride + I);
#endif
  }
  PDLWaitPrimary<true>();
  const auto* x = p.act + slot * I + k;
  float c[4] = {};
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int j = split + t * S;
    dot64(c, a[t], b[t], load16(x + j * 64));
  }
  if constexpr (S == 2) {
    __shared__ float2 partial[groups][8];
    if (split == 1 && (lane & 3) == 0) partial[team][group] = {c[0], c[2]};
    __syncthreads();
    if (split == 0 && (lane & 3) == 0) {
      const float2 tmp = partial[team][group];
      c[0] += tmp.x;
      c[2] += tmp.y;
    }
  }
  if (split == 0 && (lane & 3) == 0) {
    p.out[slot * H + r] = __float2bfloat16_rn(c[0]);
    p.out[slot * H + r + 1] = __float2bfloat16_rn(c[2]);
  }
}

}  // namespace device::nextn_bf16

struct NextNBf16Kernel {
  using Tensor = tvm::ffi::TensorView;
  static void route(Tensor logits, Tensor bias, double scale, Tensor ids, Tensor weights) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
#if SGLANG_GLM53_C1
    TensorMatcher({1, 288}).with_dtype<float>().with_device(device).verify(logits);
#else
    CHECK_HOST(logits.ndim() == 2 && logits.size(0) >= 1 && logits.size(0) <= 8);
    const int rows = logits.size(0);
    TensorMatcher({rows, 288}).with_dtype<float>().with_device(device).verify(logits);
#endif
    TensorMatcher({288}).with_dtype<float>().with_device(device).verify(bias);
#if SGLANG_GLM53_C1
    TensorMatcher({2, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({1, 8}).with_dtype<float>().with_device(device).verify(weights);
    LaunchKernel(1, 32, device.unwrap())
#else
    TensorMatcher({2 * rows, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({rows, 8}).with_dtype<float>().with_device(device).verify(weights);
    LaunchKernel(rows, 32, device.unwrap())
#endif
        .config({.use_pdl = true})(
            device::nextn_bf16::route8,
            static_cast<const float*>(logits.data_ptr()),
            static_cast<const float*>(bias.data_ptr()),
            static_cast<float>(scale),
            static_cast<int*>(ids.data_ptr()),
            static_cast<float*>(weights.data_ptr()));
  }

  static void
  run(Tensor x,
      Tensor logits,
      Tensor bias,
      double scale,
      Tensor w13,
      Tensor w2,
      Tensor shared13,
      Tensor shared2,
      Tensor ids,
      Tensor weights,
      Tensor act,
      Tensor out) {
    using namespace host;
    using namespace device::nextn_bf16;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
#if SGLANG_GLM53_C1
    TensorMatcher({1, H}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(x);
#else
    CHECK_HOST(x.ndim() == 2 && x.size(0) >= 1 && x.size(0) <= 8);
    const int rows = x.size(0);
    CHECK_HOST(logits.ndim() == 2 && logits.size(0) == rows);
    const unsigned slots = rows * Slots;
    TensorMatcher({rows, H}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(x);
#endif
    TensorMatcher({E, 64, 2 * I, 64}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(w13);
#if SGLANG_GLM53_TP_C1 >= 8
    TensorMatcher({E, I / 64, H, 64}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(w2);
#else
    TensorMatcher({E, 8, H, 64}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(w2);
#endif
    TensorMatcher({2 * I, H}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(shared13);
    TensorMatcher({H, I}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(shared2);
#if SGLANG_GLM53_C1
    TensorMatcher({Slots, I}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(act);
    TensorMatcher({Slots, H}).with_dtype<bf16_t>().with_device(dev).verify(out);
#else
    TensorMatcher({rows * Slots, I}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(32).verify(act);
    TensorMatcher({rows * Slots, H}).with_dtype<bf16_t>().with_device(dev).verify(out);
#endif
    CHECK_HOST(ids.device().device_id == x.device().device_id);
    route(logits, bias, scale, ids, weights);
    const auto p = Params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w13.data_ptr()),
        static_cast<const bf16_t*>(w2.data_ptr()),
        static_cast<const bf16_t*>(shared13.data_ptr()),
        static_cast<const bf16_t*>(shared2.data_ptr()),
        static_cast<const int*>(ids.data_ptr()),

        static_cast<bf16_t*>(act.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr())};
#if SGLANG_GLM53_C1
    LaunchKernel(dim3{I / 8, Slots}, 512, dev.unwrap()).config({.use_pdl = true})(gate_mma<16, true>, p);
    LaunchKernel(dim3{H / (16 * DownGroups), Slots}, 64 * DownGroups, dev.unwrap())
#else
    LaunchKernel(dim3{I / 8, slots}, 512, dev.unwrap()).config({.use_pdl = true})(gate_mma<16, true>, p);
    LaunchKernel(dim3{H / (16 * DownGroups), slots}, 64 * DownGroups, dev.unwrap())
#endif
        .config({.use_pdl = true})(down_rows_mma<2>, p);
  }
};

}  // namespace sglang
