// SPDX-License-Identifier: Apache-2.0
// Small-batch routed MoE on Hopper. The native weight rows are [gate, up]
// and down. Both projections have one FP32 scale per 128 x 128 block.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <cstdint>

namespace sglang::routed_block_fp8 {

constexpr int kMaxTokens = 16;
constexpr int kMaxExperts = 512;
constexpr int kGroupSlots = 8;
constexpr int kMaxSupportedTopk = 10;
constexpr int kMaxSlots = kMaxTokens * kMaxSupportedTopk;

// Direct path. One warp computes a gate/up pair for a routing slot.
using Weight = device::AlignedVector<fp8x2_e4m3_t, 8>;
using Input = device::AlignedVector<bf16x2_t, 4>;

SGL_DEVICE Weight load_weight(const fp8_e4m3_t* p) {
  const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
  Weight w;
  w.load(&v);
  return w;
}

SGL_DEVICE Input load_intermediate(const bf16_t* p) {
  const uint4 v = __ldca(reinterpret_cast<const uint4*>(p));
  Input h;
  h.load(&v);
  return h;
}

SGL_DEVICE bf16x2_t unpack(fp8x2_e4m3_t w) {
  const float2 f = __half22float2(static_cast<fp16x2_t>(w));
  return __floats2bfloat162_rn(f.x, f.y);
}

// Four BF16 products per lane and chain. Accumulate scaled chunks in FP32.
// BF16 dual chains avoid FP16 overflow checks without adding a retry branch.
SGL_DEVICE float dot(Weight w, Input lo, Input hi) {
  bf16x2_t a = __float2bfloat162_rn(0.f);
  bf16x2_t b = __float2bfloat162_rn(0.f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a = __hfma2(unpack(w[j]), lo[j], a);
    b = __hfma2(unpack(w[j + 4]), hi[j], b);
  }
  const auto fa = __bfloat1622float2(a);
  const auto fb = __bfloat1622float2(b);
  return (fa.x + fb.x) + (fa.y + fb.y);
}

template <int H, int I, int K, bool PDL>
__global__ __launch_bounds__(128, 8) void gate_up(
    const bf16_t* __restrict__ x,
    const fp8_e4m3_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    bf16_t* __restrict__ act,
    uint32_t experts) {
  device::PDLTriggerSecondary<PDL>();
  const uint32_t slot = blockIdx.x;
  const uint32_t expert = ids[slot];
  const uint32_t row = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
  const uint32_t lane = device::get_lane_id();
  if (expert >= experts) {
    // Down loads all slots before masking their contributions.
    if (lane == 0) act[slot * I + row] = bf16_t(0.f);
    return;
  }
  const auto* weights = w + (size_t(expert) * 2 * I + row) * H;
  const auto* scale = scales + (size_t(expert) * (2 * I / 128) + row / 128) * (H / 128);
  const auto* input = x + slot / K * H;
  float gate = 0, up = 0;
#pragma unroll 2
  for (int k = lane * 16; k < H; k += 512) {
    const Weight wg = load_weight(weights + k);
    const Weight wu = load_weight(weights + I * H + k);
    Input lo, hi;
    lo.load(input + k);
    hi.load(input + k + 8);
    gate += dot(wg, lo, hi) * scale[k / 128];
    up += dot(wu, lo, hi) * scale[(I / 128) * (H / 128) + k / 128];
  }
  gate = device::warp::reduce_sum(gate);
  up = device::warp::reduce_sum(up);
  if (lane == 0) act[slot * I + row] = bf16_t(device::activation::silu(gate) * up);
}

// Each subgroup owns one output. Stage weights into registers before the PDL wait
// to overlap HBM latency with gate_up (measured ~12% faster than L2 prefetch alone).
template <int H, int I, int K, bool PDL>
__global__ __launch_bounds__(64, 14) void down(
    const bf16_t* act,
    const fp8_e4m3_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    const float* __restrict__ routing,
    bf16_t* __restrict__ out,
    uint32_t experts,
    float factor) {
  constexpr int lanes = I / 16;
  const uint32_t token = blockIdx.y;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  const uint32_t col = threadIdx.x % lanes * 16;
  Weight weights[K];
  float scale[K];
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const uint32_t slot = token * K + j;
    const uint32_t e = ids[slot];
    // Use a valid address even for nonlocal slots. Mask the combined
    // scale so no per-slot predicate has to stay live across the wait.
    const size_t expert = e < experts ? e : 0;
    weights[j] = load_weight(w + (expert * H + row) * I + col);
    scale[j] = routing[slot] * scales[(expert * (H / 128) + row / 128) * (I / 128) + col / 128];
    if (e >= experts) scale[j] = 0.f;
  }
  device::PDLWaitPrimary<PDL>();
  float result = 0;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const auto* a = act + (token * K + j) * I + col;
    Input lo = load_intermediate(a);
    Input hi = load_intermediate(a + 8);
    // Issue the loads unconditionally. A masked slot must contribute
    // zero even if the placeholder weight contains non-finite values.
    const float value = dot(weights[j], lo, hi);
    if (scale[j] != 0.f) result += value * scale[j];
  }
  result = device::warp::reduce_sum<lanes>(result);
  if (col == 0) out[token * H + row] = bf16_t(result * factor);
}

// Grouped path. Bin up to 16 tokens entirely on device, so changing IDs
// between graph replays needs no host-side launch decisions.
struct alignas(16) Group {
  int expert;
  int count;
  uint8_t slot[kGroupSlots];
};
static_assert(sizeof(Group) == sizeof(uint4));

// A single CTA builds a linked list per expert. Its head emits one group
// per eight slots. Padding a group repeats a valid input but never its store.
SGL_DEVICE void group_slots(const int* ids, Group* groups, int slots, uint32_t experts) {
  __shared__ int head[kMaxExperts], next[kMaxSlots], used;
  const int tid = threadIdx.x;
  head[tid] = head[tid + 256] = -1;
  if (tid == 0) used = 0;
  __syncthreads();
  const uint32_t e = tid < slots ? ids[tid] : -1;
  if (e < experts) next[tid] = atomicExch(&head[e], tid);
  __syncthreads();
  int cur = e < experts && head[e] == tid ? tid : -1;
  while (cur >= 0) {
    Group g{int(e)};
    const int first = cur;
#pragma unroll
    for (int j = 0; j < kGroupSlots; ++j) {
      g.slot[j] = cur >= 0 ? cur : first;
      if (cur >= 0) {
        ++g.count;
        cur = next[cur];
      }
    }
    groups[atomicAdd(&used, 1)] = g;
  }
  __syncthreads();
  if (tid >= used && tid < slots) groups[tid] = Group{-1};
}

// One warp quantizes 128 BF16 values. On the first call an extra CTA
// computes routing. On the second, fuse SiLU and multiplication into the load.
template <int D, bool Gated, bool PDL>
__global__ void quantize(
    const bf16_t* x, const int* ids, uint32_t slots, uint32_t experts, fp8_e4m3_t* q, float* scales, Group* groups) {
  // Hot experts serialize updates in the routing CTA. Avoid launching
  // a grid of waiting warpgroups until this CTA has built the table.
  const bool routing = !Gated && blockIdx.x == 0;
  if (routing) group_slots(ids, groups, slots, experts);
  device::PDLTriggerSecondary<PDL>();
  if (routing) return;
  const int block = (blockIdx.x - !Gated) * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int offset = block * 128 + lane * 4;
  device::AlignedVector<bf16_t, 4> v;
  if constexpr (Gated) {
    const int slot = offset / D;
    if (slot >= slots || uint32_t(ids[slot]) >= experts) return;
    const int col = offset % D;
    const auto* gate = x + slot * (2 * D) + col;
    device::PDLWaitPrimary<PDL>();
    const uint2 a = __ldca(reinterpret_cast<const uint2*>(gate));
    const uint2 b = __ldca(reinterpret_cast<const uint2*>(gate + D));
    device::AlignedVector<bf16_t, 4> up;
    v.load(&a);
    up.load(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = bf16_t(device::activation::silu(float(v[j])) * float(up[j]));
  } else {
    v.load(x + offset);
  }
  float peak = 1e-10f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    peak = fmaxf(peak, fabsf(float(v[j])));
  peak = device::warp::reduce_max(peak);
  // Match per_token_group_quant's fast division at E4M3 rounding boundaries.
  const float factor = __fdividef(448.f, peak);
  device::AlignedVector<fp8_e4m3_t, 4> packed;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    packed[j] = fp8_e4m3_t(float(v[j]) * factor);
  packed.store(q + offset);
  if (lane == 0) scales[block] = peak * (1.f / 448.f);
}

// K-major WGMMA descriptors use units of 16 bytes. Eight rows of a
// 128-byte swizzle form a 1 KiB atom. Each stage starts on an atom.
SGL_DEVICE uint64_t tile_descriptor(const uint8_t* p) {
  constexpr uint64_t kLbo16B = 1ull << 16;
  constexpr uint64_t kSbo1024B = 64ull << 32;
  constexpr uint64_t kSwizzle128B = 1ull << 62;
  return (device::ptx::to_shared(p) >> 4) | kLbo16B | kSbo1024B | kSwizzle128B;
}

// A warpgroup computes 64 rows for up to eight slots. Reuse each
// 64 x 128 weight tile across the slots before applying its block scale.
template <int H, int I, int K, bool Up, bool PDL>
__global__ __launch_bounds__(128, 4) void project(
    const Group* groups,
    const fp8_e4m3_t* x,
    const float* xs,
    const fp8_e4m3_t* __restrict__ w,
    const float* __restrict__ ws,
    const float* __restrict__ routing,
    bf16_t* __restrict__ y) {
  namespace ptx = device::ptx;
  constexpr int D = Up ? H : I;
  constexpr int N = Up ? 2 * I : H;
  constexpr int Blocks = D / 128;
  constexpr int Stages = Up ? 4 : (I == 512 ? 2 : 1);
  static_assert(Blocks % Stages == 0);
  __shared__ __align__(1024) uint8_t tile[Stages][(64 + 8) * 128];
  // Up depends on the routing table built by the first quantization.
  // Finish that dependency before allowing later grids to prefetch it.
  if constexpr (Up) device::PDLWaitPrimary<PDL>();
  device::PDLTriggerSecondary<PDL>();
  // The up projection streams a long K dimension per group. Down has
  // many more output tiles: interleave active and empty groups so that
  // empty CTAs do not form a long tail when most tokens share experts.
  const Group* g = groups + (Up ? blockIdx.y : blockIdx.x);
  const uint4 group = __ldca(reinterpret_cast<const uint4*>(g));
  const int expert = static_cast<int>(group.x);
  if (expert < 0) return;
  // One vector load supplies the expert, count and eight slot indices.
  // Select one byte from the last two words without a local array.
  auto slot = [&](int n) { return int(__byte_perm(group.z, group.w, n) & 0xff); };

  // Each thread copies a 16-byte vector in four rows. The first half
  // also gathers the matching inputs. XOR the bank with the row in its atom.
  const int tid = threadIdx.x;
  const int row = tid / 8;
  const int col = tid % 8 * 16;
  const int offset = row * 128 + (col ^ (row % 8 * 16));
  const int first = (Up ? blockIdx.x : blockIdx.y) * 64;
  const auto* weights = w + (size_t(expert) * N + first + row) * D + col;
  const auto* scales = ws + (size_t(expert) * (N / 128) + first / 128) * Blocks;
  const int lane = tid % 32;
  // Each lane owns two adjacent output columns. Prefetch their activation
  // scales with the corresponding tile, avoiding shuffles at every K step.
  const int c = (lane % 4) * 2;
  auto token = [&](int n) { return Up ? slot(n) / K : slot(n); };
  const auto* input = x + token(row % 8) * D + col;
  const auto* scale0 = xs + token(c) * Blocks;
  const auto* scale1 = xs + token(c + 1) * Blocks;
  float sw[Stages], sx0[Stages], sx1[Stages];

  auto load_weights = [&](int stage, int k) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      ptx::cp_async_16B_hint(
          tile[stage] + offset + m * 16 * 128, weights + k * 128 + m * 16 * D, ptx::createpolicy_evict_first());
    }
  };
  auto load_input = [&](int stage, int k) {
    if (tid < 64) ptx::cp_async_ca_16B(tile[stage] + offset + 64 * 128, input + k * 128);
    sw[stage] = scales[k];
    sx0[stage] = __ldca(scale0 + k);
    sx1[stage] = __ldca(scale1 + k);
  };

  // Down can prefetch weights while SiLU and activation quantization
  // run. Keep all dependent copies and scale loads after the PDL wait.
  if constexpr (!Up) {
#pragma unroll
    for (int s = 0; s < Stages; ++s)
      load_weights(s, s);
    device::PDLWaitPrimary<PDL>();
  }
#pragma unroll
  for (int s = 0; s < Stages; ++s) {
    if constexpr (Up) load_weights(s, s);
    load_input(s, s);
    ptx::cp_async_commit_group();
  }

  float acc[4] = {};
#pragma unroll 4
  for (int k = 0; k < Blocks; ++k) {
    const int s = k % Stages;
    const float s0 = sx0[s] * sw[s];
    const float s1 = sx1[s] * sw[s];
    ptx::cp_async_wait_group<Stages - 1>();
    ptx::fence_proxy_async_shared();
    __syncthreads();

    const uint64_t a = tile_descriptor(tile[s]);
    const uint64_t b = tile_descriptor(tile[s] + 64 * 128);
    float part[4] = {};
    ptx::wgmma_fence();
    ptx::wgmma_m64n8k32_e4m3<false>(part, a, b);
#pragma unroll
    for (int j = 1; j < 4; ++j)
      ptx::wgmma_m64n8k32_e4m3<true>(part, a + j * 2, b + j * 2);
    ptx::wgmma_commit_group();
    ptx::wgmma_wait_group(part);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[j] += part[j] * (j % 2 ? s1 : s0);

    // No thread may recycle this stage until all four warps are done.
    // Commit an empty group when draining to keep the wait count fixed.
    if (k + Stages < Blocks) {
      __syncthreads();
      load_weights(s, k + Stages);
      load_input(s, k + Stages);
    }
    ptx::cp_async_commit_group();
  }

  const int r = first + tid / 32 * 16 + lane / 4;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (c + j >= static_cast<int>(group.y)) continue;
    const int pos = slot(c + j);
    const float weight = Up ? 1.f : routing[pos];
    y[pos * N + r] = bf16_t(acc[j] * weight);
    y[pos * N + r + 8] = bf16_t(acc[j + 2] * weight);
  }
}

template <int H, int K, bool PDL>
__global__ void combine(const bf16_t* partial, const int* ids, uint32_t experts, bf16_t* out, float factor) {
  const int token = blockIdx.y;
  const int offset = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  float sum[4] = {};
  device::PDLWaitPrimary<PDL>();
  device::AlignedVector<bf16_t, 4> v;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const int slot = token * K + j;
    if (uint32_t(ids[slot]) >= experts) continue;
    const uint2 pair = __ldca(reinterpret_cast<const uint2*>(partial + slot * H + offset));
    v.load(&pair);
#pragma unroll
    for (int n = 0; n < 4; ++n)
      sum[n] += float(v[n]);
  }
#pragma unroll
  for (int n = 0; n < 4; ++n)
    v[n] = bf16_t(sum[n] * factor);
  v.store(out + token * H + offset);
}

}  // namespace sglang::routed_block_fp8

namespace sglang {

template <int H, int I, int K, bool PDL>
struct RoutedBlockFp8 {
  // The same storage holds [gate, up] or down. At most 16 * K
  // routed slots fit in the group builder and its uint8_t indices.
  static_assert(H % 1024 == 0 && H >= 2 * I);
  static_assert(I == 128 || I == 256 || I == 512);
  static_assert(K >= 8 && K <= routed_block_fp8::kMaxSupportedTopk);
  static_assert(routed_block_fp8::kMaxTokens * K <= routed_block_fp8::kMaxSlots);
  using Tensor = tvm::ffi::TensorView;
  using Group = routed_block_fp8::Group;

  // Per token. The two grouped projections share a BF16 buffer, since
  // quantization consumes [gate, up] before down can write its partials.
  static int64_t workspace_bytes(bool grouped) {
    if (!grouped) return K * I * sizeof(bf16_t);
    return K * (sizeof(Group) + H * sizeof(bf16_t)) + (H + K * I) * sizeof(fp8_e4m3_t) +
           (H + K * I) / 128 * sizeof(float);
  }

  static void
  run(Tensor x,
      Tensor w13,
      Tensor w2,
      Tensor s13,
      Tensor s2,
      Tensor routing,
      Tensor ids,
      Tensor workspace,
      Tensor out,
      double factor,
      bool grouped) {
    using host::TensorMatcher;
    host::SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    host::SymbolicSize tokens{"tokens"}, experts{"experts"};
    TensorMatcher({tokens, H})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({experts, 2 * I, H})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({experts, H, I})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({experts, 2 * I / 128, H / 128})  //
        .with_dtype<float>()
        .with_device(dev)
        .ensure_alignment(4)
        .verify(s13);
    TensorMatcher({experts, H / 128, I / 128})  //
        .with_dtype<float>()
        .with_device(dev)
        .ensure_alignment(4)
        .verify(s2);
    TensorMatcher({tokens, K})  //
        .with_dtype<int32_t>()
        .with_device(dev)
        .ensure_alignment(4)
        .verify(ids);
    TensorMatcher({tokens, K})  //
        .with_dtype<float>()
        .with_device(dev)
        .ensure_alignment(4)
        .verify(routing);
    TensorMatcher({tokens, H})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(out);
    CHECK_HOST(tokens.unwrap() > 0 && tokens.unwrap() <= routed_block_fp8::kMaxTokens)
        << "Expected 1 to 16 tokens";
    CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= routed_block_fp8::kMaxExperts)
        << "Expected 1 to 512 experts";
    const auto t = static_cast<uint32_t>(tokens.unwrap());
    const auto e = static_cast<uint32_t>(experts.unwrap());
    TensorMatcher({t * workspace_bytes(grouped)})  //
        .with_dtype<uint8_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(workspace);
    const auto* routes = static_cast<const int32_t*>(ids.data_ptr());
    const auto* weights = static_cast<const float*>(routing.data_ptr());
    const auto* input = static_cast<const bf16_t*>(x.data_ptr());
    const auto* up = static_cast<const fp8_e4m3_t*>(w13.data_ptr());
    const auto* down = static_cast<const fp8_e4m3_t*>(w2.data_ptr());
    const auto* us = static_cast<const float*>(s13.data_ptr());
    const auto* ds = static_cast<const float*>(s2.data_ptr());
    auto* result = static_cast<bf16_t*>(out.data_ptr());
    auto* tmp = static_cast<bf16_t*>(workspace.data_ptr());
    const uint32_t slots = t * K;
    const auto device = x.device();
    if (!grouped) {
      constexpr int kSubgroup = I / 16;
      constexpr int kRowsPerBlock = 64 / kSubgroup;
      host::LaunchKernel(dim3(slots, I / 4), 128, device)(
          routed_block_fp8::gate_up<H, I, K, PDL>, input, up, us, routes, tmp, e);
      host::LaunchKernel(dim3(H / kRowsPerBlock, t), 64, device)
          .enable_pdl(PDL)(
              routed_block_fp8::down<H, I, K, PDL>, tmp, down, ds, routes, weights, result, e, float(factor));
      return;
    }

    auto* groups = reinterpret_cast<Group*>(tmp + slots * H);
    auto* xq = reinterpret_cast<fp8_e4m3_t*>(groups + slots);
    auto* aq = xq + t * H;
    auto* xs = reinterpret_cast<float*>(aq + slots * I);
    auto* as = xs + t * (H / 128);

    host::LaunchKernel(1 + t * (H / 1024), 256, device)(
        routed_block_fp8::quantize<H, false, PDL>, input, routes, slots, e, xq, xs, groups);
    host::LaunchKernel(dim3(2 * I / 64, slots), 128, device)
        .enable_pdl(PDL)(routed_block_fp8::project<H, I, K, true, PDL>, groups, xq, xs, up, us, weights, tmp);
    host::LaunchKernel((slots * I + 1023) / 1024, 256, device)
        .enable_pdl(PDL)(routed_block_fp8::quantize<I, true, PDL>, tmp, routes, slots, e, aq, as, groups);
    host::LaunchKernel(dim3(slots, H / 64), 128, device)
        .enable_pdl(PDL)(routed_block_fp8::project<H, I, K, false, PDL>, groups, aq, as, down, ds, weights, tmp);
    host::LaunchKernel(dim3(H / 512, t), 128, device)
        .enable_pdl(PDL)(routed_block_fp8::combine<H, K, PDL>, tmp, routes, e, result, float(factor));
  }
};

}  // namespace sglang
