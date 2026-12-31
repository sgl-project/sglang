// SPDX-License-Identifier: Apache-2.0
// The Domino transformer corrector's rollout (srt/speculative/domino_corrector.py,
// TransformerCorrector.propose with a candidate pool) as one launch.
//
// One cluster per request runs every slot of the block: for each slot, every
// corrector block (self-attention over the slots so far, cross-attention over the
// window of target context, MLP) and the output head (state projection, scores
// over the candidate pool, draw). Each matrix-vector product is split by output
// column over the cluster's CTAs; its result is pushed into every CTA's shared
// memory with st.async and each CTA waits on its own mbarrier for the bytes it
// expects, so the streams, norms and the small attentions are replicated per CTA.
// No step waits on another CTA outside the cluster.
//
// The time of a slot is a chain of dependent steps, so nothing on it waits for
// global memory: each product's weight slice (independent of the data) is copied
// into shared memory with a bulk copy two products ahead; the state projection's
// slice, this CTA's candidate ids and its window unit (keys, values, rotation)
// are loaded once per launch; the candidate rows are read 8 rows per round trip.
//
// Rounding follows the reference: products and residual adds round once to BF16
// as the activation dtype, norms and both attentions accumulate in FP32, the
// head runs in FP32 (BF16 x FP32 products are exact in FP32). Sums are reordered
// (split over lanes and CTAs), so results match the reference within rounding,
// not bitwise.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <map>
#include <tuple>
#include <utility>

namespace sglang {
namespace corrector_rollout {

namespace cg = cooperative_groups;
namespace ptx = device::ptx;

// One CTA per SM, 8 warps: 512 threads with the registers capped at 128 spill.
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;
// Candidate rows in flight per warp (one 16-byte load per lane each).
constexpr uint32_t kRowBatch = 8;
// Products per corrector block, in order: qkv, self out, cross q, cross out, gate/up, down.
constexpr uint32_t kProducts = 6;
// The reference's mask value: any finite value below every real score.
constexpr float kMasked = -1e30f;
// The smallest positive normal FP32: a zero draw would divide by zero.
constexpr float kTiny = 1.1754943508222875e-38f;

struct Params {
  // Per request.
  const int64_t* anchors;             // [B]
  const __nv_bfloat16* hidden_query;  // [B, S, W]: input_hidden(hidden)
  const float* hidden_part;           // [B, S, E]: embed_proj[0] over the draft hidden
  const __nv_bfloat16* context_kv;    // [B, window, L, 2W]: each row's key, then value
  const uint8_t* context_valid;       // [B, window]
  const int64_t* unary_picks;         // [B, Su]
  const float* unary_scores;          // [B, S - Su, K]
  const int64_t* candidate_ids;       // [B, K]
  const float* noise;                 // [B, S - Su, K] (any strides): Exp(1) draws
  const float* temperatures;          // [B], positive
  const uint8_t* greedy;              // [B]
  // Weights, output-major (a row per output column).
  const __nv_bfloat16* token_table;      // [V, W]
  const __nv_bfloat16* qkv;              // [L, S, 3W, W]: slot-rotated, the query scaled
  const __nv_bfloat16* self_out;         // [L, W, W]
  const __nv_bfloat16* cross_q;          // [L, S, W, W]: slot-rotated and scaled
  const __nv_bfloat16* cross_out;        // [L, W, W]
  const __nv_bfloat16* gate_up;          // [L, 8W, W]: the gates, then the ups
  const __nv_bfloat16* down;             // [L, W, 4W]
  const __nv_bfloat16* norms;            // [L, 3, W]: self, cross, MLP
  const __nv_bfloat16* output_norm;      // [W]
  const __nv_bfloat16* state_proj;       // [E, W], row stride state_stride
  const __nv_bfloat16* candidate_table;  // [V, E]: embed_proj[2]
  const float* context_cos;              // [window, head_dim / 2]
  const float* context_sin;
  // Outputs.
  int64_t* tokens;  // [B, S]
  float* q;         // [B, S - Su, K]
  int64_t state_stride;
  int64_t unary_stride;
  int64_t noise_stride[3];
  float eps;
  uint32_t width, slots, unary_slots, layers, window, pool, emb_dim;
};

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

SGL_DEVICE float warp_sum(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off);
  return x;
}

SGL_DEVICE float warp_max(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
  return x;
}

// The first index among the largest values; idx is UINT32_MAX for an empty lane.
SGL_DEVICE void better(float& value, uint32_t& idx, float other_value, uint32_t other_idx) {
  if (other_value > value || (other_value == value && other_idx < idx)) {
    value = other_value;
    idx = other_idx;
  }
}

SGL_DEVICE void warp_argmax(float& value, uint32_t& idx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, value, off);
    const uint32_t i = __shfl_xor_sync(0xffffffffu, idx, off);
    better(value, idx, v, i);
  }
}

SGL_DEVICE_HOST uint32_t umax(uint32_t a, uint32_t b) {
  return a > b ? a : b;
}

// [begin, end) of n items split over parts.
SGL_DEVICE_HOST void split(uint32_t n, uint32_t parts, uint32_t part, uint32_t& begin, uint32_t& end) {
  const uint32_t per = (n + parts - 1) / parts;
  begin = n < part * per ? n : part * per;
  end = n < begin + per ? n : begin + per;
}

// Eight activations (16-byte aligned, shared memory) as two vector loads: a lane
// reads its own 32 contiguous bytes, never one float at a time.
struct Act8 {
  float v[8];
  SGL_DEVICE explicit Act8(const float* x) {
    const float4 lo = reinterpret_cast<const float4*>(x)[0], hi = reinterpret_cast<const float4*>(x)[1];
    v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w, v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
  }
};

SGL_DEVICE float dot8(const uint4& packed, const Act8& x) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
  float acc = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(pairs[e]);
    acc += f.x * x.v[2 * e] + f.y * x.v[2 * e + 1];
  }
  return acc;
}

// A norm applied to a product's activations as it loads them: BF16(x * factor[row] * weight[i]), the value
// rms_norm(..., round = true) writes (the same expression and rounding), so the normalized rows are never stored.
struct Norm {
  const __nv_bfloat16* weight;
  float factor[2];
};

// Eight activations of row `row` at x + i, normalized on the load when kNormed.
template <bool kNormed>
SGL_DEVICE Act8 load_act(const float* x, uint32_t i, const Norm& norm, uint32_t row) {
  Act8 a(x + i);
  if constexpr (kNormed) {
    const uint4 packed = *reinterpret_cast<const uint4*>(norm.weight + i);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float factor = norm.factor[row];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(pairs[e]);
      a.v[2 * e] = round_bf16(a.v[2 * e] * factor * f.x);
      a.v[2 * e + 1] = round_bf16(a.v[2 * e + 1] * factor * f.y);
    }
  }
  return a;
}

// Results of a product per column t, both rows (row 1 at out[t + out_stride]):
// bias == nullptr: BF16(residual[t] + sum) with residual[t + residual_stride] for
// row 1, or BF16(sum) without a residual (the reference's single rounding of a
// matmul or an addmm); bias != nullptr: row 0 only, SiLU(bias[t] + sum) in FP32
// (the head).
struct Epilogue {
  float* out;
  uint32_t out_stride;
  const float* residual;
  uint32_t residual_stride;
  const float* bias;

  // Row r's result of column t.
  SGL_DEVICE void write(uint32_t t, uint32_t r, float sum) const {
    if (bias != nullptr) {
      if (r == 0) {
        const float pre = bias[t] + sum;
        out[t] = __fdividef(pre, 1.f + __expf(-pre));
      }
      return;
    }
    const float base = residual != nullptr ? residual[t + r * residual_stride] : 0.f;
    out[t + r * out_stride] = round_bf16(base + sum);
  }
};

// The sums over the warp of V values per lane (V a power of two <= 32), scattered: at xor distances 16, 8, ... each
// lane keeps half of its values until one is left, then the remaining distances finish the sum; lanes
// (32 / V) i .. (32 / V) (i + 1) - 1 end with value i's sum (returned). V - 1 + log2(32 / V) shuffles instead of
// V warp_sums' 5 V. The pairs are warp_sum's (distances 16 .. 1) and each addition's operands are the same two
// partial sums, so every sum is bit for bit warp_sum's.
template <uint32_t V>
SGL_DEVICE float sum_scattered(float (&v)[V]) {
  static_assert(V >= 1 && V <= 32 && (V & (V - 1)) == 0, "a power of two up to 32 values");
  const uint32_t lane = threadIdx.x % 32;
  uint32_t distance = 16;
#pragma unroll
  for (uint32_t half = V / 2; half >= 1; half /= 2, distance /= 2) {
    const bool upper = lane & distance;
#pragma unroll
    for (uint32_t i = 0; i < half; ++i) {
      const float send = upper ? v[i] : v[i + half];
      const float keep = upper ? v[i + half] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, distance);
    }
  }
#pragma unroll
  for (; distance >= 1; distance /= 2)
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], distance);
  return v[0];
}

// Two rows of x ([2][k], shared memory; normalized on the load when kNormed) times n BF16 rows
// w[t * k .. t * k + k) in shared memory: epilogue(t, row 0 sum, row 1 sum). k is a multiple of 8. A warp takes
// kCols columns at a time (strided by the warp count) for both rows; each lane sums its k-slice (8 per 256), then the
// 2 kCols sums are scattered over the lanes and written at once.
template <bool kNormed, uint32_t kCols>
SGL_DEVICE void
product(const float* x, uint32_t k, const __nv_bfloat16* w, uint32_t n, const Epilogue& epilogue, const Norm& norm) {
  constexpr uint32_t V = 2 * kCols, kLanesPerValue = 32 / V;
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll 1
  for (uint32_t base = warp; base < n; base += kWarps * kCols) {
    float v[V];
#pragma unroll
    for (uint32_t i = 0; i < V; ++i)
      v[i] = 0.f;
#pragma unroll 1
    for (uint32_t i = lane * 8; i < k; i += 256) {
      const Act8 x0 = load_act<kNormed>(x, i, norm, 0), x1 = load_act<kNormed>(x + k, i, norm, 1);
#pragma unroll
      for (uint32_t c = 0; c < kCols; ++c) {
        const uint32_t t = base + c * kWarps;
        if (t < n) {
          const uint4 packed = *reinterpret_cast<const uint4*>(w + t * k + i);
          v[2 * c] += dot8(packed, x0);
          v[2 * c + 1] += dot8(packed, x1);
        }
      }
    }
    const float sum = sum_scattered(v);
    const uint32_t value = lane / kLanesPerValue, t = base + (value / 2) * kWarps;
    if (lane % kLanesPerValue == 0 && t < n) epilogue.write(t, value % 2, sum);
  }
}

// The product with the fewest columns per warp that covers n in one pass (2, 8 or 16; more passes beyond 128 columns
// per CTA): no lane waits on another's empty columns. Every choice sums each value bit for bit alike (the same lane
// partials, warp_sum's pairs), so the choice is timing only.
// Out of line: one copy of the product's code serves every call site (the kernel's text, not its data, is what the
// slot chain waits on).
template <bool kNormed = false>
__device__ __noinline__ void
gemv2(const float* x, uint32_t k, const __nv_bfloat16* w, uint32_t n, Epilogue epilogue, Norm norm = {}) {
  if (n <= 2 * kWarps) {
    product<kNormed, 2>(x, k, w, n, epilogue, norm);
  } else if (n <= 8 * kWarps) {
    product<kNormed, 8>(x, k, w, n, epilogue, norm);
  } else {
    product<kNormed, 16>(x, k, w, n, epilogue, norm);
  }
}

// x[r][:] = norm(src[r][:]) * weight for the first `rows` (1 or 2) rows, rounded to BF16 when asked; with `copy`,
// src is also copied there. Every thread takes elements of both rows: two barriers instead of two warps walking
// a row each.
__device__ __noinline__ void rms_norm(
    const float* src,
    float* copy,
    const __nv_bfloat16* weight,
    float eps,
    uint32_t width,
    uint32_t rows,
    float* x,
    bool round) {
  __shared__ float partial[kWarps][2];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float sum[2] = {0.f, 0.f};
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < rows * width; e += kThreads) {
    const float v = src[e];
    if (copy != nullptr) copy[e] = v;
    sum[e >= width] += v * v;
  }
  sum[0] = warp_sum(sum[0]);
  sum[1] = warp_sum(sum[1]);
  if (lane == 0) partial[warp][0] = sum[0], partial[warp][1] = sum[1];
  __syncthreads();
  float total[2] = {0.f, 0.f};
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w)
    total[0] += partial[w][0], total[1] += partial[w][1];
  const float inv_width = __frcp_rn(static_cast<float>(width));
  const float inv[2] = {rsqrtf(total[0] * inv_width + eps), rsqrtf(total[1] * inv_width + eps)};
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < rows * width; e += kThreads) {
    const uint32_t r = e >= width, c = e - r * width;
    const float v = src[e] * inv[r] * __bfloat162float(weight[c]);
    x[e] = round ? round_bf16(v) : v;
  }
  __syncthreads();
}

// rms_norm's factors 1 / rms of both rows of src ([2][width]) without writing the normalized rows: the same
// per-thread sums, warp reductions and warp order, so the same factors bit for bit; the product applies them on
// its load (Norm). With `copy`, src is also copied there. Callers pass a CTA barrier (the one after the product)
// before the next call, which rewrites `partial`.
__device__ __noinline__ float2 norm_factors(const float* src, float* copy, float eps, uint32_t width) {
  __shared__ float partial[kWarps][2];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float sum[2] = {0.f, 0.f};
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < 2 * width; e += kThreads) {
    const float v = src[e];
    if (copy != nullptr) copy[e] = v;
    sum[e >= width] += v * v;
  }
  sum[0] = warp_sum(sum[0]);
  sum[1] = warp_sum(sum[1]);
  if (lane == 0) partial[warp][0] = sum[0], partial[warp][1] = sum[1];
  __syncthreads();
  float total[2] = {0.f, 0.f};
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w)
    total[0] += partial[w][0], total[1] += partial[w][1];
  const float inv_width = __frcp_rn(static_cast<float>(width));
  return make_float2(rsqrtf(total[0] * inv_width + eps), rsqrtf(total[1] * inv_width + eps));
}

// One all-to-all publish into double-buffered exchange buffers: peers write with
// st.async and each CTA waits on its own mbarrier for the bytes it expects.
// Buffers and barriers are held as scalars and chosen with selects: an array
// indexed by a runtime value would put the whole object in local memory.
struct Exchange {
  float* buffer0;
  float* buffer1;
  uint64_t* barrier0;
  uint64_t* barrier1;
  uint32_t uses = 0, parity = 0;
  uint64_t* barrier = nullptr;  // the current exchange's

  // The next buffer; every CTA begins the same exchanges in the same order.
  SGL_DEVICE float* begin() {
    const bool odd = uses % 2;
    parity = (uses / 2) % 2;
    ++uses;
    barrier = odd ? barrier1 : barrier0;
    return odd ? buffer1 : buffer0;
  }

  // value into `at` (an address in this CTA's buffer) of CTA `peer`.
  SGL_DEVICE void put(float* at, uint32_t peer, float value) const {
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ptx::mapa_shared(at, peer)),
        "r"(__float_as_uint(value)),
        "r"(ptx::mapa_shared(barrier, peer))
        : "memory");
  }

  // Four values into `at` (16-byte aligned) of CTA `peer`.
  SGL_DEVICE void put4(float* at, uint32_t peer, float4 v) const {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
                     ptx::mapa_shared(at, peer)),
                 "r"(__float_as_uint(v.x)),
                 "r"(__float_as_uint(v.y)),
                 "r"(__float_as_uint(v.z)),
                 "r"(__float_as_uint(v.w)),
                 "r"(ptx::mapa_shared(barrier, peer))
                 : "memory");
  }

  // Both streams' n results of this CTA (stage[s * n + c]) into dst[s * stride + c0 + c] of every CTA: 16-byte
  // pushes when the slice is 16-byte aligned (n and c0 multiples of 4), single floats otherwise.
  __device__ __forceinline__ void
  put_rows(const float* stage, float* dst, uint32_t stride, uint32_t c0, uint32_t n, uint32_t ctas) const {
    // Each thread takes one item (row s, quad or float q) and a share of the peers: one division per call, none
    // per push.
    const bool quad = n % 4 == 0 && c0 % 4 == 0 && stride % 4 == 0;
    const uint32_t per_row = quad ? n / 4 : n, items = 2 * per_row;
    if (items == 0) return;
    const uint32_t groups = items >= kThreads ? 1 : kThreads / items;
    if (threadIdx.x >= groups * items) return;
    for (uint32_t r = threadIdx.x % items; r < items; r += kThreads) {
      const uint32_t s = r >= per_row, q = r - s * per_row;
      for (uint32_t peer = threadIdx.x / items; peer < ctas; peer += groups) {
        if (quad) {
          put4(dst + s * stride + c0 + 4 * q, peer, reinterpret_cast<const float4*>(stage + s * n)[q]);
        } else {
          put(dst + s * stride + c0 + q, peer, stage[s * n + q]);
        }
      }
    }
  }

  // n contiguous floats of src into dst of every CTA: 16-byte pushes when both are 16-byte aligned and n % 4 == 0.
  __device__ __forceinline__ void put_span(const float* src, float* dst, uint32_t n, uint32_t ctas) const {
    const bool quad =
        n % 4 == 0 && reinterpret_cast<uintptr_t>(dst) % 16 == 0 && reinterpret_cast<uintptr_t>(src) % 16 == 0;
    const uint32_t items = quad ? n / 4 : n;
    if (items == 0) return;
    const uint32_t groups = items >= kThreads ? 1 : kThreads / items;
    if (threadIdx.x >= groups * items) return;
    for (uint32_t q = threadIdx.x % items; q < items; q += kThreads) {
      for (uint32_t peer = threadIdx.x / items; peer < ctas; peer += groups) {
        if (quad) {
          put4(dst + 4 * q, peer, reinterpret_cast<const float4*>(src)[q]);
        } else {
          put(dst + q, peer, src[q]);
        }
      }
    }
  }

  // Wait until this CTA's buffer holds all `bytes` the cluster sends it. A CTA
  // pushes exchange e + 1 only after its wait on e, and a producer reaches e + 2
  // (the same buffer) only after every CTA's e + 1 bytes, so no byte of a
  // buffer's next phase can arrive before its current phase completes.
  SGL_DEVICE void wait(uint32_t bytes) const {
    if (threadIdx.x == 0) ptx::mbar_arrive_expect_tx(barrier, bytes);
    ptx::mbar_wait_parity_cluster(barrier, parity);
  }

  // The same, with `idle` run by thread 0 while the peers' bytes are in flight (after its own pushes).
  template <class Idle>
  SGL_DEVICE void wait(uint32_t bytes, Idle&& idle) const {
    if (threadIdx.x == 0) {
      ptx::mbar_arrive_expect_tx(barrier, bytes);
      idle();
    }
    ptx::mbar_wait_parity_cluster(barrier, parity);
  }
};

// One product kind's weight slice for this CTA: rows [c0, c1) of the kind's matrix; for gate/up a second copy of
// the same rows' up half lands right after the gates.
struct Slice {
  const __nv_bfloat16* src;           // slot 0, layer 0
  int64_t layer_stride, slot_stride;  // elements
  uint32_t bytes;
  uint32_t second_src, second_dst;  // elements; 0 = one copy
};

// The weight slices of the products, copied into shared memory two products ahead:
// product g of the launch (slot, layer, kind in order) goes to buffer g % 2. Thread 0
// issues the copies and walks (slot, layer, kind) forward; the table is built once.
struct WeightStream {
  const Slice* table;      // [kProducts], shared memory
  __nv_bfloat16* buffer0;  // even products
  __nv_bfloat16* buffer1;  // odd products
  uint64_t* barrier;       // [2]: even, odd
  uint32_t layers;
  uint32_t next = 0, next_kind = 0, next_layer = 0, next_slot = 0;  // thread 0's position

  SGL_DEVICE static void build(Slice* table, const Params& p, uint32_t ctas, uint32_t rank, uint32_t head_dim) {
    const uint32_t W = p.width, hidden = 4 * W, S = p.slots;
    const uint32_t heads = W / head_dim, units = heads * (ctas / heads > 1 ? ctas / heads : 1);
    uint32_t c0, c1;
    split(3 * W, ctas, rank, c0, c1);
    table[0] = {
        p.qkv + static_cast<int64_t>(c0) * W, static_cast<int64_t>(S) * 3 * W * W, 3 * W * W, (c1 - c0) * W * 2, 0, 0};
    split(W, ctas, rank, c0, c1);
    table[1] = {p.self_out + static_cast<int64_t>(c0) * W, static_cast<int64_t>(W) * W, 0, (c1 - c0) * W * 2, 0, 0};
    // Cross q: the rows of this CTA's window unit's head (it computes its own head's query; no exchange).
    const uint32_t head = rank % heads, q_rows = rank < units ? head_dim : 0;
    table[2] = {
        p.cross_q + static_cast<int64_t>(head) * head_dim * W,
        static_cast<int64_t>(S) * W * W,
        W * W,
        q_rows * W * 2,
        0,
        0};
    table[3] = {p.cross_out + static_cast<int64_t>(c0) * W, static_cast<int64_t>(W) * W, 0, (c1 - c0) * W * 2, 0, 0};
    table[5] = {
        p.down + static_cast<int64_t>(c0) * hidden, static_cast<int64_t>(W) * hidden, 0, (c1 - c0) * hidden * 2, 0, 0};
    split(hidden, ctas, rank, c0, c1);
    table[4] = {
        p.gate_up + static_cast<int64_t>(c0) * W,
        static_cast<int64_t>(2) * hidden * W,
        0,
        (c1 - c0) * W * 2,
        hidden * W,
        (c1 - c0) * W};
  }

  // Issue the next product's copies (thread 0).
  SGL_DEVICE void issue() {
    const Slice& s = table[next_kind];
    __nv_bfloat16* dst = next % 2 ? buffer1 : buffer0;
    uint64_t* bar = barrier + next % 2;
    const __nv_bfloat16* src = s.src + next_layer * s.layer_stride + next_slot * s.slot_stride;
    ptx::mbar_arrive_expect_tx(bar, s.second_dst ? 2 * s.bytes : s.bytes);
    if (s.bytes) {
      ptx::cp_async_bulk_g2s(dst, src, s.bytes, bar);
      if (s.second_dst) ptx::cp_async_bulk_g2s(dst + s.second_dst, src + s.second_src, s.bytes, bar);
    }
    ++next;
    if (++next_kind == kProducts) {
      next_kind = 0;
      if (++next_layer == layers) next_layer = 0, ++next_slot;
    }
  }

  // Thread 0, after the barrier that follows product g (every thread has finished reading its buffer): the copy
  // of product g + 2 into that buffer. Called while thread 0 waits for the exchange after the product, so the
  // issue (the table read, the proxy fence, the bulk copies) is off the slot's chain.
  SGL_DEVICE void ahead(uint32_t total) {
    if (next < total) {
      ptx::fence_proxy_async_shared();
      issue();
    }
  }

  // Product g's slice, once it has landed.
  SGL_DEVICE const __nv_bfloat16* acquire(uint32_t g) const {
    ptx::mbar_wait_parity(barrier + g % 2, (g / 2) % 2);
    return g % 2 ? buffer1 : buffer0;
  }
};

// Shared-memory layout, in bytes; host and device compute it the same way.
template <uint32_t kHeadDim>
struct Layout {
  uint32_t stream, x, stage, xch[2], history, weights[2], state, ids, scores;
  uint32_t ctx_k, ctx_v, ctx_valid, norms, hq, noise, total;
  uint32_t unit_rows;

  // Where the cross query sits in `stage` (floats): after the unit's scores and partials, 16-byte aligned.
  SGL_DEVICE_HOST static uint32_t head_q_offset(uint32_t unit_rows) {
    return (2 * unit_rows + 2 * (kHeadDim + 2) + 3) / 4 * 4;
  }

  SGL_DEVICE_HOST static uint32_t align16(uint32_t bytes) {
    return (bytes + 15) / 16 * 16;
  }

  SGL_DEVICE_HOST Layout(const Params& p, uint32_t ctas) {
    const uint32_t W = p.width, hidden = 4 * W, heads = W / kHeadDim;
    const uint32_t chunks = ctas / heads > 1 ? ctas / heads : 1, units = heads * chunks;
    const auto per = [&](uint32_t n) { return (n + ctas - 1) / ctas; };
    unit_rows = (p.window + chunks - 1) / chunks;
    uint32_t stage_floats = 6 * per(hidden);
    stage_floats = umax(stage_floats, 2 * per(3 * W));
    stage_floats = umax(stage_floats, 5 * kWarps);
    stage_floats = umax(stage_floats, per(p.emb_dim));
    stage_floats = umax(stage_floats, head_q_offset(unit_rows) + 2 * kHeadDim);
    uint32_t xch_floats = umax(2 * hidden, 2 * 3 * W);
    xch_floats = umax(xch_floats, p.emb_dim);
    xch_floats = umax(xch_floats, units * 2 * (kHeadDim + 2));
    xch_floats = umax(xch_floats, ctas * 4);
    // Weight buffers: even products (qkv, cross q, gate/up) and odd ones (self out, cross out, down).
    const uint32_t even = umax(umax(per(3 * W) * W, kHeadDim * W), 2 * per(hidden) * W) * 2;
    const uint32_t odd = umax(per(W) * W, per(W) * hidden) * 2;
    uint32_t at = 0;
    const auto take = [&](uint32_t bytes) {
      const uint32_t offset = at;
      at += align16(bytes);
      return offset;
    };
    stream = take(2 * W * 4);
    x = take(2 * hidden * 4);
    stage = take(stage_floats * 4);
    xch[0] = take(xch_floats * 4);
    xch[1] = take(xch_floats * 4);
    history = take(p.layers * heads * p.slots * 2 * kHeadDim * 2);
    weights[0] = take(even);
    weights[1] = take(odd);
    state = take(per(p.emb_dim) * W * 2);
    ids = take(per(p.pool) * 8);
    scores = take(per(p.pool) * 4);
    ctx_k = take(p.layers * kHeadDim * unit_rows * 4);
    ctx_v = take(p.layers * unit_rows * kHeadDim * 2);
    ctx_valid = take(unit_rows * 4);
    norms = take((3 * p.layers + 1) * W * 2);
    hq = take(p.slots * W * 2);
    noise = take((p.slots - p.unary_slots) * per(p.pool) * 4);
    total = at;
  }
};

template <uint32_t kHeadDim>
__global__ __launch_bounds__(kThreads, 1) void rollout_kernel(const __grid_constant__ Params p) {
  static_assert(kHeadDim % 8 == 0, "head rows are read as 16-byte vectors");
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ __align__(8) uint64_t barriers[5];  // exchange x 2, weights x 2, state
  const cg::cluster_group cluster = cg::this_cluster();
  const uint32_t ctas = cluster.num_blocks(), rank = cluster.block_rank();
  const uint32_t b = blockIdx.y;
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t W = p.width, hidden = 4 * W, heads = W / kHeadDim, half = kHeadDim / 2;
  const uint32_t S = p.slots, K = p.pool, E = p.emb_dim, L = p.layers;
  const uint32_t chunks = max(1u, ctas / heads), units = heads * chunks;
  const Layout<kHeadDim> at(p, ctas);
  float* const stream = reinterpret_cast<float*>(smem + at.stream);  // [2][W], BF16 values
  float* const x = reinterpret_cast<float*>(smem + at.x);            // [2][<= 4W], the next product's input
  float* const stage = reinterpret_cast<float*>(smem + at.stage);    // this CTA's results before a publish
  __nv_bfloat16* const history = reinterpret_cast<__nv_bfloat16*>(smem + at.history);  // [L][heads][S][2 hd]
  const __nv_bfloat16* const state_w = reinterpret_cast<const __nv_bfloat16*>(smem + at.state);
  int64_t* const ids = reinterpret_cast<int64_t*>(smem + at.ids);  // this CTA's candidate ids
  float* const scores = reinterpret_cast<float*>(smem + at.scores);
  // This CTA's window unit: rotated keys dims-major [L][hd][row] (FP32, rotated once per launch), values
  // [L][row][hd] (BF16), validity [row].
  float* const ctx_k = reinterpret_cast<float*>(smem + at.ctx_k);
  __nv_bfloat16* const ctx_v = reinterpret_cast<__nv_bfloat16*>(smem + at.ctx_v);
  float* const ctx_valid = reinterpret_cast<float*>(smem + at.ctx_valid);
  // [L][3][W] then the output norm; this request's draft hidden rows [S][W]; its noise for this CTA's candidates.
  __nv_bfloat16* const norm_w = reinterpret_cast<__nv_bfloat16*>(smem + at.norms);
  __nv_bfloat16* const hq_rows = reinterpret_cast<__nv_bfloat16*>(smem + at.hq);
  float* const noise_s = reinterpret_cast<float*>(smem + at.noise);

  Exchange xc{
      reinterpret_cast<float*>(smem + at.xch[0]), reinterpret_cast<float*>(smem + at.xch[1]), barriers, barriers + 1};
  __shared__ Slice slices[kProducts];
  WeightStream ws{
      slices,
      reinterpret_cast<__nv_bfloat16*>(smem + at.weights[0]),
      reinterpret_cast<__nv_bfloat16*>(smem + at.weights[1]),
      barriers + 2,
      L};
  const uint32_t products = S * L * kProducts;
  uint32_t e0, e1, k0, k1;
  split(E, ctas, rank, e0, e1);
  split(K, ctas, rank, k0, k1);

  if (threadIdx.x == 0) {
    for (uint32_t i = 0; i < 5; ++i)
      ptx::mbar_init(barriers + i, 1);
    ptx::fence_barrier_init();
    // Launch-wide loads: the slice table and the first two products' slices, and the state projection's rows.
    WeightStream::build(slices, p, ctas, rank, kHeadDim);
    ws.issue();
    ws.issue();  // a corrector block has six products
    ptx::mbar_arrive_expect_tx(barriers + 4, (e1 - e0) * W * 2);
    for (uint32_t e = e0; e < e1; ++e) {
      ptx::cp_async_bulk_g2s(
          smem + at.state + (e - e0) * W * 2, p.state_proj + e * p.state_stride, W * 2, barriers + 4);
    }
  }
  // The norm weights, the draft hidden rows, and this CTA's window unit (keys and values of every layer, validity,
  // rotation). The pool's inputs (candidate ids, unary picks and scores) and the noise are read after slot 0's blocks.
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < 3 * L * W; e += kThreads)
    norm_w[e] = p.norms[e];
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < W; e += kThreads)
    norm_w[3 * L * W + e] = p.output_norm[e];
#pragma unroll 1
  for (uint32_t e = threadIdx.x; e < S * W; e += kThreads)
    hq_rows[e] = p.hidden_query[static_cast<int64_t>(b) * S * W + e];
  {
    const int64_t row_stride = static_cast<int64_t>(L) * 2 * W;
    const uint32_t vecs = kHeadDim / 8;  // 16-byte vectors per head row
    // One unit per CTA at most (the launcher checks a cluster has a CTA per head): unit = rank.
    if (rank < units) {
      const uint32_t unit = rank, h = unit % heads, chunk = unit / heads;
      uint32_t r0, r1;
      split(p.window, chunks, chunk, r0, r1);
      const uint32_t rows = r1 - r0;
      // Values as they are; keys rotated here (the reference's FP32 rotation of each window row) and stored
      // dims-major, so a lane per row reads consecutive words.
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < L * rows * vecs; e += kThreads) {
        const uint32_t v = e % vecs, r = (e / vecs) % rows, j = e / vecs / rows;
        const __nv_bfloat16* src = p.context_kv + (static_cast<int64_t>(b) * p.window + r0 + r) * row_stride +
                                   j * 2 * W + W + h * kHeadDim + v * 8;
        reinterpret_cast<uint4*>(ctx_v + (j * at.unit_rows + r) * kHeadDim)[v] = *reinterpret_cast<const uint4*>(src);
      }
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < L * rows * half; e += kThreads) {
        const uint32_t d = e % half, r = (e / half) % rows, j = e / half / rows;
        const __nv_bfloat16* key =
            p.context_kv + (static_cast<int64_t>(b) * p.window + r0 + r) * row_stride + j * 2 * W + h * kHeadDim;
        const float kl = __bfloat162float(key[d]), kr = __bfloat162float(key[half + d]);
        const float cs = p.context_cos[(r0 + r) * half + d], sn = p.context_sin[(r0 + r) * half + d];
        float* k_dims = ctx_k + j * kHeadDim * at.unit_rows;
        k_dims[d * at.unit_rows + r] = kl * cs - kr * sn;
        k_dims[(half + d) * at.unit_rows + r] = kr * cs + kl * sn;
      }
#pragma unroll 1
      for (uint32_t r = threadIdx.x; r < rows; r += kThreads) {
        ctx_valid[r] = p.context_valid[static_cast<int64_t>(b) * p.window + r0 + r] != 0 ? 1.f : 0.f;
      }
    }
  }
  // Peers' shared memory and barriers can be written once every CTA of the cluster runs.
  cluster.sync();

  uint32_t g = 0;  // the next product
  int64_t previous = p.anchors[b];
  for (uint32_t i = 0; i < S; ++i) {
    // The slot's two streams: the previous pick's token row, plus the draft hidden.
    {
      const __nv_bfloat16* token = p.token_table + previous * W;
      const __nv_bfloat16* hq = hq_rows + i * W;
#pragma unroll 1
      for (uint32_t c = threadIdx.x; c < W; c += kThreads) {
        const float t = __bfloat162float(token[c]);
        stream[c] = t;
        stream[W + c] = round_bf16(t + __bfloat162float(hq[c]));
      }
      __syncthreads();
    }
    // Where the slot's streams are: `stream` at the slot's start, then the exchange buffer of the last down
    // product (the next norm copies them into `stream` for the residuals).
    const float* streams = stream;

    for (uint32_t j = 0; j < L; ++j) {
      const __nv_bfloat16* norms = norm_w + j * 3 * W;
      __nv_bfloat16* const past = history + j * heads * S * 2 * kHeadDim;
      uint32_t c0, c1;

      // Self-attention: q / k / v for both streams.
      float2 factor = norm_factors(streams, streams == stream ? nullptr : stream, p.eps, W);
      split(3 * W, ctas, rank, c0, c1);
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2<true>(
            streams, W, w, c1 - c0, Epilogue{stage, c1 - c0, nullptr, 0, nullptr}, Norm{norms, {factor.x, factor.y}});
      }
      float* xch = xc.begin();
      __syncthreads();
      {
        xc.put_rows(stage, xch, 3 * W, c0, c1 - c0, ctas);
        xc.wait(2 * 3 * W * 4, [&] { ws.ahead(products); });
      }
      // Record this slot's key and value (token stream) and attend, per (head, stream).
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < heads * 2 * kHeadDim; e += kThreads) {
        const uint32_t h = e / (2 * kHeadDim), d = e - h * 2 * kHeadDim;
        past[(h * S + i) * 2 * kHeadDim + d] = __float2bfloat16_rn(xch[W + h * 2 * kHeadDim + d]);
      }
      __syncthreads();
#pragma unroll 1
      for (uint32_t pair = warp; pair < heads * 2; pair += kWarps) {
        const uint32_t h = pair / 2, s = pair % 2;
        const float* query = xch + s * 3 * W + h * kHeadDim;
        const __nv_bfloat16* rows = past + h * S * 2 * kHeadDim;
        // Lanes over the slots so far (32 at a time): each lane scores its slot's key, then an online softmax
        // over the chunks and the values accumulated per dimension.
        float top = kMasked, total = 0.f, acc[(kHeadDim + 31) / 32] = {};
#pragma unroll 1
        for (uint32_t t0 = 0; t0 <= i; t0 += 32) {
          const uint32_t t = t0 + lane;
          float score = kMasked;
          if (t <= i) {
            const __nv_bfloat16* key = rows + t * 2 * kHeadDim;
            float dot = 0.f;
#pragma unroll
            for (uint32_t d = 0; d < kHeadDim; d += 8)
              dot += dot8(*reinterpret_cast<const uint4*>(key + d), Act8(query + d));
            score = dot;
          }
          const float new_top = fmaxf(top, warp_max(score));
          const float carry = __expf(top - new_top);
          const float weight = t <= i ? __expf(score - new_top) : 0.f;
          total = total * carry + warp_sum(weight);
#pragma unroll
          for (uint32_t u = 0; u < (kHeadDim + 31) / 32; ++u)
            acc[u] *= carry;
          const uint32_t last = min(32u, i + 1 - t0);
#pragma unroll 1
          for (uint32_t m = 0; m < last; ++m) {
            const float w = __shfl_sync(0xffffffffu, weight, m);
#pragma unroll
            for (uint32_t u = 0; u < (kHeadDim + 31) / 32; ++u) {
              const uint32_t d = lane + 32 * u;
              if (d < kHeadDim) acc[u] += w * __bfloat162float(rows[(t0 + m) * 2 * kHeadDim + kHeadDim + d]);
            }
          }
          top = new_top;
        }
#pragma unroll
        for (uint32_t u = 0; u < (kHeadDim + 31) / 32; ++u) {
          const uint32_t d = lane + 32 * u;
          if (d < kHeadDim) x[s * W + h * kHeadDim + d] = round_bf16(__fdividef(acc[u], total));
        }
      }
      __syncthreads();
      // Output projection plus the residual.
      split(W, ctas, rank, c0, c1);
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2(x, W, w, c1 - c0, Epilogue{stage, c1 - c0, stream + c0, W, nullptr});
      }
      xch = xc.begin();
      __syncthreads();
      {
        xc.put_rows(stage, xch, W, c0, c1 - c0, ctas);
        xc.wait(2 * W * 4, [&] { ws.ahead(products); });
      }
      // Cross-attention: the query (the norm also copies the new streams out of the exchange buffer).
      // A CTA computes the query of its own window unit's head only ([2][head_dim]), so no exchange.
      factor = norm_factors(xch, stream, p.eps, W);
      float* const head_q = stage + Layout<kHeadDim>::head_q_offset(at.unit_rows);
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2<true>(
            xch,
            W,
            w,
            rank < units ? kHeadDim : 0,
            Epilogue{head_q, kHeadDim, nullptr, 0, nullptr},
            Norm{norms + W, {factor.x, factor.y}});
      }
      __syncthreads();
      // This CTA's (head, window chunk) unit: scores with a thread per (stream, row) (the query in registers), the
      // softmax statistics with a warp per stream, the weighted values with a thread pair per (stream, two
      // dimensions) (each thread two of the four row-phase sums). Every sum keeps its order: the same values bit for
      // bit as a thread per row / per dimension.
      float* const partial_out = xc.begin();  // [units][2][kHeadDim + 2]: acc, max, total
      if (rank < units) {
        const uint32_t unit = rank, chunk = unit / heads;  // the head is this CTA's query (head_q)
        uint32_t r0, r1;
        split(p.window, chunks, chunk, r0, r1);
        const uint32_t R = r1 - r0;
        const float* k_dims = ctx_k + j * kHeadDim * at.unit_rows;
        const __nv_bfloat16* v_rows = ctx_v + j * at.unit_rows * kHeadDim;
        const float* valid = ctx_valid;
        float* const weight = stage;                        // [2][R]: scores, then exp(score - max) or 0
        float* const unit_part = stage + 2 * at.unit_rows;  // [2][kHeadDim + 2]
#pragma unroll 1
        for (uint32_t e = threadIdx.x; e < 2 * R; e += kThreads) {
          const uint32_t s = e >= R, r = e - s * R;
          float q[kHeadDim];
#pragma unroll
          for (uint32_t d = 0; d < kHeadDim; d += 4) {
            const float4 v = reinterpret_cast<const float4*>(head_q + s * kHeadDim)[d / 4];
            q[d] = v.x, q[d + 1] = v.y, q[d + 2] = v.z, q[d + 3] = v.w;
          }
          float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (uint32_t d = 0; d < kHeadDim; ++d)
            a[d % 4] += q[d] * k_dims[d * at.unit_rows + r];
          weight[s * at.unit_rows + r] = valid[r] != 0.f ? (a[0] + a[1]) + (a[2] + a[3]) : -INFINITY;
        }
        __syncthreads();
        if (warp < 2) {
          const uint32_t s = warp;
          float m = kMasked;
#pragma unroll 1
          for (uint32_t r = lane; r < R; r += 32)
            m = fmaxf(m, weight[s * at.unit_rows + r]);
          m = warp_max(m);
          float total = 0.f;
#pragma unroll 1
          for (uint32_t r = lane; r < R; r += 32) {
            const float sc = weight[s * at.unit_rows + r];
            const float wgt = sc == -INFINITY ? 0.f : __expf(sc - m);
            weight[s * at.unit_rows + r] = wgt;
            total += wgt;
          }
          total = warp_sum(total);
          if (lane == 0)
            unit_part[s * (kHeadDim + 2) + kHeadDim] = m, unit_part[s * (kHeadDim + 2) + kHeadDim + 1] = total;
        }
        __syncthreads();
        static_assert(2 * kHeadDim % 32 == 0, "thread pairs fill whole warps");
#pragma unroll 1
        for (uint32_t e = threadIdx.x; e < 2 * kHeadDim; e += kThreads) {
          // e = (s * kHeadDim / 2 + pair) * 2 + phase: dimensions 2 pair, 2 pair + 1; rows r % 4 in {2 phase, 2 phase +
          // 1}.
          const uint32_t phase = e % 2, s = e / kHeadDim, d = 2 * (e / 2 % (kHeadDim / 2));
          const float* w_s = weight + s * at.unit_rows;
          float lo[2] = {0.f, 0.f}, hi[2] = {0.f, 0.f};  // [dimension]: rows 2 phase (mod 4), 2 phase + 1
#pragma unroll 2
          for (uint32_t r = 2 * phase; r < R; r += 4) {
            const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_rows + r * kHeadDim + d));
            const float w0 = w_s[r];
            lo[0] += w0 * v0.x, lo[1] += w0 * v0.y;
            if (r + 1 < R) {
              const float2 v1 =
                  __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_rows + (r + 1) * kHeadDim + d));
              const float w1 = w_s[r + 1];
              hi[0] += w1 * v1.x, hi[1] += w1 * v1.y;
            }
          }
          // (a[0] + a[1]) + (a[2] + a[3]): this phase's pair sum, then the even phase adds the odd one's.
          const float mine[2] = {lo[0] + hi[0], lo[1] + hi[1]};
          const float other[2] = {__shfl_xor_sync(0xffffffffu, mine[0], 1), __shfl_xor_sync(0xffffffffu, mine[1], 1)};
          if (phase == 0) {
            unit_part[s * (kHeadDim + 2) + d] = mine[0] + other[0];
            unit_part[s * (kHeadDim + 2) + d + 1] = mine[1] + other[1];
          }
        }
        __syncthreads();
        xc.put_span(unit_part, partial_out + unit * 2 * (kHeadDim + 2), 2 * (kHeadDim + 2), ctas);
        __syncthreads();
      }
      xc.wait(units * 2 * (kHeadDim + 2) * 4, [&] { ws.ahead(products); });
      // Every CTA combines the chunks of every head.
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < 2 * W; e += kThreads) {
        const uint32_t s = e >= W, c = e - s * W, h = c / kHeadDim, d = c - h * kHeadDim;
        float m = kMasked;
#pragma unroll 1
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
          m = fmaxf(m, partial_out[((chunk * heads + h) * 2 + s) * (kHeadDim + 2) + kHeadDim]);
        }
        float sum = 0.f, total = 0.f;
#pragma unroll 1
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
          const float* part = partial_out + ((chunk * heads + h) * 2 + s) * (kHeadDim + 2);
          const float scale = __expf(part[kHeadDim] - m);
          sum += part[d] * scale;
          total += part[kHeadDim + 1] * scale;
        }
        // A request with no valid window row attends to nothing.
        x[e] = round_bf16(total > 0.f ? __fdividef(sum, total) : 0.f);
      }
      __syncthreads();
      // Output projection plus the residual.
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2(x, W, w, c1 - c0, Epilogue{stage, c1 - c0, stream + c0, W, nullptr});
      }
      xch = xc.begin();
      __syncthreads();
      {
        xc.put_rows(stage, xch, W, c0, c1 - c0, ctas);
        xc.wait(2 * W * 4, [&] { ws.ahead(products); });
      }
      // MLP: this CTA's hidden units, gate and up, then SiLU(gate) * up (the norm also copies the streams).
      factor = norm_factors(xch, stream, p.eps, W);
      uint32_t u0, u1;
      split(hidden, ctas, rank, u0, u1);
      const uint32_t nu = u1 - u0;
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2<true>(
            xch, W, w, 2 * nu, Epilogue{stage, 2 * nu, nullptr, 0, nullptr}, Norm{norms + 2 * W, {factor.x, factor.y}});
      }
      __syncthreads();
      xch = xc.begin();
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < 2 * nu; e += kThreads) {
        const uint32_t s = e >= nu, t = e - s * nu;
        const float gate = stage[s * 2 * nu + t], up = stage[s * 2 * nu + nu + t];
        stage[4 * nu + e] = round_bf16(__fdividef(gate, 1.f + __expf(-gate)) * up);
      }
      __syncthreads();
      xc.put_rows(stage + 4 * nu, xch, hidden, u0, nu, ctas);
      xc.wait(2 * hidden * 4, [&] { ws.ahead(products); });
      // The down product reads the activations where they landed (the next exchange takes the other buffer, and
      // this one is written again only after every CTA's down push).
      {
        const __nv_bfloat16* w = ws.acquire(g++);
        gemv2(xch, hidden, w, c1 - c0, Epilogue{stage, c1 - c0, stream + c0, W, nullptr});
      }
      xch = xc.begin();
      __syncthreads();
      {
        xc.put_rows(stage, xch, W, c0, c1 - c0, ctas);
        xc.wait(2 * W * 4, [&] { ws.ahead(products); });
      }
      // The new streams stay in this buffer: it is written again two exchanges on, after every CTA's next norm
      // (the next layer's, or the head's) has read it.
      streams = xch;
    }

    if (i == 0) {
      // From here on the pool head's outputs are read. A launch that overlaps the pool head (PDL, see run) ran the
      // prologue and slot 0's blocks meanwhile; griddepcontrol.wait (a no-op otherwise) waits for its completion.
      device::PDLWaitPrimary<true>();
#pragma unroll 1
      for (uint32_t k = k0 + threadIdx.x; k < k1; k += kThreads)
        ids[k - k0] = p.candidate_ids[static_cast<int64_t>(b) * K + k];
#pragma unroll 1
      for (uint32_t e = threadIdx.x; e < (S - p.unary_slots) * (k1 - k0); e += kThreads) {
        const uint32_t slot = e / (k1 - k0), k = k0 + e % (k1 - k0);
        noise_s[slot * (k1 - k0) + k - k0] =
            p.noise[b * p.noise_stride[0] + slot * p.noise_stride[1] + k * p.noise_stride[2]];
      }
      __syncthreads();
    }
    if (i < p.unary_slots) {
      previous = p.unary_picks[b * p.unary_stride + i];
    } else {
      const uint32_t slot = i - p.unary_slots, corrected = S - p.unary_slots;
      // The head: correction = SiLU(hidden part + norm(state) @ state columns), FP32.
      rms_norm(streams + W, nullptr, norm_w + 3 * L * W, p.eps, W, 1, x, false);
#pragma unroll 1
      for (uint32_t c = threadIdx.x; c < W; c += kThreads)
        x[W + c] = 0.f;
      __syncthreads();
      if (i == p.unary_slots) ptx::mbar_wait_parity(barriers + 4, 0);  // the state rows, once
      const float* hidden_part = p.hidden_part + (static_cast<int64_t>(b) * S + i) * E;
      gemv2(x, W, state_w, e1 - e0, Epilogue{stage, 0, nullptr, 0, hidden_part + e0});
      float* xch = xc.begin();
      __syncthreads();
      xc.put_span(stage, xch + e0, e1 - e0, ctas);
      xc.wait(E * 4);
      const float* correction = xch;

      // This CTA's candidates: unary score + candidate row . correction, kRowBatch rows in flight per warp.
      const float* unary = p.unary_scores + (static_cast<int64_t>(b) * corrected + slot) * K;
#pragma unroll 1
      for (uint32_t base = warp; base < k1 - k0; base += kWarps * kRowBatch) {
        float acc[kRowBatch] = {};
        for (uint32_t e = lane * 8; e < E; e += 256) {
          const Act8 corr(correction + e);
          uint4 packed[kRowBatch];
#pragma unroll
          for (uint32_t r = 0; r < kRowBatch; ++r) {
            const uint32_t k = base + r * kWarps;
            if (k < k1 - k0) packed[r] = *reinterpret_cast<const uint4*>(p.candidate_table + ids[k] * E + e);
          }
#pragma unroll
          for (uint32_t r = 0; r < kRowBatch; ++r) {
            if (base + r * kWarps < k1 - k0) acc[r] += dot8(packed[r], corr);
          }
        }
        const float sum = sum_scattered(acc);
        const uint32_t k = base + (lane / 4) * kWarps;
        if (lane % 4 == 0 && k < k1 - k0) scores[k] = unary[k0 + k] + sum;
      }
      __syncthreads();
      // Local statistics: the greedy argmax, and max / sum of exp of scores / T.
      const float inv_t = __frcp_rn(p.temperatures[b]);
      float best = -INFINITY, top = -INFINITY;
      uint32_t best_idx = UINT32_MAX;
#pragma unroll 1
      for (uint32_t k = k0 + threadIdx.x; k < k1; k += kThreads) {
        better(best, best_idx, scores[k - k0], k);
        top = fmaxf(top, scores[k - k0] * inv_t);
      }
      warp_argmax(best, best_idx);
      top = warp_max(top);
      float* const red = stage;  // [kWarps][4], then [kWarps] sums
      if (lane == 0) red[warp * 4] = best, red[warp * 4 + 1] = __uint_as_float(best_idx), red[warp * 4 + 2] = top;
      __syncthreads();
      if (threadIdx.x == 0) {
#pragma unroll 1
        for (uint32_t w = 1; w < kWarps; ++w) {
          better(best, best_idx, red[w * 4], __float_as_uint(red[w * 4 + 1]));
          top = fmaxf(top, red[w * 4 + 2]);
        }
        red[0] = best, red[1] = __uint_as_float(best_idx), red[2] = top;
      }
      __syncthreads();
      top = red[2];
      float sum = 0.f;
#pragma unroll 1
      for (uint32_t k = k0 + threadIdx.x; k < k1; k += kThreads)
        sum += __expf(scores[k - k0] * inv_t - top);
      sum = warp_sum(sum);
      if (lane == 0) red[4 * kWarps + warp] = sum;
      __syncthreads();
      xch = xc.begin();  // [ctas][4]: best, best index, max, sum
      if (threadIdx.x < ctas) {
        float total = 0.f;
#pragma unroll 1
        for (uint32_t w = 0; w < kWarps; ++w)
          total += red[4 * kWarps + w];
        const float record[4] = {red[0], red[1], red[2], total};
        for (uint32_t v = 0; v < 4; ++v)
          xc.put(xch + rank * 4 + v, threadIdx.x, record[v]);
      }
      xc.wait(ctas * 4 * 4);
      best = -INFINITY, best_idx = UINT32_MAX, top = -INFINITY;
#pragma unroll 1
      for (uint32_t c = 0; c < ctas; ++c) {
        better(best, best_idx, xch[c * 4], __float_as_uint(xch[c * 4 + 1]));
        top = fmaxf(top, xch[c * 4 + 2]);
      }
      float total = 0.f;
#pragma unroll 1
      for (uint32_t c = 0; c < ctas; ++c) {
        if (xch[c * 4 + 3] > 0.f) total += xch[c * 4 + 3] * __expf(xch[c * 4 + 2] - top);
      }
      float* q = p.q + (static_cast<int64_t>(b) * corrected + slot) * K;
      uint32_t choice;
      if (p.greedy[b] != 0) {
        // A greedy row takes its argmax and carries the point mass there.
#pragma unroll 1
        for (uint32_t k = k0 + threadIdx.x; k < k1; k += kThreads)
          q[k] = k == best_idx ? 1.f : 0.f;
        choice = best_idx;
      } else {
        // Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
        const float* noise = noise_s + slot * (k1 - k0);
        const float inv_total = __frcp_rn(total);
        float race = -INFINITY;
        uint32_t race_idx = UINT32_MAX;
#pragma unroll 1
        for (uint32_t k = k0 + threadIdx.x; k < k1; k += kThreads) {
          const float qk = __expf(scores[k - k0] * inv_t - top) * inv_total;
          q[k] = qk;
          better(race, race_idx, __fdividef(qk, fmaxf(noise[k - k0], kTiny)), k);
        }
        warp_argmax(race, race_idx);
        __syncthreads();
        if (lane == 0) red[warp * 2] = race, red[warp * 2 + 1] = __uint_as_float(race_idx);
        __syncthreads();
        xch = xc.begin();  // [ctas][2]: race value, index
        if (threadIdx.x < ctas) {
          float v = red[0];
          uint32_t vi = __float_as_uint(red[1]);
#pragma unroll 1
          for (uint32_t w = 1; w < kWarps; ++w)
            better(v, vi, red[w * 2], __float_as_uint(red[w * 2 + 1]));
          xc.put(xch + rank * 2, threadIdx.x, v);
          xc.put(xch + rank * 2 + 1, threadIdx.x, __uint_as_float(vi));
        }
        xc.wait(ctas * 2 * 4);
        race = -INFINITY, race_idx = UINT32_MAX;
#pragma unroll 1
        for (uint32_t c = 0; c < ctas; ++c)
          better(race, race_idx, xch[c * 2], __float_as_uint(xch[c * 2 + 1]));
        choice = race_idx;
      }
      // A row whose scores are all NaN compares nothing greater and keeps the sentinel: the pool's first candidate
      // then (the reference returns some in-range index too; verify rejects a garbage draft).
      previous = p.candidate_ids[static_cast<int64_t>(b) * K + (choice < K ? choice : 0)];
    }
    if (rank == 0 && threadIdx.x == 0) p.tokens[static_cast<int64_t>(b) * S + i] = previous;
    __syncthreads();
  }
  // No CTA may exit while a peer can still write its shared memory.
  cluster.sync();
}

}  // namespace corrector_rollout

template <uint32_t kHeadDim>
struct CorrectorRolloutKernel {
  static void
  run(tvm::ffi::TensorView anchors,
      tvm::ffi::TensorView hidden_query,
      tvm::ffi::TensorView hidden_part,
      tvm::ffi::TensorView context_kv,
      tvm::ffi::TensorView context_valid,
      tvm::ffi::TensorView unary_picks,
      tvm::ffi::TensorView unary_scores,
      tvm::ffi::TensorView candidate_ids,
      tvm::ffi::TensorView noise,
      tvm::ffi::TensorView temperatures,
      tvm::ffi::TensorView greedy,
      tvm::ffi::TensorView token_table,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView self_out,
      tvm::ffi::TensorView cross_q,
      tvm::ffi::TensorView cross_out,
      tvm::ffi::TensorView gate_up,
      tvm::ffi::TensorView down,
      tvm::ffi::TensorView norms,
      tvm::ffi::TensorView output_norm,
      tvm::ffi::TensorView state_proj,
      tvm::ffi::TensorView candidate_table,
      tvm::ffi::TensorView context_cos,
      tvm::ffi::TensorView context_sin,
      tvm::ffi::TensorView tokens,
      tvm::ffi::TensorView q,
      float eps,
      bool overlap_previous) {
    using namespace host;
    using namespace corrector_rollout;
    SymbolicSize B{"batch"}, S{"slots"}, W{"width"}, E{"emb_dim"}, L{"layers"}, N{"window"}, K{"pool"};
    SymbolicSize SU{"unary_slots"}, SC{"corrected_slots"}, V{"vocab"}, W2{"2 * width"}, W3{"3 * width"};
    SymbolicSize W4{"4 * width"}, W8{"8 * width"}, HALF{"head_dim / 2"}, THREE{"3"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({B})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(anchors);
    TensorMatcher({B, S, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(hidden_query);
    TensorMatcher({B, S, E})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(hidden_part);
    TensorMatcher({B, N, L, W2})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(context_kv);
    TensorMatcher({B, N})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(context_valid);
    TensorMatcher({B, SU})  //
        .with_strides({-1, 1})
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(unary_picks);
    TensorMatcher({B, SC, K})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(unary_scores);
    TensorMatcher({B, K})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(candidate_ids);
    TensorMatcher({B, SC, K})  //
        .with_strides({-1, -1, -1})
        .with_dtype<float>()
        .with_device(device)
        .verify(noise);
    TensorMatcher({B})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(temperatures);
    TensorMatcher({B})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(greedy);
    TensorMatcher({V, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(token_table);
    TensorMatcher({L, S, W3, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(qkv);
    TensorMatcher({L, W, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(self_out);
    TensorMatcher({L, S, W, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(cross_q);
    TensorMatcher({L, W, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(cross_out);
    TensorMatcher({L, W8, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(gate_up);
    TensorMatcher({L, W, W4})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(down);
    TensorMatcher({L, THREE, W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(norms);
    TensorMatcher({W})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(output_norm);
    TensorMatcher({E, W})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(state_proj);
    TensorMatcher({V, E})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(candidate_table);
    TensorMatcher({N, HALF})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(context_cos);
    TensorMatcher({N, HALF})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(context_sin);
    TensorMatcher({B, S})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(tokens);
    TensorMatcher({B, SC, K})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(q);

    const int64_t width = W.unwrap();
    CHECK_HOST(width > 0 && S.unwrap() > 0 && L.unwrap() > 0 && K.unwrap() > 0 && E.unwrap() > 0 && V.unwrap() > 0);
    CHECK_HOST(W2.unwrap() == 2 * width && W3.unwrap() == 3 * width) << width;
    CHECK_HOST(W4.unwrap() == 4 * width && W8.unwrap() == 8 * width) << width;
    CHECK_HOST(THREE.unwrap() == 3 && HALF.unwrap() * 2 == kHeadDim) << HALF.unwrap();
    CHECK_HOST(width % kHeadDim == 0) << width;
    CHECK_HOST(SU.unwrap() + SC.unwrap() == S.unwrap()) << SU.unwrap() << " + " << SC.unwrap();
    // The products read rows as 16-byte vectors.
    CHECK_HOST(width % 8 == 0 && E.unwrap() % 8 == 0);
    const int64_t batch = B.unwrap();
    if (batch == 0) return;

    Params p{};
    p.anchors = static_cast<const int64_t*>(anchors.data_ptr());
    p.hidden_query = static_cast<const __nv_bfloat16*>(hidden_query.data_ptr());
    p.hidden_part = static_cast<const float*>(hidden_part.data_ptr());
    p.context_kv = static_cast<const __nv_bfloat16*>(context_kv.data_ptr());
    p.context_valid = static_cast<const uint8_t*>(context_valid.data_ptr());
    p.unary_picks = static_cast<const int64_t*>(unary_picks.data_ptr());
    p.unary_scores = static_cast<const float*>(unary_scores.data_ptr());
    p.candidate_ids = static_cast<const int64_t*>(candidate_ids.data_ptr());
    p.noise = static_cast<const float*>(noise.data_ptr());
    p.temperatures = static_cast<const float*>(temperatures.data_ptr());
    p.greedy = static_cast<const uint8_t*>(greedy.data_ptr());
    p.token_table = static_cast<const __nv_bfloat16*>(token_table.data_ptr());
    p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
    p.self_out = static_cast<const __nv_bfloat16*>(self_out.data_ptr());
    p.cross_q = static_cast<const __nv_bfloat16*>(cross_q.data_ptr());
    p.cross_out = static_cast<const __nv_bfloat16*>(cross_out.data_ptr());
    p.gate_up = static_cast<const __nv_bfloat16*>(gate_up.data_ptr());
    p.down = static_cast<const __nv_bfloat16*>(down.data_ptr());
    p.norms = static_cast<const __nv_bfloat16*>(norms.data_ptr());
    p.output_norm = static_cast<const __nv_bfloat16*>(output_norm.data_ptr());
    p.state_proj = static_cast<const __nv_bfloat16*>(state_proj.data_ptr());
    p.candidate_table = static_cast<const __nv_bfloat16*>(candidate_table.data_ptr());
    p.context_cos = static_cast<const float*>(context_cos.data_ptr());
    p.context_sin = static_cast<const float*>(context_sin.data_ptr());
    p.tokens = static_cast<int64_t*>(tokens.data_ptr());
    p.q = static_cast<float*>(q.data_ptr());
    p.state_stride = state_proj.stride(0);
    p.unary_stride = unary_picks.stride(0);
    for (int d = 0; d < 3; ++d)
      p.noise_stride[d] = noise.stride(d);
    p.eps = eps;
    p.width = static_cast<uint32_t>(width);
    p.slots = static_cast<uint32_t>(S.unwrap());
    p.unary_slots = static_cast<uint32_t>(SU.unwrap());
    p.layers = static_cast<uint32_t>(L.unwrap());
    p.window = static_cast<uint32_t>(N.unwrap());
    p.pool = static_cast<uint32_t>(K.unwrap());
    p.emb_dim = static_cast<uint32_t>(E.unwrap());

    const auto [ctas, smem] = plan(p, anchors.device().device_id);
    // Layout limits (the dispatch asks fits() first): a cluster with a CTA per head whose per-CTA layout (window
    // unit, weight slices) fits one CTA's shared memory.
    CHECK_HOST(ctas > 0) << "corrector rollout: no cluster fits (width " << p.width << ", window " << p.window
                         << ", pool " << p.pool << ")";
    const auto kernel = rollout_kernel<kHeadDim>;
    // overlap_previous: the previous kernel in the stream writes only the pool's inputs (candidate_ids, unary_picks,
    // unary_scores) and the noise, never what the prologue and slot 0's blocks read: the launch may then start while
    // it runs (programmatic dependent launch); the kernel waits for it before its first read of those.
    LaunchKernel(dim3(ctas, static_cast<uint32_t>(batch)), kThreads, anchors.device(), smem)
        .enable_cluster(dim3(ctas, 1, 1))
        .enable_pdl(overlap_previous)(kernel, p);
  }

  // Whether the kernel serves this corrector on the current device (the dispatch's question).
  static bool fits(
      int64_t hidden_size,
      int64_t width,
      int64_t slots,
      int64_t unary_slots,
      int64_t layers,
      int64_t window,
      int64_t pool,
      int64_t emb_dim) {
    if (hidden_size <= 0 || width <= 0 || slots <= 0 || unary_slots < 0 || unary_slots > slots || layers <= 0 ||
        window < 0 || pool <= 0 || emb_dim <= 0)
      return false;
    // The launch's alignment conditions: rows read as 16-byte vectors (width, emb_dim, and the state rows of
    // embed_proj[0], whose stride is hidden_size + width).
    if (width % 8 || emb_dim % 8 || (hidden_size + width) % 8 || width % kHeadDim) return false;
    corrector_rollout::Params p{};
    p.width = static_cast<uint32_t>(width);
    p.slots = static_cast<uint32_t>(slots);
    p.unary_slots = static_cast<uint32_t>(unary_slots);
    p.layers = static_cast<uint32_t>(layers);
    p.window = static_cast<uint32_t>(window);
    p.pool = static_cast<uint32_t>(pool);
    p.emb_dim = static_cast<uint32_t>(emb_dim);
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    return plan(p, device).first > 0;
  }

 private:
  // The widest cluster tried: the largest on SM100 / SM103 (knowledge/arch/hardware/REFERENCE.md; VR200 allows 28).
  static constexpr uint32_t kMaxCluster = 16;

  // The kernel's shared-memory layout in bytes.
  static size_t smem_bytes(const corrector_rollout::Params& p, uint32_t ctas) {
    return corrector_rollout::Layout<kHeadDim>(p, ctas).total;
  }

  // The cluster size and shared-memory bytes per CTA for this layout on `device` (assumed current), or {0, 0} when
  // none serves: the widest cluster (<= 16, CUDA's limit) with at least one CTA per head whose layout fits a CTA and
  // which the device co-schedules. Computed once per (device, layout).
  static std::pair<uint32_t, size_t> plan(const corrector_rollout::Params& p, int device) {
    using namespace host;
    using Key = std::tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    static std::map<Key, std::pair<uint32_t, size_t>> cache;
    const Key key{device, p.width, p.slots, p.unary_slots, p.layers, p.window, p.pool, p.emb_dim};
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    const auto kernel = corrector_rollout::rollout_kernel<kHeadDim>;
    const auto device_smem = runtime::get_max_smem_per_block(device);
    cudaFuncAttributes attributes{};
    CHECK_CUDA(cudaFuncGetAttributes(&attributes, kernel));  // its static shared memory
    const auto max_dyn_smem = device_smem > attributes.sharedSizeBytes ? device_smem - attributes.sharedSizeBytes : 0u;
    runtime::init_per_device(device, [kernel, max_dyn_smem] {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      if (max_dyn_smem > 0) runtime::set_max_dynamic_smem(kernel, max_dyn_smem);
    });
    std::pair<uint32_t, size_t> chosen{0, 0};
    const uint32_t heads = p.width / kHeadDim;
    for (uint32_t ctas = kMaxCluster; ctas >= heads && ctas >= 1; --ctas) {
      const size_t smem = smem_bytes(p, ctas);
      // Not monotonic in ctas (the window chunks round), so every size is tried.
      if (smem > max_dyn_smem) continue;
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(ctas, 1);
      config.blockDim = dim3(corrector_rollout::kThreads);
      config.dynamicSmemBytes = smem;
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim = {ctas, 1, 1};
      config.attrs = &attr;
      config.numAttrs = 1;
      int clusters = 0;
      CHECK_CUDA(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
      if (clusters > 0) {
        chosen = {ctas, smem};
        break;
      }
    }
    cache.emplace(key, chosen);
    return chosen;
  }
};

}  // namespace sglang
