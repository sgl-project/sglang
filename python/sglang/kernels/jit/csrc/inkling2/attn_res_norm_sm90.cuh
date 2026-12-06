// SPDX-License-Identifier: Apache-2.0

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include <cstdint>
#include <limits>
#include <optional>

namespace sglang::inkling2_attn_res_norm_sm90 {

namespace {

namespace ptx = device::ptx;

constexpr int32_t kVec = 8;  // bf16 per 16-byte access
// Inkling 2 Small: 48 layers in blocks of 6, so the output norm sees 8 completed blocks.
constexpr int32_t kMaxStack = 8;
// Resident warps per SM the register cap is sized for (registers are split over 4 sub-partitions of 16K).
constexpr int32_t warps_per_sm(int32_t const n_q) {
  return n_q == 1 ? 32 : 24;
}
constexpr uint32_t kFullMask = 0xffffffffu;

struct StackPtrs {
  bf16_t const* p[kMaxStack];
};

using bf16x8_t = device::AlignedVector<bf16_t, kVec>;
using u32x4_t = device::AlignedVector<uint32_t, kVec / 2>;  // 8 BF16 as 4 words
using fp32x4_t = device::AlignedVector<fp32_t, 4>;

// Element i of 8 packed BF16; a BF16 is the top half of an FP32.
SGL_DEVICE float unpack(u32x4_t const& v, int32_t const i) {
  return __uint_as_float(i % 2 == 0 ? v[i / 2] << 16 : v[i / 2] & 0xffff0000u);
}

/**
 * Sums each of v[0..M) over the warp and returns the total of v[lane / (32 / M)]: halving exchanges, then a
 * butterfly over the lanes that share an index, M - 1 + log2(32 / M) shuffles where one butterfly each takes 5 M.
 */
template <int32_t M>
SGL_DEVICE float reduce_scatter(float (&v)[M], int32_t const lane) {
  static_assert(M >= 1 && M <= 32 && (M & (M - 1)) == 0);
#pragma unroll
  for (int32_t h = M / 2; h >= 1; h /= 2) {
    int32_t const mask = 32 / M * h;
    bool const upper = lane & mask;
#pragma unroll
    for (int32_t i = 0; i < h; ++i) {
      float const send = upper ? v[i] : v[i + h];
      v[i] = (upper ? v[i + h] : v[i]) + __shfl_xor_sync(kFullMask, send, mask);
    }
  }
  float sum = v[0];
#pragma unroll
  for (int32_t mask = 16 / M; mask >= 1; mask /= 2)
    sum += __shfl_xor_sync(kFullMask, sum, mask);
  return sum;
}

// Stores v at `slot` of cluster CTA `peer` (this one included) and completes 4 bytes on that CTA's `bar`.
SGL_DEVICE void st_async(float* slot, uint64_t* bar, uint32_t const peer, float const v) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ptx::mapa_shared(slot, peer)),
      "r"(__float_as_uint(v)),
      "r"(ptx::mapa_shared(bar, peer))
      : "memory");
}

/**
 * One row per cluster of kCluster CTAs (a lone CTA when 1), each owning D / kCluster contiguous columns at 8 per
 * thread. Every source row is read once into registers and serves all N_Q queries, the softmax and the weighted
 * sum. Stats of source n: [n * (1 + N_Q)] sum of squares, [n * (1 + N_Q) + 1 + q] dot with query q. A CTA's sums
 * go to every CTA of the cluster by st.async and are added in rank order, so all of them compute the same weights.
 */
template <int32_t D, int32_t kCluster, int32_t N_STACK, int32_t N_Q, bool HAS_ADDEND>
__global__ void __launch_bounds__(D / kCluster / kVec, warps_per_sm(N_Q) * 32 * kCluster * kVec / D)
    attn_res_norm_kernel(
        StackPtrs const stack,
        bf16_t const* __restrict__ partial,
        bf16_t const* __restrict__ addend,
        float const* __restrict__ queries,
        bf16_t const* __restrict__ norm_w,
        bf16_t* __restrict__ out,
        int64_t const out_q_stride,
        float const eps,
        float const norm_eps) {
  constexpr int32_t kWarps = D / kCluster / kVec / 32;
  constexpr int32_t N_SRC = N_STACK + 1;
  constexpr int32_t kPerSrc = 1 + N_Q;
  constexpr int32_t kStats = N_SRC * kPerSrc;
  constexpr int32_t kChunk = 8;  // stats per reduce_scatter
  static_assert(D % (kCluster * kVec * 32) == 0 && kStats <= 64);
  __shared__ float s_part[kWarps][kStats];
  __shared__ float s_stats[kCluster][kStats];
  __shared__ float s_w[N_Q][N_SRC];
  __shared__ float s_sq[kWarps][N_Q];
  __shared__ float s_sq_all[kCluster][N_Q];
  __shared__ uint64_t s_bar[2];  // kCluster > 1: every CTA's s_stats, s_sq_all row has landed

  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = tid % 32;
  int32_t const warp = tid / 32;
  uint32_t const rank = kCluster > 1 ? ptx::cluster_ctarank() : 0;
  if constexpr (kCluster > 1) {
    if (tid == 0) {
      ptx::mbar_init(&s_bar[0], 1);
      ptx::mbar_arrive_expect_tx(&s_bar[0], kCluster * kStats * sizeof(float));
      ptx::mbar_init(&s_bar[1], 1);
      ptx::mbar_arrive_expect_tx(&s_bar[1], kCluster * N_Q * sizeof(float));
      ptx::fence_barrier_init();
    }
    // Waited on before the first st.async: every CTA of the cluster has set up its barriers.
    ptx::bar_cluster_arrive_relaxed();
  }
  int32_t const col = static_cast<int32_t>(rank) * (D / kCluster) + tid * kVec;
  int64_t const row = static_cast<int64_t>(blockIdx.x / kCluster) * D + col;

  // Queries are weights: read them before waiting on the producer of the activations.
  float qv[N_Q][kVec];
#pragma unroll
  for (int32_t q = 0; q < N_Q; ++q) {
    fp32x4_t lo, hi;
    lo.load(queries + q * D + col);
    hi.load(queries + q * D + col + 4);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      qv[q][i] = lo[i];
      qv[q][4 + i] = hi[i];
    }
  }

  device::PDLWaitPrimary<true>();

  u32x4_t xs[N_STACK > 0 ? N_STACK : 1];
#pragma unroll
  for (int32_t n = 0; n < N_STACK; ++n)
    xs[n].load(stack.p[n] + row);
  float last[kVec];
  {
    bf16x8_t xp;
    xp.load(partial + row);
#pragma unroll
    for (int32_t i = 0; i < kVec; ++i)
      last[i] = __bfloat162float(xp[i]);
    if constexpr (HAS_ADDEND) {
      bf16x8_t xa;
      xa.load(addend + row);
#pragma unroll
      for (int32_t i = 0; i < kVec; ++i)
        last[i] = __fadd_rn(last[i], __bfloat162float(xa[i]));
    }
  }
  auto src = [&](int32_t const n, int32_t const i) { return n < N_STACK ? unpack(xs[n], i) : last[i]; };

  // Per-warp stats, kChunk at a time: lane l holds the warp total of stat c + l / 4 of the chunk.
#pragma unroll
  for (int32_t c = 0; c < kStats; c += kChunk) {
    float v[kChunk];
#pragma unroll
    for (int32_t j = 0; j < kChunk; ++j) {
      int32_t const n = (c + j) / kPerSrc, k = (c + j) % kPerSrc;
      v[j] = 0.0f;
      if (c + j < kStats) {
#pragma unroll
        for (int32_t i = 0; i < kVec; ++i)
          v[j] = fmaf(k == 0 ? src(n, i) : qv[k > 0 ? k - 1 : 0][i], src(n, i), v[j]);
      }
    }
    float const sum = reduce_scatter(v, lane);
    int32_t const s = c + lane / (32 / kChunk);
    if (lane % (32 / kChunk) == 0 && s < kStats) s_part[warp][s] = sum;
  }
  __syncthreads();
  device::PDLTriggerSecondary<true>();

  if constexpr (kCluster > 1) ptx::bar_cluster_wait_acquire();
  if (warp == 0) {
#pragma unroll
    for (int32_t s = lane; s < kStats; s += 32) {
      float v = s_part[0][s];
#pragma unroll
      for (int32_t w = 1; w < kWarps; ++w)
        v += s_part[w][s];
      if constexpr (kCluster == 1) {
        s_stats[0][s] = v;
      } else {
#pragma unroll
        for (uint32_t r = 0; r < kCluster; ++r)
          st_async(&s_stats[rank][s], &s_bar[0], r, v);
      }
    }
    if constexpr (kCluster == 1) {
      __syncwarp();
    } else {
      ptx::mbar_wait_parity_cluster(&s_bar[0], 0);
    }
    if (lane < N_Q) {
      float inv_rms[N_SRC], logit[N_SRC];
      float max_logit = -std::numeric_limits<float>::infinity();
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        float sq = s_stats[0][n * kPerSrc];
        float dot = s_stats[0][n * kPerSrc + 1 + lane];
#pragma unroll
        for (int32_t r = 1; r < kCluster; ++r) {
          sq += s_stats[r][n * kPerSrc];
          dot += s_stats[r][n * kPerSrc + 1 + lane];
        }
        inv_rms[n] = rsqrtf(fmaf(sq, 1.0f / D, eps));
        logit[n] = dot * inv_rms[n];
        max_logit = fmaxf(max_logit, logit[n]);
      }
      float sum = 0.0f;
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        logit[n] = expf(logit[n] - max_logit);
        sum += logit[n];
      }
      float const inv_sum = 1.0f / sum;
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n)
        s_w[lane][n] = logit[n] * inv_rms[n] * inv_sum;
    }
  }
  __syncthreads();

  // One query: unpack the sources again below instead of keeping the FP32 copies of the stats, 4 registers a
  // source instead of 8 (8 blocks then fit 72 without spills). Three queries measured faster without it on H100.
  if constexpr (N_Q == 1) {
#pragma unroll
    for (int32_t n = 0; n < N_STACK; ++n) {
#pragma unroll
      for (int32_t j = 0; j < kVec / 2; ++j)
        asm volatile("" : "+r"(xs[n][j]));
    }
  }
  float mix[N_Q][kVec];
#pragma unroll
  for (int32_t q = 0; q < N_Q; ++q) {
    float const w = s_w[q][N_STACK];
#pragma unroll
    for (int32_t i = 0; i < kVec; ++i)
      mix[q][i] = w * last[i];
  }
#pragma unroll
  for (int32_t n = 0; n < N_STACK; ++n) {
#pragma unroll
    for (int32_t q = 0; q < N_Q; ++q) {
      float const w = s_w[q][n];
#pragma unroll
      for (int32_t i = 0; i < kVec; ++i)
        mix[q][i] = fmaf(w, src(n, i), mix[q][i]);
    }
  }
  {
    constexpr int32_t M = N_Q == 1 ? 1 : 4;
    float v[M];
#pragma unroll
    for (int32_t q = 0; q < M; ++q) {
      v[q] = 0.0f;
      if (q < N_Q) {
#pragma unroll
        for (int32_t i = 0; i < kVec; ++i)
          v[q] = fmaf(mix[q % N_Q][i], mix[q % N_Q][i], v[q]);
      }
    }
    float const sum = reduce_scatter(v, lane);
    if (lane % (32 / M) == 0 && lane / (32 / M) < N_Q) s_sq[warp][lane / (32 / M)] = sum;
  }
  __syncthreads();
  if constexpr (kCluster > 1) {
    if (warp == 0 && lane < N_Q) {
      float v = s_sq[0][lane];
#pragma unroll
      for (int32_t w = 1; w < kWarps; ++w)
        v += s_sq[w][lane];
#pragma unroll
      for (uint32_t r = 0; r < kCluster; ++r)
        st_async(&s_sq_all[rank][lane], &s_bar[1], r, v);
    }
    ptx::mbar_wait_parity_cluster(&s_bar[1], 0);
  }

#pragma unroll
  for (int32_t q = 0; q < N_Q; ++q) {
    float sq = 0.0f;
    if constexpr (kCluster == 1) {
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w)
        sq += s_sq[w][q];
    } else {
#pragma unroll
      for (int32_t r = 0; r < kCluster; ++r)
        sq += s_sq_all[r][q];
    }
    float const rstd = rsqrtf(fmaf(sq, 1.0f / D, norm_eps));
    bf16x8_t wv, y;
    wv.load(norm_w + q * D + col);
#pragma unroll
    for (int32_t i = 0; i < kVec; ++i)
      y[i] = __float2bfloat16_rn(mix[q][i] * rstd * __bfloat162float(wv[i]));
    y.store(out + q * out_q_stride + row);
  }
}

template <int32_t D, int32_t kCluster, int32_t N_Q, bool HAS_ADDEND, int32_t N_STACK = 0>
auto pick_kernel(int32_t const n_stack) {
  if constexpr (N_STACK < kMaxStack) {
    if (n_stack != N_STACK) return pick_kernel<D, kCluster, N_Q, HAS_ADDEND, N_STACK + 1>(n_stack);
  }
  return attn_res_norm_kernel<D, kCluster, N_STACK, N_Q, HAS_ADDEND>;
}

}  // namespace

/**
 * \brief Block attention residual over normalized values, then RMSNorm to BF16, on SM90.
 * \tparam D Hidden size.
 * \tparam kCluster CTAs that share one row, as a thread block cluster when above 1.
 * \param b0..b7 Completed blocks [T, D] BF16, packed in slots 0..n_stack-1.
 * \param partial Current partial block [T, D] BF16.
 * \param addend Optional [T, D] BF16 added to partial in FP32 (only with one query).
 * \param queries Pre-scaled queries [num_q, D] FP32, num_q in {1, 3}.
 * \param norm_w RMSNorm weights [num_q, D] BF16.
 * \param out [num_q, T, D] BF16.
 */
template <int64_t D, int64_t kCluster>
void attn_res_norm(
    tvm::ffi::Optional<tvm::ffi::TensorView> const b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b2,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b3,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b4,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b5,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b6,
    tvm::ffi::Optional<tvm::ffi::TensorView> const b7,
    tvm::ffi::TensorView const partial,
    tvm::ffi::Optional<tvm::ffi::TensorView> const addend,
    tvm::ffi::TensorView const queries,
    tvm::ffi::TensorView const norm_w,
    tvm::ffi::TensorView const out,
    double const eps,
    double const norm_eps) {
  auto T = host::SymbolicSize{"tokens"};
  auto Q = host::SymbolicSize{"num_queries"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto rows = [&](tvm::ffi::TensorView const t) {
    host::TensorMatcher({T, D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(t);
    return static_cast<bf16_t const*>(t.data_ptr());
  };
  bf16_t const* partial_ptr = rows(partial);
  bf16_t const* addend_ptr = addend.has_value() ? rows(addend.value()) : nullptr;
  host::TensorMatcher({Q, D}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(queries);
  host::TensorMatcher({Q, D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::TensorMatcher({Q, T, D}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);

  StackPtrs stack{};
  int32_t n_stack = 0;
  bool gap = false;
  for (auto const& b : {b0, b1, b2, b3, b4, b5, b6, b7}) {
    if (b.has_value()) {
      host::RuntimeCheck(!gap, "attn_res_norm: blocks must fill slots 0..n_stack-1");
      stack.p[n_stack++] = rows(b.value());
    } else {
      gap = true;
    }
  }

  int64_t const tokens = T.unwrap();
  int64_t const num_q = Q.unwrap();
  host::RuntimeCheck(num_q == 1 || num_q == 3, "attn_res_norm: num_queries must be 1 or 3, got ", num_q);
  host::RuntimeCheck(num_q == 1 || addend_ptr == nullptr, "attn_res_norm: an addend needs a single query");
  host::RuntimeCheck(tokens <= std::numeric_limits<int32_t>::max() / kCluster, "attn_res_norm: too many tokens");
  if (tokens == 0) return;

  auto const kernel = num_q == 3   ? pick_kernel<D, kCluster, 3, false>(n_stack)
                      : addend_ptr ? pick_kernel<D, kCluster, 1, true>(n_stack)
                                   : pick_kernel<D, kCluster, 1, false>(n_stack);
  host::LaunchKernel(
      static_cast<uint32_t>(tokens * kCluster), static_cast<uint32_t>(D / kCluster / kVec), device.unwrap())
      .config(
          {.use_pdl = true,
           .cluster_dim = kCluster > 1 ? std::optional{dim3(static_cast<uint32_t>(kCluster))} : std::nullopt})(
          kernel,
          stack,
          partial_ptr,
          addend_ptr,
          static_cast<float const*>(queries.data_ptr()),
          static_cast<bf16_t const*>(norm_w.data_ptr()),
          static_cast<bf16_t*>(out.data_ptr()),
          tokens * D,
          static_cast<float>(eps),
          static_cast<float>(norm_eps));
}

}  // namespace sglang::inkling2_attn_res_norm_sm90
