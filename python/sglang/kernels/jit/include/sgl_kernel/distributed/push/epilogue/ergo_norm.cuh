// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include <sgl_kernel/distributed/push/epilogue/common.cuh>
#include <sgl_kernel/distributed/push/prologue/common.cuh>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView;

/// Ergo's boundary arithmetic as its Triton kernels (`ergo_norm_residual.py`) round it: `rsqrt` and `/` are the
/// approximate `rsqrt.approx` / `div.full` Triton emits, `tl.sqrt` is `sqrt.approx`, and the blend is one FMA
/// (`bc * nb + rc * r` contracted as LLVM does, the first product fused). Only the row sums run in another order.
namespace ergo {

SGL_DEVICE float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

SGL_DEVICE float sqrt_approx(float x) {
  float y;
  asm("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

/// Eight fp32 values: one thread's 16-byte bf16 vector widened, loaded and stored as two 16-byte halves.
struct F8 {
  float v[8];

  SGL_DEVICE void load(const float* ptr, uint32_t vid) {
    const auto* p = reinterpret_cast<const float4*>(ptr) + 2 * static_cast<int64_t>(vid);
    const float4 a = p[0], b = p[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  }

  SGL_DEVICE void store(float* ptr, uint32_t vid) const {
    auto* p = reinterpret_cast<float4*>(ptr) + 2 * static_cast<int64_t>(vid);
    p[0] = make_float4(v[0], v[1], v[2], v[3]);
    p[1] = make_float4(v[4], v[5], v[6], v[7]);
  }

  SGL_DEVICE static F8 from_bf16(const VecStorage<bf16_t>& x) {
    F8 out;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      const auto f = cast<fp32x2_t>(x[j]);
      out.v[2 * j] = f.x;
      out.v[2 * j + 1] = f.y;
    }
    return out;
  }

  SGL_DEVICE VecStorage<bf16_t> to_bf16() const {
    VecStorage<bf16_t> out;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      out[j] = cast<bf16x2_t>(fp32x2_t{v[2 * j], v[2 * j + 1]});
    }
    return out;
  }

  SGL_DEVICE float square_sum() const {
    float s = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      s = __fmaf_rn(v[i], v[i], s);
    }
    return s;
  }
};

/// `x * rsqrt(sum / hidden + eps)`, the factor of Ergo's RMSNorm, from the row's sum of squares.
template <uint32_t kHiddenSize>
SGL_DEVICE float rms_factor(float square_sum, float eps) {
  return rsqrt_approx(__fadd_rn(div_full(square_sum, float(kHiddenSize)), eps));
}

/// The fp32 inputs of the blend and the next norm, loaded before the poll.
struct BlendInputs {
  F8 residual, branch_norm_weight, branch_coefficient, residual_coefficient, next_norm_weight;
};

/// From the branch (fp32 values of the bf16 row) and its row's sum of squares: the new fp32 residual, its square sum.
SGL_DEVICE F8 blend(const F8& branch, float r, const BlendInputs& in) {
  F8 out;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float nb = __fmul_rn(__fmul_rn(branch.v[i], r), in.branch_norm_weight.v[i]);
    out.v[i] = __fmaf_rn(in.branch_coefficient.v[i], nb, __fmul_rn(in.residual_coefficient.v[i], in.residual.v[i]));
  }
  return out;
}

SGL_DEVICE VecStorage<bf16_t> next_norm(const F8& residual, float r, const F8& weight) {
  F8 out;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    out.v[i] = __fmul_rn(__fmul_rn(residual.v[i], r), weight.v[i]);
  }
  return out.to_bf16();
}

}  // namespace ergo

/// The tensors of Ergo's TP boundary: fp32 residual stream, per-channel fp32 norm weights and blend coefficients.
struct ErgoBoundaryParams {
  float* residual_out;                // [num_tokens, hidden_size] fp32
  bf16_t* next_input;                 // [num_tokens, hidden_size]
  const float* residual;              // [num_tokens, hidden_size] fp32
  const float* shared_norm_weight;    // [hidden_size] fp32 (MoE output only)
  const float* branch_norm_weight;    // [hidden_size] fp32
  const float* branch_coefficient;    // [hidden_size] fp32
  const float* residual_coefficient;  // [hidden_size] fp32
  const float* next_norm_weight;      // [hidden_size] fp32
  float eps;
};

/**
 * \brief Ergo's attention boundary (`ergo_norm_residual_norm`) on the all-reduced branch `x`:
 *        `residual_out = bc * rmsnorm(x) * bw + rc * residual` in fp32,
 *        `next_input = bf16(rmsnorm(residual_out) * nw)`.
 */
template <uint32_t kHiddenSize>
struct ErgoNormResidualNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 2>;
  using Params = ErgoBoundaryParams;

  SGL_DEVICE ErgoNormResidualNorm(const Params& p, uint32_t /*row*/, uint32_t col, uint32_t vid)
      : m_params(p), m_vid(vid) {
    m_in.residual.load(p.residual, vid);
    m_in.branch_norm_weight.load(p.branch_norm_weight, col);
    m_in.branch_coefficient.load(p.branch_coefficient, col);
    m_in.residual_coefficient.load(p.residual_coefficient, col);
    m_in.next_norm_weight.load(p.next_norm_weight, col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    const auto branch = ergo::F8::from_bf16(x);
    const float r = ergo::rms_factor<kHiddenSize>(smem.sum(branch.square_sum(), 0), m_params.eps);
    const auto residual = ergo::blend(branch, r, m_in);
    residual.store(m_params.residual_out, m_vid);
    const float r2 = ergo::rms_factor<kHiddenSize>(smem.sum(residual.square_sum(), 1), m_params.eps);
    ergo::next_norm(residual, r2, m_in.next_norm_weight).store(m_params.next_input, m_vid);
  }

 private:
  const Params& m_params;
  uint32_t m_vid;
  ergo::BlendInputs m_in;
};

/// The shared memory of `ErgoMoeOutNormResidualNorm`: three row sums and the routed half's reduced vectors.
template <uint32_t kClusterSize, uint32_t kNumWarps>
struct ErgoMoeOutSmem {
  static constexpr uint32_t kHalf = kNumWarps * kWarpThreads / 2;
  ClusterRowSum<kClusterSize, kNumWarps, 3> sums;
  VecStorage<bf16_t> routed[kHalf];

  SGL_DEVICE void init() {
    sums.init();
  }
};

/// The thread layout of the MoE boundary: the AR row holds token t's shared partial and routed partial, 2 * hidden
/// wide; each CTA's first half of threads holds shared vectors, its second half the routed vectors of the same
/// columns, so one CTA exchanges them through shared memory.
template <uint32_t kHiddenSize, uint32_t kClusterSize>
struct ErgoPackLayout {
  static constexpr uint32_t kRowVecs = kHiddenSize / 8;       // real columns
  static constexpr uint32_t kHalf = kRowVecs / kClusterSize;  // real columns per CTA
  SGL_DEVICE static uint32_t half(uint32_t col) {
    return (col % (2 * kHalf)) / kHalf;
  }
  SGL_DEVICE static uint32_t lane(uint32_t col) {
    return col % kHalf;
  }
  SGL_DEVICE static uint32_t real_col(uint32_t col) {
    return (col / (2 * kHalf)) * kHalf + col % kHalf;
  }
};

/// The MoE boundary's prologue: token `row`'s shared partial or routed partial at the layout's column.
template <uint32_t kHiddenSize, uint32_t kClusterSize>
struct ErgoPackLoad {
 public:
  using Vec = VecStorage<bf16_t>;
  using Layout = ErgoPackLayout<kHiddenSize, kClusterSize>;

  struct Params {
    const bf16_t* shared;  // [num_tokens, hidden_size]
    const bf16_t* routed;  // [num_tokens, hidden_size]
  };

  SGL_DEVICE ErgoPackLoad(const Params& p, uint32_t row, uint32_t col, uint32_t /*vid*/)
      : m_src(Layout::half(col) ? p.routed : p.shared), m_idx(row * Layout::kRowVecs + Layout::real_col(col)) {}

  SGL_DEVICE Vec load() const {
    Vec v;
    v.load(assume_global(m_src), m_idx);
    return v;
  }

  static Params make_params(CallShape& shape, TensorView shared, TensorView routed) {
    shape.verify_tensor(shared, kHiddenSize);
    shape.verify_tensor(routed, kHiddenSize);
    return {.shared = get_pointer<const bf16_t>(shared), .routed = get_pointer<const bf16_t>(routed)};
  }

 private:
  const bf16_t* m_src;
  uint32_t m_idx;
};

/// The persistent experts' tensors the raw-tail prologue reads (SGLANG_OPT_ERGO_PE_RAW_TAIL; layouts of
/// csrc/moe/ergo_persistent_experts.cuh).
struct ErgoPeRawParams {
  const bf16_t* shared;  // [num_tokens, hidden_size]
  const bf16_t* y;       // [64 slots][8 tokens][hidden_size]: the experts' outputs before their norm
  const float* ssq;      // [64 slots][8 tokens][64 tiles]: their per-tile sums of squares
  const float* gain;     // [window experts][hidden_size]: the experts' output norm weights
  const int4* meta;      // [8 tokens][8 picks]: {slot or -1, window, weight bits, 0}, the picks in k order
  float eps;             // the experts' output norm eps
};

/**
 * \brief `ErgoPackLoad` with the routed half computed from the persistent experts' raw outputs (ERGO_PE_RAW_TAIL):
 *        `bf16(sum_j w_j * bf16(y_j * rstd_j * g_j))` over the token's picks in k order, each `rstd_j` from the 64
 *        tile sums of squares as the kernel's final unit forms it (lane + lane 32, xor tree, `rsqrtf(v / H + eps)`),
 *        so the partial has the final unit's bits. Runs after the experts' grid completes (the kernel's
 *        `griddepcontrol.wait`, or plain stream order). Every thread of the CTA must call `load()` (one barrier).
 */
template <uint32_t kHiddenSize, uint32_t kClusterSize>
struct ErgoPeRawPackLoad {
 public:
  using Vec = VecStorage<bf16_t>;
  using Layout = ErgoPackLayout<kHiddenSize, kClusterSize>;
  using Params = ErgoPeRawParams;
  static constexpr uint32_t kPicks = 8;
  static constexpr uint32_t kTiles = 64;  // FC2 tiles of 128 rows: the sums of squares of one (slot, token)
  static constexpr uint32_t kTokens = 8;
  static_assert(kHiddenSize == kTiles * 128, "the persistent experts' geometry");

  SGL_DEVICE ErgoPeRawPackLoad(const Params& p, uint32_t row, uint32_t col, uint32_t /*vid*/)
      : m_params(p),
        m_row(row),
        m_routed(Layout::half(col) != 0),
        m_col(Layout::real_col(col)),
        m_idx(row * Layout::kRowVecs + Layout::real_col(col)) {}

  SGL_DEVICE Vec load() const {
    __shared__ float s_rstd[kPicks];
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    int4 m[kPicks];
#pragma unroll
    for (uint32_t j = 0; j < kPicks; ++j) {
      m[j] = __ldcg(m_params.meta + m_row * kPicks + j);
    }
    Vec v;
    uint4 yv[kPicks];
    float4 g0[kPicks], g1[kPicks];
    if (m_routed) {
#pragma unroll
      for (uint32_t j = 0; j < kPicks; ++j) {
        if (m[j].x >= 0) {
          const size_t yo = (static_cast<size_t>(m[j].x) * kTokens + m_row) * kHiddenSize + 8 * m_col;
          yv[j] = __ldcg(reinterpret_cast<const uint4*>(m_params.y + yo));
          const auto* g =
              reinterpret_cast<const float4*>(m_params.gain + static_cast<size_t>(m[j].y) * kHiddenSize + 8 * m_col);
          g0[j] = __ldg(g);
          g1[j] = __ldg(g + 1);
        }
      }
    } else {
      v.load(assume_global(m_params.shared), m_idx);
    }
    for (uint32_t j = warp; j < kPicks; j += warps) {
      if (m[j].x >= 0) {
        const float* sq = m_params.ssq + (static_cast<size_t>(m[j].x) * kTokens + m_row) * kTiles;
        float s = __ldcg(sq + lane) + __ldcg(sq + 32 + lane);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, o);
        }
        if (lane == 0) {
          s_rstd[j] = rsqrtf(s / static_cast<float>(kHiddenSize) + m_params.eps);
        }
      }
    }
    __syncthreads();
    if (m_routed) {
      float acc[8];
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < kPicks; ++j) {
        if (m[j].x >= 0) {
          const float rstd = s_rstd[j];
          const float w = __int_as_float(m[j].z);
          const uint32_t yw[4] = {yv[j].x, yv[j].y, yv[j].z, yv[j].w};
          const float g[8] = {g0[j].x, g0[j].y, g0[j].z, g0[j].w, g1[j].x, g1[j].y, g1[j].z, g1[j].w};
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            const float y0 = __uint_as_float(yw[i] << 16);
            const float y1 = __uint_as_float(yw[i] & 0xffff0000u);
            const float n0 = __bfloat162float(__float2bfloat16_rn(y0 * rstd * g[2 * i]));
            const float n1 = __bfloat162float(__float2bfloat16_rn(y1 * rstd * g[2 * i + 1]));
            acc[2 * i] += n0 * w;
            acc[2 * i + 1] += n1 * w;
          }
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      }
    }
    return v;
  }

  static Params make_params(
      CallShape& shape, TensorView shared, TensorView y, TensorView ssq, TensorView gain, TensorView meta, float eps) {
    shape.verify_tensor(shared, kHiddenSize);
    return {
        .shared = get_pointer<const bf16_t>(shared),
        .y = get_pointer<const bf16_t>(y),
        .ssq = get_pointer<const float>(ssq),
        .gain = get_pointer<const float>(gain),
        .meta = get_pointer<const int4>(meta),
        .eps = eps,
    };
  }

 private:
  const Params& m_params;
  uint32_t m_row;
  bool m_routed;
  uint32_t m_col;
  uint32_t m_idx;
};

/**
 * \brief Ergo's MoE boundary (`ergo_moe_out_norm_residual_norm`) on the all-reduced shared and routed partials:
 *        `branch = bf16(routed + bf16(shared / rms(shared) * sw))`, then `ErgoNormResidualNorm` of the branch. Runs
 *        over a `2 * kHiddenSize` AR row laid out by `ErgoPackLayout`; the shared half computes, the routed half only
 *        hands its vector over and joins the row sums with zero.
 */
template <uint32_t kHiddenSize, uint32_t kClusterSize>
struct ErgoMoeOutNormResidualNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  using Layout = ErgoPackLayout<kHiddenSize, kClusterSize>;
  template <uint32_t kCluster, uint32_t kNumWarps>
  using Smem = ErgoMoeOutSmem<kCluster, kNumWarps>;
  using Params = ErgoBoundaryParams;

  SGL_DEVICE ErgoMoeOutNormResidualNorm(const Params& p, uint32_t row, uint32_t col, uint32_t /*vid*/)
      : m_params(p),
        m_is_shared(Layout::half(col) == 0),
        m_lane(Layout::lane(col)),
        m_col(Layout::real_col(col)),
        m_vid(row * Layout::kRowVecs + Layout::real_col(col)) {
    if (m_is_shared) {
      m_shared_norm_weight.load(p.shared_norm_weight, m_col);
      m_in.residual.load(p.residual, m_vid);
      m_in.branch_norm_weight.load(p.branch_norm_weight, m_col);
      m_in.branch_coefficient.load(p.branch_coefficient, m_col);
      m_in.residual_coefficient.load(p.residual_coefficient, m_col);
      m_in.next_norm_weight.load(p.next_norm_weight, m_col);
    }
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    static_assert(SmemT::kHalf == Layout::kHalf, "one CTA holds both halves of its columns");
    smem.sums.wait_peers();
    if (!m_is_shared) smem.routed[m_lane] = x;
    // `sum` starts with a block barrier, which also publishes the routed vectors
    const auto shared = ergo::F8::from_bf16(x);
    const float shared_sum = smem.sums.sum(m_is_shared ? shared.square_sum() : 0.0f, 0);
    ergo::F8 branch;
    float branch_sq = 0.0f;
    if (m_is_shared) {
      const float rms = ergo::sqrt_approx(__fadd_rn(ergo::div_full(shared_sum, float(kHiddenSize)), m_params.eps));
      const auto routed = ergo::F8::from_bf16(smem.routed[m_lane]);
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const float s = float(bf16_t(__fmul_rn(ergo::div_full(shared.v[i], rms), m_shared_norm_weight.v[i])));
        branch.v[i] = float(bf16_t(__fadd_rn(routed.v[i], s)));
      }
      branch_sq = branch.square_sum();
    }
    const float r = ergo::rms_factor<kHiddenSize>(smem.sums.sum(branch_sq, 1), m_params.eps);
    ergo::F8 residual;
    float residual_sq = 0.0f;
    if (m_is_shared) {
      residual = ergo::blend(branch, r, m_in);
      residual.store(m_params.residual_out, m_vid);
      residual_sq = residual.square_sum();
    }
    const float r2 = ergo::rms_factor<kHiddenSize>(smem.sums.sum(residual_sq, 2), m_params.eps);
    if (m_is_shared) ergo::next_norm(residual, r2, m_in.next_norm_weight).store(m_params.next_input, m_vid);
  }

 private:
  const Params& m_params;
  bool m_is_shared;
  uint32_t m_lane;
  uint32_t m_col;
  uint32_t m_vid;
  ergo::F8 m_shared_norm_weight;
  ergo::BlendInputs m_in;
};

/// `ErgoBoundaryParams` plus the routed experts' rows, already complete on every rank (MegaMoE's gathered output).
struct ErgoLocalRoutedParams {
  ErgoBoundaryParams b;
  const bf16_t* routed;  // [num_tokens, hidden_size]
};

/**
 * \brief Ergo's MoE boundary (`ergo_moe_out_norm_residual_norm`) when only the shared expert's partial needs the
 *        all-reduce (MegaMoE layers, SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): the AR row is `kHiddenSize` wide and
 *        holds `allreduce(shared)`; `routed` is this rank's complete routed row (MegaMoE returns every token's row on
 *        every rank), read locally. Then the arithmetic of `ErgoMoeOutNormResidualNorm`:
 *        `branch = bf16(routed + bf16(shared / rms(shared) * sw))`, then `ErgoNormResidualNorm` of the branch.
 */
template <uint32_t kHiddenSize>
struct ErgoMoeOutLocalRoutedNormResidualNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 3>;
  using Params = ErgoLocalRoutedParams;

  // Constructed after the kernel's `griddepcontrol.wait`, so the routed rows of the preceding MegaMoE launch are
  // complete here.
  SGL_DEVICE ErgoMoeOutLocalRoutedNormResidualNorm(const Params& p, uint32_t /*row*/, uint32_t col, uint32_t vid)
      : m_params(p.b), m_vid(vid) {
    m_routed.load(assume_global(p.routed), vid);
    m_shared_norm_weight.load(p.b.shared_norm_weight, col);
    m_in.residual.load(p.b.residual, vid);
    m_in.branch_norm_weight.load(p.b.branch_norm_weight, col);
    m_in.branch_coefficient.load(p.b.branch_coefficient, col);
    m_in.residual_coefficient.load(p.b.residual_coefficient, col);
    m_in.next_norm_weight.load(p.b.next_norm_weight, col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    const auto shared = ergo::F8::from_bf16(x);
    const float shared_sum = smem.sum(shared.square_sum(), 0);
    const float rms = ergo::sqrt_approx(__fadd_rn(ergo::div_full(shared_sum, float(kHiddenSize)), m_params.eps));
    const auto routed = ergo::F8::from_bf16(m_routed);
    ergo::F8 branch;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const float s = float(bf16_t(__fmul_rn(ergo::div_full(shared.v[i], rms), m_shared_norm_weight.v[i])));
      branch.v[i] = float(bf16_t(__fadd_rn(routed.v[i], s)));
    }
    const float r = ergo::rms_factor<kHiddenSize>(smem.sum(branch.square_sum(), 1), m_params.eps);
    const auto residual = ergo::blend(branch, r, m_in);
    residual.store(m_params.residual_out, m_vid);
    const float r2 = ergo::rms_factor<kHiddenSize>(smem.sum(residual.square_sum(), 2), m_params.eps);
    ergo::next_norm(residual, r2, m_in.next_norm_weight).store(m_params.next_input, m_vid);
  }

 private:
  const ErgoBoundaryParams& m_params;
  uint32_t m_vid;
  Vec m_routed;
  ergo::F8 m_shared_norm_weight;
  ergo::BlendInputs m_in;
};

}  // namespace sglang::device::distributed::push
