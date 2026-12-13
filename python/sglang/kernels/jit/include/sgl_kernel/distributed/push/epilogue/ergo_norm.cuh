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
