#pragma once

#include <sgl_kernel/type.cuh>

#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/distributed/pull/epilogue/common.cuh>

#include <cstdint>

namespace sglang::device::distributed::pull {

/// Add this rank's residual in fp32. Keep a bf16 copy for the next layer and normalize the unrounded sum.
template <uint32_t kHiddenSize>
struct ResidualRMSNorm {
  using Tile = RowTile<kHiddenSize, 8>;
  using Vec = VecStorage<bf16_t>;
  static constexpr uint32_t kNumSums = 1;
  static constexpr uint32_t kVecs = Tile::kVecsPerThread;

  struct Params {
    bf16_t* residual;
    const bf16_t* norm_weight;
    uint8_t* out_mc;
    float eps;
  };

  struct Inputs {
    Vec residual[kVecs];
  };

  SGL_DEVICE explicit ResidualRMSNorm(const Params& p) : m_params(p) {
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      m_weight[i].load(assume_global(p.norm_weight), threadIdx.x + i * Tile::kNumThreads);
    }
  }

  template <uint32_t kNumRows>
  SGL_DEVICE Inputs prefetch(RowGroup group) const {
    static_assert(kNumRows == 1);
    Inputs in;
    const auto base = group.template local_vec<Tile::kRowVecs>(0);
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      in.residual[i].load(assume_global(m_params.residual), base + i * Tile::kNumThreads);
    }
    return in;
  }

  template <uint32_t kNumRows, typename Smem>
  SGL_DEVICE void store(RowGroup group, const Vec (&x)[kVecs], const Inputs& in, Smem& smem, uint32_t phase) const {
    static_assert(kNumRows == 1);
    // Match the SM90 fused add + RMSNorm reduction at H=4096: 64 FMAs per thread, ascending XOR, two warp sums.
    fp32x2_t values[kVecs][kVecPairs<bf16_t>];
    float square[1] = {};
    const auto local = group.template local_vec<Tile::kRowVecs>(0);
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      Vec updated;
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        const auto a = cast<fp32x2_t>(x[i][j]);
        const auto r = cast<fp32x2_t>(in.residual[i][j]);
        const auto h = fp32x2_t{a.x + r.x, a.y + r.y};
        values[i][j] = h;
        square[0] = __fmaf_rn(h.x, h.x, square[0]);
        square[0] = __fmaf_rn(h.y, h.y, square[0]);
        updated[j] = cast<bf16x2_t>(h);
      }
      updated.store(assume_global(m_params.residual), local + i * Tile::kNumThreads);
    }
    smem.template publish<1, 1, kWarpThreads>(square, phase);
    const float inv = rms_factor(smem.total(0, phase), 1.0f / kHiddenSize, m_params.eps);
    const auto global = group.template vec<Tile::kRowVecs>(0);
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      Vec y;
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        const auto w = cast<fp32x2_t>(m_weight[i][j]);
        const auto h = values[i][j];
        y[j] = cast<bf16x2_t>(fp32x2_t{h.x * inv * w.x, h.y * inv * w.y});
      }
      ptx::st_multimem_16B(y, m_params.out_mc, global + i * Tile::kNumThreads);
    }
  }

 private:
  const Params& m_params;
  Vec m_weight[kVecs];
};

}  // namespace sglang::device::distributed::pull
