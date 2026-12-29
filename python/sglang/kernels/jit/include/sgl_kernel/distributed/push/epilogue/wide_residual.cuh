#pragma once

#include <sgl_kernel/distributed/push/epilogue/common.cuh>

#include <cstdint>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView, tvm::ffi::Optional;

/**
 * \brief Mistral 5 wide-residual epilogue: updates `kNumStreams` FP32 residual streams with the all-reduced BF16
 *        vector `x` (+ optional replicated `extra_update`), then computes 1 or 2 weighted stream reads + RMSNorm.
 * Input loads in the constructor overlap the NVLink exchange.
 */
template <uint32_t kHiddenSize, uint32_t kNumStreams, bool kHasExtra, bool kRead2>
struct WideResidual {
 public:
  using Vec = VecStorage<bf16_t>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  using StreamVec = AlignedVector<float, 8>;
  static constexpr uint32_t kStreamAlign = 32;
#else
  using StreamHalf = AlignedVector<float, 4>;
  static constexpr uint32_t kStreamAlign = 16;
#endif
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, kRead2 ? 2 : 1>;

  static constexpr uint32_t kRowVecs = kHiddenSize / 8;

  struct Params {
    float* streams;              // [rows, kNumStreams * kHiddenSize]
    const bf16_t* extra_update;  // [rows, kHiddenSize] (kHasExtra)
    const float* write_scale;    // [kNumStreams]
    const float* retention;      // [kNumStreams]
    const float* read_weight1;   // [kNumStreams]
    const bf16_t* norm_weight1;  // [kHiddenSize]
    float eps1;
    bf16_t* out1;                // [rows, kHiddenSize]
    const float* read_weight2;   // [kNumStreams] (kRead2)
    const bf16_t* norm_weight2;  // [kHiddenSize] (kRead2)
    float eps2;                  // (kRead2)
    bf16_t* out2;                // [rows, kHiddenSize] (kRead2)
  };

  SGL_DEVICE WideResidual(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    load_inputs();
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();

    float u[8];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto xv = cast<fp32x2_t>(x[j]);
      if constexpr (kHasExtra) {
        const auto ev = cast<fp32x2_t>(m_extra[j]);
        // Match the BF16 shared + routed sum before the FP32 residual update.
        const auto sum = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{xv.x + ev.x, xv.y + ev.y}));
        u[2 * j] = sum.x;
        u[2 * j + 1] = sum.y;
      } else {
        u[2 * j] = xv.x;
        u[2 * j + 1] = xv.y;
      }
    }

    float mix1[8] = {};
    float mix2[8] = {};
#pragma unroll
    for (uint32_t s = 0; s < kNumStreams; ++s) {
      const float ws = m_write_scale[s];
      const float rt = m_retention[s];
      const float rw1 = m_read_weight1[s];
      const float rw2 = kRead2 ? m_read_weight2[s] : 0.0f;
      const int64_t stream_vec_idx = (static_cast<int64_t>(m_row) * kNumStreams + s) * kRowVecs + m_col;
#if SGL_ARCH_BLACKWELL_OR_GREATER
      StreamVec updated;
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const float val = fmaf(u[i], ws, m_streams[s][i] * rt);
        updated[i] = val;
        mix1[i] = fmaf(rw1, val, mix1[i]);
        if constexpr (kRead2) mix2[i] = fmaf(rw2, val, mix2[i]);
      }
      updated.store(assume_global(m_params.streams), stream_vec_idx);
#else
      StreamHalf lo, hi;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const float v0 = fmaf(u[i], ws, m_streams_lo[s][i] * rt);
        const float v1 = fmaf(u[i + 4], ws, m_streams_hi[s][i] * rt);
        lo[i] = v0;
        hi[i] = v1;
        mix1[i] = fmaf(rw1, v0, mix1[i]);
        mix1[i + 4] = fmaf(rw1, v1, mix1[i + 4]);
        if constexpr (kRead2) {
          mix2[i] = fmaf(rw2, v0, mix2[i]);
          mix2[i + 4] = fmaf(rw2, v1, mix2[i + 4]);
        }
      }
      lo.store(assume_global(m_params.streams), stream_vec_idx * 2);
      hi.store(assume_global(m_params.streams), stream_vec_idx * 2 + 1);
#endif
    }

    Vec y1;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      y1[j] = cast<bf16x2_t>(fp32x2_t{mix1[2 * j], mix1[2 * j + 1]});
    }
    const auto normed1 = smem.rms_norm(y1, m_norm_weight1, m_params.eps1, 1.0f / kHiddenSize, 0);
    normed1.store(assume_global(m_params.out1), m_vid);

    if constexpr (kRead2) {
      Vec y2;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        y2[j] = cast<bf16x2_t>(fp32x2_t{mix2[2 * j], mix2[2 * j + 1]});
      }
      const auto normed2 = smem.rms_norm(y2, m_norm_weight2, m_params.eps2, 1.0f / kHiddenSize, 1);
      normed2.store(assume_global(m_params.out2), m_vid);
    }
  }

  static Params make_params(
      CallShape& shape,
      TensorView streams,
      Optional<TensorView> extra_update,
      TensorView write_scale,
      TensorView retention,
      TensorView read_weight1,
      TensorView norm_weight1,
      float eps1,
      TensorView out1,
      Optional<TensorView> read_weight2,
      Optional<TensorView> norm_weight2,
      float eps2,
      Optional<TensorView> out2) {
    CHECK_HOST(extra_update.has_value() == kHasExtra);
    CHECK_HOST(read_weight2.has_value() == kRead2 && norm_weight2.has_value() == kRead2 && out2.has_value() == kRead2);

    using host::TensorMatcher;
    auto& T = shape.m_tokens;
    auto& device = shape.m_device;
    TensorMatcher({T, static_cast<int64_t>(kNumStreams) * kHiddenSize})
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(kStreamAlign)
        .verify(streams);
    if constexpr (kHasExtra) {
      shape.verify_tensor(*extra_update, kHiddenSize);
    }
    TensorMatcher({static_cast<int64_t>(kNumStreams)})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(write_scale)
        .verify(retention)
        .verify(read_weight1);
    shape.verify_weight(norm_weight1, kHiddenSize);
    shape.verify_tensor(out1, kHiddenSize);
    if constexpr (kRead2) {
      TensorMatcher({static_cast<int64_t>(kNumStreams)}).with_dtype<fp32_t>().with_device(device).verify(*read_weight2);
      shape.verify_weight(*norm_weight2, kHiddenSize);
      shape.verify_tensor(*out2, kHiddenSize);
    }

    return {
        .streams = get_pointer<float>(streams),
        .extra_update = get_pointer<const bf16_t>(extra_update),
        .write_scale = get_pointer<const float>(write_scale),
        .retention = get_pointer<const float>(retention),
        .read_weight1 = get_pointer<const float>(read_weight1),
        .norm_weight1 = get_pointer<const bf16_t>(norm_weight1),
        .eps1 = eps1,
        .out1 = get_pointer<bf16_t>(out1),
        .read_weight2 = get_pointer<const float>(read_weight2),
        .norm_weight2 = get_pointer<const bf16_t>(norm_weight2),
        .eps2 = eps2,
        .out2 = get_pointer<bf16_t>(out2),
    };
  }

 private:
  SGL_DEVICE void load_inputs() {
#pragma unroll
    for (uint32_t s = 0; s < kNumStreams; ++s) {
      const int64_t stream_vec_idx = (static_cast<int64_t>(m_row) * kNumStreams + s) * kRowVecs + m_col;
#if SGL_ARCH_BLACKWELL_OR_GREATER
      m_streams[s].load(assume_global(m_params.streams), stream_vec_idx);
#else
      m_streams_lo[s].load(assume_global(m_params.streams), stream_vec_idx * 2);
      m_streams_hi[s].load(assume_global(m_params.streams), stream_vec_idx * 2 + 1);
#endif
      m_write_scale[s] = assume_global(m_params.write_scale)[s];
      m_retention[s] = assume_global(m_params.retention)[s];
      m_read_weight1[s] = assume_global(m_params.read_weight1)[s];
      if constexpr (kRead2) {
        m_read_weight2[s] = assume_global(m_params.read_weight2)[s];
      }
    }
    if constexpr (kHasExtra) {
      m_extra.load(assume_global(m_params.extra_update), m_vid);
    }
    m_norm_weight1.load(assume_global(m_params.norm_weight1), m_col);
    if constexpr (kRead2) {
      m_norm_weight2.load(assume_global(m_params.norm_weight2), m_col);
    }
  }

  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  StreamVec m_streams[kNumStreams];
#else
  StreamHalf m_streams_lo[kNumStreams];
  StreamHalf m_streams_hi[kNumStreams];
#endif
  float m_write_scale[kNumStreams];
  float m_retention[kNumStreams];
  float m_read_weight1[kNumStreams];
  float m_read_weight2[kNumStreams];
  Vec m_extra;
  Vec m_norm_weight1;
  Vec m_norm_weight2;
};

static_assert(Epilogue<WideResidual<3072, 3, false, false>>);
static_assert(Epilogue<WideResidual<5632, 3, true, true>>);

}  // namespace sglang::device::distributed::push
