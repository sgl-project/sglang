#pragma once

#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/push/epilogue/common.cuh>

#include <cstdint>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView, tvm::ffi::Optional;

/**
 * \brief Mistral 5 wide-residual epilogue: updates `kNumStreams` FP32 residual streams with the all-reduced BF16
 *        vector `x` (+ optional replicated `extra_update`), then computes 1 or 2 weighted stream reads + RMSNorm
 *        (+ optional FlashInfer 128x4 swizzled MXFP8 quantization of read 1).
 *
 * All input loads (previous FP32 streams, optional `extra_update`, scalar weights, and RMSNorm weights) and any
 * tail-row MXFP8 scale zeroing are issued in the constructor, overlapping the NVLink exchange.
 */
template <
    uint32_t kHiddenSize,
    uint32_t kNumStreams,
    bool kHasExtra,
    bool kRead2,
    bool kStoreNormed1,
    bool kQuant1>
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
  static constexpr uint32_t kTileBytes = (kHiddenSize / 32) * 128;
  static constexpr uint32_t kTileWords = kTileBytes / 4;
  static_assert(kStoreNormed1 || kQuant1, "read 1 must emit BF16, MXFP8, or both");
  static_assert(!kQuant1 || kHiddenSize % 128 == 0, "MXFP8 128x4 scale swizzle requires hidden_size % 128 == 0");

  struct Params {
    const float* streams;        // [rows, kNumStreams * kHiddenSize]
    float* out_streams;          // [rows, kNumStreams * kHiddenSize] (may alias streams)
    const bf16_t* extra_update;  // [rows, kHiddenSize] (kHasExtra)
    const float* write_scale;    // [kNumStreams]
    const float* retention;      // [kNumStreams]
    const float* read_weight1;   // [kNumStreams]
    const bf16_t* norm_weight1;  // [kHiddenSize]
    float eps1;
    bf16_t* out1;                // [rows, kHiddenSize] (kStoreNormed1)
    fp8_e4m3_t* q1;              // [rows, kHiddenSize] (kQuant1)
    uint8_t* sf1;                // [num_m_tiles * kTileBytes] (kQuant1)
    const float* read_weight2;   // [kNumStreams] (kRead2)
    const bf16_t* norm_weight2;  // [kHiddenSize] (kRead2)
    float eps2;                  // (kRead2)
    bf16_t* out2;                // [rows, kHiddenSize] (kRead2)
    uint32_t num_tokens;
  };

  SGL_DEVICE WideResidual(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    load_inputs();
    if constexpr (kQuant1) zero_scale_padding();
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
        u[2 * j] = xv.x + ev.x;
        u[2 * j + 1] = xv.y + ev.y;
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
      updated.store(assume_global(m_params.out_streams), stream_vec_idx);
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
      lo.store(assume_global(m_params.out_streams), stream_vec_idx * 2);
      hi.store(assume_global(m_params.out_streams), stream_vec_idx * 2 + 1);
#endif
    }

    Vec y1;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      y1[j] = cast<bf16x2_t>(fp32x2_t{mix1[2 * j], mix1[2 * j + 1]});
    }
    const auto normed1 = smem.rms_norm(y1, m_norm_weight1, m_params.eps1, 1.0f / kHiddenSize, 0);
    if constexpr (kStoreNormed1) {
      normed1.store(assume_global(m_params.out1), m_vid);
    }
    if constexpr (kQuant1) {
      quantize1(normed1);
    }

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
      TensorView out_streams,
      Optional<TensorView> extra_update,
      TensorView write_scale,
      TensorView retention,
      TensorView read_weight1,
      TensorView norm_weight1,
      float eps1,
      Optional<TensorView> out1,
      Optional<TensorView> q1,
      Optional<TensorView> sf1,
      Optional<TensorView> read_weight2,
      Optional<TensorView> norm_weight2,
      float eps2,
      Optional<TensorView> out2) {
    CHECK_HOST(extra_update.has_value() == kHasExtra);
    CHECK_HOST(out1.has_value() == kStoreNormed1);
    CHECK_HOST(q1.has_value() == kQuant1 && sf1.has_value() == kQuant1);
    CHECK_HOST(read_weight2.has_value() == kRead2 && norm_weight2.has_value() == kRead2 && out2.has_value() == kRead2);

    using host::TensorMatcher;
    auto& T = shape.m_tokens;
    auto& device = shape.m_device;
    TensorMatcher({T, static_cast<int64_t>(kNumStreams) * kHiddenSize})
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(kStreamAlign)
        .verify(streams)
        .verify(out_streams);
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
    if constexpr (kStoreNormed1) {
      shape.verify_tensor(*out1, kHiddenSize);
    }
    const auto num_tokens = shape.get_num_tokens();
    if constexpr (kQuant1) {
      const int64_t num_m_tiles = (static_cast<int64_t>(num_tokens) + 127) / 128;
      TensorMatcher({T, kHiddenSize})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device)
          .ensure_alignment(8)
          .verify(*q1);
      TensorMatcher({num_m_tiles * static_cast<int64_t>(kTileBytes)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(*sf1);
    }
    if constexpr (kRead2) {
      TensorMatcher({static_cast<int64_t>(kNumStreams)})
          .with_dtype<fp32_t>()
          .with_device(device)
          .verify(*read_weight2);
      shape.verify_weight(*norm_weight2, kHiddenSize);
      shape.verify_tensor(*out2, kHiddenSize);
    }

    return {
        .streams = get_pointer<const float>(streams),
        .out_streams = get_pointer<float>(out_streams),
        .extra_update = get_pointer<const bf16_t>(extra_update),
        .write_scale = get_pointer<const float>(write_scale),
        .retention = get_pointer<const float>(retention),
        .read_weight1 = get_pointer<const float>(read_weight1),
        .norm_weight1 = get_pointer<const bf16_t>(norm_weight1),
        .eps1 = eps1,
        .out1 = get_pointer<bf16_t>(out1),
        .q1 = get_pointer<fp8_e4m3_t>(q1),
        .sf1 = get_pointer<uint8_t>(sf1),
        .read_weight2 = get_pointer<const float>(read_weight2),
        .norm_weight2 = get_pointer<const bf16_t>(norm_weight2),
        .eps2 = eps2,
        .out2 = get_pointer<bf16_t>(out2),
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
  }

 private:
  SGL_DEVICE void zero_scale_padding() const {
    const uint32_t num_m_tiles = (m_params.num_tokens + 127) / 128;
    const uint32_t last_tile = num_m_tiles - 1;
    const uint32_t tile_row_base = last_tile * 128;
    auto* scales = reinterpret_cast<uint32_t*>(assume_global(m_params.sf1)) + last_tile * kTileWords;
    const uint32_t stride = m_params.num_tokens * kRowVecs;
    for (uint32_t w = m_row * kRowVecs + m_col; w < kTileWords; w += stride) {
      const uint32_t swizzled = w % 128;
      if (tile_row_base + (swizzled / 4) + (swizzled % 4) * 32 >= m_params.num_tokens) {
        scales[w] = 0;
      }
    }
  }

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

  SGL_DEVICE void quantize1(const Vec& value) const {
    fp32x2_t v[kVecPairs<bf16_t>];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      v[j] = cast<fp32x2_t>(value[j]);
      amax = fmaxf(amax, fmaxf(fabsf(v[j].x), fabsf(v[j].y)));
    }
    amax = warp::reduce_max</*kStart=*/1, /*kFinish=*/4>(amax);
    const float normalized = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(normalized);
    const uint32_t exponent = (bits >> 23) & 255;
    const uint32_t mantissa = bits & 0x7fffff;
    const bool bump = mantissa != 0 && !(exponent == 0 && mantissa <= 0x400000);
    const uint32_t sf = normalized <= 0 ? 0 : min(exponent + uint32_t(bump), 254u);
    const float inv_scale = __uint_as_float(sf == 0 ? 0 : (254 - sf) << 23);
    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      q[j] = to_fp8_e4m3(fp32x2_t{v[j].x * inv_scale, v[j].y * inv_scale});
    }
    q.store(assume_global(m_params.q1), m_vid);
    if (m_col % 4 == 0) {
      const uint32_t g = m_col / 4;
      const uint32_t m_tile = m_row / 128;
      const uint32_t m_in = m_row % 128;
      m_params.sf1
          [m_tile * kTileBytes + (g / 4) * 512 + ((m_in % 32) * 4 + (m_in / 32)) * 4 + (g % 4)] =
          static_cast<uint8_t>(sf);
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

static_assert(Epilogue<WideResidual<3072, 3, false, false, true, false>>);
static_assert(Epilogue<WideResidual<5632, 3, true, true, true, false>>);

}  // namespace sglang::device::distributed::push
