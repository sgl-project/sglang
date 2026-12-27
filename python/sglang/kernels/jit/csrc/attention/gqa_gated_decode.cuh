/**
 * \brief Single-token gated GQA decode over a static KV cache: QK norm, partial RoPE, KV write, attention, gate.
 *
 * proj: [1, 2 * H * 256 + 2 * KV * 256] bf16, laid out as [(q, gate) per head, k, v].
 * k_cache, v_cache: [1, KV, L, 256] bf16. Row slot is written, and rows [0, slot] are attended.
 * q_norm, k_norm: [256] fp32, applied as rms_norm(x) * (1 + weight). cos, sin: [1, R] fp32, pairing dims i and i + R.
 * out: [1, H * 256] bf16, sigmoid(gate) * attention.
 *
 * The split kernel gives each block one (key head, split) and all query heads of that key head, so a cached row is
 * read once. A warp attends to kBatch rows at a time, and lane j holds the score of row j / kGroup and head j % kGroup.
 * The merge kernel combines the splits of one query head per block.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct GqaGatedDecodeParams {
  const bf16_t* __restrict__ proj;
  const fp32_t* __restrict__ q_norm;
  const fp32_t* __restrict__ k_norm;
  const fp32_t* __restrict__ cos;
  const fp32_t* __restrict__ sin;
  bf16_t* __restrict__ k_cache;
  bf16_t* __restrict__ v_cache;
  const int64_t* __restrict__ slot;
  fp32_t* __restrict__ partial;  // [H, kSplits, 256]
  float2* __restrict__ weight;   // [H, kSplits], (max score, sum of exp(score - max))
  bf16_t* __restrict__ out;
  int64_t cache_len;
  uint32_t num_kv_heads;
  uint32_t num_heads;
  uint32_t rope_half;
  float eps;
};

namespace device::gqa_gated_decode {

inline constexpr uint32_t kDim = 256;
inline constexpr uint32_t kVec = kDim / kWarpThreads;
inline constexpr uint32_t kBatch = 8;        // rows a warp attends to at once
inline constexpr float kNoScore = -1.0e30f;  // finite, so merging empty splits yields zero weight without NaN
using vec_t = AlignedVector<bf16x2_t, kVec / 2>;
using fvec_t = AlignedVector<fp32x2_t, 2>;

/// Reduce over the lanes that share lane % kStride within kSize lanes.
template <uint32_t kStride, uint32_t kSize, typename F>
SGL_DEVICE float reduce_stride(float value, const F& op) {
#pragma unroll
  for (uint32_t i = kStride; i < kSize; i *= 2)
    value = op(value, __shfl_xor_sync(warp::kFullMask, value, i));
  return value;
}

}  // namespace device::gqa_gated_decode

template <uint32_t kGroup, uint32_t kSplits, uint32_t kWarps, bool kUsePDL>
__global__ void __launch_bounds__(kWarps* device::kWarpThreads)
    gqa_gated_decode_split_kernel(const __grid_constant__ GqaGatedDecodeParams params) {
  using namespace device;
  using namespace device::gqa_gated_decode;
  constexpr uint32_t kScores = kBatch * kGroup;
  constexpr uint32_t kStride = kSplits * kWarps;
  static_assert(kWarps > kGroup, "one warp per query head and one for the key");
  static_assert(kScores <= kWarpThreads && kWarps * kGroup <= kWarpThreads, "one lane per score and per warp state");
  const auto max_op = [](float x, float y) { return fmaxf(x, y); };
  const auto sum_op = [](float x, float y) { return x + y; };
  __shared__ alignas(16) float s_row[kGroup + 1][kDim];
  __shared__ float2 s_weight[kWarps][kGroup];
  __shared__ alignas(16) float s_value[kWarps][kGroup][kDim];

  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t kv = blockIdx.x / kSplits;
  const uint32_t split = blockIdx.x % kSplits;
  const uint32_t k_base = 2 * params.num_heads * kDim;
  const uint32_t v_base = k_base + params.num_kv_heads * kDim;
  bf16_t* k_rows = params.k_cache + kv * params.cache_len * kDim;
  bf16_t* v_rows = params.v_cache + kv * params.cache_len * kDim;

  // The norms do not depend on the previous kernel, so they load before the wait.
  const bool is_key = warp_id == kGroup;
  const uint32_t half_lanes = params.rope_half / kVec;
  const bool rotated = lane < 2 * half_lanes;
  fvec_t g[2];
  if (warp_id <= kGroup) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j)
      g[j].load(is_key ? params.k_norm : params.q_norm, 2 * lane + j);
  }
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
  const auto slot = static_cast<uint32_t>(*params.slot);

  // Row slot comes from proj, and its key is filled in once the block has built it.
  vec_t k[kBatch], v[kBatch];
  const auto load_rows = [&](uint32_t first) {
#pragma unroll
    for (uint32_t r = 0; r < kBatch; ++r) {
      const uint32_t t = first + r * kStride;
      k[r] = vec_t{};
      v[r] = vec_t{};
      if (t < slot) {
        k[r].load(k_rows + static_cast<int64_t>(t) * kDim, lane);
        v[r].load(v_rows + static_cast<int64_t>(t) * kDim, lane);
      } else if (t == slot) {
        v[r].load(params.proj + v_base + kv * kDim, lane);
      }
    }
  };
  uint32_t first = split * kWarps + warp_id;
  load_rows(first);

  if (warp_id <= kGroup) {
    const uint32_t src = is_key ? k_base + kv * kDim : 2 * (kv * kGroup + warp_id) * kDim;
    vec_t x;
    x.load(params.proj + src, lane);
    fvec_t c[2], s[2];
    if (rotated) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        c[j].load(params.cos, 2 * (lane % half_lanes) + j);
        s[j].load(params.sin, 2 * (lane % half_lanes) + j);
      }
    }
    float sum = 0.0f;
    fp32x2_t xf[kVec / 2];
#pragma unroll
    for (uint32_t i = 0; i < kVec / 2; ++i) {
      xf[i] = cast<fp32x2_t>(x[i]);
      sum = fmaf(xf[i].y, xf[i].y, fmaf(xf[i].x, xf[i].x, sum));
    }
    const float scale = 1.0f / sqrtf(warp::reduce_sum(sum) / static_cast<float>(kDim) + params.eps);
    const uint32_t partner = !rotated ? lane : lane < half_lanes ? lane + half_lanes : lane - half_lanes;
    const float sign = lane < half_lanes ? -1.0f : 1.0f;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e) {
        const fp32x2_t v = {xf[2 * j + e].x * scale * (1.0f + g[j][e].x), xf[2 * j + e].y * scale * (1.0f + g[j][e].y)};
        const float px = __shfl_sync(warp::kFullMask, v.x, partner);
        const float py = __shfl_sync(warp::kFullMask, v.y, partner);
        g[j][e] = v;
        if (rotated) {
          g[j][e].x = v.x * c[j][e].x + sign * px * s[j][e].x;
          g[j][e].y = v.y * c[j][e].y + sign * py * s[j][e].y;
        }
      }
      g[j].store(&s_row[warp_id][0], 2 * lane + j);
    }
  }
  __syncthreads();

  constexpr float kScale = 1.0f / 16.0f;  // 1 / sqrt(256)
  fp32x2_t q[kGroup][kVec / 2];
#pragma unroll
  for (uint32_t h = 0; h < kGroup; ++h) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      fvec_t v;
      v.load(&s_row[h][0], 2 * lane + j);
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e)
        q[h][2 * j + e] = {v[e].x * kScale, v[e].y * kScale};
    }
  }

  // Online softmax over batches. max and sum belong to head lane % kGroup.
  float max = kNoScore;
  float sum = 0.0f;
  fp32x2_t value[kGroup][kVec / 2] = {};
  while (true) {
    float score[kScores];
#pragma unroll
    for (uint32_t r = 0; r < kBatch; ++r) {
      if (first + r * kStride == slot) {
        fvec_t key[2];
        key[0].load(&s_row[kGroup][0], 2 * lane);
        key[1].load(&s_row[kGroup][0], 2 * lane + 1);
#pragma unroll
        for (uint32_t i = 0; i < kVec / 2; ++i)
          k[r][i] = cast<bf16x2_t>(key[i / 2][i % 2]);
        k[r].store(k_rows + static_cast<int64_t>(slot) * kDim, lane);
        v[r].store(v_rows + static_cast<int64_t>(slot) * kDim, lane);
      }
#pragma unroll
      for (uint32_t h = 0; h < kGroup; ++h)
        score[r * kGroup + h] = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kVec / 2; ++i) {
        const auto kf = cast<fp32x2_t>(k[r][i]);
#pragma unroll
        for (uint32_t h = 0; h < kGroup; ++h) {
          auto& s = score[r * kGroup + h];
          s = fmaf(kf.y, q[h][i].y, fmaf(kf.x, q[h][i].x, s));
        }
      }
    }
    const float total = warp::reduce_sum_scatter(score);
    const bool valid = first + lane % kScores / kGroup * kStride <= slot;
    const float next = fmaxf(max, reduce_stride<kGroup, kScores>(valid ? total : kNoScore, max_op));
    const float alpha = expf(max - next);
    const float p = valid ? expf(total - next) : 0.0f;
    max = next;
    sum = fmaf(sum, alpha, reduce_stride<kGroup, kScores>(p, sum_op));
#pragma unroll
    for (uint32_t h = 0; h < kGroup; ++h) {
      const float a = warp::broadcast(alpha, h);
#pragma unroll
      for (uint32_t i = 0; i < kVec / 2; ++i)
        value[h][i] = {value[h][i].x * a, value[h][i].y * a};
    }
#pragma unroll
    for (uint32_t r = 0; r < kBatch; ++r) {
      float ps[kGroup];
#pragma unroll
      for (uint32_t h = 0; h < kGroup; ++h)
        ps[h] = warp::broadcast(p, r * kGroup + h);
#pragma unroll
      for (uint32_t i = 0; i < kVec / 2; ++i) {
        const auto vf = cast<fp32x2_t>(v[r][i]);
#pragma unroll
        for (uint32_t h = 0; h < kGroup; ++h) {
          value[h][i] = {fmaf(ps[h], vf.x, value[h][i].x), fmaf(ps[h], vf.y, value[h][i].y)};
        }
      }
    }
    first += kBatch * kStride;
    if (first > slot) break;
    load_rows(first);
  }

  // Warp sums are relative to the maximum of their own warp, so rescale them before adding.
  if (lane < kGroup) s_weight[warp_id][lane] = {max, sum};
  __syncthreads();
  const float2 other = s_weight[lane / kGroup % kWarps][lane % kGroup];
  const float block_max = reduce_stride<kGroup, kWarps * kGroup>(other.x, max_op);
  const float alpha = expf(max - block_max);
#pragma unroll
  for (uint32_t h = 0; h < kGroup; ++h) {
    const float a = warp::broadcast(alpha, h);
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      fvec_t out;
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e)
        out[e] = {value[h][2 * j + e].x * a, value[h][2 * j + e].y * a};
      out.store(&s_value[warp_id][h][0], 2 * lane + j);
    }
  }
  if (warp_id == 0) {
    const float total = reduce_stride<kGroup, kWarps * kGroup>(other.y * expf(other.x - block_max), sum_op);
    if (lane < kGroup) params.weight[(kv * kGroup + lane) * kSplits + split] = {block_max, total};
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < kGroup * kDim / 4; i += kWarps * kWarpThreads) {
    fvec_t acc = {};
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      fvec_t x;
      x.load(&s_value[w][0][0], i);
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e)
        acc[e] = {acc[e].x + x[e].x, acc[e].y + x[e].y};
    }
    const uint32_t h = i / (kDim / 4);
    acc.store(params.partial + ((kv * kGroup + h) * kSplits + split) * kDim, i % (kDim / 4));
  }
}

template <uint32_t kSplits, bool kUsePDL>
__global__ void __launch_bounds__(device::gqa_gated_decode::kDim)
    gqa_gated_decode_merge_kernel(const __grid_constant__ GqaGatedDecodeParams params) {
  using namespace device;
  using namespace device::gqa_gated_decode;
  const uint32_t h = blockIdx.x;
  const uint32_t d = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  static_assert(kSplits == kWarpThreads, "one lane per split");
  const uint32_t lane = d % kWarpThreads;
  const float2 w = params.weight[h * kSplits + lane];
  const float gate = cast<fp32_t>(params.proj[(2 * h + 1) * kDim + d]);
  float v[kSplits];
#pragma unroll
  for (uint32_t s = 0; s < kSplits; ++s)
    v[s] = params.partial[(h * kSplits + s) * kDim + d];
  const float alpha = expf(w.x - warp::reduce_max(w.x));
  const float total = warp::reduce_sum(w.y * alpha);
  float value = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSplits; ++s)
    value = fmaf(v[s], warp::broadcast(alpha, s), value);
  params.out[h * kDim + d] = cast<bf16_t>(value / total * activation::sigmoid(gate));
}

template <uint32_t kGroup, uint32_t kSplits, uint32_t kWarps, bool kUsePDL>
struct GqaGatedDecodeKernel {
  static void
  run(const tvm::ffi::TensorView proj,
      const tvm::ffi::TensorView q_norm,
      const tvm::ffi::TensorView k_norm,
      const tvm::ffi::TensorView cos,
      const tvm::ffi::TensorView sin,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView slot,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    constexpr int64_t kDim = device::gqa_gated_decode::kDim;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto KV = SymbolicSize{"num_kv_heads"};
    auto L = SymbolicSize{"cache_len"};
    auto R = SymbolicSize{"rope_half"};
    TensorMatcher({1, KV, L, kDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(k_cache);
    TensorMatcher({1, KV, L, kDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(v_cache);
    const int64_t kv = KV.unwrap();
    const int64_t heads = kv * kGroup;
    TensorMatcher({1, 2 * (heads + kv) * kDim})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(proj);
    TensorMatcher({kDim}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(q_norm);
    TensorMatcher({kDim}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(k_norm);
    TensorMatcher({1, R}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(cos);
    TensorMatcher({1, R}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(sin);
    CHECK_HOST(2 * R.unwrap() <= kDim && R.unwrap() % device::gqa_gated_decode::kVec == 0)
        << R.unwrap() << " rotated pairs in a head of " << kDim;
    TensorMatcher({1}).with_dtype<int64_t>().with_device(device).verify(slot);
    TensorMatcher({heads, kSplits, kDim}).with_dtype<fp32_t>().with_device(device).verify(partial);
    TensorMatcher({heads, kSplits, 2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(8).verify(weight);
    TensorMatcher({1, heads * kDim}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto params = GqaGatedDecodeParams{
        .proj = static_cast<const bf16_t*>(proj.data_ptr()),
        .q_norm = static_cast<const fp32_t*>(q_norm.data_ptr()),
        .k_norm = static_cast<const fp32_t*>(k_norm.data_ptr()),
        .cos = static_cast<const fp32_t*>(cos.data_ptr()),
        .sin = static_cast<const fp32_t*>(sin.data_ptr()),
        .k_cache = static_cast<bf16_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<bf16_t*>(v_cache.data_ptr()),
        .slot = static_cast<const int64_t*>(slot.data_ptr()),
        .partial = static_cast<fp32_t*>(partial.data_ptr()),
        .weight = static_cast<float2*>(weight.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .cache_len = L.unwrap(),
        .num_kv_heads = static_cast<uint32_t>(kv),
        .num_heads = static_cast<uint32_t>(heads),
        .rope_half = static_cast<uint32_t>(R.unwrap()),
        .eps = static_cast<float>(eps),
    };
    const auto dl_device = device.unwrap();
    LaunchKernel(static_cast<uint32_t>(kv) * kSplits, kWarps * device::kWarpThreads, dl_device)
        .enable_pdl(kUsePDL)(gqa_gated_decode_split_kernel<kGroup, kSplits, kWarps, kUsePDL>, params);
    LaunchKernel(static_cast<uint32_t>(heads), static_cast<uint32_t>(kDim), dl_device)
        .enable_pdl(kUsePDL)(gqa_gated_decode_merge_kernel<kSplits, kUsePDL>, params);
  }
};

}  // namespace sglang
