// PKERN8 QP2: qsa_index_q_prep_kernel with one warp per token instead of one 4-warp CTA per token
// (SGLANG_Q38_QPREP_WARP, NeoX RoPE, 4 index heads). Each lane computes exactly the values of the stock kernel's lane
// (same loads, the same per-thread sums of squares and warp butterfly, the same per-element casts), so the outputs are
// bitwise equal. What changes: the four heads' rows and the raw K row are loaded together, the token's positions sit in
// shared memory (the stock pos[axis_map[d]] indexes a local array, which spills), and each cos/sin pair is loaded once
// for the four heads.
#include "qsa_indexer.cuh"

namespace sglang {

template <typename T, typename TOut, int kHeadDim, bool kUsePDL, int kHeads, int kWarps>
__global__ __launch_bounds__(kWarps * 32) void qsa_index_q_prep_warp_kernel(
    const QsaIndexQPrepParams __grid_constant__ params, const int64_t num_tokens) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  constexpr uint32_t kNormThreads = kHeadDim / 8;
  using vec_t = AlignedVector<T, kPerLane>;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  __shared__ T smem_rows[kWarps][kHeads][kHeadDim];
  __shared__ int64_t smem_pos[kWarps][3];

  device::PDLWaitPrimary<kUsePDL>();
  if (token < num_tokens) {
    const int64_t qk_row = token * params.qk_stride;
    const T* x0 = static_cast<const T*>(params.qk) + qk_row;
    // every load of the token first
    vec_t xv[kHeads], wv, kv;
    AlignedVector<T, 4> va[kHeads], vb[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      xv[h].load(x0 + h * kHeadDim, lane);
      if (lane < kNormThreads) {
        va[h].load(x0 + h * kHeadDim, lane * 2);
        vb[h].load(x0 + h * kHeadDim, lane * 2 + 1);
      }
    }
    wv.load(static_cast<const T*>(params.weight), lane);
    kv.load(x0 + params.num_q_heads * kHeadDim, lane);
    const int64_t loc = params.cache_loc[token];
    if (lane < 3) {
      const int64_t ax = static_cast<int64_t>(lane) < params.num_axes ? lane : 0;
      smem_pos[warp][lane] = params.positions[ax * params.positions_stride + token];
    }
    // gemma norm per head: qsa_gemma_norm_row's arithmetic
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      float ss = 0.0f;
      if (lane < kNormThreads) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float f = static_cast<float>(va[h][i]);
          ss += f * f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float f = static_cast<float>(vb[h][i]);
          ss += f * f;
        }
      }
      ss = warp::reduce_sum(ss);
      const float nf = math::rsqrt(ss / kHeadDim + params.eps);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const float wf = static_cast<float>(wv[i]);
        smem_rows[warp][h][lane * kPerLane + i] = DTypeTrait<T>::from(static_cast<float>(xv[h][i]) * nf * (1.0f + wf));
      }
    }
    __syncwarp();
    // NeoX (M)RoPE: qsa_mrope_apply's arithmetic, one cos/sin pair per element for all heads
    const int32_t rotary_dim = params.rotary_dim;
    const int32_t half = rotary_dim / 2;
    out_vec_t ov[kHeads];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
      if (d < rotary_dim) {
        const bool lo = d < half;
        const int32_t j = lo ? d : d - half;  // the pair's cos/sin index
        const int32_t p = lo ? d + half : d - half;
        const float* row = params.cos_sin_cache + smem_pos[warp][params.axis_map[j]] * rotary_dim;
        const float c = eager_round<T>(row[j]);
        const float s = eager_round<T>(row[half + j]);
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
          const float nd = static_cast<float>(smem_rows[warp][h][d]);
          const float np = static_cast<float>(smem_rows[warp][h][p]);
          const T o = lo ? DTypeTrait<T>::from(eager_round<T>(nd * c) - eager_round<T>(np * s))
                         : DTypeTrait<T>::from(eager_round<T>(nd * c) + eager_round<T>(np * s));
          ov[h][i] = qsa_storage_cast<TOut>(o);
        }
      } else {
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
          ov[h][i] = qsa_storage_cast<TOut>(smem_rows[warp][h][d]);
        }
      }
    }
    TOut* out_tok = static_cast<TOut*>(params.q_out) + token * params.q_heads_padded * kHeadDim;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      ov[h].store(out_tok + h * kHeadDim, lane);
    }
    for (int32_t h = kHeads; h < params.q_heads_padded; ++h) {
      out_vec_t zv;
      zv.fill(DTypeTrait<TOut>::from(0.0f));
      zv.store(out_tok + h * kHeadDim, lane);
    }
    kv.store(static_cast<T*>(params.key_state_buffer) + loc * kHeadDim, lane);
    if (lane < 3) {
      params.rope_position_buffer[loc * 3 + lane] = smem_pos[warp][lane];
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <typename T, typename TOut, int kHeadDim, bool kUsePDL, int kWarps>
void qsa_index_q_prep_warp(
    tvm::ffi::TensorView qk,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView axis_map,
    tvm::ffi::TensorView positions,
    int64_t num_axes,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView key_state_buffer,
    tvm::ffi::TensorView rope_position_buffer,
    int64_t num_q_heads,
    int64_t rotary_dim,
    float eps) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  constexpr int64_t D = kHeadDim;
  constexpr int kHeads = 4;

  CHECK_HOST(num_q_heads == kHeads) << "qsa_index_q_prep_warp: needs 4 index heads, got " << num_q_heads;
  TensorMatcher({tokens, (num_q_heads + 1) * D}).with_dtype<T>().with_device(device).with_strides({-1, 1}).verify(qk);
  auto heads_padded = SymbolicSize{"heads_padded"};
  TensorMatcher({tokens, heads_padded, D}).with_dtype<TOut>().with_device(device).verify(q_out);
  TensorMatcher({D}).with_dtype<T>().with_device(device).verify(weight);
  auto cache_rows = SymbolicSize{"cos_sin_cache_rows"};
  TensorMatcher({cache_rows, rotary_dim}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({rotary_dim / 2}).with_dtype<int32_t>().with_device(device).verify(axis_map);
  TensorMatcher({num_axes, tokens}).with_dtype<int64_t>().with_device(device).with_strides({-1, 1}).verify(positions);
  TensorMatcher({tokens}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  auto slots = SymbolicSize{"state_slots"};
  TensorMatcher({slots, D}).with_dtype<T>().with_device(device).verify(key_state_buffer);
  TensorMatcher({slots, 3}).with_dtype<int64_t>().with_device(device).verify(rope_position_buffer);

  const int64_t num_tokens = tokens.unwrap();
  const int64_t q_heads_padded = heads_padded.unwrap();
  CHECK_HOST(num_tokens > 0) << "qsa_index_q_prep_warp: no tokens";
  CHECK_HOST(num_axes == 1 || num_axes == 3) << "qsa_index_q_prep_warp: positions must have 1 or 3 axes";
  CHECK_HOST(q_heads_padded >= num_q_heads) << "qsa_index_q_prep_warp: padded heads < num_q_heads";
  CHECK_HOST(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= D) << "qsa_index_q_prep_warp: bad rotary_dim";

  const auto params = QsaIndexQPrepParams{
      .qk = qk.data_ptr(),
      .q_out = q_out.data_ptr(),
      .weight = weight.data_ptr(),
      .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
      .axis_map = static_cast<const int32_t*>(axis_map.data_ptr()),
      .positions = static_cast<const int64_t*>(positions.data_ptr()),
      .cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
      .key_state_buffer = key_state_buffer.data_ptr(),
      .rope_position_buffer = static_cast<int64_t*>(rope_position_buffer.data_ptr()),
      .positions_stride = positions.stride(0),
      .qk_stride = qk.stride(0),
      .num_axes = static_cast<int32_t>(num_axes),
      .num_q_heads = static_cast<int32_t>(num_q_heads),
      .q_heads_padded = static_cast<int32_t>(q_heads_padded),
      .rotary_dim = static_cast<int32_t>(rotary_dim),
      .eps = eps,
  };
  const uint32_t grid = static_cast<uint32_t>((num_tokens + kWarps - 1) / kWarps);
  LaunchKernel(grid, kWarps * 32, device.unwrap())
      .enable_pdl(kUsePDL)(qsa_index_q_prep_warp_kernel<T, TOut, kHeadDim, kUsePDL, kHeads, kWarps>, params, num_tokens);
}

}  // namespace sglang
