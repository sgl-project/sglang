// SPDX-License-Identifier: Apache-2.0

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/impl/norm.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

struct JointQKVQKNormRopeParams {
  const void* __restrict__ img_q_ptr;
  const void* __restrict__ img_k_ptr;
  const void* __restrict__ img_v_ptr;
  const void* __restrict__ txt_q_ptr;
  const void* __restrict__ txt_k_ptr;
  const void* __restrict__ txt_v_ptr;
  const void* __restrict__ img_q_weight_ptr;
  const void* __restrict__ img_k_weight_ptr;
  const void* __restrict__ txt_q_weight_ptr;
  const void* __restrict__ txt_k_weight_ptr;
  const void* __restrict__ img_cache_ptr;
  const void* __restrict__ txt_cache_ptr;
  void* __restrict__ out_q_ptr;
  void* __restrict__ out_k_ptr;
  void* __restrict__ out_v_ptr;
  int64_t img_q_batch_stride_bytes;
  int64_t img_q_token_stride_bytes;
  int64_t img_k_batch_stride_bytes;
  int64_t img_k_token_stride_bytes;
  int64_t img_v_batch_stride_bytes;
  int64_t img_v_token_stride_bytes;
  int64_t txt_q_batch_stride_bytes;
  int64_t txt_q_token_stride_bytes;
  int64_t txt_k_batch_stride_bytes;
  int64_t txt_k_token_stride_bytes;
  int64_t txt_v_batch_stride_bytes;
  int64_t txt_v_token_stride_bytes;
  uint32_t batch_size;
  uint32_t img_tokens;
  uint32_t txt_tokens;
  uint32_t num_heads;
  float img_eps;
  float txt_eps;
};

template <uint32_t kCount, typename CacheDType>
SGL_DEVICE void joint_qkv_load_cache_run(const CacheDType* ptr, CacheDType (&out)[kCount]) {
  using namespace device;
  constexpr uint32_t kVecElems = 16 / sizeof(CacheDType) < kCount ? 16 / sizeof(CacheDType) : kCount;
  using CacheVec = AlignedVector<CacheDType, kVecElems>;
#pragma unroll
  for (uint32_t c = 0; c < kCount / kVecElems; ++c) {
    const auto vec = load_as<CacheVec>(ptr, c);
#pragma unroll
    for (uint32_t e = 0; e < kVecElems; ++e) {
      out[c * kVecElems + e] = vec[e];
    }
  }
}

template <typename DType, typename CacheDType>
SGL_DEVICE device::AlignedVector<packed_t<DType>, 4> apply_norm_interleaved_rope_fp32_half_warp(
    device::AlignedVector<packed_t<DType>, 4> vec,
    const device::AlignedVector<packed_t<DType>, 4>& weight_vec,
    const CacheDType (&cos_vals)[4],
    const CacheDType (&sin_vals)[4],
    float eps) {
  using namespace device;
  using Packed = packed_t<DType>;
  float elems[8];
  float part[2] = {0.0f, 0.0f};
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto [x0, x1] = cast<fp32x2_t>(vec[j]);
    elems[2 * j] = x0;
    elems[2 * j + 1] = x1;
    part[j / 2] += x0 * x0 + x1 * x1;
  }
  part[0] = warp::reduce_sum<16>(part[0]);
  part[1] = warp::reduce_sum<16>(part[1]);
  const float norm_factor = math::rsqrt((part[0] + part[1]) / 128.0f + eps);

#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto [w0, w1] = cast<fp32x2_t>(weight_vec[j]);
    elems[2 * j] *= norm_factor * w0;
    elems[2 * j + 1] *= norm_factor * w1;
  }

#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const float x = elems[2 * j];
    const float y = elems[2 * j + 1];
    const float c = cast<fp32_t>(cos_vals[j]);
    const float s = cast<fp32_t>(sin_vals[j]);
    elems[2 * j] = x * c - y * s;
    elems[2 * j + 1] = y * c + x * s;
  }

#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    vec[j] = cast<Packed, fp32x2_t>({elems[2 * j], elems[2 * j + 1]});
  }
  return vec;
}

/// \brief Single-pass bit-exact joint image/text QK-RMSNorm + interleaved RoPE + QKV concat.
/// One CTA handles one token across all heads so every warp reads the same contiguous
/// token slice and shares weights/cos-sin cache in L1. Bit-identical to running
/// apply_qk_norm_with_optional_rope(is_neox=False, round_norm_before_rope=False) on
/// image and text followed by joint_qkv_cat.
template <bool kUsePDL, typename DType, typename CacheDType, bool kHasTxtRope, uint32_t kWarpsPerBlock = 8>
__global__ void fused_joint_qkv_qknorm_rope_cta(const JointQKVQKNormRopeParams __grid_constant__ params) {
  using namespace device;

  constexpr int64_t kHeadDim = 128;
  constexpr int64_t kHeadBytes = kHeadDim * sizeof(DType);
  constexpr uint32_t kRowLanes = 16;
  constexpr int64_t kCosSinStrideBytes = kHeadDim * sizeof(CacheDType);
  using Packed = packed_t<DType>;
  using Storage = AlignedVector<Packed, 4>;

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t row_half = lane_id / kRowLanes;

  const uint32_t total_seq = params.img_tokens + params.txt_tokens;
  const uint32_t global_tok = blockIdx.x;
  const uint32_t b = global_tok / total_seq;
  const uint32_t tok = global_tok % total_seq;
  const bool is_img = tok < params.img_tokens;
  const uint32_t local_tok = is_img ? tok : (tok - params.img_tokens);
  const uint32_t H = params.num_heads;
  const int64_t out_tok_offset = static_cast<int64_t>(global_tok) * static_cast<int64_t>(H) * kHeadBytes;

  PDLWaitPrimary<kUsePDL>();

  const void* in_q_tok;
  const void* in_k_tok;
  const void* in_v_tok;
  Storage q_weight_vec;
  Storage k_weight_vec;
  CacheDType cos_vals[4];
  CacheDType sin_vals[4];
  float eps;

  if (is_img) {
    in_q_tok = pointer::offset(
        params.img_q_ptr,
        static_cast<int64_t>(b) * params.img_q_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.img_q_token_stride_bytes);
    in_k_tok = pointer::offset(
        params.img_k_ptr,
        static_cast<int64_t>(b) * params.img_k_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.img_k_token_stride_bytes);
    in_v_tok = pointer::offset(
        params.img_v_ptr,
        static_cast<int64_t>(b) * params.img_v_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.img_v_token_stride_bytes);
    q_weight_vec = load_as<Storage>(params.img_q_weight_ptr, row_lane);
    k_weight_vec = load_as<Storage>(params.img_k_weight_ptr, row_lane);
    eps = params.img_eps;
    const auto* cos_ptr = static_cast<const CacheDType*>(
        pointer::offset(params.img_cache_ptr, static_cast<int64_t>(local_tok) * kCosSinStrideBytes));
    joint_qkv_load_cache_run(cos_ptr + row_lane * 4, cos_vals);
    joint_qkv_load_cache_run(cos_ptr + 64 + row_lane * 4, sin_vals);
  } else {
    in_q_tok = pointer::offset(
        params.txt_q_ptr,
        static_cast<int64_t>(b) * params.txt_q_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.txt_q_token_stride_bytes);
    in_k_tok = pointer::offset(
        params.txt_k_ptr,
        static_cast<int64_t>(b) * params.txt_k_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.txt_k_token_stride_bytes);
    in_v_tok = pointer::offset(
        params.txt_v_ptr,
        static_cast<int64_t>(b) * params.txt_v_batch_stride_bytes +
            static_cast<int64_t>(local_tok) * params.txt_v_token_stride_bytes);
    q_weight_vec = load_as<Storage>(params.txt_q_weight_ptr, row_lane);
    k_weight_vec = load_as<Storage>(params.txt_k_weight_ptr, row_lane);
    eps = params.txt_eps;
    if constexpr (kHasTxtRope) {
      const auto* cos_ptr = static_cast<const CacheDType*>(
          pointer::offset(params.txt_cache_ptr, static_cast<int64_t>(local_tok) * kCosSinStrideBytes));
      joint_qkv_load_cache_run(cos_ptr + row_lane * 4, cos_vals);
      joint_qkv_load_cache_run(cos_ptr + 64 + row_lane * 4, sin_vals);
    }
  }

  void* out_q_tok = pointer::offset(params.out_q_ptr, out_tok_offset);
  void* out_k_tok = pointer::offset(params.out_k_ptr, out_tok_offset);
  void* out_v_tok = pointer::offset(params.out_v_ptr, out_tok_offset);

  const uint32_t num_pairs = H / 2;
  const bool apply_rope = is_img || kHasTxtRope;

  for (uint32_t pair = warp_id; pair < num_pairs; pair += kWarpsPerBlock) {
    const int64_t h_off = static_cast<int64_t>(2 * pair + row_half) * kHeadBytes;
    auto q_vec = load_as<Storage>(pointer::offset(in_q_tok, h_off), row_lane);
    auto k_vec = load_as<Storage>(pointer::offset(in_k_tok, h_off), row_lane);
    const auto v_vec = load_as<Storage>(pointer::offset(in_v_tok, h_off), row_lane);

    store_as<Storage>(pointer::offset(out_v_tok, h_off), v_vec, row_lane);
    if (apply_rope) {
      q_vec =
          apply_norm_interleaved_rope_fp32_half_warp<DType, CacheDType>(q_vec, q_weight_vec, cos_vals, sin_vals, eps);
      k_vec =
          apply_norm_interleaved_rope_fp32_half_warp<DType, CacheDType>(k_vec, k_weight_vec, cos_vals, sin_vals, eps);
    } else {
      q_vec = norm::apply_norm_half_warp(q_vec, q_weight_vec, eps);
      k_vec = norm::apply_norm_half_warp(k_vec, k_weight_vec, eps);
    }
    store_as<Storage>(pointer::offset(out_q_tok, h_off), q_vec, row_lane);
    store_as<Storage>(pointer::offset(out_k_tok, h_off), k_vec, row_lane);
  }

  if ((H & 1u) != 0u && warp_id == 0u) {
    const int64_t h_off = static_cast<int64_t>(H - 1u) * kHeadBytes;
    auto q_vec = load_as<Storage>(pointer::offset(in_q_tok, h_off), row_lane);
    auto k_vec = load_as<Storage>(pointer::offset(in_k_tok, h_off), row_lane);
    const auto v_vec = load_as<Storage>(pointer::offset(in_v_tok, h_off), row_lane);
    if (apply_rope) {
      q_vec =
          apply_norm_interleaved_rope_fp32_half_warp<DType, CacheDType>(q_vec, q_weight_vec, cos_vals, sin_vals, eps);
      k_vec =
          apply_norm_interleaved_rope_fp32_half_warp<DType, CacheDType>(k_vec, k_weight_vec, cos_vals, sin_vals, eps);
    } else {
      q_vec = norm::apply_norm_half_warp(q_vec, q_weight_vec, eps);
      k_vec = norm::apply_norm_half_warp(k_vec, k_weight_vec, eps);
    }
    if (row_half == 0u) {
      store_as<Storage>(pointer::offset(out_q_tok, h_off), q_vec, row_lane);
      store_as<Storage>(pointer::offset(out_k_tok, h_off), k_vec, row_lane);
      store_as<Storage>(pointer::offset(out_v_tok, h_off), v_vec, row_lane);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL, typename DType, typename CacheDType, bool kHasTxtRope, uint32_t kWarpsPerBlock = 8>
struct JointQKVQKNormRopeKernel {
  static void
  run(const tvm::ffi::TensorView img_q,
      const tvm::ffi::TensorView img_k,
      const tvm::ffi::TensorView img_v,
      const tvm::ffi::TensorView txt_q,
      const tvm::ffi::TensorView txt_k,
      const tvm::ffi::TensorView txt_v,
      const tvm::ffi::TensorView img_q_weight,
      const tvm::ffi::TensorView img_k_weight,
      const tvm::ffi::TensorView txt_q_weight,
      const tvm::ffi::TensorView txt_k_weight,
      const tvm::ffi::TensorView img_cache,
      const tvm::ffi::TensorView txt_cache,
      const tvm::ffi::TensorView out,
      float img_eps,
      float txt_eps) {
    using namespace host;

    constexpr int64_t kHeadDim = 128;
    auto B = SymbolicSize{"batch"};
    auto LI = SymbolicSize{"img_tokens"};
    auto LT = SymbolicSize{"txt_tokens"};
    auto H = SymbolicSize{"num_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto BIq = SymbolicSize{"img_q_b_stride"};
    auto TIq = SymbolicSize{"img_q_t_stride"};
    auto BIk = SymbolicSize{"img_k_b_stride"};
    auto TIk = SymbolicSize{"img_k_t_stride"};
    auto BIv = SymbolicSize{"img_v_b_stride"};
    auto TIv = SymbolicSize{"img_v_t_stride"};
    auto BTq = SymbolicSize{"txt_q_b_stride"};
    auto TTq = SymbolicSize{"txt_q_t_stride"};
    auto BTk = SymbolicSize{"txt_k_b_stride"};
    auto TTk = SymbolicSize{"txt_k_t_stride"};
    auto BTv = SymbolicSize{"txt_v_b_stride"};
    auto TTv = SymbolicSize{"txt_v_t_stride"};
    auto device = SymbolicDevice{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({B, LI, H, D})
        .with_strides({BIq, TIq, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(img_q);
    TensorMatcher({B, LI, H, D})
        .with_strides({BIk, TIk, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(img_k);
    TensorMatcher({B, LI, H, D})
        .with_strides({BIv, TIv, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(img_v);
    TensorMatcher({B, LT, H, D})
        .with_strides({BTq, TTq, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(txt_q);
    TensorMatcher({B, LT, H, D})
        .with_strides({BTk, TTk, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(txt_k);
    TensorMatcher({B, LT, H, D})
        .with_strides({BTv, TTv, kHeadDim, 1})
        .with_dtype<DType>()
        .with_device(device)
        .verify(txt_v);
    TensorMatcher({D})
        .with_dtype<DType>()
        .with_device(device)
        .verify(img_q_weight)
        .verify(img_k_weight)
        .verify(txt_q_weight)
        .verify(txt_k_weight);
    TensorMatcher({-1, D}).with_dtype<CacheDType>().with_device(device).verify(img_cache);
    if constexpr (kHasTxtRope) {
      TensorMatcher({-1, D}).with_dtype<CacheDType>().with_device(device).verify(txt_cache);
    }

    const int64_t batch_val = B.unwrap();
    const int64_t img_tok_val = LI.unwrap();
    const int64_t txt_tok_val = LT.unwrap();
    const int64_t heads_val = H.unwrap();
    const int64_t total_seq = img_tok_val + txt_tok_val;
    TensorMatcher({3, batch_val, total_seq, heads_val, kHeadDim}).with_dtype<DType>().with_device(device).verify(out);
    RuntimeCheck(out.is_contiguous(), "out must be contiguous");
    RuntimeCheck(img_cache.size(0) >= img_tok_val, "img_cache too short");
    if constexpr (kHasTxtRope) {
      RuntimeCheck(txt_cache.size(0) >= txt_tok_val, "txt_cache too short");
    }

    const int64_t total_tokens = batch_val * total_seq;
    if (total_tokens == 0 || heads_val == 0) return;

    const int64_t comp_bytes = total_tokens * heads_val * kHeadDim * static_cast<int64_t>(sizeof(DType));
    JointQKVQKNormRopeParams params{};
    params.img_q_ptr = img_q.data_ptr();
    params.img_k_ptr = img_k.data_ptr();
    params.img_v_ptr = img_v.data_ptr();
    params.txt_q_ptr = txt_q.data_ptr();
    params.txt_k_ptr = txt_k.data_ptr();
    params.txt_v_ptr = txt_v.data_ptr();
    params.img_q_weight_ptr = img_q_weight.data_ptr();
    params.img_k_weight_ptr = img_k_weight.data_ptr();
    params.txt_q_weight_ptr = txt_q_weight.data_ptr();
    params.txt_k_weight_ptr = txt_k_weight.data_ptr();
    params.img_cache_ptr = img_cache.data_ptr();
    params.txt_cache_ptr = kHasTxtRope ? txt_cache.data_ptr() : nullptr;
    params.out_q_ptr = out.data_ptr();
    params.out_k_ptr = pointer::offset(out.data_ptr(), comp_bytes);
    params.out_v_ptr = pointer::offset(out.data_ptr(), 2 * comp_bytes);
    params.img_q_batch_stride_bytes = BIq.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.img_q_token_stride_bytes = TIq.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.img_k_batch_stride_bytes = BIk.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.img_k_token_stride_bytes = TIk.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.img_v_batch_stride_bytes = BIv.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.img_v_token_stride_bytes = TIv.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_q_batch_stride_bytes = BTq.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_q_token_stride_bytes = TTq.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_k_batch_stride_bytes = BTk.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_k_token_stride_bytes = TTk.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_v_batch_stride_bytes = BTv.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.txt_v_token_stride_bytes = TTv.unwrap() * static_cast<int64_t>(sizeof(DType));
    params.batch_size = static_cast<uint32_t>(batch_val);
    params.img_tokens = static_cast<uint32_t>(img_tok_val);
    params.txt_tokens = static_cast<uint32_t>(txt_tok_val);
    params.num_heads = static_cast<uint32_t>(heads_val);
    params.img_eps = img_eps;
    params.txt_eps = txt_eps;

    constexpr uint32_t kThreads = kWarpsPerBlock * device::kWarpThreads;
    LaunchKernel(static_cast<uint32_t>(total_tokens), kThreads, device.unwrap())
        .enable_pdl(kUsePDL)(
            fused_joint_qkv_qknorm_rope_cta<kUsePDL, DType, CacheDType, kHasTxtRope, kWarpsPerBlock>, params);
  }
};

}  // namespace sglang
