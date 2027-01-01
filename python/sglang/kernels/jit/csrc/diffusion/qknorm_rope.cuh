#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/impl/norm.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

struct QKNormRopeParams {
  void* __restrict__ q_ptr;
  void* __restrict__ k_ptr;  // pre-offset by -num_qo_heads * head_stride_bytes
  const void* __restrict__ q_weight_ptr;
  const void* __restrict__ k_weight_ptr;
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  int64_t q_stride_bytes;
  int64_t k_stride_bytes;
  int64_t head_stride_bytes;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
  float eps;
};

struct QKNormRopePackKVParams : QKNormRopeParams {
  const void* __restrict__ v_ptr;
  const void* __restrict__ k_prefix_ptr;
  const void* __restrict__ v_prefix_ptr;
  void* __restrict__ packed_k_ptr;
  void* __restrict__ packed_v_ptr;
  int64_t v_stride_bytes;
  int64_t k_prefix_stride_bytes;
  int64_t v_prefix_stride_bytes;
  int64_t packed_token_stride_bytes;
  int64_t packed_head_stride_bytes;
  uint32_t batch_size;
  uint32_t prefix_tokens;
  uint32_t suffix_tokens;
};

/// \brief Out-of-place variant: q/k are read (any strides), the normed + roped
/// rows are written to q_out/k_out and the inputs stay untouched. Used where a
/// consumer still needs the raw projections (VDN-H3's NoPE linear branch).
struct QKNormRopeOutOfPlaceParams : QKNormRopeParams {
  void* __restrict__ q_out_ptr;
  void* __restrict__ k_out_ptr;  // pre-offset by -num_qo_heads * out_head_stride_bytes
  int64_t q_out_stride_bytes;
  int64_t k_out_stride_bytes;
  int64_t out_head_stride_bytes;
};

/// \brief Out-of-place QK-norm + RoPE with fused dense V copy in one launch:
/// reads strided q/k/v and writes dense q_out/k_out/v_out while keeping inputs untouched.
struct QKNormRopeOutOfPlaceQKVParams : QKNormRopeOutOfPlaceParams {
  const void* __restrict__ v_ptr;
  void* __restrict__ v_out_ptr;
  int64_t v_stride_bytes;
  int64_t v_out_stride_bytes;
  uint32_t num_v_heads;
};

/// \brief Single-launch bit-exact QK-norm + RoPE + V copy writing directly into
/// SDMA peer send buffers (peer != rank) and local receive slots (peer == rank).
struct QKNormRopePackSdmaQKVParams : QKNormRopeParams {
  const void* __restrict__ v_ptr;
  int64_t v_stride_bytes;
  void* __restrict__ q_send_ptr;
  void* __restrict__ k_send_ptr;
  void* __restrict__ v_send_ptr;
  void* __restrict__ own_q_ptr;
  void* __restrict__ own_k_ptr;
  void* __restrict__ own_v_ptr;
  int64_t send_peer_stride_bytes;
  int64_t send_tok_stride_bytes;
  int64_t own_tok_stride_bytes;
  int64_t out_head_stride_bytes;
  uint32_t num_v_heads;
  uint32_t world_size;
  uint32_t rank;
  uint32_t group_heads;
  uint32_t local_heads;
  uint32_t head_offset;
};

template <bool kPackKV, bool kOutOfPlace = false, bool kCopyV = false, bool kPackSdma = false>
using QKNormRopeParamsT = std::conditional_t<
    kPackSdma,
    QKNormRopePackSdmaQKVParams,
    std::conditional_t<
        kPackKV,
        QKNormRopePackKVParams,
        std::conditional_t<
            kCopyV,
            QKNormRopeOutOfPlaceQKVParams,
            std::conditional_t<kOutOfPlace, QKNormRopeOutOfPlaceParams, QKNormRopeParams>>>>;

constexpr uint32_t kThreadsPerBlock = 256;
constexpr uint32_t kWarpsPerBlock = kThreadsPerBlock / device::kWarpThreads;

template <uint32_t kLaneCount>
constexpr uint32_t active_mask() {
  static_assert(kLaneCount <= device::kWarpThreads, "active_mask lane count must not exceed warp size");
  if constexpr (kLaneCount == device::kWarpThreads) {
    return 0xffffffffu;
  } else {
    return (1u << kLaneCount) - 1u;
  }
}

// HIP shuffles take no mask (only active lanes take part) and default to width 64; lane ids here
// index a logical 32-lane warp, so the width must be kWarpThreads on wave64.
template <typename T>
SGL_DEVICE T shfl_idx32(uint32_t mask, T v, uint32_t src_lane) {
#ifndef USE_ROCM
  return __shfl_sync(mask, v, src_lane);
#else
  return __shfl(v, src_lane, device::kWarpThreads);
#endif
}

template <typename T>
SGL_DEVICE T shfl_xor32(uint32_t mask, T v, uint32_t lane_mask) {
#ifndef USE_ROCM
  return __shfl_xor_sync(mask, v, lane_mask);
#else
  return __shfl_xor(v, lane_mask, device::kWarpThreads);
#endif
}

template <typename CacheDType>
SGL_DEVICE CacheDType load_cache_value(const CacheDType* ptr, int64_t idx) {
#ifdef USE_ROCM
  return ptr[idx];
#else
  return __ldg(ptr + idx);
#endif
}

template <typename T>
SGL_DEVICE T rotary_mul_rn(T lhs, T rhs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint16_t lhs_bits;
  uint16_t rhs_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    lhs_bits = __bfloat16_as_ushort(lhs);
    rhs_bits = __bfloat16_as_ushort(rhs);
  } else {
    lhs_bits = __half_as_ushort(lhs);
    rhs_bits = __half_as_ushort(rhs);
  }
  uint16_t out_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    asm volatile("mul.rn.bf16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  } else {
    asm volatile("mul.rn.f16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  }
  if constexpr (std::is_same_v<T, bf16_t>) {
    return __ushort_as_bfloat16(out_bits);
  } else {
    return __ushort_as_half(out_bits);
  }
#else
  return lhs * rhs;
#endif
}

template <typename T>
SGL_DEVICE T rotary_add(T x, T cos, T y, T sin) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  // nvcc may contract the packed local expression on Blackwell (SM100 and newer)
  // even though the reference RoPE kernel rounds both products to the
  // activation dtype first.
  const T lhs = rotary_mul_rn(x, cos);
  const T rhs = rotary_mul_rn(y, sin);
  uint16_t lhs_bits;
  uint16_t rhs_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    lhs_bits = __bfloat16_as_ushort(lhs);
    rhs_bits = __bfloat16_as_ushort(rhs);
  } else {
    lhs_bits = __half_as_ushort(lhs);
    rhs_bits = __half_as_ushort(rhs);
  }
  uint16_t out_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    asm volatile("add.rn.bf16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  } else {
    asm volatile("add.rn.f16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  }
  if constexpr (std::is_same_v<T, bf16_t>) {
    return __ushort_as_bfloat16(out_bits);
  } else {
    return __ushort_as_half(out_bits);
  }
#else
  return x * cos + y * sin;
#endif
}

template <typename T>
SGL_DEVICE T rotary_sub(T x, T cos, T y, T sin) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const T lhs = rotary_mul_rn(x, cos);
  const T rhs = rotary_mul_rn(y, sin);
  uint16_t lhs_bits;
  uint16_t rhs_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    lhs_bits = __bfloat16_as_ushort(lhs);
    rhs_bits = __bfloat16_as_ushort(rhs);
  } else {
    lhs_bits = __half_as_ushort(lhs);
    rhs_bits = __half_as_ushort(rhs);
  }
  uint16_t out_bits;
  if constexpr (std::is_same_v<T, bf16_t>) {
    asm volatile("sub.rn.bf16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  } else {
    asm volatile("sub.rn.f16 %0, %1, %2;" : "=h"(out_bits) : "h"(lhs_bits), "h"(rhs_bits));
  }
  if constexpr (std::is_same_v<T, bf16_t>) {
    return __ushort_as_bfloat16(out_bits);
  } else {
    return __ushort_as_half(out_bits);
  }
#else
  return x * cos - y * sin;
#endif
}

template <typename T>
SGL_DEVICE T rotary_add_fp32(T x, float cos, T y, float sin) {
  const float x_fp32 = device::cast<fp32_t>(x);
  const float y_fp32 = device::cast<fp32_t>(y);
#ifdef USE_ROCM
  return device::cast<T>(x_fp32 * cos + y_fp32 * sin);
#else
  const float lhs = __fmul_rn(x_fp32, cos);
  const float rhs = __fmul_rn(y_fp32, sin);
  return device::cast<T>(__fadd_rn(lhs, rhs));
#endif
}

template <typename T>
SGL_DEVICE T rotary_sub_fp32(T x, float cos, T y, float sin) {
  const float x_fp32 = device::cast<fp32_t>(x);
  const float y_fp32 = device::cast<fp32_t>(y);
#ifdef USE_ROCM
  return device::cast<T>(x_fp32 * cos - y_fp32 * sin);
#else
  const float lhs = __fmul_rn(x_fp32, cos);
  const float rhs = __fmul_rn(-y_fp32, sin);
  return device::cast<T>(__fadd_rn(lhs, rhs));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define SGL_QKNORM_ROPE_PACKED_RN 1
/// \brief `rotary_sub` / `rotary_add` on both halves of a packed pair: the same
/// rounded products and rounded sum per element, two elements per instruction.
template <typename P>
SGL_DEVICE uint32_t packed_bits(P value) {
  return reinterpret_cast<const uint32_t&>(value);
}

template <typename P>
SGL_DEVICE P packed_from_bits(uint32_t bits) {
  return reinterpret_cast<const P&>(bits);
}

#define SGL_QKNORM_ROPE_PACKED_OP(NAME, BF16_OP, F16_OP)                                      \
  template <typename T, typename P>                                                           \
  SGL_DEVICE P NAME(P lhs, P rhs) {                                                           \
    uint32_t out;                                                                             \
    if constexpr (std::is_same_v<T, bf16_t>) {                                                \
      asm(BF16_OP " %0, %1, %2;" : "=r"(out) : "r"(packed_bits(lhs)), "r"(packed_bits(rhs))); \
    } else {                                                                                  \
      asm(F16_OP " %0, %1, %2;" : "=r"(out) : "r"(packed_bits(lhs)), "r"(packed_bits(rhs)));  \
    }                                                                                         \
    return packed_from_bits<P>(out);                                                          \
  }
SGL_QKNORM_ROPE_PACKED_OP(packed_mul_rn, "mul.rn.bf16x2", "mul.rn.f16x2")
SGL_QKNORM_ROPE_PACKED_OP(packed_add_rn, "add.rn.bf16x2", "add.rn.f16x2")
SGL_QKNORM_ROPE_PACKED_OP(packed_sub_rn, "sub.rn.bf16x2", "sub.rn.f16x2")
#undef SGL_QKNORM_ROPE_PACKED_OP
#endif

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kPackKV,
    bool kCacheHasFullWidth,
    typename IdType,
    bool kOutOfPlace = false,
    bool kCopyV = false,
    bool kPackSdma = false>
__global__ void fused_qknorm_rope_warp(const QKNormRopeParamsT<kPackKV, kOutOfPlace, kCopyV, kPackSdma> __grid_constant__ params) {
  using namespace device;
  static_assert(!(kPackKV && kOutOfPlace), "KV packing and out-of-place output are exclusive");
  static_assert(!kCopyV || kOutOfPlace, "Fused V copy requires out-of-place output");

  static_assert(std::is_same_v<DType, fp16_t> || std::is_same_v<DType, bf16_t>);
  static_assert(kHeadDim <= 256, "Only warp-level fused qknorm+rope is supported");
  static_assert(kHeadDim % kWarpThreads == 0, "head_dim must be divisible by warp size");

  constexpr uint32_t kElemsPerThread = kHeadDim / kWarpThreads;
  constexpr uint32_t kVecSize = kElemsPerThread / 2;
  constexpr uint32_t kRotaryLanes = kRopeDim / kElemsPerThread;
  constexpr uint32_t kHalfRotaryLanes = kRotaryLanes / 2;
  constexpr uint32_t kActiveMask = active_mask<kRotaryLanes>();
  constexpr int64_t kCacheRotaryDim = kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim;
  constexpr int64_t kCosSinStrideBytes = kCacheRotaryDim * sizeof(CacheDType);

  static_assert(kElemsPerThread % 2 == 0, "Each lane must own an even number of elements");
  static_assert(kRopeDim > 0 && kRopeDim <= kHeadDim, "Invalid rope dimension");
  static_assert(kRopeDim % kElemsPerThread == 0, "rope_dim must align with per-lane vector width");
  static_assert(
      !kIsNeox || (kRotaryLanes >= 2 && kRotaryLanes % 2 == 0),
      "NeoX fused qknorm+rope requires an even rotary lane count");
  static_assert(
      !kRoundNormBeforeRope || std::is_same_v<DType, CacheDType> || std::is_same_v<CacheDType, fp32_t>,
      "Rounded QKNorm+RoPE requires cache and activation dtypes to match or an FP32 cache");

  using Packed = packed_t<DType>;
  using Storage = AlignedVector<Packed, kVecSize>;

  const auto& [q_ptr, k_ptr, q_weight_ptr, k_weight_ptr, cos_sin_cache_ptr, positions, q_stride_bytes, k_stride_bytes, head_stride_bytes, num_qo_heads, num_kv_heads, num_tokens, eps] =
      static_cast<const QKNormRopeParams&>(params);

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t start_worker_id = blockIdx.x * kWarpsPerBlock + warp_id;
  const uint32_t num_workers = gridDim.x * kWarpsPerBlock;
  const uint32_t num_qk_heads = num_qo_heads + num_kv_heads;
  const uint32_t num_qk_works = num_qk_heads * num_tokens;
  uint32_t num_prefix_works = 0;
  uint32_t num_works = num_qk_works;
  if constexpr (kPackKV) {
    num_prefix_works = params.batch_size * params.prefix_tokens * num_kv_heads;
    num_works += 2 * num_prefix_works + num_tokens * num_kv_heads;
  } else if constexpr (kCopyV || kPackSdma) {
    num_works += num_tokens * params.num_v_heads;
  }

  PDLWaitPrimary<kUsePDL>();

  for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
    if constexpr (kCopyV) {
      if (idx >= num_qk_works) {
        const uint32_t v_idx = idx - num_qk_works;
        const uint32_t token_id = v_idx / params.num_v_heads;
        const uint32_t head_id = v_idx % params.num_v_heads;
        const auto input = pointer::offset(params.v_ptr, token_id * params.v_stride_bytes, head_id * head_stride_bytes);
        const auto output = pointer::offset(
            params.v_out_ptr, token_id * params.v_out_stride_bytes, head_id * params.out_head_stride_bytes);
        const auto copy_vec = load_as<Storage>(input, lane_id);
        store_as<Storage>(output, copy_vec, lane_id);
        continue;
      }
    }
    if constexpr (kPackSdma) {
      if (idx >= num_qk_works) {
        const uint32_t v_idx = idx - num_qk_works;
        const uint32_t token_id = v_idx / params.num_v_heads;
        const uint32_t h_flat = v_idx % params.num_v_heads;
        const uint32_t peer = h_flat / params.group_heads;
        const uint32_t h_in_g = h_flat % params.group_heads;
        const uint32_t src_h = peer * params.local_heads + params.head_offset + h_in_g;
        const auto input = pointer::offset(params.v_ptr, token_id * params.v_stride_bytes, src_h * head_stride_bytes);
        void* output = (peer == params.rank)
            ? pointer::offset(params.own_v_ptr, token_id * params.own_tok_stride_bytes, h_in_g * params.out_head_stride_bytes)
            : pointer::offset(
                  params.v_send_ptr,
                  static_cast<int64_t>(peer) * params.send_peer_stride_bytes + token_id * params.send_tok_stride_bytes,
                  h_in_g * params.out_head_stride_bytes);
        const auto copy_vec = load_as<Storage>(input, lane_id);
        store_as<Storage>(output, copy_vec, lane_id);
        continue;
      }
    }
    if constexpr (kPackKV) {
      if (idx >= num_qk_works) {
        const uint32_t copy_idx = idx - num_qk_works;
        const bool copy_k_prefix = copy_idx < num_prefix_works;
        const bool copy_v_prefix = copy_idx >= num_prefix_works && copy_idx < 2 * num_prefix_works;
        const uint32_t local_idx =
            copy_k_prefix ? copy_idx : (copy_v_prefix ? copy_idx - num_prefix_works : copy_idx - 2 * num_prefix_works);
        const uint32_t token_id = local_idx / num_kv_heads;
        const uint32_t head_id = local_idx % num_kv_heads;
        const bool copy_prefix = copy_k_prefix || copy_v_prefix;
        const uint32_t batch_id = token_id / (copy_prefix ? params.prefix_tokens : params.suffix_tokens);
        const uint32_t sequence_id = token_id % (copy_prefix ? params.prefix_tokens : params.suffix_tokens);
        const uint32_t packed_token_id = batch_id * (params.prefix_tokens + params.suffix_tokens) +
                                         (copy_prefix ? sequence_id : params.prefix_tokens + sequence_id);
        const void* input = nullptr;
        void* output = nullptr;
        if (copy_k_prefix) {
          input = pointer::offset(
              params.k_prefix_ptr, token_id * params.k_prefix_stride_bytes, head_id * head_stride_bytes);
          output = pointer::offset(
              params.packed_k_ptr,
              packed_token_id * params.packed_token_stride_bytes,
              head_id * params.packed_head_stride_bytes);
        } else {
          const void* v_ptr = copy_v_prefix ? params.v_prefix_ptr : params.v_ptr;
          const int64_t v_stride = copy_v_prefix ? params.v_prefix_stride_bytes : params.v_stride_bytes;
          input = pointer::offset(v_ptr, token_id * v_stride, head_id * head_stride_bytes);
          output = pointer::offset(
              params.packed_v_ptr,
              packed_token_id * params.packed_token_stride_bytes,
              head_id * params.packed_head_stride_bytes);
        }
        const auto copy_vec = load_as<Storage>(input, lane_id);
        store_as<Storage>(output, copy_vec, lane_id);
        continue;
      }
    }

    const uint32_t token_id = idx / num_qk_heads;
    const uint32_t head_id = idx % num_qk_heads;
    const bool load_q = head_id < num_qo_heads;
    const void* input = nullptr;
    void* output = nullptr;
    if constexpr (kPackSdma) {
      const uint32_t h_flat = load_q ? head_id : (head_id - num_qo_heads);
      const uint32_t peer = h_flat / params.group_heads;
      const uint32_t h_in_g = h_flat % params.group_heads;
      const uint32_t src_h = peer * params.local_heads + params.head_offset + h_in_g;
      input = load_q
          ? pointer::offset(q_ptr, token_id * q_stride_bytes, src_h * head_stride_bytes)
          : pointer::offset(k_ptr, token_id * k_stride_bytes, src_h * head_stride_bytes);
      if (peer == params.rank) {
        output = pointer::offset(
            load_q ? params.own_q_ptr : params.own_k_ptr,
            token_id * params.own_tok_stride_bytes,
            h_in_g * params.out_head_stride_bytes);
      } else {
        output = pointer::offset(
            load_q ? params.q_send_ptr : params.k_send_ptr,
            static_cast<int64_t>(peer) * params.send_peer_stride_bytes + token_id * params.send_tok_stride_bytes,
            h_in_g * params.out_head_stride_bytes);
      }
    } else {
      input = load_q ? pointer::offset(q_ptr, token_id * q_stride_bytes, head_id * head_stride_bytes)
                     : pointer::offset(k_ptr, token_id * k_stride_bytes, head_id * head_stride_bytes);
      output = const_cast<void*>(input);
    }
    if constexpr (kOutOfPlace) {
      output =
          load_q ? pointer::offset(
                       params.q_out_ptr, token_id * params.q_out_stride_bytes, head_id * params.out_head_stride_bytes)
                 : pointer::offset(
                       params.k_out_ptr, token_id * params.k_out_stride_bytes, head_id * params.out_head_stride_bytes);
    }
    if constexpr (kPackKV) {
      if (!load_q) {
        const uint32_t batch_id = token_id / params.suffix_tokens;
        const uint32_t sequence_id = token_id % params.suffix_tokens;
        const uint32_t kv_head_id = head_id - num_qo_heads;
        const uint32_t packed_token_id =
            batch_id * (params.prefix_tokens + params.suffix_tokens) + params.prefix_tokens + sequence_id;
        output = pointer::offset(
            params.packed_k_ptr,
            packed_token_id * params.packed_token_stride_bytes,
            kv_head_id * params.packed_head_stride_bytes);
      }
    }
    const void* weight_ptr = load_q ? q_weight_ptr : k_weight_ptr;

    auto input_vec = load_as<Storage>(input, lane_id);
    const auto weight_vec = load_as<Storage>(weight_ptr, lane_id);

    if constexpr (kRoundNormBeforeRope) {
      auto output_vec = norm::apply_norm_warp<kHeadDim>(input_vec, weight_vec, eps);
      const auto pos = static_cast<int64_t>(static_cast<const IdType*>(positions)[token_id]);
      const auto cos_ptr = static_cast<const CacheDType*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
      const auto sin_ptr = cos_ptr + (kCacheHasFullWidth ? kRopeDim : kRopeDim / 2);

      if constexpr (kIsNeox) {
        if (lane_id < kRotaryLanes) {
          const auto partner_lane =
              lane_id < kHalfRotaryLanes ? lane_id + kHalfRotaryLanes : lane_id - kHalfRotaryLanes;
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            auto partner_vec = output_vec[j];
            auto partner_bits = reinterpret_cast<const uint32_t&>(partner_vec);
            partner_bits = shfl_idx32(kActiveMask, partner_bits, partner_lane);
            reinterpret_cast<uint32_t&>(partner_vec) = partner_bits;
            auto& values = unpack(output_vec[j]);
            const auto& partner_values = unpack(partner_vec);
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
              const auto cache_idx =
                  (kCacheHasFullWidth ? lane_id : lane_id % kHalfRotaryLanes) * kElemsPerThread + 2 * j + i;
              const auto cos = load_cache_value(cos_ptr, cache_idx);
              const auto sin = load_cache_value(sin_ptr, cache_idx);
              if constexpr (std::is_same_v<CacheDType, fp32_t>) {
                values[i] = lane_id < kHalfRotaryLanes ? rotary_sub_fp32(values[i], cos, partner_values[i], sin)
                                                       : rotary_add_fp32(values[i], cos, partner_values[i], sin);
              } else {
                values[i] = lane_id < kHalfRotaryLanes ? rotary_sub(values[i], cos, partner_values[i], sin)
                                                       : rotary_add(values[i], cos, partner_values[i], sin);
              }
            }
          }
        }
      } else {
        if (lane_id < kRotaryLanes) {
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            auto& values = unpack(output_vec[j]);
            const auto cache_idx_0 =
                kCacheHasFullWidth ? lane_id * kElemsPerThread + 2 * j : lane_id * kElemsPerThread / 2 + j;
            const auto cache_idx_1 = kCacheHasFullWidth ? cache_idx_0 + 1 : cache_idx_0;
            const auto cos_0 = load_cache_value(cos_ptr, cache_idx_0);
            const auto sin_0 = load_cache_value(sin_ptr, cache_idx_0);
            const auto cos_1 = load_cache_value(cos_ptr, cache_idx_1);
            const auto sin_1 = load_cache_value(sin_ptr, cache_idx_1);
            const auto x = values[0];
            const auto y = values[1];
            if constexpr (std::is_same_v<CacheDType, fp32_t>) {
              values[0] = rotary_sub_fp32(x, cos_0, y, sin_0);
              values[1] = rotary_add_fp32(y, cos_1, x, sin_1);
            } else {
              values[0] = rotary_sub(x, cos_0, y, sin_0);
              values[1] = rotary_add(y, cos_1, x, sin_1);
            }
          }
        }
      }
#ifdef USE_SAIL
      if constexpr (std::is_same_v<DType, bf16_t> && kHeadDim == 128) {
        // HGGC 2.2 cannot select the local BF16 aggregate bitcast generated
        // after scalar RoPE updates. Store the same bits as 32-bit pairs.
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          store_as<Packed>(output, output_vec[j], lane_id * kVecSize + j);
        }
      } else {
        store_as<Storage>(output, output_vec, lane_id);
      }
#else
      store_as<Storage>(output, output_vec, lane_id);
#endif
      continue;
    }

    float elems[kElemsPerThread];
    float sum_of_squares = 0.0f;

#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      const auto [x0, x1] = cast<fp32x2_t>(input_vec[j]);
      elems[2 * j] = x0;
      elems[2 * j + 1] = x1;
      sum_of_squares += x0 * x0 + x1 * x1;
    }

    sum_of_squares = warp::reduce_sum(sum_of_squares);
    const float norm_factor = math::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      const auto [w0, w1] = cast<fp32x2_t>(weight_vec[j]);
      elems[2 * j] *= norm_factor * w0;
      elems[2 * j + 1] *= norm_factor * w1;
    }

    if constexpr (kIsNeox) {
      if (lane_id < kRotaryLanes) {
        const auto pos = static_cast<int64_t>(static_cast<const IdType*>(positions)[token_id]);
        const auto cos_ptr =
            static_cast<const CacheDType*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
        const auto sin_ptr = cos_ptr + (kCacheHasFullWidth ? kRopeDim : kRopeDim / 2);
        const auto partner_lane = lane_id < kHalfRotaryLanes ? lane_id + kHalfRotaryLanes : lane_id - kHalfRotaryLanes;

#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; ++i) {
          float swapped = shfl_idx32(kActiveMask, elems[i], partner_lane);
          if (lane_id < kHalfRotaryLanes) {
            swapped = -swapped;
          }
          const auto cache_idx = (kCacheHasFullWidth ? lane_id : lane_id % kHalfRotaryLanes) * kElemsPerThread + i;
          const float cos = cast<fp32_t>(load_cache_value(cos_ptr, cache_idx));
          const float sin = cast<fp32_t>(load_cache_value(sin_ptr, cache_idx));
          elems[i] = elems[i] * cos + swapped * sin;
        }
      }
    } else {
      if (lane_id < kRotaryLanes) {
        const auto pos = static_cast<int64_t>(static_cast<const IdType*>(positions)[token_id]);
        const auto cos_ptr =
            static_cast<const CacheDType*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
        const auto sin_ptr = cos_ptr + (kCacheHasFullWidth ? kRopeDim : kRopeDim / 2);

#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; i += 2) {
          const float x = elems[i];
          const float y = elems[i + 1];
          const auto cache_idx_0 =
              kCacheHasFullWidth ? lane_id * kElemsPerThread + i : (lane_id * kElemsPerThread + i) / 2;
          const auto cache_idx_1 = kCacheHasFullWidth ? cache_idx_0 + 1 : cache_idx_0;
          const float cos_0 = cast<fp32_t>(load_cache_value(cos_ptr, cache_idx_0));
          const float sin_0 = cast<fp32_t>(load_cache_value(sin_ptr, cache_idx_0));
          const float cos_1 = cast<fp32_t>(load_cache_value(cos_ptr, cache_idx_1));
          const float sin_1 = cast<fp32_t>(load_cache_value(sin_ptr, cache_idx_1));
          elems[i] = x * cos_0 - y * sin_0;
          elems[i + 1] = y * cos_1 + x * sin_1;
        }
      }
    }

#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      input_vec[j] = cast<Packed, fp32x2_t>({elems[2 * j], elems[2 * j + 1]});
    }
    store_as<Storage>(output, input_vec, lane_id);
  }

  PDLTriggerSecondary<kUsePDL>();
}

/// \brief `kCount` consecutive cache entries, in the widest aligned loads the run allows.
template <uint32_t kCount, typename CacheDType>
SGL_DEVICE void load_cache_run(const CacheDType* ptr, CacheDType (&out)[kCount]) {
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

/// \brief `fused_qknorm_rope_warp` for head_dim 128, two rows per warp: 16 lanes
/// per row, 16 B per lane. Lane r of a row covers warp-kernel lanes 2r and 2r + 1:
/// it keeps their two partial sums, replays their xor butterfly and repeats their
/// arithmetic element by element, so the output is bit-identical to the
/// one-row-per-warp kernel for every RoPE layout and rounding mode.
template <
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth,
    typename IdType,
    bool kOutOfPlace,
    bool kCopyV = false>
__global__ void
fused_qknorm_rope_half_warp(const QKNormRopeParamsT<false, kOutOfPlace, kCopyV> __grid_constant__ params) {
  using namespace device;
  static_assert(!kCopyV || kOutOfPlace, "Fused V copy requires out-of-place output");

  constexpr int64_t kHeadDim = 128;
  constexpr uint32_t kRowLanes = 16;
  constexpr uint32_t kElems = kHeadDim / kRowLanes;
  constexpr uint32_t kRotaryLanes = kRopeDim / kElems;
  constexpr uint32_t kHalfRotaryLanes = kRotaryLanes / 2;
  constexpr int64_t kCacheRotaryDim = kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim;
  constexpr int64_t kCosSinStrideBytes = kCacheRotaryDim * sizeof(CacheDType);
  static_assert(kRopeDim > 0 && kRopeDim <= kHeadDim && kRopeDim % (kIsNeox ? 2 * kElems : kElems) == 0);
  static_assert(
      !kRoundNormBeforeRope || std::is_same_v<DType, CacheDType> || std::is_same_v<CacheDType, fp32_t>,
      "Rounded QKNorm+RoPE requires cache and activation dtypes to match or an FP32 cache");

  using Packed = packed_t<DType>;
  using Storage = AlignedVector<Packed, kElems / 2>;

  const auto& [q_ptr, k_ptr, q_weight_ptr, k_weight_ptr, cos_sin_cache_ptr, positions, q_stride_bytes, k_stride_bytes, head_stride_bytes, num_qo_heads, num_kv_heads, num_tokens, eps] =
      static_cast<const QKNormRopeParams&>(params);

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t row_base = lane_id - row_lane;
  const uint32_t start_worker_id = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpThreads;
  const uint32_t num_workers = gridDim.x * kWarpsPerBlock;
  const uint32_t num_qk_heads = num_qo_heads + num_kv_heads;
  const uint32_t num_rows = num_qk_heads * num_tokens;
  const uint32_t num_pairs = div_ceil(num_rows, 2u);
  // NeoX pairs element e with e +- kRopeDim / 2, kHalfRotaryLanes lanes away
  const uint32_t partner_lane = row_base + (row_lane < kHalfRotaryLanes ? row_lane + kHalfRotaryLanes
                                            : row_lane < kRotaryLanes   ? row_lane - kHalfRotaryLanes
                                                                        : row_lane);
  // first cache entry of this lane's run; an interleaved half-width cache holds
  // one entry per pair
  const uint32_t cache_base = kIsNeox ? (kCacheHasFullWidth ? row_lane : row_lane % kHalfRotaryLanes) * kElems
                                      : row_lane * (kCacheHasFullWidth ? kElems : kElems / 2);
  constexpr uint32_t kCacheRun = kIsNeox || kCacheHasFullWidth ? kElems : kElems / 2;

  // cache entry of element 2 * p + i of this lane's run
  const auto cache_at = [](uint32_t p, uint32_t i) { return kIsNeox || kCacheHasFullWidth ? 2 * p + i : p; };
  const float row_eps = eps;
  const auto load_cache = [&](uint32_t token_id, CacheDType(&cos_vals)[kCacheRun], CacheDType(&sin_vals)[kCacheRun]) {
    if (row_lane < kRotaryLanes) {
      const auto pos = static_cast<int64_t>(static_cast<const IdType*>(positions)[token_id]);
      const auto cos_ptr = static_cast<const CacheDType*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
      const auto sin_ptr = cos_ptr + (kCacheHasFullWidth ? kRopeDim : kRopeDim / 2);
      load_cache_run(cos_ptr + cache_base, cos_vals);
      load_cache_run(sin_ptr + cache_base, sin_vals);
    }
  };
  const auto row_input = [&](uint32_t token_id, uint32_t head_id) -> const void* {
    return head_id < num_qo_heads ? pointer::offset(q_ptr, token_id * q_stride_bytes, head_id * head_stride_bytes)
                                  : pointer::offset(k_ptr, token_id * k_stride_bytes, head_id * head_stride_bytes);
  };
  const auto row_output = [&](uint32_t token_id, uint32_t head_id) -> void* {
    if constexpr (kOutOfPlace) {
      return head_id < num_qo_heads
                 ? pointer::offset(
                       params.q_out_ptr, token_id * params.q_out_stride_bytes, head_id * params.out_head_stride_bytes)
                 : pointer::offset(
                       params.k_out_ptr, token_id * params.k_out_stride_bytes, head_id * params.out_head_stride_bytes);
    } else {
      return const_cast<void*>(row_input(token_id, head_id));
    }
  };
  // QK-norm + RoPE of this lane's part of one row, in place in vec
  const auto transform = [&](Storage& vec,
                             const Storage& weight_vec,
                             const CacheDType(&cos_vals)[kCacheRun],
                             const CacheDType(&sin_vals)[kCacheRun]) {
    if constexpr (kRoundNormBeforeRope) {
      // part[h] is the sum of warp-kernel lane 2 * row_lane + h, and the shuffles
      // below are that kernel's 16..2 xor steps; its final step adds the pair.
      float part[2] = {0.0f, 0.0f};
#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        const auto x = cast<fp32x2_t>(vec[j]);
        part[j / 2] += x.x * x.x;
        part[j / 2] += x.y * x.y;
      }
#pragma unroll
      for (uint32_t mask = kRowLanes / 2; mask >= 1; mask >>= 1) {
        part[0] += shfl_xor32(0xffffffffu, part[0], mask);
        part[1] += shfl_xor32(0xffffffffu, part[1], mask);
      }
      const float norm_factor = math::rsqrt((part[0] + part[1]) / kHeadDim + row_eps);

#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        const auto x = cast<fp32x2_t>(vec[j]);
        const auto w = cast<fp32x2_t>(weight_vec[j]);
        vec[j] = cast<Packed, fp32x2_t>({x.x * norm_factor * w.x, x.y * norm_factor * w.y});
      }

      if constexpr (kIsNeox) {
        Storage partner_vec;
#pragma unroll
        for (uint32_t j = 0; j < kElems / 2; ++j) {
          auto bits = reinterpret_cast<const uint32_t&>(vec[j]);
          bits = shfl_idx32(0xffffffffu, bits, partner_lane);
          reinterpret_cast<uint32_t&>(partner_vec[j]) = bits;
        }
        if (row_lane < kRotaryLanes) {
#ifdef SGL_QKNORM_ROPE_PACKED_RN
          if constexpr (std::is_same_v<CacheDType, DType>) {
#pragma unroll
            for (uint32_t j = 0; j < kElems / 2; ++j) {
              Packed cos;
              Packed sin;
              unpack(cos)[0] = cos_vals[2 * j];
              unpack(cos)[1] = cos_vals[2 * j + 1];
              unpack(sin)[0] = sin_vals[2 * j];
              unpack(sin)[1] = sin_vals[2 * j + 1];
              const Packed lhs = packed_mul_rn<DType>(vec[j], cos);
              const Packed rhs = packed_mul_rn<DType>(partner_vec[j], sin);
              const Packed diff = packed_sub_rn<DType>(lhs, rhs);
              const Packed sum = packed_add_rn<DType>(lhs, rhs);
              vec[j] = row_lane < kHalfRotaryLanes ? diff : sum;
            }
          } else
#endif
          {
#pragma unroll
            for (uint32_t j = 0; j < kElems / 2; ++j) {
              auto& values = unpack(vec[j]);
              const auto& partner_values = unpack(partner_vec[j]);
#pragma unroll
              for (uint32_t i = 0; i < 2; ++i) {
                const auto cos = cos_vals[2 * j + i];
                const auto sin = sin_vals[2 * j + i];
                if constexpr (std::is_same_v<CacheDType, fp32_t>) {
                  values[i] = row_lane < kHalfRotaryLanes ? rotary_sub_fp32(values[i], cos, partner_values[i], sin)
                                                          : rotary_add_fp32(values[i], cos, partner_values[i], sin);
                } else {
                  values[i] = row_lane < kHalfRotaryLanes ? rotary_sub(values[i], cos, partner_values[i], sin)
                                                          : rotary_add(values[i], cos, partner_values[i], sin);
                }
              }
            }
          }
        }
      } else if (row_lane < kRotaryLanes) {
#pragma unroll
        for (uint32_t j = 0; j < kElems / 2; ++j) {
          auto& values = unpack(vec[j]);
          const auto cos_0 = cos_vals[cache_at(j, 0)];
          const auto sin_0 = sin_vals[cache_at(j, 0)];
          const auto cos_1 = cos_vals[cache_at(j, 1)];
          const auto sin_1 = sin_vals[cache_at(j, 1)];
          const auto x = values[0];
          const auto y = values[1];
          if constexpr (std::is_same_v<CacheDType, fp32_t>) {
            values[0] = rotary_sub_fp32(x, cos_0, y, sin_0);
            values[1] = rotary_add_fp32(y, cos_1, x, sin_1);
          } else {
            values[0] = rotary_sub(x, cos_0, y, sin_0);
            values[1] = rotary_add(y, cos_1, x, sin_1);
          }
        }
      }
    } else {
      // the FP32 path: the warp kernel's lane sums its squares a pair at a time
      // and keeps every value in FP32 until the store
      float elems[kElems];
      float part[2] = {0.0f, 0.0f};
#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        const auto [x0, x1] = cast<fp32x2_t>(vec[j]);
        elems[2 * j] = x0;
        elems[2 * j + 1] = x1;
        part[j / 2] += x0 * x0 + x1 * x1;
      }
#pragma unroll
      for (uint32_t mask = kRowLanes / 2; mask >= 1; mask >>= 1) {
        part[0] += shfl_xor32(0xffffffffu, part[0], mask);
        part[1] += shfl_xor32(0xffffffffu, part[1], mask);
      }
      const float norm_factor = math::rsqrt((part[0] + part[1]) / static_cast<float>(kHeadDim) + row_eps);

#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        const auto [w0, w1] = cast<fp32x2_t>(weight_vec[j]);
        elems[2 * j] *= norm_factor * w0;
        elems[2 * j + 1] *= norm_factor * w1;
      }

      static_assert(!kIsNeox, "the FP32 NeoX path keeps the one-row-per-warp kernel");
      if (row_lane < kRotaryLanes) {
#pragma unroll
        for (uint32_t j = 0; j < kElems / 2; ++j) {
          const float x = elems[2 * j];
          const float y = elems[2 * j + 1];
          const float cos_0 = cast<fp32_t>(cos_vals[cache_at(j, 0)]);
          const float sin_0 = cast<fp32_t>(sin_vals[cache_at(j, 0)]);
          const float cos_1 = cast<fp32_t>(cos_vals[cache_at(j, 1)]);
          const float sin_1 = cast<fp32_t>(sin_vals[cache_at(j, 1)]);
          elems[2 * j] = x * cos_0 - y * sin_0;
          elems[2 * j + 1] = y * cos_1 + x * sin_1;
        }
      }

#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        vec[j] = cast<Packed, fp32x2_t>({elems[2 * j], elems[2 * j + 1]});
      }
    }
  };

  PDLWaitPrimary<kUsePDL>();

  bool token_major = num_qk_heads % 2 == 0 && num_tokens >= num_workers;
  if constexpr (kCopyV) {
    token_major = token_major && (params.num_v_heads % 2 == 0);
  }
  if (token_major) {
    // rows are token-major, so with an even head count both rows of a warp share a token: walk one
    // token's heads, loading its position, cos/sin and the weights once and the next row ahead
    const uint32_t row_half = lane_id / kRowLanes;
    const uint32_t num_head_pairs = num_qk_heads / 2;
    const auto q_weight_vec = load_as<Storage>(q_weight_ptr, row_lane);
    const auto k_weight_vec = load_as<Storage>(k_weight_ptr, row_lane);
    for (uint32_t token_id = start_worker_id; token_id < num_tokens; token_id += num_workers) {
      CacheDType cos_vals[kCacheRun];
      CacheDType sin_vals[kCacheRun];
      load_cache(token_id, cos_vals, sin_vals);
      auto vec = load_as<Storage>(row_input(token_id, row_half), row_lane);
      for (uint32_t head_pair = 0; head_pair < num_head_pairs; ++head_pair) {
        const uint32_t head_id = 2 * head_pair + row_half;
        Storage next;
        if (head_pair + 1 < num_head_pairs) next = load_as<Storage>(row_input(token_id, head_id + 2), row_lane);
        transform(vec, head_id < num_qo_heads ? q_weight_vec : k_weight_vec, cos_vals, sin_vals);
        store_as<Storage>(row_output(token_id, head_id), vec, row_lane);
        vec = next;
      }
      if constexpr (kCopyV) {
        const uint32_t num_v_pairs = params.num_v_heads / 2;
        if (num_v_pairs > 0) {
          const int64_t v_in_tok = token_id * params.v_stride_bytes;
          const int64_t v_out_tok = token_id * params.v_out_stride_bytes;
          auto v_vec =
              load_as<Storage>(pointer::offset(params.v_ptr, v_in_tok, row_half * head_stride_bytes), row_lane);
          for (uint32_t v_pair = 0; v_pair < num_v_pairs; ++v_pair) {
            const uint32_t v_head = 2 * v_pair + row_half;
            Storage v_next;
            if (v_pair + 1 < num_v_pairs) {
              v_next =
                  load_as<Storage>(pointer::offset(params.v_ptr, v_in_tok, (v_head + 2) * head_stride_bytes), row_lane);
            }
            store_as<Storage>(
                pointer::offset(params.v_out_ptr, v_out_tok, v_head * params.out_head_stride_bytes), v_vec, row_lane);
            v_vec = v_next;
          }
        }
      }
    }
  } else {
    for (uint32_t pair = start_worker_id; pair < num_pairs; pair += num_workers) {
      // a missing second row recomputes the last one and skips the store
      const uint32_t wanted_row = 2 * pair + lane_id / kRowLanes;
      const uint32_t row = wanted_row < num_rows ? wanted_row : num_rows - 1;
      const uint32_t token_id = row / num_qk_heads;
      const uint32_t head_id = row % num_qk_heads;
      auto vec = load_as<Storage>(row_input(token_id, head_id), row_lane);
      const auto weight_vec = load_as<Storage>(head_id < num_qo_heads ? q_weight_ptr : k_weight_ptr, row_lane);
      CacheDType cos_vals[kCacheRun];
      CacheDType sin_vals[kCacheRun];
      load_cache(token_id, cos_vals, sin_vals);
      transform(vec, weight_vec, cos_vals, sin_vals);
      if (wanted_row < num_rows) store_as<Storage>(row_output(token_id, head_id), vec, row_lane);
    }
    if constexpr (kCopyV) {
      const uint32_t num_v_rows = params.num_v_heads * num_tokens;
      const uint32_t num_v_pairs = div_ceil(num_v_rows, 2u);
      for (uint32_t pair = start_worker_id; pair < num_v_pairs; pair += num_workers) {
        const uint32_t wanted_row = 2 * pair + lane_id / kRowLanes;
        if (wanted_row < num_v_rows) {
          const uint32_t token_id = wanted_row / params.num_v_heads;
          const uint32_t head_id = wanted_row % params.num_v_heads;
          const auto v_in =
              pointer::offset(params.v_ptr, token_id * params.v_stride_bytes, head_id * head_stride_bytes);
          const auto v_dst = pointer::offset(
              params.v_out_ptr, token_id * params.v_out_stride_bytes, head_id * params.out_head_stride_bytes);
          store_as<Storage>(v_dst, load_as<Storage>(v_in, row_lane), row_lane);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

/// \brief Whether `fused_qknorm_rope_half_warp` covers this instantiation: head_dim
/// 128 with a rotary width that ends on a lane boundary (NeoX: on both halves).
/// NeoX in FP32 is left out: which of `e * cos + swapped * sin`'s products nvcc
/// fuses there depends on the cache dtype, so the two kernels can disagree.
template <int64_t kHeadDim, int64_t kRopeDim, bool kIsNeox, bool kRoundNormBeforeRope>
inline constexpr bool kUseHalfWarp =
#ifdef USE_ROCM
    false;
#else
    kHeadDim == 128 && kRopeDim > 0 && (kIsNeox ? kRoundNormBeforeRope && kRopeDim % 16 == 0 : kRopeDim % 8 == 0);
#endif

/// \brief `fused_qknorm_rope_warp` for head_dim 64, rounded NeoX with a half-width
/// cache of the activation dtype, four rows per warp: 8 lanes per row, 16 B per lane.
/// Lane r of a row covers warp-kernel lanes 4r..4r+3: it keeps their four partial
/// sums, replays their xor butterfly (16, 8, 4 across lanes, then 2 and 1 in
/// registers) and their per-element arithmetic, so the bytes match that kernel.
/// With a head count divisible by four and at least as many tokens as warps, a warp
/// walks one token's heads and loads its position and cos/sin once.
template <int64_t kRopeDim, bool kUsePDL, typename DType, typename IdType, bool kOutOfPlace, bool kCopyV = false>
__global__ void
fused_qknorm_rope_quarter_warp(const QKNormRopeParamsT<false, kOutOfPlace, kCopyV> __grid_constant__ params) {
  using namespace device;
  static_assert(!kCopyV || kOutOfPlace, "Fused V copy requires out-of-place output");

  constexpr int64_t kHeadDim = 64;
  constexpr uint32_t kRowLanes = 8;
  constexpr uint32_t kRowsPerWarp = kWarpThreads / kRowLanes;
  constexpr uint32_t kElems = kHeadDim / kRowLanes;
  constexpr uint32_t kRotaryLanes = kRopeDim / kElems;
  constexpr uint32_t kHalfRotaryLanes = kRotaryLanes / 2;
  constexpr int64_t kCosSinStrideBytes = kRopeDim * sizeof(DType);
  static_assert(kRopeDim > 0 && kRopeDim <= kHeadDim && kRopeDim % (2 * kElems) == 0);

  using Packed = packed_t<DType>;
  using Storage = AlignedVector<Packed, kElems / 2>;

  const auto& [q_ptr, k_ptr, q_weight_ptr, k_weight_ptr, cos_sin_cache_ptr, positions, q_stride_bytes, k_stride_bytes, head_stride_bytes, num_qo_heads, num_kv_heads, num_tokens, eps] =
      static_cast<const QKNormRopeParams&>(params);
  const float row_eps = eps;

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t row_slot = lane_id / kRowLanes;
  const uint32_t row_base = lane_id - row_lane;
  const uint32_t start_worker_id = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpThreads;
  const uint32_t num_workers = gridDim.x * kWarpsPerBlock;
  const uint32_t num_qk_heads = num_qo_heads + num_kv_heads;
  const uint32_t num_rows = num_qk_heads * num_tokens;
  // NeoX pairs element e with e +- kRopeDim / 2, kHalfRotaryLanes lanes away
  const uint32_t partner_lane = row_base + (row_lane < kHalfRotaryLanes ? row_lane + kHalfRotaryLanes
                                            : row_lane < kRotaryLanes   ? row_lane - kHalfRotaryLanes
                                                                        : row_lane);
  // element e uses cache entry e mod kRopeDim / 2
  const uint32_t cache_base = (row_lane % kHalfRotaryLanes) * kElems;

  const auto load_cache = [&](uint32_t token_id, DType(&cos_vals)[kElems], DType(&sin_vals)[kElems]) {
    if (row_lane < kRotaryLanes) {
      const auto pos = static_cast<int64_t>(static_cast<const IdType*>(positions)[token_id]);
      const auto cos_ptr = static_cast<const DType*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
      load_cache_run(cos_ptr + cache_base, cos_vals);
      load_cache_run(cos_ptr + kRopeDim / 2 + cache_base, sin_vals);
    }
  };
  const auto row_input = [&](uint32_t token_id, uint32_t head_id) -> const void* {
    return head_id < num_qo_heads ? pointer::offset(q_ptr, token_id * q_stride_bytes, head_id * head_stride_bytes)
                                  : pointer::offset(k_ptr, token_id * k_stride_bytes, head_id * head_stride_bytes);
  };
  const auto row_output = [&](uint32_t token_id, uint32_t head_id) -> void* {
    if constexpr (kOutOfPlace) {
      return head_id < num_qo_heads
                 ? pointer::offset(
                       params.q_out_ptr, token_id * params.q_out_stride_bytes, head_id * params.out_head_stride_bytes)
                 : pointer::offset(
                       params.k_out_ptr, token_id * params.k_out_stride_bytes, head_id * params.out_head_stride_bytes);
    } else {
      return const_cast<void*>(row_input(token_id, head_id));
    }
  };
  const auto transform =
      [&](Storage& vec, const Storage& weight_vec, const DType(&cos_vals)[kElems], const DType(&sin_vals)[kElems]) {
        // part[h] is warp-kernel lane 4 * row_lane + h's sum
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t h = 0; h < 4; ++h) {
          const auto x = cast<fp32x2_t>(vec[h]);
          part[h] += x.x * x.x;
          part[h] += x.y * x.y;
        }
#pragma unroll
        for (uint32_t mask = kRowLanes / 2; mask >= 1; mask >>= 1) {
#pragma unroll
          for (uint32_t h = 0; h < 4; ++h) {
            part[h] += __shfl_xor_sync(0xffffffffu, part[h], mask);
          }
        }
        const float pair_02 = part[0] + part[2];
        const float pair_13 = part[1] + part[3];
        const float norm_factor = math::rsqrt((pair_02 + pair_13) / kHeadDim + row_eps);

#pragma unroll
        for (uint32_t j = 0; j < kElems / 2; ++j) {
          const auto x = cast<fp32x2_t>(vec[j]);
          const auto w = cast<fp32x2_t>(weight_vec[j]);
          vec[j] = cast<Packed, fp32x2_t>({x.x * norm_factor * w.x, x.y * norm_factor * w.y});
        }

        Storage partner_vec;
#pragma unroll
        for (uint32_t j = 0; j < kElems / 2; ++j) {
          auto bits = reinterpret_cast<const uint32_t&>(vec[j]);
          bits = __shfl_sync(0xffffffffu, bits, partner_lane);
          reinterpret_cast<uint32_t&>(partner_vec[j]) = bits;
        }
        if (row_lane < kRotaryLanes) {
#pragma unroll
          for (uint32_t j = 0; j < kElems / 2; ++j) {
            auto& values = unpack(vec[j]);
            const auto& partner_values = unpack(partner_vec[j]);
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
              const auto cos = cos_vals[2 * j + i];
              const auto sin = sin_vals[2 * j + i];
              values[i] = row_lane < kHalfRotaryLanes ? rotary_sub(values[i], cos, partner_values[i], sin)
                                                      : rotary_add(values[i], cos, partner_values[i], sin);
            }
          }
        }
      };

  PDLWaitPrimary<kUsePDL>();

  bool token_major = num_qk_heads % kRowsPerWarp == 0 && num_tokens >= num_workers;
  if constexpr (kCopyV) {
    token_major = token_major && (params.num_v_heads % kRowsPerWarp == 0);
  }
  if (token_major) {
    const auto q_weight_vec = load_as<Storage>(q_weight_ptr, row_lane);
    const auto k_weight_vec = load_as<Storage>(k_weight_ptr, row_lane);
    for (uint32_t token_id = start_worker_id; token_id < num_tokens; token_id += num_workers) {
      DType cos_vals[kElems];
      DType sin_vals[kElems];
      load_cache(token_id, cos_vals, sin_vals);
      for (uint32_t head_id = row_slot; head_id < num_qk_heads; head_id += kRowsPerWarp) {
        auto vec = load_as<Storage>(row_input(token_id, head_id), row_lane);
        transform(vec, head_id < num_qo_heads ? q_weight_vec : k_weight_vec, cos_vals, sin_vals);
        store_as<Storage>(row_output(token_id, head_id), vec, row_lane);
      }
      if constexpr (kCopyV) {
        const int64_t v_in_tok = token_id * params.v_stride_bytes;
        const int64_t v_out_tok = token_id * params.v_out_stride_bytes;
        for (uint32_t head_id = row_slot; head_id < params.num_v_heads; head_id += kRowsPerWarp) {
          const auto v_in = pointer::offset(params.v_ptr, v_in_tok, head_id * head_stride_bytes);
          const auto v_dst = pointer::offset(params.v_out_ptr, v_out_tok, head_id * params.out_head_stride_bytes);
          store_as<Storage>(v_dst, load_as<Storage>(v_in, row_lane), row_lane);
        }
      }
    }
  } else {
    for (uint32_t quad = start_worker_id; quad * kRowsPerWarp < num_rows; quad += num_workers) {
      // a missing row recomputes the last one and skips the store
      const uint32_t wanted_row = kRowsPerWarp * quad + row_slot;
      const uint32_t row = wanted_row < num_rows ? wanted_row : num_rows - 1;
      const uint32_t token_id = row / num_qk_heads;
      const uint32_t head_id = row % num_qk_heads;
      auto vec = load_as<Storage>(row_input(token_id, head_id), row_lane);
      const auto weight_vec = load_as<Storage>(head_id < num_qo_heads ? q_weight_ptr : k_weight_ptr, row_lane);
      DType cos_vals[kElems];
      DType sin_vals[kElems];
      load_cache(token_id, cos_vals, sin_vals);
      transform(vec, weight_vec, cos_vals, sin_vals);
      if (wanted_row < num_rows) store_as<Storage>(row_output(token_id, head_id), vec, row_lane);
    }
    if constexpr (kCopyV) {
      const uint32_t num_v_rows = params.num_v_heads * num_tokens;
      for (uint32_t quad = start_worker_id; quad * kRowsPerWarp < num_v_rows; quad += num_workers) {
        const uint32_t wanted_row = kRowsPerWarp * quad + row_slot;
        if (wanted_row < num_v_rows) {
          const uint32_t token_id = wanted_row / params.num_v_heads;
          const uint32_t head_id = wanted_row % params.num_v_heads;
          const auto v_in =
              pointer::offset(params.v_ptr, token_id * params.v_stride_bytes, head_id * head_stride_bytes);
          const auto v_dst = pointer::offset(
              params.v_out_ptr, token_id * params.v_out_stride_bytes, head_id * params.out_head_stride_bytes);
          store_as<Storage>(v_dst, load_as<Storage>(v_in, row_lane), row_lane);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

/// \brief Whether `fused_qknorm_rope_quarter_warp` covers this instantiation.
template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth>
inline constexpr bool kUseQuarterWarp =
#ifdef USE_ROCM
    false;
#else
    kHeadDim == 64 && kIsNeox && kRoundNormBeforeRope && !kCacheHasFullWidth && std::is_same_v<DType, CacheDType> &&
    kRopeDim > 0 && kRopeDim % 16 == 0;
#endif

/// \brief Shared launch tail of the three host runners: pick the index-type
/// instantiation, size the persistent grid from the occupancy table, launch.
template <auto kKernelI32, auto kKernelI64, typename Params>
void launch_qknorm_rope(const Params& params, bool is_int32, uint32_t num_works, DLDevice device, bool use_pdl) {
  using namespace host;
  const auto selected_kernel = is_int32 ? kKernelI32 : kKernelI64;
  const uint32_t kNumSM = runtime::get_sm_count(device.device_id);
  static const uint32_t kOccupancyTable[2] = {
      runtime::get_blocks_per_sm(kKernelI32, kThreadsPerBlock),
      runtime::get_blocks_per_sm(kKernelI64, kThreadsPerBlock),
  };
  const auto max_blocks = kOccupancyTable[is_int32 ? 0 : 1] * kNumSM;
  const auto needed_blocks = div_ceil(num_works, kWarpsPerBlock);
  const auto num_blocks = std::min(max_blocks, needed_blocks);
  LaunchKernel(num_blocks, kThreadsPerBlock, device).enable_pdl(use_pdl)(selected_kernel, params);
}

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth,
    bool kAllowHalfWarp = true>
struct QKNormRopeKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  // kAllowHalfWarp = false keeps the one-row-per-warp kernel, which tests compare against
  static constexpr bool kHalfWarp = kAllowHalfWarp && kUseHalfWarp<kHeadDim, kRopeDim, kIsNeox, kRoundNormBeforeRope>;
  static constexpr bool kQuarterWarp =
      kAllowHalfWarp &&
      kUseQuarterWarp<kHeadDim, kRopeDim, kIsNeox, DType, CacheDType, kRoundNormBeforeRope, kCacheHasFullWidth>;
  template <typename IdType>
  static constexpr auto kernel = [] {
    if constexpr (kQuarterWarp) {
      return fused_qknorm_rope_quarter_warp<kRopeDim, kUsePDL, DType, IdType, false>;
    } else if constexpr (kHalfWarp) {
      return fused_qknorm_rope_half_warp<
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          kCacheHasFullWidth,
          IdType,
          false>;
    } else {
      return fused_qknorm_rope_warp<
          kHeadDim,
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          false,
          kCacheHasFullWidth,
          IdType>;
    }
  }();

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto R = SymbolicSize{"rope_dim"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    R.set_value(kRopeDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim})
        .with_dtype<CacheDType>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_kv_heads = static_cast<uint32_t>(K.unwrap());
    if (num_tokens == 0 || (num_qo_heads == 0 && num_kv_heads == 0)) return;
    const auto q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    const auto k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    const auto head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));

    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    const auto params = QKNormRopeParams{
        .q_ptr = q.data_ptr(),
        .k_ptr = pointer::offset(k.data_ptr(), -k_offset),
        .q_weight_ptr = q_weight.data_ptr(),
        .k_weight_ptr = k_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .q_stride_bytes = q_stride_bytes,
        .k_stride_bytes = k_stride_bytes,
        .head_stride_bytes = head_stride_bytes,
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
        .eps = eps,
    };

    const auto num_rows = (num_qo_heads + num_kv_heads) * num_tokens;
    const auto num_works = kQuarterWarp ? div_ceil(num_rows, 4u) : kHalfWarp ? div_ceil(num_rows, 2u) : num_rows;
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth,
    bool kAllowHalfWarp = true>
struct QKNormRopeOutOfPlaceKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  // kAllowHalfWarp = false keeps the one-row-per-warp kernel, which tests compare against
  static constexpr bool kHalfWarp = kAllowHalfWarp && kUseHalfWarp<kHeadDim, kRopeDim, kIsNeox, kRoundNormBeforeRope>;
  static constexpr bool kQuarterWarp =
      kAllowHalfWarp &&
      kUseQuarterWarp<kHeadDim, kRopeDim, kIsNeox, DType, CacheDType, kRoundNormBeforeRope, kCacheHasFullWidth>;
  template <typename IdType>
  static constexpr auto kernel = [] {
    if constexpr (kQuarterWarp) {
      return fused_qknorm_rope_quarter_warp<kRopeDim, kUsePDL, DType, IdType, true>;
    } else if constexpr (kHalfWarp) {
      return fused_qknorm_rope_half_warp<
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          kCacheHasFullWidth,
          IdType,
          true>;
    } else {
      return fused_qknorm_rope_warp<
          kHeadDim,
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          false,
          kCacheHasFullWidth,
          IdType,
          true>;
    }
  }();

  /// \brief QK-norm + RoPE from q/k into q_out/k_out; q and k are left untouched.
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView k_out,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dqo = SymbolicSize{"q_out_stride"};
    auto Dko = SymbolicSize{"k_out_stride"};
    auto Ddo = SymbolicSize{"out_head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, Q, D}).with_strides({Dqo, Ddo, 1}).with_dtype<DType>().with_device(device).verify(q_out);
    TensorMatcher({N, K, D}).with_strides({Dko, Ddo, 1}).with_dtype<DType>().with_device(device).verify(k_out);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim})
        .with_dtype<CacheDType>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_kv_heads = static_cast<uint32_t>(K.unwrap());
    if (num_tokens == 0 || (num_qo_heads == 0 && num_kv_heads == 0)) return;
    const auto head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));
    const auto out_head_stride_bytes = static_cast<int64_t>(Ddo.unwrap() * sizeof(DType));

    QKNormRopeOutOfPlaceParams params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = pointer::offset(k.data_ptr(), -static_cast<int64_t>(num_qo_heads) * head_stride_bytes);
    params.q_weight_ptr = q_weight.data_ptr();
    params.k_weight_ptr = k_weight.data_ptr();
    params.cos_sin_cache_ptr = cos_sin_cache.data_ptr();
    params.positions = positions.data_ptr();
    params.q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    params.k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    params.head_stride_bytes = head_stride_bytes;
    params.num_qo_heads = num_qo_heads;
    params.num_kv_heads = num_kv_heads;
    params.num_tokens = num_tokens;
    params.eps = eps;
    params.q_out_ptr = q_out.data_ptr();
    params.k_out_ptr = pointer::offset(k_out.data_ptr(), -static_cast<int64_t>(num_qo_heads) * out_head_stride_bytes);
    params.q_out_stride_bytes = static_cast<int64_t>(Dqo.unwrap() * sizeof(DType));
    params.k_out_stride_bytes = static_cast<int64_t>(Dko.unwrap() * sizeof(DType));
    params.out_head_stride_bytes = out_head_stride_bytes;

    const auto num_rows = (num_qo_heads + num_kv_heads) * num_tokens;
    const auto num_works = kQuarterWarp ? div_ceil(num_rows, 4u) : kHalfWarp ? div_ceil(num_rows, 2u) : num_rows;
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth,
    bool kAllowHalfWarp = true>
struct QKNormRopeOutOfPlaceQKVKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  static constexpr bool kHalfWarp = kAllowHalfWarp && kUseHalfWarp<kHeadDim, kRopeDim, kIsNeox, kRoundNormBeforeRope>;
  static constexpr bool kQuarterWarp =
      kAllowHalfWarp &&
      kUseQuarterWarp<kHeadDim, kRopeDim, kIsNeox, DType, CacheDType, kRoundNormBeforeRope, kCacheHasFullWidth>;
  template <typename IdType>
  static constexpr auto kernel = [] {
    if constexpr (kQuarterWarp) {
      return fused_qknorm_rope_quarter_warp<kRopeDim, kUsePDL, DType, IdType, true, true>;
    } else if constexpr (kHalfWarp) {
      return fused_qknorm_rope_half_warp<
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          kCacheHasFullWidth,
          IdType,
          true,
          true>;
    } else {
      return fused_qknorm_rope_warp<
          kHeadDim,
          kRopeDim,
          kIsNeox,
          kUsePDL,
          DType,
          CacheDType,
          kRoundNormBeforeRope,
          false,
          kCacheHasFullWidth,
          IdType,
          true,
          true>;
    }
  }();

  /// \brief QK-norm + RoPE from q/k into q_out/k_out and dense V copy from v into v_out in one launch.
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView k_out,
      const tvm::ffi::TensorView v_out,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto V = SymbolicSize{"num_v_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dqo = SymbolicSize{"q_out_stride"};
    auto Dko = SymbolicSize{"k_out_stride"};
    auto Dvo = SymbolicSize{"v_out_stride"};
    auto Ddo = SymbolicSize{"out_head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, V, D}).with_strides({Dv, Dd, 1}).with_dtype<DType>().with_device(device).verify(v);
    TensorMatcher({N, Q, D}).with_strides({Dqo, Ddo, 1}).with_dtype<DType>().with_device(device).verify(q_out);
    TensorMatcher({N, K, D}).with_strides({Dko, Ddo, 1}).with_dtype<DType>().with_device(device).verify(k_out);
    TensorMatcher({N, V, D}).with_strides({Dvo, Ddo, 1}).with_dtype<DType>().with_device(device).verify(v_out);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim})
        .with_dtype<CacheDType>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_kv_heads = static_cast<uint32_t>(K.unwrap());
    const auto num_v_heads = static_cast<uint32_t>(V.unwrap());
    if (num_tokens == 0 || (num_qo_heads == 0 && num_kv_heads == 0 && num_v_heads == 0)) return;
    const auto head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));
    const auto out_head_stride_bytes = static_cast<int64_t>(Ddo.unwrap() * sizeof(DType));

    QKNormRopeOutOfPlaceQKVParams params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = pointer::offset(k.data_ptr(), -static_cast<int64_t>(num_qo_heads) * head_stride_bytes);
    params.q_weight_ptr = q_weight.data_ptr();
    params.k_weight_ptr = k_weight.data_ptr();
    params.cos_sin_cache_ptr = cos_sin_cache.data_ptr();
    params.positions = positions.data_ptr();
    params.q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    params.k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    params.head_stride_bytes = head_stride_bytes;
    params.num_qo_heads = num_qo_heads;
    params.num_kv_heads = num_kv_heads;
    params.num_tokens = num_tokens;
    params.eps = eps;
    params.q_out_ptr = q_out.data_ptr();
    params.k_out_ptr = pointer::offset(k_out.data_ptr(), -static_cast<int64_t>(num_qo_heads) * out_head_stride_bytes);
    params.q_out_stride_bytes = static_cast<int64_t>(Dqo.unwrap() * sizeof(DType));
    params.k_out_stride_bytes = static_cast<int64_t>(Dko.unwrap() * sizeof(DType));
    params.out_head_stride_bytes = out_head_stride_bytes;
    params.v_ptr = v.data_ptr();
    params.v_out_ptr = v_out.data_ptr();
    params.v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType));
    params.v_out_stride_bytes = static_cast<int64_t>(Dvo.unwrap() * sizeof(DType));
    params.num_v_heads = num_v_heads;

    const auto num_rows = (num_qo_heads + num_kv_heads + num_v_heads) * num_tokens;
    const auto num_works = kQuarterWarp ? div_ceil(num_rows, 4u) : kHalfWarp ? div_ceil(num_rows, 2u) : num_rows;
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth>
struct QKNormRopePackKVKernel {
  static_assert(!kCacheHasFullWidth, "KV packing does not support full-width cos/sin caches");
  template <typename IdType>
  static constexpr auto kernel = fused_qknorm_rope_warp<
      kHeadDim,
      kRopeDim,
      kIsNeox,
      kUsePDL,
      DType,
      CacheDType,
      kRoundNormBeforeRope,
      true,
      kCacheHasFullWidth,
      IdType>;

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_prefix,
      const tvm::ffi::TensorView v_prefix,
      const tvm::ffi::TensorView packed_k,
      const tvm::ffi::TensorView packed_v,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      int64_t batch_size,
      int64_t prefix_tokens,
      int64_t suffix_tokens,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto NP = SymbolicSize{"num_prefix_tokens"};
    auto B = SymbolicSize{"batch_size"};
    auto T = SymbolicSize{"packed_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto R = SymbolicSize{"rope_dim"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dkp = SymbolicSize{"k_prefix_stride"};
    auto Dvp = SymbolicSize{"v_prefix_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    N.set_value(batch_size * suffix_tokens);
    NP.set_value(batch_size * prefix_tokens);
    B.set_value(batch_size);
    T.set_value(prefix_tokens + suffix_tokens);
    D.set_value(kHeadDim);
    R.set_value(kRopeDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, K, D}).with_strides({Dv, Dd, 1}).with_dtype<DType>().with_device(device).verify(v);
    TensorMatcher({NP, K, D}).with_strides({Dkp, Dd, 1}).with_dtype<DType>().with_device(device).verify(k_prefix);
    TensorMatcher({NP, K, D}).with_strides({Dvp, Dd, 1}).with_dtype<DType>().with_device(device).verify(v_prefix);
    TensorMatcher({B, T, K, D}).with_dtype<DType>().with_device(device).verify(packed_k).verify(packed_v);
    RuntimeCheck(packed_k.is_contiguous(), "packed_k must be contiguous");
    RuntimeCheck(packed_v.is_contiguous(), "packed_v must be contiguous");
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, R}).with_dtype<CacheDType>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_kv_heads = static_cast<uint32_t>(K.unwrap());
    if (num_tokens == 0 || (num_qo_heads == 0 && num_kv_heads == 0)) return;
    const auto head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));
    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    QKNormRopePackKVParams params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = pointer::offset(k.data_ptr(), -k_offset);
    params.q_weight_ptr = q_weight.data_ptr();
    params.k_weight_ptr = k_weight.data_ptr();
    params.cos_sin_cache_ptr = cos_sin_cache.data_ptr();
    params.positions = positions.data_ptr();
    params.q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    params.k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    params.head_stride_bytes = head_stride_bytes;
    params.num_qo_heads = num_qo_heads;
    params.num_kv_heads = num_kv_heads;
    params.num_tokens = num_tokens;
    params.eps = eps;
    params.v_ptr = v.data_ptr();
    params.k_prefix_ptr = k_prefix.data_ptr();
    params.v_prefix_ptr = v_prefix.data_ptr();
    params.packed_k_ptr = packed_k.data_ptr();
    params.packed_v_ptr = packed_v.data_ptr();
    params.v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType));
    params.k_prefix_stride_bytes = static_cast<int64_t>(Dkp.unwrap() * sizeof(DType));
    params.v_prefix_stride_bytes = static_cast<int64_t>(Dvp.unwrap() * sizeof(DType));
    params.packed_token_stride_bytes = static_cast<int64_t>(num_kv_heads * kHeadDim * sizeof(DType));
    params.packed_head_stride_bytes = static_cast<int64_t>(kHeadDim * sizeof(DType));
    params.batch_size = static_cast<uint32_t>(batch_size);
    params.prefix_tokens = static_cast<uint32_t>(prefix_tokens);
    params.suffix_tokens = static_cast<uint32_t>(suffix_tokens);

    const uint32_t num_prefix_works = static_cast<uint32_t>(batch_size * prefix_tokens) * num_kv_heads;
    const uint32_t num_works =
        (num_qo_heads + num_kv_heads) * num_tokens + 2 * num_prefix_works + num_tokens * num_kv_heads;
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};


template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth>
struct QKNormRopePackSdmaQKVKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  template <typename IdType>
  static constexpr auto kernel = fused_qknorm_rope_warp<
      kHeadDim,
      kRopeDim,
      kIsNeox,
      kUsePDL,
      DType,
      CacheDType,
      kRoundNormBeforeRope,
      false,
      kCacheHasFullWidth,
      IdType,
      false,
      false,
      true>;

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView q_send,
      const tvm::ffi::TensorView k_send,
      const tvm::ffi::TensorView v_send,
      const tvm::ffi::TensorView own_q,
      const tvm::ffi::TensorView own_k,
      const tvm::ffi::TensorView own_v,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      int64_t world_size,
      int64_t rank,
      int64_t head_offset,
      int64_t group_heads,
      int64_t local_heads,
      float eps) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto Hsrc = SymbolicSize{"src_heads"};
    auto W = SymbolicSize{"world"};
    auto GH = SymbolicSize{"group_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dsp = SymbolicSize{"send_peer_stride"};
    auto Dst = SymbolicSize{"send_tok_stride"};
    auto Dot = SymbolicSize{"own_tok_stride"};
    auto Ddo = SymbolicSize{"out_head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    W.set_value(world_size);
    GH.set_value(group_heads);
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Hsrc, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, Hsrc, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, Hsrc, D}).with_strides({Dv, Dd, 1}).with_dtype<DType>().with_device(device).verify(v);
    TensorMatcher({W, N, GH, D}).with_strides({Dsp, Dst, Ddo, 1}).with_dtype<DType>().with_device(device).verify(q_send).verify(k_send).verify(v_send);
    TensorMatcher({N, GH, D}).with_strides({Dot, Ddo, 1}).with_dtype<DType>().with_device(device).verify(own_q).verify(own_k).verify(own_v);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim}).with_dtype<CacheDType>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto total_gh = static_cast<uint32_t>(world_size * group_heads);
    if (num_tokens == 0 || total_gh == 0) return;

    QKNormRopePackSdmaQKVParams params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.q_weight_ptr = q_weight.data_ptr();
    params.k_weight_ptr = k_weight.data_ptr();
    params.cos_sin_cache_ptr = cos_sin_cache.data_ptr();
    params.positions = positions.data_ptr();
    params.q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    params.k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    params.head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));
    params.num_qo_heads = total_gh;
    params.num_kv_heads = total_gh;
    params.num_tokens = num_tokens;
    params.eps = eps;
    params.v_ptr = v.data_ptr();
    params.v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType));
    params.q_send_ptr = q_send.data_ptr();
    params.k_send_ptr = k_send.data_ptr();
    params.v_send_ptr = v_send.data_ptr();
    params.own_q_ptr = own_q.data_ptr();
    params.own_k_ptr = own_k.data_ptr();
    params.own_v_ptr = own_v.data_ptr();
    params.send_peer_stride_bytes = static_cast<int64_t>(Dsp.unwrap() * sizeof(DType));
    params.send_tok_stride_bytes = static_cast<int64_t>(Dst.unwrap() * sizeof(DType));
    params.own_tok_stride_bytes = static_cast<int64_t>(Dot.unwrap() * sizeof(DType));
    params.out_head_stride_bytes = static_cast<int64_t>(Ddo.unwrap() * sizeof(DType));
    params.num_v_heads = total_gh;
    params.world_size = static_cast<uint32_t>(world_size);
    params.rank = static_cast<uint32_t>(rank);
    params.group_heads = static_cast<uint32_t>(group_heads);
    params.local_heads = static_cast<uint32_t>(local_heads);
    params.head_offset = static_cast<uint32_t>(head_offset);

    const uint32_t num_works = 3u * total_gh * num_tokens;
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};

}  // namespace sglang
