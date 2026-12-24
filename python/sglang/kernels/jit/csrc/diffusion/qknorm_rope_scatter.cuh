#pragma once

#include "qknorm_rope.cuh"

namespace sglang {

#if !defined(SGL_QKNORM_ROPE_PACKED_RN) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
#define SGL_QKNORM_ROPE_PACKED_RN 1
template <typename P>
SGL_DEVICE uint32_t packed_bits(P value) {
  return reinterpret_cast<const uint32_t&>(value);
}

template <typename P>
SGL_DEVICE P packed_from_bits(uint32_t bits) {
  return reinterpret_cast<const P&>(bits);
}

#define SGL_QKNORM_ROPE_SCATTER_PACKED_OP(NAME, BF16_OP, F16_OP)                              \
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
SGL_QKNORM_ROPE_SCATTER_PACKED_OP(packed_mul_rn, "mul.rn.bf16x2", "mul.rn.f16x2")
SGL_QKNORM_ROPE_SCATTER_PACKED_OP(packed_add_rn, "add.rn.bf16x2", "add.rn.f16x2")
SGL_QKNORM_ROPE_SCATTER_PACKED_OP(packed_sub_rn, "sub.rn.bf16x2", "sub.rn.f16x2")
#undef SGL_QKNORM_ROPE_SCATTER_PACKED_OP
#endif

/// \brief Parameters for batched multi-block out-of-place QK-RMSNorm + RoPE scatter.
///
/// Each entry ``i`` in ``head_table`` (shape ``[num_entries, 3]``, int64) holds:
///   - ``head_table[3 * i + 0]``: encoded source head index; ``>= 0`` selects Q head
///     ``enc``, ``< 0`` selects K head ``~enc`` (i.e. ``-(k_head + 1)``).
///   - ``head_table[3 * i + 1]``: destination base device address (bytes) for token 0.
///   - ``head_table[3 * i + 2]``: destination token stride in bytes.
struct QKNormRopeScatterParams {
  const void* __restrict__ q_ptr;
  const void* __restrict__ k_ptr;
  const void* __restrict__ q_weight_ptr;
  const void* __restrict__ k_weight_ptr;
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  const int64_t* __restrict__ head_table;
  int64_t q_stride_bytes;
  int64_t k_stride_bytes;
  int64_t head_stride_bytes;
  uint32_t num_entries;
  uint32_t num_tokens;
  float eps;
};

/// \brief Scattered head-block variant of ``fused_qknorm_rope_half_warp`` (head_dim 128).
///
/// Preserves bit-exact parity with ``fused_qknorm_rope_half_warp`` /
/// ``fused_qknorm_rope_warp`` while processing an arbitrary set of Q and K head
/// blocks (with distinct destination pointers and token strides) in a single
/// persistent launch, loading positions, cos/sin cache, and RMSNorm weights once
/// per token/warp.
template <
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth,
    typename IdType>
__global__ void fused_qknorm_rope_scatter_half_warp(const QKNormRopeScatterParams __grid_constant__ params) {
  using namespace device;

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

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t row_base = lane_id - row_lane;
  const uint32_t start_worker_id = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpThreads;
  const uint32_t num_workers = gridDim.x * kWarpsPerBlock;
  const uint32_t num_entries = params.num_entries;
  const uint32_t num_tokens = params.num_tokens;
  const uint32_t num_rows = num_entries * num_tokens;
  const uint32_t num_pairs = div_ceil(num_rows, 2u);

  const uint32_t partner_lane = row_base + (row_lane < kHalfRotaryLanes ? row_lane + kHalfRotaryLanes
                                            : row_lane < kRotaryLanes   ? row_lane - kHalfRotaryLanes
                                                                        : row_lane);
  const uint32_t cache_base = kIsNeox ? (kCacheHasFullWidth ? row_lane : row_lane % kHalfRotaryLanes) * kElems
                                      : row_lane * (kCacheHasFullWidth ? kElems : kElems / 2);
  constexpr uint32_t kCacheRun = kIsNeox || kCacheHasFullWidth ? kElems : kElems / 2;
  const auto cache_at = [](uint32_t p, uint32_t i) { return kIsNeox || kCacheHasFullWidth ? 2 * p + i : p; };
  const float row_eps = params.eps;

  const auto load_cache = [&](uint32_t token_id, CacheDType (&cos_vals)[kCacheRun], CacheDType (&sin_vals)[kCacheRun]) {
    if (row_lane < kRotaryLanes) {
      const auto pos = static_cast<int64_t>(static_cast<const IdType*>(params.positions)[token_id]);
      const auto cos_ptr =
          static_cast<const CacheDType*>(pointer::offset(params.cos_sin_cache_ptr, pos * kCosSinStrideBytes));
      const auto sin_ptr = cos_ptr + (kCacheHasFullWidth ? kRopeDim : kRopeDim / 2);
      load_cache_run(cos_ptr + cache_base, cos_vals);
      load_cache_run(sin_ptr + cache_base, sin_vals);
    }
  };

  const auto row_input = [&](uint32_t token_id, int64_t encoded_head) -> const void* {
    if (encoded_head >= 0) {
      return pointer::offset(
          params.q_ptr, token_id * params.q_stride_bytes, encoded_head * params.head_stride_bytes);
    }
    const int64_t k_head = ~encoded_head;
    return pointer::offset(params.k_ptr, token_id * params.k_stride_bytes, k_head * params.head_stride_bytes);
  };

  const auto transform = [&](Storage& vec,
                             const Storage& weight_vec,
                             const CacheDType (&cos_vals)[kCacheRun],
                             const CacheDType (&sin_vals)[kCacheRun]) {
    if constexpr (kRoundNormBeforeRope) {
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

  const int64_t* __restrict__ table = params.head_table;
  const auto q_weight_vec = load_as<Storage>(params.q_weight_ptr, row_lane);
  const auto k_weight_vec = load_as<Storage>(params.k_weight_ptr, row_lane);

  if (num_entries % 2 == 0 && num_tokens >= num_workers) {
    const uint32_t row_half = lane_id / kRowLanes;
    const uint32_t num_entry_pairs = num_entries / 2;
    for (uint32_t token_id = start_worker_id; token_id < num_tokens; token_id += num_workers) {
      CacheDType cos_vals[kCacheRun];
      CacheDType sin_vals[kCacheRun];
      load_cache(token_id, cos_vals, sin_vals);

      int64_t enc = load_cache_value(table, static_cast<int64_t>(row_half) * 3);
      int64_t dst_base = load_cache_value(table, static_cast<int64_t>(row_half) * 3 + 1);
      int64_t dst_stride = load_cache_value(table, static_cast<int64_t>(row_half) * 3 + 2);
      auto vec = load_as<Storage>(row_input(token_id, enc), row_lane);

      for (uint32_t entry_pair = 0; entry_pair < num_entry_pairs; ++entry_pair) {
        const uint32_t next_id = 2 * (entry_pair + 1) + row_half;
        int64_t next_enc = 0;
        int64_t next_dst_base = 0;
        int64_t next_dst_stride = 0;
        Storage next;
        if (entry_pair + 1 < num_entry_pairs) {
          next_enc = load_cache_value(table, static_cast<int64_t>(next_id) * 3);
          next_dst_base = load_cache_value(table, static_cast<int64_t>(next_id) * 3 + 1);
          next_dst_stride = load_cache_value(table, static_cast<int64_t>(next_id) * 3 + 2);
          next = load_as<Storage>(row_input(token_id, next_enc), row_lane);
        }
        transform(vec, enc >= 0 ? q_weight_vec : k_weight_vec, cos_vals, sin_vals);
        void* out_ptr = reinterpret_cast<void*>(dst_base + static_cast<int64_t>(token_id) * dst_stride);
        store_as<Storage>(out_ptr, vec, row_lane);
        enc = next_enc;
        dst_base = next_dst_base;
        dst_stride = next_dst_stride;
        vec = next;
      }
    }
  } else {
    for (uint32_t pair = start_worker_id; pair < num_pairs; pair += num_workers) {
      const uint32_t wanted_row = 2 * pair + lane_id / kRowLanes;
      const uint32_t row = wanted_row < num_rows ? wanted_row : num_rows - 1;
      const uint32_t token_id = row / num_entries;
      const uint32_t entry_id = row % num_entries;
      const int64_t enc = load_cache_value(table, static_cast<int64_t>(entry_id) * 3);
      const int64_t dst_base = load_cache_value(table, static_cast<int64_t>(entry_id) * 3 + 1);
      const int64_t dst_stride = load_cache_value(table, static_cast<int64_t>(entry_id) * 3 + 2);
      auto vec = load_as<Storage>(row_input(token_id, enc), row_lane);
      CacheDType cos_vals[kCacheRun];
      CacheDType sin_vals[kCacheRun];
      load_cache(token_id, cos_vals, sin_vals);
      transform(vec, enc >= 0 ? q_weight_vec : k_weight_vec, cos_vals, sin_vals);
      if (wanted_row < num_rows) {
        void* out_ptr = reinterpret_cast<void*>(dst_base + static_cast<int64_t>(token_id) * dst_stride);
        store_as<Storage>(out_ptr, vec, row_lane);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <
    int64_t kHeadDim,
    int64_t kRopeDim,
    bool kIsNeox,
    bool kUsePDL,
    typename DType,
    typename CacheDType,
    bool kRoundNormBeforeRope,
    bool kCacheHasFullWidth>
struct QKNormRopeScatterKernel {
  static_assert(
      kUseHalfWarp<kHeadDim, kRopeDim, kIsNeox, kRoundNormBeforeRope>,
      "QKNormRopeScatterKernel currently supports half-warp head_dim=128 configs");

  template <typename IdType>
  static constexpr auto kernel = fused_qknorm_rope_scatter_half_warp<
      kRopeDim,
      kIsNeox,
      kUsePDL,
      DType,
      CacheDType,
      kRoundNormBeforeRope,
      kCacheHasFullWidth,
      IdType>;

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView head_table,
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
    auto E = SymbolicSize{"num_entries"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({E, 3}).with_strides({3, 1}).with_dtype<int64_t>().with_device(device).verify(head_table);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kCacheHasFullWidth ? 2 * kRopeDim : kRopeDim})
        .with_dtype<CacheDType>()
        .with_device(device)
        .verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_entries = static_cast<uint32_t>(E.unwrap());
    if (num_tokens == 0 || num_entries == 0) return;

    QKNormRopeScatterParams params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.q_weight_ptr = q_weight.data_ptr();
    params.k_weight_ptr = k_weight.data_ptr();
    params.cos_sin_cache_ptr = cos_sin_cache.data_ptr();
    params.positions = positions.data_ptr();
    params.head_table = static_cast<const int64_t*>(head_table.data_ptr());
    params.q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType));
    params.k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType));
    params.head_stride_bytes = static_cast<int64_t>(Dd.unwrap() * sizeof(DType));
    params.num_entries = num_entries;
    params.num_tokens = num_tokens;
    params.eps = eps;

    const auto num_rows = num_entries * num_tokens;
    const auto num_works = div_ceil(num_rows, 2u);
    launch_qknorm_rope<kernel<int32_t>, kernel<int64_t>>(
        params, id_type.is_type<int32_t>(), num_works, device.unwrap(), kUsePDL);
  }
};

}  // namespace sglang
