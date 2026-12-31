#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

enum class RopeStyle { NONE, GPTJ, NEOX };

struct QKNormRopeStoreParams {
  const void* __restrict__ qkv;
  void* __restrict__ q_out;
  void* __restrict__ k_out;
  const void* __restrict__ positions;
  const float* __restrict__ cos_sin_cache;
  void* __restrict__ k_cache;
  void* __restrict__ v_cache;
  const void* __restrict__ cache_loc;
  int64_t stride_qkv;
  int64_t kv_stride;
  int64_t num_slots;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t num_rows;
  device::math::fast_mod_div_u32_t total_heads_div;
  float eps;
};

template <
    typename T,
    int64_t kHeadDim,
    RopeStyle kRopeStyle,
    bool kStoreKV,
    typename PosType,
    typename SlotType,
    bool kUsePDL>
__global__ void qk_norm_rope_store_kernel(const __grid_constant__ QKNormRopeStoreParams params) {
  using namespace device;
  using enum RopeStyle;
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t>);
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);

  constexpr uint32_t kLanes = (kHeadDim == 256) ? 32u : 16u;
  constexpr uint32_t kPairs = static_cast<uint32_t>(kHeadDim / (2 * kLanes));
  static_assert(kHeadDim == static_cast<int64_t>(2 * kLanes * kPairs));
  static_assert(kLanes % 2u == 0u);
  static_assert(kPairs % 2u == 0u);

  using Packed = packed_t<T>;
  static_assert(sizeof(Packed) == sizeof(uint32_t));
  using Storage = AlignedVector<Packed, kPairs>;
  using Trig = AlignedVector<float, kPairs>;
  static_assert(sizeof(Trig) == sizeof(Storage));

  const uint32_t lane = get_lane_id<kLanes>();
  const uint32_t worker = (blockIdx.x * blockDim.x + threadIdx.x) / kLanes;
  const uint32_t worker_stride = gridDim.x * (blockDim.x / kLanes);
  const uint32_t num_rows = params.num_rows;
  // Keep both half-warps converged across warp::reduce_sum when kLanes == 16.
  const uint32_t padded_rows = num_rows + ((kLanes == 16u) ? (num_rows & 1u) : 0u);

  PDLWaitPrimary<kUsePDL>();

  const auto* __restrict__ qkv = assume_global(static_cast<const T*>(params.qkv));
  auto* __restrict__ q_out = assume_global(static_cast<T*>(params.q_out));

  for (uint32_t row = worker; row < padded_rows; row += worker_stride) {
    const bool valid = row < num_rows;
    int64_t token = 0;
    uint32_t head = 0;
    const T* src = nullptr;
    Storage v;
    if (valid) {
      const auto [token_u32, head_u32] = math::div(row, params.total_heads_div);
      token = static_cast<int64_t>(token_u32);
      head = head_u32;
      src = qkv + token * params.stride_qkv + static_cast<int64_t>(head) * kHeadDim;
      v = load_as<Storage>(src, lane);
    } else {
      v.fill(cast<Packed, fp32x2_t>({0.0f, 0.0f}));
    }

    float sum_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kPairs; ++i) {
      if constexpr (std::is_same_v<T, bf16_t>) {
        sum_sq = math::fma_f32_bf16(v[i].x, v[i].x, sum_sq);
        sum_sq = math::fma_f32_bf16(v[i].y, v[i].y, sum_sq);
      } else {
        const auto x = cast<fp32x2_t>(v[i]);
        sum_sq = fmaf(x.x, x.x, sum_sq);
        sum_sq = fmaf(x.y, x.y, sum_sq);
      }
    }
    sum_sq = warp::reduce_sum<kLanes>(sum_sq);

    const float inv_rms = math::rsqrt(sum_sq / static_cast<float>(kHeadDim) + params.eps);
    const fp32x2_t inv_rms_x2{inv_rms, inv_rms};
#pragma unroll
    for (uint32_t i = 0; i < kPairs; ++i) {
      const auto x = cast<fp32x2_t>(v[i]);
      v[i] = cast<Packed, fp32x2_t>(math::mul_f32x2(x, inv_rms_x2));
    }

    if constexpr (kRopeStyle == NEOX) {
      // Keep both half-warps converged through the partner shuffle when kLanes == 16.
      uint32_t partner_bits[kPairs];
#pragma unroll
      for (uint32_t i = 0; i < kPairs; ++i) {
        partner_bits[i] = __shfl_xor_sync(0xffffffffu, load_as<uint32_t>(&v[i]), kLanes / 2u, kLanes);
      }
      if (!valid) {
        continue;
      }

      const auto* __restrict__ positions = assume_global(static_cast<const PosType*>(params.positions));
      const auto* __restrict__ cos_sin_cache = assume_global(params.cos_sin_cache);
      const int64_t pos = static_cast<int64_t>(positions[token]);
      const float* cs_row = cos_sin_cache + pos * kHeadDim;
      constexpr uint32_t kHalfLanes = kLanes / 2u;
      constexpr uint32_t kHalfPairs = kPairs / 2u;
      const uint32_t half_lane = lane & (kHalfLanes - 1u);
      const auto cos0 = load_as<Trig>(cs_row, 2u * half_lane);
      const auto cos1 = load_as<Trig>(cs_row, 2u * half_lane + 1u);
      const auto sin0 = load_as<Trig>(cs_row + kHeadDim / 2, 2u * half_lane);
      const auto sin1 = load_as<Trig>(cs_row + kHeadDim / 2, 2u * half_lane + 1u);
      const float sign = (lane < kHalfLanes) ? -1.0f : 1.0f;
#pragma unroll
      for (uint32_t i = 0; i < kPairs; ++i) {
        const uint32_t off = (i % kHalfPairs) * 2u;
        const float cx = (i < kHalfPairs) ? cos0[off] : cos1[off];
        const float cy = (i < kHalfPairs) ? cos0[off + 1u] : cos1[off + 1u];
        const float sx = (i < kHalfPairs) ? sin0[off] : sin1[off];
        const float sy = (i < kHalfPairs) ? sin0[off + 1u] : sin1[off + 1u];
        const auto x = cast<fp32x2_t>(v[i]);
        Packed partner;
        store_as<uint32_t>(&partner, partner_bits[i]);
        const auto y = cast<fp32x2_t>(partner);
        v[i] = cast<Packed, fp32x2_t>({
            __fmaf_rn(x.x, cx, sign * __fmul_rn(y.x, sx)),
            __fmaf_rn(x.y, cy, sign * __fmul_rn(y.y, sy)),
        });
      }
    } else {
      if (!valid) {
        continue;
      }
      if constexpr (kRopeStyle == GPTJ) {
        const auto* __restrict__ positions = assume_global(static_cast<const PosType*>(params.positions));
        const auto* __restrict__ cos_sin_cache = assume_global(params.cos_sin_cache);
        const int64_t pos = static_cast<int64_t>(positions[token]);
        const float* cs_row = cos_sin_cache + pos * kHeadDim;
        const auto cos_vec = load_as<Trig>(cs_row, lane);
        const auto sin_vec = load_as<Trig>(cs_row + kHeadDim / 2, lane);
#pragma unroll
        for (uint32_t i = 0; i < kPairs; ++i) {
          const auto [x, y] = cast<fp32x2_t>(v[i]);
          const float c = cos_vec[i];
          const float s = sin_vec[i];
          v[i] = cast<Packed, fp32x2_t>({x * c - y * s, x * s + y * c});
        }
      }
    }

    if (head < params.num_q_heads) {
      T* q_dst = q_out + (token * static_cast<int64_t>(params.num_q_heads) + static_cast<int64_t>(head)) * kHeadDim;
      store_as<Storage>(q_dst, v, lane);
    } else {
      const uint32_t k_head = head - params.num_q_heads;
      auto* __restrict__ k_out = assume_global(static_cast<T*>(params.k_out));
      T* k_dst = k_out + (token * static_cast<int64_t>(params.num_kv_heads) + static_cast<int64_t>(k_head)) * kHeadDim;
      store_as<Storage>(k_dst, v, lane);
      if constexpr (kStoreKV) {
        const auto* __restrict__ cache_loc = assume_global(static_cast<const SlotType*>(params.cache_loc));
        // Slot 0 is CUDA-graph padding; negative slots are SWA skip sentinels.
        const int64_t slot = static_cast<int64_t>(cache_loc[token]);
        if (slot > 0) {
          if (slot >= params.num_slots) {
            __trap();
          }
          auto* __restrict__ k_cache = assume_global(static_cast<T*>(params.k_cache));
          auto* __restrict__ v_cache = assume_global(static_cast<T*>(params.v_cache));
          const int64_t kv_offset = slot * params.kv_stride + static_cast<int64_t>(k_head) * kHeadDim;
          const auto val = load_as<Storage>(src + static_cast<int64_t>(params.num_kv_heads) * kHeadDim, lane);
          store_as<Storage>(k_cache + kv_offset, v, lane);
          store_as<Storage>(v_cache + kv_offset, val, lane);
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Weightless per-head QK RMSNorm + optional GPT-J/NeoX RoPE + optional KV-cache store.
// When RoPE is enabled, `positions` values must satisfy `0 <= pos < cos_sin_cache.shape[0]`.
template <typename T, int64_t kHeadDim, bool kUsePDL>
struct QKNormRopeStoreKernel {
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t>);
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);

  static constexpr uint32_t kThreads = 128u;
  static constexpr uint32_t kLanes = (kHeadDim == 256) ? 32u : 16u;
  static constexpr uint32_t kPairs = static_cast<uint32_t>(kHeadDim / (2 * kLanes));
  static constexpr int64_t kAlignBytes = static_cast<int64_t>(sizeof(device::AlignedVector<packed_t<T>, kPairs>));
  static constexpr uint32_t kRowsPerBlock = kThreads / kLanes;
  static_assert(kRowsPerBlock % 2 == 0);

  static void run_norm(tvm::ffi::TensorView qkv, tvm::ffi::TensorView q_out, tvm::ffi::TensorView k_out, float eps) {
    invoke<RopeStyle::NONE, false>(qkv, q_out, k_out, nullptr, nullptr, nullptr, nullptr, nullptr, eps);
  }

  static void run_norm_rope(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView cos_sin_cache,
      float eps) {
    invoke<RopeStyle::GPTJ, false>(qkv, q_out, k_out, &positions, &cos_sin_cache, nullptr, nullptr, nullptr, eps);
  }

  static void run_norm_rope_neox(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView cos_sin_cache,
      float eps) {
    invoke<RopeStyle::NEOX, false>(qkv, q_out, k_out, &positions, &cos_sin_cache, nullptr, nullptr, nullptr, eps);
  }

  static void run_norm_store(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView cache_loc,
      float eps) {
    invoke<RopeStyle::NONE, true>(qkv, q_out, k_out, nullptr, nullptr, &k_cache, &v_cache, &cache_loc, eps);
  }

  static void run_norm_rope_store(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView cache_loc,
      float eps) {
    invoke<RopeStyle::GPTJ, true>(qkv, q_out, k_out, &positions, &cos_sin_cache, &k_cache, &v_cache, &cache_loc, eps);
  }

  static void run_norm_rope_neox_store(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView cache_loc,
      float eps) {
    invoke<RopeStyle::NEOX, true>(qkv, q_out, k_out, &positions, &cos_sin_cache, &k_cache, &v_cache, &cache_loc, eps);
  }

 private:
  template <RopeStyle kRopeStyle, bool kStoreKV>
  static void invoke(
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      const tvm::ffi::TensorView* positions,
      const tvm::ffi::TensorView* cos_sin_cache,
      const tvm::ffi::TensorView* k_cache,
      const tvm::ffi::TensorView* v_cache,
      const tvm::ffi::TensorView* cache_loc,
      float eps) {
    using namespace host;
    constexpr bool kHasRope = kRopeStyle != RopeStyle::NONE;

    auto N = SymbolicSize{"num_tokens"};
    auto QWidth = SymbolicSize{"q_width"};
    auto KVWidth = SymbolicSize{"kv_width"};
    auto QKVCols = SymbolicSize{"qkv_cols"};
    auto StrideQKV = SymbolicSize{"stride_qkv"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLCUDA>();

    TensorMatcher({N, QWidth})  //
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kAlignBytes)
        .verify(q_out);

    TensorMatcher({N, KVWidth})  //
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kAlignBytes)
        .verify(k_out);

    int64_t num_slots = 0;
    int64_t kv_stride = 0;
    if constexpr (kStoreKV) {
      auto Slots = SymbolicSize{"num_slots"};
      auto KVStride = SymbolicSize{"kv_stride"};
      TensorMatcher({Slots, KVWidth})  //
          .with_strides({KVStride, 1})
          .with_dtype<T>()
          .with_device(device_sym)
          .ensure_alignment(kAlignBytes)
          .verify(*k_cache)
          .verify(*v_cache);
      TensorMatcher({N})  //
          .with_dtype<int32_t, int64_t>()
          .with_device(device_sym)
          .verify(*cache_loc);
      num_slots = Slots.unwrap();
      kv_stride = KVStride.unwrap();
      CHECK_HOST(num_slots <= 1 || kv_stride >= KVWidth.unwrap())
          << "kv_stride " << kv_stride << " < kv_width " << KVWidth.unwrap();
    }

    TensorMatcher({N, QKVCols})  //
        .with_strides({StrideQKV, 1})
        .with_dtype<T>()
        .with_device(device_sym)
        .ensure_alignment(kAlignBytes)
        .verify(qkv);

    if constexpr (kHasRope) {
      auto MaxPos = SymbolicSize{"max_pos"};
      TensorMatcher({N})  //
          .with_dtype<int32_t, int64_t>()
          .with_device(device_sym)
          .verify(*positions);
      TensorMatcher({MaxPos, kHeadDim})  //
          .with_dtype<float>()
          .with_device(device_sym)
          .ensure_alignment(kAlignBytes)
          .verify(*cos_sin_cache);
      CHECK_HOST(MaxPos.unwrap() > 0) << "cos_sin_cache must be non-empty";
    }

    const int64_t q_width = QWidth.unwrap();
    const int64_t kv_width = KVWidth.unwrap();
    CHECK_HOST(q_width > 0 && q_width % kHeadDim == 0)
        << "q_width " << q_width << " must be a positive multiple of " << kHeadDim;
    CHECK_HOST(kv_width > 0 && kv_width % kHeadDim == 0)
        << "kv_width " << kv_width << " must be a positive multiple of " << kHeadDim;

    const int64_t num_q_heads = q_width / kHeadDim;
    const int64_t num_kv_heads = kv_width / kHeadDim;
    const int64_t total_heads = num_q_heads + num_kv_heads;
    const int64_t min_cols = (num_q_heads + num_kv_heads * (kStoreKV ? 2 : 1)) * kHeadDim;
    CHECK_HOST(QKVCols.unwrap() >= min_cols) << "qkv width " << QKVCols.unwrap() << " < required " << min_cols;
    const int64_t num_tokens = N.unwrap();
    CHECK_HOST(num_tokens <= 1 || StrideQKV.unwrap() >= QKVCols.unwrap())
        << "stride_qkv " << StrideQKV.unwrap() << " < qkv width " << QKVCols.unwrap();
    CHECK_HOST(total_heads < (int64_t{1} << 31)) << "total heads " << total_heads << " exceeds fast_mod_div limit";

    if (num_tokens == 0) {
      return;
    }

    const int64_t num_rows_i64 = num_tokens * total_heads;
    CHECK_HOST(num_rows_i64 <= std::numeric_limits<int32_t>::max())
        << "num_rows " << num_rows_i64 << " exceeds int32_t limit";
    const uint32_t num_rows = static_cast<uint32_t>(num_rows_i64);
    const DLDevice dev = device_sym.unwrap();

    const auto params = QKNormRopeStoreParams{
        .qkv = qkv.data_ptr(),
        .q_out = q_out.data_ptr(),
        .k_out = k_out.data_ptr(),
        .positions = kHasRope ? positions->data_ptr() : nullptr,
        .cos_sin_cache = kHasRope ? static_cast<const float*>(cos_sin_cache->data_ptr()) : nullptr,
        .k_cache = kStoreKV ? k_cache->data_ptr() : nullptr,
        .v_cache = kStoreKV ? v_cache->data_ptr() : nullptr,
        .cache_loc = kStoreKV ? cache_loc->data_ptr() : nullptr,
        .stride_qkv = StrideQKV.unwrap(),
        .kv_stride = kv_stride,
        .num_slots = num_slots,
        .num_q_heads = static_cast<uint32_t>(num_q_heads),
        .num_kv_heads = static_cast<uint32_t>(num_kv_heads),
        .num_rows = num_rows,
        .total_heads_div = device::math::fast_mod_div_u32_t{static_cast<uint32_t>(total_heads)},
        .eps = eps,
    };

    const auto launch = [&]<typename PosType, typename SlotType>() {
      constexpr auto kernel = qk_norm_rope_store_kernel<T, kHeadDim, kRopeStyle, kStoreKV, PosType, SlotType, kUsePDL>;
      static const uint32_t max_occupancy = runtime::get_blocks_per_sm(kernel, kThreads);
      const uint32_t num_sm = runtime::get_sm_count(dev.device_id);
      const uint32_t needed_blocks = div_ceil(num_rows, kRowsPerBlock);
      const uint32_t blocks = std::min(num_sm * max_occupancy, needed_blocks);
      LaunchKernel(blocks, kThreads, dev).enable_pdl(kUsePDL)(kernel, params);
    };

    const auto dispatch_slot = [&]<typename PosType>() {
      if constexpr (!kStoreKV) {
        launch.template operator()<PosType, int64_t>();
      } else if (is_type<int32_t>(cache_loc->dtype())) {
        launch.template operator()<PosType, int32_t>();
      } else {
        launch.template operator()<PosType, int64_t>();
      }
    };

    if constexpr (!kHasRope) {
      dispatch_slot.template operator()<int64_t>();
    } else if (is_type<int32_t>(positions->dtype())) {
      dispatch_slot.template operator()<int32_t>();
    } else {
      dispatch_slot.template operator()<int64_t>();
    }
  }
};

}  // namespace sglang
