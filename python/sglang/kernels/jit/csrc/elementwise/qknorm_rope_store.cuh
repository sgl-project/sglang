#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/impl/norm.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>

namespace sglang {

struct FusedQKNormRopeStoreParams {
  void* __restrict__ q_ptr;
  void* __restrict__ k_ptr;  // pre-offset by -num_qo_heads * head_stride_bytes
  const void* __restrict__ q_weight;
  const void* __restrict__ k_weight;
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  void* __restrict__ v_ptr;
  void* __restrict__ k_cache;  // pre-offset by -num_qo_heads * head_stride_bytes (or fp8 head_dim bytes)
  void* __restrict__ v_cache;
  const void* __restrict__ out_loc;
  void* __restrict__ q_fp8_out;  // non-null when emitting FP8 Q
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  int64_t q_stride_bytes;
  int64_t k_stride_bytes;
  int64_t v_stride_bytes;
  int64_t cache_stride_bytes;
  int64_t head_stride_bytes;
  int64_t reserved_skip_index;
  float eps;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
};

template <uint32_t kPacks, typename Float>
__device__ __forceinline__ device::AlignedVector<fp8_e4m3_t, kPacks * 2>
pack_to_fp8(const device::AlignedVector<packed_t<Float>, kPacks>& vec, float inv_scale) {
  using namespace device;
  AlignedVector<fp8_e4m3_t, kPacks * 2> out;
#pragma unroll
  for (uint32_t j = 0; j < kPacks; ++j) {
    const auto [a, b] = cast<fp32x2_t>(vec[j]);
    out[2 * j] = static_cast<fp8_e4m3_t>(a * inv_scale);
    out[2 * j + 1] = static_cast<fp8_e4m3_t>(b * inv_scale);
  }
  return out;
}

constexpr uint32_t kQKNormRopeWarpsPerBlock = 4;
constexpr uint32_t kQKNormRopeBlockSize = kQKNormRopeWarpsPerBlock * device::kWarpThreads;

// Register-only RoPE over normalized packed pairs already distributed across kRowLanes lanes.
// For NeoX: lanes [0, kRowLanes/2) hold the first half and lanes [kRowLanes/2, kRowLanes) hold
// the second half, so a single warp XOR shuffle pairs each element with its rotation partner
// without shared memory or an intermediate global-memory round-trip.
// Matches rope.cuh's exact FP32 arithmetic:
//   out_x = x * cos - y * sin
//   out_y = x * sin + y * cos
template <bool kIsNeox, uint32_t kRowLanes, uint32_t kPacks, typename Float>
__device__ __forceinline__ device::AlignedVector<packed_t<Float>, kPacks> apply_rope_in_reg(
    device::AlignedVector<packed_t<Float>, kPacks> vec,
    const void* __restrict__ cos_ptr,
    const void* __restrict__ sin_ptr,
    uint32_t row_lane) {
  using namespace device;
  using Packed = packed_t<Float>;
  if constexpr (kIsNeox) {
    constexpr uint32_t kHalfLanes = kRowLanes / 2;
    const uint32_t half_lane = row_lane & (kHalfLanes - 1);
    const bool is_second_half = row_lane >= kHalfLanes;
    const auto* __restrict__ cos_p = static_cast<const fp32x2_t*>(cos_ptr) + half_lane * kPacks;
    const auto* __restrict__ sin_p = static_cast<const fp32x2_t*>(sin_ptr) + half_lane * kPacks;

#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      uint32_t bits;
      static_assert(sizeof(Packed) == sizeof(uint32_t));
      memcpy(&bits, &vec[j], sizeof(uint32_t));
      const uint32_t peer_bits = __shfl_xor_sync(0xffffffffu, bits, kHalfLanes);
      Packed peer_p;
      memcpy(&peer_p, &peer_bits, sizeof(uint32_t));

      const auto [s0, s1] = cast<fp32x2_t>(vec[j]);
      const auto [p0, p1] = cast<fp32x2_t>(peer_p);
      const auto [c0, c1] = __ldg(cos_p + j);
      const auto [sn0, sn1] = __ldg(sin_p + j);
      const float x0 = is_second_half ? p0 : s0;
      const float y0 = is_second_half ? s0 : p0;
      const float x1 = is_second_half ? p1 : s1;
      const float y1 = is_second_half ? s1 : p1;
      const float o0 = is_second_half ? (x0 * sn0 + y0 * c0) : (x0 * c0 - y0 * sn0);
      const float o1 = is_second_half ? (x1 * sn1 + y1 * c1) : (x1 * c1 - y1 * sn1);
      vec[j] = cast<Packed, fp32x2_t>({o0, o1});
    }
    return vec;
  } else {
    const auto* __restrict__ cos_p = static_cast<const float*>(cos_ptr) + row_lane * kPacks;
    const auto* __restrict__ sin_p = static_cast<const float*>(sin_ptr) + row_lane * kPacks;
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      const auto [x, y] = cast<fp32x2_t>(vec[j]);
      const float c = __ldg(cos_p + j);
      const float s = __ldg(sin_p + j);
      vec[j] = cast<Packed, fp32x2_t>({x * c - y * s, x * s + y * c});
    }
    return vec;
  }
}

// Half-warp (16 lanes/row, 2 rows/warp) specialization for head_dim == 128.
// Bit-identical to fused_qknorm_half_warp + fused_rope[_store]_kernel.
template <bool kIsNeox, bool kFuseKVStore, bool kWriteKInPlace, bool kUsePDL, typename Float, typename IdType>
__global__ __launch_bounds__(kQKNormRopeBlockSize) void fused_qknorm_rope_store_half_warp(
    const __grid_constant__ FusedQKNormRopeStoreParams params) {
  using namespace device;

  constexpr int64_t kHeadDim = 128;
  constexpr uint32_t kRowLanes = 16;
  constexpr int64_t kCosSinStrideBytes = kHeadDim * sizeof(float);
  using Packed = packed_t<Float>;
  constexpr uint32_t kPacks = kHeadDim / (2 * kRowLanes);
  using Storage = AlignedVector<Packed, kPacks>;

  static_assert(sizeof(Float) == 2, "Only support FP16/BF16");

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t num_workers = gridDim.x * kQKNormRopeWarpsPerBlock;
  const uint32_t num_q_and_k_heads = params.num_qo_heads + params.num_kv_heads;
  const uint32_t num_rows = num_q_and_k_heads * params.num_tokens;
  const uint32_t num_pairs = (num_rows + 1) / 2;
  const uint32_t start_worker_id = blockIdx.x * kQKNormRopeWarpsPerBlock + threadIdx.x / kWarpThreads;

  const auto cos_cache_ptr = params.cos_sin_cache_ptr;
  const auto sin_cache_ptr = pointer::offset(params.cos_sin_cache_ptr, kCosSinStrideBytes / 2);

  PDLWaitPrimary<kUsePDL>();

  for (uint32_t pair = start_worker_id; pair < num_pairs; pair += num_workers) {
    // Recompute the last row on an odd tail so all 32 warp lanes participate in shuffles, then skip store.
    const uint32_t wanted_row = 2 * pair + (lane_id / kRowLanes);
    const uint32_t row = wanted_row < num_rows ? wanted_row : (num_rows - 1);
    const uint32_t token_id = row / num_q_and_k_heads;
    const uint32_t head_id = row - token_id * num_q_and_k_heads;
    const bool load_q = head_id < params.num_qo_heads;
    const auto input_base = load_q
                                ? pointer::offset(params.q_ptr, static_cast<int64_t>(token_id) * params.q_stride_bytes)
                                : pointer::offset(params.k_ptr, static_cast<int64_t>(token_id) * params.k_stride_bytes);
    const auto input = pointer::offset(input_base, static_cast<int64_t>(head_id) * params.head_stride_bytes);
    const auto weight_ptr = load_q ? params.q_weight : params.k_weight;
    auto vec = load_as<Storage>(input, row_lane);
    const auto w_vec = load_as<Storage>(weight_ptr, row_lane);

    vec = norm::apply_norm_half_warp(vec, w_vec, params.eps);

    const int64_t pos = static_cast<int64_t>(static_cast<const IdType*>(params.positions)[token_id]);
    const auto cos_ptr = pointer::offset(cos_cache_ptr, pos * kCosSinStrideBytes);
    const auto sin_ptr = pointer::offset(sin_cache_ptr, pos * kCosSinStrideBytes);
    vec = apply_rope_in_reg<kIsNeox, kRowLanes, kPacks, Float>(vec, cos_ptr, sin_ptr, row_lane);

    if (wanted_row < num_rows) {
      if (load_q) {
        store_as<Storage>(input, vec, row_lane);
      } else {
        if constexpr (!kFuseKVStore || kWriteKInPlace) {
          store_as<Storage>(input, vec, row_lane);
        }
        if constexpr (kFuseKVStore) {
          const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
          const auto k_out = pointer::offset(
              params.k_cache,
              loc * params.cache_stride_bytes,
              static_cast<int64_t>(head_id) * params.head_stride_bytes);
          store_as<Storage>(k_out, vec, row_lane);
        }
      }
    }
  }

  if constexpr (kFuseKVStore) {
    __syncwarp();
    const uint32_t num_v_rows = params.num_kv_heads * params.num_tokens;
    const uint32_t num_v_workers = num_workers * 2;
    for (uint32_t v_idx = blockIdx.x * (kQKNormRopeWarpsPerBlock * 2) + (threadIdx.x / kRowLanes); v_idx < num_v_rows;
         v_idx += num_v_workers) {
      const uint32_t token_id = v_idx / params.num_kv_heads;
      const uint32_t head_id = v_idx - token_id * params.num_kv_heads;
      const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
      const auto v_in = pointer::offset(
          params.v_ptr,
          static_cast<int64_t>(token_id) * params.v_stride_bytes,
          static_cast<int64_t>(head_id) * params.head_stride_bytes);
      const auto v_out = pointer::offset(
          params.v_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * params.head_stride_bytes);
      store_as<Storage>(v_out, load_as<Storage>(v_in, row_lane), row_lane);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Warp-level (32 lanes/row, 1 row/warp) specialization for head_dim in {64, 128, 256}.
template <
    int64_t kHeadDim,
    bool kIsNeox,
    bool kFuseKVStore,
    bool kWriteKInPlace,
    bool kUsePDL,
    typename Float,
    typename IdType>
__global__ __launch_bounds__(kQKNormRopeBlockSize) void fused_qknorm_rope_store_warp(
    const __grid_constant__ FusedQKNormRopeStoreParams params) {
  using namespace device;

  constexpr uint32_t kRowLanes = kWarpThreads;
  constexpr int64_t kCosSinStrideBytes = kHeadDim * sizeof(float);
  using Packed = packed_t<Float>;
  constexpr uint32_t kPacks = kHeadDim / (2 * kRowLanes);
  using Storage = AlignedVector<Packed, kPacks>;

  static_assert(sizeof(Float) == 2, "Only support FP16/BF16");
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t num_workers = gridDim.x * kQKNormRopeWarpsPerBlock;
  const uint32_t num_q_and_k_heads = params.num_qo_heads + params.num_kv_heads;
  const uint32_t num_rows = num_q_and_k_heads * params.num_tokens;
  const uint32_t start_worker_id = blockIdx.x * kQKNormRopeWarpsPerBlock + threadIdx.x / kWarpThreads;

  const auto cos_cache_ptr = params.cos_sin_cache_ptr;
  const auto sin_cache_ptr = pointer::offset(params.cos_sin_cache_ptr, kCosSinStrideBytes / 2);

  PDLWaitPrimary<kUsePDL>();

  for (uint32_t row = start_worker_id; row < num_rows; row += num_workers) {
    const uint32_t token_id = row / num_q_and_k_heads;
    const uint32_t head_id = row - token_id * num_q_and_k_heads;
    const bool load_q = head_id < params.num_qo_heads;
    const auto input_base = load_q
                                ? pointer::offset(params.q_ptr, static_cast<int64_t>(token_id) * params.q_stride_bytes)
                                : pointer::offset(params.k_ptr, static_cast<int64_t>(token_id) * params.k_stride_bytes);
    const auto input = pointer::offset(input_base, static_cast<int64_t>(head_id) * params.head_stride_bytes);
    const auto weight_ptr = load_q ? params.q_weight : params.k_weight;
    auto vec = load_as<Storage>(input, lane_id);
    const auto w_vec = load_as<Storage>(weight_ptr, lane_id);

    vec = norm::apply_norm_warp<kHeadDim>(vec, w_vec, params.eps);

    const int64_t pos = static_cast<int64_t>(static_cast<const IdType*>(params.positions)[token_id]);
    const auto cos_ptr = pointer::offset(cos_cache_ptr, pos * kCosSinStrideBytes);
    const auto sin_ptr = pointer::offset(sin_cache_ptr, pos * kCosSinStrideBytes);
    vec = apply_rope_in_reg<kIsNeox, kRowLanes, kPacks, Float>(vec, cos_ptr, sin_ptr, lane_id);

    if (load_q) {
      store_as<Storage>(input, vec, lane_id);
    } else {
      if constexpr (!kFuseKVStore || kWriteKInPlace) {
        store_as<Storage>(input, vec, lane_id);
      }
      if constexpr (kFuseKVStore) {
        const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
        const auto k_out = pointer::offset(
            params.k_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * params.head_stride_bytes);
        store_as<Storage>(k_out, vec, lane_id);
      }
    }
  }

  if constexpr (kFuseKVStore) {
    __syncwarp();
    const uint32_t num_v_rows = params.num_kv_heads * params.num_tokens;
    for (uint32_t v_idx = start_worker_id; v_idx < num_v_rows; v_idx += num_workers) {
      const uint32_t token_id = v_idx / params.num_kv_heads;
      const uint32_t head_id = v_idx - token_id * params.num_kv_heads;
      const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
      const auto v_in = pointer::offset(
          params.v_ptr,
          static_cast<int64_t>(token_id) * params.v_stride_bytes,
          static_cast<int64_t>(head_id) * params.head_stride_bytes);
      const auto v_out = pointer::offset(
          params.v_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * params.head_stride_bytes);
      store_as<Storage>(v_out, load_as<Storage>(v_in, lane_id), lane_id);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Half-warp (16 lanes/row, 2 rows/warp) FP8-KV specialization for head_dim == 128.
// Fuses Q/K RMSNorm + RoPE + optional FP8 Q cast + FP8 K/V cache scatter in one persistent PDL kernel.
// Bit-identical to fused_qknorm_half_warp + fused_rope_kernel + fused_fp8_qkv_kv_cache_kernel.
template <bool kIsNeox, bool kQuantizeQ, bool kUsePDL, typename Float, typename IdType>
__global__ __launch_bounds__(kQKNormRopeBlockSize) void fused_qknorm_rope_store_fp8_half_warp(
    const __grid_constant__ FusedQKNormRopeStoreParams params) {
  using namespace device;

  constexpr int64_t kHeadDim = 128;
  constexpr uint32_t kRowLanes = 16;
  constexpr int64_t kCosSinStrideBytes = kHeadDim * sizeof(float);
  using Packed = packed_t<Float>;
  constexpr uint32_t kPacks = kHeadDim / (2 * kRowLanes);
  using Storage = AlignedVector<Packed, kPacks>;
  using Fp8Storage = AlignedVector<fp8_e4m3_t, kPacks * 2>;

  static_assert(sizeof(Float) == 2, "Only support FP16/BF16");

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t row_lane = lane_id % kRowLanes;
  const uint32_t num_workers = gridDim.x * kQKNormRopeWarpsPerBlock;
  const uint32_t num_q_and_k_heads = params.num_qo_heads + params.num_kv_heads;
  const uint32_t num_rows = num_q_and_k_heads * params.num_tokens;
  const uint32_t num_pairs = (num_rows + 1) / 2;
  const uint32_t start_worker_id = blockIdx.x * kQKNormRopeWarpsPerBlock + threadIdx.x / kWarpThreads;

  const auto cos_cache_ptr = params.cos_sin_cache_ptr;
  const auto sin_cache_ptr = pointer::offset(params.cos_sin_cache_ptr, kCosSinStrideBytes / 2);

  PDLWaitPrimary<kUsePDL>();

  const float inv_k = 1.0f / (*params.k_scale);
  const float inv_v = 1.0f / (*params.v_scale);
  const int64_t q_fp8_stride_bytes = static_cast<int64_t>(params.num_qo_heads) * kHeadDim;

  for (uint32_t pair = start_worker_id; pair < num_pairs; pair += num_workers) {
    const uint32_t wanted_row = 2 * pair + (lane_id / kRowLanes);
    const uint32_t row = wanted_row < num_rows ? wanted_row : (num_rows - 1);
    const uint32_t token_id = row / num_q_and_k_heads;
    const uint32_t head_id = row - token_id * num_q_and_k_heads;
    const bool load_q = head_id < params.num_qo_heads;
    const auto input_base = load_q
                                ? pointer::offset(params.q_ptr, static_cast<int64_t>(token_id) * params.q_stride_bytes)
                                : pointer::offset(params.k_ptr, static_cast<int64_t>(token_id) * params.k_stride_bytes);
    const auto input = pointer::offset(input_base, static_cast<int64_t>(head_id) * params.head_stride_bytes);
    const auto weight_ptr = load_q ? params.q_weight : params.k_weight;
    auto vec = load_as<Storage>(input, row_lane);
    const auto w_vec = load_as<Storage>(weight_ptr, row_lane);

    vec = norm::apply_norm_half_warp(vec, w_vec, params.eps);

    const int64_t pos = static_cast<int64_t>(static_cast<const IdType*>(params.positions)[token_id]);
    const auto cos_ptr = pointer::offset(cos_cache_ptr, pos * kCosSinStrideBytes);
    const auto sin_ptr = pointer::offset(sin_cache_ptr, pos * kCosSinStrideBytes);
    vec = apply_rope_in_reg<kIsNeox, kRowLanes, kPacks, Float>(vec, cos_ptr, sin_ptr, row_lane);

    if (wanted_row < num_rows) {
      if (load_q) {
        if constexpr (kQuantizeQ) {
          const auto q_out = pointer::offset(
              params.q_fp8_out,
              static_cast<int64_t>(token_id) * q_fp8_stride_bytes + static_cast<int64_t>(head_id) * kHeadDim);
          store_as<Fp8Storage>(q_out, pack_to_fp8<kPacks, Float>(vec, 1.0f), row_lane);
        } else {
          store_as<Storage>(input, vec, row_lane);
        }
      } else {
        const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
        if (loc != params.reserved_skip_index) {
          const auto k_out = pointer::offset(
              params.k_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * kHeadDim);
          store_as<Fp8Storage>(k_out, pack_to_fp8<kPacks, Float>(vec, inv_k), row_lane);
        }
      }
    }
  }

  __syncwarp();
  const uint32_t num_v_rows = params.num_kv_heads * params.num_tokens;
  const uint32_t num_v_workers = num_workers * 2;
  for (uint32_t v_idx = blockIdx.x * (kQKNormRopeWarpsPerBlock * 2) + (threadIdx.x / kRowLanes); v_idx < num_v_rows;
       v_idx += num_v_workers) {
    const uint32_t token_id = v_idx / params.num_kv_heads;
    const uint32_t head_id = v_idx - token_id * params.num_kv_heads;
    const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
    if (loc != params.reserved_skip_index) {
      const auto v_in = pointer::offset(
          params.v_ptr,
          static_cast<int64_t>(token_id) * params.v_stride_bytes,
          static_cast<int64_t>(head_id) * params.head_stride_bytes);
      const auto v_out =
          pointer::offset(params.v_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * kHeadDim);
      const auto v_vec = load_as<Storage>(v_in, row_lane);
      store_as<Fp8Storage>(v_out, pack_to_fp8<kPacks, Float>(v_vec, inv_v), row_lane);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Warp-level (32 lanes/row, 1 row/warp) FP8-KV specialization for head_dim in {64, 128, 256}.
template <int64_t kHeadDim, bool kIsNeox, bool kQuantizeQ, bool kUsePDL, typename Float, typename IdType>
__global__ __launch_bounds__(kQKNormRopeBlockSize) void fused_qknorm_rope_store_fp8_warp(
    const __grid_constant__ FusedQKNormRopeStoreParams params) {
  using namespace device;

  constexpr uint32_t kRowLanes = kWarpThreads;
  constexpr int64_t kCosSinStrideBytes = kHeadDim * sizeof(float);
  using Packed = packed_t<Float>;
  constexpr uint32_t kPacks = kHeadDim / (2 * kRowLanes);
  using Storage = AlignedVector<Packed, kPacks>;
  using Fp8Storage = AlignedVector<fp8_e4m3_t, kPacks * 2>;

  static_assert(sizeof(Float) == 2, "Only support FP16/BF16");
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);

  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t num_workers = gridDim.x * kQKNormRopeWarpsPerBlock;
  const uint32_t num_q_and_k_heads = params.num_qo_heads + params.num_kv_heads;
  const uint32_t num_rows = num_q_and_k_heads * params.num_tokens;
  const uint32_t start_worker_id = blockIdx.x * kQKNormRopeWarpsPerBlock + threadIdx.x / kWarpThreads;

  const auto cos_cache_ptr = params.cos_sin_cache_ptr;
  const auto sin_cache_ptr = pointer::offset(params.cos_sin_cache_ptr, kCosSinStrideBytes / 2);

  PDLWaitPrimary<kUsePDL>();

  const float inv_k = 1.0f / (*params.k_scale);
  const float inv_v = 1.0f / (*params.v_scale);
  const int64_t q_fp8_stride_bytes = static_cast<int64_t>(params.num_qo_heads) * kHeadDim;

  for (uint32_t row = start_worker_id; row < num_rows; row += num_workers) {
    const uint32_t token_id = row / num_q_and_k_heads;
    const uint32_t head_id = row - token_id * num_q_and_k_heads;
    const bool load_q = head_id < params.num_qo_heads;
    const auto input_base = load_q
                                ? pointer::offset(params.q_ptr, static_cast<int64_t>(token_id) * params.q_stride_bytes)
                                : pointer::offset(params.k_ptr, static_cast<int64_t>(token_id) * params.k_stride_bytes);
    const auto input = pointer::offset(input_base, static_cast<int64_t>(head_id) * params.head_stride_bytes);
    const auto weight_ptr = load_q ? params.q_weight : params.k_weight;
    auto vec = load_as<Storage>(input, lane_id);
    const auto w_vec = load_as<Storage>(weight_ptr, lane_id);

    vec = norm::apply_norm_warp<kHeadDim>(vec, w_vec, params.eps);

    const int64_t pos = static_cast<int64_t>(static_cast<const IdType*>(params.positions)[token_id]);
    const auto cos_ptr = pointer::offset(cos_cache_ptr, pos * kCosSinStrideBytes);
    const auto sin_ptr = pointer::offset(sin_cache_ptr, pos * kCosSinStrideBytes);
    vec = apply_rope_in_reg<kIsNeox, kRowLanes, kPacks, Float>(vec, cos_ptr, sin_ptr, lane_id);

    if (load_q) {
      if constexpr (kQuantizeQ) {
        const auto q_out = pointer::offset(
            params.q_fp8_out,
            static_cast<int64_t>(token_id) * q_fp8_stride_bytes + static_cast<int64_t>(head_id) * kHeadDim);
        store_as<Fp8Storage>(q_out, pack_to_fp8<kPacks, Float>(vec, 1.0f), lane_id);
      } else {
        store_as<Storage>(input, vec, lane_id);
      }
    } else {
      const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
      if (loc != params.reserved_skip_index) {
        const auto k_out =
            pointer::offset(params.k_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * kHeadDim);
        store_as<Fp8Storage>(k_out, pack_to_fp8<kPacks, Float>(vec, inv_k), lane_id);
      }
    }
  }

  __syncwarp();
  const uint32_t num_v_rows = params.num_kv_heads * params.num_tokens;
  for (uint32_t v_idx = start_worker_id; v_idx < num_v_rows; v_idx += num_workers) {
    const uint32_t token_id = v_idx / params.num_kv_heads;
    const uint32_t head_id = v_idx - token_id * params.num_kv_heads;
    const int64_t loc = static_cast<int64_t>(static_cast<const IdType*>(params.out_loc)[token_id]);
    if (loc != params.reserved_skip_index) {
      const auto v_in = pointer::offset(
          params.v_ptr,
          static_cast<int64_t>(token_id) * params.v_stride_bytes,
          static_cast<int64_t>(head_id) * params.head_stride_bytes);
      const auto v_out =
          pointer::offset(params.v_cache, loc * params.cache_stride_bytes, static_cast<int64_t>(head_id) * kHeadDim);
      const auto v_vec = load_as<Storage>(v_in, lane_id);
      store_as<Fp8Storage>(v_out, pack_to_fp8<kPacks, Float>(v_vec, inv_v), lane_id);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHeadDim, bool kIsNeox, bool kUsePDL, typename DType>
struct FusedQKNormRopeStoreKernel {
  static_assert(std::is_same_v<DType, fp16_t> || std::is_same_v<DType, bf16_t>);
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
  static constexpr uintptr_t kMinInAlign = static_cast<uintptr_t>(kHeadDim / 16);
  static constexpr uintptr_t kMinFp8Align = static_cast<uintptr_t>(kHeadDim / 32);
  static constexpr uintptr_t kCosSinAlign = kIsNeox ? 8u : 4u;

  static auto get_num_sm(DLDevice device) {
    static const auto kNumSM = host::runtime::get_sm_count(device.device_id);
    return kNumSM;
  }

  template <bool kFuseKVStore, bool kWriteKInPlace, typename IdType>
  static void launch_impl(const FusedQKNormRopeStoreParams& params, bool aligned16, DLDevice device) {
    using namespace host;
    const uint32_t kNumSM = get_num_sm(device);
    const uint32_t num_total_rows =
        (params.num_qo_heads + (kFuseKVStore ? 2u : 1u) * params.num_kv_heads) * params.num_tokens;

#ifndef USE_ROCM
    if constexpr (kHeadDim == 128) {
      if (aligned16) {
        constexpr auto kKernel =
            fused_qknorm_rope_store_half_warp<kIsNeox, kFuseKVStore, kWriteKInPlace, kUsePDL, DType, IdType>;
        static const uint32_t max_occ = runtime::get_blocks_per_sm(kKernel, kQKNormRopeBlockSize);
        const uint32_t needed_blocks = div_ceil(div_ceil(num_total_rows, 2u), kQKNormRopeWarpsPerBlock);
        const uint32_t num_blocks = std::min(kNumSM * max_occ, needed_blocks);
        LaunchKernel(num_blocks, kQKNormRopeBlockSize, device).enable_pdl(kUsePDL)(kKernel, params);
        return;
      }
    }
#endif
    constexpr auto kKernel =
        fused_qknorm_rope_store_warp<kHeadDim, kIsNeox, kFuseKVStore, kWriteKInPlace, kUsePDL, DType, IdType>;
    static const uint32_t max_occ = runtime::get_blocks_per_sm(kKernel, kQKNormRopeBlockSize);
    const uint32_t needed_blocks = div_ceil(num_total_rows, kQKNormRopeWarpsPerBlock);
    const uint32_t num_blocks = std::min(kNumSM * max_occ, needed_blocks);
    LaunchKernel(num_blocks, kQKNormRopeBlockSize, device).enable_pdl(kUsePDL)(kKernel, params);
  }

  static void run_fused(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      float eps,
      bool write_k_in_place) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto R = SymbolicSize{"row_size"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dc = SymbolicSize{"cache_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, K, D}).with_strides({Dv, Dd, 1}).with_dtype<DType>().with_device(device).verify(v);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, D}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions).verify(out_loc);
    TensorMatcher({-1, R}).with_strides({Dc, 1}).with_dtype<DType>().with_device(device).verify(k_cache).verify(
        v_cache);

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;

    const uint32_t num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const uint32_t num_kv_heads = static_cast<uint32_t>(K.unwrap());
    const int64_t head_stride = Dd.unwrap();
    RuntimeCheck(num_qo_heads > 0 && num_kv_heads > 0, "num_qo_heads and num_kv_heads must be > 0");
    RuntimeCheck(kHeadDim == head_stride, "head_dim ", kHeadDim, " must equal head_stride ", head_stride);
    RuntimeCheck(num_kv_heads * kHeadDim == R.unwrap(), "invalid kvcache row_size");
    RuntimeCheck(Dq.unwrap() >= 0 && Dk.unwrap() >= 0 && Dv.unwrap() >= 0, "q/k/v strides must be non-negative");
    RuntimeCheck(
        num_tokens == 1 || Dq.unwrap() >= static_cast<int64_t>(num_qo_heads) * kHeadDim,
        "q row stride must not overlap across tokens");
    RuntimeCheck(
        !write_k_in_place || num_tokens == 1 || Dk.unwrap() >= static_cast<int64_t>(num_kv_heads) * kHeadDim,
        "k row stride must not overlap across tokens");
    RuntimeCheck(Dc.unwrap() >= R.unwrap(), "kvcache stride must be >= row_size");

    const int64_t head_stride_bytes = head_stride * sizeof(DType);
    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    const auto params = FusedQKNormRopeStoreParams{
        .q_ptr = q.data_ptr(),
        .k_ptr = pointer::offset(k.data_ptr(), -k_offset),
        .q_weight = q_weight.data_ptr(),
        .k_weight = k_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .v_ptr = v.data_ptr(),
        .k_cache = pointer::offset(k_cache.data_ptr(), -k_offset),
        .v_cache = v_cache.data_ptr(),
        .out_loc = out_loc.data_ptr(),
        .q_fp8_out = nullptr,
        .k_scale = nullptr,
        .v_scale = nullptr,
        .q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType)),
        .k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType)),
        .v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType)),
        .cache_stride_bytes = static_cast<int64_t>(Dc.unwrap() * sizeof(DType)),
        .head_stride_bytes = head_stride_bytes,
        .reserved_skip_index = -1,
        .eps = eps,
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
    };

    const uintptr_t addr_bits =
        reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr()) |
        reinterpret_cast<uintptr_t>(v.data_ptr()) | reinterpret_cast<uintptr_t>(q_weight.data_ptr()) |
        reinterpret_cast<uintptr_t>(k_weight.data_ptr()) | reinterpret_cast<uintptr_t>(k_cache.data_ptr()) |
        reinterpret_cast<uintptr_t>(v_cache.data_ptr()) |
        static_cast<uintptr_t>(
            params.q_stride_bytes | params.k_stride_bytes | params.v_stride_bytes | params.cache_stride_bytes);
    const uintptr_t cos_bits = reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr());
    RuntimeCheck(
        (addr_bits % kMinInAlign) == 0 && (cos_bits % kCosSinAlign) == 0,
        "inputs and kvcache must satisfy minimum vector alignment");
    const bool aligned16 = (addr_bits % 16 == 0) && (cos_bits % kCosSinAlign == 0);

    if (id_type.is_type<int32_t>()) {
      if (write_k_in_place) {
        launch_impl<true, true, int32_t>(params, aligned16, device.unwrap());
      } else {
        launch_impl<true, false, int32_t>(params, aligned16, device.unwrap());
      }
    } else {
      if (write_k_in_place) {
        launch_impl<true, true, int64_t>(params, aligned16, device.unwrap());
      } else {
        launch_impl<true, false, int64_t>(params, aligned16, device.unwrap());
      }
    }
  }

  static void run_no_store(
      const tvm::ffi::TensorView q,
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
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, D}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;

    const uint32_t num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const uint32_t num_kv_heads = static_cast<uint32_t>(K.unwrap());
    const int64_t head_stride = Dd.unwrap();
    RuntimeCheck(num_qo_heads > 0 && num_kv_heads > 0, "num_qo_heads and num_kv_heads must be > 0");
    RuntimeCheck(kHeadDim == head_stride, "head_dim ", kHeadDim, " must equal head_stride ", head_stride);
    RuntimeCheck(Dq.unwrap() >= 0 && Dk.unwrap() >= 0, "q/k strides must be non-negative");
    RuntimeCheck(
        num_tokens == 1 || Dq.unwrap() >= static_cast<int64_t>(num_qo_heads) * kHeadDim,
        "q row stride must not overlap across tokens");
    RuntimeCheck(
        num_tokens == 1 || Dk.unwrap() >= static_cast<int64_t>(num_kv_heads) * kHeadDim,
        "k row stride must not overlap across tokens");

    const int64_t head_stride_bytes = head_stride * sizeof(DType);
    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    const auto params = FusedQKNormRopeStoreParams{
        .q_ptr = q.data_ptr(),
        .k_ptr = pointer::offset(k.data_ptr(), -k_offset),
        .q_weight = q_weight.data_ptr(),
        .k_weight = k_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .v_ptr = nullptr,
        .k_cache = nullptr,
        .v_cache = nullptr,
        .out_loc = nullptr,
        .q_fp8_out = nullptr,
        .k_scale = nullptr,
        .v_scale = nullptr,
        .q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType)),
        .k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType)),
        .v_stride_bytes = 0,
        .cache_stride_bytes = 0,
        .head_stride_bytes = head_stride_bytes,
        .reserved_skip_index = -1,
        .eps = eps,
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
    };

    const uintptr_t addr_bits = reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr()) |
                                reinterpret_cast<uintptr_t>(q_weight.data_ptr()) |
                                reinterpret_cast<uintptr_t>(k_weight.data_ptr()) |
                                static_cast<uintptr_t>(params.q_stride_bytes | params.k_stride_bytes);
    const uintptr_t cos_bits = reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr());
    RuntimeCheck(
        (addr_bits % kMinInAlign) == 0 && (cos_bits % kCosSinAlign) == 0,
        "inputs must satisfy minimum vector alignment");
    const bool aligned16 = (addr_bits % 16 == 0) && (cos_bits % kCosSinAlign == 0);

    if (id_type.is_type<int32_t>()) {
      launch_impl<false, true, int32_t>(params, aligned16, device.unwrap());
    } else {
      launch_impl<false, true, int64_t>(params, aligned16, device.unwrap());
    }
  }

  template <bool kQuantizeQ, typename IdType>
  static void launch_fp8_impl(const FusedQKNormRopeStoreParams& params, bool aligned16, DLDevice device) {
    using namespace host;
    const uint32_t kNumSM = get_num_sm(device);
    const uint32_t num_total_rows = (params.num_qo_heads + 2u * params.num_kv_heads) * params.num_tokens;

#ifndef USE_ROCM
    if constexpr (kHeadDim == 128) {
      if (aligned16) {
        constexpr auto kKernel = fused_qknorm_rope_store_fp8_half_warp<kIsNeox, kQuantizeQ, kUsePDL, DType, IdType>;
        static const uint32_t max_occ = runtime::get_blocks_per_sm(kKernel, kQKNormRopeBlockSize);
        const uint32_t needed_blocks = div_ceil(div_ceil(num_total_rows, 2u), kQKNormRopeWarpsPerBlock);
        const uint32_t num_blocks = std::min(kNumSM * max_occ, needed_blocks);
        LaunchKernel(num_blocks, kQKNormRopeBlockSize, device).enable_pdl(kUsePDL)(kKernel, params);
        return;
      }
    }
#endif
    constexpr auto kKernel = fused_qknorm_rope_store_fp8_warp<kHeadDim, kIsNeox, kQuantizeQ, kUsePDL, DType, IdType>;
    static const uint32_t max_occ = runtime::get_blocks_per_sm(kKernel, kQKNormRopeBlockSize);
    const uint32_t needed_blocks = div_ceil(num_total_rows, kQKNormRopeWarpsPerBlock);
    const uint32_t num_blocks = std::min(kNumSM * max_occ, needed_blocks);
    LaunchKernel(num_blocks, kQKNormRopeBlockSize, device).enable_pdl(kUsePDL)(kKernel, params);
  }

  static void run_fused_fp8_kv(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> q_fp8_out,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_loc,
      const tvm::ffi::TensorView k_scale,
      const tvm::ffi::TensorView v_scale,
      float eps,
      int64_t reserved_skip_index) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto Q = SymbolicSize{"num_qo_heads"};
    auto K = SymbolicSize{"num_kv_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto R = SymbolicSize{"row_size"};
    auto Dq = SymbolicSize{"q_stride"};
    auto Dk = SymbolicSize{"k_stride"};
    auto Dv = SymbolicSize{"v_stride"};
    auto Dd = SymbolicSize{"head_stride"};
    auto Dc = SymbolicSize{"cache_stride"};
    auto device = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    D.set_value(kHeadDim);
    device.set_options<kDLGPU>();

    TensorMatcher({N, Q, D}).with_strides({Dq, Dd, 1}).with_dtype<DType>().with_device(device).verify(q);
    TensorMatcher({N, K, D}).with_strides({Dk, Dd, 1}).with_dtype<DType>().with_device(device).verify(k);
    TensorMatcher({N, K, D}).with_strides({Dv, Dd, 1}).with_dtype<DType>().with_device(device).verify(v);
    TensorMatcher({D}).with_dtype<DType>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, D}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions).verify(out_loc);
    TensorMatcher({-1, R}).with_strides({Dc, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(
        v_cache);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(k_scale).verify(v_scale);

    const bool quantize_q = q_fp8_out.has_value();
    void* q_fp8_ptr = nullptr;
    if (quantize_q) {
      const auto q_out_tv = q_fp8_out.value();
      TensorMatcher({N, Q, D}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q_out_tv);
      q_fp8_ptr = q_out_tv.data_ptr();
    }

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;

    const uint32_t num_qo_heads = static_cast<uint32_t>(Q.unwrap());
    const uint32_t num_kv_heads = static_cast<uint32_t>(K.unwrap());
    const int64_t head_stride = Dd.unwrap();
    RuntimeCheck(num_qo_heads > 0 && num_kv_heads > 0, "num_qo_heads and num_kv_heads must be > 0");
    RuntimeCheck(kHeadDim == head_stride, "head_dim ", kHeadDim, " must equal head_stride ", head_stride);
    RuntimeCheck(num_kv_heads * kHeadDim == R.unwrap(), "invalid fp8 kvcache row_size");
    RuntimeCheck(Dq.unwrap() >= 0 && Dk.unwrap() >= 0 && Dv.unwrap() >= 0, "q/k/v strides must be non-negative");
    RuntimeCheck(
        quantize_q || num_tokens == 1 || Dq.unwrap() >= static_cast<int64_t>(num_qo_heads) * kHeadDim,
        "q row stride must not overlap across tokens");
    RuntimeCheck(Dc.unwrap() >= R.unwrap(), "fp8 kvcache stride must be >= row_size");

    const int64_t head_stride_bytes = head_stride * sizeof(DType);
    const int64_t k_offset = static_cast<int64_t>(num_qo_heads) * head_stride_bytes;
    const int64_t k_cache_offset = static_cast<int64_t>(num_qo_heads) * kHeadDim;
    const auto params = FusedQKNormRopeStoreParams{
        .q_ptr = q.data_ptr(),
        .k_ptr = pointer::offset(k.data_ptr(), -k_offset),
        .q_weight = q_weight.data_ptr(),
        .k_weight = k_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .v_ptr = v.data_ptr(),
        .k_cache = pointer::offset(k_cache.data_ptr(), -k_cache_offset),
        .v_cache = v_cache.data_ptr(),
        .out_loc = out_loc.data_ptr(),
        .q_fp8_out = q_fp8_ptr,
        .k_scale = static_cast<const float*>(k_scale.data_ptr()),
        .v_scale = static_cast<const float*>(v_scale.data_ptr()),
        .q_stride_bytes = static_cast<int64_t>(Dq.unwrap() * sizeof(DType)),
        .k_stride_bytes = static_cast<int64_t>(Dk.unwrap() * sizeof(DType)),
        .v_stride_bytes = static_cast<int64_t>(Dv.unwrap() * sizeof(DType)),
        .cache_stride_bytes = static_cast<int64_t>(Dc.unwrap()),
        .head_stride_bytes = head_stride_bytes,
        .reserved_skip_index = reserved_skip_index,
        .eps = eps,
        .num_qo_heads = num_qo_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
    };

    const uintptr_t addr_bits =
        reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr()) |
        reinterpret_cast<uintptr_t>(v.data_ptr()) | reinterpret_cast<uintptr_t>(q_weight.data_ptr()) |
        reinterpret_cast<uintptr_t>(k_weight.data_ptr()) |
        static_cast<uintptr_t>(params.q_stride_bytes | params.k_stride_bytes | params.v_stride_bytes);
    const uintptr_t fp8_bits =
        reinterpret_cast<uintptr_t>(k_cache.data_ptr()) | reinterpret_cast<uintptr_t>(v_cache.data_ptr()) |
        reinterpret_cast<uintptr_t>(q_fp8_ptr) | static_cast<uintptr_t>(params.cache_stride_bytes);
    const uintptr_t cos_bits = reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr());
    RuntimeCheck(
        (addr_bits % kMinInAlign) == 0 && (fp8_bits % kMinFp8Align) == 0 && (cos_bits % kCosSinAlign) == 0,
        "inputs and fp8 kvcache must satisfy minimum vector alignment");
    const bool aligned16 = (addr_bits % 16 == 0) && (fp8_bits % 8 == 0) && (cos_bits % kCosSinAlign == 0);

    if (id_type.is_type<int32_t>()) {
      if (quantize_q) {
        launch_fp8_impl<true, int32_t>(params, aligned16, device.unwrap());
      } else {
        launch_fp8_impl<false, int32_t>(params, aligned16, device.unwrap());
      }
    } else {
      if (quantize_q) {
        launch_fp8_impl<true, int64_t>(params, aligned16, device.unwrap());
      } else {
        launch_fp8_impl<false, int64_t>(params, aligned16, device.unwrap());
      }
    }
  }
};

}  // namespace sglang
