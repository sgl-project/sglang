#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using device::fp8::cast_to_ue8m0;
using device::fp8::pack_fp8;

// Fused per-token group quant to FP8-e4m3 with a UE8M0 scale + scatter: each
// group of kGroupSize columns gets one UE8M0 exponent (ceil(log2(absmax /
// FP8_MAX)), via the dsv4 ``cast_to_ue8m0``/``pack_fp8`` primitives), and the
// fp8 row + scale bytes are written straight into the permuted grouped-GEMM
// input -- replicating each token to its ``topk`` destination rows -- so no
// separate fill_gateup_input_triton_kernel launch or x_q/x_sf buffers are needed.
struct PerTokenQuantUe8m0ScatterParams {
  const bf16_t* __restrict__ x;              // [num_tokens, hidden]
  fp8_e4m3_t* __restrict__ gateup_input;     // [E, m_max, hidden]
  int32_t* __restrict__ gateup_input_scale;  // [E, ceil(num_groups/4), m_max] int32 (MN-major), written as bytes
  const int32_t* __restrict__ src2dst;       // [num_tokens, topk] -> dst row = expert*m_max + slot
  const int32_t* __restrict__ topk_ids;      // [num_tokens, topk]; <0 = skip
  uint32_t num_tokens;
  uint32_t hidden;
  uint32_t num_groups;  // hidden / kGroupSize
  uint32_t topk;
  uint32_t m_max;
  device::math::fast_mod_div_u32_t m_max_div;
};

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Blackwell 256-bit path: each thread loads 16 bf16s (32 B LDG.256), scatters 16 fp8s
// (16 B STG.128 x kTopK, halving scatter store instructions and CTA thread count), packs
// 4 consecutive UE8M0 group scales into one coalesced int32 store per expert, and replaces
// integer div/mod by m_max with fast_mod_div_u32_t.
template <uint32_t kGroupSize, uint32_t kTopK, bool kUsePDL>
__global__ __launch_bounds__(1024, 2) void per_token_quant_ue8m0_scatter_v16_kernel(
    const PerTokenQuantUe8m0ScatterParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kVecElems = 16;  // 16 bf16 = 32B load, 16 fp8 = 16B scatter store
  static_assert(kGroupSize % kVecElems == 0 && kGroupSize <= 128);
  constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;  // 2 (G=32), 4 (G=64), 8 (G=128)
  constexpr uint32_t kPackLanes = kThreadsPerGroup * 4u;         // 8, 16, or 32
  static_assert(kPackLanes <= kWarpThreads);
  using InputVec = AlignedVector<bf16x2_t, 8>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, 8>;

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();

  const bf16_t* token_in = assume_global(params.x) + static_cast<uint64_t>(token_id) * params.hidden;
  fp8_e4m3_t* gateup_out = assume_global(params.gateup_input);

  InputVec in_vec;
  in_vec.load(token_in, tid);
  const bf16x2_t a0 = math::max(math::abs(in_vec[0]), math::abs(in_vec[1]));
  const bf16x2_t a1 = math::max(math::abs(in_vec[2]), math::abs(in_vec[3]));
  const bf16x2_t a2 = math::max(math::abs(in_vec[4]), math::abs(in_vec[5]));
  const bf16x2_t a3 = math::max(math::abs(in_vec[6]), math::abs(in_vec[7]));
  const bf16x2_t amax2 = math::max(math::max(a0, a1), math::max(a2, a3));
  const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<kThreadsPerGroup>(amax2));
  const float absmax = fmaxf(fmaxf(amax2_f.x, amax2_f.y), 1e-10f);
  const float raw_scale = absmax / math::FP8_E4M3_MAX;
  const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
  const float inv_scale = __uint_as_float((127u + 127u - ue8m0_exp) << 23);

  OutputVec out_vec;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto vf = cast<fp32x2_t>(in_vec[i]);
    out_vec[i] = pack_fp8(vf.x * inv_scale, vf.y * inv_scale);
  }

  const auto* src2dst_row = params.src2dst + static_cast<uint64_t>(token_id) * kTopK;
  int32_t dst_rows[kTopK];
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    dst_rows[i] = src2dst_row[i];
  }

  // 1) Output fp8: every thread replicates its 16B chunk to all kTopK dst rows.
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    out_vec.store(gateup_out + static_cast<uint64_t>(dst) * params.hidden, tid);
  }

  // 2) Packed int32 scales: gather 4 adjacent group exponents across kPackLanes and write
  // one complete int32 per expert (4x fewer scale scatter writes than byte stores).
  const uint32_t lane_in_warp = tid & 31u;
  const uint32_t base_lane = lane_in_warp & ~(kPackLanes - 1u);
  const uint32_t lane_in_pack = tid & (kPackLanes - 1u);
  const uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane);
  const uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + kThreadsPerGroup);
  const uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 2u * kThreadsPerGroup);
  const uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0_exp, base_lane + 3u * kThreadsPerGroup);
  const int32_t packed_scale = static_cast<int32_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
  const uint32_t c = tid / kPackLanes;
  const uint64_t scale_g4 = params.num_groups >> 2;
  int32_t* scale_out = assume_global(params.gateup_input_scale);

#pragma unroll
  for (uint32_t i = lane_in_pack; i < kTopK; i += kPackLanes) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    const uint32_t udst = static_cast<uint32_t>(dst);
    const uint32_t expert = udst / params.m_max_div;
    const uint32_t m = udst - expert * params.m_max;
    const uint64_t int32_index =
        static_cast<uint64_t>(expert) * scale_g4 * params.m_max + static_cast<uint64_t>(c) * params.m_max + m;
    scale_out[int32_index] = packed_scale;
  }

  PDLTriggerSecondary<kUsePDL>();
}
#endif

template <uint32_t kGroupSize, uint32_t kTopK, bool kUsePDL>
__global__ __launch_bounds__(1024, 2) void  //
    per_token_quant_ue8m0_scatter_kernel(const PerTokenQuantUe8m0ScatterParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kVecElems = 8;  // 8 bf16 = 16B load per thread
  static_assert(kGroupSize % kVecElems == 0, "group_size must be a multiple of 8");
  static_assert(kTopK <= kWarpThreads, "kTopK must fit in a warp for the lane-parallel scale write");
  constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
  using InputVec = AlignedVector<bf16x2_t, kVecElems / 2>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();

  const auto token_in = params.x + static_cast<uint64_t>(token_id) * params.hidden;

  InputVec in_vec;
  in_vec.load(token_in, tid);
  float local_max = 0.0f;
  float vals[kVecElems];
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    const auto [v0, v1] = cast<fp32x2_t>(in_vec[i]);
    vals[2 * i + 0] = v0;
    vals[2 * i + 1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
  }
  // Butterfly reduce: every thread of the group ends up with the group absmax
  // (so all of them can write scale bytes below, no broadcast needed).
  local_max = warp::reduce_max<kThreadsPerGroup>(local_max);
  const float absmax = fmaxf(local_max, 1e-10f);
  const float raw_scale = absmax / math::FP8_E4M3_MAX;
  const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
  const float inv_scale = __uint_as_float((127u + 127u - ue8m0_exp) << 23);

  OutputVec out_vec;
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    out_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
  }

  // Read this token's kTopK destinations once (fully unrolled).
  const auto* src2dst_row = params.src2dst + static_cast<uint64_t>(token_id) * kTopK;
  int32_t dst_rows[kTopK];
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    dst_rows[i] = src2dst_row[i];
  }

  const uint32_t group_id = tid / kThreadsPerGroup;
  const uint32_t within_group = tid % kThreadsPerGroup;
  const uint32_t c = group_id / 4u;  // packed int32 index along the group axis
  const uint32_t b = group_id % 4u;  // byte within that int32
  const uint64_t scale_g4 = (params.num_groups + 3u) / 4u;
  auto* scale_bytes = reinterpret_cast<uint8_t*>(params.gateup_input_scale);

  // 1) Output fp8: every thread replicates its 16B chunk to all kTopK dst rows.
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    out_vec.store(params.gateup_input + static_cast<uint64_t>(dst) * params.hidden, tid);
  }

  // 2) Scale bytes: distribute the kTopK experts across the group's threads
  // (each already holds the group exponent) so they write in parallel instead
  // of one leader looping. lane `within_group` handles experts {within_group,
  // within_group + kThreadsPerGroup, ...}; for kTopK <= kThreadsPerGroup that is
  // exactly one expert per lane (no loop).
#pragma unroll
  for (uint32_t i = within_group; i < kTopK; i += kThreadsPerGroup) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    const uint32_t expert = static_cast<uint32_t>(dst) / params.m_max;
    const uint32_t m = static_cast<uint32_t>(dst) % params.m_max;
    // int32 element [expert, c, m] of [E, ceil(G/4), m_max], byte b within it.
    const uint64_t int32_index =
        static_cast<uint64_t>(expert) * scale_g4 * params.m_max + static_cast<uint64_t>(c) * params.m_max + m;
    scale_bytes[int32_index * 4u + b] = static_cast<uint8_t>(ue8m0_exp);
    // Zero unused trailing exponent lanes in the final packed int32 when num_groups % 4 != 0.
    if (group_id == params.num_groups - 1u) {
      for (uint32_t pad = b + 1u; pad < 4u; ++pad) {
        scale_bytes[int32_index * 4u + pad] = 0u;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kGroupSize, int64_t kTopK, bool kUsePDL>
void per_token_quant_ue8m0_scatter(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gateup_input,
    tvm::ffi::TensorView gateup_input_scale,
    tvm::ffi::TensorView src2dst,
    tvm::ffi::TensorView topk_ids,
    int32_t topk,
    int32_t m_max) {
  using namespace host;
  constexpr int64_t kVecElems = 8;
  using InputVec = device::AlignedVector<bf16x2_t, kVecElems / 2>;
  using OutputVec = device::AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  auto device = SymbolicDevice{};
  auto M = SymbolicSize{"num_tokens"};
  auto H = SymbolicSize{"hidden"};
  auto E = SymbolicSize{"num_experts"};
  auto MM = SymbolicSize{"m_max"};
  auto G4 = SymbolicSize{"num_groups_div_4"};
  device.set_options<kDLGPU>();
  TensorMatcher({M, H})  // x
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(alignof(InputVec))
      .verify(x);
  const auto num_tokens = M.unwrap();
  TensorMatcher({E, MM, H})  // gateup_input
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(alignof(OutputVec))
      .verify(gateup_input);
  TensorMatcher({E, G4, MM})  // gateup_input_scale
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(gateup_input_scale);
  TensorMatcher({num_tokens * kTopK})  // src2dst, flat [num_tokens, topk]
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(src2dst);
  TensorMatcher({M, kTopK})  // topk_ids, not read by the kernel
      .with_dtype<int32_t, int64_t>()
      .with_device(device)
      .verify(topk_ids);

  const auto hidden = H.unwrap();
  CHECK_HOST(hidden > 0 && hidden % kGroupSize == 0) << hidden;
  const auto threads = hidden / kVecElems;
  CHECK_HOST(threads <= 1024) << threads;
  const auto num_groups = hidden / kGroupSize;
  const auto scale_g4 = (num_groups + 3) / 4;
  CHECK_HOST(G4.unwrap() == scale_g4) << G4.unwrap() << ' ' << scale_g4;
  CHECK_HOST(topk == kTopK) << topk;
  CHECK_HOST(m_max > 0) << m_max;
  CHECK_HOST(MM.unwrap() == m_max) << MM.unwrap() << ' ' << m_max;

  if (num_tokens == 0) return;
  CHECK_HOST(E.unwrap() > 0);

  const auto params = PerTokenQuantUe8m0ScatterParams{
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .gateup_input = static_cast<fp8_e4m3_t*>(gateup_input.data_ptr()),
      .gateup_input_scale = static_cast<int32_t*>(gateup_input_scale.data_ptr()),
      .src2dst = static_cast<const int32_t*>(src2dst.data_ptr()),
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .num_tokens = static_cast<uint32_t>(num_tokens),
      .hidden = static_cast<uint32_t>(hidden),
      .num_groups = static_cast<uint32_t>(num_groups),
      .topk = static_cast<uint32_t>(kTopK),
      .m_max = static_cast<uint32_t>(m_max),
      .m_max_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(m_max)),
  };
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if constexpr (kGroupSize % 16 == 0 && kGroupSize <= 128) {
    const auto threads_v16 = static_cast<uint32_t>(hidden >> 4);
    const auto aligned_v16 = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(gateup_input.data_ptr()) & 15u) == 0u);
    if ((hidden & 15) == 0 && (threads_v16 & 31u) == 0u && threads_v16 <= 1024u && (num_groups & 3) == 0 &&
        aligned_v16) {
      constexpr auto kernel_v16 = per_token_quant_ue8m0_scatter_v16_kernel<kGroupSize, kTopK, kUsePDL>;
      LaunchKernel(params.num_tokens, threads_v16, device.unwrap()).enable_pdl(kUsePDL)(kernel_v16, params);
      return;
    }
  }
#endif
  constexpr auto kernel = per_token_quant_ue8m0_scatter_kernel<kGroupSize, kTopK, kUsePDL>;
  LaunchKernel(params.num_tokens, static_cast<uint32_t>(threads), device.unwrap())  //
      .enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
