/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Vidu S3 groupwise W8A8 GEMM for SM90 (H100/H200).
//
//   out[m, n] = sum_g fma-chain( float(dot_i32(A[m, g], B[n, g])) * (sa[g, m] * sb[g, n]) )
//
// One TMA producer warp feeds a multi-stage pipeline of 128-byte K slabs (A and B
// K-major INT8 with 128B swizzle, per-group FP32 scales stored [groups, rows]).
// Each of two math warpgroups owns 64 rows of a 128 x 128 tile, accumulates every
// K group with s8 x s8 -> s32 WGMMA into one of two INT32 buffers, and promotes the
// retired buffer into the FP32 accumulator with fma(float(dot), sa * sb, acc) in
// group order while the next group's WGMMA runs. Outputs are bit-identical to the
// Triton groupwise kernel (same INT32 dots, same FP32 operation order).

#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

#if SGL_CUDA_ARCH != 900
#error "vidu_s3_int8_sm90: requires sm_90a"
#endif

namespace sglang {

namespace vidu_s3_int8_sm90 {

__device__ __forceinline__ void wgmma_s8_64x64(uint64_t desc_a, uint64_t desc_b, uint32_t (&d)[32], bool accumulate) {
  cute::SM90::GMMA::MMA_64x64x32_S32S8S8_SS_TN::fma(
      desc_a,
      desc_b,
      d[0],
      d[1],
      d[2],
      d[3],
      d[4],
      d[5],
      d[6],
      d[7],
      d[8],
      d[9],
      d[10],
      d[11],
      d[12],
      d[13],
      d[14],
      d[15],
      d[16],
      d[17],
      d[18],
      d[19],
      d[20],
      d[21],
      d[22],
      d[23],
      d[24],
      d[25],
      d[26],
      d[27],
      d[28],
      d[29],
      d[30],
      d[31],
      accumulate ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}
template <int N>
struct WgmmaS8;
template <>
struct WgmmaS8<64> {
  static __device__ __forceinline__ void run(uint64_t a, uint64_t b, uint32_t (&d)[32], bool acc) {
    wgmma_s8_64x64(a, b, d, acc);
  }
};
__device__ __forceinline__ void wgmma_s8_64x128(uint64_t desc_a, uint64_t desc_b, uint32_t (&d)[64], bool accumulate) {
  cute::SM90::GMMA::MMA_64x128x32_S32S8S8_SS_TN::fma(
      desc_a,
      desc_b,
      d[0],
      d[1],
      d[2],
      d[3],
      d[4],
      d[5],
      d[6],
      d[7],
      d[8],
      d[9],
      d[10],
      d[11],
      d[12],
      d[13],
      d[14],
      d[15],
      d[16],
      d[17],
      d[18],
      d[19],
      d[20],
      d[21],
      d[22],
      d[23],
      d[24],
      d[25],
      d[26],
      d[27],
      d[28],
      d[29],
      d[30],
      d[31],
      d[32],
      d[33],
      d[34],
      d[35],
      d[36],
      d[37],
      d[38],
      d[39],
      d[40],
      d[41],
      d[42],
      d[43],
      d[44],
      d[45],
      d[46],
      d[47],
      d[48],
      d[49],
      d[50],
      d[51],
      d[52],
      d[53],
      d[54],
      d[55],
      d[56],
      d[57],
      d[58],
      d[59],
      d[60],
      d[61],
      d[62],
      d[63],
      accumulate ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}
template <int N>
struct WgmmaS8;
template <>
struct WgmmaS8<128> {
  static __device__ __forceinline__ void run(uint64_t a, uint64_t b, uint32_t (&d)[64], bool acc) {
    wgmma_s8_64x128(a, b, d, acc);
  }
};

using Barrier = cutlass::arch::ClusterTransactionBarrier;

template <int BLOCK_M, int BLOCK_N, int GS, int STAGES>
struct Cfg {
  static constexpr int BLOCK_K = 128;         // bytes per row per stage (128B swizzle span)
  static constexpr int UNITS = BLOCK_K / GS;  // scale groups per stage
  static constexpr int A_BYTES = BLOCK_M * BLOCK_K;
  static constexpr int B_BYTES = BLOCK_N * BLOCK_K;
  static constexpr int SFA_BYTES = UNITS * BLOCK_M * 4;
  static constexpr int SFB_BYTES = UNITS * BLOCK_N * 4;
  static constexpr int STAGE_BYTES = A_BYTES + B_BYTES + SFA_BYTES + SFB_BYTES;
  static constexpr int SMEM = STAGES * STAGE_BYTES + 2 * STAGES * 8 + 1024;
  static constexpr int MATH_WG = BLOCK_M / 64;
  static constexpr int THREADS = 128 + MATH_WG * 128;
  static constexpr int NA = BLOCK_N / 2;  // accumulator registers per thread
  static constexpr int NC = BLOCK_N / 8;  // 8-column chunks per thread row
};

__device__ __forceinline__ uint64_t smem_desc_sw128(const void* ptr) {
  cute::GmmaDescriptor desc;
  desc.bitfield.start_address_ = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) >> 4;
  desc.bitfield.layout_type_ = 1;  // SWIZZLE_128B
  desc.bitfield.leading_byte_offset_ = 0;
  desc.bitfield.stride_byte_offset_ = 1024 >> 4;
  desc.bitfield.base_offset_ = 0;
  return desc.desc_;
}

__device__ __forceinline__ float exact_i2f(uint32_t v) {
  // An INT32 group dot (|v| <= 128 * 127^2) converts to FP32 exactly.
  return static_cast<float>(static_cast<int32_t>(v));
}

template <int BLOCK_M, int BLOCK_N, int GS, int STAGES, int GROUP_M>
__global__ void __launch_bounds__(Cfg<BLOCK_M, BLOCK_N, GS, STAGES>::THREADS, 1) group_gemm_kernel(
    const __grid_constant__ CUtensorMap tm_a,
    const __grid_constant__ CUtensorMap tm_b,
    const __grid_constant__ CUtensorMap tm_sfa,
    const __grid_constant__ CUtensorMap tm_sfb,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using C = Cfg<BLOCK_M, BLOCK_N, GS, STAGES>;
  static_assert(BLOCK_N == 64 || BLOCK_N == 128, "64xN WGMMA");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  auto smem_a = [&](int s) { return smem + s * C::A_BYTES; };
  auto smem_b = [&](int s) { return smem + STAGES * C::A_BYTES + s * C::B_BYTES; };
  float* sfa_base = reinterpret_cast<float*>(smem + STAGES * (C::A_BYTES + C::B_BYTES));
  float* sfb_base = sfa_base + STAGES * C::UNITS * BLOCK_M;
  auto smem_sfa = [&](int s) { return sfa_base + s * C::UNITS * BLOCK_M; };
  auto smem_sfb = [&](int s) { return sfb_base + s * C::UNITS * BLOCK_N; };
  Barrier* full = reinterpret_cast<Barrier*>(sfb_base + STAGES * C::UNITS * BLOCK_N);
  Barrier* empty = full + STAGES;

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int producer_warp = C::MATH_WG * 4;

  // Tile order: GROUP_M row super-tiles share weight columns in L2.
  const int tiles_m = (M + BLOCK_M - 1) / BLOCK_M, tiles_n = (N + BLOCK_N - 1) / BLOCK_N;
  const int pid = blockIdx.x, per_group = GROUP_M * tiles_n;
  const int first_m = (pid / per_group) * GROUP_M;
  const int rows = min(tiles_m - first_m, GROUP_M);
  const int tile_m = first_m + (pid % per_group) % rows, tile_n = (pid % per_group) / rows;
  const int m0 = tile_m * BLOCK_M, n0 = tile_n * BLOCK_N;
  const int k_stages = K / C::BLOCK_K;

  if (warp == producer_warp && lane == 0) {
    cute::prefetch_tma_descriptor(&tm_a);
    cute::prefetch_tma_descriptor(&tm_b);
    cute::prefetch_tma_descriptor(&tm_sfa);
    cute::prefetch_tma_descriptor(&tm_sfb);
    for (int s = 0; s < STAGES; ++s) {
      full[s].init(1);
      empty[s].init(C::MATH_WG * 4);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  if (warp >= producer_warp) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp == producer_warp && lane == 0) {
      for (int ks = 0; ks < k_stages; ++ks) {
        const int s = ks % STAGES, phase = (ks / STAGES) & 1;
        empty[s].wait(phase ^ 1);
        uint64_t* bar = reinterpret_cast<uint64_t*>(&full[s]);
        cute::SM90_TMA_LOAD_2D::copy(&tm_a, bar, 0, smem_a(s), ks * C::BLOCK_K, m0);
        cute::SM90_TMA_LOAD_2D::copy(&tm_b, bar, 0, smem_b(s), ks * C::BLOCK_K, n0);
        cute::SM90_TMA_LOAD_2D::copy(&tm_sfa, bar, 0, smem_sfa(s), m0, ks * C::UNITS);
        cute::SM90_TMA_LOAD_2D::copy(&tm_sfb, bar, 0, smem_sfb(s), n0, ks * C::UNITS);
        full[s].arrive_and_expect_tx(C::STAGE_BYTES);
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<232>();
  const int wg = threadIdx.x / 128;
  const int r0 = (warp % 4) * 16 + lane / 4, r1 = r0 + 8;  // rows within this warpgroup's 64
  const int cq = (lane % 4) * 2;                           // column pair within each 8-wide chunk
  float acc[C::NA];
#pragma unroll
  for (int i = 0; i < C::NA; ++i)
    acc[i] = 0.f;
  uint32_t d0[C::NA], d1[C::NA];

  const int units_total = k_stages * C::UNITS;

  // sub (position of the unit inside its stage) is a compile-time constant so
  // the issue/promote sequence stays branch-free for ptxas' WGMMA tracking.
  auto issue = [&](int u, uint32_t (&d)[C::NA], auto sub_c) {
    constexpr int sub = decltype(sub_c)::value;
    const int ks = u / C::UNITS, s = ks % STAGES;
    if constexpr (sub == 0) full[s].wait((ks / STAGES) & 1);
#pragma unroll
    for (int i = 0; i < C::NA; ++i)
      cute::warpgroup_fence_operand(d[i]);
    cute::warpgroup_arrive();
#pragma unroll
    for (int k = 0; k < GS / 32; ++k) {
      const uint64_t da = smem_desc_sw128(smem_a(s) + wg * 64 * C::BLOCK_K + sub * GS + k * 32);
      const uint64_t db = smem_desc_sw128(smem_b(s) + sub * GS + k * 32);
      WgmmaS8<BLOCK_N>::run(da, db, d, k > 0);
    }
    cute::warpgroup_commit_batch();
  };

  auto promote = [&](int u, uint32_t (&d)[C::NA], auto sub_c) {
    constexpr int sub = decltype(sub_c)::value;
    // Called only after the wait that retires this accumulator's WGMMA batch.
#pragma unroll
    for (int i = 0; i < C::NA; ++i)
      cute::warpgroup_fence_operand(d[i]);
    const int ks = u / C::UNITS, s = ks % STAGES;
    const float* sa = smem_sfa(s) + sub * BLOCK_M + wg * 64;
    const float* sb = smem_sfb(s) + sub * BLOCK_N;
    const float a0 = sa[r0], a1 = sa[r1];
    float2 b[C::NC];
#pragma unroll
    for (int i = 0; i < C::NC; ++i)
      b[i] = *reinterpret_cast<const float2*>(sb + i * 8 + cq);
    if constexpr (sub == C::UNITS - 1) {
      if (lane == 0) empty[s].arrive();
    }
#pragma unroll
    for (int i = 0; i < C::NC; ++i) {
      acc[i * 4 + 0] = __fmaf_rn(exact_i2f(d[i * 4 + 0]), a0 * b[i].x, acc[i * 4 + 0]);
      acc[i * 4 + 1] = __fmaf_rn(exact_i2f(d[i * 4 + 1]), a0 * b[i].y, acc[i * 4 + 1]);
      acc[i * 4 + 2] = __fmaf_rn(exact_i2f(d[i * 4 + 2]), a1 * b[i].x, acc[i * 4 + 2]);
      acc[i * 4 + 3] = __fmaf_rn(exact_i2f(d[i * 4 + 3]), a1 * b[i].y, acc[i * 4 + 3]);
    }
  };

  // Two accumulator buffers: issue unit u+1 before promoting unit u. The unit
  // count is even (checked on the host), so even units sit at sub 0 and odd
  // units at sub UNITS-1.
  using Even = std::integral_constant<int, 0>;
  using Odd = std::integral_constant<int, C::UNITS - 1>;
  issue(0, d0, Even{});
#pragma unroll 1
  for (int u = 0; u < units_total - 2; u += 2) {
    issue(u + 1, d1, Odd{});
    cute::warpgroup_wait<1>();
    promote(u, d0, Even{});
    issue(u + 2, d0, Even{});
    cute::warpgroup_wait<1>();
    promote(u + 1, d1, Odd{});
  }
  issue(units_total - 1, d1, Odd{});
  cute::warpgroup_wait<1>();
  promote(units_total - 2, d0, Even{});
  cute::warpgroup_wait<0>();
  promote(units_total - 1, d1, Odd{});

  // Epilogue: BF16 pairs straight to global memory.
  const int row0 = m0 + wg * 64 + r0, row1 = row0 + 8;
#pragma unroll
  for (int i = 0; i < C::NC; ++i) {
    const int col = n0 + i * 8 + cq;
    if (col + 1 < N || col < N) {
      if (row0 < M) {
        if (col + 1 < N)
          *reinterpret_cast<__nv_bfloat162*>(out + size_t(row0) * N + col) =
              __floats2bfloat162_rn(acc[i * 4 + 0], acc[i * 4 + 1]);
        else
          out[size_t(row0) * N + col] = __float2bfloat16_rn(acc[i * 4 + 0]);
      }
      if (row1 < M) {
        if (col + 1 < N)
          *reinterpret_cast<__nv_bfloat162*>(out + size_t(row1) * N + col) =
              __floats2bfloat162_rn(acc[i * 4 + 2], acc[i * 4 + 3]);
        else
          out[size_t(row1) * N + col] = __float2bfloat16_rn(acc[i * 4 + 2]);
      }
    }
  }
#endif
}

template <int BM, int BN, int GS, int ST>
void launch(
    const tvm::ffi::TensorView& a,
    const tvm::ffi::TensorView& sfa_t,
    const tvm::ffi::TensorView& b,
    const tvm::ffi::TensorView& sfb_t,
    const tvm::ffi::TensorView& out,
    int M,
    int N,
    int K,
    DLDevice dev) {
  using C = Cfg<BM, BN, GS, ST>;
  using host::tma::make_map;
  const int groups = K / GS;
  const auto tm_a = make_map(
      a.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {cuuint64_t(K), cuuint64_t(M)},
      {cuuint64_t(K)},
      {C::BLOCK_K, BM},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const auto tm_b = make_map(
      b.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {cuuint64_t(K), cuuint64_t(N)},
      {cuuint64_t(K)},
      {C::BLOCK_K, BN},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const auto tm_sfa = make_map(
      sfa_t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      {cuuint64_t(M), cuuint64_t(groups)},
      {cuuint64_t(sfa_t.stride(0)) * 4},
      {BM, C::UNITS});
  const auto tm_sfb = make_map(
      sfb_t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      {cuuint64_t(N), cuuint64_t(groups)},
      {cuuint64_t(sfb_t.stride(0)) * 4},
      {BN, C::UNITS});
  auto kernel = group_gemm_kernel<BM, BN, GS, ST, 8>;
  static const bool attr_set = [&] {
    host::RuntimeCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess,
        "vidu_s3_int8_sm90: shared memory attribute");
    return true;
  }();
  (void)attr_set;
  const int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
  host::LaunchKernel(dim3(tiles), dim3(C::THREADS), host::LaunchKernel::resolve_device(dev), C::SMEM)(
      kernel, tm_a, tm_b, tm_sfa, tm_sfb, static_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
}

}  // namespace vidu_s3_int8_sm90

void vidu_s3_int8_group_gemm(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView sfa_t,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView sfb_t,
    int64_t group_size) {
  using namespace host;
  SymbolicSize M{"M"}, K{"K"}, N{"N"}, G{"G"}, MP{"M_pad"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<int8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(a);
  TensorMatcher({N, K}).with_dtype<int8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(b);
  TensorMatcher({G, MP}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(sfa_t);
  TensorMatcher({G, N}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(sfb_t);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(4).verify(out);
  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
  RuntimeCheck(group_size == 64 || group_size == 128, "vidu_s3_int8_sm90: group size must be 64 or 128");
  RuntimeCheck(
      k % 128 == 0 && (k / group_size) % 2 == 0,
      "vidu_s3_int8_sm90: K needs an even number of groups in 128-byte slabs");
  RuntimeCheck(
      G.unwrap() == k / group_size && MP.unwrap() >= m && MP.unwrap() % 4 == 0, "vidu_s3_int8_sm90: scale layout");
  RuntimeCheck(n % 8 == 0 && m < (int64_t(1) << 31) && n < (int64_t(1) << 31), "vidu_s3_int8_sm90: shape");
  if (m == 0) return;
  const DLDevice dev = device.unwrap();
  const tvm::ffi::CUDADeviceGuard guard(dev.device_id);
  if (group_size == 64) {
    vidu_s3_int8_sm90::launch<128, 128, 64, 4>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k), dev);
  } else {
    vidu_s3_int8_sm90::launch<128, 128, 128, 5>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k), dev);
  }
}

}  // namespace sglang
