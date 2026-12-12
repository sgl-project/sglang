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

// The convrot_fp8 GEMM (convrot_fp8_gemm.cuh) with Z-Image's per-head BF16
// RMSNorm and interleaved RoPE of the q and k projections applied in its
// epilogue, bitwise the plain GEMM followed by zimage_qk_rmsnorm_native and
// flashinfer's apply_rope_with_cos_sin_cache_inplace. The epilogue tile is one
// head wide (128 columns), so a thread of the epilogue warp group holds the
// 128 accumulators of one (row, head) in one fragment and the reduction over
// the head is thread-local. q and k are the two batches of one launch: they
// share the activation and each is stored dense, as the attention takes them.
// A third batch, the v projection, takes the plain GEMM's dequant epilogue in
// the same launch. Tile 2 of the plain GEMM's table only: its pick for the
// packed q + k weight, and for a v weight alone, from 2049 rows up. Built for
// CC 10.3 only.

#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cute/tensor.hpp>
#include <cutlass/arch/grid_dependency_control.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include <climits>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#if SGL_CUDA_ARCH != 1030
#error "convrot_fp8_gemm_zimage_qk: measured on B300 only (SGL_CUDA_ARCH 1030)"
#endif

// As convrot_fp8_gemm.cuh: the PDL launch needs the kernel's griddepcontrol waits.
#if defined(__CUDA_ARCH__) && !defined(CUTLASS_GDC_ENABLED)
#error "convrot_fp8_gemm_zimage_qk: the PDL launch and the CUTLASS GDC waits must be enabled together"
#endif

namespace sglang {

namespace convrot_fp8_gemm_zimage_qk {

using namespace cute;
using namespace host;
using tvm::ffi::TensorView;

using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementAccumulator = float;
using ElementCompute = float;
using ElementOutput = cutlass::bfloat16_t;

// x_q is [M, K] row-major; weight_q is [N, K] row-major, i.e. B as K x N column-major.
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementOutput>::value;

constexpr int kHeadDim = 128;
// MMA tile N of table tile 2 (convrot_fp8_gemm.cuh): two heads per CTA tile.
constexpr int kTileN = 2 * kHeadDim;
// Batch 0 is the q projection, batch 1 the k projection; a batch from
// kNormBatches up (the v projection) is stored as the plain GEMM stores it.
constexpr int kNormBatches = 2;
constexpr int kMaxBatches = 3;

void check_cutlass(cutlass::Status status, const char* what) {
  CHECK_HOST(status == cutlass::Status::kSuccess)
      << "convrot_fp8_gemm_zimage_qk: " << what << " failed: " << cutlassGetStatusString(status);
}

// WaitForProducer of convrot_fp8_gemm.cuh: every epilogue thread waits for the
// producer grid before the node's callbacks, and with them any x_scale load, exist.
template <class Base>
struct WaitForProducer : Base {
  using Base::Base;
  static_assert(!Base::IsDynamicBroadcast);

  template <bool ReferenceSrc, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(cutlass::epilogue::fusion::ConsumerStoreArgs<Args...> const& args) {
    ::sglang::device::PDLWaitPrimary<true>();
    return Base::template get_consumer_store_callbacks<ReferenceSrc>(args);
  }
};

// The module is built with --use_fast_math, under which a C++ fp32 multiply or
// add flushes subnormals; the reference kernels are IEEE, so their arithmetic is PTX.
CUTLASS_DEVICE float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
CUTLASS_DEVICE float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
CUTLASS_DEVICE float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
// rsqrt of the reference kernel (MUFU.RSQ).
CUTLASS_DEVICE float rsqrt_approx(float a) {
  float d;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}
// One word of two BF16 (round to nearest even), lo in the low half: the
// conversion of the plain GEMM's EVT.
CUTLASS_DEVICE uint32_t bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
CUTLASS_DEVICE float lo_f32(uint32_t w) {
  return __uint_as_float(w << 16);
}
CUTLASS_DEVICE float hi_f32(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}
// fp32 image of bf16(a), round to nearest even.
CUTLASS_DEVICE float bf16_round(float a) {
  return __bfloat162float(__float2bfloat16(a));
}

// EVT root over (x_scale, accumulator), in place of the plain GEMM's w_scale
// row broadcast and its two compute nodes. The CTA tile's w_scale and the norm
// weight of its batch are staged in the node's shared memory.
struct QkFold {
  struct SharedStorage {
    cute::array_aligned<float, kTileN> w_scale;
    cute::array_aligned<float, kHeadDim> norm_weight;
  };

  struct Arguments {
    const float* ptr_w_scale = nullptr;                // [batches * N]
    const ElementOutput* ptr_q_norm_weight = nullptr;  // [kHeadDim]
    const ElementOutput* ptr_k_norm_weight = nullptr;  // [kHeadDim]
    const float* ptr_rope = nullptr;                   // [M, kHeadDim], (cos, sin) per pair
    float eps = 0.f;
  };

  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const&, Arguments const&) {
    return true;
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(
      ProblemShape const&, Arguments const&, void*, cudaStream_t, cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  CUTLASS_DEVICE bool is_producer_load_needed() const {
    return false;
  }

  CUTLASS_DEVICE bool is_C_load_needed() const {
    return false;
  }

  CUTLASS_HOST_DEVICE QkFold() : params() {}

  CUTLASS_HOST_DEVICE QkFold(Params const& params, SharedStorage const& shared_storage)
      : params(params),
        smem_w_scale(const_cast<float*>(shared_storage.w_scale.data())),
        smem_norm_weight(const_cast<float*>(shared_storage.norm_weight.data())) {}

  Params const params;
  float* smem_w_scale = nullptr;
  float* smem_norm_weight = nullptr;

  template <class... Args>
  CUTLASS_DEVICE auto get_producer_load_callbacks(cutlass::epilogue::fusion::ProducerLoadArgs<Args...> const&) {
    return cutlass::epilogue::fusion::EmptyProducerLoadCallbacks{};
  }

  struct ConsumerStoreCallbacks : cutlass::epilogue::fusion::EmptyConsumerStoreCallbacks {
    CUTLASS_DEVICE ConsumerStoreCallbacks(
        int row_,
        int col0_,
        int rows_,
        int cols_,
        int batch_,
        int thread_idx_,
        float* smem_w_scale_,
        float* smem_norm_weight_,
        Params const& params_)
        : row(row_),
          col0(col0_),
          rows(rows_),
          cols(cols_),
          batch(batch_),
          thread_idx(thread_idx_),
          smem_w_scale(smem_w_scale_),
          smem_norm_weight(smem_norm_weight_),
          params(params_) {}

    int row;    // output row of this thread
    int col0;   // output column of the CTA tile's first column inside its batch
    int rows;   // M
    int cols;   // N
    int batch;  // 0: q, 1: k, 2: v
    int thread_idx;
    float* smem_w_scale;
    float* smem_norm_weight;
    Params const& params;

    // The kHeadDim epilogue threads fill the node's shared memory; the
    // collective synchronizes the warp group after begin() (begin_sync_needed).
    CUTLASS_DEVICE void begin() {
      const float* w_scale = params.ptr_w_scale + static_cast<int64_t>(batch) * cols;
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < kTileN; c += kHeadDim) {
        // A head past N (odd head count under the two-head tile) is computed on zeros and never stored.
        const int n = col0 + c + thread_idx;
        smem_w_scale[c + thread_idx] = n < cols ? w_scale[n] : 0.f;
      }
      if (batch < kNormBatches) {
        const ElementOutput* norm_weight = batch == 0 ? params.ptr_q_norm_weight : params.ptr_k_norm_weight;
        smem_norm_weight[thread_idx] = static_cast<float>(norm_weight[thread_idx]);
      }
    }

    CUTLASS_DEVICE bool begin_sync_needed() const {
      return true;
    }

    template <typename ElementAcc, int FragmentSize>
    CUTLASS_DEVICE cutlass::Array<ElementOutput, FragmentSize> visit(
        cutlass::Array<ElementAcc, FragmentSize> const&,
        int epi_v,
        int epi_m,
        int epi_n,
        cutlass::Array<ElementCompute, FragmentSize> const& frg_x_scale,
        cutlass::Array<ElementAcc, FragmentSize> const& frg_acc) {
      static_assert(FragmentSize == kHeadDim, "the epilogue tile must hold exactly one head per thread fragment");
      cutlass::Array<ElementOutput, FragmentSize> out;
      uint32_t* out2 = reinterpret_cast<uint32_t*>(&out);  // two BF16 per word

      const float x_scale = frg_x_scale[0];
      const float4* w_scale4 = reinterpret_cast<const float4*>(smem_w_scale + epi_n * FragmentSize);
      const float4* norm_weight4 = reinterpret_cast<const float4*>(smem_norm_weight);

      // The BF16 the plain epilogue stores, two per word: its two C++ products and its conversion.
      uint32_t word[kHeadDim / 2];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kHeadDim / 4; ++j) {
        const float4 w = w_scale4[j];
        word[2 * j] = bf16x2(x_scale * (w.x * frg_acc[4 * j]), x_scale * (w.y * frg_acc[4 * j + 1]));
        word[2 * j + 1] = bf16x2(x_scale * (w.z * frg_acc[4 * j + 2]), x_scale * (w.w * frg_acc[4 * j + 3]));
      }

      // v leaves as those words. One store loop and one return for every batch: a return of its own for
      // v spills `out` to the stack.
      if (batch < kNormBatches) {
        float y[kHeadDim];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kHeadDim / 2; ++j) {
          y[2 * j] = lo_f32(word[j]);
          y[2 * j + 1] = hi_f32(word[j]);
        }

        // ZImageRMSNorm on BF16 as zimage_qk_rmsnorm_native: squares rounded to BF16, lane t sums elements
        // 8t..8t+7 serially in fp32, a 16-lane tree with offsets 8, 4, 2, 1, and a BF16 rounding after the
        // mean, after + eps and after the rsqrt.
        float part[kHeadDim / 8];
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < kHeadDim / 8; ++t) {
          float s = bf16_round(mul_rn(y[8 * t], y[8 * t]));
          CUTLASS_PRAGMA_UNROLL
          for (int e = 1; e < 8; ++e) {
            s = add_rn(s, bf16_round(mul_rn(y[8 * t + e], y[8 * t + e])));
          }
          part[t] = s;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int offset = kHeadDim / 16; offset > 0; offset >>= 1) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < offset; ++i) {
            part[i] = add_rn(part[i], part[i + offset]);
          }
        }
        const float mean = bf16_round(mul_rn(part[0], 1.0f / kHeadDim));
        const float inv = bf16_round(rsqrt_approx(bf16_round(add_rn(mean, params.eps))));

        // A row past M is computed on the last row's table entries and never stored.
        const int rope_row = row < rows ? row : rows - 1;
        const float4* rope4 =
            reinterpret_cast<const float4*>(params.ptr_rope + static_cast<int64_t>(rope_row) * kHeadDim);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kHeadDim / 4; ++j) {
          const float4 w = norm_weight4[j];
          // Rounded after the normalize and again after the weight.
          const uint32_t n01 = bf16x2(mul_rn(y[4 * j + 0], inv), mul_rn(y[4 * j + 1], inv));
          const uint32_t n23 = bf16x2(mul_rn(y[4 * j + 2], inv), mul_rn(y[4 * j + 3], inv));
          const uint32_t o01 = bf16x2(mul_rn(lo_f32(n01), w.x), mul_rn(hi_f32(n01), w.y));
          const uint32_t o23 = bf16x2(mul_rn(lo_f32(n23), w.z), mul_rn(hi_f32(n23), w.w));
          const float4 r = rope4[j];  // cos0 sin0 cos1 sin1
          const float a0 = lo_f32(o01), b0 = hi_f32(o01), a1 = lo_f32(o23), b1 = hi_f32(o23);
          // flashinfer's interleaved rotation as its binary contracts it:
          // fma(x[i], cos, t * sin) with t = -x[i ^ 1] at even i and x[i ^ 1] at odd i.
          word[2 * j] = bf16x2(fma_rn(a0, r.x, -mul_rn(b0, r.y)), fma_rn(b0, r.x, mul_rn(a0, r.y)));
          word[2 * j + 1] = bf16x2(fma_rn(a1, r.z, -mul_rn(b1, r.w)), fma_rn(b1, r.z, mul_rn(a1, r.w)));
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kHeadDim / 2; ++i) {
        out2[i] = word[i];
      }
      return out;
    }
  };

  template <bool ReferenceSrc, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(cutlass::epilogue::fusion::ConsumerStoreArgs<Args...> const& args) {
    auto [M, N, K, L] = args.problem_shape_mnkl;
    auto [m, n, k, l] = args.tile_coord_mnkl;
    // residue_tCcD = (M, N) - coordinate of this thread's first element inside its batch.
    const int row = static_cast<int>(M) - static_cast<int>(get<0>(args.residue_tCcD));
    const int col0 = static_cast<int>(N) - static_cast<int>(get<1>(args.residue_tCcD));
    return ConsumerStoreCallbacks(
        row,
        col0,
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(l),
        args.thread_idx,
        smem_w_scale,
        smem_norm_weight,
        params);
  }
};

// Table tile 2 of the plain GEMM with an epilogue tile of exactly one head per
// thread fragment and the shared-memory TMA epilogue.
struct QkGemmSm100 {
  using TileShape = Shape<_256, Int<kTileN>, _128>;
  using ClusterShape = Shape<_2, _1, _1>;
  using EpilogueTile = Shape<Int<kHeadDim>, Int<kHeadDim> >;

  using XScale = WaitForProducer<
      cutlass::epilogue::fusion::
          Sm90ColBroadcast<0, TileShape, ElementCompute, ElementCompute, Stride<Int<1>, Int<0>, Int<0> > > >;
  using EpilogueEVT = cutlass::epilogue::fusion::Sm90EVT<QkFold, XScale, cutlass::epilogue::fusion::Sm90AccFetch>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
      cutlass::arch::OpClassTensorOp,
      TileShape,
      ClusterShape,
      EpilogueTile,
      ElementAccumulator,
      ElementCompute,
      void,
      LayoutD,
      AlignmentC,
      ElementOutput,
      LayoutD,
      AlignmentD,
      cutlass::epilogue::TmaWarpSpecialized2Sm,
      EpilogueEVT>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
      cutlass::arch::OpClassTensorOp,
      ElementA,
      LayoutA,
      AlignmentA,
      ElementB,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      TileShape,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

struct QkOperands {
  ElementOutput* out;                  // [batches, M, N]
  const ElementA* x_q;                 // [M, K]
  const ElementB* w_q;                 // [batches * N, K]
  const ElementCompute* x_scale;       // [M]
  const ElementCompute* w_scale;       // [batches * N]
  const ElementOutput* q_norm_weight;  // [kHeadDim]
  const ElementOutput* k_norm_weight;  // [kHeadDim]
  const float* rope;                   // [M, kHeadDim]
  float eps;
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t batches;  // kNormBatches, or kMaxBatches with the v projection
  DLDevice device;
  cudaStream_t stream;
};

void run_qk_gemm(const QkOperands& op) {
  using Gemm = QkGemmSm100::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, make_shape(op.M, op.K, op.batches));
  // Every batch reads the one activation: a batch stride of zero.
  get<2>(stride_A) = 0;
  StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, make_shape(op.N, op.K, op.batches));
  StrideC stride_C;
  StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, make_shape(op.M, op.N, op.batches));

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {op.M, op.N, op.K, op.batches},
      {op.x_q, stride_A, op.w_q, stride_B},
      {{}, nullptr, stride_C, op.out, stride_D}};
  args.epilogue.thread = {{op.x_scale}, {}, {op.w_scale, op.q_norm_weight, op.k_norm_weight, op.rope, op.eps}};

  Gemm gemm_op;
  check_cutlass(gemm_op.can_implement(args), "can_implement");
  const size_t workspace_size = Gemm::get_workspace_size(args);
  auto workspace = host::ffi::alloc_workspace_tensor(workspace_size, op.device);
  void* workspace_ptr = workspace_size == 0 ? nullptr : workspace.data_ptr();
  check_cutlass(gemm_op.initialize(args, workspace_ptr, op.stream), "initialize");
  // Programmatic dependent of whatever precedes it on the stream, as the plain GEMM. The shared-memory
  // fills and the table loads run behind the x_scale node's wait; their operands are constants of the
  // layer or the request, so the plain GEMM's rule on later PDL-launched stores covers them unchanged.
  check_cutlass(gemm_op.run(op.stream, nullptr, /*launch_with_pdl=*/true), "run");
}

// CUTLASS problem shapes are int32.
int32_t checked_int32(int64_t value, const char* name) {
  CHECK_HOST(value <= INT32_MAX) << "convrot_fp8_gemm_zimage_qk: " << name << " = " << value << " exceeds int32";
  return static_cast<int32_t>(value);
}

/**
 * \brief convrot_fp8_gemm_prequant without bias on a weight packing a q and a k projection, then per-head
 *        ZImageRMSNorm and interleaved RoPE, in the GEMM epilogue.
 *
 * out[0] = rope(norm_q(y[:, :N])) and out[1] = rope(norm_k(y[:, N:])) with y the BF16 [M, 2 * N] output of
 * convrot_fp8_gemm_prequant and each half viewed as [M, N / 128, 128]. Bitwise equal to that op followed by
 * zimage_qk_rmsnorm_native on the q and the k half and flashinfer's apply_rope_with_cos_sin_cache_inplace
 * (interleaved) on both. One launch: q and k are its two batches, which share xq.
 *
 * With L = 3 the weight packs a v projection behind them and out[2] = y[:, 2 * N:], bitwise the output of
 * convrot_fp8_gemm_prequant on those weight rows alone, as a third batch of the same launch.
 *
 * \param out BF16 [L, M, N] output, L = 2 or 3, contiguous and 16-byte aligned; must not overlap any other
 *        operand.
 * \param xq float8_e4m3fn [M, K] from convrot_fp8_rotate_quantize_activation; K % 16 == 0.
 * \param xs float32 [M] from convrot_fp8_rotate_quantize_activation.
 * \param weight_q float8_e4m3fn [L * N, K], the q rows first, then k, then v, 16-byte aligned; N % 128 == 0.
 * \param weight_scale float32 [L * N].
 * \param q_norm_weight BF16 [128], the RMSNorm weight of a q head.
 * \param k_norm_weight BF16 [128], the RMSNorm weight of a k head.
 * \param rope float32 [M, 64, 2], 16-byte aligned: (cos, sin) of pair p of output row m.
 * \param eps RMSNorm epsilon of both norms, added to the BF16 mean square.
 */
void convrot_fp8_gemm_zimage_qk_prequant(
    TensorView out,
    TensorView xq,
    TensorView xs,
    TensorView weight_q,
    TensorView weight_scale,
    TensorView q_norm_weight,
    TensorView k_norm_weight,
    TensorView rope,
    double eps) {
  SymbolicSize M{"M"}, K{"K"}, N{"N"}, N2{"N2"}, L{"L"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(xq);
  // The TMA loads need 16-byte rows.
  CHECK_HOST(K.unwrap() % 16 == 0) << "convrot_fp8_gemm_zimage_qk: K must be a multiple of 16, got " << K.unwrap();
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(xs);
  TensorMatcher({M, kHeadDim / 2, 2}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(rope);
  // float4 loads span two (cos, sin) pairs.
  CHECK_HOST((reinterpret_cast<uintptr_t>(rope.data_ptr()) & 15) == 0)
      << "convrot_fp8_gemm_zimage_qk: rope must be 16-byte aligned";
  TensorMatcher({L, M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
  CHECK_HOST(L.unwrap() == kNormBatches || L.unwrap() == kMaxBatches)
      << "convrot_fp8_gemm_zimage_qk: out must hold " << kNormBatches << " (q, k) or " << kMaxBatches
      << " (q, k, v) batches, got " << L.unwrap();
  CHECK_HOST(N.unwrap() % kHeadDim == 0) << "convrot_fp8_gemm_zimage_qk: N must be a multiple of the head width "
                                         << kHeadDim << ", got " << N.unwrap();
  TensorMatcher({N2, K}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(weight_q);
  CHECK_HOST(N2.unwrap() == L.unwrap() * N.unwrap())
      << "convrot_fp8_gemm_zimage_qk: weight_q must hold " << L.unwrap() << " * N = " << L.unwrap() * N.unwrap()
      << " rows, got " << N2.unwrap();
  // The epilogue threads read w_scale and the norm weights one element each.
  TensorMatcher({N2}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(weight_scale);
  TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(q_norm_weight);
  TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(k_norm_weight);
  if (M.unwrap() == 0) return;

  const DLDevice dev = device.unwrap();
  // CUTLASS setup runs on the tensors' device, not on whatever device the caller left current.
  const cudaStream_t stream = LaunchKernel::resolve_device(dev);
  run_qk_gemm(
      QkOperands{
          .out = static_cast<ElementOutput*>(out.data_ptr()),
          .x_q = static_cast<const ElementA*>(xq.data_ptr()),
          .w_q = static_cast<const ElementB*>(weight_q.data_ptr()),
          .x_scale = static_cast<const ElementCompute*>(xs.data_ptr()),
          .w_scale = static_cast<const ElementCompute*>(weight_scale.data_ptr()),
          .q_norm_weight = static_cast<const ElementOutput*>(q_norm_weight.data_ptr()),
          .k_norm_weight = static_cast<const ElementOutput*>(k_norm_weight.data_ptr()),
          .rope = static_cast<const float*>(rope.data_ptr()),
          .eps = static_cast<float>(eps),
          .M = checked_int32(M.unwrap(), "M"),
          .N = checked_int32(N.unwrap(), "N"),
          .K = checked_int32(K.unwrap(), "K"),
          .batches = static_cast<int32_t>(L.unwrap()),
          .device = dev,
          .stream = stream,
      });
}

}  // namespace convrot_fp8_gemm_zimage_qk

}  // namespace sglang
