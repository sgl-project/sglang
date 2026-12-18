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

// ConvRot (arXiv:2512.03673) FP8 e4m3 W8A8 linear, GEMM side. The operands are
// the rotate kernel's outputs (convrot_fp8_entry.cuh): x_q e4m3 [M, K] with a
// per-row fp32 scale and weight_q e4m3 [N, K] with a per-channel fp32 scale.
// The SM100 builder maps e4m3 operands under OpClassTensorOp to tcgen05.mma
// kind::f8f6f4 with an fp32 accumulator; the EVT epilogue is
// bf16(x_scale[m] * (w_scale[n] * acc) [+ bias[n]]) and C is void. The tile is
// picked per (M, N) at run time or pinned through the tile argument. The fused
// linear at the end of the file runs the rotate kernel and this GEMM in one call.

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

#include "convrot_fp8_entry.cuh"
#include <climits>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#if SGL_CUDA_ARCH != 1000 && SGL_CUDA_ARCH != 1030
#error "convrot_fp8_gemm: no GEMM path for this SGL_CUDA_ARCH (supported: 1000, 1030)"
#endif

// The launch attribute is a host argument of run() and the kernel's
// griddepcontrol waits are a device-pass macro (-DCUTLASS_ENABLE_GDC_FOR_SM100):
// a dependent launch without the waits reads x_q / x_scale under the rotate.
#if defined(__CUDA_ARCH__) && ((SGL_CUDA_ARCH == 1030) != defined(CUTLASS_GDC_ENABLED))
#error "convrot_fp8_gemm: the PDL launch and the CUTLASS GDC waits must be enabled together"
#endif

namespace sglang {

namespace convrot_fp8_gemm {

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
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementOutput>::value;

// Tile ids of the table below; kTileAuto lets the dispatch pick.
constexpr int64_t kTileAuto = -1;
constexpr int64_t kNumTiles = 10;
// Raster order handed to the persistent tile scheduler: 0 = CUTLASS heuristic,
// 1 = AlongM, 2 = AlongN.
constexpr int64_t kRasterHeuristic = 0;
constexpr int64_t kRasterAlongM = 1;
constexpr int64_t kRasterAlongN = 2;

struct GemmOperands {
  ElementOutput* out;       // [M, N]
  ElementA* x_q;            // [M, K]
  ElementB* w_q;            // [N, K]
  ElementCompute* x_scale;  // [M]
  ElementCompute* w_scale;  // [N]
  ElementOutput* bias;      // [N], nullptr without bias
  int32_t M;
  int32_t N;
  int32_t K;
  int64_t tile;
  int64_t raster;
  DLDevice device;
  cudaStream_t stream;
  ElementOutput* residual = nullptr;  // [M, N]; with gate selects the residual epilogue (CC 10.3)
  ElementOutput* gate = nullptr;      // [N]
};

void check_cutlass(cutlass::Status status, const char* what) {
  CHECK_HOST(status == cutlass::Status::kSuccess)
      << "convrot_fp8_gemm: " << what << " failed: " << cutlassGetStatusString(status);
}

#if SGL_CUDA_ARCH == 1030
// The epilogue warps load x_scale without executing one of the kernel's own
// griddepcontrol waits: only the dynamic tile scheduler orders them behind the
// scheduler warp's wait, so the node matters once a scheduler stops doing that.
// Every epilogue thread waits for the rotate grid before the node's callbacks,
// and with them any x_scale load, exist.
template <class Base>
struct WaitForProducer : Base {
  using Base::Base;
  // A dynamic broadcast stride reads ptr[0] in the node constructor, ahead of the wait.
  static_assert(!Base::IsDynamicBroadcast);

  template <bool ReferenceSrc, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(cutlass::epilogue::fusion::ConsumerStoreArgs<Args...> const& args) {
    ::sglang::device::PDLWaitPrimary<true>();
    return Base::template get_consumer_store_callbacks<ReferenceSrc>(args);
  }
};
#endif

// out[m, n] = bf16(x_scale[m] * (w_scale[n] * acc[m, n]) [+ bias[n]]). The EVT
// tree and builder arguments follow ConvRotDequantEpilogue / ConvRotGemmSm100 of
// convrot_int8_entry.cuh (which mirror aot/csrc/gemm/int8_gemm_kernel.cu), with
// e4m3 operands, a void C and the swap-AB variant added. The Sm90
// EVT nodes are what the Sm100 callbacks are built from. Without SwapAB the
// kernel's M is the token axis (x_scale down the columns, w_scale and bias
// along the rows); with SwapAB (A = weight) the kernel's M is the output
// channel axis and the broadcast directions exchange. The tree and the
// `args.epilogue.thread` initializer lists are the same in both cases.
template <class MmaTileShape, bool SwapAB>
struct ConvRotFp8DequantEpilogue {
  using ColStride = Stride<Int<1>, Int<0>, Int<0> >;
  using RowStride = Stride<Int<0>, Int<1>, Int<0> >;
  template <class Element>
  using Col = cutlass::epilogue::fusion::Sm90ColBroadcast<0, MmaTileShape, Element, Element, ColStride>;
  template <class Element>
  using Row = cutlass::epilogue::fusion::Sm90RowBroadcast<0, MmaTileShape, Element, Element, RowStride>;

#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 keeps the plain node.
  using XScale = WaitForProducer<std::conditional_t<SwapAB, Row<ElementCompute>, Col<ElementCompute> > >;
#else
  using XScale = std::conditional_t<SwapAB, Row<ElementCompute>, Col<ElementCompute> >;
#endif
  using WScale = std::conditional_t<SwapAB, Col<ElementCompute>, Row<ElementCompute> >;
  using Bias = std::conditional_t<SwapAB, Col<ElementOutput>, Row<ElementOutput> >;
  using Accum = cutlass::epilogue::fusion::Sm90AccFetch;

  using Compute0 = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiplies, ElementCompute, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTCompute0 = cutlass::epilogue::fusion::Sm90EVT<Compute0, WScale, Accum>;

  using Compute1 = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiplies, ElementOutput, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
  using WithoutBias = cutlass::epilogue::fusion::Sm90EVT<Compute1, XScale, EVTCompute0>;

  using ComputeWithBias = cutlass::epilogue::fusion::
      Sm90Compute<cutlass::multiply_add, ElementOutput, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
  using WithBias = cutlass::epilogue::fusion::Sm90EVT<ComputeWithBias, XScale, EVTCompute0, Bias>;

  template <bool HasBias>
  using EVT = std::conditional_t<HasBias, WithBias, WithoutBias>;
};

// KernelScheduleAuto / EpilogueScheduleAuto: a cluster with an even M extent
// resolves to the 2SM MMA, so TileShape is the MMA tile and each CTA owns half
// of its M.
// SwapAB computes D(n, m) = W x X^T with the weight as the A operand: the MMA's
// M tile (128) runs over output channels and its N tile (16..64) over the few
// token rows, so a small-M call pads the activation to the N tile instead of
// to 64 rows and streams the weight through one 128-row CTA per channel block.
// Column-major D under swap stores D(n, m) at out[m * N + n], the row-major
// [M, N] output without a transpose pass.
template <class TileShape_, class ClusterShape_, bool SwapAB = false>
struct ConvRotFp8GemmSm100 {
  static constexpr bool kSwapAB = SwapAB;
  using LayoutDSel = std::conditional_t<SwapAB, cutlass::layout::ColumnMajor, LayoutD>;

  template <bool WithBias>
  struct Select {
    using EpilogueEVT = typename ConvRotFp8DequantEpilogue<TileShape_, SwapAB>::template EVT<WithBias>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100,
        cutlass::arch::OpClassTensorOp,
        TileShape_,
        ClusterShape_,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator,
        ElementCompute,
        void,
        LayoutDSel,
        AlignmentC,
        ElementOutput,
        LayoutDSel,
        AlignmentD,
        cutlass::epilogue::collective::EpilogueScheduleAuto,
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
        TileShape_,
        ClusterShape_,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  };
};

// Tile table (MMA tile, cluster[, swap-AB]) of the entries the pick below uses.
using Tile0 = ConvRotFp8GemmSm100<Shape<_128, _128, _128>, Shape<_2, _1, _1> >;      // 2SM, CTA 64x128
using Tile1 = ConvRotFp8GemmSm100<Shape<_128, _256, _128>, Shape<_2, _1, _1> >;      // 2SM, CTA 64x256
using Tile2 = ConvRotFp8GemmSm100<Shape<_256, _256, _128>, Shape<_2, _1, _1> >;      // 2SM, CTA 128x256
using Tile3 = ConvRotFp8GemmSm100<Shape<_64, _64, _128>, Shape<_1, _1, _1> >;        // 1SM, CTA 64x64
using Tile4 = ConvRotFp8GemmSm100<Shape<_64, _32, _128>, Shape<_1, _4, _1> >;        // 1SM, CTA 64x32, A multicast x4
using Tile5 = ConvRotFp8GemmSm100<Shape<_256, _192, _128>, Shape<_2, _1, _1> >;      // 2SM, CTA 128x192
using Tile6 = ConvRotFp8GemmSm100<Shape<_256, _128, _128>, Shape<_2, _1, _1> >;      // 2SM, CTA 128x128
using Tile7 = ConvRotFp8GemmSm100<Shape<_128, _16, _256>, Shape<_1, _1, _1>, true>;  // swap, 128 channels x 16 tokens
using Tile8 = ConvRotFp8GemmSm100<Shape<_64, _16, _128>, Shape<_1, _1, _1>, true>;   // swap, 64 channels x 16 tokens
using Tile9 = ConvRotFp8GemmSm100<Shape<_128, _64, _128>, Shape<_1, _1, _1>, true>;  // swap, 128 channels x 64 tokens

#if SGL_CUDA_ARCH == 1030
// Residual form: out[m, n] = bf16(residual[m, n] + bf16(y[m, n] * gate[n])) with y the BF16
// value the plain epilogue stores, i.e. residual_gate_add (kda_kernels/csrc/diffusion/
// residual_gate_add.cuh) on the linear's rounded output, each rounding kept. The residual is
// the kernel's C operand: the epilogue-load warp fetches it by TMA behind its own
// griddepcontrol wait. Measured on B300 (CC 10.3) only.
//
// The epilogue tile is pinned to the plain form's 128x32: the builder's 128x64 pick for a BF16
// source takes two of the six mainloop stages.

// residual_gate_value on fp32 images of BF16 operands. Its module is built without
// --use_fast_math, so the product and the sum are written IEEE here (subnormals kept).
template <class Fragment>
struct ResidualGateValue {
  CUTLASS_DEVICE Fragment operator()(Fragment const& residual, Fragment const& update, Fragment const& gate) const {
    Fragment out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < static_cast<int>(Fragment::kElements); ++i) {
      const float product = convrot_fp8::bf16_round(convrot_fp8::mul_rn(update[i], gate[i]));
      out[i] = convrot_fp8::bf16_round(convrot_fp8::add_rn(residual[i], product));
    }
    return out;
  }
};

template <class TileShape_, class ClusterShape_>
struct ConvRotFp8GemmResidualSm100 {
  template <bool WithBias>
  struct Select {
    using Dequant = ConvRotFp8DequantEpilogue<TileShape_, false>;
    using Linear = typename Dequant::template EVT<WithBias>;
    using Gate = typename Dequant::template Row<ElementOutput>;
    using Residual = cutlass::epilogue::fusion::Sm90SrcFetch<ElementOutput>;
    using Compute = cutlass::epilogue::fusion::
        Sm90Compute<ResidualGateValue, ElementOutput, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
    using EpilogueEVT = cutlass::epilogue::fusion::Sm90EVT<Compute, Residual, Linear, Gate>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100,
        cutlass::arch::OpClassTensorOp,
        TileShape_,
        ClusterShape_,
        Shape<_128, _32>,
        ElementAccumulator,
        ElementCompute,
        ElementOutput,
        LayoutC,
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
        TileShape_,
        ClusterShape_,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  };
};

// The residual form exists for tiles 2 and 5 only (2SM, CTA 128 rows), with their shapes.
using ResidualTile2 = ConvRotFp8GemmResidualSm100<Shape<_256, _256, _128>, Shape<_2, _1, _1> >;
using ResidualTile5 = ConvRotFp8GemmResidualSm100<Shape<_256, _192, _128>, Shape<_2, _1, _1> >;
#endif

constexpr bool has_residual_form(int64_t tile) {
#if SGL_CUDA_ARCH == 1030
  return tile == 2 || tile == 5;
#else
  return false;
#endif
}

#if SGL_CUDA_ARCH == 1030
// L2 of a B300.
constexpr int64_t kL2Bytes = int64_t{126} << 20;

// Clusters the tile scheduler takes together along the minor mode of its
// raster (max_swizzle_size), 0 for the plain raster; the tile order is all
// that changes. Bounds measured on B300 under its power cap, K = 3072 to 14336.
int pick_swizzle(int32_t M, int32_t N, int32_t K) {
  return M >= 9216 && int64_t{M} * K >= kL2Bytes / 2 && N >= 13824 && int64_t{N} * K >= kL2Bytes / 2 ? 16 : 0;
}
#endif

template <bool WithBias, class Types>
void run_convrot_fp8_gemm(const GemmOperands& op) {
  using Gemm = typename Types::template Select<WithBias>::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  constexpr bool SwapAB = Types::kSwapAB;
  // Kernel-side problem: without swap A = x_q (M rows) and B = weight_q (N rows);
  // with swap the operands trade places.
  const int Mk = SwapAB ? op.N : op.M;
  const int Nk = SwapAB ? op.M : op.N;
  const int K = op.K;
  const ElementA* ptr_A = SwapAB ? op.w_q : op.x_q;
  const ElementB* ptr_B = SwapAB ? op.x_q : op.w_q;

  StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, make_shape(Mk, K, 1));
  StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, make_shape(Nk, K, 1));
  StrideC stride_C;
  StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, make_shape(Mk, Nk, 1));

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {Mk, Nk, K, 1},
      {ptr_A, stride_A, ptr_B, stride_B},
      {{}, nullptr, stride_C, op.out, stride_D}};

  const ElementCompute* x_s = op.x_scale;
  const ElementCompute* w_s = op.w_scale;
  if constexpr (WithBias) {
    const ElementOutput* bias_ptr = op.bias;
    args.epilogue.thread = {{x_s}, {{w_s}, {}, {}}, {bias_ptr}, {}};
  } else {
    args.epilogue.thread = {{x_s}, {{w_s}, {}, {}}, {}};
  }

  using RasterOrder = decltype(args.scheduler.raster_order);
  if (op.raster == kRasterAlongM) {
    args.scheduler.raster_order = RasterOrder::AlongM;
  } else if (op.raster == kRasterAlongN) {
    args.scheduler.raster_order = RasterOrder::AlongN;
  }
#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only. A pinned tile or raster order stays plain.
  if (op.tile == kTileAuto && op.raster == kRasterHeuristic) {
    args.scheduler.max_swizzle_size = pick_swizzle(op.M, op.N, op.K);
  }
#endif

  Gemm gemm_op;
  check_cutlass(gemm_op.can_implement(args), "can_implement");
  const size_t workspace_size = Gemm::get_workspace_size(args);
  auto workspace = host::ffi::alloc_workspace_tensor(workspace_size, op.device);
  void* workspace_ptr = workspace_size == 0 ? nullptr : workspace.data_ptr();
  check_cutlass(gemm_op.initialize(args, workspace_ptr, op.stream), "initialize");
#if SGL_CUDA_ARCH == 1030
  // Measured on B300 (CC 10.3) only; CC 10.0 keeps the plain launch.
  // Programmatic dependent of whatever precedes it on the stream, in the fused op
  // the rotate: every read of x_q / x_scale sits behind a griddepcontrol wait.
  // With GDC on the kernel triggers its own dependents after its last MMA, while
  // epilogue warps may still load x_scale, a temporary of the fused op: no kernel
  // launched with the PDL attribute after this op may store before its own wait.
  check_cutlass(gemm_op.run(op.stream, nullptr, /*launch_with_pdl=*/true), "run");
#else
  check_cutlass(gemm_op.run(op.stream), "run");
#endif
}

// Table pick, a pure function of (M, N) so the prequant op stays bitwise the
// GEMM half of the fused op. Tuned on a B300 (CC 10.3) at every production
// (K, N) with bias. M <= 16 and the wide shapes up to M = 64 take the swap-AB
// tiles (the MMA N is the token count, so the activation is padded to 16 or 64
// rows instead of 64 or 128); narrow N at 17..64 rows takes 64x32 CTAs with the
// activation multicast over a 4-CTA cluster; M >= 512 takes the 2SM 256x192 /
// 256x256 tiles on wave fit. The N buckets separate 3072 (K = 3072 or 12288),
// 12288 and 18432. The no-bias path shares the table and is unmeasured (every
// quantized linear has a bias).
int64_t pick_tile(int32_t M, int32_t N, int32_t K, bool with_bias) {
  (void)K;
  (void)with_bias;
  if (M <= 16) return N <= 8192 ? 8 : 7;
  if (M <= 64) return N <= 8192 ? 4 : 9;
  if (M <= 128) return N <= 8192 ? 3 : (N <= 12288 ? 1 : 0);
  if (M <= 256) return N <= 8192 ? 0 : (N <= 12288 ? 5 : 6);
  if (N <= 4096) return M <= 512 ? 6 : (M <= 2048 ? 5 : 2);
  if (M <= 2048) return (N <= 12288 || M <= 1024) ? 5 : 2;
  return 2;
}

template <bool WithBias>
void dispatch_convrot_fp8_gemm_typed(const GemmOperands& op) {
  const int64_t tile = op.tile == kTileAuto ? pick_tile(op.M, op.N, op.K, WithBias) : op.tile;
  switch (tile) {
    case 0:
      run_convrot_fp8_gemm<WithBias, Tile0>(op);
      break;
    case 1:
      run_convrot_fp8_gemm<WithBias, Tile1>(op);
      break;
    case 2:
      run_convrot_fp8_gemm<WithBias, Tile2>(op);
      break;
    case 3:
      run_convrot_fp8_gemm<WithBias, Tile3>(op);
      break;
    case 4:
      run_convrot_fp8_gemm<WithBias, Tile4>(op);
      break;
    case 5:
      run_convrot_fp8_gemm<WithBias, Tile5>(op);
      break;
    case 6:
      run_convrot_fp8_gemm<WithBias, Tile6>(op);
      break;
    case 7:
      run_convrot_fp8_gemm<WithBias, Tile7>(op);
      break;
    case 8:
      run_convrot_fp8_gemm<WithBias, Tile8>(op);
      break;
    case 9:
      run_convrot_fp8_gemm<WithBias, Tile9>(op);
      break;
    default:
      Panic("convrot_fp8_gemm: unreachable tile ", tile);
  }
}

#if SGL_CUDA_ARCH == 1030
// run_convrot_fp8_gemm for the residual form: same scheduler arguments and launch.
template <bool WithBias, class Types>
void run_convrot_fp8_gemm_residual(const GemmOperands& op) {
  using Gemm = typename Types::template Select<WithBias>::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, make_shape(op.M, op.K, 1));
  StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, make_shape(op.N, op.K, 1));
  StrideC stride_C = cutlass::make_cute_packed_stride(StrideC{}, make_shape(op.M, op.N, 1));
  StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, make_shape(op.M, op.N, 1));

  const ElementA* ptr_A = op.x_q;
  const ElementB* ptr_B = op.w_q;
  const ElementOutput* ptr_C = op.residual;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {op.M, op.N, op.K, 1},
      {ptr_A, stride_A, ptr_B, stride_B},
      {{}, ptr_C, stride_C, op.out, stride_D}};

  const ElementCompute* x_s = op.x_scale;
  const ElementCompute* w_s = op.w_scale;
  const ElementOutput* gate_ptr = op.gate;
  if constexpr (WithBias) {
    const ElementOutput* bias_ptr = op.bias;
    args.epilogue.thread = {{}, {{x_s}, {{w_s}, {}, {}}, {bias_ptr}, {}}, {gate_ptr}, {}};
  } else {
    args.epilogue.thread = {{}, {{x_s}, {{w_s}, {}, {}}, {}}, {gate_ptr}, {}};
  }

  using RasterOrder = decltype(args.scheduler.raster_order);
  if (op.raster == kRasterAlongM) {
    args.scheduler.raster_order = RasterOrder::AlongM;
  } else if (op.raster == kRasterAlongN) {
    args.scheduler.raster_order = RasterOrder::AlongN;
  }
  if (op.tile == kTileAuto && op.raster == kRasterHeuristic) {
    args.scheduler.max_swizzle_size = pick_swizzle(op.M, op.N, op.K);
  }

  Gemm gemm_op;
  check_cutlass(gemm_op.can_implement(args), "can_implement");
  const size_t workspace_size = Gemm::get_workspace_size(args);
  auto workspace = host::ffi::alloc_workspace_tensor(workspace_size, op.device);
  void* workspace_ptr = workspace_size == 0 ? nullptr : workspace.data_ptr();
  check_cutlass(gemm_op.initialize(args, workspace_ptr, op.stream), "initialize");
  // A programmatic dependent as the plain form: the residual and gate loads sit behind
  // the epilogue-load warp's and the epilogue warps' griddepcontrol waits.
  check_cutlass(gemm_op.run(op.stream, nullptr, /*launch_with_pdl=*/true), "run");
}

template <bool WithBias>
void dispatch_convrot_fp8_gemm_residual_typed(const GemmOperands& op) {
  const int64_t tile = op.tile == kTileAuto ? pick_tile(op.M, op.N, op.K, WithBias) : op.tile;
  switch (tile) {
    case 2:
      run_convrot_fp8_gemm_residual<WithBias, ResidualTile2>(op);
      break;
    case 5:
      run_convrot_fp8_gemm_residual<WithBias, ResidualTile5>(op);
      break;
    default:
      Panic("convrot_fp8_gemm: no residual epilogue on tile ", tile);
  }
}
#endif

void dispatch_convrot_fp8_gemm(const GemmOperands& op) {
#if SGL_CUDA_ARCH == 1030
  if (op.residual != nullptr) {
    if (op.bias != nullptr) {
      dispatch_convrot_fp8_gemm_residual_typed<true>(op);
    } else {
      dispatch_convrot_fp8_gemm_residual_typed<false>(op);
    }
    return;
  }
#endif
  if (op.bias != nullptr) {
    dispatch_convrot_fp8_gemm_typed<true>(op);
  } else {
    dispatch_convrot_fp8_gemm_typed<false>(op);
  }
}

// weight_q [N, K] e4m3; weight_scale [N] fp32; bias [N] BF16 or absent.
void verify_weight(
    TensorView weight_q,
    TensorView weight_scale,
    const tvm::ffi::Optional<TensorView>& bias,
    SymbolicSize& N,
    SymbolicSize& K,
    SymbolicDevice& device) {
  TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(weight_q);
  // The epilogue stores the BF16 output 8 elements at a time.
  CHECK_HOST(N.unwrap() % 8 == 0) << "convrot_fp8_gemm: N (weight rows) must be a multiple of 8, got " << N.unwrap();
  TensorMatcher({N}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(weight_scale);
  if (bias.has_value()) {
    TensorMatcher({N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(bias.value());
  }
}

// The TMA loads need 16-byte rows: K % 16 == 0 and a 16-byte base.
void verify_activation(TensorView xq, SymbolicSize& M, SymbolicSize& K, SymbolicDevice& device) {
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).verify(xq);
  CHECK_HOST(K.unwrap() % 16 == 0) << "convrot_fp8_gemm: K must be a multiple of 16, got " << K.unwrap();
  CHECK_HOST((reinterpret_cast<uintptr_t>(xq.data_ptr()) & 15) == 0) << "convrot_fp8_gemm: xq must be 16-byte aligned";
}

// CUTLASS problem shapes are int32.
int32_t checked_int32(int64_t value, const char* name) {
  CHECK_HOST(value <= INT32_MAX) << "convrot_fp8_gemm: " << name << " = " << value << " exceeds int32";
  return static_cast<int32_t>(value);
}

ElementOutput* bias_ptr_or_null(const tvm::ffi::Optional<TensorView>& bias) {
  return bias.has_value() ? static_cast<ElementOutput*>(bias.value().data_ptr()) : nullptr;
}

// The checks the fused entries share behind those of their activation.
void verify_fused_weight_and_out(
    TensorView out,
    TensorView weight_q,
    TensorView weight_scale,
    const tvm::ffi::Optional<TensorView>& bias,
    SymbolicSize& M,
    SymbolicSize& N,
    SymbolicSize& K,
    SymbolicDevice& device) {
  verify_weight(weight_q, weight_scale, bias, N, K, device);
  CHECK_HOST(N.unwrap() % 16 == 0) << "convrot_fp8: N and K must be divisible by 16, got N=" << N.unwrap()
                                   << ", K=" << K.unwrap();
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
}

// residual [M, N] and its per-channel gate [N] of the residual epilogue, checked against out.
struct ResidualOperands {
  ElementOutput* residual = nullptr;
  ElementOutput* gate = nullptr;
};

ResidualOperands verify_residual(
    TensorView out,
    TensorView residual,
    TensorView residual_gate,
    SymbolicSize& M,
    SymbolicSize& N,
    int64_t K,
    bool with_bias,
    int64_t tile,
    SymbolicDevice& device) {
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(residual);
  TensorMatcher({N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(residual_gate);
  const int64_t m = M.unwrap(), n = N.unwrap();
  if (m == 0) return {};
  if (tile == kTileAuto) {
    tile = pick_tile(checked_int32(m, "M"), checked_int32(n, "N"), checked_int32(K, "K"), with_bias);
  }
  CHECK_HOST(has_residual_form(tile)) << "convrot_fp8_gemm: no residual epilogue for M=" << m << ", N=" << n
                                      << " (tile " << tile << "; built for CC 10.3 and tiles 2 and 5 only)";
  // A tile's store must not land under another tile's residual or gate load.
  const auto* o = static_cast<const char*>(out.data_ptr());
  const auto* r = static_cast<const char*>(residual.data_ptr());
  const auto* g = static_cast<const char*>(residual_gate.data_ptr());
  const int64_t bytes = m * n * static_cast<int64_t>(sizeof(ElementOutput));
  const int64_t gate_bytes = n * static_cast<int64_t>(sizeof(ElementOutput));
  CHECK_HOST(o + bytes <= r || r + bytes <= o) << "convrot_fp8_gemm: out must not overlap residual";
  CHECK_HOST(o + bytes <= g || g + gate_bytes <= o) << "convrot_fp8_gemm: out must not overlap residual_gate";
  return {static_cast<ElementOutput*>(residual.data_ptr()), static_cast<ElementOutput*>(residual_gate.data_ptr())};
}

// The rotate that announces its GEMM, then that GEMM; x_q and x_scale are allocated here. `up` is
// the second input of a gated prologue (x is its gate, both at in_row_stride), else null.
void rotate_then_gemm(
    TensorView out,
    TensorView x,
    const TensorView* up,
    int64_t in_row_stride,
    TensorView weight_q,
    TensorView weight_scale,
    const tvm::ffi::Optional<TensorView>& bias,
    int64_t m,
    int64_t n,
    int64_t k,
    DLDevice dev,
    int64_t group_size,
    convrot_fp8::Prologue prologue,
    ResidualOperands residual = {}) {
  const cudaStream_t stream = LaunchKernel::resolve_device(dev);
  auto x_q = host::ffi::empty({m, k}, DLDataType{kDLFloat8_e4m3fn, 8, 1}, dev);
  auto x_scale = host::ffi::empty({m}, DLDataType{kDLFloat, 32, 1}, dev);
  convrot_fp8::RotateOperands rotate = convrot_fp8::fused_rotate_operands(
      x,
      static_cast<fp8_e4m3_t*>(x_q.data_ptr()),
      static_cast<float*>(x_scale.data_ptr()),
      m,
      k,
      weight_q,
      stream,
      dev);
  if (up != nullptr) rotate = convrot_fp8::with_gated_input(rotate, *up, in_row_stride);
  convrot_fp8::rotate_quantize_rowwise(rotate, group_size, prologue);
  dispatch_convrot_fp8_gemm(
      GemmOperands{
          .out = static_cast<ElementOutput*>(out.data_ptr()),
          .x_q = static_cast<ElementA*>(x_q.data_ptr()),
          .w_q = static_cast<ElementB*>(weight_q.data_ptr()),
          .x_scale = static_cast<ElementCompute*>(x_scale.data_ptr()),
          .w_scale = static_cast<ElementCompute*>(weight_scale.data_ptr()),
          .bias = bias_ptr_or_null(bias),
          .M = checked_int32(m, "M"),
          .N = checked_int32(n, "N"),
          .K = checked_int32(k, "K"),
          .tile = kTileAuto,
          .raster = kRasterHeuristic,
          .device = dev,
          .stream = stream,
          .residual = residual.residual,
          .gate = residual.gate,
      });
}

}  // namespace convrot_fp8_gemm

/**
 * \brief FP8 e4m3 GEMM with fused per-row x per-channel dequant on an already rotated and quantized activation.
 *
 * out[m, n] = bf16(xs[m] * (weight_scale[n] * sum_k xq[m, k] * weight_q[n, k]) [+ bias[n]]),
 * accumulated in fp32 on tcgen05 kind::f8f6f4. The tile is a function of
 * (M, N, K, bias) alone unless pinned, so several linears sharing one input can
 * quantize it once and every call with the same shape takes the same kernel.
 *
 * \param out BF16 [M, N] output, contiguous (a row slice of a larger buffer qualifies).
 * \param xq float8_e4m3fn [M, K] from convrot_fp8_rotate_quantize_activation; K % 16 == 0.
 * \param xs float32 [M] from convrot_fp8_rotate_quantize_activation.
 * \param weight_q float8_e4m3fn [N, K], 16-byte aligned, N % 8 == 0.
 * \param weight_scale float32 [N].
 * \param bias Optional BF16 [N].
 * \param tile -1 for the table pick, else a tile id in [0, 10).
 * \param raster 0 for the scheduler heuristic, 1 AlongM, 2 AlongN.
 */
void convrot_fp8_gemm_prequant(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    int64_t tile,
    int64_t raster) {
  using namespace convrot_fp8_gemm;
  CHECK_HOST(tile == kTileAuto || (tile >= 0 && tile < kNumTiles))
      << "convrot_fp8_gemm: tile must be -1 or in [0, " << kNumTiles << "), got " << tile;
  CHECK_HOST(raster >= kRasterHeuristic && raster <= kRasterAlongN)
      << "convrot_fp8_gemm: raster must be 0, 1 or 2, got " << raster;
  SymbolicSize M{"M"}, K{"K"}, N{"N"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation(xq, M, K, device);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(xs);
  verify_weight(weight_q, weight_scale, bias, N, K, device);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
  if (M.unwrap() == 0) return;

  const DLDevice dev = device.unwrap();
  dispatch_convrot_fp8_gemm(
      GemmOperands{
          .out = static_cast<ElementOutput*>(out.data_ptr()),
          .x_q = static_cast<ElementA*>(xq.data_ptr()),
          .w_q = static_cast<ElementB*>(weight_q.data_ptr()),
          .x_scale = static_cast<ElementCompute*>(xs.data_ptr()),
          .w_scale = static_cast<ElementCompute*>(weight_scale.data_ptr()),
          .bias = bias_ptr_or_null(bias),
          .M = checked_int32(M.unwrap(), "M"),
          .N = checked_int32(N.unwrap(), "N"),
          .K = checked_int32(K.unwrap(), "K"),
          .tile = tile,
          .raster = raster,
          .device = dev,
          .stream = LaunchKernel::resolve_device(dev),
      });
}

/**
 * \brief The schedule convrot_fp8_gemm_prequant takes for a shape when neither tile nor raster is pinned.
 *
 * \param M Rows of xq.
 * \param N Rows of weight_q.
 * \param K Columns of both.
 * \param with_bias Whether a bias is given.
 * \return tile id + 256 * scheduler swizzle size (0 for the plain raster).
 */
int64_t convrot_fp8_gemm_schedule(int64_t M, int64_t N, int64_t K, bool with_bias) {
  using namespace convrot_fp8_gemm;
  const int32_t m = checked_int32(M, "M"), n = checked_int32(N, "N"), k = checked_int32(K, "K");
  int64_t swizzle = 0;
#if SGL_CUDA_ARCH == 1030
  swizzle = pick_swizzle(m, n, k);
#endif
  return pick_tile(m, n, k, with_bias) + 256 * swizzle;
}

/**
 * \brief ConvRot FP8 linear: rotate and quantize x, then FP8 GEMM with fused dequant.
 *
 * out[m, n] = bf16(xs[m] * (weight_scale[n] * sum_k xq[m, k] * weight_q[n, k]) [+ bias[n]]) with
 * (xq, xs) the output of convrot_fp8_rotate_quantize_activation(x, group_size, gelu_input). Bitwise
 * equal to that op followed by convrot_fp8_gemm_prequant at the table tile and the heuristic raster;
 * xq and xs are allocated here, so the linear is one FFI call.
 *
 * \param out BF16 [M, N] output, contiguous (a row slice of a larger buffer qualifies).
 * \param x BF16 [M, K], contiguous and 16-byte aligned; K must be a multiple of group_size. A 32-byte
 *        base selects the CC 10.3 rotate kernels (convrot_fp8_rotate_kernel_id), same bits.
 * \param weight_q float8_e4m3fn [N, K], 16-byte aligned, from convrot_fp8_rotate_quantize_activation.
 * \param weight_scale float32 [N].
 * \param bias Optional BF16 [N].
 * \param group_size Hadamard group width shared by both operands: 64, 128, 256 or 512.
 * \param gelu_input Apply GELU(tanh) to x before the rotation.
 */
void convrot_fp8_fused_linear(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    int64_t group_size,
    bool gelu_input) {
  using namespace convrot_fp8_gemm;
  SymbolicSize M{"M"}, K{"K"}, N{"N"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  convrot_fp8::verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  verify_fused_weight_and_out(out, weight_q, weight_scale, bias, M, N, K, device);
  if (M.unwrap() == 0) return;
  rotate_then_gemm(
      out,
      x,
      nullptr,
      0,
      weight_q,
      weight_scale,
      bias,
      M.unwrap(),
      N.unwrap(),
      K.unwrap(),
      device.unwrap(),
      group_size,
      convrot_fp8::unary_prologue(gelu_input));
}

/**
 * \brief convrot_fp8_fused_linear on a gated activation computed inside the rotate kernel.
 *
 * Bitwise equal to convrot_fp8_rotate_quantize_gated(gate, up, group_size, prologue) followed by
 * convrot_fp8_gemm_prequant at the table tile and the heuristic raster, and so to convrot_fp8_fused_linear
 * on the BF16 tensor the eager gated activation would have stored. Built for CC 10.3 only.
 *
 * \param out BF16 [M, N] output, contiguous (a row slice of a larger buffer qualifies).
 * \param gate BF16 [M, K], 16-byte aligned, rows at a stride of S >= K elements with S % 8 == 0;
 *        K <= 16384 and a multiple of group_size.
 * \param up BF16 [M, K] at the same row stride, 16-byte aligned; the halves of a packed [M, 2K] tensor
 *        are such a pair.
 * \param weight_q float8_e4m3fn [N, K], 16-byte aligned, from convrot_fp8_rotate_quantize_activation.
 * \param weight_scale float32 [N].
 * \param bias Optional BF16 [N].
 * \param group_size Hadamard group width shared by both operands: 64, 128, 256 or 512.
 * \param prologue 2 (SiLU-mul) or 3 (fast-math SiLU-mul), as convrot_fp8_rotate_quantize_gated.
 */
void convrot_fp8_fused_linear_gated(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    int64_t group_size,
    int64_t prologue) {
  using namespace convrot_fp8_gemm;
  const convrot_fp8::Prologue kind = convrot_fp8::checked_gated_prologue(prologue);
  SymbolicSize M{"M"}, K{"K"}, N{"N"}, S{"row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  convrot_fp8::verify_gated_activation(gate, up, M, K, S, device, group_size);
  verify_fused_weight_and_out(out, weight_q, weight_scale, bias, M, N, K, device);
  if (M.unwrap() == 0) return;
  rotate_then_gemm(
      out,
      gate,
      &up,
      S.unwrap(),
      weight_q,
      weight_scale,
      bias,
      M.unwrap(),
      N.unwrap(),
      K.unwrap(),
      device.unwrap(),
      group_size,
      kind);
}

/**
 * \brief Whether the residual entries take a shape: its table tile carries the residual epilogue.
 *
 * False for every shape on a build without it (CC 10.0); true on CC 10.3 for tiles 2 and 5, the
 * table's picks for M > 2048 and for most shapes of M in (256, 2048].
 *
 * \param M Rows of xq.
 * \param N Rows of weight_q.
 * \param K Columns of both.
 * \param with_bias Whether a bias is given.
 */
bool convrot_fp8_gemm_folds_residual(int64_t M, int64_t N, int64_t K, bool with_bias) {
  using namespace convrot_fp8_gemm;
  return has_residual_form(pick_tile(checked_int32(M, "M"), checked_int32(N, "N"), checked_int32(K, "K"), with_bias));
}

/**
 * \brief convrot_fp8_gemm_prequant with a gated residual add in the epilogue.
 *
 * out[m, n] = bf16(residual[m, n] + bf16(y[m, n] * residual_gate[n])) with y the BF16 output of
 * convrot_fp8_gemm_prequant on the same operands, products and sum in fp32: bitwise residual_gate_add
 * (broadcast-row gate) on that output. Same tile and scheduler as the plain op. Built for CC 10.3 only.
 *
 * \param out BF16 [M, N] output, contiguous; must not overlap residual or residual_gate.
 * \param xq, xs, weight_q, weight_scale, bias As convrot_fp8_gemm_prequant.
 * \param residual BF16 [M, N], contiguous and 16-byte aligned.
 * \param residual_gate BF16 [N].
 * \param tile -1 for the table pick, else a tile id with the residual form (2 or 5).
 * \param raster 0 for the scheduler heuristic, 1 AlongM, 2 AlongN.
 */
void convrot_fp8_gemm_prequant_residual(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView residual_gate,
    int64_t tile,
    int64_t raster) {
  using namespace convrot_fp8_gemm;
  CHECK_HOST(tile == kTileAuto || (tile >= 0 && tile < kNumTiles))
      << "convrot_fp8_gemm: tile must be -1 or in [0, " << kNumTiles << "), got " << tile;
  CHECK_HOST(raster >= kRasterHeuristic && raster <= kRasterAlongN)
      << "convrot_fp8_gemm: raster must be 0, 1 or 2, got " << raster;
  SymbolicSize M{"M"}, K{"K"}, N{"N"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_activation(xq, M, K, device);
  TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(xs);
  verify_weight(weight_q, weight_scale, bias, N, K, device);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
  const ResidualOperands res =
      verify_residual(out, residual, residual_gate, M, N, K.unwrap(), bias.has_value(), tile, device);
  if (M.unwrap() == 0) return;

  const DLDevice dev = device.unwrap();
  dispatch_convrot_fp8_gemm(
      GemmOperands{
          .out = static_cast<ElementOutput*>(out.data_ptr()),
          .x_q = static_cast<ElementA*>(xq.data_ptr()),
          .w_q = static_cast<ElementB*>(weight_q.data_ptr()),
          .x_scale = static_cast<ElementCompute*>(xs.data_ptr()),
          .w_scale = static_cast<ElementCompute*>(weight_scale.data_ptr()),
          .bias = bias_ptr_or_null(bias),
          .M = checked_int32(M.unwrap(), "M"),
          .N = checked_int32(N.unwrap(), "N"),
          .K = checked_int32(K.unwrap(), "K"),
          .tile = tile,
          .raster = raster,
          .device = dev,
          .stream = LaunchKernel::resolve_device(dev),
          .residual = res.residual,
          .gate = res.gate,
      });
}

/**
 * \brief convrot_fp8_fused_linear with a gated residual add in the GEMM epilogue.
 *
 * Bitwise equal to convrot_fp8_fused_linear followed by residual_gate_add (broadcast-row gate) of
 * its output onto residual, and to the rotate followed by convrot_fp8_gemm_prequant_residual.
 * Built for CC 10.3 only.
 *
 * \param out BF16 [M, N] output, contiguous; must not overlap residual or residual_gate.
 * \param x, weight_q, weight_scale, bias As convrot_fp8_fused_linear.
 * \param residual BF16 [M, N], contiguous and 16-byte aligned.
 * \param residual_gate BF16 [N].
 * \param group_size Hadamard group width shared by both operands: 64, 128, 256 or 512.
 * \param gelu_input Apply GELU(tanh) to x before the rotation.
 */
void convrot_fp8_fused_linear_residual(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView residual_gate,
    int64_t group_size,
    bool gelu_input) {
  using namespace convrot_fp8_gemm;
  SymbolicSize M{"M"}, K{"K"}, N{"N"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  convrot_fp8::verify_activation<bf16_t>(x, "x", M, K, device, group_size);
  verify_fused_weight_and_out(out, weight_q, weight_scale, bias, M, N, K, device);
  const ResidualOperands res =
      verify_residual(out, residual, residual_gate, M, N, K.unwrap(), bias.has_value(), kTileAuto, device);
  if (M.unwrap() == 0) return;
  rotate_then_gemm(
      out,
      x,
      nullptr,
      0,
      weight_q,
      weight_scale,
      bias,
      M.unwrap(),
      N.unwrap(),
      K.unwrap(),
      device.unwrap(),
      group_size,
      convrot_fp8::unary_prologue(gelu_input),
      res);
}

/**
 * \brief convrot_fp8_fused_linear_gated with a gated residual add in the GEMM epilogue.
 *
 * Bitwise equal to convrot_fp8_fused_linear_gated followed by residual_gate_add (broadcast-row
 * gate) of its output onto residual. Built for CC 10.3 only.
 *
 * \param out BF16 [M, N] output, contiguous; must not overlap residual or residual_gate.
 * \param gate, up, weight_q, weight_scale, bias As convrot_fp8_fused_linear_gated.
 * \param residual BF16 [M, N], contiguous and 16-byte aligned.
 * \param residual_gate BF16 [N].
 * \param group_size Hadamard group width shared by both operands: 64, 128, 256 or 512.
 * \param prologue 2 (SiLU-mul) or 3 (fast-math SiLU-mul), as convrot_fp8_rotate_quantize_gated.
 */
void convrot_fp8_fused_linear_gated_residual(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView weight_q,
    tvm::ffi::TensorView weight_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> bias,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView residual_gate,
    int64_t group_size,
    int64_t prologue) {
  using namespace convrot_fp8_gemm;
  const convrot_fp8::Prologue kind = convrot_fp8::checked_gated_prologue(prologue);
  SymbolicSize M{"M"}, K{"K"}, N{"N"}, S{"row_stride"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  convrot_fp8::verify_gated_activation(gate, up, M, K, S, device, group_size);
  verify_fused_weight_and_out(out, weight_q, weight_scale, bias, M, N, K, device);
  const ResidualOperands res =
      verify_residual(out, residual, residual_gate, M, N, K.unwrap(), bias.has_value(), kTileAuto, device);
  if (M.unwrap() == 0) return;
  rotate_then_gemm(
      out,
      gate,
      &up,
      S.unwrap(),
      weight_q,
      weight_scale,
      bias,
      M.unwrap(),
      N.unwrap(),
      K.unwrap(),
      device.unwrap(),
      group_size,
      kind,
      res);
}

}  // namespace sglang
