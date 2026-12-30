#pragma once

#include "../deepseek_v4/topk_v2.cuh"
#include "dsa_topk_bf16_impl.cuh"

namespace sglang {

inline namespace SGL_TOPK_MODE_NAMESPACE {

using BF16Register1 = impl::TopKBF16Register<1>;
using BF16Register2 = impl::TopKBF16Register<2>;
using BF16Register4 = impl::TopKBF16Register<4>;
using BF16Streaming = impl::TopKBF16Streaming;

struct TopKCandidatesBF16Params {
  const bf16_t* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;  // null => every window starts at 0
  int32_t* __restrict__ candidates;        // [rows, topk, 2]
  int64_t score_stride;
  uint32_t topk;
  int32_t dcp_size;
  int32_t dcp_rank;
};

template <bool kPDL, int kLevel>
TOPK_KERNEL void topk_candidates_bf16_kernel(const __grid_constant__ TopKCandidatesBF16Params params) {
  device::enable_smem_spilling();
  __shared__ impl::TopKBF16Base::Smem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];

  const auto bx = blockIdx.x;
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto row_start = params.row_starts == nullptr ? 0u : static_cast<uint32_t>(params.row_starts[bx]);
  const auto topk = params.topk;
  const auto out = reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(topk);
  const auto* row = params.scores + bx * params.score_stride + row_start;
  const auto emit = [&](uint32_t tx, int32_t idx) {
    out[tx] = idx >= 0
                  ? make_int2(__float_as_int(device::cast<float>(row[idx])), idx * params.dcp_size + params.dcp_rank)
                  : make_int2(0, -1);
  };

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    device::PDLTriggerSecondary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, tx < seq_len ? static_cast<int32_t>(tx) : -1); });
    return;
  }

  const auto problem = TopKProblem{
      .in = nullptr,
      .out = s_topk_indices,
      .topk = topk,
      .seq_len = seq_len,
  };
  if constexpr (kLevel == 0) {
    BF16Register1::forward<kPDL>(row, problem, &smem);
  } else if constexpr (kLevel == 1) {
    BF16Register2::forward<kPDL>(row, problem, &smem);
  } else if constexpr (kLevel == 2) {
    BF16Register4::forward<kPDL>(row, problem, &smem);
  } else {
    if (seq_len <= BF16Register2::kMaxSeqLen) {
      BF16Register2::forward<kPDL>(row, problem, &smem);
    } else {
      BF16Streaming::forward<kPDL>(row, problem, &smem);
    }
  }
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, s_topk_indices[tx]); });
}

template <bool kUsePDL>
struct SailTopKBF16Kernel {
  static void transform_candidates(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView candidates,
      const int64_t dcp_size,
      const int64_t dcp_rank,
      const int64_t cluster_size,
      const int64_t cluster_floor) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K, 2})  // candidates
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(candidates);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(
        dcp_size >= 1 && dcp_rank >= 0 && dcp_rank < dcp_size, "invalid dcp_size/dcp_rank: ", dcp_size, ", ", dcp_rank);
    static_cast<void>(cluster_size);
    static_cast<void>(cluster_floor);

    const auto params = TopKCandidatesBF16Params{
        .scores = static_cast<const bf16_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .candidates = static_cast<int32_t*>(candidates.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
        .dcp_size = static_cast<int32_t>(dcp_size),
        .dcp_rank = static_cast<int32_t>(dcp_rank),
    };
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    const auto launch_bf16 = [&]<int kLevel>() {
      LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
          .config({.use_pdl = kUsePDL})
          .launch(topk_candidates_bf16_kernel<kUsePDL, kLevel>, params);
    };
    if (max_seq_len <= BF16Register1::kMaxSeqLen) {
      launch_bf16.template operator()<0>();
    } else if (max_seq_len <= BF16Register2::kMaxSeqLen) {
      launch_bf16.template operator()<1>();
    } else if (max_seq_len <= BF16Register4::kMaxSeqLen) {
      launch_bf16.template operator()<2>();
    } else {
      launch_bf16.template operator()<3>();
    }
  }
};

}  // namespace SGL_TOPK_MODE_NAMESPACE

}  // namespace sglang
