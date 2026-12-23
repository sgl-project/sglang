#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <tvm/ffi/container/array.h>

namespace sglang {
namespace device::dflash_fa2 {

struct Params : flashinfer::BatchPrefillPagedParams<bf16_t, bf16_t, bf16_t, int32_t> {
  // FlashInfer 0.7.7's generated FA2 PagedParams carries a double. The
  // log2(e) multiply happens before rounding to float in DefaultAttention.
  double sm_scale;
};

template <bool Window>
using Traits = flashinfer::KernelTraits<
    flashinfer::MaskMode::kCausal,
    64,
    1,
    2,
    8,
    8,
    4,
    1,
    flashinfer::PosEncodingMode::kNone,
    bf16_t,
    bf16_t,
    bf16_t,
    float,
    int32_t,
    flashinfer::DefaultAttention<false, Window, false, false>,
    true,
    false>;

template <bool Window>
__global__ __launch_bounds__(128) void split_gqa(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  using Storage = typename Traits<Window>::SharedStoragePaged;
  auto& storage = *reinterpret_cast<Storage*>(smem);
  auto p = params;
  // Physical KV head x/2 is shared by two groups of eight query heads. Zero
  // only the head stride, keeping the physical page stride and page table.
  const auto head_offset = (blockIdx.x / 2) * 128;
  p.paged_kv.k_data += head_offset;
  p.paged_kv.v_data += head_offset;
  p.paged_kv.stride_h = p.paged_kv.v_stride_h = 0;
  flashinfer::BatchPrefillWithPagedKVCacheDevice<Traits<Window>, true>(
      p, storage, threadIdx, blockIdx.y, blockIdx.x, gridDim.x);
}

}  // namespace device::dflash_fa2

void dflash_fa2_split_gqa(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView qo,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView pages,
    tvm::ffi::TensorView last,
    tvm::ffi::TensorView int_workspace,
    tvm::ffi::TensorView float_workspace,
    tvm::ffi::Array<int64_t> plan_vec,
    double scale,
    int64_t window) {
  using namespace host;
  using namespace device::dflash_fa2;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{"rows"};
  auto slots = SymbolicSize{"slots"};
  auto stride = SymbolicSize{"page stride"};
  TensorMatcher({rows, 32, 128}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(q).verify(out);
  TensorMatcher({slots, 2, 128})
      .with_strides({stride, 128, 1})
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(k)
      .verify(v);
  CHECK_HOST(stride.unwrap() >= 256 && stride.unwrap() % 8 == 0);
  CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= 128 && rows.unwrap() % 16 == 0);
  const auto bs = rows.unwrap() / 16;
  TensorMatcher({bs + 1}).with_dtype<int32_t>().with_device(dev).verify(qo).verify(kv);
  TensorMatcher({bs}).with_dtype<int32_t>().with_device(dev).verify(last);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(dev).verify(pages);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(int_workspace);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(16).verify(float_workspace);
  CHECK_HOST(window == -1 || window == 2047);

  flashinfer::PrefillPlanInfo plan;
  plan.FromVector(std::vector<int64_t>(plan_vec.begin(), plan_vec.end()));
  CHECK_HOST(plan.enable_cuda_graph && plan.split_kv && plan.cta_tile_q == 128 && plan.total_num_rows == rows.unwrap());
  const auto buffer = [&](tvm::ffi::TensorView tensor, int64_t offset, int64_t bytes) {
    CHECK_HOST(offset >= 0 && offset <= tensor.size(0) - bytes);
    return static_cast<uint8_t*>(tensor.data_ptr()) + offset;
  };
  const auto ints = [&](int64_t offset, int64_t count) {
    return reinterpret_cast<int32_t*>(buffer(int_workspace, offset, 4 * count));
  };
  const auto grid = plan.padded_batch_size;
  CHECK_HOST(grid > 0 && grid <= 2048);
  Params p{};
  p.q = static_cast<bf16_t*>(q.data_ptr());
  p.paged_kv = flashinfer::paged_kv_t<bf16_t, int32_t>(
      2,
      1,
      128,
      bs,
      flashinfer::QKVLayout::kNHD,
      static_cast<bf16_t*>(k.data_ptr()),
      static_cast<bf16_t*>(v.data_ptr()),
      static_cast<int32_t*>(pages.data_ptr()),
      static_cast<int32_t*>(kv.data_ptr()),
      static_cast<int32_t*>(last.data_ptr()));
  p.paged_kv.stride_page = p.paged_kv.v_stride_page = stride.unwrap();
  p.q_indptr = static_cast<int32_t*>(qo.data_ptr());
  p.group_size = flashinfer::uint_fastdiv(8);
  p.num_qo_heads = 32;
  p.q_stride_n = 32 * 128;
  p.q_stride_h = 128;
  p.window_left = window;
  p.sm_scale = scale;
  p.padded_batch_size = grid;
  p.max_total_num_rows = rows.unwrap();
  p.request_indices = ints(plan.request_indices_offset, grid);
  p.qo_tile_indices = ints(plan.qo_tile_indices_offset, grid);
  p.kv_tile_indices = ints(plan.kv_tile_indices_offset, grid);
  p.o_indptr = ints(plan.o_indptr_offset, bs + 1);
  p.kv_chunk_size_ptr = ints(plan.kv_chunk_size_ptr_offset, 1);
  p.block_valid_mask = reinterpret_cast<bool*>(buffer(int_workspace, plan.block_valid_mask_offset, grid));
  p.total_num_rows = reinterpret_cast<uint32_t*>(ints(plan.total_num_rows_offset, 1));
  p.partition_kv = true;
  p.merge_indptr = ints(plan.merge_indptr_offset, rows.unwrap() + 1);
  // Both 128 / 16 and 64 / 8 give eight query rows per original
  // plan tile. Each split therefore uses the same partial row and LSE.
  p.o = reinterpret_cast<bf16_t*>(buffer(float_workspace, plan.v_offset, grid * 8 * 32 * 128 * sizeof(bf16_t)));
  p.lse = reinterpret_cast<float*>(buffer(float_workspace, plan.s_offset, grid * 8 * 32 * sizeof(float)));
  const auto stream = LaunchKernel::resolve_device(dev.unwrap());
  const auto launch = [&]<bool Window>() {
    constexpr auto kSmem = sizeof(typename Traits<Window>::SharedStoragePaged);
    // Keep all heads of each valid tile adjacent. The graph pads its
    // tile count to the full split budget, even for a single request.
    LaunchKernel(dim3(4, grid, 1), dim3(32, 4, 1), stream, kSmem)(split_gqa<Window>, p);
  };
  if (window == -1) {
    launch.template operator()<false>();
  } else {
    launch.template operator()<true>();
  }
  CHECK_CUDA(
      flashinfer::VariableLengthMergeStates(
          p.o,
          p.lse,
          p.merge_indptr,
          static_cast<bf16_t*>(out.data_ptr()),
          nullptr,
          p.max_total_num_rows,
          p.total_num_rows,
          32,
          128,
          false,
          stream));
}

}  // namespace sglang
