#pragma once

#include <sgl_kernel/runtime.cuh>

#include "hicache.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

constexpr int kBlockSize = 1024;

constexpr int kBytesPerThreadPerStep = 16;
constexpr int kBytesPerBlockPerStep = kBlockSize * kBytesPerThreadPerStep;
// Use 32 KiB units for both directions on gfx1250. The host grid and
// the device work loop must agree on the unit size.
#ifdef SGLANG_MAMBA_GFX1250
constexpr int kStepsPerUnit = 2;
#else
// Load only: each thread keeps 4 independent 16 B host reads in flight, so one CTA round copies a 64 KiB work unit.
// Units go round-robin over the CTAs, so a few large items still use the whole quota.
constexpr int kStepsPerUnit = 4;
#endif
constexpr int64_t kUnitBytes = kStepsPerUnit * kBytesPerBlockPerStep;

struct MambaTransferParams {
  const char* __restrict__ src_base;
  char* __restrict__ dst_base;

  const uintptr_t* __restrict__ layer_ptrs;
  const int64_t* __restrict__ src_indices;
  const int64_t* __restrict__ dst_indices;
  int64_t item_size;
  int64_t src_layout_dim;
  int64_t dst_layout_dim;
  int64_t layer_id;
  int64_t num_items;
  int64_t num_layers;
  int64_t units_per_item;
};

// Copies one work unit of `len` bytes (a multiple of 16, at most kUnitBytes).
SGL_DEVICE void copy_unit(const char* src, char* dst, const int64_t len) {
  const int64_t base = static_cast<int64_t>(threadIdx.x) * kBytesPerThreadPerStep;
  uint4 v[kStepsPerUnit];
#pragma unroll
  for (int k = 0; k < kStepsPerUnit; ++k) {
    const int64_t off = base + k * kBytesPerBlockPerStep;
    if (off < len) v[k] = device::details::load_nc(reinterpret_cast<const uint4*>(src + off));
  }
#pragma unroll
  for (int k = 0; k < kStepsPerUnit; ++k) {
    const int64_t off = base + k * kBytesPerBlockPerStep;
    if (off < len) device::details::store_nc(reinterpret_cast<uint4*>(dst + off), v[k]);
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_kernel(const __grid_constant__ MambaTransferParams params) {
  const int64_t total_units = params.num_items * params.units_per_item;

  for (int64_t unit = static_cast<int64_t>(blockIdx.x); unit < total_units; unit += gridDim.x) {
    const int64_t item_id = unit / params.units_per_item;
    const int64_t offset = (unit - item_id * params.units_per_item) * kUnitBytes;

    const char* src = params.src_base + params.src_indices[item_id] * params.src_layout_dim +
                      params.layer_id * params.item_size + offset;
    char* dst = params.dst_base + params.dst_indices[item_id] * params.item_size + offset;
    copy_unit(src, dst, min(kUnitBytes, params.item_size - offset));
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_kernel(const __grid_constant__ MambaTransferParams params) {
  const int64_t total_work = params.num_items * params.num_layers * params.units_per_item;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t item_layer = work_id / params.units_per_item;
    const int64_t layer_id = item_layer % params.num_layers;
    const int64_t item_id = item_layer / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = reinterpret_cast<const char*>(params.layer_ptrs[layer_id]) + src_page * params.item_size;

    char* dst = params.dst_base + dst_page * params.dst_layout_dim + layer_id * params.item_size;

#ifdef SGLANG_MAMBA_GFX1250
    const int64_t offset = (work_id % params.units_per_item) * kUnitBytes;
    copy_unit(src + offset, dst + offset, min(kUnitBytes, params.item_size - offset));
#else
    const int64_t base = static_cast<int64_t>(threadIdx.x) * kBytesPerThreadPerStep;
    if (base < params.item_size) {
      uint4 v_cur = device::details::load_nc(reinterpret_cast<const uint4*>(src + base));
      int64_t off;
      for (off = base + kBytesPerBlockPerStep; off < params.item_size; off += kBytesPerBlockPerStep) {
        uint4 v_next = device::details::load_nc(reinterpret_cast<const uint4*>(src + off));
        device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
        v_cur = v_next;
      }
      device::details::store_nc(reinterpret_cast<uint4*>(dst + off - kBytesPerBlockPerStep), v_cur);
    }
#endif
  }
}

struct TransferMambaKernel {
  // Load: page_first -> layer_first (single layer at a time)
  static void run_pf_lf(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t layer_id,
      const int64_t item_size,
      const int64_t src_layout_dim,
      const int64_t block_quota) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    RuntimeCheck(block_quota > 0, "transfer_mamba: block_quota must be positive");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t units_per_item = (item_size + kUnitBytes - 1) / kUnitBytes;
    dim3 grid(static_cast<unsigned>(std::min(block_quota, num_items * units_per_item)));

    const auto params = MambaTransferParams{
        .src_base = static_cast<const char*>(runtime::get_device_accessible_ptr(src)),
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = nullptr,
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = src_layout_dim,
        .dst_layout_dim = 0,
        .layer_id = layer_id,
        .num_items = num_items,
        .num_layers = 1,
        .units_per_item = units_per_item,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_load_kernel, params);
  }

  // Backup: layer_first -> page_first (all layers at once)
  static void run_lf_pf(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_indices,
      const tvm::ffi::TensorView dst_indices,
      const int64_t item_size,
      const int64_t dst_layout_dim,
      const int64_t num_layers,
      const int64_t block_quota) {
    using namespace host;

    auto L = SymbolicSize{"num_indices"};
    auto device_ = SymbolicDevice{};

    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_indices)
        .verify(dst_indices);
    // src_ptrs is a 1D tensor of device pointers (uint64) on CUDA
    TensorMatcher({static_cast<int64_t>(num_layers)})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .verify(src_ptrs);

    RuntimeCheck(item_size > 0, "transfer_mamba: item_size must be positive");
    RuntimeCheck(item_size % 16 == 0, "transfer_mamba: item_size must be 16-byte aligned (uint4)");
    RuntimeCheck(num_layers > 0, "transfer_mamba: num_layers must be positive");
    RuntimeCheck(block_quota > 0, "transfer_mamba: block_quota must be positive");
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
#ifdef SGLANG_MAMBA_GFX1250
    const int64_t units_per_item = (item_size + kUnitBytes - 1) / kUnitBytes;
#else
    constexpr int64_t units_per_item = 1;
#endif
    const int64_t total_work = num_items * num_layers * units_per_item;
    const int grid_x = static_cast<int>(std::min(block_quota, total_work));
    dim3 grid(grid_x);

    const auto params = MambaTransferParams{
        .src_base = nullptr,
        .dst_base = static_cast<char*>(runtime::get_device_accessible_ptr(dst)),
        .layer_ptrs = static_cast<const uintptr_t*>(src_ptrs.data_ptr()),
        .src_indices = static_cast<const int64_t*>(src_indices.data_ptr()),
        .dst_indices = static_cast<const int64_t*>(dst_indices.data_ptr()),
        .item_size = item_size,
        .src_layout_dim = 0,
        .dst_layout_dim = dst_layout_dim,
        .layer_id = 0,
        .num_items = num_items,
        .num_layers = num_layers,
        .units_per_item = units_per_item,
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_backup_kernel, params);
  }
};

}  // namespace sglang
