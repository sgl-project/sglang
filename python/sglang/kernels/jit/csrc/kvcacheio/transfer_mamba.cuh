#pragma once

#include <sgl_kernel/runtime.cuh>

#include "hicache.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

constexpr int kBlockSize = 1024;
constexpr int kBlockQuotaBackup = 2;
constexpr int kBlockQuotaLoad = 2;

constexpr int kBytesPerThreadPerStep = 16;
constexpr int kBytesPerBlockPerStep = kBlockSize * kBytesPerThreadPerStep;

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
};

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_load_kernel(const __grid_constant__ MambaTransferParams params) {
  const int tid = threadIdx.x;

  for (int64_t item_id = static_cast<int64_t>(blockIdx.x); item_id < params.num_items; item_id += gridDim.x) {
    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = params.src_base + src_page * params.src_layout_dim + params.layer_id * params.item_size;

    char* dst = params.dst_base + dst_page * params.item_size;

    const int64_t base = static_cast<int64_t>(tid) * kBytesPerThreadPerStep;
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
  }
}

__global__
__launch_bounds__(kBlockSize, 1) void transfer_mamba_backup_kernel(const __grid_constant__ MambaTransferParams params) {
  const int tid = threadIdx.x;
  const int64_t total_work = params.num_items * params.num_layers;

  for (int64_t work_id = static_cast<int64_t>(blockIdx.x); work_id < total_work; work_id += gridDim.x) {
    const int64_t layer_id = work_id % params.num_layers;
    const int64_t item_id = work_id / params.num_layers;

    const int64_t src_page = params.src_indices[item_id];
    const int64_t dst_page = params.dst_indices[item_id];

    const char* src = reinterpret_cast<const char*>(params.layer_ptrs[layer_id]) + src_page * params.item_size;

    char* dst = params.dst_base + dst_page * params.dst_layout_dim + layer_id * params.item_size;

    const int64_t base = static_cast<int64_t>(tid) * kBytesPerThreadPerStep;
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
  }
}

// One logical group of 32 lanes owns at most 4 * 32 * 16 = 2048 B.
// The host splits at every discontinuity and resolves the physical device
// base, slot stride and host offset once at allocation time.
constexpr int kTileThreads = 256;
constexpr int kTileLanes = device::kCopyGroupThreads;
// Six 256-thread CTAs saturate scattered transfers on SM90 without
// reserving a full 1024-thread block on each participating SM.
constexpr int64_t kTileBlockQuota = 6;
constexpr int kTileFields = 4;
constexpr int kTileUnroll = 4;

struct MambaTileParams {
  const uint64_t* __restrict__ tiles;
  char* __restrict__ host_base;
  const int64_t* __restrict__ host_indices;
  const int64_t* __restrict__ device_indices;
  int64_t host_stride;
  int64_t num_items;
  int64_t num_tiles;
};

template <bool kToHost>
__global__
__launch_bounds__(kTileThreads, 1) void transfer_mamba_tiles_kernel(const __grid_constant__ MambaTileParams params) {
  constexpr int kGroups = kTileThreads / kTileLanes;
  constexpr int kVecs = kTileLanes * kTileUnroll;
  const int lane = threadIdx.x % kTileLanes;
  const int64_t step = static_cast<int64_t>(gridDim.x) * kGroups;
  int64_t tile = static_cast<int64_t>(blockIdx.x) * kGroups + threadIdx.x / kTileLanes;

  // Carry the remainder into the next item. No variable division, including
  // when a small layer contains fewer tiles than the grid has groups.
  for (int64_t item = 0; item < params.num_items; ++item, tile -= params.num_tiles) {
    for (; tile < params.num_tiles; tile += step) {
      const uint64_t* row = params.tiles + tile * kTileFields;
      char* dev = reinterpret_cast<char*>(row[0]) + params.device_indices[item] * row[1];
      char* host = params.host_base + params.host_indices[item] * params.host_stride + row[2];
      const auto* src = reinterpret_cast<const uint4*>(kToHost ? dev : host);
      auto* dst = reinterpret_cast<uint4*>(kToHost ? host : dev);
      const int count = static_cast<int>(row[3]);
      if (count == kVecs) {
        // Issue independent loads before consuming any of the results.
        uint4 v[kTileUnroll];
#pragma unroll
        for (int j = 0; j < kTileUnroll; ++j) {
          v[j] = device::details::load_nc(src + lane + j * kTileLanes);
        }
#pragma unroll
        for (int j = 0; j < kTileUnroll; ++j) {
          device::details::store_nc(dst + lane + j * kTileLanes, v[j]);
        }
      } else {
        // Conv runs and group tails need only 16-byte alignment.
        for (int j = lane; j < count; j += kTileLanes) {
          device::details::store_nc(dst + j, device::details::load_nc(src + j));
        }
      }
    }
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
      const int64_t src_layout_dim) {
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
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaLoad), num_items));
    dim3 grid(grid_x);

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
      const int64_t num_layers) {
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
    const auto num_items = L.unwrap();
    if (num_items == 0) return;

    const auto device = device_.unwrap();
    const int64_t total_work = num_items * num_layers;
    const int grid_x = static_cast<int>(std::min(static_cast<int64_t>(kBlockQuotaBackup), total_work));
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
    };

    LaunchKernel(grid, kBlockSize, device)(transfer_mamba_backup_kernel, params);
  }

  static void run_tiles(
      const tvm::ffi::TensorView tiles,
      const tvm::ffi::TensorView host_buffer,
      const tvm::ffi::TensorView host_indices,
      const tvm::ffi::TensorView device_indices,
      const int64_t host_stride,
      const int64_t to_host) {
    using namespace host;
    auto L = SymbolicSize{"num_indices"};
    auto T = SymbolicSize{"num_tiles"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({L})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(host_indices)
        .verify(device_indices);
    TensorMatcher({T, kTileFields})  //
        .with_dtype<uint64_t>()
        .with_device<kDLGPU>(device_)
        .with_strides({kTileFields, 1})
        .verify(tiles);
    CHECK_HOST(host_stride > 0 && host_stride % 16 == 0) << "transfer_mamba: invalid host stride";
    const int64_t num_items = L.unwrap();
    const int64_t num_tiles = T.unwrap();
    if (num_items == 0 || num_tiles == 0) return;
    constexpr int kGroups = kTileThreads / kTileLanes;
    const int grid_x = static_cast<int>(std::min(kTileBlockQuota, (num_items * num_tiles + kGroups - 1) / kGroups));
    const auto params = MambaTileParams{
        .tiles = static_cast<const uint64_t*>(tiles.data_ptr()),
        .host_base = static_cast<char*>(runtime::get_device_accessible_ptr(host_buffer)),
        .host_indices = static_cast<const int64_t*>(host_indices.data_ptr()),
        .device_indices = static_cast<const int64_t*>(device_indices.data_ptr()),
        .host_stride = host_stride,
        .num_items = num_items,
        .num_tiles = num_tiles,
    };
    const auto kernel = to_host ? transfer_mamba_tiles_kernel<true> : transfer_mamba_tiles_kernel<false>;
    LaunchKernel(dim3(grid_x), kTileThreads, device_.unwrap())(kernel, params);
  }
};

}  // namespace sglang
