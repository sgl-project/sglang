// Single-launch bit-exact GLM LoopLM SWA current-bank window builder:
// Replaces the 14-kernel PyTorch sequence in `_current_bank_window`
// (valid_query_rows + _padded_positions + _padded_rows + repeat_interleave +
//  build_window_slots + translate_loc_from_full_to_swa + dtype cast + lengths)
// with one PDL-enabled kernel launch.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace glm_loop_swa_window {

inline constexpr uint32_t kThreads = 128;

SGL_DEVICE int64_t read_int(const void* ptr, const int64_t idx, const bool is_i64) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[idx];
  }
  return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

template <bool kOutIs64, bool kHasSwaMap, bool kLeadingInRange, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) glm_loop_swa_window_kernel(
    const int32_t* __restrict__ req_to_token,
    const int64_t req_to_token_s0,
    const int64_t max_position,
    const void* __restrict__ req_pool_indices,
    const int64_t num_req_rows,
    const bool req_is_i64,
    const int32_t tokens_per_req,
    const void* __restrict__ positions,
    const int64_t num_positions,
    const bool pos_is_i64,
    const void* __restrict__ out_cache_loc,
    const int64_t num_out_locs,
    const bool loc_is_i64,
    const void* __restrict__ full_to_swa_map,
    const int64_t swa_map_len,
    const bool swa_map_is_i64,
    void* __restrict__ slots_out,
    bool* __restrict__ valid_rows_out,
    int32_t* __restrict__ lengths_out,
    const int32_t window) {
  device::PDLWaitPrimary<kUsePDL>();

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const bool valid = (row < num_out_locs) && (read_int(out_cache_loc, row, loc_is_i64) != 0);
  const int64_t pos = (row < num_positions) ? read_int(positions, row, pos_is_i64) : 0;

  int64_t req_row = 0;
  if (valid) {
    const int64_t ridx = row / static_cast<int64_t>(tokens_per_req);
    req_row = (ridx < num_req_rows) ? read_int(req_pool_indices, ridx, req_is_i64) : 0;
  }

  if (threadIdx.x == 0) {
    valid_rows_out[row] = valid;
    if (valid) {
      int64_t len = pos + 1;
      if (len > static_cast<int64_t>(window)) {
        len = static_cast<int64_t>(window);
      }
      lengths_out[row] = static_cast<int32_t>(len);
    } else {
      lengths_out[row] = 1;
    }
  }

  for (int32_t col = static_cast<int32_t>(threadIdx.x); col < window; col += static_cast<int32_t>(kThreads)) {
    int64_t slot;
    if (!valid) {
      slot = 0;
    } else {
      const int64_t offset =
          kLeadingInRange ? -static_cast<int64_t>(col) : (static_cast<int64_t>(col) - static_cast<int64_t>(window - 1));
      const int64_t logical = pos + offset;
      if (logical < 0 || logical > max_position) {
        slot = -1;
      } else {
        slot = static_cast<int64_t>(req_to_token[req_row * req_to_token_s0 + logical]);
      }
    }
    if constexpr (kHasSwaMap) {
      // Match PyTorch indexing `full_to_swa_index_mapping[slots]` including negative sentinels (e.g. -1).
      const int64_t map_idx = (slot < 0) ? (swa_map_len + slot) : slot;
      slot = read_int(full_to_swa_map, map_idx, swa_map_is_i64);
    }
    const int64_t out_idx = row * static_cast<int64_t>(window) + static_cast<int64_t>(col);
    if constexpr (kOutIs64) {
      static_cast<int64_t*>(slots_out)[out_idx] = slot;
    } else {
      static_cast<int32_t*>(slots_out)[out_idx] = static_cast<int32_t>(slot);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace glm_loop_swa_window

template <bool kOutIs64, bool kHasSwaMap, bool kLeadingInRange, bool kUsePDL>
struct GlmLoopSwaWindow {
  static void
  run(const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView req_pool_indices,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView out_cache_loc,
      const tvm::ffi::Optional<tvm::ffi::TensorView> full_to_swa_map,
      const tvm::ffi::TensorView slots_out,
      const tvm::ffi::TensorView valid_rows_out,
      const tvm::ffi::TensorView lengths_out,
      const int32_t tokens_per_req) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto NReq = SymbolicSize{"NReq"};
    auto MaxPos = SymbolicSize{"MaxPos"};
    auto rtt_s0 = SymbolicSize{"rtt_s0"};
    auto NumRows = SymbolicSize{"NumRows"};
    auto Window = SymbolicSize{"Window"};

    TensorMatcher({NReq, MaxPos})
        .with_strides({rtt_s0, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(req_to_token);
    if constexpr (kOutIs64) {
      TensorMatcher({NumRows, Window}).with_dtype<int64_t>().with_device(device).verify(slots_out);
    } else {
      TensorMatcher({NumRows, Window}).with_dtype<int32_t>().with_device(device).verify(slots_out);
    }
    TensorMatcher({NumRows}).with_dtype<uint8_t>().with_device(device).verify(valid_rows_out);
    TensorMatcher({NumRows}).with_dtype<int32_t>().with_device(device).verify(lengths_out);

    const int64_t num_rows = NumRows.unwrap();
    const int64_t window = Window.unwrap();
    if (num_rows == 0 || window == 0) {
      return;
    }
    CHECK_HOST(tokens_per_req >= 1) << "tokens_per_req must be >= 1, got " << tokens_per_req;
    CHECK_HOST(req_pool_indices.ndim() == 1 && req_pool_indices.is_contiguous())
        << "req_pool_indices must be 1D contiguous";
    CHECK_HOST(positions.ndim() == 1 && positions.is_contiguous()) << "positions must be 1D contiguous";
    CHECK_HOST(out_cache_loc.ndim() == 1 && out_cache_loc.is_contiguous()) << "out_cache_loc must be 1D contiguous";

    auto is_i64_dtype = [](const tvm::ffi::TensorView& t, const char* name) -> bool {
      const auto dt = t.dtype();
      CHECK_HOST(dt.code == kDLInt && (dt.bits == 32 || dt.bits == 64)) << name << " must be int32 or int64";
      return dt.bits == 64;
    };

    const bool req_is_i64 = is_i64_dtype(req_pool_indices, "req_pool_indices");
    const bool pos_is_i64 = is_i64_dtype(positions, "positions");
    const bool loc_is_i64 = is_i64_dtype(out_cache_loc, "out_cache_loc");

    const void* swa_ptr = nullptr;
    int64_t swa_len = 0;
    bool swa_is_i64 = false;
    if constexpr (kHasSwaMap) {
      CHECK_HOST(full_to_swa_map.has_value()) << "full_to_swa_map required when kHasSwaMap=true";
      const auto& m = full_to_swa_map.value();
      CHECK_HOST(m.ndim() == 1 && m.is_contiguous()) << "full_to_swa_map must be 1D contiguous";
      swa_is_i64 = is_i64_dtype(m, "full_to_swa_map");
      swa_ptr = m.data_ptr();
      swa_len = m.size(0);
    }

    host::LaunchKernel(static_cast<uint32_t>(num_rows), glm_loop_swa_window::kThreads, req_to_token.device())
        .enable_pdl(kUsePDL)(
            glm_loop_swa_window::glm_loop_swa_window_kernel<kOutIs64, kHasSwaMap, kLeadingInRange, kUsePDL>,
            static_cast<const int32_t*>(req_to_token.data_ptr()),
            req_to_token.stride(0),
            MaxPos.unwrap() - 1,
            req_pool_indices.data_ptr(),
            req_pool_indices.size(0),
            req_is_i64,
            tokens_per_req,
            positions.data_ptr(),
            positions.size(0),
            pos_is_i64,
            out_cache_loc.data_ptr(),
            out_cache_loc.size(0),
            loc_is_i64,
            swa_ptr,
            swa_len,
            swa_is_i64,
            slots_out.data_ptr(),
            static_cast<bool*>(valid_rows_out.data_ptr()),
            static_cast<int32_t*>(lengths_out.data_ptr()),
            static_cast<int32_t>(window));
  }
};

}  // namespace sglang
