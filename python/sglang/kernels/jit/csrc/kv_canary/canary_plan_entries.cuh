#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/runtime.cuh>  // For host::runtime::get_sm_count
#include <sgl_kernel/utils.cuh>    // For LaunchKernel, SGL_DEVICE

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_offsets.cuh"
#include "consts.cuh"
#include <cstdint>

namespace sglang {

using canary::kTokenToKvSlotPadding;
using canary::kUnboundRow;

struct PlanEntriesParams {
  // Inputs.
  const int64_t* __restrict__ req_pool_indices;               // [bs_padded] int64
  const int64_t* __restrict__ prefix_lens;                    // [bs_padded] int64
  const int32_t* __restrict__ req_to_token;                   // [max_reqs, max_seq_len] int32
  const int64_t* __restrict__ id_table;                       // [id_table_len] int64, nullptr when !HAS_ID_TABLE
  const int64_t* __restrict__ verify_offsets_scratch;         // [bs_padded + 1] int64 (cumulative prefix sum)
  const int32_t* __restrict__ verify_enable;                  // [1] int32 — 0 ⇒ skip scatter entirely
  const int32_t* __restrict__ req_to_verify_expected_tokens;  // [max_reqs, max_context_len] int32, may be nullptr
  const int64_t* __restrict__ req_to_verify_expected_tokens_valid_lens;  // [bs_padded] int64 per-req snapshot length;
                                                                         // nullptr iff pool is null
  const int64_t* __restrict__ write_offsets;  // [>= bs_padded + 1] int64, filled by the offsets kernel
  const int64_t* __restrict__ out_cache_loc;  // [num_tokens] int64 request-table ids of the new rows
  // Outputs.
  void* __restrict__ out_verify_slot_indices;           // [verify_capacity] int64
  int64_t* __restrict__ out_verify_expected_tokens;     // [verify_capacity] int64
  int64_t* __restrict__ out_verify_expected_positions;  // [verify_capacity] int64
  int64_t* __restrict__ out_verify_prev_slot_indices;   // [verify_capacity] int64
  int64_t* __restrict__ out_write_rows;                 // [>= num_tokens] int64
  // Sizes / strides.
  int32_t bs_padded;
  int64_t verify_capacity;  // out_verify_*[verify_capacity]; scatter is clamped to this length.
  int64_t num_tokens;       // out_cache_loc[num_tokens]; out_write_rows holds at least as many
  int64_t req_to_token_stride0;
  int64_t req_to_verify_expected_tokens_stride0;
  int64_t id_table_len;
  int64_t id_table_unit;                   // request-table ids per table entry: 1 for a window table, P for a page map
  int64_t num_label_rows;                  // the band's label rows; row 0 is the padding row
  int32_t kv_token_id_vs_position_offset;  // 0 for target pools; +1 for EAGLE draft.
  int32_t swa_window_size;
};

// The band's label row of a request-table id, table[id / unit] * unit + id % unit through the band's
// table, or kUnboundRow: an id outside the table (any id, for an empty one), a table entry <= 0 (the
// padding row: a window's evicted rows, a page map's sink) or a row outside [1, num_label_rows). An
// entry past (num_label_rows - 1) / unit is unbound before the multiply, which could wrap.
template <bool HAS_ID_TABLE>
SGL_DEVICE int64_t resolve_row(const PlanEntriesParams& p, int64_t id) {
  int64_t row = id;
  if constexpr (HAS_ID_TABLE) {
    if (id < 0 || id / p.id_table_unit >= p.id_table_len) {
      return kUnboundRow;
    }
    const int64_t entry = p.id_table[id / p.id_table_unit];
    if (entry <= 0 || entry > (p.num_label_rows - 1) / p.id_table_unit) {
      return kUnboundRow;
    }
    row = entry * p.id_table_unit + id % p.id_table_unit;
  }
  return row > 0 && row < p.num_label_rows ? row : kUnboundRow;
}

// Persistent grid; one thread = one verify entry, then one new row (with stride). HAS_ID_TABLE
// switches the id translation off for a band whose rows are the request table's ids.
// HAS_VERIFY_EXPECTED_TOKEN_POOL toggles the source-of-truth token gather; when off, every active entry
// writes the ``-1`` sentinel so the verify kernel skips the token-mismatch check.
//
// Every row is resolved here, before the forward, so the passes after it never read the request or
// window table: a required row that resolves to nothing becomes kUnboundRow, which the verify and
// write kernels report. Position 0 anchors its chain (-1); any other predecessor that resolves to
// nothing is skipped (0): the evicted row before a window, or a required row its own entry reports.
template <bool HAS_ID_TABLE, bool HAS_VERIFY_EXPECTED_TOKEN_POOL, bool COMPACT>
__global__ void plan_entries_persistent_kernel(const PlanEntriesParams __grid_constant__ params) {
  const int64_t tid_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const int64_t total_write = params.write_offsets[params.bs_padded];
  const int64_t num_write_rows = total_write < params.num_tokens ? total_write : params.num_tokens;
  for (int64_t i = tid_start; i < num_write_rows; i += stride) {
    params.out_write_rows[i] = resolve_row<HAS_ID_TABLE>(params, params.out_cache_loc[i]);
  }

  const int64_t total_verify = params.verify_offsets_scratch[params.bs_padded];
  if (total_verify <= 0) {
    return;
  }

  if (*params.verify_enable == 0) {
    return;
  }

  // Contract: offsets kernel clears verify_enable iff total_verify > verify_capacity, so reaching
  // here implies total_verify <= verify_capacity. Trap on contract break (cassert is NDEBUG-gated).
  if (total_verify > params.verify_capacity) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      printf(
          "kv-canary plan_entries: total_verify=%lld exceeds verify_capacity=%lld with "
          "verify_enable=1 (offsets/entries contract broken)\n",
          static_cast<long long>(total_verify),
          static_cast<long long>(params.verify_capacity));
    }
#ifndef USE_ROCM
    __trap();
#else
    __builtin_trap();  // HIP/clang device-side trap; __trap() is CUDA-only.
#endif
  }

  const int32_t swa_window = params.swa_window_size;
  const int64_t req_to_token_stride0 = params.req_to_token_stride0;

  for (int64_t tid = tid_start; tid < total_verify; tid += stride) {
    // 1) Find the owning req via binary search over verify_offsets.
    const int32_t req_id = find_req_id(params.verify_offsets_scratch, params.bs_padded, tid);
    const int64_t req_start = params.verify_offsets_scratch[req_id];
    const int64_t entry_idx = tid - req_start;

    // 2) Load per-req metadata. Padding rows have verify_count=0 in the offsets prefix-sum, so a tid in
    // the live range can never land on a padding req; no explicit padding-row check needed.
    const int64_t rp = params.req_pool_indices[req_id];
    const int64_t prefix_len = params.prefix_lens[req_id];
    const int64_t window_start = (swa_window > 0) ? (prefix_len - swa_window > 0 ? prefix_len - swa_window : 0) : 0;
    const int64_t out_position = window_start + entry_idx;

    // 3) Gather slot + prev_slot via req_to_token and resolve them to the band's label rows.
    const int64_t row_base = rp * req_to_token_stride0;
    const int32_t slot_raw = params.req_to_token[row_base + out_position];
    const int64_t out_slot = resolve_row<HAS_ID_TABLE>(params, static_cast<int64_t>(slot_raw));

    int64_t out_prev_slot = -1;
    if (out_position > 0 && (!COMPACT || entry_idx == 0)) {
      const int32_t prev_raw = params.req_to_token[row_base + out_position - 1];
      const int64_t prev_slot = resolve_row<HAS_ID_TABLE>(params, static_cast<int64_t>(prev_raw));
      out_prev_slot = prev_slot == kUnboundRow ? kTokenToKvSlotPadding : prev_slot;
    }

    if constexpr (COMPACT) {
      // Interior links are adjacent in this snapshot, even across page boundaries.
      static_cast<int32_t*>(params.out_verify_slot_indices)[tid] = static_cast<int32_t>(out_slot);
      if (entry_idx == 0) {
        params.out_verify_expected_positions[req_id] = window_start;
        params.out_verify_prev_slot_indices[req_id] = out_prev_slot;
      }
      continue;
    }

    int64_t out_expected_input_id = -1;
    if constexpr (HAS_VERIFY_EXPECTED_TOKEN_POOL) {
      const int64_t sot_pos = out_position + static_cast<int64_t>(params.kv_token_id_vs_position_offset);
      const int64_t valid_len = params.req_to_verify_expected_tokens_valid_lens[req_id];
      if (sot_pos >= 0 && sot_pos < valid_len) {
        const int32_t token =
            params.req_to_verify_expected_tokens[rp * params.req_to_verify_expected_tokens_stride0 + sot_pos];
        out_expected_input_id = static_cast<int64_t>(token);
      }
    }

    // 4) Scatter. out_idx == tid since verify_offsets[req_id] + entry_idx == tid by construction.
    static_cast<int64_t*>(params.out_verify_slot_indices)[tid] = out_slot;
    params.out_verify_expected_tokens[tid] = out_expected_input_id;
    params.out_verify_expected_positions[tid] = out_position;
    params.out_verify_prev_slot_indices[tid] = out_prev_slot;
  }
}

template <bool HAS_ID_TABLE, bool HAS_VERIFY_EXPECTED_TOKEN_POOL, bool COMPACT>
struct PlanEntriesKernel {
  static constexpr int kBlockSize = 128;
  static constexpr int kBlocksPerSm = 8;

  static auto get_num_sms(DLDevice device) {
    static const auto kNumSM = host::runtime::get_sm_count(device.device_id);
    return kNumSM;
  }

  static void
  run(const tvm::ffi::TensorView req_pool_indices,
      const tvm::ffi::TensorView prefix_lens,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::Optional<tvm::ffi::TensorView> id_table,
      const tvm::ffi::TensorView verify_offsets_scratch,
      const tvm::ffi::TensorView verify_enable,
      const tvm::ffi::Optional<tvm::ffi::TensorView> req_to_verify_expected_tokens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> req_to_verify_expected_tokens_valid_lens,
      const tvm::ffi::TensorView write_offsets,
      const tvm::ffi::TensorView out_cache_loc,
      const tvm::ffi::TensorView out_verify_slot_indices,
      const tvm::ffi::TensorView out_verify_expected_tokens,
      const tvm::ffi::TensorView out_verify_expected_positions,
      const tvm::ffi::TensorView out_verify_prev_slot_indices,
      const tvm::ffi::TensorView out_write_rows,
      int64_t id_table_unit,
      int64_t num_label_rows,
      int32_t kv_token_id_vs_position_offset,
      int32_t swa_window_size) {
    using namespace host;

    SymbolicSize Nbs = {"bs_padded"};
    SymbolicSize Nscratch = {"verify_offsets_scratch_len"};
    SymbolicSize Ncap = {"verify_capacity"};
    SymbolicSize Nmax_reqs = {"max_reqs"};
    SymbolicSize Nmax_seq_len = {"max_seq_len"};
    SymbolicSize Nlut = {"id_table_len"};
    SymbolicSize Nwrite_offsets = {"write_offsets_len"};
    SymbolicSize Ntokens = {"num_tokens"};
    SymbolicSize Nwrite_rows = {"write_row_capacity"};
    SymbolicSize Npool_rows = {"req_to_verify_expected_tokens_rows"};
    SymbolicSize Npool_cols = {"req_to_verify_expected_tokens_cols"};
    SymbolicDevice device_;
    device_.set_options<kDLGPU>();

    TensorMatcher({Nbs})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(req_pool_indices)
        .verify(prefix_lens);
    TensorMatcher({Nscratch})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(verify_offsets_scratch);
    TensorMatcher({1})  //
        .with_dtype<int32_t>()
        .with_device<kDLGPU>(device_)
        .verify(verify_enable);
    if constexpr (COMPACT) {
      static_assert(!HAS_VERIFY_EXPECTED_TOKEN_POOL);
      RuntimeCheck(num_label_rows - 1 <= INT32_MAX, "canary slot does not fit int32");
      TensorMatcher({Ncap}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(out_verify_slot_indices);
      TensorMatcher({Nbs})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(out_verify_expected_positions)
          .verify(out_verify_prev_slot_indices);
    } else {
      TensorMatcher({Ncap})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(out_verify_slot_indices)
          .verify(out_verify_expected_tokens)
          .verify(out_verify_expected_positions)
          .verify(out_verify_prev_slot_indices);
    }
    TensorMatcher({Nmax_reqs, Nmax_seq_len})  //
        .with_dtype<int32_t>()
        .with_device<kDLGPU>(device_)
        .verify(req_to_token);
    TensorMatcher({Nwrite_offsets})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(write_offsets);
    TensorMatcher({Ntokens})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(out_cache_loc);
    TensorMatcher({Nwrite_rows})  //
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(out_write_rows);
    RuntimeCheck(id_table.has_value() == HAS_ID_TABLE, "id_table presence does not match HAS_ID_TABLE specialization");
    RuntimeCheck(id_table_unit >= 1, "id_table_unit must be positive");
    RuntimeCheck(num_label_rows >= 1, "num_label_rows must be positive");
    RuntimeCheck(
        req_to_verify_expected_tokens.has_value() == HAS_VERIFY_EXPECTED_TOKEN_POOL,
        "req_to_verify_expected_tokens presence does not match HAS_VERIFY_EXPECTED_TOKEN_POOL specialization");
    if constexpr (HAS_VERIFY_EXPECTED_TOKEN_POOL) {
      RuntimeCheck(
          req_to_verify_expected_tokens_valid_lens.has_value(),
          "req_to_verify_expected_tokens_valid_lens must be set when req_to_verify_expected_tokens is set");
    }
    if constexpr (HAS_ID_TABLE) {
      TensorMatcher({Nlut})  //
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(id_table.value());
    }
    if constexpr (HAS_VERIFY_EXPECTED_TOKEN_POOL) {
      TensorMatcher({Npool_rows, Npool_cols})  //
          .with_dtype<int32_t>()
          .with_device<kDLGPU>(device_)
          .verify(req_to_verify_expected_tokens.value());
      TensorMatcher({Nbs})  //
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(req_to_verify_expected_tokens_valid_lens.value());
    }
    RuntimeCheck(Nscratch.unwrap() >= Nbs.unwrap() + 1, "verify_offsets_scratch length must be >= bs_padded + 1");
    RuntimeCheck(Nwrite_offsets.unwrap() >= Nbs.unwrap() + 1, "write_offsets length must be >= bs_padded + 1");
    RuntimeCheck(Nwrite_rows.unwrap() >= Ntokens.unwrap(), "out_write_rows must hold a row per token");

    const int64_t bs_padded = Nbs.unwrap();
    if (bs_padded <= 0) {
      return;
    }

    const int64_t* id_table_ptr = nullptr;
    int64_t id_table_len = 0;
    if constexpr (HAS_ID_TABLE) {
      id_table_ptr = static_cast<const int64_t*>(id_table.value().data_ptr());
      id_table_len = static_cast<int64_t>(Nlut.unwrap());
    }

    const int32_t* expected_token_ids_ptr = nullptr;
    int64_t expected_token_ids_stride0 = 0;
    const int64_t* req_to_verify_expected_tokens_valid_lens_ptr = nullptr;
    if constexpr (HAS_VERIFY_EXPECTED_TOKEN_POOL) {
      expected_token_ids_ptr = static_cast<const int32_t*>(req_to_verify_expected_tokens.value().data_ptr());
      expected_token_ids_stride0 = static_cast<int64_t>(Npool_cols.unwrap());
      req_to_verify_expected_tokens_valid_lens_ptr =
          static_cast<const int64_t*>(req_to_verify_expected_tokens_valid_lens.value().data_ptr());
    }

    const PlanEntriesParams params = PlanEntriesParams{
        .req_pool_indices = static_cast<const int64_t*>(req_pool_indices.data_ptr()),
        .prefix_lens = static_cast<const int64_t*>(prefix_lens.data_ptr()),
        .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
        .id_table = id_table_ptr,
        .verify_offsets_scratch = static_cast<const int64_t*>(verify_offsets_scratch.data_ptr()),
        .verify_enable = static_cast<const int32_t*>(verify_enable.data_ptr()),
        .req_to_verify_expected_tokens = expected_token_ids_ptr,
        .req_to_verify_expected_tokens_valid_lens = req_to_verify_expected_tokens_valid_lens_ptr,
        .write_offsets = static_cast<const int64_t*>(write_offsets.data_ptr()),
        .out_cache_loc = static_cast<const int64_t*>(out_cache_loc.data_ptr()),
        .out_verify_slot_indices = out_verify_slot_indices.data_ptr(),
        .out_verify_expected_tokens = static_cast<int64_t*>(out_verify_expected_tokens.data_ptr()),
        .out_verify_expected_positions = static_cast<int64_t*>(out_verify_expected_positions.data_ptr()),
        .out_verify_prev_slot_indices = static_cast<int64_t*>(out_verify_prev_slot_indices.data_ptr()),
        .out_write_rows = static_cast<int64_t*>(out_write_rows.data_ptr()),
        .bs_padded = static_cast<int32_t>(bs_padded),
        .verify_capacity = static_cast<int64_t>(Ncap.unwrap()),
        .num_tokens = static_cast<int64_t>(Ntokens.unwrap()),
        .req_to_token_stride0 = static_cast<int64_t>(Nmax_seq_len.unwrap()),
        .req_to_verify_expected_tokens_stride0 = expected_token_ids_stride0,
        .id_table_len = id_table_len,
        .id_table_unit = id_table_unit,
        .num_label_rows = num_label_rows,
        .kv_token_id_vs_position_offset = kv_token_id_vs_position_offset,
        .swa_window_size = swa_window_size,
    };

    const DLDevice device = device_.unwrap();
    const int num_sms = get_num_sms(device);
    const int num_blocks = num_sms * kBlocksPerSm;

    const dim3 grid(num_blocks);
    const dim3 block(kBlockSize);

    LaunchKernel(grid, block, device)(
        plan_entries_persistent_kernel<HAS_ID_TABLE, HAS_VERIFY_EXPECTED_TOKEN_POOL, COMPACT>, params);
  }
};

}  // namespace sglang
