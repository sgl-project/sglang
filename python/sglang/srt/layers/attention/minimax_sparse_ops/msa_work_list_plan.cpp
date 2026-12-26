// SPDX-License-Identifier: Apache-2.0
// Reads and replaces the work list of a minimax-msa Q8KV4 decode plan.
//
// The package keeps its plan opaque to Python; this extension is compiled
// against the package's own plan header (csrc/api/decode_attention_api.hpp), so
// the struct layout is the one the package's host API was built with. See
// msa_work_list.py.
#include "decode_attention_api.hpp"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;
using minimax::msa_v1::attention::decode::q8kv4::PlanInfo;

namespace {

py::object host_or_none(at::Tensor const &tensor) {
  if (!tensor.defined())
    return py::none();
  return py::cast(tensor.cpu());
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("work_list", [](PlanInfo const &plan) {
    py::dict out;
    out["stream_k"] = plan.stream_k;
    out["num_kv_splits"] = plan.num_kv_splits;
    out["merge_item_base"] = plan.merge_item_base;
    out["pack_factor"] = plan.pack_factor;
    out["work_range"] = host_or_none(plan.packed_work_range);
    out["work_info"] = host_or_none(plan.packed_work_info);
    out["kv_begin"] = host_or_none(plan.kv_tile_begin_indices);
    out["kv_end"] = host_or_none(plan.kv_tile_end_indices);
    out["split_idx"] = host_or_none(plan.kv_split_indices);
    out["split_count"] = host_or_none(plan.kv_split_count);
    return out;
  });

  // The fields the package's own stream-K branch fills. `first_merge_item` is
  // the first item that owns merge slots (the item count when none is cut).
  module.def("install", [](PlanInfo &plan, at::Tensor work_range,
                           at::Tensor work_info, at::Tensor kv_begin,
                           at::Tensor kv_end, at::Tensor split_idx,
                           at::Tensor split_count, at::Tensor merge_counter,
                           at::Tensor merge_workspace, int num_kv_splits,
                           int64_t first_merge_item) {
    TORCH_CHECK(num_kv_splits > 1,
                "the kernel reads a work list only with more than one split");
    TORCH_CHECK(work_range.is_cuda() && work_range.scalar_type() == at::kLong &&
                    work_info.scalar_type() == at::kLong,
                "work ranges and work items must be CUDA int64 tensors");
    int64_t const works = work_info.numel();
    for (at::Tensor const *tensor :
         {&kv_begin, &kv_end, &split_idx, &split_count}) {
      TORCH_CHECK(tensor->scalar_type() == at::kInt && tensor->numel() == works,
                  "per-work arrays must be int32 with one entry per work item");
    }
    TORCH_CHECK(merge_counter.scalar_type() == at::kInt &&
                    merge_workspace.scalar_type() == at::kBFloat16,
                "merge counters must be int32 and the merge workspace BF16");
    plan.packed_work_range = std::move(work_range);
    plan.packed_work_info = std::move(work_info);
    plan.kv_tile_begin_indices = std::move(kv_begin);
    plan.kv_tile_end_indices = std::move(kv_end);
    plan.kv_split_indices = std::move(split_idx);
    plan.kv_split_count = std::move(split_count);
    plan.merge_counter = std::move(merge_counter);
    plan.workspace_o = std::move(merge_workspace);
    plan.workspace_lse = at::Tensor();
    plan.num_kv_splits_per_row = at::Tensor();
    plan.num_kv_splits = num_kv_splits;
    plan.merge_item_base = first_merge_item;
    plan.stream_k = true;
  });
}
