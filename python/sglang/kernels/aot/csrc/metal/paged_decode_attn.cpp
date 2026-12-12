#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "metal_common.h"
#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

namespace nb = nanobind;
using namespace mlx::core;

namespace {

MTL::Size pick_scatter_tg(uint32_t gx, uint32_t gy, uint32_t gz) {
  constexpr uint32_t kMaxThreads = 256;
  uint32_t tx = std::min<uint32_t>(gx, 32u);
  uint32_t ty = std::min<uint32_t>(gy, kMaxThreads / std::max<uint32_t>(tx, 1u));
  uint32_t tz = std::min<uint32_t>(gz, kMaxThreads / std::max<uint32_t>(tx * ty, 1u));
  while (ty > 1 && (gy % ty) != 0)
    --ty;
  while (tz > 1 && (gz % tz) != 0)
    --tz;
  return MTL::Size::Make(tx, std::max<uint32_t>(ty, 1u), std::max<uint32_t>(tz, 1u));
}

uint32_t pick_q_per_sg(uint32_t gqa_factor) {
  for (uint32_t cand : {4u, 2u, 1u}) {
    if (gqa_factor % cand == 0) {
      return cand;
    }
  }
  return 1u;
}

class PagedDecodeAttention : public Primitive {
 public:
  PagedDecodeAttention(
      Stream stream, int head_dim, int num_qo_heads, int num_kv_heads, float scale, bool write_kv, bool has_sinks)
      : Primitive(stream),
        head_dim_(head_dim),
        num_qo_heads_(num_qo_heads),
        num_kv_heads_(num_kv_heads),
        scale_(scale),
        write_kv_(write_kv),
        has_sinks_(has_sinks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("paged_decode_attn: CPU eval not supported");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    MTL::Library* lib = sgl_metal::get_metal_library();
    if (lib == nullptr) {
      throw std::runtime_error("paged_decode_attn: register_library() not called yet");
    }

    const array& q = inputs[0];
    const array* k_new = write_kv_ ? &inputs[1] : nullptr;
    const array* v_new = write_kv_ ? &inputs[2] : nullptr;
    const array& k_pool_in = write_kv_ ? inputs[3] : inputs[1];
    const array& v_pool_in = write_kv_ ? inputs[4] : inputs[2];
    const array& page_table = write_kv_ ? inputs[5] : inputs[3];
    const array& seq_lens = write_kv_ ? inputs[6] : inputs[4];
    const array* write_slots = write_kv_ ? &inputs[7] : nullptr;
    const array* sinks = has_sinks_ ? &inputs[write_kv_ ? 8 : 5] : nullptr;

    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    if (write_kv_) {
      outputs[1].copy_shared_buffer(k_pool_in);
      outputs[2].copy_shared_buffer(v_pool_in);
    }

    const uint32_t B = static_cast<uint32_t>(q.shape(0));
    if (B == 0) {
      return;
    }

    auto& d = metal::device(stream().device);
    auto& enc = metal::get_command_encoder(stream());

    const uint32_t hd = static_cast<uint32_t>(head_dim_);
    const uint32_t nq = static_cast<uint32_t>(num_qo_heads_);
    const uint32_t nk = static_cast<uint32_t>(num_kv_heads_);
    const uint32_t gqa_factor = nq / nk;
    const uint32_t q_per_sg = pick_q_per_sg(gqa_factor);
    const uint32_t num_q_groups = nq / q_per_sg;
    const int32_t max_table_len = static_cast<int32_t>(page_table.shape(1));
    const std::string suffix = sgl_metal::dtype_suffix(q.dtype());

    auto make_consts = [&](uint32_t& num_sg_ref, bool& has_sinks_ref) {
      return metal::MTLFCList{
          {&hd, MTL::DataType::DataTypeUInt, 0},
          {&nq, MTL::DataType::DataTypeUInt, 1},
          {&nk, MTL::DataType::DataTypeUInt, 2},
          {&q_per_sg, MTL::DataType::DataTypeUInt, 3},
          {&num_sg_ref, MTL::DataType::DataTypeUInt, 4},
          {&has_sinks_ref, MTL::DataType::DataTypeBool, 5},
      };
    };

    auto make_hash = [&](const std::string& kname, uint32_t num_sg_val, bool has_sinks_val) {
      return kname + "_hd" + std::to_string(hd) + "_q" + std::to_string(nq) + "_k" + std::to_string(nk) + "_qpsg" +
             std::to_string(q_per_sg) + "_nsg" + std::to_string(num_sg_val) + "_sink" +
             std::to_string(has_sinks_val ? 1 : 0);
    };

    if (write_kv_) {
      uint32_t dummy_sg = 1u;
      bool dummy_sinks = false;
      const std::string scatter_kname = "kv_pool_scatter_" + suffix;
      auto* scatter_pipe = d.get_kernel(
          scatter_kname, lib, make_hash(scatter_kname, dummy_sg, dummy_sinks), make_consts(dummy_sg, dummy_sinks));
      if (!scatter_pipe) {
        throw std::runtime_error("paged_decode_attn: failed to resolve scatter kernel");
      }
      enc.set_compute_pipeline_state(scatter_pipe);
      enc.set_input_array(*k_new, 0);
      enc.set_input_array(*v_new, 1);
      enc.set_output_array(outputs[1], 2);
      enc.set_output_array(outputs[2], 3);
      enc.set_input_array(*write_slots, 4);
      enc.dispatch_threads(MTL::Size::Make(hd, B, nk), pick_scatter_tg(hd, B, nk));
    }

    const array& k_pool_src = write_kv_ ? outputs[1] : k_pool_in;
    const array& v_pool_src = write_kv_ ? outputs[2] : v_pool_in;

    const uint32_t base_tgs = B * num_q_groups;
    const uint32_t target_part_len = (base_tgs < 64u) ? 256u : 512u;
    const uint32_t max_len_u = static_cast<uint32_t>(std::max<int32_t>(max_table_len, 0));

    if (max_len_u <= target_part_len) {
      uint32_t num_sg = (max_len_u >= 128u) ? 8u : 4u;
      bool sinks_flag = has_sinks_;
      const std::string kname = "paged_decode_attn_1pass_" + suffix;
      auto* pipe = d.get_kernel(kname, lib, make_hash(kname, num_sg, sinks_flag), make_consts(num_sg, sinks_flag));
      if (!pipe) {
        throw std::runtime_error("paged_decode_attn: failed to resolve 1-pass kernel");
      }
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(q, 0);
      enc.set_input_array(k_pool_src, 1);
      enc.set_input_array(v_pool_src, 2);
      enc.set_output_array(out, 3);
      enc.set_input_array(page_table, 4);
      enc.set_input_array(seq_lens, 5);
      enc.set_bytes(max_table_len, 6);
      enc.set_bytes(scale_, 7);
      if (has_sinks_) {
        enc.set_input_array(*sinks, 8);
      }
      enc.set_threadgroup_memory_length(static_cast<size_t>(num_sg) * hd * sizeof(float), 0);
      enc.dispatch_threadgroups(MTL::Size::Make(num_q_groups, B, 1), MTL::Size::Make(32, num_sg, 1));
    } else {
      const uint32_t num_partitions = std::min<uint32_t>(32u, (max_len_u + target_part_len - 1u) / target_part_len);
      const uint32_t part_size = (max_len_u + num_partitions - 1u) / num_partitions;

      const size_t stat_elems = static_cast<size_t>(B) * nq * num_partitions;
      const size_t part_elems = stat_elems * hd;
      array partials(
          allocator::malloc(part_elems * sizeof(float)),
          {static_cast<int>(B), static_cast<int>(nq), static_cast<int>(num_partitions), static_cast<int>(hd)},
          float32);
      array maxs(
          allocator::malloc(stat_elems * sizeof(float)),
          {static_cast<int>(B), static_cast<int>(nq), static_cast<int>(num_partitions)},
          float32);
      array sums(
          allocator::malloc(stat_elems * sizeof(float)),
          {static_cast<int>(B), static_cast<int>(nq), static_cast<int>(num_partitions)},
          float32);
      enc.add_temporaries({partials, maxs, sums});

      uint32_t num_sg = 4u;
      bool sinks_flag = has_sinks_;
      const std::string p1_kname = "paged_decode_attn_2pass_part1_" + suffix;
      auto* p1_pipe =
          d.get_kernel(p1_kname, lib, make_hash(p1_kname, num_sg, sinks_flag), make_consts(num_sg, sinks_flag));
      if (!p1_pipe) {
        throw std::runtime_error("paged_decode_attn: failed to resolve 2-pass part1 kernel");
      }

      enc.set_compute_pipeline_state(p1_pipe);
      enc.set_input_array(q, 0);
      enc.set_input_array(k_pool_src, 1);
      enc.set_input_array(v_pool_src, 2);
      enc.set_output_array(partials, 3);
      enc.set_output_array(maxs, 4);
      enc.set_output_array(sums, 5);
      enc.set_input_array(page_table, 6);
      enc.set_input_array(seq_lens, 7);
      enc.set_bytes(max_table_len, 8);
      enc.set_bytes(scale_, 9);
      enc.set_bytes(part_size, 10);
      enc.set_bytes(num_partitions, 11);
      if (has_sinks_) {
        enc.set_input_array(*sinks, 12);
      }
      enc.set_threadgroup_memory_length(static_cast<size_t>(num_sg) * hd * sizeof(float), 0);
      enc.dispatch_threadgroups(MTL::Size::Make(num_q_groups, B, num_partitions), MTL::Size::Make(32, num_sg, 1));

      uint32_t reduce_sg = 1u;
      bool reduce_sinks = false;
      const std::string p2_kname = "paged_decode_attn_2pass_reduce_" + suffix;
      auto* p2_pipe = d.get_kernel(
          p2_kname, lib, make_hash(p2_kname, reduce_sg, reduce_sinks), make_consts(reduce_sg, reduce_sinks));
      if (!p2_pipe) {
        throw std::runtime_error("paged_decode_attn: failed to resolve 2-pass reduce kernel");
      }

      enc.set_compute_pipeline_state(p2_pipe);
      enc.set_input_array(partials, 0);
      enc.set_input_array(maxs, 1);
      enc.set_input_array(sums, 2);
      enc.set_output_array(out, 3);
      enc.set_bytes(num_partitions, 4);
      enc.dispatch_threadgroups(MTL::Size::Make(nq, B, 1), MTL::Size::Make(32, 1, 1));
    }
  }

  const char* name() const override {
    return "PagedDecodeAttention";
  }

  bool is_equivalent(const Primitive& other) const override {
    auto* o = dynamic_cast<const PagedDecodeAttention*>(&other);
    return o != nullptr && o->head_dim_ == head_dim_ && o->num_qo_heads_ == num_qo_heads_ &&
           o->num_kv_heads_ == num_kv_heads_ && o->scale_ == scale_ && o->write_kv_ == write_kv_ &&
           o->has_sinks_ == has_sinks_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (write_kv_) {
      return {inputs[0].shape(), inputs[3].shape(), inputs[4].shape()};
    }
    return {inputs[0].shape()};
  }

 private:
  int head_dim_;
  int num_qo_heads_;
  int num_kv_heads_;
  float scale_;
  bool write_kv_;
  bool has_sinks_;
};

void validate_common_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& page_table,
    const array& seq_lens,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads) {
  if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
    throw std::runtime_error("paged_decode_attn: head_dim must be 64, 128, or 256");
  }
  if (num_qo_heads <= 0 || num_kv_heads <= 0 || (num_qo_heads % num_kv_heads) != 0) {
    throw std::runtime_error("paged_decode_attn: num_qo_heads must be divisible by num_kv_heads");
  }
  if (q.ndim() != 3 || k_pool.ndim() != 3 || v_pool.ndim() != 3) {
    throw std::runtime_error("paged_decode_attn: q, k_pool, v_pool must be 3-D");
  }
  if (page_table.ndim() != 2 || seq_lens.ndim() != 1) {
    throw std::runtime_error("paged_decode_attn: page_table must be 2-D and seq_lens must be 1-D");
  }
  if (page_table.dtype() != int32 || seq_lens.dtype() != int32) {
    throw std::runtime_error("paged_decode_attn: page_table and seq_lens must be int32");
  }
  if (q.dtype() != k_pool.dtype() || q.dtype() != v_pool.dtype()) {
    throw std::runtime_error("paged_decode_attn: q, k_pool, v_pool must share dtype");
  }
  // Validate dtype support early.
  sgl_metal::dtype_suffix(q.dtype());

  const int B = q.shape(0);
  if (q.shape(1) != num_qo_heads || q.shape(2) != head_dim) {
    throw std::runtime_error("paged_decode_attn: q shape must be [batch, num_qo_heads, head_dim]");
  }
  if (k_pool.shape(1) != num_kv_heads || k_pool.shape(2) != head_dim || v_pool.shape() != k_pool.shape()) {
    throw std::runtime_error("paged_decode_attn: pools must share [pool_size, num_kv_heads, head_dim]");
  }
  if (page_table.shape(0) != B || seq_lens.shape(0) != B) {
    throw std::runtime_error("paged_decode_attn: batch size mismatch across q, page_table, seq_lens");
  }
  if (!q.flags().row_contiguous || !k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous ||
      !page_table.flags().row_contiguous || !seq_lens.flags().row_contiguous) {
    throw std::runtime_error("paged_decode_attn: all input arrays must be row-contiguous");
  }
  if (sinks.has_value()) {
    if (sinks->ndim() != 1 || sinks->shape(0) != num_qo_heads || sinks->dtype() != float32 ||
        !sinks->flags().row_contiguous) {
      throw std::runtime_error("paged_decode_attn: sinks must be row-contiguous float32 with shape [num_qo_heads]");
    }
  }
}

array paged_decode_attn_py(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& page_table,
    const array& seq_lens,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads,
    float scale) {
  validate_common_inputs(q, k_pool, v_pool, page_table, seq_lens, sinks, head_dim, num_qo_heads, num_kv_heads);

  std::vector<array> inputs{q, k_pool, v_pool, page_table, seq_lens};
  if (sinks.has_value()) {
    inputs.push_back(*sinks);
  }

  auto stream = default_stream(Device::gpu);
  auto primitive = std::make_shared<PagedDecodeAttention>(
      stream, head_dim, num_qo_heads, num_kv_heads, scale, /*write_kv=*/false, sinks.has_value());
  auto outs = array::make_arrays({q.shape()}, {q.dtype()}, primitive, inputs);
  return std::move(outs[0]);
}

std::tuple<array, array, array> paged_decode_attn_write_kv_py(
    const array& q,
    const array& k_new,
    const array& v_new,
    const array& k_pool,
    const array& v_pool,
    const array& page_table,
    const array& seq_lens,
    const array& write_slots,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads,
    float scale) {
  validate_common_inputs(q, k_pool, v_pool, page_table, seq_lens, sinks, head_dim, num_qo_heads, num_kv_heads);

  if (k_new.ndim() != 3 || v_new.ndim() != 3 || write_slots.ndim() != 1) {
    throw std::runtime_error("paged_decode_attn_write_kv: k_new/v_new must be 3-D and write_slots 1-D");
  }
  const int B = q.shape(0);
  if (k_new.shape(0) != B || k_new.shape(1) != num_kv_heads || k_new.shape(2) != head_dim ||
      v_new.shape() != k_new.shape() || write_slots.shape(0) != B) {
    throw std::runtime_error("paged_decode_attn_write_kv: k_new/v_new/write_slots shape mismatch");
  }
  if (k_new.dtype() != q.dtype() || v_new.dtype() != q.dtype() || write_slots.dtype() != int32) {
    throw std::runtime_error("paged_decode_attn_write_kv: k_new/v_new must match q dtype and write_slots int32");
  }
  if (!k_new.flags().row_contiguous || !v_new.flags().row_contiguous || !write_slots.flags().row_contiguous) {
    throw std::runtime_error("paged_decode_attn_write_kv: k_new, v_new, write_slots must be row-contiguous");
  }

  std::vector<array> inputs{q, k_new, v_new, k_pool, v_pool, page_table, seq_lens, write_slots};
  if (sinks.has_value()) {
    inputs.push_back(*sinks);
  }

  auto stream = default_stream(Device::gpu);
  auto primitive = std::make_shared<PagedDecodeAttention>(
      stream, head_dim, num_qo_heads, num_kv_heads, scale, /*write_kv=*/true, sinks.has_value());
  auto outs = array::make_arrays(
      {q.shape(), k_pool.shape(), v_pool.shape()}, {q.dtype(), k_pool.dtype(), v_pool.dtype()}, primitive, inputs);
  return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

}  // namespace

namespace sgl_metal {

void register_paged_decode_attn(nb::module_& m) {
  m.def(
      "paged_decode_attn",
      &paged_decode_attn_py,
      nb::arg("q"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("page_table"),
      nb::arg("seq_lens"),
      nb::arg("sinks") = nb::none(),
      nb::arg("head_dim"),
      nb::arg("num_qo_heads"),
      nb::arg("num_kv_heads"),
      nb::arg("scale"));

  m.def(
      "paged_decode_attn_write_kv",
      &paged_decode_attn_write_kv_py,
      nb::arg("q"),
      nb::arg("k_new"),
      nb::arg("v_new"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("page_table"),
      nb::arg("seq_lens"),
      nb::arg("write_slots"),
      nb::arg("sinks") = nb::none(),
      nb::arg("head_dim"),
      nb::arg("num_qo_heads"),
      nb::arg("num_kv_heads"),
      nb::arg("scale"));
}

}  // namespace sgl_metal
