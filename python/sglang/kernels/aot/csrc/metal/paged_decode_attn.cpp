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

template <typename BindPoolFn>
void dispatch_paged_decode_kernels(
    metal::Device& d,
    metal::CommandEncoder& enc,
    MTL::Library* lib,
    const array& q,
    array& out,
    const array& page_table,
    const array& seq_lens,
    const array* sinks,
    uint32_t hd,
    uint32_t nq,
    uint32_t nk,
    float scale,
    bool has_sinks,
    const std::string& variant_infix,
    BindPoolFn&& bind_pool) {
  const uint32_t B = static_cast<uint32_t>(q.shape(0));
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

  const uint32_t base_tgs = B * num_q_groups;
  const uint32_t target_part_len = (base_tgs < 64u) ? 256u : 512u;
  const uint32_t max_len_u = static_cast<uint32_t>(std::max<int32_t>(max_table_len, 0));

  if (max_len_u <= target_part_len) {
    uint32_t num_sg = (max_len_u >= 128u) ? 8u : 4u;
    bool sinks_flag = has_sinks;
    const std::string kname = "paged_decode_attn_1pass_" + variant_infix + suffix;
    auto* pipe = d.get_kernel(kname, lib, make_hash(kname, num_sg, sinks_flag), make_consts(num_sg, sinks_flag));
    if (!pipe) {
      throw std::runtime_error("paged_decode_attn: failed to resolve 1-pass kernel: " + kname);
    }
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(q, 0);
    int idx = bind_pool(1);
    enc.set_output_array(out, idx++);
    enc.set_input_array(page_table, idx++);
    enc.set_input_array(seq_lens, idx++);
    enc.set_bytes(max_table_len, idx++);
    enc.set_bytes(scale, idx++);
    if (has_sinks) {
      enc.set_input_array(*sinks, idx++);
    }
    enc.set_threadgroup_memory_length(static_cast<size_t>(num_sg) * hd * sizeof(float), 0);
    enc.dispatch_threadgroups(MTL::Size::Make(num_q_groups, B, 1), MTL::Size::Make(32, num_sg, 1));
    return;
  }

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
  bool sinks_flag = has_sinks;
  const std::string p1_kname = "paged_decode_attn_2pass_part1_" + variant_infix + suffix;
  auto* p1_pipe =
      d.get_kernel(p1_kname, lib, make_hash(p1_kname, num_sg, sinks_flag), make_consts(num_sg, sinks_flag));
  if (!p1_pipe) {
    throw std::runtime_error("paged_decode_attn: failed to resolve 2-pass part1 kernel: " + p1_kname);
  }

  enc.set_compute_pipeline_state(p1_pipe);
  enc.set_input_array(q, 0);
  int idx = bind_pool(1);
  enc.set_output_array(partials, idx++);
  enc.set_output_array(maxs, idx++);
  enc.set_output_array(sums, idx++);
  enc.set_input_array(page_table, idx++);
  enc.set_input_array(seq_lens, idx++);
  enc.set_bytes(max_table_len, idx++);
  enc.set_bytes(scale, idx++);
  enc.set_bytes(part_size, idx++);
  enc.set_bytes(num_partitions, idx++);
  if (has_sinks) {
    enc.set_input_array(*sinks, idx++);
  }
  enc.set_threadgroup_memory_length(static_cast<size_t>(num_sg) * hd * sizeof(float), 0);
  enc.dispatch_threadgroups(MTL::Size::Make(num_q_groups, B, num_partitions), MTL::Size::Make(32, num_sg, 1));

  uint32_t reduce_sg = 1u;
  bool reduce_sinks = false;
  const std::string p2_kname = "paged_decode_attn_2pass_reduce_" + suffix;
  auto* p2_pipe =
      d.get_kernel(p2_kname, lib, make_hash(p2_kname, reduce_sg, reduce_sinks), make_consts(reduce_sg, reduce_sinks));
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
    const std::string suffix = sgl_metal::dtype_suffix(q.dtype());

    if (write_kv_) {
      uint32_t dummy_sg = 1u;
      bool dummy_sinks = false;
      const uint32_t gqa_factor = nq / nk;
      const uint32_t q_per_sg = pick_q_per_sg(gqa_factor);
      metal::MTLFCList scatter_consts{
          {&hd, MTL::DataType::DataTypeUInt, 0},
          {&nq, MTL::DataType::DataTypeUInt, 1},
          {&nk, MTL::DataType::DataTypeUInt, 2},
          {&q_per_sg, MTL::DataType::DataTypeUInt, 3},
          {&dummy_sg, MTL::DataType::DataTypeUInt, 4},
          {&dummy_sinks, MTL::DataType::DataTypeBool, 5},
      };
      const std::string scatter_kname = "kv_pool_scatter_" + suffix;
      const std::string scatter_hash =
          scatter_kname + "_hd" + std::to_string(hd) + "_q" + std::to_string(nq) + "_k" + std::to_string(nk);
      auto* scatter_pipe = d.get_kernel(scatter_kname, lib, scatter_hash, scatter_consts);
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

    dispatch_paged_decode_kernels(
        d, enc, lib, q, out, page_table, seq_lens, sinks, hd, nq, nk, scale_, has_sinks_, "", [&](int start_idx) {
          enc.set_input_array(k_pool_src, start_idx);
          enc.set_input_array(v_pool_src, start_idx + 1);
          return start_idx + 2;
        });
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

class PagedDecodeAttentionQuant : public Primitive {
 public:
  PagedDecodeAttentionQuant(
      Stream stream,
      int head_dim,
      int num_qo_heads,
      int num_kv_heads,
      float scale,
      int bits,
      int group_size,
      bool write_kv,
      bool has_sinks)
      : Primitive(stream),
        head_dim_(head_dim),
        num_qo_heads_(num_qo_heads),
        num_kv_heads_(num_kv_heads),
        scale_(scale),
        bits_(bits),
        group_size_(group_size),
        write_kv_(write_kv),
        has_sinks_(has_sinks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("paged_decode_attn_quant: CPU eval not supported");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    MTL::Library* lib = sgl_metal::get_metal_library();
    if (lib == nullptr) {
      throw std::runtime_error("paged_decode_attn_quant: register_library() not called yet");
    }

    const array& q = inputs[0];
    const array* k_new = write_kv_ ? &inputs[1] : nullptr;
    const array* v_new = write_kv_ ? &inputs[2] : nullptr;
    const size_t pool_off = write_kv_ ? 3u : 1u;
    const array& k_pool_q_in = inputs[pool_off];
    const array& k_scales_in = inputs[pool_off + 1];
    const array& k_biases_in = inputs[pool_off + 2];
    const array& v_pool_q_in = inputs[pool_off + 3];
    const array& v_scales_in = inputs[pool_off + 4];
    const array& v_biases_in = inputs[pool_off + 5];
    const array& page_table = inputs[pool_off + 6];
    const array& seq_lens = inputs[pool_off + 7];
    const array* write_slots = write_kv_ ? &inputs[pool_off + 8] : nullptr;
    const array* sinks = has_sinks_ ? &inputs[pool_off + (write_kv_ ? 9u : 8u)] : nullptr;

    array& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));

    if (write_kv_) {
      outputs[1].copy_shared_buffer(k_pool_q_in);
      outputs[2].copy_shared_buffer(k_scales_in);
      outputs[3].copy_shared_buffer(k_biases_in);
      outputs[4].copy_shared_buffer(v_pool_q_in);
      outputs[5].copy_shared_buffer(v_scales_in);
      outputs[6].copy_shared_buffer(v_biases_in);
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
    const std::string suffix = sgl_metal::dtype_suffix(q.dtype());
    const std::string quant_tag = (bits_ == 8) ? "q8" : "q4";
    const std::string quant_infix = "quant_" + quant_tag + "_";

    if (write_kv_) {
      uint32_t dummy_sg = 1u;
      bool dummy_sinks = false;
      const uint32_t q_per_sg = pick_q_per_sg(nq / nk);
      metal::MTLFCList scatter_consts{
          {&hd, MTL::DataType::DataTypeUInt, 0},
          {&nq, MTL::DataType::DataTypeUInt, 1},
          {&nk, MTL::DataType::DataTypeUInt, 2},
          {&q_per_sg, MTL::DataType::DataTypeUInt, 3},
          {&dummy_sg, MTL::DataType::DataTypeUInt, 4},
          {&dummy_sinks, MTL::DataType::DataTypeBool, 5},
      };
      const std::string scatter_kname = "kv_pool_scatter_quant_" + quant_tag + "_" + suffix;
      const std::string scatter_hash =
          scatter_kname + "_hd" + std::to_string(hd) + "_q" + std::to_string(nq) + "_k" + std::to_string(nk);
      auto* scatter_pipe = d.get_kernel(scatter_kname, lib, scatter_hash, scatter_consts);
      if (!scatter_pipe) {
        throw std::runtime_error("paged_decode_attn_quant: failed to resolve scatter kernel: " + scatter_kname);
      }
      const uint32_t num_groups = hd / 64u;
      enc.set_compute_pipeline_state(scatter_pipe);
      enc.set_input_array(*k_new, 0);
      enc.set_input_array(*v_new, 1);
      enc.set_output_array(outputs[1], 2);
      enc.set_output_array(outputs[2], 3);
      enc.set_output_array(outputs[3], 4);
      enc.set_output_array(outputs[4], 5);
      enc.set_output_array(outputs[5], 6);
      enc.set_output_array(outputs[6], 7);
      enc.set_input_array(*write_slots, 8);
      enc.dispatch_threadgroups(MTL::Size::Make(num_groups, B, nk), MTL::Size::Make(32, 1, 1));
    }

    const array& k_q_src = write_kv_ ? outputs[1] : k_pool_q_in;
    const array& k_s_src = write_kv_ ? outputs[2] : k_scales_in;
    const array& k_b_src = write_kv_ ? outputs[3] : k_biases_in;
    const array& v_q_src = write_kv_ ? outputs[4] : v_pool_q_in;
    const array& v_s_src = write_kv_ ? outputs[5] : v_scales_in;
    const array& v_b_src = write_kv_ ? outputs[6] : v_biases_in;

    dispatch_paged_decode_kernels(
        d,
        enc,
        lib,
        q,
        out,
        page_table,
        seq_lens,
        sinks,
        hd,
        nq,
        nk,
        scale_,
        has_sinks_,
        quant_infix,
        [&](int start_idx) {
          enc.set_input_array(k_q_src, start_idx);
          enc.set_input_array(k_s_src, start_idx + 1);
          enc.set_input_array(k_b_src, start_idx + 2);
          enc.set_input_array(v_q_src, start_idx + 3);
          enc.set_input_array(v_s_src, start_idx + 4);
          enc.set_input_array(v_b_src, start_idx + 5);
          return start_idx + 6;
        });
  }

  const char* name() const override {
    return "PagedDecodeAttentionQuant";
  }

  bool is_equivalent(const Primitive& other) const override {
    auto* o = dynamic_cast<const PagedDecodeAttentionQuant*>(&other);
    return o != nullptr && o->head_dim_ == head_dim_ && o->num_qo_heads_ == num_qo_heads_ &&
           o->num_kv_heads_ == num_kv_heads_ && o->scale_ == scale_ && o->bits_ == bits_ &&
           o->group_size_ == group_size_ && o->write_kv_ == write_kv_ && o->has_sinks_ == has_sinks_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (write_kv_) {
      return {
          inputs[0].shape(),
          inputs[3].shape(),
          inputs[4].shape(),
          inputs[5].shape(),
          inputs[6].shape(),
          inputs[7].shape(),
          inputs[8].shape(),
      };
    }
    return {inputs[0].shape()};
  }

 private:
  int head_dim_;
  int num_qo_heads_;
  int num_kv_heads_;
  float scale_;
  int bits_;
  int group_size_;
  bool write_kv_;
  bool has_sinks_;
};

void validate_q_table_seq_sinks(
    const array& q,
    const array& page_table,
    const array& seq_lens,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads,
    const char* op_name) {
  if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
    throw std::runtime_error(std::string(op_name) + ": head_dim must be 64, 128, or 256");
  }
  if (num_qo_heads <= 0 || num_kv_heads <= 0 || (num_qo_heads % num_kv_heads) != 0) {
    throw std::runtime_error(std::string(op_name) + ": num_qo_heads must be divisible by num_kv_heads");
  }
  if (q.ndim() != 3 || page_table.ndim() != 2 || seq_lens.ndim() != 1) {
    throw std::runtime_error(std::string(op_name) + ": q must be 3-D, page_table 2-D, seq_lens 1-D");
  }
  if (page_table.dtype() != int32 || seq_lens.dtype() != int32) {
    throw std::runtime_error(std::string(op_name) + ": page_table and seq_lens must be int32");
  }
  sgl_metal::dtype_suffix(q.dtype());

  const int B = q.shape(0);
  if (q.shape(1) != num_qo_heads || q.shape(2) != head_dim) {
    throw std::runtime_error(std::string(op_name) + ": q shape must be [batch, num_qo_heads, head_dim]");
  }
  if (page_table.shape(0) != B || seq_lens.shape(0) != B) {
    throw std::runtime_error(std::string(op_name) + ": batch size mismatch across q, page_table, seq_lens");
  }
  if (!q.flags().row_contiguous || !page_table.flags().row_contiguous || !seq_lens.flags().row_contiguous) {
    throw std::runtime_error(std::string(op_name) + ": q, page_table, seq_lens must be row-contiguous");
  }
  if (sinks.has_value()) {
    if (sinks->ndim() != 1 || sinks->shape(0) != num_qo_heads || sinks->dtype() != float32 ||
        !sinks->flags().row_contiguous) {
      throw std::runtime_error(
          std::string(op_name) + ": sinks must be row-contiguous float32 with shape [num_qo_heads]");
    }
  }
}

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
  validate_q_table_seq_sinks(
      q, page_table, seq_lens, sinks, head_dim, num_qo_heads, num_kv_heads, "paged_decode_attn");
  if (k_pool.ndim() != 3 || v_pool.ndim() != 3) {
    throw std::runtime_error("paged_decode_attn: k_pool, v_pool must be 3-D");
  }
  if (q.dtype() != k_pool.dtype() || q.dtype() != v_pool.dtype()) {
    throw std::runtime_error("paged_decode_attn: q, k_pool, v_pool must share dtype");
  }
  if (k_pool.shape(1) != num_kv_heads || k_pool.shape(2) != head_dim || v_pool.shape() != k_pool.shape()) {
    throw std::runtime_error("paged_decode_attn: pools must share [pool_size, num_kv_heads, head_dim]");
  }
  if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous) {
    throw std::runtime_error("paged_decode_attn: pool arrays must be row-contiguous");
  }
}

void validate_quant_pool_inputs(
    const array& q,
    const array& k_pool_q,
    const array& k_scales,
    const array& k_biases,
    const array& v_pool_q,
    const array& v_scales,
    const array& v_biases,
    int head_dim,
    int num_kv_heads,
    int bits,
    int group_size,
    const char* op_name) {
  if (bits != 4 && bits != 8) {
    throw std::runtime_error(std::string(op_name) + ": bits must be 4 or 8");
  }
  if (group_size != 64) {
    throw std::runtime_error(std::string(op_name) + ": group_size must be 64");
  }
  for (const array* arr : {&k_pool_q, &k_scales, &k_biases, &v_pool_q, &v_scales, &v_biases}) {
    if (arr->ndim() != 3 || !arr->flags().row_contiguous) {
      throw std::runtime_error(std::string(op_name) + ": quantized pool tensors must be 3-D and row-contiguous");
    }
  }
  if (k_pool_q.dtype() != uint32 || v_pool_q.dtype() != uint32) {
    throw std::runtime_error(std::string(op_name) + ": k_pool_q and v_pool_q must be uint32");
  }
  for (const array* meta : {&k_scales, &k_biases, &v_scales, &v_biases}) {
    if (meta->dtype() != q.dtype()) {
      throw std::runtime_error(std::string(op_name) + ": scale and bias dtypes must match q");
    }
  }
  const int el_per_int = 32 / bits;
  const int packed_dim = head_dim / el_per_int;
  const int num_groups = head_dim / group_size;
  const int pool_size = k_pool_q.shape(0);
  const Shape expected_q{pool_size, num_kv_heads, packed_dim};
  const Shape expected_meta{pool_size, num_kv_heads, num_groups};
  if (k_pool_q.shape() != expected_q || v_pool_q.shape() != expected_q) {
    throw std::runtime_error(
        std::string(op_name) + ": k_pool_q/v_pool_q must have shape [pool_size, num_kv_heads, head_dim / el_per_int]");
  }
  for (const array* meta : {&k_scales, &k_biases, &v_scales, &v_biases}) {
    if (meta->shape() != expected_meta) {
      throw std::runtime_error(
          std::string(op_name) + ": scales/biases must have shape [pool_size, num_kv_heads, head_dim / 64]");
    }
  }
}

void validate_write_kv_inputs(
    const array& q,
    const array& k_new,
    const array& v_new,
    const array& write_slots,
    int head_dim,
    int num_kv_heads,
    const char* op_name) {
  if (k_new.ndim() != 3 || v_new.ndim() != 3 || write_slots.ndim() != 1) {
    throw std::runtime_error(std::string(op_name) + ": k_new/v_new must be 3-D and write_slots 1-D");
  }
  const int B = q.shape(0);
  if (k_new.shape(0) != B || k_new.shape(1) != num_kv_heads || k_new.shape(2) != head_dim ||
      v_new.shape() != k_new.shape() || write_slots.shape(0) != B) {
    throw std::runtime_error(std::string(op_name) + ": k_new/v_new/write_slots shape mismatch");
  }
  if (k_new.dtype() != q.dtype() || v_new.dtype() != q.dtype() || write_slots.dtype() != int32) {
    throw std::runtime_error(std::string(op_name) + ": k_new/v_new must match q dtype and write_slots int32");
  }
  if (!k_new.flags().row_contiguous || !v_new.flags().row_contiguous || !write_slots.flags().row_contiguous) {
    throw std::runtime_error(std::string(op_name) + ": k_new, v_new, write_slots must be row-contiguous");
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
  validate_write_kv_inputs(q, k_new, v_new, write_slots, head_dim, num_kv_heads, "paged_decode_attn_write_kv");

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

array paged_decode_attn_quant_py(
    const array& q,
    const array& k_pool_q,
    const array& k_scales,
    const array& k_biases,
    const array& v_pool_q,
    const array& v_scales,
    const array& v_biases,
    const array& page_table,
    const array& seq_lens,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads,
    float scale,
    int bits,
    int group_size) {
  validate_q_table_seq_sinks(
      q, page_table, seq_lens, sinks, head_dim, num_qo_heads, num_kv_heads, "paged_decode_attn_quant");
  validate_quant_pool_inputs(
      q,
      k_pool_q,
      k_scales,
      k_biases,
      v_pool_q,
      v_scales,
      v_biases,
      head_dim,
      num_kv_heads,
      bits,
      group_size,
      "paged_decode_attn_quant");

  std::vector<array> inputs{q, k_pool_q, k_scales, k_biases, v_pool_q, v_scales, v_biases, page_table, seq_lens};
  if (sinks.has_value()) {
    inputs.push_back(*sinks);
  }

  auto stream = default_stream(Device::gpu);
  auto primitive = std::make_shared<PagedDecodeAttentionQuant>(
      stream, head_dim, num_qo_heads, num_kv_heads, scale, bits, group_size, /*write_kv=*/false, sinks.has_value());
  auto outs = array::make_arrays({q.shape()}, {q.dtype()}, primitive, inputs);
  return std::move(outs[0]);
}

std::tuple<array, array, array, array, array, array, array> paged_decode_attn_quant_write_kv_py(
    const array& q,
    const array& k_new,
    const array& v_new,
    const array& k_pool_q,
    const array& k_scales,
    const array& k_biases,
    const array& v_pool_q,
    const array& v_scales,
    const array& v_biases,
    const array& page_table,
    const array& seq_lens,
    const array& write_slots,
    const std::optional<array>& sinks,
    int head_dim,
    int num_qo_heads,
    int num_kv_heads,
    float scale,
    int bits,
    int group_size) {
  validate_q_table_seq_sinks(
      q, page_table, seq_lens, sinks, head_dim, num_qo_heads, num_kv_heads, "paged_decode_attn_quant_write_kv");
  validate_quant_pool_inputs(
      q,
      k_pool_q,
      k_scales,
      k_biases,
      v_pool_q,
      v_scales,
      v_biases,
      head_dim,
      num_kv_heads,
      bits,
      group_size,
      "paged_decode_attn_quant_write_kv");
  validate_write_kv_inputs(q, k_new, v_new, write_slots, head_dim, num_kv_heads, "paged_decode_attn_quant_write_kv");

  std::vector<array> inputs{
      q,
      k_new,
      v_new,
      k_pool_q,
      k_scales,
      k_biases,
      v_pool_q,
      v_scales,
      v_biases,
      page_table,
      seq_lens,
      write_slots,
  };
  if (sinks.has_value()) {
    inputs.push_back(*sinks);
  }

  auto stream = default_stream(Device::gpu);
  auto primitive = std::make_shared<PagedDecodeAttentionQuant>(
      stream, head_dim, num_qo_heads, num_kv_heads, scale, bits, group_size, /*write_kv=*/true, sinks.has_value());
  auto outs = array::make_arrays(
      {
          q.shape(),
          k_pool_q.shape(),
          k_scales.shape(),
          k_biases.shape(),
          v_pool_q.shape(),
          v_scales.shape(),
          v_biases.shape(),
      },
      {
          q.dtype(),
          k_pool_q.dtype(),
          k_scales.dtype(),
          k_biases.dtype(),
          v_pool_q.dtype(),
          v_scales.dtype(),
          v_biases.dtype(),
      },
      primitive,
      inputs);
  return {
      std::move(outs[0]),
      std::move(outs[1]),
      std::move(outs[2]),
      std::move(outs[3]),
      std::move(outs[4]),
      std::move(outs[5]),
      std::move(outs[6]),
  };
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

  m.def(
      "paged_decode_attn_quant",
      &paged_decode_attn_quant_py,
      nb::arg("q"),
      nb::arg("k_pool_q"),
      nb::arg("k_scales"),
      nb::arg("k_biases"),
      nb::arg("v_pool_q"),
      nb::arg("v_scales"),
      nb::arg("v_biases"),
      nb::arg("page_table"),
      nb::arg("seq_lens"),
      nb::arg("sinks") = nb::none(),
      nb::arg("head_dim"),
      nb::arg("num_qo_heads"),
      nb::arg("num_kv_heads"),
      nb::arg("scale"),
      nb::arg("bits"),
      nb::arg("group_size") = 64);

  m.def(
      "paged_decode_attn_quant_write_kv",
      &paged_decode_attn_quant_write_kv_py,
      nb::arg("q"),
      nb::arg("k_new"),
      nb::arg("v_new"),
      nb::arg("k_pool_q"),
      nb::arg("k_scales"),
      nb::arg("k_biases"),
      nb::arg("v_pool_q"),
      nb::arg("v_scales"),
      nb::arg("v_biases"),
      nb::arg("page_table"),
      nb::arg("seq_lens"),
      nb::arg("write_slots"),
      nb::arg("sinks") = nb::none(),
      nb::arg("head_dim"),
      nb::arg("num_qo_heads"),
      nb::arg("num_kv_heads"),
      nb::arg("scale"),
      nb::arg("bits"),
      nb::arg("group_size") = 64);
}

}  // namespace sgl_metal
