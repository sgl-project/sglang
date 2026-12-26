// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the SGLang project
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <dnnl.hpp>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

class OneDnnInt8Weight : public torch::CustomClassHolder {
 public:
  OneDnnInt8Weight(at::Tensor weight, at::Tensor weight_scale)
      : engine_(dnnl::engine::kind::cpu, 0) {
    TORCH_CHECK(weight.device().is_cpu() && weight.scalar_type() == at::kChar);
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous());
    TORCH_CHECK(weight_scale.device().is_cpu() &&
                weight_scale.scalar_type() == at::kFloat);

    n_ = weight.size(0);
    k_ = weight.size(1);
    TORCH_CHECK(weight_scale.numel() == n_);

    weight_scale_ = weight_scale.contiguous().clone();

    // Ask oneDNN which weight layout it wants, then rearrange the weight once.
    auto probe = make_desc(128, true);
    dnnl::memory::desc original_desc(
        {k_, n_}, dnnl::memory::data_type::s8, {1, k_});
    dnnl::memory original(original_desc, engine_, weight.data_ptr<int8_t>());
    packed_ = std::make_unique<dnnl::memory>(probe.weights_desc(), engine_);

    dnnl::stream stream(engine_);
    dnnl::reorder(original, *packed_).execute(stream, original, *packed_);
    stream.wait();
  }

  at::Tensor run(at::Tensor input, at::Tensor input_scale) {
    TORCH_CHECK(input.device().is_cpu() && input.scalar_type() == at::kChar);
    TORCH_CHECK(input.dim() == 2 && input.is_contiguous());
    TORCH_CHECK(input.size(1) == k_);
    TORCH_CHECK(input_scale.device().is_cpu() &&
                input_scale.scalar_type() == at::kFloat &&
                input_scale.is_contiguous());

    const int64_t m = input.size(0);
    TORCH_CHECK(input_scale.numel() == m);

    auto temporary = at::empty({m, n_}, input.options().dtype(at::kFloat));
    auto output = at::empty({m, n_}, input.options().dtype(at::kBFloat16));

    dnnl::memory source(
        {{m, k_}, dnnl::memory::data_type::s8, dnnl::memory::format_tag::ab},
        engine_, input.data_ptr<int8_t>());
    dnnl::memory destination(
        {{m, n_}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab},
        engine_, temporary.data_ptr<float>());
    dnnl::memory scales(
        {{n_}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a},
        engine_, weight_scale_.data_ptr<float>());

    dnnl::stream stream(engine_);
    auto matmul = get_matmul(m);
    dnnl::memory scratchpad(matmul.scratchpad_desc, engine_);

    matmul.primitive.execute(
        stream,
        {{DNNL_ARG_SRC, source},
        {DNNL_ARG_WEIGHTS, *packed_},
        {DNNL_ARG_DST, destination},
        {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scales},
        {DNNL_ARG_SCRATCHPAD, scratchpad}});
    stream.wait();

    // oneDNN applied the weight scale. Apply each input's scale and return BF16.
    const float* values = temporary.data_ptr<float>();
    const float* input_scales = input_scale.data_ptr<float>();
    auto* result = output.data_ptr<at::BFloat16>();
    at::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        for (int64_t col = 0; col < n_; ++col) {
          const int64_t index = row * n_ + col;
          result[index] = at::BFloat16(values[index] * input_scales[row]);
        }
      }
    });
    return output;
  }

  int64_t packed_bytes() const {
    return static_cast<int64_t>(packed_->get_desc().get_size());
  }

 private:
  struct CachedMatmul {
    dnnl::matmul primitive;
    dnnl::memory::desc scratchpad_desc;
  };

  dnnl::matmul::primitive_desc make_desc(int64_t m, bool choose_layout) const {
    dnnl::memory::desc source(
        {m, k_}, dnnl::memory::data_type::s8, dnnl::memory::format_tag::ab);
    dnnl::memory::desc weight = choose_layout
        ? dnnl::memory::desc(
              {k_, n_}, dnnl::memory::data_type::s8,
              dnnl::memory::format_tag::any)
        : packed_->get_desc();
    dnnl::memory::desc destination(
        {m, n_}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);

    dnnl::primitive_attr attributes;
    attributes.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
    attributes.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    return dnnl::matmul::primitive_desc(
        engine_, source, weight, destination, attributes);
  }

CachedMatmul get_matmul(int64_t m) {
  std::lock_guard<std::mutex> lock(cache_mutex_);
  auto found = matmul_cache_.find(m);
  if (found != matmul_cache_.end()) return found->second;

  auto desc = make_desc(m, false);
  CachedMatmul entry{dnnl::matmul(desc), desc.scratchpad_desc()};

  if (matmul_cache_.size() >= kMaxCachedMs) {
    matmul_cache_.erase(cache_order_.front());
    cache_order_.pop_front();
  }

  matmul_cache_.emplace(m, entry);
  cache_order_.push_back(m);
  return entry;
}

  dnnl::engine engine_;
  int64_t n_ = 0;
  int64_t k_ = 0;
  at::Tensor weight_scale_;
  std::unique_ptr<dnnl::memory> packed_;
  std::mutex cache_mutex_;
  static constexpr std::size_t kMaxCachedMs = 32;
  std::deque<int64_t> cache_order_;
  std::unordered_map<int64_t, CachedMatmul> matmul_cache_;
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.class_<OneDnnInt8Weight>("OneDnnInt8Weight")
      .def(torch::init<at::Tensor, at::Tensor>())
      .def("run", &OneDnnInt8Weight::run)
      .def("packed_bytes", &OneDnnInt8Weight::packed_bytes);
}
