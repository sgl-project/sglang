/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// JIT dispatch entry for the SM90 Q8KV8 born-fp8 q-prep kernel.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "kernel.cuh"
#include <bit>
#include <cstdint>

namespace sglang {

void qprep_bf16_fp8_dispatch(
    tvm::ffi::TensorView q_nope,
    tvm::ffi::TensorView w_kc,
    tvm::ffi::TensorView q_rope,
    tvm::ffi::TensorView out,
    int32_t num_heads) {
  using namespace host;

  constexpr int64_t kNLora = qprep_sm90::QprepBf16Fp8Kernel<128>::N_OUT;
  constexpr int64_t kRopeDim = qprep_sm90::QprepBf16Fp8Kernel<128>::ROPE;
  constexpr int64_t kOutDim = kNLora + kRopeDim;

  CHECK_HOST(num_heads > 0) << num_heads;

  auto T = SymbolicSize{"num_tokens"};
  auto H = SymbolicSize{"num_heads"};
  auto K = SymbolicSize{"k_dim"};
  auto device = SymbolicDevice{};
  H.set_value(num_heads);
  device.set_options<kDLCUDA>();

  TensorMatcher({T, H, K})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(q_nope);
  TensorMatcher({H, K, kNLora})  //
      .with_strides({-1, 1, -1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(w_kc);
  TensorMatcher({T, H, kRopeDim})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(q_rope);
  TensorMatcher({-1, -1, kOutDim})  //
      .with_strides({-1, -1, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(2)
      .verify(out);

  const auto num_tokens = T.unwrap();
  const auto k_dim = K.unwrap();
  const auto a_s0 = q_nope.stride(0);
  const auto a_s1 = q_nope.stride(1);
  const auto b_s0 = w_kc.stride(0);
  const auto b_s2 = w_kc.stride(2);
  const auto r_s0 = q_rope.stride(0);
  const auto r_s1 = q_rope.stride(1);
  const auto o_s0 = out.stride(0);
  const auto o_s1 = out.stride(1);

  CHECK_HOST(num_tokens > 0) << num_tokens;
  CHECK_HOST(k_dim == 128 || k_dim == 192) << k_dim;
  CHECK_HOST(out.size(0) >= num_tokens) << out.size(0) << ' ' << num_tokens;
  CHECK_HOST(out.size(1) >= num_heads) << out.size(1) << ' ' << num_heads;

  // load_a_tile issues 16B cp.async zfill for all 128 rows even when T == 1.
  CHECK_HOST(a_s0 % 8 == 0) << a_s0;
  // w_kc is K-contiguous (dim 1), so check its 16B alignment explicitly on dims 0 and 2.
  CHECK_HOST(std::bit_cast<uintptr_t>(w_kc.data_ptr()) % 16 == 0);
  CHECK_HOST((num_heads == 1 || b_s0 % 8 == 0) && b_s2 % 8 == 0) << b_s0 << ' ' << b_s2;

  const auto rope_vec16 = (std::bit_cast<uintptr_t>(q_rope.data_ptr()) % 16 == 0) &&
                          (num_tokens == 1 || r_s0 % 8 == 0) && (num_heads == 1 || r_s1 % 8 == 0);
  const auto out_vec16 = (std::bit_cast<uintptr_t>(out.data_ptr()) % 16 == 0) && (num_tokens == 1 || o_s0 % 16 == 0) &&
                         (num_heads == 1 || o_s1 % 16 == 0);

  QprepBf16Fp8Sm90Params params;
  params.num_tokens = static_cast<int>(num_tokens);
  params.num_heads = static_cast<int>(num_heads);
  params.q_nope = q_nope.data_ptr();
  params.a_s0 = a_s0;
  params.a_s1 = a_s1;
  params.w_kc = w_kc.data_ptr();
  params.b_s0 = b_s0;
  params.b_s2 = b_s2;
  params.q_rope = q_rope.data_ptr();
  params.r_s0 = r_s0;
  params.r_s1 = r_s1;
  params.rope_vec16 = rope_vec16;
  params.out = out.data_ptr();
  params.o_s0 = o_s0;
  params.o_s1 = o_s1;
  params.out_vec16 = out_vec16;

  const auto dev = device.unwrap();
  if (k_dim == 128) {
    qprep_sm90::run_qprep_bf16_fp8_sm90<128>(params, dev);
  } else {
    qprep_sm90::run_qprep_bf16_fp8_sm90<192>(params, dev);
  }
}

}  // namespace sglang
