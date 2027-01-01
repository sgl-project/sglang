// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "sol_attn2_sm100/core.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>

static_assert(SGL_CUDA_ARCH == 1000, "sol_attn2_sm100 requires SM100a (B200)");

namespace sglang {

namespace sol_attn2_sm100::detail {

template <bool kDumpState>
inline void launch_core(
    const tvm::ffi::TensorView q4_pack,
    const tvm::ffi::TensorView k64_data,
    const tvm::ffi::TensorView sfk64,
    const tvm::ffi::TensorView v64t_pack,
    const tvm::ffi::TensorView kc256,
    const tvm::ffi::TensorView vc4t,
    const tvm::ffi::TensorView q8_mu,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ctr,
    uint32_t* state_words_ptr,
    float* state_basis_ptr,
    float* state_denom_ptr,
    int64_t t_q,
    int64_t t_k,
    int64_t prefix_tokens,
    double beta,
    DLDevice dev) {
  using namespace host;
  const int64_t h = q4_pack.size(0);
  const int64_t nq = q4_pack.size(1);
  const int64_t nb64 = div_ceil<int64_t>(t_k, 64);
  const int64_t nb256 = div_ceil<int64_t>(t_k, 256);
  const int64_t nb_a256 = div_ceil<int64_t>(nb64, 256);
  const int64_t nb_a128 = div_ceil<int64_t>(nb64, 128);
  const int sink_blks64 = static_cast<int>(div_ceil<int64_t>(prefix_tokens, 64));

  runtime::set_max_dynamic_smem_per_device<f4_sol_aas_true512_kernel<kDumpState>>(dev, kCoreSmemBytes);
  const uint32_t sms = runtime::get_sm_count(dev.device_id);
  const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(sms, h * nq));
  auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));

  f4_sol_aas_true512_kernel<kDumpState><<<grid, 512, kCoreSmemBytes, stream>>>(
      static_cast<const uint8_t*>(q4_pack.data_ptr()),
      static_cast<const uint8_t*>(k64_data.data_ptr()),
      static_cast<const uint8_t*>(sfk64.data_ptr()),
      static_cast<const uint8_t*>(v64t_pack.data_ptr()),
      static_cast<const uint8_t*>(kc256.data_ptr()),
      static_cast<const uint8_t*>(vc4t.data_ptr()),
      static_cast<const float*>(q8_mu.data_ptr()),
      static_cast<bf16_t*>(out.data_ptr()),
      state_words_ptr,
      state_basis_ptr,
      state_denom_ptr,
      static_cast<int32_t*>(ctr.data_ptr()),
      static_cast<int>(t_q),
      static_cast<int>(t_k),
      static_cast<int>(h),
      static_cast<int>(nq),
      static_cast<int>(nb64),
      static_cast<int>(nb256),
      static_cast<int>(nb_a256),
      static_cast<int>(nb_a128),
      sink_blks64,
      static_cast<float>(beta));
  CHECK_CUDA(cudaGetLastError()) << "sol_attn2_sm100 core launch";
}

inline DLDevice verify_core_inputs(
    const tvm::ffi::TensorView q4_pack,
    const tvm::ffi::TensorView k64_data,
    const tvm::ffi::TensorView sfk64,
    const tvm::ffi::TensorView v64t_pack,
    const tvm::ffi::TensorView kc256,
    const tvm::ffi::TensorView vc4t,
    const tvm::ffi::TensorView q8_mu,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ctr,
    int64_t t_q,
    int64_t t_k,
    int64_t prefix_tokens,
    double beta) {
  using namespace host;

  CHECK_HOST(t_q > 0 && t_q <= (1LL << 31) - 256) << "t_q out of range: " << t_q;
  CHECK_HOST(t_k > 0 && t_k <= (1LL << 31) - 256) << "t_k out of range: " << t_k;
  CHECK_HOST(prefix_tokens >= 0 && prefix_tokens <= t_k)
      << "prefix must be in [0, t_k], got " << prefix_tokens << " for t_k=" << t_k;
  CHECK_HOST(std::isfinite(beta) && std::abs(beta) <= 1.0e10) << "beta must be finite with |beta| <= 1e10";

  auto H = SymbolicSize{"heads"};
  auto NQ = SymbolicSize{"nq"};
  auto NB64 = SymbolicSize{"nb64"};
  auto NB256x4 = SymbolicSize{"nb256x4"};
  auto NB_A256 = SymbolicSize{"nb_a256"};
  auto NB_A128 = SymbolicSize{"nb_a128"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({H, NQ, 11264})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(q4_pack);
  TensorMatcher({H, NB256x4, 4096})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(k64_data);
  TensorMatcher({H, NB64, 512})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(sfk64);
  TensorMatcher({H, NB256x4, 4608})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(v64t_pack);
  TensorMatcher({H, NB_A256, 18432})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(kc256);
  TensorMatcher({H, NB_A128, 9216})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(vc4t);
  TensorMatcher({H, NQ, 2})  //
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(q8_mu);
  TensorMatcher({1, t_q, H, 128})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({2})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(ctr);

  const int64_t h = H.unwrap();
  const int64_t nq = div_ceil<int64_t>(t_q, 128);
  const int64_t nb64 = div_ceil<int64_t>(t_k, 64);
  const int64_t nb256 = div_ceil<int64_t>(t_k, 256);
  const int64_t nb_a256 = div_ceil<int64_t>(nb64, 256);
  const int64_t nb_a128 = div_ceil<int64_t>(nb64, 128);

  CHECK_HOST(h > 0 && h <= 65535) << "heads must be in [1, 65535], got " << h;
  CHECK_HOST(h * nq < (1LL << 31)) << "heads * nq overflows int32";
  CHECK_HOST(
      NQ.unwrap() == nq && NB64.unwrap() == nb64 && NB256x4.unwrap() == nb256 * 4 && NB_A256.unwrap() == nb_a256 &&
      NB_A128.unwrap() == nb_a128)
      << "workspace dimensions do not match (t_q, t_k)";
  return device.unwrap();
}

}  // namespace sol_attn2_sm100::detail

/**
 * \brief Persistent 4-bit Sol-Attn2 core without state output (SM100a).
 */
template <bool kDumpState>
struct SolAttn2Sm100Deploy {
  static_assert(!kDumpState);

  static void
  run(const tvm::ffi::TensorView q4_pack,
      const tvm::ffi::TensorView k64_data,
      const tvm::ffi::TensorView sfk64,
      const tvm::ffi::TensorView v64t_pack,
      const tvm::ffi::TensorView kc256,
      const tvm::ffi::TensorView vc4t,
      const tvm::ffi::TensorView q8_mu,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ctr,
      int64_t t_q,
      int64_t t_k,
      int64_t prefix_tokens,
      double beta) {
    namespace detail = sol_attn2_sm100::detail;
    const DLDevice dev = detail::verify_core_inputs(
        q4_pack, k64_data, sfk64, v64t_pack, kc256, vc4t, q8_mu, out, ctr, t_q, t_k, prefix_tokens, beta);
    detail::launch_core<false>(
        q4_pack,
        k64_data,
        sfk64,
        v64t_pack,
        kc256,
        vc4t,
        q8_mu,
        out,
        ctr,
        nullptr,
        nullptr,
        nullptr,
        t_q,
        t_k,
        prefix_tokens,
        beta,
        dev);
  }
};

/**
 * \brief Persistent 4-bit Sol-Attn2 core emitting packed mask, basis, and denominator.
 */
template <bool kDumpState>
struct SolAttn2Sm100State {
  static_assert(kDumpState);

  static void
  run(const tvm::ffi::TensorView q4_pack,
      const tvm::ffi::TensorView k64_data,
      const tvm::ffi::TensorView sfk64,
      const tvm::ffi::TensorView v64t_pack,
      const tvm::ffi::TensorView kc256,
      const tvm::ffi::TensorView vc4t,
      const tvm::ffi::TensorView q8_mu,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ctr,
      tvm::ffi::TensorView state_words,
      tvm::ffi::TensorView state_basis,
      tvm::ffi::TensorView state_denom,
      int64_t t_q,
      int64_t t_k,
      int64_t prefix_tokens,
      double beta) {
    using namespace host;
    namespace detail = sol_attn2_sm100::detail;
    const DLDevice dev = detail::verify_core_inputs(
        q4_pack, k64_data, sfk64, v64t_pack, kc256, vc4t, q8_mu, out, ctr, t_q, t_k, prefix_tokens, beta);

    const int64_t h = q4_pack.size(0);
    const int64_t nq = q4_pack.size(1);
    const int64_t nb64 = div_ceil<int64_t>(t_k, 64);
    const int64_t word_stride = div_ceil<int64_t>(nb64, 32);

    TensorMatcher({h, nq, word_stride})  //
        .with_dtype<uint32_t>()
        .with_device(dev)
        .verify(state_words);
    TensorMatcher({h, t_q})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .verify(state_basis)
        .verify(state_denom);

    detail::launch_core<true>(
        q4_pack,
        k64_data,
        sfk64,
        v64t_pack,
        kc256,
        vc4t,
        q8_mu,
        out,
        ctr,
        static_cast<uint32_t*>(state_words.data_ptr()),
        static_cast<float*>(state_basis.data_ptr()),
        static_cast<float*>(state_denom.data_ptr()),
        t_q,
        t_k,
        prefix_tokens,
        beta,
        dev);
  }
};

}  // namespace sglang
