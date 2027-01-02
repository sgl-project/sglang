// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "sol_attn2_sm100/prep.cuh"
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sglang {

namespace sol_attn2_sm100::detail {

struct AuxStreamState {
  cudaStream_t st_v = nullptr;
  cudaEvent_t ev_in = nullptr;
  cudaEvent_t ev_v = nullptr;
};

inline AuxStreamState& get_aux_stream(int device_id) {
  static std::mutex mu;
  static std::unordered_map<int, AuxStreamState> states;
  std::lock_guard<std::mutex> lock(mu);
  auto& st = states[device_id];
  if (st.st_v == nullptr) {
    CHECK_CUDA(cudaStreamCreateWithFlags(&st.st_v, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&st.ev_in, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&st.ev_v, cudaEventDisableTiming));
  }
  return st;
}

}  // namespace sol_attn2_sm100::detail

/**
 * \brief Sol-Attn2 SM100a input quantization and routing-moment kernels.
 */
struct SolAttn2Sm100PrepKernel {
  static void prep(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      tvm::ffi::TensorView q4_pack,
      tvm::ffi::TensorView k64_data,
      tvm::ffi::TensorView sfk64,
      tvm::ffi::TensorView v64t_pack,
      tvm::ffi::TensorView v64_bar,
      tvm::ffi::TensorView kc256,
      tvm::ffi::TensorView vc4t) {
    using namespace host;
    namespace detail = sol_attn2_sm100::detail;

    auto Tq = SymbolicSize{"t_q"};
    auto Tk = SymbolicSize{"t_k"};
    auto H = SymbolicSize{"heads"};
    auto NQ = SymbolicSize{"nq"};
    auto NB64 = SymbolicSize{"nb64"};
    auto NB256x4 = SymbolicSize{"nb256x4"};
    auto NB_A256 = SymbolicSize{"nb_a256"};
    auto NB_A128 = SymbolicSize{"nb_a128"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({1, Tq, H, 128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({1, Tk, H, 128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k)
        .verify(v);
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
    TensorMatcher({H, NB64, 128})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(v64_bar);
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

    const int64_t t_q = Tq.unwrap();
    const int64_t t_k = Tk.unwrap();
    const int64_t h = H.unwrap();
    const int64_t nq = div_ceil<int64_t>(t_q, 128);
    const int64_t nb64 = div_ceil<int64_t>(t_k, 64);
    const int64_t nb256 = div_ceil<int64_t>(t_k, 256);
    const int64_t nb_a256 = div_ceil<int64_t>(nb64, 256);
    const int64_t nb_a128 = div_ceil<int64_t>(nb64, 128);

    CHECK_HOST(h > 0 && h <= 65535) << "heads must be in [1, 65535], got " << h;
    CHECK_HOST(t_q > 0 && t_q <= (1LL << 31) - 256) << "t_q out of range: " << t_q;
    CHECK_HOST(t_k > 0 && t_k <= (1LL << 31) - 256) << "t_k out of range: " << t_k;
    CHECK_HOST(h * nq < (1LL << 31)) << "heads * nq overflows int32";
    CHECK_HOST(
        NQ.unwrap() == nq && NB64.unwrap() == nb64 && NB256x4.unwrap() == nb256 * 4 && NB_A256.unwrap() == nb_a256 &&
        NB_A128.unwrap() == nb_a128)
        << "workspace dimensions do not match (t_q, t_k)";

    const DLDevice dev = device.unwrap();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    auto& aux = detail::get_aux_stream(dev.device_id);

    // Overlap V64 -> VC4T on aux stream alongside K64 -> Q4 on caller stream.
    // KC256 tail zeroing in prep_kc_vc4t writes only blk >= nb64, disjoint from prep_k64.
    CHECK_CUDA(cudaEventRecord(aux.ev_in, stream));
    CHECK_CUDA(cudaStreamWaitEvent(aux.st_v, aux.ev_in, 0));
    detail::prep_v64_kernel<<<dim3(static_cast<uint32_t>(nb256 * 4), static_cast<uint32_t>(h)), 256, 0, aux.st_v>>>(
        static_cast<const bf16_t*>(v.data_ptr()),
        static_cast<uint8_t*>(v64t_pack.data_ptr()),
        static_cast<bf16_t*>(v64_bar.data_ptr()),
        static_cast<int>(t_k),
        static_cast<int>(h),
        static_cast<int>(nb64),
        static_cast<int>(nb256));
    detail::prep_kc_vc4t_kernel<<<dim3(static_cast<uint32_t>(nb_a256), static_cast<uint32_t>(h)), 256, 0, aux.st_v>>>(
        static_cast<const bf16_t*>(v64_bar.data_ptr()),
        static_cast<uint8_t*>(kc256.data_ptr()),
        static_cast<uint8_t*>(vc4t.data_ptr()),
        static_cast<int>(nb64),
        static_cast<int>(nb_a256),
        static_cast<int>(nb_a128));
    CHECK_CUDA(cudaEventRecord(aux.ev_v, aux.st_v));
    detail::prep_k64_kernel<<<dim3(static_cast<uint32_t>(nb64), static_cast<uint32_t>(h)), 256, 0, stream>>>(
        static_cast<const bf16_t*>(k.data_ptr()),
        static_cast<uint8_t*>(k64_data.data_ptr()),
        static_cast<uint8_t*>(sfk64.data_ptr()),
        static_cast<uint8_t*>(kc256.data_ptr()),
        static_cast<int>(t_k),
        static_cast<int>(h),
        static_cast<int>(nb64),
        static_cast<int>(nb256),
        static_cast<int>(nb_a256));
    detail::prep_q4_and_q8bar_kernel<<<dim3(static_cast<uint32_t>(4 * nq), static_cast<uint32_t>(h)), 128, 0, stream>>>(
        static_cast<const bf16_t*>(q.data_ptr()),
        static_cast<uint8_t*>(q4_pack.data_ptr()),
        static_cast<int>(t_q),
        static_cast<int>(h),
        static_cast<int>(nq));
    CHECK_CUDA(cudaStreamWaitEvent(stream, aux.ev_v, 0));
    CHECK_CUDA(cudaGetLastError()) << "sol_attn2_sm100 prep launch";
  }

  static void decode_mean(
      const tvm::ffi::TensorView q4_pack,
      const tvm::ffi::TensorView kc256,
      tvm::ffi::TensorView qc,
      tvm::ffi::TensorView kc,
      int64_t t_q) {
    using namespace host;
    namespace detail = sol_attn2_sm100::detail;

    auto H = SymbolicSize{"heads"};
    auto NQ = SymbolicSize{"nq"};
    auto NG = SymbolicSize{"nb_a256"};
    auto NB = SymbolicSize{"nb64"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({H, NQ, 11264})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q4_pack);
    TensorMatcher({H, NG, 18432})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(kc256);
    TensorMatcher({H, NQ, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(qc);
    TensorMatcher({H, NB, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(kc);

    const int64_t h = H.unwrap();
    const int64_t nq = NQ.unwrap();
    const int64_t ng = NG.unwrap();
    const int64_t nb = NB.unwrap();
    CHECK_HOST(h > 0 && h <= 65535 && nb > 0 && nb <= 33554432) << "invalid heads/nb64";
    CHECK_HOST(
        ng == div_ceil<int64_t>(nb, 256) && t_q > 0 && t_q <= (1LL << 31) - 256 && nq == div_ceil<int64_t>(t_q, 128))
        << "inconsistent decode_mean shapes";

    const DLDevice dev = device.unwrap();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    const dim3 grid(
        static_cast<uint32_t>(div_ceil<int64_t>(nq, 4) + div_ceil<int64_t>(nb, 16)), static_cast<uint32_t>(h));
    detail::decode_groups_mean_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(q4_pack.data_ptr()),
        static_cast<const uint8_t*>(kc256.data_ptr()),
        static_cast<float*>(qc.data_ptr()),
        static_cast<float*>(kc.data_ptr()),
        static_cast<int>(nq),
        static_cast<int>(ng),
        static_cast<int>(nb),
        static_cast<int>(t_q));
    CHECK_CUDA(cudaGetLastError()) << "sol_attn2_sm100 decode_mean launch";
  }

  static bool center_keys(tvm::ffi::TensorView kc, tvm::ffi::TensorView mu) {
    using namespace host;
    namespace detail = sol_attn2_sm100::detail;

    auto H = SymbolicSize{"heads"};
    auto NB = SymbolicSize{"nb64"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({H, NB, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(kc);
    TensorMatcher({H, 1, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(mu);
    CHECK_HOST(kc.data_ptr() != mu.data_ptr()) << "kc and mu must not alias";

    const int64_t h = H.unwrap();
    const int64_t nb = NB.unwrap();
    if (!(h > 0 && h <= 64 && ((nb >= 64 && nb <= 640) || (nb >= 1021 && nb <= 1536)))) {
      return false;
    }
    const DLDevice dev = device.unwrap();
    const int major = runtime::get_cc_major(dev.device_id);
    const int minor = runtime::get_cc_minor(dev.device_id);
    if (major != 10 || minor != 0) {
      return false;
    }
    const float factor = static_cast<float>(h * 128) / static_cast<float>(h * 128 * nb);
    const dim3 grid(16, static_cast<uint32_t>(h));
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    if (nb <= 640) {
      detail::prep_center_keys_kernel<false><<<grid, dim3(8, 16), 0, stream>>>(
          static_cast<float*>(kc.data_ptr()), static_cast<float*>(mu.data_ptr()), static_cast<int>(nb), factor);
    } else {
      const int parts = static_cast<int>(div_ceil<int64_t>(nb, 64));
      const int sms = static_cast<int>(runtime::get_sm_count(dev.device_id));
      int max_threads = 0;
      CHECK_CUDA(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev.device_id));
      const int target = sms * (max_threads / 128);
      if ((target + static_cast<int>(h) - 1) / static_cast<int>(h) < parts) {
        return false;
      }
      detail::prep_center_keys_kernel<true><<<grid, dim3(8, static_cast<uint32_t>(4 * parts)), 0, stream>>>(
          static_cast<float*>(kc.data_ptr()), static_cast<float*>(mu.data_ptr()), static_cast<int>(nb), factor);
    }
    CHECK_CUDA(cudaGetLastError()) << "sol_attn2_sm100 center_keys launch";
    return true;
  }

  static void moment_dots(
      const tvm::ffi::TensorView qc,
      const tvm::ffi::TensorView mu,
      const tvm::ffi::TensorView qcov,
      tvm::ffi::TensorView q8_mu) {
    using namespace host;
    namespace detail = sol_attn2_sm100::detail;

    auto H = SymbolicSize{"heads"};
    auto NQ = SymbolicSize{"nq"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({H, NQ, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(qc)
        .verify(qcov);
    TensorMatcher({H, 1, 128})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(mu);
    TensorMatcher({H, NQ, 2})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(q8_mu);

    const int64_t h = H.unwrap();
    const int64_t nq = NQ.unwrap();
    const int64_t rows = h * nq;
    CHECK_HOST(h > 0 && nq > 0 && rows <= 2147483647LL) << "invalid moment_dots shape";

    const DLDevice dev = device.unwrap();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    detail::prep_moment_dots_kernel<<<static_cast<uint32_t>(div_ceil<int64_t>(rows, 8)), 256, 0, stream>>>(
        static_cast<const float*>(qc.data_ptr()),
        static_cast<const float*>(mu.data_ptr()),
        static_cast<const float*>(qcov.data_ptr()),
        reinterpret_cast<float2*>(q8_mu.data_ptr()),
        static_cast<int>(nq),
        static_cast<int>(rows));
    CHECK_CUDA(cudaGetLastError()) << "sol_attn2_sm100 moment_dots launch";
  }
};

}  // namespace sglang
