// Test kernel for test_cuda_graph_release.py: a SiLU-and-mul with the ABI and
// launch rule of sglang::act_and_mul_kernel, built into its own JIT library so
// a test can load and unload it.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace lu_release_test {

// Byte-for-byte the layout of sglang::ActivationParams.
struct ActivationParams {
  const void *__restrict__ input;
  void *__restrict__ out;
  uint32_t hidden_dim;
  uint32_t num_tokens;
  const int32_t *__restrict__ expert_ids;
  uint32_t expert_step;
  float clamp_limit;
  const int32_t *__restrict__ sorted_token_ids;
  const int32_t *__restrict__ num_tokens_post_padded;
  uint32_t num_valid_tokens;
};

// kHiddenIsInput: hidden_dim carries the input width (2 * hidden): the same ABI
// with another meaning of one argument.
template <typename T, bool kUsePDL, bool kHiddenIsInput>
__global__ void
silu_and_mul_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  const uint64_t hidden =
      kHiddenIsInput ? params.hidden_dim / 2 : params.hidden_dim;
  const uint64_t total = static_cast<uint64_t>(params.num_tokens) * hidden;
  const auto *input = static_cast<const T *>(params.input);
  auto *out = static_cast<T *>(params.out);
  PDLWaitPrimary<kUsePDL>();
  for (uint64_t i =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    const uint64_t token = i / hidden, col = i - token * hidden;
    const float gate = device::cast<fp32_t>(input[token * 2 * hidden + col]);
    const float up =
        device::cast<fp32_t>(input[token * 2 * hidden + hidden + col]);
    out[i] = device::cast<T>(device::activation::silu<true>(gate) * up);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL> struct Run {
  static constexpr auto kVecSize = device::kMaxVecBytes / sizeof(T);
  static constexpr auto kBlockSize = 256u;

  template <bool kHiddenIsInput>
  static void launch(const tvm::ffi::TensorView input,
                     const tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto D_in = SymbolicSize{"input_width"};
    auto D_out = SymbolicSize{"output_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({N, D_out}).with_dtype<T>().with_device(device_).verify(out);
    TensorMatcher({N, D_in}).with_dtype<T>().with_device(device_).verify(input);
    const auto hidden = static_cast<uint32_t>(D_out.unwrap());
    const auto tokens = static_cast<uint32_t>(N.unwrap());
    if (tokens == 0)
      return;
    RuntimeCheck(hidden * 2 == D_in.unwrap() && hidden % kVecSize == 0,
                 "invalid activation dimension");
    const auto blocks =
        div_ceil(static_cast<uint32_t>(static_cast<uint64_t>(tokens) *
                                       (hidden / kVecSize)),
                 kBlockSize);
    const auto params =
        ActivationParams{.input = input.data_ptr(),
                         .out = out.data_ptr(),
                         .hidden_dim = kHiddenIsInput ? hidden * 2 : hidden,
                         .num_tokens = tokens,
                         .expert_ids = nullptr,
                         .expert_step = 1};
    LaunchKernel(blocks, kBlockSize, device_.unwrap())
        .enable_pdl(kUsePDL)(silu_and_mul_kernel<T, kUsePDL, kHiddenIsInput>,
                             params);
  }

  static void run(const tvm::ffi::TensorView input,
                  const tvm::ffi::TensorView out) {
    launch<false>(input, out);
  }

  static void run_input_width(const tvm::ffi::TensorView input,
                              const tvm::ffi::TensorView out) {
    launch<true>(input, out);
  }
};

} // namespace lu_release_test
} // namespace sglang
