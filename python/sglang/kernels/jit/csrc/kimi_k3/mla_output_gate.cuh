// K3 MLA output gate: out = bf16(bf16(x) * bf16(sigmoid(gate))), replacing
// the torch.sigmoid + mul elementwise pair (two launches, two memory passes)
// with one kernel. sigmoid is computed in fp32 and rounded to bf16 before the
// multiply, reproducing the unfused pair's double rounding bit-for-bit.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>   // For bf16_t, fp32_t, device::cast
#include <sgl_kernel/utils.cuh>  // For LaunchKernel
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct MlaOutputGateParams {
  const bf16_t* __restrict__ x;     // [N] contiguous (flattened [T, H])
  const bf16_t* __restrict__ gate;  // [N] contiguous (or 2D strided via gate_row_stride_vecs)
  bf16_t* __restrict__ out;         // [N] contiguous
  uint32_t n_vecs;
  uint32_t row_vecs;                // H / 4 (0 = 1D contiguous)
  uint32_t gate_row_stride_vecs;    // gate.stride(0) / 4
};

template <int kThreads, bool kUsePDL, bool kStridedGate>
__global__ void mla_output_gate_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 4;
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t v = blockIdx.x * kThreads + threadIdx.x;
  if (v >= params.n_vecs) return;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv, gv, ov;
  xv.load(params.x, v);
  if constexpr (kStridedGate) {
    const uint32_t row = v / params.row_vecs;
    const uint32_t col = v - row * params.row_vecs;
    gv.load(params.gate, static_cast<size_t>(row) * params.gate_row_stride_vecs + col);
  } else {
    gv.load(params.gate, v);
  }
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    // Match torch.sigmoid(bf16): fp32 sigmoid, round to bf16, then the bf16
    // multiply upcasts both operands to fp32 and rounds once more.
    const float g = cast<fp32_t>(gv[i]);
    const bf16_t s = cast<bf16_t>(activation::sigmoid<false>(g));
    ov[i] = cast<bf16_t>(cast<fp32_t>(xv[i]) * cast<fp32_t>(s));
  }
  ov.store(params.out, v);

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, bool kUsePDL>
struct MlaOutputGateKernel {
  static constexpr auto kernel = mla_output_gate_kernel<kThreads, kUsePDL, false>;
  static constexpr auto kernel_strided = mla_output_gate_kernel<kThreads, kUsePDL, true>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(N % 8 == 0, "numel must be divisible by 8");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / 4,
        .row_vecs = 0,
        .gate_row_stride_vecs = 0,
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads - 1) / kThreads;
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }

  static void run_2d(
      const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto T_ = SymbolicSize{"rows"};
    auto H_ = SymbolicSize{"cols"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({T_, H_}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto T = static_cast<uint32_t>(T_.unwrap());
    const auto H = static_cast<uint32_t>(H_.unwrap());
    const auto gstride = static_cast<uint32_t>(gate.stride(0));
    RuntimeCheck(H % 4 == 0 && gstride % 4 == 0, "cols and gate row stride must be divisible by 4");
    if (T == 0 || H == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = (T * H) / 4,
        .row_vecs = H / 4,
        .gate_row_stride_vecs = gstride / 4,
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads - 1) / kThreads;
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel_strided, params);
  }
};

}  // namespace sglang
