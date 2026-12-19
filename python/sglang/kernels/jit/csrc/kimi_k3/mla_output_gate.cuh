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
  const bf16_t* __restrict__ gate;  // rows of row_vecs vectors, gate_row_vecs apart
  bf16_t* __restrict__ out;         // [N] contiguous
  uint32_t n_vecs;
  uint32_t row_vecs;       // vectors per row of x / out
  uint32_t gate_row_vecs;  // vectors between gate rows (== row_vecs when contiguous)
};

template <int kThreads, bool kUsePDL, bool kStrided>
__global__ void mla_output_gate_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 4;
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t v = blockIdx.x * kThreads + threadIdx.x;
  if (v >= params.n_vecs) return;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv, gv, ov;
  xv.load(params.x, v);
  if constexpr (kStrided) {
    const uint32_t row = v / params.row_vecs;
    gv.load(params.gate, row * params.gate_row_vecs + (v - row * params.row_vecs));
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
  static constexpr auto strided_kernel = mla_output_gate_kernel<kThreads, kUsePDL, true>;

  // gate: a flat view from the first gate row; row_vecs / gate_row_vecs in 4-element
  // vectors (the gate's row stride may exceed its width, e.g. a GEMM output slice)
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView out,
      int64_t row_vecs,
      int64_t gate_row_vecs) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto G_ = SymbolicSize{"gate_span"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({G_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(N % 8 == 0, "numel must be divisible by 8");
    if (N == 0) return;
    RuntimeCheck(row_vecs > 0 && (N / 4) % row_vecs == 0, "row_vecs must divide numel / 4");
    RuntimeCheck(gate_row_vecs >= row_vecs, "gate rows must not overlap");
    const int64_t rows = (N / 4) / row_vecs;
    RuntimeCheck(
        static_cast<int64_t>(G_.unwrap()) >= 4 * ((rows - 1) * gate_row_vecs + row_vecs),
        "gate view too short for its rows");

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / 4,
        .row_vecs = static_cast<uint32_t>(row_vecs),
        .gate_row_vecs = static_cast<uint32_t>(gate_row_vecs),
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads - 1) / kThreads;
    const auto launch = gate_row_vecs == row_vecs ? kernel : strided_kernel;
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(launch, params);
  }
};

}  // namespace sglang
