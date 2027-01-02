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
  const bf16_t* __restrict__ gate;  // [N] or a row slice of [T, H_padded]
  bf16_t* __restrict__ out;         // [N] contiguous
  uint32_t row_vecs;
  int64_t gate_stride;
};

template <int kThreads, bool kUsePDL, bool kStrided>
__global__ void mla_output_gate_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 4;
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t col = blockIdx.x * kThreads + threadIdx.x;
  if (col >= params.row_vecs) return;
  const uint32_t row = kStrided ? blockIdx.y : 0;
  const uint32_t v = row * params.row_vecs + col;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv, gv, ov;
  xv.load(params.x, v);
  gv.load(params.gate + row * params.gate_stride, col);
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
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto N = N_.unwrap();
    RuntimeCheck(N <= UINT32_MAX, "input too large");
    const bool strided = gate.ndim() == 2;
    if (strided) {
      TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(gate);
      RuntimeCheck(gate.size(0) <= 65535 && gate.size(0) * gate.size(1) == N, "invalid gate shape");
      RuntimeCheck(gate.stride(0) >= gate.size(1) && gate.stride(0) % 4 == 0, "invalid gate row stride");
      RuntimeCheck(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 8 == 0, "unaligned gate");
      RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0, "unaligned input");
    } else {
      TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    }
    const auto cols = static_cast<uint32_t>(strided ? gate.size(1) : N);
    RuntimeCheck(cols % 8 == 0, "row width must be divisible by 8");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .row_vecs = cols / 4,
        .gate_stride = strided ? gate.stride(0) : 0,
    };
    if (strided) {
      // Each 1536-wide TP8 row uses three 128-thread blocks.
      constexpr uint32_t threads = 128;
      const dim3 grid((params.row_vecs + threads - 1) / threads, gate.size(0));
      LaunchKernel(grid, threads, device.unwrap())
          .enable_pdl(kUsePDL)(mla_output_gate_kernel<threads, kUsePDL, true>, params);
    } else {
      const uint32_t blocks = (params.row_vecs + kThreads - 1) / kThreads;
      LaunchKernel(blocks, kThreads, device.unwrap())
          .enable_pdl(kUsePDL)(mla_output_gate_kernel<kThreads, kUsePDL, false>, params);
    }
  }
};

}  // namespace sglang
