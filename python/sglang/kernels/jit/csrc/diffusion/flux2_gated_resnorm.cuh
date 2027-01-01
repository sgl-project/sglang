// Bit-exact gated residual + LayerNorm + adaLN modulation.
//
// The D=2048, D=3072, D=4096, and D=6144 kernels reproduce both the eager bf16 residual
// update and PyTorch's 128-thread vectorized LayerNorm Welford tree.
// Unsupported shapes stay on the existing unfused model path.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>

namespace sglang {

namespace flux2_gated_resnorm {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / device::kWarpThreads;
constexpr int kVecElems = 4;

static_assert(kWarps == 4);

struct Params {
  void* output;
  void* residual_out;
  const void* update;
  const void* residual;
  const void* gate;
  const void* scale;
  const void* shift;
  int64_t gate_row_stride;
  int64_t scale_row_stride;
  uint32_t tokens_per_batch;
  float eps;
};

struct WelfordState {
  float mean;
  float m2;
  float count;
};

SGL_DEVICE float reciprocal_nr(float x) {
  float out;
  asm volatile(
      "{\n\t"
      ".reg .f32 e, e2;\n\t"
      "rcp.approx.f32 %0, %1;\n\t"
      "fma.rn.f32 e, %1, %0, 0fBF800000;\n\t"
      "sub.ftz.f32 e2, 0f80000000, e;\n\t"
      "fma.rn.f32 %0, %0, e2, %0;\n\t"
      "}"
      : "=&f"(out)
      : "f"(x));
  return out;
}

SGL_DEVICE float div_rn(float numerator, float denominator) {
  float out;
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(numerator), "f"(denominator));
  return out;
}

SGL_DEVICE WelfordState welford_push(WelfordState state, float value, float inv_count) {
  const float delta = __fsub_rn(value, state.mean);
  const float mean = __fmaf_rn(delta, inv_count, state.mean);
  const float centered = __fsub_rn(value, mean);
  return WelfordState{mean, __fmaf_rn(delta, centered, state.m2), state.count};
}

SGL_DEVICE WelfordState welford_combine(WelfordState lower, WelfordState upper) {
  const float count = __fadd_rn(upper.count, lower.count);
  if (count <= 0.0f) {
    return WelfordState{0.0f, 0.0f, count};
  }
  const float coefficient = reciprocal_nr(count);
  const float delta = __fsub_rn(lower.mean, upper.mean);
  const float lower_fraction = __fmul_rn(coefficient, lower.count);
  const float delta_squared = __fmul_rn(delta, delta);
  const float upper_fraction = __fmul_rn(upper.count, coefficient);
  const float m2_sum = __fadd_rn(upper.m2, lower.m2);
  const float lower_weighted_mean = __fmul_rn(lower_fraction, lower.mean);
  const float mean = __fmaf_rn(upper.mean, upper_fraction, lower_weighted_mean);
  const float upper_delta_squared = __fmul_rn(upper.count, delta_squared);
  const float m2 = __fmaf_rn(lower_fraction, upper_delta_squared, m2_sum);
  return WelfordState{mean, m2, count};
}

SGL_DEVICE WelfordState warp_welford(WelfordState state, int lane) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const WelfordState upper{
        __shfl_down_sync(0xffffffffu, state.mean, offset),
        __shfl_down_sync(0xffffffffu, state.m2, offset),
        __shfl_down_sync(0xffffffffu, state.count, offset),
    };
    if (lane < offset) {
      state = welford_combine(state, upper);
    }
  }
  return state;
}

template <int kHidden, bool kHasShift = true, bool kWriteResidual = true>
__global__ void kernel(const Params __grid_constant__ params) {
  static_assert(kHidden == 2048 || kHidden == 3072 || kHidden == 4096 || kHidden == 6144);
  constexpr int kIterations = kHidden / (kThreads * kVecElems);
  constexpr bool kCacheResidualInRegs = !kWriteResidual || kHidden == 3072;
  using namespace device;
  using Vec = AlignedVector<bf16_t, kVecElems>;

  const int tid = threadIdx.x;
  const int lane = tid & int(kWarpThreads - 1);
  const int warp = tid >> 5;
  const int64_t batch_idx = int64_t(blockIdx.y);
  const int64_t row_idx =
      kHasShift ? int64_t(blockIdx.x) : (batch_idx * int64_t(params.tokens_per_batch) + int64_t(blockIdx.x));
  const int64_t row_offset = row_idx * kHidden;
  const bf16_t* gate_row =
      static_cast<const bf16_t*>(params.gate) + (kHasShift ? int64_t(0) : batch_idx * params.gate_row_stride);
  const bf16_t* scale_row =
      static_cast<const bf16_t*>(params.scale) + (kHasShift ? int64_t(0) : batch_idx * params.scale_row_stride);

  WelfordState state{0.0f, 0.0f, 0.0f};
  Vec residual_cache[kCacheResidualInRegs ? kIterations : 1];

#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int64_t offset = row_offset + iteration * 512 + tid * kVecElems;
    const int gate_offset = iteration * 512 + tid * kVecElems;
    Vec update;
    Vec residual;
    Vec gate;
    Vec residual_out;
    update.load(static_cast<const bf16_t*>(params.update) + offset);
    residual.load(static_cast<const bf16_t*>(params.residual) + offset);
    gate.load(gate_row + gate_offset);
#pragma unroll
    for (int element = 0; element < kVecElems; ++element) {
      // Match residual_gate_add: bf16-round the product before the add.
      const bf16_t product =
          static_cast<bf16_t>(__fmul_rn(static_cast<float>(update[element]), static_cast<float>(gate[element])));
      const bf16_t updated =
          static_cast<bf16_t>(__fadd_rn(static_cast<float>(residual[element]), static_cast<float>(product)));
      residual_out[element] = updated;
      state = welford_push(state, static_cast<float>(updated), 1.0f / float(iteration * kVecElems + element + 1));
    }
    if constexpr (kCacheResidualInRegs) {
      residual_cache[iteration] = residual_out;
    }
    if constexpr (kWriteResidual) {
      residual_out.store(static_cast<bf16_t*>(params.residual_out) + offset);
    }
  }

  state.count = float(kIterations * kVecElems);
  // Match aten LayerNorm's four-warp tree: (0,2), (1,3), then (0,1).
  state = warp_welford(state, lane);
  __shared__ WelfordState warp_states[kWarps];
  __shared__ float shared_mean;
  __shared__ float shared_rstd;
  if (lane == 0) {
    warp_states[warp] = state;
  }
  __syncthreads();
  if (tid == 0) {
    const WelfordState pair02 = welford_combine(warp_states[0], warp_states[2]);
    const WelfordState pair13 = welford_combine(warp_states[1], warp_states[3]);
    const WelfordState total = welford_combine(pair02, pair13);
    shared_mean = total.mean;
    shared_rstd = rsqrtf(__fadd_rn(div_rn(total.m2, float(kHidden)), params.eps));
  }
  __syncthreads();

#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int64_t offset = row_offset + iteration * 512 + tid * kVecElems;
    const int modulation_offset = iteration * 512 + tid * kVecElems;
    Vec scale;
    Vec shift;
    Vec residual_out;
    Vec output;
    scale.load(scale_row + modulation_offset);
    if constexpr (kHasShift) {
      shift.load(static_cast<const bf16_t*>(params.shift) + modulation_offset);
    }
    if constexpr (kCacheResidualInRegs) {
      residual_out = residual_cache[iteration];
    } else {
      residual_out.load(static_cast<const bf16_t*>(params.residual_out) + offset);
    }
#pragma unroll
    for (int element = 0; element < kVecElems; ++element) {
      // Match aten's bf16 LayerNorm output, then eager adaLN's bf16 rounding
      // after 1+scale, multiply, and optional shift addition.
      const bf16_t normalized = static_cast<bf16_t>(
          __fmul_rn(__fsub_rn(static_cast<float>(residual_out[element]), shared_mean), shared_rstd));
      const bf16_t one_plus_scale = static_cast<bf16_t>(__fadd_rn(1.0f, static_cast<float>(scale[element])));
      const bf16_t scaled =
          static_cast<bf16_t>(__fmul_rn(static_cast<float>(normalized), static_cast<float>(one_plus_scale)));
      if constexpr (kHasShift) {
        output[element] =
            static_cast<bf16_t>(__fadd_rn(static_cast<float>(scaled), static_cast<float>(shift[element])));
      } else {
        output[element] = scaled;
      }
    }
    output.store(static_cast<bf16_t*>(params.output) + offset);
  }
}

template <int kHidden>
struct Kernel {
  static bool
  run(tvm::ffi::TensorView output,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      double eps) {
    using namespace host;
    auto rows = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    if constexpr (kHidden == 2048) {
      // Anima's cached modulation rows are singleton-dimension chunk views.
      // Accept their original shapes and validate the vector loads before launch.
      try {
        TensorMatcher({1, rows, kHidden})
            .with_dtype<bf16_t>()
            .with_device(device)
            .ensure_alignment(32)
            .verify(output)
            .verify(residual_out)
            .verify(residual)
            .verify(update);
        TensorMatcher({1, 1, kHidden})
            .with_dtype<bf16_t>()
            .with_device(device)
            .ensure_alignment(32)
            .verify(gate)
            .verify(scale)
            .verify(shift);
      } catch (const PanicError&) {
        return false;
      }
      if (rows.unwrap() == 0) return false;
    } else {
      TensorMatcher({rows, kHidden})
          .with_dtype<bf16_t>()
          .with_device(device)
          .verify(output)
          .verify(residual_out)
          .verify(residual)
          .verify(update);
      TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(gate).verify(scale).verify(shift);
    }
    RuntimeCheck(rows.unwrap() > 0, "rows must be positive");
    RuntimeCheck(rows.unwrap() <= int64_t(UINT32_MAX), "rows out of range");

    const auto params = Params{
        .output = output.data_ptr(),
        .residual_out = residual_out.data_ptr(),
        .update = update.data_ptr(),
        .residual = residual.data_ptr(),
        .gate = gate.data_ptr(),
        .scale = scale.data_ptr(),
        .shift = shift.data_ptr(),
        .gate_row_stride = 0,
        .scale_row_stride = 0,
        .tokens_per_batch = static_cast<uint32_t>(rows.unwrap()),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(rows.unwrap()), kThreads, device.unwrap())(kernel<kHidden, true, true>, params);
    return true;
  }
};

template <int kHidden>
struct ScaleOnlyKernel {
  template <bool kWriteResidual>
  static void run_impl(
      tvm::ffi::TensorView output,
      void* residual_out_ptr,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      double eps,
      int64_t batch_size,
      int64_t token_count,
      DLDevice dev) {
    using namespace host;
    RuntimeCheck(batch_size > 0 && batch_size <= 65535, "batch out of range");
    RuntimeCheck(token_count > 0 && token_count <= int64_t(UINT32_MAX), "tokens out of range");
    const auto params = Params{
        .output = output.data_ptr(),
        .residual_out = residual_out_ptr,
        .update = update.data_ptr(),
        .residual = residual.data_ptr(),
        .gate = gate.data_ptr(),
        .scale = scale.data_ptr(),
        .shift = nullptr,
        .gate_row_stride = batch_size > 1 ? gate.stride(0) : 0,
        .scale_row_stride = batch_size > 1 ? scale.stride(0) : 0,
        .tokens_per_batch = static_cast<uint32_t>(token_count),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(token_count), static_cast<uint32_t>(batch_size)), kThreads, dev)(
        kernel<kHidden, false, kWriteResidual>, params);
  }

  static void run_with_residual(
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;
    auto batch = SymbolicSize{"batch"};
    auto tokens = SymbolicSize{"tokens"};
    auto gate_stride = SymbolicSize{"gate_stride"};
    auto scale_stride = SymbolicSize{"scale_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({batch, tokens, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(output)
        .verify(residual_out)
        .verify(residual)
        .verify(update);
    TensorMatcher({batch, 1, kHidden})
        .with_strides({gate_stride, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(gate);
    TensorMatcher({batch, 1, kHidden})
        .with_strides({scale_stride, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(scale);

    run_impl<true>(
        output,
        residual_out.data_ptr(),
        residual,
        update,
        gate,
        scale,
        eps,
        batch.unwrap(),
        tokens.unwrap(),
        device.unwrap());
  }

  static void run_output_only(
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      double eps) {
    using namespace host;
    auto batch = SymbolicSize{"batch"};
    auto tokens = SymbolicSize{"tokens"};
    auto gate_stride = SymbolicSize{"gate_stride"};
    auto scale_stride = SymbolicSize{"scale_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({batch, tokens, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(output)
        .verify(residual)
        .verify(update);
    TensorMatcher({batch, 1, kHidden})
        .with_strides({gate_stride, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(gate);
    TensorMatcher({batch, 1, kHidden})
        .with_strides({scale_stride, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(scale);

    run_impl<false>(
        output, nullptr, residual, update, gate, scale, eps, batch.unwrap(), tokens.unwrap(), device.unwrap());
  }
};

}  // namespace flux2_gated_resnorm

}  // namespace sglang
