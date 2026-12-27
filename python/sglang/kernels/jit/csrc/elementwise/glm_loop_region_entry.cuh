// Single-launch fused GLM LoopLM region-entry kernel:
//   1. Fold residual:   folded = hidden + residual   (if kHasResidual)
//   2. Blend cycle:     x = cycle_input + beta * (folded - cycle_input)  (if kDoBlend)
//   3. Damp gate:       beta_out = sigmoid(dot(rms_norm(x), gate_w) + gate_b)  (if kDoGate)
//   4. Write outputs:   next_hidden = x; and cycle_input_out = x (if kDoGate, avoiding clone())
//
// Replaces 5-8 separate elementwise/norm/linear/clone kernels at each loop region boundary
// with 1 PDL-enabled kernel launch while matching PyTorch's BF16 rounding semantics.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <math.h>

namespace sglang {

namespace glm_loop_region_entry {

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kVecElems = 8;      // 16-byte uint4 = 8 bf16 elements
inline constexpr uint32_t kMaxRegPasses = 4;  // 256 * 8 * 4 = 8192 elements cached in registers

SGL_DEVICE float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, off);
  }
  return v;
}

SGL_DEVICE float block_reduce_sum(float v, float* s_buf) {
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    s_buf[warp] = v;
  }
  __syncthreads();
  float total = (threadIdx.x < (kThreads / 32)) ? s_buf[threadIdx.x] : 0.0f;
  if (warp == 0) {
    total = warp_reduce_sum(total);
    if (lane == 0) {
      s_buf[0] = total;
    }
  }
  __syncthreads();
  return s_buf[0];
}

SGL_DEVICE uint4 bf16_add_vec8(uint4 a, uint4 b) {
  uint4 r;
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 af = __bfloat1622float2(a2[i]);
    const float2 bf = __bfloat1622float2(b2[i]);
    r2[i] = __halves2bfloat162(__float2bfloat16_rn(af.x + bf.x), __float2bfloat16_rn(af.y + bf.y));
  }
  return r;
}

SGL_DEVICE uint4 bf16_blend_vec8(uint4 folded, uint4 cyc_in, float beta_f) {
  uint4 r;
  const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&folded);
  const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&cyc_in);
  __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Match PyTorch op-by-op FP32->BF16 rounding: cycle_input + beta * (folded - cycle_input).
    const float2 ff = __bfloat1622float2(f2[i]);
    const float2 cf = __bfloat1622float2(c2[i]);
    const float d0 = __bfloat162float(__float2bfloat16_rn(ff.x - cf.x));
    const float d1 = __bfloat162float(__float2bfloat16_rn(ff.y - cf.y));
    const float p0 = __bfloat162float(__float2bfloat16_rn(beta_f * d0));
    const float p1 = __bfloat162float(__float2bfloat16_rn(beta_f * d1));
    r2[i] = __halves2bfloat162(__float2bfloat16_rn(cf.x + p0), __float2bfloat16_rn(cf.y + p1));
  }
  return r;
}

template <bool kHasResidual, bool kDoBlend, bool kDoGate, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) glm_loop_region_entry_kernel(
    const bf16_t* __restrict__ hidden,
    const int64_t hidden_s0,
    const bf16_t* __restrict__ residual,
    const int64_t residual_s0,
    const bf16_t* __restrict__ cycle_input,
    const int64_t cycle_input_s0,
    const bf16_t* __restrict__ beta_in,
    const int64_t beta_in_s0,
    const bf16_t* __restrict__ gate_w,
    const bf16_t* __restrict__ gate_b,
    bf16_t* __restrict__ next_hidden,
    const int64_t next_hidden_s0,
    bf16_t* __restrict__ cycle_input_out,
    const int64_t cycle_input_out_s0,
    bf16_t* __restrict__ beta_out,
    const int64_t beta_out_s0,
    const uint32_t num_vec,
    const uint32_t D) {
  __shared__ float s_red[kThreads / 32];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const uint32_t tid = threadIdx.x;

  // Prefetch gate weights before PDL wait when D fits in registers.
  uint4 gw_reg[kMaxRegPasses];
  if constexpr (kDoGate) {
    if (num_vec <= kThreads * kMaxRegPasses) {
#pragma unroll
      for (uint32_t p = 0; p < kMaxRegPasses; ++p) {
        const uint32_t v = tid + p * kThreads;
        if (v < num_vec) {
          gw_reg[p] = *reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(v) * kVecElems);
        }
      }
    }
  }

  device::PDLWaitPrimary<kUsePDL>();

  const bf16_t* h_row = hidden + row * hidden_s0;
  const bf16_t* r_row = kHasResidual ? (residual + row * residual_s0) : nullptr;
  const bf16_t* c_row = kDoBlend ? (cycle_input + row * cycle_input_s0) : nullptr;
  bf16_t* nh_row = next_hidden + row * next_hidden_s0;
  bf16_t* co_row = kDoGate ? (cycle_input_out + row * cycle_input_out_s0) : nullptr;

  float beta_f = 0.0f;
  if constexpr (kDoBlend) {
    beta_f = __bfloat162float(beta_in[row * beta_in_s0]);
  }

  uint4 x_reg[kMaxRegPasses];
  const bool use_reg_cache = (num_vec <= kThreads * kMaxRegPasses);
  float sum_sq = 0.0f;

  if (use_reg_cache) {
#pragma unroll
    for (uint32_t p = 0; p < kMaxRegPasses; ++p) {
      const uint32_t v = tid + p * kThreads;
      if (v < num_vec) {
        uint4 x = *reinterpret_cast<const uint4*>(h_row + static_cast<size_t>(v) * kVecElems);
        if constexpr (kHasResidual) {
          const uint4 r = *reinterpret_cast<const uint4*>(r_row + static_cast<size_t>(v) * kVecElems);
          x = bf16_add_vec8(x, r);
        }
        if constexpr (kDoBlend) {
          const uint4 ci = *reinterpret_cast<const uint4*>(c_row + static_cast<size_t>(v) * kVecElems);
          x = bf16_blend_vec8(x, ci, beta_f);
        }
        *reinterpret_cast<uint4*>(nh_row + static_cast<size_t>(v) * kVecElems) = x;
        if constexpr (kDoGate) {
          *reinterpret_cast<uint4*>(co_row + static_cast<size_t>(v) * kVecElems) = x;
          x_reg[p] = x;
          const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(x2[i]);
            sum_sq += f.x * f.x + f.y * f.y;
          }
        }
      }
    }
  } else {
    for (uint32_t v = tid; v < num_vec; v += kThreads) {
      uint4 x = *reinterpret_cast<const uint4*>(h_row + static_cast<size_t>(v) * kVecElems);
      if constexpr (kHasResidual) {
        const uint4 r = *reinterpret_cast<const uint4*>(r_row + static_cast<size_t>(v) * kVecElems);
        x = bf16_add_vec8(x, r);
      }
      if constexpr (kDoBlend) {
        const uint4 ci = *reinterpret_cast<const uint4*>(c_row + static_cast<size_t>(v) * kVecElems);
        x = bf16_blend_vec8(x, ci, beta_f);
      }
      *reinterpret_cast<uint4*>(nh_row + static_cast<size_t>(v) * kVecElems) = x;
      if constexpr (kDoGate) {
        *reinterpret_cast<uint4*>(co_row + static_cast<size_t>(v) * kVecElems) = x;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(x2[i]);
          sum_sq += f.x * f.x + f.y * f.y;
        }
      }
    }
  }

  if constexpr (kDoGate) {
    const float total_sq = block_reduce_sum(sum_sq, s_red);
    // Match torch.nn.functional.rms_norm(x, (D,), eps=None) which adds finfo(float32).eps in fp32.
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + 1.1920928955078125e-7f);
    float dot = 0.0f;
    if (use_reg_cache) {
#pragma unroll
      for (uint32_t p = 0; p < kMaxRegPasses; ++p) {
        const uint32_t v = tid + p * kThreads;
        if (v < num_vec) {
          const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_reg[p]);
          const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&gw_reg[p]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(x2[i]);
            const __nv_bfloat16 n0 = __float2bfloat16_rn(xf.x * inv_rms);
            const __nv_bfloat16 n1 = __float2bfloat16_rn(xf.y * inv_rms);
            const float2 nf = __bfloat1622float2(__halves2bfloat162(n0, n1));
            const float2 wf = __bfloat1622float2(w2[i]);
            dot += nf.x * wf.x + nf.y * wf.y;
          }
        }
      }
    } else {
      for (uint32_t v = tid; v < num_vec; v += kThreads) {
        const uint4 x = *reinterpret_cast<const uint4*>(co_row + static_cast<size_t>(v) * kVecElems);
        const uint4 w = *reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(v) * kVecElems);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __bfloat1622float2(x2[i]);
          const __nv_bfloat16 n0 = __float2bfloat16_rn(xf.x * inv_rms);
          const __nv_bfloat16 n1 = __float2bfloat16_rn(xf.y * inv_rms);
          const float2 nf = __bfloat1622float2(__halves2bfloat162(n0, n1));
          const float2 wf = __bfloat1622float2(w2[i]);
          dot += nf.x * wf.x + nf.y * wf.y;
        }
      }
    }
    const float total_dot = block_reduce_sum(dot, s_red);
    if (tid == 0) {
      const float bias_f = (gate_b != nullptr) ? __bfloat162float(gate_b[0]) : 0.0f;
      const float logit_bf16 = __bfloat162float(__float2bfloat16_rn(total_dot + bias_f));
      beta_out[row * beta_out_s0] = __float2bfloat16_rn(1.0f / (1.0f + expf(-logit_bf16)));
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace glm_loop_region_entry

template <bool kHasResidual, bool kDoBlend, bool kDoGate, bool kUsePDL>
struct GlmLoopRegionEntry {
  static void
  run(const tvm::ffi::TensorView hidden,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::Optional<tvm::ffi::TensorView> cycle_input,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta_in,
      const tvm::ffi::Optional<tvm::ffi::TensorView> gate_w,
      const tvm::ffi::Optional<tvm::ffi::TensorView> gate_b,
      const tvm::ffi::TensorView next_hidden,
      const tvm::ffi::Optional<tvm::ffi::TensorView> cycle_input_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta_out) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto D = SymbolicSize{"D"};
    auto h_s0 = SymbolicSize{"h_s0"};
    auto nh_s0 = SymbolicSize{"nh_s0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, D}).with_strides({h_s0, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(
        hidden);
    TensorMatcher({M, D})
        .with_strides({nh_s0, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(next_hidden);

    const int64_t m = M.unwrap();
    const int64_t d = D.unwrap();
    CHECK_HOST(d > 0 && d % glm_loop_region_entry::kVecElems == 0) << "D must be a multiple of 8, got " << d;
    if (m == 0) {
      return;
    }

    const bf16_t* res_ptr = nullptr;
    int64_t res_s0 = 0;
    if constexpr (kHasResidual) {
      CHECK_HOST(residual.has_value()) << "residual required when kHasResidual=true";
      const auto& r = residual.value();
      auto r_s0 = SymbolicSize{"r_s0"};
      TensorMatcher({M, D})
          .with_strides({r_s0, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(r);
      res_ptr = static_cast<const bf16_t*>(r.data_ptr());
      res_s0 = r.stride(0);
    }

    const bf16_t* ci_ptr = nullptr;
    int64_t ci_s0 = 0;
    const bf16_t* bi_ptr = nullptr;
    int64_t bi_s0 = 0;
    if constexpr (kDoBlend) {
      CHECK_HOST(cycle_input.has_value() && beta_in.has_value()) << "cycle_input and beta_in required for blend";
      const auto& ci = cycle_input.value();
      const auto& bi = beta_in.value();
      auto s_ci = SymbolicSize{"ci_s0"};
      auto s_bi = SymbolicSize{"bi_s0"};
      TensorMatcher({M, D})
          .with_strides({s_ci, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(ci);
      TensorMatcher({M, 1}).with_strides({s_bi, 1}).with_dtype<bf16_t>().with_device(device).verify(bi);
      ci_ptr = static_cast<const bf16_t*>(ci.data_ptr());
      ci_s0 = ci.stride(0);
      bi_ptr = static_cast<const bf16_t*>(bi.data_ptr());
      bi_s0 = bi.stride(0);
    }

    const bf16_t* gw_ptr = nullptr;
    const bf16_t* gb_ptr = nullptr;
    bf16_t* co_ptr = nullptr;
    int64_t co_s0 = 0;
    bf16_t* bo_ptr = nullptr;
    int64_t bo_s0 = 0;
    if constexpr (kDoGate) {
      CHECK_HOST(gate_w.has_value() && cycle_input_out.has_value() && beta_out.has_value())
          << "gate_w, cycle_input_out, beta_out required for gate";
      const auto& gw = gate_w.value();
      const auto& co = cycle_input_out.value();
      const auto& bo = beta_out.value();
      auto s_co = SymbolicSize{"co_s0"};
      auto s_bo = SymbolicSize{"bo_s0"};
      TensorMatcher({1, D}).with_strides({D, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(
          gw);
      TensorMatcher({M, D})
          .with_strides({s_co, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(co);
      TensorMatcher({M, 1}).with_strides({s_bo, 1}).with_dtype<bf16_t>().with_device(device).verify(bo);
      gw_ptr = static_cast<const bf16_t*>(gw.data_ptr());
      if (gate_b.has_value()) {
        const auto& gb = gate_b.value();
        TensorMatcher({1}).with_dtype<bf16_t>().with_device(device).verify(gb);
        gb_ptr = static_cast<const bf16_t*>(gb.data_ptr());
      }
      co_ptr = static_cast<bf16_t*>(co.data_ptr());
      co_s0 = co.stride(0);
      bo_ptr = static_cast<bf16_t*>(bo.data_ptr());
      bo_s0 = bo.stride(0);
    }

    const uint32_t num_vec = static_cast<uint32_t>(d / glm_loop_region_entry::kVecElems);
    host::LaunchKernel(static_cast<uint32_t>(m), glm_loop_region_entry::kThreads, hidden.device())
        .enable_pdl(kUsePDL)(
            glm_loop_region_entry::glm_loop_region_entry_kernel<kHasResidual, kDoBlend, kDoGate, kUsePDL>,
            static_cast<const bf16_t*>(hidden.data_ptr()),
            hidden.stride(0),
            res_ptr,
            res_s0,
            ci_ptr,
            ci_s0,
            bi_ptr,
            bi_s0,
            gw_ptr,
            gb_ptr,
            static_cast<bf16_t*>(next_hidden.data_ptr()),
            next_hidden.stride(0),
            co_ptr,
            co_s0,
            bo_ptr,
            bo_s0,
            num_vec,
            static_cast<uint32_t>(d));
  }
};

}  // namespace sglang
