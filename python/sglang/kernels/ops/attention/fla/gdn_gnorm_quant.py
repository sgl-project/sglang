"""GDN prefill gated RMSNorm fused with FP8D's per-token e4m3 quant of the out_proj input
(SGLANG_Q38_GDNP_NORM_QUANT): codes and scales bit-identical to
``per_token_quant_fp8(gdn_gated_rmsnorm.gated_rmsnorm_sigmoid(x, w, z, eps))``, without the bf16 round
trip through HBM and the second launch.

A CTA owns one token (its kHeads rows of 128). Each half-warp replays gdn_gated_rmsnorm's row op sequence
(rcp sigmoid, the production default) on kHeads / kHalfWarps rows and keeps the bf16 results in registers.
The token's amax is then a CTA max (max is exact, so any order), and per_token_quant_fp8's arithmetic
follows: scale = amax / 448 and inv = 1 / scale (IEEE; 0 for a zero row), code = e4m3(clamp(y * inv)).
"""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CUDA_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

namespace sglang {

namespace gdn_gnq {

// The row arithmetic of gdn_gated_rmsnorm.py (bit-identical by construction: same ops, same order).
SGL_DEVICE float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

SGL_DEVICE float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

SGL_DEVICE float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

template <bool kRcp>
SGL_DEVICE float sigmoid(float z) {
  float t = mul_rn(z, __uint_as_float(0xBFB8AA3Bu));
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  float d = add_rn(e, 1.0f);
  float s;
  if constexpr (kRcp) {
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(d));
    if (d > 0x1p126f) asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
  } else {
    asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
  }
  return s;
}

SGL_DEVICE void widen8(const uint32_t (&v)[4], float (&f)[8]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    f[2 * q] = __uint_as_float(v[q] << 16);
    f[2 * q + 1] = __uint_as_float(v[q] & 0xffff0000u);
  }
}

SGL_DEVICE uint32_t round2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// per_token_quant_fp8's element step: value * scale_inv, clamped to +-448, cast to e4m3 (RN, satfinite).
SGL_DEVICE uint32_t quant_byte(float v, float inv) {
  using namespace device;
  const float value = v * inv;
  const fp8_e4m3_t c = static_cast<fp8_e4m3_t>(math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
  return static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&c));
}

}  // namespace gdn_gnq

struct GdnGnormQuantParams {
  const uint16_t* x;  // [T * heads, 128], row stride x_row
  const uint16_t* z;  // row (t, h) at z + t * z_tok + h * z_head
  const uint16_t* w;  // [128]
  uint8_t* q;         // [T, heads * 128] e4m3, row stride q_row
  float* s;           // [T]
  int64_t T, x_row, z_tok, z_head, q_row;
  float eps;
};

/**
 * \brief Gated RMSNorm + per-token e4m3 quant, one CTA per token.
 *
 * Half-warp hw owns heads hw, hw + kHalfWarps, ... of token blockIdx.x; all x / z loads are issued
 * before any math, as in gdn_gated_rmsnorm. The amax is a warp butterfly then a CTA max over kWarps
 * partials in shared memory.
 */
template <int kThreads, int kHeads, bool kPdl, bool kRcp>
__global__ __launch_bounds__(kThreads) void gdn_gnorm_quant_kernel(const GdnGnormQuantParams __grid_constant__ p) {
  using namespace gdn_gnq;
  constexpr int kHalfWarps = kThreads / 16;
  constexpr int kRows = kHeads / kHalfWarps;
  constexpr int kWarps = kThreads / 32;
  static_assert(kThreads % 32 == 0 && kHeads % kHalfWarps == 0, "kHeads must split evenly over half-warps");
  __shared__ float red[kWarps];
  if constexpr (kPdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane16 = static_cast<int>(threadIdx.x) & 15;
  const int c0 = lane16 * 8;
  const int hw = static_cast<int>(threadIdx.x) >> 4;
  const int64_t t = blockIdx.x;

  uint32_t wv[4];
  {
    const uint4 v = *reinterpret_cast<const uint4*>(p.w + c0);
    wv[0] = v.x, wv[1] = v.y, wv[2] = v.z, wv[3] = v.w;
  }
  uint32_t xv[kRows][4], zv[kRows][4];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int h = hw + i * kHalfWarps;
    const uint4 a = *reinterpret_cast<const uint4*>(p.x + (t * kHeads + h) * p.x_row + c0);
    const uint4 b = *reinterpret_cast<const uint4*>(p.z + t * p.z_tok + h * p.z_head + c0);
    xv[i][0] = a.x, xv[i][1] = a.y, xv[i][2] = a.z, xv[i][3] = a.w;
    zv[i][0] = b.x, zv[i][1] = b.y, zv[i][2] = b.z, zv[i][3] = b.w;
  }
  float wf[8];
  widen8(wv, wf);

  uint32_t y[kRows][4];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    float xf[8];
    widen8(xv[i], xf);
    float sq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) sq[j] = mul_rn(xf[j], xf[j]);
    const float c_lo = add_rn(add_rn(sq[0], sq[2]), add_rn(sq[4], sq[6]));
    const float c_hi = add_rn(add_rn(sq[1], sq[3]), add_rn(sq[5], sq[7]));
    float ss = add_rn(c_lo, c_hi);
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    float rstd;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(fma_rn(ss, 0.0078125f, p.eps)));
    float zf[8];
    widen8(zv[i], zf);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float y0 = mul_rn(mul_rn(mul_rn(rstd, xf[2 * q]), wf[2 * q]), sigmoid<kRcp>(zf[2 * q]));
      const float y1 = mul_rn(mul_rn(mul_rn(rstd, xf[2 * q + 1]), wf[2 * q + 1]), sigmoid<kRcp>(zf[2 * q + 1]));
      y[i][q] = round2(y0, y1);
      // per_token_quant_fp8 reads the bf16 row: |float(bf16)|.
      amax = fmaxf(amax, fabsf(__uint_as_float(y[i][q] << 16)));
      amax = fmaxf(amax, fabsf(__uint_as_float(y[i][q] & 0xffff0000u)));
    }
  }
  amax = device::warp::reduce_max(amax);  // per_token_quant_fp8's warp max (exact, so any order)
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) amax = fmaxf(amax, red[w]);

  // per_token_quant_fp8_warp_kernel: scale = max / FP8_E4M3_MAX, scale_inv = 0 for a zero row else 1 / scale.
  const float scale = amax / device::math::FP8_E4M3_MAX;
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  if (threadIdx.x == 0) p.s[t] = scale;
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int h = hw + i * kHalfWarps;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t b0 = quant_byte(__uint_as_float(y[i][q] << 16), inv);
      const uint32_t b1 = quant_byte(__uint_as_float(y[i][q] & 0xffff0000u), inv);
      const uint32_t pair = b0 | (b1 << 8);
      if (q < 2) {
        lo |= pair << (16 * q);
      } else {
        hi |= pair << (16 * (q - 2));
      }
    }
    *reinterpret_cast<uint2*>(p.q + t * p.q_row + h * 128 + c0) = make_uint2(lo, hi);
  }
  if constexpr (kPdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int kThreads, int kHeads, bool kPdl, bool kRcp>
struct GdnGnormQuant {
  static constexpr auto kernel = gdn_gnorm_quant_kernel<kThreads, kHeads, kPdl, kRcp>;

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView s,
      double eps) {
    using namespace host;
    RuntimeCheck(x.ndim() == 2 && x.size(1) == 128 && x.stride(1) == 1 && x.stride(0) % 8 == 0, "x must be [M, 128] rows");
    RuntimeCheck(z.ndim() == 3 && z.size(1) == kHeads && z.size(2) == 128 && z.stride(2) == 1, "z must be [T, kHeads, 128]");
    RuntimeCheck(z.stride(0) % 8 == 0 && z.stride(1) % 8 == 0, "z strides must keep 16-byte rows");
    RuntimeCheck(z.size(0) * kHeads == x.size(0), "x rows must be T * kHeads");
    RuntimeCheck(q.ndim() == 2 && q.size(0) == z.size(0) && q.size(1) == kHeads * 128 && q.stride(1) == 1 &&
                     q.stride(0) % 8 == 0,
                 "q must be [T, kHeads * 128] rows");
    RuntimeCheck(s.numel() == z.size(0), "s must hold T scales");
    RuntimeCheck(w.numel() == 128, "w must hold 128 elements");
    RuntimeCheck(z.size(0) < (int64_t{1} << 31), "T must fit a grid dimension");
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(z.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0,
                 "x, z, w must be 16-byte and q 8-byte aligned");
    const int64_t T = z.size(0);
    if (T == 0) return;
    const auto params = GdnGnormQuantParams{
        .x = static_cast<const uint16_t*>(x.data_ptr()),
        .z = static_cast<const uint16_t*>(z.data_ptr()),
        .w = static_cast<const uint16_t*>(w.data_ptr()),
        .q = static_cast<uint8_t*>(q.data_ptr()),
        .s = static_cast<float*>(s.data_ptr()),
        .T = T,
        .x_row = x.stride(0),
        .z_tok = z.stride(0),
        .z_head = z.stride(1),
        .q_row = q.stride(0),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(T)), kThreads, x.device()).enable_pdl(kPdl)(kernel, params);
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"gdn_gnorm_quant-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


# per_token_quant_fp8 compiles without --use_fast_math on SM100+ (its "precise_math" mode); so does this
# module, so scale = amax / 448 and 1 / scale are the same IEEE divisions.
@cache_once
def _jit_module(threads: int, heads: int, pdl: bool, rcp: bool) -> Module:
    args = make_cpp_args(threads, heads, pdl, rcp)
    return load_jit(
        "gdn_gnorm_quant",
        *args,
        cuda_files=[_source_path()],
        cuda_wrappers=[("run", f"GdnGnormQuant<{args}>::run")],
    )


def supported(x: torch.Tensor, weight: torch.Tensor, z) -> bool:
    """The prefill shape the fused launch serves: x [T * H, 128] bf16 rows, z a strided [T, H, 128] view."""
    if z is None or z.dim() != 3:
        return False
    threads = THREADS
    return (
        x.is_cuda
        and x.dim() == 2
        and x.shape[1] == 128
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and z.dtype == torch.bfloat16
        and z.shape[2] == 128
        and z.stride(2) == 1
        and z.stride(0) % 8 == 0
        and z.stride(1) % 8 == 0
        and z.data_ptr() % 16 == 0
        and z.shape[0] * z.shape[1] == x.shape[0]
        and z.shape[1] % (threads // 16) == 0
        and weight.dtype == torch.bfloat16
        and weight.numel() == 128
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


# CTA size: 16 half-warps, 3 heads each at 48 heads (SGLANG_Q38_GDNP_NORM_QUANT_THREADS to re-tune).
THREADS = int(os.environ.get("SGLANG_Q38_GDNP_NORM_QUANT_THREADS", "256"))


def gated_rmsnorm_sigmoid_quant_fp8(
    x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float,
    threads: int = 0, pdl: bool = True, rcp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(q [T, H * 128] e4m3, s [T] f32) = per_token_quant_fp8(rmsnorm(x) * weight * sigmoid(z)), z [T, H, 128].
    rcp=True is gated_rmsnorm_sigmoid's default (the production prefill norm)."""
    T, H = int(z.shape[0]), int(z.shape[1])
    q = torch.empty((T, H * 128), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((T,), dtype=torch.float32, device=x.device)
    _jit_module(threads or THREADS, H, pdl, rcp).run(x, z, weight, q, s, float(eps))
    return q, s
