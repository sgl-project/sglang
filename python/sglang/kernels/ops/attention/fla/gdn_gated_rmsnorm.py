"""GDN prefill gated RMSNorm (sigmoid gate, 128-wide heads) as one CUDA launch: bit-identical
to ``_layer_norm_fwd_1pass_kernel`` (is_rms_norm, norm_before_gate, activation="sigmoid", no
bias) on the prefill rows, at about half the issued instructions and all loads in flight up front.

Each half-warp owns one row (one token-head): 16 lanes x 8 channels, as the Triton launch lays
it out, and replays its op sequence: fp32 squares, the per-thread pair tree
((s0+s2)+(s4+s6)) + ((s1+s3)+(s5+s7)), butterfly adds over lanes 8/4/2/1, fma(ss, 1/128, eps),
rsqrt.approx.ftz, (rstd * x) * w, sigmoid as 1 / (1 + ex2.approx(z * -log2 e)) with div.full,
one round to bf16. The Triton rstd output is not written (rms_norm_gated drops it).
Used only when SGLANG_GDN_PREFILL_GNORM_CUDA is set.
"""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CUDA_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

namespace sglang {

namespace gdn_gnorm {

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

// Triton's 1 / (1 + exp(-z)) on NVIDIA: ex2.approx(z * -log2 e), an fp32 add, div.full. ex2 runs .ftz:
// a subnormal input or result of ex2 only meets 1 + e, which rounds to the same value either way.
// kRcp: 1 / d as rcp.approx (div.full's value for d in [1, 2^126]; checked bitwise), div.full above.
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

}  // namespace gdn_gnorm

struct GdnGnormParams {
  const uint16_t* x;  // [M, 128], row stride x_row
  const uint16_t* z;  // row r = (t, h) = (r / heads, r % heads) at z + t * z_tok + h * z_head
  const uint16_t* w;  // [128]
  uint16_t* y;        // [M, 128] contiguous
  int64_t M, x_row, z_tok, z_head;
  int32_t heads;
  float eps;
};

/**
 * \brief Gated RMSNorm, one half-warp per 128-wide row, kRows rows per half-warp.
 *
 * Half-warp h of CTA b owns rows (b * kHalfWarps * kRows) + i * kHalfWarps + h, i < kRows, so a
 * warp's two half-warps read adjacent rows. All x / z loads of a thread are issued before any math.
 */
template <int kThreads, int kRows, int kHeads, bool kPdl, bool kRcp>
__global__ __launch_bounds__(kThreads) void gdn_gated_rmsnorm_kernel(const GdnGnormParams __grid_constant__ p) {
  using namespace gdn_gnorm;
  constexpr int kHalfWarps = kThreads / 16;
  if constexpr (kPdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane16 = static_cast<int>(threadIdx.x) & 15;
  const int c0 = lane16 * 8;
  // rows < 2^31 (host check): 32-bit row math, the token / head split a constant division.
  const uint32_t M = static_cast<uint32_t>(p.M);
  const uint32_t row0 = blockIdx.x * (kHalfWarps * kRows) + (threadIdx.x >> 4);

  uint32_t wv[4];
  {
    const uint4 t = *reinterpret_cast<const uint4*>(p.w + c0);
    wv[0] = t.x, wv[1] = t.y, wv[2] = t.z, wv[3] = t.w;
  }
  uint32_t xv[kRows][4], zv[kRows][4];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const uint32_t r = row0 + static_cast<uint32_t>(i * kHalfWarps);
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
    if (r < M) {
      const uint32_t t = r / static_cast<uint32_t>(kHeads);
      const uint32_t h = r - t * static_cast<uint32_t>(kHeads);
      a = *reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(r) * p.x_row + c0);
      b = *reinterpret_cast<const uint4*>(p.z + static_cast<int64_t>(t) * p.z_tok + static_cast<int64_t>(h) * p.z_head + c0);
    }
    xv[i][0] = a.x, xv[i][1] = a.y, xv[i][2] = a.z, xv[i][3] = a.w;
    zv[i][0] = b.x, zv[i][1] = b.y, zv[i][2] = b.z, zv[i][3] = b.w;
  }
  float wf[8];
  widen8(wv, wf);

#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    float xf[8];
    widen8(xv[i], xf);
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = mul_rn(xf[j], xf[j]);
    const float c_lo = add_rn(add_rn(s[0], s[2]), add_rn(s[4], s[6]));
    const float c_hi = add_rn(add_rn(s[1], s[3]), add_rn(s[5], s[7]));
    float ss = add_rn(c_lo, c_hi);
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    float rstd;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(fma_rn(ss, 0.0078125f, p.eps)));
    float zf[8];
    widen8(zv[i], zf);
    uint32_t out[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float y0 = mul_rn(mul_rn(mul_rn(rstd, xf[2 * q]), wf[2 * q]), sigmoid<kRcp>(zf[2 * q]));
      const float y1 = mul_rn(mul_rn(mul_rn(rstd, xf[2 * q + 1]), wf[2 * q + 1]), sigmoid<kRcp>(zf[2 * q + 1]));
      out[q] = round2(y0, y1);
    }
    const uint32_t r = row0 + static_cast<uint32_t>(i * kHalfWarps);
    if (r < M) {
      *reinterpret_cast<uint4*>(p.y + static_cast<int64_t>(r) * 128 + c0) = make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
  if constexpr (kPdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int kThreads, int kRows, int kHeads, bool kPdl, bool kRcp>
struct GdnGatedRmsnorm {
  static constexpr auto kernel = gdn_gated_rmsnorm_kernel<kThreads, kRows, kHeads, kPdl, kRcp>;

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView y,
      int64_t heads,
      double eps) {
    using namespace host;
    RuntimeCheck(x.ndim() == 2 && x.size(1) == 128 && x.stride(1) == 1 && x.stride(0) % 8 == 0, "x must be [M, 128] rows");
    RuntimeCheck(z.ndim() == 3 && z.size(2) == 128 && z.stride(2) == 1 && z.size(1) == kHeads && heads == kHeads,
                 "z must be [T, kHeads, 128]");
    RuntimeCheck(x.size(0) < (int64_t{1} << 31) - kThreads * kRows, "rows must fit 32 bits");
    RuntimeCheck(z.stride(0) % 8 == 0 && z.stride(1) % 8 == 0, "z strides must keep 16-byte rows");
    RuntimeCheck(z.size(0) * heads == x.size(0), "z rows must match x rows");
    RuntimeCheck(y.ndim() == 2 && y.size(0) == x.size(0) && y.size(1) == 128 && y.stride(0) == 128, "y must be [M, 128] contiguous");
    RuntimeCheck(w.numel() == 128, "w must hold 128 elements");
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(z.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                 "x, z, w and y must be 16-byte aligned");
    const int64_t M = x.size(0);
    if (M == 0) return;
    const auto params = GdnGnormParams{
        .x = static_cast<const uint16_t*>(x.data_ptr()),
        .z = static_cast<const uint16_t*>(z.data_ptr()),
        .w = static_cast<const uint16_t*>(w.data_ptr()),
        .y = static_cast<uint16_t*>(y.data_ptr()),
        .M = M,
        .x_row = x.stride(0),
        .z_tok = z.stride(0),
        .z_head = z.stride(1),
        .heads = static_cast<int32_t>(heads),
        .eps = static_cast<float>(eps),
    };
    constexpr int64_t kRowsPerCta = (kThreads / 16) * kRows;
    const dim3 grid(static_cast<uint32_t>((M + kRowsPerCta - 1) / kRowsPerCta));
    LaunchKernel(grid, kThreads, x.device()).enable_pdl(kPdl)(kernel, params);
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"gdn_gated_rmsnorm-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


@cache_once
def _jit_module(threads: int, rows: int, heads: int, pdl: bool, rcp: bool = False) -> Module:
    args = make_cpp_args(threads, rows, heads, pdl, rcp)
    return load_jit(
        "gdn_gated_rmsnorm",
        *args,
        cuda_files=[_source_path()],
        cuda_wrappers=[("run", f"GdnGatedRmsnorm<{args}>::run")],
    )


def supported(x: torch.Tensor, weight: torch.Tensor, z, bias, eps, group_size, norm_before_gate, activation) -> bool:
    """The prefill call shape: rows of 128, strided 3D z, bf16, sigmoid gate, no bias."""
    return (
        z is not None
        and bias is None
        and norm_before_gate
        and activation == "sigmoid"
        and (group_size is None or group_size == 128)
        and x.is_cuda
        and x.dim() == 2
        and x.shape[1] == 128
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and z.dim() == 3
        and z.dtype == torch.bfloat16
        and z.shape[2] == 128
        and z.stride(2) == 1
        and z.stride(0) % 8 == 0
        and z.stride(1) % 8 == 0
        and z.data_ptr() % 16 == 0
        and z.shape[0] * z.shape[1] == x.shape[0]
        and weight.dtype == torch.bfloat16
        and weight.numel() == 128
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def gated_rmsnorm_sigmoid(
    x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float,
    threads: int = 256, rows: int = 4, pdl: bool = True, rcp: bool = True,
) -> torch.Tensor:
    """y [M, 128] bf16 = rmsnorm(x) * weight * sigmoid(z), z a [T, heads, 128] view."""
    y = torch.empty((x.shape[0], 128), dtype=x.dtype, device=x.device)
    _jit_module(threads, rows, int(z.shape[1]), pdl, rcp).run(x, z, weight, y, int(z.shape[1]), float(eps))
    return y
