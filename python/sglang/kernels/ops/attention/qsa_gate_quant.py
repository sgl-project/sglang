"""QSA prefill output gate fused with FP8D's per-token e4m3 quant of the o_proj input
(SGLANG_Q38_GATE_QUANT, PKERN8): codes and scales bit-identical to
``per_token_quant_fp8(fused_sigmoid_mul(attn, gate, inplace=True))``, without the bf16 round trip through HBM
and the second launch.

A CTA owns one token's hidden row (heads x head_dim). Each thread loads its 16-byte chunks of attn and of the
strided gate before any math, replays _fused_sigmoid_mul_kernel's element op (fp32 attn * sigmoid(gate),
sigmoid = 1 / (1 + ex2.approx(g * -log2 e)), then RN to bf16), keeps the bf16 results in registers, and
follows per_token_quant_fp8's arithmetic: amax (exact, so any order), scale = amax / 448,
inv = 0 for a zero row else 1 / scale (IEEE), code = e4m3(clamp(y * inv)).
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

namespace qsa_gq {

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

// Triton's tl.sigmoid: 1 / (1 + exp(-g)), exp as ex2.approx of g * -log2(e); kRcp: rcp.approx + div.full past 2^126.
template <bool kRcp, bool kFtz>
SGL_DEVICE float sigmoid(float g) {
  float t = mul_rn(g, __uint_as_float(0xBFB8AA3Bu));
  float e;
  if constexpr (kFtz) {
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  } else {
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  }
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

}  // namespace qsa_gq

struct QsaGateQuantParams {
  const uint16_t* a;  // [T, H * D] bf16, row stride a_row
  const uint16_t* g;  // row (t, h) at g + t * g_tok + h * g_head, D contiguous
  uint8_t* q;         // [T, H * D] e4m3, row stride q_row
  float* s;           // [T]
  uint16_t* y;        // kStoreY only (tests): the bf16 gated output
  int64_t T, a_row, g_tok, g_head, q_row;
};

/**
 * \brief Output gate + per-token e4m3 quant, one CTA per token; kChunks 16-byte chunks (8 values) per thread.
 */
template <int kThreads, int kHidden, int kHeadDim, bool kPdl, bool kRcp, bool kFtz, bool kStoreY>
__global__ __launch_bounds__(kThreads) void qsa_gate_quant_kernel(const QsaGateQuantParams __grid_constant__ p) {
  using namespace qsa_gq;
  constexpr int kWarps = kThreads / 32;
  constexpr int kChunks = kHidden / 8 / kThreads;
  static_assert(kHidden % (8 * kThreads) == 0 && kHeadDim % 8 == 0, "hidden must split into 16-byte chunks per thread");
  __shared__ float red[kWarps];
  if constexpr (kPdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int64_t t = blockIdx.x;
  uint4 av[kChunks], gv[kChunks];
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int c = (static_cast<int>(threadIdx.x) + i * kThreads) * 8;  // column of the chunk's first value
    const int h = c / kHeadDim, d = c - h * kHeadDim;
    av[i] = *reinterpret_cast<const uint4*>(p.a + t * p.a_row + c);
    gv[i] = *reinterpret_cast<const uint4*>(p.g + t * p.g_tok + h * p.g_head + d);
  }
  uint32_t y[kChunks][4];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const uint32_t aw[4] = {av[i].x, av[i].y, av[i].z, av[i].w};
    const uint32_t gw[4] = {gv[i].x, gv[i].y, gv[i].z, gv[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float y0 = mul_rn(__uint_as_float(aw[q] << 16), sigmoid<kRcp, kFtz>(__uint_as_float(gw[q] << 16)));
      const float y1 = mul_rn(__uint_as_float(aw[q] & 0xffff0000u), sigmoid<kRcp, kFtz>(__uint_as_float(gw[q] & 0xffff0000u)));
      y[i][q] = round2(y0, y1);
      if constexpr (kStoreY) {
        const int c = (static_cast<int>(threadIdx.x) + i * kThreads) * 8 + 2 * q;
        *reinterpret_cast<uint32_t*>(p.y + t * kHidden + c) = y[i][q];
      }
      amax = fmaxf(amax, fabsf(__uint_as_float(y[i][q] << 16)));
      amax = fmaxf(amax, fabsf(__uint_as_float(y[i][q] & 0xffff0000u)));
    }
  }
  amax = device::warp::reduce_max(amax);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) amax = fmaxf(amax, red[w]);

  const float scale = amax / device::math::FP8_E4M3_MAX;
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  if (threadIdx.x == 0) p.s[t] = scale;
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int c = (static_cast<int>(threadIdx.x) + i * kThreads) * 8;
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
    *reinterpret_cast<uint2*>(p.q + t * p.q_row + c) = make_uint2(lo, hi);
  }
  if constexpr (kPdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int kThreads, int kHidden, int kHeadDim, bool kPdl, bool kRcp, bool kFtz, bool kStoreY>
struct QsaGateQuant {
  static constexpr auto kernel = qsa_gate_quant_kernel<kThreads, kHidden, kHeadDim, kPdl, kRcp, kFtz, kStoreY>;

  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView g,
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView y) {
    using namespace host;
    RuntimeCheck(a.ndim() == 2 && a.size(1) == kHidden && a.stride(1) == 1 && a.stride(0) % 8 == 0, "a must be [T, hidden] rows");
    RuntimeCheck(g.ndim() == 3 && g.size(0) == a.size(0) && g.size(1) * g.size(2) == kHidden && g.size(2) == kHeadDim &&
                     g.stride(2) == 1 && g.stride(0) % 8 == 0 && g.stride(1) % 8 == 0,
                 "g must be a [T, H, head_dim] view with 16-byte rows");
    RuntimeCheck(q.ndim() == 2 && q.size(0) == a.size(0) && q.size(1) == kHidden && q.stride(1) == 1 && q.stride(0) % 8 == 0,
                 "q must be [T, hidden] rows");
    RuntimeCheck(s.numel() == a.size(0), "s must hold T scales");
    RuntimeCheck(!kStoreY || (y.ndim() == 2 && y.size(0) == a.size(0) && y.size(1) == kHidden && y.stride(0) == kHidden && y.stride(1) == 1),
                 "y must be [T, hidden] contiguous");
    RuntimeCheck(a.size(0) < (int64_t{1} << 31), "T must fit a grid dimension");
    RuntimeCheck(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(g.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0,
                 "a, g must be 16-byte and q 8-byte aligned");
    const int64_t T = a.size(0);
    if (T == 0) return;
    const auto params = QsaGateQuantParams{
        .a = static_cast<const uint16_t*>(a.data_ptr()),
        .g = static_cast<const uint16_t*>(g.data_ptr()),
        .q = static_cast<uint8_t*>(q.data_ptr()),
        .s = static_cast<float*>(s.data_ptr()),
        .y = static_cast<uint16_t*>(y.data_ptr()),
        .T = T,
        .a_row = a.stride(0),
        .g_tok = g.stride(0),
        .g_head = g.stride(1),
        .q_row = q.stride(0),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(T)), kThreads, a.device()).enable_pdl(kPdl)(kernel, params);
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"qsa_gate_quant-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


# Compiled like per_token_quant_fp8 (no --use_fast_math on SM100+), so amax / 448 and 1 / scale are IEEE divisions.
@cache_once
def _jit_module(threads: int, hidden: int, head_dim: int, pdl: bool, rcp: bool, ftz: bool, store_y: bool) -> Module:
    args = make_cpp_args(threads, hidden, head_dim, pdl, rcp, ftz, store_y)
    return load_jit(
        "qsa_gate_quant",
        *args,
        cuda_files=[_source_path()],
        cuda_wrappers=[("run", f"QsaGateQuant<{args}>::run")],
    )


THREADS = 128
# Triton lowers tl.sigmoid to ex2.approx.f32 + div.full.f32 here (gq1 PTX). The .ftz ex2 gives the same sigmoid for every
# input (it differs only on denormal t or e, where 1 + e is 1 either way) and is faster; rcp.approx is test-only.
RCP = False
FTZ = True


def supported(a: torch.Tensor, gate) -> bool:
    """attn [T, H * D] bf16 rows and the strided [T, H, D] gate view the prefill path hands fused_sigmoid_mul."""
    if gate is None or gate.dim() != 3 or a.dim() != 2:
        return False
    hidden = a.shape[1]
    return (
        a.is_cuda
        and a.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and a.stride(1) == 1
        and a.stride(0) % 8 == 0
        and a.data_ptr() % 16 == 0
        and gate.shape[0] == a.shape[0]
        and gate.shape[1] * gate.shape[2] == hidden
        and gate.stride(2) == 1
        and gate.stride(0) % 8 == 0
        and gate.stride(1) % 8 == 0
        and gate.data_ptr() % 16 == 0
        and gate.shape[2] % 8 == 0
        and hidden % (8 * THREADS) == 0
    )


def sigmoid_mul_quant_fp8(
    a: torch.Tensor, gate: torch.Tensor, threads: int = 0, pdl: bool = True, rcp=None, ftz=None, y=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(q [T, H * D] e4m3, s [T] f32) = per_token_quant_fp8(a * sigmoid(gate)), gate a [T, H, D] view.
    y (tests): a [T, H * D] bf16 tensor that also receives the gated output."""
    T, hidden = int(a.shape[0]), int(a.shape[1])
    q = torch.empty((T, hidden), dtype=torch.float8_e4m3fn, device=a.device)
    s = torch.empty((T,), dtype=torch.float32, device=a.device)
    _jit_module(threads or THREADS, hidden, int(gate.shape[2]), pdl, RCP if rcp is None else rcp,
                FTZ if ftz is None else ftz, y is not None).run(a, gate, q, s, s if y is None else y)
    return q, s
