# SPDX-License-Identifier: Apache-2.0
"""H145 (SGLANG_OPT_H145_TERM=1): the terminal mHC layer's tail in one PDL launch.

The target's last layer finishes unfused: ``mhc_post`` (tilelang; the post mix of the reduced FFN output into the 4
residual streams, rounded to bf16), ``hc_contract`` (torch ``mean`` over the 4 streams, bf16), then the model's final
``RMSNorm`` (sglang jit ``rmsnorm_kernel``). Three launches, the torch one without PDL, ~13 us from the all-reduce end
to the lm_head start at TP8 B1 K5. This module does the three in one kernel, one CTA of 128 threads per row:

    s_o = bf16(c[o] * d + sum_i a[i, o] * b[i])         (tilelang order: mul, then fma in i order)
    z   = bf16((((0 + s_0) + s_1) + s_2) + s_3) * 0.25)  (torch mean: fp32 accumulate from 0, times 1/4)
    out = bf16((z * w) * rsqrt(sum(z^2) / 4096 + eps))   (served rmsnorm_kernel order, as H143 DFRONT reproduces it)

and writes both ``z`` (the pre-norm hidden, which the capture path keeps) and ``out``. The final norm then returns
``out`` for exactly that ``z`` (``take``). Bitwise by construction; a self-check against the stock three ops runs at
the first call outside graph capture (random inputs, the real final norm module), and any mismatch disables the path.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_H145_TERM", "0").strip() not in ("", "0")
_MAX_ROWS = int(os.environ.get("SGLANG_OPT_H145_TERM_MAX_ROWS", "32") or 32)
HID = 4096
HC = 4

_SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
#define HID 4096
#define NT 128

struct P {
  const u16* d;      // [M, HID] bf16, the reduced FFN output
  const u16* b;      // [M, 4, HID] bf16 residual streams
  const float* a;    // [M, 4, 4] comb, a[i][o] mixes stream i into stream o
  const float* c;    // [M, 4] post
  const u16* w;      // [HID] final norm weight
  u16* z;            // [M, HID] bf16 contracted (pre-norm)
  u16* out;          // [M, HID] bf16 normed
  float eps;
};

static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ uint4 ldc(const void* p) {
  uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ void stg(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// one CTA per row; thread t owns elements (i*128 + t)*16 .. +16, i = 0, 1 (the served rmsnorm decode schedule)
extern "C" __global__ void __launch_bounds__(NT, 1) h145_term(const P p) {
  __shared__ float red[NT / 32];
  const int t = threadIdx.x, row = blockIdx.x;
  u32 wv[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v0 = ldg(p.w + (i * NT + t) * 16), v1 = ldg(p.w + (i * NT + t) * 16 + 8);
    wv[8 * i + 0] = v0.x; wv[8 * i + 1] = v0.y; wv[8 * i + 2] = v0.z; wv[8 * i + 3] = v0.w;
    wv[8 * i + 4] = v1.x; wv[8 * i + 5] = v1.y; wv[8 * i + 6] = v1.z; wv[8 * i + 7] = v1.w;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  float a[4][4], c[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int o = 0; o < 4; ++o) a[i][o] = p.a[(row * 4 + i) * 4 + o];
    c[i] = p.c[row * 4 + i];
  }
  u32 dv[16], bv[4][16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const size_t e = (size_t)row * HID + (i * NT + t) * 16;
    const uint4 v0 = ldc(p.d + e), v1 = ldc(p.d + e + 8);
    dv[8 * i + 0] = v0.x; dv[8 * i + 1] = v0.y; dv[8 * i + 2] = v0.z; dv[8 * i + 3] = v0.w;
    dv[8 * i + 4] = v1.x; dv[8 * i + 5] = v1.y; dv[8 * i + 6] = v1.z; dv[8 * i + 7] = v1.w;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t f = ((size_t)row * 4 + s) * HID + (i * NT + t) * 16;
      const uint4 u0 = ldc(p.b + f), u1 = ldc(p.b + f + 8);
      bv[s][8 * i + 0] = u0.x; bv[s][8 * i + 1] = u0.y; bv[s][8 * i + 2] = u0.z; bv[s][8 * i + 3] = u0.w;
      bv[s][8 * i + 4] = u1.x; bv[s][8 * i + 5] = u1.y; bv[s][8 * i + 6] = u1.z; bv[s][8 * i + 7] = u1.w;
    }
  }
  u32 zv[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    u32 hz = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int sh = half * 16;
      const float dd = bf2f(dv[k] >> sh);
      float bb[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) bb[s] = bf2f(bv[s][k] >> sh);
      float acc = 0.f;
#pragma unroll
      for (int o = 0; o < 4; ++o) {
        float x = __fmul_rn(c[o], dd);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if POST_FMA
          x = __fmaf_rn(a[i][o], bb[i], x);
#else
          x = __fadd_rn(x, __fmul_rn(a[i][o], bb[i]));
#endif
        }
        acc = __fadd_rn(acc, bf2f(f2bf(x)));
      }
      hz |= f2bf(__fmul_rn(acc, 0.25f)) << sh;
    }
    zv[k] = hz;
  }
  // served rmsnorm order: acc0 over even, acc1 over odd elements, fma; xor-butterfly; warps in order from 0
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float e0 = bf2f(zv[k]), e1 = bf2f(zv[k] >> 16);
    acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
  }
  float sm_ = warp_sum(acc0 + acc1);
  if ((t & 31) == 0) red[t >> 5] = sm_;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w_ = 0; w_ < NT / 32; ++w_) sum += red[w_];
  const float r = rsqrtf(sum * (1.0f / (float)HID) + p.eps);
  u32 ov[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
#if NORM_ORD == 0
    const u32 lo = f2bf((bf2f(zv[k]) * bf2f(wv[k])) * r), hi = f2bf((bf2f(zv[k] >> 16) * bf2f(wv[k] >> 16)) * r);
#elif NORM_ORD == 1
    const u32 lo = f2bf((bf2f(zv[k]) * r) * bf2f(wv[k])), hi = f2bf((bf2f(zv[k] >> 16) * r) * bf2f(wv[k] >> 16));
#else
    const u32 lo = f2bf(bf2f(f2bf(bf2f(zv[k]) * r)) * bf2f(wv[k])), hi = f2bf(bf2f(f2bf(bf2f(zv[k] >> 16) * r)) * bf2f(wv[k] >> 16));
#endif
    ov[k] = lo | (hi << 16);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const size_t e = (size_t)row * HID + (i * NT + t) * 16;
    stg(p.z + e, make_uint4(zv[8 * i + 0], zv[8 * i + 1], zv[8 * i + 2], zv[8 * i + 3]));
    stg(p.z + e + 8, make_uint4(zv[8 * i + 4], zv[8 * i + 5], zv[8 * i + 6], zv[8 * i + 7]));
    stg(p.out + e, make_uint4(ov[8 * i + 0], ov[8 * i + 1], ov[8 * i + 2], ov[8 * i + 3]));
    stg(p.out + e + 8, make_uint4(ov[8 * i + 4], ov[8 * i + 5], ov[8 * i + 6], ov[8 * i + 7]));
  }
}
"""


class _P(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("d", "b", "a", "c", "w", "z", "out")] + [("eps", ctypes.c_float)]


# (POST_FMA, NORM_ORD) candidates, tried in order by the self-check; the first that is bitwise at every row count wins
_VARIANTS = ((1, 0), (0, 0), (1, 1), (0, 1), (1, 2), (0, 2))
_VARIANT = [None]


@functools.lru_cache(maxsize=None)
def _kernel(variant):
    from sgl_nvidia_mega.common import jit

    pf, no = variant
    major, minor = torch.cuda.get_device_capability()
    cubin = jit.compile_source(_SOURCE, f"h145_term_v1_f{pf}_n{no}", f"sm_{major}{minor}a",
                               ("-std=c++17", f"-DPOST_FMA={pf}", f"-DNORM_ORD={no}"))
    return jit.load(cubin, "h145_term", (128, 1, 1), 0)


def _launch(d, b, a, c, w, eps, z, out, variant=None):
    from sgl_nvidia_mega.common import jit

    k = _kernel(variant or _VARIANT[0])
    arg = _P(d=d.data_ptr(), b=b.data_ptr(), a=a.data_ptr(), c=c.data_ptr(), w=w.data_ptr(), z=z.data_ptr(),
             out=out.data_ptr(), eps=float(eps))
    jit.launch(k, (int(d.shape[0]), 1, 1), [arg], torch.cuda.current_stream().cuda_stream)


# (z, norm module, normed) of the last fused call; consumed by take()
_STASH = None
_STATE = {"checked": False, "ok": False, "hits": 0, "logged": False}


def _norm_weight_eps(norm):
    w = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if w is None or eps is None or w.dtype != torch.bfloat16 or w.numel() != HID or not w.is_contiguous():
        return None, None
    return w, float(eps)


def _shapes(hidden_states, residual, h_res, h_post):
    m = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
    if m <= 0 or m > _MAX_ROWS or hidden_states.shape[-1] != HID or hidden_states.dtype != torch.bfloat16:
        return None
    if not (hidden_states.is_cuda and hidden_states.is_contiguous()):
        return None
    if residual is None or residual.dtype != torch.bfloat16 or residual.numel() != m * HC * HID or not residual.is_contiguous():
        return None
    if h_res is None or h_post is None or h_res.dtype != torch.float32 or h_post.dtype != torch.float32:
        return None
    if h_res.numel() != m * HC * HC or h_post.numel() != m * HC or not h_res.is_contiguous() or not h_post.is_contiguous():
        return None
    return m


def _selftest(state, norm, w, eps) -> bool:
    """Random inputs at several row counts: the stock post / contract / norm vs the fused kernel, bitwise; the first
    numerically identical variant is kept."""
    res = {}
    for v in _VARIANTS:
        bad = _selftest_variant(state, norm, w, eps, v)
        res[v] = bad
        if not bad:
            _VARIANT[0] = v
            logger.info("H145 TERM self-check passed (bitwise vs mhc_post + hc_contract + final RMSNorm), variant %s", v)
            return True
    logger.warning("H145 TERM self-check FAILED for every variant (rows, z mismatches, out mismatches): %s; "
                   "fused tail disabled", res)
    return False


def _selftest_variant(state, norm, w, eps, variant):
    from sglang.kernels.ops.layernorm.mhc import hc_contract

    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(145)
    bad = []
    saved = (state.h_res, state.h_post)
    try:
        for m in (1, 2, 6, 7, 12, 24, min(32, _MAX_ROWS)):
            d = (torch.randn((m, HID), generator=g, device=dev) * 3.0).to(torch.bfloat16)
            b = (torch.randn((m, HC * HID), generator=g, device=dev) * 20.0).to(torch.bfloat16)
            a = torch.rand((m, HC, HC), generator=g, device=dev, dtype=torch.float32)
            c = torch.rand((m, HC), generator=g, device=dev, dtype=torch.float32) * 2.0
            if m == 7:
                d[0, :4] = 0.0
                d[0, 4:8] = -0.0
                b[0, :8] = -0.0
            state.h_res, state.h_post = a, c.view(m, HC, 1) if saved[1] is not None and saved[1].dim() == 3 else c
            ref_s = state.apply_post(d, b)
            ref_z = hc_contract(ref_s, HC)
            ref_o = norm(ref_z)
            if isinstance(ref_o, tuple):
                ref_o = ref_o[0]
            z = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
            o = torch.empty_like(z)
            _launch(d, b, a, c, w, eps, z, o, variant)
            torch.cuda.synchronize(dev)
            nz = int((z.view(torch.int16) != ref_z.reshape(m, HID).view(torch.int16)).sum())
            no = int((o.view(torch.int16) != ref_o.reshape(m, HID).view(torch.int16)).sum())
            if nz or no:
                bad.append((m, nz, no))
    finally:
        state.h_res, state.h_post = saved
    return bad


def try_fused(state, hidden_states, residual):
    """Called from the terminal layer's FFN update; returns z (with the normed output stashed) or None."""
    global _STASH
    _STASH = None
    norm = getattr(state, "h145_norm", None)
    if not ENABLED or norm is None:
        return None
    w, eps = _norm_weight_eps(norm)
    if w is None:
        return None
    m = _shapes(hidden_states, residual, state.h_res, state.h_post)
    if m is None:
        return None
    if not _STATE["checked"]:
        if torch.cuda.is_current_stream_capturing():
            return None
        _STATE["checked"] = True
        try:
            _STATE["ok"] = _selftest(state, norm, w, eps)
        except Exception as e:  # pragma: no cover
            logger.warning("H145 TERM self-check error (%r); fused tail disabled", e)
            _STATE["ok"] = False
    if not _STATE["ok"]:
        return None
    z = torch.empty((m, HID), dtype=torch.bfloat16, device=hidden_states.device)
    out = torch.empty_like(z)
    _launch(hidden_states, residual, state.h_res, state.h_post, w, eps, z, out)
    _STASH = (z, norm, out)
    return z


def take(hidden_states, norm):
    """The final norm's fused output for exactly this z, else None (the caller runs the norm)."""
    global _STASH
    st, _STASH = _STASH, None
    if st is None:
        return None
    z, n, out = st
    if n is not norm or hidden_states is None:
        return None
    if hidden_states is not z and not (
        hidden_states.data_ptr() == z.data_ptr() and tuple(hidden_states.shape) == tuple(z.shape)
        and hidden_states.dtype == z.dtype
    ):
        return None
    _STATE["hits"] += 1
    if not _STATE["logged"]:
        _STATE["logged"] = True
        logger.info("H145 TERM: fused terminal tail in use (rows %d)", z.shape[0])
    return out
