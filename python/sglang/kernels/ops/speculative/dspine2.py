# SPDX-License-Identifier: Apache-2.0
# Adapted from Tencent/DSpine (commit 63d70e56a381c0e11c648a1a57746f9bbdb273a7).

"""Hardware-Adaptive FP8/BF16 & Triton Operator Suite for Qwen4-DSpine2 (SM80..SM120, TP=1..16).

All kernels are 100% CUDA-Graph safe (zero host-device syncs, static buffer friendly):
  1. `FP8LinearWeight`: Runtime-probed multi-arch W8A8 FP8 E4M3 wrapper (`sglang.kernels.ops.gemm.fp8_scaled_mm`
     / `sgl_kernel.fp8_scaled_mm` with clean SM80/SM86 BF16 fallback) + producer-fused dynamic FP8 quant.
  2. Fused Entry & Pre-Folded 5-Layer Target Context (`_aux5_rmsnorm_kernel`, `_slot_init_assemble_with_ctx0_kernel`).
  3. SM-Count & Shared-Memory-Adaptive Split-K (`1..32`) Indirect Paged QSA Flash-GQA supporting:
     - `TP = 1, 2, 4, 8, 16` head sharding (`N_QH`, `N_KVH`, `G_PER_KV`),
     - `NHD` and `HND` paged KV pool layouts,
     - `BF16`, scaled `FP8` (`k_scale`/`v_scale`), `FP4-E4M3-Block16`, `NVFP4`, and `FP4-MX-Block16` KV pools
       with zero intermediate KV gather or dequant workspace.
  4. Tensor-Core CLSM GDN Reader (`_gdn_conv4_silu_l2norm_prep_kernel`, `_gdn_state_wy7_gated_norm_kernel`)
     supporting `TP = 1..16` sharded Mamba pools (`FP32` or `BF16`) + exact 7x7 nilpotent WY inverse.
  5. Single-Launch QSP-Bridge 8-Head Causal ALiBi Spine + Recurrent Gate (`_qsp_spine7_fused_kernel`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _cuda_fp8_ops():
    try:
        import sgl_kernel
    except ImportError:
        sgl_kernel = None
    try:
        from sglang.kernels.ops.gemm import fp8_scaled_mm
    except ImportError:
        fp8_scaled_mm = None
    return sgl_kernel, fp8_scaled_mm


# ============================================================================
# 1. Runtime-Probed Multi-Arch FP8 Weight Wrapper & Triton Quant Fallback
# ============================================================================

_FP8_MM_DEVICE_CACHE: Dict[Tuple[str, int], str] = {}


@triton.jit
def _per_token_quant_fp8_triton_kernel(
    x_ptr,  # [M, K] bf16 contiguous
    xq_ptr,  # [M, K] fp8e4nv contiguous
    sc_ptr,  # [M, 1] fp32 contiguous
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * K
    amax = 0.0
    for st in range(0, K, BLOCK_K):
        offs = st + tl.arange(0, BLOCK_K)
        mk = offs < K
        xf = tl.load(x_ptr + base + offs, mask=mk, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xf), axis=0))
    sc = tl.maximum(amax / 448.0, 1.0e-12)
    tl.store(sc_ptr + pid, sc)
    for st in range(0, K, BLOCK_K):
        offs = st + tl.arange(0, BLOCK_K)
        mk = offs < K
        xf = tl.load(x_ptr + base + offs, mask=mk, other=0.0).to(tl.float32)
        yq = tl.minimum(tl.maximum(xf / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(xq_ptr + base + offs, yq, mask=mk)


def _quant_per_token_fp8(x2: torch.Tensor, xq: torch.Tensor, xs: torch.Tensor) -> None:
    _sgl_kernel, _ = _cuda_fp8_ops()
    if _sgl_kernel is not None and hasattr(_sgl_kernel, "sgl_per_token_quant_fp8"):
        _sgl_kernel.sgl_per_token_quant_fp8(x2, xq, xs)
        return
    M, K = x2.shape
    blk = 2048 if K >= 2048 else triton.next_power_of_2(K)
    _per_token_quant_fp8_triton_kernel[(M,)](
        x2, xq, xs, K=K, BLOCK_K=blk, num_warps=4 if blk <= 1024 else 8
    )


def _resolve_fp8_mm_backend(device: torch.device) -> str:
    """Probe actual FP8 rowwise GEMM execution once per device (`SM89+`)."""
    if device.type != "cuda":
        return "none"
    key = (device.type, int(device.index or 0))
    cached = _FP8_MM_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached

    major, minor = torch.cuda.get_device_capability(device)
    if not (major >= 9 or (major == 8 and minor >= 9)):
        _FP8_MM_DEVICE_CACHE[key] = "none"
        return "none"

    a = torch.zeros((16, 64), device=device, dtype=torch.float8_e4m3fn)
    b_row = torch.zeros((32, 64), device=device, dtype=torch.float8_e4m3fn)
    b_col = b_row.t()
    sa = torch.ones((16, 1), device=device, dtype=torch.float32)
    sb = torch.ones((1, 32), device=device, dtype=torch.float32)

    _sgl_kernel, _sglang_fp8_scaled_mm = _cuda_fp8_ops()
    for name, fn in (
        ("sglang", _sglang_fp8_scaled_mm),
        (
            "sgl_kernel",
            getattr(_sgl_kernel, "fp8_scaled_mm", None)
            if _sgl_kernel is not None
            else None,
        ),
    ):
        if fn is None:
            continue
        try:
            out = fn(a, b_col, sa, sb, torch.bfloat16)
            if out.shape == (16, 32):
                _FP8_MM_DEVICE_CACHE[key] = name
                return name
        except Exception:
            continue

    _FP8_MM_DEVICE_CACHE[key] = "none"
    return "none"


@dataclass
class FP8LinearWeight:
    """Holds one contiguous `[N, K]` FP8 tensor whose `.t()` view is col-major `[K, N]`."""

    w_fp8_row: Optional[torch.Tensor]  # [N, K] float8_e4m3fn contiguous
    w_fp8_col: Optional[torch.Tensor]  # [K, N] col-major view (stride = (1, K))
    scale_1d: Optional[torch.Tensor]  # [N] fp32
    scale_2d: Optional[torch.Tensor]  # [1, N] fp32
    w_bf16: Optional[torch.Tensor]  # [N, K] bf16 (kept only when use_fp8=False)
    out_features: int
    in_features: int
    use_fp8: bool
    backend: str = "none"

    @classmethod
    def from_bf16(cls, w: torch.Tensor, *, use_fp8: bool = True) -> FP8LinearWeight:
        w_c = w.detach().to(torch.bfloat16).contiguous()
        N, K = w_c.shape
        backend = (
            _resolve_fp8_mm_backend(w_c.device)
            if (use_fp8 and w_c.device.type == "cuda" and (N % 16 == 0) and (K % 16 == 0))
            else "none"
        )
        if backend == "none":
            return cls(None, None, None, None, w_c, N, K, False, "none")
        sc = (w_c.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
        w_q = (
            (w_c.float() / sc[:, None])
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        return cls(w_q, w_q.t(), sc, sc.view(1, N), None, N, K, True, backend)


def linear_fp8_or_bf16(
    x_bf16: Optional[torch.Tensor],
    w: FP8LinearWeight,
    *,
    x_fp8: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    scratch_fp8: Optional[torch.Tensor] = None,
    scratch_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not w.use_fp8:
        assert x_bf16 is not None and w.w_bf16 is not None
        return F.linear(x_bf16, w.w_bf16)

    _sgl_kernel, _sglang_fp8_scaled_mm = _cuda_fp8_ops()
    mm_fn = (
        _sglang_fp8_scaled_mm if w.backend == "sglang" else _sgl_kernel.fp8_scaled_mm
    )
    if x_fp8 is not None and x_scale is not None:
        orig_shape = x_fp8.shape[:-1]
        M = x_fp8.numel() // w.in_features
        out = mm_fn(
            x_fp8.view(M, w.in_features),
            w.w_fp8_col,
            x_scale.view(M, 1),
            w.scale_2d,
            torch.bfloat16,
        )
        return out.view(*orig_shape, w.out_features)

    assert x_bf16 is not None
    orig_shape = x_bf16.shape[:-1]
    x2 = x_bf16.contiguous().reshape(-1, w.in_features)
    M = x2.shape[0]
    xq = (
        scratch_fp8.view(-1)[: M * w.in_features].view(M, w.in_features)
        if scratch_fp8 is not None
        else torch.empty_like(x2, dtype=torch.float8_e4m3fn)
    )
    xs = (
        scratch_scale[:M]
        if scratch_scale is not None
        else torch.empty((M, 1), device=x2.device, dtype=torch.float32)
    )
    _quant_per_token_fp8(x2, xq, xs)
    out = mm_fn(xq, w.w_fp8_col, xs, w.scale_2d, torch.bfloat16)
    return out.view(*orig_shape, w.out_features)


# ============================================================================
# 2. Fused RMSNorm / DFlashConv2 / SwiGLU + In-Register FP8 Quant Kernels
# ============================================================================


@triton.jit
def _rmsnorm_bf16_and_fp8_kernel(
    x_ptr,  # [N, D] bf16 (or [M, B_SRC, D] if B_DST > 0)
    w_ptr,  # [D] bf16
    out_bf16_ptr,  # [N, D] bf16 (written iff WRITE_BF16)
    out_fp8_ptr,  # [N, D] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    scale_ptr,  # [N, 1] fp32 (written iff WRITE_FP8)
    stride_xn: int,
    eps: float,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    B_SRC: tl.constexpr = 0,
    B_DST: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    if B_DST > 0:
        src_row = (pid // B_DST) * B_SRC + (pid % B_DST)
    else:
        src_row = pid
    xf = tl.load(x_ptr + src_row * stride_xn + d).to(tl.float32)
    wf = tl.load(w_ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    y_bf = (xf * inv * wf).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(out_bf16_ptr + pid * D + d, y_bf)
    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(scale_ptr + pid, sc)
        yq = tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid * D + d, yq)


@triton.jit
def _dflash_conv2_prep_steer_quant_fp8_kernel(
    hn_ptr,  # [M, B, 2048] bf16 contiguous (post input_layernorm)
    c_ptr,  # [M, B, 512] bf16 contiguous (kernel_projection(hn))
    base_ptr,  # [2, 2, 2048] bf16 contiguous
    steer_ptr,  # [M, B, 2048] bf16 contiguous (used iff HAS_STEER)
    hn_out_ptr,  # [M, B, 2048] bf16 contiguous (conv-prepared hn)
    hq_fp8_ptr,  # [M*B, 2048] fp8 (written iff WRITE_FP8; pass bf16 dummy when False)
    hq_sc_ptr,  # [M*B, 1] fp32
    hkv_fp8_ptr,  # [M*B, 2048] fp8 (written iff HAS_STEER & WRITE_FP8)
    hkv_sc_ptr,  # [M*B, 1] fp32
    B: tl.constexpr,
    HAS_STEER: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    c_base = row_idx * 512
    d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
    b0 = tl.load(base_ptr + d).to(tl.float32)
    h0 = tl.load(hn_ptr + row_idx * D + d).to(tl.float32)
    acc = (b0 + d0) * h0

    if pid_b > 0:
        d1 = tl.load(c_ptr + c_base + 128 + g).to(tl.float32)
        b1 = tl.load(base_ptr + D + d).to(tl.float32)
        h1 = tl.load(hn_ptr + (row_idx - 1) * D + d).to(tl.float32)
        acc += (b1 + d1) * h1

    hc_bf = acc.to(tl.bfloat16)
    tl.store(hn_out_ptr + row_idx * D + d, hc_bf)

    if WRITE_FP8:
        hcf = hc_bf.to(tl.float32)
        if HAS_STEER:
            stf = tl.load(steer_ptr + row_idx * D + d).to(tl.float32)
            hqf = (hcf + stf).to(tl.bfloat16).to(tl.float32)
            hkvf = (hcf + 0.5 * stf).to(tl.bfloat16).to(tl.float32)
            sc_q = tl.maximum(tl.max(tl.abs(hqf), axis=0) / 448.0, 1.0e-12)
            sc_kv = tl.maximum(tl.max(tl.abs(hkvf), axis=0) / 448.0, 1.0e-12)
            tl.store(hq_sc_ptr + row_idx, sc_q)
            tl.store(hkv_sc_ptr + row_idx, sc_kv)
            tl.store(
                hq_fp8_ptr + row_idx * D + d,
                tl.minimum(tl.maximum(hqf / sc_q, -448.0), 448.0).to(tl.float8e4nv),
            )
            tl.store(
                hkv_fp8_ptr + row_idx * D + d,
                tl.minimum(tl.maximum(hkvf / sc_kv, -448.0), 448.0).to(tl.float8e4nv),
            )
        else:
            sc_q = tl.maximum(tl.max(tl.abs(hcf), axis=0) / 448.0, 1.0e-12)
            tl.store(hq_sc_ptr + row_idx, sc_q)
            tl.store(
                hq_fp8_ptr + row_idx * D + d,
                tl.minimum(tl.maximum(hcf / sc_q, -448.0), 448.0).to(tl.float8e4nv),
            )


@triton.jit
def _dflash_conv2_finish_add_rmsnorm_kernel(
    sub_ptr,  # [M, B, 2048] bf16 contiguous (ao or mo)
    c_ptr,  # [M, B, 512] bf16 contiguous (from prepare)
    base_ptr,  # [2, 2, 2048] bf16 contiguous
    res_ptr,  # [M, B, 2048] bf16 contiguous
    extra_ptr,  # [M, 2048] bf16 (optional ctx_delta for next layer iff HAS_EXTRA)
    norm_w_ptr,  # [2048] bf16 (optional next norm weight iff DO_NORM)
    h_out_ptr,  # [M, B, 2048] bf16 (h = res + conv_finish(sub) [+ extra])
    norm_out_ptr,  # [M, B, 2048] bf16 (RMSNorm(h_out) iff DO_NORM)
    eps: float,
    B: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    DO_NORM: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    c_base = row_idx * 512 + 256
    d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
    b0 = tl.load(base_ptr + 2 * D + d).to(tl.float32)
    h0 = tl.load(sub_ptr + row_idx * D + d).to(tl.float32)
    acc = (b0 + d0) * h0

    if pid_b > 0:
        d1 = tl.load(c_ptr + c_base + 128 + g).to(tl.float32)
        b1 = tl.load(base_ptr + 3 * D + d).to(tl.float32)
        h1 = tl.load(sub_ptr + (row_idx - 1) * D + d).to(tl.float32)
        acc += (b1 + d1) * h1

    r = tl.load(res_ptr + row_idx * D + d)
    h_sum = (r + acc.to(tl.bfloat16)).to(tl.bfloat16)
    if HAS_EXTRA:
        ex = tl.load(extra_ptr + pid_m * D + d)
        h_sum = (h_sum + ex).to(tl.bfloat16)
    tl.store(h_out_ptr + row_idx * D + d, h_sum)

    if DO_NORM:
        hf = h_sum.to(tl.float32)
        nw = tl.load(norm_w_ptr + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
        tl.store(norm_out_ptr + row_idx * D + d, (hf * inv * nw).to(tl.bfloat16))


@triton.jit
def _swiglu_bf16_or_fp8_kernel(
    gu_ptr,  # [N, 2 * D_FF] bf16
    out_bf16_ptr,  # [N, D_FF] bf16 (written iff not WRITE_FP8)
    out_fp8_ptr,  # [N, D_FF] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    scale_ptr,  # [N, 1] fp32 (written iff WRITE_FP8)
    WRITE_FP8: tl.constexpr,
    D_FF: tl.constexpr,
    BLOCK_FF: tl.constexpr,
):
    pid = tl.program_id(0)
    base_in = pid * (2 * D_FF)
    base_out = pid * D_FF

    if not WRITE_FP8:
        for st in range(0, D_FF, BLOCK_FF):
            offs = st + tl.arange(0, BLOCK_FF)
            m = offs < D_FF
            g = tl.load(gu_ptr + base_in + offs, mask=m, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base_in + D_FF + offs, mask=m, other=0.0).to(
                tl.float32
            )
            act = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)
            tl.store(out_bf16_ptr + base_out + offs, act, mask=m)
    else:
        amax = 0.0
        for st in range(0, D_FF, BLOCK_FF):
            offs = st + tl.arange(0, BLOCK_FF)
            m = offs < D_FF
            g = tl.load(gu_ptr + base_in + offs, mask=m, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base_in + D_FF + offs, mask=m, other=0.0).to(
                tl.float32
            )
            act_f = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(act_f), axis=0))
        sc = tl.maximum(amax / 448.0, 1.0e-12)
        tl.store(scale_ptr + pid, sc)
        for st in range(0, D_FF, BLOCK_FF):
            offs = st + tl.arange(0, BLOCK_FF)
            m = offs < D_FF
            g = tl.load(gu_ptr + base_in + offs, mask=m, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + base_in + D_FF + offs, mask=m, other=0.0).to(
                tl.float32
            )
            act_f = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16).to(tl.float32)
            yq = tl.minimum(tl.maximum(act_f / sc, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + base_out + offs, yq, mask=m)


# ============================================================================
# 3. Fused Entry & Multi-Tap AuxNorm Kernels
# ============================================================================


@triton.jit
def _aux5_rmsnorm_kernel(
    aux_ptr,  # [M, 5, 2048] bf16
    valid_ptr,  # [M] bool
    w_ptr,  # [5, 2048] bf16
    out_ptr,  # [M, 10240] bf16
    eps: float,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)
    if not vp:
        tl.store(
            out_ptr + (pid_m * 5 + pid_t) * D + d, tl.zeros([D], dtype=tl.bfloat16)
        )
        return
    xf = tl.load(aux_ptr + (pid_m * 5 + pid_t) * D + d).to(tl.float32)
    wf = tl.load(w_ptr + pid_t * D + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    tl.store(out_ptr + (pid_m * 5 + pid_t) * D + d, (xf * inv * wf).to(tl.bfloat16))


@triton.jit
def _entry_dual_eh_norm_kernel(
    ea_ptr,  # [M, 2048] bf16 (raw E[x_a])
    hf_ptr,  # [M, 2048] bf16 (h_fused)
    valid_ptr,  # [M] bool
    mtp_ew_ptr,  # [2048] bf16
    mtp_hw_ptr,  # [2048] bf16
    si_ew_ptr,  # [2048] bf16
    si_hw_ptr,  # [2048] bf16
    mtp_cat_ptr,  # [M, 4096] bf16
    si_cat_ptr,  # [M, 4096] bf16
    anc_rms_ptr,  # [M] fp32
    eps: float,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    ef = tl.load(ea_ptr + pid * D + d).to(tl.float32)
    e_sq = tl.sum(ef * ef, axis=0) / D
    tl.store(anc_rms_ptr + pid, tl.sqrt(tl.maximum(e_sq, 1.0e-6)))

    e_inv = tl.rsqrt(e_sq + eps)
    mew = tl.load(mtp_ew_ptr + d).to(tl.float32)
    sew = tl.load(si_ew_ptr + d).to(tl.float32)
    tl.store(mtp_cat_ptr + pid * (2 * D) + d, (ef * e_inv * mew).to(tl.bfloat16))
    tl.store(si_cat_ptr + pid * (2 * D) + d, (ef * e_inv * sew).to(tl.bfloat16))

    vp = tl.load(valid_ptr + pid).to(tl.int1)
    if not vp:
        z = tl.zeros([D], dtype=tl.bfloat16)
        tl.store(mtp_cat_ptr + pid * (2 * D) + D + d, z)
        tl.store(si_cat_ptr + pid * (2 * D) + D + d, z)
        return

    hf = tl.load(hf_ptr + pid * D + d).to(tl.float32)
    h_inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    mhw = tl.load(mtp_hw_ptr + d).to(tl.float32)
    shw = tl.load(si_hw_ptr + d).to(tl.float32)
    tl.store(mtp_cat_ptr + pid * (2 * D) + D + d, (hf * h_inv * mhw).to(tl.bfloat16))
    tl.store(si_cat_ptr + pid * (2 * D) + D + d, (hf * h_inv * shw).to(tl.bfloat16))


@triton.jit
def _slot_init_assemble_with_ctx0_kernel(
    ea_ptr,  # [M, 2048] bf16
    mtp_delta_ptr,  # [M, 2048] bf16
    tail_delta_ptr,  # [M, 6, 2048] bf16
    slot_emb_ptr,  # [6, 2048] bf16
    anc_rms_ptr,  # [M] fp32
    valid_ptr,  # [M] bool
    ctx0_ptr,  # [M, 2048] bf16 (layer 0 ctx_delta)
    in_norm_w_ptr,  # [2048] bf16 (layers[0].input_layernorm.weight)
    h_out_ptr,  # [M, 7, 2048] bf16
    hn0_out_ptr,  # [M, 7, 2048] bf16 (pre-computed input_layernorm(h_0)!)
    eps: float,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)

    if pid_s == 0:
        ea = tl.load(ea_ptr + pid_m * D + d)
        if vp:
            md = tl.load(mtp_delta_ptr + pid_m * D + d)
            h_val = (ea + md).to(tl.bfloat16)
        else:
            h_val = ea
    else:
        arms = tl.load(anc_rms_ptr + pid_m)
        se = tl.load(slot_emb_ptr + (pid_s - 1) * D + d).to(tl.float32)
        if vp:
            td = tl.load(tail_delta_ptr + (pid_m * 6 + (pid_s - 1)) * D + d).to(
                tl.float32
            )
            h_val = (arms * (se + td)).to(tl.bfloat16)
        else:
            h_val = (arms * se).to(tl.bfloat16)

    if vp:
        c0 = tl.load(ctx0_ptr + pid_m * D + d)
        h_val = (h_val + c0).to(tl.bfloat16)

    out_off = (pid_m * 7 + pid_s) * D + d
    tl.store(h_out_ptr + out_off, h_val)

    hf = h_val.to(tl.float32)
    nw = tl.load(in_norm_w_ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    tl.store(hn0_out_ptr + out_off, (hf * inv * nw).to(tl.bfloat16))


# ============================================================================
# 4. Zero-Copy Split-K Indirect Paged QSA Flash-GQA (TP + BF16/FP8/FP4/HND)
# ============================================================================


@triton.jit
def _qsa_qkv_exact_prep_kernel(
    q_in_ptr,  # [M*7, stride_qm] bf16 (N_QH * 512: each head has q[256], gate[256])
    kv_in_ptr,  # [M*7, stride_kvm] bf16 (k[N_KVH*256], v[N_KVH*256] at kv_col_off)
    anc_pos_ptr,  # [M] int64
    inv_freq_ptr,  # [32] fp32
    q_norm_1p_ptr,  # [256] fp32 (1.0 + q_norm.weight)
    q_scale_1p_ptr,  # [N_QH, 256] fp32 (1.0 + q_scale[local_q_slice])
    k_norm_1p_ptr,  # [256] fp32 (1.0 + k_norm.weight)
    q_grp_out_ptr,  # [M, N_KVH, M_GRP, 256] bf16
    k_blk_out_ptr,  # [M, N_KVH, 7, 256] bf16
    v_blk_out_ptr,  # [M, N_KVH, 7, 256] bf16
    stride_qm: int,
    stride_kvm: int,
    kv_col_off: int,
    eps: float,
    N_QH: tl.constexpr = 16,
    N_KVH: tl.constexpr = 2,
    G_PER_KV: tl.constexpr = 8,
    M_GRP: tl.constexpr = 56,
):
    row = tl.program_id(0)  # in [0, M*7)
    hid = tl.program_id(1)  # 0..N_QH-1 = Q heads, N_QH..N_QH+N_KVH-1 = KV heads
    pid_m = row // 7
    pid_s = row - pid_m * 7

    pos = (tl.load(anc_pos_ptr + pid_m) + pid_s).to(tl.float32)
    r32 = tl.arange(0, 32)
    ang = pos * tl.load(inv_freq_ptr + r32)
    cos_v = tl.cos(ang)
    sin_v = tl.sin(ang)
    d256 = tl.arange(0, 256)
    tail_mk = d256 >= 64

    if hid < N_QH:
        q_base = q_in_ptr + row * stride_qm + hid * 512
        qf = tl.load(q_base + d256).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(qf * qf, axis=0) / 256.0 + eps)

        qn_all = (qf * q_inv * tl.load(q_norm_1p_ptr + d256)).to(tl.bfloat16)
        qs_w = tl.load(q_scale_1p_ptr + hid * 256 + d256).to(tl.bfloat16)

        x1 = (
            (
                tl.load(q_base + r32).to(tl.float32)
                * q_inv
                * tl.load(q_norm_1p_ptr + r32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x2 = (
            (
                tl.load(q_base + 32 + r32).to(tl.float32)
                * q_inv
                * tl.load(q_norm_1p_ptr + 32 + r32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        r1 = (x1 * cos_v - x2 * sin_v).to(tl.bfloat16) * tl.load(
            q_scale_1p_ptr + hid * 256 + r32
        ).to(tl.bfloat16)
        r2 = (x2 * cos_v + x1 * sin_v).to(tl.bfloat16) * tl.load(
            q_scale_1p_ptr + hid * 256 + 32 + r32
        ).to(tl.bfloat16)

        kvh = hid // G_PER_KV
        gsub = hid - kvh * G_PER_KV
        m_row = pid_s * G_PER_KV + gsub
        dst_q = q_grp_out_ptr + ((pid_m * N_KVH + kvh) * M_GRP + m_row) * 256
        tl.store(dst_q + d256, (qn_all * qs_w).to(tl.bfloat16), mask=tail_mk)
        tl.store(dst_q + r32, r1.to(tl.bfloat16))
        tl.store(dst_q + 32 + r32, r2.to(tl.bfloat16))
    else:
        kvh = hid - N_QH
        kv_base = kv_in_ptr + row * stride_kvm + kv_col_off
        v_off = N_KVH * 256
        kf = tl.load(kv_base + kvh * 256 + d256).to(tl.float32)
        vf = tl.load(kv_base + v_off + kvh * 256 + d256)
        k_inv = tl.rsqrt(tl.sum(kf * kf, axis=0) / 256.0 + eps)

        kn_all = (kf * k_inv * tl.load(k_norm_1p_ptr + d256)).to(tl.bfloat16)
        x1 = (
            (
                tl.load(kv_base + kvh * 256 + r32).to(tl.float32)
                * k_inv
                * tl.load(k_norm_1p_ptr + r32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x2 = (
            (
                tl.load(kv_base + kvh * 256 + 32 + r32).to(tl.float32)
                * k_inv
                * tl.load(k_norm_1p_ptr + 32 + r32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        r1 = (x1 * cos_v - x2 * sin_v).to(tl.bfloat16)
        r2 = (x2 * cos_v + x1 * sin_v).to(tl.bfloat16)

        dst_k = k_blk_out_ptr + ((pid_m * N_KVH + kvh) * 7 + pid_s) * 256
        dst_v = v_blk_out_ptr + ((pid_m * N_KVH + kvh) * 7 + pid_s) * 256
        tl.store(dst_k + d256, kn_all, mask=tail_mk)
        tl.store(dst_k + r32, r1)
        tl.store(dst_k + 32 + r32, r2)
        tl.store(dst_v + d256, vf)


@triton.jit
def _decode_fp4_nibble_e2m1(nib):
    """Exact IEEE FP32 E2M1 decode from 4-bit nibble `[0..15]` (SM80..SM120 portable)."""
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))
    )
    return tl.where((nib & 8) != 0, -mag, mag)


@triton.jit
def _decode_fp4_block16_scale(sb_u8, IS_MX_UE8M0: tl.constexpr):
    """Decode uint8 block-16 scale (either E4M3FN or UE8M0) without `fp8e4nv` IR dependency."""
    sb = sb_u8.to(tl.int32)
    if IS_MX_UE8M0:
        return (sb << 23).to(tl.float32, bitcast=True)
    s_exp = (sb >> 3) & 0xF
    s_man = (sb & 0x7).to(tl.float32)
    # Subnormal E4M3: man * 2^-9 (= 0.001953125); Normal E4M3: (1 + man/8) * 2^(exp - 7)
    s_mag = tl.where(
        s_exp == 0,
        s_man * 0.001953125,
        (1.0 + s_man * 0.125) * tl.exp2((s_exp - 7).to(tl.float32)),
    )
    # E4M3FN NaN encoding (exp=15, man=7) -> clamp to 0.0 for safety on uninitialized padding slots
    is_nan = (s_exp == 15) & ((sb & 0x7) == 7)
    s_mag = tl.where(is_nan, 0.0, s_mag)
    return tl.where((sb & 0x80) != 0, -s_mag, s_mag)


@triton.jit
def _dequant_fp4_tile_128(
    codes_u8,  # [BLOCK_N, 64] uint8
    scales_u8,  # [BLOCK_N, 8] uint8
    BLOCK_N: tl.constexpr,
    IS_MX_UE8M0: tl.constexpr,
):
    """Unpack `[BLOCK_N, 64]` packed E2M1 bytes + `[BLOCK_N, 8]` block-16 scales -> `[BLOCK_N, 128]` bf16."""
    v_lo = _decode_fp4_nibble_e2m1((codes_u8 & 0x0F).to(tl.int32))
    v_hi = _decode_fp4_nibble_e2m1((codes_u8 >> 4).to(tl.int32))
    vals_128 = tl.reshape(tl.join(v_lo, v_hi), [BLOCK_N, 128])
    sc_8 = _decode_fp4_block16_scale(scales_u8, IS_MX_UE8M0)
    sc_128 = tl.reshape(
        tl.broadcast_to(sc_8[:, :, None], [BLOCK_N, 8, 16]), [BLOCK_N, 128]
    )
    return (vals_128 * sc_128).to(tl.bfloat16)


@triton.jit
def _qsa_splitk_indirect_flash_kernel(
    q_grp_ptr,  # [M, N_KVH, M_GRP, 256] bf16
    k_pool_ptr,  # BF16/FP8 KV buffer or uint8 packed FP4 buffer
    v_pool_ptr,  # BF16/FP8 KV buffer or uint8 packed FP4 buffer
    k_scale_pool_ptr,  # uint8 block-16 scale buffer (used iff KV_QUANT_MODE > 0; dummy otherwise)
    v_scale_pool_ptr,  # uint8 block-16 scale buffer (used iff KV_QUANT_MODE > 0; dummy otherwise)
    sel_slots_ptr,  # [M, K_SEL] int32 (physical KV pool slots; valid packed at [0..sel_cnt))
    sel_cnt_ptr,  # [M] int32
    o_part_ptr,  # [total_split_rows, M_GRP, 256] fp32
    lse_part_ptr,  # [total_split_rows, M_GRP] fp32
    stride_ks: int,  # NHD: slot stride; HND: page stride
    stride_kh: int,  # head stride
    stride_kp: int,  # HND: within-page slot stride (0 for NHD)
    stride_vs: int,
    stride_vh: int,
    stride_vp: int,
    stride_kss: int,  # FP4 K scale slot/page stride
    stride_ksh: int,  # FP4 K scale head stride
    stride_ksp: int,  # FP4 K scale within-page slot stride
    stride_vss: int,
    stride_vsh: int,
    stride_vsp: int,
    stride_sel_m: int,
    k_global_scale: float,
    v_global_scale: float,
    K_SEL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_KVH: tl.constexpr = 2,
    M_GRP: tl.constexpr = 56,
    M_PAD: tl.constexpr = 64,
    IS_HND: tl.constexpr = False,
    IS_HND_SCALE: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 1,
    KV_QUANT_MODE: tl.constexpr = 0,  # 0: BF16/FP8, 1: FP4-E4M3/NVFP4, 2: FP4-MX-UE8M0
    HAS_KV_GLOBAL_SCALE: tl.constexpr = False,
    SLOT_LIMIT: tl.constexpr = 0,
):
    pid_mg = tl.program_id(0)
    pid_sk = tl.program_id(1)
    pid_m = pid_mg // N_KVH
    kvh = pid_mg - pid_m * N_KVH

    valid_cnt = tl.load(sel_cnt_ptr + pid_m)
    chunk_n = tl.cdiv(K_SEL, SPLIT_K)
    n_start = pid_sk * chunk_n
    n_end = tl.minimum(n_start + chunk_n, valid_cnt)

    offs_m = tl.arange(0, M_PAD)
    m_mask = offs_m < M_GRP
    part_idx = (pid_m * N_KVH + kvh) * SPLIT_K + pid_sk
    lse_base = lse_part_ptr + part_idx * M_GRP
    if n_start >= n_end:
        tl.store(
            lse_base + offs_m,
            tl.full([M_PAD], -1.0e30, dtype=tl.float32),
            mask=m_mask,
        )
        return

    # Fold 1/sqrt(256) * log2(e) * k_global_scale into Q once before the KV loop!
    qk_scale_log2 = 0.09016844005556021
    if HAS_KV_GLOBAL_SCALE:
        qk_scale_log2 = qk_scale_log2 * k_global_scale

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    q_base = q_grp_ptr + (pid_m * N_KVH + kvh) * (M_GRP * 256)

    q_lo = tl.load(
        q_base + offs_m[:, None] * 256 + d0[None, :], mask=m_mask[:, None], other=0.0
    )
    q_hi = tl.load(
        q_base + offs_m[:, None] * 256 + d1[None, :], mask=m_mask[:, None], other=0.0
    )
    q_lo = (q_lo.to(tl.float32) * qk_scale_log2).to(tl.bfloat16)
    q_hi = (q_hi.to(tl.float32) * qk_scale_log2).to(tl.bfloat16)

    m_max = tl.full([M_PAD], -1.0e30, dtype=tl.float32)
    l_sum = tl.zeros([M_PAD], dtype=tl.float32)
    acc_lo = tl.zeros([M_PAD, 128], dtype=tl.float32)
    acc_hi = tl.zeros([M_PAD, 128], dtype=tl.float32)

    sel_row = sel_slots_ptr + pid_m * stride_sel_m
    offs_n = tl.arange(0, BLOCK_N)
    d64_lo = tl.arange(0, 64)
    d64_hi = 64 + tl.arange(0, 64)
    d8_lo = tl.arange(0, 8)
    d8_hi = 8 + tl.arange(0, 8)

    for st in range(n_start, n_end, BLOCK_N):
        cur_n = st + offs_n
        in_rng = cur_n < n_end
        slot = tl.load(sel_row + cur_n, mask=in_rng, other=-1).to(tl.int64)
        v_ok = in_rng & (slot >= 0)
        if SLOT_LIMIT > 0:
            v_ok = v_ok & (slot < SLOT_LIMIT)
            safe_s = tl.where(v_ok, slot, 0)
        else:
            safe_s = tl.maximum(slot, 0)

        if IS_HND:
            page = safe_s // PAGE_SIZE
            poff = safe_s - page * PAGE_SIZE
            k_row_off = page * stride_ks + kvh * stride_kh + poff * stride_kp
            v_row_off = page * stride_vs + kvh * stride_vh + poff * stride_vp
        else:
            k_row_off = safe_s * stride_ks + kvh * stride_kh
            v_row_off = safe_s * stride_vs + kvh * stride_vh

        if KV_QUANT_MODE == 0:
            k_lo = tl.load(
                k_pool_ptr + k_row_off[None, :] + d0[:, None],
                mask=v_ok[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            k_hi = tl.load(
                k_pool_ptr + k_row_off[None, :] + d1[:, None],
                mask=v_ok[None, :],
                other=0.0,
            ).to(tl.bfloat16)
        else:
            if IS_HND_SCALE:
                page_sc = safe_s // PAGE_SIZE
                poff_sc = safe_s - page_sc * PAGE_SIZE
                ks_off = page_sc * stride_kss + kvh * stride_ksh + poff_sc * stride_ksp
            else:
                ks_off = safe_s * stride_kss + kvh * stride_ksh
            kb_lo = tl.load(
                k_pool_ptr + k_row_off[:, None] + d64_lo[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            kb_hi = tl.load(
                k_pool_ptr + k_row_off[:, None] + d64_hi[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            ks_lo = tl.load(
                k_scale_pool_ptr + ks_off[:, None] + d8_lo[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            ks_hi = tl.load(
                k_scale_pool_ptr + ks_off[:, None] + d8_hi[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            k_lo = tl.trans(
                _dequant_fp4_tile_128(
                    kb_lo, ks_lo, BLOCK_N=BLOCK_N, IS_MX_UE8M0=(KV_QUANT_MODE == 2)
                )
            )
            k_hi = tl.trans(
                _dequant_fp4_tile_128(
                    kb_hi, ks_hi, BLOCK_N=BLOCK_N, IS_MX_UE8M0=(KV_QUANT_MODE == 2)
                )
            )

        scores = tl.dot(q_lo, k_lo) + tl.dot(q_hi, k_hi)
        scores = tl.where(v_ok[None, :], scores, -1.0e30)

        row_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_max, row_max)
        alpha = tl.math.exp2(m_max - m_new)
        p = tl.math.exp2(scores - m_new[:, None])
        if SLOT_LIMIT > 0:
            p = tl.where(v_ok[None, :], p, 0.0)

        if KV_QUANT_MODE == 0:
            v_lo = tl.load(
                v_pool_ptr + v_row_off[:, None] + d0[None, :],
                mask=v_ok[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            v_hi = tl.load(
                v_pool_ptr + v_row_off[:, None] + d1[None, :],
                mask=v_ok[:, None],
                other=0.0,
            ).to(tl.bfloat16)
        else:
            if IS_HND_SCALE:
                page_sc = safe_s // PAGE_SIZE
                poff_sc = safe_s - page_sc * PAGE_SIZE
                vs_off = page_sc * stride_vss + kvh * stride_vsh + poff_sc * stride_vsp
            else:
                vs_off = safe_s * stride_vss + kvh * stride_vsh
            vb_lo = tl.load(
                v_pool_ptr + v_row_off[:, None] + d64_lo[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            vb_hi = tl.load(
                v_pool_ptr + v_row_off[:, None] + d64_hi[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            vs_lo = tl.load(
                v_scale_pool_ptr + vs_off[:, None] + d8_lo[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            vs_hi = tl.load(
                v_scale_pool_ptr + vs_off[:, None] + d8_hi[None, :],
                mask=v_ok[:, None],
                other=0,
            )
            v_lo = _dequant_fp4_tile_128(
                vb_lo, vs_lo, BLOCK_N=BLOCK_N, IS_MX_UE8M0=(KV_QUANT_MODE == 2)
            )
            v_hi = _dequant_fp4_tile_128(
                vb_hi, vs_hi, BLOCK_N=BLOCK_N, IS_MX_UE8M0=(KV_QUANT_MODE == 2)
            )

        p_bf = p.to(tl.bfloat16)
        acc_lo = tl.dot(p_bf, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p_bf, v_hi, acc_hi * alpha[:, None])
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        m_max = m_new

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    if HAS_KV_GLOBAL_SCALE:
        inv_l = inv_l * v_global_scale
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]
    # Natural-log LSE = m_max * ln(2) + log(l_sum)
    lse_nat = tl.where(l_sum > 0.0, m_max * 0.6931471805599453 + tl.log(l_sum), -1.0e30)

    tl.store(lse_base + offs_m, lse_nat, mask=m_mask)
    o_base = o_part_ptr + part_idx * (M_GRP * 256)
    tl.store(o_base + offs_m[:, None] * 256 + d0[None, :], o_lo, mask=m_mask[:, None])
    tl.store(o_base + offs_m[:, None] * 256 + d1[None, :], o_hi, mask=m_mask[:, None])


@triton.jit
def _qsa_combine_blk7_sink_gate_kernel(
    q_grp_ptr,  # [M, N_KVH, M_GRP, 256] bf16
    k_blk_ptr,  # [M, N_KVH, 7, 256] bf16
    v_blk_ptr,  # [M, N_KVH, 7, 256] bf16
    q_in_ptr,  # [M*7, stride_qm] bf16 (holds gate at head*512 + 256..512)
    o_part_ptr,  # [M * N_KVH * SPLIT_K, M_GRP, 256] fp32
    lse_part_ptr,  # [M * N_KVH * SPLIT_K, M_GRP] fp32
    sink_ptr,  # [N_QH] fp32
    ao_out_ptr,  # [M*7, N_QH * 256] bf16
    stats_out_ptr,  # [M*7, 2 * N_QH] fp32
    stride_qm: int,
    SPLIT_K: tl.constexpr,
    N_QH: tl.constexpr = 16,
    N_KVH: tl.constexpr = 2,
    G_PER_KV: tl.constexpr = 8,
    M_GRP: tl.constexpr = 56,
):
    row_g = tl.program_id(0)  # 0 .. M*7 - 1
    pid_h = tl.program_id(1)  # 0 .. N_QH - 1
    pid_m = row_g // 7
    s = row_g - pid_m * 7

    kvh = pid_h // G_PER_KV
    gsub = pid_h - kvh * G_PER_KV
    d = tl.arange(0, 256)
    s_sink = tl.load(sink_ptr + pid_h).to(tl.float32)

    grp_idx = pid_m * N_KVH + kvh
    q_base = q_grp_ptr + grp_idx * (M_GRP * 256)
    kb_base = k_blk_ptr + grp_idx * (7 * 256)
    vb_base = v_blk_ptr + grp_idx * (7 * 256)
    op_base = o_part_ptr + grp_idx * (SPLIT_K * M_GRP * 256)
    lp_base = lse_part_ptr + grp_idx * (SPLIT_K * M_GRP)

    m_row = s * G_PER_KV + gsub
    # 1. Combine Split-K prefix attention
    m_pre = -1.0e30
    l_pre = 0.0
    o_pre = tl.zeros([256], dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        lse_k = tl.load(lp_base + sk * M_GRP + m_row)
        if lse_k > -1.0e20:
            ok = tl.load(op_base + (sk * M_GRP + m_row) * 256 + d)
            m_new = tl.maximum(m_pre, lse_k)
            a0 = tl.exp(m_pre - m_new)
            a1 = tl.exp(lse_k - m_new)
            o_pre = o_pre * a0 + ok * a1
            l_pre = l_pre * a0 + a1
            m_pre = m_new
    if l_pre > 0.0:
        o_pre = o_pre / l_pre
        lse_pre = m_pre + tl.log(l_pre)
    else:
        lse_pre = -1.0e30

    # 2. Exact 7x7 causal in-block attention for row s over j = 0..s
    qs = tl.load(q_base + m_row * 256 + d).to(tl.float32)
    m_blk = -1.0e30
    l_blk = 0.0
    o_blk = tl.zeros([256], dtype=tl.float32)
    for j in range(0, s + 1):
        kj = tl.load(kb_base + j * 256 + d).to(tl.float32)
        vj = tl.load(vb_base + j * 256 + d).to(tl.float32)
        sc = tl.sum(qs * kj, axis=0) * 0.0625
        m_new = tl.maximum(m_blk, sc)
        a0 = tl.exp(m_blk - m_new)
        pj = tl.exp(sc - m_new)
        o_blk = o_blk * a0 + pj * vj
        l_blk = l_blk * a0 + pj
        m_blk = m_new
    o_blk = o_blk / l_blk
    lse_blk = m_blk + tl.log(l_blk)

    # 3. Merge prefix + block + sink_logits
    m_kv = tl.maximum(lse_pre, lse_blk)
    if lse_pre > -1.0e20:
        lse_kv = m_kv + tl.log(tl.exp(lse_pre - m_kv) + tl.exp(lse_blk - m_kv))
    else:
        lse_kv = lse_blk

    p_sink = tl.sigmoid(s_sink - lse_kv)
    m_all = tl.maximum(lse_kv, s_sink)
    lse_all = m_all + tl.log(tl.exp(lse_kv - m_all) + tl.exp(s_sink - m_all))

    w_pre = tl.where(lse_pre > -1.0e20, tl.exp(lse_pre - lse_all), 0.0)
    w_blk = tl.exp(lse_blk - lse_all)

    gate = tl.load(q_in_ptr + row_g * stride_qm + pid_h * 512 + 256 + d).to(tl.float32)
    ao = (w_pre * o_pre + w_blk * o_blk) * tl.sigmoid(gate)

    tl.store(ao_out_ptr + row_g * (N_QH * 256) + pid_h * 256 + d, ao.to(tl.bfloat16))
    x2 = 0.2 * lse_kv
    tanh_lse = 2.0 * tl.sigmoid(x2) - 1.0
    st_base = stats_out_ptr + row_g * (2 * N_QH)
    tl.store(st_base + pid_h, p_sink)
    tl.store(st_base + N_QH + pid_h, tanh_lse)


def choose_qsa_split_k(
    batch_size: int, num_sms: int = 78, num_kv_heads: int = 2
) -> int:
    """SM-count-adaptive Split-K (`1..32`): fills high-SM GPUs at small BS while avoiding tail waves on lower-SM GPUs."""
    base_groups = max(1, int(batch_size) * max(1, int(num_kv_heads)))
    target_ctas = max(32, int(num_sms))
    for sk in (32, 16, 8, 4, 2):
        if base_groups * sk <= target_ctas:
            return sk
    return 1


def max_qsa_split_rows(max_bs: int, num_sms: int, num_kv_heads: int = 2) -> int:
    """Exact upper bound on `batch_size * num_kv_heads * choose_qsa_split_k(batch_size)` across all `1 <= batch_size <= max_bs`."""
    return max(max(32, int(num_sms)), max(1, int(max_bs)) * max(1, int(num_kv_heads)))


# ============================================================================
# 5. Register-Resident CLSM GDN Reader (`readonly` & `7x7` Nilpotent `inblock_wy`)
# ============================================================================


@triton.jit
def _gdn_conv4_silu_l2norm_prep_kernel(
    q_draft_ptr,  # [M, 7, stride_qd] bf16 (q_draft[N_HK*128] at col 0)
    kvzab_ptr,  # [M, 7, stride_kvd] bf16 (for readonly: z; for wy: k[N_HK*128], v[N_HV*128], z[N_HV*128], ab[2*N_HV] at kv_off)
    qkv_bnd_ptr,  # [M, 3, stride_bnd] bf16 (q_bnd[N_HK*128] [, k_bnd[N_HK*128], v_bnd[N_HV*128]])
    bnd_valid_ptr,  # [M, 3] bool
    conv_w_ptr,  # [N_HK*128 or (2*N_HK+N_HV)*128, 4] bf16
    dt_bias_ptr,  # [N_HV] fp32 (used iff IS_WY)
    a_log_ptr,  # [N_HV] fp32 (used iff IS_WY)
    q_hv_out_ptr,  # [M, N_HV, 7, 128] fp32
    k_hv_out_ptr,  # [M, N_HV, 7, 128] fp32 (written iff IS_WY)
    v_hv_out_ptr,  # [M, N_HV, 7, 128] fp32 (written iff IS_WY)
    g_out_ptr,  # [M, N_HV, 7] fp32 (written iff IS_WY)
    beta_out_ptr,  # [M, N_HV, 7] fp32 (written iff IS_WY)
    stride_qd: int,
    stride_kvd: int,
    stride_bnd: int,
    kv_off: int,
    IS_WY: tl.constexpr,
    N_HV: tl.constexpr = 32,
    N_HK: tl.constexpr = 16,
):
    pid_m = tl.program_id(0)
    pid_hv = tl.program_id(1)  # 0 .. N_HV - 1
    pid_hk = pid_hv // 2  # 0 .. N_HK - 1 (rep = 2)
    d = tl.arange(0, 128)
    k_dim = N_HK * 128
    v_dim = N_HV * 128

    bv0 = tl.load(bnd_valid_ptr + pid_m * 3 + 0).to(tl.int1)
    bv1 = tl.load(bnd_valid_ptr + pid_m * 3 + 1).to(tl.int1)
    bv2 = tl.load(bnd_valid_ptr + pid_m * 3 + 2).to(tl.int1)

    q_col = pid_hk * 128 + d
    cw_q0 = tl.load(conv_w_ptr + q_col * 4 + 0).to(tl.float32)
    cw_q1 = tl.load(conv_w_ptr + q_col * 4 + 1).to(tl.float32)
    cw_q2 = tl.load(conv_w_ptr + q_col * 4 + 2).to(tl.float32)
    cw_q3 = tl.load(conv_w_ptr + q_col * 4 + 3).to(tl.float32)

    qb_base = qkv_bnd_ptr + pid_m * 3 * stride_bnd
    qm3 = tl.where(bv0, tl.load(qb_base + 0 * stride_bnd + q_col).to(tl.float32), 0.0)
    qm2 = tl.where(bv1, tl.load(qb_base + 1 * stride_bnd + q_col).to(tl.float32), 0.0)
    qm1 = tl.where(bv2, tl.load(qb_base + 2 * stride_bnd + q_col).to(tl.float32), 0.0)

    if IS_WY:
        k_col_c = k_dim + pid_hk * 128 + d
        v_col_c = 2 * k_dim + pid_hv * 128 + d
        cw_k0 = tl.load(conv_w_ptr + k_col_c * 4 + 0).to(tl.float32)
        cw_k1 = tl.load(conv_w_ptr + k_col_c * 4 + 1).to(tl.float32)
        cw_k2 = tl.load(conv_w_ptr + k_col_c * 4 + 2).to(tl.float32)
        cw_k3 = tl.load(conv_w_ptr + k_col_c * 4 + 3).to(tl.float32)
        cw_v0 = tl.load(conv_w_ptr + v_col_c * 4 + 0).to(tl.float32)
        cw_v1 = tl.load(conv_w_ptr + v_col_c * 4 + 1).to(tl.float32)
        cw_v2 = tl.load(conv_w_ptr + v_col_c * 4 + 2).to(tl.float32)
        cw_v3 = tl.load(conv_w_ptr + v_col_c * 4 + 3).to(tl.float32)

        km3 = tl.where(
            bv0, tl.load(qb_base + 0 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        km2 = tl.where(
            bv1, tl.load(qb_base + 1 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        km1 = tl.where(
            bv2, tl.load(qb_base + 2 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        vm3 = tl.where(
            bv0, tl.load(qb_base + 0 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )
        vm2 = tl.where(
            bv1, tl.load(qb_base + 1 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )
        vm1 = tl.where(
            bv2, tl.load(qb_base + 2 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )

        exp_a = tl.exp(tl.load(a_log_ptr + pid_hv))
        dtb = tl.load(dt_bias_ptr + pid_hv)

    ab_off = k_dim + 2 * v_dim
    for s in tl.static_range(7):
        row_s = pid_m * 7 + s
        q_cur = tl.load(q_draft_ptr + row_s * stride_qd + q_col).to(tl.float32)
        qc = cw_q3 * q_cur + cw_q2 * qm1 + cw_q1 * qm2 + cw_q0 * qm3
        q_silu = qc * tl.sigmoid(qc)
        q_l2 = q_silu * tl.rsqrt(tl.sum(q_silu * q_silu, axis=0) + 1.0e-6)
        tl.store(q_hv_out_ptr + ((pid_m * N_HV + pid_hv) * 7 + s) * 128 + d, q_l2)
        qm3 = qm2
        qm2 = qm1
        qm1 = q_cur

        if IS_WY:
            kv_base = kvzab_ptr + row_s * stride_kvd + kv_off
            k_cur = tl.load(kv_base + pid_hk * 128 + d).to(tl.float32)
            v_cur = tl.load(kv_base + k_dim + pid_hv * 128 + d).to(tl.float32)

            kc = cw_k3 * k_cur + cw_k2 * km1 + cw_k1 * km2 + cw_k0 * km3
            k_silu = kc * tl.sigmoid(kc)
            k_l2 = k_silu * tl.rsqrt(tl.sum(k_silu * k_silu, axis=0) + 1.0e-6)

            vc = cw_v3 * v_cur + cw_v2 * vm1 + cw_v1 * vm2 + cw_v0 * vm3
            v_silu = vc * tl.sigmoid(vc)

            dst_idx = ((pid_m * N_HV + pid_hv) * 7 + s) * 128 + d
            tl.store(k_hv_out_ptr + dst_idx, k_l2)
            tl.store(v_hv_out_ptr + dst_idx, v_silu)
            km3 = km2
            km2 = km1
            km1 = k_cur
            vm3 = vm2
            vm2 = vm1
            vm1 = v_cur

            a_val = tl.load(kv_base + ab_off + pid_hv).to(tl.float32)
            b_val = tl.load(kv_base + ab_off + N_HV + pid_hv).to(tl.float32)
            x_sp = a_val + dtb
            sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
            g_s = -exp_a * sp
            beta_s = tl.sigmoid(b_val)
            gb_idx = (pid_m * N_HV + pid_hv) * 7 + s
            tl.store(g_out_ptr + gb_idx, g_s)
            tl.store(beta_out_ptr + gb_idx, beta_s)


@triton.jit
def _gdn_state_wy7_gated_norm_kernel(
    q_hv_ptr,  # [M, N_HV, 7, 128] fp32
    k_hv_ptr,  # [M, N_HV, 7, 128] fp32 (used iff IS_WY)
    v_hv_ptr,  # [M, N_HV, 7, 128] fp32 (used iff IS_WY)
    g_ptr,  # [M, N_HV, 7] fp32 (used iff IS_WY)
    beta_ptr,  # [M, N_HV, 7] fp32 (used iff IS_WY)
    z_in_ptr,  # [M*7, stride_zm] bf16 (z[N_HV*128] starting at z_col_off)
    ssm_pool_ptr,  # [slots, N_HV, 128, 128] fp32 or bf16
    mamba_slots_ptr,  # [M] int32 (slot index per req; ignored if DIRECT_BATCH_STATE)
    valid_prev_ptr,  # [M] bool
    norm_w_ptr,  # [128] bf16
    o_out_ptr,  # [M*7, N_HV*128] bf16
    stride_ssm_slot: int,
    stride_ssm_h: int,
    stride_zm: int,
    z_col_off: int,
    eps: float,
    IS_WY: tl.constexpr,
    K_LAST: tl.constexpr,
    DIRECT_BATCH_STATE: tl.constexpr,
    N_HV: tl.constexpr = 32,
):
    pid_m = tl.program_id(0)
    pid_hv = tl.program_id(1)  # 0 .. N_HV - 1

    offs_b = tl.arange(0, 8)
    b_mask = offs_b < 7
    d = tl.arange(0, 128)
    scale = 0.08838834764831845  # 128 ** -0.5

    q_base = q_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
    q_8 = tl.load(
        q_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
    )

    if IS_WY:
        k_base = k_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
        k_8 = tl.load(
            k_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
        )
    else:
        k_8 = tl.zeros([8, 128], dtype=tl.float32)

    vp = tl.load(valid_prev_ptr + pid_m).to(tl.int1)
    if DIRECT_BATCH_STATE:
        slot = pid_m.to(tl.int64)
        s_valid = vp
    else:
        raw_slot = tl.load(mamba_slots_ptr + pid_m)
        s_valid = vp & (raw_slot >= 0)
        slot = tl.maximum(raw_slot, 0).to(tl.int64)

    r_q = tl.zeros([8, 128], dtype=tl.float32)
    r_k = tl.zeros([8, 128], dtype=tl.float32)

    if s_valid:
        s_base = ssm_pool_ptr + slot * stride_ssm_slot + pid_hv * stride_ssm_h
        offs_16 = tl.arange(0, 16)
        is_hi = offs_16 >= 8
        row_mod = offs_16 % 8
        q_16 = tl.load(
            q_base + row_mod[:, None] * 128 + d[None, :],
            mask=((~is_hi) & (row_mod < 7))[:, None],
            other=0.0,
        )
        if IS_WY:
            k_16 = tl.load(
                k_base + row_mod[:, None] * 128 + d[None, :],
                mask=(is_hi & (row_mod < 7))[:, None],
                other=0.0,
            )
            qk_16 = q_16 + k_16
        else:
            qk_16 = q_16

        qk_bf = qk_16.to(tl.bfloat16)
        if K_LAST:
            s_vk = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.bfloat16)
            s_kv = tl.trans(s_vk)
        else:
            s_kv = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.bfloat16)

        prod_16_128 = tl.dot(qk_bf, s_kv)  # [16, 128] fp32
        r_q, r_k = tl.split(tl.permute(tl.reshape(prod_16_128, [2, 8, 128]), (1, 2, 0)))

    if not IS_WY:
        o_8 = r_q * scale
    else:
        v_base = v_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
        v_8 = tl.load(
            v_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
        )
        gb_base = (pid_m * N_HV + pid_hv) * 7
        g_8 = tl.load(g_ptr + gb_base + offs_b, mask=b_mask, other=0.0)
        bt_8 = tl.load(beta_ptr + gb_base + offs_b, mask=b_mask, other=0.0)

        cg = tl.cumsum(g_8, axis=0)
        diff_g = cg[:, None] - cg[None, :]
        strict_tril = (
            (offs_b[:, None] > offs_b[None, :])
            & (offs_b[:, None] < 7)
            & (offs_b[None, :] < 7)
        )
        pd = tl.where(strict_tril, tl.exp(diff_g), 0.0)
        eye8 = ((offs_b[:, None] == offs_b[None, :]) & (offs_b[:, None] < 7)).to(
            tl.float32
        )

        kkT = tl.zeros([8, 8], dtype=tl.float32)
        qkT = tl.zeros([8, 8], dtype=tl.float32)
        for j in tl.static_range(7):
            kj_vec = tl.sum(k_8 * (offs_b[:, None] == j).to(tl.float32), axis=0)
            dot_kk = tl.sum(k_8 * kj_vec[None, :], axis=1)
            dot_qk = tl.sum((q_8 * scale) * kj_vec[None, :], axis=1)
            col_j = (offs_b == j).to(tl.float32)[None, :]
            kkT += dot_kk[:, None] * col_j
            qkT += dot_qk[:, None] * col_j

        L_mat = (kkT * bt_8[:, None]) * pd
        L2 = tl.sum(L_mat[:, :, None] * L_mat[None, :, :], axis=1)
        L4 = tl.sum(L2[:, :, None] * L2[None, :, :], axis=1)
        t1 = tl.sum((eye8 - L_mat)[:, :, None] * (eye8 + L2)[None, :, :], axis=1)
        inv_ut = tl.sum(t1[:, :, None] * (eye8 + L4)[None, :, :], axis=1)

        exp_cg = tl.exp(cg)
        rhs = (v_8 - r_k * exp_cg[:, None]) * bt_8[:, None]

        delta = tl.zeros([8, 128], dtype=tl.float32)
        for j in tl.static_range(7):
            col_w = tl.sum(inv_ut * (offs_b[None, :] == j).to(tl.float32), axis=1)
            rhs_j = tl.sum(rhs * (offs_b[:, None] == j).to(tl.float32), axis=0)
            delta += col_w[:, None] * rhs_j[None, :]

        qk_mat = qkT * (pd + eye8)
        intra = tl.zeros([8, 128], dtype=tl.float32)
        for j in tl.static_range(7):
            col_q = tl.sum(qk_mat * (offs_b[None, :] == j).to(tl.float32), axis=1)
            del_j = tl.sum(delta * (offs_b[:, None] == j).to(tl.float32), axis=0)
            intra += col_q[:, None] * del_j[None, :]

        o_8 = (r_q * scale) * exp_cg[:, None] + intra

    nw = tl.load(norm_w_ptr + d).to(tl.float32)
    out_cols = N_HV * 128
    for s in tl.static_range(7):
        o_s = tl.sum(o_8 * (offs_b[:, None] == s).to(tl.float32), axis=0)
        row_s = pid_m * 7 + s
        z_s = tl.load(z_in_ptr + row_s * stride_zm + z_col_off + pid_hv * 128 + d).to(
            tl.float32
        )
        inv_o = tl.rsqrt(tl.sum(o_s * o_s, axis=0) / 128.0 + eps)
        o_gated = (o_s * inv_o * nw * tl.sigmoid(z_s)).to(tl.bfloat16)
        tl.store(o_out_ptr + row_s * out_cols + pid_hv * 128 + d, o_gated)


def gdn_state_wy7_gated_norm_npu(
    q_hv: torch.Tensor,
    k_hv: torch.Tensor,
    v_hv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    z_in: torch.Tensor,
    ssm_pool: torch.Tensor,
    mamba_slots: torch.Tensor,
    valid_prev: torch.Tensor,
    norm_w: torch.Tensor,
    o_out: torch.Tensor,
    z_col_off: int,
    eps: float,
    *,
    is_wy: bool,
    k_last: bool,
    direct_batch_state: bool,
) -> None:
    """Graph-safe Ascend NPU equivalent of `_gdn_state_wy7_gated_norm_kernel`.

    Avoids Ascend 910B 192 KiB UB overflow from holding the full [128, 128] SSM
    state tile alongside WY intermediates inside one Triton program.
    """
    c, n_hv = q_hv.shape[0], q_hv.shape[1]
    scale = 0.08838834764831845  # 128 ** -0.5
    if direct_batch_state:
        s_valid = valid_prev.to(torch.bool)
        s_mat = ssm_pool[:c, :n_hv]
    else:
        s_valid = (
            valid_prev.to(torch.bool)
            & (mamba_slots >= 0)
            & (mamba_slots < ssm_pool.shape[0])
        )
        safe_slots = torch.where(
            s_valid, mamba_slots, torch.zeros_like(mamba_slots)
        ).to(torch.long)
        s_mat = ssm_pool.index_select(0, safe_slots)[:, :n_hv]
    s_kv = s_mat.transpose(-1, -2) if k_last else s_mat
    s_valid_b = s_valid.view(c, 1, 1, 1)
    s_kv_bf = torch.where(
        s_valid_b,
        s_kv.to(torch.bfloat16),
        torch.zeros((), device=s_kv.device, dtype=torch.bfloat16),
    )

    r_q = torch.matmul(q_hv.to(torch.bfloat16), s_kv_bf).float()
    if not is_wy:
        o_7 = r_q * scale
    else:
        r_k = torch.matmul(k_hv.to(torch.bfloat16), s_kv_bf).float()
        cg = torch.cumsum(g, dim=-1)
        diff_g = cg.unsqueeze(-1) - cg.unsqueeze(-2)
        tril_mask = torch.tril(
            torch.ones((7, 7), device=q_hv.device, dtype=torch.bool), diagonal=-1
        )
        pd = torch.where(tril_mask, torch.exp(diff_g), torch.zeros_like(diff_g))
        eye7 = torch.eye(7, device=q_hv.device, dtype=torch.float32)

        kk_t = torch.matmul(k_hv, k_hv.transpose(-1, -2))
        qk_t = torch.matmul(q_hv * scale, k_hv.transpose(-1, -2))
        l_mat = (kk_t * beta.unsqueeze(-1)) * pd
        l2 = torch.matmul(l_mat, l_mat)
        l4 = torch.matmul(l2, l2)
        inv_ut = torch.matmul(torch.matmul(eye7 - l_mat, eye7 + l2), eye7 + l4)

        exp_cg = torch.exp(cg)
        rhs = (v_hv - r_k * exp_cg.unsqueeze(-1)) * beta.unsqueeze(-1)
        delta = torch.matmul(inv_ut, rhs)
        intra = torch.matmul(qk_t * (pd + eye7), delta)
        o_7 = (r_q * scale) * exp_cg.unsqueeze(-1) + intra

    z = (
        z_in[:, z_col_off : z_col_off + n_hv * 128]
        .view(c, 7, n_hv, 128)
        .transpose(1, 2)
        .float()
    )
    inv_o = torch.rsqrt(o_7.square().mean(dim=-1, keepdim=True) + eps)
    o_gated = (
        (o_7 * inv_o * norm_w.float() * torch.sigmoid(z))
        .transpose(1, 2)
        .reshape(c * 7, n_hv * 128)
        .to(torch.bfloat16)
    )
    o_out.copy_(o_gated)


@triton.jit
def _clsm_gate_apply_add_kernel(
    ao_ptr,  # [N, 2048] bf16 (in-place updated: ao += go * gate)
    go_ptr,  # [N, 2048] bf16
    dyn_ptr,  # [N, 2048] bf16 (gate_up(lat))
    base_sc_ptr,  # [2048] fp32
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    ao = tl.load(ao_ptr + pid * D + d)
    go = tl.load(go_ptr + pid * D + d).to(tl.float32)
    dy = tl.load(dyn_ptr + pid * D + d).to(tl.float32)
    bs = tl.load(base_sc_ptr + d)
    th = 2.0 * tl.sigmoid(2.0 * dy) - 1.0
    gated = (go * (bs + 0.5 * th)).to(tl.bfloat16)
    tl.store(ao_ptr + pid * D + d, (ao + gated).to(tl.bfloat16))


# ============================================================================
# 6. Single-Launch QSP-Bridge 8-Head Causal ALiBi Spine + Recurrent Gate
# ============================================================================


@triton.jit
def _qsp_spine7_fused_kernel(
    hn_all_ptr,  # [M, 7, 1536] bf16 (q_p[512], gq_p[512], ctx_raw[512])
    en_all_ptr,  # [M, 7, stride_en_b] bf16 (k_p[512], v_p[512], adj_v[512], ge_p[512] [, e_lat[512]])
    u_prev_ptr,  # [M, 7, 512] fp32 (read iff HAS_UPREV, written as u_next!)
    u_next_ptr,  # [M, 7, 512] fp32
    alibi_ptr,  # [8, 7, 7] fp32
    gate_bias_ptr,  # [512] fp32
    rec_bias_ptr,  # [512] fp32 (used iff HAS_UPREV)
    u_mod_out_ptr,  # [M, 7, 512] bf16
    steer_in_ptr,  # [M, 7, 1024] bf16 (written iff HAS_STEER: [e_lat(512), u_next(512)])
    stride_en_b: int,
    HAS_UPREV: tl.constexpr,
    HAS_STEER: tl.constexpr,
):
    pid_m = tl.program_id(0)
    sd = tl.arange(0, 512)

    g_bias = tl.load(gate_bias_ptr + sd)
    if HAS_UPREV:
        rec_g = tl.sigmoid(tl.load(rec_bias_ptr + sd))

    hn_base = hn_all_ptr + pid_m * (7 * 1536)
    en_base = en_all_ptr + pid_m * (7 * stride_en_b)
    un_base = u_next_ptr + pid_m * (7 * 512)
    um_base = u_mod_out_ptr + pid_m * (7 * 512)

    for i in tl.static_range(7):
        qi = tl.load(hn_base + i * 1536 + sd).to(tl.float32)
        gqi = tl.load(hn_base + i * 1536 + 512 + sd).to(tl.float32)
        cxi = tl.load(hn_base + i * 1536 + 1024 + sd).to(tl.float32)

        m_val = tl.full([8], -1.0e30, dtype=tl.float32)
        l_sum = tl.zeros([8], dtype=tl.float32)
        agg_v = tl.zeros([512], dtype=tl.float32)

        for j in tl.static_range(i + 1):
            kj = tl.load(en_base + j * stride_en_b + sd).to(tl.float32)
            vj = tl.load(en_base + j * stride_en_b + 512 + sd).to(tl.float32)
            prod = tl.reshape(qi * kj, [8, 64])
            ab = tl.load(alibi_ptr + tl.arange(0, 8) * 49 + i * 7 + j)
            sc = tl.sum(prod, axis=1) * 0.125 + ab  # 64 ** -0.5 == 0.125

            m_new = tl.maximum(m_val, sc)
            a0 = tl.exp(m_val - m_new)
            pj = tl.exp(sc - m_new)
            a0_512 = tl.reshape(tl.broadcast_to(a0[:, None], [8, 64]), [512])
            pj_512 = tl.reshape(tl.broadcast_to(pj[:, None], [8, 64]), [512])
            agg_v = agg_v * a0_512 + pj_512 * vj
            l_sum = l_sum * a0 + pj
            m_val = m_new

        inv_l_512 = tl.reshape(tl.broadcast_to((1.0 / l_sum)[:, None], [8, 64]), [512])
        agg_v = agg_v * inv_l_512

        adj_i = tl.load(en_base + i * stride_en_b + 1024 + sd).to(tl.float32)
        gei = tl.load(en_base + i * stride_en_b + 1536 + sd).to(tl.float32)
        gate = tl.sigmoid(gqi + gei + g_bias)
        msg = gate * (agg_v + adj_i)

        if HAS_UPREV:
            up_i = tl.load(u_prev_ptr + (pid_m * 7 + i) * 512 + sd)
            u_i = rec_g * up_i + msg
        else:
            u_i = msg

        tl.store(un_base + i * 512 + sd, u_i)
        ctx_m = 2.0 * tl.sigmoid(2.0 * cxi) - 1.0
        u_mod = (u_i * (1.0 + ctx_m)).to(tl.bfloat16)
        tl.store(um_base + i * 512 + sd, u_mod)

        if HAS_STEER:
            elat_i = tl.load(en_base + i * stride_en_b + 2048 + sd)
            st_off = steer_in_ptr + (pid_m * 7 + i) * 1024
            tl.store(st_off + sd, elat_i)
            tl.store(st_off + 512 + sd, u_i.to(tl.bfloat16))
