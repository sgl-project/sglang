# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton kernels for Hy-Nomas DiT Q/K RMSNorm, RoPE, and QKV stream pack.

Provides three persistent-grid, token-looped head-tiled Ascend NPU Triton kernels
covering both single-rank (``sp_size == 1``) and Ulysses sequence-parallel
(``sp_size > 1``) double-stream attention preparation across all 54 Nomas DiT blocks:

1. ``nomas_qkv_norm_rope_pack_npu`` -- fuses video Q/K RMSNorm + interleaved RoPE,
   text Q/K RMSNorm, and joint ``[video, text]`` Q/K/V concatenation in one launch.
2. ``nomas_img_qk_norm_rope_npu`` -- fuses video Q/K RMSNorm + interleaved RoPE
   ahead of Ulysses QKV all-to-all (``sp_size > 1``).
3. ``nomas_txt_qk_norm_npu`` -- fuses text Q/K RMSNorm after head slicing
   (``sp_size > 1``).

All three kernels preserve the exact cast-before-weight RMSNorm and FP32
interleaved RoPE math of ``nomas_layers.py`` while keeping ``V`` bit-exact.
Because FP32 reduction order on Ascend vector cores can differ from ATen by up
to 1 ULP, callers gate them under ``request_allows_lossless()`` and disable
them when ``SGLANG_ENABLE_DETERMINISTIC_INFERENCE`` is set.
"""

from __future__ import annotations

import math

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional on non-NPU hosts
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-Triton hosts
    triton = None
    tl = None

_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_ROPE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_HEAD_DIM = 128
_HALF_DIM = 64
_BLOCK_H = 8
_MAX_GRID = 65535

_NPU_TRITON_READY = False
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_ascend_triton() -> bool:
    """Return True iff Triton's active driver targets Ascend NPU (positive-only cache)."""
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or torch_npu is None or not torch.npu.is_available():
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        if target.backend == "npu":
            _NPU_TRITON_READY = True
            return True
    except Exception:
        return False
    return False


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device())


def _get_num_vectorcore(dev_idx: int) -> int:
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            _NUM_VECTORCORE_CACHE[dev_idx] = nvc
            return nvc
    except Exception:
        pass
    return 40


def _valid_eps(eps: float) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _is_plain_npu_tensor(
    t: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtypes: tuple[torch.dtype, ...] = _SUPPORTED_DTYPES,
) -> bool:
    if type(t) not in _PLAIN_TENSORS:
        return False
    if t.device.type != "npu":
        return False
    if device is not None and t.device != device:
        return False
    if t.dtype not in dtypes:
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if t.is_neg() or t.is_conj():
        return False
    if torch_npu is None or torch_npu.get_npu_format(t) not in _ACL_PLAIN_ND_FORMATS:
        return False
    return True


def _valid_4d_heads(
    t: torch.Tensor,
    batch: int,
    tokens: int,
    heads: int,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    return (
        type(t) in _PLAIN_TENSORS
        and t.ndim == 4
        and t.shape == (batch, tokens, heads, _HEAD_DIM)
        and t.stride(3) == 1
        and (heads == 1 or t.stride(2) >= _HEAD_DIM)
        and _is_plain_npu_tensor(t, device=device, dtypes=(dtype,))
    )


def _valid_weights(
    device: torch.device,
    dtype: torch.dtype,
    *weights: torch.Tensor,
) -> bool:
    return all(
        type(w) in _PLAIN_TENSORS
        and w.ndim == 1
        and w.shape == (_HEAD_DIM,)
        and w.is_contiguous()
        and _is_plain_npu_tensor(w, device=device, dtypes=(dtype,))
        for w in weights
    )


def _valid_rope(
    cos: torch.Tensor,
    sin: torch.Tensor,
    tokens: int,
    device: torch.device,
) -> bool:
    return (
        type(cos) in _PLAIN_TENSORS
        and type(sin) in _PLAIN_TENSORS
        and cos.ndim == 2
        and sin.ndim == 2
        and cos.shape == (tokens, _HEAD_DIM)
        and sin.shape == (tokens, _HEAD_DIM)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and _is_plain_npu_tensor(cos, device=device, dtypes=_ROPE_DTYPES)
        and _is_plain_npu_tensor(sin, device=device, dtypes=(cos.dtype,))
    )


def _check_capture_safe(dev_idx: int, spec_key: tuple) -> bool:
    if spec_key in _WARMED_SPECS:
        return True
    with torch.npu.device(dev_idx):
        return not torch.npu.is_current_stream_capturing()


def _align_flags(*tensors: torch.Tensor) -> tuple[bool, ...]:
    return tuple((t.data_ptr() % 16) == 0 for t in tensors)


def _pack_spec_key(
    dev_idx: int,
    dtype: torch.dtype,
    cos_dtype: torch.dtype,
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple:
    return (
        "pack",
        dev_idx,
        dtype,
        cos_dtype,
        _align_flags(qi, ki, vi, qt, kt, vt, w_qi, w_ki, w_qt, w_kt, cos, sin),
    )


def _img_spec_key(
    dev_idx: int,
    dtype: torch.dtype,
    cos_dtype: torch.dtype,
    qi: torch.Tensor,
    ki: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple:
    return (
        "img",
        dev_idx,
        dtype,
        cos_dtype,
        _align_flags(qi, ki, w_qi, w_ki, cos, sin),
    )


def _txt_spec_key(
    dev_idx: int,
    dtype: torch.dtype,
    qt: torch.Tensor,
    kt: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
) -> tuple:
    return (
        "txt",
        dev_idx,
        dtype,
        _align_flags(qt, kt, w_qt, w_kt),
    )


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "iq_bs",
            "iq_ts",
            "iq_hs",
            "ik_bs",
            "ik_ts",
            "ik_hs",
            "iv_bs",
            "iv_ts",
            "iv_hs",
            "tq_bs",
            "tq_ts",
            "tq_hs",
            "tk_bs",
            "tk_ts",
            "tk_hs",
            "tv_bs",
            "tv_ts",
            "tv_hs",
            "j_bs",
            "j_ts",
            "batch",
            "s_img",
            "s_txt",
            "nheads",
            "head_tiles",
            "num_programs",
        ]
    )
    def _nomas_qkv_norm_rope_pack_npu_kernel(
        jq_ptr,
        jk_ptr,
        jv_ptr,
        iq_ptr,
        ik_ptr,
        iv_ptr,
        tq_ptr,
        tk_ptr,
        tv_ptr,
        iqw_ptr,
        ikw_ptr,
        tqw_ptr,
        tkw_ptr,
        cos_ptr,
        sin_ptr,
        iq_bs,
        iq_ts,
        iq_hs,
        ik_bs,
        ik_ts,
        ik_hs,
        iv_bs,
        iv_ts,
        iv_hs,
        tq_bs,
        tq_ts,
        tq_hs,
        tk_bs,
        tk_ts,
        tk_hs,
        tv_bs,
        tv_ts,
        tv_hs,
        j_bs,
        j_ts,
        batch,
        s_img,
        s_txt,
        nheads,
        head_tiles,
        eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        n_progs = zero64 + num_programs
        b64 = zero64 + batch
        si64 = zero64 + s_img
        st64 = zero64 + s_txt
        ht64 = zero64 + head_tiles
        iq_bs64, iq_ts64, iq_hs64 = zero64 + iq_bs, zero64 + iq_ts, zero64 + iq_hs
        ik_bs64, ik_ts64, ik_hs64 = zero64 + ik_bs, zero64 + ik_ts, zero64 + ik_hs
        iv_bs64, iv_ts64, iv_hs64 = zero64 + iv_bs, zero64 + iv_ts, zero64 + iv_hs
        tq_bs64, tq_ts64, tq_hs64 = zero64 + tq_bs, zero64 + tq_ts, zero64 + tq_hs
        tk_bs64, tk_ts64, tk_hs64 = zero64 + tk_bs, zero64 + tk_ts, zero64 + tk_hs
        tv_bs64, tv_ts64, tv_hs64 = zero64 + tv_bs, zero64 + tv_ts, zero64 + tv_hs
        j_bs64, j_ts64 = zero64 + j_bs, zero64 + j_ts

        act_dtype = jq_ptr.dtype.element_ty
        offs_d = tl.arange(0, HEAD_DIM)
        offs_h = tl.arange(0, BLOCK_H)
        inv_dim = 1.0 / HEAD_DIM

        iqw = tl.load(iqw_ptr + offs_d).to(tl.float32)
        ikw = tl.load(ikw_ptr + offs_d).to(tl.float32)
        iqw0, iqw1 = tl.split(tl.reshape(iqw, (HALF_DIM, 2)))
        ikw0, ikw1 = tl.split(tl.reshape(ikw, (HALF_DIM, 2)))
        tqw = tl.load(tqw_ptr + offs_d).to(tl.float32)
        tkw = tl.load(tkw_ptr + offs_d).to(tl.float32)

        img_per_batch = si64 * ht64
        img_work = b64 * img_per_batch
        w = pid
        while w < img_work:
            b_idx = w // img_per_batch
            rem = w - b_idx * img_per_batch
            tok = rem // ht64
            ht = rem - tok * ht64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h64 = h_idx[:, None].to(tl.int64)

            iq_off = b_idx * iq_bs64 + tok * iq_ts64 + h64 * iq_hs64 + offs_d[None, :]
            ik_off = b_idx * ik_bs64 + tok * ik_ts64 + h64 * ik_hs64 + offs_d[None, :]
            iv_off = b_idx * iv_bs64 + tok * iv_ts64 + h64 * iv_hs64 + offs_d[None, :]
            jb = b_idx * j_bs64 + tok * j_ts64 + h64 * HEAD_DIM + offs_d[None, :]

            q = tl.load(iq_ptr + iq_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            k = tl.load(ik_ptr + ik_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(iv_ptr + iv_off, mask=h_mask[:, None], other=0.0)
            tl.store(jv_ptr + jb, v, mask=h_mask[:, None])

            c_full = tl.load(cos_ptr + tok * HEAD_DIM + offs_d).to(tl.float32)
            s_full = tl.load(sin_ptr + tok * HEAD_DIM + offs_d).to(tl.float32)
            c0, c1 = tl.split(tl.reshape(c_full, (HALF_DIM, 2)))
            s0, s1 = tl.split(tl.reshape(s_full, (HALF_DIM, 2)))

            q0, q1 = tl.split(tl.reshape(q, (BLOCK_H, HALF_DIM, 2)))
            qr = tl.rsqrt(
                (tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1)) * inv_dim + eps
            )
            qn0 = (
                ((q0 * qr[:, None]).to(act_dtype).to(tl.float32) * iqw0[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            qn1 = (
                ((q1 * qr[:, None]).to(act_dtype).to(tl.float32) * iqw1[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            qo0 = (qn0 * c0[None, :] - qn1 * s0[None, :]).to(act_dtype)
            qo1 = (qn1 * c1[None, :] + qn0 * s1[None, :]).to(act_dtype)
            tl.store(jq_ptr + jb, tl.interleave(qo0, qo1), mask=h_mask[:, None])

            k0, k1 = tl.split(tl.reshape(k, (BLOCK_H, HALF_DIM, 2)))
            kr = tl.rsqrt(
                (tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1)) * inv_dim + eps
            )
            kn0 = (
                ((k0 * kr[:, None]).to(act_dtype).to(tl.float32) * ikw0[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            kn1 = (
                ((k1 * kr[:, None]).to(act_dtype).to(tl.float32) * ikw1[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            ko0 = (kn0 * c0[None, :] - kn1 * s0[None, :]).to(act_dtype)
            ko1 = (kn1 * c1[None, :] + kn0 * s1[None, :]).to(act_dtype)
            tl.store(jk_ptr + jb, tl.interleave(ko0, ko1), mask=h_mask[:, None])

            w += n_progs

        txt_per_batch = st64 * ht64
        txt_work = b64 * txt_per_batch
        w = pid
        while w < txt_work:
            b_idx = w // txt_per_batch
            rem = w - b_idx * txt_per_batch
            tok = rem // ht64
            ht = rem - tok * ht64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h64 = h_idx[:, None].to(tl.int64)

            tq_off = b_idx * tq_bs64 + tok * tq_ts64 + h64 * tq_hs64 + offs_d[None, :]
            tk_off = b_idx * tk_bs64 + tok * tk_ts64 + h64 * tk_hs64 + offs_d[None, :]
            tv_off = b_idx * tv_bs64 + tok * tv_ts64 + h64 * tv_hs64 + offs_d[None, :]
            jb = (
                b_idx * j_bs64
                + (si64 + tok) * j_ts64
                + h64 * HEAD_DIM
                + offs_d[None, :]
            )

            q = tl.load(tq_ptr + tq_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            k = tl.load(tk_ptr + tk_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(tv_ptr + tv_off, mask=h_mask[:, None], other=0.0)
            tl.store(jv_ptr + jb, v, mask=h_mask[:, None])

            qr = tl.rsqrt(tl.sum(q * q, axis=1) * inv_dim + eps)
            qn = ((q * qr[:, None]).to(act_dtype).to(tl.float32) * tqw[None, :]).to(
                act_dtype
            )
            tl.store(jq_ptr + jb, qn, mask=h_mask[:, None])

            kr = tl.rsqrt(tl.sum(k * k, axis=1) * inv_dim + eps)
            kn = ((k * kr[:, None]).to(act_dtype).to(tl.float32) * tkw[None, :]).to(
                act_dtype
            )
            tl.store(jk_ptr + jb, kn, mask=h_mask[:, None])

            w += n_progs

    @triton.jit(
        do_not_specialize=[
            "iq_bs",
            "iq_ts",
            "iq_hs",
            "ik_bs",
            "ik_ts",
            "ik_hs",
            "out_bs",
            "out_ts",
            "batch",
            "s_img",
            "nheads",
            "head_tiles",
            "num_programs",
        ]
    )
    def _nomas_img_qk_norm_rope_npu_kernel(
        qo_ptr,
        ko_ptr,
        iq_ptr,
        ik_ptr,
        iqw_ptr,
        ikw_ptr,
        cos_ptr,
        sin_ptr,
        iq_bs,
        iq_ts,
        iq_hs,
        ik_bs,
        ik_ts,
        ik_hs,
        out_bs,
        out_ts,
        batch,
        s_img,
        nheads,
        head_tiles,
        eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        n_progs = zero64 + num_programs
        b64 = zero64 + batch
        si64 = zero64 + s_img
        ht64 = zero64 + head_tiles
        iq_bs64, iq_ts64, iq_hs64 = zero64 + iq_bs, zero64 + iq_ts, zero64 + iq_hs
        ik_bs64, ik_ts64, ik_hs64 = zero64 + ik_bs, zero64 + ik_ts, zero64 + ik_hs
        out_bs64, out_ts64 = zero64 + out_bs, zero64 + out_ts

        act_dtype = qo_ptr.dtype.element_ty
        offs_d = tl.arange(0, HEAD_DIM)
        offs_h = tl.arange(0, BLOCK_H)
        inv_dim = 1.0 / HEAD_DIM

        iqw = tl.load(iqw_ptr + offs_d).to(tl.float32)
        ikw = tl.load(ikw_ptr + offs_d).to(tl.float32)
        iqw0, iqw1 = tl.split(tl.reshape(iqw, (HALF_DIM, 2)))
        ikw0, ikw1 = tl.split(tl.reshape(ikw, (HALF_DIM, 2)))

        per_batch = si64 * ht64
        total_work = b64 * per_batch
        w = pid
        while w < total_work:
            b_idx = w // per_batch
            rem = w - b_idx * per_batch
            tok = rem // ht64
            ht = rem - tok * ht64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h64 = h_idx[:, None].to(tl.int64)

            iq_off = b_idx * iq_bs64 + tok * iq_ts64 + h64 * iq_hs64 + offs_d[None, :]
            ik_off = b_idx * ik_bs64 + tok * ik_ts64 + h64 * ik_hs64 + offs_d[None, :]
            ob = b_idx * out_bs64 + tok * out_ts64 + h64 * HEAD_DIM + offs_d[None, :]

            q = tl.load(iq_ptr + iq_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            k = tl.load(ik_ptr + ik_off, mask=h_mask[:, None], other=0.0).to(tl.float32)

            c_full = tl.load(cos_ptr + tok * HEAD_DIM + offs_d).to(tl.float32)
            s_full = tl.load(sin_ptr + tok * HEAD_DIM + offs_d).to(tl.float32)
            c0, c1 = tl.split(tl.reshape(c_full, (HALF_DIM, 2)))
            s0, s1 = tl.split(tl.reshape(s_full, (HALF_DIM, 2)))

            q0, q1 = tl.split(tl.reshape(q, (BLOCK_H, HALF_DIM, 2)))
            qr = tl.rsqrt(
                (tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1)) * inv_dim + eps
            )
            qn0 = (
                ((q0 * qr[:, None]).to(act_dtype).to(tl.float32) * iqw0[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            qn1 = (
                ((q1 * qr[:, None]).to(act_dtype).to(tl.float32) * iqw1[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            qo0 = (qn0 * c0[None, :] - qn1 * s0[None, :]).to(act_dtype)
            qo1 = (qn1 * c1[None, :] + qn0 * s1[None, :]).to(act_dtype)
            tl.store(qo_ptr + ob, tl.interleave(qo0, qo1), mask=h_mask[:, None])

            k0, k1 = tl.split(tl.reshape(k, (BLOCK_H, HALF_DIM, 2)))
            kr = tl.rsqrt(
                (tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1)) * inv_dim + eps
            )
            kn0 = (
                ((k0 * kr[:, None]).to(act_dtype).to(tl.float32) * ikw0[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            kn1 = (
                ((k1 * kr[:, None]).to(act_dtype).to(tl.float32) * ikw1[None, :])
                .to(act_dtype)
                .to(tl.float32)
            )
            ko0 = (kn0 * c0[None, :] - kn1 * s0[None, :]).to(act_dtype)
            ko1 = (kn1 * c1[None, :] + kn0 * s1[None, :]).to(act_dtype)
            tl.store(ko_ptr + ob, tl.interleave(ko0, ko1), mask=h_mask[:, None])

            w += n_progs

    @triton.jit(
        do_not_specialize=[
            "tq_bs",
            "tq_ts",
            "tq_hs",
            "tk_bs",
            "tk_ts",
            "tk_hs",
            "out_bs",
            "out_ts",
            "batch",
            "s_txt",
            "nheads",
            "head_tiles",
            "num_programs",
        ]
    )
    def _nomas_txt_qk_norm_npu_kernel(
        qo_ptr,
        ko_ptr,
        tq_ptr,
        tk_ptr,
        tqw_ptr,
        tkw_ptr,
        tq_bs,
        tq_ts,
        tq_hs,
        tk_bs,
        tk_ts,
        tk_hs,
        out_bs,
        out_ts,
        batch,
        s_txt,
        nheads,
        head_tiles,
        eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        n_progs = zero64 + num_programs
        b64 = zero64 + batch
        st64 = zero64 + s_txt
        ht64 = zero64 + head_tiles
        tq_bs64, tq_ts64, tq_hs64 = zero64 + tq_bs, zero64 + tq_ts, zero64 + tq_hs
        tk_bs64, tk_ts64, tk_hs64 = zero64 + tk_bs, zero64 + tk_ts, zero64 + tk_hs
        out_bs64, out_ts64 = zero64 + out_bs, zero64 + out_ts

        act_dtype = qo_ptr.dtype.element_ty
        offs_d = tl.arange(0, HEAD_DIM)
        offs_h = tl.arange(0, BLOCK_H)
        inv_dim = 1.0 / HEAD_DIM

        tqw = tl.load(tqw_ptr + offs_d).to(tl.float32)
        tkw = tl.load(tkw_ptr + offs_d).to(tl.float32)

        per_batch = st64 * ht64
        total_work = b64 * per_batch
        w = pid
        while w < total_work:
            b_idx = w // per_batch
            rem = w - b_idx * per_batch
            tok = rem // ht64
            ht = rem - tok * ht64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h64 = h_idx[:, None].to(tl.int64)

            tq_off = b_idx * tq_bs64 + tok * tq_ts64 + h64 * tq_hs64 + offs_d[None, :]
            tk_off = b_idx * tk_bs64 + tok * tk_ts64 + h64 * tk_hs64 + offs_d[None, :]
            ob = b_idx * out_bs64 + tok * out_ts64 + h64 * HEAD_DIM + offs_d[None, :]

            q = tl.load(tq_ptr + tq_off, mask=h_mask[:, None], other=0.0).to(tl.float32)
            k = tl.load(tk_ptr + tk_off, mask=h_mask[:, None], other=0.0).to(tl.float32)

            qr = tl.rsqrt(tl.sum(q * q, axis=1) * inv_dim + eps)
            qn = ((q * qr[:, None]).to(act_dtype).to(tl.float32) * tqw[None, :]).to(
                act_dtype
            )
            tl.store(qo_ptr + ob, qn, mask=h_mask[:, None])

            kr = tl.rsqrt(tl.sum(k * k, axis=1) * inv_dim + eps)
            kn = ((k * kr[:, None]).to(act_dtype).to(tl.float32) * tkw[None, :]).to(
                act_dtype
            )
            tl.store(ko_ptr + ob, kn, mask=h_mask[:, None])

            w += n_progs


def can_use_nomas_qkv_norm_rope_pack_npu(
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return False
    if not _valid_eps(eps) or not _has_ascend_triton():
        return False
    if (
        type(qi) not in _PLAIN_TENSORS
        or qi.device.type != "npu"
        or qi.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if qi.ndim != 4 or type(qt) not in _PLAIN_TENSORS or qt.ndim != 4:
        return False
    batch, v_tok, heads, head_dim = qi.shape
    t_tok = qt.shape[1]
    if batch <= 0 or v_tok <= 0 or t_tok <= 0 or heads <= 0 or head_dim != _HEAD_DIM:
        return False
    device, dtype = qi.device, qi.dtype
    if not (
        all(
            _valid_4d_heads(t, batch, v_tok, heads, device, dtype) for t in (qi, ki, vi)
        )
        and all(
            _valid_4d_heads(t, batch, t_tok, heads, device, dtype) for t in (qt, kt, vt)
        )
        and _valid_weights(device, dtype, w_qi, w_ki, w_qt, w_kt)
        and _valid_rope(cos, sin, v_tok, device)
    ):
        return False
    dev_idx = _resolve_device_index(device)
    key = _pack_spec_key(
        dev_idx,
        dtype,
        cos.dtype,
        qi,
        ki,
        vi,
        qt,
        kt,
        vt,
        w_qi,
        w_ki,
        w_qt,
        w_kt,
        cos,
        sin,
    )
    return _check_capture_safe(dev_idx, key)


def nomas_qkv_norm_rope_pack_npu(
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Ascend NPU Q/K RMSNorm + RoPE + joint ``[img, txt]`` QKV pack."""
    if not can_use_nomas_qkv_norm_rope_pack_npu(
        qi, ki, vi, qt, kt, vt, w_qi, w_ki, w_qt, w_kt, cos, sin, eps=eps
    ):
        raise ValueError(
            "Unsupported inputs for Ascend NPU nomas_qkv_norm_rope_pack_npu"
        )

    batch, v_tok, heads, _ = qi.shape
    t_tok = qt.shape[1]
    total = v_tok + t_tok
    head_tiles = triton.cdiv(heads, _BLOCK_H)
    dev_idx = _resolve_device_index(qi.device)
    nvc = _get_num_vectorcore(dev_idx)
    grid = min(
        nvc, max(batch * v_tok * head_tiles, batch * t_tok * head_tiles), _MAX_GRID
    )

    q_out = torch.empty(
        (batch, total, heads, _HEAD_DIM), device=qi.device, dtype=qi.dtype
    )
    k_out = torch.empty(
        (batch, total, heads, _HEAD_DIM), device=qi.device, dtype=qi.dtype
    )
    v_out = torch.empty(
        (batch, total, heads, _HEAD_DIM), device=qi.device, dtype=qi.dtype
    )

    with torch.npu.device(dev_idx):
        _nomas_qkv_norm_rope_pack_npu_kernel[(grid,)](
            q_out,
            k_out,
            v_out,
            qi,
            ki,
            vi,
            qt,
            kt,
            vt,
            w_qi,
            w_ki,
            w_qt,
            w_kt,
            cos,
            sin,
            qi.stride(0),
            qi.stride(1),
            qi.stride(2),
            ki.stride(0),
            ki.stride(1),
            ki.stride(2),
            vi.stride(0),
            vi.stride(1),
            vi.stride(2),
            qt.stride(0),
            qt.stride(1),
            qt.stride(2),
            kt.stride(0),
            kt.stride(1),
            kt.stride(2),
            vt.stride(0),
            vt.stride(1),
            vt.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            batch,
            v_tok,
            t_tok,
            heads,
            head_tiles,
            float(eps),
            grid,
            HEAD_DIM=_HEAD_DIM,
            HALF_DIM=_HALF_DIM,
            BLOCK_H=_BLOCK_H,
        )

    _WARMED_SPECS.add(
        _pack_spec_key(
            dev_idx,
            qi.dtype,
            cos.dtype,
            qi,
            ki,
            vi,
            qt,
            kt,
            vt,
            w_qi,
            w_ki,
            w_qt,
            w_kt,
            cos,
            sin,
        )
    )
    return q_out, k_out, v_out


def can_use_nomas_img_qk_norm_rope_npu(
    qi: torch.Tensor,
    ki: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return False
    if not _valid_eps(eps) or not _has_ascend_triton():
        return False
    if (
        type(qi) not in _PLAIN_TENSORS
        or qi.device.type != "npu"
        or qi.dtype not in _SUPPORTED_DTYPES
        or qi.ndim != 4
    ):
        return False
    batch, tokens, heads, head_dim = qi.shape
    if batch <= 0 or tokens <= 0 or heads <= 0 or head_dim != _HEAD_DIM:
        return False
    device, dtype = qi.device, qi.dtype
    if not (
        _valid_4d_heads(qi, batch, tokens, heads, device, dtype)
        and _valid_4d_heads(ki, batch, tokens, heads, device, dtype)
        and _valid_weights(device, dtype, w_qi, w_ki)
        and _valid_rope(cos, sin, tokens, device)
    ):
        return False
    dev_idx = _resolve_device_index(device)
    key = _img_spec_key(dev_idx, dtype, cos.dtype, qi, ki, w_qi, w_ki, cos, sin)
    return _check_capture_safe(dev_idx, key)


def nomas_img_qk_norm_rope_npu(
    qi: torch.Tensor,
    ki: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend NPU video Q/K RMSNorm + interleaved RoPE (``sp_size > 1``)."""
    if not can_use_nomas_img_qk_norm_rope_npu(qi, ki, w_qi, w_ki, cos, sin, eps=eps):
        raise ValueError("Unsupported inputs for Ascend NPU nomas_img_qk_norm_rope_npu")

    batch, tokens, heads, _ = qi.shape
    head_tiles = triton.cdiv(heads, _BLOCK_H)
    dev_idx = _resolve_device_index(qi.device)
    nvc = _get_num_vectorcore(dev_idx)
    grid = min(nvc, batch * tokens * head_tiles, _MAX_GRID)

    q_out = torch.empty(
        (batch, tokens, heads, _HEAD_DIM), device=qi.device, dtype=qi.dtype
    )
    k_out = torch.empty(
        (batch, tokens, heads, _HEAD_DIM), device=qi.device, dtype=qi.dtype
    )

    with torch.npu.device(dev_idx):
        _nomas_img_qk_norm_rope_npu_kernel[(grid,)](
            q_out,
            k_out,
            qi,
            ki,
            w_qi,
            w_ki,
            cos,
            sin,
            qi.stride(0),
            qi.stride(1),
            qi.stride(2),
            ki.stride(0),
            ki.stride(1),
            ki.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            batch,
            tokens,
            heads,
            head_tiles,
            float(eps),
            grid,
            HEAD_DIM=_HEAD_DIM,
            HALF_DIM=_HALF_DIM,
            BLOCK_H=_BLOCK_H,
        )

    _WARMED_SPECS.add(
        _img_spec_key(dev_idx, qi.dtype, cos.dtype, qi, ki, w_qi, w_ki, cos, sin)
    )
    return q_out, k_out


def can_use_nomas_txt_qk_norm_npu(
    qt: torch.Tensor,
    kt: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return False
    if not _valid_eps(eps) or not _has_ascend_triton():
        return False
    if (
        type(qt) not in _PLAIN_TENSORS
        or qt.device.type != "npu"
        or qt.dtype not in _SUPPORTED_DTYPES
        or qt.ndim != 4
    ):
        return False
    batch, tokens, heads, head_dim = qt.shape
    if batch <= 0 or tokens <= 0 or heads <= 0 or head_dim != _HEAD_DIM:
        return False
    device, dtype = qt.device, qt.dtype
    if not (
        _valid_4d_heads(qt, batch, tokens, heads, device, dtype)
        and _valid_4d_heads(kt, batch, tokens, heads, device, dtype)
        and _valid_weights(device, dtype, w_qt, w_kt)
    ):
        return False
    dev_idx = _resolve_device_index(device)
    key = _txt_spec_key(dev_idx, dtype, qt, kt, w_qt, w_kt)
    return _check_capture_safe(dev_idx, key)


def nomas_txt_qk_norm_npu(
    qt: torch.Tensor,
    kt: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend NPU text Q/K RMSNorm (``sp_size > 1``)."""
    if not can_use_nomas_txt_qk_norm_npu(qt, kt, w_qt, w_kt, eps=eps):
        raise ValueError("Unsupported inputs for Ascend NPU nomas_txt_qk_norm_npu")

    batch, tokens, heads, _ = qt.shape
    head_tiles = triton.cdiv(heads, _BLOCK_H)
    dev_idx = _resolve_device_index(qt.device)
    nvc = _get_num_vectorcore(dev_idx)
    grid = min(nvc, batch * tokens * head_tiles, _MAX_GRID)

    q_out = torch.empty(
        (batch, tokens, heads, _HEAD_DIM), device=qt.device, dtype=qt.dtype
    )
    k_out = torch.empty(
        (batch, tokens, heads, _HEAD_DIM), device=qt.device, dtype=qt.dtype
    )

    with torch.npu.device(dev_idx):
        _nomas_txt_qk_norm_npu_kernel[(grid,)](
            q_out,
            k_out,
            qt,
            kt,
            w_qt,
            w_kt,
            qt.stride(0),
            qt.stride(1),
            qt.stride(2),
            kt.stride(0),
            kt.stride(1),
            kt.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            batch,
            tokens,
            heads,
            head_tiles,
            float(eps),
            grid,
            HEAD_DIM=_HEAD_DIM,
            BLOCK_H=_BLOCK_H,
        )

    _WARMED_SPECS.add(_txt_spec_key(dev_idx, qt.dtype, qt, kt, w_qt, w_kt))
    return q_out, k_out
