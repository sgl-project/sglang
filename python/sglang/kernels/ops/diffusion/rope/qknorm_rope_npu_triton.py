# SPDX-License-Identifier: Apache-2.0
"""Fused in-place QK RMSNorm + RoPE Triton kernels for Ascend NPU.

Fuses ``apply_qk_norm`` (RMSNorm on Q and K) and ``RotaryEmbedding`` (both
interleaved and split-half / NeoX layouts) into a single persistent-grid
in-place Triton launch over Q and K heads, eliminating 4 separate HBM
round-trips and multi-GiB FP32 temporary buffers on Ascend NPU.

Note: RoPE rotation is computed in FP32 (promoting ``cos_sin_cache`` to FP32
before multiplying), matching the FP32 eager reference path.
"""

from __future__ import annotations

import importlib.util

import torch

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

# Plain Ascend NPU storage formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_CACHE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_SUPPORTED_ROPE_DIMS = (32, 64, 128, 256)


def _has_ascend_triton() -> bool:
    """Return True only when the installed Triton runtime supports Ascend NPU."""
    global _ASCEND_TRITON_AVAILABLE
    if _ASCEND_TRITON_AVAILABLE is not None:
        return _ASCEND_TRITON_AVAILABLE
    if triton is None or hasattr(triton, "_children"):
        _ASCEND_TRITON_AVAILABLE = False
        return False
    try:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        if getattr(target, "backend", None) == "npu":
            _ASCEND_TRITON_AVAILABLE = True
            return True
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    _ASCEND_TRITON_AVAILABLE = (
        importlib.util.find_spec("triton.backends.ascend") is not None
    )
    return _ASCEND_TRITON_AVAILABLE


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    try:
        import torch_npu
    except ImportError:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for tensor in tensors:
        if tensor.layout != torch.strided or tensor.is_meta:
            return False
        if get_fmt(tensor) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _token_row_stride(x: torch.Tensor, allow_strided_qk: bool) -> int:
    """Canonical token stride across flattened ``(B * S)`` rows.

    ``Tensor.is_contiguous()`` ignores strides of size-1 dimensions (e.g.
    ``B > 1, S == 1`` can carry arbitrary ``stride(1)``), so contiguous inputs
    must use ``H * D`` rather than raw ``x.stride(1)``.
    """
    if not allow_strided_qk:
        return x.shape[2] * x.shape[3]
    return x.stride(0) if x.shape[1] == 1 else x.stride(1)


def _qk_ranges_disjoint(
    q: torch.Tensor, k: torch.Tensor, q_tok_stride: int, k_tok_stride: int
) -> bool:
    """Return True if ``q`` and ``k`` do not overlap in device memory."""
    if q.untyped_storage().data_ptr() != k.untyped_storage().data_ptr():
        return True
    if q.data_ptr() == k.data_ptr():
        return False
    q_off = q.storage_offset()
    k_off = k.storage_offset()
    q_span = q.shape[2] * q.shape[3]
    k_span = k.shape[2] * k.shape[3]
    num_tokens = q.shape[0] * q.shape[1]
    q_end = q_off + (num_tokens - 1) * q_tok_stride + q_span
    k_end = k_off + (num_tokens - 1) * k_tok_stride + k_span
    if q_end <= k_off or k_end <= q_off:
        return True
    if q_tok_stride == k_tok_stride:
        if q_off <= k_off:
            return (q_off + q_span <= k_off) and (
                k_off + k_span - q_off <= q_tok_stride
            )
        return (k_off + k_span <= q_off) and (q_off + q_span - k_off <= q_tok_stride)
    return False


def can_use_fused_inplace_qknorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    head_dim: int,
    rope_dim: int,
    allow_strided_qk: bool = False,
    round_norm_before_rope: bool = False,
    cache_has_full_width: bool = False,
) -> bool:
    """Whether Ascend NPU tensors satisfy all preconditions of ``fused_inplace_qknorm_rope_npu``."""
    del is_neox
    if (
        not _has_ascend_triton()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return False
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(q_weight, torch.Tensor)
        and isinstance(k_weight, torch.Tensor)
        and isinstance(cos_sin_cache, torch.Tensor)
        and isinstance(positions, torch.Tensor)
    ):
        return False
    if not (
        q.device.type == "npu"
        and k.device == q.device
        and q_weight.device == q.device
        and k_weight.device == q.device
        and cos_sin_cache.device == q.device
        and positions.device == q.device
    ):
        return False
    if not (
        q.ndim == 4
        and k.ndim == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == head_dim
        and k.shape[-1] == head_dim
        and q.numel() > 0
        and k.numel() > 0
    ):
        return False
    if not (
        q.dtype in _SUPPORTED_DTYPES
        and k.dtype is q.dtype
        and q_weight.dtype is q.dtype
        and k_weight.dtype is q.dtype
        and cos_sin_cache.dtype in _SUPPORTED_CACHE_DTYPES
        and positions.dtype in (torch.int64, torch.int32)
    ):
        return False
    if round_norm_before_rope and cos_sin_cache.dtype not in (q.dtype, torch.float32):
        return False
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    if rope_dim not in _SUPPORTED_ROPE_DIMS or rope_dim > head_dim:
        return False

    expected_cache_width = 2 * rope_dim if cache_has_full_width else rope_dim
    batch_size, seq_len, hq, _ = q.shape
    hk = k.shape[2]
    if not (
        q_weight.ndim == 1
        and q_weight.shape[0] == head_dim
        and q_weight.is_contiguous()
        and k_weight.ndim == 1
        and k_weight.shape[0] == head_dim
        and k_weight.is_contiguous()
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[0] > 0
        and cos_sin_cache.shape[-1] == expected_cache_width
        and cos_sin_cache.is_contiguous()
        and positions.ndim == 1
        and positions.numel() == batch_size * seq_len
        and positions.is_contiguous()
    ):
        return False

    if allow_strided_qk:
        q_tok_stride = _token_row_stride(q, allow_strided_qk=True)
        k_tok_stride = _token_row_stride(k, allow_strided_qk=True)
        if not (
            q.stride(3) == 1
            and k.stride(3) == 1
            and (hq == 1 or q.stride(2) == head_dim)
            and (hk == 1 or k.stride(2) == head_dim)
            and q_tok_stride >= hq * head_dim
            and k_tok_stride >= hk * head_dim
            and (batch_size == 1 or q.stride(0) == seq_len * q_tok_stride)
            and (batch_size == 1 or k.stride(0) == seq_len * k_tok_stride)
        ):
            return False
    else:
        if not (q.is_contiguous() and k.is_contiguous()):
            return False
        q_tok_stride = _token_row_stride(q, allow_strided_qk=False)
        k_tok_stride = _token_row_stride(k, allow_strided_qk=False)

    if not _qk_ranges_disjoint(q, k, q_tok_stride, k_tok_stride):
        return False

    return _is_plain_npu_nd(q, k, q_weight, k_weight, cos_sin_cache, positions)


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "q_row_stride",
            "k_row_stride",
            "num_programs",
        ]
    )
    def _fused_qknorm_rope_split_npu_kernel(
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_sin_ptr,
        pos_ptr,
        num_tokens,
        q_row_stride,
        k_row_stride,
        eps,
        num_programs,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        ROT: tl.constexpr,
        HALF: tl.constexpr,
        CACHE_WIDTH: tl.constexpr,
        FULL_WIDTH: tl.constexpr,
        ROUND_NORM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = num_tokens.to(tl.int64)
        q_row64 = q_row_stride.to(tl.int64)
        k_row64 = k_row_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        hq_blocks = tl.cdiv(HQ, BLOCK_H)
        hk_blocks = tl.cdiv(HK, BLOCK_H)
        total_h_blocks = hq_blocks + hk_blocks
        total_tasks = tok64 * total_h_blocks

        h_offs = tl.arange(0, BLOCK_H)
        c_offs = tl.arange(0, HALF)
        off = h_offs[:, None] * D + c_offs[None, :]

        qw1 = tl.load(qw_ptr + c_offs).to(tl.float32)[None, :]
        qw2 = tl.load(qw_ptr + HALF + c_offs).to(tl.float32)[None, :]
        kw1 = tl.load(kw_ptr + c_offs).to(tl.float32)[None, :]
        kw2 = tl.load(kw_ptr + HALF + c_offs).to(tl.float32)[None, :]
        if D > ROT:
            t_offs = tl.arange(0, BLOCK_TAIL)

        task = pid
        while task < total_tasks:
            tok = task // total_h_blocks
            hb_all = task % total_h_blocks
            pos = tl.load(pos_ptr + tok).to(tl.int64)
            cs_base = cos_sin_ptr + pos * CACHE_WIDTH

            if FULL_WIDTH:
                cos1 = tl.load(cs_base + c_offs).to(tl.float32)[None, :]
                cos2 = tl.load(cs_base + HALF + c_offs).to(tl.float32)[None, :]
                sin1 = tl.load(cs_base + ROT + c_offs).to(tl.float32)[None, :]
                sin2 = tl.load(cs_base + ROT + HALF + c_offs).to(tl.float32)[None, :]
            else:
                cos1 = tl.load(cs_base + c_offs).to(tl.float32)[None, :]
                cos2 = cos1
                sin1 = tl.load(cs_base + HALF + c_offs).to(tl.float32)[None, :]
                sin2 = sin1

            if hb_all < hq_blocks:
                h_start = (hb_all * BLOCK_H).to(tl.int64)
                hmask = (h_start + h_offs) < HQ
                m = hmask[:, None]
                base = q_ptr + tok * q_row64 + h_start * D
                x1 = tl.load(base + off, mask=m, other=0.0).to(tl.float32)
                x2 = tl.load(base + HALF + off, mask=m, other=0.0).to(tl.float32)
                sq_sum = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        sq_sum += tl.sum(xt * xt, axis=1)
                rstd = tl.rsqrt(sq_sum / D + eps)[:, None]
                n1 = x1 * rstd * qw1
                n2 = x2 * rstd * qw2
                if ROUND_NORM:
                    n1 = n1.to(q_ptr.dtype.element_ty).to(tl.float32)
                    n2 = n2.to(q_ptr.dtype.element_ty).to(tl.float32)
                o1 = (n1 * cos1 - n2 * sin1).to(q_ptr.dtype.element_ty)
                o2 = (n2 * cos2 + n1 * sin2).to(q_ptr.dtype.element_ty)
                tl.store(base + off, o1, mask=m)
                tl.store(base + HALF + off, o2, mask=m)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        wt = tl.load(qw_ptr + t_idx, mask=t_idx < D, other=0.0).to(
                            tl.float32
                        )[None, :]
                        tl.store(
                            base + toff,
                            (xt * rstd * wt).to(q_ptr.dtype.element_ty),
                            mask=tmask,
                        )
            else:
                h_start = ((hb_all - hq_blocks) * BLOCK_H).to(tl.int64)
                hmask = (h_start + h_offs) < HK
                m = hmask[:, None]
                base = k_ptr + tok * k_row64 + h_start * D
                x1 = tl.load(base + off, mask=m, other=0.0).to(tl.float32)
                x2 = tl.load(base + HALF + off, mask=m, other=0.0).to(tl.float32)
                sq_sum = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        sq_sum += tl.sum(xt * xt, axis=1)
                rstd = tl.rsqrt(sq_sum / D + eps)[:, None]
                n1 = x1 * rstd * kw1
                n2 = x2 * rstd * kw2
                if ROUND_NORM:
                    n1 = n1.to(k_ptr.dtype.element_ty).to(tl.float32)
                    n2 = n2.to(k_ptr.dtype.element_ty).to(tl.float32)
                o1 = (n1 * cos1 - n2 * sin1).to(k_ptr.dtype.element_ty)
                o2 = (n2 * cos2 + n1 * sin2).to(k_ptr.dtype.element_ty)
                tl.store(base + off, o1, mask=m)
                tl.store(base + HALF + off, o2, mask=m)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        wt = tl.load(kw_ptr + t_idx, mask=t_idx < D, other=0.0).to(
                            tl.float32
                        )[None, :]
                        tl.store(
                            base + toff,
                            (xt * rstd * wt).to(k_ptr.dtype.element_ty),
                            mask=tmask,
                        )

            task += np64

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "q_row_stride",
            "k_row_stride",
            "num_programs",
        ]
    )
    def _fused_qknorm_rope_interleaved_npu_kernel(
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_sin_ptr,
        pos_ptr,
        num_tokens,
        q_row_stride,
        k_row_stride,
        eps,
        num_programs,
        HQ: tl.constexpr,
        HK: tl.constexpr,
        D: tl.constexpr,
        ROT: tl.constexpr,
        HALF: tl.constexpr,
        CACHE_WIDTH: tl.constexpr,
        FULL_WIDTH: tl.constexpr,
        ROUND_NORM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = num_tokens.to(tl.int64)
        q_row64 = q_row_stride.to(tl.int64)
        k_row64 = k_row_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        hq_blocks = tl.cdiv(HQ, BLOCK_H)
        hk_blocks = tl.cdiv(HK, BLOCK_H)
        total_h_blocks = hq_blocks + hk_blocks
        total_tasks = tok64 * total_h_blocks

        h_offs = tl.arange(0, BLOCK_H)
        c_offs = tl.arange(0, HALF)
        p_offs = tl.arange(0, 2)
        w_off = c_offs[:, None] * 2 + p_offs[None, :]
        qw0_v, qw1_v = tl.split(tl.load(qw_ptr + w_off).to(tl.float32))
        kw0_v, kw1_v = tl.split(tl.load(kw_ptr + w_off).to(tl.float32))
        qw0, qw1 = qw0_v[None, :], qw1_v[None, :]
        kw0, kw1 = kw0_v[None, :], kw1_v[None, :]
        off3 = (
            h_offs[:, None, None] * D
            + c_offs[None, :, None] * 2
            + p_offs[None, None, :]
        )
        if D > ROT:
            t_offs = tl.arange(0, BLOCK_TAIL)

        task = pid
        while task < total_tasks:
            tok = task // total_h_blocks
            hb_all = task % total_h_blocks
            pos = tl.load(pos_ptr + tok).to(tl.int64)
            cs_base = cos_sin_ptr + pos * CACHE_WIDTH

            if FULL_WIDTH:
                c0_v, c1_v = tl.split(tl.load(cs_base + w_off).to(tl.float32))
                s0_v, s1_v = tl.split(tl.load(cs_base + ROT + w_off).to(tl.float32))
                cos0, cos1 = c0_v[None, :], c1_v[None, :]
                sin0, sin1 = s0_v[None, :], s1_v[None, :]
            else:
                cos0 = tl.load(cs_base + c_offs).to(tl.float32)[None, :]
                cos1 = cos0
                sin0 = tl.load(cs_base + HALF + c_offs).to(tl.float32)[None, :]
                sin1 = sin0

            if hb_all < hq_blocks:
                h_start = (hb_all * BLOCK_H).to(tl.int64)
                hmask = (h_start + h_offs) < HQ
                m3 = hmask[:, None, None]
                base = q_ptr + tok * q_row64 + h_start * D
                x0, x1 = tl.split(
                    tl.load(base + off3, mask=m3, other=0.0).to(tl.float32)
                )
                sq_sum = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        sq_sum += tl.sum(xt * xt, axis=1)
                rstd = tl.rsqrt(sq_sum / D + eps)[:, None]
                n0 = x0 * rstd * qw0
                n1 = x1 * rstd * qw1
                if ROUND_NORM:
                    n0 = n0.to(q_ptr.dtype.element_ty).to(tl.float32)
                    n1 = n1.to(q_ptr.dtype.element_ty).to(tl.float32)
                o0 = (n0 * cos0 - n1 * sin0).to(q_ptr.dtype.element_ty)
                o1 = (n1 * cos1 + n0 * sin1).to(q_ptr.dtype.element_ty)
                out3 = tl.reshape(tl.interleave(o0, o1), (BLOCK_H, HALF, 2))
                tl.store(base + off3, out3, mask=m3)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        wt = tl.load(qw_ptr + t_idx, mask=t_idx < D, other=0.0).to(
                            tl.float32
                        )[None, :]
                        tl.store(
                            base + toff,
                            (xt * rstd * wt).to(q_ptr.dtype.element_ty),
                            mask=tmask,
                        )
            else:
                h_start = ((hb_all - hq_blocks) * BLOCK_H).to(tl.int64)
                hmask = (h_start + h_offs) < HK
                m3 = hmask[:, None, None]
                base = k_ptr + tok * k_row64 + h_start * D
                x0, x1 = tl.split(
                    tl.load(base + off3, mask=m3, other=0.0).to(tl.float32)
                )
                sq_sum = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        sq_sum += tl.sum(xt * xt, axis=1)
                rstd = tl.rsqrt(sq_sum / D + eps)[:, None]
                n0 = x0 * rstd * kw0
                n1 = x1 * rstd * kw1
                if ROUND_NORM:
                    n0 = n0.to(k_ptr.dtype.element_ty).to(tl.float32)
                    n1 = n1.to(k_ptr.dtype.element_ty).to(tl.float32)
                o0 = (n0 * cos0 - n1 * sin0).to(k_ptr.dtype.element_ty)
                o1 = (n1 * cos1 + n0 * sin1).to(k_ptr.dtype.element_ty)
                out3 = tl.reshape(tl.interleave(o0, o1), (BLOCK_H, HALF, 2))
                tl.store(base + off3, out3, mask=m3)
                if D > ROT:
                    for t_tile in range(ROT, D, BLOCK_TAIL):
                        t_idx = t_tile + t_offs
                        tmask = hmask[:, None] & (t_idx[None, :] < D)
                        toff = h_offs[:, None] * D + t_idx[None, :]
                        xt = tl.load(base + toff, mask=tmask, other=0.0).to(tl.float32)
                        wt = tl.load(kw_ptr + t_idx, mask=t_idx < D, other=0.0).to(
                            tl.float32
                        )[None, :]
                        tl.store(
                            base + toff,
                            (xt * rstd * wt).to(k_ptr.dtype.element_ty),
                            mask=tmask,
                        )

            task += np64


def fused_inplace_qknorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    eps: float = 1e-6,
    head_dim: int = 0,
    rope_dim: int = 0,
    allow_strided_qk: bool = False,
    round_norm_before_rope: bool = False,
    cache_has_full_width: bool = False,
) -> None:
    """In-place fused QK RMSNorm + RoPE on Ascend NPU for 4D ``[B, S, H, D]`` tensors."""
    head_dim = head_dim or q.shape[-1]
    if not rope_dim:
        cache_width = cos_sin_cache.shape[-1]
        rope_dim = cache_width // 2 if cache_has_full_width else cache_width
    if not can_use_fused_inplace_qknorm_rope_npu(
        q=q,
        k=k,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        is_neox=is_neox,
        head_dim=head_dim,
        rope_dim=rope_dim,
        allow_strided_qk=allow_strided_qk,
        round_norm_before_rope=round_norm_before_rope,
        cache_has_full_width=cache_has_full_width,
    ):
        raise RuntimeError(
            "Unsupported inputs for fused_inplace_qknorm_rope_npu "
            f"(q={tuple(q.shape)}, k={tuple(k.shape)}, dtype={q.dtype}, "
            f"head_dim={head_dim}, rope_dim={rope_dim})"
        )

    batch_size, seq_len, hq, _ = q.shape
    hk = k.shape[2]
    num_tokens = batch_size * seq_len
    q_tok_stride = _token_row_stride(q, allow_strided_qk)
    k_tok_stride = _token_row_stride(k, allow_strided_qk)
    half = rope_dim // 2
    cache_width = cos_sin_cache.shape[-1]
    tail = head_dim - rope_dim
    block_tail = min(64, triton.next_power_of_2(max(tail, 1)))
    # Keep per-program UB well within 192 KiB on Ascend A2 for D=256 as well.
    block_h = max(1, min(16, 2048 // head_dim, triton.next_power_of_2(max(hq, hk))))
    total_h_blocks = triton.cdiv(hq, block_h) + triton.cdiv(hk, block_h)
    dev_idx = (
        q.device.index if q.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(
        _npu_num_vectorcore(dev_idx) * 4, num_tokens * total_h_blocks, 65535
    )
    kernel = (
        _fused_qknorm_rope_split_npu_kernel
        if is_neox
        else _fused_qknorm_rope_interleaved_npu_kernel
    )
    with torch.npu.device(dev_idx):
        kernel[(num_programs,)](
            q,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            num_tokens,
            q_tok_stride,
            k_tok_stride,
            eps,
            num_programs,
            HQ=hq,
            HK=hk,
            D=head_dim,
            ROT=rope_dim,
            HALF=half,
            CACHE_WIDTH=cache_width,
            FULL_WIDTH=cache_has_full_width,
            ROUND_NORM=round_norm_before_rope,
            BLOCK_H=block_h,
            BLOCK_TAIL=block_tail,
        )
