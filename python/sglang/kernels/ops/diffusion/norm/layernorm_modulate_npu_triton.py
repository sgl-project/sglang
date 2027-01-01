# SPDX-License-Identifier: Apache-2.0
"""Fused Triton Ascend NPU kernels for DiT LayerNorm + adaLN modulate and gated resnorm.

Provides quality-gated (``lossless``/``high``) single-launch Ascend NPU fast paths for:
- ``npu_layernorm_modulate``: ``LN(x) * (1 + scale)`` with optional ``+ shift``
- ``npu_gated_resnorm``: ``r = residual + update * gate`` followed by the same
  ``LN(r) * (1 + scale) [+ shift]``; returns ``(out, r)`` or ``out`` when
  ``return_residual=False``.

Design notes for Ascend NPU (950PR / 910B):
- Uses 2D ``(BLOCK_M, BLOCK_D)`` vector reductions (``axis=1``) with zero
  ``tl.where`` in reduction loops to prevent BiShengIR scalarization on 910B.
- Uses a 2-pass tiled-D kernel (``BLOCK_D=2048``) for wide hidden sizes
  (e.g. FLUX.2 ``D=6144`` and 910B ``D=4096``) with tile-0 shifted variance
  accumulation for numerical stability without extra HBM traffic.
- Avoids ``BLOCK_M == 2`` on Ascend 950 (BiShengIR ``triton 3.6.0`` broadcast bug).
- Uses ``int64`` offsets widened via ``tl.full((), 0, tl.int64)`` and bounds the
  1D launch grid to ``<= 65535`` programs for long sequences.
"""

from __future__ import annotations

import torch

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_NPU_GRID = 65535
MIN_FUSED_HIDDEN = 16
MAX_FUSED_HIDDEN = 8192
_NPU_ARCH_CACHE: dict[int, bool] = {}


def _is_ascend_950(device_index: int) -> bool:
    cached = _NPU_ARCH_CACHE.get(device_index)
    if cached is not None:
        return cached
    is_950 = "950" in torch.npu.get_device_name(device_index)
    _NPU_ARCH_CACHE[device_index] = is_950
    return is_950


def _is_plain_npu_format(t: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def _resolve_mod_batch_stride(
    tensor: torch.Tensor,
    batch: int,
    hidden: int,
    device: torch.device,
    dtype: torch.dtype,
) -> int | None:
    """Validate a per-batch or broadcast modulation tensor and return its batch stride."""
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.stride(-1) == 1
        and _is_plain_npu_format(tensor)
    ):
        return None
    if tensor.shape == (hidden,):
        return 0
    if tensor.shape == (1, hidden) or tensor.shape == (1, 1, hidden):
        return 0
    if tensor.shape == (batch, hidden) or tensor.shape == (batch, 1, hidden):
        return 0 if batch == 1 else tensor.stride(0)
    return None


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "seq_len",
            "g_stride_b",
            "s_stride_b",
            "b_stride_b",
            "steps",
            "eps",
        ]
    )
    def _ln_mod_1pass_npu_kernel(
        out_ptr,
        res_out_ptr,
        x_ptr,
        u_ptr,
        g_ptr,
        s_ptr,
        b_ptr,
        n_rows,
        seq_len,
        g_stride_b,
        s_stride_b,
        b_stride_b,
        steps,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GATED: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        WRITE_RES: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        d64 = zero64 + D
        seq64 = zero64 + seq_len
        gs64 = zero64 + g_stride_b
        ss64 = zero64 + s_stride_b
        bs64 = zero64 + b_stride_b

        pid64 = zero64 + pid
        steps64 = zero64 + steps
        n_rows64 = zero64 + n_rows
        for s_i in range(steps):
            m_start = (pid64 * steps64 + s_i) * BLOCK_M
            m64 = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m64 < n_rows64
            b_idx = m64 // seq64
            mask2 = m_mask[:, None] & d_mask[None, :]
            offs = m64[:, None] * d64 + d_offs[None, :]

            if GATED:
                g_offs = b_idx[:, None] * gs64 + d_offs[None, :]
                r = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                u = tl.load(u_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                g = tl.load(g_ptr + g_offs, mask=mask2, other=0.0).to(tl.float32)
                x_f = r + u * g
                if WRITE_RES:
                    tl.store(
                        res_out_ptr + offs,
                        x_f.to(out_ptr.dtype.element_ty),
                        mask=mask2,
                    )
            else:
                x_f = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)

            mean = tl.sum(x_f, axis=1) / D
            diff = x_f - mean[:, None]
            if D != BLOCK_D:
                diff = diff * d_mask[None, :].to(tl.float32)
            var = tl.sum(diff * diff, axis=1) / D
            rstd = tl.rsqrt(var + eps)
            y = diff * rstd[:, None]

            s_offs = b_idx[:, None] * ss64 + d_offs[None, :]
            s = tl.load(s_ptr + s_offs, mask=mask2, other=0.0).to(tl.float32)
            if HAS_SHIFT:
                b_offs = b_idx[:, None] * bs64 + d_offs[None, :]
                b = tl.load(b_ptr + b_offs, mask=mask2, other=0.0).to(tl.float32)
                out = y * (1.0 + s) + b
            else:
                out = y * (1.0 + s)
            tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask2)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "seq_len",
            "g_stride_b",
            "s_stride_b",
            "b_stride_b",
            "steps",
            "eps",
        ]
    )
    def _ln_mod_2pass_npu_kernel(
        out_ptr,
        res_out_ptr,
        x_ptr,
        u_ptr,
        g_ptr,
        s_ptr,
        b_ptr,
        n_rows,
        seq_len,
        g_stride_b,
        s_stride_b,
        b_stride_b,
        steps,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GATED: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        WRITE_RES: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        d64 = zero64 + D
        seq64 = zero64 + seq_len
        gs64 = zero64 + g_stride_b
        ss64 = zero64 + s_stride_b
        bs64 = zero64 + b_stride_b
        n_tiles: tl.constexpr = (D + BLOCK_D - 1) // BLOCK_D
        tail_exact: tl.constexpr = (D % BLOCK_D) == 0

        pid64 = zero64 + pid
        steps64 = zero64 + steps
        n_rows64 = zero64 + n_rows
        for s_i in range(steps):
            m_start = (pid64 * steps64 + s_i) * BLOCK_M
            m64 = m_start + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m64 < n_rows64
            b_idx = m64 // seq64

            acc_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
            anchor = tl.zeros((BLOCK_M,), dtype=tl.float32)

            for t_i in tl.static_range(n_tiles):
                d_offs = t_i * BLOCK_D + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                mask2 = m_mask[:, None] & d_mask[None, :]
                offs = m64[:, None] * d64 + d_offs[None, :]
                if GATED:
                    g_offs = b_idx[:, None] * gs64 + d_offs[None, :]
                    r = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                    u = tl.load(u_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                    g = tl.load(g_ptr + g_offs, mask=mask2, other=0.0).to(tl.float32)
                    x_f = r + u * g
                    if WRITE_RES:
                        tl.store(
                            res_out_ptr + offs,
                            x_f.to(out_ptr.dtype.element_ty),
                            mask=mask2,
                        )
                else:
                    x_f = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)

                if t_i == 0:
                    anchor = tl.sum(x_f, axis=1) / BLOCK_D

                dx = x_f - anchor[:, None]
                if not tail_exact and t_i == n_tiles - 1:
                    dx = dx * d_mask[None, :].to(tl.float32)
                acc_sum += tl.sum(dx, axis=1)
                acc_sq += tl.sum(dx * dx, axis=1)

            delta_mean = acc_sum / D
            mean = anchor + delta_mean
            var = tl.maximum(acc_sq / D - delta_mean * delta_mean, 0.0)
            rstd = tl.rsqrt(var + eps)

            for t_i in tl.static_range(n_tiles):
                d_offs = t_i * BLOCK_D + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                mask2 = m_mask[:, None] & d_mask[None, :]
                offs = m64[:, None] * d64 + d_offs[None, :]

                if GATED:
                    if WRITE_RES:
                        x_f = tl.load(res_out_ptr + offs, mask=mask2, other=0.0).to(
                            tl.float32
                        )
                    else:
                        g_offs = b_idx[:, None] * gs64 + d_offs[None, :]
                        r = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                        u = tl.load(u_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                        g = tl.load(g_ptr + g_offs, mask=mask2, other=0.0).to(
                            tl.float32
                        )
                        x_f = r + u * g
                else:
                    x_f = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)

                y = (x_f - mean[:, None]) * rstd[:, None]
                s_offs = b_idx[:, None] * ss64 + d_offs[None, :]
                s = tl.load(s_ptr + s_offs, mask=mask2, other=0.0).to(tl.float32)
                if HAS_SHIFT:
                    b_offs = b_idx[:, None] * bs64 + d_offs[None, :]
                    b = tl.load(b_ptr + b_offs, mask=mask2, other=0.0).to(tl.float32)
                    out = y * (1.0 + s) + b
                else:
                    out = y * (1.0 + s)
                tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask2)

else:
    _ln_mod_1pass_npu_kernel = None
    _ln_mod_2pass_npu_kernel = None


def can_defer_npu_gated_residual(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    """Return whether ``residual + update * gate`` can be deferred into NPU gated resnorm."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if not (
        isinstance(residual, torch.Tensor)
        and isinstance(update, torch.Tensor)
        and residual.device.type == "npu"
        and residual.dtype in _SUPPORTED_DTYPES
        and residual.ndim == 3
        and residual.numel() > 0
        and residual.is_contiguous()
        and update.device == residual.device
        and update.dtype == residual.dtype
        and update.shape == residual.shape
        and update.is_contiguous()
    ):
        return False
    hidden = residual.shape[-1]
    if hidden < MIN_FUSED_HIDDEN or hidden > MAX_FUSED_HIDDEN:
        return False
    if not (_is_plain_npu_format(residual) and _is_plain_npu_format(update)):
        return False
    return (
        _resolve_mod_batch_stride(
            gate, residual.shape[0], hidden, residual.device, residual.dtype
        )
        is not None
    )


def can_use_npu_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None = None,
) -> bool:
    """Return whether the fused Ascend NPU gated residual + LN + modulate kernel applies."""
    if not can_defer_npu_gated_residual(residual, update, gate):
        return False
    batch, _, hidden = residual.shape
    if (
        _resolve_mod_batch_stride(scale, batch, hidden, residual.device, residual.dtype)
        is None
    ):
        return False
    if shift is not None and (
        _resolve_mod_batch_stride(shift, batch, hidden, residual.device, residual.dtype)
        is None
    ):
        return False
    return True


def can_use_npu_layernorm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None = None,
) -> bool:
    """Return whether the fused Ascend NPU LN + modulate kernel applies without regression."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if not (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype in _SUPPORTED_DTYPES
        and x.ndim in (2, 3)
        and x.numel() > 0
        and x.is_contiguous()
        and _is_plain_npu_format(x)
    ):
        return False
    hidden = x.shape[-1]
    if hidden < MIN_FUSED_HIDDEN or hidden > MAX_FUSED_HIDDEN:
        return False
    batch = x.shape[0] if x.ndim == 3 else 1
    n_rows = x.numel() // hidden
    # Gate standalone LN+modulate to shapes where Triton beats eager CANN on both A5 and A2.
    if not (hidden > 4096 or (hidden >= 3072 and n_rows >= 8192)):
        return False
    if _resolve_mod_batch_stride(scale, batch, hidden, x.device, x.dtype) is None:
        return False
    if (
        shift is not None
        and _resolve_mod_batch_stride(shift, batch, hidden, x.device, x.dtype) is None
    ):
        return False
    return True


def _launch_ln_mod_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    eps: float,
    *,
    update: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    return_residual: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "triton and torch_npu are required for Ascend NPU LayerNorm modulation"
        )
    if x.device.type != "npu" or x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Expected NPU tensor with dtype in {_SUPPORTED_DTYPES}, "
            f"got device={x.device}, dtype={x.dtype}"
        )
    if x.ndim not in (2, 3) or not x.is_contiguous():
        raise ValueError(
            f"Expected contiguous 2D or 3D x tensor, got shape={tuple(x.shape)}"
        )
    if not _is_plain_npu_format(x):
        raise ValueError("x must have a plain NPU tensor format (ND/NCHW/NCDHW)")

    hidden = x.shape[-1]
    if hidden < MIN_FUSED_HIDDEN or hidden > MAX_FUSED_HIDDEN:
        raise ValueError(
            f"Unsupported hidden size {hidden}; expected in [{MIN_FUSED_HIDDEN}, {MAX_FUSED_HIDDEN}]"
        )

    if x.ndim == 3:
        batch, seq_len, _ = x.shape
    else:
        batch, seq_len = 1, x.shape[0]
    n_rows = batch * seq_len

    s_stride_b = _resolve_mod_batch_stride(scale, batch, hidden, x.device, x.dtype)
    if s_stride_b is None:
        raise ValueError(
            f"Incompatible scale shape {tuple(scale.shape)} for x shape {tuple(x.shape)}"
        )
    has_shift = shift is not None
    b_stride_b = 0
    if has_shift:
        b_stride_b_opt = _resolve_mod_batch_stride(
            shift, batch, hidden, x.device, x.dtype
        )
        if b_stride_b_opt is None:
            raise ValueError(
                f"Incompatible shift shape {tuple(shift.shape)} for x shape {tuple(x.shape)}"
            )
        b_stride_b = b_stride_b_opt

    gated = update is not None
    g_stride_b = 0
    if gated:
        if gate is None:
            raise ValueError("gate is required when update is provided")
        if not (
            update.device == x.device
            and update.dtype == x.dtype
            and update.shape == x.shape
            and update.is_contiguous()
            and _is_plain_npu_format(update)
        ):
            raise ValueError(
                "update must match x shape, dtype, device, contiguity, and plain NPU format"
            )
        g_stride_b_opt = _resolve_mod_batch_stride(
            gate, batch, hidden, x.device, x.dtype
        )
        if g_stride_b_opt is None:
            raise ValueError(
                f"Incompatible gate shape {tuple(gate.shape)} for x shape {tuple(x.shape)}"
            )
        g_stride_b = g_stride_b_opt

    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    with torch.npu.device(dev_idx):
        out = torch.empty_like(x)
        res_out = torch.empty_like(x) if (gated and return_residual) else out

    if n_rows == 0:
        return (out, res_out) if (gated and return_residual) else out

    u_arg = update if gated else x
    g_arg = gate if gated else scale
    b_arg = shift if has_shift else scale
    write_res = gated and return_residual

    is_950 = _is_ascend_950(dev_idx)
    use_2pass = (
        (hidden > 4096)
        or (x.dtype == torch.float32 and hidden > 2048)
        or ((not is_950) and hidden > 2048)
    )

    with torch.npu.device(dev_idx):
        if not use_2pass:
            block_d = triton.next_power_of_2(hidden)
            ub = (
                (16384 if is_950 else 4096) if not gated else (8192 if is_950 else 2048)
            )
            if x.dtype == torch.float32:
                ub //= 2
            block_m = max(1, min(16, ub // block_d))
            if is_950 and block_m == 2:
                block_m = 1
            target_progs = 1024 if is_950 else 160
            n_tiles = triton.cdiv(n_rows, block_m)
            steps = max(1, triton.cdiv(n_tiles, min(_MAX_NPU_GRID, target_progs)))
            grid = triton.cdiv(n_tiles, steps)
            _ln_mod_1pass_npu_kernel[(grid,)](
                out,
                res_out,
                x,
                u_arg,
                g_arg,
                scale,
                b_arg,
                n_rows,
                seq_len,
                g_stride_b,
                s_stride_b,
                b_stride_b,
                steps,
                float(eps),
                D=hidden,
                BLOCK_D=block_d,
                BLOCK_M=block_m,
                GATED=gated,
                HAS_SHIFT=has_shift,
                WRITE_RES=write_res,
            )
        else:
            block_d = 2048
            ub = 8192 if is_950 else 4096
            if x.dtype == torch.float32:
                ub //= 2
            block_m = max(1, min(8, ub // block_d))
            if is_950 and block_m == 2:
                block_m = 1
            target_progs = 1024 if is_950 else 160
            n_tiles = triton.cdiv(n_rows, block_m)
            steps = max(1, triton.cdiv(n_tiles, min(_MAX_NPU_GRID, target_progs)))
            grid = triton.cdiv(n_tiles, steps)
            _ln_mod_2pass_npu_kernel[(grid,)](
                out,
                res_out,
                x,
                u_arg,
                g_arg,
                scale,
                b_arg,
                n_rows,
                seq_len,
                g_stride_b,
                s_stride_b,
                b_stride_b,
                steps,
                float(eps),
                D=hidden,
                BLOCK_D=block_d,
                BLOCK_M=block_m,
                GATED=gated,
                HAS_SHIFT=has_shift,
                WRITE_RES=write_res,
            )

    return (out, res_out) if (gated and return_residual) else out


def npu_layernorm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Fused Ascend NPU ``LayerNorm(x) * (1 + scale)`` with optional ``+ shift``."""
    out = _launch_ln_mod_npu(x, scale, shift, eps)
    assert isinstance(out, torch.Tensor)
    return out


def npu_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor | None,
    eps: float,
    *,
    return_residual: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused Ascend NPU ``r = residual + update * gate; LN(r) * (1 + scale) [+ shift]``."""
    return _launch_ln_mod_npu(
        residual,
        scale,
        shift,
        eps,
        update=update,
        gate=gate,
        return_residual=return_residual,
    )


__all__ = [
    "MAX_FUSED_HIDDEN",
    "MIN_FUSED_HIDDEN",
    "can_defer_npu_gated_residual",
    "can_use_npu_gated_resnorm",
    "can_use_npu_layernorm_modulate",
    "npu_gated_resnorm",
    "npu_layernorm_modulate",
]
