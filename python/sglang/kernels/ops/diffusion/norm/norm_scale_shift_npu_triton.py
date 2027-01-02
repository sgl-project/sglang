# SPDX-License-Identifier: Apache-2.0
"""Fused Triton LayerNorm/RMSNorm + scale/shift (with optional gated residual) for Ascend NPU.

Fuses the two hot DiT normalization chains executed on every transformer block:

- ``fused_scale_residual_norm_scale_shift_npu``:
  ``residual_out = residual + x * gate`` (or ``residual + x`` when ``gate == 1``)
  ``out = Norm(residual_out, weight, bias, eps) * (1 + scale) + shift``
- ``fused_norm_scale_shift_npu``:
  ``out = Norm(x, weight, bias, eps) * (1 + scale) + shift``

Uses 2D ``(BLOCK_M, BLOCK_D)`` vector reductions along ``axis=1`` with
mask-multiplied centered variance (no ``tl.where`` inside reduction paths) so
Ascend BiShengIR emits vectorized reductions across both Ascend 950 and 910B4.
"""

from __future__ import annotations

from functools import lru_cache

import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

MAX_FUSED_HIDDEN = 8192
_NSS_MIN_NUMEL_LAYERNORM = 16_000_000
_NSS_MIN_HIDDEN_LAYERNORM = 4096

# Modulation / gate broadcast modes encoded as constexpr integers.
_MODE_BCAST_1 = 0  # [1, 1, D] or [D]
_MODE_PER_BATCH = 1  # [B, 1, D]
_MODE_PER_FRAME = 2  # [B, F, 1, D]
_MODE_SCALAR = 3  # scalar (numel == 1)
_MODE_PER_TOKEN = 4  # [B, L, D]


@lru_cache(maxsize=16)
def _is_ascend_950(device_index: int) -> bool:
    if torch_npu is None or not torch.npu.is_available():
        return False
    return "950" in torch.npu.get_device_name(device_index)


def _classify_param_mode(
    param: torch.Tensor, b: int, seq_len: int, hidden: int
) -> tuple[int, int] | None:
    """Return ``(mode, frame_seqlen)`` for a gate/scale/shift tensor, or ``None``."""
    if param.numel() == 1:
        return _MODE_SCALAR, seq_len
    if param.dim() == 1:
        if param.shape[0] == hidden:
            return _MODE_BCAST_1, seq_len
        return None
    if param.dim() == 2:
        if param.shape == (1, hidden):
            return _MODE_BCAST_1, seq_len
        return None
    if param.dim() == 3:
        if param.shape == (1, 1, hidden):
            return _MODE_BCAST_1, seq_len
        if param.shape == (b, 1, hidden):
            return _MODE_PER_BATCH, seq_len
        if param.shape == (b, seq_len, hidden):
            return _MODE_PER_TOKEN, seq_len
        return None
    if param.dim() == 4:
        if (
            param.shape[0] == b
            and param.shape[2] == 1
            and param.shape[3] == hidden
            and param.shape[1] > 0
            and seq_len % param.shape[1] == 0
        ):
            return _MODE_PER_FRAME, seq_len // param.shape[1]
        return None
    return None


if triton is not None:

    @triton.jit
    def _load_mod(
        ptr,
        rows,
        cols,
        col_mask,
        mask,
        seq_len,
        frame_seqlen,
        D: tl.constexpr,
        MODE: tl.constexpr,
    ):
        if MODE == 3:
            return tl.load(ptr).to(tl.float32)
        elif MODE == 0:
            return tl.load(ptr + cols, mask=col_mask, other=0.0).to(tl.float32)[None, :]
        elif MODE == 1:
            b_idx = rows // seq_len
            off = b_idx[:, None].to(tl.int64) * D + cols[None, :]
            return tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)
        elif MODE == 2:
            f_idx = rows // frame_seqlen
            off = f_idx[:, None].to(tl.int64) * D + cols[None, :]
            return tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)
        else:
            # MODE == 4: per-token [B, L, D]
            off = rows[:, None].to(tl.int64) * D + cols[None, :]
            return tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)

    @triton.jit
    def _norm_scale_shift_npu_kernel(
        res_out_ptr,
        out_ptr,
        res_ptr,
        x_ptr,
        gate_ptr,
        weight_ptr,
        bias_ptr,
        scale_ptr,
        shift_ptr,
        N_ROWS,
        seq_len,
        gate_frame_seqlen,
        scale_frame_seqlen,
        shift_frame_seqlen,
        eps,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_RMS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_GATE: tl.constexpr,
        GATE_MODE: tl.constexpr,
        SCALE_MODE: tl.constexpr,
        SHIFT_MODE: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_D)
        row_mask = rows < N_ROWS
        col_mask = cols < D
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None].to(tl.int64) * D + cols[None, :]

        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if HAS_RESIDUAL:
            rv = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                gv = _load_mod(
                    gate_ptr,
                    rows,
                    cols,
                    col_mask,
                    mask,
                    seq_len,
                    gate_frame_seqlen,
                    D=D,
                    MODE=GATE_MODE,
                )
                rv = rv + xv * gv
            else:
                rv = rv + xv
            tl.store(res_out_ptr + offs, rv.to(res_out_ptr.dtype.element_ty), mask=mask)
            hv = rv
        else:
            hv = xv

        inv_d = 1.0 / D
        if IS_RMS:
            var = tl.sum(hv * hv, axis=1) * inv_d
            rstd = tl.rsqrt(var + eps)[:, None]
            normed = hv * rstd
        else:
            mean = tl.sum(hv, axis=1) * inv_d
            diff = hv - mean[:, None]
            if D != BLOCK_D:
                diff = diff * col_mask.to(tl.float32)[None, :]
            var = tl.sum(diff * diff, axis=1) * inv_d
            rstd = tl.rsqrt(var + eps)[:, None]
            normed = diff * rstd

        if HAS_WEIGHT:
            w = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            normed = normed * w
        if HAS_BIAS:
            b = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)[
                None, :
            ]
            normed = normed + b

        sc = _load_mod(
            scale_ptr,
            rows,
            cols,
            col_mask,
            mask,
            seq_len,
            scale_frame_seqlen,
            D=D,
            MODE=SCALE_MODE,
        )
        sh = _load_mod(
            shift_ptr,
            rows,
            cols,
            col_mask,
            mask,
            seq_len,
            shift_frame_seqlen,
            D=D,
            MODE=SHIFT_MODE,
        )
        out = normed * (1.0 + sc) + sh
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_norm_scale_shift_npu(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    norm_type: str,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | int | None = None,
) -> bool:
    """Return whether the Ascend NPU fused Triton kernel applies to this call."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if norm_type not in ("layer", "rms"):
        return False
    if x.device.type != "npu" or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x.dim() != 3 or x.numel() == 0 or not x.is_contiguous():
        return False

    b, seq_len, hidden = x.shape
    if hidden <= 0 or hidden > MAX_FUSED_HIDDEN:
        return False

    if not isinstance(scale, torch.Tensor) or not isinstance(shift, torch.Tensor):
        return False
    if scale.device != x.device or shift.device != x.device:
        return False
    if not scale.is_contiguous() or not shift.is_contiguous():
        return False

    scale_info = _classify_param_mode(scale, b, seq_len, hidden)
    shift_info = _classify_param_mode(shift, b, seq_len, hidden)
    if scale_info is None or shift_info is None:
        return False

    if weight is not None:
        if (
            weight.device != x.device
            or not weight.is_contiguous()
            or weight.numel() != hidden
        ):
            return False
    if bias is not None:
        if (
            norm_type == "rms"
            or bias.device != x.device
            or not bias.is_contiguous()
            or bias.numel() != hidden
        ):
            return False

    if residual is not None:
        if (
            residual.device != x.device
            or residual.dtype != x.dtype
            or residual.shape != x.shape
            or not residual.is_contiguous()
        ):
            return False
        if isinstance(gate, int):
            if gate != 1:
                return False
        elif isinstance(gate, torch.Tensor):
            if (
                gate.device != x.device
                or gate.dtype != x.dtype
                or not gate.is_contiguous()
            ):
                return False
            if _classify_param_mode(gate, b, seq_len, hidden) is None:
                return False
        elif gate is not None:
            return False
    else:
        # For standalone LayerNorm + 3D scale/shift on small tensors, CANN's
        # native LayerNorm + fused_scale_shift avoids Triton launch overhead.
        if (
            norm_type == "layer"
            and scale_info[0] != _MODE_PER_FRAME
            and shift_info[0] != _MODE_PER_FRAME
            and x.numel() < _NSS_MIN_NUMEL_LAYERNORM
            and hidden < _NSS_MIN_HIDDEN_LAYERNORM
        ):
            return False

    return True


def _launch_norm_scale_shift_npu(
    *,
    residual: torch.Tensor | None,
    x: torch.Tensor,
    gate: torch.Tensor | int | None,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    norm_type: str,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "fused_norm_scale_shift_npu requires both triton and torch_npu"
        )
    if norm_type not in ("layer", "rms"):
        raise ValueError(
            f"Unsupported norm_type={norm_type!r}; expected 'layer' or 'rms'"
        )
    if x.device.type != "npu":
        raise ValueError(f"Expected NPU tensor for x, got device={x.device}")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Expected bf16/fp16 x, got dtype={x.dtype}")
    if x.dim() != 3:
        raise ValueError(
            f"Expected 3D [B, L, D] tensor for x, got shape={tuple(x.shape)}"
        )
    if not x.is_contiguous():
        raise ValueError("Expected contiguous tensor for x")

    b, seq_len, hidden = x.shape
    if hidden <= 0 or hidden > MAX_FUSED_HIDDEN:
        raise ValueError(
            f"Unsupported hidden_size={hidden}; expected 1 <= D <= {MAX_FUSED_HIDDEN}"
        )
    if not scale.is_contiguous() or not shift.is_contiguous():
        raise ValueError("Expected contiguous scale and shift tensors")
    if scale.device != x.device or shift.device != x.device:
        raise ValueError("scale and shift must be on the same device as x")

    scale_info = _classify_param_mode(scale, b, seq_len, hidden)
    shift_info = _classify_param_mode(shift, b, seq_len, hidden)
    if scale_info is None:
        raise ValueError(
            f"Unsupported scale shape {tuple(scale.shape)} for x shape {tuple(x.shape)}"
        )
    if shift_info is None:
        raise ValueError(
            f"Unsupported shift shape {tuple(shift.shape)} for x shape {tuple(x.shape)}"
        )
    scale_mode, scale_frame_seqlen = scale_info
    shift_mode, shift_frame_seqlen = shift_info

    if weight is not None:
        if (
            weight.device != x.device
            or not weight.is_contiguous()
            or weight.numel() != hidden
        ):
            raise ValueError(
                f"Expected contiguous weight of numel={hidden} on {x.device}"
            )
    if bias is not None:
        if norm_type == "rms":
            raise ValueError("RMSNorm does not accept a bias tensor")
        if (
            bias.device != x.device
            or not bias.is_contiguous()
            or bias.numel() != hidden
        ):
            raise ValueError(
                f"Expected contiguous bias of numel={hidden} on {x.device}"
            )

    has_residual = residual is not None
    has_gate = False
    gate_mode = _MODE_BCAST_1
    gate_frame_seqlen = seq_len
    if has_residual:
        if (
            residual.device != x.device
            or residual.dtype != x.dtype
            or residual.shape != x.shape
            or not residual.is_contiguous()
        ):
            raise ValueError(
                "residual must be contiguous with the same shape, dtype, and device as x"
            )
        if isinstance(gate, int):
            if gate != 1:
                raise ValueError(f"Only int gate == 1 is supported, got gate={gate}")
        elif isinstance(gate, torch.Tensor):
            if (
                gate.device != x.device
                or gate.dtype != x.dtype
                or not gate.is_contiguous()
            ):
                raise ValueError(
                    "gate must be contiguous with the same dtype and device as x"
                )
            gate_info = _classify_param_mode(gate, b, seq_len, hidden)
            if gate_info is None:
                raise ValueError(
                    f"Unsupported gate shape {tuple(gate.shape)} for x shape {tuple(x.shape)}"
                )
            has_gate = True
            gate_mode, gate_frame_seqlen = gate_info
        elif gate is not None:
            raise ValueError(f"Unsupported gate type {type(gate).__name__}")

    n_rows = b * seq_len
    block_d = triton.next_power_of_2(hidden)
    dev_idx = x.device.index if x.device.index is not None else 0
    is_950 = _is_ascend_950(dev_idx)
    ub_budget = 16384 if is_950 else 8192
    block_m = max(1, min(32, ub_budget // block_d))
    min_progs = 112 if is_950 else 80
    while block_m > 1 and triton.cdiv(n_rows, block_m) < min_progs:
        block_m //= 2
    # Avoid BLOCK_M == 2 on Ascend 950 (BiShengIR miscompiles (1, BLOCK_D)
    # broadcasts onto (2, BLOCK_D) tiles for BLOCK_D >= 4096).
    if is_950 and block_m == 2:
        block_m = 1

    res_out = torch.empty_like(x) if has_residual else x
    out = torch.empty_like(x)
    grid = (triton.cdiv(n_rows, block_m),)
    _norm_scale_shift_npu_kernel[grid](
        res_out,
        out,
        residual if has_residual else x,
        x,
        gate.reshape(-1) if has_gate else x,
        weight.reshape(-1) if weight is not None else x,
        bias.reshape(-1) if bias is not None else x,
        scale.reshape(-1),
        shift.reshape(-1),
        n_rows,
        seq_len,
        gate_frame_seqlen,
        scale_frame_seqlen,
        shift_frame_seqlen,
        float(eps),
        D=hidden,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        IS_RMS=(norm_type == "rms"),
        HAS_RESIDUAL=has_residual,
        HAS_GATE=has_gate,
        GATE_MODE=gate_mode,
        SCALE_MODE=scale_mode,
        SHIFT_MODE=shift_mode,
        HAS_WEIGHT=(weight is not None),
        HAS_BIAS=(bias is not None),
    )
    if has_residual:
        return out, res_out
    return out


def fused_scale_residual_norm_scale_shift_npu(
    *,
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int | None,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    norm_type: str,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``r = residual + x * gate; out = Norm(r) * (1 + scale) + shift`` on NPU."""
    result = _launch_norm_scale_shift_npu(
        residual=residual,
        x=x,
        gate=gate,
        shift=shift,
        scale=scale,
        weight=weight,
        bias=bias,
        norm_type=norm_type,
        eps=eps,
    )
    assert isinstance(result, tuple)
    return result


def fused_norm_scale_shift_npu(
    *,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    norm_type: str,
    eps: float,
) -> torch.Tensor:
    """Fused ``out = Norm(x) * (1 + scale) + shift`` on Ascend NPU."""
    result = _launch_norm_scale_shift_npu(
        residual=None,
        x=x,
        gate=None,
        shift=shift,
        scale=scale,
        weight=weight,
        bias=bias,
        norm_type=norm_type,
        eps=eps,
    )
    assert isinstance(result, torch.Tensor)
    return result


__all__ = [
    "can_use_norm_scale_shift_npu",
    "fused_norm_scale_shift_npu",
    "fused_scale_residual_norm_scale_shift_npu",
]
