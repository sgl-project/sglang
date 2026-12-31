# SPDX-License-Identifier: Apache-2.0
"""Fused Ascend NPU Triton kernel for complex/interleaved rotary embeddings.

Replaces the multi-op eager ``_apply_rotary_emb_complex`` path in
``RotaryEmbedding.forward_npu`` (both precomputed ``complex64`` frequencies and
``(cos, sin)`` complex-derivable interleaved calls) and ``qwen_image21.apply_rope``
across Wan 2.1/2.2, FLUX, FLUX.2, Qwen-Image-2.1, Z-Image, LingBot-World, and other
DiT backbones on Ascend NPU.

Design notes for Ascend NPU (950PR / 910B):
- Uses 3D-burst contiguous loads ``(BLOCK_T, BLOCK_H, BLOCK_D)`` with ``tl.split`` and
  ``tl.interleave`` so both ``x`` and frequency tensors perform unit-stride DMA transfers.
- Views contiguous ``complex64`` frequencies via ``torch.view_as_real`` into paired
  ``(cos, sin)`` FP32 lanes, or reads separate ``(cos, sin)`` directly without allocating
  an intermediate ``torch.complex`` tensor.
- Adapts UB tile budgets per Ascend generation (8192 elements on Ascend 950 / 4096 on
  Ascend 910B, halved for FP32), widens offsets to ``int64`` via
  ``tl.full((), 0, tl.int64)``, and bounds the 1D launch grid to ``<= 65535`` programs.
- Computes rotation in FP32 matching ``_apply_rotary_emb_complex(..., dtype=torch.float32)``
  and leaves ``complex128`` / FP64 callers on the exact eager FP64 path.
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
MAX_FUSED_HEAD_SIZE = 512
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


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_bt",
            "n_tokens",
            "n_heads",
            "f_sb",
            "f_st",
            "sin_sb",
            "sin_st",
            "steps",
        ]
    )
    def _complex_rope_npu_kernel(
        out_ptr,
        x_ptr,
        cos_or_f_ptr,
        sin_ptr,
        n_bt,
        n_tokens,
        n_heads,
        f_sb,
        f_st,
        sin_sb,
        sin_st,
        steps,
        SEPARATE_COS_SIN: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        n_h_blocks = tl.cdiv(n_heads, BLOCK_H)
        bt_group = pid // n_h_blocks
        h_block = pid % n_h_blocks

        D_HALF: tl.constexpr = D // 2
        BLOCK_D_HALF: tl.constexpr = BLOCK_D // 2
        BLOCK_TH: tl.constexpr = BLOCK_T * BLOCK_H

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        dh_offs = tl.arange(0, BLOCK_D_HALF)
        dh_mask = dh_offs < D_HALF
        h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_heads

        head_stride = zero64 + D
        bt_stride = (zero64 + n_heads) * head_stride
        f_sb64 = zero64 + f_sb
        f_st64 = zero64 + f_st
        sin_sb64 = zero64 + sin_sb
        sin_st64 = zero64 + sin_st
        n_tokens64 = zero64 + n_tokens

        for s_i in range(steps):
            t_start = (bt_group * steps + s_i) * BLOCK_T
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < n_bt

            t_offs64 = zero64 + t_offs
            b_idx = t_offs64 // n_tokens64
            tok_idx = t_offs64 % n_tokens64
            f_row_offs = b_idx * f_sb64 + tok_idx * f_st64

            if SEPARATE_COS_SIN:
                sin_row_offs = b_idx * sin_sb64 + tok_idx * sin_st64
                c_mask_2d = t_mask[:, None] & dh_mask[None, :]
                c_val = tl.load(
                    cos_or_f_ptr + f_row_offs[:, None] + dh_offs[None, :],
                    mask=c_mask_2d,
                    other=0.0,
                )
                s_val = tl.load(
                    sin_ptr + sin_row_offs[:, None] + dh_offs[None, :],
                    mask=c_mask_2d,
                    other=0.0,
                )
            else:
                f_mask_2d = t_mask[:, None] & d_mask[None, :]
                f_tile = tl.load(
                    cos_or_f_ptr + f_row_offs[:, None] + d_offs[None, :],
                    mask=f_mask_2d,
                    other=0.0,
                )
                c_val, s_val = tl.split(tl.reshape(f_tile, (BLOCK_T, BLOCK_D_HALF, 2)))

            c_f = c_val.to(tl.float32)[:, None, :]
            s_f = s_val.to(tl.float32)[:, None, :]

            x_offs = (
                t_offs64[:, None, None] * bt_stride
                + (zero64 + h_offs[None, :, None]) * head_stride
                + d_offs[None, None, :]
            )
            x_mask = (
                t_mask[:, None, None] & h_mask[None, :, None] & d_mask[None, None, :]
            )
            x_tile = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
            x1, x2 = tl.split(tl.reshape(x_tile, (BLOCK_TH, BLOCK_D_HALF, 2)))
            x1_f = tl.reshape(x1.to(tl.float32), (BLOCK_T, BLOCK_H, BLOCK_D_HALF))
            x2_f = tl.reshape(x2.to(tl.float32), (BLOCK_T, BLOCK_H, BLOCK_D_HALF))

            o1 = (x1_f * c_f - x2_f * s_f).to(out_ptr.dtype.element_ty)
            o2 = (x2_f * c_f + x1_f * s_f).to(out_ptr.dtype.element_ty)
            out_2d = tl.interleave(
                tl.reshape(o1, (BLOCK_TH, BLOCK_D_HALF)),
                tl.reshape(o2, (BLOCK_TH, BLOCK_D_HALF)),
            )
            out_tile = tl.reshape(out_2d, (BLOCK_T, BLOCK_H, BLOCK_D))
            tl.store(out_ptr + x_offs, out_tile, mask=x_mask)

else:
    _complex_rope_npu_kernel = None


def _resolve_complex_freqs_layout(
    x: torch.Tensor,
    complex_freqs: torch.Tensor,
) -> tuple[torch.Tensor, int, int] | None:
    """Validate ``complex_freqs`` and return ``(freqs_real_flat, f_sb, f_st)``."""
    if complex_freqs.dtype != torch.complex64:
        return None
    if not complex_freqs.is_contiguous():
        return None

    head_size = x.shape[-1]
    if complex_freqs.shape[-1] != head_size // 2:
        return None

    # Accept [S, D//2], [S, 1, D//2], or [B, S, 1, D//2] (broadcasting across heads).
    if x.dim() == 4:
        bsz, num_tokens = x.shape[0], x.shape[1]
    else:
        bsz, num_tokens = 1, x.shape[0]

    freqs_real = torch.view_as_real(complex_freqs).reshape(
        *complex_freqs.shape[:-1], head_size
    )
    if freqs_real.dim() == 2:
        if freqs_real.shape[0] not in (1, num_tokens):
            return None
        f_st = 0 if freqs_real.shape[0] == 1 else freqs_real.stride(0)
        return freqs_real, 0, f_st
    if freqs_real.dim() == 3:
        if freqs_real.shape[1] != 1 or freqs_real.shape[0] not in (1, num_tokens):
            return None
        f_st = 0 if freqs_real.shape[0] == 1 else freqs_real.stride(0)
        return freqs_real, 0, f_st
    if freqs_real.dim() == 4 and x.dim() == 4:
        if (
            freqs_real.shape[2] != 1
            or freqs_real.shape[0] not in (1, bsz)
            or freqs_real.shape[1] not in (1, num_tokens)
        ):
            return None
        f_sb = 0 if freqs_real.shape[0] == 1 else freqs_real.stride(0)
        f_st = 0 if freqs_real.shape[1] == 1 else freqs_real.stride(1)
        return freqs_real, f_sb, f_st
    return None


def _resolve_cos_sin_layout(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[int, int, int, int] | None:
    """Validate half-width ``(cos, sin)`` and return ``(cos_sb, cos_st, sin_sb, sin_st)``."""
    if cos.shape != sin.shape:
        return None
    if not cos.is_contiguous() or not sin.is_contiguous():
        return None
    head_size = x.shape[-1]
    if cos.shape[-1] != head_size // 2:
        return None

    if x.dim() == 4:
        bsz, num_tokens = x.shape[0], x.shape[1]
    else:
        bsz, num_tokens = 1, x.shape[0]

    if cos.dim() == 2:
        if cos.shape[0] not in (1, num_tokens):
            return None
        cos_st = 0 if cos.shape[0] == 1 else cos.stride(0)
        sin_st = 0 if sin.shape[0] == 1 else sin.stride(0)
        return 0, cos_st, 0, sin_st
    if cos.dim() == 3 and x.dim() == 4:
        if cos.shape[0] not in (1, bsz) or cos.shape[1] not in (1, num_tokens):
            return None
        cos_sb = 0 if cos.shape[0] == 1 else cos.stride(0)
        sin_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
        cos_st = 0 if cos.shape[1] == 1 else cos.stride(1)
        sin_st = 0 if sin.shape[1] == 1 else sin.stride(1)
        return cos_sb, cos_st, sin_sb, sin_st
    return None


def _launch_complex_rope_npu(
    x: torch.Tensor,
    cos_or_f: torch.Tensor,
    sin: torch.Tensor,
    f_sb: int,
    f_st: int,
    sin_sb: int,
    sin_st: int,
    separate_cos_sin: bool,
) -> torch.Tensor:
    if x.numel() == 0:
        return torch.empty_like(x)

    head_size = x.shape[-1]
    if x.dim() == 4:
        bsz, num_tokens, num_heads, _ = x.shape
    else:
        num_tokens, num_heads, _ = x.shape
        bsz = 1
    n_bt = bsz * num_tokens

    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    is_950 = _is_ascend_950(dev_idx)
    ub_elems = 8192 if is_950 else 4096
    if x.dtype == torch.float32:
        ub_elems //= 2

    block_d = triton.next_power_of_2(head_size)
    max_bh = 16 if block_d <= 64 else 8
    block_h = min(max_bh, triton.next_power_of_2(num_heads))
    while block_h > 1 and block_h * block_d > ub_elems:
        block_h //= 2
    block_t = max(1, min(8, ub_elems // (block_h * block_d)))

    target_progs = 1024 if is_950 else 160
    n_h_blocks = triton.cdiv(num_heads, block_h)
    n_t_tiles = triton.cdiv(n_bt, block_t)
    max_t_groups = max(1, min(_MAX_NPU_GRID, target_progs) // n_h_blocks)
    steps = max(1, triton.cdiv(n_t_tiles, max_t_groups))
    n_t_groups = triton.cdiv(n_t_tiles, steps)
    num_progs = n_t_groups * n_h_blocks

    out = torch.empty_like(x)
    with torch.npu.device(dev_idx):
        _complex_rope_npu_kernel[(num_progs,)](
            out,
            x,
            cos_or_f,
            sin,
            n_bt,
            num_tokens,
            num_heads,
            f_sb,
            f_st,
            sin_sb,
            sin_st,
            steps,
            SEPARATE_COS_SIN=separate_cos_sin,
            D=head_size,
            BLOCK_D=block_d,
            BLOCK_H=block_h,
            BLOCK_T=block_t,
        )
    return out


def can_use_complex_rope_npu(
    x: torch.Tensor,
    complex_freqs: torch.Tensor,
) -> bool:
    """Return whether the Ascend NPU Triton complex RoPE kernel applies."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if x.device.type != "npu" or complex_freqs.device != x.device:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.dim() not in (3, 4) or x.numel() == 0 or not x.is_contiguous():
        return False
    head_size = x.shape[-1]
    if head_size < 2 or head_size % 2 != 0 or head_size > MAX_FUSED_HEAD_SIZE:
        return False
    layout = _resolve_complex_freqs_layout(x, complex_freqs)
    if layout is None:
        return False
    freqs_real = layout[0]
    if not (_is_plain_npu_format(x) and _is_plain_npu_format(freqs_real)):
        return False
    return True


def apply_complex_rope_npu(
    x: torch.Tensor,
    complex_freqs: torch.Tensor,
) -> torch.Tensor:
    """Apply complex64 rotary position embeddings via fused Triton kernel on Ascend NPU."""
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "triton and torch_npu are required for apply_complex_rope_npu"
        )
    if x.device.type != "npu" or complex_freqs.device != x.device:
        raise ValueError(
            f"Expected x and complex_freqs on the same NPU device, got "
            f"x={x.device}, complex_freqs={complex_freqs.device}"
        )
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported x.dtype={x.dtype}; expected one of {_SUPPORTED_DTYPES}"
        )
    if x.dim() not in (3, 4) or not x.is_contiguous():
        raise ValueError(
            f"Expected contiguous 3D or 4D x tensor, got shape={tuple(x.shape)}"
        )
    head_size = x.shape[-1]
    if head_size < 2 or head_size % 2 != 0 or head_size > MAX_FUSED_HEAD_SIZE:
        raise ValueError(
            f"Unsupported head_size={head_size}; expected even value in [2, {MAX_FUSED_HEAD_SIZE}]"
        )
    layout = _resolve_complex_freqs_layout(x, complex_freqs)
    if layout is None:
        raise ValueError(
            f"Incompatible complex_freqs shape={tuple(complex_freqs.shape)} "
            f"dtype={complex_freqs.dtype} for x shape={tuple(x.shape)}"
        )
    freqs_real, f_sb, f_st = layout
    if not (_is_plain_npu_format(x) and _is_plain_npu_format(freqs_real)):
        raise ValueError(
            "apply_complex_rope_npu requires plain NPU tensor formats (ND/NCHW/NCDHW)"
        )
    return _launch_complex_rope_npu(
        x,
        freqs_real,
        freqs_real,
        f_sb,
        f_st,
        0,
        0,
        separate_cos_sin=False,
    )


def can_use_complex_rope_from_cos_sin_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Return whether Ascend NPU Triton complex RoPE applies directly to ``(cos, sin)``."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if x.device.type != "npu" or cos.device != x.device or sin.device != x.device:
        return False
    if (
        x.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if x.dim() not in (3, 4) or x.numel() == 0 or not x.is_contiguous():
        return False
    head_size = x.shape[-1]
    if head_size < 2 or head_size % 2 != 0 or head_size > MAX_FUSED_HEAD_SIZE:
        return False
    if _resolve_cos_sin_layout(x, cos, sin) is None:
        return False
    if not (
        _is_plain_npu_format(x)
        and _is_plain_npu_format(cos)
        and _is_plain_npu_format(sin)
    ):
        return False
    return True


def apply_complex_rope_from_cos_sin_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved complex RoPE directly from half-width ``(cos, sin)`` on Ascend NPU."""
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "triton and torch_npu are required for apply_complex_rope_from_cos_sin_npu"
        )
    if x.device.type != "npu" or cos.device != x.device or sin.device != x.device:
        raise ValueError(
            f"Expected x, cos, sin on the same NPU device, got "
            f"x={x.device}, cos={cos.device}, sin={sin.device}"
        )
    if (
        x.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"Unsupported dtypes x={x.dtype}, cos={cos.dtype}, sin={sin.dtype}; "
            f"expected one of {_SUPPORTED_DTYPES}"
        )
    if x.dim() not in (3, 4) or not x.is_contiguous():
        raise ValueError(
            f"Expected contiguous 3D or 4D x tensor, got shape={tuple(x.shape)}"
        )
    head_size = x.shape[-1]
    if head_size < 2 or head_size % 2 != 0 or head_size > MAX_FUSED_HEAD_SIZE:
        raise ValueError(
            f"Unsupported head_size={head_size}; expected even value in [2, {MAX_FUSED_HEAD_SIZE}]"
        )
    layout = _resolve_cos_sin_layout(x, cos, sin)
    if layout is None:
        raise ValueError(
            f"Incompatible cos/sin shapes {tuple(cos.shape)}/{tuple(sin.shape)} "
            f"for x shape {tuple(x.shape)}"
        )
    if not (
        _is_plain_npu_format(x)
        and _is_plain_npu_format(cos)
        and _is_plain_npu_format(sin)
    ):
        raise ValueError(
            "apply_complex_rope_from_cos_sin_npu requires plain NPU tensor formats (ND/NCHW/NCDHW)"
        )
    cos_sb, cos_st, sin_sb, sin_st = layout
    return _launch_complex_rope_npu(
        x,
        cos,
        sin,
        cos_sb,
        cos_st,
        sin_sb,
        sin_st,
        separate_cos_sin=True,
    )


__all__ = [
    "MAX_FUSED_HEAD_SIZE",
    "apply_complex_rope_from_cos_sin_npu",
    "apply_complex_rope_npu",
    "can_use_complex_rope_from_cos_sin_npu",
    "can_use_complex_rope_npu",
]
