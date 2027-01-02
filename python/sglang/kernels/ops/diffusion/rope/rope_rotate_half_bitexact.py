# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused rotate-half RoPE for bf16 ``(B, S, H, D)`` activations.

Replaces the eager ERNIE-Image per-projection chain

    ``cos/sin -> chunk -> cat(-x2, x1) -> two muls + add -> cat(tail)``

(~7 kernels per q/k, including two full-width concats) with one Triton
kernel, reproducing every aten bf16 rounding boundary bit for bit:

- ``out[i]        = round(round(x1 * cos1) + round(-x2 * sin1))``
- ``out[i + R/2]  = round(round(x2 * cos2) + round( x1 * sin2))``
- columns past the rotary span are copied through unchanged (the eager
  path concatenates them back untouched).

``cos``/``sin`` are precomputed once per forward as ``(B * S, rot_dim)``
bf16 rows — the same values the eager chain materializes per layer via
``torch.cos(freqs).to(dtype)`` — so the per-layer trigonometry disappears
as well.  Negation, the fp32 products and the single-rounded add match
aten elementwise semantics exactly (no reductions are involved), which is
what makes a lossless default-on mount possible; callers still verify the
first call against the eager chain and fall back on any mismatch (see
``ernie_image.py``).
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

# Plain Ascend NPU storage formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_VECTORCORE_CACHE: dict[int, int] = {}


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


def _pick_npu_block_half(half: int) -> int | None:
    """Return an exact power-of-2 tile dividing ``half`` so column loads stay unmasked."""
    if half <= 0:
        return None
    if half % 16 == 0:
        return min(64, half & -half)
    if half in (2, 4, 8):
        return half
    return None


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def can_use_rope_rotate_half_bitexact_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Whether Ascend NPU tensors satisfy all preconditions of ``fused_rope_rotate_half_bitexact``."""
    if not (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and isinstance(x, torch.Tensor)
        and isinstance(cos, torch.Tensor)
        and isinstance(sin, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype is torch.bfloat16
        and x.ndim == 4
        and x.is_contiguous()
        and x.numel() > 0
        and cos.ndim in (2, 4)
    ):
        return False
    batch, seq_len, _, head_dim = x.shape
    rot = cos.shape[-1]
    if not (0 < rot <= head_dim and rot % 2 == 0):
        return False
    if _pick_npu_block_half(rot // 2) is None:
        return False
    table_shape = (batch * seq_len, rot) if cos.ndim == 2 else (batch, seq_len, 1, rot)
    device = x.device
    for tensor in (cos, sin):
        if not (
            tensor.dtype is torch.bfloat16
            and tensor.device == device
            and tensor.shape == table_shape
            and tensor.is_contiguous()
        ):
            return False
    return _is_plain_npu_nd(x, cos, sin)


@triton.jit
def _rope_rotate_half_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    heads,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
    H_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)  # one program per (batch, seq) row
    base = row * heads * D
    hs = tl.arange(0, H_BLOCK)[:, None]
    hmask = hs < heads
    cols = tl.arange(0, HALF_BLOCK)[None, :]
    cmask = cols < HALF
    m = hmask & cmask

    off1 = base + hs * D + cols
    off2 = off1 + HALF
    x1 = tl.load(x_ptr + off1, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + off2, mask=m, other=0.0).to(tl.float32)
    cos1 = tl.load(cos_ptr + row * ROT + cols, mask=cmask, other=0.0).to(tl.float32)
    cos2 = tl.load(cos_ptr + row * ROT + HALF + cols, mask=cmask, other=0.0).to(
        tl.float32
    )
    sin1 = tl.load(sin_ptr + row * ROT + cols, mask=cmask, other=0.0).to(tl.float32)
    sin2 = tl.load(sin_ptr + row * ROT + HALF + cols, mask=cmask, other=0.0).to(
        tl.float32
    )

    # Each product is rounded to bf16 like the eager mul; the store rounds
    # the fp32 add exactly once, like the eager add.
    out1 = round_bf16_to_fp32(x1 * cos1) + round_bf16_to_fp32(-x2 * sin1)
    out2 = round_bf16_to_fp32(x2 * cos2) + round_bf16_to_fp32(x1 * sin2)
    tl.store(out_ptr + off1, out1, mask=m)
    tl.store(out_ptr + off2, out2, mask=m)

    if D > ROT:
        tcols = ROT + tl.arange(0, TAIL_BLOCK)[None, :]
        tmask = hmask & (tcols < D)
        toff = base + hs * D + tcols
        tail = tl.load(x_ptr + toff, mask=tmask, other=0.0)
        tl.store(out_ptr + toff, tail, mask=tmask)


@triton.jit(do_not_specialize=["total_rows", "num_programs"])
def _rope_rotate_half_npu_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    total_rows,
    num_programs,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows64 = total_rows.to(tl.int64)
    np64 = num_programs.to(tl.int64)
    h_blocks = tl.cdiv(HEADS, BLOCK_H)
    total_tasks = rows64 * h_blocks
    h_offs = tl.arange(0, BLOCK_H)
    c_offs = tl.arange(0, BLOCK_HALF)
    if D > ROT:
        t_offs = tl.arange(0, BLOCK_TAIL)

    task = pid
    while task < total_tasks:
        row = task // h_blocks
        hb = task % h_blocks
        h_start = (hb * BLOCK_H).to(tl.int64)
        hmask = (h_start + h_offs) < HEADS
        m = hmask[:, None]

        x_base = x_ptr + row * (HEADS * D) + h_start * D
        o_base = out_ptr + row * (HEADS * D) + h_start * D
        c_base = cos_ptr + row * ROT
        s_base = sin_ptr + row * ROT

        for c_tile in range(0, HALF, BLOCK_HALF):
            c_idx = c_tile + c_offs
            off_2d = h_offs[:, None] * D + c_idx[None, :]
            x1 = tl.load(x_base + off_2d, mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(x_base + HALF + off_2d, mask=m, other=0.0).to(tl.float32)

            cos1 = tl.load(c_base + c_idx).to(tl.float32)[None, :]
            cos2 = tl.load(c_base + HALF + c_idx).to(tl.float32)[None, :]
            sin1 = tl.load(s_base + c_idx).to(tl.float32)[None, :]
            sin2 = tl.load(s_base + HALF + c_idx).to(tl.float32)[None, :]

            # Reproduce every aten BF16 rounding boundary bit-for-bit.
            p1a = (x1 * cos1).to(tl.bfloat16).to(tl.float32)
            p1b = ((-x2) * sin1).to(tl.bfloat16).to(tl.float32)
            out1 = (p1a + p1b).to(tl.bfloat16)

            p2a = (x2 * cos2).to(tl.bfloat16).to(tl.float32)
            p2b = (x1 * sin2).to(tl.bfloat16).to(tl.float32)
            out2 = (p2a + p2b).to(tl.bfloat16)

            tl.store(o_base + off_2d, out1, mask=m)
            tl.store(o_base + HALF + off_2d, out2, mask=m)

        if D > ROT:
            for t_tile in range(ROT, D, BLOCK_TAIL):
                t_idx = t_tile + t_offs
                tmask = hmask[:, None] & (t_idx[None, :] < D)
                toff = h_offs[:, None] * D + t_idx[None, :]
                tail = tl.load(x_base + toff, mask=tmask, other=0.0)
                tl.store(o_base + toff, tail, mask=tmask)

        task += np64


def _fake_rope_rotate_half(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x)


@replay_launches
def _fused_rope_rotate_half_bitexact_cuda(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if not (
        x.is_cuda and x.dtype is torch.bfloat16 and x.ndim == 4 and x.is_contiguous()
    ):
        raise RuntimeError("rotate-half RoPE expects contiguous BF16 CUDA [B, S, H, D]")
    batch, seq_len, heads, head_dim = x.shape
    if cos.ndim not in (2, 4):
        raise RuntimeError("cos must have shape [B * S, rot_dim] or [B, S, 1, rot_dim]")
    rot = cos.shape[-1]
    if not (0 < rot <= head_dim and rot % 2 == 0):
        raise RuntimeError("rot_dim must be positive, even and no larger than head_dim")
    table_shape = (batch * seq_len, rot) if cos.ndim == 2 else (batch, seq_len, 1, rot)
    device = x.device
    for name, tensor in (("cos", cos), ("sin", sin)):
        if not (
            tensor.dtype is torch.bfloat16
            and tensor.device == device
            and tensor.shape == table_shape
            and tensor.is_contiguous()
        ):
            raise RuntimeError(
                f"{name} must be contiguous {table_shape} with x's dtype/device"
            )
    half = rot // 2
    out = torch.empty_like(x)
    tail = head_dim - rot
    with torch.cuda.device(device):
        _rope_rotate_half_kernel[(batch * seq_len,)](
            out,
            x,
            cos,
            sin,
            heads,
            D=head_dim,
            ROT=rot,
            HALF=half,
            H_BLOCK=triton.next_power_of_2(heads),
            HALF_BLOCK=triton.next_power_of_2(half),
            TAIL_BLOCK=triton.next_power_of_2(max(tail, 1)),
        )
    return out


def _fused_rope_rotate_half_bitexact_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if not can_use_rope_rotate_half_bitexact_npu(x, cos, sin):
        raise RuntimeError(
            "rotate-half RoPE expects contiguous plain-ND BF16 NPU [B, S, H, D] "
            "and matching cos/sin tables"
        )
    batch, seq_len, heads, head_dim = x.shape
    rot = cos.shape[-1]
    half = rot // 2
    block_half = _pick_npu_block_half(half)
    assert block_half is not None
    block_h = max(1, min(16, 2048 // block_half, triton.next_power_of_2(heads)))
    tail = head_dim - rot
    block_tail = min(64, triton.next_power_of_2(max(tail, 1)))
    total_rows = batch * seq_len
    h_blocks = triton.cdiv(heads, block_h)
    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_rows * h_blocks, 65535)
    out = torch.empty_like(x)
    with torch.npu.device(dev_idx):
        _rope_rotate_half_npu_kernel[(num_programs,)](
            out,
            x,
            cos,
            sin,
            total_rows,
            num_programs,
            HEADS=heads,
            D=head_dim,
            ROT=rot,
            HALF=half,
            BLOCK_H=block_h,
            BLOCK_HALF=block_half,
            BLOCK_TAIL=block_tail,
        )
    return out


@register_custom_op(
    op_name="triton_fused_rope_rotate_half_bitexact",
    mutates_args=[],
    fake_impl=_fake_rope_rotate_half,
)
def fused_rope_rotate_half_bitexact(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate-half RoPE over the leading ``cos.shape[-1]`` columns of ``x``.

    ``x`` is ``(B, S, H, D)``; ``cos``/``sin`` are contiguous
    ``(B * S, rot_dim)`` rows or ``(B, S, 1, rot_dim)`` broadcast tables.
    Bit-exact vs the eager chunk/neg/cat/mul/add chain.
    """
    if x.device.type == "npu":
        return _fused_rope_rotate_half_bitexact_npu(x, cos, sin)
    return _fused_rope_rotate_half_bitexact_cuda(x, cos, sin)
