# SPDX-License-Identifier: Apache-2.0
"""Replicate-padded FP32 depthwise resampling convs for alias-free activations.

The alias-free resamplers in ``runtime/models/vaes/alias_free.py`` run a
Kaiser-sinc depthwise filter over a replicate-padded signal:

* ``DownSample1d`` / ``LowPassFilter1d``:
  ``F.conv1d(F.pad(x, (pad_left, pad_right), mode="replicate"), filter, stride=2, groups=C)``.
* ``UpSample1d``:
  ``F.conv_transpose1d(F.pad(x, (pad, pad), mode="replicate"), filter, stride=2, groups=C)``,
  ``mul_(ratio)`` and the ``[pad_left:-pad_right]`` crop.

cuDNN serves both with one FP32 FMA per tap, taps ascending (the down conv in
``conv_depthwise2d_forward_kernel_generic``, the up conv in
``dgrad2d_grouped_direct_kernel``). These kernels replay that order and fold
the replicate padding into the filter loop, so the pad pass and the separate
multiply/crop passes disappear. CUDA FP32 only; callers verify once per
signature through a ``BitExactFusionGate`` and keep the eager chain as the
fallback.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_BLOCK_T = 512
# Long down-sampled outputs run ~1.7x faster with 2 elements per thread.
_WIDE_DOWN_T = 30000
# 32-bit element offsets stay exact below this many elements per tensor.
_MAX_ELEMS = 1 << 31


def _check(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, int]:
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError(f"expected FP32, got {x.dtype}/{weight.dtype}")
    if x.dim() != 3 or weight.dim() != 3:
        raise ValueError(
            f"expected [B, C, T] and [1|C, 1, K], got {tuple(x.shape)} / {tuple(weight.shape)}"
        )
    if weight.shape[0] not in (1, x.shape[1]):
        raise ValueError(
            f"expected shared or per-channel depthwise weight, got {tuple(x.shape)} / {tuple(weight.shape)}"
        )
    if weight.shape[1] != 1:
        raise ValueError(
            f"expected depthwise weight [C, 1, K], got {tuple(weight.shape)}"
        )
    if not x.is_contiguous():
        raise ValueError("alias-free conv requires a contiguous input")
    return x.shape[1], weight.shape[2]


@triton.jit
def _conv1d_depthwise_replicate_pad_fma_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    channels,
    t_in,
    t_out,
    stride: tl.constexpr,
    taps: tl.constexpr,
    pad_left: tl.constexpr,
    block_t: tl.constexpr,
):
    row = tl.program_id(0)  # batch * channels + channel
    channel = row % channels
    o = tl.program_id(1) * block_t + tl.arange(0, block_t)
    live = o < t_out
    x_row = x_ptr + row.to(tl.int64) * t_in
    acc = tl.zeros((block_t,), tl.float32)
    for tap in tl.static_range(taps):
        pos = o * stride + tap - pad_left
        pos = tl.minimum(tl.maximum(pos, 0), t_in - 1)
        x = tl.load(x_row + pos, mask=live, other=0.0)
        acc = tl.fma(x, tl.load(w_ptr + channel * taps + tap), acc)
    tl.store(out_ptr + row.to(tl.int64) * t_out + o, acc, mask=live)


@triton.jit
def _conv_transpose1d_depthwise_replicate_pad_fma_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    channels,
    t_in,
    t_out,
    ratio: tl.constexpr,
    taps: tl.constexpr,
    pad_in: tl.constexpr,
    pad_left: tl.constexpr,
    block_t: tl.constexpr,
):
    row = tl.program_id(0)  # batch * channels + channel
    channel = row % channels
    o = tl.program_id(1) * block_t + tl.arange(0, block_t)
    live = o < t_out
    j = o + pad_left
    x_row = x_ptr + row.to(tl.int64) * t_in
    acc = tl.zeros((block_t,), tl.float32)
    for tap in tl.static_range(taps):
        src = j - tap
        ok = live & (src >= 0) & (src % ratio == 0)
        pos = src // ratio - pad_in
        pos = tl.minimum(tl.maximum(pos, 0), t_in - 1)
        x = tl.load(x_row + pos, mask=ok, other=0.0)
        w = tl.load(w_ptr + channel * taps + tap)
        acc = tl.where(ok, tl.fma(x, w, acc), acc)
    acc = acc * ratio
    tl.store(out_ptr + row.to(tl.int64) * t_out + o, acc, mask=live)


def _autocast_downcasts_cuda_fp32() -> bool:
    if not torch.is_autocast_enabled("cuda"):
        return False
    try:
        return torch.get_autocast_dtype("cuda") != torch.float32
    except Exception:  # pragma: no cover - old torch without the query
        return True


def can_use_alias_free_depthwise_resample(
    x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """True when the fused replicate-pad depthwise resample kernels support ``x``."""
    return (
        isinstance(x, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and x.is_cuda
        and weight.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.dim() == 3
        and x.numel() > 0
        and x.is_contiguous()
        and weight.dim() == 3
        and weight.shape[1] == 1
        and weight.shape[2] > 0
        and weight.shape[0] in (1, x.shape[1])
        and x.numel() < _MAX_ELEMS
        and not _autocast_downcasts_cuda_fp32()
    )


def _expand_weight(weight: torch.Tensor, channels: int) -> torch.Tensor:
    return weight.expand(channels, -1, -1).contiguous()


def conv1d_depthwise_replicate_pad_fma(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    stride: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """``F.conv1d(F.pad(x, (pad_left, pad_right), mode="replicate"), weight, stride, groups=C)``.

    ``weight`` is ``[1, 1, K]`` (shared filter) or ``[C, 1, K]``. Guard with
    :func:`can_use_alias_free_depthwise_resample`.
    """
    channels, taps = _check(x, weight)
    if stride < 1 or pad_left < 0 or pad_right < 0:
        raise ValueError(
            f"bad conv geometry stride={stride} pad=({pad_left},{pad_right})"
        )
    batch, _, t_in = x.shape
    t_out = (t_in + pad_left + pad_right - taps) // stride + 1
    if t_out <= 0:
        raise ValueError("empty output for the requested conv geometry")
    out = torch.empty(batch, channels, t_out, device=x.device, dtype=torch.float32)
    w = _expand_weight(weight, channels)
    with torch.cuda.device(x.device):
        _conv1d_depthwise_replicate_pad_fma_kernel[
            (batch * channels, triton.cdiv(t_out, _BLOCK_T))
        ](
            x,
            w,
            out,
            channels,
            t_in,
            t_out,
            stride=stride,
            taps=taps,
            pad_left=pad_left,
            block_t=_BLOCK_T,
            num_warps=8 if t_out >= _WIDE_DOWN_T else 4,
        )
    return out


def conv_transpose1d_depthwise_replicate_pad_fma(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    ratio: int,
    pad_in: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """``F.conv_transpose1d(F.pad(x,(pad_in,pad_in),'replicate'), weight, ratio, groups=C).mul_(ratio)[..., pad_left:-pad_right]``.

    ``weight`` is ``[1, 1, K]`` (shared filter) or ``[C, 1, K]``. Guard with
    :func:`can_use_alias_free_depthwise_resample`.
    """
    channels, taps = _check(x, weight)
    if ratio < 1 or pad_in < 0 or pad_left < 0 or pad_right < 0:
        raise ValueError(
            f"bad conv_transpose geometry ratio={ratio} pad={pad_in}/{pad_left}/{pad_right}"
        )
    batch, _, t_in = x.shape
    raw = (t_in + 2 * pad_in - 1) * ratio + taps
    t_out = raw - pad_left - pad_right
    if t_out <= 0:
        raise ValueError("empty output for the requested conv_transpose geometry")
    out = torch.empty(batch, channels, t_out, device=x.device, dtype=torch.float32)
    w = _expand_weight(weight, channels)
    with torch.cuda.device(x.device):
        _conv_transpose1d_depthwise_replicate_pad_fma_kernel[
            (batch * channels, triton.cdiv(t_out, _BLOCK_T))
        ](
            x,
            w,
            out,
            channels,
            t_in,
            t_out,
            ratio=ratio,
            taps=taps,
            pad_in=pad_in,
            pad_left=pad_left,
            block_t=_BLOCK_T,
        )
    return out
