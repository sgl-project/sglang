# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2TurboVAEArchConfig,
    Magi2TurboVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.models.vaes.common import ParallelTiledVAE
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanUpsample, unpatchify
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import (
    can_fold_upsample_conv,
    clear_weight_fold,
    folded_upsample_weight,
    register_weight_fold,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

# Hardcoded inside every resnet norm; resnet_norm_eps only reaches the shortcut norm.
RESNET_INNER_NORM_EPS = 1e-8
_TRITON_MAX_CHANNELS = 1024


def _gpu_turbo_fast_enabled() -> bool:
    return (
        _HAS_TRITON and torch.cuda.is_available() and envs.SGLANG_MAGI2_TURBO_VAE_FAST
    )


_rocm_turbo_fast_enabled = _gpu_turbo_fast_enabled


def _is_exact_turbo_request(gate: VaeFastPathGate | None) -> bool:
    """Return True when the current request explicitly asks for bit-exact output."""
    if gate is not None and not gate.enabled:
        return True
    ctx = get_forward_context_or_none()
    if ctx is not None and ctx.forward_batch is not None:
        params = getattr(ctx.forward_batch, "sampling_params", None)
        if getattr(params, "quality", None) == "exact":
            return True
    return False


def _is_dense_ndhwc(x: torch.Tensor) -> bool:
    return (
        x.ndim == 5
        and x.shape[1] > 1
        and x.stride(1) == 1
        and x.is_contiguous(memory_format=torch.channels_last_3d)
    )


def _can_use_ndhwc_triton(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.numel() > 0
        and _is_dense_ndhwc(x)
        and x.shape[1] <= _TRITON_MAX_CHANNELS
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["T", "hw"])
    def _rms_norm_act_pad_ndhwc_kernel(
        x_ptr,
        bias_ptr,
        out_ptr,
        T,
        hw,
        C: tl.constexpr,
        eps,
        PAD_T: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACT_MODE: tl.constexpr,  # 0=none, 1=silu, 2=relu
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_hw = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        t_i64 = tl.cast(T, tl.int64)
        hw_i64 = tl.cast(hw, tl.int64)
        b_idx = bt // t_i64
        t_idx = bt - b_idx * t_i64

        hw_offs = pid_hw * ROWS + tl.arange(0, ROWS).to(tl.int64)
        row_mask = hw_offs < hw_i64
        col_ids = tl.arange(0, BLOCK_C)
        col_mask = col_ids < C
        mask = row_mask[:, None] & col_mask[None, :]

        in_rows = bt * hw_i64 + hw_offs
        x_offs = in_rows[:, None] * C + col_ids[None, :]
        x = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(bias_ptr + col_ids, mask=col_mask, other=0.0).to(tl.float32)
            x = (x + b[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

        var = tl.sum(x * x, axis=1) / C
        inv_rms = tl.rsqrt(var + eps)
        y = (x * inv_rms[:, None]).to(out_ptr.dtype.element_ty)

        if ACT_MODE == 1:
            yf = y.to(tl.float32)
            y = (yf * tl.sigmoid(yf)).to(out_ptr.dtype.element_ty)
        elif ACT_MODE == 2:
            yf = y.to(tl.float32)
            y = tl.maximum(yf, 0.0).to(out_ptr.dtype.element_ty)

        if PAD_T == 0:
            tl.store(out_ptr + x_offs, y, mask=mask)
        else:
            t_out = t_i64 + 2 * PAD_T
            out_base = b_idx * (t_out * hw_i64) + hw_offs
            out_row_mid = out_base + (t_idx + PAD_T) * hw_i64
            tl.store(
                out_ptr + out_row_mid[:, None] * C + col_ids[None, :],
                y,
                mask=mask,
            )
            if t_idx == 0:
                for p in tl.static_range(0, PAD_T):
                    out_row_l = out_base + p * hw_i64
                    tl.store(
                        out_ptr + out_row_l[:, None] * C + col_ids[None, :],
                        y,
                        mask=mask,
                    )
            if t_idx == t_i64 - 1:
                for p in tl.static_range(0, PAD_T):
                    out_row_r = out_base + (t_i64 + PAD_T + p) * hw_i64
                    tl.store(
                        out_ptr + out_row_r[:, None] * C + col_ids[None, :],
                        y,
                        mask=mask,
                    )

    @triton.jit(do_not_specialize=["H", "W"])
    def _upsample2x_nhwc_kernel(
        x_ptr,  # [N, H, W, C] contiguous
        out_ptr,  # [N, 2*H, 2*W, C] contiguous
        H,
        W,
        C: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_w = tl.program_id(0).to(tl.int64)
        nh = tl.program_id(1).to(tl.int64)
        h_i64 = tl.cast(H, tl.int64)
        w_i64 = tl.cast(W, tl.int64)
        n_idx = nh // h_i64
        h_idx = nh - n_idx * h_i64

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        w_mask = w_offs < w_i64
        c_offs = tl.arange(0, BLOCK_C)
        mask = w_mask[:, None] & (c_offs[None, :] < C)

        in_base = (nh * w_i64 + w_offs)[:, None] * C + c_offs[None, :]
        vals = tl.load(x_ptr + in_base, mask=mask)

        w2 = w_i64 * 2
        out_row0 = (n_idx * (h_i64 * 2) + h_idx * 2) * w2
        out_row1 = out_row0 + w2
        col0 = (w_offs * 2)[:, None] * C + c_offs[None, :]
        col1 = (w_offs * 2 + 1)[:, None] * C + c_offs[None, :]
        tl.store(out_ptr + out_row0 * C + col0, vals, mask=mask)
        tl.store(out_ptr + out_row0 * C + col1, vals, mask=mask)
        tl.store(out_ptr + out_row1 * C + col0, vals, mask=mask)
        tl.store(out_ptr + out_row1 * C + col1, vals, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _bias_residual_add_ndhwc_kernel(
        h_ptr,
        bias_ptr,
        res_ptr,
        out_ptr,
        n_rows,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_ids = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
        n_rows_i64 = tl.cast(n_rows, tl.int64)
        col_ids = tl.arange(0, BLOCK_C)
        col_mask = col_ids < C
        mask = (row_ids[:, None] < n_rows_i64) & col_mask[None, :]
        offs = row_ids[:, None] * C + col_ids[None, :]
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(bias_ptr + col_ids, mask=col_mask, other=0.0).to(tl.float32)
            h = (h + b[None, :]).to(h_ptr.dtype.element_ty).to(tl.float32)
        out = (h + r).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["T", "HW"])
    def _pixels_to_uint8_thwc_kernel(
        in_ptr,  # [3, T, H, W] contiguous
        out_ptr,  # [T, H, W, 3] contiguous
        T,
        HW,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.program_id(1).to(tl.int64)
        hw_i64 = tl.cast(HW, tl.int64)
        t_i64 = tl.cast(T, tl.int64)
        hw_offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = hw_offs < hw_i64
        t_hw = t_i64 * hw_i64
        base_in = t_idx * hw_i64 + hw_offs
        base_out = (t_idx * hw_i64 + hw_offs) * 3

        for c in tl.static_range(0, 3):
            v = tl.load(in_ptr + c * t_hw + base_in, mask=mask, other=0.0).to(
                tl.float32
            )
            v = tl.minimum(tl.maximum(v * 0.5 + 0.5, 0.0), 1.0) * 255.0
            u = v.to(tl.uint8)
            tl.store(out_ptr + base_out + c, u, mask=mask)

    @triton.jit(do_not_specialize=["t_start", "Hp", "Wp"])
    def _unpatchify2x_to_uint8_thwc_ndhwc_kernel(
        in_ptr,  # [1, T, Hp, Wp, 12] contiguous (NDHWC of [1, 12, T, Hp, Wp])
        out_ptr,  # [t_out, 2*Hp, 2*Wp, 3] contiguous uint8
        t_start,
        Hp,
        Wp,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0).to(tl.int64)
        hp_idx = tl.program_id(1).to(tl.int64)
        t_out_idx = tl.program_id(2).to(tl.int64)
        hp_i64 = tl.cast(Hp, tl.int64)
        wp_i64 = tl.cast(Wp, tl.int64)
        t_in = tl.cast(t_start, tl.int64) + t_out_idx

        wp_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        w_mask = wp_offs < wp_i64
        in_base = ((t_in * hp_i64 + hp_idx) * wp_i64 + wp_offs) * 12

        h2 = hp_i64 * 2
        w2 = wp_i64 * 2
        # Matches wanvae.unpatchify: rearrange "b (c r q) f h w -> b c f (h q) (w r)"
        # so channel index is c * 4 + r * 2 + q for output pixel (h*2 + q, w*2 + r, c).
        for q in tl.static_range(0, 2):
            out_row = (t_out_idx * h2 + hp_idx * 2 + q) * w2
            for r in tl.static_range(0, 2):
                out_pix = (out_row + wp_offs * 2 + r) * 3
                for c in tl.static_range(0, 3):
                    ch = c * 4 + r * 2 + q
                    v = tl.load(in_ptr + in_base + ch, mask=w_mask, other=0.0).to(
                        tl.float32
                    )
                    v = tl.minimum(tl.maximum(v * 0.5 + 0.5, 0.0), 1.0) * 255.0
                    tl.store(out_ptr + out_pix + c, v.to(tl.uint8), mask=w_mask)


def fused_rms_norm_act_pad_ndhwc(
    x: torch.Tensor,
    eps: float,
    act_mode: int,
    pad_t: int,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass channel RMSNorm + optional conv_bias + SiLU/ReLU + temporal replicate pad in NDHWC."""
    b, c, t, h, w = x.shape
    out = torch.empty(
        (b, c, t + 2 * pad_t, h, w),
        dtype=x.dtype,
        device=x.device,
        memory_format=torch.channels_last_3d,
    )
    block_c = triton.next_power_of_2(c)
    rows = max(4, min(64, 4096 // block_c))
    num_warps = 8 if block_c == 128 else 4
    hw = h * w
    bias_arg = conv_bias.contiguous() if conv_bias is not None else x
    with torch.cuda.device(x.device):
        _rms_norm_act_pad_ndhwc_kernel[(triton.cdiv(hw, rows), b * t)](
            x,
            bias_arg,
            out,
            t,
            hw,
            C=c,
            eps=eps,
            PAD_T=pad_t,
            HAS_BIAS=conv_bias is not None,
            ACT_MODE=act_mode,
            ROWS=rows,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
    return out


def triton_upsample2x_nhwc(x_nhwc: torch.Tensor) -> torch.Tensor:
    """Bit-exact 2x2 nearest-exact spatial upsample directly in NHWC layout."""
    n, c, h, w = x_nhwc.shape
    x_raw = x_nhwc.permute(0, 2, 3, 1)
    if not x_raw.is_contiguous():
        x_raw = x_raw.contiguous()
    out_raw = torch.empty(
        (n, h * 2, w * 2, c), dtype=x_nhwc.dtype, device=x_nhwc.device
    )
    block_c = triton.next_power_of_2(c)
    block_w = max(1, min(32, 2048 // block_c))
    with torch.cuda.device(x_nhwc.device):
        _upsample2x_nhwc_kernel[(triton.cdiv(w, block_w), n * h)](
            x_raw,
            out_raw,
            h,
            w,
            C=c,
            BLOCK_W=block_w,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return out_raw.permute(0, 3, 1, 2)


def fused_bias_residual_add_ndhwc(
    h: torch.Tensor,
    res: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Single-pass ``(h + bias) + res`` in NDHWC without an extra Conv3d bias add_ pass."""
    b, c, t, hh, ww = h.shape
    n_rows = b * t * hh * ww
    out = h if inplace else torch.empty_like(h)
    block_c = triton.next_power_of_2(c)
    rows = max(4, min(32, 4096 // block_c))
    num_warps = 8 if rows * block_c >= 2048 else 4
    bias_arg = bias.contiguous() if bias is not None else h
    with torch.cuda.device(h.device):
        _bias_residual_add_ndhwc_kernel[(triton.cdiv(n_rows, rows),)](
            h,
            bias_arg,
            res,
            out,
            n_rows,
            C=c,
            HAS_BIAS=bias is not None,
            ROWS=rows,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
    return out


def pixels_to_uint8_thwc(pixels_3thw: torch.Tensor) -> torch.Tensor:
    """Convert ``[3, T, H, W]`` pixels in ``[-1, 1]`` to contiguous ``[T, H, W, 3]`` uint8."""
    _, t, h, w = pixels_3thw.shape
    if t == 0:
        return torch.empty((0, h, w, 3), dtype=torch.uint8, device=pixels_3thw.device)
    if (
        _HAS_TRITON
        and pixels_3thw.is_cuda
        and pixels_3thw.shape[0] == 3
        and t <= 65535
        and not torch.compiler.is_compiling()
    ):
        p = pixels_3thw if pixels_3thw.is_contiguous() else pixels_3thw.contiguous()
        hw = h * w
        out = torch.empty((t, h, w, 3), dtype=torch.uint8, device=p.device)
        block = 1024
        with torch.cuda.device(p.device):
            _pixels_to_uint8_thwc_kernel[(triton.cdiv(hw, block), t)](
                p, out, t, hw, BLOCK=block, num_warps=4
            )
        return out

    # Chunked fallback avoids a full-video FP32 copy alongside resident weights.
    chunks = []
    for part in pixels_3thw.split(16, dim=1):
        rgb = part.float().mul(0.5).add_(0.5).clamp_(0, 1).mul_(255)
        chunks.append(rgb.permute(1, 2, 3, 0).to(torch.uint8).contiguous())
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


def unpatchify_to_uint8_thwc_ndhwc(
    x_ndhwc: torch.Tensor, t_start: int, t_end: int
) -> torch.Tensor:
    """Fused 2x2 unpatchify + temporal trim + ``uint8`` THWC directly from NDHWC ``conv_out``."""
    if x_ndhwc.ndim != 5:
        raise ValueError(f"Expected 5D tensor [1, 12, T, Hp, Wp], got {x_ndhwc.shape}")
    b, c, t_total, hp, wp = x_ndhwc.shape
    if b != 1 or c != 12:
        raise ValueError(
            f"Expected shape [1, 12, T, Hp, Wp], got {tuple(x_ndhwc.shape)}"
        )
    if not (0 <= t_start <= t_end <= t_total):
        raise ValueError(
            f"Invalid trim slice [{t_start}:{t_end}] for temporal length {t_total}"
        )
    t_out = t_end - t_start
    if t_out == 0:
        return torch.empty(
            (0, hp * 2, wp * 2, 3), dtype=torch.uint8, device=x_ndhwc.device
        )
    if hp > 65535 or t_out > 65535:
        raise ValueError(
            f"Grid dimensions (Hp={hp}, t_out={t_out}) exceed 65535 launch limit"
        )
    # Permute of a dense channels_last_3d tensor is a zero-copy view; .contiguous()
    # guards size-1 dims whose strides may not be strictly canonical.
    x_raw = x_ndhwc.permute(0, 2, 3, 4, 1).contiguous()
    out = torch.empty(
        (t_out, hp * 2, wp * 2, 3), dtype=torch.uint8, device=x_ndhwc.device
    )
    block_w = 128
    with torch.cuda.device(x_ndhwc.device):
        _unpatchify2x_to_uint8_thwc_ndhwc_kernel[(triton.cdiv(wp, block_w), hp, t_out)](
            x_raw, out, t_start, hp, wp, BLOCK_W=block_w, num_warps=4
        )
    return out


def rms_norm_channels(x: torch.Tensor, eps: float) -> torch.Tensor:
    if x.dtype in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled():
        # The cast owns its storage. Square it in place and let mul cast the
        # FP32 product directly into the output instead of saving a full copy.
        if x.device.type == "npu" and x.ndim == 5 and x.shape[2] > 1:
            # Cap FP32 scratch at one temporal slice for high resolution windows.
            result = torch.empty_like(x)
            for i in range(x.shape[2]):
                frame = x[:, :, i]
                variance = frame.float().square_().mean(dim=1, keepdim=True)
                torch.mul(frame, torch.rsqrt(variance + eps), out=result[:, :, i])
            return result
        variance = x.float().square_().mean(dim=1, keepdim=True)
        return torch.mul(x, torch.rsqrt(variance + eps), out=torch.empty_like(x))
    variance = x.float().pow(2).mean(dim=1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype)


def pad_time_replicate(x: torch.Tensor, kernel_t: int) -> torch.Tensor:
    """This decoder is non-causal, so a window needs one latent frame of context on both sides."""
    if kernel_t == 1:
        return x
    pad = (kernel_t - 1) // 2
    b, c, t, h, w = x.shape
    # Preserve channels_last_3d on inputs (e.g. ROCm MIOpen / NHWC fast paths).
    memory_format = (
        torch.channels_last_3d
        if x.is_contiguous(memory_format=torch.channels_last_3d)
        and not x.is_contiguous()
        else torch.contiguous_format
    )
    # Copy directly into the output to avoid large concatenations and temporary tensors.
    out = torch.empty(
        (b, c, t + 2 * pad, h, w),
        dtype=x.dtype,
        device=x.device,
        memory_format=memory_format,
    )
    out[:, :, pad : pad + t].copy_(x)
    out[:, :, :pad].copy_(x[:, :, :1])
    out[:, :, pad + t :].copy_(x[:, :, -1:])
    return out


def strip_turbo_vae_state_dict_prefix(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """A training checkpoint: tensors may sit under ``ema_state_dict`` / ``state_dict``, carry ``module.``, or be rooted at the decoder."""
    for wrapper_key in ("ema_state_dict", "state_dict"):
        if wrapper_key in state_dict:
            state_dict = state_dict[wrapper_key]
            break

    stripped = {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    if any(key.startswith("decoder.") for key in stripped):
        return stripped
    return {f"decoder.{key}": value for key, value in stripped.items()}


class Magi2TurboConv3d(nn.Module):
    """Replicate padding on time, zero padding on space."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        self.kernel_t = kernel_size[0]
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=(0, kernel_size[1] // 2, kernel_size[2] // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(pad_time_replicate(x, self.kernel_t))


class Magi2TurboDepthwiseConv3d(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_t = kernel_size
        self.depthwise_conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            padding=(0, kernel_size // 2, kernel_size // 2),
        )
        self.pointwise_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise_conv(pad_time_replicate(x, self.kernel_t))
        return self.pointwise_conv(x)


class Magi2TurboResnetBlock(nn.Module):
    """Norms are affine-free, so they hold no weights."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        norm_eps: float,
        is_dw_conv: bool,
        dw_kernel_size: int,
        after_upsample: bool = False,
    ) -> None:
        super().__init__()
        conv_cls = Magi2TurboDepthwiseConv3d if is_dw_conv else Magi2TurboConv3d
        kernel_size = dw_kernel_size if is_dw_conv else 3

        self.norm_eps = norm_eps
        self.after_upsample = after_upsample
        self.is_dw_conv = is_dw_conv
        self._gpu_fast_gate: VaeFastPathGate | None = None
        # Distillation swapped the entry activation of post-upsample blocks.
        self.nonlinearity = get_act_fn("relu" if after_upsample else "silu")
        self.nonlinearity2 = get_act_fn("silu")

        self.conv1 = conv_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
        )
        self.conv2 = conv_cls(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
        )
        self.conv_shortcut = (
            conv_cls(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.is_dw_conv
            and _rocm_turbo_fast_enabled()
            and not _is_exact_turbo_request(self._gpu_fast_gate)
            and _can_use_ndhwc_triton(x)
            and self.conv1.conv.weight.is_contiguous(
                memory_format=torch.channels_last_3d
            )
            and self.conv2.conv.weight.is_contiguous(
                memory_format=torch.channels_last_3d
            )
        ):
            act1 = 2 if self.after_upsample else 1
            pad1 = (self.conv1.kernel_t - 1) // 2
            h = fused_rms_norm_act_pad_ndhwc(x, RESNET_INNER_NORM_EPS, act1, pad1)
            c1 = self.conv1.conv
            h = F.conv3d(
                h, c1.weight, None, c1.stride, c1.padding, c1.dilation, c1.groups
            )
            pad2 = (self.conv2.kernel_t - 1) // 2
            h = fused_rms_norm_act_pad_ndhwc(
                h, RESNET_INNER_NORM_EPS, 1, pad2, conv_bias=c1.bias
            )
            c2 = self.conv2.conv
            h = F.conv3d(
                h, c2.weight, None, c2.stride, c2.padding, c2.dilation, c2.groups
            )
            if self.conv_shortcut is not None:
                sc = self.conv_shortcut
                if (
                    isinstance(sc, Magi2TurboConv3d)
                    and sc.kernel_t == 1
                    and sc.conv.stride == (1, 1, 1)
                    and sc.conv.padding == (0, 0, 0)
                    and sc.conv.dilation == (1, 1, 1)
                    and sc.conv.groups == 1
                    and sc.conv.weight.is_contiguous(
                        memory_format=torch.channels_last_3d
                    )
                ):
                    xn = fused_rms_norm_act_pad_ndhwc(x, self.norm_eps, 0, 0)
                    b_s, ci_s, t_s, h_s, w_s = xn.shape
                    co_s = sc.conv.out_channels
                    x = (
                        F.linear(
                            xn.permute(0, 2, 3, 4, 1).reshape(-1, ci_s),
                            sc.conv.weight.reshape(co_s, ci_s),
                            sc.conv.bias,
                        )
                        .reshape(b_s, t_s, h_s, w_s, co_s)
                        .permute(0, 4, 1, 2, 3)
                    )
                else:
                    x = sc(rms_norm_channels(x, eps=self.norm_eps))
            if _can_use_ndhwc_triton(h) and _can_use_ndhwc_triton(x):
                return fused_bias_residual_add_ndhwc(h, x, c2.bias, inplace=True)
            if c2.bias is not None:
                h = h + c2.bias.view(1, -1, 1, 1, 1)
            return h + x

        h = rms_norm_channels(x, eps=RESNET_INNER_NORM_EPS)
        # Release each normalized window before allocating the padded Conv3d input.
        h = self.nonlinearity(h)
        h = self.conv1(h)
        h = rms_norm_channels(h, eps=RESNET_INNER_NORM_EPS)
        h = self.nonlinearity2(h)
        h = self.conv2(h)

        if self.conv_shortcut is not None:
            x = self.conv_shortcut(rms_norm_channels(x, eps=self.norm_eps))
        return h + x


class Magi2TurboUpsample(nn.Module):
    def __init__(self, *, dim: int, temporal: bool) -> None:
        super().__init__()
        self.temporal = temporal
        self._gpu_fast_gate: VaeFastPathGate | None = None
        self.resample = nn.Sequential(
            WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        register_weight_fold(self)
        if temporal:
            self.time_conv = Magi2TurboConv3d(
                in_channels=dim, out_channels=dim * 2, kernel_size=(3, 1, 1)
            )

    def _apply(self, fn, recurse: bool = True):
        clear_weight_fold(self)
        return super()._apply(fn, recurse=recurse)

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        batch = x.shape[0]
        use_nhwc = (
            not _is_exact_turbo_request(self._gpu_fast_gate)
            and _is_dense_ndhwc(x)
            and self.resample[1].weight.is_contiguous(memory_format=torch.channels_last)
        )
        if use_nhwc:
            if self.temporal:
                xt = self.time_conv(x)
                b, c2, t, hh, ww = xt.shape
                c = c2 // 2
                # Keep NDHWC layout through the 2x temporal split so MIOpen never
                # bounces back through NCDHW.
                xt = (
                    xt.permute(0, 2, 3, 4, 1)
                    .reshape(b, t, hh, ww, 2, c)
                    .permute(0, 1, 4, 2, 3, 5)
                    .reshape(b, t * 2, hh, ww, c)
                    .contiguous()
                    .permute(0, 4, 1, 2, 3)
                )
                if is_first_chunk:
                    xt = xt[:, :, 1:]
                x = xt
            b, c, t, hh, ww = x.shape
            x_perm = x.permute(0, 2, 3, 4, 1)
            if not x_perm.is_contiguous():
                x_perm = x_perm.contiguous()
            x4 = x_perm.reshape(b * t, hh, ww, c).permute(0, 3, 1, 2)
            conv2d = self.resample[1]
            if (
                _gpu_turbo_fast_enabled()
                and x4.is_cuda
                and c >= 128
                and hh * ww >= 256
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and conv2d.weight.is_cuda
                and conv2d.weight.device == x4.device
                and conv2d.weight.dtype == x4.dtype
                and (conv2d.bias is None or conv2d.bias.dtype == x4.dtype)
                and can_fold_upsample_conv(conv2d)
            ):
                # Fold nearest-2x + Conv2d(k3,p1) into ConvTranspose2d(k4,s2,p1) to
                # avoid the 4x upsampled tensor; c>=128 and hh*ww>=256 keep GPU
                # NHWC solvers deterministic and avoid small-spatial overhead.
                wt = folded_upsample_weight(self, conv2d, channels_last=True)
                if not current_platform.is_rocm() and conv2d.bias is not None:
                    # On NVIDIA CUDA, passing bias directly to conv_transpose2d triggers
                    # a slow NHWC broadcast add_; fuse bias via the bit-exact Triton epilogue.
                    from sglang.kernels.ops.diffusion import (
                        can_use_conv_bias_epilogue,
                        conv_bias_epilogue,
                    )

                    x4 = F.conv_transpose2d(x4, wt, None, stride=2, padding=1)
                    if x4.is_contiguous(memory_format=torch.channels_last):
                        _, co, ho, wo = x4.shape
                        canonical = (ho * wo * co, 1, wo * co, co)
                        if x4.stride() != canonical:
                            x4 = x4.as_strided(x4.shape, canonical)
                    if can_use_conv_bias_epilogue(x4, conv2d.bias):
                        x4 = conv_bias_epilogue(x4, conv2d.bias, inplace=True)
                    else:
                        x4 = x4.add_(conv2d.bias.view(1, -1, 1, 1))
                else:
                    x4 = F.conv_transpose2d(x4, wt, conv2d.bias, stride=2, padding=1)
            elif (
                _gpu_turbo_fast_enabled()
                and x4.is_cuda
                and b * t * hh <= 65535
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and c <= _TRITON_MAX_CHANNELS
            ):
                x4 = triton_upsample2x_nhwc(x4)
                x4 = conv2d(x4)
            else:
                x4 = self.resample(x4)
            _, c2, h2, w2 = x4.shape
            x4_perm = x4.permute(0, 2, 3, 1)
            if not x4_perm.is_contiguous():
                x4_perm = x4_perm.contiguous()
            return x4_perm.reshape(b, t, h2, w2, c2).permute(0, 4, 1, 2, 3)

        if self.temporal:
            x = rearrange(self.time_conv(x), "b (n c) t h w -> b c (t n) h w", n=2)
            if is_first_chunk:
                # No left context, so the leading interpolated frame is unbacked.
                x = x[:, :, 1:]

        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        return rearrange(x, "(b t) c h w -> b c t h w", b=batch)


class Magi2TurboMidBlock(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        num_layers: int,
        norm_eps: float,
        is_dw_conv: bool,
        dw_kernel_size: int,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                Magi2TurboResnetBlock(
                    in_channels=dim,
                    out_channels=dim,
                    norm_eps=norm_eps,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        return x


class Magi2TurboUpBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        norm_eps: float,
        upsample: bool,
        spatio_only: bool,
        is_dw_conv: bool,
        dw_kernel_size: int,
    ) -> None:
        super().__init__()
        self.conv_in = (
            Magi2TurboResnetBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                norm_eps=norm_eps,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
            )
            if in_channels != out_channels
            else None
        )

        self.upsamplers = (
            nn.ModuleList(
                [Magi2TurboUpsample(dim=out_channels, temporal=not spatio_only)]
            )
            if upsample
            else None
        )

        self.resnets = nn.ModuleList(
            [
                Magi2TurboResnetBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    norm_eps=norm_eps,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                    after_upsample=upsample,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            x = resnet(x)
        return x


class Magi2TurboDecoder3d(nn.Module):
    """Config lists are in encoder order, so every one of them is reversed."""

    def __init__(self, *, arch_config: Magi2TurboVAEArchConfig) -> None:
        super().__init__()
        block_out_channels = tuple(reversed(arch_config.decoder_block_out_channels))
        layers_per_block = tuple(reversed(arch_config.decoder_layers_per_block))
        upsampling = tuple(reversed(arch_config.decoder_spatio_temporal_scaling))
        spatio_only = tuple(reversed(arch_config.decoder_spatio_only))
        is_dw_conv = tuple(reversed(arch_config.decoder_is_dw_conv))
        norm_eps = arch_config.resnet_norm_eps
        dw_kernel_size = arch_config.decoder_dw_kernel_size

        self.patch_size = arch_config.patch_size
        self.conv_act = get_act_fn("silu")
        self._rocm_ndhwc_enabled = False
        self._gpu_fast_gate: VaeFastPathGate | None = None

        # The spatial halo below assumes the shipped decoder's last two blocks.
        self._supports_spatial_tiling = (
            block_out_channels == (512, 256, 128, 64)
            and layers_per_block[-2:] == (2, 2)
            and upsampling == (True, True, True, False)
            and spatio_only == (False, False, True, False)
            and not any(is_dw_conv[-2:])
        )

        dim = block_out_channels[0]
        self.conv_in = Magi2TurboConv3d(
            in_channels=arch_config.latent_channels, out_channels=dim, kernel_size=3
        )
        self.mid_block = Magi2TurboMidBlock(
            dim=dim,
            num_layers=layers_per_block[0],
            norm_eps=norm_eps,
            is_dw_conv=is_dw_conv[0],
            dw_kernel_size=dw_kernel_size,
        )

        self.up_blocks = nn.ModuleList()
        for i, out_dim in enumerate(block_out_channels):
            self.up_blocks.append(
                Magi2TurboUpBlock(
                    in_channels=dim,
                    out_channels=out_dim,
                    num_layers=layers_per_block[i + 1],
                    norm_eps=norm_eps,
                    upsample=upsampling[i],
                    spatio_only=spatio_only[i],
                    is_dw_conv=is_dw_conv[i + 1],
                    dw_kernel_size=dw_kernel_size,
                )
            )
            dim = out_dim

        # The last 2x of the spatial ratio folds into channels; unpatchify recovers it.
        self.conv_out = Magi2TurboConv3d(
            in_channels=dim,
            out_channels=arch_config.out_channels * self.patch_size**2,
            kernel_size=3,
        )

    def _project_ndhwc(self, x: torch.Tensor) -> torch.Tensor:
        pad_out = (self.conv_out.kernel_t - 1) // 2
        x = fused_rms_norm_act_pad_ndhwc(x, RESNET_INNER_NORM_EPS, 1, pad_out)
        return self.conv_out.conv(x)

    def _decode_spatial_tiles(
        self, x: torch.Tensor, *, is_first_chunk: bool
    ) -> torch.Tensor:
        """Tile only the high-resolution tail, keeping the full temporal window."""
        # Two 3x3 convolutions before nearest 2x upsampling, then the upsampler
        # convolution, five two-convolution residual blocks and the output head.
        # The input halo is 2 + (1 + 5 * 2 + 1) / 2 = 8. Discard it, never blend.
        halo = 8
        axis = 4 if x.size(4) >= x.size(3) else 3
        length = x.size(axis)
        # A standalone 7-latent window expands to 25 frames. Use wider tiles
        # there to avoid a different cuDNN reduction order on small volumes.
        tiles = 3 if x.size(2) <= 25 else 4
        core = (length + tiles - 1) // tiles
        span = core + 2 * halo
        b, _, t, h, w = x.shape
        out = torch.empty(
            (b, self.conv_out.conv.out_channels, t, 2 * h, 2 * w),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d,
        )
        for start in range(0, length, core):
            # Shift the edge tiles inward to keep one convolution shape throughout.
            left = max(0, min(start - halo, length - span))
            tile = x.narrow(axis, left, span).contiguous(
                memory_format=torch.channels_last_3d
            )
            tile = self.up_blocks[2](tile, is_first_chunk=is_first_chunk)
            tile = self.up_blocks[3](tile, is_first_chunk=is_first_chunk)
            tile = self._project_ndhwc(
                tile.contiguous(memory_format=torch.channels_last_3d)
            )
            count = 2 * min(core, length - start)
            out.narrow(axis, 2 * start, count).copy_(
                tile.narrow(axis, 2 * (start - left), count)
            )
        return out

    @contextmanager
    def _exact_ncdhw_if_needed(self):
        """Temporarily restore contiguous NCDHW/NCHW conv layouts for quality='exact'.

        Keeps the shared decoder in zero-overhead NDHWC for normal lossless/high
        traffic while guaranteeing bit-identical baseline output for mixed exact
        requests with zero permanent VRAM overhead.
        """
        if not (
            self._rocm_ndhwc_enabled and _is_exact_turbo_request(self._gpu_fast_gate)
        ):
            yield
            return
        repacked: list[tuple[nn.Module, torch.memory_format]] = []
        self._rocm_ndhwc_enabled = False
        try:
            for m in self.modules():
                if isinstance(m, nn.Conv3d) and not m.weight.is_meta:
                    m.weight.data = m.weight.data.contiguous()
                    repacked.append((m, torch.channels_last_3d))
                elif isinstance(m, nn.Conv2d) and not m.weight.is_meta:
                    m.weight.data = m.weight.data.contiguous()
                    repacked.append((m, torch.channels_last))
            yield
        finally:
            for m, fmt in repacked:
                m.weight.data = m.weight.data.contiguous(memory_format=fmt)
            self._rocm_ndhwc_enabled = True

    def forward(
        self,
        x: torch.Tensor,
        *,
        is_first_chunk: bool,
        uint8_thwc_trim: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        with self._exact_ncdhw_if_needed():
            use_rocm_ndhwc = (
                self._rocm_ndhwc_enabled
                and _rocm_turbo_fast_enabled()
                and not _is_exact_turbo_request(self._gpu_fast_gate)
                and x.is_cuda
                and x.dtype in (torch.bfloat16, torch.float16)
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
            )
            if use_rocm_ndhwc:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            x = self.conv_in(x)
            x = self.mid_block(x)
            ndhwc_head = use_rocm_ndhwc and self.conv_out.conv.weight.is_contiguous(
                memory_format=torch.channels_last_3d
            )
            tiled = (
                ndhwc_head
                and envs.SGLANG_MAGI2_TURBO_VAE_SPATIAL_TILING
                and self._supports_spatial_tiling
                and current_platform.is_cuda()
                and x.dtype == torch.bfloat16
                and uint8_thwc_trim is not None
                # Keep the smaller 540p buckets on the full-frame fast path.
                and x.size(3) * x.size(4) >= 45 * 80
            )
            if tiled:
                x = self.up_blocks[0](x, is_first_chunk=is_first_chunk)
                x = self.up_blocks[1](x, is_first_chunk=is_first_chunk)
                x = self._decode_spatial_tiles(x, is_first_chunk=is_first_chunk)
            else:
                for up_block in self.up_blocks:
                    x = up_block(x, is_first_chunk=is_first_chunk)

            if tiled or (ndhwc_head and _can_use_ndhwc_triton(x)):
                if not tiled:
                    x = self._project_ndhwc(x)
                if (
                    uint8_thwc_trim is not None
                    and self.patch_size == 2
                    and x.shape[0] == 1
                    and x.shape[1] == 12
                    and _can_use_ndhwc_triton(x)
                    and x.shape[3] <= 65535
                    and x.shape[2] <= 65535
                ):
                    trim_left, trim_right = uint8_thwc_trim
                    t_end = x.shape[2] - trim_right
                    return unpatchify_to_uint8_thwc_ndhwc(x, trim_left, t_end)
                out = unpatchify(x, patch_size=self.patch_size)
            else:
                x = rms_norm_channels(x, eps=RESNET_INNER_NORM_EPS)
                x = self.conv_out(self.conv_act(x))
                out = unpatchify(x, patch_size=self.patch_size)

            if uint8_thwc_trim is not None:
                trim_left, trim_right = uint8_thwc_trim
                t_end = out.shape[2] - trim_right
                return pixels_to_uint8_thwc(out[0, :, trim_left:t_end])
            return out


class _DecodeWindow(NamedTuple):
    owner: int
    latent: slice
    output: slice
    trim_left: int
    trim_right: int

    @property
    def length(self):
        return self.output.stop - self.output.start


def _decode_windows_plan(num_frames, first, step, overlap, trim, world):
    # The first latent frame gives one pixel frame, subsequent frames give
    # `overlap` each. Decode one extra latent on either side for context.
    valid = max(0, 1 + (num_frames - 1) * overlap - trim)
    windows = []
    for idx, start in enumerate((0, *range(first, num_frames, step))):
        end = first if not idx else start + step
        lo = 1 + (start - 1) * overlap if idx else 0
        hi = 1 + (end - 1) * overlap
        if lo >= valid:
            break
        windows.append(
            _DecodeWindow(
                idx % world,
                slice(max(start - 1, 0), min(end + 1, num_frames)),
                slice(lo, min(hi, valid)),
                overlap if idx else 0,
                (overlap if end < num_frames else 0) + max(0, hi - valid),
            )
        )
    return windows, valid


def _exchange_windows(group, windows, buffers, batched, direct, frames):
    """Transfer in window order. THWC receives are views into the final output."""
    rank = group.rank_in_group
    ops = []
    for i, window in enumerate(windows):
        if not window.owner or (rank and window.owner != rank):
            continue
        peer = 0 if rank else window.owner
        if batched:
            ops.append(
                dist.P2POp(
                    dist.isend if rank else dist.irecv,
                    buffers[i],
                    group.ranks[peer],
                    group=group.device_group,
                )
            )
        elif direct:
            if rank:
                dist.send(buffers[i], dst=group.ranks[0], group=group.device_group)
            else:
                dist.recv(buffers[i], src=group.ranks[peer], group=group.device_group)
        elif rank:
            group.send(buffers[i], dst=0)
        elif frames is not None:
            dest = buffers[i]
            dest.copy_(group.recv(dest.shape, dest.dtype, src=peer))
        else:
            sample = buffers[0]
            shape = torch.Size((*sample.shape[:2], window.length, *sample.shape[3:]))
            buffers[i] = group.recv(shape, sample.dtype, src=peer)
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()


class Magi2TurboVAE(ParallelTiledVAE):
    """Latents must arrive un-normalized; that is owned by ``Magi2PipelineConfig.get_decode_scale_and_shift``, not this module."""

    def __init__(self, config: Magi2TurboVAEConfig) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)

        arch_config = config.arch_config
        if not arch_config.use_unpatchify:
            raise ValueError(
                "Magi2TurboVAE only ships the use_unpatchify=True head; the "
                "pixel-shuffle head is a training-time variant"
            )

        self.z_dim = arch_config.latent_channels
        self.first_chunk_size = arch_config.first_chunk_size
        self.step_size = arch_config.step_size
        self.decoder = Magi2TurboDecoder3d(arch_config=arch_config)
        self._rocm_warmed_shapes: set[tuple[int, int, int, torch.dtype]] = set()
        self._gpu_fast_gate = VaeFastPathGate()
        self._gpu_fast_gate.enabled = True
        self._gpu_fast_gate.high = True
        register_vae_fast_path_gate(self, self._gpu_fast_gate)
        self.decoder._gpu_fast_gate = self._gpu_fast_gate
        for m in self.decoder.modules():
            if isinstance(m, (Magi2TurboResnetBlock, Magi2TurboUpsample)):
                m._gpu_fast_gate = self._gpu_fast_gate

    def enable_gpu_ndhwc_fast_path(self) -> bool:
        """Convert Conv3d/Conv2d weights to NDHWC/NHWC and enable fused GPU kernels."""
        if not _gpu_turbo_fast_enabled():
            return False
        if current_platform.is_rocm():
            os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "1")
        for m in self.decoder.modules():
            if isinstance(m, nn.Conv3d) and not m.weight.is_meta:
                m.weight.data = m.weight.data.contiguous(
                    memory_format=torch.channels_last_3d
                )
            elif isinstance(m, nn.Conv2d) and not m.weight.is_meta:
                m.weight.data = m.weight.data.contiguous(
                    memory_format=torch.channels_last
                )
        self.decoder._rocm_ndhwc_enabled = True
        return True

    enable_rocm_ndhwc_fast_path = enable_gpu_ndhwc_fast_path

    @torch.no_grad()
    def warmup_gpu(
        self,
        *,
        height: int = 720,
        width: int = 1280,
        include_middle_chunk: bool = True,
    ) -> None:
        """Warm GPU conv plans and Triton kernels for 2s/10s window shapes at load time.

        TurboVAE decodes fixed window lengths (first_chunk_size+1, step_size+1, and
        for multi-window clips step_size+2). Running one dummy forward per distinct
        window shape at startup eliminates first-request JIT/conv-plan spikes.
        """
        if not torch.cuda.is_available():
            return
        try:
            param = next(self.decoder.parameters())
        except StopIteration:
            return
        if not param.is_cuda or param.is_meta:
            return

        lh = height // self.spatial_compression_ratio
        lw = width // self.spatial_compression_ratio
        key = (lh, lw, int(include_middle_chunk), param.dtype)
        if key in self._rocm_warmed_shapes:
            return

        # Distinct window shapes: (T, is_first_chunk, trim)
        # - w0 (first chunk): first_chunk_size + 1, is_first_chunk=True
        # - w_last: step_size + 1, is_first_chunk=False
        # - w_mid (10s / >2 windows): step_size + 2, is_first_chunk=False
        overlap = self.temporal_compression_ratio
        use_uint8_trim = (
            self.decoder.conv_out.conv.out_channels == 3 * self.decoder.patch_size**2
        )
        shapes: list[tuple[int, bool, tuple[int, int] | None]] = [
            (self.first_chunk_size + 1, True, (0, overlap) if use_uint8_trim else None),
            (self.step_size + 1, False, (overlap, 0) if use_uint8_trim else None),
        ]
        if include_middle_chunk:
            shapes.append(
                (
                    self.step_size + 2,
                    False,
                    (overlap, overlap) if use_uint8_trim else None,
                )
            )

        for t_win, is_first, trim in shapes:
            dummy = torch.zeros(
                (1, self.z_dim, t_win, lh, lw),
                dtype=param.dtype,
                device=param.device,
            )
            _ = self.decoder(dummy, is_first_chunk=is_first, uint8_thwc_trim=trim)
            del dummy
        torch.cuda.synchronize(param.device)
        self._rocm_warmed_shapes.add(key)

    warmup_rocm = warmup_gpu

    def _encode(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError(
            "Magi2TurboVAE is a distilled decoder; encode with the Wan2.2 VAE"
        )

    def decode_npu_windows(
        self,
        z: torch.Tensor,
        group: GroupCoordinator | None,
        write: Callable[[torch.Tensor], None],
    ) -> None:
        """Pass unpadded windows to ``write`` on rank zero, one decode per rank at a time.

        Every rank decodes one window, then all ranks agree before any transfer.
        A failed decode, allocation or write therefore raises on the whole group.
        """
        rank, world = (group.rank_in_group, group.world_size) if group else (0, 1)
        first, step = self.first_chunk_size, self.step_size
        overlap = self.temporal_compression_ratio
        remaining = (z.shape[2] - 1) * overlap + 1
        z, _ = self._pad_to_window_grid(z)
        length = z.shape[2]
        starts = [None, *range(first, length, step)]
        error = shape = dtype = received = None

        def decode(start):
            if start is None:
                out = self.decoder(z[:, :, : first + 1], is_first_chunk=True)
                return out[:, :, : 1 + (first - 1) * overlap]
            last = start + step == length
            stop = start + step + int(not last)
            out = self.decoder(z[:, :, start - 1 : stop], is_first_chunk=False)
            return out[:, :, overlap:] if last else out[:, :, overlap:-overlap]

        def agree():
            if world > 1:
                self.sync_group_error(group, error, z.device)
            elif error is not None:
                raise error

        def emit(chunk):
            nonlocal remaining
            count = min(remaining, chunk.shape[2])
            write(chunk[:, :, :count])
            remaining -= count

        for base in range(0, len(starts), world):
            owned = starts[base : base + world]
            chunk = None
            try:
                if error is None and rank < len(owned):
                    chunk = decode(owned[rank]).contiguous()
                if error is None and rank == 0:
                    if shape is None:
                        b, c, _, h, w = chunk.shape
                        shape, dtype = (b, c, step * overlap, h, w), chunk.dtype
                    if len(owned) > 1 and received is None:
                        received = torch.empty(shape, dtype=dtype, device=chunk.device)
            except Exception as exc:
                error = exc
            agree()
            if rank:
                if chunk is not None:
                    group.send(chunk, dst=0)
                continue
            for owner in range(len(owned)):
                if owner:
                    dist.recv(received, group.ranks[owner], group=group.device_group)
                    chunk = received
                # Keep receiving after a failed write so no peer stays in send.
                if error is None:
                    try:
                        emit(chunk)
                    except Exception as exc:
                        error = exc
                chunk = None
        if rank == 0 and error is None and remaining:
            error = RuntimeError(f"MAGI-2 decode is missing {remaining} frames")
        agree()

    def _pad_to_window_grid(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Frame count must be first_chunk_size + n * step_size."""
        num_frames = z.shape[2]
        if num_frames < self.first_chunk_size:
            num_padding = self.first_chunk_size - num_frames
        else:
            num_padding = -(num_frames - self.first_chunk_size) % self.step_size

        if num_padding:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, num_padding, 1, 1)], dim=2)
        return z, num_padding

    @staticmethod
    def _group_process_groups(
        group: GroupCoordinator | None,
    ) -> tuple[dist.ProcessGroup | None, dist.ProcessGroup | None]:
        if group is None:
            return None, None
        if isinstance(group, GroupCoordinator):
            return group.cpu_group, group.device_group
        cpu_pg = group.cpu_group if hasattr(group, "cpu_group") else None
        dev_pg = group.device_group if hasattr(group, "device_group") else None
        return (
            cpu_pg if isinstance(cpu_pg, dist.ProcessGroup) else None,
            dev_pg if isinstance(dev_pg, dist.ProcessGroup) else None,
        )

    @classmethod
    def _supports_batched_p2p(cls, group: GroupCoordinator | None) -> bool:
        if group is None or not dist.is_initialized():
            return False
        if isinstance(group, GroupCoordinator):
            return group.device_group is not None
        return (
            hasattr(group, "device_group")
            and group.device_group is not None
            and hasattr(group, "ranks")
        )

    @classmethod
    def _supports_direct_p2p(cls, group: GroupCoordinator | None) -> bool:
        """True iff group holds a real ProcessGroup usable with dist.send/dist.recv."""
        if group is None or not dist.is_initialized():
            return False
        _, dev_pg = cls._group_process_groups(group)
        return isinstance(dev_pg, dist.ProcessGroup) and hasattr(group, "ranks")

    @classmethod
    def sync_group_error(
        cls,
        group: GroupCoordinator,
        local_exc: BaseException | None,
        device: torch.device,
        device_flag: torch.Tensor | None = None,
        *,
        context: str = "local window decode",
    ) -> None:
        """Agree across DP-VAE ranks so a single-rank failure aborts peers cleanly."""
        failed = 1 if local_exc is not None else 0
        cpu_group, device_group = cls._group_process_groups(group)
        if dist.is_initialized() and cpu_group is not None:
            flag = torch.tensor([failed], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=cpu_group)
            any_failed = int(flag.item()) != 0
        elif dist.is_initialized() and device_group is not None:
            flag = (
                device_flag
                if device_flag is not None
                else torch.zeros(1, dtype=torch.int32, device=device)
            )
            flag.fill_(failed)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=device_group)
            any_failed = int(flag.item()) != 0
        elif hasattr(group, "all_reduce") and callable(group.all_reduce):
            flag = torch.tensor([failed], dtype=torch.int32, device=device)
            out_flag = group.all_reduce(flag, op=dist.ReduceOp.MAX)
            any_failed = int(out_flag.item()) != 0
        else:
            any_failed = failed != 0

        if local_exc is not None:
            raise local_exc
        if any_failed:
            raise RuntimeError(
                f"Magi2TurboVAE parallel decode aborted because a peer rank failed "
                f"during {context}"
            )

    def _prealloc_error_flag(
        self, group: GroupCoordinator | None, device: torch.device
    ) -> torch.Tensor | None:
        cpu_group, device_group = self._group_process_groups(group)
        if dist.is_initialized() and device_group is not None and cpu_group is None:
            return torch.zeros(1, dtype=torch.int32, device=device)
        return None

    def _decode_one_window(
        self,
        z_win: torch.Tensor,
        *,
        is_first_chunk: bool,
        trim_left: int,
        trim_right: int,
        return_uint8_thwc: bool,
    ) -> torch.Tensor:
        if return_uint8_thwc:
            if isinstance(self.decoder, Magi2TurboDecoder3d):
                return self.decoder(
                    z_win,
                    is_first_chunk=is_first_chunk,
                    uint8_thwc_trim=(trim_left, trim_right),
                )
            out = self.decoder(z_win, is_first_chunk=is_first_chunk)
            t_end = out.shape[2] - trim_right
            chunk = pixels_to_uint8_thwc(out[0, :, trim_left:t_end])
            del out
            return chunk
        out = self.decoder(z_win, is_first_chunk=is_first_chunk)
        t_end = out.shape[2] - trim_right
        chunk = out[:, :, trim_left:t_end]
        del out
        return chunk

    def _decode_windows(
        self,
        z: torch.Tensor,
        group: GroupCoordinator | None = None,
        *,
        return_uint8_thwc: bool = False,
        trim_tail_frames: int = 0,
    ) -> torch.Tensor | None:
        """Decode independent windows round-robin. Only rank zero needs the pixels."""
        rank, world = (group.rank_in_group, group.world_size) if group else (0, 1)
        num_frames = z.shape[2]
        windows, total = _decode_windows_plan(
            num_frames,
            self.first_chunk_size,
            self.step_size,
            self.temporal_compression_ratio,
            trim_tail_frames,
            world,
        )

        def decode_window(window):
            return self._decode_one_window(
                z[:, :, window.latent],
                is_first_chunk=window.output.start == 0,
                trim_left=window.trim_left,
                trim_right=window.trim_right,
                return_uint8_thwc=return_uint8_thwc,
            )

        single = num_frames == self.first_chunk_size
        if world == 1:
            if single:
                return decode_window(windows[0])
            if not return_uint8_thwc:
                return torch.cat([decode_window(w) for w in windows], dim=2)
            # Stream directly into THWC storage, releasing each chunk as we go.
            frames = None
            for w in windows:
                chunk = decode_window(w)
                if frames is None:
                    frames = chunk.new_empty((total, *chunk.shape[1:]))
                frames[w.output].copy_(chunk)
                del chunk
            return frames

        # Idle ranks don't call P2P. Only batch when all ranks participate,
        # otherwise lazy RCCL initialization can deadlock.
        batched = len(windows) >= world and self._supports_batched_p2p(group)
        direct = not single and self._supports_direct_p2p(group)
        device_flag = self._prealloc_error_flag(group, z.device)
        buffers = {}
        frames = None
        local_exc = None
        try:
            # Agree on decode and all receive allocations before any P2P.
            for i, w in enumerate(windows):
                if w.owner == rank:
                    chunk = decode_window(w)
                    buffers[i] = chunk.contiguous() if rank else chunk
                    del chunk
            if rank == 0 and not single:
                sample = buffers[0]
                if return_uint8_thwc:
                    frames = sample.new_empty((total, *sample.shape[1:]))
                    for i, w in enumerate(windows):
                        dest = frames[w.output]
                        if w.owner:
                            buffers[i] = dest
                        else:
                            dest.copy_(buffers.pop(i))
                elif batched or direct:
                    # Time slices of BCTHW aren't contiguous. Receive each
                    # window separately, then stitch after P2P completes.
                    for i, w in enumerate(windows):
                        if w.owner:
                            buffers[i] = sample.new_empty(
                                (*sample.shape[:2], w.length, *sample.shape[3:])
                            )
                del sample
        except Exception as exc:
            local_exc = exc
            buffers.clear()
            frames = None
        try:
            self.sync_group_error(group, local_exc, z.device, device_flag)
        except BaseException:
            buffers.clear()
            frames = None
            raise
        if single:
            return buffers.get(0)
        _exchange_windows(group, windows, buffers, batched, direct, frames)
        if rank or return_uint8_thwc:
            return frames
        sample = buffers[0]
        frames = sample.new_empty((*sample.shape[:2], total, *sample.shape[3:]))
        for i, w in enumerate(windows):
            frames[:, :, w.output].copy_(buffers.pop(i))
        return frames

    def decode(
        self,
        z: torch.Tensor,
        *,
        group: GroupCoordinator | None = None,
        return_uint8_thwc: bool = False,
    ) -> torch.Tensor | None:
        if return_uint8_thwc:
            if z.shape[0] != 1:
                raise ValueError(
                    f"return_uint8_thwc requires batch size 1, got {z.shape[0]}"
                )
            if group is None and (self.use_tiling or self.use_temporal_tiling):
                return pixels_to_uint8_thwc(super().decode(z)[0])
            return self._decode(z, group, return_uint8_thwc=True)
        if group is None:
            return super().decode(z)
        return self._decode(z, group)

    def _decode(
        self,
        z: torch.Tensor,
        group: GroupCoordinator | None = None,
        *,
        return_uint8_thwc: bool = False,
    ) -> torch.Tensor | None:
        exact_ctx = (
            self.decoder._exact_ncdhw_if_needed()
            if hasattr(self.decoder, "_exact_ncdhw_if_needed")
            else nullcontext()
        )
        with exact_ctx:
            pad_exc: BaseException | None = None
            z_padded: torch.Tensor | None = None
            num_padding = 0
            try:
                z_padded, num_padding = self._pad_to_window_grid(z)
            except Exception as exc:
                pad_exc = exc
            if group is not None and group.world_size > 1:
                self.sync_group_error(
                    group, pad_exc, z.device, context="window padding"
                )
            elif pad_exc is not None:
                raise pad_exc
            assert z_padded is not None
            trim_tail = num_padding * self.temporal_compression_ratio
            return self._decode_windows(
                z_padded,
                group,
                return_uint8_thwc=return_uint8_thwc,
                trim_tail_frames=trim_tail,
            )


EntryClass = Magi2TurboVAE
