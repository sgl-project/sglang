# SPDX-License-Identifier: Apache-2.0
"""Quality-gated Ascend NPU fast paths for ``AutoencoderKLQwenImage21``.

Under ``quality="lossless"`` (the default) or ``"high"``, installs fused
Triton NCHW ``RMS_norm -> SiLU`` (with Ascend A2/A5 UB-budgeted 1-pass and
2-pass tiled-C kernels and 65535 grid chunking), symmetric-pad-folded 2D
convolutions, and zero-cast 6D-expand nearest-2x upsampling on both the
decoder and encoder. Under ``quality="exact"``, every wrapper falls back to
the original module path bit-for-bit.

Parameter names are preserved (``...norm1.gamma``, ``...conv1.weight``), so
checkpoint loading and weight transfer are unaffected.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_UB_BUDGET_CACHE: dict[int, tuple[int, int]] = {}
_MAX_NPU_GRID = 65535


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if x.device.type != "npu":
        return False
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return True


def _npu_ub_budget(device: torch.device) -> tuple[int, int]:
    """Return ``(elem_budget, min_block_p)`` for the current Ascend NPU."""
    idx = device.index if device.index is not None else 0
    cached = _NPU_UB_BUDGET_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        name = torch.npu.get_device_name(idx)
    except Exception:
        name = ""
    # Ascend 950 (A5) provides larger UB (32K elems -> BP=64 at C=144/288);
    # Ascend 910B (A2, 192 KB UB) needs <=8K elems with BP>=16 to avoid 32B
    # inner-dim padding blowup in BiShengIR memory planning.
    budget = (32768, 32) if "950" in name else (8192, 16)
    _NPU_UB_BUDGET_CACHE[idx] = budget
    return budget


if _HAS_TRITON:

    @triton.jit
    def _npu_nchw_rmsnorm_silu_1pass_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        hw,
        p_offset,
        SCALE: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid_p = tl.program_id(0)
        pid_bt = tl.program_id(1)
        c = tl.arange(0, BLOCK_C)
        p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        c_mask = c < C
        p_mask = p < hw
        mask = c_mask[:, None] & p_mask[None, :]
        hw64 = zero64 + hw
        base = (zero64 + pid_bt) * C * hw64
        offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
        y = x * inv_norm[None, :] * g[:, None]
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _npu_nchw_rmsnorm_silu_2pass_kernel(
        x_ptr,
        g_ptr,
        out_ptr,
        hw,
        p_offset,
        SCALE: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid_p = tl.program_id(0)
        pid_bt = tl.program_id(1)
        p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p < hw
        hw64 = zero64 + hw
        base = (zero64 + pid_bt) * C * hw64

        sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            mask = (c[:, None] < C) & p_mask[None, :]
            offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)

        inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
        for c0 in range(0, C, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < C
            mask = c_mask[:, None] & p_mask[None, :]
            offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            y = x * inv_norm[None, :] * g[:, None]
            y = y * tl.sigmoid(y)
            tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _npu_fused_rmsnorm_silu(
    x: torch.Tensor, gamma: torch.Tensor, scale: float
) -> torch.Tensor:
    b, c, t, h, w = x.shape
    x_c = x if x.is_contiguous() else x.contiguous()
    if t == 1:
        x_flat = x_c.view(b, c, h * w)
        bt = b
    else:
        x_flat = x_c.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h * w)
        bt = b * t
    out_flat = torch.empty_like(x_flat)
    hw = h * w
    gamma_1d = gamma.reshape(-1)
    if not gamma_1d.is_contiguous():
        gamma_1d = gamma_1d.contiguous()

    elem_budget, min_bp = _npu_ub_budget(x.device)
    if c <= 512:
        bc = triton.next_power_of_2(c)
        bp = max(min_bp, min(256, elem_budget // bc))
        bp = 1 << (bp.bit_length() - 1)
        kernel = _npu_nchw_rmsnorm_silu_1pass_kernel
    else:
        bc = 256
        bp = 32 if elem_budget >= 32768 else 16
        kernel = _npu_nchw_rmsnorm_silu_2pass_kernel

    max_blocks_x = max(1, _MAX_NPU_GRID // max(1, bt))
    max_p_chunk = max_blocks_x * bp
    for p_off in range(0, hw, max_p_chunk):
        rem = min(hw - p_off, max_p_chunk)
        grid_x = triton.cdiv(rem, bp)
        kernel[(grid_x, bt)](
            x_flat,
            gamma_1d,
            out_flat,
            hw,
            p_off,
            SCALE=scale,
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
        )

    if t == 1:
        return out_flat.view(b, c, 1, h, w)
    return out_flat.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class NpuFusedChannelRMSNormSiLU(nn.Module):
    """Quality-gated fused Triton ``SiLU(RMS_norm(x))`` for Ascend NPU."""

    def __init__(self, norm: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        object.__setattr__(self, "_norm", norm)
        self.gamma = norm.gamma
        self.scale = float(norm.scale)
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = self._norm
        plain = norm.channel_first and isinstance(norm.bias, float) and norm.bias == 0.0
        if (
            _HAS_TRITON
            and plain
            and self._sgl_gate.enabled
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("npu")
            and x.ndim == 5
            and x.shape[1] > 0
            and x.numel() > 0
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and x.device.type == "npu"
            and self.gamma.device == x.device
            and self.gamma.dtype == x.dtype
            and self.gamma.numel() == x.shape[1]
            and _is_plain_npu_format(x)
        ):
            return _npu_fused_rmsnorm_silu(x, self.gamma, self.scale)
        return F.silu(norm(x))


class NpuFoldedPadConv2d(nn.Module):
    """Fold symmetric spatial ``F.pad`` into ``F.conv2d`` on Ascend NPU."""

    def __init__(self, conv: nn.Module, gate: VaeFastPathGate) -> None:
        super().__init__()
        object.__setattr__(self, "_conv", conv)
        self.weight = conv.weight
        self.bias = conv.bias
        self._sgl_gate = gate
        left, right, top, bottom = conv._padding
        self._symmetric = left == right and top == bottom
        self._padding = (top, left)

    def forward(self, x: torch.Tensor, cache_x=None) -> torch.Tensor:
        conv = self._conv
        if (
            self._sgl_gate.enabled
            and self._symmetric
            and cache_x is None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == 5
            and x.shape[2] == 1
            and x.device.type == "npu"
        ):
            return F.conv2d(
                x.squeeze(2),
                self.weight,
                self.bias,
                conv.stride,
                self._padding,
                conv.dilation,
                conv.groups,
            ).unsqueeze(2)
        return conv(x, cache_x)


class NpuExpand2xUpsample(nn.Module):
    """Zero-cast 6D-expand nearest-2x upsample for Ascend NPU.

    Avoids CANN's fp32 cast in ``F.interpolate(..., mode="nearest-exact")``
    while keeping ``Conv2d`` (which is 1.1x-2.1x faster than ``ConvTranspose2d``
    on Ascend CANN).
    """

    def __init__(self, upsample: nn.Upsample, gate: VaeFastPathGate) -> None:
        super().__init__()
        self._sgl_upsample = upsample
        self._sgl_gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self._sgl_upsample
        scale_is_2x = up.scale_factor == 2.0 or (
            isinstance(up.scale_factor, (tuple, list))
            and tuple(up.scale_factor) == (2.0, 2.0)
        )
        if (
            self._sgl_gate.enabled
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == 4
            and x.device.type == "npu"
            and up.size is None
            and up.mode in ("nearest", "nearest-exact")
            and scale_is_2x
        ):
            b, c, h, w = x.shape
            return (
                x.unsqueeze(3)
                .unsqueeze(5)
                .expand(b, c, h, 2, w, 2)
                .reshape(b, c, h * 2, w * 2)
            )
        return up(x)


def _install_npu_branch(
    branch: nn.Module,
    gate: VaeFastPathGate,
    residual_block_cls: type,
    rms_norm_cls: type,
    causal_conv_cls: type,
    upsample_cls: type,
) -> tuple[int, int, int]:
    n_norm = 0
    for module in branch.modules():
        if (
            type(module) is residual_block_cls
            and type(module.nonlinearity) is nn.SiLU
            and not module.nonlinearity.inplace
            and type(module.norm1) is rms_norm_cls
            and type(module.norm2) is rms_norm_cls
        ):
            module.norm1 = NpuFusedChannelRMSNormSiLU(module.norm1, gate)
            module.norm2 = NpuFusedChannelRMSNormSiLU(module.norm2, gate)
            module.nonlinearity = nn.Identity()
            n_norm += 2
    if (
        type(branch.norm_out) is rms_norm_cls
        and type(branch.nonlinearity) is nn.SiLU
        and not branch.nonlinearity.inplace
    ):
        branch.norm_out = NpuFusedChannelRMSNormSiLU(branch.norm_out, gate)
        branch.nonlinearity = nn.Identity()
        n_norm += 1

    n_conv = 0
    targets = [
        (parent, name)
        for parent in branch.modules()
        for name, child in parent.named_children()
        if type(child) is causal_conv_cls
    ]
    for parent, name in targets:
        setattr(parent, name, NpuFoldedPadConv2d(getattr(parent, name), gate))
        n_conv += 1

    n_up = 0
    up_targets = [
        (parent, name)
        for parent in branch.modules()
        for name, child in parent.named_children()
        if type(child) is upsample_cls
    ]
    for parent, name in up_targets:
        setattr(parent, name, NpuExpand2xUpsample(getattr(parent, name), gate))
        n_up += 1

    return n_norm, n_conv, n_up


def maybe_optimize_qwen_image21_vae_npu(vae: nn.Module) -> nn.Module:
    """Install quality-gated Ascend NPU fast paths on ``AutoencoderKLQwenImage21``."""
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21 import (
        AutoencoderKLQwenImage21,
        QwenImage21CausalConv3d,
        QwenImage21Decoder3d,
        QwenImage21Encoder3d,
        QwenImage21ResidualBlock,
        QwenImage21RMS_norm,
        QwenImage21Upsample,
    )

    if not isinstance(vae, AutoencoderKLQwenImage21):
        return vae
    if not current_platform.is_npu():
        return vae
    if getattr(vae, "_sgl_npu_opt_installed", False):
        return vae

    decoder = vae.decoder if vae.config.load_decoder else None
    encoder = vae.encoder if vae.config.load_encoder else None
    opt_dec = type(decoder) is QwenImage21Decoder3d and not vae.spatial_parallel
    opt_enc = type(encoder) is QwenImage21Encoder3d
    if not opt_dec and not opt_enc:
        return vae

    gate = VaeFastPathGate()
    n_norm = n_conv = n_up = 0

    if opt_dec:
        dn, dc, du = _install_npu_branch(
            decoder,
            gate,
            QwenImage21ResidualBlock,
            QwenImage21RMS_norm,
            QwenImage21CausalConv3d,
            QwenImage21Upsample,
        )
        n_norm += dn
        n_conv += dc
        n_up += du
        if type(vae.post_quant_conv) is QwenImage21CausalConv3d:
            vae.post_quant_conv = NpuFoldedPadConv2d(vae.post_quant_conv, gate)
            n_conv += 1

    if opt_enc:
        en, ec, eu = _install_npu_branch(
            encoder,
            gate,
            QwenImage21ResidualBlock,
            QwenImage21RMS_norm,
            QwenImage21CausalConv3d,
            QwenImage21Upsample,
        )
        n_norm += en
        n_conv += ec
        n_up += eu
        if type(vae.quant_conv) is QwenImage21CausalConv3d:
            vae.quant_conv = NpuFoldedPadConv2d(vae.quant_conv, gate)
            n_conv += 1

    vae._sgl_npu_opt_installed = True
    register_vae_fast_path_gate(vae, gate)
    logger.info(
        "Qwen-Image 2.1 VAE (Ascend NPU): %d fused RMSNorm+SiLU sites, "
        "%d convs with folded padding, %d zero-cast 2x upsamplers.",
        n_norm,
        n_conv,
        n_up,
    )
    return vae


__all__ = [
    "NpuExpand2xUpsample",
    "NpuFoldedPadConv2d",
    "NpuFusedChannelRMSNormSiLU",
    "maybe_optimize_qwen_image21_vae_npu",
]
