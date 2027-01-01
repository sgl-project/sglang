# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 CuTe-DSL GEMMs, NHWC GLUMBConv DW3x3+Bias+GLU, fused LinearAttention,
and cross-block LayerNorm+Modulate+Residual kernels for SANA DiT.

Strictly gated on NVIDIA Blackwell SM120 (cap == (12, 0)) and mounted under
QualityGatedFusion at the "lossless" tier so quality == "exact" remains
100% SHA256 byte-identical to the eager reference path.
"""

from __future__ import annotations

import functools
import weakref
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SM120 = (12, 0)
_WARMED_QUACK: set[tuple[int, str]] = set()
_DW_WEIGHT_CACHE: weakref.WeakKeyDictionary[
    nn.Module, tuple[int, int, torch.Tensor]
] = weakref.WeakKeyDictionary()


def is_sana_sm120_supported() -> bool:
    return current_arch().is_sm(*_SM120)


def _site_reject_reason(_site: nn.Module) -> str | None:
    if not is_sana_sm120_supported():
        return "requires NVIDIA Blackwell SM120"
    return None


class _SanaSM120Fusion(QualityGatedFusion):
    def unmount(self, root: nn.Module) -> None:
        _DW_WEIGHT_CACHE.clear()
        super().unmount(root)


SANA_SM120 = _SanaSM120Fusion(
    name="SANA SM120 CuTe-DSL + NHWC GLUMBConv + Fused LinearAttn/LN-Mod",
    marker_attr="_sgl_sana_sm120_site",
    enabled_attr="_sgl_sana_sm120_enabled",
    reject_reason=_site_reject_reason,
)


@cache_once
def sana_sm120_ops() -> Module:
    return load_jit(
        "sana_sm120_ops",
        cuda_files=["diffusion/sana_sm120_ops.cuh"],
        cuda_wrappers=[
            (
                "nhwc_dwconv3x3_bias_glu",
                "sglang::sana_sm120_ops::Ops::nhwc_dwconv3x3_bias_glu",
            ),
            (
                "sana_linear_attn_d32",
                "sglang::sana_sm120_ops::Ops::sana_linear_attn_d32",
            ),
            ("add_ln_modulate", "sglang::sana_sm120_ops::Ops::add_ln_modulate"),
            ("ln_modulate", "sglang::sana_sm120_ops::Ops::ln_modulate"),
        ],
    )


@functools.lru_cache(maxsize=1)
def _load_quack_sana():
    try:
        from quack.gemm_interface import GemmConfig, gemm_act

        configs = {
            "silu_128pp": GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                cluster_n=1,
                pingpong=True,
                swap_ab=False,
            ),
            "qkv_192": GemmConfig(
                tile_m=128,
                tile_n=192,
                cluster_m=1,
                cluster_n=1,
                pingpong=False,
                swap_ab=False,
            ),
        }
        return gemm_act, configs
    except Exception:
        return None


def _has_no_adapters_or_quant(mod: nn.Module) -> bool:
    if getattr(mod, "quant_config", None) is not None:
        return False
    qm = getattr(mod, "quant_method", None)
    if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
        return False
    if getattr(mod, "tp_size", 1) != 1:
        return False
    if getattr(mod, "training", False):
        return False
    if getattr(mod, "base_layer", None) is not None:
        return False
    if hasattr(mod, "lora_A") or hasattr(mod, "lora_B"):
        return False
    if hasattr(mod, "active_adapters") and getattr(mod, "active_adapters"):
        return False
    if hasattr(mod, "merged") and bool(getattr(mod, "merged")):
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def _is_plain_bf16_linear(
    linear: nn.Module, device: torch.device, *, allow_bias: bool
) -> bool:
    weight = getattr(linear, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or weight.device != device
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    bias = getattr(linear, "bias", None)
    if not allow_bias and bias is not None:
        return False
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.dtype != torch.bfloat16
        or bias.device != device
    ):
        return False
    return _has_no_adapters_or_quant(linear)


def _is_plain_bf16_conv1x1(conv: nn.Module, device: torch.device) -> bool:
    if not isinstance(conv, nn.Conv2d):
        return False
    if (
        conv.kernel_size != (1, 1)
        or conv.stride != (1, 1)
        or conv.padding != (0, 0)
        or conv.dilation != (1, 1)
        or conv.groups != 1
    ):
        return False
    w = conv.weight
    if (
        w.dtype != torch.bfloat16
        or w.device != device
        or not w.is_contiguous()
        or w.shape[0] % 16 != 0
        or w.shape[1] % 16 != 0
    ):
        return False
    if conv.bias is not None and (
        conv.bias.dtype != torch.bfloat16 or conv.bias.device != device
    ):
        return False
    return _has_no_adapters_or_quant(conv)


def _is_plain_bf16_dwconv3x3(conv: nn.Module, device: torch.device) -> bool:
    if not isinstance(conv, nn.Conv2d):
        return False
    if (
        conv.kernel_size != (3, 3)
        or conv.stride != (1, 1)
        or conv.padding != (1, 1)
        or conv.dilation != (1, 1)
        or conv.groups != conv.in_channels
        or conv.in_channels != conv.out_channels
        or conv.in_channels % 16 != 0
        or conv.bias is None
    ):
        return False
    w = conv.weight
    if w.dtype != torch.bfloat16 or w.device != device or not w.is_contiguous():
        return False
    if conv.bias.dtype != torch.bfloat16 or conv.bias.device != device:
        return False
    return _has_no_adapters_or_quant(conv)


def _is_plain_unaffine_ln(norm: Any, dim: int) -> bool:
    return (
        isinstance(norm, nn.LayerNorm)
        and not norm.elementwise_affine
        and tuple(norm.normalized_shape) == (dim,)
        and not getattr(norm, "_forward_hooks", None)
        and not getattr(norm, "_forward_pre_hooks", None)
    )


def can_use_sana_sm120_blocks(
    blocks: nn.ModuleList,
    norm_out: nn.Module,
    x: torch.Tensor,
) -> bool:
    if (
        not is_sana_sm120_supported()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or len(blocks) == 0
    ):
        return False
    dim = x.shape[-1]
    if dim % 32 != 0 or dim > 4096:
        return False
    dev = x.device
    if not _is_plain_unaffine_ln(getattr(norm_out, "norm", None), dim):
        return False
    for block in blocks:
        if getattr(block, "_forward_hooks", None) or getattr(
            block, "_forward_pre_hooks", None
        ):
            return False
        if not (
            _is_plain_unaffine_ln(block.norm1, dim)
            and _is_plain_unaffine_ln(block.norm2, dim)
            and getattr(block.attn1, "head_dim", None) == 32
            and _is_plain_bf16_linear(block.attn1.to_qkv, dev, allow_bias=False)
            and _is_plain_bf16_conv1x1(block.ff.conv_inverted, dev)
            and block.ff.conv_inverted.bias is not None
            and _is_plain_bf16_dwconv3x3(block.ff.conv_depth, dev)
            and _is_plain_bf16_conv1x1(block.ff.conv_point, dev)
        ):
            return False
    return True


def sana_sm120_ln_modulate(
    x: torch.Tensor,
    norm: nn.LayerNorm,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    bsz, seq_len, dim = x.shape
    x2d = x.contiguous().view(bsz * seq_len, dim)
    out = torch.empty_like(x2d)
    sana_sm120_ops().ln_modulate(
        out,
        x2d,
        scale[:, 0].contiguous(),
        shift[:, 0].contiguous(),
        seq_len,
        float(norm.eps),
    )
    return out.view(bsz, seq_len, dim)


def sana_sm120_add_ln_modulate(
    res_in: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor | None,
    norm: nn.LayerNorm,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, dim = res_in.shape
    m = bsz * seq_len
    r2d = res_in.contiguous().view(m, dim)
    u2d = update.contiguous().view(m, dim)
    res_out = torch.empty_like(r2d)
    norm_out = torch.empty_like(r2d)
    has_gate = gate is not None
    g_tensor = gate[:, 0].contiguous() if has_gate else r2d[:1]
    sana_sm120_ops().add_ln_modulate(
        res_out,
        norm_out,
        r2d,
        u2d,
        g_tensor,
        scale[:, 0].contiguous(),
        shift[:, 0].contiguous(),
        seq_len,
        float(norm.eps),
        has_gate,
    )
    return res_out.view(bsz, seq_len, dim), norm_out.view(bsz, seq_len, dim)


def sana_sm120_qkv_gemm(to_qkv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    loaded = _load_quack_sana()
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x2d.shape[0]
    dev_idx = x.device.index or 0
    tag = "qkv_192"
    if (
        loaded is not None
        and m >= 1024
        and (
            not torch.cuda.is_current_stream_capturing()
            or (dev_idx, tag) in _WARMED_QUACK
        )
    ):
        gemm_act, configs = loaded
        _, out = gemm_act(
            x2d,
            to_qkv.weight.t(),
            activation=None,
            store_preact=False,
            tuned=False,
            config=configs[tag],
        )
        if not torch.cuda.is_current_stream_capturing():
            _WARMED_QUACK.add((dev_idx, tag))
        return out.view(*x.shape[:-1], to_qkv.weight.shape[0])
    out, _ = to_qkv(x)
    return out


def sana_sm120_linear_attn_d32(qkv: torch.Tensor) -> torch.Tensor:
    bsz, seq_len, qkv_dim = qkv.shape
    inner_dim = qkv_dim // 3
    num_heads = inner_dim // 32
    n_splits = 8 if seq_len >= 2048 else 4
    kv_part = torch.empty(
        (bsz * num_heads, n_splits, 33, 32), device=qkv.device, dtype=torch.float32
    )
    out = torch.empty((bsz, seq_len, inner_dim), device=qkv.device, dtype=qkv.dtype)
    sana_sm120_ops().sana_linear_attn_d32(out, qkv.contiguous(), kv_part)
    return out


def sana_sm120_conv1x1_bias_silu(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    w2d = conv.weight.view(conv.out_channels, conv.in_channels)
    b = conv.bias.contiguous()
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x2d.shape[0]
    dev_idx = x.device.index or 0
    loaded = _load_quack_sana()
    tag = "silu_128pp"
    if (
        loaded is not None
        and m >= 1024
        and (
            not torch.cuda.is_current_stream_capturing()
            or (dev_idx, tag) in _WARMED_QUACK
        )
    ):
        gemm_act, configs = loaded
        _, out = gemm_act(
            x2d,
            w2d.t(),
            bias=b,
            activation="silu",
            store_preact=False,
            tuned=False,
            config=configs[tag],
        )
        if not torch.cuda.is_current_stream_capturing():
            _WARMED_QUACK.add((dev_idx, tag))
        return out.view(*x.shape[:-1], conv.out_channels)
    return F.silu(F.linear(x2d, w2d, b)).view(*x.shape[:-1], conv.out_channels)


def _get_packed_dw_weight(conv: nn.Conv2d) -> torch.Tensor:
    w = conv.weight
    key_ptr = w.data_ptr()
    key_ver = w._version
    cached = _DW_WEIGHT_CACHE.get(conv)
    if cached is not None and cached[0] == key_ptr and cached[1] == key_ver:
        return cached[2]
    w_packed = w.detach().view(conv.out_channels, 9).t().contiguous()
    if not torch.cuda.is_current_stream_capturing():
        _DW_WEIGHT_CACHE[conv] = (key_ptr, key_ver, w_packed)
    return w_packed


def sana_sm120_nhwc_dwconv3x3_bias_glu(
    conv: nn.Conv2d, x_seq: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    bsz, seq_len, c_in = x_seq.shape
    c_out = c_in // 2
    x_nhwc = x_seq.contiguous().view(bsz, height, width, c_in)
    out_nhwc = torch.empty(
        (bsz, height, width, c_out), device=x_seq.device, dtype=x_seq.dtype
    )
    w_packed = _get_packed_dw_weight(conv)
    sana_sm120_ops().nhwc_dwconv3x3_bias_glu(
        out_nhwc, x_nhwc, w_packed, conv.bias.contiguous()
    )
    return out_nhwc.view(bsz, seq_len, c_out)


def sana_sm120_conv1x1_linear(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    w2d = conv.weight.view(conv.out_channels, conv.in_channels)
    return F.linear(x, w2d, conv.bias)
