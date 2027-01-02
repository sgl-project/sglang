# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 fused CUDA C++ & QuACK WGMMA fast paths for GLM-Image DiT.

Accelerates BF16 ``GlmImageTransformer2DModel`` on Hopper SM90 (H100/H200)
with zero extra VRAM and zero CLI flags via:
1. ``glm_sm90_packed_qkv_qknorm_rope`` (custom Hopper CUDA C++): fuses packed
   ``[B, T, 3*D]`` QKV unpack, per-head FP32 LayerNorm (``elementwise_affine=False``),
   in-register FP32 NeoX RoPE on image tokens (``t >= text_seq_length``), and
   coalesced V copy into a single pass (also supports unpacked in-place mode).
2. ``glm_sm90_dual_stream_ln_modulate`` & ``glm_sm90_dual_stream_resnorm_modulate``
   (custom Hopper CUDA C++): vectorized ``uint4`` single-pass dual-stream
   (text/image) fused ``[residual + gate * x -> LayerNorm -> *(1 + scale) + shift]``
   on a unified contiguous ``[B, T_txt + T_img, D]`` sequence tensor, eliminating
   per-block ``cat``/``split`` copies and enabling cross-block deferred residuals.
3. Hopper SM90 pinned ``quack`` CuTe-DSL WGMMA kernels:
   - Packed self-attention QKV (``4096 -> 12288``): ``256x192``, ``cluster=(1, 2)``,
     ``swap_ab=True`` (``1.13x`` vs 3 separate cuBLAS projections on ``M=4097``).
   - ``GlmImageFeedForward`` up-proj + tanh-GELU (``4096 -> 16384``): ``128x192``,
     ``pingpong=True``, ``cluster=(2, 1)``, dynamic persistent (``1.069x``).

Gated cleanly under ``quality="lossless"`` / ``"high"`` via
``GLM_IMAGE_SM90_FUSIONS`` (unmounted for ``quality="exact"`` -> 100% SHA256
bit-exact).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_WARMED_KEYS: set[tuple[int, str, bool]] = set()


def _is_sm90_cuda() -> bool:
    return current_arch().is_sm(9, 0)


@cache_once
def _glm_sm90_ops_module() -> Module:
    return load_jit(
        "diffusion_glm_image_sm90_ops",
        cuda_files=["diffusion/glm_image_sm90_ops.cuh"],
        cuda_wrappers=[
            (
                "packed_qkv_qknorm_rope",
                "glm_image_sm90::GlmImageSm90Ops::run_packed_qkv_qknorm_rope",
            ),
            (
                "qknorm_rope_inplace",
                "glm_image_sm90::GlmImageSm90Ops::run_qknorm_rope_inplace",
            ),
            (
                "dual_stream_ln_modulate",
                "glm_image_sm90::GlmImageSm90Ops::run_dual_stream_ln_modulate",
            ),
            (
                "dual_stream_resnorm_modulate",
                "glm_image_sm90::GlmImageSm90Ops::run_dual_stream_resnorm_modulate",
            ),
            (
                "dual_stream_resnorm_modulate_split",
                "glm_image_sm90::GlmImageSm90Ops::run_dual_stream_resnorm_modulate_split",
            ),
        ],
    )


@functools.lru_cache(maxsize=1)
def _load_quack_sm90():
    """Return ``(gemm_act, gemm_fn, gelu_config, qkv_config)`` or ``None``."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_act, gemm_tuned
    except Exception:
        return None
    gelu_config = GemmConfig(
        tile_m=128,
        tile_n=192,
        pingpong=True,
        is_dynamic_persistent=True,
        cluster_m=2,
        cluster_n=1,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )
    qkv_config = GemmConfig(
        tile_m=256,
        tile_n=192,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=1,
        cluster_n=2,
        swap_ab=True,
        max_swizzle_size=8,
        device_capacity=9,
    )
    return gemm_act, gemm_tuned.fn, gelu_config, qkv_config


def glm_sm90_packed_qkv_qknorm_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    text_seq_len: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``[B, T, 3*H*128]`` -> contiguous ``(Q, K, V)`` with QK-LN + NeoX RoPE."""
    b, t, _ = qkv.shape
    q_out = qkv.new_empty((b, t, num_heads, 128))
    k_out = qkv.new_empty((b, t, num_heads, 128))
    v_out = qkv.new_empty((b, t, num_heads, 128))
    _glm_sm90_ops_module().packed_qkv_qknorm_rope(
        qkv, cos, sin, q_out, k_out, v_out, int(text_seq_len), float(eps)
    )
    return q_out, k_out, v_out


def glm_sm90_qknorm_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    text_seq_len: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place QK per-head LayerNorm + image NeoX RoPE on ``[B, T, H, 128]``."""
    _glm_sm90_ops_module().qknorm_rope_inplace(
        q, k, cos, sin, int(text_seq_len), float(eps)
    )
    return q, k


def glm_sm90_dual_stream_ln_modulate(
    x: torch.Tensor,
    scale_img: torch.Tensor,
    shift_img: torch.Tensor,
    scale_txt: torch.Tensor,
    shift_txt: torch.Tensor,
    text_seq_len: int,
    eps: float,
) -> torch.Tensor:
    """Single-pass dual-stream LayerNorm + modulate on unified ``[B, T, 4096]``."""
    norm_out = torch.empty_like(x)
    _glm_sm90_ops_module().dual_stream_ln_modulate(
        x,
        scale_img.contiguous(),
        shift_img.contiguous(),
        scale_txt.contiguous(),
        shift_txt.contiguous(),
        norm_out,
        int(text_seq_len),
        float(eps),
    )
    return norm_out


def glm_sm90_dual_stream_resnorm_modulate(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate_img: torch.Tensor,
    scale_img: torch.Tensor,
    shift_img: torch.Tensor,
    gate_txt: torch.Tensor,
    scale_txt: torch.Tensor,
    shift_txt: torch.Tensor,
    text_seq_len: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass dual-stream ``res + gate*x -> LN -> *(1+scale)+shift``."""
    norm_out = torch.empty_like(x)
    res_out = torch.empty_like(residual)
    _glm_sm90_ops_module().dual_stream_resnorm_modulate(
        x,
        residual,
        gate_img.contiguous(),
        scale_img.contiguous(),
        shift_img.contiguous(),
        gate_txt.contiguous(),
        scale_txt.contiguous(),
        shift_txt.contiguous(),
        norm_out,
        res_out,
        int(text_seq_len),
        float(eps),
    )
    return norm_out, res_out


def glm_sm90_dual_stream_resnorm_modulate_split(
    x_img: torch.Tensor,
    x_txt: torch.Tensor,
    residual: torch.Tensor,
    gate_img: torch.Tensor,
    scale_img: torch.Tensor,
    shift_img: torch.Tensor,
    gate_txt: torch.Tensor,
    scale_txt: torch.Tensor,
    shift_txt: torch.Tensor,
    text_seq_len: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual-stream resnorm consuming separate (x_img, x_txt) with zero cat copy."""
    norm_out = torch.empty_like(residual)
    res_out = torch.empty_like(residual)
    _glm_sm90_ops_module().dual_stream_resnorm_modulate_split(
        x_img.contiguous(),
        x_txt.contiguous(),
        residual,
        gate_img.contiguous(),
        scale_img.contiguous(),
        shift_img.contiguous(),
        gate_txt.contiguous(),
        scale_txt.contiguous(),
        shift_txt.contiguous(),
        norm_out,
        res_out,
        int(text_seq_len),
        float(eps),
    )
    return norm_out, res_out


def _glm_sm90_quack_linear_gelu_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_glm_sm90_quack_linear_gelu",
    mutates_args=[],
    fake_impl=_glm_sm90_quack_linear_gelu_fake,
)
def glm_sm90_quack_linear_gelu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """BF16 ``gelu_tanh(x @ weight.T + bias)`` via Hopper SM90 persistent WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    gemm_act, _, gelu_config, _ = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.reshape(m, k)
    _, out = gemm_act(
        x_2d,
        weight.t(),
        bias=bias,
        activation="gelu_tanh_approx",
        store_preact=False,
        tuned=False,
        config=gelu_config,
    )
    _WARMED_KEYS.add((x.device.index, "gelu", True))
    return out.view(*x.shape[:-1], n)


def _glm_sm90_quack_packed_qkv_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_glm_sm90_quack_packed_qkv",
    mutates_args=[],
    fake_impl=_glm_sm90_quack_packed_qkv_fake,
)
def glm_sm90_quack_packed_qkv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """BF16 packed QKV GEMM via Hopper SM90 cooperative ``256x192 swap_ab=True`` WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    _, gemm_fn, _, qkv_config = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.reshape(m, k)
    out = x.new_empty((m, n))
    gemm_fn(x_2d, weight.t(), out, C=None, bias=bias, config=qkv_config)
    _WARMED_KEYS.add((x.device.index, "qkv", bias is not None))
    return out.view(*x.shape[:-1], n)


def _is_unquantized_linear(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def can_use_glm_sm90_quack_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if getattr(linear, "_forward_hooks", None) or getattr(
        linear, "_forward_pre_hooks", None
    ):
        return False
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active:
            return False
        linear = linear.base_layer
    if not (
        _is_sm90_cuda()
        and _load_quack_sm90() is not None
        and _is_unquantized_linear(linear)
        and not getattr(linear, "skip_bias_add", False)
        and getattr(linear, "tp_size", 1) == 1
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.is_contiguous()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        return False
    w = getattr(linear, "weight", None)
    b = getattr(linear, "bias", None)
    if (
        w is None
        or b is None
        or not w.is_cuda
        or not b.is_cuda
        or w.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or not w.is_contiguous()
        or not b.is_contiguous()
        or w.shape[1] != x.shape[-1]
    ):
        return False
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = w.shape[0]
    if m < 2048 or k < 3072 or k % 64 != 0 or n < 12288 or n % 128 != 0:
        return False
    if (
        torch.cuda.is_current_stream_capturing()
        and (x.device.index, "gelu", True) not in _WARMED_KEYS
    ):
        return False
    return True


def can_use_glm_sm90_quack_packed_qkv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    if not (
        _is_sm90_cuda()
        and _load_quack_sm90() is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.is_contiguous()
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.shape[1] == x.shape[-1]
        and not (torch.is_grad_enabled() and x.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.shape[0] != weight.shape[0]
    ):
        return False
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    if m < 2048 or k < 3072 or k % 128 != 0 or n < 9216 or n % 256 != 0:
        return False
    if (
        torch.cuda.is_current_stream_capturing()
        and (x.device.index, "qkv", bias is not None) not in _WARMED_KEYS
    ):
        return False
    return True


def unwrap_glm_sm90_linear_params(
    linear: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    return linear.weight, getattr(linear, "bias", None)


def _site_reject_reason(_site: nn.Module) -> str | None:
    if not _is_sm90_cuda():
        return "requires Hopper SM90 CUDA GPU"
    return None


GLM_IMAGE_SM90_FUSIONS = QualityGatedFusion(
    name="GLM-Image SM90 fused CUDA C++ and QuACK WGMMA fast paths",
    marker_attr="_sgl_glm_image_sm90_site",
    enabled_attr="_sgl_glm_image_sm90_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = [
    "GLM_IMAGE_SM90_FUSIONS",
    "can_use_glm_sm90_quack_linear_gelu",
    "can_use_glm_sm90_quack_packed_qkv",
    "glm_sm90_dual_stream_ln_modulate",
    "glm_sm90_dual_stream_resnorm_modulate",
    "glm_sm90_dual_stream_resnorm_modulate_split",
    "glm_sm90_packed_qkv_qknorm_rope",
    "glm_sm90_qknorm_rope_inplace",
    "glm_sm90_quack_linear_gelu",
    "glm_sm90_quack_packed_qkv",
    "unwrap_glm_sm90_linear_params",
]
