# SPDX-License-Identifier: Apache-2.0
"""Fused CUDA kernels for Hunyuan3D-2 ShapeVAE CrossAttentionDecoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HY3D_WIDTH = 1024
_HY3D_HEAD_DIM = 64
_ALIGNMENT = 16

SUPPORTED_CUDA_CAPABILITIES: frozenset[tuple[int, int]] = frozenset(
    {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)}
)


def _is_supported_arch() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and cuda.capability in SUPPORTED_CUDA_CAPABILITIES


def can_use_hy3d_fast_obj_export() -> bool:
    return _is_supported_arch()


def _aligned(tensor: torch.Tensor, align: int = _ALIGNMENT) -> bool:
    return tensor.data_ptr() % align == 0


def can_use_hy3d_grid_fourier(
    freqs: torch.Tensor,
    num_freqs: int,
    include_input: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> bool:
    return (
        _is_supported_arch()
        and not torch.compiler.is_compiling()
        and device.type == "cuda"
        and dtype == torch.float16
        and num_freqs == 8
        and include_input
        and freqs.is_cuda
        and freqs.dtype in (torch.float16, torch.float32)
        and freqs.shape == (8,)
        and freqs.is_contiguous()
    )


def can_use_hy3d_head_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> bool:
    return (
        _is_supported_arch()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.float16
        and x.shape[-1] == _HY3D_HEAD_DIM
        and x.is_contiguous()
        and x.numel() > 0
        and _aligned(x, 8)
        and weight.is_cuda
        and weight.dtype == torch.float16
        and weight.shape == (_HY3D_HEAD_DIM,)
        and weight.is_contiguous()
        and _aligned(weight, 8)
        and bias.is_cuda
        and bias.dtype == torch.float16
        and bias.shape == (_HY3D_HEAD_DIM,)
        and bias.is_contiguous()
        and _aligned(bias, 8)
    )


def can_use_hy3d_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> bool:
    return (
        _is_supported_arch()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.float16
        and x.shape[-1] == _HY3D_WIDTH
        and x.is_contiguous()
        and x.numel() > 0
        and _aligned(x)
        and weight.is_cuda
        and weight.dtype == torch.float16
        and weight.shape == (_HY3D_WIDTH,)
        and weight.is_contiguous()
        and _aligned(weight)
        and bias.is_cuda
        and bias.dtype == torch.float16
        and bias.shape == (_HY3D_WIDTH,)
        and bias.is_contiguous()
        and _aligned(bias)
    )


def can_use_hy3d_res_layernorm(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> bool:
    return (
        can_use_hy3d_layernorm(residual, weight, bias)
        and sublayer.is_cuda
        and sublayer.dtype == torch.float16
        and sublayer.shape == residual.shape
        and sublayer.is_contiguous()
        and _aligned(sublayer)
    )


def can_use_hy3d_res_ln_proj1(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    proj_weight: torch.Tensor,
    ln_weight: Optional[torch.Tensor] = None,
    ln_bias: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        _is_supported_arch()
        and not torch.compiler.is_compiling()
        and residual.is_cuda
        and residual.dtype == torch.float16
        and residual.shape[-1] == _HY3D_WIDTH
        and residual.is_contiguous()
        and residual.numel() > 0
        and _aligned(residual)
        and sublayer.is_cuda
        and sublayer.dtype == torch.float16
        and sublayer.shape == residual.shape
        and sublayer.is_contiguous()
        and _aligned(sublayer)
        and proj_weight.is_cuda
        and proj_weight.dtype == torch.float16
        and proj_weight.shape == (1, _HY3D_WIDTH)
        and proj_weight.is_contiguous()
        and _aligned(proj_weight)
    ):
        return False
    if ln_weight is not None or ln_bias is not None:
        if ln_weight is None or ln_bias is None:
            return False
        return can_use_hy3d_layernorm(residual, ln_weight, ln_bias)
    return True


@cache_once
def _module() -> Module:
    return load_jit(
        f"hy3d_volume_decoder_{_HY3D_WIDTH}",
        cuda_files=["diffusion/hy3d_volume_decoder_kernels.cuh"],
        cuda_wrappers=[
            (
                "grid_fourier_8_inc",
                "hy3d_vae::GridFourierEmbedOp::run<8, true>",
            ),
            ("head_ln", "hy3d_vae::HeadLayerNormOp::run"),
            ("ln_1024", f"hy3d_vae::LayerNormOp<{_HY3D_WIDTH}>::run"),
            ("res_ln_1024", f"hy3d_vae::ResLayerNormOp<{_HY3D_WIDTH}>::run"),
            (
                "res_ln_proj1_1024",
                f"hy3d_vae::ResLnProj1Op<{_HY3D_WIDTH}>::run_with_ln",
            ),
            (
                "res_proj1_1024",
                f"hy3d_vae::ResLnProj1Op<{_HY3D_WIDTH}>::run_no_ln",
            ),
            ("export_obj_fast", "hy3d_vae::FastObjExportOp::run"),
        ],
    )


def hy3d_grid_fourier_embed(
    freqs: torch.Tensor,
    start_idx: int,
    num_pts: int,
    grid_size: tuple[int, int, int],
    bbox_min: tuple[float, float, float],
    step: tuple[float, float, float],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out_dim = 3 * (2 * freqs.shape[0] + 1)
    if out is None or out.shape != (num_pts, out_dim):
        out = torch.empty((num_pts, out_dim), device=freqs.device, dtype=torch.float16)
    _module().grid_fourier_8_inc(
        out,
        freqs,
        int(start_idx),
        int(num_pts),
        int(grid_size[0]),
        int(grid_size[1]),
        int(grid_size[2]),
        float(bbox_min[0]),
        float(bbox_min[1]),
        float(bbox_min[2]),
        float(step[0]),
        float(step[1]),
        float(step[2]),
    )
    return out


def hy3d_head_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None or out.shape != x.shape:
        out = torch.empty_like(x)
    _module().head_ln(out, x, weight, bias, float(eps))
    return out


def hy3d_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None or out.shape != x.shape:
        out = torch.empty_like(x)
    _module().ln_1024(out, x, weight, bias, float(eps))
    return out


def hy3d_res_layernorm(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
    res_out: Optional[torch.Tensor] = None,
    norm_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if res_out is None or res_out.shape != residual.shape:
        res_out = torch.empty_like(residual)
    if norm_out is None or norm_out.shape != residual.shape:
        norm_out = torch.empty_like(residual)
    _module().res_ln_1024(
        res_out, norm_out, residual, sublayer, weight, bias, float(eps)
    )
    return res_out, norm_out


def hy3d_res_ln_proj1(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: float,
    out_f32: torch.Tensor,
    ln_weight: Optional[torch.Tensor] = None,
    ln_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if ln_weight is not None and ln_bias is not None:
        _module().res_ln_proj1_1024(
            out_f32,
            residual,
            sublayer,
            ln_weight,
            ln_bias,
            proj_weight,
            float(proj_bias),
            float(eps),
        )
    else:
        _module().res_proj1_1024(
            out_f32,
            residual,
            sublayer,
            proj_weight,
            float(proj_bias),
        )
    return out_f32


def hy3d_export_obj_fast(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    path: str,
) -> None:
    _module().export_obj_fast(vertices, faces, path)


__all__ = [
    "SUPPORTED_CUDA_CAPABILITIES",
    "can_use_hy3d_fast_obj_export",
    "can_use_hy3d_grid_fourier",
    "can_use_hy3d_head_layernorm",
    "can_use_hy3d_layernorm",
    "can_use_hy3d_res_layernorm",
    "can_use_hy3d_res_ln_proj1",
    "hy3d_export_obj_fast",
    "hy3d_grid_fourier_embed",
    "hy3d_head_layernorm",
    "hy3d_layernorm",
    "hy3d_res_layernorm",
    "hy3d_res_ln_proj1",
]
