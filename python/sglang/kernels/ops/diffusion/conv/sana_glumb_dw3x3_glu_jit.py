# SPDX-License-Identifier: Apache-2.0
"""JIT wrapper for fused CNHW Bias+SiLU + 3x3 depthwise conv + GLU kernel (SANA SM90)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_WARMED = False
_EMPTY_BIAS_CACHE: dict[torch.device, torch.Tensor] = {}


@cache_once
def _jit_sana_glumb_module() -> Module:
    return load_jit(
        "diffusion_sana_cnhw_glumb_dw3x3_glu",
        cuda_files=["diffusion/sana_glumb_dw3x3_glu.cuh"],
        cuda_wrappers=[
            (
                "sana_cnhw_bias_silu_dw3x3_glu_run",
                "sglang::sana_glumb::sana_cnhw_bias_silu_dw3x3_glu_run",
            ),
        ],
    )


def _get_empty_bias(device: torch.device) -> torch.Tensor:
    t = _EMPTY_BIAS_CACHE.get(device)
    if t is None:
        t = torch.empty(0, device=device, dtype=torch.bfloat16)
        _EMPTY_BIAS_CACHE[device] = t
    return t


def can_use_sana_cnhw_bias_silu_dw3x3_glu_cuda(
    x: torch.Tensor,
    b_inv: torch.Tensor | None,
    w_dw: torch.Tensor,
    b_dw: torch.Tensor | None,
    height: int,
    width: int,
) -> bool:
    """Return True when the fused CNHW Bias+SiLU+DW3x3+GLU CUDA kernel can run."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
        return False
    if torch.version.hip is not None or not current_arch().is_sm(9, 0):
        return False
    if height <= 0 or width <= 0:
        return False
    if b_dw is None:
        return False
    if w_dw.device != x.device or b_dw.device != x.device:
        return False
    if w_dw.dtype != torch.bfloat16 or b_dw.dtype != torch.bfloat16:
        return False
    if not (w_dw.is_contiguous() and b_dw.is_contiguous()):
        return False
    if b_inv is not None and (
        b_inv.device != x.device
        or b_inv.dtype != torch.bfloat16
        or not b_inv.is_contiguous()
    ):
        return False
    if w_dw.shape != (b_dw.shape[0], 1, 3, 3) or b_dw.shape[0] % 2 != 0:
        return False
    if b_inv is not None and b_inv.shape != b_dw.shape:
        return False
    if not _WARMED and torch.cuda.is_current_stream_capturing():
        return False
    return True


def sana_cnhw_bias_silu_dw3x3_glu_cuda(
    x: torch.Tensor,
    b_inv: torch.Tensor | None,
    w_dw: torch.Tensor,
    b_dw: torch.Tensor,
    batch_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Run fused CNHW Bias+SiLU -> 3x3 DW Conv(pad=1, bias) -> GLU.

    Args:
        x: Contiguous ``[2 * C_mid, B * H * W]`` BF16 tensor (output of
           ``torch.mm(w_inv, tokens.view(B * S, C_in).T)``).
        b_inv: Optional ``[2 * C_mid]`` BF16 bias of ``conv_inverted``.
        w_dw: Contiguous ``[2 * C_mid, 1, 3, 3]`` BF16 depthwise conv weight.
        b_dw: Contiguous ``[2 * C_mid]`` BF16 depthwise conv bias.
        batch_size: Batch size ``B``.
        height: Latent spatial height ``H``.
        width: Latent spatial width ``W``.

    Returns:
        Contiguous ``[C_mid, B * H * W]`` BF16 tensor.
    """
    global _WARMED
    mod = _jit_sana_glumb_module()
    _WARMED = True

    c2, bs = x.shape
    c_mid = c2 // 2
    if bs != batch_size * height * width:
        raise ValueError(
            f"Expected x.shape[1] == B*H*W ({batch_size * height * width}), got {bs}"
        )

    out = torch.empty((c_mid, bs), device=x.device, dtype=x.dtype)
    b_inv_arg = b_inv if b_inv is not None else _get_empty_bias(x.device)
    w_dw_flat = w_dw.view(c2, 9)
    mod.sana_cnhw_bias_silu_dw3x3_glu_run(
        x, b_inv_arg, w_dw_flat, b_dw, out, batch_size, height, width
    )
    return out


__all__ = [
    "can_use_sana_cnhw_bias_silu_dw3x3_glu_cuda",
    "sana_cnhw_bias_silu_dw3x3_glu_cuda",
]
