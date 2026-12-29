from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_ATTENTION_HIDDEN = 6144
_MLP_HIDDEN = 18432
_OUTPUT_HIDDEN = _ATTENTION_HIDDEN + _MLP_HIDDEN


@cache_once
def _module() -> Module:
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError("flux2_token_cat_nvfp4 requires NVIDIA CUDA SM100+")
    return load_jit(
        "flux2_token_cat_nvfp4",
        cuda_files=["diffusion/flux2_token_cat_nvfp4.cuh"],
        cuda_wrappers=[("run", "flux2_token_cat_nvfp4::Kernel::run")],
        extra_cuda_cflags=["-DENABLE_BF16", "-DENABLE_FP4"],
        extra_dependencies=["flashinfer", "flashinfer_nv_internal"],
    )


def flux2_token_cat_nvfp4(
    attention: torch.Tensor,
    mlp: torch.Tensor,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate FLUX.2 single-block branches directly into NVFP4."""
    mod = _module()
    attention_2d = (
        attention if attention.ndim == 2 else attention.view(-1, attention.shape[-1])
    )
    mlp_2d = mlp if mlp.ndim == 2 else mlp.view(-1, mlp.shape[-1])
    rows = attention_2d.shape[0]
    padded_rows = (rows + 127) // 128 * 128
    quantized = torch.empty(
        (rows, _OUTPUT_HIDDEN // 2), dtype=torch.uint8, device=attention.device
    )
    quant_scales = torch.empty(
        (padded_rows, _OUTPUT_HIDDEN // 16),
        dtype=torch.uint8,
        device=attention.device,
    )
    mod.run(
        quantized,
        quant_scales,
        attention_2d,
        mlp_2d,
        global_scale.reshape(1),
    )
    return quantized, quant_scales


__all__ = ["flux2_token_cat_nvfp4"]
