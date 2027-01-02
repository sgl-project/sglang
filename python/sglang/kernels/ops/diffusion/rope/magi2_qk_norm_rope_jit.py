# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


@cache_once
def _module(weight_dtype: torch.dtype) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("magi2_qk_norm_rope requires CUDA SM80+")
    if weight_dtype not in _SUPPORTED_WEIGHT_DTYPES:
        raise ValueError(
            "magi2_qk_norm_rope supports weight_dtype in "
            f"{_SUPPORTED_WEIGHT_DTYPES}, got {weight_dtype}"
        )
    args = make_cpp_args(weight_dtype)
    return load_jit(
        "magi2_qk_norm_rope",
        *args,
        cuda_files=["diffusion/magi2_qk_norm_rope.cuh"],
        cuda_wrappers=[("run", f"sglang::magi2_qk_norm_rope<sglang::{args}>")],
        extra_cuda_cflags=["--fmad=false"],
    )


def magi2_qk_norm_rope(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact BF16 Q/K RMSNorm + partial RoPE from packed QKV [tokens, 6144]."""
    mod = _module(q_weight.dtype)
    q = qkv.new_empty((qkv.shape[0], 32, 128))
    k = qkv.new_empty((qkv.shape[0], 8, 128))
    mod.run(q, k, qkv, rope, q_weight, k_weight, modality_ids, q_eps, k_eps)
    return q, k


__all__ = ["magi2_qk_norm_rope"]
