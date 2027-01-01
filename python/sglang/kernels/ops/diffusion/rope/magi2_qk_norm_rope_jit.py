# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.diffusion.common.magi2_cuda import (
    can_use_magi2_norm_weights,
    can_use_magi2_refiner_cuda,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(weight_dtype: torch.dtype) -> Module:
    args = make_cpp_args(weight_dtype)
    return load_jit(
        "magi2_qk_norm_rope",
        *args,
        cuda_files=["diffusion/magi2_qk_norm_rope.cuh"],
        cuda_wrappers=[("run", f"sglang::magi2_qk_norm_rope<sglang::{args}>")],
        extra_cuda_cflags=["--fmad=false"],
    )


def try_magi2_qk_norm_rope(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        can_use_magi2_refiner_cuda(qkv)
        and qkv.ndim == 2
        and qkv.shape[0] >= 16
        and qkv.shape[1] == 6144
        and qkv.is_contiguous()
        and qkv.data_ptr() % 8 == 0
        and type(rope) is torch.Tensor
        and rope.shape == (qkv.shape[0], 96)
        and rope.device == qkv.device
        and rope.dtype == torch.float32
        and rope.is_contiguous()
        and q_weight.dtype == k_weight.dtype
        and can_use_magi2_norm_weights(qkv, q_weight, modality_ids, 128)
        and can_use_magi2_norm_weights(qkv, k_weight, modality_ids, 128)
    ):
        return None
    q = qkv.new_empty((qkv.shape[0], 32, 128))
    k = qkv.new_empty((qkv.shape[0], 8, 128))
    _module(q_weight.dtype).run(
        q, k, qkv, rope, q_weight, k_weight, modality_ids, q_eps, k_eps
    )
    return q, k
