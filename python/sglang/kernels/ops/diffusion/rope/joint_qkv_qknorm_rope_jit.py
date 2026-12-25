# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_CACHE_DTYPES = (*_SUPPORTED_DTYPES, torch.float32)


@cache_once
def _jit_joint_qkv_qknorm_rope_module(
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    has_txt_rope: bool,
    warps_per_block: int = 8,
) -> Module:
    args = make_cpp_args(
        is_arch_support_pdl(),
        dtype,
        cache_dtype,
        has_txt_rope,
        warps_per_block,
    )
    return load_jit(
        "joint_qkv_qknorm_rope",
        *args,
        cuda_files=["diffusion/joint_qkv_qknorm_rope.cuh"],
        cuda_wrappers=[
            ("joint_qkv_qknorm_rope", f"JointQKVQKNormRopeKernel<{args}>::run")
        ],
    )


def can_use_fused_joint_qkv_qknorm_rope(
    head_dim: int,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
) -> bool:
    if torch.version.hip is not None:
        return False
    return (
        head_dim == 128
        and dtype in _SUPPORTED_DTYPES
        and cache_dtype in _SUPPORTED_CACHE_DTYPES
    )


def _fake_fused_joint_qkv_qknorm_rope(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_q_weight: torch.Tensor,
    img_k_weight: torch.Tensor,
    txt_q_weight: torch.Tensor,
    txt_k_weight: torch.Tensor,
    img_cos_sin_cache: torch.Tensor,
    txt_cos_sin_cache: torch.Tensor | None = None,
    img_eps: float = 1e-6,
    txt_eps: float = 1e-6,
) -> torch.Tensor:
    del (
        img_k,
        img_v,
        txt_k,
        txt_v,
        img_q_weight,
        img_k_weight,
        txt_q_weight,
        txt_k_weight,
        img_cos_sin_cache,
        txt_cos_sin_cache,
        img_eps,
        txt_eps,
    )
    batch, img_tokens, heads, dim = img_q.shape
    txt_tokens = txt_q.shape[1]
    return torch.empty(
        (3, batch, img_tokens + txt_tokens, heads, dim),
        device=img_q.device,
        dtype=img_q.dtype,
    )


@register_custom_op(
    op_name="diffusion_joint_qkv_qknorm_rope",
    fake_impl=_fake_fused_joint_qkv_qknorm_rope,
)
def _fused_joint_qkv_qknorm_rope_op(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_q_weight: torch.Tensor,
    img_k_weight: torch.Tensor,
    txt_q_weight: torch.Tensor,
    txt_k_weight: torch.Tensor,
    img_cos_sin_cache: torch.Tensor,
    txt_cos_sin_cache: torch.Tensor | None = None,
    img_eps: float = 1e-6,
    txt_eps: float = 1e-6,
) -> torch.Tensor:
    batch, img_tokens, heads, dim = img_q.shape
    txt_tokens = txt_q.shape[1]
    out = torch.empty(
        (3, batch, img_tokens + txt_tokens, heads, dim),
        device=img_q.device,
        dtype=img_q.dtype,
    )
    has_txt_rope = txt_cos_sin_cache is not None
    txt_cache_arg = txt_cos_sin_cache if has_txt_rope else img_cos_sin_cache
    module = _jit_joint_qkv_qknorm_rope_module(
        img_q.dtype,
        img_cos_sin_cache.dtype,
        has_txt_rope,
    )
    module.joint_qkv_qknorm_rope(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_q_weight,
        img_k_weight,
        txt_q_weight,
        txt_k_weight,
        img_cos_sin_cache,
        txt_cache_arg,
        out,
        img_eps,
        txt_eps,
    )
    return out


def fused_joint_qkv_qknorm_rope(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_q_weight: torch.Tensor,
    img_k_weight: torch.Tensor,
    txt_q_weight: torch.Tensor,
    txt_k_weight: torch.Tensor,
    img_cos_sin_cache: torch.Tensor,
    txt_cos_sin_cache: torch.Tensor | None = None,
    *,
    img_eps: float = 1e-6,
    txt_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass bit-exact joint image/text QK-RMSNorm + interleaved RoPE + QKV concat.

    Reads strided ``[B, S, H, 128]`` image and text Q/K/V views without mutating
    inputs and writes contiguous ``(joint_q, joint_k, joint_v)`` backed by one
    ``[3, B, S_img + S_txt, H, 128]`` allocation.
    """
    out = _fused_joint_qkv_qknorm_rope_op(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_q_weight,
        img_k_weight,
        txt_q_weight,
        txt_k_weight,
        img_cos_sin_cache,
        txt_cos_sin_cache,
        img_eps,
        txt_eps,
    )
    return out.unbind(0)
