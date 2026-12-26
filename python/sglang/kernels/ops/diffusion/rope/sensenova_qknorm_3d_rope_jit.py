# SPDX-License-Identifier: Apache-2.0
"""Bit-exact zero-SMEM CUDA fused 3-axis QK-RMSNorm + 3D RoPE + V layout kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_sensenova_qknorm_3d_rope_module(output_bnsd: bool) -> Module:
    args = make_cpp_args(output_bnsd)
    return load_jit(
        "sensenova_qknorm_3d_rope",
        *args,
        cuda_files=["diffusion/sensenova_qknorm_3d_rope.cuh"],
        cuda_wrappers=[
            (
                "sensenova_qknorm_3d_rope",
                f"sglang::sensenova_qk_rope::SenseNovaQKNorm3DRoPEKernel<{args}>::run",
            )
        ],
    )


def _sensenova_qknorm_3d_rope_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    eps: float,
    output_bnsd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    if output_bnsd:
        return (
            q.new_empty((b, hq, s, d)),
            k.new_empty((b, hkv, s, d)),
            v.new_empty((b, hkv, s, d)),
        )
    return (
        q.new_empty((b, s, hq, d)),
        k.new_empty((b, s, hkv, d)),
        v.new_empty((b, s, hkv, d)),
    )


@register_custom_op(
    op_name="diffusion_sensenova_qknorm_3d_rope",
    mutates_args=[],
    fake_impl=_sensenova_qknorm_3d_rope_fake,
)
def fused_sensenova_qknorm_3d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    eps: float,
    output_bnsd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused bit-exact 3-axis QK-RMSNorm + 3D rotate-half RoPE + V BNSD/BSND."""
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    if output_bnsd:
        q_out = q.new_empty((b, hq, s, d))
        k_out = k.new_empty((b, hkv, s, d))
        v_out = v.new_empty((b, hkv, s, d))
    else:
        q_out = q.new_empty((b, s, hq, d))
        k_out = k.new_empty((b, s, hkv, d))
        v_out = v.new_empty((b, s, hkv, d))
    module = _jit_sensenova_qknorm_3d_rope_module(bool(output_bnsd))
    module.sensenova_qknorm_3d_rope(
        q,
        k,
        v,
        w_qt,
        w_qhw,
        w_kt,
        w_khw,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        q_out,
        k_out,
        v_out,
        float(eps),
    )
    return q_out, k_out, v_out


__all__ = ["fused_sensenova_qknorm_3d_rope"]
