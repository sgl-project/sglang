# SPDX-License-Identifier: Apache-2.0
"""Fused full-width RMSNorm + bit-exact FP64 complex RoPE + V-split CUDA JIT ops for Wan2.2-S2V."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, device_guard, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_wan_s2v_qkv_rope_module() -> Module:
    return load_jit(
        "diffusion_wan_s2v_qkv_rmsnorm_rope",
        cuda_files=["diffusion/wan_s2v_qkv_rmsnorm_rope.cuh"],
        cuda_wrappers=[
            (
                "run_qkv",
                "wan_s2v_qkv_rope::WanS2VQKVRmsNormRopeKernel::run_qkv",
            ),
            (
                "run_qk",
                "wan_s2v_qkv_rope::WanS2VQKVRmsNormRopeKernel::run_qk",
            ),
            (
                "run_rope_qk",
                "wan_s2v_qkv_rope::WanS2VQKVRmsNormRopeKernel::run_rope_qk",
            ),
        ],
    )


def _fake_qkv(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w_q, w_k, cos, sin, eps
    b, s, d3 = qkv.shape
    d = d3 // 3
    h = d // head_dim
    return (
        qkv.new_empty((b, s, h, head_dim)),
        qkv.new_empty((b, s, h, head_dim)),
        qkv.new_empty((b, s, h, head_dim)),
    )


@register_custom_op(
    op_name="diffusion_wan_s2v_qkv_rmsnorm_rope",
    mutates_args=[],
    fake_impl=_fake_qkv,
)
def wan_s2v_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split merged QKV, apply full-width RMSNorm + FP64 complex RoPE on Q/K, and copy V."""
    b, s, d3 = qkv.shape
    d = d3 // 3
    h = d // head_dim
    qkv_2d = qkv.contiguous().view(b * s, d3)
    q_out = torch.empty((b * s, d), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((b * s, d), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((b * s, d), device=qkv.device, dtype=qkv.dtype)
    cos_2d = cos.contiguous().view(b * s, head_dim // 2)
    sin_2d = sin.contiguous().view(b * s, head_dim // 2)
    with device_guard(qkv):
        _jit_wan_s2v_qkv_rope_module().run_qkv(
            q_out,
            k_out,
            v_out,
            qkv_2d,
            w_q.contiguous(),
            w_k.contiguous(),
            cos_2d,
            sin_2d,
            int(head_dim),
            float(eps),
        )
    return (
        q_out.view(b, s, h, head_dim),
        k_out.view(b, s, h, head_dim),
        v_out.view(b, s, h, head_dim),
    )


def _fake_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w_q, w_k, cos, sin, eps
    b, s, d = q.shape
    h = d // head_dim
    return q.new_empty((b, s, h, head_dim)), k.new_empty((b, s, h, head_dim))


@register_custom_op(
    op_name="diffusion_wan_s2v_qk_rmsnorm_rope",
    mutates_args=[],
    fake_impl=_fake_qk,
)
def wan_s2v_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply full-width RMSNorm + FP64 complex RoPE to separate Q and K."""
    b, s, d = q.shape
    h = d // head_dim
    q_2d = q.contiguous().view(b * s, d)
    k_2d = k.contiguous().view(b * s, d)
    q_out = torch.empty_like(q_2d)
    k_out = torch.empty_like(k_2d)
    cos_2d = cos.contiguous().view(b * s, head_dim // 2)
    sin_2d = sin.contiguous().view(b * s, head_dim // 2)
    with device_guard(q):
        _jit_wan_s2v_qkv_rope_module().run_qk(
            q_out,
            k_out,
            q_2d,
            k_2d,
            w_q.contiguous(),
            w_k.contiguous(),
            cos_2d,
            sin_2d,
            int(head_dim),
            float(eps),
        )
    return q_out.view(b, s, h, head_dim), k_out.view(b, s, h, head_dim)


def _fake_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del cos, sin, head_dim
    return torch.empty_like(q), torch.empty_like(k)


@register_custom_op(
    op_name="diffusion_wan_s2v_rope_fp64_qk",
    mutates_args=[],
    fake_impl=_fake_rope_qk,
)
def wan_s2v_rope_fp64_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact FP64 complex RoPE on pre-normalized Q and K with head-broadcast cos/sin."""
    b, s, h, d_head = q.shape
    d = h * d_head
    q_2d = q.contiguous().view(b * s, d)
    k_2d = k.contiguous().view(b * s, d)
    q_out = torch.empty_like(q_2d)
    k_out = torch.empty_like(k_2d)
    cos_2d = cos.contiguous().view(b * s, head_dim // 2)
    sin_2d = sin.contiguous().view(b * s, head_dim // 2)
    with device_guard(q):
        _jit_wan_s2v_qkv_rope_module().run_rope_qk(
            q_out,
            k_out,
            q_2d,
            k_2d,
            cos_2d,
            sin_2d,
            int(head_dim),
        )
    return q_out.view(b, s, h, d_head), k_out.view(b, s, h, d_head)


__all__ = [
    "wan_s2v_qkv_rmsnorm_rope",
    "wan_s2v_qk_rmsnorm_rope",
    "wan_s2v_rope_fp64_qk",
]
