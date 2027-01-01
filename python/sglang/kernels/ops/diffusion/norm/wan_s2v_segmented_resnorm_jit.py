# SPDX-License-Identifier: Apache-2.0
"""Fused segmented modulation, residual, LayerNorm, and AdaLayerNorm CUDA JIT ops for Wan2.2-S2V."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, device_guard, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_wan_s2v_seg_resnorm_module() -> Module:
    return load_jit(
        "diffusion_wan_s2v_segmented_resnorm",
        cuda_files=["diffusion/wan_s2v_segmented_resnorm.cuh"],
        cuda_wrappers=[
            (
                "run_gate_res",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_gate_res",
            ),
            (
                "run_ln_mod",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_ln_mod",
            ),
            (
                "run_gate_res_affine_ln",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_gate_res_affine_ln",
            ),
            (
                "run_res_add_ln_mod",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_res_add_ln_mod",
            ),
            (
                "run_gate_res_next_ln_mod",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_gate_res_next_ln_mod",
            ),
            (
                "run_gate_res_adain_prefix",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_gate_res_adain_prefix",
            ),
            (
                "run_prefix_res_add_ln_mod",
                "wan_s2v_seg_resnorm::WanS2VSegmentedResNormKernel::run_prefix_res_add_ln_mod",
            ),
        ],
    )


def _fake_single(x: torch.Tensor, *args) -> torch.Tensor:
    del args
    return torch.empty_like(x)


def _fake_pair(x: torch.Tensor, *args) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(x), torch.empty_like(x)


def _fake_adain_prefix(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    adain_shift: torch.Tensor,
    adain_scale: torch.Tensor,
    seg_idx: int,
    orig_seq_len: int,
    num_frames: int,
    eps_adain: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    del y, gate, adain_shift, adain_scale, seg_idx, num_frames, eps_adain
    return torch.empty_like(x), x.new_empty((x.shape[0], orig_seq_len, x.shape[2]))


@register_custom_op(
    op_name="diffusion_wan_s2v_seg_gate_res",
    mutates_args=[],
    fake_impl=_fake_single,
)
def wan_s2v_seg_gate_res(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    seg_idx: int,
) -> torch.Tensor:
    """Bit-exact segmented x + (y.float() * gate[seg]).to(bf16)."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    g_c = gate.contiguous()
    out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_gate_res(out, x_c, y_c, g_c, int(seg_idx))
    return out


@register_custom_op(
    op_name="diffusion_wan_s2v_seg_ln_mod",
    mutates_args=[],
    fake_impl=_fake_single,
)
def wan_s2v_seg_ln_mod(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    seg_idx: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass segmented LayerNorm(affine=False) * (1 + scale[seg]) + shift[seg]."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_ln_mod(
            out, x_c, shift.contiguous(), scale.contiguous(), int(seg_idx), float(eps)
        )
    return out


@register_custom_op(
    op_name="diffusion_wan_s2v_seg_gate_res_affine_ln",
    mutates_args=[],
    fake_impl=_fake_pair,
)
def wan_s2v_seg_gate_res_affine_ln(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seg_idx: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused segmented gate+residual + affine FP32LayerNorm."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    x_out = torch.empty_like(x_c)
    norm_out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_gate_res_affine_ln(
            x_out,
            norm_out,
            x_c,
            y_c,
            gate.contiguous(),
            weight.contiguous(),
            bias.contiguous(),
            int(seg_idx),
            float(eps),
        )
    return x_out, norm_out


@register_custom_op(
    op_name="diffusion_wan_s2v_res_add_seg_ln_mod",
    mutates_args=[],
    fake_impl=_fake_pair,
)
def wan_s2v_res_add_seg_ln_mod(
    x: torch.Tensor,
    res: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    seg_idx: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused x + res + segmented LayerNorm * (1 + scale[seg]) + shift[seg]."""
    x_c = x.contiguous()
    res_c = res.contiguous()
    x_out = torch.empty_like(x_c)
    norm_out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_res_add_ln_mod(
            x_out,
            norm_out,
            x_c,
            res_c,
            shift.contiguous(),
            scale.contiguous(),
            int(seg_idx),
            float(eps),
        )
    return x_out, norm_out


@register_custom_op(
    op_name="diffusion_wan_s2v_seg_gate_res_next_ln_mod",
    mutates_args=[],
    fake_impl=_fake_pair,
)
def wan_s2v_seg_gate_res_next_ln_mod(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    next_shift: torch.Tensor,
    next_scale: torch.Tensor,
    seg_idx: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused segmented gate+residual + next-block segmented LayerNorm+mod."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    x_out = torch.empty_like(x_c)
    norm_out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_gate_res_next_ln_mod(
            x_out,
            norm_out,
            x_c,
            y_c,
            gate.contiguous(),
            next_shift.contiguous(),
            next_scale.contiguous(),
            int(seg_idx),
            float(eps),
        )
    return x_out, norm_out


@register_custom_op(
    op_name="diffusion_wan_s2v_seg_gate_res_adain_prefix",
    mutates_args=[],
    fake_impl=_fake_adain_prefix,
)
def wan_s2v_seg_gate_res_adain_prefix(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    adain_shift: torch.Tensor,
    adain_scale: torch.Tensor,
    seg_idx: int,
    orig_seq_len: int,
    num_frames: int,
    eps_adain: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused segmented gate+residual + per-frame AdaLayerNorm on video prefix [0, orig_seq_len)."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    x_out = torch.empty_like(x_c)
    adain_out = x_c.new_empty((x_c.shape[0], int(orig_seq_len), x_c.shape[2]))
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_gate_res_adain_prefix(
            x_out,
            adain_out,
            x_c,
            y_c,
            gate.contiguous(),
            adain_shift.contiguous(),
            adain_scale.contiguous(),
            int(seg_idx),
            int(orig_seq_len),
            int(num_frames),
            float(eps_adain),
        )
    return x_out, adain_out


@register_custom_op(
    op_name="diffusion_wan_s2v_prefix_res_add_seg_ln_mod",
    mutates_args=[],
    fake_impl=_fake_pair,
)
def wan_s2v_prefix_res_add_seg_ln_mod(
    x: torch.Tensor,
    res_prefix: torch.Tensor,
    next_shift: torch.Tensor,
    next_scale: torch.Tensor,
    seg_idx: int,
    orig_seq_len: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused prefix residual add (x[:, :orig] + res) + next-block segmented LN+mod."""
    x_c = x.contiguous()
    res_c = res_prefix.contiguous()
    x_out = torch.empty_like(x_c)
    norm_out = torch.empty_like(x_c)
    with device_guard(x_c):
        _jit_wan_s2v_seg_resnorm_module().run_prefix_res_add_ln_mod(
            x_out,
            norm_out,
            x_c,
            res_c,
            next_shift.contiguous(),
            next_scale.contiguous(),
            int(seg_idx),
            int(orig_seq_len),
            float(eps),
        )
    return x_out, norm_out


__all__ = [
    "wan_s2v_seg_gate_res",
    "wan_s2v_seg_ln_mod",
    "wan_s2v_seg_gate_res_affine_ln",
    "wan_s2v_res_add_seg_ln_mod",
    "wan_s2v_seg_gate_res_next_ln_mod",
    "wan_s2v_seg_gate_res_adain_prefix",
    "wan_s2v_prefix_res_add_seg_ln_mod",
]
