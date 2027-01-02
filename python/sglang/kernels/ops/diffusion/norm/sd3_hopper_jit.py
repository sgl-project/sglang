# SPDX-License-Identifier: Apache-2.0
"""CUDA JIT kernels for Stable Diffusion 3 / 3.5 MMDiT block fusions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def can_use_sd3_hopper_kernels(x: torch.Tensor) -> bool:
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not current_arch().is_sm_at_least(8):
        return False
    return x.ndim == 3 and (x.shape[-1] % 8 == 0)


@cache_once
def sd3_hopper_module() -> Module:
    return load_jit(
        "sd3_hopper_kernels",
        cuda_files=["diffusion/sd3_hopper_kernels.cuh"],
        cuda_wrappers=[
            ("layernorm_mod", "sd3_hopper::layernorm_mod_run"),
            ("layernorm_dual_mod", "sd3_hopper::layernorm_dual_mod_run"),
            ("gated_res_layernorm_mod", "sd3_hopper::gated_res_layernorm_mod_run"),
            (
                "dual_gated_res_layernorm_mod",
                "sd3_hopper::dual_gated_res_layernorm_mod_run",
            ),
            ("gated_res_add", "sd3_hopper::gated_res_add_run"),
            ("qkv_rmsnorm_cat", "sd3_hopper::qkv_rmsnorm_cat_run"),
        ],
    )


def _contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def sd3_layernorm_mod(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    x = _contig(x)
    out = torch.empty_like(x)
    sd3_hopper_module().layernorm_mod(
        x, _contig(shift), _contig(scale), out, float(eps)
    )
    return out


def sd3_layernorm_dual_mod(
    x: torch.Tensor,
    shift1: torch.Tensor,
    scale1: torch.Tensor,
    shift2: torch.Tensor,
    scale2: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = _contig(x)
    out1 = torch.empty_like(x)
    out2 = torch.empty_like(x)
    sd3_hopper_module().layernorm_dual_mod(
        x,
        _contig(shift1),
        _contig(scale1),
        _contig(shift2),
        _contig(scale2),
        out1,
        out2,
        float(eps),
    )
    return out1, out2


def sd3_gated_res_layernorm_mod(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = _contig(x)
    y = _contig(y)
    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    sd3_hopper_module().gated_res_layernorm_mod(
        x,
        y,
        _contig(gate),
        _contig(shift_mlp),
        _contig(scale_mlp),
        res_out,
        norm_out,
        float(eps),
    )
    return res_out, norm_out


def sd3_dual_gated_res_layernorm_mod(
    x: torch.Tensor,
    y1: torch.Tensor,
    gate1: torch.Tensor,
    y2: torch.Tensor,
    gate2: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = _contig(x)
    y1 = _contig(y1)
    y2 = _contig(y2)
    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    sd3_hopper_module().dual_gated_res_layernorm_mod(
        x,
        y1,
        _contig(gate1),
        y2,
        _contig(gate2),
        _contig(shift_mlp),
        _contig(scale_mlp),
        res_out,
        norm_out,
        float(eps),
    )
    return res_out, norm_out


def sd3_gated_res_add(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    x = _contig(x)
    y = _contig(y)
    out = torch.empty_like(x)
    sd3_hopper_module().gated_res_add(x, y, _contig(gate), out)
    return out


def sd3_qkv_rmsnorm_cat(
    img_qkv: torch.Tensor,
    txt_qkv: Optional[torch.Tensor],
    norm_q_w: Optional[torch.Tensor],
    norm_k_w: Optional[torch.Tensor],
    norm_add_q_w: Optional[torch.Tensor],
    norm_add_k_w: Optional[torch.Tensor],
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    img_qkv = _contig(img_qkv)
    bsz, l_img, _ = img_qkv.shape
    if txt_qkv is None:
        l_txt = 0
        txt_in = img_qkv.new_empty((bsz, 0, img_qkv.shape[-1]))
    else:
        txt_in = _contig(txt_qkv)
        l_txt = txt_in.shape[1]

    empty_w = img_qkv.new_empty((0,))
    wq = _contig(norm_q_w) if norm_q_w is not None else empty_w
    wk = _contig(norm_k_w) if norm_k_w is not None else empty_w
    waq = _contig(norm_add_q_w) if norm_add_q_w is not None else empty_w
    wak = _contig(norm_add_k_w) if norm_add_k_w is not None else empty_w

    l_tot = l_img + l_txt
    q_out = img_qkv.new_empty((bsz, l_tot, num_heads, head_dim))
    k_out = img_qkv.new_empty((bsz, l_tot, num_heads, head_dim))
    v_out = img_qkv.new_empty((bsz, l_tot, num_heads, head_dim))
    sd3_hopper_module().qkv_rmsnorm_cat(
        img_qkv,
        txt_in,
        wq,
        wk,
        waq,
        wak,
        q_out,
        k_out,
        v_out,
        int(num_heads),
        int(head_dim),
        float(eps),
    )
    return q_out, k_out, v_out
