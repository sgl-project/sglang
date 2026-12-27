"""Fused MegaMoE front for single-group biased sigmoid routing.

One launch replaces three kernels between the router GEMM and the fp8xfp8
DeepGEMM MegaMoE: the Triton router (moe_fused_gate with aot_gate_numerics),
the padded-row id mask (mask_topk_ids) and mega_moe_pre_dispatch (UE8M0
group-32 fp8 quant into the MegaMoE buffer, top-k copy, routed scale, (-1, 0)
fill of the unused buffer rows). Every buffer byte it writes is bit-identical
to that chain. Wired into serving by sglang.srt.layers.moe.mega_moe wherever
it covers the routing.

Coverage: CUDA; 256 experts, top-8, one group, fp32 bias, fp32/bf16 scores,
contiguous bf16 activations whose width is a multiple of 256 in [1024, 8192],
and optional shared-expert scales. Today that is GLM-5 on MegaMoE.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_NUM_EXPERTS = 256
_TOPK = 8


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sigmoid_topk_mega_pre_dispatch",
        *args,
        cuda_files=["moe/sigmoid_topk_mega_pre_dispatch.cuh"],
        cuda_wrappers=[("run", f"SigmoidTopkMegaPreDispatchKernel<{args}>::run")],
    )


@cache_once
def available() -> bool:
    try:
        _jit_module()
        return True
    except Exception as e:  # pragma: no cover - toolchain dependent
        logging.getLogger(__name__).warning(
            f"Failed to load the JIT sigmoid top-k + MegaMoE pre-dispatch kernel: {e}"
        )
        return False


def covered(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    x: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    H = x.shape[-1]
    return (
        topk == _TOPK
        and current_arch().cuda is not None
        and scores.is_cuda
        and scores.ndim == 2
        and scores.shape[1] == _NUM_EXPERTS
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.stride(1) == 1
        and bias.dtype == torch.float32
        and bias.shape == (_NUM_EXPERTS,)
        and bias.stride(0) == 1
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] == scores.shape[0]
        and x.is_contiguous()
        and H % 256 == 0
        and 1024 <= H <= 8192
        and (
            num_token_non_padded is None
            or (
                num_token_non_padded.is_cuda
                and num_token_non_padded.dtype == torch.int32
                and num_token_non_padded.numel() == 1
            )
        )
    )


def sigmoid_topk_mega_pre_dispatch(
    scores: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    topk_weight_scale: float,
    num_token_non_padded: Optional[torch.Tensor] = None,
    shared_x_sf: Optional[torch.Tensor] = None,
    shared_block_m: int = 0,
    skip_quant: bool = False,
) -> None:
    """Writes what moe_fused_gate(scores, bias, 8, aot_gate_numerics=True,
    renormalize, routed_scaling_factor, apply_scale) -> mask_topk_ids(ids,
    num_token_non_padded) -> mega_moe_pre_dispatch(x, ids, weights, buf_*,
    quant_group_size=32, shared_x_sf=shared_x_sf, shared_block_m=shared_block_m,
    topk_weight_scale=topk_weight_scale) writes. When ``skip_quant=True``, skips
    the quantize CTAs because ``buf_x``/``buf_x_sf``/``shared_x_sf`` were
    already populated by a fused preceding RMSNorm."""
    _jit_module().run(
        scores,
        bias,
        x,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        num_token_non_padded,
        shared_x_sf,
        int(shared_block_m),
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_scale),
        float(topk_weight_scale),
        bool(skip_quant),
    )
