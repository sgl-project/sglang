"""Fused biased sigmoid top-k routing, padded-row masking, and MegaMoE UE8M0 group-32 quantization.

Matches ``moe_fused_gate(aot_gate_numerics=True) -> mask_topk_ids -> mega_moe_pre_dispatch``
bit-for-bit for 256 experts, top-8, single group, FP32 bias, FP32/BF16 scores, and contiguous
BF16 activations with width divisible by 256 in ``[1024, 8192]``.
"""

from __future__ import annotations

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
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError("sigmoid_topk_mega_pre_dispatch requires CUDA SM90+")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sigmoid_topk_mega_pre_dispatch",
        *args,
        cuda_files=["moe/sigmoid_topk_mega_pre_dispatch.cuh"],
        cuda_wrappers=[("run", f"SigmoidTopkMegaPreDispatchKernel<{args}>::run")],
    )


@cache_once
def available() -> bool:
    if not current_arch().is_sm_at_least(9):
        return False
    _jit_module()
    return True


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
        and scores.is_cuda
        and current_arch().is_sm_at_least(9)
        and scores.ndim == 2
        and scores.shape[1] == _NUM_EXPERTS
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.stride(1) == 1
        and bias.device == scores.device
        and bias.dtype == torch.float32
        and bias.shape == (_NUM_EXPERTS,)
        and bias.stride(0) == 1
        and x.device == scores.device
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] == scores.shape[0]
        and x.is_contiguous()
        and H % 256 == 0
        and 1024 <= H <= 8192
        and (
            num_token_non_padded is None
            or (
                num_token_non_padded.device == scores.device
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
    """Populate MegaMoE routing and activation buffers in a single launch.

    When ``skip_quant=True``, ``buf_x``/``buf_x_sf``/``shared_x_sf`` are assumed
    already populated by a preceding fused RMSNorm."""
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
