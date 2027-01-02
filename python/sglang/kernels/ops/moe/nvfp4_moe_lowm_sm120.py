# SPDX-License-Identifier: Apache-2.0
"""SM120 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 2048
INTER = 512
TOP_K = 8
MAX_TOKENS = 8
_MAX_ROUTES = MAX_TOKENS * TOP_K


@cache_once
def _module() -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("nvfp4_moe_lowm_sm120 requires CUDA SM120")
    return load_jit(
        "nvfp4_moe_lowm_sm120",
        cuda_files=["moe/nvfp4_moe_lowm_sm120.cuh"],
        cuda_wrappers=[("run", "sglang::nvfp4_moe_lowm::run")],
    )


def nvfp4_moe_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert sum [M, 2048] BF16 for M <= 8 tokens: top-8 ids int32 and
    fp32 weights, Marlin NVFP4 weights/scales and bf16 processed global scales."""
    module = _module()
    act = torch.empty((_MAX_ROUTES, INTER), dtype=torch.bfloat16, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty_like(x)
    module.run(
        x,
        topk_ids,
        topk_weights,
        w13,
        s13,
        g13,
        w2,
        s2,
        g2,
        act,
        routed,
        out,
    )
    return out
