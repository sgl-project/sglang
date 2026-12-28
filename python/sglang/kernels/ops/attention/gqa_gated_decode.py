# SPDX-License-Identifier: Apache-2.0
"""Single-token gated GQA decode with 256-wide heads over a static KV cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_DIM = 256
# Four key heads times 32 splits give 128 blocks, one per SM on the 132 SMs of an H100 SXM or H200. The merge kernel
# holds one split per lane of a warp.
_SPLITS = 32
_WARPS = 8


@cache_once
def _jit_gqa_gated_decode_module(group: int) -> Module:
    args = make_cpp_args(group, _SPLITS, _WARPS, is_arch_support_pdl())
    return load_jit(
        "gqa_gated_decode",
        *args,
        cuda_files=["attention/gqa_gated_decode.cuh"],
        cuda_wrappers=[("run", f"GqaGatedDecodeKernel<{args}>::run")],
    )


def gqa_gated_decode(
    proj: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Writes row slot of k_cache and v_cache [1, KV, L, 256] and returns gated attention [1, H * 256] in BF16.

    proj is BF16 [(q, gate) per head, k, v]. The norms scale by (1 + weight). Heads per key head must be 1, 2 or 4.
    """
    kv_heads = k_cache.shape[1]
    heads = proj.shape[1] // (2 * _DIM) - kv_heads
    partial = torch.empty(
        (heads, _SPLITS, _DIM), dtype=torch.float32, device=proj.device
    )
    weight = torch.empty((heads, _SPLITS, 2), dtype=torch.float32, device=proj.device)
    out = torch.empty((1, heads * _DIM), dtype=proj.dtype, device=proj.device)
    _jit_gqa_gated_decode_module(heads // kv_heads).run(
        proj,
        q_norm,
        k_norm,
        cos,
        sin,
        k_cache,
        v_cache,
        slot,
        partial,
        weight,
        out,
        eps,
    )
    return out
