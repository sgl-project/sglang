# SPDX-License-Identifier: Apache-2.0
"""SM120 sparse GQA prefill for 16 query heads, 2 KV heads, and head_dim 256."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Measured on SM120: 16 single-warp CTAs per SM, L1-cached K/V gather, 2 KB smem/warp.
_MIN_BLOCKS = 16
_AHEAD = 0
_CACHE_L1 = True
_WARPS = 1


@cache_once
def _jit_sparse_gqa_prefill_sm120_module() -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("sparse_gqa_prefill_sm120 requires CUDA SM120")
    l1 = "true" if _CACHE_L1 else "false"
    return load_jit(
        "sparse_gqa_prefill_sm120",
        f"{_MIN_BLOCKS}_{_AHEAD}_{l1}_{_WARPS}",
        cuda_files=["attention/sparse_gqa_prefill_sm120.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sparse_gqa_prefill_sm120::run<{_MIN_BLOCKS}, {_AHEAD}, {l1}, {_WARPS}>",
            )
        ],
    )


def sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bit-identical SM120 drop-in for ``sparse_gqa_fwd_interface_triton`` on fresh prefills."""
    module = _jit_sparse_gqa_prefill_sm120_module()
    out = torch.empty_like(q)
    module.run(q, k, v, out, indices, cu_seqlens, scale, max_seqlen_k)
    return out
