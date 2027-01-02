"""Sparse MQA prefill over BF16 cache rows on gfx950: same contract as
`triton_sparse_mqa_fwd` for 16 or 32 heads and top-2048."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(num_heads: int) -> Module:
    args = make_cpp_args(num_heads)
    return load_jit(
        "sparse_mqa_prefill_gfx950",
        *args,
        cuda_files=["attention/sparse_mqa_prefill_gfx950.cuh"],
        cuda_wrappers=[("run", f"SparseMqaPrefillGfx950Kernel<{args}>::run")],
    )


def sparse_mqa_prefill_gfx950(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    sm_scale: float,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    """Fills out [rows, heads, 256] and the natural-log max_logits and lse [rows, heads]."""
    _jit_module(q.shape[1]).run(
        q, kv, indices, topk_length, out, max_logits, lse, float(sm_scale)
    )
