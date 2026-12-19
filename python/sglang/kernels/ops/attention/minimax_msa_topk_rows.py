"""Top-16 page selection of the MiniMax-M3 decode indexer in attention order.

The MSA-v1 decode indexer scores pages as ``[head, query, page]`` and its own
top-k stores the ids as ``[head, query, 16]``; the Q8KV4 attention kernel reads
``[query, head, 16]``, which costs a strided copy per layer. This is the same
selection (ported, same ids in the same slots) storing straight into the
attention's order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOPK = 16
MAX_PAGES = 16384


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "minimax_msa_topk_rows",
        cuda_files=["minimax/msa_topk_rows.cuh"],
        cuda_wrappers=[("run", "msa_topk_rows")],
    )


def precompile() -> None:
    _jit_module()


def msa_topk_rows(
    scores: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``scores`` [heads, queries, pages] f32, ``lengths`` [heads * queries]
    int32 (valid pages of each score row, forced tail included), ``out``
    [queries, heads, 16] int32: for every score row the 15 best earlier pages
    and the forced last page, as the MSA-v1 top-k orders them."""
    _jit_module().run(scores, lengths, out)
    return out
