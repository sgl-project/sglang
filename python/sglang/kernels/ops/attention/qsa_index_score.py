"""QSA (Qwen4-Exp) index scoring over the FP8 E4M3 compressed-key cache."""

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


@cache_once
def _jit_qsa_index_score_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "qsa_index_score",
        *args,
        cuda_files=["attention/qsa_index_score.cuh"],
        cuda_wrappers=[("decode", f"QsaIndexScoreDecode<{args}>::run")],
    )


def qsa_index_score_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    lens: torch.Tensor,
    logits: torch.Tensor,
    scale: float,
    *,
    group_rows: int = 1,
    min_scored_len: int = 0,
) -> None:
    """Scores the first 4 heads of fp8 ``q`` [rows, heads, 128] against 16-key fp8 pages
    into ``logits[row, :lens[row]]`` for rows longer than ``min_scored_len``, bit for
    bit as TileLang; a request's ``group_rows`` (1-4) rows read its last row's pages."""
    _jit_qsa_index_score_module().decode(
        q.view(torch.uint8),
        k_cache.view(torch.uint8).view(k_cache.shape[0], -1),
        page_table,
        lens,
        logits,
        float(scale),
        group_rows,
        min_scored_len,
    )
