"""Prefill DSA indexer top-k entrypoints (candidate indexer + top-k + PDL exact fallback)."""

from __future__ import annotations

from typing import Optional

import torch

from .fallback import fp4_indexer_fallback, fp8_indexer_fallback
from .fp4_indexer import fp4_indexer_candidates
from .fp8_indexer import fp8_indexer_candidates
from .topk_candidates import topk_candidates_bf16, topk_candidates_fp32
from .workspace import get_fallback_state


def fp8_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    exact_relu: bool = False,
    deterministic: bool = False,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact top-``topk`` keys per row for the FP8 indexer (``-1`` past ``ke - ks``).

    ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` as int32 ``[rows, topk]`` for ``topk`` in
    {512, 1024, 2048}. Unordered by default; ``deterministic=True`` breaks score ties by smallest
    key index and sorts each row ascending.
    """
    if out is None:
        out = torch.empty(
            (q_fp8.shape[0], topk), dtype=torch.int32, device=q_fp8.device
        )
    if q_fp8.shape[0] == 0:  # e.g. a dummy run: nothing to launch
        return out
    fb_rows = torch.empty((q_fp8.shape[0],), dtype=torch.int32, device=q_fp8.device)
    fb_state = get_fallback_state(q_fp8.device)
    cands = fp8_indexer_candidates(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        topk,
        exact_relu=exact_relu,
        fallback_rows=fb_rows,
        fallback_state=fb_state,
    )
    topk_candidates_fp32(
        cands.scores,
        cands.indices,
        cands.counts,
        cands.thresholds,
        out,
        out_offsets=out_offsets,
        deterministic=deterministic,
    )
    fp8_indexer_fallback(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        out,
        fb_rows,
        fb_state,
        out_offsets=out_offsets,
        deterministic=deterministic,
    )
    return out


def fp4_indexer_topk(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    kv_fp4: torch.Tensor,
    kv_sf: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    max_len: int = 0,
    deterministic: bool = False,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact top-``topk`` keys per row for the FP4 indexer (``-1`` past ``ke - ks``).

    ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` as int32 ``[rows, topk]`` for ``topk`` in
    {512, 1024, 2048}. Unordered by default; ``deterministic=True`` breaks score ties by smallest
    key index and sorts each row ascending.
    """
    if out is None:
        out = torch.empty((q_sf.shape[0], topk), dtype=torch.int32, device=q_fp4.device)
    if q_sf.shape[0] == 0:  # e.g. a dummy run: nothing to launch
        return out
    fb_rows = torch.empty((q_sf.shape[0],), dtype=torch.int32, device=q_fp4.device)
    fb_state = get_fallback_state(q_fp4.device)
    cands = fp4_indexer_candidates(
        q_fp4,
        q_sf,
        weights,
        kv_fp4,
        kv_sf,
        ks,
        ke,
        topk,
        max_len=max_len,
        fallback_rows=fb_rows,
        fallback_state=fb_state,
    )
    topk_candidates_bf16(
        cands.scores,
        cands.indices,
        cands.counts,
        cands.thresholds,
        out,
        out_offsets=out_offsets,
        layout=cands.layout,
        meta=cands.meta,
        deterministic=deterministic,
    )
    fp4_indexer_fallback(
        q_fp4,
        q_sf,
        weights,
        kv_fp4,
        kv_sf,
        ks,
        ke,
        out,
        fb_rows,
        fb_state,
        out_offsets=out_offsets,
        deterministic=deterministic,
    )
    return out
