"""Ascend adapters for Unlimited-OCR-2 DASH operators.

The Triton kernels and their torch fallbacks live in ``sgl-kernel-npu``; this
module keeps only SGLang-side orchestration and imports the operators lazily so
non-NPU hosts stay importable.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.unlimited_ocr_dash import route as _route


def _load_ops():
    from sgl_kernel_npu.operators.attention.unlimited_ocr_dash import (
        dash_prefill_scores,
        dash_route_entmax,
        dash_sparse_attn_decode,
        dash_sparse_attn_prefill,
    )

    return (
        dash_prefill_scores,
        dash_route_entmax,
        dash_sparse_attn_decode,
        dash_sparse_attn_prefill,
    )


def dash_sparse_attn_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output,
    local_blocks: int = 0,
    sparse_block_size: int = 32,
    cu_seqlens_q_host: list[int] | None = None,
    prefix_lens_host: list[int] | None = None,
) -> None:
    _, _, _, prefill = _load_ops()
    return prefill(
        q,
        k_cache,
        v_cache,
        topk_idx,
        blk_bias,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        max_query_len,
        num_kv_heads,
        sm_scale,
        output,
        local_blocks,
        sparse_block_size,
        cu_seqlens_q_host=cu_seqlens_q_host,
        prefix_lens_host=prefix_lens_host,
    )


def dash_sparse_attn_decode(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads: int,
    sm_scale: float,
    output,
    decode_query_len: int,
    local_blocks: int = 0,
    sparse_block_size: int = 32,
    real_topk: int | None = None,
) -> None:
    _, _, decode, _ = _load_ops()
    return decode(
        q,
        k_cache,
        v_cache,
        topk_idx,
        blk_bias,
        block_table,
        seq_lens,
        num_kv_heads,
        sm_scale,
        output,
        decode_query_len,
        local_blocks,
        sparse_block_size,
        real_topk=real_topk,
    )


def prefill_score_geometry(
    *,
    row2req: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    context_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    W: int,
    block_size: int,
    local_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row ``(req, keep)`` geometry for the official torch score path."""
    from sgl_kernel_npu.operators.attention.unlimited_ocr_dash import (
        dash_prefill_score_geometry,
    )

    return dash_prefill_score_geometry(
        row2req=row2req,
        cu_seqlens_q=cu_seqlens_q,
        context_lens=context_lens,
        seq_lens=seq_lens,
        W=W,
        block_size=block_size,
        local_blocks=local_blocks,
    )


@torch.no_grad()
def route_prefill(
    *,
    idx_q,
    k_bar,
    block_table,
    seq_lens,
    cu_seqlens_q,
    context_lens,
    row2req,
    image_allow,
    out_idx,
    out_bias,
    max_block: int,
    block_size: int,
    local_blocks: int,
    idx_scale: float,
    prior_floor: float,
    sigma: float,
    topm: int,
    budget: int | None = None,
    q_chunk: int = 2048,
    out_slots: int | None = None,
    score_buf: torch.Tensor | None = None,
    cu_seqlens_q_host: list[int] | None = None,
    context_lens_host: list[int] | None = None,
    seq_lens_host: list[int] | None = None,
    score_geom: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """NPU prefill routing: torch score matmuls plus the DASH entmax route."""
    import triton

    prefill_scores, route_entmax, _, _ = _load_ops()
    total_q = int(idx_q.shape[0])
    W = min(int(max_block), int(block_table.shape[1]))
    M = _route._check_out_slots(out_slots, topm, out_idx)
    QC = max(1, min(int(q_chunk), total_q))

    if score_buf is not None:
        assert score_buf.dtype == torch.float32
        sc = score_buf
    else:
        sc = torch.empty(QC, W, dtype=torch.float32, device=idx_q.device)

    has_img = image_allow is not None
    img_all = image_allow.contiguous() if has_img else None
    budget_c = max(1, min(int(budget or M), M))
    if cu_seqlens_q_host is None:
        cu_seqlens_q_host = cu_seqlens_q.tolist()
    if context_lens_host is None:
        context_lens_host = context_lens.tolist()
    if seq_lens_host is None:
        seq_lens_host = seq_lens.tolist()
    if score_geom is None:
        score_geom = prefill_score_geometry(
            row2req=row2req,
            cu_seqlens_q=cu_seqlens_q,
            context_lens=context_lens,
            seq_lens=seq_lens,
            W=W,
            block_size=block_size,
            local_blocks=local_blocks,
        )
    off = 0
    for off in range(0, total_q, QC):
        n = min(QC, total_q - off)
        sc_v = sc[:n]
        img = img_all[off : off + n] if has_img else sc_v
        prefill_scores(
            idx_q=idx_q,
            k_bar=k_bar,
            block_table=block_table,
            req=score_geom[0],
            keep=score_geom[1],
            out=sc_v,
            off=off,
            n=n,
            W=W,
            inv_sqrt_d=1.0 / (idx_q.shape[-1] ** 0.5),
            cu_seqlens_q_host=cu_seqlens_q_host,
            context_lens_host=context_lens_host,
            seq_lens_host=seq_lens_host,
            block_size=block_size,
            local_blocks=local_blocks,
        )
        route_entmax(
            rows=n,
            scores=sc_v,
            img=img,
            has_img=has_img,
            base=sc_v,
            out_idx=out_idx[off : off + n],
            out_bias=out_bias[off : off + n],
            W=W,
            idx_scale=idx_scale,
            prior_floor=prior_floor,
            sigma=sigma,
            budget=budget_c,
            M=M,
            block_w=triton.next_power_of_2(W),
            has_win=False,
            rel=False,
        )
    return M, sc[: min(QC, total_q - off)], off


@torch.no_grad()
def route_decode(
    *,
    idx_q,
    k_bar,
    block_table,
    seq_lens,
    image_allow,
    out_idx,
    out_bias,
    max_block: int,
    block_size: int,
    local_blocks: int,
    decode_query_len: int,
    idx_scale: float,
    prior_floor: float,
    sigma: float,
    topm: int,
    score_buf=None,
    budget: int | None = None,
    out_slots: int | None = None,
    entmax_base=None,
    entmax_fit=None,
    entmax_width: int = 0,
    score_buf_win=None,
    bounds=None,
) -> int:
    """NPU decode routing: full-width score scan plus DASH entmax selection."""
    import triton

    _, route_entmax, _, _ = _load_ops()
    M = _route._check_out_slots(out_slots, topm, out_idx)
    dql = max(1, int(decode_query_len))
    nd = int(idx_q.shape[0])
    W = min(int(max_block), int(block_table.shape[1]))
    if score_buf is not None and score_buf.shape[0] >= nd and score_buf.shape[1] >= W:
        sc = score_buf[:nd, :W]
    else:
        sc = torch.empty(nd, W, dtype=torch.float32, device=idx_q.device)
    has_img = image_allow is not None
    img = image_allow.contiguous() if has_img else sc
    _route._launch_decode_scores(
        idx_q=idx_q,
        k_bar=k_bar,
        block_table=block_table,
        seq_lens=seq_lens,
        out=sc,
        lo=sc,
        fit=sc,
        W=W,
        width=W,
        block_size=block_size,
        local_blocks=local_blocks,
        dql=dql,
        rel=False,
        fit_sel=0,
    )
    route_entmax(
        rows=nd,
        scores=sc,
        img=img,
        has_img=has_img,
        base=sc,
        out_idx=out_idx,
        out_bias=out_bias,
        W=W,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=max(1, min(int(budget or M), M)),
        M=M,
        block_w=triton.next_power_of_2(W),
        has_win=False,
        rel=False,
    )
    return M
