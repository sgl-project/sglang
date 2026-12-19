import functools
import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _physical_token_ids(vals, v2p, num_v_pages, PAGE_SIZE: tl.constexpr):
    """``v2p[t // PAGE_SIZE] * PAGE_SIZE + t % PAGE_SIZE`` for virtual token ids
    ``t``; a negative id, a page past the table and an unmapped (-1) page all
    resolve to 0, the padding sink."""
    vals = vals.to(tl.int64)
    page = vals // PAGE_SIZE
    keep = (vals >= 0) & (page < num_v_pages)
    phys = tl.load(v2p + tl.where(keep, page, 0)).to(tl.int64)
    ids = tl.maximum(phys * PAGE_SIZE + vals % PAGE_SIZE, 0)
    return tl.where(keep, ids, 0).to(tl.int32)


def _v2p_args(v2p: Optional[torch.Tensor], dummy: torch.Tensor):
    if v2p is None:
        return dummy, 0, False
    assert v2p.is_cuda and v2p.dtype == torch.int64 and v2p.dim() == 1
    return v2p, v2p.shape[0], True


@triton.jit(
    do_not_specialize=[
        "page_table_stride_0",
        "real_page_table_stride_0",
        "max_len",
        "max_splits",
        "bs",
    ]
)
def _fused_dsa_decode_metadata_kernel(
    seq_lens,
    req_pool_indices,
    req_to_token,
    cache_seqlens,
    cu_seqlens_k,
    page_table_1,
    dsa_cache_seqlens,
    dsa_cu_seqlens_k,
    real_page_table,
    v2p,
    num_v_pages,
    seq_lens_stride: tl.constexpr,
    req_pool_indices_stride: tl.constexpr,
    req_to_token_stride_0: tl.constexpr,
    req_to_token_stride_1: tl.constexpr,
    page_table_stride_0,
    page_table_stride_1: tl.constexpr,
    real_page_table_stride_0,
    real_page_table_stride_1: tl.constexpr,
    bs,
    max_len,
    max_splits,
    dsa_index_topk: tl.constexpr,
    physical_page_size: tl.constexpr,
    HAS_REAL_PAGE_TABLE: tl.constexpr,
    HAS_PAGE_TABLE_1: tl.constexpr,
    HAS_V2P: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid == 0:
        offs_b = tl.arange(0, BLOCK_BS)
        mask_b = offs_b < bs
        seq = tl.load(seq_lens + offs_b * seq_lens_stride, mask=mask_b, other=0)
        seq_i32 = seq.to(tl.int32)
        dsa_seq = tl.minimum(seq_i32, dsa_index_topk)

        cu = tl.cumsum(seq_i32, 0)
        dsa_cu = tl.cumsum(dsa_seq, 0)

        tl.store(cache_seqlens + offs_b, seq_i32, mask=mask_b)
        tl.store(cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(cu_seqlens_k + 1 + offs_b, cu, mask=mask_b)
        tl.store(dsa_cache_seqlens + offs_b, dsa_seq, mask=mask_b)
        tl.store(dsa_cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(dsa_cu_seqlens_k + 1 + offs_b, dsa_cu, mask=mask_b)
        return

    # At most max_splits programs per row; each walks its row's live column blocks
    # with a stride of the row's program count, writing the cells its block would.
    num_col_blocks = tl.minimum(tl.cdiv(max_len, BLOCK_N), max_splits)
    page_pid = pid - 1
    row = page_pid // num_col_blocks
    col_block = page_pid - row * num_col_blocks

    req_idx = tl.load(
        req_pool_indices + row * req_pool_indices_stride,
        mask=row < bs,
        other=0,
    )
    # Column blocks starting past the request's kv length are skipped: no consumer
    # reads there (attention and the indexer both stay within cache_seqlens).
    kv_len = tl.load(
        seq_lens + row * seq_lens_stride,
        mask=row < bs,
        other=0,
    ).to(tl.int32)
    for start in range(
        col_block * BLOCK_N, tl.minimum(kv_len, max_len), num_col_blocks * BLOCK_N
    ):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask = (row < bs) & (offs_n < max_len)
        vals = tl.load(
            req_to_token
            + req_idx * req_to_token_stride_0
            + offs_n * req_to_token_stride_1,
            mask=mask,
            other=0,
        ).to(tl.int32)
        if HAS_V2P:
            vals = _physical_token_ids(vals, v2p, num_v_pages, physical_page_size)
        # Write the wide page_size=1 table only when the caller provides it; the
        # fused decode CUDA graph drops it and consumes real_page_table alone.
        if HAS_PAGE_TABLE_1:
            tl.store(
                page_table_1
                + row.to(tl.int64) * page_table_stride_0
                + offs_n * page_table_stride_1,
                vals,
                mask=mask,
            )

        if HAS_REAL_PAGE_TABLE:
            real_mask = mask & ((offs_n % physical_page_size) == 0)
            real_cols = offs_n // physical_page_size
            tl.store(
                real_page_table
                + row.to(tl.int64) * real_page_table_stride_0
                + real_cols * real_page_table_stride_1,
                vals // physical_page_size,
                mask=real_mask,
            )


# Warps per program of the decode and draft-extend metadata kernels (Triton's
# default, passed explicitly because _resident_programs counts with it).
_NUM_WARPS = 4
# What one program's step over a 128-column block costs, in launches of extra
# programs that exit at once: on GB300 a step takes about 0.17 us and a program
# about 0.5 ns (decode) to 1.3 ns (draft extend).
_BLOCK_STEP_COST = 128


@functools.lru_cache(maxsize=None)
def _resident_programs(device_index: int) -> int:
    """Upper bound on the metadata programs the device runs at once: its SM count
    times the programs one SM holds under its thread limit (16 on a GB300, so 2432
    on its 152 SMs). Register use can lower the real count, which only makes the
    fill wave of _bounded_splits last longer."""
    props = torch.cuda.get_device_properties(device_index)
    warp_size = getattr(props, "warp_size", 64 if torch.version.hip else 32)
    per_sm = props.max_threads_per_multi_processor // (_NUM_WARPS * warp_size)
    return props.multi_processor_count * max(1, per_sm)


def _bounded_splits(rows: int, num_col_blocks: int, device: torch.device) -> int:
    """Programs per request row of a bounded metadata grid. Each program walks its
    row's live column blocks with a stride of this count. The host cannot see the
    live lengths, so the count weighs the cases it cannot tell apart:

    - Fill: with few rows, one wave of resident programs, so even a single long row
      spreads over every SM. More programs only add launch and scheduling work,
      since those past a row's live length exit at once.
    - Balance: with many rows, ``p`` programs per row leave one long row a tail of
      ``num_col_blocks / p`` block steps, and cost ``rows * p`` launches when every
      row is short. The two costs meet at
      ``p = sqrt(_BLOCK_STEP_COST * num_col_blocks / rows)``, which minimizes the
      worse of the two.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    fill = triton.cdiv(_resident_programs(index), rows)
    balance = math.isqrt(_BLOCK_STEP_COST * num_col_blocks // rows)
    return max(1, min(num_col_blocks, max(fill, balance)))


def fused_dsa_decode_metadata(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    bs: int,
    max_len: int,
    dsa_index_topk: int,
    physical_page_size: int,
    v2p: Optional[torch.Tensor] = None,
) -> None:
    """Fill decode-graph DSA metadata (seqlens + page tables) from req_to_token.

    ``page_table_1`` (the wide page_size=1 table) is optional: pass ``None`` to
    skip materializing it and write only the compact ``real_page_table``
    (page_size=``physical_page_size``). This is used by the fused decode CUDA graph,
    where the wide table is never read (attention uses topk_indices, the indexer
    uses real_page_table); ``physical_page_size`` must be >1 in that case. When a
    tensor is passed, behavior is unchanged (both tables are written).

    ``v2p``: optional virtual->physical page table at ``physical_page_size``;
    when given, both tables carry physical ids (`_physical_token_ids`).

    Contract: each page-table row is written only over its live prefix
    ([:cache_seqlens]); the tail keeps stale values across CUDA-graph replays, so
    consumers must bound reads by cache_seqlens.
    """
    assert seq_lens.is_cuda
    assert req_pool_indices.is_cuda
    assert req_to_token.is_cuda
    assert cache_seqlens.is_cuda
    assert cu_seqlens_k.is_cuda
    assert dsa_cache_seqlens.is_cuda
    assert dsa_cu_seqlens_k.is_cuda

    if bs == 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return

    has_real_page_table = physical_page_size > 1
    if has_real_page_table:
        assert real_page_table is not None
        assert real_page_table.is_cuda
    else:
        # page_size==1: real IS page_table_1, so page_table_1 must be present.
        assert page_table_1 is not None
        real_page_table = page_table_1

    # page_table_1 (the wide page_size=1 table) may be dropped for the fused
    # decode CUDA graph; the kernel then writes only real_page_table.
    has_page_table_1 = page_table_1 is not None
    if not has_page_table_1:
        assert has_real_page_table
        page_table_1 = real_page_table  # dummy pointer for stride args
    else:
        assert page_table_1.is_cuda

    v2p, num_v_pages, has_v2p = _v2p_args(v2p, req_to_token)

    block_bs = triton.next_power_of_2(bs)
    block_n = 128
    num_col_blocks = triton.cdiv(max_len, block_n)
    max_splits = _bounded_splits(bs, num_col_blocks, seq_lens.device)
    grid = (1 + bs * min(num_col_blocks, max_splits),)

    _fused_dsa_decode_metadata_kernel[grid](
        seq_lens,
        req_pool_indices,
        req_to_token,
        cache_seqlens,
        cu_seqlens_k,
        page_table_1,
        dsa_cache_seqlens,
        dsa_cu_seqlens_k,
        real_page_table,
        v2p,
        num_v_pages,
        seq_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        page_table_1.stride(0),
        page_table_1.stride(1),
        real_page_table.stride(0) if has_real_page_table else 0,
        real_page_table.stride(1) if has_real_page_table else 0,
        bs,
        max_len,
        max_splits,
        dsa_index_topk,
        physical_page_size,
        has_real_page_table,
        has_page_table_1,
        has_v2p,
        BLOCK_BS=block_bs,
        BLOCK_N=block_n,
        num_warps=_NUM_WARPS,
    )


@triton.jit(
    do_not_specialize=[
        "page_table_stride_0",
        "real_page_table_stride_0",
        "max_seqlen_k",
        "bs",
    ]
)
def _fused_dsa_target_verify_metadata_kernel(
    seq_lens,
    req_pool_indices,
    req_to_token,
    cache_seqlens,
    cu_seqlens_k,
    page_table_1,
    seqlens_expanded,
    dsa_cache_seqlens,
    dsa_cu_seqlens_k,
    real_page_table,
    paged_mqa_ctx_lens_2d,
    v2p,
    num_v_pages,
    seq_lens_stride: tl.constexpr,
    req_pool_indices_stride: tl.constexpr,
    req_to_token_stride_0: tl.constexpr,
    req_to_token_stride_1: tl.constexpr,
    page_table_stride_0,
    page_table_stride_1: tl.constexpr,
    real_page_table_stride_0,
    real_page_table_stride_1: tl.constexpr,
    paged_mqa_ctx_lens_stride_0: tl.constexpr,
    paged_mqa_ctx_lens_stride_1: tl.constexpr,
    bs,
    max_seqlen_k,
    max_splits,
    dsa_index_topk: tl.constexpr,
    physical_page_size: tl.constexpr,
    next_n: tl.constexpr,
    HAS_REAL_PAGE_TABLE: tl.constexpr,
    HAS_PAGED_MQA_CTX_LENS: tl.constexpr,
    HAS_PAGE_TABLE_1: tl.constexpr,
    HAS_V2P: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_EXPANDED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    expanded_size = bs * next_n

    if pid == 0:
        offs_b = tl.arange(0, BLOCK_BS)
        mask_b = offs_b < bs
        seq = tl.load(seq_lens + offs_b * seq_lens_stride, mask=mask_b, other=0)
        cache_seq = seq.to(tl.int32) + next_n
        cu = tl.cumsum(cache_seq, 0)

        tl.store(cache_seqlens + offs_b, cache_seq, mask=mask_b)
        tl.store(cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(cu_seqlens_k + 1 + offs_b, cu, mask=mask_b)

        offs_e = tl.arange(0, BLOCK_EXPANDED)
        mask_e = offs_e < expanded_size
        req_row = offs_e // next_n
        draft_off = offs_e - req_row * next_n
        base_seq = tl.load(
            seq_lens + req_row * seq_lens_stride,
            mask=mask_e,
            other=0,
        ).to(tl.int32)
        expanded_seq = base_seq + draft_off + 1
        expanded_seq = tl.where(mask_e, expanded_seq, 0)
        dsa_seq = tl.minimum(expanded_seq, dsa_index_topk)
        dsa_cu = tl.cumsum(dsa_seq, 0)

        tl.store(seqlens_expanded + offs_e, expanded_seq, mask=mask_e)
        tl.store(dsa_cache_seqlens + offs_e, dsa_seq, mask=mask_e)
        tl.store(dsa_cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(dsa_cu_seqlens_k + 1 + offs_e, dsa_cu, mask=mask_e)

        if HAS_PAGED_MQA_CTX_LENS:
            tl.store(
                paged_mqa_ctx_lens_2d
                + req_row * paged_mqa_ctx_lens_stride_0
                + draft_off * paged_mqa_ctx_lens_stride_1,
                base_seq + next_n,
                mask=mask_e,
            )
        return

    # A bounded number of programs per row walks only its live KV prefix.
    # Launching one program per max-context block otherwise costs millions of
    # empty CTAs for short requests in a long-context server. max_splits grows
    # when there are few rows, so a small batch of long requests keeps the grid busy.
    num_col_blocks = tl.minimum(tl.cdiv(max_seqlen_k, BLOCK_N), max_splits)
    page_pid = pid - 1
    out_row = page_pid // num_col_blocks
    col_block = page_pid - out_row * num_col_blocks
    req_row = out_row // next_n
    req_idx = tl.load(
        req_pool_indices + req_row * req_pool_indices_stride,
        mask=out_row < expanded_size,
        other=0,
    )
    # Skip column blocks past the request's kv length (seq_len + next_n): no
    # consumer reads there (attention and the indexer stay within cache_seqlens).
    # Loaded after req_idx so the two scalar loads pipeline (no added latency
    # when live).
    kv_len = (
        tl.load(
            seq_lens + req_row * seq_lens_stride,
            mask=out_row < expanded_size,
            other=0,
        ).to(tl.int32)
        + next_n
    )
    for start in range(
        col_block * BLOCK_N, tl.minimum(kv_len, max_seqlen_k), num_col_blocks * BLOCK_N
    ):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask = (out_row < expanded_size) & (offs_n < max_seqlen_k)
        vals = tl.load(
            req_to_token
            + req_idx * req_to_token_stride_0
            + offs_n * req_to_token_stride_1,
            mask=mask,
            other=0,
        ).to(tl.int32)
        if HAS_V2P:
            vals = _physical_token_ids(vals, v2p, num_v_pages, physical_page_size)
        if HAS_PAGE_TABLE_1:
            tl.store(
                page_table_1
                + out_row.to(tl.int64) * page_table_stride_0
                + offs_n * page_table_stride_1,
                vals,
                mask=mask,
            )

        if HAS_REAL_PAGE_TABLE:
            real_mask = mask & ((offs_n % physical_page_size) == 0)
            real_cols = offs_n // physical_page_size
            tl.store(
                real_page_table
                + out_row.to(tl.int64) * real_page_table_stride_0
                + real_cols * real_page_table_stride_1,
                vals // physical_page_size,
                mask=real_mask,
            )


def fused_dsa_target_verify_metadata(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    bs: int,
    max_seqlen_k: int,
    dsa_index_topk: int,
    physical_page_size: int,
    next_n: int,
    paged_mqa_ctx_lens_2d: torch.Tensor = None,
    v2p: Optional[torch.Tensor] = None,
) -> None:
    assert seq_lens.is_cuda
    assert req_pool_indices.is_cuda
    assert req_to_token.is_cuda
    assert cache_seqlens.is_cuda
    assert cu_seqlens_k.is_cuda
    assert seqlens_expanded.is_cuda
    assert dsa_cache_seqlens.is_cuda
    assert dsa_cu_seqlens_k.is_cuda

    if bs == 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    assert next_n > 0

    has_real_page_table = physical_page_size > 1
    if has_real_page_table:
        assert real_page_table is not None
        assert real_page_table.is_cuda
    else:
        assert page_table_1 is not None
        real_page_table = page_table_1

    # page_table_1 (the wide page_size=1 table) may be dropped for the fused
    # decode CUDA graph; the kernel then writes only real_page_table.
    has_page_table_1 = page_table_1 is not None
    if not has_page_table_1:
        assert has_real_page_table
        page_table_1 = real_page_table  # dummy pointer for stride args
    else:
        assert page_table_1.is_cuda

    has_paged_mqa_ctx_lens = paged_mqa_ctx_lens_2d is not None
    if has_paged_mqa_ctx_lens:
        assert paged_mqa_ctx_lens_2d.is_cuda
        assert paged_mqa_ctx_lens_2d.dtype == torch.int32
        assert paged_mqa_ctx_lens_2d.dim() == 2
        assert paged_mqa_ctx_lens_2d.size(0) == bs
        assert paged_mqa_ctx_lens_2d.size(1) == next_n
    else:
        paged_mqa_ctx_lens_2d = page_table_1
    v2p, num_v_pages, has_v2p = _v2p_args(v2p, req_to_token)

    expanded_size = bs * next_n
    block_bs = triton.next_power_of_2(bs)
    block_expanded = triton.next_power_of_2(expanded_size)
    block_n = 512
    # At least 16 programs per row; with few rows, spread about 8192 programs.
    max_splits = max(16, triton.cdiv(8192, expanded_size))
    num_col_blocks = min(triton.cdiv(max_seqlen_k, block_n), max_splits)
    grid = (1 + expanded_size * num_col_blocks,)

    _fused_dsa_target_verify_metadata_kernel[grid](
        seq_lens,
        req_pool_indices,
        req_to_token,
        cache_seqlens,
        cu_seqlens_k,
        page_table_1,
        seqlens_expanded,
        dsa_cache_seqlens,
        dsa_cu_seqlens_k,
        real_page_table,
        paged_mqa_ctx_lens_2d,
        v2p,
        num_v_pages,
        seq_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        page_table_1.stride(0),
        page_table_1.stride(1),
        real_page_table.stride(0) if has_real_page_table else 0,
        real_page_table.stride(1) if has_real_page_table else 0,
        paged_mqa_ctx_lens_2d.stride(0) if has_paged_mqa_ctx_lens else 0,
        paged_mqa_ctx_lens_2d.stride(1) if has_paged_mqa_ctx_lens else 0,
        bs,
        max_seqlen_k,
        max_splits,
        dsa_index_topk,
        physical_page_size,
        next_n,
        has_real_page_table,
        has_paged_mqa_ctx_lens,
        has_page_table_1,
        has_v2p,
        BLOCK_BS=block_bs,
        BLOCK_EXPANDED=block_expanded,
        BLOCK_N=block_n,
    )


@triton.jit(
    do_not_specialize=[
        "page_table_stride_0",
        "real_page_table_stride_0",
        "total_len",
        "max_seqlen_k",
        "max_splits",
        "bs",
    ]
)
def _fused_dsa_draft_extend_metadata_kernel(
    seq_lens,
    extend_seq_lens,
    req_pool_indices,
    req_to_token,
    cache_seqlens,
    cu_seqlens_k,
    page_table_1,
    seqlens_expanded,
    dsa_cache_seqlens,
    dsa_cu_seqlens_k,
    real_page_table,
    v2p,
    num_v_pages,
    seq_lens_stride: tl.constexpr,
    extend_seq_lens_stride: tl.constexpr,
    req_pool_indices_stride: tl.constexpr,
    req_to_token_stride_0: tl.constexpr,
    req_to_token_stride_1: tl.constexpr,
    page_table_stride_0,
    page_table_stride_1: tl.constexpr,
    real_page_table_stride_0,
    real_page_table_stride_1: tl.constexpr,
    bs,
    total_len,
    max_seqlen_k,
    max_splits,
    dsa_index_topk: tl.constexpr,
    physical_page_size: tl.constexpr,
    HAS_REAL_PAGE_TABLE: tl.constexpr,
    HAS_PAGE_TABLE_1: tl.constexpr,
    STATIC_EXTEND_LEN: tl.constexpr,
    HAS_V2P: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_EXPANDED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid == 0:
        offs_b = tl.arange(0, BLOCK_BS)
        mask_b = offs_b < bs
        seq = tl.load(seq_lens + offs_b * seq_lens_stride, mask=mask_b, other=0)
        cache_seq = seq.to(tl.int32)
        cu = tl.cumsum(cache_seq, 0)

        tl.store(cache_seqlens + offs_b, cache_seq, mask=mask_b)
        tl.store(cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(cu_seqlens_k + 1 + offs_b, cu, mask=mask_b)

        offs_e = tl.arange(0, BLOCK_EXPANDED)
        mask_e = offs_e < total_len
        if STATIC_EXTEND_LEN:
            static_qo_len = tl.load(extend_seq_lens).to(tl.int32)
            req_row = offs_e // static_qo_len
            local_off = offs_e - req_row * static_qo_len
            qo_len_for_row = tl.zeros((BLOCK_EXPANDED,), tl.int32) + static_qo_len
        else:
            req_row = tl.full((BLOCK_EXPANDED,), 0, tl.int32)
            local_off = tl.full((BLOCK_EXPANDED,), 0, tl.int32)
            qo_len_for_row = tl.full((BLOCK_EXPANDED,), 1, tl.int32)
            prefix = tl.full((), 0, tl.int32)

            for i in tl.range(0, bs):
                qo_len = tl.load(extend_seq_lens + i * extend_seq_lens_stride).to(
                    tl.int32
                )
                in_row = (offs_e >= prefix) & (offs_e < prefix + qo_len)
                req_row = tl.where(in_row, i, req_row)
                local_off = tl.where(in_row, offs_e - prefix, local_off)
                qo_len_for_row = tl.where(in_row, qo_len, qo_len_for_row)
                prefix += qo_len

        base_seq = tl.load(
            seq_lens + req_row * seq_lens_stride,
            mask=mask_e,
            other=0,
        ).to(tl.int32)
        # Clamp to >= 0: DP-padded / idle-companion rows carry the CUDA-graph
        # seq_len fill value (1), which is smaller than qo_len, so the raw
        # per-row visible kv length goes negative. Consumers treat these
        # lengths as unsigned (the top-k v2 kernel reads them as uint32), so a
        # negative row becomes a ~4e9-token length and an illegal memory
        # access. 0 keeps padded rows on the trivial all-(-1) output path.
        expanded_seq = base_seq - qo_len_for_row + local_off + 1
        expanded_seq = tl.maximum(expanded_seq, 0)
        expanded_seq = tl.where(mask_e, expanded_seq, 0)
        dsa_seq = tl.minimum(expanded_seq, dsa_index_topk)
        dsa_cu = tl.cumsum(dsa_seq, 0)

        tl.store(seqlens_expanded + offs_e, expanded_seq, mask=mask_e)
        tl.store(dsa_cache_seqlens + offs_e, dsa_seq, mask=mask_e)
        tl.store(dsa_cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(dsa_cu_seqlens_k + 1 + offs_e, dsa_cu, mask=mask_e)
        return

    # Bounded programs per request row, as in the decode kernel.
    num_col_blocks = tl.minimum(tl.cdiv(max_seqlen_k, BLOCK_N), max_splits)
    page_pid = pid - 1
    req_row = page_pid // num_col_blocks
    col_block = page_pid - req_row * num_col_blocks

    qo_len = tl.load(
        extend_seq_lens + req_row * extend_seq_lens_stride,
        mask=req_row < bs,
        other=0,
    ).to(tl.int32)
    # Skip column blocks past the request's kv length: no consumer reads there
    # (attention and the indexer both stay within cache_seqlens).
    kv_len = tl.load(
        seq_lens + req_row * seq_lens_stride,
        mask=req_row < bs,
        other=0,
    ).to(tl.int32)
    if col_block * BLOCK_N >= kv_len:
        return
    if STATIC_EXTEND_LEN:
        prefix = req_row * qo_len
    else:
        prefix = tl.full((), 0, tl.int32)
        for i in tl.range(0, bs):
            prev_qo_len = tl.load(extend_seq_lens + i * extend_seq_lens_stride).to(
                tl.int32
            )
            prefix += tl.where(i < req_row, prev_qo_len, 0)
    offs_r = tl.arange(0, BLOCK_ROWS)
    out_rows = prefix + offs_r
    row_mask = (req_row < bs) & (offs_r < qo_len) & (out_rows < total_len)
    has_rows = (req_row < bs) & (qo_len > 0)

    req_idx = tl.load(
        req_pool_indices + req_row * req_pool_indices_stride,
        mask=has_rows,
        other=0,
    )
    for start in range(
        col_block * BLOCK_N,
        tl.minimum(kv_len, max_seqlen_k),
        num_col_blocks * BLOCK_N,
    ):
        offs_n = start + tl.arange(0, BLOCK_N)
        col_mask = offs_n < max_seqlen_k
        mask = row_mask[:, None] & col_mask[None, :]
        vals = tl.load(
            req_to_token
            + req_idx * req_to_token_stride_0
            + offs_n * req_to_token_stride_1,
            mask=col_mask & has_rows,
            other=0,
        ).to(tl.int32)
        if HAS_V2P:
            vals = _physical_token_ids(vals, v2p, num_v_pages, physical_page_size)
        # Write the wide page_size=1 table only when the caller provides it (see
        # fused_dsa_decode_metadata for the optional-page_table_1 contract).
        if HAS_PAGE_TABLE_1:
            tl.store(
                page_table_1
                + out_rows.to(tl.int64)[:, None] * page_table_stride_0
                + offs_n[None, :] * page_table_stride_1,
                vals[None, :],
                mask=mask,
            )

        if HAS_REAL_PAGE_TABLE:
            real_mask = mask & ((offs_n[None, :] % physical_page_size) == 0)
            real_cols = offs_n // physical_page_size
            tl.store(
                real_page_table
                + out_rows.to(tl.int64)[:, None] * real_page_table_stride_0
                + real_cols[None, :] * real_page_table_stride_1,
                (vals // physical_page_size)[None, :],
                mask=real_mask,
            )


def fused_dsa_draft_extend_metadata(
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table_1: Optional[torch.Tensor],
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    bs: int,
    total_len: int,
    max_seqlen_k: int,
    dsa_index_topk: int,
    physical_page_size: int,
    max_extend_len: int,
    max_total_len: int,
    static_extend_len: bool = False,
    v2p: Optional[torch.Tensor] = None,
) -> None:
    assert seq_lens.is_cuda
    assert extend_seq_lens.is_cuda
    assert req_pool_indices.is_cuda
    assert req_to_token.is_cuda
    assert cache_seqlens.is_cuda
    assert cu_seqlens_k.is_cuda
    assert seqlens_expanded.is_cuda
    assert dsa_cache_seqlens.is_cuda
    assert dsa_cu_seqlens_k.is_cuda

    if bs == 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    if total_len == 0:
        cache = seq_lens.to(torch.int32)
        cache_seqlens.copy_(cache)
        cu_seqlens_k[:1].zero_()
        cu_seqlens_k[1 : bs + 1].copy_(torch.cumsum(cache, dim=0, dtype=torch.int32))
        dsa_cu_seqlens_k[:1].zero_()
        return
    assert total_len <= max_total_len
    # Caller-owned graph metadata guarantees each request accepts at most
    # max_extend_len tokens. Avoid checking extend_seq_lens.max() here because
    # that would sync in the replay hot path.
    assert max_extend_len > 0
    assert total_len <= bs * max_extend_len

    has_real_page_table = physical_page_size > 1
    if has_real_page_table:
        assert real_page_table is not None
        assert real_page_table.is_cuda
    else:
        assert page_table_1 is not None
        real_page_table = page_table_1

    # page_table_1 (the wide page_size=1 table) may be dropped for the fused
    # decode CUDA graph; the kernel then writes only real_page_table.
    has_page_table_1 = page_table_1 is not None
    if not has_page_table_1:
        assert has_real_page_table
        page_table_1 = real_page_table  # dummy pointer for stride args
    else:
        assert page_table_1.is_cuda
    v2p, num_v_pages, has_v2p = _v2p_args(v2p, req_to_token)

    block_bs = triton.next_power_of_2(bs)
    block_expanded = triton.next_power_of_2(max_total_len)
    block_rows = triton.next_power_of_2(max_extend_len)
    block_n = 128
    num_col_blocks = triton.cdiv(max_seqlen_k, block_n)
    max_splits = _bounded_splits(bs, num_col_blocks, seq_lens.device)
    grid = (1 + bs * min(num_col_blocks, max_splits),)

    _fused_dsa_draft_extend_metadata_kernel[grid](
        seq_lens,
        extend_seq_lens,
        req_pool_indices,
        req_to_token,
        cache_seqlens,
        cu_seqlens_k,
        page_table_1,
        seqlens_expanded,
        dsa_cache_seqlens,
        dsa_cu_seqlens_k,
        real_page_table,
        v2p,
        num_v_pages,
        seq_lens.stride(0),
        extend_seq_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        page_table_1.stride(0),
        page_table_1.stride(1),
        real_page_table.stride(0) if has_real_page_table else 0,
        real_page_table.stride(1) if has_real_page_table else 0,
        bs,
        total_len,
        max_seqlen_k,
        max_splits,
        dsa_index_topk,
        physical_page_size,
        has_real_page_table,
        has_page_table_1,
        static_extend_len,
        has_v2p,
        BLOCK_BS=block_bs,
        BLOCK_EXPANDED=block_expanded,
        BLOCK_ROWS=block_rows,
        BLOCK_N=block_n,
        num_warps=_NUM_WARPS,
    )


@triton.jit
def _gather_physical_token_table_kernel(
    req_to_token,
    req_pool_indices,
    v2p,
    out,
    num_v_pages,
    req_to_token_stride_0,
    out_stride_0,
    width,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < width
    req = tl.load(req_pool_indices + row).to(tl.int64)
    vals = tl.load(
        req_to_token + req * req_to_token_stride_0 + offs, mask=mask, other=0
    )
    ids = _physical_token_ids(vals, v2p, num_v_pages, PAGE_SIZE)
    tl.store(out + row.to(tl.int64) * out_stride_0 + offs, ids, mask=mask)


def gather_physical_token_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    width: int,
    v2p: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """``req_to_token[req_pool_indices, :width]`` with each id mapped through
    the virtual->physical page table ``v2p`` (`_physical_token_ids`), as int32,
    in one launch: the gather a static pool's eager metadata does, translated."""
    width = min(int(width), req_to_token.shape[1])
    bs = req_pool_indices.shape[0]
    if not req_to_token.is_cuda:
        from sglang.kernels.ops.memory.virtual_slot import translate_token_ids

        return translate_token_ids(
            loc=req_to_token[req_pool_indices, :width], v2p=v2p, page_size=page_size
        ).to(torch.int32)
    assert req_to_token.stride(1) == 1
    out = torch.empty((bs, width), dtype=torch.int32, device=req_to_token.device)
    if bs == 0 or width == 0:
        return out
    v2p, num_v_pages, _ = _v2p_args(v2p, req_to_token)
    block = 1024
    _gather_physical_token_table_kernel[(bs, triton.cdiv(width, block))](
        req_to_token,
        req_pool_indices,
        v2p,
        out,
        num_v_pages,
        req_to_token.stride(0),
        out.stride(0),
        width,
        PAGE_SIZE=page_size,
        BLOCK=block,
    )
    return out
