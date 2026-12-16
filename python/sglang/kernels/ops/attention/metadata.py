from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_tree_spec_metadata_kernel(
    req_to_token,
    req_indices,
    seq_lens,
    cu_seqlens,
    custom_mask,
    page_table,
    cache_seqlens,
    req_stride,
    table_stride,
    num_actual_tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    batch, token = row // WIDTH, row % WIDTH
    cols = tl.arange(0, BLOCK)
    seq_len = tl.load(seq_lens + batch).to(tl.int64)
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    req = tl.load(req_indices + batch)
    mask_offset = (
        (seq_start + batch * WIDTH) * WIDTH + token * (seq_len + WIDTH) + seq_len + cols
    )
    # Graph padding has no corresponding rows in the input mask.
    mask_offset = tl.where(row < num_actual_tokens, mask_offset, 0)
    valid = tl.load(custom_mask + mask_offset, cols < WIDTH, 0).to(tl.int32)
    rank = tl.cumsum(valid)
    count = tl.sum(valid, 0)
    # Stable partition: visible slots first, preserving order in both groups.
    destination = tl.where(valid != 0, rank - 1, count + cols - rank)
    slots = tl.load(req_to_token + req * req_stride + seq_len + cols, cols < WIDTH, 0)
    tl.store(page_table + row * table_stride + destination, slots, cols < WIDTH)
    tl.store(cache_seqlens + row, count)


def prepare_tree_spec_metadata(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    custom_mask: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    num_actual_tokens: int,
):
    """Build per-query suffix slots and lengths from a full verify mask."""
    width = page_table.shape[1]
    _prepare_tree_spec_metadata_kernel[(page_table.shape[0],)](
        req_to_token,
        req_indices,
        seq_lens,
        cu_seqlens,
        custom_mask,
        page_table,
        cache_seqlens,
        req_to_token.stride(0),
        page_table.stride(0),
        num_actual_tokens,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )


@triton.jit
def _prepare_static_suffix_spec_metadata_kernel(
    req_to_token,
    req_indices,
    seq_lens,
    static_suffix_mask,
    page_table,
    cache_seqlens,
    req_stride_0,
    req_stride_1,
    req_idx_stride,
    seq_len_stride,
    mask_stride,
    mask_col_stride,
    table_stride_0,
    table_stride_1,
    cache_len_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    batch, token = row // WIDTH, row % WIDTH
    cols = tl.arange(0, BLOCK)
    seq_len = tl.load(seq_lens + batch * seq_len_stride).to(tl.int64)
    req = tl.load(req_indices + batch * req_idx_stride).to(tl.int64)
    valid = tl.load(
        static_suffix_mask + token * mask_stride + cols * mask_col_stride,
        cols < WIDTH,
        0,
    ).to(tl.int32)
    rank = tl.cumsum(valid)
    count = tl.sum(valid, 0)
    destination = tl.where(valid != 0, rank - 1, count + cols - rank)
    slots = tl.load(
        req_to_token + req * req_stride_0 + (seq_len + cols) * req_stride_1,
        cols < WIDTH,
        0,
    )
    tl.store(
        page_table + row * table_stride_0 + destination * table_stride_1,
        slots,
        cols < WIDTH,
    )
    tl.store(cache_seqlens + row * cache_len_stride, count)


def prepare_static_suffix_spec_metadata(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    static_suffix_mask: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
):
    """Build per-query suffix slots and lengths from a static [W, W] mask."""
    width = page_table.shape[1]
    assert static_suffix_mask.ndim == 2 and static_suffix_mask.shape == (width, width)
    if page_table.shape[0] == 0 or width == 0:
        return
    _prepare_static_suffix_spec_metadata_kernel[(page_table.shape[0],)](
        req_to_token,
        req_indices,
        seq_lens,
        static_suffix_mask,
        page_table,
        cache_seqlens,
        req_to_token.stride(0),
        req_to_token.stride(1),
        req_indices.stride(0),
        seq_lens.stride(0),
        static_suffix_mask.stride(0),
        static_suffix_mask.stride(1),
        page_table.stride(0),
        page_table.stride(1),
        cache_seqlens.stride(0),
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )


@triton.jit
def _prepare_tidar_swa_spec_page_table_kernel(
    dst_ptr,
    dst_seqlens_ptr,
    src_prefix_ptr,
    src_suffix_ptr,
    prefix_lens_ptr,
    suffix_lens_ptr,
    pos_offsets_ptr,
    suffix_key_pos_ptr,
    dst_stride_m,
    dst_stride_n,
    dst_seqlens_stride,
    prefix_stride_m,
    prefix_stride_n,
    suffix_stride_m,
    suffix_stride_n,
    prefix_lens_stride,
    suffix_lens_stride,
    pos_offsets_stride,
    suffix_key_pos_stride_0,
    suffix_key_pos_stride_1,
    sliding_window_size,
    DST_WIDTH: tl.constexpr,
    LEN_PREFIX: tl.constexpr,
    LEN_SUFFIX: tl.constexpr,
    WIDTH_Q: tl.constexpr,
    HAS_SUFFIX_KEY_POS: tl.constexpr,
    SUFFIX_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = row // WIDTH_Q
    token = row % WIDTH_Q

    prefix_len = tl.load(prefix_lens_ptr + batch * prefix_lens_stride).to(tl.int32)
    suffix_len = tl.load(suffix_lens_ptr + row * suffix_lens_stride).to(tl.int32)
    pos_off = tl.load(pos_offsets_ptr + token * pos_offsets_stride).to(tl.int32)
    query_pos = prefix_len + pos_off
    raw_win_start = tl.maximum(0, query_pos - sliding_window_size)
    win_start = tl.minimum(raw_win_start, prefix_len)
    kept_prefix = prefix_len - win_start

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    p_col = win_start + offs_n
    p_mask = (offs_n < kept_prefix) & (offs_n < DST_WIDTH) & (p_col < LEN_PREFIX)
    p_val = tl.load(
        src_prefix_ptr + batch * prefix_stride_m + p_col * prefix_stride_n,
        mask=p_mask,
        other=0,
    )
    tl.store(
        dst_ptr + row * dst_stride_m + offs_n * dst_stride_n,
        p_val,
        mask=p_mask,
    )

    if pid_n == 0:
        s_cols = tl.arange(0, SUFFIX_BLOCK)
        s_valid = (s_cols < suffix_len) & (s_cols < LEN_SUFFIX)
        if HAS_SUFFIX_KEY_POS:
            s_key_off = tl.load(
                suffix_key_pos_ptr
                + token * suffix_key_pos_stride_0
                + s_cols * suffix_key_pos_stride_1,
                mask=s_valid,
                other=-1,
            ).to(tl.int32)
        else:
            s_key_off = tl.load(
                pos_offsets_ptr + s_cols * pos_offsets_stride,
                mask=s_valid & (s_cols < WIDTH_Q),
                other=-1,
            ).to(tl.int32)
        s_key_abs = prefix_len + s_key_off
        s_keep = (
            s_valid
            & (s_key_abs >= raw_win_start)
            & (s_key_abs <= (query_pos + sliding_window_size))
        )
        s_rank = tl.cumsum(s_keep.to(tl.int32), axis=0) - 1
        kept_suffix = tl.sum(s_keep.to(tl.int32), axis=0)
        tl.store(
            dst_seqlens_ptr + row * dst_seqlens_stride,
            tl.minimum(kept_prefix + kept_suffix, DST_WIDTH),
        )

        s_val = tl.load(
            src_suffix_ptr + row * suffix_stride_m + s_cols * suffix_stride_n,
            mask=s_keep,
            other=0,
        )
        dst_col = kept_prefix + s_rank
        tl.store(
            dst_ptr + row * dst_stride_m + dst_col * dst_stride_n,
            s_val,
            mask=s_keep & (dst_col < DST_WIDTH),
        )


def prepare_tidar_swa_spec_page_table_triton(
    page_table_dst: torch.Tensor,
    cache_seqlens_dst: torch.Tensor,
    page_table_prefix: torch.Tensor,
    page_table_suffix: torch.Tensor,
    prefix_lens: torch.Tensor,
    suffix_lens: torch.Tensor,
    pos_offsets: torch.Tensor,
    sliding_window_size: int,
    suffix_key_pos_offsets: Optional[torch.Tensor] = None,
):
    """Pack bounded per-query SWA prefix window and visible suffix slots.

    Pass ``suffix_key_pos_offsets`` in compacted suffix column order whenever a
    branching mask compacts non-prefix key positions. Omitting it assumes each
    compacted column ``c`` corresponds sequentially to ``pos_offsets[c]``.
    """
    bs_expand = suffix_lens.numel()
    width_q = pos_offsets.numel()
    assert bs_expand == prefix_lens.numel() * width_q
    if bs_expand == 0 or width_q == 0:
        return
    has_suffix_key_pos = suffix_key_pos_offsets is not None
    key_pos_arg = suffix_key_pos_offsets if has_suffix_key_pos else pos_offsets
    key_pos_stride_0 = suffix_key_pos_offsets.stride(0) if has_suffix_key_pos else 0
    key_pos_stride_1 = suffix_key_pos_offsets.stride(1) if has_suffix_key_pos else 0
    len_suffix = page_table_suffix.shape[1]
    suffix_block = max(1, triton.next_power_of_2(max(1, len_suffix)))
    block_n = 256
    grid = (bs_expand, max(1, triton.cdiv(page_table_dst.shape[1], block_n)))
    _prepare_tidar_swa_spec_page_table_kernel[grid](
        page_table_dst,
        cache_seqlens_dst,
        page_table_prefix,
        page_table_suffix,
        prefix_lens,
        suffix_lens,
        pos_offsets,
        key_pos_arg,
        page_table_dst.stride(0),
        page_table_dst.stride(1),
        cache_seqlens_dst.stride(0),
        page_table_prefix.stride(0),
        page_table_prefix.stride(1),
        page_table_suffix.stride(0),
        page_table_suffix.stride(1),
        prefix_lens.stride(0),
        suffix_lens.stride(0),
        pos_offsets.stride(0),
        key_pos_stride_0,
        key_pos_stride_1,
        int(sliding_window_size),
        DST_WIDTH=page_table_dst.shape[1],
        LEN_PREFIX=page_table_prefix.shape[1],
        LEN_SUFFIX=len_suffix,
        WIDTH_Q=width_q,
        HAS_SUFFIX_KEY_POS=has_suffix_key_pos,
        SUFFIX_BLOCK=suffix_block,
        BLOCK_N=block_n,
        num_warps=4,
    )


@triton.jit
def get_num_kv_splits_triton(
    num_kv_splits_ptr,
    seq_lens_ptr,
    num_seq,
    num_group,
    num_head,
    num_kv_head,
    max_kv_splits,
    device_core_count,
    MAX_NUM_SEQ: tl.constexpr,
    uneven_batch_ptr=None,
):
    # TODO: this method is tunable, we need more online serving data to tune it
    offs_seq = tl.arange(0, MAX_NUM_SEQ)
    mask_seq = offs_seq < num_seq

    seq_lens = tl.load(seq_lens_ptr + offs_seq, mask=mask_seq, other=0)
    max_seq_len = tl.max(seq_lens)
    seq_lens = tl.load(seq_lens_ptr + offs_seq, mask=mask_seq, other=max_seq_len)
    min_seq_len = tl.min(seq_lens)
    if max_seq_len * 8 < min_seq_len * 10:
        min_seq_len = max_seq_len
    if uneven_batch_ptr is not None:
        tl.store(uneven_batch_ptr, (min_seq_len < max_seq_len).to(tl.int32))
    max_kv_splits_1 = tl.minimum(tl.cdiv(max_seq_len, min_seq_len), max_kv_splits)
    kv_chunk_size_1 = tl.cdiv(max_seq_len, max_kv_splits_1)

    # NOTE: this is a hack to let num_kv_split grows up with seqlen gradually
    ext_seq_len = tl.cast(max_seq_len, tl.float32) / 64.0
    ext_device_core_count = tl.cast(
        device_core_count * tl.maximum(tl.log2(ext_seq_len), 1.0), tl.int32
    )
    block_h, num_kv_group = 16, num_head // num_kv_head
    if num_kv_group == 1:
        token_grid = num_seq * num_group * num_head
    else:
        # from triton_ops/decode_attention.py:_decode_grouped_att_m_fwd
        block_h = tl.minimum(block_h, num_kv_group)
        token_grid = num_seq * num_group * tl.cdiv(num_head, block_h)
    max_kv_splits_2 = tl.minimum(
        tl.cdiv(ext_device_core_count, token_grid), max_kv_splits
    )
    kv_chunk_size_2 = tl.cdiv(max_seq_len, max_kv_splits_2)

    num_kv_splits = tl.maximum(
        tl.cdiv(seq_lens, kv_chunk_size_1), tl.cdiv(seq_lens, kv_chunk_size_2)
    )

    offs_token = offs_seq * num_group
    mask_token = offs_token < num_seq * num_group
    for i in range(0, num_group):
        tl.store(num_kv_splits_ptr + i + offs_token, num_kv_splits, mask=mask_token)


@triton.jit
def _prepare_swa_spec_page_table_kernel(
    dst_ptr,
    src_a_ptr,
    src_b_ptr,
    seq_len_a_ptr,
    seq_len_b_ptr,
    dst_stride_m,
    dst_stride_n,
    a_stride_m,
    a_stride_n,
    b_stride_m,
    b_stride_n,
    LEN_A: tl.constexpr,
    LEN_B: tl.constexpr,
    REPEAT_STEP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    idx_a = pid_m // REPEAT_STEP
    idx_b = pid_m
    seq_len_a = tl.load(seq_len_a_ptr + idx_a)
    seq_len_b = tl.load(seq_len_b_ptr + idx_b)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    total_len = seq_len_a + seq_len_b

    if pid_n * BLOCK_N >= total_len:
        return

    mask = offs_n < total_len
    dst = dst_ptr + pid_m * dst_stride_m + offs_n * dst_stride_n

    if (pid_n + 1) * BLOCK_N < seq_len_a:
        a_ptr = src_a_ptr + idx_a * a_stride_m + offs_n * a_stride_n
        a_mask = mask & (offs_n < LEN_A)
        val = tl.load(a_ptr, mask=a_mask, other=0)
        tl.store(dst, val, mask=mask)
    elif pid_n * BLOCK_N >= seq_len_a:
        offs_b = offs_n - seq_len_a
        b_ptr = src_b_ptr + idx_b * b_stride_m + offs_b * b_stride_n
        b_mask = mask & (offs_b < LEN_B)
        val = tl.load(b_ptr, mask=b_mask, other=0)
        tl.store(dst, val, mask=mask)
    else:
        # mixed part
        a_offs = offs_n
        a_mask = (a_offs < seq_len_a) & (a_offs < LEN_A)
        a_ptr = src_a_ptr + idx_a * a_stride_m + a_offs * a_stride_n
        a_val = tl.load(a_ptr, mask=a_mask, other=0)

        b_offs = offs_n - seq_len_a
        b_mask = (b_offs >= 0) & (b_offs < seq_len_b) & (b_offs < LEN_B)
        b_ptr = src_b_ptr + idx_b * b_stride_m + b_offs * b_stride_n
        b_val = tl.load(b_ptr, mask=b_mask, other=0)

        result = tl.where(offs_n < seq_len_a, a_val, b_val)
        tl.store(dst, result, mask=mask)


def prepare_swa_spec_page_table_triton(
    page_table_dst: torch.Tensor,
    page_table_a: torch.Tensor,
    page_table_b: torch.Tensor,  # expand page table
    seq_len_a: torch.Tensor,
    seq_len_b: torch.Tensor,  # expand seq lens
    speculative_num_draft_tokens: int,
):
    # concat page_table and expand page_table by kv seq length
    bs = seq_len_a.numel()
    bs_expand = seq_len_b.numel()
    assert bs_expand == bs * speculative_num_draft_tokens

    LEN_A = page_table_a.shape[1]
    LEN_B = page_table_b.shape[1]
    LEN_OUT = LEN_A + LEN_B
    REPEAT_STEP = speculative_num_draft_tokens
    BLOCK_N = 256

    grid = (bs_expand, triton.cdiv(LEN_OUT, BLOCK_N))
    _prepare_swa_spec_page_table_kernel[grid](
        page_table_dst,
        page_table_a,
        page_table_b,
        seq_len_a,
        seq_len_b,
        page_table_dst.stride(0),
        page_table_dst.stride(1),
        page_table_a.stride(0),
        page_table_a.stride(1),
        page_table_b.stride(0),
        page_table_b.stride(1),
        LEN_A=LEN_A,
        LEN_B=LEN_B,
        REPEAT_STEP=REPEAT_STEP,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )


@triton.jit
def _resolve_metadata_page_ids(
    token_ids,
    mask,
    PAGE_SIZE: tl.constexpr,
    page_mapping,
    page_mapping_stride,
    token_mapping=None,
    token_mapping_stride=0,
):
    # Static SWA maps token slots; unified pools map pages. Callers supply
    # the appropriate mapping, and absent mappings compile to an identity.
    if token_mapping is not None:
        token_ids = tl.load(
            token_mapping + token_ids * token_mapping_stride, mask=mask, other=0
        )
    page_ids = token_ids // PAGE_SIZE
    if page_mapping is not None:
        page_ids = tl.maximum(
            tl.load(
                page_mapping + tl.maximum(page_ids, 0) * page_mapping_stride,
                mask=mask,
                other=0,
            ),
            0,
        )
    return page_ids


@triton.jit
def _fused_decode_metadata_kernel(
    seq_lens,
    seq_lens_stride_0,
    req_to_token,
    req_to_token_stride_0,
    req_to_token_stride_1,
    req_pool_indices,
    req_pool_indices_stride_0,
    cache_seqlens_int32,
    cache_seqlens_int32_stride_0,
    cu_seqlens_k,
    cu_seqlens_k_stride_0,
    page_table,
    page_table_stride_0,
    page_table_stride_1,
    swa_page_table,
    swa_page_table_stride_0,
    swa_page_table_stride_1,
    full_to_swa_index_mapping,
    full_to_swa_mapping_stride_0,
    full_v2p,
    full_v2p_stride_0,
    swa_v2p,
    swa_v2p_stride_0,
    B,
    max_seq_pages,
    PAGE_SIZE: tl.constexpr,
    SEQ_LEN_DELTA: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SKIP_PAGE_TABLE: tl.constexpr,
    ZERO_TAIL: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # One block computes the sequence lengths and prefix sum.
    if pid_b == 0 and pid_c == 0:
        acc = 0
        for idx in range(B):
            seq = tl.load(seq_lens + idx * seq_lens_stride_0)
            val = (seq + SEQ_LEN_DELTA).to(tl.int32)
            tl.store(cache_seqlens_int32 + idx * cache_seqlens_int32_stride_0, val)
            tl.store(cu_seqlens_k + idx * cu_seqlens_k_stride_0, acc)
            acc += val
        tl.store(cu_seqlens_k + B * cu_seqlens_k_stride_0, acc)

    if SKIP_PAGE_TABLE:
        return
    if max_seq_pages == 0:
        return

    seq_len = tl.load(seq_lens + pid_b * seq_lens_stride_0).to(tl.int32)
    num_live_pages = tl.minimum(
        tl.cdiv(seq_len + SEQ_LEN_DELTA, PAGE_SIZE), max_seq_pages
    )
    col_start = pid_c * BLOCK_COLS
    if not ZERO_TAIL and col_start >= num_live_pages:
        return

    row_idx = tl.load(req_pool_indices + pid_b * req_pool_indices_stride_0)
    cols = col_start + tl.arange(0, BLOCK_COLS)
    live_mask = cols < num_live_pages
    token_ids = tl.load(
        req_to_token
        + row_idx * req_to_token_stride_0
        + cols * PAGE_SIZE * req_to_token_stride_1,
        mask=live_mask,
        other=0,
        cache_modifier=".cg",
    )
    store_mask = cols < max_seq_pages if ZERO_TAIL else live_mask
    full_pages = _resolve_metadata_page_ids(
        token_ids, live_mask, PAGE_SIZE, full_v2p, full_v2p_stride_0
    )
    tl.store(
        page_table + pid_b * page_table_stride_0 + cols * page_table_stride_1,
        full_pages,
        mask=store_mask,
        cache_modifier=".cg",
    )
    if swa_page_table is not None:
        swa_pages = _resolve_metadata_page_ids(
            token_ids,
            live_mask,
            PAGE_SIZE,
            swa_v2p,
            swa_v2p_stride_0,
            full_to_swa_index_mapping,
            full_to_swa_mapping_stride_0,
        )
        tl.store(
            swa_page_table
            + pid_b * swa_page_table_stride_0
            + cols * swa_page_table_stride_1,
            swa_pages,
            mask=store_mask,
            cache_modifier=".cg",
        )


@triton.jit
def _draft_extend_metadata_kernel(
    # Input tensors
    seq_lens,
    seq_lens_stride_0,
    extend_seq_lens,
    extend_seq_lens_stride_0,
    req_to_token,
    req_to_token_stride_0,
    req_to_token_stride_1,
    req_pool_indices,
    req_pool_indices_stride_0,
    # Output buffers
    cache_seqlens_int32,
    cache_seqlens_int32_stride_0,
    cu_seqlens_k,
    cu_seqlens_k_stride_0,
    cu_seqlens_q,
    cu_seqlens_q_stride_0,
    page_table,
    page_table_stride_0,
    page_table_stride_1,
    full_to_swa_index_mapping,
    swa_page_table,
    out_cache_loc,
    swa_out_cache_loc,
    # Scalar parameters
    B,
    max_seq_pages,
    tokens_per_req,
    PAGE_SIZE_ONE: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HAS_SWA: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)  # batch index
    pid_c = tl.program_id(1)  # column chunk index

    # 1. Prefix sums (only one block does them): cache_seqlens + cu_seqlens_k
    #    from seq_lens, cu_seqlens_q from extend_seq_lens.
    if pid_b == 0 and pid_c == 0:
        acc_k = 0
        acc_q = 0
        for idx in range(B):
            seq = tl.load(seq_lens + idx * seq_lens_stride_0).to(tl.int32)
            tl.store(cache_seqlens_int32 + idx * cache_seqlens_int32_stride_0, seq)
            tl.store(cu_seqlens_k + idx * cu_seqlens_k_stride_0, acc_k)
            acc_k += seq
            ext = tl.load(extend_seq_lens + idx * extend_seq_lens_stride_0).to(tl.int32)
            tl.store(cu_seqlens_q + idx * cu_seqlens_q_stride_0, acc_q)
            acc_q += ext
        tl.store(cu_seqlens_k + B * cu_seqlens_k_stride_0, acc_k)
        tl.store(cu_seqlens_q + B * cu_seqlens_q_stride_0, acc_q)

    # 2. SWA write-loc translation for this request's extend tokens. Runs
    #    before the seq_len early-return so padded rows (seq_len 0) keep
    #    swa_out_cache_loc consistent with out_cache_loc.
    if HAS_SWA:
        if pid_c == 0:
            tok_idx = tl.arange(0, OUT_BLOCK)
            tok_mask = tok_idx < tokens_per_req
            tok_offsets = pid_b * tokens_per_req + tok_idx
            full_locs = tl.load(out_cache_loc + tok_offsets, mask=tok_mask, other=0)
            swa_locs = tl.load(
                full_to_swa_index_mapping + full_locs, mask=tok_mask, other=0
            )
            tl.store(swa_out_cache_loc + tok_offsets, swa_locs, mask=tok_mask)

    # 3. Page-table gather for this batch row and column chunk, self-guarded
    #    on the device-side seq_len (no host max; tails keep stale values the
    #    attention kernels never read past cache_seqlens).
    if max_seq_pages == 0:
        return

    seq_len = tl.load(seq_lens + pid_b * seq_lens_stride_0).to(tl.int32)
    if PAGE_SIZE_ONE:
        num_live_pages = seq_len
    else:
        num_live_pages = (seq_len + (1 << SHIFT) - 1) >> SHIFT
    num_live_pages = tl.minimum(num_live_pages, max_seq_pages)
    if pid_c * BLOCK_COLS >= num_live_pages:
        return

    row_idx = tl.load(req_pool_indices + pid_b * req_pool_indices_stride_0)
    row_offset = row_idx * req_to_token_stride_0

    col_offsets = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = col_offsets < num_live_pages

    if PAGE_SIZE_ONE:
        col_idx = col_offsets
    else:
        col_idx = col_offsets << SHIFT

    rt_offsets = row_offset + col_idx * req_to_token_stride_1
    page_index = tl.load(
        req_to_token + rt_offsets, mask=mask, other=0, cache_modifier=".cg"
    )

    if PAGE_SIZE_ONE:
        page_table_val = page_index
    else:
        page_table_val = page_index >> SHIFT

    pt_offsets = pid_b * page_table_stride_0 + col_offsets * page_table_stride_1
    tl.store(page_table + pt_offsets, page_table_val, mask=mask, cache_modifier=".cg")

    if HAS_SWA:
        swa_loc = tl.load(full_to_swa_index_mapping + page_index, mask=mask, other=0)
        if PAGE_SIZE_ONE:
            swa_page_table_val = swa_loc
        else:
            swa_page_table_val = swa_loc >> SHIFT
        tl.store(
            swa_page_table + pt_offsets,
            swa_page_table_val.to(tl.int32),
            mask=mask,
            cache_modifier=".cg",
        )


def draft_extend_set_metadata(
    cache_seqlens_int32: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    page_table: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    page_size: int,
    full_to_swa_index_mapping: Optional[torch.Tensor] = None,
    swa_page_table: Optional[torch.Tensor] = None,
    out_cache_loc: Optional[torch.Tensor] = None,
    swa_out_cache_loc: Optional[torch.Tensor] = None,
):
    """Fused, graph-recordable DRAFT_EXTEND_V2 metadata update (one launch):
      1. cache_seqlens = seq_lens (int32 cast)
      2. cu_seqlens_k = pad(cumsum(cache_seqlens))
      3. cu_seqlens_q = pad(cumsum(extend_seq_lens))
      4. page_table[:, :pages(seq_len)] = req_to_token[pool_idx, ::page_size] // page_size
      5. (SWA pools) swa_page_table likewise via the full->swa lookup, and
         swa_out_cache_loc = full_to_swa_index_mapping[out_cache_loc]

    The page gathers self-guard on the device-side seq_lens (no host max);
    row tails keep stale values that attention kernels never read past
    cache_seqlens, matching the eager replay path's bounded writes.
    """
    assert page_size > 0 and (page_size & (page_size - 1)) == 0, (
        f"page_size must be a power of two, got {page_size}"
    )

    batch_size = cache_seqlens_int32.shape[0]
    max_seq_pages = page_table.shape[1]

    has_swa = full_to_swa_index_mapping is not None
    if has_swa:
        assert swa_page_table is not None
        assert swa_page_table.shape == page_table.shape
        assert swa_page_table.stride() == page_table.stride()
        assert out_cache_loc is not None and swa_out_cache_loc is not None
        num_out_tokens = out_cache_loc.shape[0]
        assert swa_out_cache_loc.shape[0] == num_out_tokens
        assert num_out_tokens > 0 and num_out_tokens % batch_size == 0
        tokens_per_req = num_out_tokens // batch_size
        out_block = triton.next_power_of_2(tokens_per_req)
    else:
        tokens_per_req = 0
        out_block = 1

    BLOCK_COLS = 256
    grid = (batch_size, max(1, triton.cdiv(max_seq_pages, BLOCK_COLS)))

    _draft_extend_metadata_kernel[grid](
        seq_lens,
        seq_lens.stride(0),
        extend_seq_lens,
        extend_seq_lens.stride(0),
        req_to_token,
        req_to_token.stride(0),
        req_to_token.stride(1),
        req_pool_indices,
        req_pool_indices.stride(0),
        cache_seqlens_int32,
        cache_seqlens_int32.stride(0),
        cu_seqlens_k,
        cu_seqlens_k.stride(0),
        cu_seqlens_q,
        cu_seqlens_q.stride(0),
        page_table,
        page_table.stride(0),
        page_table.stride(1),
        full_to_swa_index_mapping,
        swa_page_table,
        out_cache_loc,
        swa_out_cache_loc,
        batch_size,
        max_seq_pages,
        tokens_per_req,
        PAGE_SIZE_ONE=page_size == 1,
        SHIFT=(page_size).bit_length() - 1 if page_size > 1 else 0,
        BLOCK_COLS=BLOCK_COLS,
        num_warps=8,
        num_stages=3,
        HAS_SWA=has_swa,
        OUT_BLOCK=out_block,
    )


def normal_decode_set_metadata(
    cache_seqlens_int32: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_table: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    max_seq_pages: int,
    seq_lens: torch.Tensor,
    seq_len_delta: int,
    page_size: int,
    swa_page_table: Optional[torch.Tensor] = None,
    full_to_swa_index_mapping: Optional[torch.Tensor] = None,
    skip_page_table: bool = False,
    full_v2p: Optional[torch.Tensor] = None,
    swa_v2p: Optional[torch.Tensor] = None,
    zero_tail: bool = False,
):
    """Fill sequence lengths, their prefix sum and page tables in one launch.

    ``req_to_token`` contains token slots. ``full_v2p`` / ``swa_v2p`` map
    virtual pages to physical pages; an unbound (-1) page maps to the sink.
    Static SWA instead uses ``full_to_swa_index_mapping`` to map token slots.
    Supply exactly one SWA mapping when writing ``swa_page_table``. Mappings
    are read on device on every invocation, including CUDA graph replay.

    Only the live prefix (ceil((seq_len + delta) / page_size)) is rewritten
    by default; consumers must bound reads by ``cache_seqlens_int32``.
    ``zero_tail=True`` also clears columns up to ``max_seq_pages`` to zero,
    independently of address translation. ``skip_page_table=True`` leaves
    both page tables untouched and computes only lengths and the prefix sum.
    """
    assert page_size > 0 and (page_size & (page_size - 1)) == 0, (
        f"page_size must be a power of two, got {page_size}"
    )
    if swa_page_table is not None and not skip_page_table:
        assert (full_to_swa_index_mapping is None) != (swa_v2p is None), (
            "SWA output requires exactly one token-slot or page mapping"
        )

    batch_size = cache_seqlens_int32.shape[0]
    # Lengths-only/unmapped token gathers use 256 columns, other gathers 128.
    block_cols = (
        256
        if skip_page_table
        or (page_size == 1 and swa_page_table is None and full_v2p is None)
        else 128
    )
    grid = (
        (1, 1)
        if skip_page_table or max_seq_pages == 0
        else (batch_size, triton.cdiv(max_seq_pages, block_cols))
    )
    _fused_decode_metadata_kernel[grid](
        seq_lens,
        seq_lens.stride(0),
        req_to_token,
        req_to_token.stride(0),
        req_to_token.stride(1),
        req_pool_indices,
        req_pool_indices.stride(0),
        cache_seqlens_int32,
        cache_seqlens_int32.stride(0),
        cu_seqlens_k,
        cu_seqlens_k.stride(0),
        page_table,
        page_table.stride(0),
        page_table.stride(1),
        swa_page_table,
        swa_page_table.stride(0) if swa_page_table is not None else 0,
        swa_page_table.stride(1) if swa_page_table is not None else 0,
        full_to_swa_index_mapping,
        full_to_swa_index_mapping.stride(0)
        if full_to_swa_index_mapping is not None
        else 0,
        full_v2p,
        full_v2p.stride(0) if full_v2p is not None else 0,
        swa_v2p,
        swa_v2p.stride(0) if swa_v2p is not None else 0,
        batch_size,
        max_seq_pages,
        PAGE_SIZE=page_size,
        SEQ_LEN_DELTA=seq_len_delta,
        BLOCK_COLS=block_cols,
        SKIP_PAGE_TABLE=skip_page_table,
        ZERO_TAIL=zero_tail,
        num_warps=block_cols // 32,
        num_stages=3,
    )


@triton.jit
def q8kv8_topk_length_backscan_kernel(
    indices_ptr,
    out_ptr,
    stride_row,
    topk,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = indices_ptr + row * stride_row
    off = topk
    length = 1
    found = 0
    while (found == 0) & (off > 0):
        off -= BLOCK
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(base + idx)
        pos = tl.max(tl.where(vals >= 0, idx, -1), axis=0)
        found = tl.where(pos >= 0, 1, found)
        length = tl.where(pos >= 0, pos + 1, length)
    tl.store(out_ptr + row, length)


def q8kv8_topk_length_from_indices(indices: torch.Tensor) -> torch.Tensor:
    """Per-row valid-topk count = last non-negative position + 1 (min 1).

    ``indices``: [s_q, topk] int32 topk output whose pad slots are -1.
    Backward block scan per row: the loop exits at the first block holding a
    valid entry, so the cost is proportional to the trailing pad run — one
    block (~topk/4 elements) for rows with a full topk, which dominate long
    contexts. Semantics match the unfused ``(indices >= 0) * ramp).amax``
    derivation exactly, including all-pad rows (length 1: one pad-only block
    keeps the kernel on its clamp+mask path, contributing zero).
    """
    s_q, topk = indices.shape
    assert indices.dtype == torch.int32 and indices.stride(1) == 1
    out = torch.empty(s_q, dtype=torch.int32, device=indices.device)
    block = 512 if topk % 512 == 0 else (256 if topk % 256 == 0 else 128)
    q8kv8_topk_length_backscan_kernel[(s_q,)](
        indices,
        out,
        indices.stride(0),
        topk,
        BLOCK=block,
    )
    return out
