"""Triton kernels of the DSA k-pool tree verify (see ``tree_verify.py``).

Each replaces a sequence of small tensor operations by one launch: the tree
description of a verify (one program a request), the rows' window-pool logits
(one program a row and pool), and the commit of the accepted path (one program a
request). The pool compression is the chain write's
(``_kpool_write_tail_and_maybe_compress_kernel``), and a pool's logit is aiter's
paged-MQA logit of the key as the index cache would hold it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    INDEX_HEAD_DIM,
    _hadamard_quantize_fp8,
    _kpool_cache_k_offsets,
    _preshuffle_tile,
)


@triton.jit
def _tree_prepare_kernel(
    next_token_ptr,
    next_sibling_ptr,
    seq_lens_ptr,
    req_ptr,
    out_cache_loc_ptr,
    page_table_ptr,
    row_lens_ptr,
    dsa_lens_ptr,
    plan_lens_ptr,
    plan_pool_lens_ptr,
    parent_ptr,
    depth_ptr,
    path_ptr,
    pool_tokens_ptr,
    pool_cols_ptr,
    pool_visible_ptr,
    page_table_stride,
    page_table_width,
    real_bs,
    N: tl.constexpr,
    NP2: tl.constexpr,
    TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    POOLS: tl.constexpr,
    TAIL: tl.constexpr,
    INDEX_TOPK: tl.constexpr,
    HAS_TREE: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
):
    b = tl.program_id(0)
    prefix = tl.load(seq_lens_ptr + b).to(tl.int64)
    req = tl.load(req_ptr + b).to(tl.int64)
    ks = tl.arange(0, NP2)
    kmask = ks < N

    # parent of every node: a chain unless the request has a tree
    if HAS_TREE:
        use_tree = b < real_bs
        tl.store(parent_ptr + b * N + ks, tl.where(use_tree, -1, ks - 1), mask=kmask)
        for p in tl.static_range(0, N):
            child = tl.load(next_token_ptr + b * N + p, mask=use_tree, other=-1)
            # a node has at most TOPK children: walk its sibling list
            for _ in tl.static_range(0, TOPK):
                live = child >= 0
                at = tl.maximum(child, 0)
                tl.store(
                    parent_ptr + b * N + at, (child * 0 + p).to(tl.int32), mask=live
                )
                child = tl.where(
                    live,
                    tl.load(next_sibling_ptr + b * N + at, mask=live, other=-1),
                    child,
                )
    else:
        tl.store(parent_ptr + b * N + ks, ks - 1, mask=kmask)

    base_pool = prefix // KPOOL
    # a parent's node index is below its children's: one pass in node order
    for i in tl.static_range(0, N):
        r = b * N + i
        par = tl.load(parent_ptr + r)
        has = par >= 0
        up = tl.maximum(par, 0)
        depth = tl.where(has, tl.load(depth_ptr + b * N + up) + 1, 0)
        tl.store(depth_ptr + r, depth)
        # path[k]: the ancestor at depth k, the node itself at its depth, -1 past it
        path = tl.load(path_ptr + (b * N + up) * N + ks, mask=kmask & has, other=-1)
        path = tl.where(ks == depth, i, path)
        tl.store(path_ptr + r * N + ks, path, mask=kmask)

        length = prefix + depth + 1
        tl.store(row_lens_ptr + r, length.to(tl.int32))
        tl.store(plan_lens_ptr + r, length.to(tl.int32))
        tl.store(plan_pool_lens_ptr + r, (length // KPOOL).to(tl.int32))
        full = (length // KPOOL) * KPOOL
        tl.store(
            dsa_lens_ptr + r,
            (tl.minimum(full, INDEX_TOPK) + length - full).to(tl.int32),
        )
        if HAS_SLOTS:
            # window position prefix + k -> the KV slot of the ancestor at depth k
            cols = prefix + ks
            valid = kmask & (path >= 0) & (cols < page_table_width)
            slot = tl.load(
                out_cache_loc_ptr + b * N + tl.maximum(path, 0), mask=valid, other=0
            )
            tl.store(
                page_table_ptr + r * page_table_stride + cols,
                slot.to(page_table_ptr.dtype.element_ty),
                mask=valid,
            )
        # window pool w covers positions (base_pool + w) * KPOOL + t: a prefix token's
        # key is in the tail ring at its position, an ancestor's where the chain write
        # left it, at prefix + its node index
        for w in tl.static_range(0, POOLS):
            for t in tl.static_range(0, KPOOL):
                pos = (base_pool + w) * KPOOL + t
                k_in_window = tl.minimum(tl.maximum(pos - prefix, 0), N - 1)
                node = tl.load(path_ptr + r * N + k_in_window)
                node = tl.where(node >= 0, node, i)
                ring = tl.where(pos < prefix, pos, prefix + node)
                tl.store(
                    pool_tokens_ptr + (r * POOLS + w) * KPOOL + t,
                    req * TAIL + ring % TAIL,
                )
            tl.store(pool_cols_ptr + r * POOLS + w, base_pool + w)
            tl.store(
                pool_visible_ptr + r * POOLS + w,
                ((base_pool + w + 1) * KPOOL <= length).to(tl.int8),
            )


def tree_prepare(
    *,
    next_token,
    next_sibling,
    seq_lens,
    req_pool_indices,
    out_cache_loc,
    page_table,
    row_lens,
    dsa_lens,
    plan_lens,
    plan_pool_lens,
    state,
    bs: int,
    topk: int,
    index_topk: int,
) -> None:
    has_tree = next_token is not None
    real_bs = min(bs, next_token.shape[0]) if has_tree else 0
    has_slots = out_cache_loc is not None and out_cache_loc.shape[0] >= bs * state.n
    _tree_prepare_kernel[(bs,)](
        next_token if has_tree else seq_lens,
        next_sibling if has_tree else seq_lens,
        seq_lens,
        req_pool_indices,
        out_cache_loc if has_slots else seq_lens,
        page_table,
        row_lens,
        dsa_lens,
        plan_lens,
        plan_pool_lens,
        state.parent,
        state.depth,
        state.path,
        state.pool_tokens,
        state.pool_cols,
        state.pool_visible,
        page_table.stride(0),
        page_table.shape[1],
        real_bs,
        N=state.n,
        NP2=triton.next_power_of_2(state.n),
        TOPK=max(topk, 1),
        KPOOL=state.kpool,
        POOLS=state.window_pools,
        TAIL=state.tail_size,
        INDEX_TOPK=index_topk,
        HAS_TREE=has_tree,
        HAS_SLOTS=has_slots,
    )


@triton.jit
def _tree_window_logits_kernel(
    tail_k_ptr,
    tail_score_ptr,
    ape_ptr,
    pool_tokens_ptr,
    pool_cols_ptr,
    q_ptr,
    weights_ptr,
    logits_ptr,
    ape_stride_0,
    q_stride_0,
    q_stride_1,
    weights_stride_0,
    logits_stride_0,
    logits_width,
    POOLS: tl.constexpr,
    KPOOL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // POOLS
    w = pid % POOLS
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM

    # the pool's key, compressed from its tokens as the chain write does
    m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
    acc = tl.full((BLOCK_D,), 0.0, tl.float32)
    denom = tl.full((BLOCK_D,), 0.0, tl.float32)
    for slot in tl.static_range(0, KPOOL):
        token = tl.load(pool_tokens_ptr + (row * POOLS + w) * KPOOL + slot)
        off = token * HEAD_DIM + offs
        score = tl.load(tail_score_ptr + off, mask=dim_mask, other=0.0).to(tl.float32)
        k_ld = tl.load(tail_k_ptr + off, mask=dim_mask, other=0.0).to(tl.float32)
        score += tl.load(
            ape_ptr + slot * ape_stride_0 + offs, mask=dim_mask, other=0.0
        ).to(tl.float32)
        new_m = tl.maximum(m, score)
        rescale = tl.exp(m - new_m)
        prob = tl.exp(score - new_m)
        denom = denom * rescale + prob
        acc = acc * rescale + k_ld * prob
        m = new_m
    quantized, scale = _hadamard_quantize_fp8(acc, denom, ROUND_SCALE)
    # as the index cache would hold it: rounded to FP8
    key = tl.where(dim_mask, quantized, 0.0).to(q_ptr.dtype.element_ty)

    # aiter's paged-MQA logit, with its FP8 dot: sum over heads of
    # relu(q . k * k_scale) * weight
    heads = tl.arange(0, BLOCK_H)
    head_mask = heads < HEADS
    q = tl.load(
        q_ptr + row * q_stride_0 + heads[:, None] * q_stride_1 + offs[None, :],
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    # tl.dot wants at least 16 columns: the key fills each, column 0 is read
    lanes = tl.arange(0, 16)
    keys = tl.broadcast_to(key[:, None], (BLOCK_D, 16))
    o = tl.dot(q, keys)
    o = tl.sum(tl.where(lanes[None, :] == 0, o, 0.0), axis=1) * scale
    o = tl.maximum(o, 0.0)
    o = o * tl.load(
        weights_ptr + row * weights_stride_0 + heads, mask=head_mask, other=0.0
    )
    col = tl.load(pool_cols_ptr + row * POOLS + w)
    # a pool the row does not see lies past its pool length, where top-k never reads
    tl.store(
        logits_ptr + row * logits_stride_0 + col,
        tl.sum(o, axis=0),
        mask=col < logits_width,
    )


def tree_window_logits(
    *, state, pool, layer_id, ape, q_fp8, weights, logits, round_scale
):
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    rows = q_fp8.shape[0]
    assert tail_k.is_contiguous() and tail_score.is_contiguous()
    assert q_fp8.stride(2) == 1 and weights.stride(1) == 1 and logits.stride(1) == 1
    _tree_window_logits_kernel[(rows * state.window_pools,)](
        tail_k,
        tail_score,
        ape,
        state.pool_tokens,
        state.pool_cols,
        q_fp8,
        weights,
        logits,
        ape.stride(0),
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights.stride(0),
        logits.stride(0),
        logits.shape[1],
        POOLS=state.window_pools,
        KPOOL=state.kpool,
        HEAD_DIM=INDEX_HEAD_DIM,
        BLOCK_D=triton.next_power_of_2(INDEX_HEAD_DIM),
        HEADS=q_fp8.shape[1],
        BLOCK_H=triton.next_power_of_2(q_fp8.shape[1]),
        ROUND_SCALE=round_scale,
    )


@triton.jit
def _tree_commit_kernel(
    tail_k_ptr,
    tail_score_ptr,
    ape_ptr,
    req_ptr,
    write_start_ptr,
    tail_logical_start_ptr,
    write_loc_ptr,
    out_cache_loc_ptr,
    accept_index_ptr,
    accept_lens_ptr,
    buf_fp8_ptr,
    buf_fp32_ptr,
    ape_stride_0,
    write_loc_stride_0,
    accept_index_stride_0,
    N: tl.constexpr,
    PATH: tl.constexpr,
    BLOCK_PATH: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX_PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    PRESHUFFLE_TILE: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    MAX_CLOSED_POOLS: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    dim_mask = offs < HEAD_DIM
    cache_loc_0 = tl.load(out_cache_loc_ptr + b * N)
    if cache_loc_0 == 0:
        return

    req = tl.load(req_ptr + b).to(tl.int64)
    write_start = tl.load(write_start_ptr + b).to(tl.int64)
    # Ring position write_start + i takes the path's node at depth i, whose key the
    # verify left at write_start + node. Every key is read before any is written.
    steps = tl.arange(0, BLOCK_PATH)
    step_mask = steps < PATH
    rows = tl.load(
        accept_index_ptr + b * accept_index_stride_0 + steps, mask=step_mask, other=-1
    ).to(tl.int64)
    nodes = tl.where(rows >= 0, rows - b * N, steps)
    src = (req * TAIL_SIZE + (write_start + nodes) % TAIL_SIZE) * HEAD_DIM
    dst = (req * TAIL_SIZE + (write_start + steps) % TAIL_SIZE) * HEAD_DIM
    block_mask = step_mask[:, None] & dim_mask[None, :]
    keys = tl.load(tail_k_ptr + src[:, None] + offs[None, :], mask=block_mask)
    scores = tl.load(tail_score_ptr + src[:, None] + offs[None, :], mask=block_mask)
    tl.store(tail_k_ptr + dst[:, None] + offs[None, :], keys, mask=block_mask)
    tl.store(tail_score_ptr + dst[:, None] + offs[None, :], scores, mask=block_mask)

    # the pools the accepted tokens close, as the chain write closes them
    gate_n = tl.load(accept_lens_ptr + b).to(tl.int64)
    base_pool = write_start // POOL_SIZE
    n_pool = (write_start + gate_n) // POOL_SIZE - base_pool
    if n_pool == 0:
        return

    base0 = tl.load(tail_logical_start_ptr + b).to(tl.int64)
    for p in tl.static_range(0, MAX_CLOSED_POOLS):
        if p < n_pool:
            base = base0 + p * POOL_SIZE
            m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
            acc = tl.full((BLOCK_D,), 0.0, tl.float32)
            denom = tl.full((BLOCK_D,), 0.0, tl.float32)
            for slot in tl.static_range(0, POOL_SIZE):
                off = (req * TAIL_SIZE + (base + slot) % TAIL_SIZE) * HEAD_DIM + offs
                score = tl.load(tail_score_ptr + off, mask=dim_mask, other=0.0).to(
                    tl.float32
                )
                k_ld = tl.load(tail_k_ptr + off, mask=dim_mask, other=0.0).to(
                    tl.float32
                )
                score += tl.load(
                    ape_ptr + slot * ape_stride_0 + offs, mask=dim_mask, other=0.0
                ).to(tl.float32)
                new_m = tl.maximum(m, score)
                rescale = tl.exp(m - new_m)
                prob = tl.exp(score - new_m)
                denom = denom * rescale + prob
                acc = acc * rescale + k_ld * prob
                m = new_m

            quantized, scale = _hadamard_quantize_fp8(acc, denom, ROUND_SCALE)
            loc = tl.load(write_loc_ptr + b * write_loc_stride_0 + p)
            loc_page_index = loc // INDEX_PAGE_SIZE
            loc_token_offset_in_page = loc % INDEX_PAGE_SIZE
            out_k_offsets = _kpool_cache_k_offsets(
                loc_page_index,
                loc_token_offset_in_page,
                offs,
                BUF_NUMEL_PER_PAGE,
                HEAD_DIM,
                PRESHUFFLE_TILE,
            )
            out_s_offset = (
                loc_page_index * BUF_NUMEL_PER_PAGE // 4
                + S_OFFSET_NBYTES_IN_PAGE // 4
                + loc_token_offset_in_page
            )
            tl.store(buf_fp8_ptr + out_k_offsets, quantized, mask=dim_mask)
            tl.store(buf_fp32_ptr + out_s_offset, scale)


def tree_commit(
    *, pool, layer_id, ape, plan, accept_index, accept_lens, out_cache_loc, round_scale
) -> None:
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
    bs = accept_index.shape[0]
    n = plan.num_draft_tokens
    assert tail_k.is_contiguous() and tail_score.is_contiguous()
    assert accept_index.stride(1) == 1 and plan.write_loc.stride(1) == 1
    index_page_size = pool.index_page_size
    _tree_commit_kernel[(bs,)](
        tail_k,
        tail_score,
        ape,
        plan.req,
        plan.write_start,
        plan.tail_logical_start,
        plan.write_loc,
        out_cache_loc,
        accept_index,
        accept_lens,
        buf.view(torch.float8_e4m3fn),
        buf.view(torch.float32),
        ape.stride(0),
        plan.write_loc.stride(0),
        accept_index.stride(0),
        N=n,
        PATH=min(accept_index.shape[1], n),
        BLOCK_PATH=triton.next_power_of_2(min(accept_index.shape[1], n)),
        POOL_SIZE=pool.index_kpool,
        TAIL_SIZE=tail_k.shape[1],
        HEAD_DIM=INDEX_HEAD_DIM,
        BLOCK_D=triton.next_power_of_2(INDEX_HEAD_DIM),
        INDEX_PAGE_SIZE=index_page_size,
        BUF_NUMEL_PER_PAGE=buf.shape[1],
        PRESHUFFLE_TILE=_preshuffle_tile(),
        S_OFFSET_NBYTES_IN_PAGE=index_page_size * pool.index_head_dim,
        ROUND_SCALE=round_scale,
        MAX_CLOSED_POOLS=plan.write_loc.shape[1],
    )
