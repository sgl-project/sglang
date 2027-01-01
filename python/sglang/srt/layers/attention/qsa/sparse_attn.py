"""Validated sparse GQA operators migrated from the QSA reference branch."""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequant_compressed_kv_fp4,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_gfx1250_supported

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
# gfx1250, 2048 selected tokens a row: K/V rows read from the pool or a packed
# context, and a fresh prompt's own K/V rows.
_GFX1250_CONFIGS = [
    *_L20_CONFIGS[:3],
    (float("inf"), (32, 2, 3)),
]
_GFX1250_FRESH_CONFIGS = [
    *_L20_CONFIGS[:-1],
    (float("inf"), (32, 1, 2)),
]


@functools.lru_cache(maxsize=None)
def _config_table(fresh: bool = False):
    if is_gfx1250_supported():
        return _GFX1250_FRESH_CONFIGS if fresh else _GFX1250_CONFIGS
    return _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS


def _get_best_config(total_q: int, *, fresh: bool = False):
    """(BLOCK_N, num_warps, num_stages) for ``total_q`` query rows; ``fresh``:
    the K/V rows are the prompt's own, with no cached prefix."""
    if is_batch_invariant_mode_enabled():
        return (32, 4, 2)
    return next(cfg for limit, cfg in _config_table(fresh) if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        safe_next_max = tl.where(next_max > -float("inf"), next_max, 0.0)
        alpha = tl.math.exp2(max_value - safe_next_max)
        probabilities = tl.math.exp2(scores - safe_next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / tl.where(normalizer > 0.0, normalizer, 1.0)[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    out = torch.empty_like(q)
    if _use_sparse_prefill_tdm(q, k, v, out, indices, fresh=True):
        # One build whatever the dtype of the caller's bounds.
        cu_seqlens = cu_seqlens.to(torch.int32)
        return _sparse_prefill_tdm_module().sparse_prefill_tdm(
            q, k, v, out, indices, cu_seqlens, None, scale, max_q=max_seqlen_k
        )
    block_n, warps, stages = _get_best_config(total_q, fresh=True)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOT_INDICES: tl.constexpr,
):
    """One query row x one KV head group over its ``topk`` selected tokens.

    ``indices`` hold positions relative to row ``cu_k[batch]`` of ``k``/``v``
    (a packed context), or, with ``SLOT_INDICES``, rows of ``k``/``v`` itself
    (KV-pool slots; ``cu_k`` is unused)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if SLOT_INDICES:
        k_start = 0
    else:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.maximum(0, tl.minimum(topk, visible))
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        if SLOT_INDICES:
            # 64-bit: slot * sk_n overflows int32 on a pool of a few M tokens.
            token = token.to(tl.int64)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        # Direct callers and the KV pool can be FP8; packing uses Q's dtype.
        # QSA stores unscaled K/V, so a plain cast supports both callers.
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        safe_next_max = tl.where(next_max > -float("inf"), next_max, 0.0)
        alpha = tl.math.exp2(max_value - safe_next_max)
        probabilities = tl.math.exp2(scores - safe_next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / tl.where(normalizer > 0.0, normalizer, 1.0)[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


# SR0 varies per batch for the KV-shard scratch slot table; do not recompile on it.
@triton.jit(do_not_specialize=["TOTAL_K", "BS", "SR0"])
def _pack_qsa_prefill_kv(
    k,
    v,
    k_scales,
    v_scales,
    packed_k,
    packed_v,
    req_to_token,
    req_indices,
    cu_k,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SR0,
    SR1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TOTAL_K,
    BS,
    COMPACT: tl.constexpr,
    FP4: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    if COMPACT:
        valid = token < TOTAL_K
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = lo + BS
        steps = BS
        while steps > 0:
            mid = (lo + hi + 1) // 2
            start = tl.load(cu_k + mid).to(tl.int64)
            after = token >= start
            lo = tl.where(after, mid, lo)
            hi = tl.where(after, hi, mid - 1)
            steps = steps // 2
        start = tl.load(cu_k + lo, valid, 0).to(tl.int64)
        req = tl.load(req_indices + lo, valid, 0).to(tl.int64)
        token = token - start
        dst = offsets
    else:
        batch = tl.program_id(1)
        start = tl.load(cu_k + batch).to(tl.int64)
        end = tl.load(cu_k + batch + 1).to(tl.int64)
        valid = token < end - start
        req = tl.load(req_indices + batch).to(tl.int64)
        dst = start * HEADS * DIM + offsets
    head = offsets // DIM % HEADS
    dim = offsets % DIM
    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)
    if FP4:
        high = dim % 2 == 1
        sf = (slot * HEADS + head) * (DIM // 16) + dim // 16
        keys = dequant_compressed_kv_fp4(
            tl.load(k + slot * SK0 + head * SK1 + dim // 2 * SK2, valid, 0),
            high,
            tl.load(k_scales + sf, valid, 0),
        )
        values = dequant_compressed_kv_fp4(
            tl.load(v + slot * SV0 + head * SV1 + dim // 2 * SV2, valid, 0),
            high,
            tl.load(v_scales + sf, valid, 0),
        )
    else:
        keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)
        values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)
    tl.store(packed_k + dst, keys.to(packed_k.dtype.element_ty), valid)
    tl.store(packed_v + dst, values.to(packed_v.dtype.element_ty), valid)


def pack_qsa_prefill_kv(
    *,
    k,
    v,
    req_to_token,
    req_indices,
    cu_k,
    total_k,
    max_k,
    output_dtype=None,
    k_scales=None,
    v_scales=None,
):
    fp4 = k_scales is not None
    heads, dim = k.shape[1:]
    if fp4:
        assert output_dtype is not None
        assert k_scales.is_contiguous() and v_scales.is_contiguous()
        dim *= 2
    packed_k = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device
    )
    packed_v = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or v.dtype, device=v.device
    )
    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)
    compact = (
        max_k * batch_size > 2 * total_k and blocks_per_request * batch_size >= 4096
    )
    grid = (
        (triton.cdiv(total_k * heads * dim, 1024),)
        if compact
        else (blocks_per_request, batch_size)
    )
    _pack_qsa_prefill_kv[grid](
        k,
        v,
        k_scales if fp4 else k,
        v_scales if fp4 else v,
        packed_k,
        packed_v,
        req_to_token,
        req_indices,
        cu_k,
        *k.stride(),
        *v.stride(),
        *req_to_token.stride(),
        HEADS=heads,
        DIM=dim,
        BLOCK=1024,
        TOTAL_K=total_k,
        BS=batch_size,
        COMPACT=compact,
        FP4=fp4,
    )
    return packed_k, packed_v


def sparse_gqa_fwd_interface_triton_ck(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q: Optional[int] = None
):
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def sparse_gqa_packed_decode_triton(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Run one packed sparse-attention row per request without a host sync.

    Reuses the chunk-prefill kernel at a fixed query length of one, so graph
    capture never hits the ``.item()`` that the general interface needs to
    derive ``max_q``.
    """

    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(1, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_decode_split(
    q,
    k,
    v,
    req_to_token,
    row_req,
    indices,
    seq_lens,
    part_out,
    part_lse,
    scale,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    sr_m,
    si_m,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_LEN: tl.constexpr,
    BLOCK_ROWS: tl.constexpr = False,
    BLOCK_TOPK: tl.constexpr = 512,
    RATIO: tl.constexpr = 4,
):
    """One query row x one KV head group over one split of its selected tokens.

    ``indices`` are logical positions of the row's request (-1 or past
    ``seq_lens[row]`` is not attended); K/V are read in place from the pool
    through ``req_to_token[row_req[row]]``. Writes the split's normalized
    output and its log2-sum-exp for ``_sparse_gqa_decode_combine``.

    With ``BLOCK_ROWS`` the row holds the top-k's BLOCK_TOPK blocks instead, and
    token ``c`` is what ``expand_qsa_block_indices`` would write at column ``c``
    for a graph row (query position ``seq_len - 1``, ``min(seq_len // RATIO,
    BLOCK_TOPK)`` valid blocks first)."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    seq_len = tl.load(seq_lens + row)
    tail_start = (seq_len // RATIO) * RATIO
    expanded_end = tl.minimum(tail_start, BLOCK_TOPK * RATIO)
    req = tl.load(row_req + row).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + row * si_m
    slot_row = req_to_token + req * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    split_start = split * SPLIT_LEN
    for start in range(0, SPLIT_LEN, BLOCK_N):
        cols = split_start + start + offs_n
        if BLOCK_ROWS:
            block = tl.load(idx_row + cols // RATIO, mask=cols < expanded_end, other=-1)
            tail = tail_start + cols - expanded_end
            position = tl.where(
                cols < expanded_end,
                tl.where(block >= 0, block * RATIO + cols % RATIO, -1),
                tl.where(cols - expanded_end < RATIO - 1, tail, -1),
            )
        else:
            position = tl.load(idx_row + cols, mask=cols < topk, other=-1)
        valid = (position >= 0) & (position < seq_len)
        slot = tl.load(slot_row + position, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + slot[None, :] * sk_n + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + slot[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        # A split can start with no visible token; keep exp2 away from -inf - -inf.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.math.exp2(max_value - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_tokens = normalizer > 0
    denom = tl.where(has_tokens, normalizer, 1.0)
    lse = tl.where(has_tokens, max_value + tl.math.log2(denom), -float("inf"))
    tl.store(
        part_out + row * sp_m + heads[:, None] * sp_h + split * sp_s + offs_d[None, :],
        accumulator / denom[:, None],
        mask=head_mask[:, None],
    )
    tl.store(part_lse + row * sl_m + heads * sl_h + split, lse, mask=head_mask)


@triton.jit
def _sparse_gqa_decode_combine(
    part_out,
    part_lse,
    out,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    so_m,
    so_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    split_mask = offs_s < NUM_SPLITS
    lse = tl.load(
        part_lse + row * sl_m + head * sl_h + offs_s,
        mask=split_mask,
        other=-float("inf"),
    )
    top = tl.max(lse, 0)
    weights = tl.math.exp2(lse - tl.where(top == -float("inf"), 0.0, top))
    total = tl.sum(weights, 0)
    partial = tl.load(
        part_out + row * sp_m + head * sp_h + offs_s[:, None] * sp_s + offs_d[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    result = tl.sum(partial * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + row * so_m + head * so_h + offs_d, result)


@triton.jit
def _resolve_decode_slots(
    req_to_token,
    row_req,
    indices,
    seq_lens,
    slots,
    topk,
    sr_m,
    si_m,
    ss_m,
    BLOCK: tl.constexpr,
):
    """slots[row, j] = pool slot of row ``row``'s j-th selected position, -1 when not attended."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    seq_len = tl.load(seq_lens + row)
    req = tl.load(row_req + row).to(tl.int64)
    position = tl.load(indices + row * si_m + cols, mask=cols < topk, other=-1)
    valid = (position >= 0) & (position < seq_len)
    slot = tl.load(req_to_token + req * sr_m + position, mask=valid, other=-1)
    tl.store(slots + row * ss_m + cols, tl.where(valid, slot, -1), mask=cols < topk)


@triton.jit
def _sparse_gqa_decode_verify_t(
    q,
    k,
    v,
    slots,
    out,
    scale,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    ss_m,
    so_m,
    so_h,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MAIN_LEN: tl.constexpr,
    TAIL_N: tl.constexpr,
    TAIL_CNT: tl.constexpr,
    LAZY_TAU: tl.constexpr,
):
    """One query row and one KV head per program: attend the row's pool slots
    (``_resolve_decode_slots``, -1 where not attended) with an online softmax and
    write the normalized output. Scores are computed transposed (S^T = K . Q^T) so
    the warps split the keys of a tile instead of each warp recomputing the whole
    16-head score tile."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    slot_row = slots + row * ss_m
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    q_t = tl.trans(q_values)
    offs_n = tl.arange(0, BLOCK_N)
    if TAIL_CNT <= 4:
        # The few keys past the last full tile seed the running state (one key
        # at a time, no matrix op), so the main loop needs no trailing tile.
        max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
        accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
        tail_sum = tl.zeros([BLOCK_M], tl.float32)
        for j in tl.static_range(TAIL_CNT):
            s_j = tl.load(slot_row + MAIN_LEN + j)
            ok_j = s_j >= 0
            s_j = s_j.to(tl.int64)
            k_j = tl.load(k_base + s_j * sk_n + offs_d, mask=ok_j, other=0.0)
            v_j = tl.load(v_base + s_j * sv_n + offs_d, mask=ok_j, other=0.0)
            sc_j = tl.sum(
                q_values.to(tl.float32)
                * k_j.to(q_values.dtype).to(tl.float32)[None, :],
                1,
            )
            sc_j = tl.where(ok_j, sc_j, -float("inf"))
            next_max = tl.maximum(max_value, sc_j)
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            alpha = tl.math.exp2(max_value - safe_max)
            p_j = tl.math.exp2(sc_j - safe_max)
            tail_sum = tail_sum * alpha + p_j
            accumulator = (
                accumulator * alpha[:, None]
                + p_j[:, None] * v_j.to(q_values.dtype).to(tl.float32)[None, :]
            )
            max_value = next_max
        norm_t = tl.where(offs_n[:, None] == 0, tail_sum[None, :], 0.0)
    else:
        max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
        norm_t = tl.zeros([BLOCK_N, BLOCK_M], tl.float32)
        accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    # Full tiles: every column is below topk, so only the slot sign masks.
    for start in range(0, MAIN_LEN, BLOCK_N):
        cols = start + offs_n
        slot = tl.load(slot_row + cols)
        valid = slot >= 0
        slot = slot.to(tl.int64)
        keys = tl.load(
            k_base + slot[:, None] * sk_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + slot[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores_t = tl.where(valid[:, None], tl.dot(keys, q_t), -float("inf"))
        tile_max = tl.max(scores_t, 0)
        if LAZY_TAU > 0:
            # Keep the reference while no head's tile max rises more than
            # LAZY_TAU (log2) above it: P stays <= 2^LAZY_TAU. The test is the
            # same in every warp, so the rescale branch is workgroup-uniform.
            need = tl.max(tl.where(tile_max > max_value + LAZY_TAU, 1, 0), 0) > 0
            if need:
                next_max = tl.maximum(max_value, tile_max)
                safe_next = tl.where(next_max == -float("inf"), 0.0, next_max)
                alpha = tl.math.exp2(max_value - safe_next)
                norm_t = norm_t * alpha[None, :]
                accumulator = accumulator * alpha[:, None]
                max_value = next_max
            safe_max = tl.where(max_value == -float("inf"), 0.0, max_value)
            probabilities_t = tl.math.exp2(scores_t - safe_max[None, :])
            norm_t += probabilities_t
            accumulator = tl.dot(
                tl.trans(probabilities_t.to(values.dtype)), values, accumulator
            )
        else:
            next_max = tl.maximum(max_value, tile_max)
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            alpha = tl.math.exp2(max_value - safe_max)
            probabilities_t = tl.math.exp2(scores_t - safe_max[None, :])
            norm_t = norm_t * alpha[None, :] + probabilities_t
            accumulator = tl.dot(
                tl.trans(probabilities_t.to(values.dtype)),
                values,
                accumulator * alpha[:, None],
            )
            max_value = next_max
    normalizer = tl.sum(norm_t, 0)
    if TAIL_CNT > 4:
        # Remainder of the selection in narrow tiles.
        offs_r = tl.arange(0, TAIL_N)
        for start in tl.range(MAIN_LEN, topk, TAIL_N, num_stages=1):
            cols = start + offs_r
            slot = tl.load(slot_row + cols, mask=cols < topk, other=-1)
            valid = slot >= 0
            slot = slot.to(tl.int64)
            keys = tl.load(
                k_base + slot[:, None] * sk_n + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                v_base + slot[:, None] * sv_n + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(q_values.dtype)
            scores_t = tl.where(valid[:, None], tl.dot(keys, q_t), -float("inf"))
            next_max = tl.maximum(max_value, tl.max(scores_t, 0))
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            alpha = tl.math.exp2(max_value - safe_max)
            probabilities_t = tl.math.exp2(scores_t - safe_max[None, :])
            normalizer = normalizer * alpha + tl.sum(probabilities_t, 0)
            accumulator = tl.dot(
                tl.trans(probabilities_t.to(values.dtype)),
                values,
                accumulator * alpha[:, None],
            )
            max_value = next_max
    has_tokens = normalizer > 0
    denom = tl.where(has_tokens, normalizer, 1.0)
    tl.store(
        out + row * so_m + heads[:, None] * so_h + offs_d[None, :],
        (accumulator / denom[:, None]).to(out.dtype.element_ty),
        mask=head_mask[:, None],
    )


# Programs one split-K decode launch aims for: enough to spread a few rows'
# 2K-token selections over every CU without splitting below one key tile.
_DECODE_SPLIT_TARGET_PROGRAMS = 512
_RETUNED_DECODE_CONFIG = (32, 512, 4, 3)


@functools.lru_cache(maxsize=1)
def _is_gfx1250() -> bool:
    # The Qwen3.8 QSA decode paths here (the split-K decode config below, block rows,
    # the fused MTP lookup / capture) were tuned and validated on gfx1250.
    from sglang.srt.utils.device import is_hip

    return is_hip() and is_gfx1250_supported()


def _sparse_decode_retuned() -> bool:
    return _is_gfx1250()


QSA_BLOCK_RATIO = 4


def qsa_block_rows_enabled() -> bool:
    return _is_gfx1250() and _block_rows_reach_splitk()


@functools.lru_cache(maxsize=1)
def _block_rows_reach_splitk() -> bool:
    # Block rows are understood only by sparse_gqa_decode_splitk_triton: the decode
    # the backend takes on HIP unless the fused
    # FlyDSL decode (gfx950) applies first.
    from sglang.srt.utils.device import is_gfx95_supported, is_hip

    return is_hip() and not is_gfx95_supported()


def qsa_block_rows(block_indices: torch.Tensor) -> torch.Tensor:
    """The decode top-k's [rows, block_topk] blocks as block rows [rows, 1,
    block_topk]. The backend expands only [rows, block_topk] selections, so these
    reach ``sparse_gqa_decode_splitk_triton`` as they are, which expands them while
    it loads. Graph rows only: the expansion takes ``seq_len - 1`` as the query
    position and the top-k's ``min(seq_len // 4, block_topk)`` valid blocks first."""
    return block_indices.to(torch.int32).contiguous().unsqueeze(1)


def qsa_token_rows(indices: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """Block rows expanded to the token rows ``expand_qsa_block_indices`` writes;
    token rows as they are."""
    if indices.ndim != 3:
        return indices
    from sglang.srt.layers.attention.qsa.kernel import triton_expand_qsa_block_indices

    blocks = indices.view(indices.shape[0], indices.shape[2])
    seq_lens = seq_lens[: blocks.shape[0]].to(torch.int32)
    return triton_expand_qsa_block_indices(
        blocks,
        (seq_lens - 1).clamp_min(0),
        seq_lens,
        QSA_BLOCK_RATIO,
        blocks.shape[1] * QSA_BLOCK_RATIO,
    )


@functools.lru_cache(maxsize=None)
def _sparse_blocks_tdm_module():
    try:
        from sglang.srt.layers.attention.qsa import sparse_blocks_tdm
    except ImportError:  # Triton without Gluon's gfx1250 (cdna5) ops
        return None
    return sparse_blocks_tdm


def _pages_hold_blocks(page_size: Optional[int]) -> bool:
    # The kernel reads a block as one piece of the pool.
    return page_size is not None and page_size % QSA_BLOCK_RATIO == 0


def _use_sparse_decode_blocks_tdm(
    q, k_cache, v_cache, req_to_token, blocks, page_size
) -> bool:
    if not _is_gfx1250() or is_batch_invariant_mode_enabled():
        return False
    if not _pages_hold_blocks(page_size):
        return False
    tdm = _sparse_blocks_tdm_module()
    return (
        tdm is not None
        and q.shape[0] * k_cache.element_size() >= tdm.MIN_DECODE_ROW_BYTES
        and tdm.sparse_blocks_tdm_supported(q, k_cache, v_cache, req_to_token, blocks)
    )


def _split_outputs(q: torch.Tensor, num_splits: int):
    rows, num_q_heads, head_dim = q.shape
    part_out = torch.empty(
        (rows, num_q_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    part_lse = torch.empty(
        (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )
    return part_out, part_lse


def _combine_splits(part_out, part_lse, out):
    rows, num_q_heads, num_splits, head_dim = part_out.shape
    _sparse_gqa_decode_combine[(rows, num_q_heads)](
        part_out,
        part_lse,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out


def _launch_blocks_tdm(launch, args, out, **kwargs):
    """``launch`` over as many splits of a row's blocks as the GPU holds at once."""
    q, k_cache = args[:2]
    num_splits = _sparse_blocks_tdm_module().sparse_block_splits(q.shape[0], k_cache)
    if num_splits == 1:
        launch(*args, **kwargs, out=out, lse=None)
        return out
    part_out, part_lse = _split_outputs(q, num_splits)
    launch(*args, **kwargs, out=part_out, lse=part_lse)
    return _combine_splits(part_out, part_lse, out)


def sparse_gqa_decode_splitk_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    row_req_pool_indices,
    indices,
    seq_lens,
    scale,
    num_splits: Optional[int] = None,
    config: Optional[tuple] = None,
    page_size: Optional[int] = None,
):
    """Sparse GQA decode / verify over KV-pool slots, split over the selection.

    Row ``r`` attends the logical positions ``indices[r]`` of request
    ``row_req_pool_indices[r]`` that are ``>= 0`` and below ``seq_lens[r]``,
    reading K/V in place (no packed copy). The row's selection is split into
    ``num_splits`` chunks whose partial softmax results one combine pass merges,
    so a handful of rows still occupy the whole GPU.

    ``indices`` of shape [rows, 1, block_topk] are block rows
    (``qsa_block_rows``): the split kernel expands them while it loads.

    ``page_size``, in tokens, says that ``req_to_token`` maps every page of a request
    to a page of the pool; None where the caller does not know.

    On gfx1250, block rows of all but the smallest calls take the kernel of
    ``sparse_blocks_tdm`` where a page holds whole blocks. Other calls of at least 256
    rows that need no split resolve the selection to pool slots and attend it with a
    transposed-score kernel."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_rows = indices.ndim == 3
    if block_rows:
        indices = indices.view(indices.shape[0], indices.shape[2])
    block_topk = indices.shape[-1]
    topk = (
        block_topk * QSA_BLOCK_RATIO + QSA_BLOCK_RATIO - 1 if block_rows else block_topk
    )
    out = torch.empty_like(q)
    if rows == 0:
        return out
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert req_to_token.stride(-1) == 1
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    if (
        block_rows
        and config is None
        and num_splits is None
        and _use_sparse_decode_blocks_tdm(
            q, k_cache, v_cache, req_to_token, indices, page_size
        )
    ):
        return _launch_blocks_tdm(
            _sparse_blocks_tdm_module().launch_sparse_decode_blocks_tdm,
            (
                q,
                k_cache,
                v_cache,
                req_to_token,
                row_req_pool_indices,
                indices,
                seq_lens,
                scale,
            ),
            out,
        )
    retuned_launch = config is None and _sparse_decode_retuned()
    if retuned_launch:
        config = _RETUNED_DECODE_CONFIG
    # (key tile, target programs, num_warps, num_stages)
    block_n, target_programs, num_warps, num_stages = config or (
        64,
        _DECODE_SPLIT_TARGET_PROGRAMS,
        4,
        1,
    )
    num_tiles = triton.cdiv(topk, block_n)
    if num_splits is None:
        num_splits = triton.cdiv(target_programs, rows * num_kv_heads)
    num_splits = max(1, min(num_splits, num_tiles))
    tiles_per_split = triton.cdiv(num_tiles, num_splits)
    num_splits = triton.cdiv(num_tiles, tiles_per_split)
    # On gfx1250 with the default launch parameters, a call of >= 256 rows that needs
    # no split (under MTP: VERIFY and DRAFT_EXTEND; draft decode has fewer rows) takes
    # the transposed-score kernel. Explicit configs and smaller calls keep the split
    # launch below.
    if retuned_launch and rows >= 256 and num_splits == 1:
        if block_rows:
            # The same token rows the split kernel expands while it loads.
            indices = qsa_token_rows(indices.unsqueeze(1), seq_lens)
        # Resolve every selected position to its pool slot once, then attend
        # with the slot table and write bf16 directly (no combine launch).
        slots = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
        _resolve_decode_slots[(rows, triton.cdiv(topk, 1024))](
            req_to_token,
            row_req_pool_indices,
            indices,
            seq_lens,
            slots,
            topk,
            req_to_token.stride(0),
            indices.stride(0),
            slots.stride(0),
            BLOCK=1024,
            num_warps=4,
        )
        _sparse_gqa_decode_verify_t[(rows, num_kv_heads, 1)](
            q,
            k_cache,
            v_cache,
            slots,
            out,
            scale,
            topk,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            slots.stride(0),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_M=max(16, triton.next_power_of_2(group_size)),
            BLOCK_N=64,
            HEAD_DIM=head_dim,
            MAIN_LEN=(topk // 64) * 64,
            TAIL_N=16,
            TAIL_CNT=topk - (topk // 64) * 64,
            LAZY_TAU=8.0,
            num_warps=4,
            num_stages=3,
        )
        return out
    part_out, part_lse = _split_outputs(q, num_splits)
    _sparse_gqa_decode_split[(rows, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        part_out,
        part_lse,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        req_to_token.stride(0),
        indices.stride(0),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SPLIT_LEN=tiles_per_split * block_n,
        BLOCK_ROWS=block_rows,
        BLOCK_TOPK=block_topk,
        RATIO=QSA_BLOCK_RATIO,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return _combine_splits(part_out, part_lse, out)


# slot_rows and st_m vary per batch; do not recompile on them.
@triton.jit(do_not_specialize=["slot_rows", "st_m"])
def _resolve_prefill_slots(
    indices,
    slots,
    cu_q,
    slot_table,
    slot_rows,
    topk,
    width,
    si_m,
    ss_m,
    st_m,
    BLOCK: tl.constexpr,
):
    """``slots[row, j] = slot_table[entry % slot_rows, indices[row, j]]``, -1
    where the index is and from ``topk`` to ``width``; one program per query row
    of an entry."""
    entry = tl.program_id(1)
    q_start = tl.load(cu_q + entry)
    row = q_start + tl.program_id(0)
    if row >= tl.load(cu_q + entry + 1):
        return
    row = row.to(tl.int64)
    table_row = slot_table + (entry % slot_rows).to(tl.int64) * st_m
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        token = tl.load(indices + row * si_m + cols, mask=cols < topk, other=-1)
        slot = tl.load(table_row + token, mask=token >= 0, other=-1)
        tl.store(slots + row * ss_m + cols, slot, mask=cols < width)


@functools.lru_cache(maxsize=None)
def _sparse_prefill_tdm_module():
    try:
        from sglang.srt.layers.attention.qsa import sparse_prefill_tdm
    except ImportError:  # Triton without Gluon's gfx1250 (cdna5) ops
        return None
    return sparse_prefill_tdm


# From this many rows the TDM kernel is at least as fast as the table's tile, BLOCK_N 32
# above 128 rows, whose result it reproduces bit for bit.
_TDM_MIN_ROWS = 256
# The same for the BF16 K/V of fresh prompts, whose first rows see few tokens.
_TDM_MIN_FRESH_ROWS = 512


def _use_sparse_prefill_tdm(q, k_cache, v_cache, out, slots, *, fresh=False) -> bool:
    if (
        not _is_gfx1250()
        or q.shape[0] < (_TDM_MIN_FRESH_ROWS if fresh else _TDM_MIN_ROWS)
        or is_batch_invariant_mode_enabled()
    ):
        return False
    tdm = _sparse_prefill_tdm_module()
    return tdm is not None and tdm.sparse_prefill_tdm_supported(
        q, k_cache, v_cache, out, slots, fresh=fresh
    )


def _use_sparse_prefill_blocks_tdm(
    q, k_cache, v_cache, out, slot_table, indices, page_size
) -> bool:
    if (
        not _is_gfx1250()
        or not _pages_hold_blocks(page_size)
        or out.dtype != q.dtype
        or out.stride(-1) != 1
        or is_batch_invariant_mode_enabled()
        or indices.shape[1] != 512 * QSA_BLOCK_RATIO + QSA_BLOCK_RATIO - 1
    ):
        return False
    tdm = _sparse_blocks_tdm_module()
    return tdm is not None and tdm.sparse_blocks_tdm_supported(
        q, k_cache, v_cache, slot_table, indices[:, :512]
    )


def sparse_gqa_paged_prefill_triton(
    q,
    k_cache,
    v_cache,
    slot_table,
    indices,
    cu_q,
    kv_lens,
    scale,
    *,
    max_q,
    out=None,
    page_size: Optional[int] = None,
):
    """Chunk-prefill sparse attention that reads K/V in place from the KV pool.

    Same entry geometry as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_q`` and
    ``kv_lens`` per entry, ``indices`` are logical positions of the entry's
    request), but no packed copy of each request's context: entry ``e``'s
    position ``t`` is read from pool slot
    ``slot_table[e % slot_table.shape[0], t]``. Prefill CP passes two entries
    per request (zigzag prev blocks, then next blocks) over one table row per
    request. ``max_q`` is the longest entry's query count, from host lengths.
    The selected tokens, the current chunk's included, must already be in the
    pool. ``out``, shaped and typed like ``q``, receives the result; it must not
    overlap an input, nor an output gate the caller applies to it afterwards.
    ``page_size``, in tokens: every row of ``indices`` is what
    ``expand_qsa_block_indices`` writes for the row's position, and ``slot_table`` maps
    every page of a request to a page of the pool.

    The slots are resolved in a pass of their own: looking them up inside the
    attention loop puts a second dependent load in front of every K/V load and
    made the kernel 1.5x slower."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    if out is None:
        out = torch.empty_like(q)
    if total_q == 0 or num_entries == 0:
        return out
    indices = indices[:total_q]
    topk = indices.shape[-1]
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert slot_table.stride(-1) == 1
    if _use_sparse_prefill_blocks_tdm(
        q, k_cache, v_cache, out, slot_table, indices, page_size
    ):
        # One build for each number of splits whatever the dtype of the caller's bounds.
        cu_q, kv_lens = cu_q.to(torch.int32), kv_lens.to(torch.int32)
        return _launch_blocks_tdm(
            _sparse_blocks_tdm_module().launch_sparse_prefill_blocks_tdm,
            (q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale),
            out,
            max_q=max_q,
        )
    # For the TDM kernel's batches: rows of slots padded to its tiles, looked up in
    # tiles shorter than a row.
    width, block = topk, triton.next_power_of_2(topk)
    if _is_gfx1250() and total_q >= _TDM_MIN_ROWS:
        width, block = triton.cdiv(topk, 32) * 32, min(block, 1024)
    slots = torch.empty((total_q, width), dtype=slot_table.dtype, device=indices.device)
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        slots,
        cu_q,
        slot_table,
        slot_table.shape[0],
        topk,
        width,
        indices.stride(0),
        slots.stride(0),
        slot_table.stride(0),
        BLOCK=block,
        num_warps=4,
    )
    if _use_sparse_prefill_tdm(q, k_cache, v_cache, out, slots):
        return _sparse_prefill_tdm_module().sparse_prefill_tdm(
            q, k_cache, v_cache, out, slots, cu_q, kv_lens, scale, max_q=max_q
        )
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    _sparse_gqa_chunk_prefill[(max_q, num_entries * num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        slots,
        cu_q,
        cu_q,
        kv_lens,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        slots.stride(0),
        0,
        slots.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=True,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def precompile_sparse_gqa_paged_prefill(
    k_cache, v_cache, num_q_heads: int, head_dim: int, topk: int, q_dtype, offsets_dtype
) -> None:
    """Run every tile config of ``_get_best_config`` once, on rows that select nothing."""
    device = k_cache.device
    kv_lens = torch.zeros(1, dtype=torch.int32, device=device)
    slot_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    for total_q in [1] + [limit + 1 for limit, _ in _config_table()[:-1]]:
        sparse_gqa_paged_prefill_triton(
            torch.zeros((total_q, num_q_heads, head_dim), dtype=q_dtype, device=device),
            k_cache,
            v_cache,
            slot_table,
            torch.full((total_q, topk), -1, dtype=torch.int32, device=device),
            torch.tensor([0, total_q], dtype=offsets_dtype, device=device),
            kv_lens,
            1.0,
            max_q=total_q,
        )


def prewarm_sparse_prefill(k_cache, v_cache, *, num_q_heads, scale, page_size) -> int:
    """Launch once every build of the gfx1250 prefill attention that a batch can ask
    for: selected blocks of a cached context in each number of splits, and fresh prompts
    in each tile. Graph capture runs fresh prompts only, so the builds for a cached
    context would come while serving. Decode needs no prewarm: block rows exist only in
    graphs, whose capture builds them. Reads the pool, writes nothing to it. Returns the
    number of launches."""
    if not _is_gfx1250() or is_batch_invariant_mode_enabled():
        return 0
    device = k_cache.device
    num_kv_heads, head_dim = k_cache.shape[1:]

    def batch(rows):
        q = torch.zeros(
            (rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        indices = torch.zeros((rows, 2051), dtype=torch.int32, device=device)
        return q, indices, torch.tensor([0, rows], dtype=torch.int32, device=device)

    launches = 0
    tdm = _sparse_blocks_tdm_module()
    for rows in tdm.rows_for_every_block_split(k_cache) if tdm is not None else ():
        q, indices, cu_q = batch(rows)
        table = torch.zeros((1, rows), dtype=torch.int32, device=device)
        if not _use_sparse_prefill_blocks_tdm(
            q, k_cache, v_cache, q, table, indices, page_size
        ):
            break
        # A tensor of its own: Triton builds for the alignment of a pointer, too.
        kv_lens = torch.tensor([rows], dtype=torch.int32, device=device)
        sparse_gqa_paged_prefill_triton(
            q,
            k_cache,
            v_cache,
            table,
            indices,
            cu_q,
            kv_lens,
            scale,
            max_q=rows,
            page_size=page_size,
        )
        launches += 1
    tiles = [rows for rows, _ in _config_table(True) if rows < _TDM_MIN_FRESH_ROWS]
    for rows in (*tiles, _TDM_MIN_FRESH_ROWS - 1, _TDM_MIN_FRESH_ROWS):
        q, indices, cu_q = batch(rows)
        k = torch.zeros((rows, num_kv_heads, head_dim), dtype=q.dtype, device=device)
        sparse_gqa_fwd_interface_triton(q, k, k, rows, indices, cu_q, scale)
        launches += 1
    return launches


@triton.jit
def _topk_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _topk_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    FP4: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch is allocated in the query dtype, so an
    # FP8 pool is read as fp8 and stored as bf16. The QSA backend writes the pool
    # without per-tensor k/v scales (see set_kv_buffer calls in
    # qwen_sparse_attn_backend.py), so no scale is applied here either.
    out_dtype = out_k.dtype.element_ty
    if FP4:
        row = slots.to(tl.int64)[:, None] * heads + head
        code = row * (dim // 2) + dims[None, :] // 2
        sf = row * (dim // 16) + dims[None, :] // 16
        high = dims[None, :] % 2 == 1
        keys = dequant_compressed_kv_fp4(
            tl.load(k + code, mask=load_mask, other=0),
            high,
            tl.load(k_scales + sf, mask=load_mask, other=0),
        )
        values = dequant_compressed_kv_fp4(
            tl.load(v + code, mask=load_mask, other=0),
            high,
            tl.load(v_scales + sf, mask=load_mask, other=0),
        )
    else:
        keys = tl.load(k + src, mask=load_mask, other=0.0)
        values = tl.load(v + src, mask=load_mask, other=0.0)
    tl.store(out_k + dst, keys.to(out_dtype), mask=store_mask)
    tl.store(out_v + dst, values.to(out_dtype), mask=store_mask)


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _topk_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
    k_scales=None,
    v_scales=None,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are converted while gathering.

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    fp4 = k_scales is not None
    _, heads, dim = k.shape
    if fp4:
        assert k.is_contiguous() and v.is_contiguous()
        assert k_scales.is_contiguous() and v_scales.is_contiguous()
        dim *= 2
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        k_scales if fp4 else k,
        v_scales if fp4 else v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        FP4=fp4,
        num_warps=8,
    )


@triton.jit
def _fa3_page_table(
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    page_table,
    cache_seqlens,
    topk,
    width,
    req_stride,
    idx_stride,
    table_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row).to(tl.int64)
    positions = tl.load(
        indices + row.to(tl.int64) * idx_stride + cols, mask=cols < topk, other=-1
    )
    valid = (positions >= 0) & (positions < length)
    valid_i32 = valid.to(tl.int32)
    count = tl.sum(valid_i32, axis=0)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    table_row = page_table + row.to(tl.int64) * table_stride
    tl.store(table_row + tl.cumsum(valid_i32, axis=0) - 1, slots, mask=valid)
    tl.store(
        table_row + cols, tl.zeros_like(slots), mask=(cols >= count) & (cols < width)
    )
    tl.store(cache_seqlens + row, count)


def qwen_sparse_fa3_page_table_triton(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> None:
    """Page table for FA3 paged attention with page size 1 over the KV pool.

    ``indices`` int32 ``[rows, topk]`` holds request-relative positions; entry
    ``p`` of row ``r`` is valid when ``0 <= p < seq_lens[r]``. Row ``r`` of
    ``page_table`` (int32 ``[rows, width >= topk]``) receives the pool slots
    ``req_to_token[req_indices[r], p]`` of its valid entries, compacted in order,
    then zeros up to ``width``; ``cache_seqlens[r]`` (int32) receives the count.
    Unlike the packed path, valid entries need not be contiguous.
    """
    rows, topk = indices.shape
    width = page_table.shape[1]
    assert width >= topk and page_table.stride(1) == 1 and indices.stride(1) == 1
    if rows == 0:
        return
    _fa3_page_table[(rows,)](
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        page_table,
        cache_seqlens,
        topk,
        width,
        req_to_token.stride(0),
        indices.stride(0),
        page_table.stride(0),
        BLOCK=triton.next_power_of_2(width),
        num_warps=8,
    )


@triton.jit
def _gather_fp4_kv_paged(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    out_k,
    out_v,
    out_k_scales,
    out_v_scales,
    q,
    out_q,
    counts,
    q_stride_b,
    q_stride_h,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    page: tl.constexpr,
    stride: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    group: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
    BLOCK_GROUP: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(seq_lens + batch)
    if block == 0:
        if head == 0:
            count = 0
            for start in range(0, topk, BLOCK_COUNT):
                count_cols = start + tl.arange(0, BLOCK_COUNT)
                count_positions = tl.load(
                    indices + batch * idx_stride + count_cols,
                    mask=count_cols < topk,
                    other=-1,
                )
                count_valid = (count_positions >= 0) & (count_positions < length)
                count += tl.sum(count_valid.to(tl.int32), axis=0)
            tl.store(counts + batch, count)
        q_heads = head * group + tl.arange(0, BLOCK_GROUP)[:, None]
        q_dims = tl.arange(0, dim)[None, :]
        q_mask = q_heads < (head + 1) * group
        q_values = tl.load(
            q + batch.to(tl.int64) * q_stride_b + q_heads * q_stride_h + q_dims,
            mask=q_mask,
        )
        tl.store(
            out_q + (batch.to(tl.int64) * heads * group + q_heads) * dim + q_dims,
            tl.clamp(q_values.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv),
            mask=q_mask,
        )
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    req = tl.load(req_indices + batch)
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    ).to(tl.int64)
    src = (slots * heads + head)[:, None]
    rows = batch.to(tl.int64) * stride + cols
    token = rows % page
    dst = (((rows // page) * heads + head) * page + token)[:, None]
    load = valid[:, None]
    store = (cols < stride)[:, None]

    codes = tl.arange(0, dim // 2)[None, :]
    tl.store(
        out_k + dst * (dim // 2) + codes,
        tl.load(k + src * (dim // 2) + codes, mask=load, other=0),
        mask=store,
    )
    tl.store(
        out_v + dst * (dim // 2) + codes,
        tl.load(v + src * (dim // 2) + codes, mask=load, other=0),
        mask=store,
    )
    blocks = tl.arange(0, dim // 16)[None, :]
    tl.store(
        out_k_scales + dst * (dim // 16) + blocks,
        tl.load(k_scales + src * (dim // 16) + blocks, mask=load, other=0),
        mask=store,
    )
    lane = (token % 4)[:, None]
    tl.store(
        out_v_scales + (dst - lane) * (dim // 16) + blocks * 4 + lane,
        tl.load(v_scales + src * (dim // 16) + blocks, mask=load, other=0),
        mask=store,
    )


def qwen_sparse_fp4_kv_gather_paged_triton(
    k,
    v,
    k_scales,
    v_scales,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    out_k,
    out_v,
    out_k_scales,
    out_v_scales,
    q,
    out_q,
    counts,
    batch,
    topk,
    stride,
    page,
):
    _, heads, half_dim = k.shape
    dim = half_dim * 2
    group = q.shape[1] // heads
    assert stride % page == 0 and page % 4 == 0
    assert dim >= 64 and dim & (dim - 1) == 0
    assert q.shape[1] == heads * group and q.shape[2] == dim and q.stride(2) == 1
    assert out_q.is_contiguous() and out_q.dtype == torch.float8_e4m3fn
    assert out_q.shape == q.shape and counts.dtype == torch.int32
    assert q.shape[0] == batch and counts.shape[0] >= batch
    for t in (k, v, k_scales, v_scales, out_k, out_v, out_k_scales, out_v_scales):
        assert t.is_contiguous() and t.dtype == torch.uint8
    block_topk = 16
    _gather_fp4_kv_paged[(batch, heads, triton.cdiv(stride, block_topk))](
        k,
        v,
        k_scales,
        v_scales,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        out_k,
        out_v,
        out_k_scales,
        out_v_scales,
        q,
        out_q,
        counts,
        q.stride(0),
        q.stride(1),
        topk,
        heads,
        dim,
        page,
        stride,
        req_to_token.stride(0),
        indices.stride(0),
        group,
        BLOCK_TOPK=block_topk,
        BLOCK_COUNT=min(triton.next_power_of_2(topk), 1024),
        BLOCK_GROUP=max(triton.next_power_of_2(group), 2),
        num_warps=4,
    )


def qsa_mtp_fused_enabled() -> bool:
    return _is_gfx1250()


@triton.jit
def _mtp_lookup_kernel(
    Indices,
    CapturedLen,
    Requests,
    Positions,
    Out,
    stride_req,
    slot_offset,
    len_offset,
    FROZEN: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(Requests + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    frozen = tl.load(
        Indices + slot_offset + req * stride_req + cols, mask=cols < FROZEN, other=-1
    )
    count = tl.sum((frozen >= 0).to(tl.int32), axis=0)
    base = tl.load(CapturedLen + len_offset + req).to(tl.int64)
    current = tl.load(Positions + row).to(tl.int64)
    t = cols - count
    tail = base + t
    out = tl.where(cols < FROZEN, frozen, -1).to(tl.int64)
    out = tl.where((t >= 0) & (t < TAIL), tl.where(tail <= current, tail, -1), out)
    tl.store(
        Out + row.to(tl.int64) * (FROZEN + TAIL) + cols,
        out.to(Out.dtype.element_ty),
        mask=cols < FROZEN + TAIL,
    )


def qsa_mtp_lookup_triton(state, req_pool_indices, current_positions, layer_id):
    """`QSAMTPSharedSparseIndices.lookup` in one launch, with the same output."""
    slot = state.layer_slots[int(layer_id)]
    rows = req_pool_indices.numel()
    width = state.indices.shape[2]
    out = torch.empty(
        (rows, width), dtype=state.indices.dtype, device=state.indices.device
    )
    if rows == 0:
        return out
    _mtp_lookup_kernel[(rows,)](
        state.indices,
        state.captured_len,
        req_pool_indices.contiguous(),
        current_positions.contiguous(),
        out,
        state.indices.stride(1),
        slot * state.indices.stride(0),
        slot * state.captured_len.stride(0),
        FROZEN=width - state.tail_width,
        TAIL=state.tail_width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )
    return out


def qsa_mtp_lookup(sparse_backend, forward_batch, layer_id):
    """`lookup_mtp_sparse_indices` of the sparse backend in one launch."""
    metadata = sparse_backend.get_indexer_metadata(layer_id, forward_batch)
    positions = metadata.decode_logical_positions
    if positions is None:
        positions = metadata.get_seqlens_expanded() - 1
    return qsa_mtp_lookup_triton(
        sparse_backend._mtp_shared_sparse_indices,
        forward_batch.req_pool_indices,
        positions,
        layer_id,
    )


@triton.jit
def _mtp_capture_kernel(
    TopK,
    stride_topk,
    num_rows,
    ExtendLens,
    Accept,
    front_tokens,
    Requests,
    SeqLens,
    TokenToBatch,
    Indices,
    CapturedLen,
    stride_req,
    slot_offset,
    len_offset,
    trash_row,
    batch,
    HAS_ACCEPT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr = False,
    BLOCK_TOPK: tl.constexpr = 512,
    RATIO: tl.constexpr = 4,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_B)
    lens = tl.load(ExtendLens + offs, mask=offs < batch, other=0).to(tl.int64)
    block_end = tl.sum(tl.where(offs <= b, lens, 0), axis=0) - 1
    extend_len = tl.load(ExtendLens + b).to(tl.int64)
    anchor = block_end
    if HAS_ACCEPT:
        accepted = tl.load(Accept + b).to(tl.int64)
        anchor = block_end - (extend_len - front_tokens - accepted)
    anchor = tl.minimum(tl.maximum(anchor, 0), num_rows - 1)
    req = tl.load(Requests + b).to(tl.int64)
    dest = tl.where((extend_len > 0) & (req > 0), req, trash_row)
    seq = tl.load(SeqLens + tl.load(TokenToBatch + anchor).to(tl.int64))
    cols = tl.arange(0, BLOCK)
    if BLOCK_ROWS:
        # The anchor row expanded as in _sparse_gqa_decode_split.
        tail_start = (seq // RATIO) * RATIO
        expanded_end = tl.minimum(tail_start, BLOCK_TOPK * RATIO)
        block = tl.load(
            TopK + anchor * stride_topk + cols // RATIO,
            mask=cols < expanded_end,
            other=-1,
        )
        tail = tail_start + cols - expanded_end
        position = block * RATIO + cols % RATIO
        values = tl.where(
            cols < expanded_end,
            tl.where((block >= 0) & (position < seq), position, -1),
            tl.where((cols - expanded_end < RATIO - 1) & (tail < seq), tail, -1),
        )
    else:
        values = tl.load(TopK + anchor * stride_topk + cols, mask=cols < WIDTH)
    tl.store(
        Indices + slot_offset + dest * stride_req + cols,
        values.to(Indices.dtype.element_ty),
        mask=cols < WIDTH,
    )
    tl.store(CapturedLen + len_offset + dest, seq.to(CapturedLen.dtype.element_ty))


def qsa_mtp_capture(sparse_backend, topk_indices, forward_batch, layer_id, metadata):
    """The sparse backend's `capture_mtp_sparse_indices` for draft-extend rows laid
    out by extend lengths (graph replays and DRAFT_EXTEND_V2), in one launch.
    Returns False where the backend's own path must run instead."""
    if topk_indices.shape[0] == 0:
        return True
    if metadata is None:
        metadata = sparse_backend.get_indexer_metadata(layer_id, forward_batch)
    if not (metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2()):
        return False
    block_rows = topk_indices.dim() == 3
    if block_rows:
        topk_indices = topk_indices.view(topk_indices.shape[0], topk_indices.shape[2])
    if topk_indices.dim() != 2 or topk_indices.stride(1) != 1:
        return False
    state = sparse_backend._mtp_shared_sparse_indices
    bs = int(forward_batch.batch_size)
    requests = forward_batch.req_pool_indices
    if bs == 0 or requests.numel() < bs:
        return True
    extend_lens = sparse_backend._capture_extend_seq_lens(forward_batch)
    spec_info = forward_batch.spec_info
    accept = getattr(spec_info, "num_accept_tokens", None)
    has_accept = accept is not None and accept.numel() >= bs
    slot = state.layer_slots[int(layer_id)]
    block_topk = topk_indices.shape[1]
    width = (
        block_topk * QSA_BLOCK_RATIO + QSA_BLOCK_RATIO - 1 if block_rows else block_topk
    )
    _mtp_capture_kernel[(bs,)](
        topk_indices,
        topk_indices.stride(0),
        topk_indices.shape[0],
        extend_lens.contiguous(),
        accept.contiguous() if has_accept else extend_lens,
        int(spec_info.num_front_tokens) if has_accept else 0,
        requests.contiguous(),
        metadata.sequence_lengths.contiguous(),
        metadata.get_token_to_batch_idx().contiguous(),
        state.indices,
        state.captured_len,
        state.indices.stride(1),
        slot * state.indices.stride(0),
        slot * state.captured_len.stride(0),
        state.trash_row,
        bs,
        HAS_ACCEPT=has_accept,
        WIDTH=width,
        BLOCK_B=triton.next_power_of_2(bs),
        BLOCK=triton.next_power_of_2(width),
        BLOCK_ROWS=block_rows,
        BLOCK_TOPK=block_topk,
        RATIO=QSA_BLOCK_RATIO,
        num_warps=4,
    )
    return True


__all__ = [
    "pack_qsa_prefill_kv",
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_fa3_page_table_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_fp4_kv_gather_paged_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_decode_splitk_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_packed_decode_triton",
    "sparse_gqa_paged_prefill_triton",
]
