# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Gather a batch's FP8 E4M3 K/V pages into a compact BF16 paged cache (trtllm_mha, BF16 Q).

The InferenceX Ergo precision policy allows only a BF16 attention query, also in prefill.
trtllm-gen ships no context (prefill) cubin for a BF16 Q over FP8 K/V, so a global-layer
EXTEND that does not run on the generation kernels reads its K/V through this gather: every
page the batch's requests reference (``ceil(seq_len / page_size)`` per request) is copied
once, E4M3 -> BF16 (exact: every E4M3 value is a BF16 value, so the per-tensor K/V scales
stay in the BMM scales as for the FP8 cache), into a contiguous HND scratch cache, and a
block table that addresses the scratch pages is written next to it. trtllm-gen's BF16
context kernel then runs on (BF16 Q, scratch K/V) with the caller's sequence lengths.

One program per (request, page tile); the pages of request ``b`` land at scratch pages
``[page_offsets[b], page_offsets[b + 1])``, ``ceil(seq_lens_cpu[b] / page_size)`` pages.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_dequant_pages_kernel(
    k_src,
    v_src,
    k_dst,
    v_dst,
    block_tables,
    page_offsets,
    new_tables,
    src_stride_page,
    src_stride_head,
    src_stride_tok,
    bt_stride,
    nt_stride,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOK_BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)
    # Page counts come from the host lengths (page_offsets[b + 1] - page_offsets[b]),
    # so the writes stay inside the scratch sized from them.
    first = tl.load(page_offsets + b)
    n_pages = tl.load(page_offsets + b + 1) - first
    if j >= n_pages:
        return
    src_page = tl.load(block_tables + b.to(tl.int64) * bt_stride + j).to(tl.int64)
    dst_page = (first + j).to(tl.int64)
    tl.store(new_tables + b.to(tl.int64) * nt_stride + j, dst_page.to(tl.int32))
    toks = tl.arange(0, TOK_BLOCK)
    cols = tl.arange(0, HEAD_DIM)
    for h in tl.static_range(NUM_HEADS):
        for t0 in tl.static_range(0, PAGE_SIZE, TOK_BLOCK):
            t = t0 + toks
            src_off = (
                src_page * src_stride_page
                + h * src_stride_head
                + t[:, None].to(tl.int64) * src_stride_tok
                + cols[None, :]
            )
            dst_off = (
                (dst_page * NUM_HEADS + h) * (PAGE_SIZE * HEAD_DIM)
                + t[:, None].to(tl.int64) * HEAD_DIM
                + cols[None, :]
            )
            kk = tl.load(k_src + src_off)
            vv = tl.load(v_src + src_off)
            tl.store(k_dst + dst_off, kk.to(tl.bfloat16))
            tl.store(v_dst + dst_off, vv.to(tl.bfloat16))


def scratch_page_offsets(
    seq_lens_cpu: Sequence[int], page_size: int
) -> tuple[list, int]:
    """Exclusive prefix sum of the requests' page counts, and the total."""
    offsets, total = [], 0
    for s in seq_lens_cpu:
        offsets.append(total)
        total += (int(s) + page_size - 1) // page_size
    return offsets, total


def gather_dequant_fp8_pages(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: Sequence[int],
    *,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``k_cache`` / ``v_cache``: FP8 E4M3 HND paged views [pages, heads, page_size,
    head_dim] (any page / head / token strides, unit stride on head_dim; K and V share
    strides). ``block_tables`` [B, max_pages] int32, ``seq_lens`` [B] int32 KV lengths
    (device; the caller's attention reads them) and the same lengths on the host (they
    size the scratch and pick the pages). Returns (k_bf16, v_bf16, new_tables): the
    contiguous HND BF16 scratch [n_pages, heads, page_size, head_dim] (``out`` when given and
    large enough) and the [B, max_pages_used] int32 table into it."""
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.shape == v_cache.shape and k_cache.stride() == v_cache.stride()
    assert k_cache.stride(-1) == 1
    _, num_heads, page_size, head_dim = k_cache.shape
    batch = seq_lens.shape[0]
    assert len(seq_lens_cpu) == batch
    offsets, total = scratch_page_offsets(seq_lens_cpu, page_size)
    max_pages = max([(int(s) + page_size - 1) // page_size for s in seq_lens_cpu] + [1])
    dev = k_cache.device
    if out is not None and out[0].shape[0] >= total:
        k_dst, v_dst = out[0][: max(total, 1)], out[1][: max(total, 1)]
    else:
        shape = (max(total, 1), num_heads, page_size, head_dim)
        k_dst = torch.empty(shape, dtype=torch.bfloat16, device=dev)
        v_dst = torch.empty(shape, dtype=torch.bfloat16, device=dev)
    new_tables = torch.zeros((batch, max_pages), dtype=torch.int32, device=dev)
    if batch == 0 or total == 0:
        return k_dst, v_dst, new_tables
    # Pinned + non_blocking: a pageable host->device copy would make the host wait for
    # the stream to drain (one stall per global layer in prefill).
    page_offsets = torch.tensor(
        offsets + [total], dtype=torch.int32, pin_memory=True
    ).to(dev, non_blocking=True)
    tok_block = page_size if page_size * head_dim <= 8192 else max(1, 8192 // head_dim)
    _gather_dequant_pages_kernel[(batch, max_pages)](
        k_cache,
        v_cache,
        k_dst,
        v_dst,
        block_tables,
        page_offsets,
        new_tables,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_tables.stride(0),
        new_tables.stride(0),
        PAGE_SIZE=page_size,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        TOK_BLOCK=tok_block,
        num_warps=8,
    )
    return k_dst, v_dst, new_tables
