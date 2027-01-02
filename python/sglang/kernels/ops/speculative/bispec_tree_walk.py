# SPDX-License-Identifier: Apache-2.0
"""BiSpec GPU draft-tree walk, Top-2 logit-margin extraction, and tree packing.

Provides:
- :func:`bispec_top2_logits_summary`: L2-chunked Top-2 + margin extraction from
  dense ``[M, V]`` logits.
- :func:`bispec_filter_tree_walk`: CUDA-graph-safe greedy GPU tree walk with
  weakest-margin hedge tracking, dynamic EOS checks, bounded sibling traversal,
  validated per-output strides, and optional KV eviction mask generation.
- :func:`bispec_filter_tree_walk_stoch`: CUDA-graph-safe stochastic GPU tree
  walk consuming ``[sampled_id, q_chosen, p_top1, lse]`` summaries and emitting
  the strictly distribution-only ``min(p_top1)`` stopping signal.
- :func:`compute_prefix_mass`: vectorized GPU/CPU ancestor-support weights for
  ``FULL_MASK``, ``QLEN_ONLY``, and ``QLEN_ONLY_BITPACKING`` tree masks.
- :func:`prepend_pending_tree`: vectorized GPU/CPU splicing of per-request
  pending carry/suffix chains ahead of EAGLE draft candidate trees.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode


@triton.jit
def _l2_top2_chunk_stage1_kernel(
    logits_ptr,
    v1_ptr,
    i1_ptr,
    v2_ptr,
    i2_ptr,
    num_rows,
    vocab_chunk,
    total_tiles,
    num_tiles_launched,
    v_base,
    t_base,
    stride_m,
    stride_v,
    stride_tile,
    BLOCK_V: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    if pid_m >= num_rows:
        return
    val_ty: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    neg_inf = tl.full((), -float("inf"), dtype=val_ty)
    best_v1 = neg_inf
    best_i1 = tl.full((), 0x7FFFFFFF, dtype=tl.int32)
    best_v2 = neg_inf
    best_i2 = tl.full((), 0x7FFFFFFF, dtype=tl.int32)
    row_base = logits_ptr + pid_m.to(tl.int64) * stride_m
    v_range = tl.arange(0, BLOCK_V)

    for tile_idx in range(pid_t, total_tiles, num_tiles_launched):
        offs_local = tile_idx * BLOCK_V + v_range
        mask = offs_local < vocab_chunk
        offs = v_base + offs_local
        x = tl.load(
            row_base + offs_local.to(tl.int64) * stride_v,
            mask=mask,
            other=-float("inf"),
        ).to(val_ty)
        tb1 = tl.max(x, axis=0)
        ti1 = tl.min(tl.where(mask & (x == tb1), offs, 0x7FFFFFFF), axis=0)
        valid2 = mask & (offs != ti1)
        x2 = tl.where(valid2, x, neg_inf)
        tb2 = tl.max(x2, axis=0)
        ti2 = tl.min(tl.where(valid2 & (x2 == tb2), offs, 0x7FFFFFFF), axis=0)

        better1 = (ti1 != 0x7FFFFFFF) & (
            (best_i1 == 0x7FFFFFFF)
            | (tb1 > best_v1)
            | ((tb1 == best_v1) & (ti1 < best_i1))
        )
        dem_v = tl.where(better1, best_v1, tb1)
        dem_i = tl.where(better1, best_i1, ti1)
        best_v1 = tl.where(better1, tb1, best_v1)
        best_i1 = tl.where(better1, ti1, best_i1)

        better2a = (
            (dem_i != 0x7FFFFFFF)
            & (dem_i != best_i1)
            & (
                (best_i2 == 0x7FFFFFFF)
                | (dem_v > best_v2)
                | ((dem_v == best_v2) & (dem_i < best_i2))
            )
        )
        best_v2 = tl.where(better2a, dem_v, best_v2)
        best_i2 = tl.where(better2a, dem_i, best_i2)

        better2b = (
            (ti2 != 0x7FFFFFFF)
            & (ti2 != best_i1)
            & (
                (best_i2 == 0x7FFFFFFF)
                | (tb2 > best_v2)
                | ((tb2 == best_v2) & (ti2 < best_i2))
            )
        )
        best_v2 = tl.where(better2b, tb2, best_v2)
        best_i2 = tl.where(better2b, ti2, best_i2)

    out_off = pid_m.to(tl.int64) * stride_tile + (t_base + pid_t)
    tl.store(v1_ptr + out_off, best_v1)
    tl.store(i1_ptr + out_off, best_i1)
    tl.store(v2_ptr + out_off, best_v2)
    tl.store(i2_ptr + out_off, best_i2)


@triton.jit
def _l2_top2_merge_stage2_kernel(
    v1_ptr,
    i1_ptr,
    v2_ptr,
    i2_ptr,
    out_ptr,
    num_tiles,
    stride_tile,
    stride_out,
    BLOCK_T: tl.constexpr,
    OUT_F32: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid_m = tl.program_id(0)
    val_ty: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    neg_inf = tl.full((), -float("inf"), dtype=val_ty)
    zero_v = tl.full((), 0.0, dtype=val_ty)
    offs = tl.arange(0, BLOCK_T)
    mask = offs < num_tiles
    base = pid_m.to(tl.int64) * stride_tile + offs
    v1 = tl.load(v1_ptr + base, mask=mask, other=-float("inf")).to(val_ty)
    i1 = tl.load(i1_ptr + base, mask=mask, other=0x7FFFFFFF)
    v2 = tl.load(v2_ptr + base, mask=mask, other=-float("inf")).to(val_ty)
    i2 = tl.load(i2_ptr + base, mask=mask, other=0x7FFFFFFF)
    valid_t1 = mask & (i1 != 0x7FFFFFFF)
    g1 = tl.max(tl.where(valid_t1, v1, neg_inf), axis=0)
    gi1 = tl.min(tl.where(valid_t1 & (v1 == g1), i1, 0x7FFFFFFF), axis=0)
    cand_v = tl.where(i1 == gi1, v2, v1)
    cand_i = tl.where(i1 == gi1, i2, i1)
    valid_t2 = mask & (cand_i != 0x7FFFFFFF) & (cand_i != gi1)
    g2 = tl.max(tl.where(valid_t2, cand_v, neg_inf), axis=0)
    gi2 = tl.min(tl.where(valid_t2 & (cand_v == g2), cand_i, 0x7FFFFFFF), axis=0)
    row = out_ptr + pid_m.to(tl.int64) * stride_out
    if OUT_F32:
        margin = tl.where(g1 == g2, zero_v, g1 - g2)
        tl.store(row + 0, gi1.to(tl.float32))
        tl.store(row + 1, gi2.to(tl.float32))
        tl.store(row + 2, margin.to(tl.float32))
        tl.store(row + 3, g1.to(tl.float32))
    else:
        g1_f64 = g1.to(tl.float64)
        g2_f64 = g2.to(tl.float64)
        margin_f64 = tl.where(g1_f64 == g2_f64, 0.0, g1_f64 - g2_f64)
        tl.store(row + 0, gi1.to(tl.float64))
        tl.store(row + 1, gi2.to(tl.float64))
        tl.store(row + 2, margin_f64)
        tl.store(row + 3, g1_f64)


def bispec_top2_logits_summary(
    logits: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Extract ``[M, 4]`` ``[top1_id, top2_id, margin, top1_val]`` from ``[M, V]`` logits."""
    if out_dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"out_dtype must be torch.float32 or torch.float64, got {out_dtype}"
        )
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [M, V], got shape {tuple(logits.shape)}")
    num_rows, vocab_size = logits.shape
    if vocab_size < 2:
        raise ValueError(f"logits vocab_size must be >= 2, got {vocab_size}")
    if out_dtype == torch.float32 and vocab_size > (1 << 24):
        raise ValueError(
            f"float32 bispec_top2_logits_summary supports vocab_size <= {1 << 24} "
            f"(exact FP32 integer range), got {vocab_size}; use out_dtype=torch.float64."
        )
    if vocab_size > 0x7FFFFFFE:
        raise ValueError(f"logits vocab_size exceeds int32 range: {vocab_size}")
    dev = logits.device
    out = torch.empty((num_rows, 4), dtype=out_dtype, device=dev)
    if num_rows == 0:
        return out
    use_fp64 = logits.dtype == torch.float64
    val_dtype = torch.float64 if use_fp64 else torch.float32
    block_v = 1024
    total_tiles = triton.cdiv(vocab_size, block_v)
    # Cap grid.y <= 1024 (well under CUDA's 65535 grid.y limit and keeping Stage 2 BLOCK_T <= 1024).
    num_tiles_launched = min(total_tiles, 1024)
    block_t = max(64, 1 << (num_tiles_launched - 1).bit_length())
    v1_buf = torch.empty((num_rows, block_t), dtype=val_dtype, device=dev)
    i1_buf = torch.empty((num_rows, block_t), dtype=torch.int32, device=dev)
    v2_buf = torch.empty((num_rows, block_t), dtype=val_dtype, device=dev)
    i2_buf = torch.empty((num_rows, block_t), dtype=torch.int32, device=dev)

    _l2_top2_chunk_stage1_kernel[(num_rows, num_tiles_launched)](
        logits,
        v1_buf,
        i1_buf,
        v2_buf,
        i2_buf,
        num_rows,
        vocab_size,
        total_tiles,
        num_tiles_launched,
        0,
        0,
        logits.stride(0),
        logits.stride(1),
        v1_buf.stride(0),
        BLOCK_V=block_v,
        USE_FP64=use_fp64,
        num_warps=4,
    )
    _l2_top2_merge_stage2_kernel[(num_rows,)](
        v1_buf,
        i1_buf,
        v2_buf,
        i2_buf,
        out,
        num_tiles_launched,
        v1_buf.stride(0),
        out.stride(0),
        BLOCK_T=block_t,
        OUT_F32=(out_dtype == torch.float32),
        USE_FP64=use_fp64,
        num_warps=4,
    )
    return out


@triton.jit
def _bispec_filter_walk_kernel(
    top2_summary_ptr,
    draft_tokens_ptr,
    retrieve_next_token_ptr,
    retrieve_next_sibling_ptr,
    walk_cap_ptr,
    eos_tokens_ptr,
    num_eos,
    out_nodes_ptr,
    out_tokens_ptr,
    out_preds_ptr,
    out_walk_len_ptr,
    out_min_margin_ptr,
    out_weakest_loc_ptr,
    out_hedge_token_ptr,
    out_hedge_next_ptr,
    out_reached_eos_ptr,
    evict_mask_ptr,
    stride_sum_m,
    stride_rnt_b,
    stride_rns_b,
    stride_out_nodes_b,
    stride_out_tokens_b,
    stride_out_preds_b,
    TREE_WIDTH: tl.constexpr,
    MAX_WALK: tl.constexpr,
    MAX_EOS: tl.constexpr,
    MAX_SIBLINGS: tl.constexpr,
    WRITE_EVICT: tl.constexpr,
    USE_FP64_MARGIN: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_i64 = req_idx.to(tl.int64)
    base_tok = req_i64 * TREE_WIDTH
    if WRITE_EVICT:
        for u in range(TREE_WIDTH):
            tl.store(evict_mask_ptr + base_tok + u, 1)

    cap = tl.load(walk_cap_ptr + req_i64).to(tl.int64)
    if cap <= 0:
        tl.store(out_walk_len_ptr + req_i64, 0)
        tl.store(out_min_margin_ptr + req_i64, 99.0)
        tl.store(out_weakest_loc_ptr + req_i64, -1)
        tl.store(out_hedge_token_ptr + req_i64, -1)
        tl.store(out_hedge_next_ptr + req_i64, -1)
        tl.store(out_reached_eos_ptr + req_i64, 0)
        return

    base_rnt = req_i64 * stride_rnt_b
    base_rns = req_i64 * stride_rns_b
    base_out_nodes = req_i64 * stride_out_nodes_b
    base_out_tokens = req_i64 * stride_out_tokens_b
    base_out_preds = req_i64 * stride_out_preds_b

    eos_offs = tl.arange(0, MAX_EOS)
    eos_vals = tl.load(eos_tokens_ptr + eos_offs, mask=eos_offs < num_eos, other=-2).to(
        tl.int64
    )

    margin_ty: tl.constexpr = tl.float64 if USE_FP64_MARGIN else tl.float32
    cur = tl.full((), 0, dtype=tl.int32)
    walk_len = tl.full((), 0, dtype=tl.int32)
    min_margin = tl.full((), 99.0, dtype=margin_ty)
    weakest_loc = tl.full((), -1, dtype=tl.int32)
    weakest_node = tl.full((), -1, dtype=tl.int32)
    hedge_token = tl.full((), -1, dtype=tl.int64)
    hedge_next = tl.full((), -1, dtype=tl.int32)
    reached_eos = tl.full((), 0, dtype=tl.int32)
    active = tl.full((), 1, dtype=tl.int32)

    for step in range(MAX_WALK):
        if active != 0 and step < cap:
            row_ptr = top2_summary_ptr + (base_tok + cur) * stride_sum_m
            pred_tok = tl.load(row_ptr + 0).to(tl.int64)
            alt_tok = tl.load(row_ptr + 1).to(tl.int64)
            margin = tl.load(row_ptr + 2).to(margin_ty)
            cur_tok = tl.load(draft_tokens_ptr + base_tok + cur).to(tl.int64)

            tl.store(out_nodes_ptr + base_out_nodes + step, cur)
            tl.store(out_tokens_ptr + base_out_tokens + step, cur_tok.to(tl.int32))
            tl.store(out_preds_ptr + base_out_preds + step, pred_tok.to(tl.int32))
            if WRITE_EVICT:
                tl.store(evict_mask_ptr + base_tok + cur, 0)
            walk_len = step + 1

            if (step == 0) or (margin < min_margin):
                min_margin = margin
                weakest_loc = step
                weakest_node = cur
                hedge_token = alt_tok

            hit_eos = tl.sum(
                ((eos_offs < num_eos) & (eos_vals == pred_tok)).to(tl.int32), axis=0
            )
            if hit_eos > 0:
                reached_eos = 1
                active = 0
            elif walk_len.to(tl.int64) >= cap:
                active = 0
            else:
                child = tl.load(retrieve_next_token_ptr + base_rnt + cur).to(tl.int64)
                nxt = tl.full((), -1, dtype=tl.int32)
                for _ in range(MAX_SIBLINGS):
                    if child >= 0 and child < TREE_WIDTH and nxt == -1:
                        c_tok = tl.load(draft_tokens_ptr + base_tok + child).to(
                            tl.int64
                        )
                        if c_tok == pred_tok:
                            nxt = child.to(tl.int32)
                        else:
                            child = tl.load(
                                retrieve_next_sibling_ptr + base_rns + child
                            ).to(tl.int64)
                if nxt == -1:
                    active = 0
                else:
                    cur = nxt

    if weakest_node >= 0 and hedge_token >= 0:
        h_child = tl.load(retrieve_next_token_ptr + base_rnt + weakest_node).to(
            tl.int64
        )
        h_found = tl.full((), -1, dtype=tl.int32)
        for _ in range(MAX_SIBLINGS):
            if h_child >= 0 and h_child < TREE_WIDTH and h_found == -1:
                hc_tok = tl.load(draft_tokens_ptr + base_tok + h_child).to(tl.int64)
                if hc_tok == hedge_token:
                    h_found = h_child.to(tl.int32)
                else:
                    h_child = tl.load(
                        retrieve_next_sibling_ptr + base_rns + h_child
                    ).to(tl.int64)
        if h_found >= 0:
            hedge_next = tl.load(
                top2_summary_ptr + (base_tok + h_found) * stride_sum_m + 0
            ).to(tl.int32)

    tl.store(out_walk_len_ptr + req_i64, walk_len)
    tl.store(out_min_margin_ptr + req_i64, min_margin.to(tl.float32))
    tl.store(out_weakest_loc_ptr + req_i64, weakest_loc)
    tl.store(out_hedge_token_ptr + req_i64, hedge_token.to(tl.int32))
    tl.store(out_hedge_next_ptr + req_i64, hedge_next)
    tl.store(out_reached_eos_ptr + req_i64, reached_eos)


def _tensor_byte_range(t: torch.Tensor) -> tuple[int, int, int] | None:
    if t.numel() == 0:
        return None
    elem = t.element_size()
    base = t.data_ptr()
    lo = base
    hi = base + elem
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1 or stride == 0:
            continue
        span = (size - 1) * stride * elem
        if span > 0:
            hi += span
        else:
            lo += span
    return (t.device.index if t.is_cuda else -1, lo, hi)


def _coalesce_byte_layout(
    t: torch.Tensor,
) -> tuple[int, int, list[tuple[int, int]]]:
    """Return ``(min_base_addr, inner_chunk_bytes, outer_dims)`` for ``t``.

    Negative strides are normalized by shifting ``min_base_addr`` to the lowest
    addressed element so all remaining byte strides are strictly positive, then
    contiguous innermost dimensions are coalesced into ``inner_chunk_bytes``.
    ``outer_dims`` lists remaining ``(size, byte_stride)`` pairs sorted ascending.
    """
    elem = t.element_size()
    base = t.data_ptr()
    dims: list[tuple[int, int]] = []
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1 or stride == 0:
            continue
        byte_stride = stride * elem
        if byte_stride < 0:
            base += (size - 1) * byte_stride
            byte_stride = -byte_stride
        dims.append((size, byte_stride))
    dims.sort(key=lambda item: (item[1], item[0]))
    width = elem
    idx = 0
    while idx < len(dims) and dims[idx][1] == width:
        width *= dims[idx][0]
        idx += 1
    return base, width, dims[idx:]


def _enumerate_chunk_intervals(
    base: int, width: int, outer_dims: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Enumerate sorted non-empty byte intervals ``[lo, hi)`` for bounded outer dims."""
    addrs = [base]
    for size, byte_stride in outer_dims:
        addrs = [a + i * byte_stride for a in addrs for i in range(size)]
    addrs.sort()
    return [(a, a + width) for a in addrs]


_EXACT_OVERLAP_CHUNK_BUDGET = 4096


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff two tensors may share any physical storage byte.

    Uses strictly absolute byte addresses (``data_ptr()``) so separately
    wrapped/rebased views of the same physical allocation (e.g. DLPack imports)
    are never missed. Applies an O(1) enclosing-interval check, a coalesced-chunk
    GCD modular-residue check, and a bounded exact chunk-interval sweep (exact
    when combined outer chunks <= 4096, conservative ``True`` otherwise so real
    physical overlaps are never missed).
    """
    if a.device != b.device:
        return False
    ra = _tensor_byte_range(a)
    rb = _tensor_byte_range(b)
    if ra is None or rb is None:
        return False
    if ra[0] != rb[0] or not (ra[1] < rb[2] and rb[1] < ra[2]):
        return False
    base_a, wa, dims_a = _coalesce_byte_layout(a)
    base_b, wb, dims_b = _coalesce_byte_layout(b)
    all_outer = [s for _, s in dims_a] + [s for _, s in dims_b]
    if all_outer:
        g = math.gcd(*all_outer)
        if g > 0 and wa <= g and wb <= g:
            delta = (base_b - base_a) % g
            if wa <= delta and delta + wb <= g:
                return False
    count_a = math.prod(sz for sz, _ in dims_a) if dims_a else 1
    count_b = math.prod(sz for sz, _ in dims_b) if dims_b else 1
    if count_a + count_b <= _EXACT_OVERLAP_CHUNK_BUDGET:
        iv_a = _enumerate_chunk_intervals(base_a, wa, dims_a)
        iv_b = _enumerate_chunk_intervals(base_b, wb, dims_b)
        i = 0
        j = 0
        na = len(iv_a)
        nb = len(iv_b)
        while i < na and j < nb:
            a_lo, a_hi = iv_a[i]
            b_lo, b_hi = iv_b[j]
            if a_lo < b_hi and b_lo < a_hi:
                return True
            if a_hi <= b_hi:
                i += 1
            else:
                j += 1
        return False
    return True


def _validate_disjoint_walk_outputs(
    outputs: Sequence[tuple[str, torch.Tensor]],
    inputs: Sequence[tuple[str, torch.Tensor]],
) -> None:
    for i in range(len(outputs)):
        name_i, t_i = outputs[i]
        for j in range(i + 1, len(outputs)):
            name_j, t_j = outputs[j]
            if _tensors_overlap(t_i, t_j):
                raise ValueError(
                    f"out_bufs[{name_i!r}] and out_bufs[{name_j!r}] alias overlapping storage"
                )
        for in_name, t_in in inputs:
            if _tensors_overlap(t_i, t_in):
                raise ValueError(
                    f"out_bufs[{name_i!r}] aliases live input tensor {in_name!r}"
                )


def _validate_supplied_out_buf(
    out_bufs: dict[str, torch.Tensor] | None,
    key: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if out_bufs is None or key not in out_bufs:
        return None
    buf = out_bufs[key]
    if not isinstance(buf, torch.Tensor):
        raise ValueError(f"out_bufs[{key!r}] must be a Tensor, got {type(buf)}")
    if buf.device != device:
        raise ValueError(f"out_bufs[{key!r}] on device {buf.device}, expected {device}")
    if buf.dtype != dtype:
        raise ValueError(f"out_bufs[{key!r}] has dtype {buf.dtype}, expected {dtype}")
    if buf.ndim != len(shape):
        raise ValueError(
            f"out_bufs[{key!r}] has ndim {buf.ndim}, expected {len(shape)}"
        )
    if any(buf.shape[i] < shape[i] for i in range(len(shape))):
        raise ValueError(
            f"out_bufs[{key!r}] shape {tuple(buf.shape)} is smaller than required {shape}"
        )
    if buf.numel() > 0 and buf.stride(-1) != 1:
        raise ValueError(
            f"out_bufs[{key!r}] must have unit innermost stride, got strides {tuple(buf.stride())}"
        )
    if len(shape) == 2 and shape[0] > 1 and buf.stride(0) < shape[1]:
        raise ValueError(
            f"out_bufs[{key!r}] has overlapping rows for shape {shape}: "
            f"strides {tuple(buf.stride())}"
        )
    slices = tuple(slice(0, s) for s in shape)
    return buf[slices]


def _resolve_walk_outputs(
    out_bufs: dict[str, torch.Tensor] | None,
    out_specs: Sequence[tuple[str, tuple[int, ...], torch.dtype]],
    orig_inputs: Sequence[tuple[str, torch.Tensor]],
    bs: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Validate all caller-supplied output views against inputs BEFORE any allocation."""
    supplied: dict[str, torch.Tensor] = {}
    if out_bufs is not None:
        for key, shape, dtype in out_specs:
            view = _validate_supplied_out_buf(out_bufs, key, shape, dtype, device)
            if view is not None:
                supplied[key] = view
        if bs > 0 and supplied:
            _validate_disjoint_walk_outputs(list(supplied.items()), orig_inputs)

    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    resolved: dict[str, torch.Tensor] = dict(supplied)
    for key, shape, dtype in out_specs:
        if key not in resolved:
            buf = torch.empty(shape, dtype=dtype, device=device)
            if out_bufs is not None and not capturing:
                out_bufs[key] = buf
            resolved[key] = buf
    return resolved


_WALK_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def _validate_walk_inputs(
    summary: torch.Tensor,
    draft_tokens: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    walk_caps: torch.Tensor,
    eos_tokens: torch.Tensor,
    *,
    num_eos: int,
    tree_width: int,
    max_walk: int,
    max_siblings: int | None,
) -> tuple[
    int,
    torch.device,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Validate walk input contracts and return original active slices without copying."""
    if (
        tree_width <= 0
        or max_walk <= 0
        or (max_siblings is not None and max_siblings <= 0)
    ):
        raise ValueError(
            f"Expected positive tree_width/max_walk/max_siblings, got "
            f"{tree_width=}, {max_walk=}, {max_siblings=}"
        )
    if retrieve_next_token.ndim != 2 or retrieve_next_sibling.ndim != 2:
        raise ValueError(
            f"retrieve_next_token and retrieve_next_sibling must be 2D [bs, >=tree_width], "
            f"got {tuple(retrieve_next_token.shape)} and {tuple(retrieve_next_sibling.shape)}"
        )
    bs = int(retrieve_next_token.shape[0])
    dev = retrieve_next_token.device
    if not retrieve_next_token.is_cuda:
        raise ValueError(f"Tree walk inputs must be CUDA tensors, got device={dev}")
    for name, tensor in (
        ("summary", summary),
        ("draft_tokens", draft_tokens),
        ("retrieve_next_sibling", retrieve_next_sibling),
        ("walk_caps", walk_caps),
        ("eos_tokens", eos_tokens),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} on device {tensor.device}, expected {dev}")

    for name, tensor in (
        ("draft_tokens", draft_tokens),
        ("retrieve_next_token", retrieve_next_token),
        ("retrieve_next_sibling", retrieve_next_sibling),
        ("walk_caps", walk_caps),
        ("eos_tokens", eos_tokens),
    ):
        if tensor.dtype not in _WALK_INT_DTYPES:
            raise ValueError(
                f"{name} must have signed integer dtype in {_WALK_INT_DTYPES}, "
                f"got dtype={tensor.dtype}"
            )

    if retrieve_next_token.shape[1] < tree_width:
        raise ValueError(
            f"retrieve_next_token width={retrieve_next_token.shape[1]} < tree_width={tree_width}"
        )
    if (
        retrieve_next_sibling.shape[0] < bs
        or retrieve_next_sibling.shape[1] < tree_width
    ):
        raise ValueError(
            f"retrieve_next_sibling shape {tuple(retrieve_next_sibling.shape)} is smaller "
            f"than required ({bs}, {tree_width})"
        )
    if walk_caps.ndim != 1 or walk_caps.shape[0] < bs:
        raise ValueError(
            f"walk_caps must be 1D with length >= {bs}, got shape {tuple(walk_caps.shape)}"
        )
    if eos_tokens.ndim != 1:
        raise ValueError(f"eos_tokens must be 1D, got shape {tuple(eos_tokens.shape)}")
    if num_eos < 0 or eos_tokens.shape[0] < num_eos:
        raise ValueError(
            f"num_eos={num_eos} out of bounds for eos_tokens shape {tuple(eos_tokens.shape)}"
        )
    if summary.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"summary must be float32 or float64, got dtype={summary.dtype}"
        )
    if summary.ndim == 2:
        if summary.shape[1] != 4 or summary.shape[0] < bs * tree_width:
            raise ValueError(
                f"2D summary must have shape [>={bs * tree_width}, 4], got {tuple(summary.shape)}"
            )
        summary_orig = summary[: bs * tree_width]
    elif summary.ndim == 3:
        if (
            summary.shape[0] < bs
            or summary.shape[1] != tree_width
            or summary.shape[2] != 4
        ):
            raise ValueError(
                f"3D summary must have shape [>={bs}, {tree_width}, 4], got {tuple(summary.shape)}"
            )
        summary_orig = summary[:bs]
    else:
        raise ValueError(
            f"summary must be 2D [bs*W, 4] or 3D [bs, W, 4], got shape {tuple(summary.shape)}"
        )

    if draft_tokens.ndim == 1:
        if draft_tokens.shape[0] < bs * tree_width:
            raise ValueError(
                f"1D draft_tokens length={draft_tokens.shape[0]} < bs*tree_width={bs * tree_width}"
            )
        draft_orig = draft_tokens[: bs * tree_width]
    elif draft_tokens.ndim == 2:
        if draft_tokens.shape[0] < bs or draft_tokens.shape[1] != tree_width:
            raise ValueError(
                f"2D draft_tokens must have shape [>={bs}, {tree_width}], got {tuple(draft_tokens.shape)}"
            )
        draft_orig = draft_tokens[:bs]
    else:
        raise ValueError(
            f"draft_tokens must be 1D [bs*W] or 2D [bs, W], got shape {tuple(draft_tokens.shape)}"
        )

    rnt_orig = retrieve_next_token[:bs, :tree_width]
    rns_orig = retrieve_next_sibling[:bs, :tree_width]
    caps_orig = walk_caps[:bs]
    eos_orig = eos_tokens[:num_eos]
    return (
        bs,
        dev,
        summary_orig,
        draft_orig,
        rnt_orig,
        rns_orig,
        caps_orig,
        eos_orig,
    )


def _normalize_walk_inputs(
    bs: int,
    tree_width: int,
    summary_orig: torch.Tensor,
    draft_orig: torch.Tensor,
    rnt_orig: torch.Tensor,
    rns_orig: torch.Tensor,
    caps_orig: torch.Tensor,
    eos_orig: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Normalize validated active walk slices into kernel-compatible layouts."""
    if summary_orig.ndim == 3:
        summary_2d = summary_orig.contiguous().view(bs * tree_width, 4)
    else:
        summary_2d = (
            summary_orig if summary_orig.is_contiguous() else summary_orig.contiguous()
        )
    if draft_orig.ndim == 2:
        draft_1d = draft_orig.contiguous().view(bs * tree_width)
    else:
        draft_1d = draft_orig if draft_orig.is_contiguous() else draft_orig.contiguous()
    rnt_in = rnt_orig if rnt_orig.stride(-1) == 1 else rnt_orig.contiguous()
    rns_in = rns_orig if rns_orig.stride(-1) == 1 else rns_orig.contiguous()
    caps_in = caps_orig if caps_orig.is_contiguous() else caps_orig.contiguous()
    eos_in = eos_orig if eos_orig.is_contiguous() else eos_orig.contiguous()
    return summary_2d, draft_1d, rnt_in, rns_in, caps_in, eos_in


def bispec_filter_tree_walk(
    top2_summary: torch.Tensor,
    draft_tokens: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    walk_caps: torch.Tensor,
    eos_tokens: torch.Tensor,
    *,
    num_eos: int,
    tree_width: int,
    max_walk: int = 16,
    max_siblings: int | None = None,
    return_hedge_next: bool = False,
    return_evict_mask: bool = False,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Walk greedy narrow-view predictions along each request's draft tree on GPU.

    Accepts both ``float32`` and ``float64`` ``top2_summary`` tensors of shape
    ``[bs * tree_width, 4]`` or ``[bs, tree_width, 4]``.
    """
    bs, dev, sum_orig, draft_orig, rnt_orig, rns_orig, caps_orig, eos_orig = (
        _validate_walk_inputs(
            top2_summary,
            draft_tokens,
            retrieve_next_token,
            retrieve_next_sibling,
            walk_caps,
            eos_tokens,
            num_eos=num_eos,
            tree_width=tree_width,
            max_walk=max_walk,
            max_siblings=max_siblings,
        )
    )

    out_specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("nodes", (bs, max_walk), torch.int32),
        ("tokens", (bs, max_walk), torch.int32),
        ("preds", (bs, max_walk), torch.int32),
        ("walk_len", (bs,), torch.int32),
        ("min_margin", (bs,), torch.float32),
        ("weakest_loc", (bs,), torch.int32),
        ("hedge_token", (bs,), torch.int32),
        ("hedge_next", (bs,), torch.int32),
        ("reached_eos", (bs,), torch.int32),
    ]
    if return_evict_mask:
        out_specs.append(("evict_mask", (bs * tree_width,), torch.uint8))
    resolved = _resolve_walk_outputs(
        out_bufs,
        out_specs,
        [
            ("top2_summary", sum_orig),
            ("draft_tokens", draft_orig),
            ("retrieve_next_token", rnt_orig),
            ("retrieve_next_sibling", rns_orig),
            ("walk_caps", caps_orig),
            ("eos_tokens", eos_orig),
        ],
        bs,
        dev,
    )
    out_nodes = resolved["nodes"]
    out_tokens = resolved["tokens"]
    out_preds = resolved["preds"]
    out_walk_len = resolved["walk_len"]
    out_min_margin = resolved["min_margin"]
    out_weakest_loc = resolved["weakest_loc"]
    out_hedge_token = resolved["hedge_token"]
    out_hedge_next = resolved["hedge_next"]
    out_reached_eos = resolved["reached_eos"]
    out_evict = resolved["evict_mask"] if return_evict_mask else out_walk_len

    if bs > 0:
        summary_2d, draft_1d, rnt_in, rns_in, caps_in, eos_in = _normalize_walk_inputs(
            bs,
            tree_width,
            sum_orig,
            draft_orig,
            rnt_orig,
            rns_orig,
            caps_orig,
            eos_orig,
        )
        max_eos_pow2 = max(8, 1 << (max(1, num_eos) - 1).bit_length())
        tree_pow2 = max(16, 1 << (max(1, tree_width) - 1).bit_length())
        eff_siblings = (
            tree_pow2 if max_siblings is None else max(max_siblings, tree_width)
        )
        _bispec_filter_walk_kernel[(bs,)](
            summary_2d,
            draft_1d,
            rnt_in,
            rns_in,
            caps_in,
            eos_in,
            num_eos,
            out_nodes,
            out_tokens,
            out_preds,
            out_walk_len,
            out_min_margin,
            out_weakest_loc,
            out_hedge_token,
            out_hedge_next,
            out_reached_eos,
            out_evict,
            summary_2d.stride(0),
            rnt_in.stride(0),
            rns_in.stride(0),
            out_nodes.stride(0),
            out_tokens.stride(0),
            out_preds.stride(0),
            TREE_WIDTH=tree_width,
            MAX_WALK=max_walk,
            MAX_EOS=max_eos_pow2,
            MAX_SIBLINGS=eff_siblings,
            WRITE_EVICT=return_evict_mask,
            USE_FP64_MARGIN=(summary_2d.dtype == torch.float64),
            num_warps=1,
        )

    ret: list[torch.Tensor] = [
        out_nodes,
        out_tokens,
        out_preds,
        out_walk_len,
        out_min_margin,
        out_weakest_loc,
        out_hedge_token,
        out_reached_eos,
    ]
    if return_hedge_next:
        ret.append(out_hedge_next)
    if return_evict_mask:
        ret.append(out_evict)
    return tuple(ret)


@triton.jit
def _bispec_filter_walk_stoch_kernel(
    stoch_summary_ptr,
    draft_tokens_ptr,
    retrieve_next_token_ptr,
    retrieve_next_sibling_ptr,
    walk_cap_ptr,
    eos_tokens_ptr,
    num_eos,
    out_nodes_ptr,
    out_tokens_ptr,
    out_preds_ptr,
    out_q_chosen_ptr,
    out_walk_len_ptr,
    out_min_ptop1_ptr,
    out_min_qch_ptr,
    out_reached_eos_ptr,
    evict_mask_ptr,
    stride_sum_m,
    stride_rnt_b,
    stride_rns_b,
    stride_out_nodes_b,
    stride_out_tokens_b,
    stride_out_preds_b,
    stride_out_qch_b,
    TREE_WIDTH: tl.constexpr,
    MAX_WALK: tl.constexpr,
    MAX_EOS: tl.constexpr,
    MAX_SIBLINGS: tl.constexpr,
    WRITE_EVICT: tl.constexpr,
):
    """GPU-native stochastic tree walk returning q_chosen and unbiased min(p_top1)."""
    req_idx = tl.program_id(0)
    req_i64 = req_idx.to(tl.int64)
    base_tok = req_i64 * TREE_WIDTH
    if WRITE_EVICT:
        for u in range(TREE_WIDTH):
            tl.store(evict_mask_ptr + base_tok + u, 1)

    cap = tl.load(walk_cap_ptr + req_i64).to(tl.int64)
    if cap <= 0:
        tl.store(out_walk_len_ptr + req_i64, 0)
        tl.store(out_min_ptop1_ptr + req_i64, 99.0)
        tl.store(out_min_qch_ptr + req_i64, 99.0)
        tl.store(out_reached_eos_ptr + req_i64, 0)
        return

    base_rnt = req_i64 * stride_rnt_b
    base_rns = req_i64 * stride_rns_b
    base_out_nodes = req_i64 * stride_out_nodes_b
    base_out_tokens = req_i64 * stride_out_tokens_b
    base_out_preds = req_i64 * stride_out_preds_b
    base_out_qch = req_i64 * stride_out_qch_b

    eos_offs = tl.arange(0, MAX_EOS)
    eos_vals = tl.load(eos_tokens_ptr + eos_offs, mask=eos_offs < num_eos, other=-2).to(
        tl.int64
    )

    cur = tl.full((), 0, dtype=tl.int32)
    walk_len = tl.full((), 0, dtype=tl.int32)
    min_ptop1 = tl.full((), 99.0, dtype=tl.float32)
    min_qch = tl.full((), 99.0, dtype=tl.float32)
    reached_eos = tl.full((), 0, dtype=tl.int32)
    active = tl.full((), 1, dtype=tl.int32)

    for step in range(MAX_WALK):
        if active != 0 and step < cap:
            row_ptr = stoch_summary_ptr + (base_tok + cur) * stride_sum_m
            pred_tok = tl.load(row_ptr + 0).to(tl.int64)
            qch_val = tl.load(row_ptr + 1).to(tl.float64)
            ptop1_val = tl.load(row_ptr + 2).to(tl.float32)
            cur_tok = tl.load(draft_tokens_ptr + base_tok + cur).to(tl.int64)

            tl.store(out_nodes_ptr + base_out_nodes + step, cur)
            tl.store(out_tokens_ptr + base_out_tokens + step, cur_tok.to(tl.int32))
            tl.store(out_preds_ptr + base_out_preds + step, pred_tok.to(tl.int32))
            tl.store(out_q_chosen_ptr + base_out_qch + step, qch_val)
            if WRITE_EVICT:
                tl.store(evict_mask_ptr + base_tok + cur, 0)
            walk_len = step + 1

            if ptop1_val < min_ptop1:
                min_ptop1 = ptop1_val
            qch_f32 = qch_val.to(tl.float32)
            if qch_f32 < min_qch:
                min_qch = qch_f32

            hit_eos = tl.sum(
                ((eos_offs < num_eos) & (eos_vals == pred_tok)).to(tl.int32), axis=0
            )
            if hit_eos > 0:
                reached_eos = 1
                active = 0
            elif walk_len.to(tl.int64) >= cap:
                active = 0
            else:
                child = tl.load(retrieve_next_token_ptr + base_rnt + cur).to(tl.int64)
                nxt = tl.full((), -1, dtype=tl.int32)
                for _ in range(MAX_SIBLINGS):
                    if child >= 0 and child < TREE_WIDTH and nxt == -1:
                        c_tok = tl.load(draft_tokens_ptr + base_tok + child).to(
                            tl.int64
                        )
                        if c_tok == pred_tok:
                            nxt = child.to(tl.int32)
                        else:
                            child = tl.load(
                                retrieve_next_sibling_ptr + base_rns + child
                            ).to(tl.int64)
                if nxt == -1:
                    active = 0
                else:
                    cur = nxt

    tl.store(out_walk_len_ptr + req_i64, walk_len)
    tl.store(out_min_ptop1_ptr + req_i64, min_ptop1)
    tl.store(out_min_qch_ptr + req_i64, min_qch)
    tl.store(out_reached_eos_ptr + req_i64, reached_eos)


def bispec_filter_tree_walk_stoch(
    stoch_summary: torch.Tensor,
    draft_tokens: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    walk_caps: torch.Tensor,
    eos_tokens: torch.Tensor,
    *,
    num_eos: int,
    tree_width: int,
    max_walk: int = 16,
    max_siblings: int | None = None,
    return_evict_mask: bool = False,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Walk stochastic narrow-view samples along each request's draft tree on GPU.

    ``stoch_summary`` has shape ``[bs * tree_width, 4]`` or ``[bs, tree_width, 4]``
    (``float32`` or ``float64``) storing ``[sampled_id, q_chosen, p_top1, lse]``.
    """
    bs, dev, sum_orig, draft_orig, rnt_orig, rns_orig, caps_orig, eos_orig = (
        _validate_walk_inputs(
            stoch_summary,
            draft_tokens,
            retrieve_next_token,
            retrieve_next_sibling,
            walk_caps,
            eos_tokens,
            num_eos=num_eos,
            tree_width=tree_width,
            max_walk=max_walk,
            max_siblings=max_siblings,
        )
    )

    out_specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("nodes", (bs, max_walk), torch.int32),
        ("tokens", (bs, max_walk), torch.int32),
        ("preds", (bs, max_walk), torch.int32),
        ("q_chosen", (bs, max_walk), torch.float64),
        ("walk_len", (bs,), torch.int32),
        ("min_ptop1", (bs,), torch.float32),
        ("min_q_chosen", (bs,), torch.float32),
        ("reached_eos", (bs,), torch.int32),
    ]
    if return_evict_mask:
        out_specs.append(("evict_mask", (bs * tree_width,), torch.uint8))
    resolved = _resolve_walk_outputs(
        out_bufs,
        out_specs,
        [
            ("stoch_summary", sum_orig),
            ("draft_tokens", draft_orig),
            ("retrieve_next_token", rnt_orig),
            ("retrieve_next_sibling", rns_orig),
            ("walk_caps", caps_orig),
            ("eos_tokens", eos_orig),
        ],
        bs,
        dev,
    )
    out_nodes = resolved["nodes"]
    out_tokens = resolved["tokens"]
    out_preds = resolved["preds"]
    out_q_chosen = resolved["q_chosen"]
    out_walk_len = resolved["walk_len"]
    out_min_ptop1 = resolved["min_ptop1"]
    out_min_qch = resolved["min_q_chosen"]
    out_reached_eos = resolved["reached_eos"]
    out_evict = resolved["evict_mask"] if return_evict_mask else out_walk_len

    if bs > 0:
        summary_2d, draft_1d, rnt_in, rns_in, caps_in, eos_in = _normalize_walk_inputs(
            bs,
            tree_width,
            sum_orig,
            draft_orig,
            rnt_orig,
            rns_orig,
            caps_orig,
            eos_orig,
        )
        max_eos_pow2 = max(8, 1 << (max(1, num_eos) - 1).bit_length())
        tree_pow2 = max(16, 1 << (max(1, tree_width) - 1).bit_length())
        eff_siblings = (
            tree_pow2 if max_siblings is None else max(max_siblings, tree_width)
        )
        _bispec_filter_walk_stoch_kernel[(bs,)](
            summary_2d,
            draft_1d,
            rnt_in,
            rns_in,
            caps_in,
            eos_in,
            num_eos,
            out_nodes,
            out_tokens,
            out_preds,
            out_q_chosen,
            out_walk_len,
            out_min_ptop1,
            out_min_qch,
            out_reached_eos,
            out_evict,
            summary_2d.stride(0),
            rnt_in.stride(0),
            rns_in.stride(0),
            out_nodes.stride(0),
            out_tokens.stride(0),
            out_preds.stride(0),
            out_q_chosen.stride(0),
            TREE_WIDTH=tree_width,
            MAX_WALK=max_walk,
            MAX_EOS=max_eos_pow2,
            MAX_SIBLINGS=eff_siblings,
            WRITE_EVICT=return_evict_mask,
            num_warps=1,
        )

    ret: list[torch.Tensor] = [
        out_nodes,
        out_tokens,
        out_preds,
        out_q_chosen,
        out_walk_len,
        out_min_ptop1,
        out_min_qch,
        out_reached_eos,
    ]
    if return_evict_mask:
        ret.append(out_evict)
    return tuple(ret)


_PACKED_MASK_RAW_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.uint16,
    torch.int16,
    torch.uint32,
    torch.int32,
    torch.int64,
)


def _packed_bitmask_req_bytes(width: int) -> int:
    if width <= 8:
        return 1
    if width <= 16:
        return 2
    return 4


def _slice_logical_prefix_1d(t: torch.Tensor, need_elems: int) -> torch.Tensor:
    """Return a 1D slice of the first ``need_elems`` logical elements without full-tensor cloning."""
    if need_elems <= 0:
        return t.new_empty((0,))
    cur = t
    if cur.ndim == 0:
        return cur.reshape(1)[:need_elems]
    while cur.ndim > 1:
        trailing = cur.numel() // max(1, cur.shape[0])
        if trailing >= need_elems:
            cur = cur[0]
        else:
            break
    if cur.ndim == 1:
        return cur[:need_elems]
    try:
        return cur.view(-1)[:need_elems]
    except RuntimeError:
        row_elems = max(1, cur.numel() // max(1, cur.shape[0]))
        need_dim0 = min(cur.shape[0], (need_elems + row_elems - 1) // row_elems)
        return cur[:need_dim0].contiguous().view(-1)[:need_elems]


def normalize_qlen_bitpacked_mask(
    tree_mask: torch.Tensor, bs: int, width: int
) -> torch.Tensor:
    """Normalize ``QLEN_ONLY_BITPACKING`` storage into a 1D aligned view of ``bs * width`` rows.

    Follows the raw little-endian row-byte contract of ``build_tree_efficient_partial_packed``
    (``tree.cuh`` / ``eagle.cuh``): every logical row occupies exactly
    ``req_bytes = 1 if width <= 8 else (2 if width <= 16 else 4)`` consecutive bytes
    from byte offset 0, regardless of the preallocated storage dtype (e.g. ``uint8``,
    ``bool``, ``uint16``, ``uint32``, ``int32``). Misaligned contiguous byte slices
    (e.g. ``uint8[33][1:]``) are cloned into aligned storage before reinterpretation.

    Returns a 1D tensor of length ``bs * width`` with dtype ``uint8`` (``width <= 8``),
    ``int16`` (``9 <= width <= 16``), or ``int32`` (``17 <= width <= 32``).
    """
    if width < 1 or width > 32:
        raise ValueError(f"QLEN_ONLY_BITPACKING supports 1 <= width <= 32, got {width}")
    if tree_mask.dtype not in _PACKED_MASK_RAW_DTYPES:
        raise ValueError(
            f"Unsupported dtype {tree_mask.dtype} for QLEN_ONLY_BITPACKING tree_mask"
        )
    req_bytes = _packed_bitmask_req_bytes(width)
    need_rows = bs * width
    need_bytes = need_rows * req_bytes
    avail_bytes = tree_mask.numel() * tree_mask.element_size()
    if avail_bytes < need_bytes:
        raise ValueError(
            f"QLEN_ONLY_BITPACKING tree_mask for bs={bs}, width={width} requires at least "
            f"{need_bytes} bytes ({req_bytes} bytes/row), got {avail_bytes} bytes "
            f"(dtype={tree_mask.dtype}, numel={tree_mask.numel()})"
        )
    if need_rows == 0:
        out_dtype = (
            torch.uint8
            if req_bytes == 1
            else (torch.int16 if req_bytes == 2 else torch.int32)
        )
        return torch.empty((0,), dtype=out_dtype, device=tree_mask.device)

    elem_bytes = tree_mask.element_size()
    need_elems = (need_bytes + elem_bytes - 1) // elem_bytes
    prefix = _slice_logical_prefix_1d(tree_mask, need_elems)
    if not prefix.is_contiguous() or (prefix.numel() > 0 and prefix.stride(-1) != 1):
        prefix = prefix.clone(memory_format=torch.contiguous_format)
    raw_bytes = prefix.view(torch.uint8)[:need_bytes]
    if req_bytes == 1:
        return raw_bytes
    if (raw_bytes.data_ptr() % req_bytes) != 0 or (
        raw_bytes.storage_offset() % req_bytes
    ) != 0:
        raw_bytes = raw_bytes.clone()
    target_dtype = torch.int16 if req_bytes == 2 else torch.int32
    return raw_bytes.view(target_dtype)


_MULTI_BYTE_PACKED_DTYPES = (
    torch.uint16,
    torch.int16,
    torch.uint32,
    torch.int32,
    torch.int64,
)
_SINGLE_BYTE_MASK_DTYPES = (torch.bool, torch.uint8, torch.int8)


def resolve_tree_mask_mode(
    tree_mask: torch.Tensor,
    bs: int,
    width: int,
    *,
    tree_mask_mode: int | TreeMaskMode | None = None,
    mask_indptr: torch.Tensor | None = None,
) -> TreeMaskMode:
    """Resolve ``TreeMaskMode`` consistently across tree packing and split-KV attention.

    Auto-detection contract (when ``tree_mask_mode is None``):
    - 3D ``[bs, width, width]`` tensors of any dtype -> ``QLEN_ONLY``.
    - 3D ``[bs, width, total_cols]`` tensors with ``total_cols > width`` of any
      dtype -> ``FULL_MASK`` (dense prefix + draft rows).
    - Non-3D multi-byte integer buffers (``uint16/int16/uint32/int32/int64``)
      for ``width <= 32`` -> ``QLEN_ONLY_BITPACKING`` (pass ``tree_mask_mode``
      explicitly to treat a flattened 1D multi-byte integer tensor as dense).
    - 1-byte buffers (``bool``, ``uint8``, ``int8``) with ``numel < bs * width * width``
      for ``width <= 32`` (or exact ``bs * width * req_bytes`` for ``uint8``/``int8``)
      -> ``QLEN_ONLY_BITPACKING`` (including raw ``bool`` packed storage such as
      2-element ``bool`` at ``width=2``).
    - Otherwise, ``FULL_MASK`` when ``mask_indptr is not None`` or
      ``numel > bs * width * width``, else ``QLEN_ONLY``.
    """
    if tree_mask_mode is not None:
        return TreeMaskMode(int(tree_mask_mode))
    if tree_mask.ndim == 3 and tree_mask.shape[0] == bs and tree_mask.shape[1] == width:
        if tree_mask.shape[2] == width:
            return TreeMaskMode.QLEN_ONLY
        if tree_mask.shape[2] > width:
            return TreeMaskMode.FULL_MASK
    dense_qlen_elems = bs * width * width
    if width <= 32 and tree_mask.dtype in _MULTI_BYTE_PACKED_DTYPES:
        return TreeMaskMode.QLEN_ONLY_BITPACKING
    if width <= 32 and tree_mask.dtype in _SINGLE_BYTE_MASK_DTYPES:
        req_bytes = _packed_bitmask_req_bytes(width)
        if tree_mask.numel() < dense_qlen_elems or (
            tree_mask.dtype in (torch.uint8, torch.int8)
            and tree_mask.numel() == bs * width * req_bytes
        ):
            return TreeMaskMode.QLEN_ONLY_BITPACKING
    if mask_indptr is not None:
        return TreeMaskMode.FULL_MASK
    if tree_mask.numel() == dense_qlen_elems:
        return TreeMaskMode.QLEN_ONLY
    return TreeMaskMode.FULL_MASK


def compute_prefix_mass(
    tree_mask: torch.Tensor,
    seq_lens: torch.Tensor,
    mass: torch.Tensor,
    *,
    tree_mask_mode: int | TreeMaskMode | None = None,
) -> torch.Tensor:
    """Compute normalized ancestor-support weights ``[bs, k]`` from a verification tree mask.

    Entry ``[t, i]`` of the verification tree mask is 1 when node ``i`` lies on
    node ``t``'s path. Each candidate contributes its hit probability ``mass[b, t]``
    to all of its ancestors; dividing by ``support[:, :1].clamp_min(1)`` yields
    normalized node importance weights on ``mass.device`` with zero host syncs.
    When ``tree_mask_mode is None``, mode resolution follows
    :func:`resolve_tree_mask_mode`.
    """
    if mass.ndim != 2:
        raise ValueError(f"mass must be 2D [bs, k], got shape {tuple(mass.shape)}")
    bs, k = mass.shape
    if bs == 0 or k == 0:
        return torch.empty_like(mass)

    mode = resolve_tree_mask_mode(tree_mask, bs, k, tree_mask_mode=tree_mask_mode)

    dev = mass.device
    if mode == TreeMaskMode.QLEN_ONLY:
        need = bs * k * k
        if tree_mask.numel() < need:
            raise ValueError(
                f"QLEN_ONLY tree_mask numel={tree_mask.numel()} < bs*k*k={need}"
            )
        prefix_mask = _slice_logical_prefix_1d(tree_mask, need)
        if prefix_mask.device != dev:
            prefix_mask = prefix_mask.to(dev)
        mask = prefix_mask.reshape(bs, k, k).to(mass.dtype)
    elif mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        words = normalize_qlen_bitpacked_mask(tree_mask, bs, k)
        if words.device != dev:
            words = words.to(dev)
        packed = words.to(torch.int64).view(bs, k)
        shifts = torch.arange(k, device=dev, dtype=torch.int64)
        mask = ((packed[:, :, None] >> shifts[None, None, :]) & 1).to(mass.dtype)
    else:
        lengths = seq_lens.reshape(-1)
        if lengths.numel() != bs:
            raise ValueError(
                f"seq_lens numel={lengths.numel()} must equal batch size {bs}"
            )
        lengths_i64 = lengths.to(device=dev, dtype=torch.int64)
        row = torch.arange(k, device=dev, dtype=torch.int64)
        if (
            tree_mask.ndim == 3
            and tree_mask.shape[0] == bs
            and tree_mask.shape[1] == k
            and tree_mask.shape[2] >= k
        ):
            mask_3d = tree_mask if tree_mask.device == dev else tree_mask.to(dev)
            col_idx = lengths_i64[:, None, None] + row[None, None, :]
            mask = mask_3d.gather(2, col_idx.expand(bs, k, k)).to(mass.dtype)
        else:
            flat_mask = tree_mask.reshape(-1)
            if flat_mask.device != dev:
                flat_mask = flat_mask.to(dev)
            stride = lengths_i64 + k
            offset = (stride.cumsum(0) - stride) * k + lengths_i64
            start = offset[:, None] + row[None, :] * stride[:, None]
            mask = flat_mask[start[:, :, None] + row[None, None, :]].to(mass.dtype)

    support = (mask * mass[:, :, None]).sum(dim=1)
    return support / support[:, :1].clamp_min(1.0)


def prepend_pending_tree(
    parents: torch.Tensor,
    ids: torch.Tensor,
    tokens: torch.Tensor,
    scores: torch.Tensor,
    prefixes: Sequence[Sequence[int]],
    beam: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splice per-request pending carry/suffix chains ahead of EAGLE draft candidate trees.

    Vectorized GPU/CPU implementation: prepends each request's unary stem
    ``prefixes[i]`` as ``n_i`` groups of stride ``beam`` and shifts the top
    ``width - 1 - n_i`` fresh draft nodes (stable-sorted by ``scores`` to keep
    ancestors before descendants on ties) by ``n_i * beam``. Handles depth-1
    ``parents`` of shape ``[bs, 0]`` and zero fresh candidates (``num_fresh == 0``).
    """
    beam_i = int(beam)
    width_i = int(width)
    if beam_i <= 0:
        raise ValueError(f"beam must be positive, got {beam}")
    if (
        not prefixes
        or parents.ndim != 2
        or ids.ndim != 2
        or tokens.ndim != 2
        or scores.ndim != 2
    ):
        raise ValueError("Invalid draft dimensions")
    bs = ids.size(0)
    num_fresh = ids.size(1)
    if (
        len(prefixes) != bs
        or parents.size(0) != bs
        or tokens.size(0) != bs
        or scores.size(0) != bs
        or tokens.size(1) != num_fresh
        or scores.size(1) != num_fresh
        or width_i < 2
    ):
        raise ValueError("Invalid draft dimensions")

    lens = [len(chain) for chain in prefixes]
    longest = max(lens)
    shortest = min(lens)
    if longest >= width_i:
        raise ValueError("No space for root and prefix")
    if width_i - 1 - shortest > num_fresh:
        raise ValueError("Invalid draft dimensions")

    dev = ids.device
    k_out = width_i - 1
    p_len = parents.size(1)
    lens_t = torch.tensor(lens, device=dev, dtype=torch.int64)
    col = torch.arange(k_out, device=dev, dtype=torch.int64)

    # Build shifted parent_list:
    # - p_len == 0, longest == 0: preserve empty [bs, 0] parents.
    # - p_len == 0, longest > 0: synthesize root column (-1) + stems [bs, 1 + longest * beam].
    # - p_len >= 1: [p0, 0, beam, ..., (n-1)*beam, p1+n*beam, ..., -1...].
    if p_len == 0 and longest == 0:
        out_parents = parents.clone()
    else:
        base_p_len = p_len if p_len > 0 else 1
        padded_p_len = base_p_len + longest * beam_i
        out_parents = torch.full(
            (bs, padded_p_len), -1, device=parents.device, dtype=parents.dtype
        )
        if p_len > 0:
            out_parents[:, 0] = parents[:, 0]
        if longest > 0:
            stem_cols = torch.arange(longest, device=parents.device, dtype=torch.int64)
            stem_mask = stem_cols[None, :] < lens_t.to(parents.device)[:, None]
            stem_vals = (
                (stem_cols * beam_i).to(parents.dtype)[None, :].expand(bs, longest)
            )
            out_parents[:, 1 : 1 + longest] = torch.where(
                stem_mask, stem_vals, out_parents[:, 1 : 1 + longest]
            )
        if p_len > 1:
            tail = parents[:, 1:]
            shift_p = (lens_t.to(parents.device) * beam_i).to(parents.dtype)[:, None]
            shifted_tail = torch.where(tail >= 0, tail + shift_p, tail)
            dst_cols = (
                1
                + lens_t.to(parents.device)[:, None]
                + torch.arange(p_len - 1, device=parents.device, dtype=torch.int64)[
                    None, :
                ]
            )
            out_parents.scatter_(1, dst_cols, shifted_tail)

    stem_ids = (col * beam_i).to(ids.dtype)[None, :].expand(bs, k_out).contiguous()
    if num_fresh == 0:
        # Validation guarantees every prefix has length == k_out (pure stem).
        prefix_host = torch.zeros((bs, k_out), dtype=tokens.dtype)
        for row_i, chain in enumerate(prefixes):
            if chain:
                prefix_host[row_i, : len(chain)] = torch.tensor(
                    chain, dtype=tokens.dtype
                )
        return out_parents, stem_ids, prefix_host.to(device=tokens.device)

    rank = scores.argsort(dim=1, descending=True, stable=True)

    # Select top (width - 1 - n_i) fresh nodes per row, then restore topological order.
    keep_counts = k_out - lens_t
    if k_out <= num_fresh:
        cand = rank[:, :k_out]
    else:
        pad_cols = torch.full(
            (bs, k_out - num_fresh), num_fresh, device=dev, dtype=rank.dtype
        )
        cand = torch.cat((rank, pad_cols), dim=1)
    take_fresh = col[None, :] < keep_counts[:, None]
    masked_cand = torch.where(take_fresh, cand, num_fresh)
    sorted_keep = masked_cand.sort(dim=1).values

    # Gather kept fresh nodes and splice unary prefix stem in front in one pass.
    is_stem = col[None, :] < lens_t[:, None]
    fresh_pos = (col[None, :] - lens_t[:, None]).clamp_min(0)
    gather_idx = sorted_keep.gather(1, fresh_pos).clamp_max(num_fresh - 1)

    shift_j = (lens_t * beam_i).to(ids.dtype)[:, None]
    fresh_ids = ids.gather(1, gather_idx) + shift_j
    fresh_toks = tokens.gather(1, gather_idx)

    if longest == 0:
        return out_parents, fresh_ids, fresh_toks

    prefix_host = torch.zeros((bs, k_out), dtype=tokens.dtype)
    for row_i, chain in enumerate(prefixes):
        if chain:
            prefix_host[row_i, : len(chain)] = torch.tensor(chain, dtype=tokens.dtype)
    stem_toks = prefix_host.to(device=tokens.device)

    out_ids = torch.where(is_stem, stem_ids, fresh_ids)
    out_tokens = torch.where(is_stem, stem_toks, fresh_toks)
    return out_parents, out_ids, out_tokens
