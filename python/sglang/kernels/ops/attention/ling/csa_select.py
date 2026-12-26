"""Select complete CSA blocks and expand them into request-local token indices.

For wide rows, the fused Triton selector samples scores to estimate a threshold.
It scans all visible blocks and keeps scores at or above the threshold in block
order. This preserves the full-row radix selector's tie-breaking and output
order. If fewer than k or more than CAND_CAP blocks qualify, it selects from
the full row.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False

# Candidate path geometry, shared with the scorer's workspace planner.
CAND_CAP = 8192
CAND_MARGIN = 4
CAND_SAMPLES = 2048
# Below this many blocks the single-pass kernel is used for every row.
CAND_MIN_BLOCKS = 2 * CAND_CAP
CAND_MAX_SEGMENTS = 128
_SEGMENT_BLOCK = 4096
_SHORTLIST_TILE = 1024
_MAX_SHORTLIST_TILES = 512


def _shortlist_geometry(blocks, cap=CAND_CAP):
    tiles = (blocks + _SHORTLIST_TILE - 1) // _SHORTLIST_TILE
    if not (0 < tiles <= _MAX_SHORTLIST_TILES):
        return None
    # Store only a tile-relative int16 column per candidate. A skewed tile
    # never truncates the answer: only that tile is rescanned.
    slots = min(128, 1 << (max(1, cap // tiles).bit_length() - 1))
    return tiles, slots


if _HAS_TRITON:
    # A jitted function can only reach a global that is itself a constexpr.
    NUM_BINS = tl.constexpr(256)
    NUM_PASSES = tl.constexpr(4)
    # Use signed int32 masks to keep literals in Triton's int32 range.
    MIN_I32 = tl.constexpr(-(2**31))

    @triton.jit
    def _ordered_key(x):
        """Map FP32 scores to radix keys whose unsigned order preserves score order.

        XOR the result with MIN_I32 for signed comparisons.
        """
        i = x.to(tl.int32, bitcast=True)
        return tl.where(i >= 0, i ^ MIN_I32, ~i)

    @triton.jit
    def _load_keys(src, offs, live, FROM_CAND: tl.constexpr):
        if FROM_CAND:
            return tl.load(src + offs, mask=live, other=0)
        return _ordered_key(tl.load(src + offs, mask=live, other=0.0))

    @triton.jit
    def _select_and_emit(
        src,  # FROM_CAND: [count] ordered keys; else [count] fp32 logits
        src_idx,  # FROM_CAND: [count] int32 block indices; else unused
        count,
        remaining,  # max(min(block_topk, visible blocks), 1)
        out_row,
        FROM_CAND: tl.constexpr,
        R: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Emit the top-ranked blocks in source order and return their count."""
        # A minimum rank of one keeps the radix search valid for empty rows.
        # The store masks suppress all writes for those rows.
        prefix = tl.zeros((1,), dtype=tl.int32)
        bins = tl.arange(0, NUM_BINS)
        for p in tl.static_range(NUM_PASSES):
            shift = 32 - 8 * (p + 1)
            # Match only the high bytes selected in previous radix passes.
            pmask = 0 if shift == 24 else -(1 << (shift + 8))
            hist = tl.zeros((NUM_BINS,), dtype=tl.int32)
            for start in range(0, count, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                live = offs < count
                key = _load_keys(src, offs, live, FROM_CAND)
                # Mask off the sign extension from the arithmetic shift.
                digit = (key >> shift) & 0xFF
                hist += tl.histogram(
                    digit, NUM_BINS, mask=live & ((key & pmask) == prefix)
                )
            # Count keys in higher bins with one prefix sum.
            above = tl.sum(hist) - tl.cumsum(hist, axis=0)
            # Find the bin containing the requested rank.
            hit = (above < remaining) & (above + hist >= remaining)
            bin_idx = tl.max(tl.where(hit, bins, 0))
            remaining -= tl.sum(tl.where(bins > bin_idx, hist, 0))
            prefix = prefix | (bin_idx << shift)

        # All keys above the cutoff qualify. Keep the first `remaining` ties.
        signed_thr = prefix ^ MIN_I32
        num_sel = 0
        ties_left = remaining
        for start in range(0, count, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            live = offs < count
            key = _load_keys(src, offs, live, FROM_CAND)
            if FROM_CAND:
                block = tl.load(src_idx + offs, mask=live, other=0)
            else:
                block = offs
            tied = live & (key == prefix)
            tied_i = tied.to(tl.int32)
            # Break ties in ascending block order.
            take = (live & ((key ^ MIN_I32) > signed_thr)) | (
                tied & ((tl.cumsum(tied_i, axis=0) - tied_i) < ties_left)
            )
            take_i = take.to(tl.int32)
            slot = num_sel + tl.cumsum(take_i, axis=0) - take_i
            # Only complete blocks are scored, so expansion needs no causal mask.
            for member in tl.static_range(R):
                tl.store(
                    out_row + slot * R + member,
                    (block * R + member).to(tl.int32),
                    mask=take,
                )
            num_sel += tl.sum(take_i)
            ties_left -= tl.sum(tl.where(tied, take_i, 0))
        return num_sel

    @triton.jit
    def _emit_tail_and_padding(
        out_row,
        num_sel,
        visible,
        n,
        R: tl.constexpr,
        WIDTH: tl.constexpr,
        R_POW2: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_IDS_ONLY: tl.constexpr,
    ):
        # The incomplete block contributes all its visible tokens without scoring.
        tail_start = n * R
        tail_count = visible - tail_start
        if BLOCK_IDS_ONLY:
            # The receiver already knows the unscored tail from visible length.
            filled = num_sel
        else:
            filled = num_sel * R
            tail = tl.arange(0, R_POW2)
            tl.store(
                out_row + filled + tail,
                (tail_start + tail).to(tl.int32),
                mask=tail < tail_count,
            )
            filled += tail_count

        # Clear stale indices when reusing the output buffer.
        for start in range(0, WIDTH, BLOCK_W):
            cols = start + tl.arange(0, BLOCK_W)
            tl.store(out_row + cols, -1, mask=(cols >= filled) & (cols < WIDTH))

    @triton.jit
    def _ling_csa_expand_topk_v2_kernel(
        block_ids_ptr,  # [M, BLOCK_TOPK] int32
        positions_ptr,  # [M] int32, segment-local query position
        out_ptr,  # [M, out_stride] int32
        num_blocks,
        block_ids_stride,
        out_stride,
        R: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        WIDTH: tl.constexpr,
        R_POW2: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Expand v2-selected complete block IDs and append the causal tail."""
        pid = tl.program_id(0).to(tl.int64)
        position = tl.load(positions_ptr + pid).to(tl.int32)
        visible = position + 1
        complete = tl.minimum(visible // R, num_blocks)
        num_sel = tl.minimum(complete, BLOCK_TOPK)

        cols = tl.arange(0, BLOCK_TOPK)
        blocks = tl.load(
            block_ids_ptr + pid * block_ids_stride + cols,
            mask=cols < num_sel,
            other=-1,
        )
        live = (cols < num_sel) & (blocks >= 0)
        out_row = out_ptr + pid * out_stride
        for member in tl.static_range(R):
            tl.store(
                out_row + cols * R + member,
                (blocks * R + member).to(tl.int32),
                mask=live,
            )

        _emit_tail_and_padding(
            out_row,
            num_sel,
            visible,
            complete,
            R,
            WIDTH,
            R_POW2,
            BLOCK_W,
            False,
        )

    @triton.jit
    def _ling_csa_select_expand_kernel(
        logits_ptr,  # [M, num_blocks] fp32
        positions_ptr,  # [M] int32, segment-local query position
        out_ptr,  # [M, out_stride] int32, written in place
        num_blocks,
        logits_stride,
        out_stride,
        R: tl.constexpr,  # compress ratio
        BLOCK_TOPK: tl.constexpr,  # block budget = token_topk / R
        WIDTH: tl.constexpr,  # token_topk + R - 1, the columns this owns
        BLOCK_N: tl.constexpr,
        R_POW2: tl.constexpr,  # next power of two >= R, for the tail arange
        BLOCK_W: tl.constexpr,
        BLOCK_IDS_ONLY: tl.constexpr,
    ):
        # Widen before multiplying by the stride. Long prefills can exceed
        # the int32 offset range even when each row fits in int32.
        pid = tl.program_id(0).to(tl.int64)
        logits_row = logits_ptr + pid * logits_stride
        out_row = out_ptr + pid * out_stride

        position = tl.load(positions_ptr + pid).to(tl.int32)
        visible = position + 1
        # Block j covers segment-local tokens [j*R, (j+1)*R), so it is scorable
        # only once complete within the causal prefix: (j + 1) * R <= visible.
        # That makes the mask a loop bound rather than a [M, n] tensor.
        n = visible // R
        n = tl.minimum(n, num_blocks)
        num_sel = _select_and_emit(
            logits_row,
            logits_row,
            n,
            tl.maximum(tl.minimum(BLOCK_TOPK, n), 1),
            out_row,
            False,
            1 if BLOCK_IDS_ONLY else R,
            BLOCK_N,
        )
        _emit_tail_and_padding(
            out_row, num_sel, visible, n, R, WIDTH, R_POW2, BLOCK_W, BLOCK_IDS_ONLY
        )

    @triton.jit
    def _ling_csa_sample_threshold_kernel(
        logits_ptr,
        positions_ptr,
        thr_ptr,  # [M] int32 signed-comparable threshold (ordered key ^ MIN_I32)
        num_blocks,
        logits_stride,
        R: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        CAP: tl.constexpr,
        MARGIN: tl.constexpr,
        SAMPLES: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        logits_row = logits_ptr + pid * logits_stride
        position = tl.load(positions_ptr + pid).to(tl.int32)
        n = tl.minimum((position + 1) // R, num_blocks)
        # Evenly strided sample of the visible blocks; the strides are int64
        # because SAMPLES * n overflows int32 past 2^20 blocks.
        i = tl.arange(0, SAMPLES)
        idx = (i.to(tl.int64) * n) // SAMPLES
        live = (n > 0) & (i < SAMPLES)
        sample = _ordered_key(tl.load(logits_row + idx, mask=live, other=0.0))
        sample = tl.sort(sample ^ MIN_I32, descending=True)
        # About MARGIN * k of the row's keys reach the rank-th largest sample.
        k = tl.minimum(BLOCK_TOPK, n)
        rank = tl.minimum(
            (MARGIN * k * SAMPLES + n - 1) // tl.maximum(n, 1), SAMPLES - 1
        )
        sampled = tl.max(tl.where(i == rank, sample, MIN_I32))
        # A row that fits the buffer keeps every visible block.
        tl.store(thr_ptr + pid, tl.where(n > CAP, sampled, MIN_I32))

    @triton.jit
    def _ling_csa_count_kernel(
        logits_ptr,
        positions_ptr,
        thr_ptr,
        cnt_ptr,  # [M, S] int32 keys at or above the threshold, per segment
        num_blocks,
        logits_stride,
        seg_len,
        S,
        R: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        seg = tl.program_id(1)
        logits_row = logits_ptr + pid * logits_stride
        position = tl.load(positions_ptr + pid).to(tl.int32)
        n = tl.minimum((position + 1) // R, num_blocks)
        thr = tl.load(thr_ptr + pid)
        lo = seg * seg_len
        hi = tl.minimum(lo + seg_len, n)
        acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for start in range(lo, hi, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            live = offs < hi
            key = _ordered_key(tl.load(logits_row + offs, mask=live, other=0.0))
            acc += (live & ((key ^ MIN_I32) >= thr)).to(tl.int32)
        tl.store(cnt_ptr + pid * S + seg, tl.sum(acc))

    @triton.jit
    def _ling_csa_compact_kernel(
        logits_ptr,
        positions_ptr,
        thr_ptr,
        cnt_ptr,
        cand_key_ptr,  # [M, CAP] int32 ordered keys, ascending block order
        cand_idx_ptr,  # [M, CAP] int32 block indices
        num_blocks,
        logits_stride,
        seg_len,
        S,
        R: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        S_POW2: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        seg = tl.program_id(1)
        logits_row = logits_ptr + pid * logits_stride
        position = tl.load(positions_ptr + pid).to(tl.int32)
        n = tl.minimum((position + 1) // R, num_blocks)
        thr = tl.load(thr_ptr + pid)
        segs = tl.arange(0, S_POW2)
        counts = tl.load(cnt_ptr + pid * S + segs, mask=segs < S, other=0)
        total = tl.sum(counts)
        # This segment's candidates follow every earlier segment's.
        written = tl.sum(tl.where(segs < seg, counts, 0))
        k = tl.minimum(BLOCK_TOPK, n)
        if (total >= k) & (total <= CAP):
            lo = seg * seg_len
            hi = tl.minimum(lo + seg_len, n)
            for start in range(lo, hi, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                live = offs < hi
                key = _ordered_key(tl.load(logits_row + offs, mask=live, other=0.0))
                take = live & ((key ^ MIN_I32) >= thr)
                take_i = take.to(tl.int32)
                slot = written + tl.cumsum(take_i, axis=0) - take_i
                tl.store(cand_key_ptr + pid * CAP + slot, key, mask=take)
                tl.store(cand_idx_ptr + pid * CAP + slot, offs, mask=take)
                written += tl.sum(take_i)

    @triton.jit
    def _ling_csa_shortlist_tiles(
        logits,
        positions,
        thresholds,
        counts,
        local_ids,
        ncols,
        stride,
        R: tl.constexpr,
        TILES,
        TILE: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        n = tl.minimum((tl.load(positions + row) + 1) // R, ncols)
        lane = tl.arange(0, TILE)
        col = tile * TILE + lane
        live = col < n
        key = _ordered_key(tl.load(logits + row * stride + col, live, other=0.0))
        take = live & ((key ^ MIN_I32) >= tl.load(thresholds + row))
        prefix = tl.cumsum(take.to(tl.int32), 0)
        tid = row * TILES + tile
        tl.store(counts + tid, tl.sum(take.to(tl.int32), 0))
        tl.store(local_ids + tid * SLOTS + prefix - 1, lane, take & (prefix <= SLOTS))

    @triton.jit
    def _ling_csa_merge_shortlists(
        logits,
        positions,
        thresholds,
        counts,
        local_ids,
        keys,
        indices,
        ncols,
        stride,
        R: tl.constexpr,
        K: tl.constexpr,
        CAP: tl.constexpr,
        TILES,
        TILE: tl.constexpr,
        SLOTS: tl.constexpr,
        TILES_POW2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        n = tl.minimum((tl.load(positions + row) + 1) // R, ncols)
        t = tl.arange(0, TILES_POW2)
        ns = tl.load(counts + row * TILES + t, t < TILES, other=0)
        total = tl.sum(ns, 0)
        size = tl.sum(tl.where(t == tile, ns, 0), 0)
        if (total >= tl.minimum(n, K)) & (total <= CAP) & (size > 0):
            dest = row * CAP + tl.sum(tl.where(t < tile, ns, 0), 0)
            src = logits + row * stride
            if size <= SLOTS:
                lane = tl.arange(0, SLOTS)
                valid = lane < size
                off = tl.load(
                    local_ids + (row * TILES + tile) * SLOTS + lane, valid, other=0
                ).to(tl.int32)
                candidate_col = tile * TILE + off
                candidate_key = _ordered_key(
                    tl.load(src + candidate_col, valid, other=0.0)
                )
                tl.store(keys + dest + lane, candidate_key, valid)
                tl.store(indices + dest + lane, candidate_col, valid)
            else:
                # Tile overflow is distinct from row overflow. Restore every
                # tie even when the valid candidates concentrate in one tile.
                col = tile * TILE + tl.arange(0, TILE)
                live = col < n
                key = _ordered_key(tl.load(src + col, live, other=0.0))
                take = live & ((key ^ MIN_I32) >= tl.load(thresholds + row))
                slot = tl.cumsum(take.to(tl.int32), 0) - 1
                tl.store(keys + dest + slot, key, take)
                tl.store(indices + dest + slot, col, take)

    @triton.jit
    def _ling_csa_select_candidates_kernel(
        logits_ptr,
        positions_ptr,
        cnt_ptr,
        cand_key_ptr,
        cand_idx_ptr,
        out_ptr,
        num_blocks,
        logits_stride,
        out_stride,
        S,
        R: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        WIDTH: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        FULL_BLOCK_N: tl.constexpr,
        R_POW2: tl.constexpr,
        BLOCK_W: tl.constexpr,
        S_POW2: tl.constexpr,
        BLOCK_IDS_ONLY: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        logits_row = logits_ptr + pid * logits_stride
        out_row = out_ptr + pid * out_stride
        position = tl.load(positions_ptr + pid).to(tl.int32)
        visible = position + 1
        n = tl.minimum(visible // R, num_blocks)
        segs = tl.arange(0, S_POW2)
        total = tl.sum(tl.load(cnt_ptr + pid * S + segs, mask=segs < S, other=0))
        k = tl.minimum(BLOCK_TOPK, n)
        remaining = tl.maximum(k, 1)
        if (total >= k) & (total <= CAP):
            num_sel = _select_and_emit(
                cand_key_ptr + pid * CAP,
                cand_idx_ptr + pid * CAP,
                total,
                remaining,
                out_row,
                True,
                1 if BLOCK_IDS_ONLY else R,
                BLOCK_N,
            )
        else:
            # Rescan the full row on candidate underflow or overflow.
            num_sel = _select_and_emit(
                logits_row,
                logits_row,
                n,
                remaining,
                out_row,
                False,
                1 if BLOCK_IDS_ONLY else R,
                FULL_BLOCK_N,
            )
        _emit_tail_and_padding(
            out_row, num_sel, visible, n, R, WIDTH, R_POW2, BLOCK_W, BLOCK_IDS_ONLY
        )


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


_SM_COUNT: dict = {}


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SM_COUNT:
        _SM_COUNT[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SM_COUNT[index]


def fused_select_available(compress_ratio: int, token_topk: int) -> bool:
    """Whether ling_csa_select_and_expand_fused can run here, from static shape."""
    return (
        _HAS_TRITON
        and torch.cuda.is_available()
        and compress_ratio >= 1
        and token_topk % compress_ratio == 0
    )


def fused_select_scratch_bytes(rows: int, blocks: int, *, tile_shortlist=False) -> int:
    """Device temporaries of ling_csa_select_and_expand_fused for [rows, blocks]."""
    if blocks <= CAND_MIN_BLOCKS:
        return 0
    geometry = _shortlist_geometry(blocks) if tile_shortlist else None
    if geometry:
        tiles, slots = geometry
        return rows * (4 + tiles * (4 + 2 * slots) + 8 * CAND_CAP)
    # Threshold, per-segment counts, candidate keys and block indices.
    return rows * (4 + 4 * CAND_MAX_SEGMENTS + 8 * CAND_CAP)


def can_fuse_select_and_expand(
    block_logits: torch.Tensor, compress_ratio: int, token_topk: int
) -> bool:
    return (
        _HAS_TRITON
        and block_logits.is_cuda
        and block_logits.dtype == torch.float32
        and block_logits.ndim == 2
        and block_logits.stride(1) == 1
        and compress_ratio >= 1
        and token_topk % compress_ratio == 0
    )


def _full_row_launch_config(num_rows: int, num_sms: int):
    # Use wider CTAs when there are too few query rows to occupy all SMs.
    if num_rows >= 4 * num_sms:
        return 1024, 4
    if num_rows >= num_sms:
        return 2048, 8
    return 4096, 16


def _select_with_candidates(
    block_logits: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    token_topk: int,
    width: int,
    cap: int = CAND_CAP,
    margin: int = CAND_MARGIN,
    samples: int = CAND_SAMPLES,
    block_ids_only: bool = False,
    tile_shortlist: bool = False,
) -> None:
    num_rows, num_blocks = block_logits.shape
    device = block_logits.device
    num_sms = _sm_count(device)
    # Aim for four CTAs per SM across all rows, capped by the tiles per row.
    segments = min(
        max(1, -(-4 * num_sms // num_rows)),
        -(-num_blocks // _SEGMENT_BLOCK),
        CAND_MAX_SEGMENTS,
    )
    seg_len = -(-num_blocks // segments)
    seg_len = -(-seg_len // _SEGMENT_BLOCK) * _SEGMENT_BLOCK
    segments = -(-num_blocks // seg_len)
    geometry = _shortlist_geometry(num_blocks, cap) if tile_shortlist else None
    if geometry:
        segments, slots = geometry
    s_pow2 = _next_pow2(segments)
    block_topk = token_topk // compress_ratio
    thr = torch.empty(num_rows, dtype=torch.int32, device=device)
    counts = torch.empty((num_rows, segments), dtype=torch.int32, device=device)
    cand_key = torch.empty((num_rows, cap), dtype=torch.int32, device=device)
    cand_idx = torch.empty((num_rows, cap), dtype=torch.int32, device=device)
    _ling_csa_sample_threshold_kernel[(num_rows,)](
        block_logits,
        positions,
        thr,
        num_blocks,
        block_logits.stride(0),
        R=compress_ratio,
        BLOCK_TOPK=block_topk,
        CAP=cap,
        MARGIN=margin,
        SAMPLES=samples,
        num_warps=8,
    )
    if geometry:
        local_ids = torch.empty(
            (num_rows, segments, slots), dtype=torch.int16, device=device
        )
        common = dict(
            R=compress_ratio, TILE=_SHORTLIST_TILE, TILES=segments, SLOTS=slots
        )
        _ling_csa_shortlist_tiles[(num_rows, segments)](
            block_logits,
            positions,
            thr,
            counts,
            local_ids,
            num_blocks,
            block_logits.stride(0),
            **common,
        )
        _ling_csa_merge_shortlists[(num_rows, segments)](
            block_logits,
            positions,
            thr,
            counts,
            local_ids,
            cand_key,
            cand_idx,
            num_blocks,
            block_logits.stride(0),
            K=block_topk,
            CAP=cap,
            TILES_POW2=s_pow2,
            **common,
        )
    else:
        common = dict(R=compress_ratio, BLOCK_N=2048, num_warps=8)
        _ling_csa_count_kernel[(num_rows, segments)](
            block_logits,
            positions,
            thr,
            counts,
            num_blocks,
            block_logits.stride(0),
            seg_len,
            segments,
            **common,
        )
        _ling_csa_compact_kernel[(num_rows, segments)](
            block_logits,
            positions,
            thr,
            counts,
            cand_key,
            cand_idx,
            num_blocks,
            block_logits.stride(0),
            seg_len,
            segments,
            BLOCK_TOPK=block_topk,
            CAP=cap,
            S_POW2=s_pow2,
            **common,
        )
    full_block_n, full_warps = _full_row_launch_config(num_rows, num_sms)
    _ling_csa_select_candidates_kernel[(num_rows,)](
        block_logits,
        positions,
        counts,
        cand_key,
        cand_idx,
        out,
        num_blocks,
        block_logits.stride(0),
        out.stride(0),
        segments,
        R=compress_ratio,
        BLOCK_TOPK=block_topk,
        WIDTH=width,
        CAP=cap,
        BLOCK_N=min(4096, _next_pow2(cap)),
        FULL_BLOCK_N=full_block_n,
        R_POW2=_next_pow2(compress_ratio),
        BLOCK_W=1024,
        S_POW2=s_pow2,
        num_warps=max(8, full_warps),
        BLOCK_IDS_ONLY=block_ids_only,
    )


def ling_csa_select_and_expand_fused(
    block_logits: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: Optional[torch.Tensor] = None,
    max_position: Optional[int] = None,
    *,
    block_ids_only: bool = False,
    tile_shortlist: bool = False,
) -> torch.Tensor:
    """Select complete blocks in source order using bounded scratch space.

    Each query position determines which scores are visible. Expand selected
    blocks into token IDs and append the partial tail, or return only complete
    block IDs for row-split communication. Both outputs use int32 and -1
    padding. The default token output width is aligned to 128.

    Pass max_position only if it is already available on the host to avoid a
    device sync. With tile_shortlist, overflowing tiles are scanned again to
    recover all candidates before the final selection.
    """
    assert can_fuse_select_and_expand(block_logits, compress_ratio, token_topk)
    num_rows, num_blocks = block_logits.shape
    width = (
        token_topk // compress_ratio
        if block_ids_only
        else ((token_topk + compress_ratio - 2) // 128 + 1) * 128
    )
    if out is None:
        out = torch.empty(
            (num_rows, width), dtype=torch.int32, device=block_logits.device
        )
    assert out.shape[0] == num_rows and out.shape[1] >= width
    assert out.dtype == torch.int32 and out.stride(1) == 1
    width = out.shape[1]
    assert positions.numel() == num_rows
    if num_rows == 0:
        return out

    # Check score coverage only when the caller supplied a host-side bound.
    assert max_position is None or num_blocks >= (max_position + 1) // compress_ratio, (
        f"{num_blocks = } blocks cannot cover a query at position "
        f"{max_position} with {compress_ratio = }"
    )

    # Static shape decides the path, so a captured graph replays the same one.
    if num_blocks > CAND_MIN_BLOCKS:
        _select_with_candidates(
            block_logits,
            positions,
            out,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            width=width,
            block_ids_only=block_ids_only,
            tile_shortlist=tile_shortlist,
        )
        return out

    _select_full_rows(
        block_logits,
        positions,
        out,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        width=width,
        block_ids_only=block_ids_only,
    )
    return out


def ling_csa_select_and_expand_topk_v2(
    block_logits: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: Optional[torch.Tensor] = None,
    *,
    block_ids_only: bool = False,
    sort_block_ids: bool = False,
) -> torch.Tensor:
    """Select complete blocks with TopK v2 and optionally expand them to tokens.

    Sorting fixes tie selection and block order for reproducible reductions.
    The JIT kernel may mask look-ahead columns in place, so the caller must
    treat the score buffer as disposable.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Ling CSA TopK v2 requires Triton")
    if token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError(
            f"token_topk ({token_topk}) must be positive and divisible by "
            f"compress_ratio ({compress_ratio})"
        )
    if block_logits.ndim != 2 or block_logits.dtype != torch.float32:
        raise ValueError("Ling CSA TopK v2 requires a 2D float32 score tensor")
    if block_logits.stride(1) != 1:
        raise ValueError("Ling CSA TopK v2 requires contiguous score rows")

    rows, num_blocks = block_logits.shape
    block_topk = token_topk // compress_ratio
    if block_topk > 2048:
        raise ValueError(f"TopK v2 supports at most 2048 entries, got {block_topk}")
    width = (
        block_topk
        if block_ids_only
        else ((token_topk + compress_ratio - 2) // 128 + 1) * 128
    )
    if out is None:
        out = torch.empty((rows, width), dtype=torch.int32, device=block_logits.device)
    if out.shape[0] != rows or out.shape[1] < width:
        raise ValueError(f"expected output [M, >= {width}], got {tuple(out.shape)}")
    if out.dtype != torch.int32 or out.stride(1) != 1:
        raise ValueError("Ling CSA TopK v2 requires a contiguous int32 output")
    if positions.numel() != rows:
        raise ValueError("positions must match the number of score rows")
    if rows == 0:
        return out

    if num_blocks == 0:
        if block_ids_only:
            out.fill_(-1)
            return out
        # The common expansion path masks every block-ID load when there are no
        # complete blocks, so ``out`` is also a safe unused source pointer.
        selected = out
    else:
        # TopK v2 vector-loads float4 values. Besides an innermost unit stride,
        # its row base and row stride must both be 16-byte aligned. Copy only
        # exceptional layouts to padded aligned rows.
        if block_logits.data_ptr() % 16 or block_logits.stride(0) % 4:
            aligned_stride = (num_blocks + 3) & -4
            aligned_logits = torch.empty_strided(
                (rows, num_blocks),
                (aligned_stride, 1),
                dtype=block_logits.dtype,
                device=block_logits.device,
            )
            aligned_logits.copy_(block_logits)
            block_logits = aligned_logits

        visible_blocks = torch.div(
            positions.to(torch.int32) + 1,
            compress_ratio,
            rounding_mode="floor",
        ).clamp_(min=0, max=num_blocks)
        offsets = torch.zeros_like(visible_blocks)
        # The JIT kernel requires dense output even when out is a strided view.
        selected = torch.empty(
            (rows, block_topk), dtype=torch.int32, device=block_logits.device
        )

        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

        topk_transform_ragged_v2(
            block_logits,
            visible_blocks,
            out_offsets=offsets,
            out_indices=selected,
            deterministic=sort_block_ids,
        )
        if sort_block_ids:
            # Deterministic TopK fixes membership, but atomic writes can still
            # permute the result. Keep -1 padding behind every valid block.
            selected.masked_fill_(selected < 0, num_blocks)
            selected = selected.sort(dim=-1).values
            selected.masked_fill_(selected == num_blocks, -1)
        if block_ids_only:
            out[:, :block_topk].copy_(selected)
            if out.shape[1] > block_topk:
                out[:, block_topk:].fill_(-1)
            return out

    _ling_csa_expand_topk_v2_kernel[(rows,)](
        selected,
        positions,
        out,
        num_blocks,
        selected.stride(0),
        out.stride(0),
        R=compress_ratio,
        BLOCK_TOPK=block_topk,
        WIDTH=out.shape[1],
        R_POW2=_next_pow2(compress_ratio),
        BLOCK_W=1024,
        num_warps=8,
    )
    return out


def _select_full_rows(
    block_logits: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    *,
    compress_ratio: int,
    token_topk: int,
    width: int,
    block_ids_only: bool = False,
) -> None:
    num_rows, num_blocks = block_logits.shape
    block_n, num_warps = _full_row_launch_config(
        num_rows, _sm_count(block_logits.device)
    )
    _ling_csa_select_expand_kernel[(num_rows,)](
        block_logits,
        positions,
        out,
        num_blocks,
        block_logits.stride(0),
        out.stride(0),
        R=compress_ratio,
        BLOCK_TOPK=token_topk // compress_ratio,
        WIDTH=width,
        BLOCK_N=block_n,
        R_POW2=_next_pow2(compress_ratio),
        BLOCK_W=1024,
        BLOCK_IDS_ONLY=block_ids_only,
        num_warps=num_warps,
    )


__all__ = [
    "can_fuse_select_and_expand",
    "fused_select_available",
    "fused_select_scratch_bytes",
    "ling_csa_select_and_expand_fused",
    "ling_csa_select_and_expand_topk_v2",
]
