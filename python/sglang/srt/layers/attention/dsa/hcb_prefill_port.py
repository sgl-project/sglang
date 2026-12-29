"""Default-OFF prefill DSA top-k port: FlashInfer gvr_2 + Triton selected-only remap (zero .so)."""

import logging
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

log = logging.getLogger(__name__)
_LOGGED = set()

_REMAP_BLOCK_K = 1024
_REMAP_NUM_WARPS = 4


def enabled(name="SGLANG_HCB_PREFILL_TRT_PORT"):
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "y")


def _so_path():
    return os.environ.get("SGLANG_HCB_PREFILL_PORT_SO", "").strip()


@lru_cache(maxsize=1)
def _ops():
    path = _so_path()
    if not path:
        raise RuntimeError(
            "SGLANG_HCB_PREFILL_PORT_SO is unset; use native fi_gvr2 + Triton remap_selected."
        )
    torch.ops.load_library(path)
    return torch.ops.hcb_prefill


def _notice(kind, shape):
    if kind not in _LOGGED:
        log.info(
            "HCB_PREFILL_PORT active kind=%s shape=%s binary=%s",
            kind,
            shape,
            _so_path() or "native-triton",
        )
        _LOGGED.add(kind)


_CUQ_DUMMY = {}


def _dummy_cuq(device):
    t = _CUQ_DUMMY.get(device)
    if t is None:
        t = _CUQ_DUMMY[device] = torch.zeros(2, dtype=torch.int32, device=device)
    return t


@triton.jit
def _remap_selected_kernel(
    rel_ptr,
    pt_ptr,
    batch_idx_ptr,
    cuq_ptr,
    out_ptr,
    stride_rel_r,
    stride_rel_c,
    stride_pt_r,
    stride_pt_c,
    stride_b,
    stride_out_r,
    stride_out_c,
    k,
    pt_rows,
    pt_cols,
    num_reqs,
    HAS_BATCH_IDX: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    col_offs = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    col_mask = col_offs < k

    rel = tl.load(
        rel_ptr + row_id * stride_rel_r + col_offs.to(tl.int64) * stride_rel_c,
        mask=col_mask,
        other=-1,
    )

    if HAS_BATCH_IDX:
        b = tl.load(batch_idx_ptr + row_id * stride_b).to(tl.int64)
    else:
        lo = tl.zeros((), dtype=tl.int32)
        hi = num_reqs
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(cuq_ptr + mid) <= row_id:
                lo = mid
            else:
                hi = mid
        b = lo.to(tl.int64)

    valid = col_mask & (b >= 0) & (b < pt_rows) & (rel >= 0) & (rel < pt_cols)
    pt_row_ptr = pt_ptr + b * stride_pt_r
    val = tl.load(
        pt_row_ptr + rel.to(tl.int64) * stride_pt_c,
        mask=valid,
        other=-1,
    )
    tl.store(
        out_ptr + row_id * stride_out_r + col_offs.to(tl.int64) * stride_out_c,
        val,
        mask=col_mask,
    )


def remap_selected(relative, page_table, batch_idx, out=None, *, cuq=None):
    """Selected-only page-table remap without materializing `page_table[batch_idx]`.

    Maps row-relative positions `[rows, k]` (`-1` for padding) through `page_table`
    `[num_reqs, max_kv_len]` using `batch_idx` `[rows]` (chunked prefill) or `cuq`
    `[num_reqs + 1]` (un-chunked prefill when `batch_idx is None`).
    """
    rows, k = relative.shape
    if out is None:
        out = torch.empty((rows, k), dtype=torch.int32, device=relative.device)
    if rows == 0 or k == 0:
        return out

    has_batch_idx = batch_idx is not None
    if has_batch_idx:
        b_ptr = batch_idx
        stride_b = batch_idx.stride(0)
        c_ptr = relative
        num_reqs = int(page_table.shape[0])
    elif cuq is None:
        batch_idx = torch.arange(rows, dtype=torch.int32, device=relative.device)
        has_batch_idx = True
        b_ptr = batch_idx
        stride_b = 1
        c_ptr = relative
        num_reqs = int(page_table.shape[0])
    else:
        b_ptr = relative
        stride_b = 0
        c_ptr = cuq.contiguous()
        num_reqs = int(c_ptr.shape[0]) - 1

    grid = (rows, triton.cdiv(k, _REMAP_BLOCK_K))
    _remap_selected_kernel[grid](
        relative,
        page_table,
        b_ptr,
        c_ptr,
        out,
        relative.stride(0),
        relative.stride(1),
        page_table.stride(0),
        page_table.stride(1),
        stride_b,
        out.stride(0),
        out.stride(1),
        k,
        page_table.shape[0],
        page_table.shape[1],
        num_reqs,
        HAS_BATCH_IDX=has_batch_idx,
        BLOCK_K=_REMAP_BLOCK_K,
        num_warps=_REMAP_NUM_WARPS,
    )
    return out


def _legacy_fallback(logits, lengths, page_table, cuq, row_starts, starts, batch_idx, out):
    """Fallback when FlashInfer gvr_2 refuses a layout and no `.so` port is configured."""
    if cuq is not None:
        from sgl_kernel import fast_topk_transform_fused

        pt = page_table[batch_idx] if batch_idx is not None else page_table
        res = fast_topk_transform_fused(
            score=logits,
            lengths=lengths,
            page_table_size_1=pt,
            cu_seqlens_q=cuq,
            topk=2048,
            row_starts=row_starts,
        )
        if out is not None and res.data_ptr() != out.data_ptr():
            out.copy_(res)
            return out
        return res

    from sgl_kernel import fast_topk_v2

    relative = fast_topk_v2(logits, lengths, 2048, row_starts=starts)
    return remap_selected(relative, page_table, batch_idx, out, cuq=cuq)


def topk_paged(logits, lengths, page_table, cuq, row_starts, batch_idx, out=None):
    """Selected-only prefill top-k + remap; avoids full `page_table[batch_idx]` expansion.

    Uses FlashInfer `gvr_2` + Triton `remap_selected` with zero `.so` dependency when
    `SGLANG_HCB_PREFILL_TOPK=fi_gvr2` or `SGLANG_HCB_PREFILL_PORT_SO` is unset.
    Falls back cleanly to `SGLANG_HCB_PREFILL_PORT_SO` (if explicitly set) or legacy
    `fast_topk_transform_fused` when `gvr_2` refuses a layout.

    out: optional destination (int32, contiguous, [rows, 2048]), returned; cuq may be
    None when batch_idx is given (C5b SGLANG_DSA_SKIP_DEAD_CU).
    """
    rows = logits.shape[0]
    if out is None:
        out = torch.empty((rows, 2048), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return out
    starts = (
        row_starts
        if row_starts is not None
        else torch.zeros(rows, dtype=torch.int32, device=logits.device)
    )
    has_so = bool(_so_path())
    use_fi = _TOPK == "fi_gvr2" or not has_so

    if use_fi:
        relative = _fi_select(logits, lengths, starts)
        if relative is not None:
            if _SHADOW and has_so:
                op = _ops()
                ref = torch.empty_like(out)
                op.topk(
                    logits,
                    lengths,
                    starts,
                    page_table[:1],
                    cuq[:2] if cuq is not None else _dummy_cuq(logits.device),
                    ref,
                    2,
                )
                _shadow("main", logits, starts, lengths, ref, relative)
            remap_selected(relative, page_table, batch_idx, out, cuq=cuq)
            _notice("selector-fi-gvr2-triton-remap", tuple(logits.shape))
            return out
        if not has_so:
            _notice("selector-legacy-fallback", tuple(logits.shape))
            return _legacy_fallback(
                logits, lengths, page_table, cuq, row_starts, starts, batch_idx, out
            )

    op = _ops()
    if batch_idx is None:
        op.topk(logits, lengths, starts, page_table, cuq, out, 1)
    else:
        relative = torch.empty_like(out)
        # Variant2 is index selection only; the page/cu views satisfy its shared
        # tensor API but are not read by that specialization.
        op.topk(
            logits,
            lengths,
            starts,
            page_table[:1],
            cuq[:2] if cuq is not None else _dummy_cuq(logits.device),
            relative,
            2,
        )
        op.remap(relative, page_table, batch_idx.to(torch.int64).contiguous(), out)
    _notice("selector-selected-remap", tuple(logits.shape))
    return out


# Default-OFF FlashInfer gvr_2 selector (SGLANG_HCB_PREFILL_TOPK=fi_gvr2) for the prefill DSA top-k: the HCB PAGED
# path above and the unfused draft-extend (MTP) path via fi_positions(). gvr_2's windowed output is int32 row-relative
# positions, identity + -1 tail for rows with <= 2048 positions, the same contract as the TRT port and fast_topk_v2.
_TOPK = os.environ.get("SGLANG_HCB_PREFILL_TOPK", "")
_SHADOW = enabled("SGLANG_HCB_PREFILL_TOPK_SHADOW")
_SHADOW_STATS = {}
_FALLBACKS = [0]


@lru_cache(maxsize=1)
def _fi():
    import time

    import flashinfer.topk_varlen as ftv
    from flashinfer.topk_varlen.topk_varlen import (
        _gvr2_top_k_varlen_check,
        top_k_varlen,
    )

    t = time.perf_counter()
    ftv.warmup_prefill(2048, 1 << 20)
    log.info("HCB_TOPK_FI warmup_prefill(2048) done in %.1f s", time.perf_counter() - t)
    return top_k_varlen, _gvr2_top_k_varlen_check


def _fi_select(logits, lengths, starts):
    """gvr_2 positions, or None when gvr_2 refuses this layout (the caller's deployed selector serves the call)."""
    run, fits = _fi()
    # gvr_2's own problem-size rule, the one top_k_varlen raises on (metadata only, no sync). It has no row-count or
    # width bound; it refuses e.g. a 1-row chunk whose width is not a multiple of 4 (pitch = width when rows == 1).
    if not fits(logits, lengths, 2048, row_starts=starts, backend="gvr_2"):
        _FALLBACKS[0] += 1
        n = _FALLBACKS[0]
        if n & (n - 1) == 0:
            log.info(
                "HCB_TOPK_FI fallback=%d (deployed selector) shape=%s stride=%s ptr16=%d",
                n,
                tuple(logits.shape),
                logits.stride(),
                logits.data_ptr() % 16,
            )
        return None
    idx = run(logits, lengths, 2048, backend="gvr_2", row_starts=starts)
    return idx[0] if isinstance(idx, (tuple, list)) else idx


def fi_positions(score, lengths, row_starts, legacy):
    """Draft-extend (MTP) unfused top-k: gvr_2 positions when the switch is on and gvr_2 takes the layout, else None
    (caller runs legacy)."""
    if _TOPK != "fi_gvr2" or not score.is_cuda:
        return None
    got = _fi_select(score, lengths, row_starts)
    if got is None:
        return None
    if _SHADOW:
        _shadow("mtp", score, row_starts, lengths, legacy(), got)
    _notice("mtp-fi-gvr2", tuple(score.shape))
    return got


def _shadow(tag, logits, starts, lengths, ref, got):
    # smoke-only: rows whose position sets differ; rows whose value multisets differ (beyond ties), and for up to 64
    # of those per call, which side torch.topk on the row's window agrees with
    def vals(p):
        v = torch.gather(
            logits,
            1,
            (starts.to(torch.int64)[:, None] + p.clamp(min=0).to(torch.int64)),
        )
        return torch.sort(
            torch.where(p < 0, torch.full_like(v, float("-inf")), v), 1
        ).values

    diff = (torch.sort(ref, 1).values != torch.sort(got, 1).values).any(1)
    vr, vg = vals(ref), vals(got)
    beyond = diff & (vr != vg).any(1)
    st = _SHADOW_STATS.setdefault(tag, [0, 0, 0, 0, 0, 0])
    st[0] += 1
    st[1] += ref.shape[0]
    st[2] += int(diff.sum())
    nb = int(beyond.sum())
    st[3] += nb
    if nb:
        for r in beyond.nonzero().flatten()[:64].tolist():
            s, n = int(starts[r]), int(lengths[r])
            k = min(2048, n)
            truth = torch.sort(
                torch.topk(logits[r, s : s + n], k).values, descending=True
            ).values
            st[4] += int(
                not torch.equal(
                    torch.sort(vg[r][vg[r] > float("-inf")], descending=True).values,
                    truth,
                )
            )
            st[5] += int(
                not torch.equal(
                    torch.sort(vr[r][vr[r] > float("-inf")], descending=True).values,
                    truth,
                )
            )
    if st[0] % 100 == 1 or nb:
        log.info(
            "HCB_TOPK_SHADOW path=%s calls=%d rows=%d differ=%d beyond_ties=%d fi_wrong=%d deployed_wrong=%d",
            tag,
            *st,
        )
