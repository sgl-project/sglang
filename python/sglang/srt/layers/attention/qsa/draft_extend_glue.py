"""SGLANG_Q38_QSA_DRAFT_EXTEND_GLUE (default off, read once): the MTP draft extend's glue between the TRT top-k and TRT's
grouped verify (draft_extend_union with SGLANG_Q38_QSA_TRT_VERIFY), ten launches cut to one:
- the indexer keeps the TRT top-k's own token expansion (block_indices._draft_extend_tokens: element for element what
  expand_qsa_block_indices builds from the same blocks, positions and lengths) instead of expanding again;
- the union attend hands those tokens to the verify as they are (stock floor-divides them back to blocks and
  expands them a third time) and builds the page table and request rows in one kernel (stock: .long(), two index
  copies, the gather, // page, arange, repeat_interleave).
Same table, rows and tokens as stock, so the same attention output and K/V pool bytes (L57 dextglue mb)."""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_QSA_DRAFT_EXTEND_GLUE", "0") == "1"
_LOGGED: set = set()


def _note(part: str, rows: int) -> None:
    if (part, rows) not in _LOGGED:  # once per row count, at graph capture
        _LOGGED.add((part, rows))
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info("L57_DEXT_GLUE engaged rows=%d rank=%d mode=draft_extend part=%s", rows, rank, part)


def topk_tokens(block_indices: torch.Tensor, final_topk: int):
    """The TRT top-k's token selection riding on its block indices, or None."""
    sel = getattr(block_indices, "_draft_extend_tokens", None)
    if not (
        isinstance(sel, torch.Tensor)
        and sel.dtype == torch.int32
        and sel.shape == (block_indices.shape[0], final_topk)
        and sel.is_contiguous()
    ):
        return None
    _note("tokens", sel.shape[0])
    return sel


@triton.jit
def _dext_table_kernel(R2T, R2T_STRIDE, ROWREQ, ROWREQ_STRIDE, TABLE, RIDX, NCOLS,
                       WIDTH: tl.constexpr, LOG2_PAGE: tl.constexpr, BLOCK: tl.constexpr):
    # table[r, c] = req_to_token[row_requests[r * WIDTH], c * PAGE] // PAGE (arithmetic shift = floor);
    # ridx[r * WIDTH + j] = r.
    tl.extra.cuda.gdc_wait()
    r = tl.program_id(0)
    cb = tl.program_id(1)
    req = tl.load(ROWREQ + r * WIDTH * ROWREQ_STRIDE).to(tl.int64)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    m = c < NCOLS
    slot = tl.load(R2T + req * R2T_STRIDE + (c.to(tl.int64) << LOG2_PAGE), mask=m, other=0)
    tl.store(TABLE + r.to(tl.int64) * NCOLS + c, slot >> LOG2_PAGE, mask=m)
    if cb == 0:
        tl.store(RIDX + r * WIDTH + tl.arange(0, WIDTH), tl.zeros([WIDTH], tl.int32) + r)
    tl.extra.cuda.gdc_launch_dependents()


def page_table(req_to_token, rows, width, page, max_tokens):
    """Empty (table, ridx) of _trt_verify_tables' shapes; fill_page_table writes them."""
    ncols = triton.cdiv(min(req_to_token.shape[1], max_tokens), page)
    dev = req_to_token.device
    return (torch.empty((rows // width, ncols), dtype=torch.int32, device=dev),
            torch.empty(rows, dtype=torch.int32, device=dev))


def fill_page_table(req_to_token, row_requests, table, ridx, width, page):
    """_trt_verify_tables' table and request rows in one launch."""
    block = 256
    _dext_table_kernel[(table.shape[0], triton.cdiv(table.shape[1], block))](
        req_to_token, req_to_token.stride(0), row_requests, row_requests.stride(0), table, ridx, table.shape[1],
        WIDTH=width, LOG2_PAGE=page.bit_length() - 1, BLOCK=block, num_warps=4, launch_pdl=True,
    )


def attend(*, q, k_new, v_new, k_cache, v_cache, loc, req_to_token, row_requests, token_indices, scale, width):
    """draft_extend_union.attend on TRT's grouped verify with the top-k's tokens; None (nothing launched) when
    that path would not serve the call, and the caller runs stock."""
    if torch.cuda.get_device_capability(q.device) == (10, 3):
        from sglang.srt.layers.attention.qsa import pool_union_ws_sm103 as ws
    else:
        return None
    from sglang.srt.layers.attention.qsa.pool_decode import FUSED_FP8_KV_WRITE, write_new_kv_e4m3

    rows = token_indices.shape[0]
    page = ws._TRT_PAGE
    if not (
        ws._TRT_VERIFY
        and torch.cuda.get_device_capability(q.device) == (10, 3)
        and ws.supported(q, k_cache, width)
        and rows > 0
        and rows % width == 0
        and width & (width - 1) == 0
        and page & (page - 1) == 0
        and token_indices.dtype == torch.int32
        and token_indices.is_contiguous()
        and req_to_token.dtype == torch.int32
        and req_to_token.stride(1) == 1
        and row_requests.dim() == 1
        and row_requests.numel() == rows
        and FUSED_FP8_KV_WRITE
        and k_new.dtype == v_new.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype != torch.bfloat16
    ):
        return None
    kv_heads, dim = k_cache.shape[1], k_cache.shape[2]
    q3 = q.view(rows, -1, dim)
    npages = k_cache.shape[0] // page
    kc = k_cache[: npages * page].view(npages, page, kv_heads, dim).permute(0, 2, 1, 3)
    vc = v_cache[: npages * page].view(npages, page, kv_heads, dim).permute(0, 2, 1, 3)
    table, ridx = page_table(req_to_token, rows, width, page, ws._TRT_MAX_TOKENS)
    if not ws._trt_v.takes_grouped(q3, kc, table, token_indices, page, width):
        return None
    fill_page_table(req_to_token, row_requests, table, ridx, width, page)
    nk = k_new.reshape(rows, kv_heads * dim)
    nv = v_new.reshape(rows, kv_heads * dim)
    write_new_kv_e4m3(k_cache, v_cache, nk, nv, loc, rows, kv_heads, dim, True, {"launch_pdl": True})
    _note("attend", rows)
    res = ws._trt_v.fp8_sparse_gqa_verify_grouped(q3, kc, vc, table, token_indices, ridx, page, scale, width)
    return res.view(rows, -1)
