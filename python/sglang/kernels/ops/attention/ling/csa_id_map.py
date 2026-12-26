"""Request-local CSA token IDs -> MLA indices; no change to selector ordering."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_kernel(
    IDS,
    VISIBLE,
    REQUEST,
    SOURCE,
    OUT,
    width: tl.constexpr,
    active,
    source_rows,
    source_cols,
    id_sr,
    id_sc,
    vis_stride,
    req_stride,
    src_sr,
    src_sc,
    PAGE_SIZE: tl.constexpr,
    RAGGED: tl.constexpr,
    TABLE_BY_QUERY_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = row < active
    length = tl.load(VISIBLE + row * vis_stride, mask=in_row, other=0)
    local = tl.load(
        IDS + row * id_sr + col.to(tl.int64) * id_sc,
        mask=in_row & (col < width),
        other=-1,
    ).to(tl.int64)
    valid = in_row & (local >= 0) & (local < length)
    if RAGGED:
        # Offsets cover the real tokens only. Missing trailing offsets are zero.
        base = tl.load(
            SOURCE + row * src_sr, mask=in_row & (row < source_rows), other=0
        )
        physical = local + base.to(tl.int64)
    else:
        # PAGE_SIZE=1 handles an expanded token table. Otherwise read page IDs.
        if TABLE_BY_QUERY_ROW:
            req = row
        else:
            req = tl.load(REQUEST + row * req_stride, mask=in_row, other=0).to(tl.int64)
            req = tl.where(req < 0, req + source_rows, req)
        safe = tl.minimum(tl.maximum(local, 0) // PAGE_SIZE, source_cols - 1)
        physical = tl.load(
            SOURCE + req * src_sr + safe * src_sc,
            mask=valid & (req >= 0) & (req < source_rows),
            other=-1,
        )
        if PAGE_SIZE > 1:
            physical = tl.where(
                physical >= 0, physical.to(tl.int64) * PAGE_SIZE + local % PAGE_SIZE, -1
            )
    tl.store(OUT + row * width + col, tl.where(valid, physical, -1), mask=col < width)


def try_map_indices(
    ids, visible, requests, table, offsets, *, table_by_query_row=False, page_size=1
):
    """Return None for unsupported layouts; no device data is read on the host."""
    ragged = offsets is not None
    source = offsets if ragged else table
    req = visible if ragged or table_by_query_row else requests
    ints = (torch.int32, torch.int64)
    if (
        source is None
        or req is None
        or source.ndim != (1 if ragged else 2)
        or visible.ndim != 1
        or req.ndim != 1
        or (not ragged and (0 in table.shape or len(req) != len(visible)))
        or any(
            t.device != ids.device or t.dtype not in ints
            for t in (ids, visible, req, source)
        )
    ):
        return None

    rows, width = ids.shape
    out = torch.empty((rows, width), device=ids.device, dtype=torch.int32)
    if not out.numel():
        return out
    block = 512
    _map_kernel[(rows, triton.cdiv(width, block))](
        ids,
        visible,
        req,
        source,
        out,
        width,
        len(visible),
        len(source),
        0 if ragged else table.shape[1],
        *ids.stride(),
        visible.stride(0),
        req.stride(0),
        source.stride(0),
        0 if ragged else table.stride(1),
        PAGE_SIZE=page_size,
        RAGGED=ragged,
        TABLE_BY_QUERY_ROW=table_by_query_row,
        BLOCK=block,
    )
    return out
