"""L44 speculative-decode glue removal (SGLANG_Q38_SPEC_GLUE=1, default off).

* gather_rows / gather_rows_multi: raw-bit row gathers that replace
  ``F.embedding`` (indexSelectSmallIndex, ~9 us for 12 bf16 rows of 2560) and the
  K14 draft-extend prune's four ``index_select`` calls with one launch. Values are
  copied as unsigned integers of the element width, so outputs are bitwise equal.
* const_like: cached device constants whose values depend only on host ints, so
  per-replay ``fill_`` / clamp chains become one more field of the grouped
  ``_small_copy_kernel`` launch the runner already issues.
"""

import os

import torch
import triton
import triton.language as tl

_L70_GLUE_LOGGED = False
ENABLED = os.environ.get("SGLANG_Q38_SPEC_GLUE", "0").lower() in ("1", "true", "yes")
# Debug only: syncs to compare host-derived values against the device chain.
CHECK = os.environ.get("SGLANG_L44_GLUE_CHECK", "0").lower() in ("1", "true", "yes")

_BITS = {1: 8, 2: 16, 4: 32, 8: 64}


@triton.jit
def _l44_gather_rows_kernel(
    sources,
    destinations,
    source_row_strides,
    row_elems,
    index,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src_row = tl.load(index + row).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if tl.program_id(2) == i:
            src = sources[i]
            dst = destinations[i]
            if BIT_WIDTHS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BIT_WIDTHS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BIT_WIDTHS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            else:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            mask = cols < row_elems[i]
            values = tl.load(src + src_row * source_row_strides[i] + cols, mask=mask)
            tl.store(dst + row.to(tl.int64) * row_elems[i] + cols, values, mask=mask)


def _gatherable(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.ndim >= 2
        and t.element_size() in _BITS
        and t[0].is_contiguous()
    )


def gather_rows_multi(tensors, index: torch.Tensor):
    """``[t.index_select(0, index) for t in tensors]`` in one launch, or None when a
    tensor is not a row-gatherable CUDA tensor (caller keeps the stock path)."""
    if not 1 <= len(tensors) <= 4 or index.ndim != 1 or not index.is_cuda:
        return None
    if index.dtype not in (torch.int32, torch.int64):
        return None
    if not all(_gatherable(t) for t in tensors) or any(t.device != index.device for t in tensors):
        return None
    n = index.numel()
    outs = [torch.empty((n, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in tensors]
    global _L70_GLUE_LOGGED
    if not _L70_GLUE_LOGGED:
        _L70_GLUE_LOGGED = True
        import logging
        logging.getLogger(__name__).info("L44 GLUE engaged: gather_rows_multi n=%d tensors=%d", n, len(tensors))
    if n == 0:
        return outs
    row_elems = tuple(t[0].numel() for t in tensors)
    block = 1024 if max(row_elems) >= 1024 else triton.next_power_of_2(max(row_elems))
    _l44_gather_rows_kernel[(n, triton.cdiv(max(row_elems), block), len(tensors))](
        tuple(tensors),
        tuple(outs),
        tuple(t.stride(0) for t in tensors),
        row_elems,
        index,
        BIT_WIDTHS=tuple(_BITS[t.element_size()] for t in tensors),
        BLOCK=block,
        num_warps=4,
    )
    return outs


def embedding(weight: torch.Tensor, ids: torch.Tensor):
    """``F.embedding(ids, weight)`` for a plain 2-D table, or None."""
    if weight.ndim != 2 or weight.stride(1) != 1:
        return None
    flat = ids.reshape(-1)
    out = gather_rows_multi((weight,), flat)
    if out is None:
        return None
    return out[0].view(*ids.shape, weight.shape[1])


_CONSTANTS = {}


def const_like(buf: torch.Tensor, value: int):
    """A cached device tensor shaped and typed like ``buf`` holding ``value``; None
    under stream capture (the caller then keeps its fill)."""
    key = (buf.device, buf.dtype, tuple(buf.shape), int(value))
    t = _CONSTANTS.get(key)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        t = torch.full(buf.shape, int(value), dtype=buf.dtype, device=buf.device)
        _CONSTANTS[key] = t
    return t
