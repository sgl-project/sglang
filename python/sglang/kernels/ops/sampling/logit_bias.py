"""Add sparse logit_bias entries to logits in place, in one launch."""

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 256


# The entry count changes every step: specializing on it would recompile mid-serving.
@triton.jit(do_not_specialize=["num_entries"])
def _add_logit_bias_kernel(
    logits_ptr,
    rows_ptr,
    token_ids_ptr,
    values_ptr,
    num_entries,
    rows_per_request,
    row_stride,
    col_stride,
    BLOCK_SIZE: tl.constexpr,
):
    entries = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = entries < num_entries
    rows = tl.load(rows_ptr + entries, mask=mask, other=0).to(tl.int64)
    cols = tl.load(token_ids_ptr + entries, mask=mask, other=0).to(tl.int64)
    values = tl.load(values_ptr + entries, mask=mask, other=0.0)
    for k in range(rows_per_request):
        ptrs = (
            logits_ptr + (rows * rows_per_request + k) * row_stride + cols * col_stride
        )
        x = tl.load(ptrs, mask=mask)
        x = x.to(tl.float32) + values
        tl.store(ptrs, x.to(logits_ptr.dtype.element_ty), mask=mask)


def add_logit_bias(
    logits: torch.Tensor,
    rows: torch.Tensor,
    token_ids: torch.Tensor,
    values: torch.Tensor,
    rows_per_request: int,
) -> None:
    """For each entry i and k < rows_per_request, add fp32 ``values[i]`` to
    ``logits[rows[i] * rows_per_request + k, token_ids[i]]`` in place, rounding the
    fp32 sum once to the logits dtype.

    CUDA; 2D fp32, bf16, or fp16 logits of any strides; contiguous 1D ``rows``,
    ``token_ids`` (integer), and ``values``. Indices are not bounds-checked. The
    entries of one row must have distinct token ids: duplicates race.
    """
    num_entries = rows.numel()
    if num_entries == 0:
        return
    _add_logit_bias_kernel[(triton.cdiv(num_entries, _BLOCK_SIZE),)](
        logits,
        rows,
        token_ids,
        values,
        num_entries,
        rows_per_request,
        logits.stride(0),
        logits.stride(1),
        BLOCK_SIZE=_BLOCK_SIZE,
    )
