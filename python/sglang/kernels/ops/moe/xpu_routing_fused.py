"""XPU-only Triton kernels that fold the small eager ops around MoE routing.

Each replaces a chain of launch-bound elementwise kernels (arange / compare /
where / masked_fill / index) with a single launch, and reads every count from
device memory, so both are safe inside an XPU graph.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _finish_route_kernel(
    w_ptr,
    i_ptr,
    w_alt_ptr,
    i_alt_ptr,
    input_ids_ptr,
    num_valid_ptr,
    alt_token_id,
    top_k,
    HAS_ALT: tl.constexpr,
    HAS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < top_k
    offs = row * top_k + cols
    w = tl.load(w_ptr + offs, mask=mask)
    i = tl.load(i_ptr + offs, mask=mask)
    if HAS_ALT:
        if tl.load(input_ids_ptr + row) == alt_token_id:
            w = tl.load(w_alt_ptr + offs, mask=mask)
            i = tl.load(i_alt_ptr + offs, mask=mask)
    if HAS_PAD:
        if row >= tl.load(num_valid_ptr):
            w = tl.zeros_like(w)
            i = tl.full(i.shape, -1, i.dtype)
    tl.store(w_ptr + offs, w, mask=mask)
    tl.store(i_ptr + offs, i, mask=mask)


def finish_route_xpu(
    weights: torch.Tensor,
    ids: torch.Tensor,
    weights_alt: Optional[torch.Tensor] = None,
    ids_alt: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    alt_token_id: int = -1,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> None:
    """In place on ``weights`` / ``ids`` ([T, top_k], contiguous): rows whose
    token is ``alt_token_id`` take the ``*_alt`` result, then rows at or past
    ``num_token_non_padded`` get id -1 and weight 0."""
    has_alt = input_ids is not None
    has_pad = num_token_non_padded is not None
    if not (has_alt or has_pad):
        return
    num_rows, top_k = ids.shape
    if num_rows == 0:
        return
    _finish_route_kernel[(num_rows,)](
        w_ptr=weights,
        i_ptr=ids,
        w_alt_ptr=weights_alt if has_alt else weights,
        i_alt_ptr=ids_alt if has_alt else ids,
        input_ids_ptr=input_ids if has_alt else ids,
        num_valid_ptr=num_token_non_padded if has_pad else ids,
        alt_token_id=alt_token_id,
        top_k=top_k,
        HAS_ALT=has_alt,
        HAS_PAD=has_pad,
        BLOCK=triton.next_power_of_2(top_k),
    )


@triton.jit
def _map_local_experts_kernel(ids_ptr, map_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    e = tl.load(ids_ptr + offs, mask=mask, other=-1)
    routed = e >= 0
    local = tl.load(map_ptr + tl.maximum(e, 0), mask=mask & routed, other=-1)
    tl.store(
        out_ptr + offs,
        tl.where(routed, local, -1).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def map_local_experts_xpu(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """``-1 if id < 0 else local_expert_mapping[id]`` in one launch."""
    ids = topk_ids.contiguous()
    out = torch.empty_like(ids, dtype=local_expert_mapping.dtype)
    n = ids.numel()
    if n:
        block = 1024
        _map_local_experts_kernel[(triton.cdiv(n, block),)](
            ids_ptr=ids, map_ptr=local_expert_mapping, out_ptr=out, n=n, BLOCK=block
        )
    return out
