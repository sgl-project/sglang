"""Padding-preserving logical-to-physical HiSparse slot translation."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _translate_padded_hisparse_locations_1d(
    mapping,
    locations,
    output,
    count: tl.int64,
    stride: tl.int64,
    UNIT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offset < count
    src_ptr = locations + (offset if UNIT_STRIDE else offset * stride)
    loc = tl.load(src_ptr, mask=mask, other=-1)
    physical = tl.load(
        mapping + tl.maximum(loc, 0).to(tl.int64),
        mask=mask & (loc >= 0),
        other=0,
    )
    out_dtype = output.dtype.element_ty
    tl.store(
        output + offset,
        tl.where(loc >= 0, physical.to(out_dtype), loc.to(out_dtype)),
        mask=mask,
    )


@triton.jit
def _translate_padded_hisparse_locations_2d(
    mapping,
    locations,
    output,
    count: tl.int64,
    cols: tl.int64,
    stride0: tl.int64,
    stride1: tl.int64,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offset < count
    row = offset // cols
    col = offset - row * cols
    src_offset = row * stride0 + col * stride1
    loc = tl.load(locations + src_offset, mask=mask, other=-1)
    physical = tl.load(
        mapping + tl.maximum(loc, 0).to(tl.int64),
        mask=mask & (loc >= 0),
        other=0,
    )
    out_dtype = output.dtype.element_ty
    tl.store(
        output + offset,
        tl.where(loc >= 0, physical.to(out_dtype), loc.to(out_dtype)),
        mask=mask,
    )


def translate_padded_hisparse_locations(
    mapping: torch.Tensor,
    locations: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Translate logical token locations into physical GPU cache rows.

    Tensor layout:
      mapping: contiguous 1D [num_mapping_entries].
        mapping[logical_slot] = physical GPU cache row for that logical slot.
      locations: N-D (ndim >= 1) tensor of logical slots; negative values mean padding.
      output: contiguous tensor with the same shape as ``locations``.
        output[...] = mapping[locations[...]] for a nonnegative location;
        otherwise output[...] = locations[...], preserving the padding value.

    Inputs are int32/int64 tensors on the same device and remain unchanged.
    Output uses that device and ``out_dtype`` (or the promoted integer dtype
    of both inputs when ``out_dtype`` is None).
    """
    assert mapping.ndim == 1 and mapping.is_contiguous()
    assert locations.ndim >= 1
    assert mapping.device == locations.device
    assert mapping.dtype in (torch.int32, torch.int64)
    assert locations.dtype in (torch.int32, torch.int64)
    resolved_dtype = (
        torch.promote_types(mapping.dtype, locations.dtype)
        if out_dtype is None
        else out_dtype
    )
    assert resolved_dtype in (torch.int32, torch.int64)
    output = torch.empty(
        locations.shape,
        device=locations.device,
        dtype=resolved_dtype,
    )
    count = locations.numel()
    if count == 0:
        return output

    flat_out = output.view(-1)
    if locations.is_contiguous():
        block = 512
        _translate_padded_hisparse_locations_1d[(triton.cdiv(count, block),)](
            mapping,
            locations.reshape(-1),
            flat_out,
            count,
            1,
            UNIT_STRIDE=True,
            BLOCK=block,
            num_warps=4,
        )
    elif locations.ndim == 1:
        block = 256
        _translate_padded_hisparse_locations_1d[(triton.cdiv(count, block),)](
            mapping,
            locations,
            flat_out,
            count,
            locations.stride(0),
            UNIT_STRIDE=False,
            BLOCK=block,
            num_warps=4,
        )
    elif locations.ndim == 2:
        block = 256
        _translate_padded_hisparse_locations_2d[(triton.cdiv(count, block),)](
            mapping,
            locations,
            flat_out,
            count,
            locations.shape[1],
            locations.stride(0),
            locations.stride(1),
            BLOCK=block,
            num_warps=4,
        )
    else:
        block = 512
        _translate_padded_hisparse_locations_1d[(triton.cdiv(count, block),)](
            mapping,
            locations.contiguous().view(-1),
            flat_out,
            count,
            1,
            UNIT_STRIDE=True,
            BLOCK=block,
            num_warps=4,
        )
    return output
