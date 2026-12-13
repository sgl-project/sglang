"""Token-major alignment, and the Mamba state entry views of the static pool.

A token-major unified entry holds every layer's rows of one token at fixed
offsets, each row padded to ``ROW_ALIGN_BYTES`` and the entry to
``ENTRY_ALIGN_BYTES`` (`kv/layout/unit.py`, `token_major`). The Mamba state
(``build_mamba_entry_views``) lays one slot's layers out the same way;
``anchor_bytes`` is the pool region's offset inside the raw buffer.
"""

from typing import List, Optional, Sequence, Tuple

import torch

ENTRY_ALIGN_BYTES = 32
ROW_ALIGN_BYTES = 16


def store_dtype_for(kv_cache_dtype: torch.dtype) -> torch.dtype:
    """The dtype a KV cache dtype's rows are stored as: fp8 rows as uint8."""
    if kv_cache_dtype in (
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    ):
        return torch.uint8
    return kv_cache_dtype


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out


def _contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    strides = []
    acc = 1
    for s in reversed(shape):
        strides.append(acc)
        acc *= int(s)
    return tuple(reversed(strides))


def align_entry_bytes(num_bytes: int) -> int:
    """Round a slot's byte sum up to the entry alignment."""
    return -(-num_bytes // ENTRY_ALIGN_BYTES) * ENTRY_ALIGN_BYTES


def align_part_offset(num_bytes: int) -> int:
    """Round a part's byte offset inside the entry up to the row alignment."""
    return -(-num_bytes // ROW_ALIGN_BYTES) * ROW_ALIGN_BYTES


def mamba_entry_bytes(
    *,
    layer_num: int,
    conv_state_shapes: Sequence[Sequence[int]],
    conv_dtype: torch.dtype,
    temporal_state_shape: Sequence[int],
    temporal_dtype: torch.dtype,
) -> int:
    """Bytes occupied by one Mamba slot across all layers (conv + temporal)."""
    total = 0
    for shape in conv_state_shapes:
        total += layer_num * _prod(shape) * conv_dtype.itemsize
    total += layer_num * _prod(temporal_state_shape) * temporal_dtype.itemsize
    return total


def build_mamba_entry_views(
    raw: torch.Tensor,
    *,
    layer_num: int,
    conv_state_shapes: Sequence[Sequence[int]],
    conv_dtype: torch.dtype,
    temporal_state_shape: Sequence[int],
    temporal_dtype: torch.dtype,
    max_slots: int,
    anchor_bytes: int = 0,
    entry_bytes: Optional[int] = None,
    offset_bytes: int = 0,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Per-slot envelope views over ``raw`` for Mamba state.

    Layout of one block: ``[conv[0] rows × layers][conv[1] rows × layers]...
    [temporal rows × layers]``, starting ``offset_bytes`` into a slot's entry
    of ``entry_bytes`` (the block's own size when omitted, i.e. a standalone
    envelope). Each returned view has shape ``(num_layers, max_slots,
    *inner_shape)`` matching ``MambaPool.State.conv[i]`` / ``.temporal``.
    Mamba state is always token-granular (page_size == 1).
    """
    if entry_bytes is None:
        entry_bytes = mamba_entry_bytes(
            layer_num=layer_num,
            conv_state_shapes=conv_state_shapes,
            conv_dtype=conv_dtype,
            temporal_state_shape=temporal_state_shape,
            temporal_dtype=temporal_dtype,
        )

    conv_itemsize = conv_dtype.itemsize
    assert entry_bytes % conv_itemsize == 0, (
        f"misaligned mamba spec: per-slot entry_bytes={entry_bytes} is not a "
        f"multiple of the conv-state itemsize {conv_itemsize} B"
    )
    assert anchor_bytes % conv_itemsize == 0, (
        f"misaligned mamba spec: anchor_bytes={anchor_bytes} is not a multiple "
        f"of the conv-state itemsize {conv_itemsize} B"
    )
    as_conv_dtype = raw[: raw.numel() // conv_itemsize * conv_itemsize].view(conv_dtype)
    conv_slot_stride_elems = entry_bytes // conv_itemsize

    offset_bytes_within_entry = offset_bytes
    conv_views: List[torch.Tensor] = []
    for shape in conv_state_shapes:
        inner_shape_bytes = _prod(shape) * conv_itemsize
        assert inner_shape_bytes % conv_itemsize == 0
        offset_elems = (anchor_bytes + offset_bytes_within_entry) // conv_itemsize
        stride = (
            inner_shape_bytes // conv_itemsize,
            conv_slot_stride_elems,
        ) + _contiguous_strides(shape)
        conv_views.append(
            torch.as_strided(
                as_conv_dtype,
                size=(layer_num, max_slots) + tuple(shape),
                stride=stride,
                storage_offset=offset_elems,
            )
        )
        offset_bytes_within_entry += layer_num * inner_shape_bytes

    # The temporal view's storage_offset is computed in temporal-dtype elements
    # by integer-dividing a byte offset by itemsize, so every term of that byte
    # offset (entry stride, anchor, the conv region) must be a whole multiple of
    # itemsize or the offset truncates and mis-places the view.
    itemsize = temporal_dtype.itemsize
    assert entry_bytes % itemsize == 0, (
        f"misaligned mamba spec: per-slot entry_bytes={entry_bytes} is not a "
        f"multiple of the temporal-state itemsize {itemsize} B; the temporal "
        f"view's storage_offset would truncate and mis-place the state"
    )
    assert anchor_bytes % itemsize == 0, (
        f"misaligned mamba spec: anchor_bytes={anchor_bytes} is not a multiple "
        f"of the temporal-state itemsize {itemsize} B"
    )
    inner_shape_bytes = _prod(temporal_state_shape) * itemsize
    assert inner_shape_bytes % itemsize == 0, (
        f"misaligned mamba spec: temporal inner_shape_bytes={inner_shape_bytes} "
        f"is not a multiple of the temporal-state itemsize {itemsize} B"
    )
    assert (anchor_bytes + offset_bytes_within_entry) % itemsize == 0, (
        f"misaligned mamba spec: temporal region byte offset "
        f"{anchor_bytes + offset_bytes_within_entry} is not a multiple of the "
        f"temporal-state itemsize {itemsize} B"
    )
    offset_elems = (anchor_bytes + offset_bytes_within_entry) // itemsize
    as_temporal_dtype = raw[: raw.numel() // itemsize * itemsize].view(temporal_dtype)
    stride = (
        inner_shape_bytes // itemsize,
        entry_bytes // itemsize,
    ) + _contiguous_strides(temporal_state_shape)
    temporal_view = torch.as_strided(
        as_temporal_dtype,
        size=(layer_num, max_slots) + tuple(temporal_state_shape),
        stride=stride,
        storage_offset=offset_elems,
    )
    return conv_views, temporal_view
