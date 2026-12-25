"""Token-major cache views over one raw byte buffer.

Each token slot owns one ENTRY holding every layer's state at fixed offsets,
and a page is ``page_size`` entries back to back:

    entry bytes = [ K_0 | V_0 | K_1 | V_1 | ... ]  (MHA)
                  [ lat_0 | lat_1 | ... ]           (MLA)
    byte(t, part, l) = anchor + t * entry_bytes + part offset + l * layer stride

so every per-layer view is ``(num_slots, *row_shape)`` with slot stride
``entry_bytes``, indexed by the physical token id. The Mamba state
(``build_mamba_entry_views``) uses the same per-slot entry. ``anchor_bytes``
is the pool region's offset inside the raw buffer.
"""

from typing import List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import DraftPartDecl, MLAGeometry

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


class DensePart(msgspec.Struct, frozen=True, kw_only=True):
    """One row family inside the entry: ``layer_num`` rows of ``row_shape``,
    layer ``l`` at ``offset_bytes + l * layer_stride_bytes``."""

    name: str
    offset_bytes: int
    layer_stride_bytes: int
    layer_num: int
    row_shape: Tuple[int, ...]
    dtype: torch.dtype
    layer_offsets: Optional[Tuple[int, ...]] = None

    def row_bytes(self) -> int:
        return _prod(self.row_shape) * self.dtype.itemsize

    def layer_offset_bytes(self, layer: int) -> int:
        if self.layer_offsets is not None:
            return self.layer_offsets[layer]
        return self.offset_bytes + layer * self.layer_stride_bytes


class DenseEntryLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Byte layout of one slot's entry; ``entry_bytes`` is the slot stride of
    every view built over it."""

    entry_bytes: int
    parts: Tuple[DensePart, ...]

    def __post_init__(self):
        self.validate()

    def part(self, name: str) -> DensePart:
        for p in self.parts:
            if p.name == name:
                return p
        raise KeyError(f"no part {name!r} in {[p.name for p in self.parts]}")

    def validate(self) -> None:
        assert self.entry_bytes % ENTRY_ALIGN_BYTES == 0, (
            f"entry_bytes={self.entry_bytes} is not a multiple of {ENTRY_ALIGN_BYTES}"
        )
        spans = []
        for p in self.parts:
            row = p.row_bytes()
            assert (
                p.offset_bytes % ROW_ALIGN_BYTES == 0
                and p.layer_stride_bytes % ROW_ALIGN_BYTES == 0
                and row % p.dtype.itemsize == 0
            ), (
                f"part {p.name!r}: offset {p.offset_bytes}, layer stride "
                f"{p.layer_stride_bytes} must be {ROW_ALIGN_BYTES}-byte aligned; "
                f"the {row}-byte payload must fit its dtype"
            )
            assert p.layer_offsets is None or len(p.layer_offsets) == p.layer_num
            for l in range(p.layer_num):
                lo = p.layer_offset_bytes(l)
                assert lo % ROW_ALIGN_BYTES == 0
                assert 0 <= lo and lo + row <= self.entry_bytes, (
                    f"part {p.name!r} layer {l} spans [{lo}, {lo + row}) outside "
                    f"the {self.entry_bytes}-byte entry"
                )
                spans.append((lo, lo + row, p.name, l))
        spans.sort()
        for a, b in zip(spans, spans[1:]):
            assert a[1] <= b[0], (
                f"parts overlap: {a[2]}[{a[3]}] [{a[0]}, {a[1]}) and "
                f"{b[2]}[{b[3]}] [{b[0]}, {b[1]})"
            )


def build_dense_views(
    raw: torch.Tensor,
    *,
    layout: DenseEntryLayout,
    part_name: str,
    num_slots: int,
    anchor_bytes: int = 0,
) -> List[torch.Tensor]:
    """Per-layer views of one part: ``(num_slots, *row_shape)`` with slot
    stride ``layout.entry_bytes``, indexed by the physical token id
    (``paged_view`` regroups them by page).
    """
    part = layout.part(part_name)
    itemsize = part.dtype.itemsize
    assert layout.entry_bytes % itemsize == 0 and anchor_bytes % itemsize == 0, (
        f"build_dense_views: entry {layout.entry_bytes} B and anchor "
        f"{anchor_bytes} B must be multiples of the {part.dtype} itemsize"
    )
    end = anchor_bytes + num_slots * layout.entry_bytes
    assert end <= raw.numel() * raw.itemsize, (
        f"build_dense_views: {num_slots} slots of {layout.entry_bytes} B end at byte "
        f"{end} but the raw buffer holds only {raw.numel() * raw.itemsize} bytes"
    )
    as_dtype_view = raw[: raw.numel() // itemsize * itemsize].view(part.dtype)
    stride = (layout.entry_bytes // itemsize, *_contiguous_strides(part.row_shape))
    views: List[torch.Tensor] = []
    for layer in range(part.layer_num):
        # Part offsets and layer strides are ROW_ALIGN_BYTES-aligned (validate()).
        base_bytes = anchor_bytes + part.layer_offset_bytes(layer)
        views.append(
            torch.as_strided(
                as_dtype_view,
                size=(num_slots, *part.row_shape),
                stride=stride,
                storage_offset=base_bytes // itemsize,
            )
        )
    return views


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


def _draft_row_strides(part: DraftPartDecl) -> Tuple[int, ...]:
    """The aligned bytes of each row a fused draft lane keeps per token: its
    latent row (MLA geometry), else its K and V rows."""
    g = part.geometry
    itemsize = store_dtype_for(g.kv_cache_dtype).itemsize
    if isinstance(g, MLAGeometry):
        return (align_part_offset((g.kv_lora_rank + g.qk_rope_head_dim) * itemsize),)
    return (
        align_part_offset(g.head_num * g.head_dim * itemsize),
        align_part_offset(g.head_num * g.v_head_dim * itemsize),
    )


def draft_rows_bytes(part: DraftPartDecl) -> int:
    """A fused draft part's bytes per token, before the host entry's alignment."""
    return part.lane_num * sum(_draft_row_strides(part))


def draft_rows(part: DraftPartDecl, offset_bytes: int) -> Tuple[DensePart, ...]:
    """A fused draft part's rows, laid out from ``offset_bytes`` inside the
    host entry: one latent row per lane (``draft_kv``) for an MLA geometry,
    else a K and a V row per lane (``draft_k``, ``draft_v``)."""
    g = part.geometry
    store_dtype = store_dtype_for(g.kv_cache_dtype)
    strides = _draft_row_strides(part)
    if isinstance(g, MLAGeometry):
        shapes = {"draft_kv": (1, g.kv_lora_rank + g.qk_rope_head_dim)}
    else:
        shapes = {
            "draft_k": (g.head_num, g.head_dim),
            "draft_v": (g.head_num, g.v_head_dim),
        }
    return tuple(
        DensePart(
            name=name,
            offset_bytes=offset_bytes + sum(strides[:i]),
            layer_stride_bytes=sum(strides),
            layer_num=part.lane_num,
            row_shape=shape,
            dtype=store_dtype,
        )
        for i, (name, shape) in enumerate(shapes.items())
    )


def replicated_token_layout(parts, draft: DraftPartDecl):
    """Keep target rows intact across equal-width replicated draft entries.

    Target rows are greedily balanced across the replicas' padding prefixes.
    A target token strides over every replica; draft tokens stride over one.
    """
    replicas = draft.token_replicas
    used = [0] * replicas
    offsets = {p.name: [None] * p.layer_num for p in parts}
    rows = sorted(
        (
            (p.row_bytes(), p.name, layer, p)
            for p in parts
            for layer in range(p.layer_num)
        ),
        key=lambda row: (-row[0], row[1], row[2]),
    )
    for nbytes, name, layer, part in rows:
        bucket = min(range(replicas), key=used.__getitem__)
        offsets[name][layer] = (bucket, used[bucket])
        used[bucket] += align_part_offset(nbytes)
    prefix = max(used)
    stride = align_entry_bytes(prefix + draft_rows_bytes(draft))
    target = tuple(
        msgspec.structs.replace(
            p,
            layer_offsets=tuple(
                bucket * stride + offset for bucket, offset in offsets[p.name]
            ),
        )
        for p in parts
    )
    draft_parts = draft_rows(draft, prefix)
    all_draft = tuple(
        msgspec.structs.replace(
            p, name=f"{p.name}.{r}", offset_bytes=p.offset_bytes + r * stride
        )
        for r in range(replicas)
        for p in draft_parts
    )
    return (
        DenseEntryLayout(entry_bytes=stride * replicas, parts=target + all_draft),
        DenseEntryLayout(entry_bytes=stride, parts=draft_parts),
    )
