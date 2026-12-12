"""Where a unified sub-pool's bytes live, and the identity peers compare.

A sub-pool's unit is one page of ``page_size`` tokens, or one entry for state
and request sub-pools. Its ``UnitLayout`` names how the planner laid the unit
out and lists every row type it holds: one family of one part across the
layers (a draft runner's lanes) that read it, each layer's offset in the unit
and how the rows step through it. Views take their tensors from it
(`rows_view`); PD peers and L3 namespaces compare its canonical encoding
(`identity`).
"""

import hashlib
import math
from typing import Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.layout.token_major import (
    ROW_ALIGN_BYTES,
    DenseEntryLayout,
    align_entry_bytes,
    align_part_offset,
)

# How the planner lays a unit out: token entries side by side; token entries
# holding a draft replicated over DCP ranks; a page of one region per layer and
# family; one typed slot (state and request sub-pools).
TOKEN_MAJOR = "token_major"
REPLICATED = "replicated"
LAYER_MAJOR = "layer_major"
SLOTS = "slots"

# The identity encoding's version; persisted namespaces name it (`ul1-`).
IDENTITY_VERSION = 1

# The families of a target's K, V and latent rows.
KV_FAMILIES = ("k", "v", "kv")


class TypeRows(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One family of one part: row ``r`` of layer ``layer_ids[i]`` in physical
    unit ``u`` starts at byte ``u * page_bytes + layer_offsets[i] + r *
    row_stride`` of the arena."""

    part: str
    family: str
    # What reads each offset: a model layer for the target's rows, a lane of
    # the draft region for a draft runner's; none for a part without layers,
    # which has one offset.
    layer_ids: Tuple[int, ...] = ()
    layer_offsets: Tuple[int, ...]
    row_stride: int
    # P; P times the replicas of a draft replicated over DCP ranks; 1 for a slot.
    rows_per_page: int
    row_shape: Tuple[int, ...]
    # Elements at the start of each row a value read takes when the row holds
    # the value inside the key (an MLA latent: its kv_lora_rank); none otherwise.
    value_width: Optional[int] = None
    # What the rows hold; a view may read them as a storage dtype as wide.
    dtype: torch.dtype
    # "target", or "draft.<runner>" for the lanes a fused draft's runner reads.
    owner: str = "target"


class UnitLayout(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    strategy: str
    page_size: int
    page_bytes: int
    types: Tuple[TypeRows, ...]

    @property
    def entry_bytes(self) -> int:
        return self.page_bytes // self.page_size

    def packed(self, rows: TypeRows) -> bool:
        """Whether ``rows`` step through consecutive units at one stride, so
        a view may read them as one flat run of rows."""
        return self.page_bytes == rows.rows_per_page * rows.row_stride

    @property
    def whole_pages(self) -> bool:
        """Whether a copy of some of a page's tokens takes the whole page: the
        page is laid out layer by layer, however its rows pack."""
        return self.strategy == LAYER_MAJOR

    def rows(self, *, part: str, family: str, owner: str = "target") -> TypeRows:
        """The rows of ``part``'s ``family`` that ``owner`` writes."""
        for rows in self.types:
            if (rows.part, rows.family, rows.owner) == (part, family, owner):
                return rows
        raise KeyError(f"the unit holds no {owner} {part}.{family} rows")

    def validate(self) -> None:
        """Refuse rows a reader could not take or could not find: one row type
        for each (owner, part, family), since a view looks its rows up by that
        key (`rows`); one layer id per offset, each id once (or no id for the
        one offset of a part without layers), since a view selects a layer's
        rows by its id; no negative dimension in a row's shape, which a view
        takes as its tensor's (a row of no dimensions is one element, one of a
        zero dimension none); a value prefix (`value_width`) within the row;
        rows a whole number of elements apart and stepping forward, since a
        view strides by elements, even where a unit holds one row or rows of
        no bytes; and every row of the unit inside it, on a multiple of its
        element size and overlapping no other row."""
        keys = set()
        for rows in self.types:
            key = (rows.owner, rows.part, rows.family)
            if key in keys:
                raise ValueError(
                    f"the unit holds two {rows.owner} {rows.part}.{rows.family} "
                    "row types; a view finds only the first"
                )
            keys.add(key)
            ids = rows.layer_ids or (None,)
            if len(ids) != len(rows.layer_offsets) or len(set(ids)) != len(ids):
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows bind layers "
                    f"{rows.layer_ids} to offsets {rows.layer_offsets}: each "
                    "offset needs an id of its own"
                )
            if any(n < 0 for n in rows.row_shape):
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows have shape "
                    f"{rows.row_shape}; a view takes no negative dimension"
                )
            width = rows.row_shape[-1] if rows.row_shape else 0
            if rows.value_width is not None and not 0 < rows.value_width <= width:
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows name a value "
                    f"prefix of {rows.value_width} elements in rows of {width}"
                )
            if rows.row_stride < 0 or rows.row_stride % rows.dtype.itemsize:
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows of {rows.dtype} "
                    f"step {rows.row_stride} B from row to row; a view steps "
                    "forward by whole elements"
                )
        spans = []
        for rows in self.types:
            itemsize = rows.dtype.itemsize
            row_bytes = math.prod(rows.row_shape) * itemsize
            for offset in rows.layer_offsets if row_bytes else ():
                for r in range(rows.rows_per_page):
                    start = offset + r * rows.row_stride
                    if (
                        start < 0
                        or start % itemsize
                        or start + row_bytes > self.page_bytes
                    ):
                        raise ValueError(
                            f"{rows.owner} {rows.part}.{rows.family}: a {row_bytes}-byte "
                            f"row of {rows.dtype} at byte {start} does not fit a "
                            f"{self.page_bytes}-byte unit"
                        )
                    spans.append((start, start + row_bytes, rows))
        spans.sort(key=lambda span: span[:2])
        for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
            if end > start:
                raise ValueError(
                    f"{a.owner} {a.part}.{a.family} and {b.owner} {b.part}.{b.family} "
                    f"rows overlap at byte {start} of a {self.page_bytes}-byte unit"
                )


def draft_owner(runner: int) -> str:
    """The owner of the rows fused draft runner ``runner`` writes."""
    return f"draft.{runner}"


def rows_view(
    *,
    raw: torch.Tensor,
    layout: UnitLayout,
    rows: TypeRows,
    layer: Optional[int],
    pages: int,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """The rows layer ``layer`` (a model layer id, a draft lane, or None for a
    part without layers) reads in the first ``pages`` units of the arena's
    bytes ``raw``: ``(pages, rows_per_page, *row_shape)``, as ``dtype`` (the
    rows' own unless a view stores them as another of the same width)."""
    layer_ids = rows.layer_ids or (None,)
    if layer not in layer_ids:
        raise ValueError(
            f"{rows.part}.{rows.family} rows serve layers {rows.layer_ids}, not {layer}"
        )
    dtype = rows.dtype if dtype is None else dtype
    itemsize = dtype.itemsize
    offset = rows.layer_offsets[layer_ids.index(layer)]
    end = (
        offset
        + (rows.rows_per_page - 1) * rows.row_stride
        + math.prod(rows.row_shape) * itemsize
    )
    if itemsize != rows.dtype.itemsize or any(
        n % itemsize for n in (layout.page_bytes, rows.row_stride, offset)
    ):
        raise ValueError(
            f"{rows.part}.{rows.family} rows of {rows.dtype} cannot be read as "
            f"{dtype} at offset {offset}, row stride {rows.row_stride} and page "
            f"stride {layout.page_bytes}"
        )
    if end > layout.page_bytes or pages * layout.page_bytes > raw.numel():
        raise ValueError(
            f"{rows.part}.{rows.family} rows end at byte {end} of a "
            f"{layout.page_bytes}-byte unit; {pages} units span "
            f"{pages * layout.page_bytes} of {raw.numel()} bytes"
        )
    typed = raw[: raw.numel() // itemsize * itemsize].view(dtype)
    shape = rows.row_shape
    return torch.as_strided(
        typed,
        (pages, rows.rows_per_page, *shape),
        (
            layout.page_bytes // itemsize,
            rows.row_stride // itemsize,
            *(math.prod(shape[i + 1 :]) for i in range(len(shape))),
        ),
        typed.storage_offset() + offset // itemsize,
    )


def flat_rows(
    *,
    raw: torch.Tensor,
    layout: UnitLayout,
    rows: TypeRows,
    layer: Optional[int],
    pages: int,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """`rows_view`'s rows as one run of ``pages * rows_per_page`` rows, unit
    after unit, so a row's position in the run is its physical id. Only rows
    packed in their unit (`UnitLayout.packed`) form one run."""
    if not layout.packed(rows):
        raise ValueError(
            f"{rows.part}.{rows.family} rows step {rows.row_stride} B, "
            f"{rows.rows_per_page} to a {layout.page_bytes}-byte unit, so "
            "consecutive units do not continue them"
        )
    paged = rows_view(
        raw=raw, layout=layout, rows=rows, layer=layer, pages=pages, dtype=dtype
    )
    return paged.view(pages * rows.rows_per_page, *rows.row_shape)


def encode_dtype(value) -> str:
    """The canonical encoding's one value JSON lacks: a torch dtype, by name.
    Anything else raises rather than reach an identity through its repr."""
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"{type(value).__name__} has no canonical encoding")


def identity(
    sub_pools: Sequence[Tuple[str, UnitLayout]],
    *,
    producer: Optional[str] = None,
) -> str:
    """24 hex digits of the SHA-256 of the sub-pools' layouts, and of the
    producer of their bytes (the version of a fused draft's checkpoint),
    canonically encoded: field names and values with defaults omitted, so a
    field added with a default leaves every identity as it was."""
    body = {
        "v": IDENTITY_VERSION,
        "sub_pools": [[name, layout] for name, layout in sub_pools],
    }
    if producer is not None:
        body["producer"] = producer
    encoded = msgspec.json.encode(body, enc_hook=encode_dtype)
    return hashlib.sha256(encoded).hexdigest()[:24]


def _check_row_alignment(sub_pool: str, **row_bytes: int) -> None:
    """Entry parts are laid out in ROW_ALIGN_BYTES units; a model whose
    per-rank rows are not cannot use the unified pool."""
    for part, nbytes in row_bytes.items():
        if nbytes % ROW_ALIGN_BYTES:
            raise ValueError(
                f"--enable-unified-memory needs every per-rank KV row to be a "
                f"multiple of {ROW_ALIGN_BYTES} bytes; sub-pool {sub_pool!r} has a "
                f"{nbytes}-byte {part} row. Run this model without "
                "--enable-unified-memory."
            )


def replicated_token_layout(parts, region):
    """Keep target rows intact across equal-width replicated draft entries.

    Target rows are greedily balanced across the replicas' padding prefixes.
    A target token strides over every replica; draft tokens stride over one.
    """
    replicas = region.token_replicas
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
    stride = align_entry_bytes(prefix + region.entry_bytes())
    target = tuple(
        msgspec.structs.replace(
            p,
            layer_offsets=tuple(
                bucket * stride + offset for bucket, offset in offsets[p.name]
            ),
        )
        for p in parts
    )
    draft = region.parts(prefix)
    all_draft = tuple(
        msgspec.structs.replace(
            p, name=f"{p.name}.{r}", offset_bytes=p.offset_bytes + r * stride
        )
        for r in range(replicas)
        for p in draft
    )
    return (
        DenseEntryLayout(entry_bytes=stride * replicas, parts=target + all_draft),
        DenseEntryLayout(entry_bytes=stride, parts=draft),
    )
