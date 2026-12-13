"""Where a unified sub-pool's bytes live, and the identity peers compare.

A sub-pool's unit is one page of ``page_size`` tokens, or one entry for state
and request sub-pools. Its ``UnitLayout`` names how the planner laid the unit
out and lists every row type it holds: one family of one part across the
layers (a draft runner's lanes) that read it, each layer's offset in the unit
and how the rows step through it. The placement strategies lay declared parts
out (`token_major`, `replicated`, `layer_major`); views take their tensors
from a layout (`rows_view`); PD peers and L3 namespaces compare its canonical
encoding (`identity`).
"""

import functools
import hashlib
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import KV_PART, PartDecl, RowFamily, sub_pool_name
from sglang.srt.mem_cache.layout.token_major import (
    ROW_ALIGN_BYTES,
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

# The L3 storage backends that have restored pages laid out layer by layer in
# a model run; no other one keeps such pages.
LAYER_MAJOR_L3_BACKENDS = frozenset({"file"})


def l3_backend_refusal(backend: str, *, layer_major: bool) -> Optional[str]:
    """Why L3 storage ``backend`` may not keep pages laid out layer by layer
    (``layer_major``), or None. The startup gate asks it of the layout the flag
    resolves; the attach boundary, at startup and at runtime alike, asks it of
    the plan's pages (`KVStoragePlan.l3_backend_refusal`)."""
    if not layer_major or backend in LAYER_MAJOR_L3_BACKENDS:
        return None
    return (
        f"only {', '.join(sorted(LAYER_MAJOR_L3_BACKENDS))} is qualified for "
        "layer-major pages"
    )


# The identity encoding's version; persisted namespaces name it (`ul1-`).
IDENTITY_VERSION = 1

# The families of a layer's K, V and latent rows. A target's must be whole
# 16 B units, and a view's per-layer host projection copies them.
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

    def validate(
        self,
        *,
        start_align: Optional[Mapping[Tuple[str, str, str], int]] = None,
        replicas: Optional[Mapping[Tuple[str, str, str], int]] = None,
    ) -> None:
        """Refuse rows a reader could not take or could not find: one row type
        for each (owner, part, family), since a view looks its rows up by that
        key (`rows`); one layer id per offset, each id once (or no id for the
        one offset of a part without layers), since a view selects a layer's
        rows by its id; no negative dimension in a row's shape, which a view
        takes as its tensor's (a row of no dimensions is one element, one of a
        zero dimension none); a value prefix (`value_width`) within the row;
        rows a whole number of elements apart and stepping forward, since a
        view strides by elements, even where a unit holds one row or rows of
        no bytes; as many rows a unit as their readers take: one in a slot,
        else one a token, times the DCP replicas ``replicas`` names for an
        (owner, part, family) whose declared writer repeats its rows over
        them; every row of the unit inside it and overlapping no other row;
        and each layer's region (its first row in every unit) on a multiple
        of its element size and of what ``start_align`` names for its (owner,
        part, family), which with whole-element strides puts every row on a
        multiple of its element size."""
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
            count = (
                1
                if self.strategy == SLOTS
                else self.page_size * (replicas or {}).get(key, 1)
            )
            if rows.rows_per_page != count:
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows are "
                    f"{rows.rows_per_page} a {self.strategy} unit of page size "
                    f"{self.page_size}; their readers take {count}"
                )
        spans = []
        for rows in self.types:
            align = math.lcm(
                rows.dtype.itemsize,
                (start_align or {}).get((rows.owner, rows.part, rows.family), 1),
            )
            starts = [o for o in rows.layer_offsets if o % align]
            if starts or self.page_bytes % align:
                start = starts[0] if starts else self.page_bytes + rows.layer_offsets[0]
                raise ValueError(
                    f"{rows.owner} {rows.part}.{rows.family} rows cannot start a "
                    f"region at byte {start} of {self.page_bytes}-byte units; their "
                    f"readers need multiples of {align} B"
                )
            itemsize = rows.dtype.itemsize
            row_bytes = math.prod(rows.row_shape) * itemsize
            for offset in rows.layer_offsets if row_bytes else ():
                for r in range(rows.rows_per_page):
                    start = offset + r * rows.row_stride
                    if start < 0 or start + row_bytes > self.page_bytes:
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


@functools.lru_cache(maxsize=256)
def checked(
    layout: UnitLayout,
    *,
    start_align: Tuple[Tuple[Tuple[str, str, str], int], ...] = (),
    replicas: Tuple[Tuple[Tuple[str, str, str], int], ...] = (),
) -> UnitLayout:
    """``layout`` once `UnitLayout.validate` accepts it with the start
    alignments ``start_align`` and the DCP replicas ``replicas`` list,
    checked once per distinct layout: the plans sizing builds again find
    theirs already checked."""
    layout.validate(start_align=dict(start_align), replicas=dict(replicas))
    return layout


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


def _balance(rows, *, replicas: int):
    """Where each of ``rows`` (row bytes, family, layer, key) goes in an
    owner token's entry of ``replicas`` prefixes: largest first, ties by
    family and then layer, each into the prefix holding the fewest bytes
    (the first of equal ones), on a 16 B boundary there. Each key's
    ``(replica, offset)``, and the longest prefix."""
    used = [0] * replicas
    slots = {}
    for row_bytes, _, _, key in sorted(rows, key=lambda row: (-row[0], row[1], row[2])):
        replica = min(range(replicas), key=used.__getitem__)
        slots[key] = (replica, used[replica])
        used[replica] += align_part_offset(row_bytes)
    return slots, max(used)


def start_aligns(parts: Sequence[PartDecl]) -> Dict[Tuple[str, str, str], int]:
    """The start alignment each of ``parts``' row families asks of its
    regions, by the (owner, part, family) its rows are typed by."""
    return {
        (part.owner, part.name, family.name): family.start_align
        for part in parts
        for family in part.geometry.families()
    }


def token_replicas(parts: Sequence[PartDecl]) -> Dict[Tuple[str, str, str], int]:
    """The DCP replicas each of ``parts``' row families repeats a token's row
    over, by the (owner, part, family) its declared writer types its rows by."""
    return {
        (part.owner, part.name, family.name): part.token_replicas
        for part in parts
        for family in part.geometry.families()
    }


def token_major(parts: Sequence[PartDecl], *, page_size: int) -> UnitLayout:
    """Token entries side by side, every row one entry from the next: per
    part, the target's first, its layers' rows side by side, a layer's
    family rows in order, each padded to 16 B; the entry padded to 32 B."""
    parts = _admitted(parts, strategy=TOKEN_MAJOR)
    offsets, end = _entry_offsets(parts, start=0)
    entry = align_entry_bytes(end)
    return _layout(
        strategy=TOKEN_MAJOR,
        page_size=page_size,
        page_bytes=page_size * entry,
        parts=parts,
        types=[
            _rows(
                part=part,
                family=family,
                layer_offsets=layer_offsets,
                row_stride=entry,
                rows_per_page=page_size,
            )
            for part, per_family in zip(parts, offsets)
            for family, layer_offsets in zip(part.geometry.families(), per_family)
        ],
    )


def replicated(parts: Sequence[PartDecl], *, page_size: int) -> UnitLayout:
    """Token entries of a draft replicated over DCP ranks: an owner token's
    entry holds one stride per replica. The target's rows are balanced over
    the replicas' prefixes (`_balance`), a token's rows a whole entry apart;
    the draft's rows follow the longest prefix as in a token entry, one
    stride apart, ``replicas`` rows a token."""
    parts = _admitted(parts, strategy=REPLICATED)
    target = [part for part in parts if part.owner == "target"]
    drafts = parts[len(target) :]
    counts = {part.token_replicas for part in drafts}
    if len(counts) != 1 or counts == {1} or any(p.token_replicas != 1 for p in target):
        raise ValueError(
            "the replicated strategy places the target's rows once a token and "
            "one draft repeated over more than one DCP replica; got target "
            f"replicas {[p.token_replicas for p in target]} and draft replicas "
            f"{sorted(counts)}"
        )
    (replicas,) = counts
    slots, prefix = _balance(
        [
            (family.row_bytes, family.name, layer, (p, f, layer))
            for p, part in enumerate(target)
            for f, family in enumerate(part.geometry.families())
            for layer in range(_layer_count(part))
        ],
        replicas=replicas,
    )
    draft_offsets, end = _entry_offsets(drafts, start=prefix)
    stride = align_entry_bytes(end)
    entry = replicas * stride
    types = [
        _rows(
            part=part,
            family=family,
            layer_offsets=tuple(
                replica * stride + offset
                for replica, offset in (
                    slots[p, f, layer] for layer in range(_layer_count(part))
                )
            ),
            row_stride=entry,
            rows_per_page=page_size,
        )
        for p, part in enumerate(target)
        for f, family in enumerate(part.geometry.families())
    ]
    types += [
        _rows(
            part=part,
            family=family,
            layer_offsets=layer_offsets,
            row_stride=stride,
            rows_per_page=page_size * replicas,
        )
        for part, per_family in zip(drafts, draft_offsets)
        for family, layer_offsets in zip(part.geometry.families(), per_family)
    ]
    return _layout(
        strategy=REPLICATED,
        page_size=page_size,
        page_bytes=page_size * entry,
        parts=parts,
        types=types,
    )


def layer_major(parts: Sequence[PartDecl], *, page_size: int) -> UnitLayout:
    """A page of regions, one per part, layer and family in that order (the
    target's parts first), each holding the page's rows of its family a row
    apart and starting where the previous one ended, which must be a
    multiple of its rows' element size and of the start alignment their
    readers need (`UnitLayout.validate`); the page stride rounded to a
    multiple of the page size, 16 B and every family's page grid."""
    parts = _admitted(parts, strategy=LAYER_MAJOR)
    types, cursor = [], 0
    for part in parts:
        families = part.geometry.families()
        offsets: List[List[int]] = [[] for _ in families]
        for _ in range(_layer_count(part)):
            for family, layer_offsets in zip(families, offsets):
                layer_offsets.append(cursor)
                cursor += page_size * family.row_bytes
        types += [
            _rows(
                part=part,
                family=family,
                layer_offsets=tuple(layer_offsets),
                row_stride=family.row_bytes,
                rows_per_page=page_size,
            )
            for family, layer_offsets in zip(families, offsets)
        ]
    grid = math.lcm(
        page_size,
        ROW_ALIGN_BYTES,
        *(family.page_grid for part in parts for family in part.geometry.families()),
    )
    return _layout(
        strategy=LAYER_MAJOR,
        page_size=page_size,
        page_bytes=-(-cursor // grid) * grid,
        parts=parts,
        types=types,
    )


def place(parts: Sequence[PartDecl], *, page_size: int, strategy: str) -> UnitLayout:
    """``parts`` laid out by the placement strategy ``strategy`` names."""
    return {
        TOKEN_MAJOR: token_major,
        REPLICATED: replicated,
        LAYER_MAJOR: layer_major,
    }[strategy](parts, page_size=page_size)


def _admitted(parts: Sequence[PartDecl], *, strategy: str) -> Tuple[PartDecl, ...]:
    """``parts`` in the order ``strategy`` places them, the target's before
    the drafts', each in declaration order, once it admits each of them:
    only the replicated strategy places a part repeated over DCP replicas,
    a layer-major page holds no draft's part, and the K, V and latent rows of
    the target's KV part are whole 16 B units. A part kept beside them keeps
    its families' own alignment, whatever they are named."""
    for part in parts:
        if part.token_replicas != 1 and strategy != REPLICATED:
            raise ValueError(
                f"{strategy} places one row a token; {part.owner} part "
                f"{part.name!r} repeats over {part.token_replicas} DCP replicas"
            )
        if part.owner != "target" and strategy == LAYER_MAJOR:
            raise ValueError(
                f"a layer-major page holds no draft's rows; {part.owner} "
                f"declares part {part.name!r}"
            )
        if part.owner == "target" and part.name == KV_PART:
            _check_row_alignment(
                sub_pool_name(part.lifetime),
                **{
                    family.name: family.row_bytes
                    for family in part.geometry.families()
                    if family.name in KV_FAMILIES
                },
            )
    target = tuple(part for part in parts if part.owner == "target")
    return target + tuple(part for part in parts if part.owner != "target")


def _layer_count(part: PartDecl) -> int:
    """The rows a token holds of each of ``part``'s families: one per layer,
    or one for a part without layers."""
    return max(1, len(part.layer_ids))


def _entry_offsets(
    parts: Sequence[PartDecl], *, start: int
) -> Tuple[List[List[Tuple[int, ...]]], int]:
    """Per part, per family, each layer's row offset in a token entry whose
    parts start at byte ``start`` (a 16 B boundary): a part's layers side by
    side, a layer's family rows in order, each padded to 16 B. Also the byte
    the last part ends at."""
    offsets, cursor = [], start
    for part in parts:
        rows = [
            align_part_offset(family.row_bytes) for family in part.geometry.families()
        ]
        layers = _layer_count(part)
        offsets.append(
            [
                tuple(cursor + i * sum(rows) + sum(rows[:j]) for i in range(layers))
                for j in range(len(rows))
            ]
        )
        cursor += layers * sum(rows)
    return offsets, cursor


def _layout(
    *,
    strategy: str,
    page_size: int,
    page_bytes: int,
    parts: Sequence[PartDecl],
    types: Sequence[TypeRows],
) -> UnitLayout:
    """``parts``' placed row ``types`` as a checked unit layout (`checked`),
    the target's part by part, then the drafts' part by part and within a
    part family by family over the runners writing it: the order a draft's
    rows were bound in, which identities encode."""
    drafts = list(dict.fromkeys(part.name for part in parts if part.owner != "target"))
    order = {
        (part.owner, part.name, family.name): (
            (False, p, f)
            if part.owner == "target"
            else (True, drafts.index(part.name), f, p)
        )
        for p, part in enumerate(parts)
        for f, family in enumerate(part.geometry.families())
    }
    return checked(
        UnitLayout(
            strategy=strategy,
            page_size=page_size,
            page_bytes=page_bytes,
            types=tuple(
                sorted(
                    types, key=lambda rows: order[rows.owner, rows.part, rows.family]
                )
            ),
        ),
        start_align=tuple(sorted(start_aligns(parts).items())),
        replicas=tuple(sorted(token_replicas(parts).items())),
    )


def _rows(
    *,
    part: PartDecl,
    family: RowFamily,
    layer_offsets: Tuple[int, ...],
    row_stride: int,
    rows_per_page: int,
) -> TypeRows:
    return TypeRows(
        part=part.name,
        family=family.name,
        layer_ids=part.layer_ids,
        layer_offsets=layer_offsets,
        row_stride=row_stride,
        rows_per_page=rows_per_page,
        row_shape=family.row_shape,
        value_width=family.value_width,
        dtype=family.dtype,
        owner=part.owner,
    )
