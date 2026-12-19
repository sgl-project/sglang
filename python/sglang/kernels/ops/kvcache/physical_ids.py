"""Physical KV address ABI. No allocator, scheduler or verification policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch


class AddressError(IntEnum):
    # A non-negative first error packs (position << 8) | reason.
    SHAPE = 1
    REQUEST = 2
    UNBOUND = 3
    # Keep wire values stable. Code 4 was the unused page grouping check.
    COVERAGE = 5
    PROJECTION = 6
    STORE = 7


# The verifier treats a zero reason byte as "no address error".
assert all(0 < reason.value <= 0xFF for reason in AddressError)

PENDING = -1
COMPLETE = 2**63 - 1


@dataclass(frozen=True, slots=True)
class SlotBounds:
    """Usable physical slots [first, limit), excluding the allocator sink."""

    limit: int
    first: int = 1

    def __post_init__(self):
        if not 0 < self.first <= self.limit <= 2**63 - 1:
            raise ValueError(f"Invalid physical slot bounds {self}")

    def contains(self, slot: int) -> bool:
        return self.first <= slot < self.limit


@dataclass(frozen=True, slots=True)
class AddressSource:
    """Source of expected slots while the scheduler mapping is protected.

    Unit one maps tokens, larger units map pages.

    map_length is the exclusive upper bound of the usable input indices.
    Raw maps use the whole tensor. An empty raw map resolves every ID
    as missing. Both the static SWA allocator and the
    virtual page allocator reserve their last entry as a sentinel.
    """

    bounds: SlotBounds
    mapping: torch.Tensor | None = None
    map_unit: int = 1
    map_length: int = 0

    def __post_init__(self):
        if not 0 < self.map_unit <= 2**31 - 1:
            raise ValueError("Invalid mapping unit")
        if self.mapping is None:
            if self.map_length or self.map_unit != 1:
                raise ValueError("Identity addressing has no map")
        elif self.mapping.numel() and self.map_length <= 0:
            raise ValueError("A physical ID map requires a positive map_length")
        elif not (
            self.mapping.ndim == 1
            and self.mapping.is_contiguous()
            and self.mapping.dtype in (torch.int32, torch.int64)
            and 0 <= self.map_length <= self.mapping.numel()
        ):
            raise ValueError("Invalid physical ID map")

    @classmethod
    def for_slots(cls, limit, mapping=None, unit=1):
        """Resolve generic label rows, as in the explicit plan oracle.

        Only slot zero is reserved in the identity layout. A map's unit
        describes translation, not a static allocator's reserved page.
        Use for_static when resolving IDs from that allocator.
        """
        return cls(
            SlotBounds(limit),
            mapping,
            unit if mapping is not None else 1,
            mapping.numel() if mapping is not None else 0,
        )

    @classmethod
    def for_allocator_map(cls, bounds: SlotBounds, mapping: torch.Tensor, unit=1):
        """Allocator maps end in a sentinel, even if its contents look valid."""
        return cls(bounds, mapping, unit, mapping.numel() - 1)

    @classmethod
    def for_static(cls, limit: int, page_size: int, *, swa_map=None):
        """The static allocator reserves all of page zero in both spaces."""
        bounds = SlotBounds(limit, first=page_size)
        if swa_map is None:
            return cls(bounds)
        return cls.for_allocator_map(bounds, swa_map)

    def resolve(
        self, ids: torch.Tensor, *, missing: int = -2, evicted: int | None = None
    ) -> torch.Tensor:
        """Resolve tree nodes or transferred slots for just this operation."""
        raw = ids.to(torch.int64)
        b = self.bounds
        if self.mapping is None:
            slots = raw
        elif not self.map_length:
            return torch.full_like(raw, missing)
        else:
            unit = self.map_unit
            index = torch.div(raw, unit, rounding_mode="floor")
            # A static token map uses the same allocator page width on
            # both sides. Virtual page maps have their own numbering.
            first_index = b.first if unit == 1 else 1
            valid = (index >= first_index) & (index < self.map_length)
            page = self.mapping.to(device=raw.device)[
                torch.where(valid, index, 0)
            ].long()
            if evicted is not None:
                missing = torch.where(valid & (page == 0), evicted, missing)
            valid = valid & (page > 0) & (page <= (b.limit - 1) // unit)
            slots = torch.where(
                valid, torch.where(valid, page, 0) * unit + raw.remainder(unit), -1
            )
        ok = (slots >= b.first) & (slots < b.limit)
        return torch.where(ok, slots, missing)


@dataclass(frozen=True, slots=True)
class PhysicalRows:
    """Borrowed physical inputs in batch order. Their contents are unchecked.

    A view retains storage but does not prevent the producer from refilling it.

    CSR uses one token per entry. In a table each entry is a physical
    block number. Origin is the logical position at stored column zero,
    independent of the interval a consumer needs. None means zero.
    """

    ids: torch.Tensor
    indptr: torch.Tensor | None = None
    page_size: int = 1
    origin: torch.Tensor | None = None

    def __post_init__(self):
        ids = self.ids
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or not 0 < self.page_size <= 2**31 - 1
        ):
            raise ValueError("Invalid physical ID type or block width")
        if self.indptr is None:
            if ids.ndim != 2 or ids.stride(1) != 1 or ids.stride(0) < ids.size(1):
                raise ValueError("Expected non-overlapping rows of physical blocks")
        elif (
            ids.ndim != 1
            or not ids.is_contiguous()
            or self.page_size != 1
            or self.indptr.numel() < 1
        ):
            raise ValueError("Expected packed token IDs and CSR boundaries")
        for v in (self.indptr, self.origin):
            if v is not None and not (
                v.ndim == 1
                and v.is_contiguous()
                and v.dtype in (torch.int32, torch.int64)
                and v.device == ids.device
            ):
                raise ValueError("Invalid physical row metadata")
        if self.origin is not None and self.origin.numel() < self.lanes:
            raise ValueError("Missing physical row origins")

    @property
    def lanes(self) -> int:
        return self.ids.size(0) if self.indptr is None else self.indptr.numel() - 1

    def flat(self) -> torch.Tensor:
        # Include inter-row padding in the stride, never materialize a copy.
        if self.indptr is not None:
            return self.ids
        n = (
            (self.lanes - 1) * self.ids.stride(0) + self.ids.size(1)
            if self.ids.numel()
            else 0
        )
        return self.ids.as_strided((n,), (1,))


@dataclass(frozen=True, slots=True)
class PreparedRead:
    """One validation of borrowed rows, with its device status.

    Constructing this record does not prove success.
    The host can enqueue a reader before completion. On device the reader must
    follow the validator and inspect this launch's status. A reference keeps
    storage alive, not its contents. Finish all readers before overwriting
    either buffer. Revalidate after a refill, remap or lane reorder, including
    every graph replay at the same address.

    A lane retains [base, origin, end, first_error, count, e0, e1, e2].

    Count covers every failed cached position. The three bounded samples
    carry its earliest positions and reasons without any per-token storage.
    first_error includes producer and projection failures outside the prefix.
    Only the clipped draft's producer buffer uses negative handoffs after
    a successful build. The projection sets -2, then validator i consumes
    -2-i once. The reader's own descriptor always has ordinary status.

    [base, end) indexes rows.flat() in storage units. Only bounds survive
    from the source. No scheduler table, selector or virtual map is retained.

    Direct bindings validate a native builder's output before releasing
    the maps. Native builders still require valid input selectors, lengths,
    offsets and map indices. This later comparison cannot guard earlier
    native loads. Capture the full bucket capacity and read the live extent
    from this replay's indptr, never a slice fixed at warmup length.
    """

    rows: PhysicalRows
    bounds: SlotBounds
    lanes: torch.Tensor

    @staticmethod
    def status_bytes(lanes: int) -> int:
        return lanes * 8 * torch.int64.itemsize

    def __post_init__(self):
        if (
            self.lanes.ndim != 2
            or self.lanes.size(1) != 8
            or self.lanes.device != self.rows.ids.device
            or not self.lanes.is_contiguous()
            or self.lanes.dtype != torch.int64
        ):
            raise ValueError("Expected int64 physical address status [batch, 8]")


@dataclass(frozen=True, slots=True)
class DraftProjection:
    """A clipped draft selects sink and recent tokens from one full producer.

    Keep the rows and the one-use device handoff together. The step selects
    which handoff the validator must consume before this use.
    """

    producer: PreparedRead
    sink: int
    recent: int
    step: int

    def __post_init__(self):
        if not isinstance(self.producer, PreparedRead):
            raise ValueError("Missing full draft producer")
        if self.sink < 0 or self.recent <= 0 or self.step < 0:
            raise ValueError("Invalid draft selection")


@dataclass(frozen=True, slots=True)
class ReadBinding:
    """The active backend's actual read rows and optional write slice.

    IterationIds can share a mapping or write window. These buffers belong
    to one backend invocation, including its lane order and graph bucket.
    For a clipped draft, rows is the attention selection and draft.producer
    retains the complete prefix for readers that need it.
    """

    rows: PhysicalRows
    stores: torch.Tensor | None = None
    window_origin: bool = False
    draft: DraftProjection | None = None

    def __post_init__(self):
        if self.window_origin and self.rows.origin is not None:
            raise ValueError("Choose either an explicit origin or the window start")
        if self.draft is not None and (
            self.rows.indptr is None
            or self.window_origin
            or self.rows.origin is not None
        ):
            raise ValueError("A clipped draft requires packed selected rows")

    @classmethod
    def table(cls, ids, page_size, stores=None):
        if ids is None:
            return None
        return cls(PhysicalRows(ids, page_size=page_size), stores)

    @classmethod
    def packed(
        cls, ids, indptr, *, origin=None, stores=None, window_origin=False, draft=None
    ):
        if ids is None or indptr is None:
            return None
        return cls(
            PhysicalRows(ids, indptr, origin=origin),
            stores,
            window_origin=window_origin,
            draft=draft,
        )
