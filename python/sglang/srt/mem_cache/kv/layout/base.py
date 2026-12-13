"""The spec every unified sub-pool layout implements, and the row checks layouts share."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, List, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import KV_PART
from sglang.srt.mem_cache.kv.layout.unit import (
    REPLICATED,
    TOKEN_MAJOR,
    TypeRows,
    UnitLayout,
    flat_rows,
)
from sglang.srt.mem_cache.layout.fused_draft import DraftRegion, MLADraftRegion
from sglang.srt.mem_cache.layout.token_major import (
    ROW_ALIGN_BYTES,
    DensePart,
    replicated_token_layout,
    store_dtype_for,
)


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


def check_physical_id_bound(*, sub_pool: str, n_rows: int) -> None:
    """Physical ids must fit the int32 read-index buffers."""
    assert n_rows < 2**31, (
        f"sub-pool {sub_pool!r}: {n_rows} physical ids exceed the int32 "
        f"bound (2^31) that read-index buffers assume. "
        "Reduce max_total_num_tokens."
    )


def band_units(arena, *, name: str) -> int:
    """The whole units of band ``name`` its views span."""
    return arena.extent_entries(name) // arena.band(name).unit_entries


def layer_rows(
    arena,
    *,
    sub_pool: str,
    layout: UnitLayout,
    family: str,
    layer_ids: Sequence[int],
    owner: str = "target",
) -> List[torch.Tensor]:
    """Per layer of ``layer_ids`` (model layers, or a draft runner's lanes),
    ``owner``'s rows of KV family ``family`` in band ``sub_pool`` of
    ``arena``, as one run indexed by physical id (`flat_rows`) of their
    storage dtype (bytes for FP8)."""
    if not layer_ids:
        return []
    rows = layout.rows(part=KV_PART, family=family, owner=owner)
    pages = band_units(arena, name=sub_pool)
    check_physical_id_bound(sub_pool=sub_pool, n_rows=pages * rows.rows_per_page)
    return [
        flat_rows(
            raw=arena.raw,
            layout=layout,
            rows=rows,
            layer=layer,
            pages=pages,
            dtype=store_dtype_for(rows.dtype),
        )
        for layer in layer_ids
    ]


@dataclass(frozen=True, kw_only=True)
class SubPoolSpec(ABC):
    """Abstract per-slot layout of one sub-pool's band in a `KVArena`.

    ``grow_direction`` places the sub-pool in the buffer's chain: the two
    ``"up"``/``"down"`` END pools own the buffer's two ends and grow inward;
    ``"float"`` middles live between the ends' frontiers (a float's position is
    carried entirely by its allocator's two watermarks — every view spans the
    whole buffer, so relocation never rebuilds views).
    """

    # Grow directions this subclass accepts. Scratch-class specs (e.g. the
    # spec-decode band) narrow this to ("float",).
    _allowed_grow_directions: ClassVar[Tuple[str, ...]] = ("up", "down", "float")
    # Whether units of this layout are zeroed when handed out: readers that load
    # whole pages give rows past the sequence a zero weight, so a NaN left there
    # by another band's bytes would still reach the output.
    zero_units_on_handout: ClassVar[bool] = False
    # Whether a unit's bytes are laid out per unit rather than as one entry per
    # token, so that copying a request's tokens must take their whole units.
    copies_whole_units: ClassVar[bool] = False

    name: str
    layer_num: int
    grow_direction: str  # "up" | "down" | "float"
    # Fused draft region riding in this sub-pool's entries; None = unfused.
    # Each kind accepts the region kind its entry can lay out, after the host
    # block at `draft_offset_in_entry()`.
    draft_region: Optional[DraftRegion] = None

    def __post_init__(self):
        assert self.grow_direction in self._allowed_grow_directions, (
            f"{type(self).__name__}.grow_direction must be one of "
            f"{self._allowed_grow_directions}; got {self.grow_direction!r}"
        )
        assert self.layer_num > 0 or (
            self.layer_num == 0 and self.draft_region is not None
        ), "an empty target band must carry declared draft parts"

    @abstractmethod
    def entry_bytes(self) -> int:
        """Bytes for one slot across all `layer_num` layers."""
        raise NotImplementedError

    @abstractmethod
    def get_dtype(self) -> torch.dtype:
        """Storage dtype (informational). Multi-dtype subclasses return the dominant buffer's."""
        raise NotImplementedError

    @abstractmethod
    def unit_layout(self, *, page_size: int) -> UnitLayout:
        """Where a unit's bytes live (`kv/layout/unit.py`), its rows not yet
        bound to what reads them (`KVStoragePlan.unit_layout` binds them);
        ``page_size`` is the plan's unit of this sub-pool."""
        raise NotImplementedError


def dense_unit_layout(
    *,
    page_size: int,
    entry_bytes: int,
    target: Tuple[DensePart, ...],
    dtypes: Mapping[str, torch.dtype],
    region: Optional[DraftRegion],
    draft_offset: int,
    value_width: Optional[int] = None,
) -> UnitLayout:
    """A token-major entry's rows: the target's parts (``dtypes`` says what
    each one holds; ``value_width`` its rows' value prefix, for an MLA
    latent), then a fused draft's from ``draft_offset``; a draft replicated
    over DCP ranks has rows of its own, one replica stride apart
    (`replicated_token_layout`)."""
    target = tuple(p for p in target if p.layer_num)
    replicas = 1 if region is None else region.token_replicas
    draft, draft_stride = (), entry_bytes
    if replicas > 1:
        full, one = replicated_token_layout(target, region)
        target, draft, draft_stride = (
            full.parts[: len(target)],
            one.parts,
            one.entry_bytes,
        )
    elif region is not None:
        draft = region.parts(draft_offset)
    types = [
        _type_rows(
            p,
            family=p.name,
            dtype=dtypes[p.name],
            row_stride=entry_bytes,
            rows_per_page=page_size,
            value_width=value_width,
        )
        for p in target
    ] + [
        _type_rows(
            p,
            family=p.name.removeprefix("draft_"),
            dtype=region.resolved_kv_dtype(),
            row_stride=draft_stride,
            rows_per_page=page_size * replicas,
            value_width=(
                region.kv_lora_rank if isinstance(region, MLADraftRegion) else None
            ),
            owner="draft",
        )
        for p in draft
    ]
    return UnitLayout(
        strategy=REPLICATED if replicas > 1 else TOKEN_MAJOR,
        page_size=page_size,
        page_bytes=page_size * entry_bytes,
        types=tuple(types),
    )


def _type_rows(
    part: DensePart,
    *,
    family: str,
    dtype: torch.dtype,
    row_stride: int,
    rows_per_page: int,
    value_width: Optional[int],
    owner: str = "target",
) -> TypeRows:
    return TypeRows(
        part=KV_PART,
        family=family,
        layer_offsets=tuple(part.layer_offset_bytes(i) for i in range(part.layer_num)),
        row_stride=row_stride,
        rows_per_page=rows_per_page,
        row_shape=tuple(part.row_shape),
        value_width=value_width,
        dtype=dtype,
        owner=owner,
    )


class HostPoolOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Host allocation policy, separate from a layout's device buffer facts."""

    ratio: float
    size: float
    page_size: int
    layout: str
    allocator_type: str
    pool_label: str
    dcp_size: int = 1
    dcp_rank: int = 0
    pin_memory: bool = True
    io_backend: str = "kernel"
