"""The spec a state or request sub-pool's typed slots implement, and the row
reads the views share."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, List, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import KV_PART
from sglang.srt.mem_cache.kv.layout.unit import (
    LAYER_MAJOR,
    UnitLayout,
    flat_rows,
    rows_view,
)
from sglang.srt.mem_cache.layout.token_major import store_dtype_for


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
    ``arena``, of their storage dtype (bytes for FP8): one run indexed by
    physical id (`flat_rows`), or ``(pages, page_size, *row)`` (`rows_view`)
    where each layer's rows are a region of a page laid out layer by layer."""
    if not layer_ids:
        return []
    rows = layout.rows(part=KV_PART, family=family, owner=owner)
    pages = band_units(arena, name=sub_pool)
    check_physical_id_bound(sub_pool=sub_pool, n_rows=pages * rows.rows_per_page)
    read = rows_view if layout.strategy == LAYER_MAJOR else flat_rows
    return [
        read(
            raw=arena.raw,
            layout=layout,
            rows=rows,
            layer=layer,
            pages=pages,
            dtype=store_dtype_for(rows.dtype),
        )
        for layer in layer_ids
    ]


def token_rows(buffer: torch.Tensor) -> int:
    """The token rows of one layer's rows as `layer_rows` gives them: one
    run of rows, or ``(pages, page_size, *row)``."""
    return buffer.shape[0] * buffer.shape[1] if buffer.dim() == 4 else buffer.shape[0]


def check_rows_form(view, *, paged: bool) -> None:
    """Refuses a read of a layer's rows in a form ``view`` does not give them
    in: by page from one run of rows, or as one run from rows that are a
    region of each page (`KVLayoutView.paged_kv_only`)."""
    if paged == view.paged_kv_only:
        return
    kept = "a region of each page" if view.paged_kv_only else "one run of rows"
    raise NotImplementedError(
        f"sub-pool {view._sub_pool_name!r} keeps each layer's rows as {kept}; "
        "read them through KVLayer.kv_rows"
    )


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

    name: str
    layer_num: int
    grow_direction: str  # "up" | "down" | "float"

    def __post_init__(self):
        assert self.grow_direction in self._allowed_grow_directions, (
            f"{type(self).__name__}.grow_direction must be one of "
            f"{self._allowed_grow_directions}; got {self.grow_direction!r}"
        )
        assert self.layer_num >= 0, f"layer_num must be >= 0; got {self.layer_num}"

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
