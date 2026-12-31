"""Layout of the physical KV rows already prepared by attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True, slots=True)
class PhysicalRows:
    """Borrow the backend's physical reads and optional window writes through TAIL.

    CSR uses one token per entry. In a table each entry is a physical
    block number. Origin is the logical position at stored column zero,
    independent of the interval a consumer needs. None means zero. For a
    packed suffix, subtract its live length from the named exclusive end.
    "prefix_end" excludes the current queries and "query_end" includes them.
    """

    ids: torch.Tensor
    indptr: torch.Tensor | None = None
    page_size: int = 1
    origin: torch.Tensor | Literal["prefix_end", "query_end"] | None = None
    stores: torch.Tensor | None = None
    # In a clipped draft the first sink_tokens entries retain their positions.
    # The suffix holds the recent tokens and all earlier steps of this draft.
    sink_tokens: int = 0
    suffix_tokens: int = 0

    def __post_init__(self):
        if (
            self.sink_tokens < 0
            or self.suffix_tokens < 0
            or (self.sink_tokens and not self.suffix_tokens)
        ):
            raise ValueError("Invalid clipped prefix lengths")
        if self.suffix_tokens and (self.indptr is None or self.origin is not None):
            raise ValueError("A clipped draft requires packed selected rows")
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
        origin = self.origin
        if isinstance(origin, str):
            if self.indptr is None or origin not in ("prefix_end", "query_end"):
                raise ValueError("Invalid packed row origin")
            origin = None
        for v in (self.indptr, origin, self.stores):
            if v is not None and not (
                isinstance(v, torch.Tensor)
                and v.ndim == 1
                and v.is_contiguous()
                and v.dtype in (torch.int32, torch.int64)
                and v.device == ids.device
            ):
                raise ValueError("Invalid physical row metadata")
        if origin is not None and origin.numel() < self.lanes:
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

    @classmethod
    def table(cls, ids, page_size, stores=None):
        if ids is None:
            return None
        return cls(ids, page_size=page_size, stores=stores)

    @classmethod
    def packed(
        cls,
        ids,
        indptr,
        *,
        origin=None,
        stores=None,
        sink_tokens=0,
        suffix_tokens=0,
    ):
        if ids is None or indptr is None:
            return None
        return cls(
            ids,
            indptr,
            origin=origin,
            stores=stores,
            sink_tokens=sink_tokens,
            suffix_tokens=suffix_tokens,
        )
