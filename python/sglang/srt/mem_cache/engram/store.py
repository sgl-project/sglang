"""Backend contract for a rank's immutable Engram byte tables."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import torch


@dataclass(frozen=True, slots=True)
class TableRegistration:
    """How to load and address a registered table in this worker."""

    key: str
    row_range: tuple[int, int] | None = None


class EngramStore(ABC):
    """Rank-owned storage shared by all Engram tables."""

    def __init__(self, options: dict, *, layout: str):
        """options excludes backend; layout identifies the rank's row format."""
        self.layout = layout
        self.closed = False

    @abstractmethod
    def register_table(
        self,
        table_id: str,
        num_rows: int,
        row_bytes: int,
        *,
        owned_range: tuple[int, int] | None = None,
    ) -> TableRegistration:
        """Register the row layout and return the key and loading requirements for this worker."""

    @abstractmethod
    def publish(
        self,
        key: str,
        rows: torch.Tensor | None = None,
        *,
        read_rows_into: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        """Publish checkpoint rows from a CPU tensor or row reader."""

    @abstractmethod
    def lookup(self, key: str, ids: torch.Tensor) -> torch.Tensor:
        """Return byte rows on the IDs' device/current stream; -1 yields zeros."""

    @abstractmethod
    def close(self) -> None:
        """Close after lookups/graphs finish; set closed only on success."""
