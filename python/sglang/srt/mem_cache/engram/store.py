"""Backend contract for a rank's immutable Engram byte tables."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import msgspec

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import torch


class EngramOptions(msgspec.Struct, frozen=True):
    """What one --hi-engram-config selects, before any table has been built.

    Reading these flags replaces re-parsing the config string for a specific
    backend name, so argument resolution asks the same capability questions
    that the runtime already asks a live storage object.
    """

    backend: str
    # False means a lookup needs an eager graph segment; capture breakable or off.
    supports_cuda_graph: bool
    requires_cuda: bool


@dataclass(frozen=True, slots=True)
class TableRegistration:
    """How to load and address a registered table in this worker."""

    key: str
    row_range: tuple[int, int] | None = None
    needs_population: bool = True
    max_lookup_rows: int | None = None


class EngramStore(ABC):
    """One rank's connection to an Engram backend.

    A rank opens a single store; every Engram layer registers its table on it.
    A backend owns everything those tables share: the connection, lookup
    buffers and any GPU reader.
    """

    supports_cuda_graph = True
    # Later lookups may overwrite earlier results; consume them on the same stream.
    reuses_lookup_buffer = False

    def __init__(self, options: dict, *, layout: str):
        """Open the store from the --hi-engram-config options left after ``backend``.

        ``layout`` names the model's row format, which all tables of a rank share.
        """
        self.layout = layout
        self.closed = False

    @staticmethod
    @abstractmethod
    def resolve_options(options: dict, *, backend: str) -> EngramOptions:
        """Validate the backend's options and report its capabilities without connecting."""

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
        """Publish checkpoint rows from a CPU tensor or reader, or attach with neither."""

    @abstractmethod
    def lookup(self, key: str, ids: torch.Tensor) -> torch.Tensor:
        """Return byte rows on the consumer device, with zero rows for -1.

        CUDA results may borrow the reader's output until its next lookup.
        Consume them on the current stream before reusing the reader.
        """

    def prefetch(self, key, ids, stream):
        """Submit a CPU-issued lookup for a backend that requires eager execution."""
        raise NotImplementedError("This store uses stream-ordered lookup")

    @abstractmethod
    def close(self) -> None:
        """Release storage after all lookups and captured graphs finish.

        Set ``closed`` only once everything is released, so a failed close can be retried.
        """
