"""Generic hooks for asynchronous offload error checking.

Offload backends that issue asynchronous device work (for example SSD-backed
Engram table lookups replayed from a graph) register themselves here.  The
scheduler wraps a batch forward in ``error_scope()`` to collect deferred status
checks and validates them before publishing results, while graph replay calls
``check_errors()`` to queue or perform the check.  With no active offload
backend both operations are no-ops.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, List, Optional


class OffloadErrorBackend:
    """Default no-op implementation for backends without deferred error state."""

    @contextmanager
    def error_scope(self) -> Iterator[List[Any]]:
        yield []

    def check_errors(self) -> None:
        pass


_NOOP_BACKEND = OffloadErrorBackend()
_active_backend: OffloadErrorBackend = _NOOP_BACKEND


def set_active_backend(backend: Optional[OffloadErrorBackend]) -> None:
    global _active_backend
    _active_backend = _NOOP_BACKEND if backend is None else backend


def get_active_backend() -> OffloadErrorBackend:
    return _active_backend


@contextmanager
def error_scope() -> Iterator[List[Any]]:
    with _active_backend.error_scope() as checks:
        yield checks


def check_errors() -> None:
    _active_backend.check_errors()
