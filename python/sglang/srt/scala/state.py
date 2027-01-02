# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process-wide handle to the installed SCALA engine (one per worker)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

_runtime: Optional[Any] = None
_managed_consumer: ContextVar[bool] = ContextVar(
    "_scala_managed_consumer", default=False
)


def install_runtime(runtime: Any) -> None:
    global _runtime
    if _runtime is not None and _runtime is not runtime:
        raise RuntimeError("only one SCALA runtime may be installed per worker")
    _runtime = runtime


def get_runtime() -> Optional[Any]:
    return _runtime


def drain_canonical_writeback() -> None:
    """Wait until no transfer of the installed engine can still write canonical rows."""
    runtime = get_runtime()
    if runtime is not None:
        runtime.drain_canonical_writeback()


def has_managed_state_consumer() -> bool:
    """Whether an enclosing logical layer owns the current state transfer."""
    return _managed_consumer.get()


@contextmanager
def managed_state_consumer(layer_id: int, *, decode: bool):
    """Bracket one logical layer while suppressing nested kernel hooks."""
    runtime = get_runtime()
    if runtime is None:
        yield
        return
    runtime.begin_state_consumer(layer_id, decode=decode)
    token = _managed_consumer.set(True)
    try:
        yield
    finally:
        _managed_consumer.reset(token)
        runtime.end_state_consumer(layer_id, decode=decode)
