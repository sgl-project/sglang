# SPDX-License-Identifier: Apache-2.0
"""Parameters freed at release without a host copy, because the next weight update rewrites them.

    drop_parameters      release: free the storage, remember its layout
    allocate_dropped     resume:  allocate it again, uninitialized
    strike_off_written   update:  strike its parameters off once it went through
    unwritten_parameters generation is refused while any is left

Buffers are not parameters of an update, so they stay with the module.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import torch


@dataclass
class _Dropped:
    # name -> (size, stride, dtype, device) of the storage to allocate at resume
    layouts: dict[str, tuple] = field(default_factory=dict)
    unwritten: set[str] = field(default_factory=set)
    # fused parameter (to_qkv) -> its parts (q, k, v) written so far
    written_parts: dict[str, set[int]] = field(default_factory=dict)


_DROPPED: WeakKeyDictionary[torch.nn.Module, _Dropped] = WeakKeyDictionary()


def drop_parameters(module: torch.nn.Module) -> None:
    """Free the storage of every parameter that holds one."""
    if getattr(module, "weight_updates_use_load_weights", False):
        raise ValueError(
            f"{type(module).__name__} loads its updates itself: which parameters they "
            "rewrite is not known, so they cannot be dropped"
        )
    dropped = _DROPPED.setdefault(module, _Dropped())
    for name, param in module.named_parameters():
        if param.numel() == 0:
            continue
        data = param.data
        dropped.layouts[name] = (data.size(), data.stride(), data.dtype, data.device)
        dropped.unwritten.add(name)
        dropped.written_parts.pop(name, None)
        param.data = torch.empty(0, dtype=data.dtype, device=data.device)


def allocate_dropped(module: torch.nn.Module) -> None:
    dropped = _DROPPED.get(module)
    if dropped is None:
        return
    params = dict(module.named_parameters())
    for name, (size, stride, dtype, device) in dropped.layouts.items():
        params[name].data = torch.empty_strided(
            size, stride, dtype=dtype, device=device
        )
    dropped.layouts = {}


@contextmanager
def strike_off_written(module: torch.nn.Module) -> Iterator[Callable]:
    """Yields ``note(name, part, num_parts)`` for what an update writes; ``part`` is None for
    a whole parameter. A fused one is struck off once updates have written all its parts. A
    failed update may have left any of them unwritten, so it strikes none off."""
    written: list[tuple[str, int | None, int | None]] = []

    def note(name: str, part: int | None = None, num_parts: int | None = None) -> None:
        written.append((name, part, num_parts))

    yield note
    dropped = _DROPPED.get(module)
    if dropped is None:
        return
    for name, part, num_parts in written:
        if part is not None:
            parts = dropped.written_parts.setdefault(name, set())
            parts.add(part)
            if len(parts) < num_parts:
                continue
        dropped.unwritten.discard(name)


def unwritten_parameters(module: torch.nn.Module) -> set[str]:
    dropped = _DROPPED.get(module)
    return set() if dropped is None else dropped.unwritten
