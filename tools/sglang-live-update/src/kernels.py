"""Kernel build records and ownership matching for update planning."""

from __future__ import annotations

from typing import Protocol

import msgspec


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False
    symbols: tuple[str, ...] = ()


class KernelFamily(Protocol):
    """Planning only needs to identify the owner of a kernel source or header."""

    @property
    def family(self) -> str:
        """Return the identifier shared by kernel diffs, plans and builds."""
        ...

    def owns(self, path: str) -> bool:
        """Match a package-relative source or header without compiling it."""
        ...
