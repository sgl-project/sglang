"""Kernel identity carried between the coordinator and workers."""

from __future__ import annotations

import msgspec


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False
    symbols: tuple[str, ...] = ()
