"""Kernel builds: made aside at prepare while the engine serves, switched in at commit.

A kernel family without an adapter, such as Triton for now, takes the warm
restart. Prebuilt packages (sgl-kernel, FA3, FlashMLA, DeepGEMM, cubins) take a
full restart.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

import msgspec


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten
    digest: str  # of the sources it was built from


class KernelAdapter(ABC):
    """One kernel family: SGLang JIT kernels (Part 4.1) or FlashInfer C++ (Part 4.2)."""

    @abstractmethod
    def owns(self, path: str) -> bool:
        """Whether ``path`` in the engine tree is a source of this family."""

    @abstractmethod
    def prepare(self, *, files: Mapping[str, str]) -> list[KernelBuild]:
        """Build every loaded kernel that ``files`` change, in a subprocess."""

    @abstractmethod
    def activate(self, builds: Sequence[KernelBuild]) -> None:
        """Switch to ``builds`` at commit without compiling anything; the graphs
        that launch them are captured again afterwards."""
