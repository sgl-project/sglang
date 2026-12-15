"""Kernel builds: made aside at prepare while the engine serves, switched in at commit.

A kernel family without an adapter, such as Triton for now, takes the warm
restart. Prebuilt packages (sgl-kernel, FA3, FlashMLA, DeepGEMM, cubins) take a
full restart.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import msgspec

from sglang.srt.live_update.source_tree import SourceTree


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False  # True for the initial cold-start dispatch binding


class KernelAdapter(ABC):
    """One kernel family (for example SGLang JIT kernels or FlashInfer C++)."""

    family: str = ""

    @abstractmethod
    def owns(self, path: str) -> bool:
        """Whether ``path`` in the engine tree is a source or header of this family."""

    @abstractmethod
    def prepare(
        self,
        *,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        """Build every specialization in ``active_kernels`` affected by ``changed_paths``.

        Runs once in an isolated subprocess from the parent coordinator against
        ``staged_tree``, never duplicated across TP ranks.
        """

    @abstractmethod
    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Switch to ``builds`` on this rank without compiling anything, and return
        the bindings they replaced (including ``is_baseline=True`` defaults):
        activating that list restores the previous kernels on rollback."""

    @abstractmethod
    def verify(self, builds: Sequence[KernelBuild]) -> None:
        """Raise if any specialization in ``builds`` is not bound to ``digest``."""

    def release(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Release host/Python-side resources for retired ``builds`` and return
        the ones released.

        Called only for builds that are neither active, kept for rollback, nor
        referenced by any captured CUDA graph. Adapters MUST NOT call
        ``dlclose`` on CUDA shared libraries in-process, because the CUDA
        driver/runtime retains global state for loaded device code; leave CUDA
        ``.so`` modules pinned until a warm restart frees them. Default is a
        no-op returning ``[]``.
        """
        return []
