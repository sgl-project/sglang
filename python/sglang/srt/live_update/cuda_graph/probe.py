"""Find out what an op launches, by capturing one call into a throwaway graph.

A kernel adapter knows its ops, not their CUfunction handles. Probing an op from the old build and from the new
build at the same shapes yields both handles and the launch configuration each host launcher picks, which is what
a KernelSwap needs: equal configurations at every probed shape mark the launcher unchanged.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    KernelRef,
    KernelSwap,
    Launch,
    LaunchOverride,
)


def probe(fn: Callable[[], object]) -> list[tuple[KernelRef, Launch]]:
    """The kernels one call of ``fn`` launches, in order. ``fn`` runs eagerly first so lazy setup is not captured."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        fn()
    nodes = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()))
    return [(KernelRef(name=k.name, func=k.func), k.launch) for k in nodes]


def _single(fn: Callable[[], object]) -> tuple[KernelRef, Launch]:
    launches = probe(fn)
    if len(launches) != 1:
        raise ValueError(
            f"the op launched {len(launches)} kernels; a kernel swap needs exactly one"
        )
    return launches[0]


def swap_from_probes(
    old: Sequence[Callable[[], object]],
    new: Sequence[Callable[[], object]],
    *,
    launch: Optional[LaunchOverride] = None,
    pdl_safe: bool = False,
) -> KernelSwap:
    """A KernelSwap from calls of the old and the new op at the same shapes, pairwise."""
    pairs = [(_single(o), _single(n)) for o, n in zip(old, new, strict=True)]
    olds = {r for (r, _), _ in pairs}
    news = {r for _, (r, _) in pairs}
    if len(olds) != 1 or len(news) != 1:
        raise ValueError("the op launches different kernels at different shapes")
    return KernelSwap(
        old=olds.pop(),
        new=news.pop(),
        launch=launch,
        launcher_unchanged=all(lo == ln for (_, lo), (_, ln) in pairs),
        pdl_safe=pdl_safe,
    )
