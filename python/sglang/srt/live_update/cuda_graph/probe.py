"""Find out what an op launches, by capturing one call into a throwaway graph.

A kernel adapter knows its ops, not their CUfunction handles. Probing an op from the old build and from the new
build at the same shapes yields both handles and the launch configuration each host launcher picks, which is what
a KernelSwap needs: equal configurations at every probed shape mark the launcher unchanged.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    KernelRef,
    KernelSwap,
    Launch,
    LaunchOverride,
    infer_launch_override,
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


def canary(
    old: Sequence[Callable[[], torch.Tensor]],
    new: Sequence[Callable[[], torch.Tensor]],
    *,
    launch: Optional[LaunchOverride] = None,
    labels: Sequence[str] = (),
) -> tuple[str, ...]:
    """The calls at which an old launch repointed at the new kernel differs from the new op's own launch.

    ``old[i]`` and ``new[i]`` run on the same inputs and return their output. Each old call is captured, its
    kernel node repointed at the new function with its argument bytes kept (what a patch does to every node),
    and the replay compared bit for bit with the new call run eagerly. A mismatch means the new kernel reads
    the old launch's arguments or launch configuration differently; ``labels[i]`` names the call (default i).
    """
    bad = []
    for i, (o, n) in enumerate(zip(old, new, strict=True)):
        new_ref, _ = _single(n)
        want = n().clone()
        o()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with get_registry().suspended(), torch.cuda.graph(g):
            got = o()
        template = driver.as_graph(g.raw_cuda_graph())
        (k,) = driver.kernel_nodes(template)
        label = labels[i] if i < len(labels) else str(i)
        resolved = launch.resolve(k.launch) if launch is not None else k.launch
        # Check ABI and hardware limits before launching: repointing a single-struct node at a kernel
        # with a larger parameter struct otherwise reads past the buffer and kills the CUDA context.
        if driver.swap_incompatibilities(
            k.func,
            new_ref.func,
            name=new_ref.name,
            smem=resolved.smem,
            block=resolved.block,
        ):
            bad.append(label)
            continue
        args = driver.OwnedArgs(k)
        driver.set_params(
            k.node, driver.node_params(k, args, func=new_ref.func, launch=launch)
        )
        graph_exec = driver.instantiate(template)
        try:
            got.zero_()
            driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            if not torch.equal(got, want):
                bad.append(label)
        finally:
            driver.destroy_exec(graph_exec)
    return tuple(bad)


def verify_swap(
    swap: KernelSwap,
    old: Sequence[Callable[[], torch.Tensor]],
    new: Sequence[Callable[[], torch.Tensor]],
    *,
    labels: Sequence[str] = (),
) -> KernelSwap:
    """Run ``canary`` for ``swap`` (applying ``swap.launch``) and record the result as ``canary_verified``."""
    mismatches = canary(old, new, launch=swap.launch, labels=labels)
    return msgspec.structs.replace(swap, mismatches=mismatches, canary_verified=True)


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
    infer_launch: bool = False,
    pdl_safe: bool = False,
    covered_functions: Sequence[str] = (),
) -> KernelSwap:
    """A KernelSwap from calls of the old and the new op at the same shapes, pairwise."""
    pairs = [(_single(o), _single(n)) for o, n in zip(old, new, strict=True)]
    olds = {r for (r, _), _ in pairs}
    news = {r for _, (r, _) in pairs}
    if len(olds) != 1 or len(news) != 1:
        raise ValueError("the op launches different kernels at different shapes")
    unchanged = all(lo == ln for (_, lo), (_, ln) in pairs)
    if launch is None and infer_launch and not unchanged:
        launch = infer_launch_override([(lo, ln) for (_, lo), (_, ln) in pairs])
    return KernelSwap(
        old=olds.pop(),
        new=news.pop(),
        launch=launch,
        launcher_unchanged=unchanged,
        pdl_safe=pdl_safe,
        covered_functions=tuple(covered_functions),
    )
