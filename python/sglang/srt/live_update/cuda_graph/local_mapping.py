"""Build handle-specific swaps for local JIT families with known scratch inputs."""

from __future__ import annotations

import time
from typing import Callable, Iterable

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.capture import _require_local
from sglang.srt.live_update.cuda_graph.kernel_swap import _replay_matches
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    Launch,
)

_LOCAL = KernelCommunication.LOCAL


def _capture_scratch(
    fn: Callable[[], torch.Tensor], output: torch.Tensor
) -> tuple[torch.cuda.CUDAGraph, driver.KernelNode]:
    """Capture a warmed, allocation-free launcher and keep its template for replay."""
    # These two local adapters already own every buffer. Avoid torch.cuda.graph's
    # process-wide GC and allocator flush for each tiny probe. Keep the default
    # global capture error mode and the same pre-capture synchronization.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.stream(torch.cuda.Stream()):
        graph.capture_begin()
        try:
            result = fn()
        finally:
            graph.capture_end()
    if result is not output:
        raise GraphUpdateRefused("local JIT probe replaced its scratch output")
    template = driver.as_graph(graph.raw_cuda_graph())
    nodes = driver.kernel_nodes(template)
    if len(nodes) != 1 or driver.node_count(template) != 1:
        raise GraphUpdateRefused("expected a single local JIT launch")
    _require_local(_LOCAL, nodes[0].name)
    return graph, nodes[0]


class LocalMapping:
    """A canary for one symbol is not evidence for its other specializations."""

    def __init__(self, launches: Iterable[tuple[int, Launch]]):
        self.required = set(launches)
        self.swaps: dict[int, KernelSwap] = {}
        self.target_eager_s = 0.0

    def check(
        self,
        old: Callable[[], torch.Tensor],
        new: Callable[[], torch.Tensor],
        *,
        original: KernelRef | None = None,
    ) -> None:
        """Check one output of one layout. Both calls must use private storage."""
        _require_local(_LOCAL, old, new)
        expected = old()
        if (
            not expected.count_nonzero().item()
            or not torch.isfinite(expected).all().item()
        ):
            raise GraphUpdateRefused("empty or non-finite local JIT canary output")
        # Includes lazy compilation/cache lookup and dispatch, not GPU execution
        # time. Never insert an extra synchronization into a probe for timing.
        start = time.perf_counter()
        target = new()
        self.target_eager_s += time.perf_counter() - start
        if not torch.equal(expected, target):
            raise GraphUpdateRefused("local JIT eager outputs differ")
        want = target.clone()
        # The graph owns the node's parameter bytes. Reuse this exact probe for
        # the canary, never a node or a successful verdict from a previous call.
        graph, before = _capture_scratch(old, expected)
        _target_graph, after = _capture_scratch(new, target)
        if before.launch != after.launch:
            raise GraphUpdateRefused("local JIT launch configuration changed")
        source = KernelRef(name=before.name, func=before.func)
        replacement = KernelRef(name=after.name, func=after.func)
        if original is not None and source != original:
            raise GraphUpdateRefused(
                "old JIT probe does not launch the captured kernel"
            )
        func, launch = source.func, before.launch
        if (func, launch) not in self.required:
            raise GraphUpdateRefused("probe outside captured JIT launches")
        previous = self.swaps.get(func)
        if previous and previous.new != replacement:
            raise GraphUpdateRefused("ambiguous target for captured JIT function")
        if not _replay_matches(
            driver.as_graph(graph.raw_cuda_graph()), before, replacement, expected, want
        ):
            raise GraphUpdateRefused("repointed JIT launch differs from eager")
        launches = previous.verified_launches if previous else ()
        self.swaps[func] = KernelSwap(
            communication=_LOCAL,
            old=source,
            new=replacement,
            launcher_unchanged=True,
            canary_verified=True,
            verified_launches=tuple(dict.fromkeys((*launches, launch))),
        )

    def finish(self, *, paths: Iterable[str] = ()) -> list[KernelSwap]:
        covered = {
            (func, launch)
            for func, swap in self.swaps.items()
            for launch in swap.verified_launches
        }
        if not self.required or covered != self.required:
            raise GraphUpdateRefused("incomplete local JIT specialization coverage")
        paths = tuple(sorted(set(paths)))
        return [
            msgspec.structs.replace(swap, covered_kernel_paths=paths)
            for swap in self.swaps.values()
        ]
