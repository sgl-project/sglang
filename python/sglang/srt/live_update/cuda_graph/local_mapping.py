"""Build handle-specific swaps for local JIT families with known scratch inputs."""

from __future__ import annotations

from typing import Callable, Iterable

import msgspec
import torch

from sglang.srt.live_update.cuda_graph.capture import probe
from sglang.srt.live_update.cuda_graph.kernel_swap import swap_from_probes, verify_swap
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    Launch,
)

_LOCAL = KernelCommunication.LOCAL


class LocalMapping:
    """A canary for one symbol is not evidence for its other specializations."""

    def __init__(self, launches: Iterable[tuple[int, Launch]]):
        self.required = set(launches)
        self.swaps: dict[int, KernelSwap] = {}

    def check(
        self,
        old: Callable[[], torch.Tensor],
        new: Callable[[], torch.Tensor],
        *,
        original: KernelRef | None = None,
    ) -> None:
        """Check one output of one layout. Both calls must use private storage."""
        expected = old()
        if (
            not expected.count_nonzero().item()
            or not torch.isfinite(expected).all().item()
        ):
            raise GraphUpdateRefused("empty or non-finite local JIT canary output")
        if not torch.equal(expected, new()):
            raise GraphUpdateRefused("local JIT eager outputs differ")
        before = probe(old, communication=_LOCAL)
        after = probe(new, communication=_LOCAL)
        if len(before) != 1 or len(after) != 1:
            raise GraphUpdateRefused("expected a single local JIT launch")
        swap = swap_from_probes([before], [after], communication=_LOCAL)
        if not swap.launcher_unchanged:
            raise GraphUpdateRefused("local JIT launch configuration changed")
        if original is not None and swap.old != original:
            raise GraphUpdateRefused(
                "old JIT probe does not launch the captured kernel"
            )
        func, launch = swap.old.func, before[0][1]
        if (func, launch) not in self.required:
            raise GraphUpdateRefused("probe outside captured JIT launches")
        previous = self.swaps.get(func)
        if previous and previous.new != swap.new:
            raise GraphUpdateRefused("ambiguous target for captured JIT function")
        verified = verify_swap(swap, [old], [new])
        if not verified.canary_verified or verified.mismatches:
            raise GraphUpdateRefused("repointed JIT launch differs from eager")
        launches = previous.verified_launches if previous else ()
        self.swaps[func] = msgspec.structs.replace(
            verified, verified_launches=tuple(dict.fromkeys((*launches, launch)))
        )

    def finish(self) -> list[KernelSwap]:
        covered = {
            (func, launch)
            for func, swap in self.swaps.items()
            for launch in swap.verified_launches
        }
        if not self.required or covered != self.required:
            raise GraphUpdateRefused("incomplete local JIT specialization coverage")
        return list(self.swaps.values())
