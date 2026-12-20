"""Sparse device-residency histories for logical FULL pages in the Python tree."""

from __future__ import annotations

import random
import time
from math import log1p
from typing import TYPE_CHECKING, Callable

import msgspec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        NodeId,
        PageMetricsObserver,
    )


class _Sample(msgspec.Struct):
    offset: int  # Page index within this node, independent of device slot IDs.
    adopted: float
    last_reuse: float | None = None


class PageMetrics:
    def __init__(
        self,
        page_size: int,
        sample_rate: float,
        observe: PageMetricsObserver,
        clock: Callable[[], float] | None,
        draws: list[float] | None,
    ):
        self.page_size = page_size
        self.sample_rate = sample_rate
        self.observe = observe
        self.clock = time.monotonic if clock is None else clock
        # Sampling must not perturb the scheduler's random stream.
        self.draw = random.Random().random
        self.draws = iter(draws) if draws is not None else None
        self.log_miss = log1p(-sample_rate) if sample_rate < 1 else None
        self.samples: dict[NodeId, list[_Sample]] = {}

    def _offsets(self, pages: int):
        if self.draws is not None:
            # An explicit stream specifies one uniform draw per logical page.
            for offset in range(pages):
                if next(self.draws) < self.sample_rate:
                    yield offset
            return

        # Independent Bernoulli trials have geometrically distributed runs
        # of misses. Skip those runs in O(1) per sample, even on long nodes.
        offset = 0
        while offset < pages:
            misses = log1p(-self.draw()) / self.log_miss
            if misses >= pages - offset:
                break
            offset += int(misses)
            yield offset
            offset += 1

    def adopt(self, node: UnifiedTreeNode) -> None:
        count = len(node.key) // self.page_size
        pages = range(count) if self.sample_rate == 1 else self._offsets(count)
        now = self.clock()
        samples = [_Sample(i, now) for i in pages]
        if samples:
            self.samples[node.id] = samples

    def split(self, child: UnifiedTreeNode, parent: UnifiedTreeNode) -> None:
        samples = self.samples.pop(child.id, None)
        if not samples:
            return
        boundary = len(parent.key) // self.page_size
        prefix, suffix = [], []
        for sample in samples:
            if sample.offset < boundary:
                prefix.append(sample)
            else:
                sample.offset -= boundary
                suffix.append(sample)
        if prefix:
            self.samples[parent.id] = prefix
        if suffix:
            self.samples[child.id] = suffix

    def reuse(self, node: UnifiedTreeNode, prefix_len: int) -> None:
        if prefix_len < self.page_size or not self.samples:
            return
        # The consumed length is absolute and can end inside an ancestor.
        # Walk up once, retaining distances from the tip only for sampled nodes.
        path = []
        depth = 0
        while node.parent is not None:
            depth += len(node.key)
            samples = self.samples.get(node.id)
            if samples:
                path.append((depth, samples))
            node = node.parent

        if not path:
            return
        now = self.clock()
        gaps = []
        for distance, samples in path:
            start = depth - distance
            consumed = (prefix_len - start) // self.page_size
            for sample in samples:
                if sample.offset >= consumed:
                    break
                if sample.last_reuse is not None:
                    gaps.append(now - sample.last_reuse)
                sample.last_reuse = now
        if gaps:
            self.observe((), (), gaps)

    def evict(self, node_id: NodeId) -> None:
        samples = self.samples.pop(node_id, None)
        if not samples:
            return
        now = self.clock()
        lifetimes, idle = [], []
        for sample in samples:
            lifetime = now - sample.adopted
            lifetimes.append(lifetime)
            last = sample.last_reuse
            idle.append(lifetime if last is None else now - last)
        self.observe(lifetimes, idle, ())
