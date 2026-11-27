"""Coverage of layered HiCache load-backs by the forward's per-layer waits.

A layered load-back copies host KV to device one layer at a time and records
a per-layer event; every pool accessor of the forward that reads a layer must
first wait on that layer's event of the batch's load slot
(``LayerDoneCounter.wait_until``). A read path that skips the wait reads a
layer whose copy may still be in flight.

When engaged (``SGLANG_LOG_HICACHE_LAYER_WAITS``), the counter records every
wait issued while a load slot is set, one forward step at a time (a step runs
from one ``set_consumer`` to the next), and at the end of a layered step counts
the stage's layers that no wait covered. Python counters only: no host sync,
no change to what is waited on.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import msgspec

# Arbitrary; the line carries cumulative counts, so a slower cadence loses none.
_SUMMARY_PERIOD_S = 60.0


class LayerWaitKind(str, Enum):
    # A KV pool accessor, before it reads one layer.
    KV = "kv"
    # A DSA index-K accessor, before it reads one layer.
    INDEX_K = "index_k"
    # A wait on layer L standing for layers 0..L (graph replays that skip the
    # accessors); load events of one slot complete in layer order.
    BARRIER = "barrier"


class LayerWaitCounts(msgspec.Struct):
    """One stage's cumulative per-layer wait coverage of layered steps."""

    layered_steps: int = 0
    # Distinct layers waited per step, summed over steps.
    kv_waits: int = 0
    index_k_waits: int = 0
    barrier_waits: int = 0
    # Steps that per-layer waits left short and a barrier covered.
    barrier_only_steps: int = 0
    # Layers of layered steps that no wait covered.
    unwaited_layer_reads: int = 0

    def summary(self, *, stage: int, num_layers: int) -> str:
        return (
            f"HiCache layered-load waits stage {stage}: layered steps "
            f"{self.layered_steps} ({num_layers} layers each), per-layer waits kv "
            f"{self.kv_waits} index_k {self.index_k_waits} barrier "
            f"{self.barrier_waits}, barrier-only steps {self.barrier_only_steps}, "
            f"unwaited layer reads {self.unwaited_layer_reads}"
        )


class LayerWaitStats:
    """Per-step wait coverage for a ``LayerDoneCounter`` of ``num_layers``."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.counts = LayerWaitCounts()
        # Layers waited per kind in the open layered step; None outside one.
        self._step: Optional[dict[LayerWaitKind, set[int]]] = None
        self._reported = msgspec.structs.astuple(self.counts)
        self._reported_at = float("-inf")

    def begin_step(self, *, layered: bool) -> None:
        self._end_step()
        if layered:
            self._step = {kind: set() for kind in LayerWaitKind}

    def record(self, kind: LayerWaitKind, layer: int) -> None:
        if self._step is not None:
            self._step[kind].add(layer)

    def _end_step(self) -> None:
        step = self._step
        if step is None:
            return
        self._step = None
        layers = range(self.num_layers)
        counts = self.counts
        counts.layered_steps += 1
        counts.kv_waits += len(step[LayerWaitKind.KV])
        counts.index_k_waits += len(step[LayerWaitKind.INDEX_K])
        counts.barrier_waits += len(step[LayerWaitKind.BARRIER])
        per_layer = (step[LayerWaitKind.KV] | step[LayerWaitKind.INDEX_K]).intersection(
            layers
        )
        barrier_through = max(step[LayerWaitKind.BARRIER], default=-1)
        covered = per_layer.union(range(min(barrier_through + 1, self.num_layers)))
        counts.unwaited_layer_reads += self.num_layers - len(covered)
        if len(per_layer) < self.num_layers and barrier_through >= 0:
            counts.barrier_only_steps += 1

    def take_summary(self, *, now: float) -> bool:
        """Whether a summary is due: the counts changed since the last one and
        a period has passed."""
        snapshot = msgspec.structs.astuple(self.counts)
        if snapshot == self._reported or now - self._reported_at < _SUMMARY_PERIOD_S:
            return False
        self._reported = snapshot
        self._reported_at = now
        return True
