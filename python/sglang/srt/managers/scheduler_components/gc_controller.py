import collections
import gc
import logging
import math
import sys
import time

from sglang.srt.utils.gc_utils import freeze_gc, refreeze_gc

logger = logging.getLogger(__name__)

GC_CHECK_INTERVAL_SECS = 600.0
HEAP_GROWTH_WARN_RATIO = 1.5
# Out of reach, so the interpreter starts no full collection on its own.
NO_AUTOMATIC_FULL_GC = 10**9


class _CPythonFullGCRule:
    """CPython's rule for starting a full collection, with the counts it keeps
    internally and does not expose, tracked through gc.callbacks."""

    def __init__(self) -> None:
        self._long_lived_pending = 0
        # CPython's own count dates from its last full pass; start from the old
        # generation as it stands, so the first vote is not due at once.
        self._long_lived_total = len(gc.get_objects(2))
        self._young_objects = 0

    def due(self, threshold: int) -> bool:
        return (
            gc.get_count()[2] > threshold
            and self._long_lived_pending >= self._long_lived_total // 4
        )

    def track(self, phase: str, info: dict) -> None:
        # As the generational collector counts: a generation-1 pass moves its
        # survivors to the old generation; a full pass recounts the unfrozen old one.
        # Tuples it untracks on the way still count here, so a vote can come early.
        generation = info["generation"]
        if generation == 1 and phase == "start":
            self._young_objects = len(gc.get_objects(0)) + len(gc.get_objects(1))
        elif generation == 1:
            self._long_lived_pending += self._young_objects - info["collected"]
        elif generation == 2 and phase == "stop":
            self._long_lived_pending = 0
            self._long_lived_total = len(gc.get_objects(2))


class GCController:
    def __init__(self, *, freeze_on_idle_secs: float, sync_full_gc: bool = False):
        self._freeze_on_idle_secs = freeze_on_idle_secs
        self._seen_forward_ct = -1
        self._next_freeze = math.inf
        now = time.monotonic()
        self._next_heap_check = now + GC_CHECK_INTERVAL_SECS
        self._next_garbage_check = now + GC_CHECK_INTERVAL_SECS
        self._heap_warn_above = None

        # Python 3.14.0-3.14.4 uses incremental GC and ignores the third threshold.
        self._sync_full_gc = sync_full_gc and not (
            (3, 14) <= sys.version_info < (3, 14, 5)
        )
        self._full_gc_threshold = 0
        self._full_gc_rule = _CPythonFullGCRule() if self._sync_full_gc else None
        if self._sync_full_gc:
            gc.callbacks.append(self._full_gc_rule.track)

    def on_cache_reset(self) -> None:
        if self._freeze_on_idle_secs > 0:
            gc.unfreeze()
            self._next_freeze = time.monotonic()

    def on_idle(self, forward_ct: int) -> None:
        now = time.monotonic()
        if now >= self._next_heap_check:
            self._next_heap_check = now + GC_CHECK_INTERVAL_SECS
            self._check_heap_growth()
        if forward_ct != self._seen_forward_ct:
            self._seen_forward_ct = forward_ct
            if self._freeze_on_idle_secs > 0:
                self._next_freeze = now + self._freeze_on_idle_secs
        elif now >= self._next_freeze:
            self._next_freeze = math.inf
            self._freeze(now)

    def full_gc_vote_callbacks(self) -> dict:
        """SchedulerDPAttnAdapter callbacks that run full collections on every
        attention-DP rank at once; none when that is off."""
        if not self._sync_full_gc:
            return {}
        return dict(get_full_gc_vote=self._vote_full_gc, on_full_gc_vote=gc.collect)

    def _vote_full_gc(self) -> bool:
        """Whether the interpreter would start a full collection now; it is held
        off, so the ranks run it together when any of them votes."""
        threshold0, threshold1, threshold2 = gc.get_threshold()
        if threshold2 != NO_AUTOMATIC_FULL_GC:
            # The first vote, or --gc-threshold applied again by /freeze_gc.
            self._full_gc_threshold = threshold2
            gc.set_threshold(threshold0, threshold1, NO_AUTOMATIC_FULL_GC)
        return self._full_gc_rule.due(self._full_gc_threshold)

    def _freeze(self, now: float) -> None:
        if now >= self._next_garbage_check:
            self._next_garbage_check = now + GC_CHECK_INTERVAL_SECS
            self._warn_frozen_garbage(refreeze_gc("Scheduler"))
        else:
            freeze_gc("Scheduler")

    def _warn_frozen_garbage(self, garbage: collections.Counter) -> None:
        if not garbage:
            return
        logger.warning(
            f"{sum(garbage.values())} frozen objects are cyclic garbage, "
            f"which a frozen heap never frees; collected them now. "
            f"Most common: {garbage.most_common(5)}"
        )

    def _check_heap_growth(self) -> None:
        unfrozen = gc.get_objects(2)
        frozen = gc.get_freeze_count()
        long_lived = len(unfrozen) + frozen
        if self._heap_warn_above is None:
            self._heap_warn_above = long_lived * HEAP_GROWTH_WARN_RATIO
        elif long_lived >= self._heap_warn_above:
            types = collections.Counter(type(obj).__qualname__ for obj in unfrozen)
            logger.warning(
                f"Long-lived Python objects in the scheduler grew to {long_lived} "
                f"({frozen} frozen). Each full GC pass scans the unfrozen ones, and "
                f"frozen ones that become garbage are not freed until unfrozen. "
                f"Most common unfrozen: {types.most_common(5)}"
            )
            self._heap_warn_above = long_lived * HEAP_GROWTH_WARN_RATIO
