"""Python's garbage collections in this process, timed per generation (``gc.callbacks``).

A collection stops the thread that triggered it while it holds the interpreter lock, so every thread of the process
waits for it. A full (generation 2) collection walks every container the collector tracks; in the directory service
that is the whole directory (its key index and every run's key list), so its pause grows with the pool.

The pause is timed with ``perf_counter_ns``, a clock no atrium decision reads: collections happen where allocation
counts put them, so a read of a process's own clock there would tie a virtual clock (a replay's, a test's) to the
heap's history. Installed once per process (``GcPauses.get()``)."""
import gc
import time
from typing import Optional


class GcPauses:
    """Per generation: count, total and longest pause, both since the last ``line()`` (a rank's stats line) and since
    the process started (``summary()``: the service's stats record)."""

    _inst: Optional["GcPauses"] = None

    def __init__(self):
        self.t0 = 0
        self.n = [0, 0, 0]
        self.total = [0.0, 0.0, 0.0]
        self.max = [0.0, 0.0, 0.0]
        self.cum_n = [0, 0, 0]
        self.cum_total = [0.0, 0.0, 0.0]
        self.cum_max = [0.0, 0.0, 0.0]
        gc.callbacks.append(self._cb)

    @classmethod
    def get(cls) -> "GcPauses":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def _cb(self, phase: str, info: dict) -> None:
        if phase == "start":
            self.t0 = time.perf_counter_ns()
        elif self.t0:
            g = min(int(info.get("generation", 0)), 2)
            dt = (time.perf_counter_ns() - self.t0) / 1e6
            self.n[g] += 1
            self.total[g] += dt
            if dt > self.max[g]:
                self.max[g] = dt
            self.cum_n[g] += 1
            self.cum_total[g] += dt
            if dt > self.cum_max[g]:
                self.cum_max[g] = dt
            self.t0 = 0

    def line(self, reset: bool = True) -> str:
        out = " ".join(f"g{g} {self.n[g]}/{self.total[g]:.0f}/{self.max[g]:.1f}" for g in range(3))
        if reset:
            self.n, self.total, self.max = [0, 0, 0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return f"gc pauses (n/total ms/max ms) {out}"

    def summary(self) -> dict:
        """Since the process started, per generation: {"n", "ms" (total), "max_ms"}. Not the count of frozen objects:
        ``gc.get_freeze_count()`` walks all of them with the interpreter lock held (tens of ms at a full directory)."""
        return {f"g{g}": {"n": self.cum_n[g], "ms": round(self.cum_total[g], 1), "max_ms": round(self.cum_max[g], 1)}
                for g in range(3)}
