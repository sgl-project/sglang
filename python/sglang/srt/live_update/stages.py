"""Rebuild the Model Forward layer after a swap, so it equals a cold start.

A captured CUDA graph replays the kernels the old code launched, and attention
backends and kernel handles keep what the old code built. For a Model Forward
update, baseline model signatures are captured and CUDA graphs are released
before swapping code; memos are reset and KV is flushed on every TP rank; and
only after every rank succeeds do the stages run again in collective order.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler


class WeightCorruptedError(RuntimeError):
    """Shared weight storage mutated during rebuild; recovery must reload weights."""


class ResetRegistry:
    """Per-rank registry of memo resets and cross-layer derived-value checks."""

    def register_reset(self, name: str, fn: Callable[[], None]) -> None:
        """Register ``fn`` to clear cached dispatchers or factories before rebuild."""
        raise NotImplementedError

    def register_derived_check(
        self,
        name: str,
        recompute: Callable[[], Any],
        current: Callable[[], Any],
    ) -> None:
        """Register an init-derived value (e.g. FutureMap flags) verified after rebuild."""
        raise NotImplementedError

    def run_resets(self) -> None:
        """Run every registered reset callback."""
        raise NotImplementedError

    def verify_derived(self) -> tuple[str, ...]:
        """Return mismatch descriptions for any derived value that drifted."""
        raise NotImplementedError


def capture_module_tree_signature(model: Any) -> bytes:
    """Snapshot parameter/buffer storage pointers and attributes of ``model``."""
    raise NotImplementedError


def verify_module_tree_signature(model: Any, baseline: bytes) -> None:
    """Verify ``model`` matches ``baseline``; raise ``WeightCorruptedError`` if weights moved."""
    raise NotImplementedError


def teardown_before_swap(
    scheduler: RankScheduler,
    invalidate_archive: bool = False,
    release_graphs: bool = True,
) -> bytes:
    """Capture baseline model signature, invalidate archive if needed, and release graphs."""
    raise NotImplementedError


def rebuild(
    scheduler: RankScheduler,
    rerun: Sequence[Stage],
    baseline_signature: bytes,
    resets: Optional[ResetRegistry] = None,
) -> None:
    """Re-run ``rerun`` (BACKENDS, GRAPHS) in collective order and verify cold-start parity.

    Called only after every TP rank has completed ``swap.apply``, kernel
    activation, ``resets.run_resets()``, and ``scheduler.flush_cache()``,
    so a single rank failing pre-rebuild never deadlocks peer ranks in collectives.
    Raises if an old backend or graph runner is still referenced, a derived
    value drifted, or a weight tensor moved (``WeightCorruptedError``).
    """
    raise NotImplementedError
