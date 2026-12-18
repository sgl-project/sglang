"""Scheduler-side primitives for the DP<->TP switch protocol."""

from __future__ import annotations

from typing import Callable

__all__ = ["make_quiesce", "make_resume"]


def make_quiesce(scheduler) -> Callable[[], None]:
    """Stop launching forwards and align all ranks at a forward boundary."""

    def quiesce() -> None:
        scheduler._engine_paused = True
        scheduler.tp_group.barrier()

    return quiesce


def make_resume(scheduler) -> Callable[[], None]:
    """Resume request scheduling after a switch attempt (success or failure)."""

    def resume() -> None:
        scheduler._engine_paused = False

    return resume
