from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class EventLoopSteps:
    """Steps of shared scheduler code whose body depends on the event loop. The
    scheduler starts with the normal steps, which the normal and PP loops run;
    the overlap loops install their own, and MLX's replaces the drain."""

    # Process every unprocessed launched result before a retract pause.
    drain_before_pause_retract: Callable[[], None]
    # Launched results not yet processed; the argument skips request-free batches.
    count_unprocessed_results: Callable[[bool], int]
