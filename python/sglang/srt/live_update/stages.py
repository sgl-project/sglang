"""Rebuild the Model Forward layer after a swap, so it equals a cold start.

A captured CUDA graph replays the kernels the old code launched, and attention
backends and kernel handles keep what the old code built. After a Model Forward
swap the graphs are released and the stages run again through their markers,
so the recorder files the new code under them too.
"""

from __future__ import annotations

from typing import Sequence

from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler


def rebuild(*, scheduler: RankScheduler, rerun: Sequence[Stage]) -> None:
    """Release every CUDA graph, clear what earlier runs memoized, then re-run
    ``rerun`` (BACKENDS, GRAPHS) in order.

    Raises if an old backend or graph runner is still referenced, or a weight
    tensor moved. Once the graphs are released a failure cannot be undone in
    place, and the ranks warm-restart from the old tree.
    """
    raise NotImplementedError
