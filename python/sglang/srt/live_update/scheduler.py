"""What a live update calls on the Scheduler of one TP rank.

The Scheduler implements this protocol; nothing here imports it. Every TP rank
handles a live-update phase in the same scheduler step, like other control
requests, and a commit runs only on an idle engine.
"""

from __future__ import annotations

from typing import Protocol


class RankScheduler(Protocol):
    def is_fully_idle(self) -> bool:
        """No request is running, waiting, or has a result in flight."""

    def flush_cache(self) -> bool:
        """Flush the KV cache and the radix tree; False if the engine is busy."""

    # Stage markers: re-running one files the code it runs under its stage again.
    def init_all_attention_backends(self) -> None:
        """Stage.BACKENDS."""

    def init_all_cuda_graphs(self) -> None:
        """Stage.GRAPHS."""

    def release_cuda_graphs(self) -> None:
        """Release every captured CUDA graph and their memory pool (Part 3.3)."""

    def request_event_loop_reentry(self) -> None:
        """Leave the event loop after this step and enter it again (Part 5.1)."""
