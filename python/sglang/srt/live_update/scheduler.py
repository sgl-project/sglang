"""What a live update calls on the Scheduler of one TP rank.

A rank adapter exposes the scheduler operations to the development tool.
Every TP rank participates in a commit on an idle engine.
"""

from __future__ import annotations

from typing import Protocol


class LiveUpdateLoopReentry(Exception):
    """Unwind the active event loop so runtime code swaps at the outer supervisor."""


class RankScheduler(Protocol):
    def is_fully_idle(self) -> bool:
        """No request is running, waiting, or has a result in flight."""

    def set_live_update_gate(self, closed: bool) -> None:
        """Hold new request admission closed across multi-step commit barriers."""

    def flush_cache(self) -> bool:
        """Flush the KV cache, radix tree, and lazy ``MetadataGlueGraph`` state
        (including sticky ``disabled``), preserving pool ``data_ptr()`` addresses.
        Return False if the engine is busy."""

    def init_all_attention_backends(self) -> None:
        """Stage.BACKENDS."""

    def init_all_cuda_graphs(self) -> None:
        """Stage.GRAPHS."""

    def invalidate_cuda_graph_archive(self) -> None:
        """Mark any saved Foundry CUDA graph archive stale before recapture."""

    @property
    def stashed_graph_epoch(self) -> str:
        """Only advertise a slot whose captured addresses are still valid."""

    def matching_graph_epoch(self, signature: bytes) -> str: ...
    def evict_stashed_cuda_graphs(self) -> None: ...
    def can_stash_cuda_graphs(self) -> bool: ...
    def stash_cuda_graphs(
        self, epoch: str, baseline_sig: bytes, *, reuse: bool = False
    ) -> None: ...
    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes: ...
    def release_cuda_graphs(
        self, *, evict_stash: bool = True, reuse: bool = False
    ) -> None: ...

    def capture_model_signature(self) -> bytes:
        """Identify the model state that must survive a worker-local update."""

    def verify_model_signature(self, baseline: bytes) -> None:
        """Raise an exception if the current model signature differs from the baseline."""

    def request_event_loop_reentry(self) -> None:
        """Leave the event loop after this step and enter it again."""
