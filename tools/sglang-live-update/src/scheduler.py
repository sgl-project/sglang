"""Operations the tool coordinates across tensor-parallel ranks during an update.

The engine owns the scheduling loop and its resources. The tool calls the
rank adapter only when applying or undoing an update.
"""

from __future__ import annotations

from typing import Protocol


class LiveUpdateLoopReentry(Exception):
    """Unwind the active event loop so the outer supervisor can run updated code."""


class RankScheduler(Protocol):
    """Expose the local scheduler operations needed at each update barrier."""

    def is_fully_idle(self) -> bool:
        """Return True only after queued requests, running work and results drain."""
        ...

    def set_live_update_gate(self, closed: bool) -> None:
        """Keep admission closed across barriers until commit or recovery finishes."""
        ...

    def flush_cache(self) -> bool:
        """Clear request caches and derived graph state without moving memory pools.

        Return False if the rank is busy.
        """
        ...

    def init_all_attention_backends(self) -> None:
        """Rebuild affected attention backends before graph capture."""
        ...

    def init_all_cuda_graphs(self) -> None:
        """Recapture graphs against the updated code and initialized backends."""
        ...

    def invalidate_cuda_graph_archive(self) -> None:
        """Prevent recapture from loading a persistent archive built from stale code."""
        ...

    @property
    def stashed_graph_epoch(self) -> str:
        """Return the restorable epoch for the current model, or an empty string."""
        ...

    def matching_graph_epoch(self, signature: bytes) -> str:
        """Return an empty string if the signature or captured addresses no longer match."""
        ...

    def evict_stashed_cuda_graphs(self) -> None:
        """Discard the saved rollback slot while leaving active graphs intact."""
        ...

    def can_stash_cuda_graphs(self) -> bool:
        """Check whether this rank can retain the current graphs during a rebuild."""
        ...

    def stash_cuda_graphs(
        self,
        epoch: str,
        baseline_sig: bytes,
        reuse: bool = False,
    ) -> None:
        """Save active graphs with their epoch and baseline signature for rollback.

        With reuse enabled, only recycle backend state outside the saved slot.
        """
        ...

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        """Reject stale epochs or changed buffers. Return the restored baseline signature."""
        ...

    def release_cuda_graphs(
        self,
        evict_stash: bool = True,
        reuse: bool = False,
    ) -> None:
        """Release active graphs, preserving the rollback slot if evict_stash is False.

        The adapter may retain compatible backend state when reuse is enabled.
        """
        ...

    def capture_model_signature(self) -> bytes:
        """Snapshot model state that must survive a worker-local update."""
        ...

    def verify_model_signature(self, baseline: bytes) -> None:
        """Raise if the updated model violates the captured baseline."""
        ...

    def request_event_loop_reentry(self) -> None:
        """Ask the supervisor to reenter the event loop after this step completes."""
        ...
