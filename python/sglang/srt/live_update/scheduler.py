"""What a live update calls on the Scheduler of one TP rank.

The Scheduler implements this protocol; nothing here imports it. Every TP rank
handles a live-update step in lockstep, and a commit runs only on an idle
engine.
"""

from __future__ import annotations

from typing import Protocol


class LiveUpdateLoopReentry(Exception):
    """Unwind the active event loop so runtime code swaps at the outer supervisor (Part 5.1)."""


class RankScheduler(Protocol):
    def is_fully_idle(self) -> bool:
        """No request is running, waiting, or has a result in flight."""

    def set_live_update_gate(self, closed: bool) -> None:
        """Hold new request admission closed across multi-step commit barriers."""

    def flush_cache(self) -> bool:
        """Flush the KV cache, radix tree, and lazy ``MetadataGlueGraph`` state
        (including sticky ``disabled``), preserving pool ``data_ptr()`` addresses;
        returns False if the engine is busy."""

    # Stage markers: re-running one files the code it runs under its stage again.
    def init_all_attention_backends(self) -> None:
        """Stage.BACKENDS."""

    def init_all_cuda_graphs(self) -> None:
        """Stage.GRAPHS."""

    def invalidate_cuda_graph_archive(self) -> None:
        """Mark any saved Foundry CUDA graph archive stale before recapture (Part 2.4)."""

    def release_cuda_graphs(self) -> None:
        """Release every captured decode, prefill, and metadata-glue CUDA graph (Part 3.3)."""

    def capture_model_signature(self) -> bytes:
        """Snapshot ``self.model`` parameters, buffers, and module attributes (Part 3.4).

        Reuses ``srt/weight_cache``'s ``nn.Module`` traversal (``load_diff`` /
        ``validator``, #51486) to record weight/buffer storage pointers (e.g. RoPE
        ``cos_sin_cache``) and module-level attributes without copying device bytes.
        """

    def verify_model_signature(self, baseline: bytes) -> None:
        """Raise ``WeightCorruptedError`` if shared weight pointers moved, or
        ``RuntimeError`` if model buffers or lazy module attributes drifted."""

    def request_event_loop_reentry(self) -> None:
        """Leave the event loop after this step and enter it again (Part 5.1)."""
