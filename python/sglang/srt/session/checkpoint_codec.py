"""Shared metadata for a snapshot of a completed target step."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointSpan:
    """Token counts supplied by the completed step and durable turn."""

    logical_committed_len: int
    materialized_len: int
    checkpoint_boundary: int

    def __post_init__(self):
        lengths = (
            self.logical_committed_len,
            self.materialized_len,
            self.checkpoint_boundary,
        )
        if any(type(length) is not int or length < 0 for length in lengths):
            raise ValueError("Checkpoint lengths must be nonnegative integers")
        if self.checkpoint_boundary > min(lengths[:2]):
            raise ValueError("Checkpoint boundary exceeds committed/materialized state")

    def is_current_page_boundary(self, page_size: int) -> bool:
        """A live mutable state can only represent the exact completed step."""
        return (
            self.checkpoint_boundary > 0
            and self.checkpoint_boundary == self.materialized_len
            and self.checkpoint_boundary % page_size == 0
        )
