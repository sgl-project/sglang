"""Select reusable state boundaries for prefill."""

from typing import Optional


def prefill_checkpoint_boundary(
    prefix_len: int, extend_len: int, checkpoint_grid: int
) -> Optional[int]:
    """Depth a prefill extend checkpoints at without DCP: the last whole
    ``checkpoint_grid`` multiple past the prefix; None (no checkpoint, so no
    window row retires behind one) for an extend shorter than the grid."""
    if extend_len < checkpoint_grid:
        return None
    return prefix_len + extend_len // checkpoint_grid * checkpoint_grid


def branch_checkpoint(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    cache_chunk_size: int,
) -> Optional[int]:
    """The branch depth (`branching_checkpoint_depth`) an extend tracks instead
    of its own checkpoint, when it lies inside the extend before ``track_seqlen``
    on the state-chunk grid past the prefix; else None."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % cache_chunk_size == 0
    ):
        return branching_seqlen
    return None
