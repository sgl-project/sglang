"""Select reusable state boundaries for prefill."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Optional

import msgspec

from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


RECENT_STRIDE = 4096
HISTORY_STRIDE = 16384


def selective_checkpoint(depth: int, prompt_len: int) -> bool:
    return depth >= HISTORY_STRIDE and (
        depth % HISTORY_STRIDE == 0
        or (prompt_len - depth <= HISTORY_STRIDE and depth % RECENT_STRIDE == 0)
    )


def prefill_checkpoint_boundary(
    prefix_len: int, extend_len: int, checkpoint_grid: int
) -> Optional[int]:
    """Window retirement needs a full checkpoint interval past the prefix."""
    if extend_len < checkpoint_grid:
        return None
    return prefix_len + extend_len // checkpoint_grid * checkpoint_grid


def branch_checkpoint(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    cache_chunk_size: int,
) -> Optional[int]:
    """A branch can replace the tail only on the prefix-relative state grid."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % cache_chunk_size == 0
    ):
        return branching_seqlen
    return None


CheckpointOrigin = Literal["extend", "branch", "streaming"]


class PrefillCheckpoint(msgspec.Struct, frozen=True):
    """A real cache depth and its destination before the tracking slot rotates."""

    position: int
    depth: int | None = None
    origin: CheckpointOrigin = "extend"


def _select_checkpoint(
    req: Req, *, tree_page: int, snapshots: SnapshotGrid
) -> PrefillCheckpoint:
    prefix = req.prefix_len
    end = req.extend_end
    position = req.kv.mamba_next_track_idx
    grid = mamba_checkpoint_grid(tree_page)

    if req.shares_history and prefix % grid:
        # A streaming turn resumes off the page grid. An exact window must
        # contain at least one full state chunk from this extend.
        depth = end // grid * grid
        if depth - prefix < snapshots.chunk_size:
            return PrefillCheckpoint(position)
        return PrefillCheckpoint(position, depth, "streaming")

    limit = min(end, req.bidir_prefix_len) if req.bidir_prefix_len >= 0 else end
    chunk = mamba_cache_chunk_size()
    if get_parallel().dcp_enabled:
        # DCP requires an absolute tree page AND a prefix-relative snapshot.
        depth = limit // grid * grid
        if depth <= prefix or (depth - prefix) % chunk:
            return PrefillCheckpoint(position)
    else:
        # An earlier cut can leave the active prefix off the absolute grid.
        depth = prefill_checkpoint_boundary(prefix, limit - prefix, grid)
        if depth is None:
            return PrefillCheckpoint(position)

    # Preserve the tail if no later extend can supply another checkpoint.
    origin: CheckpointOrigin = "extend"
    if (
        req.mamba_branching_seqlen is not None
        and len(req.full_untruncated_fill_ids) - end >= grid
    ):
        branch = branch_checkpoint(prefix, req.mamba_branching_seqlen, end, chunk)
        # A page or bidirectional cap before the last complete state also
        # limits the branch. Otherwise a fork may lie anywhere in the extend.
        if branch is not None and (
            branch <= depth or snapshots.is_last_complete(depth, prefix=prefix, end=end)
        ):
            depth = branch
            origin = "branch"

    if (
        origin == "extend"
        and get_exec().mamba.hybrid_cache_checkpoint_policy == "selective"
        and req.bidir_prefix_len < 0
        and len(req.origin_input_ids) - end >= grid
    ):
        # An earlier hit may shift every chunk off the absolute grid. Use
        # only a real interior snapshot, never relabel the final state.
        for stride in (RECENT_STRIDE, HISTORY_STRIDE):
            target = depth // stride * stride
            if (
                prefix < target
                and (target - prefix) % grid == 0
                and selective_checkpoint(target, len(req.origin_input_ids))
            ):
                depth = target
                break

    assert (depth - prefix) % chunk == 0, (depth, prefix, chunk)
    return PrefillCheckpoint(position, depth, origin)


def prepare_checkpoint(
    req: Req,
    *,
    tree_page: int,
    snapshots: SnapshotGrid,
    pool: ReqToTokenPool,
    allocator: BaseTokenToKVPoolAllocator,
) -> PrefillCheckpoint:
    row = _select_checkpoint(req, tree_page=tree_page, snapshots=snapshots)
    if row.depth is not None:
        kv_storage_of(pool, allocator).advance(
            req,
            tracking=TrackingAdvance(
                boundary=row.depth,
                last_position=row.position,
                next_position=(
                    row.position
                    if get_exec().mamba.enable_mamba_extra_buffer_lazy
                    else pool.get_mamba_ping_pong_other_idx(row.position)
                ),
            ),
        )
    return row


class PrefillCheckpoints(msgspec.Struct, frozen=True):
    rows: list[PrefillCheckpoint]
    snapshots: SnapshotGrid


def prepare_prefill_checkpoints(
    reqs: list[Req],
    *,
    tree_cache: BasePrefixCache,
    model_config: ModelConfig,
    pool: ReqToTokenPool,
    allocator: BaseTokenToKVPoolAllocator,
) -> PrefillCheckpoints | None:
    """Bind only the extends that actually made it into the batch."""
    if not get_exec().mamba.enable_mamba_extra_buffer:
        return None
    snapshots = SnapshotGrid.for_model(model_config)
    rows = [
        prepare_checkpoint(
            req,
            tree_page=tree_cache.page_size,
            snapshots=snapshots,
            pool=pool,
            allocator=allocator,
        )
        for req in reqs
    ]
    return PrefillCheckpoints(rows, snapshots)
