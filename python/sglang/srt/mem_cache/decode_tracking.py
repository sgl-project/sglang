"""Plan decode checkpoint writes and settle them against the launched rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.mem_cache.allocation import alloc_tracking_slots
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.kv.track_slots import (
    EMPTY_TRACKING,
    StateTrackMetadata,
    resolve_request_track_slots,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    get_exec,
    get_schedule,
    mamba_track_grid,
)
from sglang.srt.session.attention_eviction import needs_eviction_rollback_snapshot
from sglang.srt.speculative.verify_progress import max_decode_span

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.speculative.verify_progress import VerifyProgress


class DecodeBoundaries(msgspec.Struct, frozen=True):
    """Only ordinary decode knows the write mask before the result arrives."""

    mask: tuple[bool, ...]
    steps: tuple[int, ...]
    lazy: bool


class DecodeTracking(msgspec.Struct, frozen=True):
    """Launch positions copied with the result. Verify resolves crossings
    after forward, and -1 means no write destination."""

    positions: tuple[int, ...]
    boundaries: DecodeBoundaries | None = None


def _storage(batch: ScheduleBatch):
    return kv_storage_of(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)


def _pool_tracks_decode_state(batch: ScheduleBatch) -> bool:
    state = batch.token_to_kv_pool_allocator.state
    return state is not None and state.tracks_decode_state


def needs_verify_progress(
    tree_cache: BasePrefixCache | None, batch: ScheduleBatch
) -> bool:
    """Even without a plan, a live recurrent state may need a publication veto."""
    return batch.decode_tracking is not None or (
        tree_cache is not None and tree_cache.supports_mamba()
    )


def decode_tracking_needs_sync(batch: ScheduleBatch) -> bool:
    """Only one pending write fits beside the retained checkpoint. Use a
    rank-invariant bound so idle ranks make the same scheduling decision."""
    if (
        not get_exec().mamba.enable_mamba_decode_tracking
        or not _pool_tracks_decode_state(batch)
    ):
        return False
    interval = mamba_track_grid(batch.tree_cache.page_size)
    max_span = max_decode_span(batch.spec_algorithm)
    return max_span is None or 2 * max_span > interval


def _claim_eager_write(batch: ScheduleBatch, req: Req) -> bool:
    """Reserve the other slot before an overlapping result can reuse its old key."""
    kv = req.kv
    previous = kv.mamba_prev_track_seqlen
    if previous is None:
        return True

    # The prompt cap limits tree insertion. A streaming session can resume
    # past it, and window retirement needs fresh checkpoints to free rows.
    latest = kv.mamba_last_track_seqlen
    if (
        latest is not None
        and previous <= req.owned_kv_len() < latest
        and not batch.tree_cache.window_slots()
        and not batch.tree_cache.is_session_owned(req)
    ):
        return False

    # Even a verify whose accepted length is still unknown can overwrite
    # this slot before finish or session trimming reads the previous depth.
    _storage(batch).advance(req, tracking=TrackingAdvance(forget_previous=True))
    return True


def prepare_decode_tracking(
    batch: ScheduleBatch,
) -> tuple[DecodeTracking | None, StateTrackMetadata]:
    """Bind this decode's device writes and freeze the host evidence for completion."""
    config = get_exec().mamba
    if not config.enable_mamba_decode_tracking:
        return None, EMPTY_TRACKING

    interval = mamba_track_grid(batch.tree_cache.page_size)
    remainders = batch.seq_lens_cpu % interval
    mask = remainders == 0
    lazy = config.enable_mamba_extra_buffer_lazy
    eviction_track_positions: dict[int, int] | None = None
    if batch.has_eviction_reqs:
        # eviction turns skip radix tracking and instead alternate ping-pong slots
        # by step parity so an overlapped early stop can roll back one decode step
        launches_ahead = get_schedule().launches_before_result
        for i, req in enumerate(batch.reqs):
            if req.eviction_request is None:
                continue
            if launches_ahead and needs_eviction_rollback_snapshot(
                req,
                enable_decode_tracking=True,
                lazy=lazy,
            ):
                mask[i] = True
                if eviction_track_positions is None:
                    eviction_track_positions = {}
                eviction_track_positions[i] = req.decode_batch_idx & 1
            else:
                mask[i] = False
    if (batch.has_bidir_reqs or not lazy) and mask.any():
        for i, (req, at_boundary) in enumerate(zip(batch.reqs, mask.tolist())):
            if not at_boundary or (
                batch.has_eviction_reqs and req.eviction_request is not None
            ):
                continue
            if batch.has_bidir_reqs and req.bidir_prefix_len >= 0:
                mask[i] = False
            elif not lazy and not _claim_eager_write(batch, req):
                mask[i] = False

    if batch.reqs:
        if lazy:
            mask = _reserve_boundary_slots(batch, mask)
        pool = batch.req_to_token_pool
        if hasattr(pool, "empty_track_mask") and not mask.any():
            # Completion still needs the launch positions under overlap.
            positions = tuple(req.kv.mamba_next_track_idx or 0 for req in batch.reqs)
            size = len(batch.reqs)
            indices = pool.empty_track_indices[:size]
            device_mask = pool.empty_track_mask[:size]
        else:
            if eviction_track_positions:
                # resolve regular rows after _reserve_boundary_slots so lazy
                # rotations are reflected in the launch positions
                track_positions = [
                    eviction_track_positions.get(i, req.kv.mamba_next_track_idx)
                    for i, req in enumerate(batch.reqs)
                ]
                slots = resolve_request_track_slots(
                    pool,
                    batch.req_pool_indices,
                    batch.reqs,
                    track_positions=track_positions,
                )
            else:
                slots = resolve_request_track_slots(
                    pool, batch.req_pool_indices, batch.reqs
                )
            positions = tuple(slots.positions)
            indices = slots.indices
            device_mask = mask.pin_memory().to(device=batch.device, non_blocking=True)
    else:
        positions = ()
        device_mask = mask.to(device=batch.device)
        indices = torch.empty((0,), dtype=torch.int64, device=batch.device)

    plan = DecodeTracking(
        positions,
        DecodeBoundaries(
            mask=tuple(mask.tolist()),
            steps=tuple(req.decode_batch_idx for req in batch.reqs),
            lazy=lazy,
        ),
    )
    return plan, StateTrackMetadata(
        indices=indices,
        mask=device_mask,
    )


def _alloc_tracking_slots(
    batch: ScheduleBatch, candidates: list[tuple[Req, int]]
) -> list[bool]:
    return alloc_tracking_slots(
        _storage(batch),
        batch.token_to_kv_pool_allocator.state,
        candidates,
        batch.tree_cache,
    )


def _reserve_boundary_slots(
    batch: ScheduleBatch, track_mask_cpu: torch.Tensor
) -> torch.Tensor:
    """Skip a boundary if no spare slot can protect the retained checkpoint."""
    rows = []
    for i, (req, at_boundary) in enumerate(zip(batch.reqs, track_mask_cpu.tolist())):
        assert req.kv.mamba_ping_pong_track_buffer is not None
        other_idx = 1 - req.kv.mamba_next_track_idx
        if at_boundary and req.kv.mamba_ping_pong_empty[other_idx]:
            rows.append((i, req, other_idx))
        elif at_boundary:
            # The previous result still owns the spare slot under overlap.
            track_mask_cpu[i] = False
    took = _alloc_tracking_slots(batch, [(req, pos) for _, req, pos in rows])
    storage = _storage(batch)
    for (i, req, other_idx), ok in zip(rows, took):
        if ok:
            storage.advance(req, tracking=TrackingAdvance(next_position=other_idx))
        else:
            track_mask_cpu[i] = False
    return track_mask_cpu


def prepare_mixed_tracking(
    prefill: StateTrackMetadata, running: ScheduleBatch
) -> StateTrackMetadata:
    """Keep the prefill rows' checkpoint destinations and append an untracked tail."""
    if prefill.indices is None:
        return prefill
    _cancel_boundary_slots(running)
    return prefill.with_untracked_tail(running.batch_size())


def _cancel_boundary_slots(batch: ScheduleBatch) -> None:
    """A mixed tail never writes or settles this decode's temporary slots."""
    plan = batch.decode_tracking
    if plan is None or plan.boundaries is None or not plan.boundaries.lazy:
        return
    storage = _storage(batch)
    for req, at_boundary, next_idx in zip(
        batch.reqs, plan.boundaries.mask, plan.positions, strict=True
    ):
        if not at_boundary:
            continue
        storage.advance(
            req,
            tracking=TrackingAdvance(
                next_position=1 - next_idx, release_positions=(next_idx,)
            ),
        )


def verify_tracking_for_launch(batch: ScheduleBatch) -> DecodeTracking | None:
    """Only resolve the draft bound for a pool that can write checkpoints."""
    if (
        not get_exec().mamba.enable_mamba_decode_tracking
        or not _pool_tracks_decode_state(batch)
    ):
        return None
    return prepare_verify_tracking(
        batch, max_span=max_decode_span(batch.spec_algorithm)
    )


def prepare_verify_tracking(
    batch: ScheduleBatch, *, max_span: int | None
) -> DecodeTracking:
    """Bind logical positions before forward isolation snapshots the batch."""
    interval = mamba_track_grid(batch.tree_cache.page_size)
    if get_exec().mamba.enable_mamba_extra_buffer_lazy:
        return plan_verify_tracking(batch, interval, max_span)

    positions = []
    for req in batch.reqs:
        position = req.kv.mamba_next_track_idx
        if (
            position is None
            or (batch.has_eviction_reqs and req.eviction_request is not None)
            or (batch.has_bidir_reqs and req.bidir_prefix_len >= 0)
        ):
            position = -1
        elif verify_can_cross_boundary(
            req, interval, max_span
        ) and not _claim_eager_write(batch, req):
            position = -1
        positions.append(position)
    return DecodeTracking(tuple(positions))


def plan_verify_tracking(
    batch: ScheduleBatch, mamba_track_interval: int, max_span: int | None
) -> DecodeTracking:
    """Reserve a reachable slot without rotating it. Only a confirmed
    crossing promotes the pending slot."""
    track_positions: list[int] = []
    rows = []
    for i, req in enumerate(batch.reqs):
        assert req.kv.mamba_ping_pong_track_buffer is not None
        if (
            batch.has_eviction_reqs and req.eviction_request is not None
        ) or req.bidir_prefix_len >= 0:
            # No slot (-1): a verify must not overwrite the state-block checkpoint.
            track_positions.append(-1)
            continue
        if not verify_can_cross_boundary(req, mamba_track_interval, max_span):
            # The scatter mask prevents a write to this position.
            track_positions.append(req.kv.mamba_next_track_idx)
            continue
        other_idx = 1 - req.kv.mamba_next_track_idx
        if req.kv.mamba_ping_pong_empty[other_idx]:
            rows.append((i, req, other_idx))
        track_positions.append(other_idx)
    took = _alloc_tracking_slots(batch, [(req, pos) for _, req, pos in rows])
    # Allocation failure must leave the retained checkpoint intact.
    for (i, _, _), ok in zip(rows, took):
        if not ok:
            track_positions[i] = -1
    return DecodeTracking(tuple(track_positions))


def verify_can_cross_boundary(
    req, mamba_track_interval: int, max_span: int | None
) -> bool:
    """Allow two spans because the host can lag the device by one verify."""
    if max_span is None:
        return True
    seq_len = req.kv.kv_committed_len
    window = 2 * max_span
    return seq_len // mamba_track_interval != (seq_len + window) // mamba_track_interval


def resolve_verify_track_indices(
    batch: ScheduleBatch, track_positions: list[int] | tuple[int, ...] | None = None
) -> torch.Tensor:
    """Resolve verify destinations without changing ownership."""
    slots = resolve_request_track_slots(
        batch.req_to_token_pool, batch.req_pool_indices, batch.reqs, track_positions
    )
    return slots.indices


def settle_decode_tracking(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    i: int,
    *,
    verify: VerifyProgress | None,
) -> bool:
    """Keep publication vetoes on the request so they survive deferred release.
    Return whether the finished row is safe to cache."""
    plan = batch.decode_tracking
    if plan is not None and plan.boundaries is not None:
        _settle_decode_row(tree_cache, req, batch, plan, i)
    elif verify is not None:
        if not _settle_verify(tree_cache, req, batch, i, verify):
            req.skip_radix_cache_insert = True
    return req.finished() and not req.skip_radix_cache_insert


def _settle_verify(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    i: int,
    verify: VerifyProgress,
) -> bool:
    """Advance the checkpoint or report that the finishing state is unsafe."""
    if req.kv.mamba_ping_pong_track_buffer is None:
        if (
            not req.finished()
            or not tree_cache.supports_mamba()
            or tree_cache.request_mamba_only
        ):
            return True
        # The live state cannot be shortened to match a truncated key.
        return req.owned_kv_len() == req.kv.kv_committed_len and verify.fully_committed

    if not _tracks_state(req, batch):
        return True
    plan = batch.decode_tracking
    position = plan.positions[i] if plan is not None else None
    interval = mamba_track_grid(tree_cache.page_size)
    # The worker writes its last crossing, even when grammar termination
    # keeps fewer tokens. Never name that write after an earlier boundary
    # or keep the old name of the position it replaced.
    if (
        not verify.fully_committed
        and verify.device_end // interval > verify.end // interval
    ):
        if position is not None and position >= 0:
            overwritten = position == req.kv.mamba_last_track_idx
            _storage(batch).advance(
                req,
                tracking=TrackingAdvance(boundary=None)
                if overwritten
                else TrackingAdvance(forget_previous=True),
            )
            return not overwritten
        return True
    boundary = _verify_boundary(verify, interval)
    if get_exec().mamba.enable_mamba_extra_buffer_lazy:
        if req.finished():
            # The keep slot must still hold the previously published depth.
            return position is not None and (
                boundary is None or position != req.kv.mamba_next_track_idx
            )
        _settle_lazy_verify(tree_cache, req, batch, position, boundary)
    elif boundary is not None and position is not None and position >= 0:
        _publish_checkpoint(req, batch, position=position, boundary=boundary)
    return True


def _publish_checkpoint(
    req: Req, batch: ScheduleBatch, *, position: int, boundary: int
) -> None:
    """Choose the next writer from the position this launch actually wrote."""
    _storage(batch).advance(
        req,
        tracking=TrackingAdvance(
            boundary=boundary,
            last_position=position,
            preserve_previous=position != req.kv.mamba_last_track_idx,
            next_position=batch.req_to_token_pool.get_mamba_ping_pong_other_idx(
                position
            ),
        ),
    )


def _tracks_state(req: Req, batch: ScheduleBatch) -> bool:
    return (
        req.kv.mamba_ping_pong_track_buffer is not None
        and batch.token_to_kv_pool_allocator.state.tracks_decode_state
        and req.bidir_prefix_len < 0
        and get_exec().mamba.enable_mamba_decode_tracking
    )


def _settle_decode_row(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    plan: DecodeTracking,
    i: int,
) -> None:
    if req.eviction_request is not None:
        return
    boundaries = plan.boundaries
    assert boundaries is not None
    lookahead = req.decode_batch_idx - boundaries.steps[i]
    assert lookahead in (0, 1), (
        f"mamba result lookahead={lookahead} for req {req.rid}; "
        "overlap advanced more than one decode batch"
    )
    written = boundaries.mask[i]
    position = plan.positions[i]
    if boundaries.lazy:
        _settle_lazy_boundary(tree_cache, req, batch, position, written, lookahead)
        return

    if written and _tracks_state(req, batch):
        _check_committed_lookahead(req)
        boundary = req.kv.kv_committed_len - lookahead
        assert boundary % mamba_track_grid(tree_cache.page_size) == 0
        _publish_checkpoint(req, batch, position=position, boundary=boundary)


def _check_committed_lookahead(req: Req) -> None:
    """Alarm if overlap advances beyond the scheduler's modeled window."""
    assert req.output_ids, (
        "mamba track boundary reached before a decode token was appended "
        f"(req {req.rid}); output_ids is empty"
    )
    token_seq_len = len(req.origin_input_ids) + len(req.output_ids) - 1
    assert (req.kv.kv_committed_len - token_seq_len) in (0, 1), (
        f"mamba track boundary: kv_committed_len={req.kv.kv_committed_len} "
        f"leads seq_len={token_seq_len} by more than one (req {req.rid}); "
        "overlap lookahead wider than assumed"
    )


def _settle_lazy_boundary(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    position: int,
    written: bool,
    lookahead: int,
) -> None:
    if not written and (req.finished() or not tree_cache.window_slots()):
        return
    boundary = req.kv.kv_committed_len - lookahead
    if boundary % mamba_track_grid(tree_cache.page_size):
        return
    if not written:
        # A missed write leaves the old checkpoint pinning an extra window.
        _storage(batch).advance(req, tracking=TrackingAdvance(boundary=None))
    elif _tracks_state(req, batch):
        _storage(batch).advance(
            req,
            tracking=TrackingAdvance(
                boundary=boundary,
                last_position=position,
                next_position=position,
                release_positions=(1 - position,),
            ),
        )


def _verify_boundary(verify: VerifyProgress, interval: int) -> int | None:
    """Last checkpoint within the committed verify range."""
    boundary = verify.end // interval * interval
    return boundary if verify.start < boundary else None


def _settle_lazy_verify(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    position: int | None,
    boundary: int | None,
) -> None:
    """Promote the planned slot only when the accepted run crossed a boundary."""
    keep = req.kv.mamba_next_track_idx
    if boundary is None or position is None:
        return
    if position < 0:
        if tree_cache.window_slots():
            _storage(batch).advance(req, tracking=TrackingAdvance(boundary=None))
        return
    # An overlapping confirmation may have promoted this slot already.
    _storage(batch).advance(
        req,
        tracking=TrackingAdvance(
            boundary=boundary,
            last_position=position,
            next_position=position,
            release_positions=(keep,) if position != keep else (),
        ),
    )


def settle_mixed_decode(
    tree_cache: BasePrefixCache, req: Req, batch: ScheduleBatch, i: int
) -> None:
    """A mixed tail writes no checkpoint. Stop pinning its old window at a crossing."""
    if (
        req.kv.mamba_ping_pong_track_buffer is None
        or req.kv.mamba_last_track_seqlen is None
        or not get_exec().mamba.enable_mamba_decode_tracking
        or not tree_cache.window_slots()
    ):
        return
    end = batch.prefix_lens[i] + batch.extend_lens[i]
    if end % mamba_track_grid(tree_cache.page_size) == 0:
        _storage(batch).advance(req, tracking=TrackingAdvance(boundary=None))
