"""Plan decode checkpoint writes and settle them against the launched rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.mem_cache.allocation import alloc_tracking_slots
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.kv.track_slots import resolve_request_track_slots
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    get_exec,
    mamba_track_grid,
    max_speculative_num_draft_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class DecodeBoundaries(msgspec.Struct, frozen=True):
    """Only ordinary decode knows the write mask before the result arrives."""

    mask: tuple[bool, ...]
    steps: tuple[int, ...]
    lazy: bool


class DecodeTracking(msgspec.Struct, frozen=True):
    """Logical destinations of one launch, shared by its result copy.

    A verify only has positions (-1 means no slot). Its actual crossings
    depend on how many tokens the request accepts.
    """

    positions: tuple[int, ...]
    boundaries: DecodeBoundaries | None = None


def _storage(batch: ScheduleBatch):
    return kv_storage_of(batch.req_to_token_pool, batch.token_to_kv_pool_allocator)


def _max_decode_span(batch: ScheduleBatch, interval: int) -> int:
    if batch.spec_algorithm.is_none():
        return 1
    # With no declared bound, every verify can reach the next checkpoint.
    width = max_speculative_num_draft_tokens()
    if width is None:
        return interval
    # UNO also commits a root before the verify window.
    return width + int(batch.spec_algorithm.is_uno())


def decode_tracking_needs_sync(batch: ScheduleBatch) -> bool:
    """Settle before another launch if both steps could write a checkpoint.

    The keep slot and one pending write occupy both positions. Two launches
    spanning at most one interval cannot cross twice. Use only rank-invariant
    bounds so idle and busy attention ranks make the same decision.
    """
    if not get_exec().mamba.enable_mamba_decode_tracking:
        return False
    interval = mamba_track_grid(batch.tree_cache.page_size)
    return 2 * _max_decode_span(batch, interval) > interval


def prepare_decode_tracking(batch: ScheduleBatch) -> None:
    """Bind this decode's device writes and freeze the host evidence for completion."""
    config = get_exec().mamba
    if not config.enable_mamba_decode_tracking:
        # An intact prefill batch can still point at its prompt checkpoint.
        batch.decode_tracking = None
        batch.mamba_track_mask = None
        batch.mamba_track_indices = None
        batch.mamba_track_seqlens = None
        return

    interval = mamba_track_grid(batch.tree_cache.page_size)
    remainders = batch.seq_lens_cpu % interval
    mask = remainders == 0
    if batch.has_bidir_reqs:
        for i, req in enumerate(batch.reqs):
            if req.bidir_prefix_len >= 0:
                mask[i] = False

    lazy = config.enable_mamba_extra_buffer_lazy
    if batch.reqs:
        if lazy:
            mask = _reserve_boundary_slots(batch, mask)
        slots = resolve_request_track_slots(
            batch.req_to_token_pool, batch.req_pool_indices, batch.reqs
        )
        positions = tuple(slots.positions)
        batch.mamba_track_indices = slots.indices
    else:
        positions = ()
        batch.mamba_track_indices = torch.empty(
            (0,), dtype=torch.int64, device=batch.device
        )

    batch.decode_tracking = DecodeTracking(
        positions,
        DecodeBoundaries(
            mask=tuple(mask.tolist()),
            steps=tuple(req.decode_batch_idx for req in batch.reqs),
            lazy=lazy,
        ),
    )
    batch.mamba_track_mask = mask.pin_memory().to(
        device=batch.device, non_blocking=True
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
    """Give each request at a track boundary a second ping-pong slot, so the
    forward writes the new snapshot there and never into the keep slot;
    _settle_lazy_boundary frees the old one after the step.

    A request that gets no slot even after eviction has its bit cleared in
    the returned track mask: nothing is written, and the keep slot keeps the
    checkpoint at mamba_last_track_seqlen.
    """
    rows = []
    for i, (req, at_boundary) in enumerate(zip(batch.reqs, track_mask_cpu.tolist())):
        assert req.kv.mamba_ping_pong_track_buffer is not None
        other_idx = 1 - req.kv.mamba_next_track_idx
        if at_boundary and req.kv.mamba_ping_pong_empty[other_idx]:
            rows.append((i, req, other_idx))
        elif at_boundary:
            # A held other slot means the previous boundary's
            # post-processing (which frees it) has not run yet under overlap.
            track_mask_cpu[i] = False
    took = _alloc_tracking_slots(batch, [(req, pos) for _, req, pos in rows])
    storage = _storage(batch)
    for (i, req, other_idx), ok in zip(rows, took):
        if ok:
            storage.advance(req, tracking=TrackingAdvance(next_position=other_idx))
        else:
            track_mask_cpu[i] = False
    return track_mask_cpu


def prepare_mixed_tracking(prefill: ScheduleBatch, running: ScheduleBatch) -> None:
    """Keep the prefill rows' checkpoint destinations and append an untracked tail."""
    prefill.decode_tracking = None
    if prefill.mamba_track_indices is None:
        return
    _cancel_boundary_slots(running)
    count = running.batch_size()
    # Slot zero absorbs writes for rows without a checkpoint.
    indices = prefill.mamba_track_indices
    untracked = torch.zeros(count, dtype=torch.int64, device=indices.device)
    prefill.mamba_track_indices = torch.cat([indices, untracked])
    prefill.mamba_track_mask = torch.cat(
        [prefill.mamba_track_mask, torch.zeros_like(untracked, dtype=torch.bool)]
    )
    prefill.mamba_track_seqlens = torch.cat(
        [prefill.mamba_track_seqlens, torch.full_like(untracked, -1)]
    )
    prefill.mamba_prefill_track_mask_cpu = (
        prefill.mamba_prefill_track_mask_cpu + [False] * count
    )
    prefill.mamba_track_seqlens_cpu = prefill.mamba_track_seqlens_cpu + [-1] * count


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


def prepare_verify_tracking(batch: ScheduleBatch) -> None:
    """Bind logical positions before forward isolation snapshots the batch."""
    config = get_exec().mamba
    if (
        not config.enable_mamba_extra_buffer
        or not batch.token_to_kv_pool_allocator.state.tracks_decode_state
    ):
        return
    if config.enable_mamba_extra_buffer_lazy:
        interval = mamba_track_grid(batch.tree_cache.page_size)
        batch.decode_tracking = plan_verify_tracking(
            batch, interval, _max_decode_span(batch, interval)
        )
        return

    positions = []
    for req in batch.reqs:
        position = req.kv.mamba_next_track_idx
        if position is None or (batch.has_bidir_reqs and req.bidir_prefix_len >= 0):
            position = -1
        positions.append(position)
    batch.decode_tracking = DecodeTracking(tuple(positions))


def plan_verify_tracking(
    batch: ScheduleBatch, mamba_track_interval: int, max_draft_tokens: int
) -> DecodeTracking:
    """Spec counterpart of _reserve_boundary_slots.

    The accept length is unknown here, so a request whose next boundary is
    reachable gets a pending slot without moving mamba_next_track_idx; the
    verify writes it only on a real crossing, and _settle_lazy_verify
    promotes it. The per-request positions are stored on the batch, which
    the result queue copies.
    """
    track_positions: list[int] = []
    rows = []
    for i, req in enumerate(batch.reqs):
        assert req.kv.mamba_ping_pong_track_buffer is not None
        if req.bidir_prefix_len >= 0:
            # No slot (-1): a verify must not overwrite the state-block checkpoint.
            track_positions.append(-1)
            continue
        if not verify_can_cross_boundary(req, mamba_track_interval, max_draft_tokens):
            # No crossing reachable: the scatter mask stays -1, the
            # position is never written.
            track_positions.append(req.kv.mamba_next_track_idx)
            continue
        other_idx = 1 - req.kv.mamba_next_track_idx
        if req.kv.mamba_ping_pong_empty[other_idx]:
            rows.append((i, req, other_idx))
        track_positions.append(other_idx)
    took = _alloc_tracking_slots(batch, [(req, pos) for _, req, pos in rows])
    # On failure the crossing's snapshot has no slot (-1), so the keep slot
    # still holds the checkpoint at mamba_last_track_seqlen.
    for (i, _, _), ok in zip(rows, took):
        if not ok:
            track_positions[i] = -1
    return DecodeTracking(tuple(track_positions))


def verify_can_cross_boundary(
    req, mamba_track_interval: int, max_draft_tokens: int
) -> bool:
    """Whether a track-interval crossing is reachable by an in-flight verify.

    kv_committed_len lags device seq_lens by up to one verify under overlap;
    the 2x window absorbs it.
    """
    seq_len = req.kv.kv_committed_len
    window = 2 * max_draft_tokens
    return seq_len // mamba_track_interval != (seq_len + window) // mamba_track_interval


def set_mamba_track_indices_from_reqs(
    batch: ScheduleBatch, track_positions: list[int] | tuple[int, ...] | None = None
) -> None:
    """Bind the verify destinations to device slots without changing ownership."""
    slots = resolve_request_track_slots(
        batch.req_to_token_pool, batch.req_pool_indices, batch.reqs, track_positions
    )
    batch.mamba_track_indices = slots.indices


def settle_decode_tracking(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    result: GenerationBatchResult,
    i: int,
) -> None:
    """Settle one row after its accepted tokens and finish state are known."""
    plan = batch.decode_tracking
    if plan is not None and plan.boundaries is not None:
        _settle_decode_row(tree_cache, req, batch, plan, i)
    elif _tracks_state(req, batch) and not batch.spec_algorithm.is_none():
        position = plan.positions[i] if plan is not None else None
        boundary = _verify_boundary(
            req, result, i, mamba_track_grid(tree_cache.page_size)
        )
        if get_exec().mamba.enable_mamba_extra_buffer_lazy:
            _settle_lazy_verify(tree_cache, req, batch, position, boundary)
        elif boundary is not None and position is not None and position >= 0:
            _publish_checkpoint(req, batch, position=position, boundary=boundary)


def _publish_checkpoint(
    req: Req, batch: ScheduleBatch, *, position: int, boundary: int
) -> None:
    """Choose the next writer from the position this launch actually wrote."""
    _storage(batch).advance(
        req,
        tracking=TrackingAdvance(
            boundary=boundary,
            last_position=position,
            preserve_previous=True,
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
        and not get_exec().mamba.disable_mamba_decode_tracking
    )


def _settle_decode_row(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    plan: DecodeTracking,
    i: int,
) -> None:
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


def _verify_boundary(
    req: Req, result: GenerationBatchResult, i: int, interval: int
) -> int | None:
    """Find the last boundary in the accepted part of this verify."""
    if result.num_correct_drafts_per_req_cpu is None:
        return None
    end = req.seqlen - 1
    if req.grammar is not None:
        # Grammar may truncate the run. UNO's root precedes the verify window.
        count = max(
            len(result.output_ids[i]) - (result.num_non_draft_tokens_per_req - 1), 0
        )
    else:
        count = result.num_correct_drafts_per_req_cpu[i] + 1
    boundary = end // interval * interval
    return boundary if end - count < boundary else None


def _settle_lazy_verify(
    tree_cache: BasePrefixCache,
    req: Req,
    batch: ScheduleBatch,
    position: int | None,
    boundary: int | None,
) -> None:
    """Promote the planned slot only when the accepted run crossed a boundary."""
    keep = req.kv.mamba_next_track_idx
    if req.finished():
        # Donate only if this verify could not have overwritten the keep slot.
        if position is None or (boundary is not None and position == keep):
            req.mamba_lazy_checkpoint = False
        return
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
        or get_exec().mamba.disable_mamba_decode_tracking
        or not tree_cache.window_slots()
    ):
        return
    end = batch.prefix_lens[i] + batch.extend_lens[i]
    if end % mamba_track_grid(tree_cache.page_size) == 0:
        _storage(batch).advance(req, tracking=TrackingAdvance(boundary=None))


def can_donate_checkpoint(req: Req) -> bool:
    return (
        not get_exec().mamba.enable_mamba_extra_buffer_lazy or req.mamba_lazy_checkpoint
    )


def can_publish_finished_state(
    tree_cache: BasePrefixCache, req: Req, result: GenerationBatchResult, i: int
) -> bool:
    if (
        result.num_correct_drafts_per_req_cpu is None
        or req.kv.mamba_ping_pong_track_buffer is not None
        or not tree_cache.supports_mamba()
        or tree_cache.request_mamba_only
    ):
        return True

    # no_buffer donates the live state, which cannot be shortened with the key.
    if req.owned_kv_len() != req.kv.kv_committed_len:
        return False

    if req.grammar is None:
        return True

    num_verified = (
        result.num_correct_drafts_per_req_cpu[i] + result.num_non_draft_tokens_per_req
    )
    return len(result.output_ids[i]) == num_verified
