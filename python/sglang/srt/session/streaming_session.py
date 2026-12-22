from __future__ import annotations

import logging
import math
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

import msgspec

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    MatchResult,
    TreeLock,
)
from sglang.srt.mem_cache.common import (
    drop_inflight_sampled_tail,
    trims_inflight_sampled_tail,
)
from sglang.srt.mem_cache.kv.advance import tracking_up_to
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.state_storage import ResumePoint
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_context, get_disagg, get_spec
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import DocReuse


logger = logging.getLogger(__name__)


class _VirtualNode:
    """Lock target for session-owned KV; locking it is a no-op."""

    pass


@dataclass
class SessionSlot:
    """A streaming session's KV record and the tree lock on its prefix. The
    session owns both from its first turn's row allocation until it closes or
    a turn aborts; every turn runs on the record as a borrower."""

    virtual_node: _VirtualNode = field(default_factory=_VirtualNode)

    # An accepted continuation or a preallocated transfer owns the row
    # until the turn parks it again.
    in_use: bool = False
    kv: ReqKvInfo = field(default_factory=ReqKvInfo)

    # Tree lock on the session's tree-owned prefix.
    lock: Optional[TreeLock] = None
    # Until the first turn finishes or is retracted, its checkpoints publish
    # the prompt into the tree and move the lock onto the deepest published node.
    publishes_prompt: bool = False
    tree_namespace: Optional[tuple] = None
    # Captured before trimming the row. KV truncation cannot rewind a state.
    working_depth: Optional[int] = None
    # A parked recurrent row promises this depth until acceptance. The
    # source still has to prove it, even if the new key reaches this far.
    retained_depth: Optional[int] = None
    # Set only by admission and consumed at the first row handoff.
    pending_copy: Optional[int] = None


class SessionOffer(msgspec.Struct, kw_only=True):
    """A candidate's view of a parked row, valid only inside a prefill scan."""

    session: StreamingSession
    req: Req
    slot: SessionSlot
    original: ReqKvInfo
    projected: ReqKvInfo
    point: ResumePoint | None
    shares_history: bool
    retained_state: bool = False
    load: KVDemand | None = None

    @property
    def can_price_return(self) -> bool:
        """An unknown transfer must fit alongside the entire parked record."""
        return self.load is not None or not self.req.needs_host_load_back()

    def valid(self) -> bool:
        if (
            self.session.find_parked_slot(self.req) is not self.slot
            or self.slot.kv is not self.original
            or self.req.kv is not self.projected
        ):
            return False
        if self.point is None:
            return self.req.last_node is not self.slot.virtual_node
        return (
            self.req.last_node is self.slot.virtual_node
            and self.req.prefix_len == self.point.depth
            and self.session.resume_point(self.slot, self.req, self.point.depth)
            == self.point
        )

    def returned_tokens(self, page: int, window: str | None = None) -> int:
        """Exclusive whole pages this cut returns, excluding each window's hole."""
        kv = self.original
        if not self.can_price_return or kv.restore_done_event is not None:
            return 0
        keep = self.point.depth if self.point is not None else kv.cache_protected_len
        start = ceil_align(max(keep, kv.cache_protected_len), page)
        end = ceil_align(kv.kv_allocated_len, page)
        dead = 0
        if window is not None:
            lo = max(start, kv.window_dead_lo(page))
            hi = min(end, kv.get_evicted_seqlen(window))
            dead = max(0, ceil_align(hi, page) - lo)
        private = max(0, end - start - dead)
        if (
            self.point is not None
            or not kv.cache_protected_len
            or self.slot.lock is None
        ):
            return private
        # A rebuild also gives up the old tree path. Count only nodes that
        # the pinned replacement and every other reader leave unprotected.
        return private + self.session.cache.evictable_on_unlock(self.slot.lock, window)

    def accept(self) -> None:
        if not self.valid():
            raise RuntimeError("Streaming match changed during admission")
        slot, req = self.slot, self.req
        if self.point is None:
            # The fresh tree match replaces the row. Its destination slots
            # can be retained even when their previous contents cannot.
            if self.retained_state:
                slot.kv.mamba_pool_idx = None
                slot.kv.mamba_ping_pong_track_buffer = None
                slot.kv.mamba_ping_pong_empty = None
            self.session.release_session(req.session.session_id)
            return
        depth = self.point.depth
        self.session._free_kv_aligned(
            self.original, depth, self.original.kv_allocated_len
        )
        slot.kv = self.projected
        slot.in_use = True
        slot.pending_copy = self.point.position
        slot.retained_depth = None
        slot.working_depth = None
        if slot.kv.mamba_ping_pong_track_buffer is not None:
            self.session._storage().advance(
                req,
                tracking=tracking_up_to(
                    self.session.cache.req_to_token_pool, slot.kv, depth
                ),
            )


def is_virtual_node(node: Any) -> bool:
    """A slot's stand-in node: locking it is a no-op."""
    return isinstance(node, _VirtualNode)


def tree_namespace(req: Req) -> tuple:
    """What a request's radix keys are scoped by besides their tokens, read off
    `RadixKey.from_req` so it follows the keys the tree stores."""
    key = RadixKey.from_req(req, array("q"))
    return (key.extra_key, key.cache_salt, key.media_identity)


def _is_streaming(req: Optional[Req]) -> bool:
    return req is not None and req.session is not None and req.session.streaming


class StreamingSession:
    """Streaming-session KV records, owned by ``UnifiedRadixCache``.

    A session takes its first turn's record and tree lock at row allocation
    (``take``); every turn then borrows them. The cache calls the ``try_*``
    entries first; each runs the session body when it applies and tells the
    cache whether to run its own path.
    """

    # Set by UnifiedRadixCache.enable_uocr_doc_reuse for Unlimited-OCR v2.
    uocr_doc_reuse: Optional[DocReuse] = None

    def __init__(self, cache: UnifiedRadixCache):
        self.cache = cache
        self.slots: Dict[str, SessionSlot] = {}

    def any_holding_kv(self) -> bool:
        return any(s.kv.holds_kv for s in self.slots.values())

    # -- Try-handle entries (see class docstring) --

    def find_active_slot(self, req: Optional[Req]) -> Optional[SessionSlot]:
        """A pre-aborted request leaves the previous turn's record untouched."""
        if not _is_streaming(req) or req.to_finish is not None:
            return None
        slot = self.slots.get(req.session.session_id)
        if slot is not None and not slot.kv.holds_kv:
            if slot.retained_depth is not None:
                raise RuntimeError(
                    f"Streaming prefix at depth {slot.retained_depth} lost its KV row"
                )
            return None
        return slot

    def find_parked_slot(self, req: Optional[Req]) -> Optional[SessionSlot]:
        """Only a parked row can supply a prefix or be replaced at admission."""
        slot = self.find_active_slot(req)
        return slot if slot is not None and not slot.in_use else None

    def will_lend_record(self, req: Optional[Req]) -> bool:
        return self.find_active_slot(req) is not None

    def validate_eviction_resume(self, req: Req) -> None:
        """Reject an impossible continuation at input validation, before scheduling."""
        slot = self.find_active_slot(req)
        if slot is None:
            if req.session.eviction_state.physical_tokens:
                raise ValueError(
                    f"Attention eviction lost its retained state at depth "
                    f"{req.eviction_request.previous_committed_len}. Close this session."
                )
            return
        self.resume_point(slot, req, len(req.origin_input_ids) - 1)

    def resume_point(
        self, slot: SessionSlot, req: Req, key_limit: int
    ) -> Optional[ResumePoint]:
        """Choose the deepest readable prefix without changing the parked row."""
        kv = slot.kv
        end = min(kv.kv_committed_len, kv.kv_allocated_len, key_limit)
        page = self.cache.page_size
        alignment = math.lcm(req.prefix_match_alignment, page if is_npu() else 1)
        if req.eviction_request is not None:
            # Eviction carries the state of the consumed history across a
            # shorter KV tail, including a deliberately empty tail.
            expected = req.eviction_request.previous_committed_len
            if end != kv.kv_committed_len or end != expected or end % alignment:
                raise ValueError(
                    f"Attention eviction cannot rewind its KV prefix at depth {expected}."
                )
            if (
                not kv.holds_mamba
                or kv.mamba_needs_clear
                or kv.mamba_cow_src_index is not None
                or kv.restore_done_event is not None
            ):
                raise ValueError(
                    f"Attention eviction lost its recurrent state at depth {expected}."
                )
            if not self.cache.session_windows_cover(kv, slot.lock, end):
                raise ValueError(
                    f"Attention eviction lost window coverage at depth {expected}."
                )
            return ResumePoint(end)

        point = self._readable_prefix(slot, end, alignment)
        retained = slot.retained_depth
        if (
            retained is not None
            and retained <= key_limit
            and retained % alignment == 0
            and (point is None or point.depth < retained)
        ):
            if end < retained or kv.cache_protected_len > retained:
                missing = "KV coverage"
            elif kv.cache_protected_len and slot.lock is None:
                missing = "tree lock"
            elif not self.cache.session_windows_cover(kv, slot.lock, retained):
                missing = "window coverage"
            else:
                missing = "readable recurrent state"
            raise RuntimeError(f"Streaming prefix at depth {retained} lost {missing}")
        return point

    def _readable_prefix(
        self, slot: SessionSlot, end: int, alignment: int
    ) -> Optional[ResumePoint]:
        kv = slot.kv
        page = self.cache.page_size
        if kv.restore_done_event is not None or (
            kv.cache_protected_len and slot.lock is None
        ):
            return None

        def covered(depth: int) -> bool:
            # Below an eviction cursor the partial page would be freed twice.
            return (
                max(1, kv.cache_protected_len) <= depth <= end
                and depth % alignment == 0
                and (depth >= kv.max_evicted_seqlen or depth % page == 0)
                and self.cache.session_windows_cover(kv, slot.lock, depth)
            )

        if not kv.holds_mamba:
            if self.cache.supports_mamba():
                return None
            depth = end // alignment * alignment
            if depth < kv.max_evicted_seqlen:
                alignment = math.lcm(alignment, page)
                depth = end // alignment * alignment
            return ResumePoint(depth) if covered(depth) else None

        state = self.cache.token_to_kv_pool_allocator.state
        sources = state.resume_points(
            self.cache.req_to_token_pool, kv, slot.working_depth
        )
        # max keeps the first equal key, so a working state beats a copy.
        return max(
            (s for s in sources if covered(s.depth)),
            key=lambda s: s.depth,
            default=None,
        )

    def try_match_prefix(self, params: MatchPrefixParams) -> Optional[MatchResult]:
        """Returns a MatchResult iff the request hits an active session slot;
        otherwise None (caller falls back to its raw match)."""
        if self.uocr_doc_reuse is not None:
            reuse = self.uocr_doc_reuse.try_match_prefix(params)
            if reuse is not None:
                return reuse
        slot = self.find_parked_slot(params.req)
        if slot is None:
            return None

        req = params.req

        point = self.resume_point(slot, req, len(params.key))
        if point is None:
            return None
        return MatchResult(
            device_prefix_len=point.depth,
            last_device_node=slot.virtual_node,
            last_host_node=slot.virtual_node,
            best_match_node=slot.virtual_node,
            cache_protected_len=slot.kv.cache_protected_len,
        )

    def offer(self, req: Req, slot: SessionSlot) -> SessionOffer:
        """Price the final match, after any forced miss, without editing the slot."""
        original = slot.kv
        point = None
        retain = False
        load = None
        if req.last_node is slot.virtual_node:
            point = self.resume_point(slot, req, req.prefix_len)
            if point is None or point.depth != req.prefix_len:
                raise RuntimeError("The proposed streaming prefix lost its source")
            projected = original.for_admission()
            projected.truncate(point.depth)
        else:
            if req.eviction_request is not None:
                raise ValueError("Cannot discard a non-replayable streaming prefix")
            projected = req.kv
            # A local restore writes the supplied working slot only on
            # success. Account for its other destinations independently.
            transfer = req.needs_host_load_back()
            if transfer and original.restore_done_event is None:
                load = self.cache.replacement_load(req)
            retain = (
                original.holds_mamba
                and not projected.holds_mamba
                and original.restore_done_event is None
                and (not transfer or load is not None)
            )
            if retain:
                projected.mamba_pool_idx = original.mamba_pool_idx
                projected.mamba_needs_clear = projected.mamba_cow_src_index is None
                projected.mamba_ping_pong_track_buffer = (
                    original.mamba_ping_pong_track_buffer
                )
                projected.mamba_ping_pong_empty = original.mamba_ping_pong_empty
                projected.mamba_next_track_idx = original.mamba_next_track_idx
        offer = SessionOffer(
            session=self,
            req=req,
            slot=slot,
            original=original,
            projected=projected,
            point=point,
            shares_history=req.shares_history,
            retained_state=retain,
            load=load,
        )
        # No second tree namespace may publish these private pages.
        req.shares_history = (
            req.shares_history and tree_namespace(req) == slot.tree_namespace
        )
        req.kv = projected
        return offer

    def try_cache_finished_req(self, req: Req) -> bool:
        """Park a successful turn. Return a failed or yielded loan for release."""
        if (
            self.uocr_doc_reuse is not None
            and self.uocr_doc_reuse.on_cache_finished_req(req)
        ):
            return True
        if not _is_streaming(req):
            return False

        from sglang.srt.managers.req_types import FINISH_ABORT

        slot = self.borrowed_slot(req)
        if slot is None:
            # An invalid append may have run its one-token abort stub.
            assert (
                isinstance(req.finished_reason, FINISH_ABORT)
                or req.to_finish is not None
            )
            return False
        if req.finished_reason is None or isinstance(req.finished_reason, FINISH_ABORT):
            # Retraction returns private pages and the lock like an abort, but
            # keeps the logical turn and any backup on the request for retry.
            del self.slots[req.session.session_id]
            req.lock, slot.lock = slot.lock, None
            return False

        finished_len = (
            req.finished_len if req.finished_len is not None else len(req.output_ids)
        )
        target = len(req.origin_input_ids) + finished_len
        if req.eviction_request is not None:
            if req.kv.kv_committed_len > target:
                raise RuntimeError(
                    "Recurrent state consumed tokens beyond the completed request."
                )
            req.eviction_request.validate_input(
                req.origin_input_ids, req.multimodal_inputs
            )
        kv_end = None
        if trims_inflight_sampled_tail(self.cache):
            # As release_kv_cache: the next turn prefills the stop token.
            kv_end = drop_inflight_sampled_tail(req, req.kv.kv_committed_len)
        # Ordinary decode commits its working depth at launch, including
        # overlap. A verify may consume drafts beyond the visible stop.
        slot.working_depth = (
            req.kv.kv_committed_len
            if req.kv.holds_mamba
            and req.eviction_request is None
            and get_spec().speculative_algorithm is None
            and (
                req.decode_batch_idx == 0
                or self.cache.token_to_kv_pool_allocator.state.can_resume_after_decode
            )
            else None
        )
        self._trim_overshoot(req, finished_len, kv_end=kv_end)

        slot.publishes_prompt = False
        # Use the finished length, not the req clock (it lags an in-flight verify
        # by ~1 under overlap); clamp so committed <= allocated.
        # Under DFLASH verify, the final bonus token was sampled without being
        # forwarded into KV or recurrent state, so commit target - 1.
        commit_target = target - int(
            req.eviction_request is not None and req.spec_verify_ct > 0
        )
        slot.kv.commit_finished(commit_target)
        if (
            req.eviction_request is None
            and slot.kv.mamba_ping_pong_track_buffer is not None
        ):
            # A named depth beyond the stop cannot survive as this turn's
            # checkpoint. The other position may still precede the stop.
            if (slot.kv.mamba_last_track_seqlen or 0) > slot.kv.kv_committed_len:
                self._storage().advance(
                    req,
                    tracking=tracking_up_to(
                        self.cache.req_to_token_pool, slot.kv, slot.kv.kv_committed_len
                    ),
                )
        if req.eviction_request is not None:
            retained_len, did_evict = req.session.eviction_state.finish(
                req.eviction_request,
                input_ids=req.origin_input_ids,
                output_ids=req.output_ids,
                consumed_len=slot.kv.kv_committed_len,
            )
            self._free_tail(slot.kv, retained_len)
            if did_evict:
                self._trim_evicted_media(req, retained_len)

        req.detach_kv()
        req.swa_branching_seqlen = None
        # A PD receiver binds fresh transfer destinations before it gets a
        # batch. Only the sender can resume a private prefill checkpoint.
        receiver = (
            get_context().is_config_namespace_published("disagg")
            and get_disagg().disaggregation_mode == "decode"
        )
        if receiver:
            self.release_session(req.session.session_id)
            return True
        # No later key can restore a missing state. Keeping this row would
        # pin its tree prefix against the very replay that needs those pages.
        if req.eviction_request is None and slot.kv.holds_mamba:
            point = self.resume_point(slot, req, slot.kv.kv_committed_len)
            if point is None:
                self.release_session(req.session.session_id)
                return True
            slot.retained_depth = point.depth
        self._storage().park_row(slot)
        slot.in_use = False
        return True

    def checkpoints_into_tree(self, req: Req) -> bool:
        """Whether a checkpoint of ``req`` inserts into the tree: always outside
        a streaming turn, and in a turn only while its slot publishes the first
        prompt (`try_checkpoint`) or the turn shares its history. Reads only;
        callers may ask ahead."""
        slot = self.borrowed_slot(req)
        return slot is None or slot.publishes_prompt or req.shares_history

    def try_checkpoint(self, req: Req, *, up_to: int, **kwargs) -> bool:
        # A turn publishes nothing of its own, except the first prompt: the slot
        # publishes it for other requests to share, and its lock follows the insert.
        slot = self.borrowed_slot(req)
        if slot is None:
            return False
        if self.checkpoints_into_tree(req):
            req.lock, slot.lock = slot.lock, None
            self.cache.checkpoint_into_tree(req, up_to=up_to, **kwargs)
            self._lock_to_slot(req, slot)
        return True

    # -- Record ownership --

    def take(self, req: Req) -> None:
        """A streaming turn's row allocation: the first turn's record and tree
        lock move to a new slot it borrows; a later turn unparks its slot's row."""
        if not _is_streaming(req) or req.to_finish is not None:
            return
        slot = self.borrowed_slot(req)
        if slot is not None:
            self._storage().unpark_row(slot)
            slot.in_use = True
            if slot.pending_copy is not None:
                req.kv.mamba_cow_src_index = (
                    req.kv.mamba_ping_pong_track_buffer[slot.pending_copy]
                    .unsqueeze(0)
                    .clone()
                )
                slot.pending_copy = None
            return
        session_id = req.session.session_id
        assert session_id not in self.slots, f"{session_id=} already has a slot"
        history = req.session.history_namespace
        namespace = tree_namespace(req)
        if history is not None and namespace != history:
            req.shares_history = False
            namespace = None
        # Reallocating a lost row never grants a later turn permission to
        # publish private history. A first-turn replay can include output too.
        slot = SessionSlot(
            kv=req.kv,
            in_use=True,
            publishes_prompt=(
                history is None and req.eviction_request is None and not req.output_ids
            ),
            tree_namespace=namespace,
        )
        if req.eviction_request is not None and req.kv.cache_protected_len != 0:
            raise RuntimeError(
                "An attention-eviction session must own its entire KV prefix."
            )
        self._lock_to_slot(req, slot)
        self.slots[session_id] = slot

    def borrowed_slot(self, req: Req) -> Optional[SessionSlot]:
        """The slot whose record the request runs on, if any."""
        if not _is_streaming(req):
            return None
        slot = self.slots.get(req.session.session_id)
        return slot if slot is not None and slot.kv is req.kv else None

    # -- Session lifecycle --

    def release_session(self, session_id: str) -> None:
        slot = self.slots.pop(session_id, None)
        if slot is None:
            return
        protected_len = slot.kv.cache_protected_len
        tokens_freed = (
            max(0, slot.kv.kv_allocated_len - protected_len) if slot.kv.holds_kv else 0
        )
        logger.info(
            "Session KV released: %s (%d tokens freed)", session_id, tokens_freed
        )

        self.cache.unlock(slot.lock)

        if slot.kv.holds_kv:
            self.cache.free_kv_row(slot.kv, [(protected_len, slot.kv.kv_allocated_len)])
            kv_storage_of(
                self.cache.req_to_token_pool, self.cache.token_to_kv_pool_allocator
            ).release_row(slot)

        self._free_slot_mamba(slot)

    def _free_slot_mamba(self, slot: SessionSlot) -> None:
        """Return a session slot's mamba pool state to the allocator."""
        mamba_allocator = self.cache.token_to_kv_pool_allocator.state_slots
        if mamba_allocator is None:
            return
        if slot.kv.holds_mamba:
            mamba_allocator.free(slot.kv.mamba_pool_idx.unsqueeze(0))
            slot.kv.mamba_pool_idx = None
        if slot.kv.mamba_ping_pong_track_buffer is not None:
            buffer = slot.kv.mamba_ping_pong_track_buffer
            for position, empty in enumerate(slot.kv.mamba_ping_pong_empty):
                if not empty:
                    mamba_allocator.free(buffer[position : position + 1])
            slot.kv.mamba_ping_pong_track_buffer = None
            slot.kv.mamba_ping_pong_empty = None

    # -- Internal helpers (streaming body bits) --

    @staticmethod
    def _trim_evicted_media(req: Req, retained_len: int) -> None:
        """Drop media payloads whose entire token span was evicted."""
        mm = req.multimodal_inputs
        if mm is None:
            return
        kept = []
        for item in mm.mm_items:
            if item.offsets and all(end < retained_len for _, end in item.offsets):
                kept.append(item)
            else:
                item.release_transport_proxies()
                item.feature = None
        mm.mm_items = kept
        mm.mrope_positions = None
        mm.mrope_position_delta = None
        mm.mrope_position_delta_repeated_cache = None
        mm.mrope_position_delta_device_cache = None
        if not kept:
            req.multimodal_inputs = None
        # recompute token counts from retained media on the next turn
        req.mm_token_counts_ready = False

    def _storage(self):
        return kv_storage_of(
            self.cache.req_to_token_pool, self.cache.token_to_kv_pool_allocator
        )

    def _lock_to_slot(self, req: Req, slot: SessionSlot) -> None:
        slot.lock, req.lock = req.lock, None
        req.last_node = slot.virtual_node

    def _free_tail(self, kv: ReqKvInfo, prefix_len: int) -> None:
        """Free [prefix_len, allocated) before alloc_for_extend overwrites it:
        spec decoding or a retract retry leaves stale indices there."""
        self._free_kv_aligned(kv, prefix_len, kv.kv_allocated_len)
        kv.truncate(prefix_len)

    def _trim_overshoot(
        self, req: Req, finished_len: int, kv_end: Optional[int] = None
    ) -> None:
        """Spec v2 can commit past max_new_tokens; the next turn's input is
        output_ids[:finished_len], so release the KV past it, or past
        ``kv_end`` if that is earlier."""
        target = len(req.origin_input_ids) + finished_len
        if kv_end is not None:
            target = min(target, kv_end)
        if self.cache.page_size > 1 and req.kv.max_evicted_seqlen > target:
            # Same hazard as the match-path rewind: the cursor must stay
            # page-aligned; the partial page is re-prefilled next turn.
            target = (target // self.cache.page_size) * self.cache.page_size
        self._free_kv_aligned(req.kv, target, req.kv.kv_allocated_len)
        req.kv.truncate(target)
        req.output_ids = req.output_ids[:finished_len]

    def _free_kv_aligned(self, kv: ReqKvInfo, target: int, end: int) -> None:
        """Free [ceil_align(target), end): paged free returns whole pages, so
        the partial page stays until release_session."""
        start = target
        if self.cache.page_size > 1:
            start = ceil_align(start, self.cache.page_size)
        if end <= start:
            return
        self.cache.free_kv_row(kv, [(start, end)])
