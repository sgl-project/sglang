from __future__ import annotations

import logging
import math
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

import msgspec

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    MatchResult,
    TreeLock,
)
from sglang.srt.mem_cache.common import (
    drop_inflight_sampled_tail,
    trims_inflight_sampled_tail,
)
from sglang.srt.mem_cache.kv.advance import tracking_at_park, tracking_up_to
from sglang.srt.mem_cache.kv.state_storage import ResumePoint
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_spec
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


class ParkedPrefix(msgspec.Struct, frozen=True, eq=False):
    """Identity of one park. Trimming KV cannot rewind the working state."""

    working_depth: int | None = None


@dataclass
class SessionSlot:
    """The session outlives its KV row and prefix lock on abort or retraction."""

    virtual_node: _VirtualNode = field(default_factory=_VirtualNode)

    # KV pool state
    kv: ReqKvInfo = field(default_factory=ReqKvInfo)

    # Tree lock on the session's tree-owned prefix.
    lock: Optional[TreeLock] = None
    # Reallocating a row must not make later turns eligible to publish history.
    publishes_prompt: bool = False
    tree_namespace: Optional[tuple] = None
    # An active row, including a transfer destination, has no parked prefix.
    parked: Optional[ParkedPrefix] = None
    attention_eviction: bool = False
    prefix_alignment: int = 1

    def checkpoints_into_tree(self, req: Req) -> bool:
        return self.publishes_prompt or req.shares_history


class SessionCut(msgspec.Struct, frozen=True):
    """Last private match, independent of the reported prefix or a row loan."""

    parked: ParkedPrefix
    prefix_len: int

    def resolve(self, session: StreamingSession, req: Req) -> SessionSlot | None:
        slot = session.find_parked_slot(req)
        return slot if slot is not None and slot.parked is self.parked else None

    def returned_tokens(
        self, slot: SessionSlot, page: int, window: str | None = None
    ) -> int:
        """Whole private pages on the same parked row, excluding window holes."""
        if slot.parked is not self.parked:
            return 0
        kv = slot.kv
        start = ceil_align(self.prefix_len, page)
        end = ceil_align(kv.kv_allocated_len, page)
        if window is None:
            return max(0, end - start)
        lo = max(start, kv.window_dead_lo(page))
        hi = min(end, kv.get_evicted_seqlen(window))
        return max(0, end - start - max(0, ceil_align(hi, page) - lo))


class SessionMatch(msgspec.Struct, kw_only=True):
    """A private hit with a trial view of the row for one admission decision."""

    session: StreamingSession
    slot: SessionSlot
    cut: SessionCut
    req: Req
    previous: ReqKvInfo
    shares_history: bool
    trial: ReqKvInfo

    def validate(self) -> None:
        if (
            self.cut.resolve(self.session, self.req) is not self.slot
            or self.req.session_cut is not self.cut
            or (
                self.req.prefix_len != 0
                and (
                    self.req.last_node is not self.slot.virtual_node
                    or self.req.prefix_len != self.cut.prefix_len
                )
            )
            or self.req.kv is not self.trial
        ):
            raise RuntimeError("Streaming match changed during admission")

    def discard(self) -> None:
        self.req.kv = self.previous
        self.req.shares_history = self.shares_history

    def consume(self) -> None:
        self.validate()
        # The final reported prefix may be forced to zero after lending the
        # row. Only the private match determines which tail becomes free.
        old = self.slot.kv
        self.session._free_kv_aligned(old, self.cut.prefix_len, old.kv_allocated_len)
        self.slot.kv = self.trial
        self.session._cut_tracking(self.req, self.cut.prefix_len)
        self.slot.parked = None
        self.req.session_cut = None

    def checkpoints_into_tree(self) -> bool:
        return self.slot.checkpoints_into_tree(self.req)

    def returned_tokens(self, page: int, window: str | None = None) -> int:
        return self.cut.returned_tokens(self.slot, page, window)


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


def _notify_slot_released(session: Any) -> None:
    notify = getattr(session, "on_streaming_slot_released", None)
    if notify is not None:
        notify()


class StreamingSession:
    """Streaming-session KV records, owned by ``UnifiedRadixCache``.

    A turn can borrow a retained record or start a new one. The cache
    calls the ``try_*`` methods before its shared tree operations.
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
        if not _is_streaming(req) or isinstance(req.to_finish, FINISH_ABORT):
            return None
        slot = self.slots.get(req.session.session_id)
        return slot if slot is not None and slot.kv.holds_kv else None

    def find_parked_slot(self, req: Optional[Req]) -> Optional[SessionSlot]:
        """A row between turns, excluding live borrowers."""
        slot = self.find_active_slot(req)
        return slot if slot is not None and slot.parked is not None else None

    def will_lend_record(self, req: Optional[Req]) -> bool:
        return (
            self.find_parked_slot(req) is not None
            or self.borrowed_slot(req) is not None
        )

    def try_match_prefix(self, params: MatchPrefixParams) -> Optional[MatchResult]:
        """Probe, provisionally borrow or directly bind the matched row."""
        if self.uocr_doc_reuse is not None:
            reuse = self.uocr_doc_reuse.try_match_prefix(params)
            if reuse is not None:
                return reuse
        slot = self.find_active_slot(params.req)
        if slot is None:
            return None
        if slot.parked is None:
            # Only the decode owner can rematch a live transfer destination.
            if (
                params.is_probe
                or params.match_scope is not None
                or params.req.kv is not slot.kv
            ):
                return None
            # A live transfer cannot rewind to an earlier checkpoint.
            if len(params.key) < slot.kv.kv_committed_len:
                return None
            return MatchResult(
                device_prefix_len=slot.kv.kv_committed_len,
                last_device_node=slot.virtual_node,
                last_host_node=slot.virtual_node,
                best_match_node=slot.virtual_node,
                cache_protected_len=slot.kv.cache_protected_len,
            )
        point = self.resume_point(slot, params.req, len(params.key))
        if point is None:
            if not params.is_probe:
                self.release_session(params.req.session.session_id)
                _notify_slot_released(params.req.session)
            return None
        if point.depth < slot.kv.cache_protected_len:
            raise RuntimeError("Streaming prefix would release a protected page")
        req = params.req
        if params.is_probe or params.match_scope is not None:
            # Preemption needs the cut even after a rejected match returns the row.
            req.session_cut = SessionCut(slot.parked, point.depth)
        if not params.is_probe:
            if params.match_scope is None:
                # Direct decode preallocation precedes the row's take(). It
                # can retry with this same row until a transfer binds it.
                req.kv = slot.kv
                slot.parked = None
                self._cut_tracking(req, point.depth)
                self._free_tail(slot.kv, point.depth)
            else:
                trial = slot.kv.for_admission()
                trial.truncate(point.depth)
                params.match_scope.session_match = SessionMatch(
                    session=self,
                    slot=slot,
                    cut=req.session_cut,
                    req=req,
                    previous=req.kv,
                    shares_history=req.shares_history,
                    trial=trial,
                )
                req.kv = trial
            req.shares_history = (
                req.shares_history and tree_namespace(req) == slot.tree_namespace
            )
            if point.position is not None and params.cow_mamba:
                # Copy on the forward stream after admission.
                req.kv.mamba_cow_src_index = (
                    req.kv.mamba_ping_pong_track_buffer[point.position]
                    .unsqueeze(0)
                    .clone()
                )
        return MatchResult(
            device_prefix_len=point.depth,
            last_device_node=slot.virtual_node,
            last_host_node=slot.virtual_node,
            best_match_node=slot.virtual_node,
            cache_protected_len=slot.kv.cache_protected_len,
        )

    def validate_eviction_resume(self, req: Req) -> None:
        """Reject an impossible continuation at input validation, before scheduling."""
        slot = self.find_parked_slot(req)
        if slot is None:
            if req.session.eviction_state.physical_tokens:
                raise ValueError(
                    f"Attention eviction lost its retained state at depth "
                    f"{req.eviction_request.previous_committed_len}. Close this session."
                )
            return
        self.resume_point(slot, req, len(req.origin_input_ids) - 1)

    def _alignment(self, req: Req) -> int:
        page = self.cache.page_size if is_npu() else 1
        return math.lcm(req.prefix_match_alignment, page)

    def resume_point(
        self, slot: SessionSlot, req: Req, key_limit: int
    ) -> Optional[ResumePoint]:
        """Choose the deepest readable prefix without changing the parked row."""
        kv = slot.kv
        end = min(kv.kv_committed_len, kv.kv_allocated_len, key_limit)
        alignment = self._alignment(req)
        if req.eviction_request is not None:
            # Eviction keeps the full recurrent history even with an empty KV tail.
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

        return self._readable_prefix(slot, end, alignment, slot.parked.working_depth)

    def _readable_prefix(
        self, slot: SessionSlot, end: int, alignment: int, working_depth: int | None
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
        sources = state.resume_points(self.cache.req_to_token_pool, kv, working_depth)
        # max keeps the first equal key, so a working state beats a copy.
        return max(
            (s for s in sources if covered(s.depth)),
            key=lambda s: s.depth,
            default=None,
        )

    def try_cache_finished_req(self, req: Req) -> bool:
        """Park a successful turn. Return a failed or yielded loan for release."""
        if (
            self.uocr_doc_reuse is not None
            and self.uocr_doc_reuse.on_cache_finished_req(req)
        ):
            return True
        if not _is_streaming(req):
            return False

        slot = self.borrowed_slot(req)
        if slot is None:
            # An invalid append may have run its one-token abort stub.
            assert isinstance(req.finished_reason, FINISH_ABORT) or isinstance(
                req.to_finish, FINISH_ABORT
            )
            return False
        if req.finished_reason is None or isinstance(req.finished_reason, FINISH_ABORT):
            # Retraction returns private pages and the lock like an abort, but
            # keeps the logical turn and any backup on the request for retry.
            del self.slots[req.session.session_id]
            slot.parked = None
            req.lock, slot.lock = slot.lock, None
            if req.lock is not None:
                # The release looks up tree state at last_node: point it at the
                # locked node again instead of the slot's placeholder.
                req.last_node = req.lock.node
            _notify_slot_released(req.session)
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
        # Decode commits at launch. Verify may consume drafts past the stop.
        working_depth = (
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
        # The request clock can lag an overlapping verify. DFLASH also samples
        # a final bonus token that neither KV nor recurrent state has consumed.
        commit_target = target - int(
            req.eviction_request is not None and req.spec_verify_ct > 0
        )
        slot.kv.commit_finished(commit_target)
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
                if (
                    on_trim := getattr(req.session, "on_media_trimmed", None)
                ) is not None:
                    on_trim(req.multimodal_inputs)

        # No future key can reuse KV beyond the last readable state.
        if req.eviction_request is None and slot.kv.holds_mamba:
            point = self._readable_prefix(
                slot, slot.kv.kv_committed_len, self._alignment(req), working_depth
            )
            if point is None:
                req.detach_kv()
                req.swa_branching_seqlen = None
                self.release_session(req.session.session_id)
                _notify_slot_released(req.session)
                return True
            self._free_tail(slot.kv, point.depth)

        tracking = tracking_at_park(self.cache.req_to_token_pool, slot.kv)
        if tracking is not None:
            self._storage().advance(req, tracking=tracking)
        req.detach_kv()
        req.swa_branching_seqlen = None
        self._storage().park_row(slot)
        if slot.kv.holds_kv:
            slot.parked = ParkedPrefix(working_depth)

        return True

    def checkpoints_into_tree(self, req: Req) -> bool:
        """Whether a checkpoint of ``req`` inserts into the tree: always outside
        a streaming turn, and in a turn only while its slot publishes the first
        prompt (`try_checkpoint`) or the turn shares its history. Reads only;
        callers may ask ahead."""
        slot = self.borrowed_slot(req)
        return slot is None or slot.checkpoints_into_tree(req)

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
        """Unpark a borrowed row or give the session the newly allocated row and lock."""
        if not _is_streaming(req):
            return
        slot = self.borrowed_slot(req)
        if slot is not None:
            # An allocated loan stays active until retirement, even on abort.
            self._storage().unpark_row(slot)
            slot.parked = None
            return
        if isinstance(req.to_finish, FINISH_ABORT):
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
            publishes_prompt=(
                history is None and req.eviction_request is None and not req.output_ids
            ),
            tree_namespace=namespace,
            attention_eviction=(req.eviction_request is not None),
            prefix_alignment=getattr(req, "prefix_match_alignment", 1),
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
        slot.parked = None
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

    def reusable_prefix_len(self, session_id: str) -> int:
        slot = self.slots.get(session_id)
        if slot is None or not slot.kv.holds_kv or slot.parked is None:
            return 0
        return self._safe_committed_mm_prefix_len(slot)

    def _safe_committed_mm_prefix_len(self, slot: SessionSlot) -> int:
        """Lower bound on the prefix length the next turn is guaranteed to reuse
        from this parked slot without re-encoding historical media."""
        kv = slot.kv
        end = min(kv.kv_committed_len, kv.kv_allocated_len)
        if not kv.holds_kv or slot.parked is None or end <= 0:
            return 0
        page = self.cache.page_size
        alignment = math.lcm(slot.prefix_alignment, page if is_npu() else 1)
        if slot.attention_eviction:
            if (
                end % alignment != 0
                or not kv.holds_mamba
                or kv.mamba_needs_clear
                or kv.mamba_cow_src_index is not None
                or kv.restore_done_event is not None
                or not self.cache.session_windows_cover(kv, slot.lock, end)
            ):
                return 0
            safe_len = end
        else:
            point = self._readable_prefix(
                slot, end, alignment, slot.parked.working_depth
            )
            if point is None:
                return 0
            safe_len = point.depth
        if page > 1:
            floor_align = math.lcm(slot.prefix_alignment, page)
            safe_len = (safe_len // floor_align) * floor_align
            if (
                is_npu() or slot.prefix_alignment > 1
            ) and safe_len < kv.cache_protected_len:
                return 0
        return safe_len

    def _cut_tracking(self, req: Req, depth: int) -> None:
        if req.kv.mamba_ping_pong_track_buffer is not None:
            self._storage().advance(
                req,
                tracking=tracking_up_to(self.cache.req_to_token_pool, req.kv, depth),
            )

    def _free_tail(self, kv: ReqKvInfo, prefix_len: int) -> None:
        """Release the unused tail before the next extend overwrites its indices."""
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
