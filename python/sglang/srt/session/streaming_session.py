from __future__ import annotations

import logging
import math
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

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
from sglang.srt.mem_cache.kv.advance import TrackingAdvance, tracking_up_to
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_spec
from sglang.srt.session.session_controller import Session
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

    # KV pool state
    kv: ReqKvInfo = field(default_factory=ReqKvInfo)

    # Tree lock on the session's tree-owned prefix.
    lock: Optional[TreeLock] = None
    # Until the first turn finishes or is retracted, its checkpoints publish
    # the prompt into the tree and move the lock onto the deepest published node.
    publishes_prompt: bool = False
    tree_namespace: tuple = ()
    attention_eviction: bool = False
    prefix_alignment: int = 1


def is_virtual_node(node: Any) -> bool:
    """A slot's stand-in node: locking it is a no-op."""
    return isinstance(node, _VirtualNode)


def _tree_namespace(req: Req) -> tuple:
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

    def find_active_slot(self, req: Req) -> Optional[SessionSlot]:
        """A pre-aborted req (to_finish set) is detached from the session and
        gets None; the slot stays for the next request."""
        if not _is_streaming(req):
            return None
        if req.to_finish is not None:
            req.release_mm_inputs_on_abort()
            req.session.abort_req(req)
            req.session = None
            return None
        slot = self.slots.get(req.session.session_id)
        if slot is None or not slot.kv.holds_kv:
            return None
        return slot

    def will_lend_record(self, req: Optional[Req]) -> bool:
        """Whether req has a slot record to borrow. Unlike find_active_slot, it
        leaves a pre-aborted req attached."""
        if not _is_streaming(req) or req.to_finish is not None:
            return False
        slot = self.slots.get(req.session.session_id)
        return slot is not None and slot.kv.holds_kv

    def try_match_prefix(self, params: MatchPrefixParams) -> Optional[MatchResult]:
        """Returns a MatchResult iff the request hits an active session slot;
        otherwise None (caller falls back to its raw match)."""
        if self.uocr_doc_reuse is not None:
            reuse = self.uocr_doc_reuse.try_match_prefix(params)
            if reuse is not None:
                return reuse
        slot = self.find_active_slot(params.req)
        if slot is None:
            return None

        req = params.req

        # A turn can end inside a block even when the next key is aligned.
        # Check logical history before the NPU page rewind. A partial
        # bidirectional block, unlike a partial page, is not a valid hit.
        hit = min(slot.kv.kv_committed_len, len(params.key))
        block = req.prefix_match_alignment
        page = self.cache.page_size if is_npu() else 1
        alignment = math.lcm(block, page)
        prefix_len = hit // alignment * alignment
        if alignment > 1 and (
            prefix_len == 0 or prefix_len < slot.kv.cache_protected_len
        ):
            self.release_session(req.session.session_id)
            if isinstance(req.session, Session):
                req.session.on_streaming_slot_released()
            return None
        history_len = prefix_len if block > 1 else hit

        if req.eviction_request is not None and history_len != slot.kv.kv_committed_len:
            raise RuntimeError(
                "Attention eviction cannot rewind consumed recurrent history."
            )

        resumes_from_checkpoint = (
            req.eviction_request is None and self._resumes_from_checkpoint(slot.kv)
        )
        if resumes_from_checkpoint and slot.kv.mamba_last_track_seqlen != history_len:
            # No checkpoint where the record ends: match the tree like a
            # first turn.
            self.release_session(req.session.session_id)
            if isinstance(req.session, Session):
                req.session.on_streaming_slot_released()
            return None

        # Lend the record; the slot keeps the tree lock. A rejected chunked
        # request matches again next cycle and borrows the same record. The
        # row stays parked until `take`: a match is not admission.
        req.kv = slot.kv
        if resumes_from_checkpoint and params.cow_mamba:
            # The turn's first forward copies it into the working slot.
            position = self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(req)
            req.kv.mamba_cow_src_index = (
                req.kv.mamba_ping_pong_track_buffer[position].unsqueeze(0).clone()
            )
        # Under another key namespace (new media, another cache salt) a second
        # tree path would own the session's pages twice.
        req.shares_history = req.shares_history and (
            _tree_namespace(req) == slot.tree_namespace
        )

        # Streaming sessions are append-only (session_controller rollback
        # ensures turns always points to the last successful req).
        assert prefix_len >= slot.kv.cache_protected_len, (
            f"streaming session prefix shrank: {prefix_len=} < "
            f"{slot.kv.cache_protected_len=}"
        )

        # A rewind below the SWA eviction cursor must land on a page boundary.
        # A mid-page cut would free a page twice across the two segments.
        if self.cache.page_size > 1 and (
            page > 1 or req.kv.max_evicted_seqlen > prefix_len
        ):
            prefix_len = (prefix_len // self.cache.page_size) * self.cache.page_size
            req.kv.truncate_committed(prefix_len)

        self._free_tail(req.kv, prefix_len)

        return MatchResult(
            device_prefix_len=prefix_len,
            last_device_node=slot.virtual_node,
            last_host_node=slot.virtual_node,
            best_match_node=slot.virtual_node,
            cache_protected_len=slot.kv.cache_protected_len,
        )

    def try_cache_finished_req(self, req: Req) -> bool:
        """Keeps a finished or retracted turn's record in the session slot.
        An aborted turn gets the record and the tree lock back and is released
        like any request (returns False); the session re-prefills from its
        last finished request next turn."""
        if (
            self.uocr_doc_reuse is not None
            and self.uocr_doc_reuse.on_cache_finished_req(req)
        ):
            return True
        if not _is_streaming(req):
            return False

        from sglang.srt.managers.req_types import FINISH_ABORT

        slot = self.borrowed_slot(req)
        assert slot is not None, f"streaming {req.rid=} does not run on its slot"
        if isinstance(req.finished_reason, FINISH_ABORT):
            # Hand the record and the tree lock back; the caller releases them.
            del self.slots[req.session.session_id]
            req.lock, slot.lock = slot.lock, None
            req.release_mm_inputs_on_abort()
            req.session.abort_req(req)
            if isinstance(req.session, Session):
                req.session.on_streaming_slot_released()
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
        self._trim_overshoot(req, finished_len, kv_end=kv_end)
        if req.eviction_request is None and self._resumes_from_checkpoint(req.kv):
            self._end_at_checkpoint(req)

        slot.publishes_prompt = False
        # Use the finished length, not the req clock (it lags an in-flight verify
        # by ~1 under overlap); clamp so committed <= allocated.
        # Under DFLASH verify, the final bonus token was sampled without being
        # forwarded into KV or recurrent state, so commit target - 1.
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
                if isinstance(req.session, Session):
                    req.session.on_media_trimmed(req.multimodal_inputs)

        req.detach_kv()
        req.swa_branching_seqlen = None
        # The slot keeps its row until the next turn, with nothing running.
        self._storage().park_row(slot)

        # Update turns to this successfully finished request.
        session = req.session
        session.finish_req(req)
        # Only release committed historical media after an actual finish (not on
        # retraction, where req.finished_reason is None and prefill will retry).
        if (
            req.finished_reason is not None
            and isinstance(session, Session)
            and req.multimodal_inputs is not None
        ):
            session.release_committed_mm_features(
                self._safe_committed_mm_prefix_len(
                    slot.kv,
                    attention_eviction=(
                        slot.attention_eviction or req.eviction_request is not None
                    ),
                    prefix_alignment=max(
                        slot.prefix_alignment,
                        getattr(req, "prefix_match_alignment", 1),
                    ),
                )
            )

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
        if not _is_streaming(req):
            return
        slot = self.borrowed_slot(req)
        if slot is not None:
            self._storage().unpark_row(slot)
            return
        session_id = req.session.session_id
        assert session_id not in self.slots, f"{session_id=} already has a slot"
        slot = SessionSlot(
            kv=req.kv,
            publishes_prompt=(req.eviction_request is None),
            tree_namespace=_tree_namespace(req),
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

    def _resumes_from_checkpoint(self, kv: ReqKvInfo) -> bool:
        """Whether a turn starts from the record's latest state checkpoint
        instead of its working state. A speculative verify writes the working
        state at the depth it accepted, which is not where the turn ends: the
        bonus token is not in it, and a draft accepted past the stop, or by
        the step in flight at the finish, is."""
        return kv.holds_mamba and get_spec().speculative_algorithm is not None

    def reusable_prefix_len(self, session_id: str) -> int:
        slot = self.slots.get(session_id)
        if slot is None:
            return 0
        return self._safe_committed_mm_prefix_len(
            slot.kv,
            attention_eviction=slot.attention_eviction,
            prefix_alignment=slot.prefix_alignment,
        )

    def _safe_committed_mm_prefix_len(
        self,
        kv: ReqKvInfo,
        *,
        attention_eviction: bool = False,
        prefix_alignment: int = 1,
    ) -> int:
        """Lower bound on the prefix length the next turn is guaranteed to reuse
        from this slot without re-encoding historical media."""
        if not kv.holds_kv or kv.kv_committed_len <= 0:
            return 0
        safe_len = kv.kv_committed_len
        if not attention_eviction and self._resumes_from_checkpoint(kv):
            if kv.mamba_last_track_seqlen is None:
                return 0
            safe_len = min(safe_len, kv.mamba_last_track_seqlen)
        alignment = math.lcm(prefix_alignment, self.cache.page_size)
        if alignment > 1:
            safe_len = (safe_len // alignment) * alignment
            if (is_npu() or prefix_alignment > 1) and safe_len < kv.cache_protected_len:
                return 0
        return safe_len

    def _end_at_checkpoint(self, req: Req) -> None:
        """The record ends at its latest state checkpoint within the turn; the
        next turn recomputes the tokens after it. With no such checkpoint the
        record keeps its end and names none."""
        tracking = tracking_up_to(
            self.cache.req_to_token_pool, req.kv, req.kv.kv_allocated_len
        )
        if self.cache.token_to_kv_pool_allocator.state.ckpt_pool is not None:
            # The staged copy reads its source from the quantized checkpoint
            # pool, which holds no tracking slot.
            tracking = TrackingAdvance(boundary=None, forget_previous=True)
        self._storage().advance(req, tracking=tracking)
        checkpoint_len = req.kv.mamba_last_track_seqlen
        if checkpoint_len is not None:
            self._free_tail(req.kv, checkpoint_len)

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
