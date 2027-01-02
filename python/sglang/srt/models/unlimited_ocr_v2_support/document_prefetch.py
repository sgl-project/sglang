"""Overlap a split document's next window with the one decoding.

The serving layer sends window ``i+1`` while window ``i`` still decodes. The
scheduler parks it here instead of the waiting queue, encodes its pages on a
side stream, and admits it only once window ``i`` has finished (its KV is
retained, or it could not be). The window boundary then costs the follow-up's
LM prefill alone; tokenisation and vision ran under the previous decode.

The follow-up's token budget is unknown when it is sent, so it carries the
whole remaining budget and is capped here by what window ``i`` actually used.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, Hashable, List, Optional, Set

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.mm_schedule import (
    PrefetchedEmbeddingFunc,
    _mm_cache_salt_digest,
    _move_items_to_device,
    _scoped_mm_cache_key,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import (
    forced_len,
    req_state,
)
from sglang.srt.models.unlimited_ocr_v2_support.window_params import KEY_KEEP
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.req_types import MultimodalDataItem

logger = logging.getLogger(__name__)

# custom_params key: rid of the window this one must wait for.
KEY_AFTER = "uocr_doc_after"
# custom_params key: this window's share of the document budget before the
# predecessor's completion tokens are subtracted.
KEY_BUDGET = "uocr_doc_budget"


def _after(req) -> Optional[str]:
    """Rid of the window ``req`` must wait for, or None."""
    cp = req.sampling_params.custom_params
    if not isinstance(cp, dict):
        return None
    return cp.get(KEY_AFTER)


def _is_predecessor(req) -> bool:
    """Whether a later window of the same document follows ``req``."""
    cp = req.sampling_params.custom_params
    return isinstance(cp, dict) and bool(cp.get(KEY_KEEP))


def _apply_budget(req, used: int) -> None:
    """Cap a follow-up's budget by what its predecessor actually generated."""
    cp = req.sampling_params.custom_params
    budget = cp.get(KEY_BUDGET)
    if budget is None:
        return
    remaining = max(1, int(budget) - int(used))
    sp = req.sampling_params
    if sp.max_new_tokens is None or sp.max_new_tokens > remaining:
        sp.max_new_tokens = remaining


def _token_count(item) -> int:
    """Placeholder tokens an item spans in its prompt."""
    return sum(end - start + 1 for start, end in item.offsets)


class EarlyEmbeddings(PrefetchedEmbeddingFunc):
    """The image encoder, plus parked windows' pages it encoded ahead of prefill.

    Embeddings are keyed by the full item identity and kept until their window finishes:
    chunked prefill embeds an image once per chunk it overlaps.
    """

    def __init__(self, *, encode: Callable[[List[MultimodalDataItem]], torch.Tensor]):
        self._encode = encode
        self._by_key: Dict[Hashable, torch.Tensor] = {}
        self._owned: Dict[str, Set[Hashable]] = {}
        self._bytes = 0
        self._stream: Optional[torch.cuda.Stream] = None

    def __call__(self, items):
        return self._encode(items)

    def has_prefetched(self) -> bool:
        return bool(self._by_key)

    def prefetched(
        self, item_key: Optional[Hashable], token_count: int
    ) -> Optional[torch.Tensor]:
        emb = self._by_key.get(item_key) if item_key is not None else None
        if emb is None or emb.shape[0] != token_count:
            return None
        return emb

    def holds_for(self, rid: Optional[str], item_key: Optional[Hashable]) -> bool:
        return item_key in self._owned.get(rid, ())

    def encode_ahead(
        self,
        *,
        rid: str,
        items: List[MultimodalDataItem],
        device: torch.device,
        forward_stream: torch.cuda.Stream,
        max_bytes: int,
        cache_salt: Optional[str] = None,
    ) -> None:
        """Encode a parked window's images on a side stream, under the current decode.

        Features stay on the item: a retract or a recompute fallback still has
        them, and a miss here costs only time.
        """
        if is_npu():
            # Ascend faults in the cross-stream event handshake this prefetch is
            # built on ("suspect remote error", 507057) and takes the scheduler
            # down with it. The fallback below already encodes at prefill, and on
            # a single chip encoding ahead would only compete for the same cores.
            return
        salt_digest = _mm_cache_salt_digest(cache_salt)
        items = [
            it
            for it in items
            if it.hash is not None
            and _scoped_mm_cache_key(it.cache_key, salt_digest) not in self._by_key
        ]
        if not items or any(it.feature is None or not it.offsets for it in items):
            return
        if self._bytes >= max_bytes:
            return
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        try:
            self._stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._stream), torch.no_grad():
                # Same device move as prefill; the moved features stay on the item
                # for a recompute fallback.
                _move_items_to_device(items, device, self._encode)
                embs = self._encode(items)
                if isinstance(embs, list):
                    embs = [e.reshape(-1, e.shape[-1]) for e in embs]
                else:
                    embs = torch.split(
                        embs.reshape(-1, embs.shape[-1]),
                        [_token_count(it) for it in items],
                    )
            # Later forwards on the default and forward streams read these.
            torch.cuda.current_stream().wait_stream(self._stream)
            forward_stream.wait_stream(self._stream)
        except Exception:
            logger.exception(
                "[Unlimited-OCR v2] early vision encode failed; encoding at prefill"
            )
            return
        owned = set()
        for it, emb in zip(items, embs):
            if emb.shape[0] != _token_count(it):
                continue
            emb.record_stream(forward_stream)
            scoped_key = _scoped_mm_cache_key(it.cache_key, salt_digest)
            self._by_key[scoped_key] = emb
            self._bytes += emb.numel() * emb.element_size()
            owned.add(scoped_key)
        self._owned[rid] = owned

    def release(self, rid: str) -> None:
        """Free a window's early embeddings once it no longer needs them."""
        for h in self._owned.pop(rid, ()):
            emb = self._by_key.pop(h, None)
            if emb is not None:
                self._bytes -= emb.numel() * emb.element_size()

    def clear(self) -> None:
        """Drop every early embedding."""
        self._by_key.clear()
        self._owned.clear()
        self._bytes = 0


class DocPrefetch:
    """One scheduler's parked follow-up windows and their predecessors' usage."""

    def __init__(
        self,
        *,
        early: Optional[EarlyEmbeddings],
        device: torch.device,
        forward_stream: Optional[torch.cuda.Stream],
        tp_size: int,
        abort_windows: Callable[..., None],
    ):
        self._abort_windows = abort_windows
        # None when the model encodes nothing ahead (no early embeddings).
        self._early = early
        self._device = device
        self._forward_stream = forward_stream
        # Vision runs on every TP rank in lockstep; it is not encoded out of step.
        # MPS has no side stream to encode on, so its pages encode at prefill.
        self._encode_ahead = (
            early is not None and tp_size == 1 and torch.device(device).type != "mps"
        )
        # Follow-ups waiting for their predecessor.
        self._parked = IndexedReqList(
            ListKind.UOCR_PARKED, abort=lambda r: self._abort(self._parked, r)
        )
        # Completion tokens of finished predecessors whose follow-up has not arrived.
        self._finished: Dict[str, int] = {}
        # Follow-ups whose predecessor finished, for the scheduler to queue.
        self._released = IndexedReqList(
            ListKind.UOCR_RELEASED, abort=lambda r: self._abort(self._released, r)
        )

    def park(self, req: Req) -> bool:
        """Hold a follow-up until its predecessor finishes; True if it was parked."""
        after = _after(req)
        if after is None or req.finished():
            return False
        st = req_state(req)
        if st.released:
            return False
        st.released = True
        if after in self._finished:
            _apply_budget(req, self._finished.pop(after))
            return False
        move([req], self._parked)
        mm = req.multimodal_inputs
        if self._encode_ahead and mm is not None and mm.mm_items:
            self._early.encode_ahead(
                rid=req.rid,
                items=mm.mm_items,
                device=self._device,
                forward_stream=self._forward_stream,
                max_bytes=envs.SGLANG_UOCR_DOC_PREFETCH_MAX_MB.get() * 1024 * 1024,
                cache_salt=req._user_cache_salt,
            )
        return True

    def on_window_finished(self, req: Req) -> None:
        """Mark every follow-up of a finished ``req`` released, budget capped.

        Called from the KV-release path after the window's KV was retained; the
        scheduler moves ``released`` windows into its queue. A retracted
        window comes through the same hook unfinished and releases nothing.
        """
        if _after(req) is None and not _is_predecessor(req):
            return
        if not req.finished():
            return
        self.release_early(req.rid)
        out = len(req.output_ids) if req.finished_len is None else req.finished_len
        used = max(0, out - forced_len(req))
        follows = [r for r in self._parked if _after(r) == req.rid]
        if not follows:
            if _is_predecessor(req):
                self._finished[req.rid] = used
            return
        for follow in follows:
            _apply_budget(follow, used)
        move(follows, self._released)

    @property
    def released(self) -> IndexedReqList:
        """Follow-ups released and not yet queued, in release order."""
        return self._released

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return {
            ListKind.UOCR_PARKED: self._parked,
            ListKind.UOCR_RELEASED: self._released,
        }

    def _abort(self, windows: ReqList, recv_req: AbortReq) -> None:
        aborted = [r for r in windows if recv_req.matches(r.rid)]
        for r in aborted:
            self.release_early(r.rid)
        self._abort_windows(aborted, finished_reason=recv_req.finished_reason)

    def forget_doc(self, doc_id: str) -> None:
        """Drop finished-predecessor records of a document that is done."""
        for k in [k for k in self._finished if k.startswith(doc_id)]:
            self._finished.pop(k)

    def held_count(self) -> int:
        """Follow-up windows held off the waiting queue."""
        return len(self._parked) + len(self._released)

    def release_early(self, rid: str) -> None:
        """Free a window's early embeddings once it no longer needs them."""
        if self._early is not None:
            self._early.release(rid)

    def reset(self) -> List[Req]:
        """Forget everything; returns the held follow-ups for the caller to
        abort, which takes them out of their lists."""
        held = [*self._parked, *self._released]
        self._finished.clear()
        if self._early is not None:
            self._early.clear()
        return held
