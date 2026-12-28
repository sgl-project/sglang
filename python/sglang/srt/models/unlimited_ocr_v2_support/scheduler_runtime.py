"""Unlimited-OCR v2 scheduler resources and document-window lifecycle"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import (
    AsyncShmMaterializer,
    create_async_shm_materializer,
)
from sglang.srt.models.unlimited_ocr_v2_support.document_prefetch import (
    DocPrefetch,
    EarlyEmbeddings,
)
from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import (
    META_FORCED_TOKENS,
    DocReuse,
    forced_len,
    validate_reuse_request,
)
from sglang.srt.models.unlimited_ocr_v2_support.overlap_release import (
    DeferredOverlapRelease,
)
from sglang.srt.runtime_context import get_mm, get_parallel, get_schedule

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.models.unlimited_ocr_v2_support.decode_graph_io import (
        UOCRDecodeGraphIO,
    )

logger = logging.getLogger(__name__)


def _v2_backend(attn_backend: AttentionBackend):
    from sglang.srt.layers.attention.unlimited_ocr_v2_backend import (
        UnlimitedOCRV2AttnBackend,
    )

    if isinstance(attn_backend, UnlimitedOCRV2AttnBackend):
        return attn_backend
    logger.warning(
        "[Unlimited-OCR v2] attention backend %s cannot run document KV reuse; "
        "every window recomputes",
        type(attn_backend).__name__,
    )
    return None


class UocrSchedulerRuntime:
    """Route scheduler events to Unlimited-OCR v2 document KV reuse and prefetch.

    Owns the scheduler's ``DocReuse`` and ``DocPrefetch`` state; the radix cache
    and the attention backend get the reuse state from here at construction.
    """

    def __init__(
        self,
        *,
        tree_cache: UnifiedRadixCache,
        attn_backend: AttentionBackend,
        early_embeddings: Optional[EarlyEmbeddings],
        device: torch.device,
        forward_stream: Optional[torch.cuda.Stream],
        tp_size: int,
        decode_graph_io: Callable[[], Optional[UOCRDecodeGraphIO]],
        crop_transfer,
        abort_windows: Callable[..., None],
    ):
        self._crop_transfer = crop_transfer
        self.overlap_release = (
            DeferredOverlapRelease() if get_schedule().launches_before_result else None
        )
        self._prefetch = DocPrefetch(
            early=early_embeddings,
            device=device,
            forward_stream=forward_stream,
            tp_size=tp_size,
            abort_windows=abort_windows,
        )
        backend = _v2_backend(attn_backend)
        self._reuse = DocReuse(
            cache=tree_cache,
            backend=backend,
            on_window_finished=self._prefetch.on_window_finished,
        )
        if backend is not None:
            backend.attach_doc_reuse(self._reuse)
        tree_cache.enable_uocr_doc_reuse(self._reuse)
        # Resolved per step: a decode-graph recapture replaces the runner's I/O.
        self._decode_graph_io = decode_graph_io
        self._last_graph_io: Optional[UOCRDecodeGraphIO] = None

    # -- Waiting queue and admission --

    @property
    def released(self) -> IndexedReqList:
        """Parked windows whose predecessor finished, to queue in this order."""
        return self._prefetch.released

    def request_lists(self) -> Dict[ListKind, ReqList]:
        return self._prefetch.request_lists()

    def validate_request(self, req: Req) -> Optional[str]:
        return validate_reuse_request(req)

    def on_req_dropped(self, req: Req) -> None:
        """Release reuse and prefetch state of a dropped or aborted request."""
        self._reuse.on_req_dropped(req)
        self._prefetch.release_early(req.rid)

    def free_for_admission(self, waiting_queue: IndexedReqList) -> bool:
        return self._reuse.free_for_admission(waiting_queue)

    def defer_new_document(
        self, *, req: Req, adder: PrefillAdder, nothing_running: bool
    ) -> bool:
        return self._reuse.defer_new_document(
            req=req, adder=adder, nothing_running=nothing_running
        )

    def on_no_token(
        self, *, req: Req, adder: PrefillAdder, nothing_running: bool
    ) -> bool:
        return self._reuse.on_no_token(
            req=req, adder=adder, nothing_running=nothing_running
        )

    def free_for_decode(self, batch: ScheduleBatch) -> None:
        """Evict retained windows before the decode batch would retract."""
        self._reuse.free_for_decode(batch)

    def release_doc(self, doc_id: str) -> None:
        """Free a document's retained window once no follow-up will consume it."""
        self._reuse.release_doc(doc_id)
        self._prefetch.forget_doc(doc_id)

    # -- Flush --

    def blocks_flush(self, *, ignore_waiting: bool) -> bool:
        """Whether document state a cache flush cannot drop is live.

        A matched follow-up holds copied prefix slots and its source window, so
        a pool clear under it would leave both dangling. Held-off windows are
        waiting requests: they block like the waiting queue does.
        """
        return self._reuse.has_sources() or (
            not ignore_waiting and self._prefetch.held_count() > 0
        )

    def reset(self) -> List[Req]:
        """Drop all document state before a pool clear; returns windows to abort.

        Retained windows are forgotten, not freed: the clear returns their KV.
        """
        self._reuse.reset()
        return self._prefetch.reset()

    # -- Forward --

    def _resolve_graph_io(
        self, output_tokens_buf: Optional[torch.Tensor]
    ) -> Optional[UOCRDecodeGraphIO]:
        io = self._decode_graph_io()
        if io is not self._last_graph_io:
            if (
                io is not None
                and output_tokens_buf is not None
                and io.relay.shape == output_tokens_buf.shape
            ):
                # A recaptured graph starts from an empty relay; every replay
                # loads its inputs from it, and the future map holds them all.
                io.relay.copy_(output_tokens_buf)
            self._last_graph_io = io
        return io

    def resolve_forward_inputs(
        self, batch: ScheduleBatch, future_map: FutureMap
    ) -> bool:
        """Apply forced decode inputs; True if the decode graph loads the inputs."""
        output_tokens_buf = (
            future_map.output_tokens_buf if future_map is not None else None
        )
        graph_io = self._resolve_graph_io(output_tokens_buf)
        # Forced inputs must land before any gather of the relayed tokens.
        self._reuse.apply_input_overrides(
            output_tokens_buf=output_tokens_buf,
            relay=graph_io.relay if graph_io is not None else None,
        )
        self._reuse.note_prompt_lens(batch)
        if graph_io is not None and graph_io.can_defer(batch):
            return True
        return resolve_forward_inputs(batch, future_map)

    def relay_result(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        future_indices: torch.Tensor,
    ) -> None:
        """Seed the graph relay from a result the decode graph did not publish."""
        graph_io = self._decode_graph_io()
        if graph_io is not None:
            graph_io.relay_result(batch, batch_result, future_indices)

    def after_forward(
        self, batch: ScheduleBatch, *, chunked_req: Optional[Req]
    ) -> None:
        """Splice the overlap pages' text into windows whose prefill just ran."""
        self._reuse.after_prefill_forward(batch, chunked_req=chunked_req)

    # -- Results and accounting --

    def splices_prefill(self, req: Req) -> bool:
        """Whether the window's first outputs were spliced in, not sampled."""
        st = req.uocr_doc
        return st is not None and st.skip_prefill_append

    def consume_spliced_prefill(self, req: Req) -> bool:
        """True once for a window whose first outputs were spliced in, not sampled."""
        if not self.splices_prefill(req):
            return False
        req.uocr_doc.skip_prefill_append = False
        return True

    def forced_tokens(self, req: Req) -> int:
        """Output tokens copied from the previous window rather than generated."""
        return forced_len(req)

    def with_forced_tokens(self, customized_info: dict, forced: List[int]) -> dict:
        """Report spliced token counts so the caller can trim the window's answer."""
        if not any(forced):
            return customized_info
        return {
            **customized_info,
            META_FORCED_TOKENS: [[n] for n in forced],
        }

    def enqueue(
        self,
        waiting_queue: IndexedReqList,
        req: Req,
        *,
        is_retracted: bool,
    ) -> bool:
        """queue a follow-up in reuse order, or keep it parked until its source finishes"""
        if is_retracted:
            self._reuse.on_retracted(req)
        if not is_retracted and self._prefetch.park(req):
            return False
        move(
            [req],
            waiting_queue,
            at=self._reuse.queue_position(waiting_queue, req),
        )
        return True

    def close(self) -> None:
        self._crop_transfer.close()

    def create_async_shm_materializer(
        self,
        *,
        max_recv_per_poll: int,
        scripted_runtime: bool,
        rust_server: bool,
    ) -> Optional[AsyncShmMaterializer]:
        parallel = get_parallel()
        return create_async_shm_materializer(
            max_recv_per_poll=max_recv_per_poll,
            tp_size=parallel.tp_size,
            pp_size=parallel.pp_size,
            dp_size=parallel.num_dp_ranks,
            attn_cp_size=parallel.attn_cp_size if parallel.attn_dp_enabled else 1,
            nnodes=parallel.nnodes,
            mm_feature_transport=get_mm().mm_feature_transport,
            scripted_runtime=scripted_runtime,
            rust_server=rust_server,
            is_unlimited_ocr=True,
        )

    def prefetch_requests(self, requests: List) -> None:
        self._crop_transfer.prefetch_requests(requests)
