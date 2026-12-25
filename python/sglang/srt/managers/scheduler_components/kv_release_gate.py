"""The scheduler's own gate on admission while its KV cache is released.

`/pause_generation` holds new requests back in the tokenizer. With
`--tokenizer-worker-num > 1` the pause reaches the other workers as a
broadcast, after the worker that received it has returned, and a request one
of them was already tokenizing still reaches the scheduler after
`release_memory_occupation` or `/checkpoint/prepare` unmapped the KV cache.
A `/continue_generation` through a worker other than the one that prepared is
not refused either. In `abort` mode the scheduler itself is not paused, so it
would schedule that request over unmapped memory and the process would die.

So the scheduler holds the work it receives while the KV cache is released,
in arrival order, and dispatches it once the KV cache is back. A pause or a
continue is held with it: a retract pause leaves its requests in the waiting
queue through the release, so a continue applied now would schedule them over
unmapped memory, and one dropped would leave the scheduler paused after the
resume. The other control requests pass, since the release and the resume are
among them. A held request is in no scheduler list: it counts as neither load
nor work, and its queue timeout starts when it is dispatched.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Callable, Iterator, List, Optional, Set

import msgspec

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.managers.io_struct import (
    AbortReq,
    BaseReq,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    TokenizedGenerateReqInput,
    tokenized_requests,
)
from sglang.srt.managers.utils import is_health_check_generate_req

logger = logging.getLogger(__name__)


def _is_plain_text(req) -> bool:
    # Multimodal and positional inputs must reach dispatch to release their
    # transport resources (SHM, CUDA IPC or VMM).
    if (
        not req.rid
        or req.input_ids is None
        or req.mm_inputs is not None
        or req.positional_embed_overrides is not None
        or req.lora_id is not None
        or req.lora_name is not None
    ):
        return False
    return not isinstance(req, TokenizedGenerateReqInput) or (
        req.input_embeds is None
        and not req.need_wait_for_mm_inputs
        and not req.encoder_urls
        and not req.num_items_assigned
        and not req.mm_routing_labels
        and req.bootstrap_host is None
        and req.bootstrap_room is None
        and req.session_params is None
        and req.session_id is None
        and req.kv_hints is None
    )


class KVReleaseGate:
    def __init__(
        self,
        *,
        offload_tags: Set[str],
        send_abort: Optional[Callable[[AbortReq, BaseReq], None]] = None,
    ) -> None:
        self._send_abort = send_abort
        # Live view of the memory regions released through the admin API.
        self._offload_tags = offload_tags
        # Inputs received while the KV cache was released, in arrival order.
        self._held: List = []

    @property
    def closed(self) -> bool:
        """Whether the KV cache is released, so no request may be scheduled."""
        return GPU_MEMORY_TYPE_KV_CACHE in self._offload_tags

    def holds_inputs(self) -> bool:
        return bool(self._held)

    def _abort_held(self, abort: AbortReq) -> None:
        if self._send_abort is None:
            self._held.append(abort)
            return

        held = []
        replay = False
        for item in self._held:
            members = tokenized_requests(item)
            keep = []
            for req in members:
                if req.rid is not None and not abort.matches(req.rid):
                    keep.append(req)
                elif _is_plain_text(req):
                    # Otherwise the tokenizer keeps its reader lock until resume.
                    self._send_abort(abort, req)
                else:
                    keep.append(req)
                    replay = True
            if len(keep) == len(members):
                held.append(item)  # Includes pauses, continues and earlier aborts.
            elif keep:
                # Pipeline stages still relay the original batch.
                held.append(msgspec.structs.replace(item, batch=keep))
        if replay:
            # After the requests requiring cleanup, before any later RID reuse.
            held.append(abort)
        self._held = held

    def admit(self, recv_reqs: List) -> Iterator:
        """The inputs to dispatch, in order, consulting the KV cache before
        each one: a release or resume among them takes effect on the next.
        With the KV cache in place, the held inputs go first. While it is
        released, generation and embedding requests, pauses and continues are
        held. Aborts reach live requests now and replay only when needed."""
        pending = deque(recv_reqs)
        while pending or (self._held and not self.closed):
            if self._held and not self.closed:
                logger.info(
                    "The KV cache is back: dispatching the %d inputs held while "
                    "it was released",
                    len(self._held),
                )
                pending.extendleft(reversed(self._held))
                self._held = []
            req = pending.popleft()
            if not self.closed:
                yield req
            elif reqs := tokenized_requests(req):
                # A canary would run over the released KV cache. Unanswered, it
                # times out at the server, which then reports unhealthy.
                if is_health_check_generate_req(req):
                    continue
                if not self._held:
                    logger.warning(
                        "Holding a request received while the KV cache is "
                        "released until it is resumed: rid=%s",
                        [r.rid for r in reqs],
                    )
                self._held.append(req)
            elif isinstance(req, (PauseGenerationReqInput, ContinueGenerationReqInput)):
                logger.warning(
                    "Holding %s received while the KV cache is released until "
                    "it is resumed (/resume_memory_occupation or /checkpoint/restore)",
                    type(req).__name__,
                )
                self._held.append(req)
            else:
                if isinstance(req, AbortReq) and self._held:
                    self._abort_held(req)
                yield req
