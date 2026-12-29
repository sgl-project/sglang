# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

import copy
import logging
import time
import uuid
from array import array
from collections.abc import Callable
from dataclasses import replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    CloseSessionReqOutput,
    OpenSessionReqInput,
    OpenSessionReqOutput,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import release_held_video_tail
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
from sglang.srt.multimodal.transport.cuda_ipc import (
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.session.attention_eviction import AttentionEvictionState
from sglang.srt.session.governance import (
    owner_matches,
    resolve_streaming_session_timeout,
)
from sglang.srt.session.streaming_session import tree_namespace
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Finished turns a streaming session can still be forked from; arbitrary.
MAX_FORKABLE_TURNS = 1024

# Most recent committed media items kept per streaming session so short
# interactive sessions remain forkable while long streams stay bounded.
MAX_RETAINED_STREAMING_SESSION_MM_ITEMS = 4

_EVICTABLE_MODEL_SPECIFIC_KEYS = frozenset(
    (
        "patch_pixel_values",
        "images_crop",
        "pre_chunked_input_ids",
        "pixel_values",
        "pixel_values_videos",
        "audio_features",
        "input_features",
    )
)
_EVICTABLE_MODEL_SPECIFIC_MIN_BYTES = 64 * 1024


def _is_large_extra_value(value) -> bool:
    return isinstance(value, CudaIpcTensorTransportProxy) or (
        isinstance(value, (torch.Tensor, np.ndarray))
        and int(value.nbytes) >= _EVICTABLE_MODEL_SPECIFIC_MIN_BYTES
    )


def _is_evictable_extra_payload(key: str, value) -> bool:
    if key in _EVICTABLE_MODEL_SPECIFIC_KEYS or _is_large_extra_value(value):
        return True
    return isinstance(value, (list, tuple)) and any(
        _is_large_extra_value(v) for v in value
    )


def _release_mm_item_payload(item) -> None:
    # freeze identity/hash/pad_value before dropping the feature tensor so
    # namespace hashing and radix keys remain valid on later turns
    if item.identity is None or item.pad_value is None:
        item.set_pad_value()
    copy_event = item.model_specific_data.pop(CUDA_IPC_FEATURE_COPY_EVENT_KEY, None)
    if copy_event is not None and not copy_event.query():
        copy_event.synchronize()
    item.release_transport_proxies()
    item.feature = None
    item.precomputed_embeddings = None
    for key in [
        k
        for k, v in item.model_specific_data.items()
        if _is_evictable_extra_payload(k, v)
    ]:
        item.model_specific_data.pop(key, None)
    item.session_mm_released = True


class Session:
    def __init__(
        self,
        capacity_of_str_len: int,
        session_id: Optional[str] = None,
        streaming: bool = False,
        timeout: Optional[float] = None,
        share_history_supported: bool = False,
        max_retained_mm_items: int = MAX_RETAINED_STREAMING_SESSION_MM_ITEMS,
        tree_cache: Optional[BasePrefixCache] = None,
        mm_eviction_supported: bool = True,
        attention_eviction: bool = False,
        owner_digest: Optional[str] = None,
    ):
        if attention_eviction and not streaming:
            raise ValueError("Attention eviction requires a streaming session.")
        self.session_id = session_id if session_id is not None else uuid.uuid4().hex
        self.share_history_supported = share_history_supported
        self.capacity_of_str_len = capacity_of_str_len
        self.streaming = streaming
        self.timeout = timeout
        self.owner_digest = owner_digest
        self.max_retained_mm_items = max_retained_mm_items
        self._tree_cache = tree_cache
        self.mm_eviction_supported = mm_eviction_supported
        self.last_active_time: float = time.monotonic()
        # rid -> that turn's request; a new turn may continue from any of them.
        self.turns: Dict[str, Req] = {}
        self.close_on_finish: bool = False
        self._inflight_req: Optional[Req] = None
        # The first committed turn fixes the sharing boundary even when a
        # retry, abort or cache flush returns the entire device row.
        self.history_namespace: Optional[tuple] = None
        self.eviction_state: Optional[AttentionEvictionState] = (
            AttentionEvictionState() if attention_eviction else None
        )
        # rid of a finished turn -> where its output starts and ends in the
        # session's tokens. Valid because a streaming turn never rewrites
        # committed tokens (it refuses replace, drop_previous_output, offset > 0).
        self._turn_outputs: Dict[str, Tuple[int, int]] = {}
        # Token-array lengths of last_req as of its finish_req. The share path
        # appends speculatively beyond these; only finish_req confirms them, so
        # _share_token_arrays trims back first (heals aborted turns).
        self.committed_origin_len: Optional[int] = None
        self.committed_unpadded_len: Optional[int] = None
        self.committed_fill_len: Optional[int] = None
        # streaming media release state: highest exclusive token position whose
        # feature payload was evicted, plus FIFO scan cursor for O(retained) work
        self._released_mm_before_pos: int = 0
        self._next_unreleased_mm_idx: int = 0
        self._slot_dropped_after_mm_release: bool = False

    @property
    def _inflight(self) -> bool:
        return self._inflight_req is not None

    def is_timed_out(self) -> bool:
        if self.timeout is None:
            return False
        # a streaming session with an in-flight turn is actively generating, not idle
        if self.streaming and self._inflight:
            return False
        return time.monotonic() - self.last_active_time > self.timeout

    @staticmethod
    def _strip_bos_token(req: TokenizedGenerateReqInput, tokenizer) -> None:
        """Trim a leading BOS on an appended turn; shift mm offsets to match."""
        if not (
            tokenizer is not None
            and req.input_ids
            and req.input_ids[0] == tokenizer.bos_token_id
        ):
            return
        req.input_ids = req.input_ids[1:]
        if isinstance(req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)):
            padded = req.mm_inputs.padded_input_ids
            if padded is not None:
                # A pre-padded turn is another representation of the same tokens.
                # Drop stale or inconsistent buffers and let the model pad locally.
                req.mm_inputs.padded_input_ids = (
                    padded[1:]
                    if len(padded) == len(req.input_ids) + 1
                    and padded[0] == tokenizer.bos_token_id
                    else None
                )
            for item in req.mm_inputs.mm_items:
                if item.offsets:
                    if any(s == 0 for s, _ in item.offsets):
                        logging.warning(
                            "mm_item offset starts at 0 (BOS position), "
                            "clamping to 0 after BOS strip"
                        )
                    item.offsets = [
                        (max(0, s - 1), max(0, e - 1)) for s, e in item.offsets
                    ]

    @staticmethod
    def _visible_output_ids(last_req: Req):
        limit = last_req.sampling_params.max_new_tokens
        finished_len = last_req.finished_len
        if finished_len is not None:
            limit = finished_len if limit is None else min(finished_len, limit)
        return last_req.output_ids[:limit]

    def _share_token_arrays(self, last_req: Req, new_input_ids):
        """Plain streaming append: reuse last_req's token arrays in place.

        Trims each array back to its committed length first — an earlier turn
        may have appended its tokens and then aborted before finish_req, and
        turns still points at last_req, so anything beyond the committed
        lengths is unconfirmed. Then extends with last turn's output and the
        new input. Returns (input_ids, input_ids_unpadded, carry_fill);
        carry_fill (== the new origin) spares the first fill_ids rebuild.
        """
        out_tail = self._visible_output_ids(last_req)

        input_ids = last_req.origin_input_ids
        del input_ids[self.committed_origin_len :]
        if last_req.origin_input_ids_unpadded is input_ids:
            input_ids_unpadded = input_ids
        else:
            input_ids_unpadded = last_req.origin_input_ids_unpadded
            del input_ids_unpadded[self.committed_unpadded_len :]

        carry_fill = last_req.full_untruncated_fill_ids
        if (
            not isinstance(carry_fill, array)
            or carry_fill is input_ids
            or carry_fill is input_ids_unpadded
        ):
            # Unexpected type or aliased with an origin array (extending it
            # below would double-append): let refresh_fill_ids rebuild.
            carry_fill = None
        else:
            del carry_fill[self.committed_fill_len :]
            baked = len(carry_fill) - len(input_ids)
            if 0 <= baked <= len(out_tail):
                carry_fill.extend(out_tail[baked:])
                carry_fill.extend(new_input_ids)
            else:
                carry_fill = None

        input_ids.extend(out_tail)
        input_ids.extend(new_input_ids)
        if input_ids_unpadded is not input_ids:
            input_ids_unpadded.extend(out_tail)
            input_ids_unpadded.extend(new_input_ids)
        return input_ids, input_ids_unpadded, carry_fill

    @staticmethod
    def _concat_token_arrays(
        last_req: Req, req: TokenizedGenerateReqInput, session_params
    ):
        """Copy-based assembly for non-streaming turns."""
        out_tail = Session._visible_output_ids(last_req)

        input_ids = last_req.origin_input_ids + out_tail
        if session_params.drop_previous_output:
            input_ids = last_req.origin_input_ids[:]
        if session_params.offset and session_params.offset != 0:
            input_ids = input_ids[: session_params.offset] + req.input_ids
        else:
            input_ids += req.input_ids

        input_ids_unpadded = last_req.origin_input_ids_unpadded + out_tail
        if session_params.drop_previous_output:
            input_ids_unpadded = last_req.origin_input_ids_unpadded[:]
        if session_params.offset and session_params.offset != 0:
            input_ids_unpadded = (
                input_ids_unpadded[: session_params.offset] + req.input_ids
            )
        else:
            input_ids_unpadded += req.input_ids
        return input_ids, input_ids_unpadded

    def create_req(
        self,
        req: TokenizedGenerateReqInput,
        tokenizer,
        vocab_size: int,
        eos_token_ids=None,
        disagg_mode: Optional[DisaggregationMode] = None,
        req_factory: Callable[..., Req] = Req,
        dllm_config=None,
    ):
        assert req.session_params is not None
        session_params = req.session_params

        # enforce session owner isolation before touching history, forks, or activity time
        if self.owner_digest is not None:
            caller_digest = (
                session_params.owner_digest
                if isinstance(session_params, SessionParams)
                else None
            )
            if not owner_matches(self.owner_digest, caller_digest):
                rejected = self._new_req(
                    req=req,
                    input_ids=req.input_ids,
                    input_ids_unpadded=req.input_ids,
                    session=None,
                    vocab_size=vocab_size,
                    eos_token_ids=eos_token_ids,
                    disagg_mode=disagg_mode,
                    req_factory=req_factory,
                    dllm_config=dllm_config,
                )
                rejected.tokenizer = tokenizer
                rejected.set_finish_with_abort(
                    "Unauthorized access to session.",
                    status_code=HTTPStatus.FORBIDDEN,
                    err_type="PermissionError",
                )
                return rejected

        last_req = None
        abort = False
        abort_message = ""
        if isinstance(req, TokenizedGenerateReqInput):
            token_indices_to_pool = req.token_indices_to_pool
            multi_item_delimiter_indices = req.multi_item_delimiter_indices
        else:
            token_indices_to_pool = None
            multi_item_delimiter_indices = None
        if session_params.replace:
            abort = True
            abort_message = (
                "Session replace is not supported. To branch from a turn, append "
                "with its rid; to stop a running turn first, abort it."
            )
        elif (
            token_indices_to_pool is not None
            or multi_item_delimiter_indices is not None
        ):
            abort = True
            abort_message = (
                "Prompt readouts (token_indices_to_pool, multi_item_delimiter_indices) "
                "are not supported with sessions."
            )
        elif self.streaming and (session_params.offset or 0) < 0:
            if self.eviction_state is not None:
                abort = True
                abort_message = (
                    "Attention-eviction sessions do not support negative-offset forks."
                )
            else:
                return self._create_fork_req(
                    req,
                    tokenizer=tokenizer,
                    vocab_size=vocab_size,
                    eos_token_ids=eos_token_ids,
                    disagg_mode=disagg_mode,
                    req_factory=req_factory,
                    dllm_config=dllm_config,
                )
        elif session_params.share_history and self.eviction_state is not None:
            abort = True
            abort_message = "Attention-eviction sessions do not support share_history."
        elif session_params.share_history and not self.streaming:
            abort = True
            abort_message = "Only a streaming session shares its history."
        elif session_params.share_history and not self.share_history_supported:
            abort = True
            abort_message = (
                "This model cannot share a streaming session's history "
                "(SessionParams.share_history): its recurrent state cannot be saved "
                "on the page boundaries a streaming turn crosses."
            )
        elif self.streaming:
            # Streaming sessions: only simple appends allowed; reject otherwise.
            if (
                self._released_mm_before_pos > 0
                and self._missing_reusable_prefix_for_released_mm()
            ):
                abort = True
                abort_message = (
                    "Streaming session cannot continue because its reusable KV "
                    "prefix no longer covers historical media whose features "
                    "were released."
                )
            elif self._inflight:
                abort = True
                abort_message = "Streaming session already has an active request."
            elif session_params.drop_previous_output:
                abort = True
                abort_message = (
                    "Streaming sessions do not support drop_previous_output."
                )
            elif session_params.offset and session_params.offset != 0:
                abort = True
                abort_message = (
                    "Streaming sessions do not support a positive offset; a "
                    "negative one forks the session."
                )
            elif self.turns:
                assert len(self.turns) == 1
                # Peek (don't pop) the single turn. turns is updated
                # only in finish_req after the request completes successfully.
                [last_req] = self.turns.values()
        else:
            if session_params.rid is not None:
                if session_params.rid not in self.turns:
                    abort = True
                    abort_message = "Invalid request session id"
                else:
                    last_req = self.turns[session_params.rid]
                    if not last_req.finished():
                        abort = True
                        abort_message = "Session request is appending to a request that hasn't finished."
                        logging.warning(abort_message)

        carry_fill = None
        eviction_request = None
        if self.eviction_state is not None:
            input_ids = req.input_ids
            input_ids_unpadded = input_ids
            if not abort:
                try:
                    eviction_request = self.eviction_state.prepare(
                        req.input_ids,
                        session_params.mrope_positions,
                        evict_to=session_params.evict_attention_to,
                        keep_first_token_ids=session_params.evict_attention_keep_first_token_ids,
                        prefill_only=req.sampling_params.max_new_tokens == 0,
                    )
                    input_ids = array("q", eviction_request.input_ids)
                    input_ids_unpadded = input_ids
                except ValueError as exc:
                    abort = True
                    abort_message = str(exc)
        elif (
            getattr(session_params, "evict_attention_to", None) is not None
            or getattr(session_params, "evict_attention_keep_first_token_ids", None)
            is not None
            or getattr(session_params, "mrope_positions", None) is not None
        ):
            abort = True
            abort_message = (
                "Explicit eviction/positions require an attention-eviction session."
            )
            input_ids = req.input_ids
            input_ids_unpadded = input_ids
        elif last_req is not None:
            self._strip_bos_token(req, tokenizer)
            # In-place sharing is only safe for the plain streaming append:
            # streaming sessions allow a single inflight request, last_req has
            # finished, and the committed_* lengths recorded by finish_req let
            # _share_token_arrays trim away tokens appended by an aborted turn.
            # offset / drop_previous_output rewrite history and must copy.
            can_share_token_arrays = (
                self.streaming
                and self.committed_origin_len is not None
                and not session_params.drop_previous_output
                and not (session_params.offset and session_params.offset != 0)
            )
            if can_share_token_arrays:
                input_ids, input_ids_unpadded, carry_fill = self._share_token_arrays(
                    last_req, req.input_ids
                )
            else:
                input_ids, input_ids_unpadded = self._concat_token_arrays(
                    last_req, req, session_params
                )
        else:
            input_ids = req.input_ids
            input_ids_unpadded = req.input_ids

        if not abort and len(input_ids) == 0:
            abort = True
            abort_message = (
                "A session request must contain input tokens after restoring history."
            )

        new_req = self._new_req(
            req=req,
            input_ids=input_ids,
            input_ids_unpadded=input_ids_unpadded,
            session=self,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
            disagg_mode=disagg_mode,
            req_factory=req_factory,
            dllm_config=dllm_config,
        )
        new_req.eviction_request = eviction_request
        if eviction_request is not None:
            # Eviction turns run with explicit gapped positions and retained GDN state;
            # never checkpoint their KV/state under plain token keys (even on abort).
            new_req.skip_radix_cache_insert = True
        if not abort and dllm_config is not None and not self.streaming:
            if dllm_error := dllm_config.validate_request(new_req):
                abort = True
                abort_message = dllm_error

        if last_req is not None:
            inherited = last_req.multimodal_inputs
            if session_params.offset and inherited is not None:
                kept = len(input_ids) - len(req.input_ids)
                if kept == 0:
                    inherited = None
                elif not abort and self._cuts_media(inherited, kept):
                    abort = True
                    abort_message = "A session branch cannot start inside media."
                else:
                    inherited = self._media_before(inherited, kept)
            new_req.multimodal_inputs = inherited
            new_req.media_prefix_enabled = last_req.media_prefix_enabled
            new_req.bind_multimodal_cache_namespace()
            # An offset can truncate inherited media.
            if not abort and not session_params.offset:
                new_req.inherit_mm_token_counts(last_req)
        new_req.tokenizer = tokenizer
        if carry_fill is not None:
            new_req.full_untruncated_fill_ids = carry_fill

        if abort:
            new_req.set_finish_with_abort(abort_message)
            if self.streaming:
                new_req.session = None
        elif self.streaming:
            self.last_active_time = time.monotonic()
            # turns is NOT updated here; finish_req() handles it.
            self._inflight_req = new_req
            new_req.shares_history = bool(session_params.share_history)
        else:
            self.last_active_time = time.monotonic()
            self.turns[req.rid] = new_req

        return new_req

    @staticmethod
    def _new_req(
        *,
        req: TokenizedGenerateReqInput,
        input_ids,
        input_ids_unpadded,
        session: Optional[Session],
        vocab_size: int,
        eos_token_ids,
        disagg_mode: Optional[DisaggregationMode],
        req_factory: Callable[..., Req],
        dllm_config=None,
    ) -> Req:
        return req_factory(
            rid=req.rid,
            origin_input_text=None,
            origin_input_ids=input_ids,
            origin_input_ids_unpadded=input_ids_unpadded,
            sampling_params=req.sampling_params,
            lora_id=req.lora_id,
            session=session,
            custom_logit_processor=req.custom_logit_processor,
            stream=req.stream,
            return_logprob=req.return_logprob,
            top_logprobs_num=req.top_logprobs_num,
            token_ids_logprob=req.token_ids_logprob,
            return_sampling_mask=req.return_sampling_mask,
            sampling_logprobs_mode=req.sampling_logprobs_mode,
            vocab_size=vocab_size,
            dllm_config=dllm_config,
            eos_token_ids=eos_token_ids,
            require_reasoning=req.require_reasoning,
            initial_reasoning_state=req.initial_reasoning_state,
            return_hidden_states=req.return_hidden_states,
            return_routed_experts=req.return_routed_experts,
            routed_experts_start_len=req.routed_experts_start_len,
            bootstrap_host=req.bootstrap_host,
            bootstrap_port=req.bootstrap_port,
            bootstrap_room=req.bootstrap_room,
            disagg_mode=disagg_mode,
            routed_dp_rank=req.routed_dp_rank,
            disagg_prefill_dp_rank=req.disagg_prefill_dp_rank,
            priority=req.priority,
            routing_key=req.routing_key,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            http_worker_ipc=req.http_worker_ipc,
            time_stats=req.time_stats,
            filler_seed=req.filler_seed,
        )

    def _fork_point(self, session_params) -> int:
        """Where in the session's tokens a fork continues from: ``-offset`` tokens
        before the end of finished turn ``rid``'s output."""
        if session_params.drop_previous_output or session_params.share_history:
            # A fork's KV enters the prefix cache like any sessionless request's.
            raise ValueError("A fork takes only a session's id, rid and offset.")
        if not self.turns:
            raise ValueError("Session has no finished turn to fork from.")
        [last_req] = self.turns.values()
        rid = session_params.rid
        turn = self._turn_outputs.get(last_req.rid if rid is None else rid)
        if turn is None:
            raise ValueError(f"Session has no finished turn {rid} to fork from.")
        out_start, out_end = turn
        end = out_end + session_params.offset
        if end < out_start:
            raise ValueError(
                f"A fork's offset drops tokens of its turn's output: offset "
                f"{session_params.offset} is not in [-{out_end - out_start}, -1]."
            )
        return end

    def _tokens_before(self, last_req: Req, end: int) -> array:
        """The session's tokens before ``end``: the committed history, then the
        latest turn's output."""
        if end <= self.committed_origin_len:
            return last_req.origin_input_ids[:end]
        return (
            last_req.origin_input_ids[: self.committed_origin_len]
            + last_req.output_ids[: end - self.committed_origin_len]
        )

    @staticmethod
    def _fork_media(inputs, *, end: int, fork_len: int):
        """The media before token ``end``, for a fork whose ids are ``fork_len``
        long. The fork owns the container, items and per-token metadata and
        shares only feature tensors, so its release leaves the session's media."""
        if inputs is None:
            return None
        if Session._cuts_media(inputs, end):
            raise ValueError(f"A fork cannot start inside media (token {end}).")
        kept = Session._media_before(inputs, end)
        if kept is None:
            return None
        items = []
        for item in kept.mm_items:
            if item.has_cuda_ipc_proxy():
                raise ValueError(
                    "A fork cannot share media still held by a transport proxy."
                )
            if item.session_mm_released:
                raise ValueError(
                    "A fork cannot replay media whose features were released "
                    "from the streaming session."
                )
            item = copy.copy(item)
            item.model_specific_data = dict(item.model_specific_data)
            items.append(item)
        view = replace(
            kept,
            mm_items=items,
            released_mm_before_pos=0,
            mrope_position_delta_repeated_cache=None,
            mrope_position_delta_device_cache=None,
        )
        # A sessionless request gets no session tail fill: cover the fork's own
        # ids as text.
        if view.mrope_positions is not None:
            view.mrope_positions = view.fit_mrope_positions(
                view.mrope_positions[:, :end], fork_len
            )
            view.mrope_position_delta = (
                view.mrope_positions.max() + 1 - fork_len
            ).reshape(1, 1)
        return view

    def _create_fork_req(
        self,
        req: TokenizedGenerateReqInput,
        *,
        tokenizer,
        vocab_size: int,
        eos_token_ids,
        disagg_mode: Optional[DisaggregationMode],
        req_factory: Callable[..., Req],
        dllm_config,
    ) -> Req:
        """A sessionless request that continues from a finished turn
        (`_fork_point`) with a copy of the session's tokens and its own view of
        the media, so the session goes on while it runs."""
        input_ids = input_ids_unpadded = req.input_ids
        mm_inputs = None
        abort_message = None
        try:
            end = self._fork_point(req.session_params)
            [last_req] = self.turns.values()
            self._strip_bos_token(req, tokenizer)
            input_ids = self._tokens_before(last_req, end) + req.input_ids
            # Padding gave a media turn new ids, so its unpadded ids do not line
            # up with ``end``; the fork's unpadded ids are its own input only.
            input_ids_unpadded = (
                input_ids
                if last_req.origin_input_ids_unpadded is last_req.origin_input_ids
                else req.input_ids
            )
            mm_inputs = self._fork_media(
                last_req.multimodal_inputs,
                end=end,
                fork_len=len(input_ids),
            )
        except ValueError as error:
            abort_message = str(error)

        new_req = self._new_req(
            req=req,
            input_ids=input_ids,
            input_ids_unpadded=input_ids_unpadded,
            session=None,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
            disagg_mode=disagg_mode,
            req_factory=req_factory,
            dllm_config=dllm_config,
        )
        new_req.tokenizer = tokenizer
        if abort_message is not None:
            new_req.set_finish_with_abort(abort_message)
        else:
            self.last_active_time = time.monotonic()
            new_req.inherits_session_context = True
            new_req.multimodal_inputs = mm_inputs
            new_req.bind_multimodal_cache_namespace()
        return new_req

    @staticmethod
    def _cuts_media(inputs, kept: int) -> bool:
        """Whether a cut before token ``kept`` falls inside a media item."""
        return kept < (inputs.num_image_tokens or 0) or any(
            item.offsets and item.offsets[0][0] < kept <= item.offsets[-1][1]
            for item in inputs.mm_items
        )

    @staticmethod
    def _media_before(inputs, kept: int):
        """The media before token ``kept``; the caller rejects a cut inside an item."""
        items = [
            item
            for item in inputs.mm_items
            if not item.offsets or item.offsets[0][0] < kept
        ]
        if len(items) == len(inputs.mm_items):
            return inputs
        if not items:
            return None
        branch = replace(inputs, mm_items=items)
        if inputs.image_offsets:
            # LLaVA keeps one slot per image; a kept item keeps all its slots.
            count = sum(start < kept for start in inputs.image_offsets)
            branch.image_offsets = inputs.image_offsets[:count]
            branch.image_pad_len = inputs.image_pad_len[:count]
        return branch

    def finish_req(self, req):
        """Update turns after a streaming request finishes successfully."""
        if req is not self._inflight_req:
            return
        if self.turns:
            [prev_req] = self.turns.values()
            if prev_req is not req:
                prev_req.session = None
            self.turns.clear()
        else:
            self.history_namespace = tree_namespace(req)
        self.turns[req.rid] = req
        # Confirm this req's token arrays as the session's rollback point.
        self.committed_origin_len = len(req.origin_input_ids)
        self.committed_unpadded_len = len(req.origin_input_ids_unpadded)
        self.committed_fill_len = len(req.full_untruncated_fill_ids)
        # The share path takes the same output tail into the next turn.
        self._turn_outputs[req.rid] = (
            self.committed_origin_len,
            self.committed_origin_len + len(self._visible_output_ids(req)),
        )
        if len(self._turn_outputs) > MAX_FORKABLE_TURNS:
            del self._turn_outputs[next(iter(self._turn_outputs))]
        # retraction no longer calls finish_req; keep the guard for direct unit
        # test callers that leave finished_reason=None
        if req.finished_reason is not None:
            req._session_mm_items.clear()
        self._inflight_req = None
        # start the idle timeout clock once the turn finishes
        self.last_active_time = time.monotonic()
        if (
            self.streaming
            and req.finished_reason is not None
            and self._tree_cache is not None
            and req.multimodal_inputs is not None
        ):
            reusable = self._tree_cache.streaming_session_reusable_prefix_len(
                self.session_id
            )
            if (
                isinstance(reusable, int)
                and not isinstance(reusable, bool)
                and reusable > 0
            ):
                self.release_committed_mm_features(reusable)

    def _missing_reusable_prefix_for_released_mm(self) -> bool:
        if self._slot_dropped_after_mm_release:
            return True
        if self._tree_cache is None:
            return False
        reusable = self._tree_cache.streaming_session_reusable_prefix_len(
            self.session_id
        )
        return (
            isinstance(reusable, int)
            and not isinstance(reusable, bool)
            and reusable < self._released_mm_before_pos
        )

    def release_committed_mm_features(self, committed_prefix_len: int) -> int:
        """Evict committed historical media payloads beyond this session's window.

        Only items strictly before ``committed_prefix_len`` (guaranteed to stay
        in session-owned KV on the next turn) are eligible. Because eviction
        depends only on item count and token offsets, every TP rank and PP stage
        computes the exact same release boundary.
        """
        if (
            not self.streaming
            or not self.mm_eviction_supported
            or committed_prefix_len <= 0
            or not self.turns
        ):
            return 0
        [last_req] = self.turns.values()
        mm_inputs = last_req.multimodal_inputs
        if (
            mm_inputs is None
            or not mm_inputs.has_causal_image_positions
            or mm_inputs.image_offsets is not None
            or not mm_inputs.mm_items
        ):
            return 0

        mm_items = mm_inputs.mm_items
        evict_end = len(mm_items) - self.max_retained_mm_items
        if self._next_unreleased_mm_idx >= evict_end:
            return 0

        released = 0
        for idx in range(self._next_unreleased_mm_idx, evict_end):
            item = mm_items[idx]
            if item.session_mm_released or not item.offsets:
                continue
            item_end = max(stop for _, stop in item.offsets)
            if item_end >= committed_prefix_len:
                continue
            _release_mm_item_payload(item)
            self._released_mm_before_pos = max(
                self._released_mm_before_pos, item_end + 1
            )
            released += 1

        while (
            self._next_unreleased_mm_idx < len(mm_items)
            and mm_items[self._next_unreleased_mm_idx].session_mm_released
        ):
            self._next_unreleased_mm_idx += 1

        if self._released_mm_before_pos > mm_inputs.released_mm_before_pos:
            mm_inputs.released_mm_before_pos = self._released_mm_before_pos
        return released

    def on_streaming_slot_released(self) -> None:
        """Record that a streaming slot was dropped after media payloads were evicted."""
        if self._released_mm_before_pos > 0:
            self._slot_dropped_after_mm_release = True

    def on_media_trimmed(self, mm_inputs) -> None:
        """Recompute released-media bounds after attention eviction drops tail items."""
        released_before = 0
        next_idx = 0
        if mm_inputs is not None and mm_inputs.mm_items:
            for item in mm_inputs.mm_items:
                if item.session_mm_released and item.offsets:
                    released_before = max(
                        released_before, max(stop for _, stop in item.offsets) + 1
                    )
            while (
                next_idx < len(mm_inputs.mm_items)
                and mm_inputs.mm_items[next_idx].session_mm_released
            ):
                next_idx += 1
            mm_inputs.released_mm_before_pos = released_before
        self._released_mm_before_pos = released_before
        self._next_unreleased_mm_idx = next_idx

    def abort_req(self, req: Optional[Req] = None):
        """Release only this request's ownership; preserve the last finished turn."""
        if req is None:
            req = self._inflight_req
        if req is None:
            return
        # A reservation can precede registration of the turn that owns it.
        self.abort_eviction(req)
        if req is self._inflight_req:
            self._inflight_req = None
            # start the idle timeout clock once the turn aborts
            self.last_active_time = time.monotonic()

    def abort_eviction(self, req: Req) -> None:
        """Record consumed input while the row still carries that evidence."""
        if self.eviction_state is not None and req.eviction_request is not None:
            self.eviction_state.abort(
                req.eviction_request,
                consumed=(
                    req.kv.holds_mamba
                    or req.kv.kv_committed_len
                    > req.eviction_request.previous_committed_len
                ),
            )
            req.eviction_request = None


class SessionController:
    def __init__(
        self,
        tree_cache: BasePrefixCache,
        share_history_supported: bool = False,
        mm_eviction_supported: bool = True,
        attention_eviction_supported: bool = False,
        default_streaming_timeout: Optional[float] = None,
        max_streaming_timeout: Optional[float] = None,
        max_streaming_sessions: Optional[int] = None,
        on_streaming_session_reaped: Optional[Callable[[int], None]] = None,
        on_streaming_session_cap_rejected: Optional[Callable[[int], None]] = None,
        on_streaming_session_count_change: Optional[Callable[[int], None]] = None,
    ):
        self.sessions: Dict[str, Session] = {}
        self.share_history_supported = share_history_supported
        self.mm_eviction_supported = mm_eviction_supported
        self.attention_eviction_supported = attention_eviction_supported
        self.default_streaming_timeout = default_streaming_timeout
        self.max_streaming_timeout = max_streaming_timeout
        self.max_streaming_sessions = max_streaming_sessions
        self._on_streaming_session_reaped = on_streaming_session_reaped
        self._on_streaming_session_cap_rejected = on_streaming_session_cap_rejected
        self._on_streaming_session_count_change = on_streaming_session_count_change
        self._active_streaming_sessions: int = 0
        self._last_reap_time: float = 0.0
        self.tree_cache = tree_cache

    def active_streaming_session_count(self) -> int:
        return self._active_streaming_sessions

    def _notify_streaming_session_count(self) -> None:
        if self._on_streaming_session_count_change is not None:
            self._on_streaming_session_count_change(
                self.active_streaming_session_count()
            )

    def on_cache_reset(self) -> None:
        """Notify streaming sessions that /flush_cache cleared parked KV slots."""
        for session in self.sessions.values():
            if session.streaming:
                session.on_streaming_slot_released()

    def __contains__(self, session_id: str) -> bool:
        return session_id in self.sessions

    def get(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def open(self, recv_req: OpenSessionReqInput) -> OpenSessionReqOutput:
        session_id = recv_req.session_id
        streaming = bool(recv_req.streaming)
        try:
            effective_timeout = resolve_streaming_session_timeout(
                recv_req.timeout,
                streaming=streaming,
                default_timeout=self.default_streaming_timeout,
                max_timeout=self.max_streaming_timeout,
            )
        except ValueError as exc:
            logger.warning("Invalid timeout for session %s: %s", session_id, exc)
            return OpenSessionReqOutput(
                session_id=session_id,
                success=False,
                error_code="invalid_timeout",
                error_message=str(exc),
            )
        if getattr(recv_req, "attention_eviction", False):
            from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
            from sglang.srt.runtime_context import get_disagg, get_schedule, get_spec

            spec_alg = get_spec().speculative_algorithm
            spec_ok = (
                spec_alg is None
                or SpeculativeAlgorithm.from_string(spec_alg).is_dflash()
            )
            supported = (
                streaming
                and self.attention_eviction_supported
                and isinstance(self.tree_cache, UnifiedRadixCache)
                and self.tree_cache.req_to_token_pool.holds_state_slots
                and self.tree_cache.token_to_kv_pool_allocator.state.can_resume_after_decode
                and spec_ok
                and get_schedule().disable_overlap_schedule
                and get_disagg().disaggregation_mode == "null"
            )
            if not supported:
                logger.error(
                    "Attention eviction requires a GDN recurrent MRoPE model with a "
                    "unified streaming cache, self-contained recurrent state, no disaggregation, "
                    "--disable-overlap-schedule, and either no speculation or DFLASH."
                )
                return OpenSessionReqOutput(session_id=session_id, success=False)
        if session_id in self.sessions:
            logger.warning(f"session id {session_id} already exist, cannot open.")
            return OpenSessionReqOutput(session_id=session_id, success=False)
        elif session_id is None:
            logger.warning("session id is None, cannot open.")
            return OpenSessionReqOutput(session_id=session_id, success=False)
        else:
            if streaming and self.max_streaming_sessions is not None:
                if self.active_streaming_session_count() >= self.max_streaming_sessions:
                    # reclaim any expired or deferred-close sessions before rejecting
                    self.maybe_reap(time.monotonic(), interval=0.0)
                if self.active_streaming_session_count() >= self.max_streaming_sessions:
                    if self._on_streaming_session_cap_rejected is not None:
                        self._on_streaming_session_cap_rejected(1)
                    msg = f"Maximum concurrent streaming sessions reached ({self.max_streaming_sessions})."
                    logger.warning("%s Rejecting session %s.", msg, session_id)
                    return OpenSessionReqOutput(
                        session_id=session_id,
                        success=False,
                        error_code="too_many_sessions",
                        error_message=msg,
                    )
            self.sessions[session_id] = Session(
                recv_req.capacity_of_str_len,
                session_id,
                streaming=streaming,
                timeout=effective_timeout,
                share_history_supported=self.share_history_supported,
                tree_cache=self.tree_cache,
                mm_eviction_supported=self.mm_eviction_supported,
                attention_eviction=bool(getattr(recv_req, "attention_eviction", False)),
                owner_digest=(
                    recv_req.owner_digest
                    if isinstance(recv_req, OpenSessionReqInput)
                    else None
                ),
            )
            if streaming:
                self._active_streaming_sessions += 1
                self._notify_streaming_session_count()
            log_info_on_rank0(
                logger, f"Session opened: {session_id} (active={len(self.sessions)})"
            )
            return OpenSessionReqOutput(
                session_id=session_id, success=True, timeout=effective_timeout
            )

    def close(self, recv_req: CloseSessionReqInput) -> CloseSessionReqOutput:
        session_id = recv_req.session_id
        rid = recv_req.rid if isinstance(recv_req, CloseSessionReqInput) else None
        session = self.sessions.get(session_id)
        if session is None:
            logger.warning(f"session id {session_id} does not exist, cannot delete.")
            return CloseSessionReqOutput(rid=rid, session_id=session_id, success=True)
        if session.owner_digest is not None:
            caller_digest = (
                recv_req.owner_digest
                if isinstance(recv_req, CloseSessionReqInput)
                else None
            )
            if not owner_matches(session.owner_digest, caller_digest):
                logger.warning(
                    "Unauthorized close attempt for session %s; ignoring.", session_id
                )
                return CloseSessionReqOutput(
                    rid=rid,
                    session_id=session_id,
                    success=False,
                    error_code="session_unauthorized",
                    error_message="Unauthorized access to session.",
                )
        self._close(session_id)
        return CloseSessionReqOutput(rid=rid, session_id=session_id, success=True)

    def _close(self, session_id: str):
        session = self.sessions[session_id]
        if self._has_live_readers(session):
            # A request still reads what the close frees: a streaming turn
            # decodes on the session's KV memory, or a turn that is unfinished
            # or still carried by a step holds the session's media. Mark the
            # session for deferred cleanup: the request keeps its session
            # reference so release_kv_cache takes the streaming path, and
            # maybe_reap closes the session once no request reads it.
            session.close_on_finish = True
            logger.info(
                "Deferring session close for %s (a request still reads it)",
                session_id,
            )
            return

        # No reader left -- safe to release immediately.
        if session.streaming and session.turns:
            req = next(iter(session.turns.values()))
            req.session = None

        # Release multimodal features held by session requests.
        # Session reqs skip the normal mm cleanup path (scheduler and
        # output_processor) so features stay alive until the session closes.
        seen_mm = set()
        for turn in session.turns.values():
            release_held_video_tail(turn.rid)
            mm = turn.multimodal_inputs
            if mm is not None and id(mm) not in seen_mm:
                seen_mm.add(id(mm))
                mm.release_features()
            turn.multimodal_inputs = None

        self.tree_cache.release_radix_session(session_id)
        self.tree_cache.release_session(session_id)
        del self.sessions[session_id]
        if session.streaming:
            self._active_streaming_sessions -= 1
            self._notify_streaming_session_count()
        log_info_on_rank0(
            logger, f"Session closed: {session_id} (active={len(self.sessions)})"
        )

    def maybe_reap(self, now: float, interval: float = 1.0) -> int:
        # reap sessions every second (or immediately when interval <= 0)
        if interval <= 0.0 or now - self._last_reap_time > interval:
            self._last_reap_time = now

            # Finish deferred closes for sessions no request reads anymore.
            pending = [
                sid
                for sid, session in self.sessions.items()
                if session.close_on_finish and not self._has_live_readers(session)
            ]
            for sid in pending:
                log_info_on_rank0(
                    logger, f"Deferred close ready for session {sid}, releasing."
                )
                self._close(sid)

            # A deferred close is already pending; closing it again each
            # second would only repeat its log lines.
            timed_out = [
                sid
                for sid, session in self.sessions.items()
                if session.is_timed_out() and not session.close_on_finish
            ]
            reaped_streaming = 0
            for sid in timed_out:
                log_info_on_rank0(logger, f"Session {sid} timed out, closing.")
                reaped_streaming += int(self.sessions[sid].streaming)
                self._close(sid)
            if reaped_streaming > 0 and self._on_streaming_session_reaped is not None:
                self._on_streaming_session_reaped(reaped_streaming)
            return reaped_streaming
        return 0

    @staticmethod
    def _has_live_readers(session: Session) -> bool:
        """Whether a request still reads what closing `session` frees: the
        streaming turn in flight, or a turn holding media that is unfinished or
        still carried by a step in flight."""
        return session._inflight or any(
            (not turn.finished() or turn.inflight_steps > 0)
            and turn.multimodal_inputs is not None
            for turn in session.turns.values()
        )

    @staticmethod
    def adjust_mm_offsets(
        prefix_len: int,
        image_inputs,
        padded_prompt: array,
        *,
        copy_items: bool = False,
    ):
        # Padding runs in turn-local coordinates; shift to absolute positions after it.
        if image_inputs.image_offsets:
            image_inputs.image_offsets = [
                x + prefix_len for x in image_inputs.image_offsets
            ]
        # copy items when called from scheduler ingest so PP stage 0 keeps
        # turn-local offsets on recv_req.mm_inputs when relaying to stage 1
        items = image_inputs.mm_items
        if copy_items:
            copied_items = []
            for mm_item in items:
                copied = copy.copy(mm_item)
                copied.model_specific_data = dict(mm_item.model_specific_data)
                copied_items.append(copied)
            items = image_inputs.mm_items = copied_items
        for mm_item in items:
            if (
                mm_item.is_video()
                and "pre_chunked_input_ids" in mm_item.model_specific_data
            ):
                # EVS indexes this snapshot with the absolute frame offsets below.
                mm_item.set("pre_chunked_input_ids", padded_prompt[:])
            if mm_item.offsets:
                mm_item.offsets = [
                    (start + prefix_len, end + prefix_len)
                    for start, end in mm_item.offsets
                ]
