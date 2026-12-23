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
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    OpenSessionReqInput,
    OpenSessionReqOutput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import release_held_video_tail
from sglang.srt.managers.req import Req
from sglang.srt.session.attention_eviction import AttentionEvictionState
from sglang.srt.session.streaming_session import tree_namespace
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Finished turns a streaming session can still be forked from; arbitrary.
MAX_FORKABLE_TURNS = 1024


class Session:
    def __init__(
        self,
        capacity_of_str_len: int,
        session_id: Optional[str] = None,
        streaming: bool = False,
        timeout: Optional[float] = None,
        share_history_supported: bool = False,
        attention_eviction: bool = False,
    ):
        if attention_eviction and not streaming:
            raise ValueError("Attention eviction requires a streaming session.")
        self.session_id = session_id if session_id is not None else uuid.uuid4().hex
        self.share_history_supported = share_history_supported
        self.capacity_of_str_len = capacity_of_str_len
        self.streaming = streaming
        self.timeout = timeout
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

    @property
    def _inflight(self) -> bool:
        return self._inflight_req is not None

    def is_timed_out(self) -> bool:
        if self.timeout is None:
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
        if req.mm_inputs:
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
            if self._inflight:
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
            item = copy.copy(item)
            item.model_specific_data = dict(item.model_specific_data)
            items.append(item)
        view = replace(
            kept,
            mm_items=items,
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
                last_req.multimodal_inputs, end=end, fork_len=len(input_ids)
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
        if kept < (inputs.num_image_tokens or 0):
            return True
        # Items split from one media input share a routing_group_index; reject
        # cuts between sibling slices (e.g. on inter-slice video timestamps).
        group_bounds: dict[tuple[object, int], list[int]] = {}
        for item in inputs.mm_items:
            if not item.offsets:
                continue
            start, end = item.offsets[0][0], item.offsets[-1][1]
            if start < kept <= end:
                return True
            if item.routing_group_index is not None:
                key = (item.modality, item.routing_group_index)
                bounds = group_bounds.get(key)
                if bounds is None:
                    group_bounds[key] = [start, end]
                else:
                    bounds[0] = min(bounds[0], start)
                    bounds[1] = max(bounds[1], end)
        return any(start < kept <= end for start, end in group_bounds.values())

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
        self._inflight_req = None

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
        attention_eviction_supported: bool = False,
    ):
        self.sessions: Dict[str, Session] = {}
        self.share_history_supported = share_history_supported
        self.attention_eviction_supported = attention_eviction_supported
        self._last_reap_time: float = 0.0
        self.tree_cache = tree_cache

    def __contains__(self, session_id: str) -> bool:
        return session_id in self.sessions

    def get(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def open(self, recv_req: OpenSessionReqInput) -> OpenSessionReqOutput:
        session_id = recv_req.session_id
        if getattr(recv_req, "attention_eviction", False):
            from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
            from sglang.srt.runtime_context import get_disagg, get_schedule, get_spec

            spec_alg = get_spec().speculative_algorithm
            spec_ok = (
                spec_alg is None
                or SpeculativeAlgorithm.from_string(spec_alg).is_dflash()
            )
            supported = (
                bool(recv_req.streaming)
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
            self.sessions[session_id] = Session(
                recv_req.capacity_of_str_len,
                session_id,
                streaming=bool(recv_req.streaming),
                timeout=recv_req.timeout,
                share_history_supported=self.share_history_supported,
                attention_eviction=bool(getattr(recv_req, "attention_eviction", False)),
            )
            log_info_on_rank0(
                logger, f"Session opened: {session_id} (active={len(self.sessions)})"
            )
            return OpenSessionReqOutput(session_id=session_id, success=True)

    def close(self, recv_req: CloseSessionReqInput):
        session_id = recv_req.session_id
        if session_id not in self.sessions:
            logger.warning(f"session id {session_id} does not exist, cannot delete.")
        else:
            self._close(session_id)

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
        log_info_on_rank0(
            logger, f"Session closed: {session_id} (active={len(self.sessions)})"
        )

    def maybe_reap(self, now: float, interval: float = 1.0):
        # reap sessions every second
        if now - self._last_reap_time > interval:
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
            for sid in timed_out:
                log_info_on_rank0(logger, f"Session {sid} timed out, closing.")
                self._close(sid)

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
    def adjust_mm_offsets(prefix_len: int, image_inputs, padded_prompt: array):
        # Padding runs in turn-local coordinates; shift to absolute positions after it.
        if image_inputs.image_offsets:
            image_inputs.image_offsets = [
                x + prefix_len for x in image_inputs.image_offsets
            ]
        for mm_item in image_inputs.mm_items:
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
