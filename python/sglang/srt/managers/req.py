from __future__ import annotations

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The per-request objects of the scheduler: `Req` and its logprob and KV state."""

import copy
import dataclasses
import hashlib
import logging
import re
import weakref
from array import array
from concurrent.futures import Future
from enum import Enum, auto
from functools import cached_property
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.disaggregation.base import BaseKVSender
from sglang.srt.disaggregation.kv_events import (
    _encode_bidir_extra_key,
    _escape_causal_extra_key,
    _unescape_causal_extra_key,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.dllm.mixin.req import ReqDllmMixin
from sglang.srt.environ import envs
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.kv_hints import KvHintsEnvelope
from sglang.srt.managers.mm_cache_proof import (
    MM_PAGE_NAMESPACE,
    MM_PAGE_PROOF_NAMESPACE,
    MediaCacheProof,
)
from sglang.srt.managers.mm_prefix_key import media_prefix_for_prompt
from sglang.srt.managers.mm_schedule import release_held_video_tail
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
    FINISHED_MATCHED_REGEX,
    BaseFinishReason,
    InitialReasoningState,
    InitialReasoningStateType,
    MultimodalDataItem,
    MultimodalInputs,
    ReturnHiddenStatesMode,
    SamplingLogprobsMode,
    get_return_hidden_states_mode,
    media_kv_namespace_identities,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    TreeLock,
)
from sglang.srt.mem_cache.common import (
    RetractionBackup,
    backup_to_cpu,
    match_kv_cache,
    restore_from_cpu,
)
from sglang.srt.mem_cache.mongrelkv import (
    MONGRELKV_CACHE_NAMESPACE,
    MongrelKvRequestPlan,
    escape_standard_cache_salt,
)
from sglang.srt.mem_cache.prefill_match import MatchScope, PrefixMatchMode
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    DPControllerReqTimeStats,
    SchedulerReqTimeStats,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_serving, get_spec
from sglang.srt.sampling.logit_bias import LogitBiasEntries
from sglang.srt.sampling.sampling_mask import SamplingMaskRows
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher
from sglang.srt.utils.weight_versions import (
    WeightVersionEvent,
    WeightVersionSpans,
)

if TYPE_CHECKING:
    from sglang.srt.dllm.config import DllmConfig
    from sglang.srt.kv_canary.prefix import ExpectedPrefix
    from sglang.srt.managers.scheduler_components.request_list import ReqList
    from sglang.srt.mem_cache.storage_prefetch import StagedPrefetchPlan
    from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import UocrReqState
    from sglang.srt.sampling.custom_logit_processor import PageGuardState
    from sglang.srt.session.session_controller import Session
    from sglang.srt.session.streaming_session import SessionCut

logger = logging.getLogger(__name__)

# Consecutive refused host load-backs, with no device state to fall back on,
# before a queued request matches from root and recomputes its prefix.
LOAD_BACK_REFUSAL_LIMIT = 3


class RetractionAction(Enum):
    KEEP_OUTPUT = auto()
    RESTART_GENERATION = auto()
    ABORT = auto()


@dataclasses.dataclass(slots=True, kw_only=True)
class ReqLogprob:
    top_logprobs_num: int
    token_ids_logprob: Optional[List[int]]
    token_ids_logprob_rows: Optional[List[List[int]]] = None
    # Chooses the top_logprobs_num candidates of each input position in place
    # of top-k (InputLogprobProcessor.select_input_candidates); set by a
    # _create_generation_req override. Output positions keep top-k.
    input_candidate_selector: Optional[Any] = None
    input_token_logprobs_val: Optional[List[float]] = None
    input_token_logprobs_idx: Optional[List[int]] = None
    input_top_logprobs_val: Optional[List[List[float]]] = None
    input_top_logprobs_idx: Optional[List[List[int]]] = None
    # Flat replacements for the rows above (see
    # build_flat_top_logprobs_arrays); when set, the nested rows are
    # emptied and the arrays ship instead.
    input_top_logprobs_val_flat: Optional[np.ndarray] = None
    input_top_logprobs_idx_flat: Optional[np.ndarray] = None
    input_top_logprobs_flat_null_prefix: Optional[int] = None
    # float32 [rows, k] weights of an input candidate selector's candidates:
    # one row per non-null entry of input_top_logprobs_val.
    input_top_logprobs_weights: Optional[np.ndarray] = None
    input_logprob_columns: Optional[dict[str, np.ndarray]] = None
    input_token_ids_logprobs_val: Optional[List[List[float]]] = None
    input_token_ids_logprobs_idx: Optional[List[List[int]]] = None
    output_token_logprobs_val: Optional[list] = None
    output_token_logprobs_idx: Optional[list] = None
    output_top_logprobs_val: Optional[list] = None
    output_top_logprobs_idx: Optional[list] = None
    # Can contain either lists or GPU tensors (delayed copy optimization for prefill-only scoring)
    output_token_ids_logprobs_val: Optional[List[Union[List[float], torch.Tensor]]] = (
        None
    )
    output_token_ids_logprobs_idx: Optional[list] = None

    def reset_output(self) -> None:
        self.output_token_logprobs_val = []
        self.output_token_logprobs_idx = []
        self.output_top_logprobs_val = []
        self.output_top_logprobs_idx = []
        self.output_token_ids_logprobs_val = []
        self.output_token_ids_logprobs_idx = []

    @property
    def scores_input_token_ids(self) -> bool:
        return (
            self.token_ids_logprob is not None
            or self.token_ids_logprob_rows is not None
        )


@dataclasses.dataclass(slots=True, kw_only=True)
class ReqKvInfo:
    # Device KV a request holds outside the prefix cache. Always present on the Req;
    # whether any KV is held is `holds_kv` (a row is registered).
    # Match observations and scheduling state stay on the Req itself.
    req_pool_idx: Optional[int] = None  # req_to_token row, the register for the slots

    # The request's own KV is [cache_protected_len, kv_allocated_len). Only the
    # methods below write the lengths.
    cache_protected_len: int = 0  # Tree cache owns [0, here) (matched or inserted)
    # This request already inserted [0, here) into the tree; later inserts count
    # a hit only on the nodes past it, so a request counts each node once.
    cache_inserted_len: int = 0
    # Since its owner last reset it to None: whether an insert pointed the row
    # past cache_protected_len at the tree's slots, freeing its own (or could
    # not tell); False only once an insert reported that it did not.
    row_rebound: Optional[bool] = None
    # IndexShare snapshot: first page, source, start in out_cache_loc (None
    # for a compact copy), and number of full pages before radix insertion.
    dsa_prefill_slots: Optional[tuple[int, torch.Tensor, Optional[int], int]] = None
    kv_committed_len: int = 0  # KV content committed up to here, <= kv_allocated_len
    kv_allocated_len: int = 0

    # Each window's slots in [window_dead_lo(page_size), get_evicted_seqlen(its
    # sub-pool)) are freed; every window keeps its own cursor, by sub-pool name.
    window_evict_floor: int = 0  # [0, here) never window-evicted (prefill-aware SWA)
    window_evicted_seqlens: dict[str, int] = dataclasses.field(default_factory=dict)
    # Window rows the request still owns below a window's cursor: the window
    # behind each interior resume point of an unpublished span.
    # Per sub-pool, ascending disjoint
    # half-open [start, end) row positions; they go to the tree with the point
    # or back to the allocator (`UnifiedRadixCache`), never by the cursor.
    retained_windows: dict[str, list[tuple[int, int]]] = dataclasses.field(
        default_factory=dict
    )

    # Host-side KV backup the request holds across a retraction (unified cache).
    retraction_backup: Optional[RetractionBackup] = None
    # Finish event of a restore whose host-to-device copy may still be writing
    # this row's pages (unified cache); a host-received request joins a decode
    # batch once it has completed on every rank that shares the request (under PP,
    # admission waits for it), and freeing the row waits for it.
    restore_done_event: Optional[Any] = None

    # Mamba state: an independent resource; whether it is held is `holds_mamba`.
    mamba_pool_idx: Optional[torch.Tensor] = None  # shape (1)
    mamba_ping_pong_track_buffer: Optional[torch.Tensor] = None  # shape (2)
    # Per entry of the ping-pong buffer: True where it holds no slot (-1).
    mamba_ping_pong_empty: Optional[list[bool]] = None
    mamba_next_track_idx: Optional[int] = None  # 0 or 1
    mamba_last_track_idx: Optional[int] = None  # 0 or 1
    # Seq len of the last cached mamba state
    mamba_last_track_seqlen: Optional[int] = None
    # Seq len of the other ping-pong slot's state. None means what is in
    # that slot cannot be named (never written, donated, freed).
    mamba_prev_track_seqlen: Optional[int] = None
    # Deferred COW: source mamba pool index from radix cache node (copy on forward stream)
    mamba_cow_src_index: Optional[torch.Tensor] = None
    # Deferred clear: newly allocated mamba slot needs zeroing on forward stream
    mamba_needs_clear: bool = False
    # Depth in the working slot until the first extend after a layer-wise load.
    mamba_linker_prefix_len: int = 0
    # Prefix restored into this row by the external linker; skipped on offload.
    linker_loaded_prefix_len: int = 0

    def window_dead_lo(self, page_size: int) -> int:
        # Lowest position this request may free itself in any window: above the
        # tree-owned prefix and above the eviction shield, page-aligned upward.
        lo = max(self.cache_protected_len, self.window_evict_floor)
        if page_size > 1 and lo > self.cache_protected_len:
            lo = ceil_align(lo, page_size)
        return lo

    @property
    def holds_kv(self) -> bool:
        return self.req_pool_idx is not None

    @property
    def can_reuse_row(self) -> bool:
        """Attention eviction may leave an empty tail with live recurrent state."""
        return self.kv_allocated_len > 0 or (
            self.holds_mamba and not self.mamba_needs_clear
        )

    @property
    def holds_mamba(self) -> bool:
        return self.mamba_pool_idx is not None

    @property
    def is_kv_released(self) -> bool:
        return self.kv_allocated_len == 0 and self.max_evicted_seqlen == 0

    @property
    def max_evicted_seqlen(self) -> int:
        return max(self.window_evicted_seqlens.values(), default=0)

    def get_evicted_seqlen(self, sub_pool: str) -> int:
        return self.window_evicted_seqlens.get(sub_pool, 0)

    def set_evicted_seqlen(self, sub_pool: str, length: int) -> None:
        self.window_evicted_seqlens[sub_pool] = length

    def evicted_seqlens(self) -> dict[str, int]:
        """Every window's cursor by sub-pool name, as a copy."""
        return dict(self.window_evicted_seqlens)

    def clamp_evicted_seqlens(self, length: int) -> None:
        for sub_pool, cursor in self.window_evicted_seqlens.items():
            self.window_evicted_seqlens[sub_pool] = min(cursor, length)

    def retained_window_ranges(self, sub_pool: str) -> list[tuple[int, int]]:
        return list(self.retained_windows.get(sub_pool, ()))

    def add_retained_window(self, sub_pool: str, start: int, end: int) -> None:
        """Hold [start, end); a range abutting a held one joins it."""
        ranges = self.retained_windows.setdefault(sub_pool, [])
        assert all(e <= start or end <= s for s, e in ranges), (
            f"retained window [{start}, {end}) overlaps {ranges}"
        )
        for i, (s, e) in enumerate(ranges):
            if e == start:
                start = s
                ranges.pop(i)
                break
        for i, (s, e) in enumerate(ranges):
            if s == end:
                end = e
                ranges.pop(i)
                break
        ranges.append((start, end))
        ranges.sort()

    def drop_retained_window(self, sub_pool: str, start: int, end: int) -> None:
        self.retained_windows[sub_pool].remove((start, end))

    def mark_kv_released(self) -> None:
        assert not any(self.retained_windows.values()), (
            f"releasing a row that still owns retained windows {self.retained_windows}"
        )
        self.kv_allocated_len = 0
        self.dsa_prefill_slots = None
        self.window_evicted_seqlens.clear()
        self.retained_windows.clear()

    def set_row_len(self, end: int) -> None:
        """The row holds exactly [0, end), all of it committed."""
        self.kv_allocated_len = end
        self.kv_committed_len = end

    def allocate_decode(self, num_tokens: int) -> None:
        """A decode step holds num_tokens more slots and commits them at
        allocation, before the step runs."""
        self.kv_allocated_len += num_tokens
        self.kv_committed_len += num_tokens

    def allocate_spec_decode(self, end: int) -> None:
        """A speculative step holds at least [0, end) and commits nothing; a
        reservation an earlier step left past end stays."""
        self.kv_allocated_len = max(self.kv_allocated_len, end)

    def allocate_prealloc(self, fill_len: int) -> None:
        """PD decode: the preallocated row holds [0, fill_len)."""
        self.kv_allocated_len = fill_len

    def commit_prealloc(self, fill_len: int) -> None:
        """PD decode: [0, fill_len) counts as committed, since the prefill
        node computes it and the transfer writes its KV."""
        self.kv_committed_len = fill_len

    def commit_decode(self, num_tokens: int) -> None:
        """num_tokens more decode tokens (a verify's accepted run) are committed."""
        self.kv_committed_len += num_tokens

    def commit_finished(self, end: int) -> None:
        """A finished turn kept by a streaming session commits up to end,
        capped at what the row holds."""
        self.kv_committed_len = min(end, self.kv_allocated_len)

    def for_admission(self) -> ReqKvInfo:
        """An independent length and window view. Slot ids stay read-only."""
        return dataclasses.replace(
            self,
            window_evicted_seqlens=self.window_evicted_seqlens.copy(),
            mamba_ping_pong_empty=(
                None
                if self.mamba_ping_pong_empty is None
                else self.mamba_ping_pong_empty.copy()
            ),
        )

    def truncate(self, end: int) -> None:
        """The row keeps at most [0, end): every length past end drops to it."""
        self.kv_allocated_len = min(self.kv_allocated_len, end)
        self.kv_committed_len = min(self.kv_committed_len, end)
        assert all(e <= end for r in self.retained_windows.values() for _, e in r), (
            f"truncating to {end} below retained windows {self.retained_windows}"
        )
        self.clamp_evicted_seqlens(end)

    def protect_prefix(self, length: int) -> None:
        """The tree owns [0, length) of the row; the request frees only past it."""
        self.cache_protected_len = length

    def record_insert(self, length: int, matched_len: Optional[int] = None) -> None:
        """The request inserted [0, length) into the tree; a shorter insert
        than an earlier one leaves the record as it is. ``matched_len``: the
        prefix the tree already held (None: not reported); past
        cache_protected_len the row then names the tree's slots."""
        self.cache_inserted_len = max(self.cache_inserted_len, length)
        rebound = matched_len is None or matched_len > self.cache_protected_len
        self.row_rebound = bool(self.row_rebound) or rebound

    def clear_tree_prefix(self) -> None:
        """The tree owns none of the row and the request inserted none of it."""
        self.cache_protected_len = 0
        self.cache_inserted_len = 0

    def shield_window_prefill(self, extend_end: int) -> None:
        """Prefill-aware windows: no window evicts [0, extend_end)."""
        self.window_evict_floor = extend_end

    def reset_for_retract(self) -> None:
        """A retracted request, its row already released, starts over: the tree
        prefix, the committed length and the mamba state are reset."""
        assert not self.holds_kv, "expect it is already released"
        self.clear_tree_prefix()
        self.mamba_pool_idx = None
        self.mamba_ping_pong_track_buffer = None
        self.mamba_ping_pong_empty = None
        self.mamba_next_track_idx = None
        self.mamba_last_track_idx = None
        self.mamba_last_track_seqlen = None
        self.mamba_prev_track_seqlen = None
        self.mamba_cow_src_index = None
        self.mamba_needs_clear = False
        self.mamba_linker_prefix_len = 0
        self.linker_loaded_prefix_len = 0
        self.kv_committed_len = 0


class Req(ReqDllmMixin):
    """The input and output status of a request."""

    # The scheduler list holding the request; `ReqList` keeps it.
    owner_list: Optional[ReqList] = None
    dllm_config: Optional[DllmConfig] = None
    eviction_request: Optional[Any] = None

    def __init__(
        self,
        rid: str,
        origin_input_text: str,
        origin_input_ids: array[int],
        sampling_params: SamplingParams,
        return_logprob: bool = False,
        top_logprobs_num: int = 0,
        dllm_config: Optional[DllmConfig] = None,
        token_ids_logprob: List[int] = None,
        return_sampling_mask: bool = False,
        sampling_logprobs_mode: SamplingLogprobsMode = "selected",
        return_flat_raw_top_logprobs: bool = False,
        stream: bool = False,
        origin_input_ids_unpadded: Optional[array[int]] = None,
        lora_id: Optional[str] = None,
        input_embeds: Optional[List[List[float]]] = None,
        positional_embed_overrides: Optional[PositionalEmbeds] = None,
        token_type_ids: List[int] = None,
        session: Optional[Session] = None,
        custom_logit_processor: Optional[str] = None,
        require_reasoning: bool = False,
        initial_reasoning_state: Optional[InitialReasoningStateType] = None,
        return_hidden_states: ReturnHiddenStatesMode = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        return_indexer_topk: bool = False,
        eos_token_ids: Optional[Set[int]] = None,
        bootstrap_host: Optional[str] = None,
        bootstrap_port: Optional[int] = None,
        bootstrap_room: Optional[int] = None,
        disagg_mode: Optional[DisaggregationMode] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        kv_hints: Optional[KvHintsEnvelope] = None,
        vocab_size: Optional[int] = None,
        priority: Optional[int] = None,
        metrics_collector: Optional[SchedulerMetricsCollector] = None,
        extra_key: Optional[str] = None,
        routing_key: Optional[str] = None,
        dimensions: Optional[int] = None,
        encoding_format: Optional[str] = None,
        http_worker_ipc: Optional[str] = None,
        time_stats: Optional[
            Union[APIServerReqTimeStats, DPControllerReqTimeStats]
        ] = None,
        return_pooled_hidden_states: bool = False,
        multi_item_delimiter_indices: Optional[List[int]] = None,
        token_indices_to_pool: Optional[List[int]] = None,
        decision_layout: Optional[List[int]] = None,
        session_id: Optional[str] = None,
        cache_salt: Optional[str] = None,
        filler_seed: Optional[int] = None,
        *,
        bidir_prefix_len: int = -1,
        mongrel_kv_plan: Optional[MongrelKvRequestPlan] = None,
        allow_mongrel_kv_radix_cache: bool = False,
    ):
        # Input and output info
        self.rid = rid
        self.cache_request_handle = CacheRequestHandle(rid=rid, attempt_id=0)
        self.mongrel_kv_plan: Optional[MongrelKvRequestPlan] = mongrel_kv_plan
        self.mongrel_kv_prefix_len: int = (
            mongrel_kv_plan.total_injected_tokens if mongrel_kv_plan is not None else 0
        )
        self.allow_mongrel_kv_radix_cache: bool = bool(
            allow_mongrel_kv_radix_cache
            and mongrel_kv_plan is not None
            and getattr(mongrel_kv_plan, "is_pure_attention_mkkv", False)
            and not getattr(mongrel_kv_plan, "has_hybrid_state", False)
        )
        self.mongrel_kv_inject_start_pos: int = 0
        self.mongrel_kv_injected: bool = False
        self.mongrel_kv_prefix_slots: Optional[torch.Tensor] = None
        if mongrel_kv_plan is not None and mongrel_kv_plan.total_injected_tokens > 0:
            prefix_zeros = array("q", [0] * mongrel_kv_plan.total_injected_tokens)
            origin_input_ids = prefix_zeros + (
                origin_input_ids
                if isinstance(origin_input_ids, array)
                else array("q", origin_input_ids)
            )
            if origin_input_ids_unpadded:
                origin_input_ids_unpadded = prefix_zeros + (
                    origin_input_ids_unpadded
                    if isinstance(origin_input_ids_unpadded, array)
                    else array("q", origin_input_ids_unpadded)
                )
        self.origin_input_ids = origin_input_ids
        self.origin_input_ids_unpadded = (
            origin_input_ids_unpadded
            if origin_input_ids_unpadded
            else self.origin_input_ids
        )  # Before image padding
        # Full untruncated sequence: origin + output (+ DLLM mask block).
        # Kept in sync by refresh_fill_ids; admission only updates
        # extend_end, never mutates this array's length.
        self.full_untruncated_fill_ids = array("q")
        # This round extends fill ids [prefix_len, extend_end).
        self.extend_end: Optional[int] = None

        self.session = session
        # SessionParams.share_history, unless the turn left its session's key
        # namespace (settled at match).
        self.shares_history = False
        # A sessionless request (a fork) whose ids start with a streaming
        # session's context it did not send.
        self.inherits_session_context = False
        # media added by this turn, excluding the session's borrowed history
        self._session_mm_items: List[MultimodalDataItem] = []
        self.session_id = session_id
        # Used by the session radix cache to reject registration after a close/reopen.
        self.session_generation: Optional[int] = None
        self.input_embeds = input_embeds
        self.positional_embed_overrides = positional_embed_overrides
        self.multi_item_delimiter_indices = multi_item_delimiter_indices
        self.token_indices_to_pool = token_indices_to_pool
        self.bidir_prefix_len = bidir_prefix_len
        self.decision_layout = decision_layout

        # For req-level memory management
        self.kv = ReqKvInfo()

        # Full-KV-derived boundary whose SWA window should be inserted after
        # the current prefill pass.
        self.swa_branching_seqlen: Optional[int] = None
        self.swa_checkpoint_hint: Optional[int] = None

        # for cross-encoder model
        self.token_type_ids = token_type_ids

        # The index of the extend / decode batch
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0

        # For multi-http worker
        self.http_worker_ipc = http_worker_ipc

        # Require reasoning for the request
        self.require_reasoning = require_reasoning
        self.initial_reasoning_state: Optional[InitialReasoningStateType] = (
            initial_reasoning_state
        )

        # The request clips its limits in place; the incoming params stay as
        # received, since pipeline stages relay them onward.
        sampling_params = copy.copy(sampling_params)
        # Only custom logit processors read "__req__", and the reference is weak
        # so the request still dies by refcount.
        if custom_logit_processor is not None and isinstance(
            sampling_params.custom_params, dict
        ):
            sampling_params.custom_params = sampling_params.custom_params | {
                "__req__": weakref.proxy(self)
            }
        self.sampling_params = sampling_params
        self.eviction_request = None
        # Seed this row samples with in a seeded batch when it has no sampling_seed.
        self.filler_seed = filler_seed
        # Index in the sampling params pool's PenaltyStatePool, held while the
        # request uses a penalty; a retraction keeps it.
        self.penalty_index: Optional[int] = None
        self.custom_logit_processor = custom_logit_processor
        # Unlimited-OCR v2 split-document window state; None for other requests.
        self.uocr_doc: Optional[UocrReqState] = None
        self.return_hidden_states = return_hidden_states
        self.return_hidden_states_mode = get_return_hidden_states_mode(
            return_hidden_states
        )

        # Extra key for caller-defined request classification.
        if lora_id is not None:
            extra_key = (
                extra_key or ""
            ) + lora_id  # lora_id is concatenated to the extra key

        if bidir_prefix_len >= 0:
            # State KV depends on the whole state block, so states never share radix nodes.
            state_hash = hashlib.sha256(
                array("q", origin_input_ids[:bidir_prefix_len]).tobytes()
            ).hexdigest()
            extra_key = _encode_bidir_extra_key(
                state_hash=state_hash, caller_key=extra_key
            )
        else:
            extra_key = _escape_causal_extra_key(extra_key)

        self.extra_key = extra_key
        self._user_cache_salt = cache_salt or None
        self.mm_cache_proof: Optional[MediaCacheProof] = None
        self.media_prefix_enabled = False
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        self.lora_id = lora_id
        self.routing_key = routing_key

        # Check finish
        self.tokenizer = None
        self._cached_stop_token_ids: Optional[frozenset[int]] = None
        self._stop_ids_tokenizer = None
        self._stop_ids_sampling_params = None
        self.finished_reason: Optional[BaseFinishReason] = None
        # Whether this request has finished output
        self.finished_output = None
        # Set by exit_ledger (CI only).
        self.exit_via: Optional[str] = None
        self.send_via: Optional[str] = None
        # Owned by Scheduler.defer_response until its completion is retired.
        self.defer_output = False
        # If we want to abort the request in the middle of the event loop,
        # call request_finish instead of finish_outside_step.
        # Note: We should never set finished_reason in the middle, the req will get filtered and never respond
        self.to_finish: Optional[BaseFinishReason] = None
        self.stream = stream
        self.eos_token_ids = eos_token_ids
        self.vocab_size = vocab_size
        self.priority = priority

        # For multimodal inputs
        self.multimodal_inputs: Optional[MultimodalInputs] = None
        # Raw client ids are not range-checked and may hold sentinel ids without media.
        self.bind_multimodal_cache_namespace()
        # Pre-computed multimodal prompt token counts; populated on the prefill
        # node and transferred to decode via the metadata buffer in disagg (PD) mode.
        self.mm_image_tokens: int = 0
        self.mm_audio_tokens: int = 0
        self.mm_video_tokens: int = 0
        self.mm_token_counts_ready: bool = False

        # Prefix info
        # Tokens [0, prefix_len) are already in the row, or, before allocation,
        # on the path to last_node; the next extend starts at prefix_len.
        self.prefix_len: int = 0
        # TODO(ispobock): rename to last_device_node
        self.last_node: Any = None
        self.session_cut: Optional[SessionCut] = None
        self.last_host_node: Any = None
        self.best_match_node: Any = None
        # Per-component host hit lengths split off from host_hit_length:
        self.host_hit_length = 0
        # Host-hit tokens per window sub-pool.
        self.matched_window_host_hit_lengths: Mapping[str, int] = {}
        self.mamba_host_hit_length = 0
        # See LOAD_BACK_REFUSAL_LIMIT; a load or a retraction starts it over.
        self.load_back_refusals = 0
        # PP external linker: the prefix PP0 found restorable on every stage,
        # which later stages reuse instead of probing the store. None outside PP.
        self.external_cache_hit_length: Optional[int] = None
        self.pp_external_boundary_frozen = False
        # Where the part of that prefix PP0 found in the store starts, or None.
        self.external_cache_store_start: Optional[int] = None
        # Prefix end whose load verdict the PP ring still owes this request.
        self.pp_linker_verdict_end = 0
        self.pp_linker_verdict_pending = False
        # The branching point seqlen to track mamba state. If set, given by prefix
        # match, it will be the tracked seqlen in the ping pong buffer for the
        # right prefill pass.
        self.mamba_branching_seqlen: Optional[int] = None
        # Total cached prefix length (on-device prefix_len + host_hit_length),
        # capped at the max allowed prefix. Set during prefix matching at schedule
        # time and used to estimate uncached tokens / sort by longest prefix for
        # load reporting.
        self.num_matched_prefix_tokens = 0
        # Prefix end restorable from the external store, looked up once for ranking.
        self.external_hit_end: Optional[int] = None
        # gamma-Ada step clock when a sort pass first saw it (tp or pp > 1); kept on retraction.
        self.uniboost_first_seen_step: Optional[int] = None
        # Tokens loaded from storage backend (L3) during prefetch for this request
        self.storage_hit_length = 0
        self.storage_hit_start: Optional[int] = None
        # FULL host-hit tokens actually spliced to device by init_load_back at
        # admission; less than host_hit_length when the load-back was declined
        # or the staged splice dropped (that shortfall is re-prefilled).
        self.host_loaded_length = 0
        # Buffer-mode host memory is transport staging, not an L2 cache tier.
        self.host_hit_is_storage = False
        self.storage_prefetch_retry_attempts = 0
        self.staged_prefetch_plan: Optional[StagedPrefetchPlan] = None
        # The tree lock this request holds; None while it runs on a session
        # slot's record or holds no lock.
        self.lock: Optional[TreeLock] = None
        # Device/host prefix used to plan the latest L3 lookup. Admission uses
        # it to detect newly exposed storage demand after queue-time eviction.
        self.storage_prefetch_last_match_len: Optional[int] = None
        # Logical-page KV sharding: rotation base of the chain this request
        # extends (owner of position-page P is (base + P) % shard_size).
        # Refreshed at every sharded alloc — read through last_node, or drawn
        # least-full for a new chain — and consumed by the radix insert to
        # stamp new tree nodes. Allocation itself must NOT read it back when
        # a tree node is available (the checkpoint dedup rebind
        # would make it stale); the only allocation-time reader is the
        # radix-disabled fallback, which keeps no nodes past the root and has
        # no rebind.
        self.kv_rotation_base: Optional[int] = None

        # The launched steps carrying this request whose results are not
        # processed yet.
        self.inflight_steps = 0

        # For retraction
        self.is_retracted = False
        # Indicates if the req has ever been retracted.
        self.retracted_stain = False

        self.prefill_weight_versions: Optional[WeightVersionSpans] = None

        # Incremental streamining
        self.send_token_offset: int = 0
        # Whether the DetokenizeHeader went out, so the detokenizer holds its state.
        self.detokenize_header_sent = False
        # TODO (Byron): send_output_token_logprobs_offset and send_token_offset can be different in disaggregation mode
        # because the decode server does not have the first output token logprobs
        self.send_output_token_logprobs_offset: int = 0

        # Logprobs (arguments)
        self.return_logprob = return_logprob
        # Start index to compute logprob from.
        self.logprob_start_len = 0
        self.logprob = ReqLogprob(
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
        )
        self.return_sampling_mask = return_sampling_mask
        self.sampling_logprobs_mode = sampling_logprobs_mode
        self.return_flat_raw_top_logprobs = return_flat_raw_top_logprobs

        # Logprobs (return values)
        # True means the input logprob has been already sent to detokenizer.
        self.input_logprob_sent: bool = False
        # Temporary holder to store input_token_logprobs.
        self.input_token_logprobs: Optional[List[Tuple[int]]] = None
        self.temp_input_top_logprobs_val: Optional[List[torch.Tensor]] = None
        self.temp_input_top_logprobs_idx: Optional[List[int]] = None
        self.temp_input_top_logprobs_weights: Optional[List] = None
        self.temp_input_logprob_columns: Optional[dict[str, list]] = None
        self.temp_input_token_ids_logprobs_val: Optional[List[float]] = None
        self.temp_input_token_ids_logprobs_idx: Optional[List[int]] = None

        self._init_generation()

        # capture routed experts
        self.return_routed_experts = return_routed_experts
        self.routed_experts_start_len = routed_experts_start_len
        self.routed_experts: Optional[torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, topk)
        )

        self.return_indexer_topk = return_indexer_topk
        self.indexer_topk: Optional[torch.Tensor] = (
            None  # cpu tensor: shape (seqlen, num_indexer_layers, index_topk)
        )
        # Embedding (return values)
        self.embedding = None

        # Constrained decoding
        self.grammar_key: Optional[Tuple[str, str]] = None
        self.grammar: Optional[Union[BaseGrammarObject, Future[BaseGrammarObject]]] = (
            None
        )
        self._initial_grammar: Optional[BaseGrammarObject] = None
        self.grammar_wait_ct = 0

        # The number of cached tokens that were already cached in the KV cache
        self.cached_tokens = 0
        self.already_computed = 0

        # Detailed breakdown of cached tokens by source (for HiCache)
        self.cached_tokens_device = 0  # Tokens from device cache (GPU)
        self.cached_tokens_host = 0  # Tokens from host cache (CPU memory)
        self.cached_tokens_storage = 0  # Tokens from L3 storage backend
        self._cache_breakdown_computed = (
            False  # Track if breakdown was already computed
        )

        # Per-request count of verification forward passes.
        self.spec_verify_ct = 0
        self.spec_target_only_ct = 0

        # Per-request count of accepted draft tokens (excludes the bonus token).
        self.spec_num_correct_drafts = 0

        self.spec_num_block_accept_tokens = 0

        self.spec_num_cap_tokens = 0

        # Acceptance histogram for speculative decoding.
        # List index = number of accepted tokens in a step, List value = count of steps with that many accepted tokens.
        # Example: histogram[0] = 5 means 5 steps with 0 accepted tokens, histogram[3] = 10 means 10 steps with 3 accepted tokens.
        self.spec_correct_drafts_histogram: List[int] = []

        self.spec_cap_lens_histogram: List[int] = []

        # The number of times this request has been retracted / preempted.
        self.canary_prefix: ExpectedPrefix | None = None
        self.session_kv_end: int | None = None
        self.retraction_count = 0
        self.retraction_mb_id = None

        # The retraction_count of the last RequestOutputStats sent; None before
        # the first output.
        self.request_stats_retraction_count: Optional[int] = None

        # For observability
        self.metrics_collector = metrics_collector
        if time_stats is not None:
            self.time_stats = SchedulerReqTimeStats.new_from_obj(time_stats)
        else:
            self.time_stats = SchedulerReqTimeStats(disagg_mode=disagg_mode)
        self.time_stats.set_metrics_collector(metrics_collector)
        self.time_stats.set_scheduler_recv_time()
        self.has_log_time_stats: bool = False

        # For disaggregation
        self.bootstrap_host: str = bootstrap_host
        self.bootstrap_port: Optional[int] = bootstrap_port
        self.bootstrap_room: Optional[int] = bootstrap_room
        # Prefix excluded from linker offload, in raw tokens before bigram/page alignment.
        self.linker_offload_skip_prefix_len = 0
        # Override embeds give KV that the token ids alone do not determine.
        # Non-pure-GQA MongrelKV plans (sparse SWA / hybrid MHSP / CHSP) stay
        # fail-closed out of RadixCache; pure-GQA plans with explicit scheduler
        # approval reuse salted RadixCache isolation (`mongrelkv:<64-hex>`).
        self.skip_radix_cache_insert = (
            bootstrap_host == FAKE_BOOTSTRAP_HOST
            or positional_embed_overrides is not None
            or (mongrel_kv_plan is not None and not self.allow_mongrel_kv_radix_cache)
        )
        # Set when the request's in-flight forward ran on KV that never landed:
        # that forward's output is dropped and the request finishes with it.
        self.discard_output_reason: Optional[FINISH_ABORT] = None
        self.disagg_kv_sender: Optional[BaseKVSender] = None

        self.routed_dp_rank: Optional[int] = routed_dp_rank
        self.disagg_prefill_dp_rank: Optional[int] = disagg_prefill_dp_rank
        # Orchestrator KV hints, forwarded to the HiCache storage backends.
        self.kv_hints: Optional[KvHintsEnvelope] = kv_hints

        # the start index of the sent kv cache
        # We want to send it chunk by chunk for chunked prefill.
        # After every chunk forward, we do the following:
        # kv_send(req.input_ids[req.start_send_idx:req.extend_end])
        # start_send_idx = req.extend_end
        self.start_send_idx: int = 0
        # PD prefill: the last send's indices, queued before its forward launched.
        self.disagg_send_prefetch = None
        self.disagg_decode_prefix_len: int = 0

        # For overlap schedule, we delay the kv transfer until `process_batch_result_disagg_prefill` rather than `process_prefill_chunk` in non-overlap
        # This is because kv is not ready in `process_prefill_chunk`.
        # We use `end_send_idx` to store the end index of the kv cache to send.
        self.end_send_idx: int = -1
        # Decode-side cached-prefix length; base of the staging chunk grid
        # (start_send_idx starts here but advances with every send).
        self.disagg_decode_prefix_len: int = 0
        # At-rest device-resident prefix end, snapshotted on the request's
        # first prefill batch; the cached-prefix early-send never goes past it.
        self.early_send_prefix_end: Optional[int] = None
        self.metadata_buffer_index: int = -1
        self.expected_kv_checksum: int = 0
        # Used in overlap sequence to signal that an optimistic request should
        # abort chunking. Set in create_sender, consumed in process_batch_result.
        self.pending_bootstrap = False
        # Agreed across PP stages before admission; unknown decode keeps the ring.
        self.disagg_pp_local_result = False
        # Its last KV send is with the KV manager, queued when decode's transfer
        # info arrives.
        self.kv_sent_on_transfer_info = False
        # Number of optimistic prefill forward passes started. preserved across retracts.
        self.prefill_attempt_count = 0

        # For Matryoshka embeddings
        self.dimensions = dimensions
        self.encoding_format = encoding_format

        # Beam search overlay: leader and internal members share one BeamGroup.
        self.beam_group = None

        # Whether to return pooled hidden states (pre-head transformer output)
        self.return_pooled_hidden_states = return_pooled_hidden_states
        self.pooled_hidden_state = None

        # For diffusion LLM
        self.init_diffusion_llm(dllm_config)

        # For hisparse
        self.hisparse_staging = False

        # Snapshot of the scheduler prefill-token counter taken at waiting_queue entry; used by HRRN aging.
        self.arrival_processed_tokens: int = 0
        # Monotonic seconds, agreed by the attention group, of the first pass that ranked it
        # under the shortest-prefill-first age caps; None until then.
        self.prefill_queue_clock: Optional[float] = None

    def get_mm_token_counts(self) -> Tuple[int, int, int]:
        """Return per-modality prompt counts, scanning media at most once."""
        if not self.mm_token_counts_ready and self.multimodal_inputs is not None:
            (
                self.mm_image_tokens,
                self.mm_audio_tokens,
                self.mm_video_tokens,
            ) = self.multimodal_inputs.compute_mm_token_counts()
            self.mm_token_counts_ready = True
        return self.mm_image_tokens, self.mm_audio_tokens, self.mm_video_tokens

    def inherit_mm_token_counts(self, other: Req) -> None:
        """Reuse counts from the request whose media history is shared."""
        (
            self.mm_image_tokens,
            self.mm_audio_tokens,
            self.mm_video_tokens,
        ) = other.get_mm_token_counts()
        self.mm_token_counts_ready = True

    def advance_cache_request_handle(self) -> None:
        self.cache_request_handle = dataclasses.replace(
            self.cache_request_handle,
            attempt_id=self.cache_request_handle.attempt_id + 1,
        )

    @cached_property
    def logit_bias_entries(self) -> Optional[LogitBiasEntries]:
        """sampling_params.logit_bias parsed at the first admission, None without
        one; the request's sampling_params no longer change once it is admitted."""
        if self.sampling_params.logit_bias is None:
            return None
        return LogitBiasEntries.parse(self.sampling_params.logit_bias)

    @property
    def seqlen(self) -> int:
        """Get the current sequence length of the request."""
        return len(self.origin_input_ids) + len(self.output_ids)

    @property
    def resumable_by_rebootstrap(self) -> bool:
        """A rebootstrap recomputes the KV from token ids alone."""
        return (
            self.eviction_request is None
            and self.multimodal_inputs is None
            and self.input_embeds is None
            and self.positional_embed_overrides is None
            and self.mongrel_kv_plan is None
            # The replayed payload has no block boundaries, so its KV would be causal.
            and self.bidir_prefix_len < 0
        )

    def reprefill_action(self) -> RetractionAction:
        if self.eviction_request is not None or self.mongrel_kv_plan is not None:
            return RetractionAction.ABORT
        from sglang.srt.hardware_backend.npu.ring_swa import ring_swa_requested

        if ring_swa_requested():
            # The ring keeps only the window, so a re-prefill would have to
            # rebuild it; abort instead of resuming with stale KV.
            return RetractionAction.ABORT
        # Only prompt tokens have embedding rows for replay.
        if self.input_embeds is None:
            return RetractionAction.KEEP_OUTPUT
        if self.send_token_offset or self.send_output_token_logprobs_offset:
            return RetractionAction.ABORT
        if self.output_ids:
            return RetractionAction.RESTART_GENERATION
        return RetractionAction.KEEP_OUTPUT

    @property
    def is_beam_leader(self) -> bool:
        """The user-visible row of a beam group; the group's other rows are
        scheduler-internal and never streamed to the user."""
        return self.beam_group is not None and self.beam_group.leader is self

    @property
    def is_prefill_only(self) -> bool:
        """Check if this request is prefill-only (no token generation needed)."""
        # NOTE: when spec is enabled, prefill_only optimizations are disabled

        spec_alg = get_spec().speculative_algorithm
        return self.sampling_params.max_new_tokens == 0 and spec_alg is None

    @property
    def output_ids_through_stop(self) -> array[int]:
        """Get the output ids through the stop condition. Stop position is included."""
        if self.finished_len is not None:
            return self.output_ids[: self.finished_len]
        return self.output_ids

    @property
    def window_host_hit_lengths(self) -> Mapping[str, int]:
        """Host hit tokens per window sub-pool."""
        plan = self.staged_prefetch_plan
        if plan is None:
            return self.matched_window_host_hit_lengths
        return plan.window_host_hit_lengths()

    def needs_host_load_back(self) -> bool:
        """Whether any cache layer has a host hit that needs L2 H2D load_back."""
        return (
            self.host_hit_length > 0
            or self.mamba_host_hit_length > 0
            or any(self.window_host_hit_lengths.values())
        )

    def materialized_host_hit_len(self) -> int:
        """Host-hit tokens that actually reached the device: the metrics tier
        split must not credit host/storage for a declined or dropped
        load-back, whose span was re-prefilled and counted as input."""
        return min(self.host_hit_length, self.host_loaded_length)

    def fulfilled_storage_hit_len(self, prefix_len: int) -> int:
        """L3-fetched tokens covered by the admitted cached prefix."""
        if self.storage_hit_start is None:
            return min(prefix_len, self.storage_hit_length)
        return max(
            0,
            min(prefix_len, self.storage_hit_start + self.storage_hit_length)
            - self.storage_hit_start,
        )

    def detach_kv(self) -> ReqKvInfo:
        # Hand the KV record to a new holder; the req keeps a fresh empty one.
        self.kv.dsa_prefill_slots = None
        kv, self.kv = self.kv, ReqKvInfo()
        return kv

    def owned_kv_len(self) -> int:
        # Report only the prompt prefix so thinking + answer fall into the
        # overallocated range and are reclaimed by release_kv_cache. #22373.
        if get_serving().strip_thinking_cache and self.reasoning_tokens > 0:
            return min(self.kv.kv_committed_len, len(self.origin_input_ids))
        # A prompt-only PD decode radix cache keeps just the KV prefill sent. The
        # KV decode computed for output tokens (e.g. written by a verify step with
        # its own quantization scales) is freed as overallocated, so a later turn
        # gets prefill's KV for those tokens, as without the decode radix cache.
        if get_disagg().disaggregation_decode_radix_cache_prompt_only:
            return min(self.kv.kv_committed_len, len(self.origin_input_ids))
        if self.finished_len is None:
            return self.kv.kv_committed_len
        # A verify step commits a whole accepted chunk, so output_ids can run
        # past the stop; the client never sees those tokens, so nothing matches.
        return min(
            self.kv.kv_committed_len,
            len(self.origin_input_ids) + len(self.output_ids_through_stop),
        )

    def update_spec_correct_drafts_histogram(self, num_correct_drafts: int):
        """Record one step accepted draft count (excludes bonus token) into the histogram."""
        if len(self.spec_correct_drafts_histogram) <= num_correct_drafts:
            self.spec_correct_drafts_histogram.extend(
                [0] * (num_correct_drafts - len(self.spec_correct_drafts_histogram) + 1)
            )
        self.spec_correct_drafts_histogram[num_correct_drafts] += 1

    def update_spec_cap_lens_histogram(self, cap_len: int):
        cap_len = int(cap_len)
        if len(self.spec_cap_lens_histogram) <= cap_len:
            self.spec_cap_lens_histogram.extend(
                [0] * (cap_len - len(self.spec_cap_lens_histogram) + 1)
            )
        self.spec_cap_lens_histogram[cap_len] += 1

    def extend_image_inputs(self, image_inputs, *, cache_page_size: int = 0):
        if self.mm_token_counts_ready:
            image_tokens, audio_tokens, video_tokens = (
                image_inputs.compute_mm_token_counts()
            )
            self.mm_image_tokens += image_tokens
            self.mm_audio_tokens += audio_tokens
            self.mm_video_tokens += video_tokens
        if self.session is not None:
            self._extend_session_image_inputs(image_inputs)
        elif self.inherits_session_context:
            self._append_mm_after_context(image_inputs)
        elif self.multimodal_inputs is None:
            self.multimodal_inputs = image_inputs
        else:
            self.multimodal_inputs.merge(image_inputs)
        self.bind_multimodal_cache_namespace(cache_page_size=cache_page_size)

    def _plain_cache_salt(self) -> Optional[str]:
        if self.mongrel_kv_plan is not None:
            return self.mongrel_kv_plan.radix_cache_salt
        # Caller-supplied salts must stay outside the cache-only token domain.
        salt = self._user_cache_salt
        if salt:
            if salt.startswith(MONGRELKV_CACHE_NAMESPACE):
                return escape_standard_cache_salt(salt)
            if salt.startswith((MM_PAGE_NAMESPACE, "sglang-mm-v1:")):
                return MM_PAGE_NAMESPACE + "user:" + salt
        return salt

    def cache_key_token_ids(self, token_ids: array) -> array:
        """Project an absolute prefix for KV matching; never change model inputs."""
        if self.mm_cache_proof is None:
            return token_ids
        return self.mm_cache_proof.apply(token_ids)

    def bind_multimodal_cache_namespace(self, *, cache_page_size: int = 0) -> None:
        """Bind request or prefix identities for the active cache backend."""
        self.mm_cache_proof = None
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        if self.mongrel_kv_plan is not None:
            self.cache_salt = self.mongrel_kv_plan.radix_cache_salt
            return
        items = self.multimodal_inputs.mm_items if self.multimodal_inputs else []
        if items and (
            envs.SGLANG_FORCE_MM_KV_NAMESPACE.get()
            or self.session is not None
            or self.inherits_session_context
            or self.session_id is not None
            or self.input_embeds is not None
            or self.positional_embed_overrides is not None
            or not self.multimodal_inputs.has_causal_image_positions
        ):
            identities = tuple(item.cache_key for item in items)
        else:
            if (
                items
                and self.media_prefix_enabled
                and self.multimodal_inputs.causal_media_prefix
            ):
                prefix = media_prefix_for_prompt(self.origin_input_ids, items)
                if prefix is not None:
                    self.media_prefix_identity = prefix
                    self.cache_salt = self._plain_cache_salt()
                    return
            if items and cache_page_size:
                self.mm_cache_proof = MediaCacheProof.build(
                    self.origin_input_ids, items, cache_page_size
                )
                if self.mm_cache_proof is not None:
                    self.cache_salt = MM_PAGE_PROOF_NAMESPACE + (
                        self._user_cache_salt or ""
                    )
                    return
            identities = media_kv_namespace_identities(
                input_ids=self.origin_input_ids, mm_items=items
            )
        if identities is None:
            self.cache_salt = self._plain_cache_salt()
        else:
            self.cache_salt = (
                "sglang-mm-v1:"
                + structured_digest((self._user_cache_salt, identities)).hex()
            )

    def _extend_session_image_inputs(self, image_inputs):
        """Append media while preserving the saved session and its position history."""
        self._session_mm_items.extend(image_inputs.mm_items)
        # Padding can change token values without changing their count.
        self.full_untruncated_fill_ids = array("q")
        self._append_mm_after_context(image_inputs)

    def _append_mm_after_context(self, image_inputs):
        """Append media after context this request did not send (a session's
        history, or a fork's cut), continuing its positions."""
        if self.multimodal_inputs is not None:
            # Branches and aborted turns must leave the parent's metadata intact.
            self.multimodal_inputs = dataclasses.replace(self.multimodal_inputs)

        positions = image_inputs.mrope_positions
        if self.eviction_request is not None:
            # explicit resident position table is carried on eviction_request
            positions = None
        if positions is not None:
            prefix_len = len(self.origin_input_ids) - positions.shape[1]
            prefix = (
                self.multimodal_inputs.mrope_positions
                if self.multimodal_inputs is not None
                else None
            )
            if prefix is None:
                prefix = positions.new_empty((3, 0))
            # Fill the reply/text gap, then shift the new turn's media coordinates.
            prefix = MultimodalInputs.fit_mrope_positions(prefix, prefix_len)
            next_position = prefix.max() + 1 if prefix.numel() else 0
            positions = torch.cat([prefix, positions + next_position], dim=1)

        if self.multimodal_inputs is None:
            self.multimodal_inputs = image_inputs
        else:
            # Use the full table above, or let the scheduler compute missing positions.
            self.multimodal_inputs.mrope_positions = None
            self.multimodal_inputs.mrope_position_delta = None
            self.multimodal_inputs.merge(image_inputs)

        self.multimodal_inputs.mrope_position_delta_repeated_cache = None
        self.multimodal_inputs.mrope_position_delta_device_cache = None
        if positions is not None:
            self.multimodal_inputs.mrope_positions = positions
            self.multimodal_inputs.mrope_position_delta = (
                positions.max() + 1 - positions.shape[1]
            ).reshape(1, 1)

    def release_mm_inputs_on_abort(self) -> None:
        """Release this turn's media without invalidating session history."""
        release_held_video_tail(self.rid)
        if self.session is None:
            if self.multimodal_inputs is not None:
                self.multimodal_inputs.release_features()
        else:
            for item in self._session_mm_items:
                item.release_transport_proxies()
                item.feature = None
            self._session_mm_items.clear()
        self.multimodal_inputs = None

    def finished(self) -> bool:
        # Whether request reached finished condition
        return self.finished_reason is not None

    def take_request_stats_due(self) -> bool:
        """Whether this output row carries the request's stats, recording the
        send: due on the first output, the first after each retraction, and the
        finished row."""
        if (
            self.request_stats_retraction_count != self.retraction_count
            or self.finished()
        ):
            self.request_stats_retraction_count = self.retraction_count
            return True
        return False

    def next_output_finishes_by_length(self) -> bool:
        # Whether committing one more output token reaches max_new_tokens
        return len(self.output_ids) + 1 >= self.sampling_params.max_new_tokens

    @property
    def extend_len(self) -> int:
        return self.extend_end - self.prefix_len

    @property
    def extend_is_final(self) -> bool:
        """Whether this round's extend reaches the end of the fill ids: the last
        chunk of a prefill."""
        return self.extend_end == len(self.full_untruncated_fill_ids)

    def get_fill_ids(self) -> array:
        return self.full_untruncated_fill_ids[: self.extend_end]

    def get_extend_ids(self) -> array:
        """``get_fill_ids()[prefix_len:]`` without first copying the prefix.
        ``extend_end`` can run past the array (mix_with_running,
        convert_decode_to_extend); the slice clamps as ``get_fill_ids`` does."""
        return self.full_untruncated_fill_ids[self.prefix_len : self.extend_end]

    def refresh_fill_ids(self) -> None:
        """Keep full_untruncated_fill_ids == origin_input_ids + output_ids by
        appending only the new output tokens.

        Falls back to a full rebuild when the in-place append is invalid:
        - aliasing: full_untruncated_fill_ids is origin_input_ids itself, so
          extending in place would write output tokens into the origin;
        - lengths disagree: fresh req (array still empty), retraction
          (output_ids reset to empty), or set_finish_with_abort (origin
          replaced by a 1-token stub).
        """
        n_have_output = len(self.full_untruncated_fill_ids) - len(self.origin_input_ids)
        if (
            self.full_untruncated_fill_ids is not self.origin_input_ids
            and 0 <= n_have_output <= len(self.output_ids)
        ):
            self.full_untruncated_fill_ids.extend(self.output_ids[n_have_output:])
        else:
            self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids

    def _save_grammar_for_retry(self) -> None:
        if self._initial_grammar is not None or not isinstance(
            self.grammar, BaseGrammarObject
        ):
            return
        if self.pending_bootstrap or (
            self.input_embeds is not None
            and get_disagg().disaggregation_mode != "decode"
        ):
            # Some matchers can only roll back a bounded number of tokens.
            self._initial_grammar = self.grammar.copy()

    def init_next_round_input(
        self,
        tree_cache: Optional[BasePrefixCache] = None,
        *,
        match_mode: PrefixMatchMode = PrefixMatchMode.PREFILL,
        match_scope: MatchScope | None = None,
    ):
        self._save_grammar_for_retry()

        if self.is_dllm():
            self._init_fill_ids_for_dllm()
        else:
            self.refresh_fill_ids()

        input_len = len(self.full_untruncated_fill_ids)

        # Streaming sessions reuse committed KV from the session slot, so
        # custom logprob_start_len is not supported — override to -1.
        if (
            self.session is not None
            and self.session.streaming
            and self.return_logprob
            and self.logprob_start_len >= 0
        ):
            logger.warning(
                "logprob_start_len=%d is not supported for streaming sessions "
                "and will be ignored (rid=%s). Only new-token logprobs are returned.",
                self.logprob_start_len,
                self.rid,
            )
            self.logprob_start_len = -1

        # Pass the full array with a raw-token cap (limit) instead of slicing,
        # avoiding an O(context) copy per prefill-batch build.
        token_ids_to_match = self.full_untruncated_fill_ids
        key_limit: Optional[int] = self._compute_max_prefix_len(input_len)

        # Disable prefix caching when embed overrides or non-radix-eligible
        # MongrelKV pages (sparse SWA / MHSP / CHSP) are present: same token IDs
        # with different override vectors or sparse pages must not share cached
        # KV values. Pure-GQA MongrelKV plans carry a cryptographic per-plan
        # `cache_salt` ("mongrelkv:<64-hex>") and safely probe RadixCache for
        # full hits or partial-overlap slice-injection (Issue 4).
        if (
            self.positional_embed_overrides is not None
            or (
                self.mongrel_kv_plan is not None
                and not self.allow_mongrel_kv_radix_cache
            )
            or self.load_back_refusals >= LOAD_BACK_REFUSAL_LIMIT
        ):
            token_ids_to_match = array("q")
            key_limit = None

        if tree_cache is not None:
            result = match_kv_cache(
                self,
                tree_cache,
                token_ids_to_match,
                max_prefix_len=key_limit,
                match_mode=match_mode,
                match_scope=match_scope,
            )
            # Starting a new round also resets hints a ranking probe can leave intact.
            self.mamba_branching_seqlen = result.mamba_branching_seqlen
            if result.cache_protected_len is None:
                self.kv.protect_prefix(self.prefix_len)

        elif self.is_dllm():
            # A continuing block already owns its KV. A fresh match can still
            # be rejected, so incoming requests advance only on admission.
            self.determine_dllm_phase()

        if self.mongrel_kv_plan is not None and not self.mongrel_kv_injected:
            if self.allow_mongrel_kv_radix_cache and self.prefix_len > 0:
                matched = min(self.prefix_len, self.mongrel_kv_prefix_len)
                self.mongrel_kv_inject_start_pos = matched
                if self.prefix_len < self.mongrel_kv_prefix_len:
                    self.prefix_len = self.mongrel_kv_prefix_len
            else:
                # Injected prefix slots are owned by the request (cache_protected_len stays 0)
                # and populated on the forward stream before the live suffix executes.
                self.mongrel_kv_inject_start_pos = 0
                self.prefix_len = self.mongrel_kv_prefix_len

        if (
            self.is_retracted
            and self.multimodal_inputs is not None
            and self.multimodal_inputs.mrope_positions is not None
        ):
            from sglang.srt.managers.mm_utils import (
                extend_mrope_positions_for_retracted_request,
            )

            self.multimodal_inputs.mrope_positions = (
                extend_mrope_positions_for_retracted_request(
                    self.multimodal_inputs.mrope_positions, len(self.output_ids)
                )
            )

    def pp_linker_owed_verdict_end(self) -> int:
        if self.external_cache_store_start is None:
            return 0
        return self.external_cache_hit_length or 0

    def _compute_max_prefix_len(self, input_len: int) -> int:
        # NOTE: the matched length is at most 1 less than the input length to enable logprob computation
        max_prefix_len = input_len - 1
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        if self.bidir_prefix_len >= 0:
            # Question tokens attend to each other; only the state block is reusable.
            max_prefix_len = min(max_prefix_len, self.bidir_prefix_len)
        if self.is_dllm():
            max_prefix_len = self.dllm_match_limit(max_prefix_len)
        return max(max_prefix_len, 0)

    @property
    def prefix_match_alignment(self) -> int:
        """Granularity of a reusable hit when a session ends before the key."""
        return self.dllm_config.block_size if self.is_dllm() else 1

    def take_detokenize_header_due(self) -> bool:
        """Whether this output carries the DetokenizeHeader: only the first does."""
        due = not self.detokenize_header_sent
        self.detokenize_header_sent = True
        return due

    def mark_reasoning_over(self, end_idx: int) -> None:
        self._is_reasoning_over = True
        self._reasoning_end_idx = max(end_idx, 0)

    def _stop_search_start_idx(self) -> Optional[int]:
        if not self.sampling_params.ignore_stop_in_reasoning:
            return 0
        if self._is_reasoning_over:
            return self._reasoning_end_idx or 0
        if self.initial_reasoning_state == InitialReasoningState.CLOSED:
            return 0
        if (
            self.initial_reasoning_state is None
            and not self.require_reasoning
            and self._think_start_match_len == 0
            and self.reasoning_tokens == 0
        ):
            return 0
        return None

    def _stop_window_max_len(self) -> int:
        return max(
            self.sampling_params.stop_str_max_len + 1,
            self.sampling_params.stop_regex_max_len + 1,
        )

    def _stop_window_tail_len(
        self,
        total_len: int,
        new_accepted_len: int,
        start_idx: Optional[int],
    ) -> int:
        if start_idx is None:
            return 0
        avail = total_len - start_idx
        if avail <= 0:
            return 0
        # Cover all newly accepted tokens so an early stop string is not missed
        # when speculative decoding accepts multiple tokens per step.
        return min(
            self._stop_window_max_len() + max(new_accepted_len - 1, 0),
            avail,
        )

    def _stop_match_tail_len(self, new_accepted_len: int) -> int:
        return self._stop_window_tail_len(
            len(self.output_ids), new_accepted_len, self._stop_search_start_idx()
        )

    def _preview_stop_search_start_idx(
        self, accepted_tokens: List[int], model_config: Any
    ) -> Optional[int]:
        """Preview ``_stop_search_start_idx`` over ``accepted_tokens`` without
        mutating live reasoning state (so the scheduler advances it once)."""
        if (
            not self.sampling_params.ignore_stop_in_reasoning
            or self._is_reasoning_over
            or model_config is None
        ):
            return self._stop_search_start_idx()
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            update_req_reasoning_tokens,
        )

        saved = (
            self._is_reasoning_over,
            self._reasoning_end_idx,
            self.reasoning_tokens,
            self._think_end_matcher,
            self._think_end_match_len,
            self._think_implicit_end_matchers,
            (
                list(self._think_implicit_end_match_lens)
                if self._think_implicit_end_match_lens is not None
                else None
            ),
            self._think_start_match_len,
        )
        try:
            update_req_reasoning_tokens(self, accepted_tokens, model_config)
            return self._stop_search_start_idx()
        finally:
            (
                self._is_reasoning_over,
                self._reasoning_end_idx,
                self.reasoning_tokens,
                self._think_end_matcher,
                self._think_end_match_len,
                self._think_implicit_end_matchers,
                self._think_implicit_end_match_lens,
                self._think_start_match_len,
            ) = saved

    def find_str_stop_accepted_len(
        self, accepted_tokens: List[int], model_config: Any = None
    ) -> Optional[int]:
        """Return the earliest 1-based prefix length of ``accepted_tokens`` that
        matches a stop string or regex using the exact same tail window and
        reasoning boundary as the scheduler, or None if no match occurs."""
        stop_strs = self.sampling_params.stop_strs
        stop_regex_strs = self.sampling_params.stop_regex_strs
        if (
            not accepted_tokens
            or self.tokenizer is None
            or (not stop_strs and not stop_regex_strs)
        ):
            return None
        accepted_list = list(accepted_tokens)
        start_idx = self._preview_stop_search_start_idx(accepted_list, model_config)
        prev_len = len(self.output_ids)
        new_len = len(accepted_list)
        total_len = prev_len + new_len
        tail_len = self._stop_window_tail_len(total_len, new_len, start_idx)
        if tail_len <= 0:
            return None
        start = total_len - tail_len
        if start < prev_len:
            token_window = list(self.output_ids[start:]) + accepted_list
        else:
            token_window = accepted_list[start - prev_len :]
        first_count = max(1, len(token_window) - new_len + 1)
        for token_count in range(first_count, len(token_window) + 1):
            text = self.tokenizer.decode(token_window[:token_count])
            accepted_count = (start + token_count) - prev_len
            if stop_strs and any(s in text for s in stop_strs):
                return accepted_count
            if stop_regex_strs:
                try:
                    if any(re.search(p, text) is not None for p in stop_regex_strs):
                        return accepted_count
                except (re.error, RecursionError):
                    return accepted_count
        return None

    def tail_str(self, new_accepted_len: int = 1) -> str:
        # Check stop strings and stop regex patterns together
        if (
            len(self.sampling_params.stop_strs) == 0
            and len(self.sampling_params.stop_regex_strs) == 0
        ):
            return ""

        tail_len = self._stop_match_tail_len(new_accepted_len)
        if tail_len <= 0:
            return ""
        return self.tokenizer.decode(self.output_ids[-tail_len:])

    def check_match_stop_str_prefix(self) -> bool:
        if not self.sampling_params.stop_strs:
            return False

        tail_str = self.tail_str()

        # Early return if tail_str is empty
        if not tail_str:
            return False

        for stop_str in self.sampling_params.stop_strs:
            if not stop_str:
                continue
            # Check if stop_str is contained in tail_str (fastest check first)
            if stop_str in tail_str:
                return True

            # Check if tail_str suffix matches stop_str prefix
            # Only check if stop_str is not empty, it's for stream output
            min_len = min(len(tail_str), len(stop_str))
            for i in range(1, min_len + 1):
                if tail_str[-i:] == stop_str[:i]:
                    return True

        return False

    def get_stop_token_ids(self) -> frozenset[int]:
        """Resolve and cache token-stop membership for finishing and min-length masking."""
        if (
            self._cached_stop_token_ids is not None
            and self._stop_ids_tokenizer is self.tokenizer
            and self._stop_ids_sampling_params is self.sampling_params
        ):
            return self._cached_stop_token_ids
        stop_token_ids = set(self.sampling_params.stop_token_ids or ())
        if not getattr(self.sampling_params, "stop_token_ids_only", False):
            stop_token_ids.update(self.eos_token_ids or ())
            if self.tokenizer is not None:
                if self.tokenizer.eos_token_id is not None:
                    stop_token_ids.add(self.tokenizer.eos_token_id)
                stop_token_ids.update(self.tokenizer.additional_stop_token_ids or ())
        resolved = frozenset(stop_token_ids)
        self._cached_stop_token_ids = resolved
        self._stop_ids_tokenizer = self.tokenizer
        self._stop_ids_sampling_params = self.sampling_params
        return resolved

    def _check_token_based_finish(self, new_accepted_tokens: List[int]) -> bool:
        if self.sampling_params.ignore_eos and self.ignored_stop_token_len is not None:
            return False

        stop_token_ids = self.get_stop_token_ids()
        for i, token_id in enumerate(new_accepted_tokens):
            if token_id in stop_token_ids:
                matched_pos = len(self.output_ids) - len(new_accepted_tokens) + i
                if self.sampling_params.ignore_eos:
                    if matched_pos + 1 <= self.sampling_params.max_new_tokens:
                        self.ignored_stop_token_len = matched_pos + 1
                    return False
                self.finished_reason = FINISH_MATCHED_TOKEN(matched=token_id)
                self.finished_len = matched_pos + 1
                return True

        return False

    def _locate_str_stop_match(
        self,
        new_accepted_len: int,
        *,
        tail_str: str,
        stop_str: Optional[str] = None,
        stop_regex: Optional[str] = None,
        full_window_matched: bool = True,
    ) -> Optional[Tuple[int, str, int]]:
        """Map a matched stop string/regex to (finished_len, matched_text, trim_suffix_len)."""

        def find_match(text: str) -> Optional[Tuple[str, int]]:
            if stop_str is not None:
                pos = text.find(stop_str)
                if pos == -1:
                    return None
                return stop_str, len(text) - (pos + len(stop_str))
            match = re.search(stop_regex, text)
            if match is None:
                return None
            return match.group(0), len(text) - match.end()

        tail_len = self._stop_match_tail_len(new_accepted_len)
        if tail_len <= 0:
            return None
        start = len(self.output_ids) - tail_len
        token_window = self.output_ids[start:]

        # Old prefixes were checked in the previous step.
        for token_count in range(
            max(1, len(token_window) - new_accepted_len + 1), len(token_window)
        ):
            hit = find_match(self.tokenizer.decode(token_window[:token_count]))
            if hit is not None:
                matched_text, suffix_len = hit
                return start + token_count, matched_text, suffix_len

        if not full_window_matched:
            return None
        # The full tail window is already known to match by the caller.
        hit = find_match(tail_str)
        if hit is None:
            return None
        matched_text, suffix_len = hit
        return len(self.output_ids), matched_text, suffix_len

    def _check_str_based_finish(self, new_accepted_len: int = 1):
        if (
            len(self.sampling_params.stop_strs) > 0
            or len(self.sampling_params.stop_regex_strs) > 0
        ):
            tail_str = self.tail_str(new_accepted_len)
            if not tail_str:
                return False

            # Check stop strings
            if len(self.sampling_params.stop_strs) > 0:
                for stop_str in self.sampling_params.stop_strs:
                    if stop_str in tail_str:
                        match = self._locate_str_stop_match(
                            new_accepted_len, tail_str=tail_str, stop_str=stop_str
                        )
                        if match is not None:
                            finished_len, _, suffix_len = match
                            self.finished_reason = FINISH_MATCHED_STR(
                                matched=stop_str, trim_suffix_len=suffix_len
                            )
                            self.finished_len = finished_len
                            return True

            # Check stop regex
            if len(self.sampling_params.stop_regex_strs) > 0:
                for stop_regex_str in self.sampling_params.stop_regex_strs:
                    # Seatbelt, not validation: patterns are checked at ingress
                    # (Python's `normalize`, or the rust server's stricter
                    # `stop_regex_bound`). This runs per decode step on the hot
                    # path, so an `re.error` escaping here would take the whole
                    # scheduler down over one malformed request. Fail that request
                    # instead.
                    try:
                        matched = re.search(stop_regex_str, tail_str)
                    except (re.error, RecursionError) as e:
                        logger.warning(
                            "req %s: invalid stop_regex %r (%s); aborting the request",
                            self.rid,
                            stop_regex_str,
                            e,
                        )
                        self.finished_reason = FINISH_ABORT(
                            f"invalid stop_regex {stop_regex_str!r}: {e}",
                            HTTPStatus.BAD_REQUEST,
                            "BadRequestError",
                        )
                        break
                    if matched:
                        match = self._locate_str_stop_match(
                            new_accepted_len,
                            tail_str=tail_str,
                            stop_regex=stop_regex_str,
                        )
                    elif new_accepted_len > 1:
                        # An end-anchored pattern can match after a token
                        # accepted mid-step but not after the last one.
                        match = self._locate_str_stop_match(
                            new_accepted_len,
                            tail_str=tail_str,
                            stop_regex=stop_regex_str,
                            full_window_matched=False,
                        )
                    else:
                        match = None
                    if match is not None:
                        finished_len, matched_text, suffix_len = match
                        self.finished_reason = FINISHED_MATCHED_REGEX(
                            matched=stop_regex_str,
                            matched_text=matched_text,
                            trim_suffix_len=suffix_len,
                        )
                        self.finished_len = finished_len
                        return True

        return False

    def _check_vocab_boundary_finish(self, new_accepted_tokens: List[int] = None):
        for i, token_id in enumerate(new_accepted_tokens):
            if token_id < 0 or (
                self.vocab_size is not None and token_id >= self.vocab_size
            ):
                offset = len(self.output_ids) - len(new_accepted_tokens) + i
                if self.sampling_params.stop_token_ids:
                    self.output_ids[offset] = next(
                        iter(self.sampling_params.stop_token_ids)
                    )
                if self.eos_token_ids:
                    self.output_ids[offset] = next(iter(self.eos_token_ids))
                self.finished_reason = FINISH_MATCHED_STR(matched="NaN happened")
                self.finished_len = offset + 1
                return True

        return False

    def _cap_finished_len_at_max_new_tokens(self) -> None:
        """Demote a stop matched beyond the length budget to a length finish.

        Speculative decoding can accept a run that both crosses
        ``max_new_tokens`` and contains a stop; a stop located past the cap
        must not extend the emitted output beyond the cap.
        """
        max_new_tokens = self.sampling_params.max_new_tokens
        if self.finished_len is not None and self.finished_len > max_new_tokens:
            self.finished_reason = FINISH_LENGTH(
                length=max_new_tokens,
                ignored_stop_position=self.ignored_stop_token_len,
            )
            self.finished_len = max_new_tokens

    def request_finish(self, reason: BaseFinishReason) -> None:
        """Finish with reason at the request's next commit."""
        self.to_finish = reason

    def request_discard(self, reason: FINISH_ABORT) -> None:
        """Drop the output of the request's in-flight step and finish with reason."""
        self.discard_output_reason = reason

    def clear_requested_finish(self) -> None:
        """Drop the finish requested for the next commit."""
        self.to_finish = None

    def finish_outside_step(self, reason: BaseFinishReason) -> None:
        """Finish now, not through update_finish_state: the request is queued
        or transferring (an abort, a PD handoff), or its result is decided
        elsewhere (a beam group, the dLLM context limit)."""
        self.finished_reason = reason

    def update_finish_state(self, new_accepted_len: int = 1):
        if self.finished():
            return

        if self.to_finish:
            self.finished_reason = self.to_finish
            self.to_finish = None
            return

        new_accepted_tokens = self.output_ids[-new_accepted_len:]

        # Sanitize out-of-range / NaN token ids before any decode.
        if self._check_vocab_boundary_finish(new_accepted_tokens):
            self._cap_finished_len_at_max_new_tokens()
            return

        # Stop string beats EOS/stop-token matched in the same step (speculative
        # decoding can accept >1 token): token-based would trim only the last
        # token and leak the stop string.
        if self._check_str_based_finish(new_accepted_len):
            self._cap_finished_len_at_max_new_tokens()
            return

        # Stop token/EOS beats the length cap for the same reason: a spec accept
        # run can cross max_new_tokens in the very step the EOS lands, and a
        # length-first finish would keep the over-accepted tokens after the EOS
        # (up to the cap) in the emitted output.
        if self._check_token_based_finish(new_accepted_tokens):
            self._cap_finished_len_at_max_new_tokens()
            return

        if len(self.output_ids) >= self.sampling_params.max_new_tokens:
            self.finished_reason = FINISH_LENGTH(
                length=self.sampling_params.max_new_tokens,
                ignored_stop_position=self.ignored_stop_token_len,
            )
            self.finished_len = self.sampling_params.max_new_tokens
            return

        if self.grammar is not None and self.grammar.is_terminated():
            self.finished_reason = FINISH_MATCHED_TOKEN(matched=self.output_ids[-1])
            return

    def _init_generation(self) -> None:
        # refresh_fill_ids relies on append-only output within a generation.
        self.output_ids = array("q")
        # A speculative step may have accepted tokens past the stop position.
        self.finished_len = None
        # With ignore_eos the first stop is reported without trimming the output.
        self.ignored_stop_token_len: Optional[int] = None
        self.weight_version_events: List[WeightVersionEvent] = []

        # Reasoning counts and stop-string matching share this boundary.
        self._is_reasoning_over = (
            self.initial_reasoning_state == InitialReasoningState.CLOSED
        )
        self._reasoning_end_idx: Optional[int] = 0 if self._is_reasoning_over else None
        self.reasoning_tokens = 0
        self._think_end_matcher: Optional[TokenSequenceMatcher] = None
        self._think_end_match_len = 0
        self._think_implicit_end_matchers: Optional[
            Tuple[Tuple[TokenSequenceMatcher, bool], ...]
        ] = None
        self._think_implicit_end_match_lens: Optional[List[int]] = None
        self._think_start_match_len = 0

        # DeepseekOCRNoRepeatNGramLogitProcessor counts markers in the generated prefix.
        self.page_guard_state: Optional[PageGuardState] = None

        if self.return_logprob:
            self.logprob.reset_output()
        self.sampling_mask_rows: Optional[SamplingMaskRows] = (
            SamplingMaskRows() if self.return_sampling_mask else None
        )
        self.hidden_states: List[List[float]] = []
        self.hidden_states_tensor = None  # PD transfers MTP hidden states as a tensor.
        self.output_topk_p = None
        self.output_topk_index = None
        self.output_dsa_topk_indices = None
        self.customized_info: Optional[Dict[str, List[Any]]] = None

    def try_restore_grammar(self) -> bool:
        """Restore the matcher before releasing KV or discarding output history."""
        saved = self._initial_grammar
        if saved is None:
            return True
        live = self.grammar
        assert isinstance(live, BaseGrammarObject)
        if live is saved or not live.copy_is_independent:
            # Only the live wrapper knows which tokens reached the inner matcher.
            try:
                if self.output_ids:
                    live.rollback(len(self.output_ids))
                saved = live.restore_after_rollback(saved)
            except Exception:
                logger.exception("Cannot roll back grammar for request %s", self.rid)
                return False
        self.grammar = saved
        self._initial_grammar = None
        return True

    def discard_unsent_output(self) -> None:
        assert self.send_token_offset == self.send_output_token_logprobs_offset == 0
        assert self._initial_grammar is None
        self._init_generation()

    def reset_for_retract(self) -> None:
        # Increment retraction count before resetting other state. We should not reset this
        # since we are tracking the total number of retractions for each request.
        self.retraction_count += 1
        # Prefill restarts; the next chunk boundaries may differ.
        release_held_video_tail(self.rid)

        self.prefix_len = 0
        self.routed_experts = None
        self.indexer_topk = None
        self.last_node = None
        self.session_cut = None
        self.kv_rotation_base = None
        self.num_matched_prefix_tokens = 0
        self.external_hit_end = None
        self.lock = None
        self.swa_branching_seqlen = None
        self.extend_end = None
        self.canary_prefix = None
        self.session_kv_end = None
        self.is_retracted = True
        self.retracted_stain = True
        # A retracted request's age caps count from its return, not its first stay.
        self.prefill_queue_clock = None
        self.input_token_logprobs = None
        self.temp_input_top_logprobs_val = None
        self.temp_input_top_logprobs_idx = None
        self.temp_input_top_logprobs_weights = None
        self.temp_input_logprob_columns = None
        self.temp_input_token_ids_logprobs_val = None
        self.temp_input_token_ids_logprobs_idx = None
        self.mamba_branching_seqlen = None
        self.load_back_refusals = 0
        self.already_computed = 0
        self.kv.reset_for_retract()
        self.prefill_weight_versions = None
        self.extend_batch_idx = 0
        self.decode_batch_idx = 0
        # A retracted request may load its published boundary again.
        self.pp_linker_verdict_end = self.pp_linker_owed_verdict_end()
        self.pp_linker_verdict_pending = False

        # dLLM selects its phase from the retained output length.
        self.reset_dllm_progress()

    def offload_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
        backup_to_cpu(self, req_to_token_pool, token_to_kv_pool_allocator)

    def load_kv_cache(self, req_to_token_pool, token_to_kv_pool_allocator):
        restore_from_cpu(self, req_to_token_pool, token_to_kv_pool_allocator)

    def build_rebootstrap_payload(self) -> dict:
        """Build the prefill ``/generate`` payload that asks the original prefill
        worker to recompute this request's prefix KV under the current weights
        (PD true-retraction rebootstrap).

        ``input_ids`` are coerced to plain ``int`` so the payload is always
        JSON-serializable even when ``origin_input_ids``/``output_ids`` hold
        numpy scalars. The sampling-param allow-list forces ``max_new_tokens=1``
        and drops stop/grammar/min_new_tokens so the recompute only re-derives
        the prefix KV and samples a single handoff token. The last output id is
        not sent: like a handoff token it is the pending decode input, so the
        decode commit keeps it and ignores the token the prefill samples.
        """
        # TODO: carry multimodal inputs and embeds; such requests are aborted.
        sp = self.sampling_params
        return {
            "input_ids": [int(x) for x in self.origin_input_ids]
            + [int(x) for x in self.output_ids[:-1]],
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": sp.temperature,
                "top_p": sp.top_p,
                "top_k": sp.top_k,
                "min_p": sp.min_p,
                "frequency_penalty": sp.frequency_penalty,
                "presence_penalty": sp.presence_penalty,
                "repetition_penalty": sp.repetition_penalty,
                "ignore_eos": sp.ignore_eos,
                "skip_special_tokens": sp.skip_special_tokens,
                "spaces_between_special_tokens": sp.spaces_between_special_tokens,
                "no_stop_trim": sp.no_stop_trim,
            },
            "return_logprob": False,
            "stream": False,
            "rid": self.rid,
            "bootstrap_host": self.bootstrap_host,
            "bootstrap_port": self.bootstrap_port,
            "bootstrap_room": self.bootstrap_room,
            "priority": self.priority,
            "extra_key": _unescape_causal_extra_key(self.extra_key),
            "cache_salt": self.cache_salt,
            "routing_key": self.routing_key,
            "routed_dp_rank": self.disagg_prefill_dp_rank,
            "disagg_prefill_dp_rank": self.disagg_prefill_dp_rank,
        }

    def log_time_stats(self):
        # If overlap schedule, we schedule one decode batch ahead so this gets called twice.
        if self.has_log_time_stats:
            return

        bootstrap_info = (
            f", bootstrap_room={self.bootstrap_room}"
            if self.bootstrap_room is not None
            else ""
        )
        prefix = (
            f"ReqTimeStats("
            f"rid={self.rid}{bootstrap_info}, "
            f"input_len={len(self.origin_input_ids)}, "
            f"cached_input_len={self.cached_tokens}, "
            f"output_len={len(self.output_ids)}, "
            f"attempts={self.prefill_attempt_count}, "
            f"type={self.time_stats.disagg_mode_str()})"
        )
        logger.info(f"{prefix}: {self.time_stats.convert_to_duration()}")
        self.has_log_time_stats = True

    def set_finish_with_abort(
        self,
        error_msg: str,
        status_code: int = HTTPStatus.BAD_REQUEST,
        err_type: str = "BadRequestError",
    ):
        if get_parallel().tp_rank == 0:
            logger.error(f"{error_msg}, {self.rid=}")
        # Session requests share historical multimodal inputs with their prior
        # request. The session owns and releases those features when it closes.
        self.release_mm_inputs_on_abort()
        if (
            self.dllm_config is not None
            and self.session is not None
            and not self.session.streaming
            and self.session.turns.get(self.rid) is self
        ):
            self.session.turns.pop(self.rid, None)
        self.grammar = None
        self.origin_input_ids = array(
            "q", [0]
        )  # set it to one token to skip the long prefill
        # The boundary indexed the dropped prompt, so the one-token stub runs
        # causally under the caller key.
        if self.bidir_prefix_len >= 0:
            self.extra_key = _escape_causal_extra_key(
                self.extra_key.split("|", 2)[2] or None
            )
        self.bidir_prefix_len = -1
        self.return_logprob = False
        self.return_sampling_mask = False
        self.logprob_start_len = -1
        # Positions in, and the layout of, the prompt that the one token replaced.
        if self.eviction_request is not None:
            if self.session is not None:
                self.session.abort_req(self)
            self.eviction_request = None
        self.token_indices_to_pool = None
        self.multi_item_delimiter_indices = None
        self.decision_layout = None
        self.routed_experts_start_len = 0
        self.request_finish(FINISH_ABORT(error_msg, status_code, err_type))

    def update_reasoning_tokens(
        self,
        token_id,
        think_end_ids,
        think_end_lookahead_id=None,
        think_implicit_end_ids=None,
    ):
        if self._is_reasoning_over:
            return

        if not isinstance(token_id, list):
            token_id = [token_id]

        if self._think_end_matcher is None:
            if not think_end_ids:
                self.mark_reasoning_over(0)
                return
            self._think_end_matcher = TokenSequenceMatcher(think_end_ids)
        if think_implicit_end_ids and self._think_implicit_end_matchers is None:
            raw_specs = (
                [(think_implicit_end_ids, False)]
                if isinstance(think_implicit_end_ids[0], int)
                else [
                    spec
                    if isinstance(spec, tuple)
                    and len(spec) == 2
                    and isinstance(spec[1], bool)
                    else (spec, False)
                    for spec in think_implicit_end_ids
                ]
            )
            matchers = tuple(
                (TokenSequenceMatcher(seq), skip_in_stop)
                for seq, skip_in_stop in raw_specs
                if seq
                and not (
                    think_end_lookahead_id is not None
                    and seq == [think_end_lookahead_id]
                )
            )
            self._think_implicit_end_matchers = matchers
            self._think_implicit_end_match_lens = [0] * len(matchers)

        matched = self._think_end_match_len
        implicit_matchers = self._think_implicit_end_matchers
        implicit_lens = self._think_implicit_end_match_lens
        base_tokens = self.reasoning_tokens
        for position, token in enumerate(token_id):
            if token == think_end_lookahead_id:
                end_idx = base_tokens + position
                self.reasoning_tokens = end_idx
                self.mark_reasoning_over(end_idx)
                return
            matched = self._think_end_matcher.advance(matched, token)
            if matched == len(self._think_end_matcher):
                end_idx = base_tokens + position + 1
                self.reasoning_tokens = end_idx
                self.mark_reasoning_over(end_idx)
                return
            if implicit_matchers:
                for idx, (matcher, skip_in_stop) in enumerate(implicit_matchers):
                    m_len = matcher.advance(implicit_lens[idx], token)
                    implicit_lens[idx] = m_len
                    if m_len == len(matcher):
                        before_marker = max(
                            0, base_tokens + position + 1 - len(matcher)
                        )
                        self.reasoning_tokens = before_marker
                        stop_start = (
                            base_tokens + position + 1
                            if skip_in_stop
                            else before_marker
                        )
                        self.mark_reasoning_over(stop_start)
                        return

        self._think_end_match_len = matched
        self.reasoning_tokens = base_tokens + len(token_id)

    def update_self_opened_reasoning_tokens(
        self,
        token_id,
        think_start_ids,
        think_end_ids,
        think_end_lookahead_id=None,
        think_implicit_end_ids=None,
    ):
        """Count reasoning the model opens itself; an output not opening with the start tag has none."""
        if self._is_reasoning_over:
            return

        if not think_start_ids:
            self.mark_reasoning_over(0)
            return

        if not isinstance(token_id, list):
            token_id = [token_id]

        consumed = 0
        while self._think_start_match_len < len(think_start_ids):
            if consumed == len(token_id):
                return
            if token_id[consumed] != think_start_ids[self._think_start_match_len]:
                self.mark_reasoning_over(0)
                return
            self._think_start_match_len += 1
            consumed += 1
            if self._think_start_match_len == len(think_start_ids):
                self.reasoning_tokens += len(think_start_ids)

        self.update_reasoning_tokens(
            token_id[consumed:],
            think_end_ids,
            think_end_lookahead_id=think_end_lookahead_id,
            think_implicit_end_ids=think_implicit_end_ids,
        )

    def __repr__(self):
        return (
            f"Req(rid={self.rid}, "
            f"input_ids={self.origin_input_ids}, output_ids={self.output_ids}, "
            f"{self.grammar=}, "
            f"{self.sampling_params=})"
        )
