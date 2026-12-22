from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch

from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    RequestCustomizedInfo,
    SamplingMaskStatus,
    TokenCustomizedInfo,
)
from sglang.srt.managers.auxiliary_output import CommittedTokens
from sglang.srt.managers.mm_schedule import release_held_video_tail
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_MATCHED_TOKEN,
    InitialReasoningState,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_retirer import (
    run_release_ops,
    stream_then_release,
)
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_batch_info import (
    get_required_capture_hidden_mode,
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_observability,
    mamba_track_grid,
)
from sglang.srt.sampling.sampling_params import (
    get_request_reasoning_end_token_ids,
)
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

if TYPE_CHECKING:
    from sglang.srt.beam_search.coordinator import BeamCoordinator
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
        DecodeKVCacheOffloadManager,
    )
    from sglang.srt.managers.auxiliary_output import HostAuxiliaryOutput
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.managers.scheduler_components.logprob_result_processor import (
        SchedulerLogprobResultProcessor,
    )
    from sglang.srt.managers.scheduler_components.metrics_reporter import (
        SchedulerMetricsReporter,
    )
    from sglang.srt.managers.scheduler_components.output_streamer import (
        SchedulerOutputStreamer,
    )
    from sglang.srt.managers.scheduler_components.request_list import ReqList
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.managers.utils import (
        EmbeddingBatchResult,
        GenerationBatchResult,
    )
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
        UocrSchedulerRuntime,
    )
    from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector

logger = logging.getLogger(__name__)


def _top_logprobs_to_lists(val, idx):
    # Top logprobs arrive as a per-row tensor list, or as one [rows, k] tensor
    # when every row asks for the same k.
    if torch.is_tensor(val):
        return val.tolist(), idx.tolist()
    if val:
        return _rows_to_lists(val), _rows_to_lists(idx)
    return val, idx


def _get_speculative_output_stride(result: GenerationBatchResult) -> int:
    """Return the padded per-request width in flattened speculative output."""
    stride = result.speculative_output_stride
    if stride is None:
        stride = result.speculative_num_draft_tokens
    if stride is None or stride < 1:
        raise RuntimeError("speculative result is missing a positive output row stride")
    return stride


def materialize_typed_customized_info(
    logits_output: Optional[LogitsProcessorOutput],
) -> None:
    """Convert the step's typed customized_info rows to host lists, once for
    the batch. A new dict: a graph replay's capture-time dict stays as is."""
    if logits_output is None or not logits_output.customized_info:
        return
    materialized = dict(logits_output.customized_info)
    for key, value in materialized.items():
        if isinstance(value, (TokenCustomizedInfo, RequestCustomizedInfo)):
            if value.ready is not None:
                value.ready.synchronize()
            materialized[key] = type(value)(value.rows.tolist())
    logits_output.customized_info = materialized


def _record_token_values(
    req: Req, key: str, row: List[Any], output_start: int, num_visible: int
) -> None:
    """Store a token row's visible values at their output positions."""
    if num_visible > len(row):
        raise RuntimeError(
            f"{key!r} has {len(row)} values for {num_visible} committed tokens"
        )
    values = req.customized_info.setdefault(key, [])
    if len(values) > output_start:
        raise RuntimeError(f"{key!r} has values past output position {output_start}")
    if len(values) < output_start:
        values.extend([None] * (output_start - len(values)))
    values.extend(row if num_visible == len(row) else row[:num_visible])


def _record_spec_verify(
    req: Req,
    num_correct_drafts: int,
    block_accept_len: Optional[int],
    cap_len: Optional[int],
    *,
    has_draft_proposals: bool = True,
) -> None:
    """Record a completed decode round in its own proposal population."""
    req.spec_verify_ct += 1
    if not has_draft_proposals:
        req.spec_target_only_ct += 1
        return
    req.spec_num_correct_drafts += num_correct_drafts
    req.update_spec_correct_drafts_histogram(num_correct_drafts)
    if block_accept_len is not None:
        req.spec_num_block_accept_tokens += block_accept_len
    if cap_len is not None:
        req.spec_num_cap_tokens += cap_len
        req.update_spec_cap_lens_histogram(cap_len)


def _rows_to_lists(rows: List[Union[torch.Tensor, list]]) -> List[list]:
    # A PP first stage receives the rows as lists (pp_output_rows_to_lists).
    if not torch.is_tensor(rows[0]):
        return rows
    # Without overlap scheduling the rows are still on the device, where every
    # `.tolist()` is a blocking device-to-host copy; read them back together.
    if (
        len(rows) < 2
        or rows[0].device.type == "cpu"
        or any(row.dim() != 1 for row in rows)
        or len({row.dtype for row in rows}) > 1
    ):
        return [row.tolist() for row in rows]
    flat = torch.cat(rows).tolist()
    lists = []
    start = 0
    for row in rows:
        lists.append(flat[start : start + row.numel()])
        start += row.numel()
    return lists


def update_req_reasoning_tokens(
    req: Req,
    next_token_id: Union[int, List[int]],
    model_config: Any,
) -> None:
    """Advance ``req``'s reasoning boundary and token count from committed tokens."""
    # shortcut: single-block reasoning prefix tracking (matches reasoning_tokens and ReasonerGrammarBackend); upgrade to multi-span tracking if interleaved mid-answer thinking needs stop exemption.
    if req._is_reasoning_over:
        return

    state = req.initial_reasoning_state
    if state == InitialReasoningState.CLOSED:
        req.mark_reasoning_over(0)
        return

    think_end_ids = model_config.think_end_ids
    if req._think_end_matcher is None:
        request_think_end_ids = get_request_reasoning_end_token_ids(
            req.sampling_params.custom_params,
            allowed_sequences=getattr(
                model_config, "request_selectable_think_end_id_sequences", None
            ),
        )
        if request_think_end_ids is not None:
            think_end_ids = request_think_end_ids
        if not think_end_ids:
            # Fail open when no reasoning terminator can be matched so user
            # stop strings are never permanently disabled until max_tokens.
            req.mark_reasoning_over(0)
            return

    lookahead_id = model_config.think_end_lookahead_id
    implicit_end_ids = None
    if (
        req._think_implicit_end_matchers is None
        and model_config.think_implicit_end_ids
        and req.sampling_params.ignore_stop_in_reasoning
        and (req.sampling_params.stop_strs or req.sampling_params.stop_regex_strs)
    ):
        implicit_end_ids = model_config.think_implicit_end_ids

    if state == InitialReasoningState.SELF_OPENED:
        think_start_ids = (
            model_config.think_start_ids or model_config.self_opened_think_start_ids
        )
        if not think_start_ids:
            req.mark_reasoning_over(0)
            return
        req.update_self_opened_reasoning_tokens(
            next_token_id,
            think_start_ids,
            think_end_ids,
            think_end_lookahead_id=lookahead_id,
            think_implicit_end_ids=implicit_end_ids,
        )
        return

    if state == InitialReasoningState.OPEN or req.require_reasoning:
        req.update_reasoning_tokens(
            next_token_id,
            think_end_ids,
            think_end_lookahead_id=lookahead_id,
            think_implicit_end_ids=implicit_end_ids,
        )
        return

    think_start_ids = model_config.self_opened_think_start_ids
    if think_start_ids:
        req.update_self_opened_reasoning_tokens(
            next_token_id,
            think_start_ids,
            think_end_ids,
            think_end_lookahead_id=lookahead_id,
            think_implicit_end_ids=implicit_end_ids,
        )
        return

    req.mark_reasoning_over(0)


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerBatchResultProcessor:
    is_generation: bool
    model_config: ModelConfig
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    tree_cache: BasePrefixCache
    hisparse_coordinator: Optional[HiSparseCoordinator]
    req_to_token_pool: ReqToTokenPool
    kv_weight_version_tracker: Optional[KvWeightVersionTracker]
    decode_offload_manager: Optional[DecodeKVCacheOffloadManager]
    metrics_collector: SchedulerMetricsCollector
    metrics_reporter: SchedulerMetricsReporter
    draft_worker: BaseTpWorker
    model_worker: BaseTpWorker
    logprob_result_processor: SchedulerLogprobResultProcessor
    output_streamer: SchedulerOutputStreamer
    beam_coordinator: BeamCoordinator
    request_retirer: RequestRetirer
    abort_request: Callable
    # Whether a request is still in the batch (running, prefill_launched or
    # chunked), so a step's frozen row for it may commit.
    still_in_batch: Callable
    # The scheduler's prefill_launched_reqs, which a HiSparse prefill leaves for
    # staging.
    prefill_launched_reqs: ReqList
    uocr_runtime: Optional[UocrSchedulerRuntime] = None
    grammar_sync_group: Any = None
    grammar_sync_entry: int = 0
    tp_leader_only_grammar: bool = False
    is_grammar_leader: bool = True

    def process_batch_result_prebuilt(self, batch: ScheduleBatch):
        assert current_disaggregation_mode() == DisaggregationMode.DECODE
        use_free_group = get_disagg().disaggregation_decode_enable_radix_cache
        if use_free_group:
            self.token_to_kv_pool_allocator.free_group_begin()
        release_ops: List[Callable[[], None]] = []
        for req in batch.reqs:
            req.time_stats.set_decode_prebuilt_finish_time()
            req.update_finish_state()
            if req.finished():
                req.time_stats.set_quick_finish_time()
                release_ops.append(
                    partial(self.request_retirer.release, req, checkpoint=True)
                )

        # With "first_decode", running requests send the prefill token with their
        # first decode output instead (--disaggregation-decode-first-token-stream).
        # Note: Logprobs should be handled on the prefill engine.
        if get_disagg().disaggregation_decode_first_token_stream == "admission":
            stream_reqs = batch.reqs
        else:
            stream_reqs = [req for req in batch.reqs if req.finished()]
        stream_then_release(
            stream=lambda: self.output_streamer.stream_output(
                stream_reqs, batch.return_logprob
            ),
            reqs=stream_reqs,
            release_ops=release_ops,
        )
        if use_free_group:
            self.token_to_kv_pool_allocator.free_group_end()

    def _maybe_collect_routed_experts(self, req: Req):
        """Collect routed experts for a finished request.

        Returns immediately if `return_routed_experts` was not set on the
        request, so non-opted-in reqs don't pay the host-gather cost.

        Honors the caller's absolute start so the response covers
        `[start_len, seqlen - 1)`. The default start_len is 0, which returns
        the full sequence. A PD decode server starts at the prompt length
        instead: prefill computed and returned the prompt rows.

        Logs a soft warning if the resulting tensor's row count differs from
        the expected `seqlen - 1 - start_len`, to catch silent regressions.
        """
        if not req.return_routed_experts:
            return
        capturer = get_global_experts_capturer()
        # Only the rank that sends outputs keeps routed experts on the host.
        if capturer is None or not capturer.has_host_cache:
            return
        start_len = req.routed_experts_start_len
        # Decode received the prompt KV by transfer and never ran those tokens, so
        # its host cache holds zeros or another request's rows in the prompt slots.
        if current_disaggregation_mode() == DisaggregationMode.DECODE:
            start_len = max(start_len, len(req.origin_input_ids))
        seqlen = len(req.origin_input_ids) + len(req.output_ids_through_stop)
        req.routed_experts = capturer.get_topk(
            req_pool_idx=req.kv.req_pool_idx,
            seqlen=seqlen,
            req_to_token_pool=self.req_to_token_pool,
            start_len=start_len,
        )

        expected_rows = max(0, seqlen - 1 - start_len)
        if (
            req.routed_experts is not None
            and req.routed_experts.shape[0] != expected_rows
        ):
            logger.warning(
                "routed_experts row-count mismatch for req %s: got %d, expected %d "
                "(seqlen=%d, raw_seqlen=%d, cached_tokens=%d, start_len=%s). "
                "This indicates a silent bug.",
                req.rid,
                req.routed_experts.shape[0],
                expected_rows,
                seqlen,
                req.seqlen,
                req.cached_tokens,
                start_len,
            )

    def _maybe_collect_indexer_topk(self, req: Req):
        capturer = get_global_indexer_capturer()
        if capturer is None:
            return
        seqlen = len(req.origin_input_ids) + len(req.output_ids_through_stop)
        req.indexer_topk = capturer.get_topk(
            req_pool_idx=req.kv.req_pool_idx,
            seqlen=seqlen,
            req_to_token_pool=self.req_to_token_pool,
        )

    def _maybe_collect_customized_info(
        self,
        i: int,
        req: Req,
        logits_output: LogitsProcessorOutput,
        num_new_tokens: int = 1,
    ):
        """``req`` has just committed ``num_new_tokens`` tokens."""
        if logits_output is not None and logits_output.customized_info is not None:
            if req.customized_info is None:
                req.customized_info = {}
            output_start = len(req.output_ids) - num_new_tokens
            for k, v in logits_output.customized_info.items():
                if isinstance(v, TokenCustomizedInfo):
                    num_visible = self._visible_output_len(req) - output_start
                    if num_visible > 0:
                        _record_token_values(
                            req, k, v.rows[i], output_start, num_visible
                        )
                    continue
                if isinstance(v, RequestCustomizedInfo):
                    # A re-prefill after retraction, or a running request in a
                    # mixed batch, starts past its first output and keeps its value.
                    if output_start == 0:
                        req.customized_info.setdefault(k, [v.rows[i]])
                    continue
                if k not in req.customized_info:
                    req.customized_info[k] = []
                # Copy the element so it doesn't retain the entire batch
                # tensor/array via a view reference.
                elem = v[i]
                if isinstance(elem, torch.Tensor):
                    elem = elem.clone()
                elif hasattr(elem, "copy") and callable(elem.copy):
                    elem = elem.copy()
                req.customized_info[k].append(elem)

    @staticmethod
    def _visible_output_len(req: Req) -> int:
        return req.finished_len if req.finished_len is not None else len(req.output_ids)

    @classmethod
    def snapshot_auxiliary_output_starts(
        cls,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> Optional[List[int]]:
        if result.auxiliary_host_output is None:
            return None
        return [cls._visible_output_len(req) for req in batch.reqs]

    @classmethod
    def _build_auxiliary_commits(
        cls,
        batch: ScheduleBatch,
        output_starts: List[int],
    ) -> List[Optional[CommittedTokens]]:
        commits: List[Optional[CommittedTokens]] = []
        for req, output_start in zip(batch.reqs, output_starts, strict=True):
            output_end = cls._visible_output_len(req)
            if output_end < output_start:
                raise RuntimeError("committed output length moved backwards")
            if output_end == output_start:
                commits.append(None)
                continue
            commits.append(
                CommittedTokens(
                    output_index=output_start,
                    token_ids=tuple(req.output_ids[output_start:output_end]),
                )
            )
        return commits

    @classmethod
    def consume_auxiliary_output(
        cls,
        batch: ScheduleBatch,
        output: HostAuxiliaryOutput,
        output_starts: List[int],
    ) -> None:
        output.consume(batch, cls._build_auxiliary_commits(batch, output_starts))

    def _rows_still_in_batch(self, batch: ScheduleBatch) -> List[bool]:
        """Each row of a launched step's frozen batch, checked against the requests
        still in the batch. A row whose request left after launch (finished,
        retracted, or aborted) commits and streams nothing, and only advances the
        offsets that index the result by batch row."""
        return [self.still_in_batch(req) for req in batch.reqs]

    @staticmethod
    def _reqs_still_in_batch(
        batch: ScheduleBatch, still_in_batch_rows: List[bool]
    ) -> List[Req]:
        return [
            req
            for req, row_still_in_batch in zip(batch.reqs, still_in_batch_rows)
            if row_still_in_batch
        ]

    def _flush_prefill(
        self,
        batch: ScheduleBatch,
        stream_reqs: List[Req],
        kv_ops: List[Callable[[], None]],
        skip_stream_req: Optional[Req],
    ) -> None:
        stream_then_release(
            stream=lambda: self.output_streamer.stream_output(
                stream_reqs, batch.return_logprob, skip_stream_req
            ),
            reqs=stream_reqs,
            release_ops=kv_ops,
        )
        self.token_to_kv_pool_allocator.free_group_end()

    def process_batch_result_prefill(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        skip_stream_req = None
        still_in_batch_rows = self._rows_still_in_batch(batch)
        self.token_to_kv_pool_allocator.free_group_begin()
        # Each generation row's KV work, queued in row order for _flush_prefill.
        kv_ops: List[Callable[[], None]] = []
        checkpoint_reqs: List[Req] = []

        if self.is_generation:
            if result.copy_done is not None:
                result.copy_done.synchronize()
            auxiliary_output_starts = self.snapshot_auxiliary_output_starts(
                batch, result
            )
            auxiliary_output = result.auxiliary_host_output
            if result.routed_experts_output is not None:
                result.routed_experts_output.finalize()
                result.routed_experts_output = None
            if result.indexer_topk_output is not None:
                result.indexer_topk_output.finalize()
                result.indexer_topk_output = None
            if (record := result.kv_weight_version_record) is not None:
                record.finalize(tracker=self.kv_weight_version_tracker)
                result.kv_weight_version_record = None

            (
                logits_output,
                next_token_ids,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = (
                result.logits_output,
                result.next_token_ids,
                result.extend_input_len_per_req,
                result.extend_logprob_start_len_per_req,
            )

            # Move next_token_ids and logprobs to cpu
            next_token_ids = next_token_ids.tolist()
            self.move_logprobs_to_cpu(batch=batch, logits_output=logits_output)
            self.materialize_sampling_mask_output(batch.reqs, logits_output)
            materialize_typed_customized_info(logits_output)

            self._validate_pp_skip_output_comm(batch, result, still_in_batch_rows)

            hidden_state_offset = 0
            prefill_hidden_capture_mode = self._get_prefill_hidden_capture_mode(
                batch,
            )

            # Without prefix sharing, decode reads only the SWA window, so a
            # completed prefill can return its out-of-window rows right away.
            retire_swa_after_prefill = (
                self.tree_cache.supports_swa()
                and not self.tree_cache.supports_prefix_sharing()
            )

            # Check finish conditions
            logprob_pt = 0
            prefill_grammar_sync_rows: List[Tuple[int, Req]] = []
            prefill_grammar_rejected: Optional[List[bool]] = (
                [False] * len(batch.reqs)
                if self.tp_leader_only_grammar and batch.has_grammar
                else None
            )

            for i, (req, next_token_id) in enumerate(zip(batch.reqs, next_token_ids)):
                is_middle_chunk = req is batch.chunked_req
                should_commit_output = still_in_batch_rows[i] and not is_middle_chunk
                # A reason here finishes the request without committing this
                # forward's output: a failed KV load or an unusable sampling mask.
                discard_finish_reason = (
                    req.discard_output_reason if should_commit_output else None
                )
                if (
                    should_commit_output
                    and discard_finish_reason is None
                    and req.return_sampling_mask
                ):
                    assert logits_output is not None
                    statuses = logits_output.next_token_sampling_mask_status
                    status = None if statuses is None else statuses[i]
                    discard_finish_reason = self.get_sampling_mask_finish_reason(
                        status=status
                    )
                if (
                    batch.return_hidden_states
                    and logits_output.hidden_states is not None
                ):
                    assert extend_input_len_per_req is not None
                    hidden_state_offset = self._append_prefill_hidden_states(
                        req=req,
                        logits_output=logits_output,
                        hidden_state_offset=hidden_state_offset,
                        capture_hidden_mode=prefill_hidden_capture_mode,
                        extend_input_len=extend_input_len_per_req[i],
                        store=(should_commit_output and discard_finish_reason is None),
                    )

                if not still_in_batch_rows[i]:
                    # Commit nothing; only move the input logprob pointer past
                    # this row.
                    if batch.return_logprob:
                        logprob_pt = self._apply_prefill_logprobs(
                            req=req,
                            i=i,
                            logits_output=logits_output,
                            extend_input_len_per_req=extend_input_len_per_req,
                            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                            next_token_ids=next_token_ids,
                            logprob_pt=logprob_pt,
                            store=False,
                            prefix_len=batch.prefix_lens[i],
                        )
                    continue

                if not is_middle_chunk:
                    req.time_stats.set_prefill_finished_time()
                    if (x := self.kv_weight_version_tracker) is not None:
                        x.fill_req_prefill_weight_versions(req)

                    if discard_finish_reason is not None:
                        req.request_finish(discard_finish_reason)
                        req.update_finish_state(0)
                    elif req.beam_group is not None:
                        # The relay point already replaced the sampled-token
                        # append; the group owns all finish semantics.
                        self.beam_coordinator.commit_prefill(
                            req, up_to_tick=batch.forward_iter
                        )
                    elif (
                        self.uocr_runtime is not None
                        and self.uocr_runtime.consume_spliced_prefill(req)
                    ):
                        # The overlap pages' text is already the first outputs.
                        req.update_finish_state()
                    else:
                        # req output_ids are set here
                        req.output_ids.append(next_token_id)

                        self._maybe_update_reasoning_tokens(req, next_token_id)

                        req.update_finish_state()
                    # A mixed spec tail committed its pending bonus token; advance
                    # so the next spec prepare_for_decode reserves from the right base.
                    if (
                        not req.finished()
                        and batch.decoding_reqs
                        and req in batch.decoding_reqs
                        and not batch.spec_algorithm.is_none()
                    ):
                        req.kv.commit_decode(1)
                    if req.finished():
                        if discard_finish_reason is None:
                            self._maybe_collect_routed_experts(req)
                            self._maybe_collect_indexer_topk(req)
                        if batch.decoding_reqs and req in batch.decoding_reqs:
                            kv_ops.append(partial(self._prepare_kv_cache_release, req))
                        kv_ops.append(
                            partial(
                                self.request_retirer.release,
                                req,
                                checkpoint=discard_finish_reason is None,
                            )
                        )
                        req.time_stats.set_completion_time()
                    elif not batch.decoding_reqs or req not in batch.decoding_reqs:
                        kv_ops.append(
                            partial(checkpoint_kv_cache, req, self.tree_cache)
                        )
                        checkpoint_reqs.append(req)
                        if get_memory().enable_hisparse:
                            kv_ops.append(
                                partial(
                                    self.hisparse_coordinator.admit_request_into_staging,
                                    req,
                                )
                            )
                        if retire_swa_after_prefill:
                            kv_ops.append(partial(self._retire_swa_after_prefill, req))
                    elif batch.forward_mode.is_mixed():
                        self._mamba_mixed_decode_update(req, batch, i)

                    if discard_finish_reason is None:
                        self._maybe_collect_customized_info(i, req, logits_output)

                    if batch.return_logprob:
                        logprob_pt = self._apply_prefill_logprobs(
                            req=req,
                            i=i,
                            logits_output=logits_output,
                            extend_input_len_per_req=extend_input_len_per_req,
                            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                            next_token_ids=next_token_ids,
                            logprob_pt=logprob_pt,
                            store=discard_finish_reason is None,
                            prefix_len=batch.prefix_lens[i],
                        )

                    if discard_finish_reason is not None:
                        continue

                    if req.return_sampling_mask:
                        self.add_sampling_mask_return_values(i, req, logits_output)

                    if req.grammar is not None:
                        advance_grammar = (
                            result.output_ids is None and not batch.is_prefill_only
                        )
                        if advance_grammar and self.tp_leader_only_grammar:
                            if prefill_grammar_rejected is None:
                                prefill_grammar_rejected = [False] * len(batch.reqs)
                            prefill_grammar_sync_rows.append((i, req))
                            if self.is_grammar_leader:
                                prefill_grammar_rejected[i] = (
                                    self._apply_prefill_grammar(
                                        req=req,
                                        next_token_id=next_token_id,
                                        advance=True,
                                    )
                                )
                            else:
                                req.grammar.finished = req.finished()
                        else:
                            self._apply_prefill_grammar(
                                req=req,
                                next_token_id=next_token_id,
                                # The sampling barrier may have advanced the FSM over
                                # this token; a prefill-only batch sampled no token.
                                advance=advance_grammar,
                            )

                else:
                    # being chunked reqs' prefill is not finished
                    # There is only at most one request being currently chunked.
                    # Because this request does not finish prefill,
                    # we don't want to stream the request currently being chunked.
                    skip_stream_req = req

                    # Incrementally update input logprobs.
                    if batch.return_logprob:
                        logprob_pt = self._apply_chunked_prefill_logprobs(
                            req=req,
                            i=i,
                            logits_output=logits_output,
                            extend_input_len_per_req=extend_input_len_per_req,
                            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                            logprob_pt=logprob_pt,
                            prefix_len=batch.prefix_lens[i],
                        )

                    req.time_stats.set_last_chunked_prefill_finish_time()

            if prefill_grammar_sync_rows:
                self._sync_tp_follower_grammar_states(
                    prefill_grammar_sync_rows,
                    grammar_rejected_rows=prefill_grammar_rejected,
                    sync_finished=True,
                )

        else:  # embedding or reward model
            if result.copy_done is not None:
                result.copy_done.synchronize()

            embeddings = self._convert_embeddings(
                result=result, batch=batch, still_in_batch_rows=still_in_batch_rows
            )
            phs = result.pooled_hidden_states

            if phs is not None:
                if isinstance(phs, list):
                    phs = [t.cpu().detach() for t in phs]
                else:
                    phs = phs.cpu().detach()

            # Check finish conditions
            for i, req in enumerate(batch.reqs):
                if not still_in_batch_rows[i]:
                    continue

                is_middle_chunk = req is batch.chunked_req
                if req.discard_output_reason is not None and not is_middle_chunk:
                    req.request_finish(req.discard_output_reason)
                    req.update_finish_state(0)
                    kv_ops.append(
                        partial(self.request_retirer.release, req, checkpoint=False)
                    )
                    req.time_stats.set_completion_time()
                    continue

                req.embedding = self._convert_embedding_for_response(
                    embeddings[i], req.encoding_format
                )
                if req.return_pooled_hidden_states and phs is not None:
                    req.pooled_hidden_state = phs[i]
                if not is_middle_chunk:
                    req.time_stats.set_prefill_finished_time()
                    if (x := self.kv_weight_version_tracker) is not None:
                        x.fill_req_prefill_weight_versions(req)
                    # Dummy output token for embedding models
                    req.output_ids.append(0)
                    req.update_finish_state()

                    if req.finished():
                        kv_ops.append(
                            partial(self.request_retirer.release, req, checkpoint=True)
                        )
                        req.time_stats.set_completion_time()
                    else:
                        kv_ops.append(
                            partial(checkpoint_kv_cache, req, self.tree_cache)
                        )
                else:
                    # being chunked reqs' prefill is not finished
                    req.time_stats.set_last_chunked_prefill_finish_time()

        # The state slots the queued checkpoints take, taken in one take.
        with self.tree_cache.lease_checkpoint_state_slots(checkpoint_reqs):
            if self.is_generation and auxiliary_output is not None:
                # Observers can defer finished responses only after release and before send.
                commits = self._build_auxiliary_commits(batch, auxiliary_output_starts)
                run_release_ops(kv_ops)
                auxiliary_output.consume(batch, commits)
            self._flush_prefill(
                batch,
                self._reqs_still_in_batch(batch, still_in_batch_rows),
                kv_ops,
                skip_stream_req,
            )

        can_run_cuda_graph = result.can_run_cuda_graph
        # None on decode->extend converted batches; they are decode work and
        # have no prefill stats to report.
        if batch.prefill_stats is not None:
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )

    def _convert_embeddings(
        self,
        *,
        result: EmbeddingBatchResult,
        batch: ScheduleBatch,
        still_in_batch_rows: List[bool],
    ) -> list:
        is_sparse = envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.is_set()

        embeddings = result.embeddings

        if is_sparse:
            batch_ids, token_ids = embeddings.indices()
            values = embeddings.values()

            embeddings = [{} for _ in range(embeddings.size(0))]
            for i in range(batch_ids.shape[0]):
                embeddings[batch_ids[i].item()][token_ids[i].item()] = values[i].item()
        else:
            keep_tensors = any(
                row_still_in_batch
                and req.encoding_format is not None
                and req.encoding_format.lower() != "float"
                for req, row_still_in_batch in zip(batch.reqs, still_in_batch_rows)
            )
            if keep_tensors:
                embeddings = [tensor.detach().cpu() for tensor in embeddings]
            elif isinstance(embeddings, torch.Tensor):
                embeddings = embeddings.tolist()
            else:
                embeddings = [tensor.tolist() for tensor in embeddings]
        return embeddings

    @staticmethod
    def _convert_embedding_for_response(
        embedding: Union[torch.Tensor, List[float]],
        encoding_format: Optional[str],
    ) -> Union[torch.Tensor, List[float]]:
        if encoding_format is not None and encoding_format.lower() != "float":
            return embedding
        return embedding.tolist() if isinstance(embedding, torch.Tensor) else embedding

    def move_logprobs_to_cpu(
        self,
        *,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
    ) -> None:
        if batch.return_logprob:
            # A request with flat prompt top logprobs keeps its spans, which
            # become its flat arrays without a list per row.
            keep_spans = None
            if logits_output.input_top_logprobs_val is not None:
                keep_spans = [req.return_flat_raw_top_logprobs for req in batch.reqs]
            logits_output.finalize_input_logprobs(keep_top_logprob_spans=keep_spans)
            if logits_output.next_token_logprobs is not None:
                logits_output.next_token_logprobs = (
                    logits_output.next_token_logprobs.tolist()
                )
            if logits_output.input_token_logprobs is not None:
                logits_output.input_token_logprobs = tuple(
                    logits_output.input_token_logprobs.tolist()
                )
            (
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            ) = _top_logprobs_to_lists(
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            )
            if logits_output.next_token_token_ids_logprobs_val:
                logits_output.next_token_token_ids_logprobs_val = [
                    v.tolist() if torch.is_tensor(v) else v
                    for v in logits_output.next_token_token_ids_logprobs_val
                ]

    def _apply_prefill_logprobs(
        self,
        *,
        req: Req,
        i: int,
        logits_output: LogitsProcessorOutput,
        extend_input_len_per_req: Optional[List[int]],
        extend_logprob_start_len_per_req: Optional[List[int]],
        next_token_ids: List[int],
        logprob_pt: int,
        prefix_len: int,
        store: bool = True,
    ) -> int:
        """Advance the logprob cursor, optionally storing this request's values."""
        assert extend_logprob_start_len_per_req is not None
        assert extend_input_len_per_req is not None
        extend_logprob_start_len = extend_logprob_start_len_per_req[i]
        extend_input_len = extend_input_len_per_req[i]

        num_input_logprobs = self.logprob_result_processor.calculate_num_input_logprobs(
            req,
            extend_input_len,
            extend_logprob_start_len,
            prefix_len,
        )

        if store and req.return_logprob:
            self.logprob_result_processor.add_logprob_return_values(
                i,
                req,
                logprob_pt,
                next_token_ids,
                num_input_logprobs,
                logits_output,
            )
        logprob_pt += num_input_logprobs
        return logprob_pt

    @staticmethod
    def _validate_pp_skip_output_comm(
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
        still_in_batch_rows: List[bool],
    ):
        """Validate PP skip output comm correctness.

        - When skip=True: all reqs must run a middle chunk (be batch.chunked_req)
          so placeholder zeros are never consumed via req.output_ids.append().
        - When skip=False: at least one req should consume next_token_ids
          (not be batch.chunked_req), otherwise warn.
        """
        if not envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.get():
            return

        if not getattr(result, "skipped_output_comm", False):
            if batch.forward_mode.is_extend() and not batch.forward_mode.is_prebuilt():
                has_consumed_output = any(
                    req is not batch.chunked_req
                    for req, row_still_in_batch in zip(batch.reqs, still_in_batch_rows)
                    if row_still_in_batch
                )
                if (
                    not has_consumed_output
                    and len(batch.reqs) > 0
                    and not batch.pp_linker_load
                ):
                    chunked = batch.chunked_req
                    logger.warning(
                        f"PP non-skip output comm: no req consumed next_token_ids. "
                        f"contains_last_prefill_chunk={batch.contains_last_prefill_chunk}, "
                        f"num_reqs={len(batch.reqs)}, "
                        f"chunked_rid={chunked.rid if chunked else None}"
                    )
            return

        for req, row_still_in_batch in zip(batch.reqs, still_in_batch_rows):
            if row_still_in_batch:
                assert req is batch.chunked_req, (
                    f"PP skip output comm invariant violated: req {req.rid} "
                    f"runs no middle chunk but output was skipped "
                    f"(contains_last_prefill_chunk="
                    f"{batch.contains_last_prefill_chunk}). "
                    f"Placeholder zeros would be appended to output_ids."
                )

    def _append_prefill_hidden_states(
        self,
        *,
        req: Req,
        logits_output: LogitsProcessorOutput,
        hidden_state_offset: int,
        capture_hidden_mode: CaptureHiddenMode,
        extend_input_len: int,
        store: bool = True,
    ) -> int:
        if capture_hidden_mode.is_full():
            start = hidden_state_offset
            hidden_state_offset += extend_input_len
            if not store or not req.return_hidden_states:
                return hidden_state_offset

            req_hidden_states = logits_output.hidden_states[start:hidden_state_offset]
            if req.return_hidden_states is True:
                req.hidden_states.append(req_hidden_states.cpu().clone().tolist())
            elif req.return_hidden_states == "last":
                req.hidden_states.append(req_hidden_states[-1].cpu().tolist())
        elif capture_hidden_mode.is_last():
            index = hidden_state_offset
            hidden_state_offset += 1
            if store and req.return_hidden_states:
                req.hidden_states.append(
                    logits_output.hidden_states[index].cpu().tolist()
                )
        else:
            raise ValueError(
                f"Unexpected hidden states capture mode: {capture_hidden_mode}"
            )
        return hidden_state_offset

    @staticmethod
    def _append_decode_hidden_states(
        *,
        req: Req,
        hidden_states: torch.Tensor,
        start: int,
        accept_len: int,
    ) -> None:
        if accept_len <= 0:
            return

        if req.return_hidden_states == "last":
            valid_accept_len = accept_len
            if req.finished_len is not None:
                step_start = len(req.output_ids) - accept_len
                valid_accept_len = max(
                    0,
                    min(accept_len, req.finished_len - step_start),
                )
            if valid_accept_len > 0:
                req.hidden_states[:] = [
                    hidden_states[start + valid_accept_len - 1].cpu().tolist()
                ]
        else:
            req.hidden_states.extend(
                hidden_states[start : start + accept_len].cpu().tolist()
            )

    @staticmethod
    def _get_prefill_hidden_capture_mode(batch: ScheduleBatch) -> CaptureHiddenMode:
        return get_required_capture_hidden_mode(
            max(
                batch.return_hidden_states_mode,
                get_server_return_hidden_states_mode(),
            ),
            batch.spec_info,
        )

    def _apply_prefill_grammar(
        self, *, req: Req, next_token_id: int, advance: bool
    ) -> bool:
        rejected = False
        if advance:
            # FIXME: this try-except block is for handling unexpected xgrammar issue.
            try:
                req.grammar.accept_token(next_token_id)
            except ValueError as e:
                rejected = True
                # Grammar accept_token can raise ValueError if the token is not in the
                # grammar. This can happen if the grammar is not set correctly or the
                # token is invalid.
                logger.error(
                    f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                )
                req.request_finish(
                    FINISH_ABORT(
                        f"Grammar accept_token failed: {e}",
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "InternalServerError",
                    )
                )
        req.grammar.finished = req.finished()
        return rejected

    def _sync_tp_follower_grammar_states(
        self,
        sync_rows: List[Tuple[int, Req]],
        *,
        grammar_rejected_rows: List[bool],
        output_ids: Optional[List[List[int]]] = None,
        sync_finished: bool = False,
    ) -> None:
        # Bit 0: grammar.is_terminated(), bit 1: accept_token rejected the token.
        if self.is_grammar_leader:
            flags = torch.tensor(
                [
                    (1 if req.grammar.is_terminated() else 0)
                    | (2 if grammar_rejected_rows[row_idx] else 0)
                    for row_idx, req in sync_rows
                ],
                dtype=torch.uint8,
            )
        else:
            flags = torch.empty(len(sync_rows), dtype=torch.uint8)

        torch.distributed.broadcast(
            flags,
            src=self.grammar_sync_entry,
            group=self.grammar_sync_group,
        )
        flag_list = flags.tolist()

        abort_msgs: dict[int, str] = {}
        if any(flag & 2 for flag in flag_list):
            payload: list[object] = [None]
            if self.is_grammar_leader:
                payload[0] = {
                    j: (
                        req.to_finish.message
                        if isinstance(req.to_finish, FINISH_ABORT)
                        else "Grammar accept_token failed"
                    )
                    for j, (row_idx, req) in enumerate(sync_rows)
                    if grammar_rejected_rows[row_idx]
                }
            torch.distributed.broadcast_object_list(
                payload,
                src=self.grammar_sync_entry,
                group=self.grammar_sync_group,
            )
            abort_msgs = payload[0]

        if self.is_grammar_leader:
            return

        for j, ((row_idx, req), flag) in enumerate(
            zip(sync_rows, flag_list, strict=True)
        ):
            req.grammar.set_terminated(bool(flag & 1))
            if flag & 2:
                grammar_rejected_rows[row_idx] = True
                if output_ids is not None:
                    output_ids[row_idx] = []
                req.request_finish(
                    FINISH_ABORT(
                        abort_msgs[j],
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "InternalServerError",
                    )
                )
            if sync_finished:
                req.grammar.finished = req.finished()

    def _apply_chunked_prefill_logprobs(
        self,
        *,
        req: Req,
        i: int,
        logits_output: LogitsProcessorOutput,
        extend_input_len_per_req: Optional[List[int]],
        extend_logprob_start_len_per_req: Optional[List[int]],
        logprob_pt: int,
        prefix_len: int,
    ) -> int:
        extend_logprob_start_len = extend_logprob_start_len_per_req[i]
        extend_input_len = extend_input_len_per_req[i]
        if extend_logprob_start_len < extend_input_len:
            # Update input logprobs.
            num_input_logprobs = (
                self.logprob_result_processor.calculate_num_input_logprobs(
                    req,
                    extend_input_len,
                    extend_logprob_start_len,
                    prefix_len,
                )
            )
            if req.return_logprob:
                self.logprob_result_processor.add_input_logprob_return_values(
                    i,
                    req,
                    logits_output,
                    logprob_pt,
                    num_input_logprobs,
                    last_prefill_chunk=False,
                )
            logprob_pt += num_input_logprobs
        return logprob_pt

    def _settle_spec_v2_verify(
        self,
        result: GenerationBatchResult,
        batch: ScheduleBatch,
        still_in_batch_rows: List[bool],
        output_ids: List[List[int]],
    ) -> None:
        if not result.output_emitted:
            self.metrics_reporter.snapshot_spec_decode_metrics(batch, result)

        accept_lens = result.accept_lens_cpu
        num_non_draft = result.num_non_draft_tokens_per_req
        result.num_correct_drafts_per_req_cpu = [
            length - num_non_draft for length in accept_lens
        ]
        result.num_correct_drafts = sum(result.num_correct_drafts_per_req_cpu)

        block_accept_lens = (
            result.block_accept_lens.tolist()
            if result.block_accept_lens is not None
            else None
        )
        result.num_block_accept_tokens = (
            sum(block_accept_lens) if block_accept_lens else 0
        )
        cap_lens = result.cap_lens.tolist() if result.cap_lens is not None else None
        result.num_cap_tokens = sum(cap_lens) if cap_lens else 0

        # Feed the adaptive controller now that accept_lens is on CPU,
        # instead of doing a synchronous GPU→CPU copy in the worker hot path.
        # BaseSpecWorker provides a no-op default for non-adaptive workers.
        self.model_worker.on_verify_complete_cpu(
            result.num_correct_drafts_per_req_cpu, batch_size=len(batch.reqs)
        )

        for i, req in enumerate(batch.reqs):
            if not still_in_batch_rows[i]:
                # Nothing to settle: no worker pre-claims the bonus, so
                # kv_committed_len already holds the committed prefix.
                continue

            # Commit the full accepted run (drafts + bonus).
            req.kv.commit_decode(len(output_ids[i]))
            if not result.output_emitted:
                _record_spec_verify(
                    req,
                    result.num_correct_drafts_per_req_cpu[i],
                    None if block_accept_lens is None else block_accept_lens[i],
                    None if cap_lens is None else cap_lens[i],
                    has_draft_proposals=result.has_draft_proposals,
                )

    def _accept_grammar_tokens(
        self, req: Req, tokens: Union[int, List[int]]
    ) -> Tuple[List[int], bool]:
        """Advance the grammar over the accepted token(s), stopping at the token
        that terminates it.

        Returns the retained prefix, never committed past grammar completion or
        a rejected token, and whether a token was rejected. Advances the grammar
        FSM only -- ``grammar.finished`` is
        synced by the caller once the finish state is updated.
        """
        if isinstance(tokens, int):
            tokens = [tokens]
        retained = []
        rejected = False
        try:
            for token_id in tokens:
                req.grammar.accept_token(token_id)
                retained.append(token_id)
                if req.grammar.is_terminated():
                    break
        except ValueError as e:
            rejected = True
            # accept_token raises ValueError if the token is not in the grammar
            # (misconfigured grammar or invalid token); abort the request.
            logger.error(
                f"Grammar accept_token failed for req {req.rid} with token "
                f"{tokens}: {e}"
            )
            req.request_finish(
                FINISH_ABORT(
                    f"Grammar accept_token failed: {e}",
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "InternalServerError",
                )
            )
        return retained, rejected

    def resolve_output_ids(
        self, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> List[List[int]]:
        """Per row, the output ids ``result`` adds to req.output_ids, memoized on
        it. Advances the grammar FSM, cutting a decode run where it terminates."""
        if result.output_ids is not None:
            return result.output_ids
        still_in_batch_rows = self._rows_still_in_batch(batch)
        if result.copy_done is not None:
            result.copy_done.synchronize()
        next_token_ids = result.next_token_ids
        # CUDA workers return a tensor, MLX a host list[int].
        if torch.is_tensor(next_token_ids):
            next_token_ids = next_token_ids.tolist()

        output_ids = []
        grammar_rejected_rows = [False] * len(batch.reqs)
        tp_sync_rows: List[Tuple[int, Req]] = []
        if batch.forward_mode.is_decode():
            if batch.spec_algorithm.is_none():
                accept_lens = [1] * len(batch.reqs)
                stride = 1
            else:
                accept_lens = result.accept_lens_cpu = result.accept_lens.tolist()
                stride = _get_speculative_output_stride(result)
            for i, req in enumerate(batch.reqs):
                run = next_token_ids[i * stride : i * stride + accept_lens[i]]
                # The beam coordinator commits a beam row's tokens.
                if (
                    req.grammar is not None
                    and still_in_batch_rows[i]
                    and req.beam_group is None
                ):
                    if self.tp_leader_only_grammar:
                        tp_sync_rows.append((i, req))
                    if self.is_grammar_leader:
                        run, grammar_rejected_rows[i] = self._accept_grammar_tokens(
                            req, run
                        )
                output_ids.append(run)
        else:
            for i, req in enumerate(batch.reqs):
                if req is batch.chunked_req:
                    output_ids.append([])
                    continue
                if req.grammar is not None and still_in_batch_rows[i]:
                    if self.tp_leader_only_grammar:
                        tp_sync_rows.append((i, req))
                    if self.is_grammar_leader:
                        _, grammar_rejected_rows[i] = self._accept_grammar_tokens(
                            req, next_token_ids[i]
                        )
                if self.uocr_runtime is not None and self.uocr_runtime.splices_prefill(
                    req
                ):
                    output_ids.append([])
                else:
                    output_ids.append([next_token_ids[i]])

        if tp_sync_rows:
            self._sync_tp_follower_grammar_states(
                tp_sync_rows,
                grammar_rejected_rows=grammar_rejected_rows,
                output_ids=output_ids if batch.forward_mode.is_decode() else None,
            )

        result.output_ids = output_ids
        result.grammar_rejected_rows = grammar_rejected_rows
        return output_ids

    def _can_emit_before_retire(
        self, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> bool:
        """Whether emit_decode_output may send this result ahead of its retire.

        It takes a spec-v2 decode result whose grammar advance has already waited
        for the tokens, and whose response is made of those tokens, the finish
        state they produce, the step's typed customized info and its auxiliary
        output. What only the retire attaches to a response keeps the result
        whole: logprobs, hidden states, sampling masks, captured top-k, weight
        versions and untyped customized info, which a caller may still add to.
        So do a beam group, whose group decides its finish, the UOCR runtime,
        whose forced tokens are read at stream time, and a custom logit
        processor, whose next sample reads the pending output ids the barrier
        returns on top of req.output_ids.
        """
        if not (
            batch.forward_mode.is_decode()
            and batch.has_grammar
            and not batch.spec_algorithm.is_none()
            and result.accept_lens is not None
        ):
            return False
        if (
            batch.return_logprob
            or self.uocr_runtime is not None
            or result.routed_experts_output is not None
            or result.indexer_topk_output is not None
            or result.kv_weight_version_record is not None
            or get_global_indexer_capturer() is not None
        ):
            return False
        logits_output = result.logits_output
        if logits_output is not None and logits_output.customized_info:
            if not all(
                isinstance(value, (TokenCustomizedInfo, RequestCustomizedInfo))
                for value in logits_output.customized_info.values()
            ):
                return False
        return not any(
            req.beam_group is not None
            or req.custom_logit_processor is not None
            or req.return_logprob
            or req.return_hidden_states
            or req.return_sampling_mask
            or req.return_routed_experts
            for req in batch.reqs
        )

    def emit_decode_output(
        self, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Commit a queued spec-v2 decode result's tokens to its requests and
        stream them, ahead of the retire in process_batch_result_decode.

        Only what a response is made of moves here: the accepted tokens, the
        finish state they produce, the per-request verify counters, and the
        step's customized info and auxiliary output. Everything that holds or
        frees memory (the KV commit, mamba, the release) stays with the retire,
        which skips this half through ``result.output_emitted``. Idempotent; a
        result _can_emit_before_retire refuses is left whole.

        The caller owns the claim that nothing it runs between this call and the
        retire reads or withholds a request's finish state.
        """
        if result.output_emitted or not self._can_emit_before_retire(result, batch):
            return
        if result.copy_done is not None:
            result.copy_done.synchronize()
        still_in_batch_rows = self._rows_still_in_batch(batch)
        auxiliary_output_starts = self.snapshot_auxiliary_output_starts(batch, result)
        logits_output = result.logits_output
        materialize_typed_customized_info(logits_output)
        # Reads each request's length before this result's tokens extend it.
        self.metrics_reporter.snapshot_spec_decode_metrics(batch, result)
        output_ids = self.resolve_output_ids(result, batch)

        accept_lens = result.accept_lens_cpu
        block_accept_lens = (
            result.block_accept_lens.tolist()
            if result.block_accept_lens is not None
            else None
        )
        cap_lens = result.cap_lens.tolist() if result.cap_lens is not None else None
        num_non_draft = result.num_non_draft_tokens_per_req

        emitted_accept_tokens = [None] * len(batch.reqs)
        for i, req in enumerate(batch.reqs):
            if not still_in_batch_rows[i]:
                continue
            accept_tokens = output_ids[i]
            num_accept_tokens = len(accept_tokens)
            _record_spec_verify(
                req,
                accept_lens[i] - num_non_draft,
                None if block_accept_lens is None else block_accept_lens[i],
                None if cap_lens is None else cap_lens[i],
                has_draft_proposals=result.has_draft_proposals,
            )
            req.time_stats.set_last_decode_finish_time()
            req.output_ids.extend(accept_tokens)
            self._maybe_update_reasoning_tokens(req, accept_tokens)
            req.update_finish_state(num_accept_tokens)
            if req.finished():
                self._check_early_finish_kv_len(req, num_accept_tokens)
                req.time_stats.set_completion_time()
            self._maybe_collect_customized_info(
                i, req, logits_output, num_accept_tokens
            )
            emitted_accept_tokens[i] = accept_tokens
        result.emitted_accept_tokens = emitted_accept_tokens
        result.output_emitted = True

        if result.auxiliary_host_output is not None:
            self.consume_auxiliary_output(
                batch, result.auxiliary_host_output, auxiliary_output_starts
            )
        self.output_streamer.stream_output(
            self._reqs_still_in_batch(batch, still_in_batch_rows), batch.return_logprob
        )

    @staticmethod
    def _check_early_finish_kv_len(req: Req, num_accept_tokens: int) -> None:
        """Streaming sets finished_len to the whole output and the later release
        caps the request's KV there, so the committed KV must not exceed the
        prompt plus the output."""
        if req.finished_len is not None:
            return
        committed_len = req.kv.kv_committed_len + num_accept_tokens
        visible_len = len(req.origin_input_ids) + len(req.output_ids)
        if committed_len > visible_len:
            raise RuntimeError(
                f"req {req.rid} finishes with {committed_len} committed KV tokens "
                f"but {visible_len} prompt and output tokens; streaming it before "
                "its release would shorten the KV it owns"
            )

    @staticmethod
    def _check_emitted_output(
        result: GenerationBatchResult,
        output_ids: List[List[int]],
        still_in_batch_rows: List[bool],
    ) -> None:
        """The retire settles exactly the rows and tokens emit_decode_output sent."""
        for i, (emitted, resolved, row_still_in_batch) in enumerate(
            zip(
                result.emitted_accept_tokens,
                output_ids,
                still_in_batch_rows,
                strict=True,
            )
        ):
            expected = resolved if row_still_in_batch else None
            if emitted != expected:
                raise RuntimeError(
                    f"decode result row {i} was emitted early as {emitted} but "
                    f"retires as {expected}"
                )

    def process_batch_result_idle(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        if result.copy_done is not None:
            result.copy_done.synchronize()

        self.output_streamer._stream_output_generation(
            batch.reqs, batch.return_logprob, is_idle_batch=True
        )

    def process_batch_result_decode(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        if result.copy_done is not None:
            result.copy_done.synchronize()
        still_in_batch_rows = self._rows_still_in_batch(batch)
        auxiliary_output_starts = self.snapshot_auxiliary_output_starts(batch, result)
        auxiliary_output = result.auxiliary_host_output
        if result.routed_experts_output is not None:
            result.routed_experts_output.finalize()
            result.routed_experts_output = None
        if result.indexer_topk_output is not None:
            result.indexer_topk_output.finalize()
            result.indexer_topk_output = None
        if (record := result.kv_weight_version_record) is not None:
            record.finalize(tracker=self.kv_weight_version_tracker)
            result.kv_weight_version_record = None

        logits_output, can_run_cuda_graph = (
            result.logits_output,
            result.can_run_cuda_graph,
        )
        self.materialize_sampling_mask_output(batch.reqs, logits_output)
        if not result.output_emitted:
            materialize_typed_customized_info(logits_output)

        output_ids, next_token_logprobs = self._normalize_decode_outputs(
            batch=batch,
            result=result,
            still_in_batch_rows=still_in_batch_rows,
            logits_output=logits_output,
        )
        if result.output_emitted:
            self._check_emitted_output(result, output_ids, still_in_batch_rows)

        batch_size = batch.batch_size()
        num_generated_tokens = result.get_num_generated_tokens(batch_size)
        if not batch.spec_algorithm.is_none() and result.has_draft_proposals:
            self.metrics_reporter.update_spec_metrics(
                batch_size,
                result.num_correct_drafts,
                num_accept_tokens=num_generated_tokens,
                num_block_accept_tokens=result.num_block_accept_tokens,
                num_cap_tokens=result.num_cap_tokens,
            )
        if get_observability().enable_metrics:
            self.metrics_collector.increment_decode_cuda_graph_pass(
                value=can_run_cuda_graph
            )

        self.token_to_kv_pool_allocator.free_group_begin()
        # Releases of the requests finishing in this step, run after their send.
        release_ops: List[Callable[[], None]] = []

        # Folds the relay point's selection into the DAG and sets the finish
        # states the loop below observes. Beam + spec is rejected at admission.
        reqs_still_in_batch = self._reqs_still_in_batch(batch, still_in_batch_rows)
        num_uncommitted_tokens = 0
        if batch.spec_algorithm.is_none() and logits_output is not None:
            self.beam_coordinator.commit_decode(reqs_still_in_batch, batch.forward_iter)

        for i, req in enumerate(batch.reqs):
            req: Req

            if not still_in_batch_rows[i]:
                # Left the batch after launch; its over-allocated tokens are
                # freed in `release_kv_cache`.
                continue

            if result.output_emitted:
                # emit_decode_output committed this row's tokens, settled its
                # finish state and streamed it; what holds memory settles here.
                self._handle_finish_state_updated_req(
                    req,
                    batch,
                    result,
                    i,
                    logits_output,
                    len(output_ids[i]),
                    output_emitted=True,
                )
                if req.grammar is not None:
                    req.grammar.finished = req.finished()
                continue

            if req.beam_group is not None:
                req.time_stats.set_last_decode_finish_time()
                self._handle_finish_state_updated_req(
                    req, batch, result, i, logits_output, release_ops=release_ops
                )
                continue

            row_output_ids = output_ids[i]
            is_spec = not batch.spec_algorithm.is_none()

            req.time_stats.set_last_decode_finish_time()
            sampling_mask_finish_reason = None
            if req.return_sampling_mask:
                statuses = logits_output.next_token_sampling_mask_status
                status = None if statuses is None else statuses[i]
                sampling_mask_finish_reason = self.get_sampling_mask_finish_reason(
                    status=status
                )
            if sampling_mask_finish_reason is not None:
                req.request_finish(sampling_mask_finish_reason)
                new_accept_len = 0
            else:
                req.output_ids.extend(row_output_ids)
                new_accept_len = len(row_output_ids)
                self._maybe_update_reasoning_tokens(req, row_output_ids)
            req.update_finish_state(new_accept_len)

            # A grammar-rejected non-spec row commits nothing: its KV is one slot
            # longer than its tokens under overlap, so no checkpoint.
            grammar_rejected = not is_spec and result.grammar_rejected_rows[i]
            if sampling_mask_finish_reason is not None or grammar_rejected:
                if grammar_rejected:
                    req.grammar.finished = req.finished()
                num_uncommitted_tokens += (
                    result.num_correct_drafts_per_req_cpu[i]
                    + result.num_non_draft_tokens_per_req
                    if is_spec
                    else 1
                )
                self._release_uncommitted_abort(req, release_ops=release_ops)
                continue

            self._handle_finish_state_updated_req(
                req,
                batch,
                result,
                i,
                logits_output,
                new_accept_len,
                release_ops=release_ops,
            )

            if req.return_logprob:
                self._apply_decode_logprobs(
                    req=req,
                    i=i,
                    batch=batch,
                    row_output_ids=row_output_ids,
                    next_token_logprobs=next_token_logprobs,
                    logits_output=logits_output,
                )

            if req.return_sampling_mask:
                self.add_sampling_mask_return_values(
                    i, req, logits_output, accept_len=new_accept_len
                )

            if req.return_hidden_states and logits_output.hidden_states is not None:
                # hidden_states is [bs * stride, hidden_dim], one row per emitted
                # token; speculative workers record their padded row width.
                stride = _get_speculative_output_stride(result) if is_spec else 1
                accept_len = len(row_output_ids)
                start = i * stride
                self._append_decode_hidden_states(
                    req=req,
                    hidden_states=logits_output.hidden_states,
                    start=start,
                    accept_len=accept_len,
                )

            if req.grammar is not None:
                req.grammar.finished = req.finished()

        if not result.output_emitted:
            if auxiliary_output is not None:
                # A consumer may defer_response a finished request: release first.
                run_release_ops(release_ops)
                self.consume_auxiliary_output(
                    batch,
                    auxiliary_output,
                    auxiliary_output_starts,
                )
            stream_then_release(
                stream=lambda: self.output_streamer.stream_output(
                    reqs_still_in_batch, batch.return_logprob
                ),
                reqs=reqs_still_in_batch,
                release_ops=release_ops,
            )
        self.token_to_kv_pool_allocator.free_group_end()

        self.metrics_reporter.num_generated_tokens += (
            num_generated_tokens - num_uncommitted_tokens
        )
        self.metrics_reporter.forward_ct_decode = (
            self.metrics_reporter.forward_ct_decode + 1
        ) % (1 << 30)
        self.metrics_reporter.report_decode_stats(
            can_run_cuda_graph,
            running_batch=batch,
            num_generated_tokens=num_generated_tokens,
        )

    def _normalize_decode_outputs(
        self,
        *,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        still_in_batch_rows: List[bool],
        logits_output: LogitsProcessorOutput,
    ) -> Tuple[List[List[int]], Optional[List[float]]]:
        next_token_logprobs = None
        output_ids = self.resolve_output_ids(result, batch)
        if not batch.spec_algorithm.is_none():
            self._settle_spec_v2_verify(result, batch, still_in_batch_rows, output_ids)

        if batch.return_logprob:
            next_token_logprobs = logits_output.next_token_logprobs.tolist()
            (
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            ) = _top_logprobs_to_lists(
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            )

            if logits_output.next_token_token_ids_logprobs_val:
                logits_output.next_token_token_ids_logprobs_val = _rows_to_lists(
                    logits_output.next_token_token_ids_logprobs_val
                )
        return output_ids, next_token_logprobs

    def _apply_decode_logprobs(
        self,
        *,
        req: Req,
        i: int,
        batch: ScheduleBatch,
        row_output_ids: List[int],
        next_token_logprobs: list,
        logits_output: LogitsProcessorOutput,
    ) -> None:
        # accepted_ids is already a per-req list; non-spec logprobs are flat, so
        # the scalar logprob still needs wrapping.
        if not batch.spec_algorithm.is_none():
            accepted_logprobs = next_token_logprobs[i]
            accepted_ids = row_output_ids
            max_accept = len(accepted_logprobs)
        else:
            accepted_logprobs = [next_token_logprobs[i]]
            accepted_ids = row_output_ids
            max_accept = 1

        for j, tok_id in enumerate(accepted_ids):
            self.logprob_result_processor.append_output_token_logprobs(
                req,
                tok_id,
                accepted_logprobs[j],
                row=i * max_accept + j,
                top_logprobs_val=logits_output.next_token_top_logprobs_val,
                top_logprobs_idx=logits_output.next_token_top_logprobs_idx,
                token_ids_logprobs_val=logits_output.next_token_token_ids_logprobs_val,
                token_ids_logprobs_idx=logits_output.next_token_token_ids_logprobs_idx,
            )

    def add_sampling_mask_return_values(
        self,
        i: int,
        req: Req,
        output: LogitsProcessorOutput,
        *,
        accept_len: int = 1,
    ) -> None:
        """Attach sparse sampling support metadata to the return values."""
        masks = output.next_token_sampling_mask_idx[i]
        logprobs = output.next_token_sampling_logprobs[i]
        if not isinstance(masks, list):
            req.sampling_mask_rows.append(masks, logprobs)
            return
        # Speculative rows carry one support per accepted token; drop the ones
        # past finished_len, as output_ids is trimmed there.
        step_start = len(req.output_ids) - accept_len
        num_visible = max(
            0, min(accept_len, self._visible_output_len(req) - step_start)
        )
        for token in range(num_visible):
            req.sampling_mask_rows.append(masks[token], logprobs[token])

    @staticmethod
    def _fill_speculative_sampling_mask_rows(
        *,
        reqs: List[Req],
        batch_indices: List[int],
        num_accept_tokens: List[int],
        lengths: List[List[int]],
        statuses: List[List[int]],
        token_ids: np.ndarray,
        selected_logprobs: np.ndarray,
        support_logprobs: Optional[np.ndarray],
        masks: list,
        logprobs: list,
        status_by_batch: list,
    ) -> None:
        """Speculative rows carry one support per draft position; keep the
        accepted prefix, as a list with one entry per accepted token."""
        assert len(batch_indices) == len(num_accept_tokens)
        support_row = 0
        for row, batch_index in enumerate(batch_indices):
            returns_support_logprobs = (
                reqs[batch_index].sampling_logprobs_mode == "support"
            )
            num_tokens = num_accept_tokens[row]
            status = max(statuses[row][:num_tokens])
            status_by_batch[batch_index] = status
            if status == SamplingMaskStatus.OK:
                row_lengths = lengths[row][:num_tokens]
                masks[batch_index] = [
                    token_ids[row, token, :length]
                    for token, length in enumerate(row_lengths)
                ]
                if returns_support_logprobs:
                    logprobs[batch_index] = [
                        support_logprobs[support_row, token, :length]
                        for token, length in enumerate(row_lengths)
                    ]
                else:
                    logprobs[batch_index] = [
                        selected_logprobs[row, token : token + 1]
                        for token in range(num_tokens)
                    ]
            if returns_support_logprobs:
                support_row += 1

    @staticmethod
    def materialize_sampling_mask_output(
        reqs: List[Req],
        output: Optional[LogitsProcessorOutput],
    ) -> None:
        """Convert opted-in tensor rows to batch-aligned host rows."""
        if output is None or output.sampling_mask_output is None:
            return

        sampling_output = output.sampling_mask_output
        batch_indices = [i for i, req in enumerate(reqs) if req.return_sampling_mask]
        lengths = sampling_output.lengths.tolist()
        statuses = sampling_output.statuses.tolist()
        assert len(batch_indices) == len(lengths)

        batch_size = len(reqs)
        masks = [None] * batch_size
        logprobs = [None] * batch_size
        status_by_batch = [None] * batch_size
        token_ids = sampling_output.token_ids.cpu().numpy()
        selected_logprobs = sampling_output.selected_logprobs.cpu().numpy()
        support_logprobs = (
            None
            if sampling_output.support_logprobs is None
            else sampling_output.support_logprobs.cpu().numpy()
        )
        if sampling_output.num_accept_tokens is not None:
            SchedulerBatchResultProcessor._fill_speculative_sampling_mask_rows(
                reqs=reqs,
                batch_indices=batch_indices,
                num_accept_tokens=sampling_output.num_accept_tokens.tolist(),
                lengths=lengths,
                statuses=statuses,
                token_ids=token_ids,
                selected_logprobs=selected_logprobs,
                support_logprobs=support_logprobs,
                masks=masks,
                logprobs=logprobs,
                status_by_batch=status_by_batch,
            )
            output.next_token_sampling_mask_idx = masks
            output.next_token_sampling_logprobs = logprobs
            output.next_token_sampling_mask_status = status_by_batch
            output.sampling_mask_output = None
            return

        support_row = 0
        for row, batch_index in enumerate(batch_indices):
            returns_support_logprobs = (
                reqs[batch_index].sampling_logprobs_mode == "support"
            )
            status = int(statuses[row])
            length = int(lengths[row])
            status_by_batch[batch_index] = status
            if status == SamplingMaskStatus.OK:
                masks[batch_index] = token_ids[row, :length]
                if returns_support_logprobs:
                    logprobs[batch_index] = support_logprobs[support_row, :length]
                else:
                    logprobs[batch_index] = selected_logprobs[row : row + 1]
            if returns_support_logprobs:
                support_row += 1

        output.next_token_sampling_mask_idx = masks
        output.next_token_sampling_logprobs = logprobs
        output.next_token_sampling_mask_status = status_by_batch
        output.sampling_mask_output = None

    def get_sampling_mask_finish_reason(
        self,
        *,
        status: Optional[int],
    ) -> Optional[FINISH_ABORT]:
        if status == SamplingMaskStatus.OK:
            return None
        if status == SamplingMaskStatus.OVERFLOW:
            return FINISH_ABORT(
                "Sampling support exceeds --sampling-mask-max-tokens="
                f"{get_exec().features.sampling_mask_max_tokens}, commonly because "
                "of cutoff ties. Lower top_k to leave more headroom or increase "
                "the server limit.",
                HTTPStatus.BAD_REQUEST,
                "BadRequestError",
            )
        if status is None:
            return FINISH_ABORT(
                "The sampling backend did not return captured sampling support.",
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "InternalServerError",
            )
        assert status == SamplingMaskStatus.INVALID
        return FINISH_ABORT(
            "The sampling backend selected a token outside its captured sampling "
            "support.",
            HTTPStatus.INTERNAL_SERVER_ERROR,
            "InternalServerError",
        )

    def _retire_swa_after_prefill(self, req: Req) -> None:
        if req.kv.holds_kv:
            retire_window(req, req.seqlen - 1, self.tree_cache)

    def _prepare_kv_cache_release(self, req: Req) -> None:
        # Only workers that keep KV outside the pool (MLX) define the hook.
        prepare_release = getattr(
            self.model_worker, "prepare_for_kv_cache_release", None
        )
        if callable(prepare_release):
            prepare_release(req)

    def _release_finished_req(self, req: Req, *, cache: bool) -> None:
        if get_disagg().disaggregation_decode_enable_offload_kvcache:
            if cache:
                # The release waits for every Device->Host copy of the request to land.
                self.decode_offload_manager.offload_kv_cache(req)
            self.decode_offload_manager.finalize_release_on_finish(req)
        else:
            self._prepare_kv_cache_release(req)
            checkpoint = cache and (
                req.mamba_lazy_checkpoint
                if get_exec().mamba.enable_mamba_extra_buffer_lazy
                else True
            )
            self.request_retirer.release(req, checkpoint=checkpoint)

    def _release_uncommitted_abort(
        self, req: Req, *, release_ops: Optional[List[Callable[[], None]]] = None
    ) -> None:
        """Release a request whose step committed no output."""
        release_held_video_tail(req.rid)
        if req.multimodal_inputs is not None and req.session is None:
            req.multimodal_inputs.release_features()
        release = partial(self._release_finished_req, req, cache=False)
        if release_ops is None:
            release()
        else:
            release_ops.append(release)
        req.time_stats.set_completion_time()

    def _handle_finish_state_updated_req(
        self,
        req: Req,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        i: int,
        logits_output: LogitsProcessorOutput,
        num_new_tokens: int = 1,
        *,
        release_ops: Optional[List[Callable[[], None]]] = None,
        output_emitted: bool = False,
    ):
        """Settle a row whose finish state is up to date. ``output_emitted`` is
        set for a row emit_decode_output already streamed: its completion time
        and customized info were taken there."""
        lazy = get_exec().mamba.enable_mamba_extra_buffer_lazy
        known_mamba_boundary = None
        completed_mamba_boundary = None
        lookahead = 0
        if batch.mamba_track_mask_cpu is not None:
            completed_mamba_boundary = bool(batch.mamba_track_mask_cpu[i])
            lookahead = req.decode_batch_idx - batch.mamba_decode_batch_idx_cpu[i]
            assert lookahead in (0, 1), (
                f"mamba result lookahead={lookahead} for req {req.rid}; "
                "overlap advanced more than one decode batch"
            )
            if lookahead == 0:
                known_mamba_boundary = bool(batch.mamba_track_mask_cpu[i])
            else:
                known_mamba_boundary = bool(batch.mamba_track_mask_next_cpu[i])

            if completed_mamba_boundary and not lazy:
                kv_storage_of(
                    batch.req_to_token_pool, batch.token_to_kv_pool_allocator
                ).advance(
                    req,
                    tracking=TrackingAdvance(
                        boundary=req.kv.kv_committed_len - lookahead,
                        last_position=batch.mamba_track_buffer_indices[i],
                        preserve_previous=True,
                    ),
                )

        # Called here (after update_finish_state) so req.finished() is valid
        # for mamba_lazy_post_decode_at_boundary inside.
        should_update = completed_mamba_boundary if lazy else known_mamba_boundary
        if should_update is None or should_update:
            self._mamba_prefix_cache_update(
                req,
                batch,
                result,
                i,
                known_boundary=not lazy and known_mamba_boundary is True,
            )
        elif (
            lazy
            and not req.finished()
            and self._mamba_checkpoint_holds_windows()
            and self._mamba_check_track_boundary(req, batch, result, i)[0]
        ):
            # The boundary had no second slot (mamba_lazy_prealloc_at_boundary)
            # and wrote no snapshot: drop the checkpoint it leaves more than an
            # interval behind, so window retirement stops keeping its window.
            kv_storage_of(
                batch.req_to_token_pool, batch.token_to_kv_pool_allocator
            ).advance(req, tracking=TrackingAdvance(boundary=None))

        if (
            get_disagg().disaggregation_decode_enable_offload_kvcache
            and not req.finished()
        ):
            self.decode_offload_manager.offload_incremental(req)

        if req.finished():
            if not self._mamba_can_cache_finished_req(req, result, i):
                req.skip_radix_cache_insert = True

            # isinstance narrowing: create_worker may also return plain
            # TpModelWorker-based drafts, which carry no spec-worker hooks.
            if isinstance(self.draft_worker, BaseSpecWorker):
                self.draft_worker.note_request_finished(
                    rid=req.rid,
                    natural_stop=isinstance(req.finished_reason, FINISH_MATCHED_TOKEN),
                )

            # delete feature to save memory
            release_held_video_tail(req.rid)
            if req.multimodal_inputs is not None and req.session is None:
                req.multimodal_inputs.release_features()
            self._maybe_collect_routed_experts(req)
            self._maybe_collect_indexer_topk(req)

            release = partial(self._release_finished_req, req, cache=True)
            if release_ops is None:
                release()
            else:
                release_ops.append(release)

            if not output_emitted:
                req.time_stats.set_completion_time()

        if not output_emitted:
            self._maybe_collect_customized_info(i, req, logits_output, num_new_tokens)

    def _mamba_can_cache_finished_req(
        self, req: Req, result: GenerationBatchResult, i: int
    ) -> bool:
        if (
            result.num_correct_drafts_per_req_cpu is None
            or req.kv.mamba_ping_pong_track_buffer is not None
            or not self.tree_cache.supports_mamba()
            or self.tree_cache.request_mamba_only
        ):
            return True

        # no_buffer donates the live state, which cannot be shortened with the key.
        if req.owned_kv_len() != req.kv.kv_committed_len:
            return False

        if req.grammar is None:
            return True

        num_verified = (
            result.num_correct_drafts_per_req_cpu[i]
            + result.num_non_draft_tokens_per_req
        )
        return len(result.output_ids[i]) == num_verified

    def commit_handoff_token(
        self,
        req: Req,
        token_id: int,
        *,
        logprob_token_id: Optional[int] = None,
        logprob: Optional[float] = None,
        top_logprobs_val: Optional[List[float]] = None,
        top_logprobs_idx: Optional[List[int]] = None,
        sampling_mask_idx: Optional[np.ndarray] = None,
        sampling_mask_logprobs: Optional[np.ndarray] = None,
    ) -> None:
        """Commit the PD prefill worker's sampled token to a decode request."""
        req.output_ids.append(token_id)
        self._maybe_update_reasoning_tokens(req, token_id)
        # PREBUILT can replay this handoff after retraction without sampling again.
        if req.grammar is not None:
            try:
                req.grammar.accept_token(token_id)
            except ValueError as e:
                # The PREBUILT result handles completion and KV release together.
                req.request_finish(
                    FINISH_ABORT(
                        f"Grammar accept_token failed for req {req.rid} with token {token_id}: {e}",
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
                )
        if req.return_logprob:
            # Prefill omits token-ids scores; reserve a row for the streaming offset.
            self.logprob_result_processor.append_output_token_logprobs(
                req,
                logprob_token_id,
                logprob,
                top_logprobs_val=[top_logprobs_val],
                top_logprobs_idx=[top_logprobs_idx],
                token_ids_logprobs_val=[[]],
                token_ids_logprobs_idx=[[]],
            )
        if req.return_sampling_mask:
            req.sampling_mask_rows.append(sampling_mask_idx, sampling_mask_logprobs)

    def _maybe_update_reasoning_tokens(
        self,
        req: Req,
        next_token_id: Union[int, List[int]],
    ):
        update_req_reasoning_tokens(req, next_token_id, self.model_config)

    def _mamba_prefix_cache_update(
        self,
        req: Req,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        i: int,
        known_boundary: bool = False,
    ) -> None:
        """Update mamba track state at ping-pong boundaries.

        Non-lazy: swap the ping-pong index so the next forward writes to
        the alternate slot.
        Lazy: keep the same index (prealloc handles the swap) and run
        post-decode cleanup to free the temporary second slot.
        """
        if (
            req.kv.mamba_ping_pong_track_buffer is None
            or not batch.token_to_kv_pool_allocator.state.tracks_decode_state
            or req.bidir_prefix_len >= 0
        ):
            return

        lazy = get_exec().mamba.enable_mamba_extra_buffer_lazy
        if known_boundary:
            self._mamba_assert_committed_len_lookahead(req)
            track_seqlen = req.kv.kv_committed_len
            assert track_seqlen % mamba_track_grid(self.tree_cache.page_size) == 0
            at_boundary = True
        else:
            at_boundary, track_seqlen = self._mamba_check_track_boundary(
                req, batch, result, i
            )

        if lazy and not batch.spec_algorithm.is_none():
            # For spec, at_boundary means this step actually crossed an interval.
            self._mamba_lazy_spec_update(req, batch, i, at_boundary, track_seqlen)
            return

        if not at_boundary:
            return

        track_idx = req.kv.mamba_next_track_idx
        if not known_boundary and batch.mamba_track_buffer_indices is not None:
            track_idx = batch.mamba_track_buffer_indices[i]
        storage = kv_storage_of(
            batch.req_to_token_pool, batch.token_to_kv_pool_allocator
        )
        if lazy:
            if not known_boundary:
                storage.advance(req, tracking=TrackingAdvance(boundary=track_seqlen))
            self.mamba_lazy_post_decode_at_boundary(req, batch, track_idx)
        else:
            if not known_boundary:
                storage.advance(
                    req,
                    tracking=TrackingAdvance(
                        boundary=track_seqlen,
                        last_position=track_idx,
                        preserve_previous=True,
                    ),
                )
            storage.advance(
                req,
                tracking=TrackingAdvance(
                    next_position=batch.req_to_token_pool.get_mamba_ping_pong_other_idx(
                        track_idx
                    )
                ),
            )

    def _mamba_lazy_spec_update(
        self, req: Req, batch: ScheduleBatch, i: int, crossed: bool, track_seqlen: int
    ) -> None:
        """Lazy + spec post-processing.

        Running req with a confirmed crossing: the commit scattered the
        crossing state into the planned position; promote it to keep unless
        the plan already pointed at the keep slot (promoted by an earlier
        overlapped confirmation). A -1 plan had no slot: the keep slot stays,
        and with windows the request drops its checkpoint
        (mamba_last_track_seqlen), which the crossing leaves more than an
        interval behind, so window retirement stops keeping the window behind it.
        Finishing req: donate the keep slot only if this step's scatter did
        not write it.
        """
        positions = batch.mamba_lazy_spec_track_positions_cpu
        planned_pos = (
            positions[i]
            if positions is not None and i < len(positions)
            else None  # filtered/merged snapshot without a plan: be conservative
        )

        if req.finished():
            # Skip the donation if this step's scatter wrote the keep slot.
            keep_written_by_this_step = (
                crossed and planned_pos == req.kv.mamba_next_track_idx
            )
            if planned_pos is None or keep_written_by_this_step:
                req.mamba_lazy_checkpoint = False
            return

        if not crossed or planned_pos is None:
            return
        storage = kv_storage_of(
            batch.req_to_token_pool, batch.token_to_kv_pool_allocator
        )
        if planned_pos < 0:
            if self._mamba_checkpoint_holds_windows():
                storage.advance(req, tracking=TrackingAdvance(boundary=None))
            return
        old_position = req.kv.mamba_next_track_idx
        storage.advance(
            req,
            tracking=TrackingAdvance(
                boundary=track_seqlen,
                last_position=planned_pos,
                next_position=planned_pos,
                release_positions=(old_position,)
                if planned_pos != old_position
                else (),
            ),
        )

    @staticmethod
    def _mamba_assert_committed_len_lookahead(req: Req) -> None:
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

    def _mamba_checkpoint_holds_windows(self) -> bool:
        """Whether a request's latest state checkpoint keeps window rows behind
        it (`swa_retain_floor`). Only then is a checkpoint no snapshot backs
        worth dropping: without windows the drop frees nothing and loses the
        checkpoint a finish would publish."""
        return bool(self.tree_cache.window_slots())

    def _mamba_mixed_decode_update(
        self, req: Req, batch: ScheduleBatch, i: int
    ) -> None:
        """A decode row of a mixed forward is not tracked
        (`ScheduleBatch.mix_with_running`), so a track boundary it reaches
        writes no snapshot: drop the checkpoint that boundary leaves more than
        an interval behind, so window retirement stops keeping its window."""
        if (
            req.kv.mamba_ping_pong_track_buffer is None
            or req.kv.mamba_last_track_seqlen is None
            or not self._mamba_checkpoint_holds_windows()
        ):
            return
        seq_len = batch.prefix_lens[i] + batch.extend_lens[i]
        if seq_len % mamba_track_grid(self.tree_cache.page_size):
            return
        kv_storage_of(
            batch.req_to_token_pool, batch.token_to_kv_pool_allocator
        ).advance(req, tracking=TrackingAdvance(boundary=None))

    def _mamba_check_track_boundary(self, req, batch, result, i):
        """Check if this decode step crosses a mamba track interval boundary.

        Returns (at_boundary, track_seqlen).  The boundary condition
        matches what the forward's tracking mask used:
        ``prepare_for_decode`` increments both ``seq_lens_cpu`` and
        ``kv_committed_len`` by 1, then checks
        ``seq_lens_cpu % interval == 0``.  Subtracting the overlap
        lookahead from ``kv_committed_len`` reproduces that check.

        For spec decode, the boundary is detected by comparing the
        accepted seq_len range against interval boundaries.
        """
        interval = mamba_track_grid(self.tree_cache.page_size)

        if batch.spec_algorithm.is_none():
            lookahead = req.decode_batch_idx - batch.mamba_decode_batch_idx_cpu[i]
            committed_len = req.kv.kv_committed_len - lookahead
            if committed_len % interval == 0:
                return True, committed_len
        elif result.num_correct_drafts_per_req_cpu is not None:
            cur = req.seqlen - 1
            num_non_draft = result.num_non_draft_tokens_per_req
            if req.grammar is not None:
                # NOTE(kpham-sgl): grammar-truncated run, minus non-draft
                # tokens ahead of the tracked verify window (UNO's root).
                num_committed = max(len(result.output_ids[i]) - (num_non_draft - 1), 0)
            else:
                num_committed = result.num_correct_drafts_per_req_cpu[i] + 1
            prev = cur - num_committed
            if cur // interval != prev // interval:
                return True, cur // interval * interval

        return False, 0

    def mamba_lazy_post_decode_at_boundary(
        self, req: Req, batch: ScheduleBatch, track_idx: int
    ):
        """Commit a completed lazy-mode boundary and free its old slot."""
        kv_storage_of(
            batch.req_to_token_pool, batch.token_to_kv_pool_allocator
        ).advance(
            req,
            tracking=TrackingAdvance(
                last_position=track_idx,
                next_position=track_idx,
                release_positions=(1 - track_idx,),
            ),
        )


class NoDecodeTrackingResultProcessor(SchedulerBatchResultProcessor):
    """Preserve the prompt checkpoint while processing decode results."""

    __slots__ = ()

    def _mamba_prefix_cache_update(
        self,
        req: Req,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        i: int,
        known_boundary: bool = False,
    ) -> None:
        pass

    def _mamba_mixed_decode_update(
        self, req: Req, batch: ScheduleBatch, i: int
    ) -> None:
        # Decode owes no snapshot at a boundary, so a mixed decode row keeps
        # the prompt checkpoint as a decode-only step does.
        pass


def get_batch_result_processor_class() -> type[SchedulerBatchResultProcessor]:
    if get_exec().mamba.disable_mamba_decode_tracking:
        return NoDecodeTrackingResultProcessor
    return SchedulerBatchResultProcessor
