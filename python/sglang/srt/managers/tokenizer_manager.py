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
"""TokenizerManager is a process that tokenizes the text."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import dataclasses
import gc
import json
import logging
import math
import os
import pickle
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from array import array
from bisect import bisect_left
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from enum import Enum
from http import HTTPStatus
from typing import (
    Any,
    Awaitable,
    Callable,
    ContextManager,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)
from uuid import uuid4

import fastapi
import msgspec
import numpy as np
import pybase64
import torch
import uvloop
import zmq
import zmq.asyncio
from fastapi import BackgroundTasks
from transformers import PreTrainedTokenizerFast

from sglang.srt.beam_search.output import (
    build_beam_search_out,
    try_build_beam_search_out_dict,
)
from sglang.srt.configs.model_config import (
    ModelConfig,
    is_encoderless_language_only_model,
    is_minimax_sparse,
)
from sglang.srt.configs.nemotron_decision import (
    is_nemotron_decision,
    nemotron_decision_packing_error,
    validate_packed_decision_request,
)
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX, is_health_check_request
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend, lacks_decode_peer
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_size_to_dp_size,
)
from sglang.srt.entrypoints.request_headers import prefill_received_ts
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer_from_processor,
)
from sglang.srt.hf_transformers.processor import get_text_tokenizer
from sglang.srt.kv_canary.canary_info.tokenizer_manager_hook import (
    CanaryInfoTokenizerManagerHook,
    ReqStateCanaryInfo,
)
from sglang.srt.layers.joint_schema_head import (
    max_joint_prompt_tokens,
    parse_decision_layout,
)
from sglang.srt.lora.lora_registry import LoRARef, LoRARegistry
from sglang.srt.managers.async_dynamic_batch_tokenizer import AsyncDynamicbatchTokenizer
from sglang.srt.managers.cancellation_retirement import CancellationRetirementRegistry
from sglang.srt.managers.disagg_service import start_disagg_service
from sglang.srt.managers.embed_types import (
    PositionalEmbeds,
    validate_positional_embed_overrides,
)
from sglang.srt.managers.embedding_truncation import (
    embedding_effective_token_limit,
    embedding_input_token_limit,
    truncate_embedding_input,
)
from sglang.srt.managers.io_struct import (
    TENSOR_LORA_PATH,
    AbortBroadcastReq,
    AbortConsumedReq,
    AbortReq,
    ActiveRanksOutput,
    BaseBatchReq,
    BaseReq,
    BatchEmbeddingOutput,
    BatchStrOutput,
    BatchTokenIDOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    CancellationRetirementOutput,
    CancellationRetirementReq,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    ElasticDrainClearReq,
    ElasticScaleUpdateReq,
    EmbeddingReqInput,
    EncoderDispatchErrorReq,
    FreezeGCReq,
    GenerateReqInput,
    HealthCheckOutput,
    LoadLoRAAdapterReqInput,
    OpenSessionReqOutput,
    PauseContinueBroadcastReq,
    PauseGenerationReqInput,
    RequestOutputStats,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SessionParams,
    ShmWaiterTrackReq,
    ShutdownReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    TokenizerWorkerRegistrationReq,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    async_sock_recv,
    async_sock_send,
    build_flat_top_logprobs_arrays,
    decode_customized_info,
    decode_object_fields,
    flat_top_logprobs_layout,
    row_output_ids,
    sock_send,
)
from sglang.srt.managers.load_snapshot import (
    PushedToRanks,
    UnsentToRanks,
    create_load_snapshot_reader,
    pushed_counts_path,
    unsent_counts_path,
)
from sglang.srt.managers.mm_utils import wrap_shm_features
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.pending_abort_table import PendingAbortTable
from sglang.srt.managers.positional_embeds_transport import PositionalEmbedsTransport
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
    get_request_return_hidden_states_mode,
)
from sglang.srt.managers.scheduler_input_blocker import input_blocker_guard_region
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager_score_mixin import TokenizerManagerScoreMixin
from sglang.srt.managers.utils import (
    compute_num_reserved_tokens,
    get_context_length_sentence,
    get_input_length_error,
    get_preserve_last_token_id,
    is_health_check_generate_req,
    truncate_input_ids,
)
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.model_executor.forward_batch_info import (
    get_server_return_hidden_states_mode,
)
from sglang.srt.multimodal.media_budget import media_budget
from sglang.srt.multimodal.mm_utils import has_valid_data
from sglang.srt.multimodal.multimodal_processor_mixin import gpu_mm_request_slot
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmFeatureTransport
from sglang.srt.multimodal.transport.feature_transport import (
    move_cuda_ipc_features_to_host,
)
from sglang.srt.multimodal.transport.memory_pool import InactivePoolLeaseError
from sglang.srt.multimodal.transport.paired_shm_cache import (
    ShmCacheLease,
    ShmFeatureSenderCache,
    create_mm_shm_sender_cache,
)
from sglang.srt.multimodal.transport.shm_writer import (
    ShmBudgetLease,
    ShmBudgetRejectedError,
    ShmFeatureWriter,
)
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_TOKENIZER,
    TokenizerMetricsCollector,
    resolve_collector_class,
    tokenizer_metric_labels,
)
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    SchedulerOutputTimeStats,
    convert_realtime_to_time,
    convert_time_to_realtime,
    real_time,
    set_time_batch,
)
from sglang.srt.observability.request_dump import (
    build_request_dump,
    save_request_dump,
    write_crash_dump,
)
from sglang.srt.observability.request_logger import RequestLogger
from sglang.srt.observability.request_metrics_exporter import (
    RequestMetricsExporterManager,
)
from sglang.srt.observability.trace import SpanAttributes, extract_trace_headers
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    assert_published,
    attention_backends,
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_platform,
    get_schedule,
    get_serving,
    get_spec,
)
from sglang.srt.sampling.custom_logit_processor import (
    UOCR_PAGE_GUARD_PROCESSOR,
    supports_sampling_mask,
)
from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.sampling.sampling_params import (
    SamplingParams,
    validate_custom_params,
)
from sglang.srt.sampling.watermarking.runtime import watermark_request_enabled
from sglang.srt.server_args import (
    PortArgs,
    ServerArgs,
    redact_server_args_secrets,
)
from sglang.srt.speculative.dfly_validation import resolve_hy4_dfly_sampling_defaults
from sglang.srt.speculative.spec_decoding_metrics import (
    populate_spec_info,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import (
    configure_gc_logging,
    freeze_gc,
    get_or_create_event_loop,
    kill_process_tree,
    print_warning_once,
)
from sglang.srt.utils.aio_rwlock import RWLock
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.cudacore_pyspy_dump_utils import (
    collect_scheduler_processes,
    pyspy_dump_schedulers,
    trigger_cuda_user_coredump,
)
from sglang.srt.utils.flatten import PACKED_PROMPT_COLUMN_PREFIX, is_prompt_column_name
from sglang.srt.utils.network import await_zmq_send, get_zmq_socket
from sglang.srt.utils.watchdog import Watchdog
from sglang.srt.utils.weight_versions import (
    add_weight_versions_to_meta_info,
    weight_version_spans_to_json,
)

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

_REQUEST_STATE_WAIT_TIMEOUT = envs.SGLANG_REQUEST_STATE_WAIT_TIMEOUT.get()

logger = logging.getLogger(__name__)

# Poll interval while a staged grow waits out the previous stage's warmup window.
_ELASTIC_STAGE_RETRY_S = 2.0
# Budget for a grow below launch width to learn its joiner's width (joiner cold start).
_JOINER_ANNOUNCE_WAIT_S = 120.0
_JOINER_ANNOUNCE_POLL_S = 0.5


def elastic_stage_plan(current: int, launch_ep: int, target: int) -> List[int]:
    """Split a grow past the launch width in two: recover and scale slots cannot mix.

    A partial regrow is split later, off a scheduler reject, so its stage 2 can shrink.
    """
    return [launch_ep, target] if current < launch_ep < target else [target]


def _validate_watermark_request(sampling_params: SamplingParams) -> None:
    enabled = watermark_request_enabled(sampling_params)
    if enabled and (sampling_params.beam_width or 1) > 1:
        raise ValueError("beam search is not supported with watermarking")


def _reject_missing_dispatched_encoder_embedding(request_obj, mm_inputs):
    """Do not silently turn a failed EPD request into local vision work."""
    disagg = get_disagg()
    if (
        mm_inputs is None
        and disagg.language_only
        and disagg.encoder_transfer_backend == "zmq_to_tokenizer"
        and request_obj.need_wait_for_mm_inputs
    ):
        raise fastapi.HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=(
                "The encoder did not return multimodal embeddings. "
                "The request was not run locally in language-only mode."
            ),
        )


def _reject_local_mm_without_encoder(*, mm_needs_remote_encoder: bool):
    """Refuse local multimodal work on a language-only server that built no encoder."""
    if mm_needs_remote_encoder:
        raise fastapi.HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=(
                "No encoder is registered with this language-only server, "
                "which does not load the encoder locally."
            ),
        )


_INCREMENTAL_STREAMING_META_INFO_KEYS = (
    "output_token_logprobs",
    "output_top_logprobs",
    "output_token_ids_logprobs",
    "output_token_sampling_mask",
    "output_token_sampling_logprobs",
)


@dataclasses.dataclass
class ReqState:
    """Store the state a request."""

    out_list: List[Dict[Any, Any]]
    finished: bool
    event: asyncio.Event
    obj: Union[GenerateReqInput, EmbeddingReqInput]

    # For performance metrics
    time_stats: APIServerReqTimeStats
    last_completion_tokens: int = 1
    # The latest stats the scheduler sent; see RequestOutputStats for when.
    request_stats: Optional[RequestOutputStats] = None
    ttft_observed: bool = False

    dispatched: bool = False
    # The DP rank the request counts toward in ``unsent_to_ranks`` until it is
    # sent (None: not counted, or no longer), and the input ids it counted.
    unsent_dp_rank: Optional[int] = None
    unsent_tokens: int = 0
    abort_sent: bool = False
    # Receipt cancellation restores abort_sent, but not this accounting record.
    abort_metric_recorded: bool = False
    # Distinct from the caller's reusable rid, and never inferred from output.
    request_instance_id: Optional[str] = None
    abort_exact_only: bool = False
    # obj.input_ids was dropped after dispatch, so the request cannot be dumped.
    prompt_released: bool = False
    # Held at generate_request's pause gate; an abort_all leaves it to run
    # after the pause.
    waiting_at_pause_gate: bool = False

    # Prevent duplicate releases after completion or ownership transfer.
    lora_released: bool = False
    # The /dev/shm bytes of this request's one-shot features, held until it ends.
    shm_feature_lease: Optional[ShmBudgetLease] = None
    # Sender-side pins keeping cached /dev/shm feature files named until the
    # scheduler emits the first output (or aborts/fails dispatch).
    mm_shm_leases: Optional[List[ShmCacheLease]] = None
    # Sender cache generation observed before async multimodal preprocessing, so
    # work that predates /flush_cache cannot repopulate the new SHM generation.
    mm_shm_cache_gen: Optional[int] = None

    def release_mm_shm_leases(self) -> None:
        leases = self.mm_shm_leases
        if not leases:
            return
        self.mm_shm_leases = None
        for lease in leases:
            lease.release()

    # For streaming output
    last_output_offset: int = 0

    # Accumulate text lazily so incremental streaming can emit the incoming
    # delta directly without rebuilding the full output prefix.
    text: str = ""
    text_chunks: List[str] = dataclasses.field(default_factory=list)

    def append_text(self, chunk: str):
        if chunk:
            self.text_chunks.append(chunk)

    def release_shm_feature_lease(self) -> None:
        if self.shm_feature_lease is not None:
            self.shm_feature_lease.release()
            self.shm_feature_lease = None

    def get_text(self) -> str:
        if self.text_chunks:
            self.text += "".join(self.text_chunks)
            self.text_chunks.clear()
        return self.text

    def update_request_stats(
        self, request_stats: Optional[List[Optional[RequestOutputStats]]], i: int
    ) -> Optional[RequestOutputStats]:
        """Store row i's new request stats, if any; return the latest received,
        None before any."""
        if (
            request_stats is not None
            and (new_request_stats := request_stats[i]) is not None
        ):
            self.request_stats = new_request_stats
        return self.request_stats

    def get_crash_dump_output(self) -> Dict[Any, Any]:
        out = {}
        if self.text or self.text_chunks:
            out["text"] = self.get_text()
        if self.output_ids:
            out["output_ids"] = self.output_ids.copy()
        return out

    # For incremental state update.
    # TODO(lianmin): do not initialize some lists if not needed.
    output_ids: List[int] = dataclasses.field(default_factory=list)
    canary_info: Optional[ReqStateCanaryInfo] = None
    input_token_logprobs_val: List[float] = dataclasses.field(default_factory=list)
    input_token_logprobs_idx: List[int] = dataclasses.field(default_factory=list)
    output_token_logprobs_val: List[float] = dataclasses.field(default_factory=list)
    output_token_logprobs_idx: List[int] = dataclasses.field(default_factory=list)
    input_top_logprobs_val: List[List[float]] = dataclasses.field(default_factory=list)
    input_top_logprobs_idx: List[List[int]] = dataclasses.field(default_factory=list)
    output_top_logprobs_val: List[List[float]] = dataclasses.field(default_factory=list)
    output_top_logprobs_idx: List[List[int]] = dataclasses.field(default_factory=list)
    input_token_ids_logprobs_val: List = dataclasses.field(default_factory=list)
    input_token_ids_logprobs_idx: List = dataclasses.field(default_factory=list)
    output_token_ids_logprobs_val: List = dataclasses.field(default_factory=list)
    output_token_ids_logprobs_idx: List = dataclasses.field(default_factory=list)
    output_token_sampling_mask: List[List[int]] = dataclasses.field(
        default_factory=list
    )
    output_token_sampling_logprobs: List[Union[float, List[float]]] = dataclasses.field(
        default_factory=list
    )
    output_token_sampling_mask_chunks: List[SamplingMaskChunk] = dataclasses.field(
        default_factory=list
    )

    # Cached flat-format prompt top logprob fields; rebuilt only when more
    # prefill chunks arrive, so streaming decode chunks reuse the payload.
    input_top_logprobs_flat_fields: Optional[Dict[str, Any]] = None
    input_top_logprobs_flat_num_rows: int = -1
    # Scheduler-assembled flat arrays (val float32 [rows, k], idx int32
    # [rows, k], null_prefix), sent once at prefill completion. When present,
    # the nested input_top_logprobs_val/idx above stay empty.
    input_top_logprobs_scheduler_flat: Optional[Tuple[np.ndarray, np.ndarray, int]] = (
        None
    )
    # Weights of an input candidate selector's candidates (float32 [rows, k]),
    # sent once at prefill completion, and their cached response fields.
    input_top_logprobs_weights: Optional[np.ndarray] = None
    input_top_logprobs_weights_fields: Optional[Dict[str, Any]] = None
    input_logprob_columns: Optional[dict[str, Any]] = None

    # For detokenized logprobs
    input_token_logprobs: List[Any] = dataclasses.field(default_factory=list)
    output_token_logprobs: List[Any] = dataclasses.field(default_factory=list)
    input_top_logprobs: List[Any] = dataclasses.field(default_factory=list)
    output_top_logprobs: List[Any] = dataclasses.field(default_factory=list)
    input_token_ids_logprobs: List[Any] = dataclasses.field(default_factory=list)
    output_token_ids_logprobs: List[Any] = dataclasses.field(default_factory=list)
    customized_info_accumulated: Dict[str, List[Any]] = dataclasses.field(
        default_factory=dict
    )
    # Accumulated keys written to meta_info. Cumulative streams re-report only
    # these, so a subclass can accumulate values it keeps out of responses.
    customized_info_reported_keys: Set[str] = dataclasses.field(default_factory=set)

    # For return_prompt_token_ids: stores prompt token IDs captured after tokenization
    prompt_token_ids: Optional[List[int]] = None


def _slice_streaming_output_meta_info(
    meta_info: Dict[Any, Any],
    last_output_offset: int,
    customized_info_keys: Optional[Iterable[str]] = None,
) -> None:
    """Align output-side metadata with the current incremental streaming chunk."""
    streaming_meta_info_keys = set(_INCREMENTAL_STREAMING_META_INFO_KEYS)
    if customized_info_keys is not None:
        streaming_meta_info_keys.update(customized_info_keys)
    for key in meta_info.keys() & streaming_meta_info_keys:
        meta_info[key] = meta_info[key][last_output_offset:]


def _build_flat_top_logprobs_fields(
    side: str,
    top_logprobs_val: List[Optional[List[float]]],
    top_logprobs_idx: List[Optional[List[int]]],
    top_logprobs_num: int,
    return_b64: bool = False,
) -> Dict[str, Any]:
    """Build the flat raw top logprob response fields under `{side}_top_logprobs_*`
    keys, where side is "input" (prompt) or "output".

    `{side}_top_logprobs_shape` is the literal [rows, k] shape of the flat
    arrays. The leading null positions (counted by
    `{side}_top_logprobs_null_prefix`) precede the arrays, so covered position
    i, entry j lives at flat[(i - null_prefix) * k + j] and the covered range
    spans null_prefix + rows positions. With ``return_b64``, the arrays are
    base64 contiguous little-endian binary; the dtype marker fields let the
    widths change later without a wire break.
    """
    if return_b64:
        val_arr, idx_arr, null_prefix = build_flat_top_logprobs_arrays(
            top_logprobs_val, top_logprobs_idx, top_logprobs_num
        )
        return _build_flat_top_logprobs_fields_from_arrays(
            side, val_arr, idx_arr, null_prefix, return_b64=True
        )
    null_prefix, k = flat_top_logprobs_layout(top_logprobs_val, top_logprobs_num)
    # Flatten the original python rows so the JSON numbers keep their full
    # (float64) precision.
    return {
        f"{side}_top_logprobs_val_flat": [
            v for row in top_logprobs_val[null_prefix:] for v in row
        ],
        f"{side}_top_logprobs_idx_flat": [
            i for row in top_logprobs_idx[null_prefix:] for i in row
        ],
        f"{side}_top_logprobs_shape": [len(top_logprobs_val) - null_prefix, k],
        f"{side}_top_logprobs_null_prefix": null_prefix,
    }


def _build_flat_top_logprobs_fields_from_arrays(
    side: str,
    val_arr: np.ndarray,
    idx_arr: np.ndarray,
    null_prefix: int,
    return_b64: bool = False,
) -> Dict[str, Any]:
    """Build the flat response fields from [rows, k] arrays (see
    `_build_flat_top_logprobs_fields` for the field semantics)."""
    fields: Dict[str, Any] = {}
    if return_b64:
        fields[f"{side}_top_logprobs_val_flat_b64"] = pybase64.b64encode(
            val_arr.tobytes()
        ).decode("utf-8")
        fields[f"{side}_top_logprobs_idx_flat_b64"] = pybase64.b64encode(
            idx_arr.tobytes()
        ).decode("utf-8")
        fields[f"{side}_top_logprobs_val_flat_b64_dtype"] = "float32"
        fields[f"{side}_top_logprobs_idx_flat_b64_dtype"] = "int32"
    else:
        fields[f"{side}_top_logprobs_val_flat"] = val_arr.reshape(-1).tolist()
        fields[f"{side}_top_logprobs_idx_flat"] = idx_arr.reshape(-1).tolist()
    fields[f"{side}_top_logprobs_shape"] = [val_arr.shape[0], val_arr.shape[1]]
    fields[f"{side}_top_logprobs_null_prefix"] = null_prefix
    return fields


def _build_flat_sampling_mask_fields(
    chunks: List[SamplingMaskChunk], return_b64: bool
) -> Dict[str, Any]:
    """A finished request's sampling masks as flat arrays; base64 if ``return_b64``."""
    fields: Dict[str, Any] = {
        "output_token_sampling_mask_length": sum(len(c.lengths) for c in chunks)
    }
    for name, attr, dtype in (
        ("output_token_sampling_mask_flat", "token_ids", np.int32),
        ("output_token_sampling_mask_row_lengths", "lengths", np.int32),
        ("output_token_sampling_logprobs_flat", "logprobs", np.float32),
    ):
        values = np.concatenate(
            [np.empty(0, dtype)] + [getattr(c, attr) for c in chunks]
        )
        if return_b64:
            fields[f"{name}_b64"] = pybase64.b64encode(values.tobytes()).decode("utf-8")
            fields[f"{name}_b64_dtype"] = values.dtype.name
        else:
            fields[name] = values.tolist()
    return fields


def _add_sampling_mask_to_meta_info(
    meta_info: dict,
    state: ReqState,
    chunk: Optional[SamplingMaskChunk],
    finished: bool,
):
    flat = state.obj.return_flat_raw_sampling_mask
    if chunk is not None:
        if flat:
            state.output_token_sampling_mask_chunks.append(chunk)
        else:
            masks, logprobs = chunk.to_lists(
                support_logprobs=state.obj.sampling_logprobs_mode == "support"
            )
            state.output_token_sampling_mask.extend(masks)
            state.output_token_sampling_logprobs.extend(logprobs)
    if not flat:
        meta_info["output_token_sampling_mask"] = state.output_token_sampling_mask
        meta_info["output_token_sampling_logprobs"] = (
            state.output_token_sampling_logprobs
        )
        meta_info["output_token_sampling_mask_length"] = len(
            state.output_token_sampling_mask
        )
    # Built once on the finished response; streaming is rejected.
    elif finished:
        meta_info.update(
            _build_flat_sampling_mask_fields(
                state.output_token_sampling_mask_chunks,
                return_b64=state.obj.return_flat_raw_sampling_mask_b64,
            )
        )


def _build_top_logprobs_weights_fields(
    weights: np.ndarray, num_positions: int, flat: bool, return_b64: bool
) -> Dict[str, Any]:
    """Build the response fields for the [rows, k] weights of prompt top
    logprob candidates. Nested: one row per position, null where
    `input_top_logprobs` is. Flat: the layout of `input_top_logprobs_shape`
    and `input_top_logprobs_null_prefix`."""
    if not flat:
        # The first position alone has no row, as in `input_top_logprobs`.
        assert num_positions == weights.shape[0] + 1, (num_positions, weights.shape)
        return {"input_top_logprobs_weights": [None] + weights.tolist()}
    if return_b64:
        return {
            "input_top_logprobs_weights_flat_b64": pybase64.b64encode(
                weights.tobytes()
            ).decode("utf-8"),
            "input_top_logprobs_weights_flat_b64_dtype": "float32",
        }
    return {"input_top_logprobs_weights_flat": weights.reshape(-1).tolist()}


def input_logprob_column_fields(columns: dict[str, np.ndarray]) -> dict[str, Any]:
    """Nested columns pad the first position with -1 for IDs and null for floats.
    Nested log zero is null. Packed columns omit the padding and carry little-endian bytes."""
    fields = {}
    for key, array in columns.items():
        name = key.removeprefix(PACKED_PROMPT_COLUMN_PREFIX)
        if not is_prompt_column_name(name):
            continue
        if name in fields:
            raise ValueError(f"duplicate prompt column {name}")
        if key != name:
            data = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
            fields[name] = {
                "data_b64": pybase64.b64encode(data).decode("ascii"),
                "dtype": data.dtype.name,
                "shape": list(data.shape),
                "null_prefix": 1,
            }
            continue
        is_id = np.issubdtype(array.dtype, np.integer)
        first = -1 if is_id else None
        if array.ndim == 2:
            first = [first] * array.shape[1]
        rows = array if is_id else np.where(np.isneginf(array), None, array)
        fields[name] = [first, *rows.tolist()]
    return fields


class InputFormat(Enum):
    """Input format types for tokenization handling."""

    SINGLE_STRING = 1  # Regular single text like "Hello world"
    BATCH_STRINGS = 2  # Regular batch like ["Hello", "World"]
    CROSS_ENCODER_PAIRS = 3  # Cross-encoder pairs like [["query", "document"]]


_NO_SCHEDULER_TIME_STATS = SchedulerOutputTimeStats()


def _scheduler_time_stats(
    request_stats: RequestOutputStats,
) -> SchedulerOutputTimeStats:
    # Embedding requests carry none.
    return request_stats.time_stats or _NO_SCHEDULER_TIME_STATS


_MANAGER_OWNED_FIELDS = ("model_path", "served_model_name")


# Grace period from ShutdownReq to SIGKILL for each scheduler.
_SCHEDULER_EXIT_TIMEOUT_SECS = 15


def wait_for_schedulers_to_exit() -> None:
    deadline = time.monotonic() + _SCHEDULER_EXIT_TIMEOUT_SECS
    while time.monotonic() < deadline and collect_scheduler_processes():
        time.sleep(0.1)
    stragglers = [proc.pid for proc in collect_scheduler_processes()]
    if stragglers:
        # SIGKILL here lands mid-release,
        # which is how GPU memory survives a shutdown. Name the pids.
        logger.warning(
            f"Schedulers still alive {_SCHEDULER_EXIT_TIMEOUT_SECS}s after "
            f"ShutdownReq, killing them before they released: {stragglers}"
        )


def _requested_token_ids(obj: GenerateReqInput) -> Optional[list]:
    """The token ids a request asked log-probabilities at, in either form."""
    if obj.token_ids_logprob is not None:
        return obj.token_ids_logprob
    return obj.token_ids_logprob_rows


def has_health_check_rid(rid: Union[str, List[str], None]) -> bool:
    if isinstance(rid, list):
        return any(is_health_check_request(one) for one in rid)
    return is_health_check_request(rid)


class HealthCheckRids:
    """Probe rids minted for ``/health_generate`` and not yet admitted: the only
    rids a request may carry with the reserved prefix.

    The scheduler reads the prefix as a probe, skips it while busy, acknowledges
    it instead of answering, and never removes it from ``rid_to_state``; a
    client rid with the prefix would be handled the same way, so only a rid
    minted here is admitted with it, and only once.
    """

    def __init__(self) -> None:
        self._minted: Set[str] = set()

    def mint(self) -> str:
        rid = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"
        self._minted.add(rid)
        return rid

    def admit(self, rid: Union[str, List[str], None]) -> None:
        for one in rid if isinstance(rid, list) else [rid]:
            if not is_health_check_request(one):
                continue
            if one in self._minted:
                self._minted.discard(one)
                continue
            raise ValueError(
                f"The rid must not start with the reserved prefix "
                f"{HEALTH_CHECK_RID_PREFIX!r}."
            )

    def finish(self, rid: str) -> None:
        # A probe cancelled before admission is still minted; forget it too.
        self._minted.discard(rid)

    def __len__(self) -> int:
        return len(self._minted)


_UOCR_DOC_AFTER_KEY = "uocr_doc_after"


def _uocr_doc_after_rid(tokenized_obj) -> Optional[str]:
    if not isinstance(tokenized_obj, TokenizedGenerateReqInput):
        return None
    sampling_params = tokenized_obj.sampling_params
    if sampling_params is None:
        return None
    custom_params = sampling_params.custom_params
    if not isinstance(custom_params, dict):
        return None
    after = custom_params.get(_UOCR_DOC_AFTER_KEY)
    return after if isinstance(after, str) and after else None


# Writes request dumps in order, off the event loop.
_DUMP_WRITER = concurrent.futures.ThreadPoolExecutor(
    1, thread_name_prefix="dump-writer"
)


class TokenizerManager(TokenizerControlMixin, TokenizerManagerScoreMixin):
    """TokenizerManager is a process that tokenizes the text."""

    tokenized_generate_req_type = TokenizedGenerateReqInput
    batch_tokenized_generate_req_type = BatchTokenizedGenerateReqInput
    canary_info_hook: Optional[CanaryInfoTokenizerManagerHook] = None
    enable_cancel_retirement_receipts: bool = False
    _mm_shm_sender_cache: Optional[ShmFeatureSenderCache] = None

    # Set by whoever owns the event loop, and left None for Engine and grpc,
    # which own no server. Class-level to leave the frozen __init__ alone.
    _server_stop_hook: Optional[Callable[[], None]] = None
    # The generation requests this process sends toward each DP rank's
    # scheduler (None in a tokenizer worker, whose MultiTokenizerRouter
    # counts them), and every sender's counts, from which /v1/loads reports
    # what each snapshot has not received; set with the IPC channels, and
    # both left None under elastic EP (see ``PushedToRanks``).
    pushed_to_ranks: Optional[PushedToRanks] = None
    all_pushed_to_ranks: Optional[PushedToRanks] = None
    # The generation requests this process accepted toward each DP rank and
    # has not sent yet, and their input ids, which /v1/loads also counts as
    # unreceived; with
    # several tokenizer workers it reads every worker's. Left None with the
    # counts above.
    unsent_to_ranks: Optional[UnsentToRanks] = None
    # None writes features on the event loop, without a /dev/shm budget.
    shm_feature_writer: Optional[ShmFeatureWriter] = None
    disaggregation_mode: DisaggregationMode = DisaggregationMode.NULL
    load_snapshot_reader = None
    tokenizer_ipc_name: Optional[str] = None
    enable_priority_scheduling: bool = False
    default_priority_value: int = 0
    _predecessor_waiters: Optional[
        Dict[str, list[tuple[str, asyncio.Future[bool]]]]
    ] = None
    _pending_predecessors: Optional[set[str]] = None

    def set_server_stop_hook(self, hook: Callable[[], None]) -> None:
        self._server_stop_hook = hook

    def _set_engine_state_field(self, name: str, value: Any) -> None:
        if value == getattr(self, name, None):
            return
        setattr(self, name, value)

    @property
    def server_status(self):
        return self._server_status

    @server_status.setter
    def server_status(self, value) -> None:
        self._set_engine_state_field("_server_status", value)

    @property
    def gracefully_exit(self) -> bool:
        return self._gracefully_exit

    @gracefully_exit.setter
    def gracefully_exit(self, value: bool) -> None:
        self._set_engine_state_field("_gracefully_exit", value)

    @property
    def is_pause(self) -> bool:
        return self._is_pause

    @is_pause.setter
    def is_pause(self, value: bool) -> None:
        self._set_engine_state_field("_is_pause", value)

    @property
    def serving_chat_class(self):
        """Return the serving chat class for OpenAI API.

        Override in subclass to provide custom serving behavior.
        """
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        return OpenAIServingChat

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # Parse args
        self.server_args = server_args
        assert_published(server_args, role="tokenizer")
        self.startup_time: Optional[Dict[str, Any]] = None
        parallel = get_parallel()
        self.elastic_worker_count = parallel.num_dp_ranks
        self.attn_replica_size = attn_replica_size()
        self.elastic_pending_ep_size = None
        self.elastic_scale_phase = "idle"
        self.elastic_last_error = None
        # Orchestrator view: id of the in-flight scale and the slots it freed.
        self.elastic_operation_id = None
        self.elastic_retired_ranks: List[int] = []
        # Staged grow: targets still owed, caller's start width (stage 2 can shrink).
        self.elastic_pending_stages: List[int] = []
        self.elastic_staged_from: Optional[int] = None
        self.enable_metrics = get_observability().enable_metrics
        self.incremental_streaming_output = get_serving().incremental_streaming_output
        self.enable_lora = get_lora().enable_lora
        self.enable_trace = get_observability().enable_trace
        self.allow_auto_truncate = get_serving().allow_auto_truncate
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        self.preferred_sampling_params = get_serving().preferred_sampling_params
        self.crash_dump_folder = get_observability().crash_dump_folder

        # Init model config
        self.init_model_config()
        self._validate_cuda_vmm_feature_transport_support()
        self.init_pd_decode_mm_feature_support()

        # Initialize tokenizer and multimodalprocessor
        self.init_tokenizer_and_processor()
        self.init_shm_feature_writer()

        # Init inter-process communication
        self.init_ipc_channels(port_args)

        # Init running status
        self.init_running_status()

        # Init logging and dumping
        self.init_request_logging_and_dumping()

        # Init weight update
        self.init_weight_update()

        # Init LoRA status
        self.init_lora()

        # Init PD disaggregation and encoder disaggregation
        # Behind MultiTokenizerRouter, the router runs the PD bootstrap service.
        self.init_disaggregation(
            start_pd_bootstrap_service=self.tokenizer_ipc_name is None
        )

        # Init metric collector and watchdog
        self.init_metric_collector_watchdog()
        self.init_canary_info_hook()

        # Init request dispatcher
        self.init_request_dispatcher()

        # Init the CUDA IPC transport for GPU-resident embedding overrides
        self.init_positional_embeds_transport()

        # Construct this last so later initialization failures cannot orphan
        # the transport's recycler thread.
        self.cuda_vmm_feature_transport = CudaVmmFeatureTransport(
            self.server_args, self.mm_processor
        )

        self.maybe_init_router_registration()
        self.init_cancel_retirement_static_support()

    def init_cancel_retirement_static_support(self):
        self._cancel_retirement_static_support_error = (
            self._cancel_retirement_static_support_reason()
        )

    def init_model_config(self):
        server_args = self.server_args
        model_config_class = getattr(self, "model_config_class", ModelConfig)

        # Read model args
        self.model_path = get_model().model_path
        self.served_model_name = get_serving().served_model_name
        self.model_config = model_config_class.from_server_args(server_args)
        self.is_generation = self.model_config.is_generation
        self.is_single_token_read = is_nemotron_decision(self.model_config.hf_config)
        self.decision_packing_error = (
            nemotron_decision_packing_error(
                self.model_config.hf_config,
                self.model_config.dtype,
                get_device().device,
            )
            if self.is_single_token_read
            else None
        )
        self.single_read_max_input_tokens = (
            self.model_config.nemotron_decision_config["max_input_tokens"]
            if self.is_single_token_read
            else None
        )
        self.max_req_len = None
        self.max_req_input_len = None
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        self.default_priority_value = get_schedule().default_priority_value
        self.num_reserved_tokens = compute_num_reserved_tokens()
        self.validate_total_tokens = True

    def init_tokenizer_and_processor(self):
        server_args = self.server_args

        # Initialize tokenizer and processor
        if self.model_config.is_multimodal and not get_disagg().language_model_only:
            import_processors("sglang.srt.multimodal.processors")
            register_token_space_models()
            if mm_process_pkg := envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get():
                import_processors(mm_process_pkg, overwrite=True)
            _processor = get_processor_wrapper()
            transport_mode = determine_tensor_transport_mode()

            # We want to parallelize the image pre-processing so we create an executor for it
            # We create mm_processor for any skip_tokenizer_init to make sure we still encode
            # images even with skip_tokenizer_init=False.
            self.mm_processor = get_mm_processor(
                self.model_config.hf_config,
                server_args,
                _processor,
                transport_mode,
                model_config=self.model_config,
            )
            if isinstance(self.mm_processor, BaseMultimodalProcessor):
                self._mm_shm_sender_cache = create_mm_shm_sender_cache(
                    preprocess_cache=self.mm_processor.mm_preprocess_cache
                )

            if get_serving().skip_tokenizer_init:
                self.tokenizer = self.processor = None
            else:
                self.processor = _processor
                self.tokenizer = get_tokenizer_from_processor(self.processor)
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
        else:
            self.mm_processor = self.processor = None

            if get_serving().skip_tokenizer_init:
                self.tokenizer = None
            else:
                self.tokenizer = get_text_tokenizer(
                    get_serving().tokenizer_path,
                    model_architectures=self.model_config.hf_config.architectures,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # Initialize async dynamic batch tokenizer if enabled (common for both multimodal and non-multimodal)
        if (
            get_serving().enable_dynamic_batch_tokenizer
            and not get_serving().skip_tokenizer_init
        ):
            self.async_dynamic_batch_tokenizer = AsyncDynamicbatchTokenizer(
                self.tokenizer,
                max_batch_size=get_serving().dynamic_batch_tokenizer_batch_size,
                batch_wait_timeout_s=get_serving().dynamic_batch_tokenizer_batch_timeout,
            )
        else:
            self.async_dynamic_batch_tokenizer = None

        self._embedding_preserve_last_token_id = get_preserve_last_token_id(
            tokenizer=self.tokenizer, is_generation=self.is_generation
        )

    def _validate_cuda_vmm_feature_transport_support(self) -> None:
        if get_mm().mm_feature_transport != "cuda_vmm":
            return

        from sglang.srt.model_loader.utils import get_model_architecture

        model_class, _ = get_model_architecture(self.model_config)
        if not getattr(model_class, "supports_cuda_vmm_feature_transport", False):
            raise ValueError(
                "--mm-feature-transport=cuda_vmm is not supported by model class "
                f"{model_class.__name__}"
            )

    def init_shm_feature_writer(self):
        """Write multimodal features to /dev/shm off the event loop, under a byte budget."""
        use_shm = (
            self.mm_processor is not None
            and not get_serving().skip_tokenizer_init
            and determine_tensor_transport_mode() != "default"
        )
        self.shm_feature_writer = (
            ShmFeatureWriter.from_config(
                requested_mb=get_mm().mm_feature_shm_budget_mb,
                tokenizer_worker_num=get_serving().tokenizer_worker_num,
            )
            if use_shm
            else None
        )

    def init_pd_decode_mm_feature_support(self) -> None:
        self._pd_decode_metadata_only_mm_inputs = (
            self._resolve_pd_decode_mm_feature_support()
        )

    def _resolve_pd_decode_mm_feature_support(self) -> bool:
        disagg = get_disagg()
        spec = get_spec()
        if (
            disagg.disaggregation_mode != "decode"
            or disagg.disaggregation_transfer_backend == "fake"
            or disagg.language_only
            or disagg.enable_pd_role_switch
            or not self.model_config.is_multimodal
            or envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get()
            or envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0
            or spec.speculative_algorithm not in (None, "EAGLE", "EAGLE3")
        ):
            return False

        from sglang.srt.model_loader.utils import (
            supports_pd_decode_metadata_only_mm_inputs,
        )

        try:
            if not supports_pd_decode_metadata_only_mm_inputs(self.model_config):
                return False
            if spec.speculative_algorithm is None:
                return True

            draft_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=spec.speculative_draft_model_path,
                model_revision=spec.speculative_draft_model_revision,
                is_draft_model=True,
                context_length=self.model_config.context_len,
            )
            return supports_pd_decode_metadata_only_mm_inputs(draft_config)
        except (ImportError, OSError, RuntimeError, ValueError):
            # Fail closed on missing/invalid configs, optional deps, or unknown archs.
            logger.debug(
                "Could not resolve PD decode multimodal support", exc_info=True
            )
            return False

    def init_ipc_channels(self, port_args: PortArgs):
        context = zmq.asyncio.Context(2)
        self.recv_from_detokenizer = get_zmq_socket(
            context, zmq.PULL, port_args.tokenizer_ipc_name, True
        )
        if get_serving().tokenizer_worker_num == 1:
            self.send_to_scheduler = get_zmq_socket(
                context, zmq.PUSH, port_args.scheduler_input_ipc_name, True
            )
            self.tokenizer_ipc_name = None
        else:
            # Use tokenizer_worker_ipc_name in multi-tokenizer mode
            self.send_to_scheduler = get_zmq_socket(
                context, zmq.PUSH, port_args.tokenizer_worker_ipc_name, False
            )
            self.tokenizer_ipc_name = port_args.tokenizer_ipc_name

        self.load_snapshot_reader = create_load_snapshot_reader(
            port_args,
            caller="TokenizerManager",
        )
        num_dp_ranks = get_parallel().num_dp_ranks
        if get_exec().moe.elastic_ep_backend is not None:
            # A rank's scheduler can rejoin and count from 0 again.
            logger.info(
                "Elastic EP: /v1/loads reports num_unreceived_reqs and "
                "num_unreceived_uncached_tokens as 0"
            )
        elif self.tokenizer_ipc_name is None:
            self.pushed_to_ranks = PushedToRanks(num_dp_ranks)
            self.all_pushed_to_ranks = self.pushed_to_ranks
            self.unsent_to_ranks = UnsentToRanks(num_dp_ranks)
        else:
            # The MultiTokenizerRouter counts what it relays for every worker.
            self.all_pushed_to_ranks = PushedToRanks.shared(
                pushed_counts_path(port_args.instance_id), num_dp_ranks, create=False
            )
            self.unsent_to_ranks = UnsentToRanks.shared(
                unsent_counts_path(port_args.instance_id), num_dp_ranks
            )

    def _dispatch_to_scheduler(self, obj: Any) -> Optional[asyncio.Future]:
        if self.tokenizer_ipc_name is not None:
            stamp_http_worker_ipc(obj, self.tokenizer_ipc_name)
        with self._counted_send(obj) as counted:
            future = sock_send(self.send_to_scheduler, obj)
        if counted:
            self.pushed_to_ranks.take_back_unless_sent(counted, future)
        return future

    async def _async_dispatch_to_scheduler(self, obj: Any) -> None:
        if self.tokenizer_ipc_name is not None:
            stamp_http_worker_ipc(obj, self.tokenizer_ipc_name)
        with self._counted_send(obj):
            await async_sock_send(self.send_to_scheduler, obj)

    def _counted_send(self, obj: Any) -> ContextManager[Optional[tuple]]:
        """Count the generation requests ``obj`` carries in ``pushed_to_ranks``
        around their send (``PushedToRanks.sending``), when this process
        counts them; yields the requests counted, or None."""
        if self.pushed_to_ranks is None:
            return nullcontext()
        return self.pushed_to_ranks.sending(obj)

    def init_running_status(self):
        # Launch-time opt-in: request and batch hot paths never reread os.environ.
        self.enable_cancel_retirement_receipts = (
            envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS.get()
        )
        # Request states
        self.rid_to_state: Dict[str, ReqState] = {}
        self._cancel_retirement_registry = (
            CancellationRetirementRegistry()
            if self.enable_cancel_retirement_receipts
            else None
        )
        # Enqueue and abort-mark ownership stay empty until the opt-in is used.
        self._cancel_retirement_enqueues: Dict[str, ReqState] = {}
        self._cancel_retirement_abort_marks: Dict[str, ReqState] = {}
        self._cancel_retirement_wait_instance_ids: Dict[str, str] = {}
        self._health_check_rids = HealthCheckRids()
        # Used with a single tokenizer worker; with several, the router's table.
        self.pending_aborts = PendingAbortTable()
        self.encoder_dispatch_ready: Dict[str, threading.Event] = {}
        self.event_loop = None
        self.asyncio_tasks = set()
        # Keep pending LoRA release tasks alive.
        self._lora_release_tasks = set()

        # Health check
        self.server_status = ServerStatus.Starting
        self.gracefully_exit = False
        self.last_receive_tstamp = real_time()

        # Session
        self.session_futures = {}  # session_id -> asyncio event

        # Subprocess liveness watchdog — set by Engine or http_server after construction
        self._subprocess_watchdog = None

    def is_healthy(self) -> bool:
        """Return whether startup completed and the server is neither unhealthy nor shutting down."""
        return not self.gracefully_exit and self.server_status == ServerStatus.Up

    def is_ready(self) -> bool:
        """Return whether this server should receive new requests."""
        return not self.is_pause and self.is_healthy()

    def init_request_logging_and_dumping(self):
        # TODO: Refactor and organize the log export code.
        # Request logging
        self.request_logger = RequestLogger(
            log_requests=get_observability().log_requests,
            log_requests_level=get_observability().log_requests_level,
            log_requests_format=get_observability().log_requests_format,
            log_requests_target=get_observability().log_requests_target,
        )

        # Dumping
        self.dump_requests_folder = ""  # By default do not dump
        self.dump_requests_threshold = 1000
        self.dump_requests_exclude_meta_keys: List[str] = [
            "routed_experts",
            "hidden_states",
        ]
        self.dump_request_list: List[Tuple] = []
        # (finish time, pickled (obj, out_dict, created time, finish time))
        self.crash_dump_request_list: deque[Tuple[float, bytes]] = deque()
        self.crash_dump_performed = False  # Flag to ensure dump is only called once

        # Initialize performance metrics loggers with proper skip names
        _, obj_skip_names, out_skip_names = self.request_logger.metadata
        self.request_metrics_exporter_manager = RequestMetricsExporterManager(
            self.server_args, obj_skip_names, out_skip_names
        )

    def init_weight_update(self):
        # Initial weights status
        self.initial_weights_loaded = True
        if get_model().checkpoint_engine_wait_weights_before_ready:
            self.initial_weights_loaded = False

        # Weight updates
        # The event to notify the weight sync is finished.
        self.model_update_lock = RWLock()
        self.model_update_result: Optional[Awaitable[UpdateWeightFromDiskReqOutput]] = (
            None
        )
        self.model_update_expected_workers = self.elastic_worker_count
        self.model_update_tmp: List[UpdateWeightFromDiskReqOutput] = []
        self.is_pause = False
        self.is_pause_cond = asyncio.Condition()
        # Waiters keyed by internal control_id for pause/continue broadcasts
        self._pause_continue_waiters: Dict[str, asyncio.Future] = {}
        # Serializes checkpoint prepare and restore within this process.
        self.checkpoint_lock = asyncio.Lock()
        # Whether the last checkpoint reply had a rank outside RUNNING, so
        # continue_generation only asks the scheduler after a prepare.
        self.checkpoint_active = False

        # Shrink admission gate, scoped to the slots that are leaving.
        self._elastic_shrink_pause_event = asyncio.Event()
        self._elastic_shrink_pause_event.set()
        self._elastic_shrink_retiring: set[int] = set()
        self._elastic_scale_lock = asyncio.Lock()
        # Strong refs to in-flight staged-grow tasks; asyncio only holds weak ones.
        self._elastic_stage_tasks: Set[asyncio.Task] = set()

    def init_lora(self):
        # LoRA
        # Initialize the `LoRARegistry` with initial LoRA adapter paths provided in `server_args`.
        # The registry dynamically updates as adapters are loaded / unloaded during runtime. It
        # serves as the source of truth for available adapters and maps user-friendly LoRA names
        # to internally used unique LoRA IDs.
        self.lora_registry = LoRARegistry(get_lora().lora_paths)
        # Lock to serialize LoRA update operations.
        # Please note that, unlike `model_update_lock`, this does not block inference, allowing
        # LoRA updates and inference to overlap.
        self.lora_update_lock = asyncio.Lock()
        # A cache for mapping the lora_name for LoRA adapters that have been loaded at any
        # point to their latest LoRARef objects, so that they can be
        # dynamically loaded if needed for inference
        self.lora_ref_cache: Dict[str, LoRARef] = {}
        # Preserve the adapter ID across incomplete cleanup retries.
        self.pending_lora_unloads: Dict[str, str] = {}
        if get_lora().lora_paths is not None:
            for lora_ref in get_lora().lora_paths:
                self.lora_ref_cache[lora_ref.lora_name] = lora_ref

    def init_disaggregation(self, *, start_pd_bootstrap_service: bool = True):
        # PD Disaggregation
        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)
        # Keep a reference so the bootstrap server is not garbage-collected.
        self.bootstrap_server = (
            start_disagg_service() if start_pd_bootstrap_service else None
        )
        # Single-source counter for auto-assigning fake bootstrap_room.
        self.fake_bootstrap_room_counter = 0

        # Encoder Disaggregation
        self.encoder_bootstrap_server = None
        self.mm_needs_remote_encoder = (
            get_disagg().language_only
            and is_encoderless_language_only_model(
                self.model_config.hf_config.architectures
            )
        )
        if get_disagg().language_only:
            from sglang.srt.disaggregation.encoder.receiver import (
                EncoderBootstrapServer,
            )

            # Shared mutable URL list: the bootstrap server appends / removes
            # entries as encoders register, the receiver reads from the same
            # list.  Pre-populated with static --encoder-urls so the legacy
            # CLI flag still works (alongside dynamic registrations).
            self.encoder_urls: List[str] = list(get_disagg().encoder_urls)
            self.encoder_bootstrap_server = EncoderBootstrapServer(
                host=get_serving().host,
                port=get_disagg().encoder_bootstrap_port,
                urls=self.encoder_urls,
            )
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                encode_urls=self.encoder_urls,
            )

    def init_metric_collector_watchdog(self):
        # Metrics
        if self.enable_metrics:
            labels = tokenizer_metric_labels()
            tokenizer_collector_cls = resolve_collector_class(
                STAT_LOGGER_ROLE_TOKENIZER,
                TokenizerMetricsCollector,
            )
            self.metrics_collector = tokenizer_collector_cls(
                server_args=self.server_args,
                labels=labels,
                bucket_time_to_first_token=get_observability().bucket_time_to_first_token,
                bucket_e2e_request_latency=get_observability().bucket_e2e_request_latency,
                bucket_inter_token_latency=get_observability().bucket_inter_token_latency,
            )

            start_cpu_monitor_thread("tokenizer")

        configure_gc_logging("Tokenizer Manager")
        self.soft_watchdog = Watchdog.create(
            debug_name="TokenizerManager",
            watchdog_timeout=get_device().soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_TOKENIZER.get(),
        )

    def init_canary_info_hook(self):
        self.canary_info_hook = CanaryInfoTokenizerManagerHook.maybe_create()

    def set_startup_time(self, startup_time: Dict[str, Any]) -> None:
        self.startup_time = startup_time
        if self.enable_metrics:
            self.metrics_collector.emit_startup_time(startup_time)

    def init_positional_embeds_transport(self):
        self.positional_embeds_transport = PositionalEmbedsTransport(
            self.server_args.base_gpu_id, self.mm_processor
        )

    def maybe_init_router_registration(self):
        if self.tokenizer_ipc_name is None:
            return
        # Register this worker with the router for pause/continue broadcasting
        reg = TokenizerWorkerRegistrationReq(worker_ipc_name=self.tokenizer_ipc_name)
        self._dispatch_to_scheduler(reg)

    def init_request_dispatcher(self):
        self._result_dispatcher = TypeBasedDispatcher(
            [
                (AbortReq, self._handle_abort_req),
                (CancellationRetirementOutput, self._handle_cancel_retirement_output),
                (AbortBroadcastReq, self._handle_abort_broadcast),
                (OpenSessionReqOutput, self._handle_open_session_req_output),
                (
                    UpdateWeightFromDiskReqOutput,
                    self._handle_update_weights_from_disk_req_output,
                ),
                (FreezeGCReq, lambda x: None),
                # For handling case when scheduler skips detokenizer and forwards back to the tokenizer manager, we ignore it.
                (HealthCheckOutput, lambda x: None),
                # Same skip-detokenizer forwarding case as above.
                (ConfigureLoggingReq, lambda x: None),
                (ActiveRanksOutput, self.update_active_ranks),
                (ElasticScaleUpdateReq, self.forward_elastic_scale_update),
                (PauseContinueBroadcastReq, self._handle_pause_continue_broadcast),
            ]
        )
        self.init_communicators()

        self.sampling_params_class = SamplingParams
        self.signal_handler_class = SignalHandler

    def _shares_kv_handshake_room(self, obj: GenerateReqInput) -> bool:
        # The n>1 fan-out copies one bootstrap_room into every sample; only a
        # request the prefill answers alone or the fake backend registers none.
        if self.disaggregation_mode not in (
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
        ):
            return False
        if obj.parallel_sample_num == 1:
            return False
        transfer_backend = TransferBackend(get_disagg().disaggregation_transfer_backend)
        if transfer_backend == TransferBackend.FAKE:
            return False
        return not all(
            lacks_decode_peer(
                obj[i],
                disaggregation_mode=self.disaggregation_mode,
                transfer_backend=transfer_backend,
            )
            for i in range(obj.batch_size)
        )

    async def generate_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        if has_health_check_rid(obj.rid):
            # Before any state is created for the request.
            self._health_check_rids.admit(obj.rid)

        # Normalize the request
        obj.normalize_batch_and_arguments()
        self._set_default_priority(obj)
        if (
            isinstance(obj, GenerateReqInput)
            and obj.max_thinking_tokens is not None
            and not get_serving().enable_strict_thinking
        ):
            raise ValueError(
                "max_thinking_tokens requires the server to be launched with "
                "--enable-strict-thinking"
            )

        if isinstance(obj, GenerateReqInput) and self._shares_kv_handshake_room(obj):
            raise ValueError(
                "Parallel sampling (n > 1) is not supported under PD "
                "disaggregation; send n separate requests instead."
            )

        self._validate_routed_dp_rank(obj)

        self._init_req_state(obj, request)
        request_states = {
            rid: self.rid_to_state[rid]
            for rid in ([obj.rid] if obj.is_single else obj.rid)
        }
        for rid, state in request_states.items():
            if self.pending_aborts.consume(rid):
                # Aborted before it registered: finished without dispatch.
                state.abort_sent = True
        for state in request_states.values():
            state.waiting_at_pause_gate = True
        try:
            # Counted, with their input ids, from here until each request is
            # sent, so /v1/loads shows the requests still being tokenized or
            # preprocessed.
            self._count_unsent(request_states.values())
            if get_disagg().language_only:
                self._handle_epd_disaggregation_encode_request(obj)

            # Log the request
            self.request_logger.log_received_request(obj, self.tokenizer, request)

            async with self.is_pause_cond:
                await self.is_pause_cond.wait_for(lambda: not self.is_pause)
                for state in request_states.values():
                    state.waiting_at_pause_gate = False

            await self._await_elastic_shrink_gate(obj)
            # Again: a shrink may have narrowed the width while this request waited.
            self._validate_routed_dp_rank(obj)

            async with self.model_update_lock.reader_lock:
                await self._validate_and_resolve_lora(obj)

                # Tokenize the request and send it to the scheduler
                if obj.is_single:
                    tokenized_obj = await self._tokenize_one_request(obj)
                    try:
                        state = self.rid_to_state[obj.rid]
                        if obj.return_prompt_token_ids:
                            state.prompt_token_ids = list(tokenized_obj.input_ids)
                    except BaseException:
                        self._cancel_cuda_ipc_features((tokenized_obj,))
                        raise
                    await self._send_with_disconnect_monitor(
                        self._send_one_request(tokenized_obj), obj, request
                    )
                    if obj.input_ids is not None and not self._reads_input_ids_late():
                        obj.input_ids = None
                        state.prompt_released = True
                    async for response in self._wait_one_response(
                        obj, request, state=state
                    ):
                        yield response
                else:
                    async for response in self._handle_batch_request(
                        obj, request, request_states
                    ):
                        yield response
        except BaseException:
            # _init_req_state created a rid_to_state entry per (sub-)request up
            # front. The normal remover is the scheduler-response path
            # (_handle_batch_output), so a failure *before* a request reaches the
            # scheduler -- e.g. input-length validation rejecting an over-context
            # request -- would otherwise leak those entries forever. Drop
            # undelivered states, but abort dispatched requests for scheduler-side
            # cleanup.
            self._release_req_states_on_failure(request_states)
            raise
        finally:
            for state in request_states.values():
                self._release_unsent(state)

    def create_health_check_rid(self) -> str:
        return self._health_check_rids.mint()

    def finish_health_check(self, rid: str) -> None:
        self._health_check_rids.finish(rid)
        state = self.rid_to_state.pop(rid, None)
        if state is not None:
            state.release_mm_shm_leases()
            state.release_shm_feature_lease()
        self._notify_dispatch_waiters(rid)

    def _count_unsent(self, states: Iterable[ReqState]) -> None:
        """Count the newly accepted requests ``states`` in ``unsent_to_ranks``
        toward the DP rank each names, when this process counts them, with
        the input ids each carries now: a token-in request's, media
        placeholders included, or none for text, which has none until it is
        tokenized."""
        if self.unsent_to_ranks is None:
            return
        for state in states:
            input_ids = state.obj.input_ids
            num_tokens = 0 if input_ids is None else len(input_ids)
            state.unsent_dp_rank = self.unsent_to_ranks.add(
                getattr(state.obj, "routed_dp_rank", None), num_tokens
            )
            if state.unsent_dp_rank is not None:
                state.unsent_tokens = num_tokens

    def _release_unsent(self, state: ReqState) -> None:
        """Stop counting ``state``'s request as unsent, taking back exactly
        what ``_count_unsent`` counted: right before its send, which counts
        it as sent, or as it ends without being sent. Idempotent."""
        if self.unsent_to_ranks is not None and state.unsent_dp_rank is not None:
            self.unsent_to_ranks.add(state.unsent_dp_rank, state.unsent_tokens, -1)
            state.unsent_dp_rank = None
            state.unsent_tokens = 0

    def _detect_input_format(
        self, texts: Union[str, List[str]], is_cross_encoder: bool
    ) -> InputFormat:
        if isinstance(texts, str):
            return InputFormat.SINGLE_STRING

        if (
            is_cross_encoder
            and len(texts) > 0
            and isinstance(texts[0], list)
            and len(texts[0]) == 2
        ):
            return InputFormat.CROSS_ENCODER_PAIRS

        return InputFormat.BATCH_STRINGS

    def _prepare_tokenizer_input(
        self, texts: Union[str, List[str]], input_format: InputFormat
    ) -> Union[List[str], List[List[str]]]:
        """Prepare input for the tokenizer based on detected format."""
        if input_format == InputFormat.SINGLE_STRING:
            return [texts]  # Wrap single string for batch processing
        elif input_format == InputFormat.CROSS_ENCODER_PAIRS:
            return texts  # Already in correct format: [["query", "doc"]]
        else:  # BATCH_STRINGS
            return texts  # Already in correct format: ["text1", "text2"]

    def _extract_tokenizer_results(
        self,
        input_ids: List[List[int]],
        token_type_ids: Optional[List[List[int]]],
        input_format: InputFormat,
        original_batch_size: int,
    ) -> Union[
        Tuple[List[int], Optional[List[int]]],
        Tuple[List[List[int]], Optional[List[List[int]]]],
    ]:
        """Extract results from tokenizer output based on input format."""

        # For single inputs (string or single cross-encoder pair), extract first element
        if (
            input_format in [InputFormat.SINGLE_STRING, InputFormat.CROSS_ENCODER_PAIRS]
            and original_batch_size == 1
        ):
            single_input_ids = input_ids[0] if input_ids else []
            single_token_type_ids = token_type_ids[0] if token_type_ids else None
            return single_input_ids, single_token_type_ids

        # For true batches, return as-is
        return input_ids, token_type_ids

    async def _tokenize_texts(
        self,
        texts: Union[str, List[str]],
        is_cross_encoder: bool = False,
        add_special_tokens: Optional[bool] = None,
        return_special_tokens_mask: bool = False,
    ) -> Union[
        Tuple[List[int], Optional[List[int]], Optional[List[int]]],
        Tuple[List[List[int]], Optional[List[List[int]]], Optional[List[List[int]]]],
    ]:
        """Return input_ids, token_type_ids, and the tokenizer's special-token
        mask; the mask is None unless return_special_tokens_mask is set."""
        if (
            texts is None
            or (isinstance(texts, list) and len(texts) == 0)
            or self.tokenizer is None
        ):
            raise ValueError("texts cannot be empty and tokenizer must be initialized")

        # Step 1: Detect input format and prepare for tokenization
        input_format = self._detect_input_format(texts, is_cross_encoder)
        tokenizer_input = self._prepare_tokenizer_input(texts, input_format)
        original_batch_size = len(texts) if not isinstance(texts, str) else 1

        # Step 2: Set up tokenizer arguments
        tokenizer_kwargs = (
            {"return_token_type_ids": is_cross_encoder} if is_cross_encoder else {}
        )

        if add_special_tokens is not None:
            tokenizer_kwargs["add_special_tokens"] = add_special_tokens
        if return_special_tokens_mask:
            tokenizer_kwargs["return_special_tokens_mask"] = True
        special_tokens_mask = None

        # Step 3: Choose tokenization strategy
        use_async_tokenizer = (
            self.async_dynamic_batch_tokenizer is not None
            and input_format == InputFormat.SINGLE_STRING
        )

        if use_async_tokenizer:
            logger.debug("Using async dynamic batch tokenizer for single text")
            result = await self.async_dynamic_batch_tokenizer.encode(
                tokenizer_input[0], **tokenizer_kwargs
            )
            # Convert to batch format for consistency
            input_ids = [result["input_ids"]]
            if return_special_tokens_mask:
                special_tokens_mask = [result["special_tokens_mask"]]
            token_type_ids = (
                [result["token_type_ids"]]
                if is_cross_encoder and result.get("token_type_ids")
                else None
            )
        else:
            logger.debug(f"Using regular tokenizer for {len(tokenizer_input)} inputs")

            if (
                not is_cross_encoder
                and not return_special_tokens_mask
                and not isinstance(self.tokenizer, PreTrainedTokenizerFast)
            ):
                input_ids = [
                    self.tokenizer.encode(t, **tokenizer_kwargs)
                    for t in tokenizer_input
                ]
                token_type_ids = None
            else:
                encoded = self.tokenizer(tokenizer_input, **tokenizer_kwargs)
                input_ids = encoded["input_ids"]
                if return_special_tokens_mask:
                    special_tokens_mask = encoded["special_tokens_mask"]
                token_type_ids = (
                    encoded.get("token_type_ids") if is_cross_encoder else None
                )

        # vLLM's OpenAI embeddings endpoint includes special tokens for
        # encoder models. EmbeddingGemma's restored Gemma tokenizer adds BOS
        # but, by its checkpoint default, omits EOS. Add EOS explicitly here
        # rather than mutating tokenizer-global post-processing state.
        if (
            self.model_config.is_embedding_gemma
            and add_special_tokens is not False
            and self.tokenizer.eos_token_id is not None
        ):
            # Preserve tokenizer-owned output buffers across requests.
            input_ids = list(input_ids)
            if special_tokens_mask is not None:
                special_tokens_mask = list(special_tokens_mask)
            for index, ids in enumerate(input_ids):
                if not ids or ids[-1] != self.tokenizer.eos_token_id:
                    input_ids[index] = [*ids, self.tokenizer.eos_token_id]
                    if special_tokens_mask is not None:
                        special_tokens_mask[index] = [*special_tokens_mask[index], 1]
                elif special_tokens_mask is not None:
                    special_tokens_mask[index] = [*special_tokens_mask[index][:-1], 1]

        # Step 4: Extract results based on input format
        input_ids, token_type_ids = self._extract_tokenizer_results(
            input_ids, token_type_ids, input_format, original_batch_size
        )
        if special_tokens_mask is not None:
            special_tokens_mask, _ = self._extract_tokenizer_results(
                special_tokens_mask, None, input_format, original_batch_size
            )
        return input_ids, token_type_ids, special_tokens_mask

    @staticmethod
    def _will_process_mm_in_tokenizer(
        obj: Union[GenerateReqInput, EmbeddingReqInput],
    ) -> bool:
        """Return True when TokenizerManager builds mm_inputs (and input_ids) locally."""
        disagg = get_disagg()
        if not disagg.language_only:
            return True
        if disagg.encoder_transfer_backend == "zmq_to_tokenizer":
            return True
        return disagg.encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ] and not (isinstance(obj, GenerateReqInput) and obj.need_wait_for_mm_inputs)

    async def _tokenize_one_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
    ):
        """Tokenize one request."""
        # Tokenize
        input_embeds = None
        input_text = obj.text
        token_type_ids = None
        special_tokens_mask = None
        contains_mm_input = obj.contains_mm_input()
        is_cross_encoder_request = (
            isinstance(obj, EmbeddingReqInput) and obj.is_cross_encoder_request
        )
        if obj.input_embeds is not None:
            if not get_memory().disable_radix_cache:
                raise ValueError(
                    "input_embeds is provided while disable_radix_cache is False. "
                    "Please add `--disable-radix-cache` when you launch the server "
                    "if you want to use input_embeds as inputs."
                )
            if get_spec().speculative_algorithm:
                raise ValueError(
                    "input_embeds is provided while speculative decoding is "
                    "enabled. Speculative algorithms need the prompt's token "
                    "ids, and draft models consume the request's embeddings in "
                    "their prefill (a crash when draft and target hidden sizes "
                    "differ, a corrupted draft KV cache otherwise). Launch the "
                    "server without --speculative-algorithm to use input_embeds."
                )
            input_embeds = obj.input_embeds
            input_ids = obj.input_ids
        elif obj.input_ids is not None:
            input_ids = obj.input_ids
        else:
            if self.tokenizer is None:
                raise ValueError(
                    "The engine initialized with skip_tokenizer_init=True cannot "
                    "accept text prompts. Please provide input_ids or re-initialize "
                    "the engine with skip_tokenizer_init=False."
                )

            # Avoid tokenizing a raw multimodal prompt when the processor will
            # expand its placeholders and replace input_ids below. When
            # --language-only EPD defers mm processing to the scheduler
            # (zmq_to_scheduler / mooncake with need_wait_for_mm_inputs), keep
            # the initial tokenization so DP routing and return_prompt_token_ids
            # do not see input_ids=None.
            if (
                self.mm_processor
                and contains_mm_input
                and self.mm_processor.generates_input_ids_from_raw_prompt
                and self._will_process_mm_in_tokenizer(obj)
                # Token-space can overlap a plain generation prompt with media.
                # Keep embedding options, dynamic batching and EPD on their
                # original ID-producing paths.
                and (
                    not self.mm_processor.prefer_tokenized_input
                    or (
                        isinstance(obj, GenerateReqInput)
                        and isinstance(input_text, str)
                        and input_text
                        # Leave the IO pool to concurrent image loads.
                        and not (
                            isinstance(obj.image_data, list) and len(obj.image_data) > 1
                        )
                        and not get_disagg().language_only
                        and self.async_dynamic_batch_tokenizer is None
                    )
                )
            ):
                input_ids = None
            # For audio-only requests (e.g., Whisper), text may be empty.
            # The multimodal processor will provide input_ids later.
            elif not input_text and self.mm_processor and contains_mm_input:
                # Use empty placeholder - multimodal processor will override
                input_ids = []
            else:
                if isinstance(obj, EmbeddingReqInput):
                    (
                        input_ids,
                        token_type_ids,
                        special_tokens_mask,
                    ) = await self._tokenize_embedding_texts(
                        input_text, obj, is_cross_encoder_request
                    )
                else:
                    (
                        input_ids,
                        token_type_ids,
                        special_tokens_mask,
                    ) = await self._tokenize_texts(input_text, is_cross_encoder_request)

        if contains_mm_input and get_disagg().language_model_only:
            raise ValueError(
                "Multimodal inputs are not supported when --language-model-only "
                "is set; the encoder is not loaded. Restart without the flag."
            )

        # Reject audio early when audio_config is explicitly None (audio
        # tower disabled, e.g. gemma-4-31B-it); otherwise the audio items
        # reach the scheduler and get_audio_feature() kills it. Models that
        # cannot process audio (no audio token, e.g. GLM-5.3-Flash) or
        # define their audio config differently (e.g. Phi-4 MM) are not
        # affected.
        hf_config = self.model_config.hf_config
        declares_audio = getattr(
            getattr(self.mm_processor, "mm_tokens", None), "audio_token", None
        )
        if (
            has_valid_data(obj.audio_data)
            and declares_audio
            and hasattr(hf_config, "audio_config")
            and hf_config.audio_config is None
        ):
            raise ValueError(
                f"Audio inputs are not supported by {self.served_model_name}"
            )

        is_mossvl = (
            "MossVLForConditionalGeneration"
            in self.model_config.hf_config.architectures
        )
        should_run_mm_processor = self.mm_processor is not None and (
            contains_mm_input or is_mossvl
        )

        mm_inputs = None
        published_mm_inputs = None
        try:
            if should_run_mm_processor:
                if self._mm_shm_sender_cache is not None:
                    req_state = self.rid_to_state.get(obj.rid)
                    if isinstance(req_state, ReqState):
                        req_state.mm_shm_cache_gen = (
                            self._mm_shm_sender_cache.generation
                        )
                if obj.image_data is not None and not isinstance(obj.image_data, list):
                    obj.image_data = [obj.image_data]
                if obj.video_data is not None and not isinstance(obj.video_data, list):
                    obj.video_data = [obj.video_data]
                if obj.audio_data is not None and not isinstance(obj.audio_data, list):
                    obj.audio_data = [obj.audio_data]
                with media_budget():
                    if contains_mm_input:
                        self._validate_mm_limits(obj)
                        # mm_content_hashes is a GenerateReqInput field; EmbeddingReqInput
                        # has no such attribute.
                        if isinstance(obj, GenerateReqInput):
                            self._normalize_mm_content_hashes(obj)

                    mm_processor_input = (
                        input_ids
                        if self.mm_processor.prefer_tokenized_input
                        and input_ids is not None
                        else (input_text or input_ids)
                    )

                    if (
                        not get_disagg().language_only
                        or get_disagg().encoder_transfer_backend == "zmq_to_tokenizer"
                    ):
                        if get_disagg().language_only:
                            mm_inputs = await self.mm_receiver.recv_mm_data(
                                request_obj=obj,
                                mm_processor=self.mm_processor,
                                prompt=mm_processor_input,
                                need_wait_for_mm_inputs=obj.need_wait_for_mm_inputs,
                            )
                            published_mm_inputs = mm_inputs
                            _reject_missing_dispatched_encoder_embedding(obj, mm_inputs)
                        if mm_inputs is None:
                            if get_disagg().language_only:
                                logger.warning(
                                    "Encoder embedding not available, "
                                    "falling back to local mm processing"
                                )
                            async with gpu_mm_request_slot(self.mm_processor):
                                mm_inputs = (
                                    await self.mm_processor.process_mm_data_async(
                                        image_data=obj.image_data,
                                        audio_data=obj.audio_data,
                                        input_text=mm_processor_input,
                                        request_obj=obj,
                                    )
                                )
                            published_mm_inputs = mm_inputs
                    elif (
                        get_disagg().language_only
                        and get_disagg().encoder_transfer_backend
                        in ["zmq_to_scheduler", "mooncake"]
                        and not obj.need_wait_for_mm_inputs
                    ):
                        # In language_only mode with zmq_to_scheduler/mooncake, if we didn't dispatch
                        # to encoder (e.g., only one image), process locally like non-language_only mode
                        _reject_local_mm_without_encoder(
                            mm_needs_remote_encoder=self.mm_needs_remote_encoder
                        )
                        async with gpu_mm_request_slot(self.mm_processor):
                            mm_inputs = await self.mm_processor.process_mm_data_async(
                                image_data=obj.image_data,
                                audio_data=obj.audio_data,
                                input_text=mm_processor_input,
                                request_obj=obj,
                            )
                        published_mm_inputs = mm_inputs

                    if mm_inputs and mm_inputs.input_ids is not None:
                        input_ids = mm_inputs.input_ids
                    if mm_inputs and mm_inputs.token_type_ids is not None:
                        token_type_ids = mm_inputs.token_type_ids
                        if not isinstance(token_type_ids, list):
                            token_type_ids = token_type_ids.flatten().tolist()
                    # Routing hints are not proof of feature identity. Actual contents
                    # remain authoritative even if a caller reuses a stale hash.
                    if isinstance(obj, GenerateReqInput) and obj.mm_hashes:
                        logger.warning(
                            "mm_hashes no longer override multimodal cache identities; "
                            "the server hashes actual encoder inputs."
                        )
                    if mm_inputs and mm_inputs.mm_items:
                        self.mm_processor.finalize_cache_identities(mm_inputs)
                    if mm_inputs and isinstance(obj, GenerateReqInput):
                        attach_mm_routing_labels(
                            mm_inputs.mm_items, obj.mm_routing_labels_by_modality()
                        )
                    if mm_inputs and mm_inputs.mm_items:
                        mm_inputs = await self._prepare_mm_features_for_dispatch(
                            obj, mm_inputs
                        )

            input_ids, token_type_ids, mm_inputs = self._truncate_embedding_input(
                obj, input_ids, token_type_ids, mm_inputs, special_tokens_mask
            )
            is_multimodal = mm_inputs is not None or (
                isinstance(obj, GenerateReqInput) and bool(obj.need_wait_for_mm_inputs)
            )
            self._validate_one_request(
                obj,
                input_ids,
                is_multimodal=is_multimodal,
                token_type_ids=token_type_ids,
            )
            tokenized_obj = self._create_tokenized_object(
                obj, input_text, input_ids, input_embeds, mm_inputs, token_type_ids
            )
            if published_mm_inputs is not None and mm_inputs is not published_mm_inputs:
                self._cancel_cuda_ipc_mm_inputs(
                    (published_mm_inputs,), keep_mm_inputs=mm_inputs
                )
            return tokenized_obj
        except BaseException:
            self._cancel_cuda_ipc_mm_inputs((published_mm_inputs, mm_inputs))
            raise

    async def _prepare_mm_features_for_dispatch(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        mm_inputs: MultimodalProcessorOutput,
    ) -> MultimodalProcessorOutput:
        strippable_items = (
            [
                item
                for item in mm_inputs.mm_items
                if self._can_strip_decode_mm_item(item)
            ]
            if self._can_strip_decode_mm_features(obj)
            else []
        )
        if envs.SGLANG_MM_PRECOMPUTE_HASH.get():
            await self.mm_processor.hash_executor.set_pad_values(mm_inputs.mm_items)
        elif strippable_items:
            await self.mm_processor.hash_executor.set_pad_values(strippable_items)

        if not strippable_items:
            return mm_inputs

        # Padding and the radix namespace still depend on the full media identity.
        strippable_ids = {
            id(item)
            for item in strippable_items
            if item.identity is not None and item.pad_value is not None
        }
        if not strippable_ids:
            return mm_inputs

        return msgspec.structs.replace(
            mm_inputs,
            mm_items=[
                (
                    msgspec.structs.replace(
                        item, feature=None, precomputed_embeddings=None
                    )
                    if id(item) in strippable_ids
                    else item
                )
                for item in mm_inputs.mm_items
            ],
        )

    def _can_strip_decode_mm_features(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
    ) -> bool:
        disagg = get_disagg()
        if (
            disagg.disaggregation_mode != "decode"
            or disagg.disaggregation_transfer_backend == "fake"
            or disagg.language_only
            or disagg.enable_pd_role_switch
            or not isinstance(obj, GenerateReqInput)
            or obj.bootstrap_room in (None, 0)
            or not obj.bootstrap_host
            or obj.bootstrap_host == FAKE_BOOTSTRAP_HOST
            or obj.need_wait_for_mm_inputs
            or obj.session_id is not None
            or obj.session_params is not None
        ):
            return False

        return (
            self._pd_decode_metadata_only_mm_inputs
            and not envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get()
            and envs.SGLANG_MM_BUFFER_SIZE_MB.get() <= 0
        )

    @staticmethod
    def _can_strip_decode_mm_item(item: MultimodalDataItem) -> bool:
        # Published GPU transports need their normal receiver-side lease cleanup.
        if (
            (item.feature is None and item.precomputed_embeddings is None)
            or item.keep_device_embedding
            or item.has_cuda_ipc_proxy()
        ):
            return False
        return all(
            value is None or (isinstance(value, torch.Tensor) and value.is_cpu)
            for value in (item.feature, item.precomputed_embeddings)
        )

    @staticmethod
    def _normalize_mm_content_hashes(obj: GenerateReqInput) -> None:
        """Merge Native/OpenAI content identities and validate their alignment."""
        from sglang.srt.multimodal.cache import parse_content_hash
        from sglang.srt.multimodal.media_io import ImageData

        images = obj.image_data or []
        explicit = obj.mm_content_hashes
        inline = [
            image.content_hash if isinstance(image, ImageData) else None
            for image in images
        ]
        if explicit is None and not any(inline):
            return
        if explicit is None:
            explicit = inline
        if len(explicit) != len(images):
            raise ValueError(
                f"mm_content_hashes has {len(explicit)} entries for "
                f"{len(images)} images"
            )

        normalized = []
        for index, (provided, embedded) in enumerate(zip(explicit, inline)):
            provided = parse_content_hash(provided)
            embedded = parse_content_hash(embedded)
            if provided is not None and embedded is not None and provided != embedded:
                raise ValueError(f"Conflicting content hashes for image_data[{index}]")
            normalized.append(provided or embedded)
        obj.mm_content_hashes = normalized

    @staticmethod
    def _embedding_tokenizer_kwargs(obj) -> Dict[str, bool]:
        """Tokenizer options an embedding request opts into; empty otherwise."""
        if not isinstance(obj, EmbeddingReqInput):
            return {}
        kwargs = {}
        if obj.embedding_add_special_tokens is not None:
            kwargs["add_special_tokens"] = obj.embedding_add_special_tokens
        # Only tokenizer-added tokens in plain, single-sequence text have a
        # generic truncation rule. Rendered templates disable special tokens;
        # multimodal requests are validated after processor expansion instead.
        if (
            obj.embedding_truncate in ("END", "START")
            and obj.embedding_add_special_tokens is not False
            and not obj.is_cross_encoder_request
            and not obj.contains_mm_input()
        ):
            kwargs["return_special_tokens_mask"] = True
        return kwargs

    async def _tokenize_embedding_texts(self, texts, obj, is_cross_encoder=False):
        """Defer the special-token mask until a request exceeds its token budget."""
        mask_kwargs = self._embedding_tokenizer_kwargs(obj)
        kwargs = dict(mask_kwargs)
        kwargs.pop("return_special_tokens_mask", None)
        input_ids, token_type_ids, _ = await self._tokenize_texts(
            texts, is_cross_encoder, **kwargs
        )
        if "return_special_tokens_mask" not in mask_kwargs:
            return input_ids, token_type_ids, None

        limit = embedding_effective_token_limit(
            truncate=obj.embedding_truncate,
            max_tokens=obj.embedding_max_tokens,
            input_token_limit=self._embedding_input_token_limit(),
        )
        input_ids_list = [input_ids] if isinstance(texts, str) else input_ids
        if all(len(ids) <= limit for ids in input_ids_list):
            return input_ids, token_type_ids, None
        return await self._tokenize_texts(texts, is_cross_encoder, **mask_kwargs)

    def _embedding_input_token_limit(self) -> int:
        schedule = get_schedule()
        return embedding_input_token_limit(
            max_req_input_len=self.max_req_input_len,
            max_prefill_tokens=(
                schedule.max_prefill_tokens
                if schedule.chunked_prefill_size <= 0
                else None
            ),
        )

    def _truncate_embedding_input(
        self,
        obj,
        input_ids,
        token_type_ids=None,
        mm_inputs=None,
        special_tokens_mask=None,
    ):
        if not isinstance(obj, EmbeddingReqInput) or obj.embedding_truncate is None:
            return input_ids, token_type_ids, mm_inputs

        limit = self._embedding_input_token_limit()
        input_ids, token_type_ids, mm_inputs = truncate_embedding_input(
            input_ids,
            truncate=obj.embedding_truncate,
            max_tokens=obj.embedding_max_tokens,
            input_token_limit=limit,
            token_type_ids=token_type_ids,
            mm_inputs=mm_inputs,
            special_tokens_mask=special_tokens_mask,
        )
        if not input_ids:
            raise ValueError(
                "Embedding input is empty after preprocessing or truncation; "
                "provide non-empty input and use max_tokens greater than 0."
            )
        return input_ids, token_type_ids, mm_inputs

    def _validate_one_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        input_ids: List[int],
        *,
        is_multimodal: bool = False,
        token_type_ids: Optional[List[int]] = None,
    ) -> None:
        """Validates the input and requested token counts against the request length limits."""
        if get_exec().features.enable_encoder_swa_bounded_replay:
            if obj.image_data is not None and not get_platform().is_cuda:
                raise ValueError(
                    "encoder SWA replay supports image requests only on CUDA"
                )
            if any(
                value is not None
                for value in (
                    obj.video_data,
                    obj.audio_data,
                    obj.input_embeds,
                    obj.positional_embed_overrides,
                )
            ):
                raise ValueError(
                    "encoder SWA replay does not support video, audio, input_embeds, "
                    "or positional_embed_overrides"
                )
        # A decision layout indexes the whole prompt, so it is checked before any
        # truncation below could cut the prompt.
        self._validate_joint_schema_request(obj, input_ids)
        if isinstance(obj, GenerateReqInput) and obj.decision_layout is not None:
            validate_packed_decision_request(
                obj,
                input_ids,
                self.model_config,
                is_single_token_read=self.is_single_token_read,
                packing_error=self.decision_packing_error,
            )
        if self.is_single_token_read:
            if isinstance(obj, GenerateReqInput) and obj.session_params is not None:
                raise ValueError(
                    "Nemotron Decision does not support stateful session_params "
                    "because every bidirectional read requires the complete prompt."
                )
            prompt_len = (
                len(input_ids)
                if input_ids is not None
                else (
                    len(obj.input_embeds)
                    if isinstance(obj, GenerateReqInput)
                    and obj.input_embeds is not None
                    else 0
                )
            )
            limit = max_joint_prompt_tokens(
                max_req_input_len=self.max_req_input_len,
                max_prefill_tokens=get_schedule().max_prefill_tokens,
            )
            limit = min(limit, self.single_read_max_input_tokens)
            if prompt_len > limit:
                raise ValueError(
                    f"Nemotron Decision requires the complete prompt in one prefill "
                    f"({prompt_len} tokens, limit {limit}); shorten the input "
                    "or increase the server's prompt budget."
                )
            max_new_tokens = obj.sampling_params.get("max_new_tokens")
            if max_new_tokens is None or max_new_tokens > 1:
                raise ValueError(
                    "Nemotron Decision supports single-token reads only; "
                    "use /v1/systemone or max_new_tokens <= 1."
                )
        input_len = len(input_ids) if input_ids is not None else 0
        is_bidir = isinstance(obj, GenerateReqInput) and (
            obj.bidir_prefix_len not in (None, -1)
        )
        error_msg = get_input_length_error(
            input_len=input_len,
            max_req_input_len=self.max_req_input_len,
            is_multimodal=is_multimodal,
            is_bidir=is_bidir,
        )
        if error_msg is not None:
            if is_multimodal or is_bidir or not self.allow_auto_truncate:
                raise ValueError(error_msg)
            logger.warning(
                f"The input ({input_len} tokens) is longer than the maximum "
                f"allowed length ({self.max_req_input_len} tokens on this "
                "server). Truncating the input."
            )
            truncated = truncate_input_ids(
                input_ids,
                max_len=self.max_req_input_len,
                preserve_last_token_id=self._embedding_preserve_last_token_id,
            )
            if token_type_ids is not None:
                # The model adds one type embedding per token. The last slot
                # holds the trailing separator, so it takes that token's type id.
                last_type_id = token_type_ids[-1]
                del token_type_ids[len(truncated) :]
                preserved_id = self._embedding_preserve_last_token_id
                if truncated and input_ids[-1] == preserved_id:
                    token_type_ids[-1] = last_type_id
            input_ids[:] = truncated

        input_token_num = len(input_ids) if input_ids is not None else 0
        max_new_tokens = obj.sampling_params.get("max_new_tokens")
        context_max_new_tokens = (
            self.max_req_len - input_token_num - self.num_reserved_tokens
        )
        if (
            self.validate_total_tokens
            and max_new_tokens is not None
            and max_new_tokens > context_max_new_tokens
        ):
            reservation = (
                f" With {self.num_reserved_tokens} tokens reserved for speculative "
                f"decoding, at most {max(0, context_max_new_tokens)} completion tokens fit."
                if self.num_reserved_tokens
                else ""
            )
            if self.allow_auto_truncate:
                logger.warning(
                    f"Requested token count ({input_token_num} input + {max_new_tokens} new) "
                    f"exceeds the model's context length ({self.max_req_len} tokens "
                    f"on this server).{reservation} Truncating max_new_tokens."
                )
                obj.sampling_params["max_new_tokens"] = max(0, context_max_new_tokens)
            else:
                total_tokens = max_new_tokens + input_token_num
                error_msg = (
                    "Requested token count exceeds the model's maximum context length. "
                    f"{get_context_length_sentence(self.max_req_len)} "
                    f"You requested a total of {total_tokens} "
                    f"tokens: {input_token_num} tokens from the input messages and "
                    f"{max_new_tokens} tokens for the completion.{reservation} "
                    "Please reduce the number of tokens in the input messages or "
                    "the completion to fit within the limit."
                )
                raise ValueError(error_msg)

        # Validate embedding requests
        if isinstance(obj, EmbeddingReqInput) and self.is_generation:
            raise ValueError(
                "This model does not appear to be an embedding model by default. "
                "Please add `--is-embedding` when launching the server or try another model."
            )

        # Validate Matryoshka embeddings
        if isinstance(obj, EmbeddingReqInput):
            self._validate_for_matryoshka_dim(obj)

        self._validate_token_indices_to_pool(obj, input_ids)

        # Validate generation-specific fields
        if isinstance(obj, GenerateReqInput):
            self._validate_token_ids_logprob(obj)
            self._validate_top_logprobs_num(obj)
            self._validate_logprob_start_len(obj)
            self._validate_token_ids_logprob_rows(obj)
            requested_hidden_mode = get_request_return_hidden_states_mode(
                obj.return_hidden_states
            )
            server_hidden_mode = get_server_return_hidden_states_mode()
            if requested_hidden_mode > server_hidden_mode:
                if server_hidden_mode.need_capture():
                    raise ValueError(
                        "The requested return_hidden_states mode exceeds the "
                        f"server maximum `{get_exec().features.return_hidden_states_mode}`. "
                        "Please launch with `--return-hidden-states-mode full` "
                        "to allow return_hidden_states=True."
                    )
                raise ValueError(
                    "The server is not configured to return hidden states. "
                    "Please set `--return-hidden-states-mode last`, "
                    "`--return-hidden-states-mode full`, or the legacy "
                    "`--enable-return-hidden-states` flag."
                )
            if (
                obj.custom_logit_processor
                and not get_exec().features.enable_custom_logit_processor
                and obj.custom_logit_processor != UOCR_PAGE_GUARD_PROCESSOR
            ):
                raise ValueError(
                    "The server is not configured to enable custom logit processor. "
                    "Please set `--enable-custom-logit-processor` to enable this feature."
                )
            self._validate_bidir_prefix_len(obj=obj, input_ids=input_ids)
            if (
                obj.return_sampling_mask
                and obj.custom_logit_processor
                and not supports_sampling_mask(obj.custom_logit_processor)
            ):
                # Reject before scheduling so aborted requests cannot execute
                # unsupported processors during sampling batch preparation.
                raise ValueError(
                    "return_sampling_mask only supports DisallowedTokensLogitsProcessor "
                    "among custom logit processors."
                )
            if obj.sampling_logprobs_mode is not None and not obj.return_sampling_mask:
                raise ValueError(
                    "sampling_logprobs_mode can only be set when "
                    "return_sampling_mask=true."
                )
            if obj.return_flat_raw_sampling_mask and not obj.return_sampling_mask:
                raise ValueError(
                    "return_flat_raw_sampling_mask can only be set when "
                    "return_sampling_mask=true."
                )

    def _validate_bidir_prefix_len(
        self,
        *,
        obj: GenerateReqInput,
        input_ids: Optional[List[int]],
    ) -> None:
        if obj.bidir_prefix_len is None:
            return
        if type(obj.bidir_prefix_len) is not int or obj.bidir_prefix_len < -1:
            raise ValueError(
                "bidir_prefix_len must be an integer >= -1 for each prompt, "
                f"got {obj.bidir_prefix_len!r}."
            )
        if obj.bidir_prefix_len < 0:
            return
        attn_chunk = self.model_config.attention_chunk_size
        sliding_window = self.model_config.sliding_window_size
        if (
            attention_backends()[0] != "triton"
            or get_schedule().page_size != 1
            or self.model_config.is_hybrid_swa
            or (
                sliding_window is not None
                and sliding_window > 0
                and not self.model_config.has_inactive_beam_window
            )
            or self.model_config.has_custom_sliding_window
            or (attn_chunk is not None and attn_chunk > 0)
            or get_exec().deterministic.enable_deterministic_inference
            or get_parallel().attn_dcp_size > 1
            or get_exec().overlap.enable_two_batch_overlap
        ):
            raise ValueError(
                "bidir_prefix_len requires --attention-backend triton with "
                "--page-size 1 and no sliding-window or "
                "chunked local attention, without "
                "--enable-deterministic-inference, DCP, or "
                "--enable-two-batch-overlap."
            )
        memory = get_memory()
        if memory.enable_flexkv or memory.radix_cache_backend == "flexkv":
            # FlexKV keys lookup and store by token ids alone, dropping extra_key.
            raise ValueError("bidir_prefix_len cannot be combined with FlexKV.")
        if memory.enable_lmcache:
            # LMCache salts lookup and store through one caller-controlled string space.
            raise ValueError("bidir_prefix_len cannot be combined with LMCache.")
        if (
            not self.model_config.is_generation
            or self.model_config.is_encoder_decoder
            or self.model_config.has_noncausal_attention
            or get_exec().dllm.dllm_algorithm is not None
        ):
            # extend_attention_fwd applies block_boundaries only on causal layers.
            raise ValueError(
                "bidir_prefix_len requires a causal decoder generation model "
                "without --dllm-algorithm."
            )
        if is_minimax_sparse(self.model_config.hf_config):
            # Sparse layers run their own prefill kernel, which takes no block boundary.
            raise ValueError(
                "bidir_prefix_len cannot be combined with MiniMax sparse attention."
            )
        if SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_eagle():
            # Non-hybrid EAGLE trees key by bigram: a P-token state has only P - 1 keys.
            raise ValueError(
                "bidir_prefix_len cannot be combined with EAGLE/NEXTN "
                "speculative decoding."
            )
        if obj.session_params is not None:
            raise ValueError("bidir_prefix_len cannot be combined with session_params.")
        if obj.input_embeds is not None:
            raise ValueError("bidir_prefix_len cannot be combined with input_embeds.")
        if obj.contains_mm_input():
            raise ValueError(
                "bidir_prefix_len cannot be combined with multimodal input."
            )
        prompt_len = len(input_ids) if input_ids is not None else 0
        chunk = get_schedule().chunked_prefill_size
        if obj.bidir_prefix_len > prompt_len or (
            chunk is not None and 0 < chunk < prompt_len
        ):
            raise ValueError(
                f"bidir_prefix_len ({obj.bidir_prefix_len}) must lie within "
                f"the prompt ({prompt_len} tokens), and the prompt must fit "
                f"in --chunked-prefill-size ({chunk})."
            )

    def _validate_joint_schema_request(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput], input_ids: List[int]
    ) -> None:
        """A Clef or Kev checkpoint scores the spans of a decision layout, and nothing else."""
        if (
            self.model_config.joint_head_config is None
            and self.model_config.pointer_head is None
        ):
            return
        if isinstance(obj, GenerateReqInput) or obj.decision_layout is None:
            # Health checks only need a response, which is an empty embedding.
            if (
                isinstance(obj, EmbeddingReqInput)
                and isinstance(obj.rid, str)
                and obj.rid.startswith(HEALTH_CHECK_RID_PREFIX)
            ):
                return
            raise ValueError(
                "This checkpoint answers schema decisions, send them to /v1/systemone"
            )
        limit = max_joint_prompt_tokens(
            max_req_input_len=self.max_req_input_len,
            max_prefill_tokens=get_schedule().max_prefill_tokens,
        )
        if len(input_ids) > limit:
            raise ValueError(
                f"The prompt has {len(input_ids)} tokens, but this server scores "
                f"at most {limit} in one prefill"
            )
        parse_decision_layout(obj.decision_layout, len(input_ids))

    def _validate_mm_limits(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        if not get_mm().limit_mm_data_per_request:
            return

        for modality, limit in get_mm().limit_mm_data_per_request.items():
            data = getattr(obj, f"{modality}_data", None)
            if data:
                count = len(data) if isinstance(data, list) else 1
                if count > limit:
                    raise ValueError(
                        f"{modality.capitalize()} count {count} exceeds limit {limit} per request."
                    )

    def _validate_for_matryoshka_dim(self, obj: EmbeddingReqInput) -> None:
        """Validate the request for Matryoshka dim if it has the field set."""
        if obj.dimensions is None:
            return

        if not self.model_config.is_matryoshka:
            raise ValueError(
                f"Model '{self.model_config.model_path}' does not support matryoshka representation, "
                f"changing output dimensions will lead to poor results."
            )

        if obj.dimensions < 1:
            raise ValueError("Requested dimensions must be greater than 0")

        if (
            self.model_config.matryoshka_dimensions
            and obj.dimensions not in self.model_config.matryoshka_dimensions
        ):
            raise ValueError(
                f"Model '{self.model_config.model_path}' only supports {self.model_config.matryoshka_dimensions} matryoshka dimensions, "
                f"using other output dimensions will lead to poor results."
            )

        if obj.dimensions > self.model_config.hidden_size:
            raise ValueError(
                f"Provided dimensions are greater than max embedding dimension: {self.model_config.hidden_size}"
            )

    def _validate_token_ids_logprob_rows(self, obj: GenerateReqInput) -> None:
        rows = obj.token_ids_logprob_rows
        if rows is None:
            return
        if (
            obj.input_ids is None
            or not obj.return_logprob
            or obj.stream
            or obj.logprob_start_len < 0
            or (obj.sampling_params or {}).get("max_new_tokens") != 0
            or obj.token_ids_logprob is not None
            or obj.multi_item_delimiter_indices is not None
            or obj.token_indices_to_pool is not None
            or obj.session_params is not None
            or self.model_config.is_encoder_decoder
            or self.disaggregation_mode != DisaggregationMode.NULL
        ):
            raise ValueError(
                "token_ids_logprob_rows requires input_ids, return_logprob, "
                "max_new_tokens=0 and logprob_start_len >= 0, and no other mode."
            )
        # The first reported position has no predecessor in the scored range.
        scored = len(obj.input_ids) - obj.logprob_start_len - 1
        vocab_size = self.model_config.token_id_vocab_size
        if (
            not isinstance(rows, list)
            or len(rows) != scored
            or not all(isinstance(row, list) for row in rows)
            or any(
                type(i) is not int or not 0 <= i < vocab_size
                for row in rows
                for i in row
            )
        ):
            raise ValueError(
                f"token_ids_logprob_rows must be {scored} lists (len(input_ids) - "
                f"logprob_start_len - 1) of token ids in [0, {vocab_size})."
            )

    def _validate_token_ids_logprob(self, obj: GenerateReqInput) -> None:
        # Batch requests are split into per-request sub-objects before this
        # runs (normalize_batch_and_arguments + __getitem__), so the only
        # legal shape here is the per-request contract of
        # TokenizedGenerateReqInput.token_ids_logprob: a flat list of ints.
        token_ids_logprob = obj.token_ids_logprob
        if not token_ids_logprob:
            return
        if not isinstance(token_ids_logprob, list):
            raise ValueError("token_ids_logprob must be a flat list of integers.")
        vocab_size = self.model_config.token_id_vocab_size
        for token_id in token_ids_logprob:
            if type(token_id) is not int:
                raise ValueError("token_ids_logprob must be a flat list of integers.")
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"token_ids_logprob contains out-of-vocabulary token id "
                    f"{token_id}; valid range is [0, {vocab_size})."
                )

    def _validate_top_logprobs_num(self, obj: GenerateReqInput) -> None:
        # Invalid counts can corrupt the batch or fail torch.topk past the vocab size.
        top_logprobs_num = obj.top_logprobs_num
        if not obj.return_logprob or top_logprobs_num is None:
            return
        vocab_size = self.model_config.vocab_size
        if type(top_logprobs_num) is not int or not 0 <= top_logprobs_num <= vocab_size:
            raise ValueError(
                f"top_logprobs must be an integer in [0, {vocab_size}], "
                f"got {top_logprobs_num!r}."
            )

    def _validate_token_indices_to_pool(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        input_ids: Optional[List[int]],
    ) -> None:
        # The forward indexes the prompt's hidden states with these positions;
        # an empty list or an out-of-range position crashes it.
        indices = obj.token_indices_to_pool
        delimiters = obj.multi_item_delimiter_indices
        if indices is not None or delimiters is not None:
            session_params = (
                obj.session_params if isinstance(obj, GenerateReqInput) else None
            )
            session_id = (
                session_params.get("id")
                if isinstance(session_params, dict)
                else (
                    session_params.id
                    if isinstance(session_params, SessionParams)
                    else None
                )
            )
            if session_id is not None:
                raise ValueError(
                    "Prompt readouts (token_indices_to_pool, multi_item_delimiter_indices) "
                    "are not supported with sessions."
                )
        if indices is None:
            return
        # Only a prompt-only request reads these positions; any other request
        # would ignore them.
        if obj.sampling_params.get("max_new_tokens") != 0:
            raise ValueError("token_indices_to_pool requires max_new_tokens=0.")
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or i < 0 for i in indices)
        ):
            raise ValueError(
                "token_indices_to_pool must be a non-empty list of non-negative "
                f"prompt positions, got {indices!r}."
            )
        if (
            self.mm_processor is not None
            and obj.contains_mm_input()
            and not self._will_process_mm_in_tokenizer(obj)
        ):
            # Multimodal placeholders have not been expanded yet; the scheduler
            # validates the upper bound against the expanded input_ids in
            # WaitingMMRequestBase._finish_assemble.
            return
        if input_ids is not None:
            seq_len = len(input_ids)
        elif obj.input_embeds is not None:
            seq_len = len(obj.input_embeds)
        else:
            return
        if any(i >= seq_len for i in indices):
            raise ValueError(
                "token_indices_to_pool must be a non-empty list of prompt "
                f"positions in [0, {seq_len}), got {indices!r}."
            )
        if not (isinstance(obj, GenerateReqInput) and self.is_generation):
            return
        # A rank without anchors skips the LM head. A shared head would
        # strand peers in a collective, even on a non-empty local extend.
        parallel = get_parallel()
        if parallel.attn_dp_size > 1:
            from sglang.srt.layers.dp_attention import lm_head_vp_spans_replicas

            if not parallel.enable_dp_lm_head or lm_head_vp_spans_replicas():
                raise ValueError(
                    "token_indices_to_pool requires an independent LM head "
                    "per attention replica."
                )
        if parallel.pp_size > 1 or self.disaggregation_mode != DisaggregationMode.NULL:
            raise ValueError(
                "token_indices_to_pool does not support pipeline parallelism "
                "or disaggregated serving on generation models."
            )
        # Only return_logprob caps prefix-cache reuse at logprob_start_len
        # (Req._compute_max_prefix_len); without it, positions can sit in cached KV.
        if not obj.return_logprob:
            raise ValueError(
                "token_indices_to_pool on a generation model requires return_logprob."
            )
        start = obj.logprob_start_len
        # Default -1 starts after the prompt; earlier positions are unscored or cached.
        if type(start) is not int or not 0 <= start <= min(indices):
            raise ValueError(
                "token_indices_to_pool on a generation model requires "
                f"logprob_start_len in [0, {min(indices)}], up to its first "
                f"position, got {start!r}."
            )
        # Chunked prefill emits rows chunk by chunk, matching only sorted positions.
        if any(a > b for a, b in zip(indices, indices[1:])):
            raise ValueError(
                "token_indices_to_pool on a generation model must be in "
                f"ascending order, got {indices!r}."
            )

    def _validate_logprob_start_len(self, obj: GenerateReqInput) -> None:
        # -1 means output tokens only; a lower value slices the prompt from its
        # end and fails an assert in the scheduler.
        logprob_start_len = obj.logprob_start_len
        if not obj.return_logprob or logprob_start_len is None:
            return
        if type(logprob_start_len) is not int or logprob_start_len < -1:
            raise ValueError(
                "logprob_start_len must be an integer >= -1, "
                f"got {logprob_start_len!r}."
            )

    def _create_tokenized_object(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        input_text: str,
        input_ids: Optional[List[int]],
        input_embeds: Optional[List[List[float]]] = None,
        mm_inputs=None,
        token_type_ids: Optional[List[int]] = None,
    ) -> Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]:
        """Create a tokenized request object from common parameters."""
        input_ids_arr: Optional[array[int]] = (
            array("q", input_ids) if input_ids is not None else None
        )
        # Parse sampling parameters
        # Note: if there are preferred sampling params, we use them if they are not
        # explicitly passed in sampling_params
        if self.preferred_sampling_params:
            sampling_kwargs = {**self.preferred_sampling_params, **obj.sampling_params}
        else:
            sampling_kwargs = dict(obj.sampling_params)
        # Schema-only flag: "max_new_tokens": null unless the client set a limit.
        if sampling_kwargs.pop("use_remaining_context", None) and (
            "max_new_tokens" not in obj.sampling_params
        ):
            sampling_kwargs["max_new_tokens"] = None
        if get_spec().speculative_algorithm == "DFLY":
            sampling_kwargs = resolve_hy4_dfly_sampling_defaults(
                sampling_kwargs,
                request_sampling=sampling_kwargs,
                architectures=self.model_config.hf_config.architectures,
            )
        if isinstance(obj, GenerateReqInput) and obj.watermark is not None:
            if sampling_kwargs.get("watermark") is not None:
                raise ValueError(
                    "watermark must be provided either at the request top level or "
                    "inside sampling_params, not both"
                )
            sampling_kwargs["watermark"] = obj.watermark
        if isinstance(obj, GenerateReqInput) and obj.max_thinking_tokens is not None:
            sampling_kwargs = dict(sampling_kwargs)
            # Checked before the merge: dict() would turn [] into {} and a list of
            # pairs into an object, so verify() would never see the original value.
            validate_custom_params(sampling_kwargs.get("custom_params"))
            custom_params = dict(sampling_kwargs.get("custom_params") or {})
            custom_params["thinking_budget"] = obj.max_thinking_tokens
            sampling_kwargs["custom_params"] = custom_params
        sampling_params = self.sampling_params_class(**sampling_kwargs)
        sampling_params.normalize(self.tokenizer)
        sampling_params.verify(self.model_config.token_id_vocab_size)
        _validate_watermark_request(sampling_params)

        # Build return object
        if isinstance(obj, GenerateReqInput):
            session_params = (
                SessionParams(**obj.session_params) if obj.session_params else None
            )

            bootstrap_room = obj.bootstrap_room
            # Neither has a decode that would look the room up.
            transfer_backend = TransferBackend(
                get_disagg().disaggregation_transfer_backend
            )
            if bootstrap_room is None and (
                transfer_backend == TransferBackend.FAKE
                or lacks_decode_peer(
                    obj,
                    disaggregation_mode=DisaggregationMode(
                        get_disagg().disaggregation_mode
                    ),
                    transfer_backend=transfer_backend,
                )
            ):
                bootstrap_room = self.fake_bootstrap_room_counter
                self.fake_bootstrap_room_counter += 1

            if obj.positional_embed_overrides is not None:
                validate_positional_embed_overrides(
                    obj.positional_embed_overrides,
                    hidden_size=self.model_config.hidden_size,
                )

            tokenized_obj = self.tokenized_generate_req_type(
                input_text=input_text,
                input_ids=input_ids_arr,
                mm_inputs=mm_inputs,
                sampling_params=sampling_params,
                return_logprob=obj.return_logprob,
                logprob_start_len=obj.logprob_start_len,
                # A logprob batch gathers every request's count, including disabled ones.
                top_logprobs_num=obj.top_logprobs_num if obj.return_logprob else 0,
                token_ids_logprob=obj.token_ids_logprob,
                token_ids_logprob_rows=obj.token_ids_logprob_rows,
                return_sampling_mask=obj.return_sampling_mask,
                sampling_logprobs_mode=obj.sampling_logprobs_mode or "selected",
                return_flat_raw_top_logprobs=obj.return_flat_raw_top_logprobs,
                stream=obj.stream,
                rid=obj.rid,
                http_worker_ipc=obj.http_worker_ipc,
                bootstrap_host=obj.bootstrap_host,
                bootstrap_port=obj.bootstrap_port,
                bootstrap_room=bootstrap_room,
                lora_id=obj.lora_id,
                lora_name=obj.lora_path,
                input_embeds=input_embeds,
                positional_embed_overrides=obj.positional_embed_overrides,
                decision_layout=obj.decision_layout,
                session_id=obj.session_id,
                session_params=session_params,
                custom_logit_processor=obj.custom_logit_processor,
                bidir_prefix_len=(
                    obj.bidir_prefix_len if obj.bidir_prefix_len is not None else -1
                ),
                require_reasoning=obj.require_reasoning,
                initial_reasoning_state=obj.initial_reasoning_state,
                return_hidden_states=obj.return_hidden_states,
                return_routed_experts=obj.return_routed_experts,
                routed_experts_start_len=obj.routed_experts_start_len,
                return_indexer_topk=obj.return_indexer_topk,
                routed_dp_rank=obj.routed_dp_rank,
                disagg_prefill_dp_rank=obj.disagg_prefill_dp_rank,
                priority=obj.priority,
                kv_hints=obj.kv_hints,
                extra_key=obj.extra_key,
                cache_salt=obj.cache_salt,
                routing_key=obj.routing_key,
                token_type_ids=token_type_ids,
                need_wait_for_mm_inputs=obj.need_wait_for_mm_inputs,
                num_items_assigned=obj.num_items_assigned,
                multi_item_delimiter_indices=obj.multi_item_delimiter_indices,
                token_indices_to_pool=obj.token_indices_to_pool,
                encoder_urls=obj.encoder_urls,
                mm_routing_labels=obj.mm_routing_labels_by_modality(),
            )
        elif isinstance(obj, EmbeddingReqInput):
            # Resolve unresolved embed overrides now that input_ids are available
            positional_embed_overrides = obj.positional_embed_overrides
            if (
                positional_embed_overrides is None
                and obj.embed_overrides is not None
                and obj.embed_override_token_id is not None
            ):
                positional_embed_overrides = self._resolve_embed_overrides(
                    input_ids_arr, obj.embed_override_token_id, obj.embed_overrides
                )

            if positional_embed_overrides is not None:
                validate_positional_embed_overrides(
                    positional_embed_overrides,
                    hidden_size=self.model_config.hidden_size,
                )

            tokenized_obj = TokenizedEmbeddingReqInput(
                input_text=input_text,
                input_ids=input_ids_arr,
                mm_inputs=mm_inputs,
                token_type_ids=token_type_ids,
                sampling_params=sampling_params,
                positional_embed_overrides=positional_embed_overrides,
                rid=obj.rid,
                priority=obj.priority,
                dimensions=obj.dimensions,
                encoding_format=obj.encoding_format,
                lora_id=obj.lora_id,
                lora_name=obj.lora_path,
                http_worker_ipc=obj.http_worker_ipc,
                return_pooled_hidden_states=obj.return_pooled_hidden_states,
                multi_item_delimiter_indices=obj.multi_item_delimiter_indices,
                token_indices_to_pool=obj.token_indices_to_pool,
                decision_layout=obj.decision_layout,
            )

        tokenized_obj.time_stats = self.rid_to_state[obj.rid].time_stats
        self.rid_to_state[obj.rid].time_stats.set_tokenize_finish_time()

        return tokenized_obj

    @staticmethod
    def _resolve_embed_overrides(
        input_ids: array[int],
        token_id: int,
        embeds: List[torch.Tensor],
    ) -> PositionalEmbeds:
        positions = [idx for idx, tok in enumerate(input_ids) if tok == token_id]
        if len(positions) != len(embeds):
            raise ValueError(
                f"input contains {len(positions)} occurrences of "
                f"embed_override_token_id={token_id}, "
                f"but embed_overrides has {len(embeds)} entries."
            )
        return PositionalEmbeds(embeds=embeds, positions=positions)

    async def _batch_tokenize_and_process(
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]]:
        """Handle batch tokenization for text inputs only."""
        logger.debug(f"Starting batch tokenization for {batch_size} text requests")

        # A request-scoped token budget applies after processor expansion, so
        # budgeted multimodal embeddings take the per-request path.
        if any(
            isinstance(obj[i], EmbeddingReqInput)
            and obj[i].embedding_truncate is not None
            and obj[i].contains_mm_input()
            for i in range(batch_size)
        ):
            return await self._tokenize_batch_requests(
                obj[i] for i in range(batch_size)
            )

        # If batch does not have text nothing to tokenize
        # so lets construct the return object
        if not self._batch_has_text(batch_size, obj):
            # All requests already have input_ids, no need to tokenize
            return await self._tokenize_batch_requests(
                obj[i] for i in range(batch_size)
            )

        self._validate_batch_tokenization_constraints(batch_size, obj)

        # Collect requests and texts
        requests = [obj[i] for i in range(batch_size)]
        texts = [req.text for req in requests]

        # Check if any request is a cross-encoder request
        is_cross_encoder_request = any(
            isinstance(req, EmbeddingReqInput) and req.is_cross_encoder_request
            for req in requests
        )

        # Batch tokenize all texts using unified method
        if isinstance(obj, EmbeddingReqInput):
            (
                input_ids_list,
                token_type_ids_list,
                special_tokens_masks,
            ) = await self._tokenize_embedding_texts(
                texts, obj, is_cross_encoder_request
            )
        else:
            (
                input_ids_list,
                token_type_ids_list,
                special_tokens_masks,
            ) = await self._tokenize_texts(texts, is_cross_encoder_request)

        # Process all requests
        tokenized_objs = []
        for i, req in enumerate(requests):
            token_type_ids = (
                token_type_ids_list[i] if token_type_ids_list is not None else None
            )
            input_ids, token_type_ids, _ = self._truncate_embedding_input(
                req,
                input_ids_list[i],
                token_type_ids,
                special_tokens_mask=(
                    special_tokens_masks[i]
                    if special_tokens_masks is not None
                    else None
                ),
            )
            self._validate_one_request(req, input_ids, token_type_ids=token_type_ids)
            tokenized_objs.append(
                self._create_tokenized_object(
                    req, req.text, input_ids, None, None, token_type_ids
                )
            )
        logger.debug(f"Completed batch processing for {batch_size} requests")
        return tokenized_objs

    def _validate_batch_tokenization_constraints(
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        """Validate constraints for batch tokenization processing."""
        for i in range(batch_size):
            if self.is_generation and obj[i].contains_mm_input():
                raise ValueError(
                    "For multimodal input processing do not set `enable_tokenizer_batch_encode`."
                )
            if obj[i].input_ids is not None:
                raise ValueError(
                    "Batch tokenization is not needed for pre-tokenized input_ids. Do not set `enable_tokenizer_batch_encode`."
                )
            if obj[i].input_embeds is not None:
                raise ValueError(
                    "Batch tokenization is not needed for input_embeds. Do not set `enable_tokenizer_batch_encode`."
                )

    def _batch_has_text(
        self, batch_size: int, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> bool:
        """Check if any request in the batch contains text input."""
        for i in range(batch_size):
            if obj[i].text:
                return True
            elif self.is_generation and obj[i].contains_mm_input():
                return True

        return False

    def _should_use_batch_tokenization(self, batch_size, requests) -> bool:
        """Return True if we should run the tokenizer in batch mode.

        Current policy:
        - Respect explicit server flag `enable_tokenizer_batch_encode`.
        - Or, if no request has text or multimodal input (all use pre-tokenized input_ids or input_embeds), batch the requests without tokenization.
        - Batch tokenization does not support DP attention yet, and it will make everything goes to the first rank currently
        """
        return batch_size > 0 and (
            get_serving().enable_tokenizer_batch_encode
            or (
                (not get_parallel().attn_dp_enabled)
                and (not self._batch_has_text(batch_size, requests))
            )
        )

    async def _send_with_disconnect_monitor(
        self,
        send: Awaitable[None],
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request],
    ):
        if request is None or obj.background:
            return await send

        owner = asyncio.current_task()
        loop = asyncio.get_running_loop()
        if (
            sys.version_info >= (3, 12)
            and asyncio.iscoroutine(send)
            and loop.get_task_factory() is None
        ):
            send_task = asyncio.Task(send, loop=loop, eager_start=True)
        else:
            send_task = asyncio.ensure_future(send)
        if send_task.done():
            # Eager enqueue does not yield. Scheduled cancellation arrives at
            # the next suspension; queued samples use dispatched-request cleanup.
            return send_task.result()
        try:
            while True:
                done, _ = await asyncio.wait(
                    (send_task,), timeout=_REQUEST_STATE_WAIT_TIMEOUT
                )
                if done:
                    return await send_task
                cancellations = owner.cancelling()
                disconnected = await request.is_disconnected()
                # Starlette's self-cancelling AnyIO scope can also suppress an
                # external Task.cancel() delivered during the disconnect probe.
                if owner.cancelling() > cancellations:
                    raise asyncio.CancelledError
                if disconnected:
                    raise ValueError(
                        f"Request is disconnected from the client side during dispatch. {obj.rid=}"
                    )
        finally:
            # Drain the sender so its enqueue callback and resource cleanup run
            # before generate_request releases request state and the reader lock.
            if send_task.done():
                if not send_task.cancelled():
                    send_task.exception()
            else:
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)

    def _reads_input_ids_late(self) -> bool:
        return (
            self.request_logger.logs_field_on_finish("input_ids")
            or self.request_metrics_exporter_manager.exporter_enabled()
            or bool(self.dump_requests_folder)
            or bool(self.crash_dump_folder)
        )

    def expect_predecessor_dispatch(self, rid: str) -> None:
        """Record that ``rid`` is expected to dispatch before any dependent window."""
        state = self.rid_to_state.get(rid)
        if state is not None and state.dispatched:
            return
        if self._pending_predecessors is None:
            self._pending_predecessors = set()
        self._pending_predecessors.add(rid)

    def clear_predecessor_dispatch(self, rid: str) -> None:
        """Clear a pending predecessor expectation and wake any dependent windows."""
        self._notify_dispatch_waiters(rid)

    def _notify_dispatch_waiters(self, rid: str) -> None:
        if self._pending_predecessors is not None:
            self._pending_predecessors.discard(rid)
        if self._predecessor_waiters is None:
            return
        waiters = self._predecessor_waiters.pop(rid, None)
        if not waiters:
            return
        for _waiter_rid, fut in waiters:
            if not fut.done():
                fut.set_result(True)

    def _cancel_predecessor_waiters(self, rids: set[str]) -> None:
        if self._predecessor_waiters is None or not rids:
            return
        empty_preds = []
        for pred_rid, waiters in self._predecessor_waiters.items():
            kept = []
            for waiter_rid, fut in waiters:
                if waiter_rid in rids:
                    if not fut.done():
                        fut.set_result(False)
                else:
                    kept.append((waiter_rid, fut))
            if kept:
                self._predecessor_waiters[pred_rid] = kept
            else:
                empty_preds.append(pred_rid)
        for pred_rid in empty_preds:
            self._predecessor_waiters.pop(pred_rid, None)

    def _predecessor_still_undispatched(self, after_rid: str) -> bool:
        if (
            self._pending_predecessors is not None
            and after_rid in self._pending_predecessors
        ):
            return True
        pred = self.rid_to_state.get(after_rid)
        return pred is not None and not pred.dispatched

    async def _wait_for_predecessor_dispatch(self, after_rid: str, rid: str) -> bool:
        """Wait until ``after_rid`` has dispatched or ended before claiming SHM budget."""
        loop = asyncio.get_running_loop()
        while self._predecessor_still_undispatched(after_rid):
            state = self.rid_to_state.get(rid)
            if state is not None and state.abort_sent:
                return False
            fut: asyncio.Future[bool] = loop.create_future()
            entry = (rid, fut)
            if self._predecessor_waiters is None:
                self._predecessor_waiters = {}
            self._predecessor_waiters.setdefault(after_rid, []).append(entry)
            try:
                ok = await fut
            except BaseException:
                waiters = self._predecessor_waiters.get(after_rid)
                if waiters is not None and entry in waiters:
                    waiters.remove(entry)
                    if not waiters:
                        self._predecessor_waiters.pop(after_rid, None)
                raise
            if not ok:
                return False
        return True

    def _scheduler_waiting_reqs(self) -> int:
        reader = self.load_snapshot_reader
        if reader is None:
            return 0
        return sum(snap.num_waiting_reqs for snap in reader.read_all())

    def _shm_queue_admission_kwargs(
        self, state: Optional[ReqState], *, in_shm_batch: bool = False
    ) -> dict:
        try:
            schedule = get_schedule()
            max_queued = schedule.max_queued_requests
            enable_priority = schedule.enable_priority_scheduling
            low_priority_first = schedule.schedule_low_priority_values_first
        except ValueError:
            max_queued = None
            enable_priority = self.enable_priority_scheduling
            low_priority_first = False
        existing_queued = 0
        if max_queued is not None:
            existing_queued = self._scheduler_waiting_reqs()
            try:
                worker_num = max(1, get_serving().tokenizer_worker_num)
            except ValueError:
                worker_num = 1
            # Divide remaining queue capacity without rounding each worker
            # up to one waiter when fewer slots than workers are free.
            if worker_num > 1:
                max_queued = max(0, max_queued - existing_queued) // worker_num
                existing_queued = 0
        timeout_s = envs.SGLANG_REQ_WAITING_TIMEOUT.get()
        priority = self.default_priority_value
        if isinstance(state, ReqState) and isinstance(state.obj, GenerateReqInput):
            if state.obj.priority is not None:
                priority = state.obj.priority
        return {
            "max_queued": max_queued,
            "existing_queued": existing_queued,
            # Decode can reserve KV before prefill. Neither leg may wait
            # for SHM held by a request waiting on the other leg.
            "block_on_budget": not in_shm_batch
            and self.disaggregation_mode == DisaggregationMode.NULL,
            "priority": priority,
            "enable_priority_scheduling": enable_priority,
            "schedule_low_priority_values_first": low_priority_first,
            "timeout_s": timeout_s if timeout_s > 0 else None,
        }

    def _shm_waiter_hooks(self, rids: Sequence[str]):
        ipc_name = self.tokenizer_ipc_name
        tracked = [rid for rid in rids if rid]
        if ipc_name is None or not tracked:
            return None, None, lambda: None
        active = False

        def on_wait_start() -> None:
            nonlocal active
            active = True
            for rid in tracked:
                self._dispatch_to_scheduler(
                    ShmWaiterTrackReq(rid=rid, http_worker_ipc=ipc_name, active=True)
                )

        def on_wait_end(admitted: bool) -> None:
            nonlocal active
            if active and not admitted:
                active = False
                for rid in tracked:
                    self._dispatch_to_scheduler(
                        ShmWaiterTrackReq(
                            rid=rid, http_worker_ipc=ipc_name, active=False
                        )
                    )

        def clear_tracked() -> None:
            nonlocal active
            if active:
                active = False
                for rid in tracked:
                    self._dispatch_to_scheduler(
                        ShmWaiterTrackReq(
                            rid=rid, http_worker_ipc=ipc_name, active=False
                        )
                    )

        return on_wait_start, on_wait_end, clear_tracked

    def _reject_before_dispatch(
        self,
        rid: str,
        state: Optional[ReqState],
        *,
        message: str,
        status_code: HTTPStatus = HTTPStatus.SERVICE_UNAVAILABLE,
    ) -> None:
        if state is not None:
            self._release_unsent(state)
            state.time_stats.trace_ctx.abort(abort_info={"reason": message})
        dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
        if dispatch_ready is not None:
            dispatch_ready.set()
        self._notify_dispatch_waiters(rid)
        self._handle_abort_req(
            AbortReq(
                rid=rid,
                abort_message=message,
                finished_reason={
                    "type": "abort",
                    "status_code": status_code,
                    "message": message,
                },
            )
        )

    async def _send_one_request(
        self,
        tokenized_obj: Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput],
        *,
        preacquired_shm_lease: Optional[ShmBudgetLease] = None,
        force_inline_shm: bool = False,
        in_shm_batch: bool = False,
    ):
        state = self.rid_to_state.get(tokenized_obj.rid)
        if self.enable_cancel_retirement_receipts and isinstance(
            tokenized_obj, TokenizedGenerateReqInput
        ):
            # Capture before the first await: a caller may later reuse the rid.
            tokenized_obj.request_instance_id = (
                state.request_instance_id if state is not None else None
            )
        prepared_mm_items = []
        prepared_embeds = []
        pending_handles = []
        shm_cache_leases: list[ShmCacheLease] = []
        shm_lease = preacquired_shm_lease
        lease_attached = False
        dispatched = False
        enqueue_tracked = False
        dispatch_ready = self.encoder_dispatch_ready.get(tokenized_obj.rid)
        time_stats = tokenized_obj.time_stats
        dispatch_span_started = False
        dispatch_span_finished = False
        on_wait_start, on_wait_end, clear_tracked_waiter = self._shm_waiter_hooks(
            (tokenized_obj.rid,)
        )

        def mark_dispatched():
            nonlocal dispatched
            dispatched = True
            if shm_cache_leases and isinstance(state, ReqState):
                if state.mm_shm_leases is None:
                    state.mm_shm_leases = list(shm_cache_leases)
                else:
                    state.mm_shm_leases.extend(shm_cache_leases)
            self._mark_request_dispatched(tokenized_obj.rid, state, dispatch_ready)

        try:
            prepared_mm_items = (
                await self.cuda_vmm_feature_transport.prepare_for_dispatch_async(
                    (tokenized_obj.mm_inputs,)
                )
            )
            if self._skip_dispatch_if_aborted(tokenized_obj.rid):
                return
            after_rid = _uocr_doc_after_rid(tokenized_obj)
            if (
                after_rid is not None
                and self.shm_feature_writer is not None
                and not in_shm_batch
            ):
                if not await self._wait_for_predecessor_dispatch(
                    after_rid, tokenized_obj.rid
                ):
                    self._skip_dispatch_if_aborted(tokenized_obj.rid)
                    return
                if self._skip_dispatch_if_aborted(tokenized_obj.rid):
                    return
            time_stats.set_api_server_dispatch_time()
            dispatch_span_started = True
            use_paired_shm = self._mm_shm_sender_cache is not None and isinstance(
                state, ReqState
            )
            cache_sender = self._mm_shm_sender_cache if use_paired_shm else None
            cache_leases = shm_cache_leases if use_paired_shm else None
            cache_gen = state.mm_shm_cache_gen if use_paired_shm else None
            if self.shm_feature_writer is None:
                wrap_shm_features(
                    tokenized_obj,
                    pending_handles=pending_handles,
                    force_inline=force_inline_shm,
                    shm_cache_sender=cache_sender,
                    shm_cache_leases=cache_leases,
                    shm_cache_generation=cache_gen,
                )
            else:
                try:
                    shm_lease = await self.shm_feature_writer.write(
                        tokenized_obj,
                        pending_handles=pending_handles,
                        shm_cache_sender=cache_sender,
                        shm_cache_leases=cache_leases,
                        shm_cache_generation=cache_gen,
                        rid=tokenized_obj.rid,
                        is_aborted=lambda: state is not None and state.abort_sent,
                        preacquired_lease=preacquired_shm_lease,
                        force_inline=force_inline_shm,
                        on_wait_start=on_wait_start,
                        on_wait_end=on_wait_end,
                        **self._shm_queue_admission_kwargs(
                            state, in_shm_batch=in_shm_batch
                        ),
                    )
                except ShmBudgetRejectedError as exc:
                    self._reject_before_dispatch(
                        tokenized_obj.rid,
                        state,
                        message=exc.message,
                        status_code=exc.status_code,
                    )
                    return
            # A streaming sibling can finish while the writer yields. The
            # caller may have closed the stream and even reused this RID.
            if self.rid_to_state.get(tokenized_obj.rid) is not state:
                return
            if self._skip_dispatch_if_aborted(tokenized_obj.rid):
                return
            prepared_embeds = self.positional_embeds_transport.prepare_for_dispatch(
                (tokenized_obj,)
            )
            if (hook := self.canary_info_hook) is not None:
                hook.on_request_dispatched(
                    rid_to_state=self.rid_to_state, tokenized_obj=tokenized_obj
                )
            tokenized_obj.encode_ipc_fields()
            if state is not None:
                # Counted as sent from here (``_dispatch_to_scheduler``).
                self._release_unsent(state)
                # Released with the request's terminal output, after every
                # scheduler rank drops its mapping of the segments.
                state.shm_feature_lease = shm_lease
                lease_attached = True
            send_future = self._dispatch_to_scheduler(tokenized_obj)
            if (
                self.enable_cancel_retirement_receipts
                and isinstance(tokenized_obj, TokenizedGenerateReqInput)
                and state is not None
                and isinstance(send_future, asyncio.Future)
                and not send_future.done()
            ):
                # No await occurs between the dispatch fence and this marker.
                # A pending send is not proven non-admission: if it completes,
                # only the scheduler can confirm retirement of that generation.
                self._cancel_retirement_enqueues[tokenized_obj.rid] = state
                enqueue_tracked = True
            try:
                tokenized_obj.time_stats = time_stats
                time_stats.set_api_server_dispatch_finish_time()
                dispatch_span_finished = True
            finally:
                await await_zmq_send(
                    send_future,
                    mark_dispatched,
                    require_future=isinstance(
                        getattr(self, "send_to_scheduler", None), zmq.asyncio.Socket
                    ),
                )
        finally:
            if enqueue_tracked:
                enqueues = self._cancel_retirement_enqueues
                if enqueues.get(tokenized_obj.rid) is state:
                    enqueues.pop(tokenized_obj.rid, None)
            if dispatch_span_started and not dispatch_span_finished:
                tokenized_obj.time_stats = time_stats
                time_stats.set_api_server_dispatch_finish_time()
            if not dispatched:
                clear_tracked_waiter()
                for pointer in pending_handles:
                    pointer.close_and_unlink()
                for lease in shm_cache_leases:
                    lease.release()
                if shm_lease is not None:
                    shm_lease.release()
                    if lease_attached:
                        state.shm_feature_lease = None
                self.cuda_vmm_feature_transport.cancel_for_dispatch(prepared_mm_items)
                self.positional_embeds_transport.cancel_for_dispatch(prepared_embeds)
                self._cancel_cuda_ipc_features((tokenized_obj,))

    def _drop_aborted_before_dispatch(self, tokenized_objs):
        """Return *tokenized_objs* without the requests aborted before dispatch.

        Call it after a batch's last await before dispatch; it releases the
        dropped requests' multimodal features.
        """
        aborted_rids = {
            tokenized_obj.rid
            for tokenized_obj in tokenized_objs
            if self._skip_dispatch_if_aborted(tokenized_obj.rid)
        }
        if not aborted_rids:
            return tokenized_objs
        aborted = [
            tokenized_obj
            for tokenized_obj in tokenized_objs
            if tokenized_obj.rid in aborted_rids
        ]
        # Cancelled items are skipped if a failed dispatch cancels them again.
        self.cuda_vmm_feature_transport.cancel_for_dispatch(
            [
                item
                for tokenized_obj in aborted
                if tokenized_obj.mm_inputs is not None
                for item in tokenized_obj.mm_inputs.mm_items
            ]
        )
        self._cancel_cuda_ipc_features(aborted)
        return [
            tokenized_obj
            for tokenized_obj in tokenized_objs
            if tokenized_obj.rid not in aborted_rids
        ]

    def _skip_dispatch_if_aborted(self, rid: str) -> bool:
        """Return True if *rid* was aborted before it could be dispatched.

        The scheduler drops an AbortReq for a rid it has not received yet, and
        abort_request never resends one, so dispatching such a request would let
        it run unaborted. It is not dispatched (its encoder hand-off is released
        as on a failed dispatch); _wait_one_response finishes it.
        """
        state = self.rid_to_state.get(rid)
        if state is None or not state.abort_sent:
            return False
        # Never sent: it ends here, before its batch siblings do.
        self._release_unsent(state)
        dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
        if dispatch_ready is not None:
            dispatch_ready.set()
        self._notify_dispatch_waiters(rid)
        return True

    async def _tokenize_batch_requests(self, sub_objs):
        """Tokenize sub-requests sequentially, returning published IPC leases on failure."""
        tokenized_objs = []
        try:
            for sub_obj in sub_objs:
                tokenized_objs.append(await self._tokenize_one_request(sub_obj))
        except BaseException:
            self._cancel_cuda_ipc_features(tokenized_objs)
            raise
        return tokenized_objs

    async def _tokenize_batch_requests_concurrent(self, sub_objs):
        """Tokenize sub-requests concurrently, cancelling published IPC leases on error or cancel."""
        tasks = [
            asyncio.create_task(self._tokenize_one_request(sub_obj))
            for sub_obj in sub_objs
        ]
        try:
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            drain = asyncio.gather(*tasks, return_exceptions=True)
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    continue
            drained = drain.result()
            self._cancel_cuda_ipc_features(
                [item for item in drained if not isinstance(item, BaseException)]
            )
            raise
        first_error = next(
            (item for item in gathered if isinstance(item, BaseException)), None
        )
        if first_error is not None:
            self._cancel_cuda_ipc_features(
                [item for item in gathered if not isinstance(item, BaseException)]
            )
            raise first_error
        return gathered

    @staticmethod
    def _cuda_ipc_proxy_lease_key(proxy: CudaIpcTensorTransportProxy):
        return (
            tuple(proxy.proxy_state["ipc_extra"]["pool_handle"]),
            proxy.ready_byte_offset,
            proxy.ack_byte_offset,
            proxy.generation,
        )

    def _iter_cuda_ipc_proxies(self, mm_inputs_list):
        seen = set()
        for raw_mm_inputs in mm_inputs_list:
            if raw_mm_inputs is None:
                continue
            mm_inputs = decode_object_fields(raw_mm_inputs)
            for item in mm_inputs.mm_items:
                for tensor in (item.feature, item.precomputed_embeddings):
                    if isinstance(tensor, CudaIpcTensorTransportProxy):
                        lease_key = self._cuda_ipc_proxy_lease_key(tensor)
                        if lease_key in seen:
                            continue
                        seen.add(lease_key)
                        yield lease_key, tensor

    def _cancel_cuda_ipc_mm_inputs(
        self, mm_inputs_list, *, keep_mm_inputs=None
    ) -> None:
        """Return published CUDA IPC feature slices for undispatched mm_inputs."""
        pool = getattr(self.mm_processor, "cudaipc_mmfeature_pool", None)
        if pool is None:
            return
        keep_keys = (
            {
                lease_key
                for lease_key, _ in self._iter_cuda_ipc_proxies((keep_mm_inputs,))
            }
            if keep_mm_inputs is not None
            else ()
        )
        for lease_key, tensor in self._iter_cuda_ipc_proxies(mm_inputs_list):
            if lease_key in keep_keys:
                continue
            try:
                pool.cancel_proxy(tensor)
            except InactivePoolLeaseError:
                continue

    def _cancel_cuda_ipc_features(self, tokenized_objs) -> None:
        """Return the CUDA IPC feature slices preprocessing published for
        requests that are never dispatched: no scheduler acknowledges them."""
        self._cancel_cuda_ipc_mm_inputs(
            tokenized_obj.mm_inputs for tokenized_obj in tokenized_objs
        )

    def _validate_routed_dp_rank(self, obj) -> None:
        """Check an explicit DP pin against the width that is live right now."""
        if not isinstance(obj, GenerateReqInput) or obj.routed_dp_rank is None:
            return
        num_dp_ranks = self.elastic_worker_count
        if num_dp_ranks <= 1 and obj.routed_dp_rank == 0:
            logger.debug(
                f"routed_dp_rank={obj.routed_dp_rank} is ignored because num_dp_ranks={num_dp_ranks}"
            )
        elif obj.routed_dp_rank < 0 or obj.routed_dp_rank >= num_dp_ranks:
            raise ValueError(
                f"routed_dp_rank={obj.routed_dp_rank} out of range [0, {num_dp_ranks})"
            )

    async def _await_elastic_shrink_gate(self, obj) -> None:
        """Hold only requests pinned to a leaving slot; the DPC skips draining slots."""
        if self._elastic_shrink_pause_event.is_set():
            return
        if getattr(obj, "routed_dp_rank", None) in self._elastic_shrink_retiring:
            await self._elastic_shrink_pause_event.wait()

    def _close_elastic_shrink_gate(self, retiring: Iterable[int]) -> None:
        """Required ``retiring``: an empty set makes the pinned-only gate a no-op."""
        self._elastic_shrink_retiring = set(retiring)
        self._elastic_shrink_pause_event.clear()
        if self._elastic_shrink_retiring:
            # A retiree can exit long before the shrink commits, so stop waiting on
            # its control replies now; the reopen restores whatever width stands.
            self.update_control_communicator_fan_out(
                min(self._elastic_shrink_retiring), keep_scale_fan_out=True
            )

    def _open_elastic_shrink_gate(self) -> None:
        narrowed = bool(self._elastic_shrink_retiring)
        self._elastic_shrink_retiring = set()
        self._elastic_shrink_pause_event.set()
        if narrowed:
            self.update_control_communicator_fan_out(self.elastic_worker_count)

    def _clear_elastic_draining(self) -> None:
        """Tell the DPC the retiring slots are staying, so it routes to them again."""
        self._dispatch_to_scheduler(ElasticDrainClearReq())

    def _mark_state_dispatched(self, rid: str):
        """Record that *rid* reached the scheduler.

        Only dispatched requests are aborted (not discarded) by the
        handler-failure cleanup; see _release_req_states_on_failure.
        """
        state = self.rid_to_state.get(rid)
        if state is not None:
            state.dispatched = True

    def _mark_request_dispatched(
        self,
        rid: str,
        state: Optional[ReqState],
        dispatch_ready: Optional[threading.Event] = None,
    ):
        """Complete enqueue bookkeeping without affecting a newer request."""
        if self.rid_to_state.get(rid) is state:
            self._mark_state_dispatched(rid)
        if dispatch_ready is not None:
            if self.encoder_dispatch_ready.get(rid) is dispatch_ready:
                del self.encoder_dispatch_ready[rid]
            dispatch_ready.set()
        self._notify_dispatch_waiters(rid)

    async def _send_batch_request(
        self,
        tokenized_objs: List[
            Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput]
        ],
    ):
        """Send a batch of tokenized requests as a single batched request to the scheduler."""
        prepared_mm_items = []
        prepared_embeds = []
        dispatched = False
        states = {
            tokenized_obj.rid: self.rid_to_state.get(tokenized_obj.rid)
            for tokenized_obj in tokenized_objs
        }

        def mark_dispatched():
            nonlocal dispatched
            dispatched = True
            for tokenized_obj in tokenized_objs:
                self._mark_request_dispatched(
                    tokenized_obj.rid, states[tokenized_obj.rid]
                )

        try:
            prepared_mm_items = (
                await self.cuda_vmm_feature_transport.prepare_for_dispatch_async(
                    tokenized_obj.mm_inputs for tokenized_obj in tokenized_objs
                )
            )
            tokenized_objs = self._drop_aborted_before_dispatch(tokenized_objs)
            if not tokenized_objs:
                return
            prepared_embeds = self.positional_embeds_transport.prepare_for_dispatch(
                tokenized_objs
            )

            set_time_batch(tokenized_objs, "set_api_server_dispatch_time")
            if (hook := self.canary_info_hook) is not None:
                for tokenized_obj in tokenized_objs:
                    hook.on_request_dispatched(
                        rid_to_state=self.rid_to_state, tokenized_obj=tokenized_obj
                    )
            time_stats = [tokenized_obj.time_stats for tokenized_obj in tokenized_objs]
            for tokenized_obj in tokenized_objs:
                tokenized_obj.encode_ipc_fields()

            if isinstance(tokenized_objs[0], TokenizedGenerateReqInput):
                batch_req = self.batch_tokenized_generate_req_type(batch=tokenized_objs)
            else:
                batch_req = BatchTokenizedEmbeddingReqInput(batch=tokenized_objs)

            # Counted as sent from here (``_dispatch_to_scheduler``).
            for state in states.values():
                if state is not None:
                    self._release_unsent(state)
            send_future = self._dispatch_to_scheduler(batch_req)
            try:
                for tokenized_obj, time_stat in zip(tokenized_objs, time_stats):
                    tokenized_obj.time_stats = time_stat
                set_time_batch(tokenized_objs, "set_api_server_dispatch_finish_time")
            finally:
                await await_zmq_send(
                    send_future,
                    mark_dispatched,
                    require_future=isinstance(
                        getattr(self, "send_to_scheduler", None), zmq.asyncio.Socket
                    ),
                )
        finally:
            if not dispatched:
                self.cuda_vmm_feature_transport.cancel_for_dispatch(prepared_mm_items)
                self.positional_embeds_transport.cancel_for_dispatch(prepared_embeds)
                self._cancel_cuda_ipc_features(tokenized_objs)

    def _coalesce_streaming_chunks(
        self,
        out_list: list,
        rid: str,
        customized_info_keys: Optional[Iterable[str]] = None,
    ) -> dict:
        """Coalesce multiple incremental streaming chunks into one.

        Both text and output_ids are incremental deltas, so we concatenate them;
        all other fields (meta_info, etc.) are taken from the last chunk.
        """
        if len(out_list) >= 20:
            logger.warning(
                "Streaming backlog: rid=%s, coalescing %d queued chunks into one. "
                "This may inflate P99 ITL for affected requests.",
                rid,
                len(out_list),
            )
        out = dict(out_list[-1])
        if "output_ids" in out:
            out["output_ids"] = [id for chunk in out_list for id in chunk["output_ids"]]
        if "text" in out:
            out["text"] = "".join(chunk["text"] for chunk in out_list)
        if "meta_info" in out:
            meta_info_list = [chunk["meta_info"] for chunk in out_list]
            meta_info = dict(meta_info_list[-1])
            incremental_streaming_keys = set(_INCREMENTAL_STREAMING_META_INFO_KEYS)
            if customized_info_keys is not None:
                incremental_streaming_keys.update(customized_info_keys)
            for key in incremental_streaming_keys:
                if any(key in m for m in meta_info_list):
                    meta_info[key] = [
                        item for m in meta_info_list for item in m.get(key, [])
                    ]
            out["meta_info"] = meta_info
        return out

    async def _handle_abort_finish_reason(
        self,
        out: dict,
        state: ReqState,
        is_stream: bool,
    ) -> Optional[dict]:
        """Returns the output dict to yield (stream abort), None for normal flow;
        raises ValueError/HTTPException for non-stream aborts."""
        finish_reason = out["meta_info"]["finish_reason"]

        status_code = finish_reason.get("status_code")
        if (
            finish_reason.get("type") != "abort"
            or status_code is None
            or not HTTPStatus.BAD_REQUEST <= status_code < 600
        ):
            return None

        # A newer request may already be using the same rid.
        if self.rid_to_state.get(state.obj.rid) is state:
            del self.rid_to_state[state.obj.rid]
        state.release_mm_shm_leases()

        release_task = self._release_lora_once(state)
        state.release_shm_feature_lease()
        if release_task is not None:
            await release_task
        if not is_stream:
            if status_code == HTTPStatus.BAD_REQUEST:
                raise ValueError(finish_reason["message"])
            raise fastapi.HTTPException(
                status_code=status_code, detail=finish_reason["message"]
            )
        return out

    def _release_lora_once(self, state: ReqState) -> Optional[asyncio.Task]:
        """Schedule at most one LoRA release per state, returning the new task if any."""
        if state.lora_released:
            return None
        if not (self.enable_lora and state.obj.lora_path and state.obj.lora_id):
            return None
        state.lora_released = True
        task = asyncio.create_task(self.lora_registry.release(state.obj.lora_id))
        self._lora_release_tasks.add(task)
        task.add_done_callback(self._lora_release_tasks.discard)
        return task

    def _wait_one_response(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
        *,
        state: Optional[ReqState] = None,
    ):
        # Dispatch can yield until after a terminal response removes this RID.
        # Callers retain the original state so completion or RID reuse is safe.
        if state is None:
            state = self.rid_to_state[obj.rid]
        if (
            state.abort_sent
            and not state.dispatched
            and self.rid_to_state.get(obj.rid) is state
        ):
            # Skipped by _skip_dispatch_if_aborted. Finish it here, once the
            # waiter holds its state, as the scheduler finishes a queued abort.
            self._handle_abort_req(AbortReq(rid=obj.rid))
        return self._stream_one_response(obj=obj, state=state, request=request)

    async def _stream_one_response(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        state: ReqState,
        request: Optional[fastapi.Request] = None,
    ):
        # Not all request types have `stream` (e.g., EmbeddingReqInput). Default to non-streaming.
        is_stream = getattr(obj, "stream", False)
        # 0.0 polls on the first output, catching a client lost while queued.
        next_disconnect_poll = 0.0
        while True:
            try:
                if request is None:
                    # Engine requests have no HTTP client to poll for disconnects.
                    await state.event.wait()
                else:
                    await asyncio.wait_for(
                        state.event.wait(), timeout=_REQUEST_STATE_WAIT_TIMEOUT
                    )
            except asyncio.TimeoutError:
                if (
                    request is not None
                    and not obj.background
                    and await request.is_disconnected()
                ):
                    # Abort the request for disconnected requests (non-streaming, waiting queue)
                    self.abort_request(obj.rid, exact_match=True)
                    # Use exception to kill the whole call stack and asyncio task
                    raise ValueError(
                        f"Request is disconnected from the client side (type 1). Abort request {obj.rid=}"
                    )
                continue

            # Drain all pending outputs atomically.
            out_list = state.out_list
            state.out_list = []
            finished = state.finished
            state.event.clear()

            # With incremental streaming, each chunk is a delta — coalesce
            # multiple queued chunks to avoid dropping token ids.
            incremental_stream = is_stream and self.incremental_streaming_output
            if incremental_stream and len(out_list) > 1:
                out = self._coalesce_streaming_chunks(
                    out_list,
                    obj.rid,
                    state.customized_info_accumulated.keys(),
                )
            else:
                out = out_list[-1]
                if (
                    is_stream
                    and not incremental_stream
                    and state.customized_info_reported_keys
                ):
                    meta_info = out.get("meta_info")
                    if meta_info is not None:
                        for key, values in state.customized_info_accumulated.items():
                            if key in state.customized_info_reported_keys:
                                meta_info.setdefault(key, list(values))

            # Resolve deferred text for non-incremental streaming.
            # _handle_batch_output sets "text": None on intermediate chunks
            # to avoid O(n) string rebuild per step (O(n^2) total).
            if (
                is_stream
                and not incremental_stream
                and "text" in out
                and out["text"] is None
            ):
                out["text"] = state.get_text()

            # Flattened so the downstream finished/logging/metrics logic is shared.
            if out.get("beam_results"):
                if not finished:
                    # Intermediate beam output; skip until finished.
                    continue
                out = build_beam_search_out(out)

            if finished:
                # Record response sent time right before we log finished results and metrics.
                if not state.time_stats.response_sent_to_client_time:
                    state.time_stats.set_response_sent_to_client_time()
                    out["meta_info"]["response_sent_to_client_ts"] = (
                        state.time_stats.get_response_sent_to_client_realtime()
                    )
                self.request_logger.log_finished_request(
                    obj,
                    out,
                    request=request,
                )

                if self.request_metrics_exporter_manager.exporter_enabled():
                    asyncio.create_task(
                        self.request_metrics_exporter_manager.write_record(obj, out)
                    )

                # Check if this was an abort/error created by scheduler
                if isinstance(out["meta_info"].get("finish_reason"), dict):
                    abort_out = await self._handle_abort_finish_reason(
                        out, state, is_stream
                    )
                    if abort_out is not None:
                        yield abort_out
                        break

                yield out
                break

            # is_disconnected() costs an event-loop pass, so poll at most once per wait
            # timeout; StreamingResponse cancels a disconnected stream without polling.
            now = time.monotonic()
            if (
                request is not None
                and not obj.background
                and now >= next_disconnect_poll
            ):
                next_disconnect_poll = now + _REQUEST_STATE_WAIT_TIMEOUT
                if await request.is_disconnected():
                    # Abort the request for disconnected requests (running)
                    self.abort_request(obj.rid, exact_match=True)
                    # Use exception to kill the whole call stack and asyncio task
                    raise ValueError(
                        f"Request is disconnected from the client side (type 3). Abort request {obj.rid=}"
                    )

            if is_stream:
                # Record response sent time right before we send response.
                if not state.time_stats.response_sent_to_client_time:
                    state.time_stats.set_response_sent_to_client_time()
                    out["meta_info"]["response_sent_to_client_ts"] = (
                        state.time_stats.get_response_sent_to_client_realtime()
                    )
                yield out

    async def _send_and_wait_one_response(
        self,
        tmp_obj: Union[GenerateReqInput, EmbeddingReqInput],
        tokenized_obj: Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput],
        state: ReqState,
        request: Optional[fastapi.Request],
    ):
        await self._send_with_disconnect_monitor(
            self._send_one_request(tokenized_obj), tmp_obj, request
        )
        async for response in self._wait_one_response(tmp_obj, request, state=state):
            yield response

    async def _handle_batch_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request],
        request_states: Dict[str, ReqState],
    ):
        batch_size = obj.batch_size
        is_stream = hasattr(obj, "stream") and obj.stream

        generators = []
        rids = []
        if getattr(obj, "parallel_sample_num", 1) == 1:
            if self._should_use_batch_tokenization(batch_size, obj):
                tokenized_objs = await self._batch_tokenize_and_process(batch_size, obj)

                try:
                    for i in range(batch_size):
                        tmp_obj = obj[i]
                        state = request_states[tmp_obj.rid]
                        if tmp_obj.return_prompt_token_ids:
                            state.prompt_token_ids = list(tokenized_objs[i].input_ids)
                except BaseException:
                    self._cancel_cuda_ipc_features(tokenized_objs)
                    raise

                await self._send_with_disconnect_monitor(
                    self._send_batch_request(tokenized_objs), obj, request
                )
                # Build waiters after dispatch so requests aborted during
                # preparation are finalized by _wait_one_response.
                for i in range(batch_size):
                    tmp_obj = obj[i]
                    generators.append(
                        self._wait_one_response(
                            tmp_obj, request, state=request_states[tmp_obj.rid]
                        )
                    )
                    rids.append(tmp_obj.rid)
            elif (
                envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.get()
                and self.shm_feature_writer is not None
            ):
                # Reserve the whole guarded batch's SHM budget before BLOCK so
                # a batch larger than the budget cannot deadlock waiting for
                # earlier guarded requests that the scheduler holds until UNBLOCK.
                batch_items = []
                try:
                    for i in range(batch_size):
                        tmp_obj = obj[i]
                        tokenized_obj = await self._tokenize_one_request(tmp_obj)
                        try:
                            state = self.rid_to_state[tmp_obj.rid]
                            if tmp_obj.return_prompt_token_ids:
                                state.prompt_token_ids = list(tokenized_obj.input_ids)
                        except BaseException:
                            self._cancel_cuda_ipc_features((tokenized_obj,))
                            raise
                        batch_items.append((tmp_obj, tokenized_obj, state))
                except BaseException:
                    self._cancel_cuda_ipc_features([tok for _, tok, _ in batch_items])
                    raise
                batch_rids = [tok.rid for _, tok, _ in batch_items]
                on_wait_start, on_wait_end, clear_tracked_waiter = (
                    self._shm_waiter_hooks(batch_rids)
                )
                first_state = batch_items[0][2] if batch_items else None
                batch_leases: Optional[list[Optional[ShmBudgetLease]]] = None
                force_inline = False
                rejected = False
                batch_cache_sender = self._mm_shm_sender_cache
                batch_cache_gens = (
                    [
                        state.mm_shm_cache_gen if isinstance(state, ReqState) else None
                        for _, _, state in batch_items
                    ]
                    if batch_cache_sender is not None
                    else None
                )
                try:
                    (
                        batch_leases,
                        force_inline,
                    ) = await self._send_with_disconnect_monitor(
                        self.shm_feature_writer.acquire_batch(
                            [tok for _, tok, _ in batch_items],
                            rids=batch_rids,
                            shm_cache_sender=batch_cache_sender,
                            shm_cache_generations=batch_cache_gens,
                            on_wait_start=on_wait_start,
                            on_wait_end=on_wait_end,
                            **self._shm_queue_admission_kwargs(first_state),
                        ),
                        obj,
                        request,
                    )
                except ShmBudgetRejectedError as exc:
                    self._cancel_cuda_ipc_features([tok for _, tok, _ in batch_items])
                    rejected = True
                    for tmp_obj, tokenized_obj, state in batch_items:
                        self._reject_before_dispatch(
                            tokenized_obj.rid,
                            state,
                            message=exc.message,
                            status_code=exc.status_code,
                        )
                        generators.append(
                            self._wait_one_response(tmp_obj, request, state=state)
                        )
                        rids.append(tmp_obj.rid)
                except BaseException:
                    self._cancel_cuda_ipc_features([tok for _, tok, _ in batch_items])
                    raise
                if not rejected:
                    if batch_leases is None and not force_inline:
                        self._cancel_cuda_ipc_features(
                            [tok for _, tok, _ in batch_items]
                        )
                        for tmp_obj, tokenized_obj, state in batch_items:
                            self._skip_dispatch_if_aborted(tokenized_obj.rid)
                            generators.append(
                                self._wait_one_response(tmp_obj, request, state=state)
                            )
                            rids.append(tmp_obj.rid)
                    else:
                        consumed = 0
                        try:
                            with input_blocker_guard_region(
                                dispatch_to_scheduler=self._dispatch_to_scheduler,
                            ):
                                for idx, (tmp_obj, tokenized_obj, state) in enumerate(
                                    batch_items
                                ):
                                    lease = (
                                        batch_leases[idx]
                                        if batch_leases is not None
                                        else None
                                    )
                                    consumed = idx + 1
                                    await self._send_with_disconnect_monitor(
                                        self._send_one_request(
                                            tokenized_obj,
                                            preacquired_shm_lease=lease,
                                            force_inline_shm=force_inline,
                                            # A VMM miss can spill after reservation.
                                            # Never wait for budget inside BLOCK.
                                            in_shm_batch=True,
                                        ),
                                        tmp_obj,
                                        request,
                                    )
                                    generators.append(
                                        self._wait_one_response(
                                            tmp_obj, request, state=state
                                        )
                                    )
                                    rids.append(tmp_obj.rid)
                        finally:
                            if batch_leases is not None:
                                for leftover in batch_leases[consumed:]:
                                    if leftover is not None:
                                        leftover.release()
                            if consumed < len(batch_items):
                                self._cancel_cuda_ipc_features(
                                    [tok for _, tok, _ in batch_items[consumed:]]
                                )
                                clear_tracked_waiter()
            else:
                # Sequential tokenization and processing
                use_colocated_blocker = envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.get()
                deferred_tokenized_objs = []
                try:
                    with (
                        input_blocker_guard_region(
                            dispatch_to_scheduler=self._dispatch_to_scheduler,
                        )
                        if use_colocated_blocker
                        else nullcontext()
                    ):
                        for i in range(batch_size):
                            tmp_obj = obj[i]
                            tokenized_obj = await self._tokenize_one_request(tmp_obj)
                            try:
                                state = self.rid_to_state[tmp_obj.rid]
                                if tmp_obj.return_prompt_token_ids:
                                    state.prompt_token_ids = list(
                                        tokenized_obj.input_ids
                                    )
                            except BaseException:
                                self._cancel_cuda_ipc_features((tokenized_obj,))
                                raise
                            if (
                                is_stream
                                and not use_colocated_blocker
                                and self.shm_feature_writer is not None
                            ):
                                deferred_tokenized_objs.append(tokenized_obj)
                                generators.append(
                                    self._send_and_wait_one_response(
                                        tmp_obj, tokenized_obj, state, request
                                    )
                                )
                            else:
                                await self._send_with_disconnect_monitor(
                                    self._send_one_request(tokenized_obj),
                                    tmp_obj,
                                    request,
                                )
                                generators.append(
                                    self._wait_one_response(
                                        tmp_obj, request, state=state
                                    )
                                )
                            rids.append(tmp_obj.rid)
                except BaseException:
                    self._cancel_cuda_ipc_features(deferred_tokenized_objs)
                    raise
        else:
            # FIXME: When using batch and parallel_sample_num together, the perf is not optimal.
            if batch_size > 128:
                logger.warning(
                    "Sending a single large batch with parallel sampling (n > 1) has not been well optimized. "
                    "The performance might be better if you just duplicate the requests n times or use "
                    "many threads to send them one by one with parallel sampling (n > 1)."
                )

            # Tokenize all requests
            objs = [obj[i] for i in range(batch_size)]
            tokenized_objs = await self._tokenize_batch_requests_concurrent(objs)
            if self.mm_processor is not None:
                # A CUDA IPC slice is freed once one dispatch consumes it,
                # but the warmup and each sample below dispatch these features.
                await move_cuda_ipc_features_to_host(
                    mm_inputs_batch=[t.mm_inputs for t in tokenized_objs],
                    pool=self.mm_processor.cudaipc_mmfeature_pool,
                )

            # Cache the common prefix for parallel sampling
            for i in range(batch_size):
                tmp_obj = copy.copy(objs[i])
                # Warmup borrows the samples' LoRA references; only samples release
                # them. Keep LoRA on tokenized_obj for the correct prefix-cache key.
                tmp_obj.lora_path = None
                tmp_obj.lora_id = None
                tokenized_obj = copy.copy(tokenized_objs[i])
                # Ensure independent mm_items so wrap_shm_features won't mutate the original
                if hasattr(tokenized_obj, "mm_inputs") and tokenized_obj.mm_inputs:
                    tokenized_obj.mm_inputs = copy.copy(tokenized_obj.mm_inputs)
                    tokenized_obj.mm_inputs.mm_items = [
                        copy.copy(item) for item in tokenized_obj.mm_inputs.mm_items
                    ]
                tokenized_obj.rid = tmp_obj.regenerate_rid()
                tokenized_obj.sampling_params = copy.copy(tokenized_obj.sampling_params)
                tokenized_obj.sampling_params.max_new_tokens = 0
                tokenized_obj.stream = False
                self._init_req_state(tmp_obj)
                state = self.rid_to_state[tmp_obj.rid]
                request_states[tmp_obj.rid] = state
                # The prompt goes out first as this warmup: its first initial
                # request's unsent count moves to the warmup and ends when the
                # warmup is sent.
                initial_state = request_states[objs[i].rid]
                state.mm_shm_cache_gen = initial_state.mm_shm_cache_gen
                state.unsent_dp_rank = initial_state.unsent_dp_rank
                state.unsent_tokens = initial_state.unsent_tokens
                initial_state.unsent_dp_rank = None
                initial_state.unsent_tokens = 0
                await self._send_with_disconnect_monitor(
                    self._send_one_request(tokenized_obj), tmp_obj, request
                )
                await self._wait_one_response(tmp_obj, request, state=state).__anext__()

            initial_req_states = {}
            for initial_rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:
                initial_state = request_states[initial_rid]
                # The samples below are sent under new rids: the other initial
                # requests stop counting as unsent before they go.
                self._release_unsent(initial_state)
                if self.rid_to_state.get(initial_rid) is initial_state:
                    initial_req_states[initial_rid] = initial_state

            sample_requests = []
            for i in range(batch_size):
                samples = []
                for sample_index in range(obj.parallel_sample_num):
                    tmp_obj = copy.copy(objs[i])
                    tokenized_obj = copy.copy(tokenized_objs[i])
                    tokenized_obj.sampling_params = (
                        tokenized_obj.sampling_params.for_sample(sample_index)
                    )
                    # Ensure independent mm_items so wrap_shm_features won't mutate the original
                    if hasattr(tokenized_obj, "mm_inputs") and tokenized_obj.mm_inputs:
                        tokenized_obj.mm_inputs = copy.copy(tokenized_obj.mm_inputs)
                        tokenized_obj.mm_inputs.mm_items = [
                            copy.copy(item) for item in tokenized_obj.mm_inputs.mm_items
                        ]
                    tokenized_obj.rid = tmp_obj.regenerate_rid()
                    self._init_req_state(tmp_obj)
                    state = self.rid_to_state[tmp_obj.rid]
                    state.mm_shm_cache_gen = request_states[
                        objs[i].rid
                    ].mm_shm_cache_gen
                    # Initial states own the references until every sample exists.
                    state.lora_released = True
                    request_states[tmp_obj.rid] = state
                    tokenized_obj.time_stats = state.time_stats
                    if tmp_obj.return_prompt_token_ids:
                        state.prompt_token_ids = list(tokenized_objs[i].input_ids)
                    samples.append((tmp_obj, tokenized_obj, state))
                sample_requests.append(samples)

            for initial_rid, initial_state in initial_req_states.items():
                if self.rid_to_state.get(initial_rid) is initial_state:
                    del self.rid_to_state[initial_rid]
                initial_state.lora_released = True
            for samples in sample_requests:
                for _, _, state in samples:
                    state.lora_released = False

            for i, samples in enumerate(sample_requests):
                for tmp_obj, tokenized_obj, state in samples:
                    if is_stream and self.shm_feature_writer is not None:
                        generators.append(
                            self._send_and_wait_one_response(
                                tmp_obj, tokenized_obj, state, request
                            )
                        )
                    else:
                        await self._send_with_disconnect_monitor(
                            self._send_one_request(tokenized_obj), tmp_obj, request
                        )
                        generators.append(
                            self._wait_one_response(tmp_obj, request, state=state)
                        )
                    rids.append(tmp_obj.rid)

                if objs[i].rid in initial_req_states:
                    initial_req_states[objs[i].rid].time_stats.set_finished_time()

        # Wait for all requests
        if not is_stream:
            outputs = await self._collect_batch_responses(generators)
            yield outputs
        else:
            async for response in self._stream_batch_responses(generators, rids):
                yield response

    async def _collect_batch_responses(self, generators):
        tasks = [asyncio.create_task(gen.__anext__()) for gen in generators]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(
                *(gen.aclose() for gen in generators),
                return_exceptions=True,
            )

    async def _stream_batch_responses(self, generators, rids):
        rid_to_index = {rid: i for i, rid in enumerate(rids)}
        task_map = {asyncio.create_task(gen.__anext__()): gen for gen in generators}
        try:
            while task_map:
                done, _ = await asyncio.wait(
                    task_map.keys(), return_when=asyncio.FIRST_COMPLETED
                )

                for task in done:
                    gen = task_map.pop(task)
                    try:
                        result = task.result()
                        result["index"] = rid_to_index[result["meta_info"]["id"]]
                        yield result
                        new_task = asyncio.create_task(gen.__anext__())
                        task_map[new_task] = gen
                    except StopAsyncIteration:
                        pass
        finally:
            pending_tasks = list(task_map)
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            await asyncio.gather(
                *(gen.aclose() for gen in generators),
                return_exceptions=True,
            )

    def _cancel_retirement_static_support_reason(self) -> str:
        parallel = get_parallel()
        if any(
            getattr(parallel, key) != 1
            for key in (
                "nnodes",
                "tp_size",
                "dp_size",
                "pp_size",
                "attn_cp_size",
                "attn_dp_size",
                "dcp_size",
            )
        ):
            return "Retirement receipts currently require a single scheduler rank"
        if (
            get_serving().tokenizer_worker_num != 1
            or envs.SGLANG_RUST_SERVER.get()
            or self.disaggregation_mode != DisaggregationMode.NULL
        ):
            return (
                "Retirement receipts require one Python tokenizer and unified serving"
            )
        return ""

    def _cancel_retirement_support_reason(self, state: ReqState) -> str:
        obj = state.obj
        if (
            not isinstance(obj, GenerateReqInput)
            or not state.request_instance_id
            or not getattr(obj, "is_single", False)
            or getattr(obj, "parallel_sample_num", 1) != 1
            or obj.contains_mm_input()
            or obj.input_embeds is not None
            or obj.positional_embed_overrides is not None
            or obj.session_id is not None
            or obj.session_params is not None
            or obj.lora_path is not None
            or obj.lora_id is not None
            or obj._sampling_params_beam_width() > 1
        ):
            return "Only single text generation without sessions, LoRA or beam search is supported"
        return ""

    def _mark_abort_sent_and_observe(self, state: ReqState) -> bool:
        """Mark one cancellation and account for it at most once per state."""
        if state.abort_sent:
            return False
        state.abort_sent = True
        if self.enable_metrics and not state.abort_metric_recorded:
            state.abort_metric_recorded = True
            self.metrics_collector.observe_one_aborted_request(
                self.metrics_collector.labels
            )
        return True

    async def abort_request_and_wait(
        self, rid: str, cancellation_id: str, timeout_seconds: float = 1.0
    ) -> dict:
        """Cancel one request instance and optionally wait for its retirement.

        The five-minute retry window is independent of ordinary output cleanup.
        A timed-out/disconnected HTTP waiter cannot cancel the shared receipt.
        """
        if not isinstance(rid, str) or not rid:
            raise ValueError("An exact, nonempty rid is required")
        if not isinstance(cancellation_id, str) or not 1 <= len(cancellation_id) <= 128:
            raise ValueError("cancellation_id must contain 1 to 128 characters")
        if not math.isfinite(timeout_seconds) or not 0 <= timeout_seconds <= 30:
            raise ValueError("timeout_seconds must be finite and between 0 and 30")

        def response(status, reason=""):
            return {
                "rid": rid,
                "cancellation_id": cancellation_id,
                "status": status,
                "reason": reason,
                "completion_scope": "scheduler_owned_request",
            }

        if not self.enable_cancel_retirement_receipts:
            return response(
                "unsupported", "Cancellation retirement receipts are disabled"
            )
        # Topology is process-wide and must win over a missing local RID in
        # multi-tokenizer mode. Per-request ownership remains a live check.
        if reason := self._cancel_retirement_static_support_error:
            return response("unsupported", reason)
        registry = self._cancel_retirement_registry
        assert registry is not None
        receipt = registry.lookup(cancellation_id, rid)
        if receipt is None:
            state = self.rid_to_state.get(rid)
            status = reason = ""
            if state is None:
                status = "unknown"
                reason = "No dispatched request instance is available"
            elif reason := self._cancel_retirement_support_reason(state):
                status = "unsupported"
            instance_id = state.request_instance_id if state is not None else ""
            receipt = registry.create(cancellation_id, rid, instance_id or "")
            if status:
                # Negative results also bind the operation. Retrying an unknown
                # rid must not later cancel a new request reusing that rid.
                registry.resolve(
                    CancellationRetirementOutput(
                        rid=rid,
                        cancellation_id=cancellation_id,
                        request_instance_id=instance_id or "",
                        status=status,
                        reason=reason,
                    )
                )
            elif (
                not state.dispatched
                and self._cancel_retirement_enqueues.get(rid) is not state
            ):
                # Proven non-admission: no generation enqueue is in flight, so
                # the dispatch fence prevents this captured state from reaching
                # the scheduler. An in-flight send instead falls through to the
                # scheduler-confirmation path below.
                self._mark_abort_sent_and_observe(state)
                registry.resolve(
                    CancellationRetirementOutput(
                        rid=rid,
                        cancellation_id=cancellation_id,
                        request_instance_id=instance_id,
                        status="retired",
                        reason="Request was fenced before scheduler dispatch",
                    )
                )
            else:
                marked_abort = False

                def _resolve_dispatch_unknown() -> None:
                    if marked_abort:
                        marked_state = self._cancel_retirement_abort_marks.get(
                            cancellation_id
                        )
                        if marked_state is state:
                            self._restore_rejected_abort(rid, instance_id, state)
                            self._release_cancel_retirement_wait(
                                cancellation_id, instance_id
                            )
                    registry.resolve(
                        CancellationRetirementOutput(
                            rid=rid,
                            cancellation_id=cancellation_id,
                            request_instance_id=instance_id,
                            status="unknown",
                            reason="Cancellation dispatch failed; retirement is unknown",
                        )
                    )

                try:
                    enqueue_future = self._dispatch_to_scheduler(
                        CancellationRetirementReq(
                            rid=rid,
                            cancellation_id=cancellation_id,
                            request_instance_id=instance_id,
                        )
                    )
                except Exception:
                    _resolve_dispatch_unknown()
                else:
                    marked_abort = self._mark_abort_sent_and_observe(state)
                    if marked_abort:
                        self._cancel_retirement_abort_marks[cancellation_id] = state
                        self._cancel_retirement_wait_instance_ids[instance_id] = (
                            cancellation_id
                        )

                        def _release_abort_mark(fut: asyncio.Future) -> None:
                            output = fut.result()
                            if output.status != "retired":
                                marked_state = self._cancel_retirement_abort_marks.get(
                                    cancellation_id
                                )
                                if marked_state is state:
                                    self._restore_rejected_abort(
                                        rid, instance_id, state
                                    )
                            self._release_cancel_retirement_wait(
                                cancellation_id, instance_id
                            )

                        # Bound marker ownership to the same five-minute receipt,
                        # including local expiry if a scheduler reply is lost.
                        receipt.result.add_done_callback(_release_abort_mark)
                    if isinstance(enqueue_future, asyncio.Future):

                        def _observe_enqueue(fut: asyncio.Future) -> None:
                            try:
                                failed = fut.exception() is not None
                            except asyncio.CancelledError:
                                failed = True
                            if failed:
                                _resolve_dispatch_unknown()

                        if enqueue_future.done():
                            _observe_enqueue(enqueue_future)
                        else:
                            enqueue_future.add_done_callback(_observe_enqueue)
        output = await registry.wait(receipt, timeout_seconds)
        if output is None:
            return response("pending", "Retirement has not been confirmed")
        return response(output.status, output.reason)

    def _restore_rejected_abort(
        self, rid: str, instance_id: str, state: ReqState
    ) -> None:
        """Allow an ordinary abort after a rejected wait for the same instance."""
        if (
            self.rid_to_state.get(rid) is state
            and state.request_instance_id == instance_id
        ):
            state.abort_sent = False

    def _release_cancel_retirement_wait(
        self, cancellation_id: str, instance_id: str
    ) -> None:
        if (
            self._cancel_retirement_wait_instance_ids.get(instance_id)
            == cancellation_id
        ):
            self._cancel_retirement_wait_instance_ids.pop(instance_id)
            self._cancel_retirement_abort_marks.pop(cancellation_id, None)

    def _handle_cancel_retirement_output(self, recv_obj: CancellationRetirementOutput):
        marked_state = self._cancel_retirement_abort_marks.get(recv_obj.cancellation_id)
        if marked_state is not None and (
            marked_state.request_instance_id != recv_obj.request_instance_id
            or marked_state.obj.rid != recv_obj.rid
        ):
            return
        if (
            recv_obj.status == "unsupported" or recv_obj.reason == "receipt_capacity"
        ) and marked_state is not None:
            # Restore ordinary cancellation before removing the wait-owned index.
            self._restore_rejected_abort(
                recv_obj.rid, recv_obj.request_instance_id, marked_state
            )
        if marked_state is not None:
            self._release_cancel_retirement_wait(
                recv_obj.cancellation_id, recv_obj.request_instance_id
            )
        registry = self._cancel_retirement_registry
        if registry is not None:
            registry.resolve(recv_obj)

    def abort_request(
        self, rid: str = "", abort_all: bool = False, *, exact_match: bool = False
    ):
        # Empty rid would startswith-match every request on the scheduler.
        if not abort_all and not rid:
            logger.warning("Ignore abort_request with empty rid and abort_all=False")
            return
        state = None if abort_all else self.rid_to_state.get(rid)
        newly_aborted = False
        follow_up = False
        if state is not None:
            if state.abort_sent:
                if self.enable_cancel_retirement_receipts:
                    instance_id = state.request_instance_id
                    if instance_id in self._cancel_retirement_wait_instance_ids:
                        # The ordinary AbortReq follows the CancellationRetirementReq
                        # on the same socket. The scheduler sees the target already
                        # cancelled and the AbortReq also covers any prefix-related
                        # RIDs.
                        cancellation_id = self._cancel_retirement_wait_instance_ids.pop(
                            instance_id
                        )
                        if (
                            self._cancel_retirement_abort_marks.get(cancellation_id)
                            is state
                        ):
                            self._cancel_retirement_abort_marks.pop(cancellation_id)
                        follow_up = True
                # a group abort can still widen an earlier disconnect cleanup
                if not follow_up and (exact_match or not state.abort_exact_only):
                    return
                if follow_up:
                    # The wait already cancelled this instance. Keep that full
                    # abort, and record the accounting flag the ordinary abort
                    # path used to set even when metrics are off.
                    state.abort_metric_recorded = True
            else:
                newly_aborted = True
                state.abort_sent = True
            if not follow_up:
                state.abort_exact_only = exact_match
        elif not abort_all:
            if exact_match:
                # late cleanup must never queue an abort for a future request
                return
            if get_serving().tokenizer_worker_num == 1:
                # Not registered yet: the request may still be in the HTTP backlog.
                self.pending_aborts.record(rid)
                return
        req = AbortReq(
            rid=rid,
            abort_all=abort_all,
            from_non_owner=not abort_all and state is None,
            exact_match=exact_match,
        )
        try:
            self._dispatch_to_scheduler(req)
        except BaseException:
            if newly_aborted and state is not None:
                state.abort_sent = False
            raise
        if abort_all:
            # The scheduler aborts only the requests it has received. Mark the
            # rest, except those a pause holds, so they are not dispatched.
            aborted_rids = set()
            for pending_rid, pending in self.rid_to_state.items():
                if not pending.dispatched and not pending.waiting_at_pause_gate:
                    pending.abort_sent = True
                    aborted_rids.add(pending_rid)
            if self.shm_feature_writer is not None and aborted_rids:
                self.shm_feature_writer.budget.cancel_waiters(aborted_rids)
            if aborted_rids:
                self._cancel_predecessor_waiters(aborted_rids)
        elif state is not None and not state.dispatched:
            if self.shm_feature_writer is not None:
                self.shm_feature_writer.budget.cancel_waiters({rid})
            self._cancel_predecessor_waiters({rid})
        if self.enable_metrics and (
            state is None
            or abort_all
            or (newly_aborted and not state.abort_metric_recorded)
        ):
            # TODO: also use custom_labels from the request
            self.metrics_collector.observe_one_aborted_request(
                self.metrics_collector.labels
            )
        if state is not None and newly_aborted:
            state.abort_metric_recorded = True

    async def pause_generation(self, obj: PauseGenerationReqInput):
        if self.tokenizer_ipc_name is not None:
            # Send to router which will broadcast to all workers
            # (router also handles forwarding to scheduler for non-abort modes)
            await self._pause_continue_through_router(obj)
            if obj.mode == "abort":
                # Abort polling: only the originator checks its own lock state
                await self._abort_all_until_unlocked()
            return

        async with self.is_pause_cond:
            self.is_pause = True
            if obj.mode != "abort":
                await self._async_dispatch_to_scheduler(obj)
            else:
                await self._abort_all_until_unlocked()

    async def _abort_all_until_unlocked(self):
        # we are using the model_update_lock to check if there is still on-going requests.
        while True:
            # TODO: maybe make it async instead of fire-and-forget
            self.abort_request(abort_all=True)
            is_locked = await self.model_update_lock.is_locked()
            if not is_locked:
                break
            await asyncio.sleep(1.0)

    async def continue_generation(self, obj: ContinueGenerationReqInput):
        await self._refuse_continue_during_checkpoint()
        if self.tokenizer_ipc_name is not None:
            await self._pause_continue_through_router(obj)
            return

        async with self.is_pause_cond:
            self.is_pause = False
            await self._async_dispatch_to_scheduler(obj)
            self.is_pause_cond.notify_all()

    async def _pause_continue_through_router(
        self, obj: Union[PauseGenerationReqInput, ContinueGenerationReqInput]
    ):
        # A control request can reach a worker that has never served generation.
        # Its receive loop must consume the router's broadcast acknowledgement.
        self.auto_create_handle_loop()
        loop = asyncio.get_event_loop()
        # Always mint a fresh internal correlation ID per dispatch so overlapping
        # control calls (even with caller-reused IDs) never overwrite a waiter.
        control_id = uuid.uuid4().hex
        dispatch_obj = copy.copy(obj)
        dispatch_obj.control_id = control_id
        future = loop.create_future()
        self._pause_continue_waiters[control_id] = future
        try:
            self._dispatch_to_scheduler(dispatch_obj)
            await future
        finally:
            self._pause_continue_waiters.pop(control_id, None)

    def _handle_abort_broadcast(self, obj: AbortBroadcastReq) -> None:
        """Cancel matching local undispatched waiters notified by MultiTokenizerRouter."""
        aborted_rids: set[str] = set()
        if obj.abort_all:
            for pending_rid, pending in self.rid_to_state.items():
                if (
                    not pending.dispatched
                    and not pending.waiting_at_pause_gate
                    and not pending.abort_sent
                ):
                    pending.abort_sent = True
                    aborted_rids.add(pending_rid)
        elif obj.rid:
            for pending_rid, pending in self.rid_to_state.items():
                if (
                    not pending.dispatched
                    and not pending.abort_sent
                    and pending_rid.startswith(obj.rid)
                ):
                    pending.abort_sent = True
                    aborted_rids.add(pending_rid)
        if not aborted_rids:
            return
        if self.shm_feature_writer is not None:
            self.shm_feature_writer.budget.cancel_waiters(aborted_rids)
        self._cancel_predecessor_waiters(aborted_rids)
        if not obj.abort_all and self.tokenizer_ipc_name is not None:
            self._dispatch_to_scheduler(AbortConsumedReq(rids=sorted(aborted_rids)))

    def _handle_pause_continue_broadcast(self, obj: PauseContinueBroadcastReq):
        """Called from handle_loop when a broadcast arrives from the router."""
        loop = asyncio.get_event_loop()
        loop.create_task(self._apply_pause_continue_broadcast(obj))

    async def _apply_pause_continue_broadcast(self, obj: PauseContinueBroadcastReq):
        """Apply pause/continue state under the condition lock."""
        async with self.is_pause_cond:
            if obj.is_pause:
                self.is_pause = True
            else:
                self.is_pause = False
                self.is_pause_cond.notify_all()

        # Resolve only the pending waiter whose internal control_id matches.
        if obj.control_id is not None:
            future = self._pause_continue_waiters.pop(obj.control_id, None)
            if future is not None and not future.done():
                future.set_result(True)

    async def update_weights_from_disk(
        self,
        obj: UpdateWeightFromDiskReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()

        if obj.load_format is None:
            obj.load_format = self.config_value("load_format")
        logger.info("Start update_weights. Load format=%s", obj.load_format)

        if obj.abort_all_requests:
            self.abort_request(abort_all=True)

        # Immediately update the weights if the engine is in paused state
        async with self.is_pause_cond:
            is_paused = self.is_pause

        lock_context = (
            self.model_update_lock.writer_lock if not is_paused else nullcontext()
        )
        async with lock_context:
            (
                success,
                message,
                num_paused_requests,
            ) = await self._wait_for_model_update_from_disk(obj)

        if success and obj.flush_cache and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        if success and obj.weight_version is not None:
            self._update_weight_version_if_provided(obj.weight_version)
            message += f" Weight version updated to {obj.weight_version}."

        return success, message, num_paused_requests

    def record_config_updates(self, source: str, **fields) -> None:
        """Record a control-plane config change: a weight update, a parser
        resolved from the chat template, a HiCache mirror attach.

        These land in the config bags like every other post-publish change, so
        one log carries the provenance for the whole process.
        """
        get_context().override(source, **fields)

    def config_value(self, name: str):
        """The value in effect for one config field."""
        if name in _MANAGER_OWNED_FIELDS:
            return getattr(self, name)
        return get_context().config_leaf(name)

    def _dump_config_snapshot(self) -> Optional[Dict[str, Any]]:
        """The config in effect, or None when it cannot be serialized.

        A dump is worth having even when the config is not: request data is the
        part that cannot be reconstructed afterwards.
        """
        try:
            return redact_server_args_secrets(
                self.resolved_config_dict(self.server_args.resolved_dict())
            )
        except Exception as e:
            logger.error(f"Failed to snapshot the resolved config for the dump: {e!r}")
            return None

    def _server_args_for_dump(self) -> Optional[Dict[str, Any]]:
        # Redact even with watermarking off: the Python API accepts a server
        # key without --enable-watermark. The request dump pickles this as is;
        # `write_crash_dump` redacts again on its own.
        try:
            return redact_server_args_secrets(self.server_args.resolved_dict())
        except Exception as e:
            logger.error(f"Failed to snapshot server_args for the dump: {e!r}")
            return None

    def resolved_config_dict(self, base: Dict[str, Any]) -> Dict[str, Any]:
        """``base`` (a serialized ``ServerArgs``) with the control-plane changes on top."""
        resolved = get_context().resolved_server_args_dict(base)
        for name in _MANAGER_OWNED_FIELDS:
            resolved[name] = getattr(self, name)
        return resolved

    def _update_model_path_info(self, model_path: str, load_format: str):
        # These two stay on the manager: the readback reads them from here,
        # and a bag write would not reach the other processes anyway.
        self.served_model_name = model_path
        self.model_path = model_path
        self.record_config_updates("tokenizer.update_weights", load_format=load_format)

    async def _wait_for_model_update_from_disk(
        self, obj: UpdateWeightFromDiskReqInput
    ) -> Tuple[bool, str]:
        expected_workers = self.elastic_worker_count
        self.model_update_expected_workers = expected_workers
        self.model_update_tmp = []
        self.model_update_result = asyncio.Future()
        self._dispatch_to_scheduler(obj)
        if expected_workers == 1:
            result = await self.model_update_result
            if result.success:
                self._update_model_path_info(obj.model_path, obj.load_format)
            return result.success, result.message, result.num_paused_requests
        else:
            result = await self.model_update_result

            all_success = all([r.success for r in result])
            if all_success is True:
                self._update_model_path_info(obj.model_path, obj.load_format)
            all_message = [r.message for r in result]
            all_message = " | ".join(all_message)
            all_paused_requests = [r.num_paused_requests for r in result]
            return all_success, all_message, all_paused_requests

    def configure_logging(self, obj: ConfigureLoggingReq):
        self.request_logger.configure(
            log_requests=obj.log_requests,
            log_requests_level=obj.log_requests_level,
            log_requests_format=obj.log_requests_format,
        )
        if obj.dump_requests_folder is not None:
            self.dump_requests_folder = obj.dump_requests_folder
        if obj.dump_requests_threshold is not None:
            self.dump_requests_threshold = obj.dump_requests_threshold
        if obj.dump_requests_exclude_meta_keys is not None:
            self.dump_requests_exclude_meta_keys = list(
                obj.dump_requests_exclude_meta_keys
            )
        if obj.crash_dump_folder is not None:
            self.crash_dump_folder = obj.crash_dump_folder
        if obj.log_level is not None:
            # setLevel() may raise exception if obj.log_level is illegal string.
            # Let the exception propagate to the caller.
            # Only legal requests will be sent to scheduler.
            logging.getLogger().setLevel(obj.log_level.upper())
            self._dispatch_to_scheduler(obj)
        logging.info(f"Config logging: {obj=}")

    async def freeze_gc(self):
        """Send a freeze_gc message to the scheduler first, then freeze locally."""
        gc_threshold = get_device().gc_threshold
        self._dispatch_to_scheduler(FreezeGCReq(gc_threshold=gc_threshold))
        freeze_gc("Tokenizer Manager", gc_threshold)
        return None

    def create_abort_task(
        self,
        obj: GenerateReqInput,
        *,
        live_request: Optional[Callable[[], Optional[GenerateReqInput]]] = None,
    ):
        # Abort the request if the client is disconnected. ``live_request``
        # returns the generation a response running several of them in turn,
        # such as the web-search loop, is on right now, or None when it is
        # between turns or done: only a state that generation still owns is
        # aborted, never a request the caller sent next under the same rid.
        async def abort_request():
            await asyncio.sleep(2)
            if live_request is not None:
                live = live_request()
                state = self.rid_to_state.get(live.rid) if live is not None else None
                if state is not None and state.obj is live:
                    self.abort_request(live.rid, exact_match=True)
                return
            rids = [obj.rid] if obj.is_single else obj.rid
            for rid in rids:
                if rid in self.rid_to_state:
                    self.abort_request(rid, exact_match=True)

        background_tasks = BackgroundTasks()
        background_tasks.add_task(abort_request)
        return background_tasks

    def auto_create_handle_loop(self):
        if self.event_loop is not None:
            return

        # Create and start the handle_loop task
        loop = get_or_create_event_loop()
        self.asyncio_tasks.add(
            loop.create_task(print_exception_wrapper(self.handle_loop))
        )
        self.event_loop = loop

        # We only add signal handler when the tokenizer manager is in the main thread
        # due to the CPython limitation.
        if threading.current_thread() is threading.main_thread():
            signal_handler = self.signal_handler_class(self)
            loop.add_signal_handler(signal.SIGTERM, signal_handler.sigterm_handler)
            # Update the signal handler for the process. It overrides the sigquit handler in the launch phase.
            loop.add_signal_handler(
                signal.SIGQUIT, signal_handler.running_phase_sigquit_handler
            )

        self.asyncio_tasks.add(
            loop.create_task(print_exception_wrapper(self.sigterm_watchdog))
        )

    async def handle_loop(self):
        """The event loop that handles requests"""
        while True:
            with self.soft_watchdog.disable():
                recv_obj = await async_sock_recv(self.recv_from_detokenizer)
            if isinstance(
                recv_obj,
                (BatchStrOutput, BatchEmbeddingOutput, BatchTokenIDOutput),
            ):
                await self._handle_batch_output(recv_obj)
            else:
                self._result_dispatcher(recv_obj)
            self.last_receive_tstamp = real_time()
            self.soft_watchdog.feed()

    async def _handle_batch_output(
        self,
        recv_obj: Union[
            BatchStrOutput,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
        ],
    ):
        if isinstance(recv_obj, (BatchStrOutput, BatchTokenIDOutput)):
            customized_info = decode_customized_info(recv_obj.customized_info)
        else:
            customized_info = None
        pending_notify: dict[str, ReqState] = {}
        batch_notify_size = get_serving().batch_notify_size
        can_batch_itl = (
            self.enable_metrics
            and not self.enable_priority_scheduling
            and type(self.metrics_collector) is TokenizerMetricsCollector
            and self.metrics_collector._histogram_cls is None
        )
        itl_hist = None
        itl_batch_bounds = None
        itl_batch_sum = 0.0
        itl_batch_buckets: Optional[dict[int, int]] = None
        for i, rid in enumerate(recv_obj.rids):
            state = self.rid_to_state.get(rid, None)
            if state is None:
                # Known race: /health_generate pops its rid as soon as ANY message bumps last_receive_tstamp.
                if rid.startswith(HEALTH_CHECK_RID_PREFIX):
                    continue
                logger.warning(
                    f"Received output for {rid=} but the state was deleted in TokenizerManager."
                )
                continue

            request_stats = state.update_request_stats(recv_obj.request_stats, i)
            if request_stats is None:
                # A late row of an aborted request whose rid was reused.
                logger.warning(f"Received output for {rid=} before its request stats.")
                continue

            if (hook := self.canary_info_hook) is not None and isinstance(
                recv_obj, (BatchStrOutput, BatchTokenIDOutput)
            ):
                hook.on_batch_output(
                    state=state,
                    recv_obj=recv_obj,
                    customized_info=customized_info,
                    index=i,
                )

            # Build meta_info and return value
            meta_info = {
                "id": rid,
                "finish_reason": recv_obj.finished_reasons[i],
                "prompt_tokens": request_stats.prompt_tokens,
                "weight_version": self.config_value("weight_version"),
                "num_retractions": request_stats.retraction_count,
            }

            # Scheduler timings are reported whether or not Prometheus
            # metrics are enabled, matching the Rust frontend's terminal
            # response. With metrics off, merge them only on the terminal
            # row: the cached snapshot does not change between streamed
            # rows, so rebuilding and sending it on every row is wasted
            # work and bandwidth.
            if self.enable_metrics or (
                recv_obj.finished_reasons[i] is not None
                and request_stats.time_stats is not None
            ):
                meta_info.update(_scheduler_time_stats(request_stats).to_meta_info())

            if getattr(state.obj, "return_logprob", False):
                self.convert_logprob_style(
                    meta_info,
                    state,
                    state.obj.top_logprobs_num,
                    _requested_token_ids(state.obj),
                    state.obj.return_text_in_logprobs and not self.skip_tokenizer_init,
                    recv_obj,
                    i,
                    finished=recv_obj.finished_reasons[i] is not None,
                )
            if (
                isinstance(state.obj, GenerateReqInput)
                and state.obj.return_sampling_mask
            ):
                output_sampling_mask = recv_obj.output_token_sampling_mask
                _add_sampling_mask_to_meta_info(
                    meta_info,
                    state,
                    None if output_sampling_mask is None else output_sampling_mask[i],
                    finished=recv_obj.finished_reasons[i] is not None,
                )

            if not isinstance(recv_obj, BatchEmbeddingOutput):
                meta_info.update(
                    {
                        "reasoning_tokens": recv_obj.reasoning_tokens[i],
                        "completion_tokens": recv_obj.completion_tokens[i],
                        "cached_tokens": request_stats.cached_tokens,
                    }
                )
                if (
                    recv_obj.weight_versions is not None
                    and (spans := recv_obj.weight_versions[i]) is not None
                ):
                    add_weight_versions_to_meta_info(
                        meta_info,
                        spans,
                        num_output_tokens=recv_obj.completion_tokens[i],
                    )
                if recv_obj.prefill_weight_versions and (
                    prefill_spans := recv_obj.prefill_weight_versions[i]
                ):
                    meta_info["prefill_weight_versions"] = weight_version_spans_to_json(
                        prefill_spans
                    )
                meta_info["cached_tokens_details"] = request_stats.cached_tokens_details
                if customized_info is not None:
                    self.update_request_meta_info(
                        meta_info,
                        state,
                        customized_info,
                        i,
                        recv_obj.finished_reasons[i],
                    )

                # Add multimodal prompt token counts only for requests that
                # actually consumed them, so plain-text meta_info stays unchanged.
                if request_stats.image_tokens:
                    meta_info["image_tokens"] = request_stats.image_tokens
                if request_stats.audio_tokens:
                    meta_info["audio_tokens"] = request_stats.audio_tokens
                if request_stats.video_tokens:
                    meta_info["video_tokens"] = request_stats.video_tokens

            if getattr(recv_obj, "output_hidden_states", None):
                hidden_states = recv_obj.output_hidden_states[i]
                if hidden_states is not None:
                    meta_info["hidden_states"] = hidden_states
            if getattr(recv_obj, "routed_experts", None):
                val = recv_obj.routed_experts[i]
                if val is not None:
                    # BatchStrOutput is pre-encoded by the detokenizer;
                    # BatchTokenIDOutput (skip_tokenizer_init) bypasses it.
                    if isinstance(val, torch.Tensor):
                        val = pybase64.b64encode(val.numpy().tobytes()).decode("utf-8")
                    meta_info["routed_experts"] = val
            if getattr(recv_obj, "indexer_topk", None):
                val = recv_obj.indexer_topk[i]
                if val is not None:
                    if isinstance(val, torch.Tensor):
                        val = pybase64.b64encode(val.numpy().tobytes()).decode("utf-8")
                    meta_info["indexer_topk"] = val
            if getattr(recv_obj, "dp_ranks", None):
                meta_info["dp_rank"] = recv_obj.dp_ranks[i]

            state.finished = recv_obj.finished_reasons[i] is not None

            # Must run after meta_info is fully populated.
            beam_out_dict = try_build_beam_search_out_dict(recv_obj, i, meta_info)

            if beam_out_dict is not None:
                out_dict = beam_out_dict
            elif isinstance(recv_obj, BatchStrOutput):
                # Not all request types have `stream` (e.g., EmbeddingReqInput). Default to non-streaming.
                is_stream = getattr(state.obj, "stream", False)
                incremental = is_stream and self.incremental_streaming_output
                delta_text = recv_obj.output_strs[i]
                delta_output_ids = list(row_output_ids(recv_obj, i))
                output_offset = state.last_output_offset
                state.append_text(delta_text)
                state.output_ids.extend(delta_output_ids)

                if is_stream:
                    if incremental:
                        output_token_ids = delta_output_ids
                        _slice_streaming_output_meta_info(
                            meta_info,
                            output_offset,
                            state.customized_info_accumulated.keys(),
                        )
                        state.last_output_offset = len(state.output_ids)
                        out_dict = {
                            "text": delta_text,
                            "output_ids": output_token_ids,
                            "meta_info": meta_info,
                        }
                    elif state.finished:
                        out_dict = {
                            "text": state.get_text(),
                            "output_ids": state.output_ids.copy(),
                            "meta_info": meta_info,
                        }
                    else:
                        # Non-incremental intermediate: pass reference (no
                        # copy) and defer text to _wait_one_response to avoid
                        # O(n) per-step cost that compounds to O(n^2).
                        out_dict = {
                            "text": None,
                            "output_ids": state.output_ids,
                            "meta_info": meta_info,
                        }
                elif state.finished:
                    out_dict = {
                        "text": state.get_text(),
                        "output_ids": state.output_ids.copy(),
                        "meta_info": meta_info,
                    }
                else:
                    out_dict = None
                if out_dict is not None and state.prompt_token_ids is not None:
                    out_dict["prompt_token_ids"] = state.prompt_token_ids
            elif isinstance(recv_obj, BatchTokenIDOutput):
                is_stream = getattr(state.obj, "stream", False)
                incremental = is_stream and self.incremental_streaming_output
                delta_output_ids = list(row_output_ids(recv_obj, i))
                output_offset = state.last_output_offset
                state.output_ids.extend(delta_output_ids)

                if is_stream:
                    if incremental:
                        output_token_ids = delta_output_ids
                        _slice_streaming_output_meta_info(
                            meta_info,
                            output_offset,
                            state.customized_info_accumulated.keys(),
                        )
                        state.last_output_offset = len(state.output_ids)
                        out_dict = {
                            "output_ids": output_token_ids,
                            "meta_info": meta_info,
                        }
                    elif state.finished:
                        out_dict = {
                            "output_ids": state.output_ids.copy(),
                            "meta_info": meta_info,
                        }
                    else:
                        out_dict = {
                            "output_ids": state.output_ids,
                            "meta_info": meta_info,
                        }
                elif state.finished:
                    out_dict = {
                        "output_ids": state.output_ids.copy(),
                        "meta_info": meta_info,
                    }
                else:
                    out_dict = None
                if out_dict is not None and state.prompt_token_ids is not None:
                    out_dict["prompt_token_ids"] = state.prompt_token_ids
            else:
                assert isinstance(recv_obj, BatchEmbeddingOutput)
                embedding = recv_obj.embeddings[i]
                if (
                    recv_obj.tensor_embeddings is not None
                    and recv_obj.tensor_embeddings[i] is not None
                ):
                    embedding = recv_obj.tensor_embeddings[i]
                out_dict = {
                    "embedding": embedding,
                    "meta_info": meta_info,
                }
                # Unpack pooled hidden states (PHS).
                # See paired sender logic in output_streamer.py.
                #   Stacked:     len == 1 and N > 1 → unwrap the tensor
                #   Non-stacked: len == N → index directly
                pooled_hidden_states = recv_obj.pooled_hidden_states
                if pooled_hidden_states is not None:
                    if len(pooled_hidden_states) == 1 and len(recv_obj.rids) > 1:
                        pooled_hidden_states = pooled_hidden_states[0]
                    if pooled_hidden_states[i] is not None:
                        out_dict["pooled_hidden_state"] = pooled_hidden_states[i]

            # Set first_token_time on the first output batch.
            # This is the single write point for first_token_time.
            first_output_time = None
            if state.time_stats.first_token_time == 0.0:
                first_output_time = time.perf_counter()
                state.time_stats.set_first_token_time(
                    ts=self._get_scheduler_first_token_time(state, request_stats)
                    or first_output_time
                )
                state.time_stats.set_last_time(ts=first_output_time)
                # Once the first output arrives from the scheduler, every rank has
                # already materialized this request's cached SHM feature references.
                state.release_mm_shm_leases()

            if state.finished:
                span_attrs = (
                    self.convert_to_span_attrs(state, recv_obj, i, request_stats)
                    if state.time_stats.trace_ctx.tracing_enable
                    else None
                )
                # Reuse the first batch's arrival time: a streaming request that
                # finishes in its first output has no decode interval.
                state.time_stats.set_finished_time(
                    ts=first_output_time, span_attrs=span_attrs
                )
                meta_info["e2e_latency"] = state.time_stats.get_e2e_latency()

                if get_spec().speculative_algorithm:
                    self._calculate_spec_decoding_metrics(
                        meta_info, recv_obj, i, request_stats
                    )
                if self.enable_metrics:
                    completion_tokens = (
                        recv_obj.completion_tokens[i]
                        if not isinstance(recv_obj, BatchEmbeddingOutput)
                        else 0
                    )
                    meta_info.update(
                        state.time_stats.convert_to_output_meta_info(
                            _scheduler_time_stats(request_stats),
                            completion_tokens,
                            num_retractions=request_stats.retraction_count,
                        )
                    )

                del self.rid_to_state[rid]

                self._release_lora_once(state)
                state.release_mm_shm_leases()
                state.release_shm_feature_lease()
                self._notify_dispatch_waiters(rid)

            dumpable = (
                state.finished and state.obj.log_metrics and not state.prompt_released
            )
            # Dump before notifying: setting the event hands control to a caller
            # that may shut the engine down, and the token map record counts only
            # what dump_request_list already holds.
            if self.dump_requests_folder and dumpable:
                self.dump_requests(state, out_dict)

            if out_dict is not None:
                state.out_list.append(out_dict)
                pending_notify[rid] = state

                if len(pending_notify) >= batch_notify_size:
                    for s in pending_notify.values():
                        s.event.set()
                    pending_notify = {}
                    await asyncio.sleep(0)

            if self.enable_metrics and state.obj.log_metrics:
                if (
                    can_batch_itl
                    and state.ttft_observed
                    and not state.finished
                    and not getattr(state.obj, "custom_labels", None)
                ):
                    completion_tokens = (
                        recv_obj.completion_tokens[i]
                        if getattr(recv_obj, "completion_tokens", None)
                        else 0
                    )
                    num_new_tokens = completion_tokens - state.last_completion_tokens
                    if num_new_tokens > 0:
                        if itl_hist is None:
                            itl_hist = self.metrics_collector.histogram_inter_token_latency.labels(
                                **self.metrics_collector.labels
                            )
                            itl_batch_bounds = itl_hist._upper_bounds
                            itl_batch_buckets = {}
                        interval = state.time_stats.get_interval()
                        state.time_stats.set_last_time()
                        state.last_completion_tokens = completion_tokens
                        itl_batch_sum += interval
                        b_idx = bisect_left(itl_batch_bounds, interval / num_new_tokens)
                        if b_idx < len(itl_batch_bounds):
                            itl_batch_buckets[b_idx] = (
                                itl_batch_buckets.get(b_idx, 0) + num_new_tokens
                            )
                    elif num_new_tokens < 0:
                        state.time_stats.set_last_time()
                        state.last_completion_tokens = completion_tokens
                else:
                    self.collect_metrics(state, recv_obj, i, request_stats)
            if self.crash_dump_folder and dumpable:
                self.record_request_for_crash_dump(state, out_dict)

        if itl_hist is not None:
            self.metrics_collector.observe_inter_token_latency_batch(
                self.metrics_collector.labels,
                itl_batch_sum,
                itl_batch_buckets,
                histogram=itl_hist,
            )

        # handle_loop awaits next recv immediately
        for s in pending_notify.values():
            s.event.set()

    @staticmethod
    def _get_scheduler_first_token_time(
        state: ReqState, request_stats: RequestOutputStats
    ) -> Optional[float]:
        # Non-streaming outputs are batched; use the scheduler's first-token time.
        if getattr(state.obj, "stream", False):
            return None
        time_stats = _scheduler_time_stats(request_stats)
        # A PD decode server never stamps prefill_finished_time.
        stamp = (
            time_stats.prefill_finished_time or time_stats.decode_prebuilt_finish_time
        )
        if stamp is None:
            return None
        ts = convert_realtime_to_time(stamp)
        if state.time_stats.created_time < ts <= time.perf_counter():
            return ts
        return None

    @staticmethod
    def _accumulate_request_meta_info(
        meta_info: dict,
        state: ReqState,
        key: str,
        values: list,
    ) -> None:
        accumulated = state.customized_info_accumulated.setdefault(key, [])
        accumulated.extend(values)
        meta_info[key] = accumulated
        state.customized_info_reported_keys.add(key)

    def update_request_meta_info(
        self,
        meta_info: dict,
        state: ReqState,
        customized_info: dict,
        index: int,
        finish_reason: Optional[dict],
    ) -> None:
        """Accumulate metadata; subclasses may use finish_reason for terminal data."""
        for key, values in customized_info.items():
            self._accumulate_request_meta_info(
                meta_info,
                state,
                key,
                values[index],
            )

    def add_logprob_to_meta_info(
        self,
        meta_info: dict,
        state: ReqState,
        top_logprobs_num: int,
        token_ids_logprob: List[int],
        return_text_in_logprobs: bool,
        finished: bool,
    ):
        # 1. Handle regular logprobs
        if len(state.input_token_logprobs_val) > len(state.input_token_logprobs):
            state.input_token_logprobs.extend(
                self.detokenize_logprob_tokens(
                    state.input_token_logprobs_val[len(state.input_token_logprobs) :],
                    state.input_token_logprobs_idx[len(state.input_token_logprobs) :],
                    return_text_in_logprobs,
                )
            )

        if len(state.output_token_logprobs_val) > len(state.output_token_logprobs):
            state.output_token_logprobs.extend(
                self.detokenize_logprob_tokens(
                    state.output_token_logprobs_val[len(state.output_token_logprobs) :],
                    state.output_token_logprobs_idx[len(state.output_token_logprobs) :],
                    return_text_in_logprobs,
                )
            )

        meta_info["input_token_logprobs"] = state.input_token_logprobs
        meta_info["output_token_logprobs"] = state.output_token_logprobs
        meta_info["output_token_logprobs_length"] = len(state.output_token_logprobs)

        # 2. Handle top logprobs
        if top_logprobs_num > 0:
            # Guarded by the caller's return_logprob check, so obj is a
            # GenerateReqInput here.
            use_flat = state.obj.return_flat_raw_top_logprobs
            if use_flat and state.input_top_logprobs_scheduler_flat is not None:
                # The scheduler already assembled the flat arrays (sent once
                # at prefill completion); encode them directly.
                if state.input_top_logprobs_flat_fields is None:
                    val_arr, idx_arr, null_prefix = (
                        state.input_top_logprobs_scheduler_flat
                    )
                    state.input_top_logprobs_flat_fields = (
                        _build_flat_top_logprobs_fields_from_arrays(
                            "input",
                            val_arr,
                            idx_arr,
                            null_prefix,
                            return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                        )
                    )
                meta_info.update(state.input_top_logprobs_flat_fields)
            elif use_flat:
                # Flat replaces nested for the input side only.
                if state.input_top_logprobs_flat_num_rows != len(
                    state.input_top_logprobs_val
                ):
                    try:
                        state.input_top_logprobs_flat_fields = (
                            _build_flat_top_logprobs_fields(
                                "input",
                                state.input_top_logprobs_val,
                                state.input_top_logprobs_idx,
                                top_logprobs_num,
                                return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                            )
                        )
                    except ValueError as e:
                        # A raise here would disrupt unrelated requests in the
                        # shared batch-output loop; degrade to nested instead.
                        state.input_top_logprobs_flat_fields = None
                        logger.error(
                            "Falling back to nested input top logprobs for rid=%s: %s",
                            meta_info.get("id"),
                            e,
                        )
                    state.input_top_logprobs_flat_num_rows = len(
                        state.input_top_logprobs_val
                    )
                if state.input_top_logprobs_flat_fields is not None:
                    meta_info.update(state.input_top_logprobs_flat_fields)
                else:
                    use_flat = False
            if not use_flat:
                if len(state.input_top_logprobs_val) > len(state.input_top_logprobs):
                    state.input_top_logprobs.extend(
                        self.detokenize_top_logprobs_tokens(
                            state.input_top_logprobs_val[
                                len(state.input_top_logprobs) :
                            ],
                            state.input_top_logprobs_idx[
                                len(state.input_top_logprobs) :
                            ],
                            return_text_in_logprobs,
                        )
                    )
                meta_info["input_top_logprobs"] = state.input_top_logprobs
            if state.input_top_logprobs_weights is not None:
                if state.input_top_logprobs_weights_fields is None:
                    state.input_top_logprobs_weights_fields = (
                        _build_top_logprobs_weights_fields(
                            state.input_top_logprobs_weights,
                            len(state.input_top_logprobs_val),
                            flat=use_flat,
                            return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                        )
                    )
                meta_info.update(state.input_top_logprobs_weights_fields)
            if state.input_logprob_columns is not None:
                for name, values in state.input_logprob_columns.items():
                    if name not in state.customized_info_accumulated:
                        meta_info.setdefault(name, values)
            use_flat_output = state.obj.return_flat_raw_output_top_logprobs
            # Built once on the finished response; streaming is rejected and
            # only that response reaches a non-streaming client.
            if use_flat_output and finished:
                try:
                    meta_info.update(
                        _build_flat_top_logprobs_fields(
                            "output",
                            state.output_top_logprobs_val,
                            state.output_top_logprobs_idx,
                            top_logprobs_num,
                            return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                        )
                    )
                except ValueError as e:
                    use_flat_output = False
                    logger.error(
                        "Falling back to nested output top logprobs for rid=%s: %s",
                        meta_info.get("id"),
                        e,
                    )
            if not use_flat_output:
                if len(state.output_top_logprobs_val) > len(state.output_top_logprobs):
                    state.output_top_logprobs.extend(
                        self.detokenize_top_logprobs_tokens(
                            state.output_top_logprobs_val[
                                len(state.output_top_logprobs) :
                            ],
                            state.output_top_logprobs_idx[
                                len(state.output_top_logprobs) :
                            ],
                            return_text_in_logprobs,
                        )
                    )
                meta_info["output_top_logprobs"] = state.output_top_logprobs

        # 3. Handle token_ids_logprob
        if token_ids_logprob is not None:
            if len(state.input_token_ids_logprobs_val) > len(
                state.input_token_ids_logprobs
            ):
                state.input_token_ids_logprobs.extend(
                    self.detokenize_top_logprobs_tokens(
                        state.input_token_ids_logprobs_val[
                            len(state.input_token_ids_logprobs) :
                        ],
                        state.input_token_ids_logprobs_idx[
                            len(state.input_token_ids_logprobs) :
                        ],
                        return_text_in_logprobs,
                    )
                )
            if len(state.output_token_ids_logprobs_val) > len(
                state.output_token_ids_logprobs
            ):
                state.output_token_ids_logprobs.extend(
                    self.detokenize_top_logprobs_tokens(
                        state.output_token_ids_logprobs_val[
                            len(state.output_token_ids_logprobs) :
                        ],
                        state.output_token_ids_logprobs_idx[
                            len(state.output_token_ids_logprobs) :
                        ],
                        return_text_in_logprobs,
                    )
                )

            meta_info["input_token_ids_logprobs"] = state.input_token_ids_logprobs
            meta_info["output_token_ids_logprobs"] = state.output_token_ids_logprobs

    def convert_logprob_style(
        self,
        meta_info: dict,
        state: ReqState,
        top_logprobs_num: int,
        token_ids_logprob: List[int],
        return_text_in_logprobs: bool,
        recv_obj: BatchStrOutput,
        recv_obj_index: int,
        finished: bool,
    ):
        if (
            recv_obj.input_token_logprobs_val is not None
            and len(recv_obj.input_token_logprobs_val) > 0
            and recv_obj.input_token_logprobs_val[recv_obj_index] is not None
        ):
            state.input_token_logprobs_val.extend(
                recv_obj.input_token_logprobs_val[recv_obj_index]
            )
            state.input_token_logprobs_idx.extend(
                recv_obj.input_token_logprobs_idx[recv_obj_index]
            )
        if (
            recv_obj.output_token_logprobs_val is not None
            and recv_obj.output_token_logprobs_val[recv_obj_index] is not None
        ):
            state.output_token_logprobs_val.extend(
                recv_obj.output_token_logprobs_val[recv_obj_index]
            )
            state.output_token_logprobs_idx.extend(
                recv_obj.output_token_logprobs_idx[recv_obj_index]
            )

        if top_logprobs_num > 0:
            if (
                recv_obj.input_top_logprobs_val is not None
                and len(recv_obj.input_top_logprobs_val) > 0
            ):
                state.input_top_logprobs_val.extend(
                    recv_obj.input_top_logprobs_val[recv_obj_index]
                )
                state.input_top_logprobs_idx.extend(
                    recv_obj.input_top_logprobs_idx[recv_obj_index]
                )
            if (
                recv_obj.input_top_logprobs_val_flat is not None
                and recv_obj.input_top_logprobs_val_flat[recv_obj_index] is not None
            ):
                state.input_top_logprobs_scheduler_flat = (
                    recv_obj.input_top_logprobs_val_flat[recv_obj_index],
                    recv_obj.input_top_logprobs_idx_flat[recv_obj_index],
                    recv_obj.input_top_logprobs_flat_null_prefix[recv_obj_index],
                )
            if recv_obj.input_logprob_columns is not None:
                assert len(recv_obj.input_logprob_columns) == len(recv_obj.rids)
                columns = recv_obj.input_logprob_columns[recv_obj_index]
                if columns is not None:
                    state.input_logprob_columns = input_logprob_column_fields(columns)
            # An entry per request of the batch, None without weights.
            assert recv_obj.input_top_logprobs_weights is None or len(
                recv_obj.input_top_logprobs_weights
            ) == len(recv_obj.rids)
            if (
                recv_obj.input_top_logprobs_weights is not None
                and recv_obj.input_top_logprobs_weights[recv_obj_index] is not None
            ):
                state.input_top_logprobs_weights = recv_obj.input_top_logprobs_weights[
                    recv_obj_index
                ]
            if recv_obj.output_top_logprobs_val is not None:
                state.output_top_logprobs_val.extend(
                    recv_obj.output_top_logprobs_val[recv_obj_index]
                )
                state.output_top_logprobs_idx.extend(
                    recv_obj.output_top_logprobs_idx[recv_obj_index]
                )

        if token_ids_logprob is not None:
            if (
                recv_obj.input_token_ids_logprobs_val is not None
                and len(recv_obj.input_token_ids_logprobs_val) > 0
            ):
                state.input_token_ids_logprobs_val.extend(
                    recv_obj.input_token_ids_logprobs_val[recv_obj_index]
                )
                state.input_token_ids_logprobs_idx.extend(
                    recv_obj.input_token_ids_logprobs_idx[recv_obj_index]
                )
            if recv_obj.output_token_ids_logprobs_val is not None:
                state.output_token_ids_logprobs_val.extend(
                    recv_obj.output_token_ids_logprobs_val[recv_obj_index]
                )
                state.output_token_ids_logprobs_idx.extend(
                    recv_obj.output_token_ids_logprobs_idx[recv_obj_index]
                )

        self.add_logprob_to_meta_info(
            meta_info,
            state,
            state.obj.top_logprobs_num,
            _requested_token_ids(state.obj),
            return_text_in_logprobs,
            finished=finished,
        )

    def detokenize_logprob_tokens(
        self,
        token_logprobs_val: List[float],
        token_logprobs_idx: List[int],
        decode_to_text: bool,
    ):
        if not decode_to_text:
            return [
                (logprob, token_id, None)
                for logprob, token_id in zip(token_logprobs_val, token_logprobs_idx)
            ]
        else:
            assert self.tokenizer is not None
            # In transformers v5, batch_decode([1, 2, 3]) concatenates all tokens
            # into one string. Wrap each ID in its own list so they decode separately.
            token_texts = self.tokenizer.batch_decode(
                [[idx] for idx in token_logprobs_idx]
            )
            return list(zip(token_logprobs_val, token_logprobs_idx, token_texts))

    def detokenize_top_logprobs_tokens(
        self,
        token_logprobs_val: List[float],
        token_logprobs_idx: List[int],
        decode_to_text: bool,
    ):
        # TODO: The current implementation only batches the detokenization for top-k tokens per single position.
        # We should batch all top-k tokens in all positions.
        ret = []
        for i in range(len(token_logprobs_val)):
            if token_logprobs_val[i]:
                ret.append(
                    self.detokenize_logprob_tokens(
                        token_logprobs_val[i], token_logprobs_idx[i], decode_to_text
                    )
                )
            else:
                ret.append(None)
        return ret

    def _calculate_spec_decoding_metrics(
        self,
        meta_info: Dict[str, Any],
        recv_obj: Union[
            BatchStrOutput,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
        ],
        i: int,
        request_stats: RequestOutputStats,
    ) -> None:
        """Calculate speculative decoding metrics, such as acceptance rate and acceptance length metrics."""
        if not (
            hasattr(recv_obj, "spec_verify_ct")
            and recv_obj.spec_verify_ct is not None
            and len(recv_obj.spec_verify_ct) > i
            and hasattr(recv_obj, "spec_num_correct_drafts")
            and recv_obj.spec_num_correct_drafts is not None
            and len(recv_obj.spec_num_correct_drafts) > i
        ):
            return

        def row(name: str) -> Any:
            values = getattr(recv_obj, name, None)
            return values[i] if values is not None and len(values) > i else None

        populate_spec_info(
            meta_info,
            target_only_ct=request_stats.spec_target_only_ct,
            num_draft_tokens=get_spec().speculative_num_draft_tokens,
            completion_tokens=recv_obj.completion_tokens[i],
            verify_ct=recv_obj.spec_verify_ct[i],
            num_correct_drafts=recv_obj.spec_num_correct_drafts[i],
            num_cap_tokens=row("spec_num_cap_tokens"),
            num_block_accept_tokens=row("spec_num_block_accept_tokens"),
            correct_drafts_histogram=row("spec_correct_drafts_histogram"),
            cap_lens_histogram=row("spec_cap_lens_histogram"),
        )

    def _request_has_grammar(self, obj: GenerateReqInput) -> bool:
        return (
            obj.sampling_params.get("json_schema", None)
            or obj.sampling_params.get("regex", None)
            or obj.sampling_params.get("ebnf", None)
            or obj.sampling_params.get("structural_tag", None)
        )

    def collect_metrics(
        self,
        state: ReqState,
        recv_obj: BatchStrOutput,
        i: int,
        request_stats: RequestOutputStats,
    ):
        completion_tokens = (
            recv_obj.completion_tokens[i]
            if getattr(recv_obj, "completion_tokens", None)
            else 0
        )

        custom_labels = getattr(state.obj, "custom_labels", None)
        labels = dict(self.metrics_collector.labels)
        if custom_labels:
            labels.update(custom_labels)
        if self.enable_priority_scheduling:
            priority = getattr(state.obj, "priority", None)
            if priority is not None:
                labels["priority"] = str(priority)
        finish_type = (recv_obj.finished_reasons[i] or {}).get("type")
        if not state.ttft_observed:
            # PD prefill workers never observe TTFT, so they never reach ITL.
            if (
                finish_type != "abort"
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                state.ttft_observed = True
                state.last_completion_tokens = completion_tokens
                self.metrics_collector.observe_time_to_first_token(
                    labels,
                    state.time_stats.since_prefill_received
                    + state.time_stats.get_first_token_latency(),
                    stream=getattr(state.obj, "stream", False),
                )
        else:
            num_new_tokens = completion_tokens - state.last_completion_tokens
            self.metrics_collector.observe_inter_token_latency(
                labels,
                state.time_stats.get_interval(),
                num_new_tokens,
            )
            if num_new_tokens != 0:
                # On a decrease the collector drops the negative delta; restart
                # the baseline from the new count.
                state.time_stats.set_last_time()
                state.last_completion_tokens = completion_tokens

        if state.finished:
            spec_verify_ct = (
                recv_obj.spec_verify_ct[i]
                if hasattr(recv_obj, "spec_verify_ct")
                and recv_obj.spec_verify_ct
                and len(recv_obj.spec_verify_ct) > i
                else 0
            )

            # Aborts have a truncated decode period; PD prefill workers have none.
            finish_reason = recv_obj.finished_reasons[i] or {}
            time_per_output_token = (
                state.time_stats.get_time_per_output_token(completion_tokens)
                if self.disaggregation_mode != DisaggregationMode.PREFILL
                and finish_reason.get("type") in ("stop", "length")
                else None
            )

            self.metrics_collector.observe_one_finished_request(
                labels,
                request_stats.prompt_tokens,
                completion_tokens,
                request_stats.cached_tokens,
                state.time_stats.get_e2e_latency(),
                self._request_has_grammar(state.obj),
                request_stats.cached_tokens_details,
                spec_verify_ct=spec_verify_ct,
                is_streaming=getattr(state.obj, "stream", False),
                time_per_output_token=time_per_output_token,
            )

    def dump_requests(self, state: ReqState, out_dict: dict):
        if self.dump_requests_exclude_meta_keys and isinstance(
            out_dict.get("meta_info"), dict
        ):
            exclude = self.dump_requests_exclude_meta_keys
            if any(k in out_dict["meta_info"] for k in exclude):
                filtered_meta = {
                    k: v for k, v in out_dict["meta_info"].items() if k not in exclude
                }
                out_dict = {**out_dict, "meta_info": filtered_meta}

        self.dump_request_list.append(
            (
                state.obj,
                out_dict,
                convert_time_to_realtime(state.time_stats.created_time),
                convert_time_to_realtime(state.time_stats.finished_time),
            )
        )

        if len(self.dump_request_list) >= self.dump_requests_threshold:
            filename = os.path.join(
                self.dump_requests_folder,
                datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                + f"_{os.getpid()}_{time.monotonic_ns()}.pkl",
            )
            self._dump_data_to_file(
                data_list=self.dump_request_list,
                filename=filename,
                log_message=f"Dump {len(self.dump_request_list)} requests to {filename}",
            )
            self.dump_request_list = []

    def record_request_for_crash_dump(self, state: ReqState, out_dict: dict):
        current_time = real_time()
        record = (
            state.obj,
            out_dict,
            convert_time_to_realtime(state.time_stats.created_time),
            current_time,
        )
        # Keep the record pickled: bytes are not tracked by the cyclic GC. As live
        # objects, five minutes of finished requests under load are a large number
        # of tracked objects, and every gen2 collection walks them all, stalling
        # this event loop for the whole walk.
        try:
            blob = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            # The crash dump pickles the same tuple, so it could not hold this one.
            print_warning_once(
                "Leaving a finished request out of the crash dump history: "
                f"it does not pickle ({type(e).__name__})."
            )
            return
        self.crash_dump_request_list.append((current_time, blob))
        # Remove requests older than 5 minutes based on finish time
        while (
            self.crash_dump_request_list
            and current_time - self.crash_dump_request_list[0][0] >= 300
        ):
            self.crash_dump_request_list.popleft()

    def _dump_data_to_file(
        self, data_list: List[Tuple], filename: str, log_message: str
    ):
        logger.info(log_message)
        data = build_request_dump(
            data_list.copy(),
            self._server_args_for_dump(),
            self._dump_config_snapshot(),
        )
        # A future, not an asyncio task, so a shutdown that reads the dumps can
        # wait for the last write from any thread, inside an event loop or not.
        future = _DUMP_WRITER.submit(save_request_dump, filename, data)
        # Keyed by a per-batch number: unlike id(), it is never reused.
        seq = self.__dict__.get("dump_write_seq", 0)
        self.dump_write_seq = seq + 1
        self.__dict__.setdefault("dump_write_futures", {})[seq] = future
        self.__dict__.setdefault("dump_write_errors", {})
        future.add_done_callback(lambda f, seq=seq: self._on_dump_written(seq, f))

    def _on_dump_written(self, seq: int, future) -> None:
        error = future.exception()
        if error is not None:
            # Only a short message: the exception's traceback holds the whole batch.
            message = f"{type(error).__name__}: {error}"
            logger.error("Failed to write a request dump: %s", message)
            self.dump_write_errors[seq] = message
        # Recorded before the future is dropped, so a waiting shutdown always
        # sees a failed write in one of the two.
        self.dump_write_futures.pop(seq, None)

    def dump_requests_before_crash(
        self, hostname: str = os.getenv("HOSTNAME", socket.gethostname())
    ):
        should_dump_pyspy = envs.SGLANG_PYSPY_DUMP_BEFORE_CRASH.get()
        should_dump_cuda_coredump = (
            envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH.get() and current_platform.is_cuda()
        )
        should_dump_diagnostics = should_dump_pyspy or should_dump_cuda_coredump
        if not self.crash_dump_folder and not should_dump_diagnostics:
            return

        if self.crash_dump_performed:
            logger.info(
                "SIGTERM/SIGQUIT/Exception triggered, but crash dump already performed, skipping."
            )
            return
        else:
            self.crash_dump_performed = True

        # Dump requests info
        if self.crash_dump_folder:
            logger.error(f"Dumping requests before crash. {self.crash_dump_folder=}")

            # Add finished requests from crash_dump_request_list (kept pickled). GC is
            # paused while they are rebuilt: each record becomes several tracked
            # objects, and every full collection would walk all of them built so far.
            gc_enabled = gc.isenabled()
            gc.disable()
            try:
                data_to_dump = [
                    pickle.loads(blob) for _, blob in self.crash_dump_request_list
                ]
            finally:
                if gc_enabled:
                    gc.enable()

            # Add unfinished requests from rid_to_state
            unfinished_requests = []
            for rid, state in self.rid_to_state.items():
                if not state.finished and not state.prompt_released:
                    state.time_stats.set_finished_time()
                    unfinished_requests.append(
                        (
                            state.obj,
                            (
                                state.out_list[-1]
                                if state.out_list
                                else state.get_crash_dump_output()
                            ),
                            convert_time_to_realtime(state.time_stats.created_time),
                            convert_time_to_realtime(state.time_stats.finished_time),
                        )
                    )
            if unfinished_requests:
                data_to_dump.extend(unfinished_requests)

            if data_to_dump:
                filename = write_crash_dump(
                    self.crash_dump_folder,
                    hostname,
                    data_to_dump,
                    server_args=self._server_args_for_dump(),
                    resolved_config=self._dump_config_snapshot(),
                    watermark_config=self.server_args.watermark_config,
                )
                logger.error(
                    f"Dumped {len(self.crash_dump_request_list)} finished and {len(unfinished_requests)} unfinished requests before crash to {filename}"
                )

        # Dump pyspy and cuda coredump
        if should_dump_diagnostics:
            logger.info(
                "Sleeping 5 seconds before crash diagnostics to let GPU activity settle."
            )
            time.sleep(5)

            scheduler_procs = collect_scheduler_processes()
            if scheduler_procs:
                if should_dump_pyspy:
                    pyspy_dump_schedulers(scheduler_only=True)

                if should_dump_cuda_coredump:
                    trigger_cuda_user_coredump(scheduler_only=True)
                    cuda_coredump_wait_secs = (
                        envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS.get()
                    )
                    if cuda_coredump_wait_secs > 0:
                        logger.info(
                            "Waiting %.1f seconds for CUDA coredumps before exiting.",
                            cuda_coredump_wait_secs,
                        )
                        time.sleep(cuda_coredump_wait_secs)
            else:
                logger.error(
                    "No live scheduler processes found; skipping py-spy and CUDA coredump."
                )

    async def sigterm_watchdog(self):
        while not self.gracefully_exit:
            await asyncio.sleep(5)

        # Drain requests
        forced = False
        while True:
            remain_num_req = len(self.rid_to_state)
            remaining_rids = list(self.rid_to_state.keys())

            if self.server_status == ServerStatus.UnHealthy:
                # if health check failed, we should exit immediately
                logger.error(
                    "Signal SIGTERM received while health check failed. Force exiting."
                )
                self.dump_requests_before_crash()
                self.force_exit_handler()
                forced = True
                break

            elif envs.SGLANG_FORCE_SHUTDOWN.get():
                # if force shutdown flag set, exit immediately
                logger.error(
                    "Signal SIGTERM received while force shutdown flag set. Force exiting."
                )
                self.force_exit_handler()
                forced = True
                break

            logger.info(
                f"Gracefully exiting... Remaining number of requests {remain_num_req}. Remaining requests {remaining_rids=}."
            )
            if remain_num_req > 0:
                await asyncio.sleep(5)
            else:
                break

        if get_spec().speculative_token_map_record and not forced:
            await asyncio.to_thread(self.finish_token_map_record)

        # Stop the watchdog: child exits are expected during shutdown, not crashes.
        if self._subprocess_watchdog is not None:
            self._subprocess_watchdog.stop()
        if self._subprocess_watchdog is not None or self.tokenizer_ipc_name is None:
            # Ask schedulers to release resources in userspace and exit (see
            # ShutdownReq), then wait for them before hard-killing the rest.
            self._dispatch_to_scheduler(ShutdownReq())
            wait_for_schedulers_to_exit()
        else:
            logger.info(
                "Drained. The process that launched the schedulers shuts them down."
            )
        kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)
        if self._server_stop_hook is not None and not forced:
            # sys.exit() here raises SystemExit into the loop and kills it,
            # so the ASGI server never runs its lifespan shutdown.
            # The loop outlives this coroutine now, so drop our own tasks first;
            # a pending handle_loop would be reported as destroyed-while-pending.
            current = asyncio.current_task()
            for task in self.asyncio_tasks:
                if task is not current:
                    task.cancel()
            self._server_stop_hook()
            return
        sys.exit(0)

    def force_exit_handler(self):
        """Put some custom force exit logic here."""
        pass

    def _handle_abort_req(self, recv_obj: AbortReq):
        if is_health_check_generate_req(recv_obj):
            return
        # Two scheduler messages can race in handle_loop for the same rid: a
        # batch output that finishes it normally (deletes rid_to_state[rid])
        # and this abort echo. If the finish wins, the rid is already gone and
        # there is nothing left to abort. Common under mass client
        # disconnects, amplified by prefix / abort_all fan-out.
        state = self.rid_to_state.get(recv_obj.rid)
        if state is None:
            logger.info(
                "Abort request for rid=%s not found in rid_to_state; "
                "likely already finished/removed.",
                recv_obj.rid,
            )
            return
        state.finished = True
        state.time_stats.set_finished_time()

        abort_message = recv_obj.abort_message or "Abort in waiting queue"
        finish_reason = {
            "type": "abort",
            "message": abort_message,
        }
        if recv_obj.finished_reason:
            finish_reason = recv_obj.finished_reason
        meta_info = {
            "id": recv_obj.rid,
            "finish_reason": finish_reason,
            "weight_version": self.config_value("weight_version"),
            "e2e_latency": state.time_stats.get_e2e_latency(),
        }
        is_generate = isinstance(state.obj, GenerateReqInput)
        is_stream = is_generate and state.obj.stream
        # The scheduler echoes an abort only for a request that holds no KV
        # (queued, retracted or mid-chunk), so the routed experts of the tokens
        # it produced are gone. A non-streaming reply then carries no output
        # tokens rather than tokens without routed-experts rows.
        drop_output = is_generate and not is_stream and state.obj.return_routed_experts
        if recv_obj.weight_versions is not None:
            add_weight_versions_to_meta_info(
                meta_info,
                recv_obj.weight_versions,
                num_output_tokens=(0 if drop_output else len(state.output_ids)),
            )
        if prefill_spans := recv_obj.prefill_weight_versions:
            meta_info["prefill_weight_versions"] = weight_version_spans_to_json(
                prefill_spans
            )
        if getattr(state.obj, "return_logprob", False):
            self.add_logprob_to_meta_info(
                meta_info,
                state,
                state.obj.top_logprobs_num,
                _requested_token_ids(state.obj),
                state.obj.return_text_in_logprobs
                and not get_serving().skip_tokenizer_init,
                finished=True,
            )
        if is_generate and state.obj.return_sampling_mask:
            _add_sampling_mask_to_meta_info(meta_info, state, None, finished=True)

        output_ids = state.output_ids
        text = state.get_text()
        if drop_output:
            output_ids, text = [], ""
            meta_info["routed_experts"] = ""
            for key in _INCREMENTAL_STREAMING_META_INFO_KEYS:
                if key in meta_info:
                    meta_info[key] = []
            if "output_token_logprobs_length" in meta_info:
                meta_info["output_token_logprobs_length"] = 0
            if "output_top_logprobs_shape" in meta_info:
                meta_info.update(
                    _build_flat_top_logprobs_fields(
                        "output",
                        [],
                        [],
                        state.obj.top_logprobs_num,
                        return_b64=state.obj.return_flat_raw_top_logprobs_b64,
                    )
                )
            if "output_token_sampling_mask_length" in meta_info:
                if state.obj.return_flat_raw_sampling_mask:
                    meta_info.update(
                        _build_flat_sampling_mask_fields(
                            [], return_b64=state.obj.return_flat_raw_sampling_mask_b64
                        )
                    )
                else:
                    meta_info["output_token_sampling_mask_length"] = 0
        meta_info["completion_tokens"] = len(output_ids)
        if is_stream and self.incremental_streaming_output:
            output_ids = [output_ids[-1]] if len(output_ids) > 0 else []
        out = {
            "text": text,
            "output_ids": output_ids,
            "meta_info": meta_info,
        }
        if state.prompt_token_ids is not None:
            out["prompt_token_ids"] = state.prompt_token_ids
        del self.rid_to_state[recv_obj.rid]
        state.release_mm_shm_leases()

        self._release_lora_once(state)
        state.release_shm_feature_lease()
        self._notify_dispatch_waiters(recv_obj.rid)

        state.out_list.append(out)
        state.event.set()

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        self._dispatch_to_scheduler(ranks)

    def forward_elastic_scale_update(self, msg: ElasticScaleUpdateReq):
        if not msg.success:
            self.elastic_pending_ep_size = None
            self._clear_staged_scale()
            self.elastic_scale_phase = "failed"
            self.elastic_last_error = msg.error
            self.elastic_retired_ranks = []
            old_worker_count = self.elastic_worker_count
            # Retirees may exit before a shrink fails; never fan out to departed ranks.
            if msg.effective_ep_size and msg.effective_ep_size != self._elastic_ep_size:
                logger.warning(
                    "[Elastic EP] scale failed after ranks departed; narrowing "
                    "control fan-out %d -> %d",
                    self._elastic_ep_size,
                    msg.effective_ep_size,
                )
                self.elastic_worker_count = physical_ep_size_to_dp_size(
                    msg.effective_ep_size, self.attn_replica_size
                )
                self.update_control_communicator_fan_out(self.elastic_worker_count)
            # The DPC still holds the retiring slots out of routing; release them.
            if self.elastic_worker_count < old_worker_count:
                # Ranks left before the failure: retire their slots instead.
                self._dispatch_to_scheduler(
                    ElasticScaleUpdateReq(
                        success=False,
                        effective_ep_size=msg.effective_ep_size,
                        slot_offset=self.elastic_worker_count,
                        slot_count=old_worker_count - self.elastic_worker_count,
                        direction="shrink",
                        error=msg.error,
                    )
                )
            else:
                self._clear_elastic_draining()
            self._open_elastic_shrink_gate()
            return

        self._dispatch_to_scheduler(msg)
        self.elastic_worker_count = physical_ep_size_to_dp_size(
            msg.effective_ep_size, self.attn_replica_size
        )
        if self.elastic_pending_stages:
            # Intermediate stage: keep pending_ep_size and the shrink gate as they are.
            self.update_control_communicator_fan_out(self.elastic_worker_count)
            self.elastic_scale_phase = "staged_grow"
            task = asyncio.create_task(
                self._drive_next_elastic_stage(self.elastic_pending_stages.pop(0))
            )
            self._elastic_stage_tasks.add(task)
            task.add_done_callback(self._elastic_stage_tasks.discard)
            return
        self.elastic_pending_ep_size = None
        # Direction from the caller's request: a partial regrow's last stage shrinks.
        shrank = (
            msg.effective_ep_size < self.elastic_staged_from
            if self.elastic_staged_from is not None
            else msg.direction == "shrink"
        )
        self._clear_staged_scale()
        self.elastic_scale_phase = "serving_shrunk" if shrank else "serving_expanded"
        self.elastic_last_error = None
        # Published only post-commit: until then these ranks are load-bearing.
        self.elastic_retired_ranks = (
            list(range(msg.slot_offset, msg.slot_offset + msg.slot_count))
            if msg.direction == "shrink"
            else []
        )
        self.update_control_communicator_fan_out(self.elastic_worker_count)
        self._open_elastic_shrink_gate()

    @property
    def _elastic_ep_size(self) -> int:
        """Physical EP width; elastic_worker_count counts attention replicas."""
        return self.elastic_worker_count * self.attn_replica_size

    def get_elastic_ep_state(self):
        # A grow clears pending_ep_size at commit but stays warming_up until served.
        settled = (
            self.elastic_pending_ep_size is None
            and self.elastic_scale_phase != "warming_up"
        )
        return {
            "is_scaling_elastic_ep": not settled,
            "effective_ep_size": self._elastic_ep_size,
            "pending_ep_size": self.elastic_pending_ep_size,
            "scale_phase": self.elastic_scale_phase,
            "last_error": self.elastic_last_error,
            "operation_id": self.elastic_operation_id,
            "retired_ranks": list(self.elastic_retired_ranks),
            # Safe only once the survivors committed; empty mid-scale.
            "safe_to_terminate_ranks": (
                list(self.elastic_retired_ranks)
                if settled and self.elastic_scale_phase == "serving_shrunk"
                else []
            ),
        }

    def _elastic_launch_ep(self) -> int:
        return get_parallel().elastic_ep_initial_size or get_parallel().tp_size

    def _stage_through(self, obj: ScaleElasticEPReqInput, width: int):
        """Redirect this request through ``width``, leaving the target for stage two."""
        self.elastic_staged_from = self._elastic_ep_size
        self.elastic_pending_stages = [self.elastic_pending_ep_size]
        return ScaleElasticEPReqInput(new_ep_size=width, operation_id=obj.operation_id)

    def _clear_staged_scale(self) -> None:
        """Drop staging state as one unit -- a stale origin width mislabels a phase."""
        self.elastic_pending_stages = []
        self.elastic_staged_from = None

    async def scale_elastic_ep(
        self, obj: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Send a scale request to every DP scheduler."""
        async with self._elastic_scale_lock:
            return await self._scale_elastic_ep_locked(obj)

    async def _drive_next_elastic_stage(self, target: int) -> None:
        """Send the next stage of a staged grow, retrying while schedulers warm up.

        Failure must clear the pending size, or the duplicate guard blocks later scales.
        """
        obj = ScaleElasticEPReqInput(
            new_ep_size=target, operation_id=self.elastic_operation_id
        )
        deadline = time.monotonic() + get_exec().moe.elastic_ep_scale_timeout
        # By target, not intent: a partial regrow's stage 2 shrinks and needs the gate.
        is_shrink = target < self._elastic_ep_size
        try:
            if is_shrink:
                self._close_elastic_shrink_gate(
                    range(target // self.attn_replica_size, self.elastic_worker_count)
                )
            while True:
                # A landed stage answers "noop": arrival, not failure, and it can
                # land mid-send. Equality, not >=: stage 2 can sit below stage 1.
                if self._elastic_ep_size == target:
                    return
                responses = await self.scale_elastic_ep_communicator(obj)
                if all(r.success for r in responses):
                    return  # under way; the completion message reports the outcome
                stale = next(r for r in responses if not r.success)
                if stale.old_ep_size == target:
                    return
                if (
                    stale.scale_phase != "warming_up" and stale.pending_ep_size is None
                ) or time.monotonic() >= deadline:
                    raise RuntimeError(stale.message)
                await asyncio.sleep(_ELASTIC_STAGE_RETRY_S)
        except BaseException as exc:
            self._clear_staged_scale()
            self.elastic_pending_ep_size = None
            self.elastic_scale_phase = "failed"
            self.elastic_last_error = (
                f"staged grow to {target} did not start: {type(exc).__name__}: {exc}"
            )
            logger.error("[Elastic EP] %s", self.elastic_last_error)
            self._open_elastic_shrink_gate()
            if is_shrink:
                self._clear_elastic_draining()
            if not isinstance(exc, Exception):
                raise

    async def _scale_elastic_ep_locked(
        self, obj: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        if self.elastic_pending_ep_size is not None:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "A previous scale operation has not completed yet. Wait until "
                    "all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=self._elastic_ep_size,
                new_ep_size=obj.new_ep_size,
                pending_ep_size=self.elastic_pending_ep_size,
                scale_phase=self.elastic_scale_phase,
            )
        self.auto_create_handle_loop()

        # Close the shrink gate and publish pending; reopened on completion/failure.
        target = obj.new_ep_size
        is_shrink = target < self._elastic_ep_size
        # A refusal restores all three: safe_to_terminate_ranks is read off them.
        prev_operation_id = self.elastic_operation_id
        prev_retired_ranks = list(self.elastic_retired_ranks)
        prev_scale_phase = self.elastic_scale_phase

        def restore_previous(phase: str, pending_ep_size: Optional[int]) -> None:
            self.elastic_scale_phase = phase
            self.elastic_pending_ep_size = pending_ep_size
            self._clear_staged_scale()
            self.elastic_operation_id = prev_operation_id
            self.elastic_retired_ranks = prev_retired_ranks
            if is_shrink:
                self._open_elastic_shrink_gate()
                self._clear_elastic_draining()

        self.elastic_pending_ep_size = target
        self.elastic_scale_phase = "waiting_for_cohort"
        self.elastic_operation_id = obj.operation_id
        self.elastic_retired_ranks = []
        if is_shrink:
            self._close_elastic_shrink_gate(
                range(target // self.attn_replica_size, self.elastic_worker_count)
            )

        # pending_ep_size stays on the caller's target; only the wire request narrows.
        stages = elastic_stage_plan(
            self._elastic_ep_size, self._elastic_launch_ep(), target
        )
        if len(stages) > 1:
            obj = self._stage_through(obj, stages[0])

        try:
            responses = await self.scale_elastic_ep_communicator(obj)
            # Wait here, not in scheduler loops, for the joiner to announce its width;
            # resends are clean because schedulers validate first.
            deadline = time.monotonic() + _JOINER_ANNOUNCE_WAIT_S
            requested = obj.new_ep_size
            while (rejects := [r for r in responses if not r.success]) and all(
                r.retry_when_joiner_announces for r in rejects
            ):
                if time.monotonic() >= deadline:
                    # Nothing announced in time; the rejects below carry the reason.
                    break
                await asyncio.sleep(_JOINER_ANNOUNCE_POLL_S)
                responses = await self.scale_elastic_ep_communicator(obj)
            else:
                # A wider joiner needs the grow to land at its width first.
                required = max((r.required_ep_size or 0 for r in rejects), default=0)
                if required > obj.new_ep_size:
                    obj = self._stage_through(obj, required)
            if obj.new_ep_size != requested:
                logger.info(
                    "[Elastic EP][scale] grow to %d staged through %d to serve the "
                    "joiner waiting below the launch width",
                    requested,
                    obj.new_ep_size,
                )
                responses = await self.scale_elastic_ep_communicator(obj)
        # BaseException: a client disconnect cancels us, and the gate must still reopen.
        except BaseException:
            restore_previous("failed", None)
            raise

        for res in responses:
            if not res.success:
                restore_previous(prev_scale_phase, res.pending_ep_size)
                self.elastic_last_error = res.message
                return res
        self.elastic_scale_phase = responses[0].scale_phase
        self.elastic_last_error = None
        if not self.elastic_pending_stages:
            self.elastic_pending_ep_size = responses[0].pending_ep_size
            return responses[0]
        # Keep pending_ep_size at the caller's target: a stage width would read as done.
        final = self.elastic_pending_ep_size
        return ScaleElasticEPReqOutput(
            success=True,
            message=(
                f"Scaling initiated from {responses[0].old_ep_size} to {final} via "
                f"{[responses[0].new_ep_size] + self.elastic_pending_stages}; "
                "poll /is_scaling_elastic_ep for completion"
            ),
            old_ep_size=responses[0].old_ep_size,
            new_ep_size=final,
            pending_ep_size=final,
            scale_phase=responses[0].scale_phase,
        )

    def _handle_open_session_req_output(self, recv_obj):
        future = self.session_futures.get(recv_obj.session_id)
        if future is None:
            logger.warning(
                "Open session response arrived after waiter cleanup: %s",
                recv_obj.session_id,
            )
            return
        if not future.done():
            future.set_result(recv_obj.session_id if recv_obj.success else None)

    def _handle_update_weights_from_disk_req_output(self, recv_obj):
        if self.model_update_expected_workers == 1:
            self.model_update_result.set_result(recv_obj)
        else:
            self.model_update_tmp.append(recv_obj)
            if len(self.model_update_tmp) == self.model_update_expected_workers:
                self.model_update_result.set_result(self.model_update_tmp)

    async def _validate_and_resolve_lora(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> None:
        if not obj.lora_path:
            return

        if not self.enable_lora:
            first_adapter = (
                obj.lora_path
                if isinstance(obj.lora_path, str)
                else next((a for a in obj.lora_path if a), None)
            )

            raise ValueError(
                f"LoRA adapter '{first_adapter}' was requested, but LoRA is not enabled. "
                "Please launch the server with --enable-lora flag and preload adapters "
                "using --lora-paths or /load_lora_adapter endpoint."
            )

        await self._resolve_lora_path(obj)

    async def _resolve_lora_path(self, obj: Union[GenerateReqInput, EmbeddingReqInput]):
        if isinstance(obj.lora_path, str):
            unique_lora_paths = set([obj.lora_path])
        else:
            unique_lora_paths = set(obj.lora_path)

        if (
            get_lora().max_host_loras is not None
            and len(unique_lora_paths) > get_lora().max_host_loras
        ):
            raise ValueError(
                f"Received request with {len(unique_lora_paths)} unique loras requested "
                f"but --max-host-loras is {get_lora().max_host_loras}"
            )

        # Reload all existing LoRA adapters that have been dynamically unloaded
        unregistered_loras = await self.lora_registry.get_unregistered_loras(
            unique_lora_paths
        )
        for lora_path in unregistered_loras:
            if lora_path is None:
                continue

            if lora_path not in self.lora_ref_cache:
                raise ValueError(
                    f"Got LoRA adapter that has never been loaded: {lora_path}\n"
                    f"All loaded adapters: {self.lora_ref_cache.keys()}."
                )

            new_lora_ref = self.lora_ref_cache[lora_path]
            if new_lora_ref.lora_path == TENSOR_LORA_PATH:
                raise ValueError(
                    f"LoRA adapter {lora_path} was loaded from tensors and is no "
                    "longer loaded; load it from tensors again before using it."
                )
            logger.info(f"Reloading evicted adapter: {lora_path}")
            load_result = await self.load_lora_adapter(
                LoadLoRAAdapterReqInput(
                    lora_name=new_lora_ref.lora_name,
                    lora_path=new_lora_ref.lora_path,
                    pinned=new_lora_ref.pinned,
                )
            )
            if (
                not load_result.success
                and "already loaded" not in load_result.error_message
            ):
                raise ValueError(
                    f"Failed to implicitly load LoRA adapter {lora_path}: {load_result.error_message}"
                )

        # Look up the LoRA ID from the registry and start tracking ongoing LoRA requests.
        obj.lora_id = await self.lora_registry.acquire(obj.lora_path)
        # Propagate lora_id to any sub-objects already cached by __getitem__.
        for i, sub_obj in obj.__dict__.get("_sub_obj_cache", {}).items():
            sub_obj.lora_id = (
                obj.lora_id[i] if isinstance(obj.lora_id, list) else obj.lora_id
            )

    def _init_req_state(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
    ):
        created_time = obj.received_time
        received_ts = (
            prefill_received_ts(request.headers)
            if request is not None and envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get()
            else None
        )

        external_trace_header = None
        if self.enable_trace:
            if obj.external_trace_header:
                # When the request comes from the rust grpc server or Engine there isn't a
                # real request object but we still need to propagate the trace context from
                # the trace context that is explicitly passed in
                external_trace_header = obj.external_trace_header
            elif request:
                external_trace_header = extract_trace_headers(request.headers)
                obj.external_trace_header = external_trace_header

        # Normalize single/batch into a uniform list of (rid, sub_obj, bootstrap_room)
        if not hasattr(obj, "is_single") or obj.is_single:
            items = [(obj.rid, obj, getattr(obj, "bootstrap_room", None))]
        else:
            items = [
                (
                    obj.rid[i],
                    obj[i],
                    (
                        obj.bootstrap_room[i]
                        if hasattr(obj, "bootstrap_room") and obj.bootstrap_room
                        else None
                    ),
                )
                for i in range(len(obj.rid))
            ]

        rids = set()
        for rid, _, _ in items:
            if rid in self.rid_to_state or rid in rids:
                raise ValueError(f"Duplicate request ID detected: {rid}")
            rids.add(rid)

        new_states = {}
        for rid, sub_obj, bootstrap_room in items:
            time_stats = APIServerReqTimeStats(disagg_mode=self.disaggregation_mode)
            state = ReqState([], False, asyncio.Event(), sub_obj, time_stats)
            if (
                isinstance(obj, GenerateReqInput)
                and self.enable_cancel_retirement_receipts
                and getattr(obj, "is_single", False)
                and obj.parallel_sample_num == 1
            ):
                state.request_instance_id = uuid4().hex
            if self.enable_trace:
                time_stats.init_trace_ctx(rid, bootstrap_room, external_trace_header)
            time_stats.set_created_time(created_time)
            if received_ts is not None:
                # Never negative: a prefill clock ahead of this one must not make
                # the TTFT shorter than this server's own.
                time_stats.since_prefill_received = max(
                    0.0, convert_time_to_realtime(time_stats.created_time) - received_ts
                )
            new_states[rid] = state

        self.rid_to_state.update(new_states)

    def _release_req_states_on_failure(self, request_states: Dict[str, ReqState]):
        """Release rid_to_state entries created for a failed handler.

        Undelivered states are removed locally. Dispatched requests are aborted
        and retained until the scheduler response removes them.
        """
        for rid, state in request_states.items():
            current_state = self.rid_to_state.get(rid)
            if current_state is not None:
                # A completed request's rid may already belong to a newer request.
                if current_state is not state:
                    continue
                if state.dispatched:
                    try:
                        self.abort_request(rid, exact_match=True)
                    except Exception:
                        logger.exception(
                            "Failed to abort request %s during cleanup", rid
                        )
                else:
                    del self.rid_to_state[rid]
                    if isinstance(state, ReqState):
                        state.release_mm_shm_leases()
                    self._release_lora_once(state)
                    state.release_shm_feature_lease()
            dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
            if dispatch_ready is not None:
                dispatch_ready.set()
            self._notify_dispatch_waiters(rid)

    def _forward_encoder_dispatch_error(self, error: EncoderDispatchErrorReq) -> None:
        if error.rid in self.rid_to_state:
            self._dispatch_to_scheduler(error)

    def _schedule_encoder_dispatch_error(self, error: EncoderDispatchErrorReq) -> None:
        self.event_loop.call_soon_threadsafe(
            self._forward_encoder_dispatch_error, error
        )

    def _should_dispatch_to_encoder(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ) -> bool:
        if obj.batch_size > 1:
            logger.warning(
                "Batch request (batch_size=%d) is not supported in EPD disaggregation mode; skipping encoder dispatch.",
                obj.batch_size,
            )
            return False
        if not isinstance(obj, GenerateReqInput) or not obj.contains_mm_input():
            return False

        # Count image / video / audio items for dispatch threshold
        def _count_mm_items(data):
            return (
                len(data) if isinstance(data, list) else (1 if data is not None else 0)
            )

        total_mm_items = (
            _count_mm_items(getattr(obj, "image_data", None))
            + _count_mm_items(getattr(obj, "video_data", None))
            + _count_mm_items(getattr(obj, "audio_data", None))
        )
        return total_mm_items >= envs.SGLANG_ENCODER_DISPATCH_MIN_ITEMS.get()

    def _handle_epd_disaggregation_encode_request(
        self, obj: Union[GenerateReqInput, EmbeddingReqInput]
    ):
        """Handle EPD-disaggregation mode encoding request."""
        if isinstance(obj, GenerateReqInput) and obj.contains_mm_input():
            # dispatch to encoder by default
            should_dispatch = True
            if get_disagg().enable_adaptive_dispatch_to_encoder:
                should_dispatch = self._should_dispatch_to_encoder(obj)

            # Set need_wait_for_mm_inputs flag based on whether we dispatch to encoder
            # This flag will be used in _tokenize_one_request to determine processing path
            if should_dispatch:
                obj.need_wait_for_mm_inputs = True
                if get_disagg().encoder_transfer_backend in [
                    "zmq_to_scheduler",
                    "mooncake",
                ]:
                    time_stats_json = None
                    if self.enable_trace:
                        state = self.rid_to_state.get(obj.rid)
                        if state is not None:
                            time_stats_json = state.time_stats.encode_json()

                    dispatch_ready = self.mm_receiver.send_encode_request(
                        obj,
                        time_stats_json=time_stats_json,
                        on_dispatch_error=self._schedule_encoder_dispatch_error,
                    )
                    if dispatch_ready is not None:
                        self.encoder_dispatch_ready[obj.rid] = dispatch_ready
            else:
                obj.need_wait_for_mm_inputs = False

    def convert_to_span_attrs(
        self,
        state: ReqState,
        recv_obj: Union[
            BatchStrOutput,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
        ],
        i: int,
        request_stats: RequestOutputStats,
    ) -> Dict[str, Any]:
        """Convert attributes to span attributes."""
        span_attrs = {}

        if not self.enable_trace:
            return span_attrs

        span_attrs[SpanAttributes.GEN_AI_PROVIDER_NAME] = "sglang"

        # Token usage attributes, under the current names and the deprecated ones
        if not isinstance(recv_obj, BatchEmbeddingOutput):
            completion_tokens = recv_obj.completion_tokens[i]
            span_attrs[SpanAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] = completion_tokens
            span_attrs[SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS] = (
                completion_tokens
            )
        span_attrs[SpanAttributes.GEN_AI_USAGE_INPUT_TOKENS] = (
            request_stats.prompt_tokens
        )
        span_attrs[SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS] = (
            request_stats.prompt_tokens
        )
        span_attrs[SpanAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = (
            request_stats.cached_tokens
        )
        span_attrs[SpanAttributes.GEN_AI_USAGE_CACHED_TOKENS] = (
            request_stats.cached_tokens
        )

        # Request identifiers
        span_attrs[SpanAttributes.GEN_AI_REQUEST_ID] = (
            str(state.obj.rid) if state.obj.rid else None
        )

        # Sampling parameters
        sampling_params = state.obj.sampling_params or {}

        if max_new_tokens := sampling_params.get("max_new_tokens"):
            span_attrs[SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS] = max_new_tokens

        if top_p := sampling_params.get("top_p"):
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TOP_P] = top_p

        if temperature := sampling_params.get("temperature"):
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TEMPERATURE] = temperature

        if top_k := sampling_params.get("top_k"):
            span_attrs[SpanAttributes.GEN_AI_REQUEST_TOP_K] = top_k

        if n := sampling_params.get("n"):
            span_attrs[SpanAttributes.GEN_AI_REQUEST_N] = n

        # Response attributes
        span_attrs[SpanAttributes.GEN_AI_RESPONSE_MODEL] = self.served_model_name

        finish_reason = (
            recv_obj.finished_reasons[i].get("type")
            if recv_obj.finished_reasons[i]
            else None
        )
        if finish_reason:
            span_attrs[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS] = json.dumps(
                [finish_reason]
            )

        # Latency attributes are added by set_finished_time(), which stamps
        # finished_time before deriving them.

        return span_attrs

    def _set_default_priority(self, obj: Union[GenerateReqInput, EmbeddingReqInput]):
        """Set the default priority and validate the signed 64-bit range."""
        if (
            self.enable_priority_scheduling
            and obj.priority is None
            and self.default_priority_value is not None
        ):
            obj.priority = self.default_priority_value
        if obj.priority is not None and not -(1 << 63) <= obj.priority < (1 << 63):
            raise ValueError(
                "priority must be a signed 64-bit integer "
                "between -9223372036854775808 and 9223372036854775807"
            )


class ServerStatus(Enum):
    Up = "Up"
    Starting = "Starting"
    UnHealthy = "UnHealthy"


async def print_exception_wrapper(func):
    """
    Sometimes an asyncio function does not print exception.
    We do another wrapper to handle the exception.
    """
    try:
        await func()
    except Exception:
        logger.error(f"TokenizerManager hit an exception: {traceback.format_exc()}")
        if hasattr(func, "__self__") and isinstance(func.__self__, TokenizerManager):
            func.__self__.dump_requests_before_crash()
        kill_process_tree(os.getpid(), include_parent=True)
        sys.exit(1)


def get_processor_wrapper():
    return get_processor(
        get_serving().tokenizer_path,
        tokenizer_mode=get_serving().tokenizer_mode,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_model().revision,
        image_processor_backend=get_mm().image_processor_backend,
        tokenizer_backend=get_serving().tokenizer_backend,
        model_name=get_model().model_path,
    )


class SignalHandler:
    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager

    def sigterm_handler(self, signum=None, frame=None):
        logger.warning(
            f"SIGTERM received. {signum=} {frame=}. Draining requests and shutting down..."
        )
        self.tokenizer_manager.gracefully_exit = True

    def running_phase_sigquit_handler(self, signum=None, frame=None):
        logger.error(
            f"SIGQUIT received. {signum=}, {frame=}. It usually means one child failed."
        )
        # Stop subprocess watchdog before killing processes to prevent false-positive
        # crash detection during normal shutdown
        if self.tokenizer_manager._subprocess_watchdog is not None:
            self.tokenizer_manager._subprocess_watchdog.stop()
        self.tokenizer_manager.dump_requests_before_crash()
        kill_process_tree(os.getpid())


# Note: request abort handling logic
# We should handle all of the following cases correctly.
#
# | entrypoint | is_streaming | status          | abort engine    | cancel asyncio task   | rid_to_state                |
# | ---------- | ------------ | --------------- | --------------- | --------------------- | --------------------------- |
# | http       | yes          | validation      | background task | fast api              | del in _handle_abort_req    |
# | http       | yes          | waiting queue   | background task | fast api              | del in _handle_abort_req    |
# | http       | yes          | running         | background task | fast api              | del in _handle_batch_output |
# | http       | no           | validation      | http exception  | http exception        | del in _handle_abort_req    |
# | http       | no           | waiting queue   | type 1          | type 1 exception      | del in _handle_abort_req    |
# | http       | no           | running         | type 3          | type 3 exception      | del in _handle_batch_output |
#


def get_tokenizer_worker_class(server_args: ServerArgs) -> Type[TokenizerManager]:
    worker_class = server_args.get_tokenizer_worker_class()
    if not isinstance(worker_class, type) or not issubclass(
        worker_class, TokenizerManager
    ):
        raise TypeError(
            "ServerArgs.get_tokenizer_worker_class() must return a TokenizerManager "
            f"subclass, got {worker_class!r}"
        )

    return worker_class


def stamp_http_worker_ipc(obj: Any, ipc_name: str) -> None:
    if isinstance(obj, BaseReq):
        obj.http_worker_ipc = ipc_name
    elif isinstance(
        obj, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
    ):
        for req in obj:
            req.http_worker_ipc = ipc_name
    elif isinstance(obj, BaseBatchReq):
        obj.http_worker_ipcs = [ipc_name] * len(obj.rids)
