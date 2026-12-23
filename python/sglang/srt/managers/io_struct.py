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
"""
The definition of objects transferred between different
processes (TokenizerManager, DetokenizerManager, Scheduler).

Keep this file focused on IPC struct definitions so it stays concise. Put
normalizers, helper utilities, and future non-struct logic in the owning module
instead, such as sglang.srt.utils.common.
"""

from __future__ import annotations

import copy
import logging
import pickle
import uuid
from array import array
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from pydantic import Discriminator, PlainValidator, StrictInt, Tag

from sglang.srt.beam_search.types import BeamSearchSequence
from sglang.srt.environ import envs
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.kv_hints import KvHintsEnvelope, decode_kv_hints_envelope
from sglang.srt.managers.req_types import (
    InitialReasoningStateType,
    MultimodalProcessorOutput,
    ReturnHiddenStatesMode,
    SamplingLogprobsMode,
    get_return_hidden_states_mode,
)
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.mm_utils import batch_single_media_input, has_valid_data
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    DPControllerReqTimeStats,
    SchedulerOutputTimeStats,
)
from sglang.srt.runtime_context import uses_multimodal_ipc
from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.sampling.sampling_params import SamplingParams, validate_n
from sglang.srt.utils.field_validators import (
    input_embeds_union_tag,
    validate_optional_list_i64_1d_2d,
)
from sglang.srt.utils.media_wire import (
    MediaDecoder,
)
from sglang.srt.utils.media_wire import _decoder as _media_wire_decoder
from sglang.srt.utils.media_wire import _encoder as _media_wire_encoder
from sglang.srt.utils.media_wire import _Message as _MediaWireMessage
from sglang.srt.utils.media_wire import (
    encode_media,
)
from sglang.srt.utils.msgpack_utils import (
    _MSGPACK_EXT_MM_INPUTS_ERROR,
    dec_hook,
    decode_object_values,
    enc_hook,
    encode_object_values,
    ext_hook,
)
from sglang.srt.utils.msgspec_utils import (
    Base64Bytes,
    msgspec_struct_pydantic_core_schema,
)
from sglang.srt.utils.rid_utils import expand_base_rid
from sglang.srt.utils.weight_versions import WeightVersionSpans

# Handle serialization of Image for pydantic
if TYPE_CHECKING:
    from PIL.Image import Image
else:
    Image = Any

logger = logging.getLogger(__name__)


class BaseReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
    """Base for single-request IPC payloads."""

    rid: Optional[str] = None
    http_worker_ipc: Optional[str] = None

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        return msgspec_struct_pydantic_core_schema(cls, handler)


class BaseBatchReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
    """Base for batched IPC payloads."""

    rids: Optional[List[str]] = None
    # Used by batch messages whose items are parallel arrays, such as scheduler
    # outputs. Tokenized input batches store routing on batch[i].http_worker_ipc
    # because the scheduler unpacks them into single-request handlers.
    http_worker_ipcs: Optional[List[Optional[str]]] = None

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        return msgspec_struct_pydantic_core_schema(cls, handler)


class MMInputsProcessError(msgspec.Struct, frozen=True):
    """Request-local multimodal input failure produced after tokenizer fanout."""

    message: str


class BeamSearchOutput(BaseBatchReq, kw_only=True):
    sequences: List[BeamSearchSequence]


class PickleWrapper(msgspec.Struct, tag=True, array_like=True):
    """Keep the historical IPC tag for opaque fields.

    Multimodal workers carry versioned MessagePack bytes here regardless of
    SGLANG_USE_PICKLE_IPC. Only text-only deployments retain legacy decoding.
    """

    data: bytes


# Parameters for a session
class SessionParams(msgspec.Struct, kw_only=True, array_like=True):
    # The session identifier. Used by the scheduler to look up or create the
    # Session object that groups all requests in a multi-turn conversation.
    id: Optional[str] = None
    # A request identifier *within* the session: the turn to continue from. A
    # non-streaming session keeps every turn by rid, so a new turn may continue
    # from any of them. When None, a streaming session continues from its
    # latest turn and a non-streaming one starts with no history.
    rid: Optional[str] = None
    # Token-level insertion point. When set, the new request's tokens are
    # spliced into the accumulated context at this position instead of being
    # appended at the end (i.e. ``context[:offset] + new_tokens``).
    # A streaming session takes only a negative offset, which forks it: the
    # request continues from finished turn `rid` (default: the latest) minus that
    # many tokens of its output, sends only the tokens to add, and runs outside
    # the session.
    offset: Optional[int] = None
    # Unsupported: a request that sets it is rejected. The field keeps the
    # positional (array_like) wire layout of the fields after it.
    replace: Optional[bool] = None
    # When True, the previous request's generated output tokens are excluded
    # from the accumulated context so the new turn sees only the original input.
    # Not supported in streaming sessions.
    drop_previous_output: Optional[bool] = None
    # Streaming sessions only: every turn, not just the first, puts the session's
    # KV into the prefix cache. A turn under another cache namespace than the
    # first (new media, another cache_salt) shares nothing. A hybrid model that
    # cannot save its recurrent state at an exact depth aborts the request.
    share_history: Optional[bool] = None
    # Attention-eviction sessions only: truncate full-attention KV back to this
    # token length on commit while keeping all recurrent states intact.
    evict_attention_to: Optional[int] = None
    # Attention-eviction generation turns only: if the first generated token is
    # in this list, keep the full turn instead of truncating to evict_attention_to.
    evict_attention_keep_first_token_ids: Optional[List[int]] = None
    # Exact three-axis MRoPE positions for this request's appended input tokens.
    mrope_positions: Optional[List[List[int]]] = None


# Type definitions for multimodal input data
# Individual data item types for each modality
ImageDataInputItem = Union[str, bytes, Dict[str, Any], ImageData, Image]
AudioDataInputItem = Union[str, bytes, Dict[str, Any]]
VideoDataInputItem = Union[str, bytes, Dict[str, Any], VideoData]
# Union type for any multimodal data item
MultimodalDataInputItem = Union[
    ImageDataInputItem, VideoDataInputItem, AudioDataInputItem
]
# Format types supporting single items, lists, or nested lists for batch processing
MultimodalDataInputFormat = Union[
    List[List[MultimodalDataInputItem]],
    List[MultimodalDataInputItem],
    MultimodalDataInputItem,
]

# Each routing label is copied into every BlockStored span that covers its
# item, so a long label multiplies KV event payloads.
MAX_MM_ROUTING_LABEL_BYTES = 128


def _mm_input_count(*media) -> int:
    """Media inputs in one request's image, video and audio data."""
    count = 0
    for data in media:
        if isinstance(data, list):
            count += sum(item is not None for item in data)
        elif data is not None:
            count += 1
    return count


def _check_mm_routing_labels(labels, field_name: str, input_count: int) -> None:
    """Require one string per media input, each at most MAX_MM_ROUTING_LABEL_BYTES."""
    if not isinstance(labels, list):
        raise ValueError(f"{field_name} must be a list of strings")
    if len(labels) != input_count:
        raise ValueError(
            f"{field_name} has {len(labels)} labels for {input_count} "
            "image, video and audio inputs"
        )
    for label in labels:
        if not isinstance(label, str):
            raise ValueError(f"{field_name} must contain only strings")
        if len(label.encode("utf-8")) > MAX_MM_ROUTING_LABEL_BYTES:
            raise ValueError(
                f"{field_name} has a label longer than "
                f"{MAX_MM_ROUTING_LABEL_BYTES} bytes"
            )


@dataclass
class GenerateReqInput:
    # Request ID(s). If omitted, generated during normalization. For batch
    # requests, a string is expanded to per-item IDs using it as a prefix.
    rid: Optional[Union[str, List[str]]] = field(default=None, kw_only=True)
    # Stable identity shared by requests in the same session. Unlike
    # session_params, this does not alter or reconstruct the prompt.
    session_id: Optional[str] = field(default=None, kw_only=True)
    # The input prompt. It can be a single prompt or a batch of prompts.
    text: Optional[Union[List[str], str]] = None
    # The token ids for text.
    # Use C-loop validator to replace Pydantic per-element type check for efficiency.
    input_ids: Annotated[
        Optional[Union[List[List[int]], List[int]]],
        PlainValidator(validate_optional_list_i64_1d_2d),
    ] = None
    # Start multimodal token expansion here in supplied input_ids; preserve the prefix.
    mm_token_expansion_start_len: Union[List[int], int] = 0
    # The embeddings for input_ids; one can specify either text or input_ids or input_embeds.
    input_embeds: Optional[
        Annotated[
            Union[
                Annotated[List[List[float]], Tag("single")],
                Annotated[List[List[List[float]]], Tag("batch")],
            ],
            Discriminator(input_embeds_union_tag),
        ]
    ] = None
    # The image input. It can be an image instance, file name, URL, or base64 encoded string.
    # Can be formatted as:
    # - Single image for a single request
    # - List of images (one per request in a batch)
    # - List of lists of images (multiple images per request)
    # See also python/sglang/srt/utils.py:load_image for more details.
    image_data: Optional[MultimodalDataInputFormat] = None
    # The video input. Like image data, it can be a file name, a url, or base64 encoded string.
    video_data: Optional[MultimodalDataInputFormat] = None
    # The audio input. Like image data, it can be a file name, a url, or base64 encoded string.
    audio_data: Optional[MultimodalDataInputFormat] = None
    # Optional per-image hashes the caller has already computed (hex strings).
    # Single request: one hash per image. Batch request: either one hash per
    # request when each request has one image, or one list of hashes per request.
    # Legacy routing hints, ignored for cache identity. The server identifies
    # actual content, shape, dtype, and processor configuration independently;
    # identical caller hashes cannot authorize sharing between different media.
    mm_hashes: Optional[Union[List[str], List[List[str]]]] = None
    # Optional caller routing labels, one opaque string per media input: the
    # image_data labels first, then video_data, then audio_data, each in input
    # order. The count must equal the request's media inputs. An empty string
    # leaves an input unlabeled. Labels are matched to processed items within
    # each media type, since each type's inputs fill its placeholders in
    # order; a type whose processing does not yield one item per input stays
    # unlabeled. Each label is at most
    # MAX_MM_ROUTING_LABEL_BYTES in UTF-8. Batch request: one list per request,
    # or one string for a request with one input. Routing metadata only: they
    # never affect identity, caching or reuse. KV events in the "dynamo"
    # format report them back as `mm_routing_spans` on BlockStored; other
    # formats ignore them.
    mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None
    # Optional `sha256:<64-hex>` identities verified against original media
    # contents. They do not replace the embedding/prefix-cache identity.
    mm_content_hashes: Optional[
        Union[List[Optional[str]], List[List[Optional[str]]]]
    ] = None
    # Whether to extract and process audio from video inputs.
    use_audio_in_video: bool = False
    # Optional request-scoped video processor configuration.
    video_config: Optional[Dict[str, Any]] = None
    # The sampling_params. See descriptions below.
    sampling_params: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None
    watermark: Any = None
    # Whether to return logprobs.
    return_logprob: Optional[Union[List[bool], bool]] = None
    # If return logprobs, the start location in the prompt for returning logprobs.
    # By default, this value is "-1", which means it will only return logprobs for output tokens.
    logprob_start_len: Optional[Union[List[int], int]] = None
    # If return logprobs, the number of top logprobs to return at each position.
    top_logprobs_num: Optional[Union[List[int], int]] = None
    # If return logprobs, the token ids to return logprob for.
    token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None
    # Like token_ids_logprob, but one list of token ids per scored input position.
    token_ids_logprob_rows: Optional[List[List[int]]] = None
    # Whether to return each output token's sampling support and behavior logprob.
    return_sampling_mask: Optional[Union[List[bool], bool]] = None
    # Return either the selected token's behavior logprob or behavior logprobs for
    # the full sampling support; support mode also returns each sampled token's logprob
    # in output_token_sampling_selected_logprobs. When omitted, selected mode is used if
    # return_sampling_mask is enabled.
    sampling_logprobs_mode: Optional[
        Union[List[Optional[SamplingLogprobsMode]], SamplingLogprobsMode]
    ] = None
    # Whether to detokenize tokens in text in the returned logprobs.
    return_text_in_logprobs: bool = False
    # Return prompt top logprobs as flat arrays plus shape metadata instead of
    # the nested per-position [logprob, token_id, text] lists.
    return_flat_raw_top_logprobs: bool = False
    # Return output top logprobs the same way, on the finished response only.
    return_flat_raw_output_top_logprobs: bool = False
    # Base64-encode the flat arrays. Requires one of the two flags above.
    return_flat_raw_top_logprobs_b64: bool = False
    # Return output sampling masks as flat arrays plus row lengths instead of the
    # nested per-token lists, on the finished response only. Requires
    # return_sampling_mask.
    return_flat_raw_sampling_mask: bool = False
    # Base64-encode those arrays. Requires return_flat_raw_sampling_mask.
    return_flat_raw_sampling_mask_b64: bool = False
    # Whether to stream output.
    stream: bool = False
    # Whether to log metrics for this request (e.g. health_generate calls do not log metrics)
    log_metrics: bool = True
    # Whether to return hidden states
    return_hidden_states: Union[
        List[ReturnHiddenStatesMode], ReturnHiddenStatesMode
    ] = False
    # Whether to return captured routed experts
    return_routed_experts: bool = False
    # Absolute start position for returned routings; response covers
    # `[routed_experts_start_len, seqlen - 1)`. Must be in [0, prompt_tokens]
    # or -1. 0 = full sequence. -1 = prompt_tokens - 1, i.e. one row per
    # generated token, with prompt_tokens counted after multimodal expansion.
    routed_experts_start_len: int = 0
    return_indexer_topk: bool = False
    # Return routed experts, indexer top-k, and sampling mask via --output-store-backend
    # as meta_info.output_store_ref; one prompt, n=1, no streaming or beam search.
    return_outputs_via_store: bool = False
    # Ascending layer ids in (0, num_hidden_layers) at which the stored routed experts
    # and indexer top-k are cut into one field per layer block; tokenizer-only.
    replay_layer_splits: Optional[List[int]] = None
    # Routed-experts forcing: the session whose held routed experts are reused for
    # recomputed positions below routed_experts_start_len.
    routed_experts_session_key: Optional[str] = None

    # The modalities of the image data [image, multi-images, video]
    modalities: Optional[List[str]] = None
    # Session info for continual prompting
    session_params: Optional[Dict[str, Any]] = None

    # The path to the LoRA adaptors
    lora_path: Optional[Union[List[Optional[str]], str]] = None
    # The uid of LoRA adaptors, should be initialized by tokenizer manager
    lora_id: Optional[Union[List[Optional[str]], str]] = None
    # {lora_name: disk path}: backfill source when this engine does not hold the adapter
    lora_backfill_paths: Optional[Dict[str, str]] = None

    # Custom logit processor for advanced sampling control. Must be a serialized instance
    # of `CustomLogitProcessor` in python/sglang/srt/sampling/custom_logit_processor.py
    # Use the processor's `to_str()` method to generate the serialized string.
    custom_logit_processor: Optional[Union[List[Optional[str]], str]] = None
    # Embedding overrides to place at specific token positions.
    # Runtime type: Optional[Union[PositionalEmbeds, List[Optional[PositionalEmbeds]]]]
    # Typed as Any to avoid Pydantic/FastAPI schema errors (PositionalEmbeds contains torch.Tensor).
    positional_embed_overrides: Any = None
    # Nemotron Decision shared prefix length followed by question lengths.
    decision_layout: Optional[Union[List[int], List[Optional[List[int]]]]] = None

    # For disaggregated inference
    bootstrap_host: Optional[Union[List[Optional[str]], str]] = None
    bootstrap_port: Optional[Union[List[Optional[int]], int]] = None
    bootstrap_room: Optional[Union[List[Optional[int]], int]] = None
    bootstrap_pair_key: Optional[Union[List[Optional[str]], str]] = None
    decode_tp_size: Optional[Union[List[Optional[int]], int]] = None

    # For DP routing — external router assigns a specific DP worker
    routed_dp_rank: Optional[int] = None
    # For PD disagg — hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None
    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # Conversation id used for tracking requests
    conversation_id: Optional[str] = None
    # Internal IPC endpoint of the HTTP/tokenizer worker that owns this request.
    # Used to route outputs back in multi-tokenizer mode.
    http_worker_ipc: Optional[str] = field(default=None, kw_only=True)

    # For background responses (OpenAI responses API)
    background: bool = False
    # Require reasoning for the request (hybrid reasoning model only)
    require_reasoning: bool = False
    # Single-source initial reasoning state computed at serving ingress
    # ("closed" | "open" | "self_opened"); None falls back to require_reasoning.
    initial_reasoning_state: Optional[InitialReasoningStateType] = None
    # Per-request thinking budget. Requires strict thinking so the runtime can
    # enforce the limit rather than silently treating it as metadata.
    max_thinking_tokens: Optional[int] = None

    # Priority for the request
    priority: Optional[int] = None
    # Extra cache key for caller-defined request classification.
    extra_key: Optional[Union[List[str], str]] = None

    # Whether to disallow logging for this request (e.g. due to ZDR)
    no_logs: bool = False
    # For custom metric labels
    custom_labels: Optional[Dict[str, str]] = None

    # (Internal) Whether to return bytes for image generation
    return_bytes: bool = False
    # Whether to return entropy
    return_entropy: bool = False
    # Whether to return prompt token IDs without computing logprobs
    return_prompt_token_ids: bool = False

    # Propagates trace context via Engine.generate/async_generate
    external_trace_header: Optional[Dict[str, Any]] = None
    received_time: Optional[float] = None

    # For EPD-disaggregated inference
    need_wait_for_mm_inputs: Optional[bool] = None
    num_items_assigned: Optional[Dict[Modality, List[int]]] = None
    # Snapshot of encoder URLs at the time tokenizer-side computed
    # ``num_items_assigned``.
    encoder_urls: Optional[List[str]] = None
    # The encoder an external router selected. Only the Rust server's private
    # listener consumes it; this ingress dispatches to encoders itself.
    encoder_handoff: Optional[dict] = None

    # Multimodal tiling controls (extensions)
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    image_max_dynamic_patch: Optional[int] = None
    video_max_dynamic_patch: Optional[int] = None

    # For Unlimited-OCR
    images_config: Optional[dict] = None
    mm_processor_kwargs: Optional[dict] = None

    # Pre-computed delimiter indices for multi-item scoring.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    multi_item_delimiter_indices: Optional[Union[List[List[int]], List[int]]] = None

    # Token positions for setwise pooling readout (CausalLM: label-token logprobs
    # are read AT these positions instead of the last token).
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    token_indices_to_pool: Optional[Union[List[List[int]], List[int]]] = None

    # Cache namespace used to isolate otherwise-identical prefixes.
    cache_salt: Optional[Union[List[str], str]] = None

    # Versioned KV-hint envelope, set by a trusted orchestrator after worker
    # selection and never by an application client. Passed through untouched to
    # HiCache storage backends that opt in via HiCacheStorage.consumes_kv_hints(),
    # each of which reads only the action types it implements. Other backends
    # never see it. Accepts a plain dict from HTTP/gRPC; normalization converts it
    # to KvHintsEnvelope. A hint describes one request's prefix, so a batch
    # carries one envelope per request.
    kv_hints: Optional[
        Union[List[Optional[Union[Dict, KvHintsEnvelope]]], Dict, KvHintsEnvelope]
    ] = None
    # Block-bidirectional attention boundary for decision models; None/-1 = causal.
    # Strict, so a JSON false or a null entry is refused, not read as 0 or causal.
    bidir_prefix_len: Optional[Union[List[StrictInt], StrictInt]] = field(
        default=None, kw_only=True
    )

    def regenerate_rid(self):
        """Generate a new request ID and return it."""
        if isinstance(self.rid, list):
            self.rid = [uuid.uuid4().hex for _ in range(len(self.rid))]
        else:
            self.rid = uuid.uuid4().hex
        return self.rid

    def _validate_rid_uniqueness(self):
        """Validate that request IDs within a batch are unique."""
        if isinstance(self.rid, list) and len(set(self.rid)) != len(self.rid):
            counts = Counter(self.rid)
            duplicates = [rid for rid, count in counts.items() if count > 1]
            raise ValueError(
                f"Duplicate request IDs detected within the request: {duplicates}"
            )

    def contains_mm_input(self) -> bool:
        return (
            has_valid_data(self.image_data)
            or has_valid_data(self.video_data)
            or has_valid_data(self.audio_data)
        )

    def mm_routing_labels_by_modality(self) -> Optional[Dict[str, List[str]]]:
        """This request's routing labels split by media type, in input order."""
        if not self.mm_routing_labels:
            return None
        grouped, start = {}, 0
        for modality, data in (
            ("image", self.image_data),
            ("video", self.video_data),
            ("audio", self.audio_data),
        ):
            count = _mm_input_count(data)
            if count:
                grouped[modality] = self.mm_routing_labels[start : start + count]
                start += count
        return grouped

    def normalize_batch_and_arguments(self):
        """
        Normalize the batch size and arguments for the request.

        This method resolves various input formats and ensures all parameters
        are properly formatted as either single values or batches depending on the input.
        It also handles parallel sampling expansion and sets default values for
        unspecified parameters.

        Raises:
            ValueError: If inputs are not properly specified (e.g., none or all of
                       text, input_ids, input_embeds are provided)
        """
        self._validate_inputs()
        self._determine_batch_size()
        if self.session_id is not None and self.session_params is not None:
            raise ValueError("session_id and session_params cannot both be set.")
        # Checked before parallel sampling turns a single request into a batch.
        if self.is_single and isinstance(self.mm_token_expansion_start_len, list):
            raise ValueError(
                "mm_token_expansion_start_len should be an integer for a single "
                "request."
            )
        self._handle_parallel_sampling()
        if self.decision_layout is not None:
            if self.parallel_sample_num != 1:
                raise ValueError("decision_layout does not support parallel sampling")
            if not self.is_single and (
                not isinstance(self.decision_layout, list)
                or len(self.decision_layout) != self.batch_size
                or any(
                    layout is not None and not isinstance(layout, list)
                    for layout in self.decision_layout
                )
            ):
                raise ValueError("batched decision_layout needs one layout per input")
        # TODO(guapisolo): support batch, n>1 (deleting the others' stored objects
        # when a sub-request fails), and beam search; RL sends one prompt per request.
        if self.return_outputs_via_store and (
            not self.is_single or self._sampling_params_beam_width() > 1
        ):
            raise ValueError(
                "return_outputs_via_store supports one prompt with n=1 "
                "and no beam search."
            )
        if self.routed_experts_session_key is not None and not self.is_single:
            raise ValueError(
                "routed_experts_session_key is not supported with batch requests "
                "or n > 1."
            )

        if self.is_single:
            self._normalize_single_inputs()
        else:
            self._normalize_batch_inputs()

        self._validate_rid_uniqueness()

    def _validate_inputs(self):
        """Validate that the input configuration is valid."""
        if self.encoder_handoff is not None:
            raise ValueError(
                "encoder_handoff requires the private SGLANG_RUST_SERVER listener"
            )
        if (
            self.text is None and self.input_ids is None and self.input_embeds is None
        ) or (
            self.text is not None
            and self.input_ids is not None
            and self.input_embeds is not None
        ):
            raise ValueError(
                "Either text, input_ids or input_embeds should be provided."
            )
        start_lens = self.mm_token_expansion_start_len
        if not self.input_ids and any(
            start_lens if isinstance(start_lens, list) else [start_lens]
        ):
            raise ValueError(
                "input_ids must be non-empty when mm_token_expansion_start_len "
                "is positive."
            )
        if (
            self.return_flat_raw_top_logprobs
            and self.multi_item_delimiter_indices is not None
        ):
            raise ValueError(
                "return_flat_raw_top_logprobs does not support multi-item "
                "scoring: delimiter-sparse top logprob rows have no contiguous "
                "position mapping."
            )
        if self.return_flat_raw_output_top_logprobs and self.stream:
            raise ValueError(
                "return_flat_raw_output_top_logprobs is only set on the finished "
                "response and does not support stream=True."
            )
        if self.return_flat_raw_top_logprobs_b64 and not (
            self.return_flat_raw_top_logprobs
            or self.return_flat_raw_output_top_logprobs
        ):
            raise ValueError(
                "return_flat_raw_top_logprobs_b64 requires return_flat_raw_top_logprobs "
                "or return_flat_raw_output_top_logprobs."
            )
        if self.return_flat_raw_sampling_mask and self.stream:
            raise ValueError(
                "return_flat_raw_sampling_mask is only set on the finished response "
                "and does not support stream=True."
            )
        if (
            self.return_flat_raw_sampling_mask_b64
            and not self.return_flat_raw_sampling_mask
        ):
            raise ValueError(
                "return_flat_raw_sampling_mask_b64 requires return_flat_raw_sampling_mask."
            )

    def _determine_batch_size(self):
        """Determine if this is a single example or a batch and the batch size."""
        if self.text is not None:
            if isinstance(self.text, str):
                self.is_single = True
                self.batch_size = 1
            else:
                self.is_single = False
                self.batch_size = len(self.text)
            self.input_embeds = None
        elif self.input_ids is not None:
            if len(self.input_ids) == 0:
                # Session history may supply the entire prompt. The scheduler
                # rejects requests that are still empty after reconstruction.
                session_id = (
                    self.session_params.get("id")
                    if isinstance(self.session_params, dict)
                    else None
                )
                if not session_id:
                    raise ValueError("input_ids cannot be empty.")
                self.is_single = True
                self.batch_size = 1
            elif isinstance(self.input_ids[0], int):
                self.is_single = True
                self.batch_size = 1
            else:
                self.is_single = False
                self.batch_size = len(self.input_ids)
            self.input_embeds = None
        else:
            if isinstance(self.input_embeds[0][0], float):
                self.is_single = True
                self.batch_size = 1
            else:
                self.is_single = False
                self.batch_size = len(self.input_embeds)

    def _sampling_params_beam_width(self) -> int:
        # 1 means not a beam request.
        if isinstance(self.sampling_params, dict):
            return self.sampling_params.get("beam_width") or 1
        elif isinstance(self.sampling_params, list) and self.sampling_params:
            return self.sampling_params[0].get("beam_width") or 1
        return 1

    def _handle_beam_search_parallel_sampling(self) -> int:
        # No fan-out for beam requests: n means "number of returned sequences".
        if self._sampling_params_beam_width() > 1:
            return 1
        return self.parallel_sample_num

    def _handle_parallel_sampling(self):
        """Handle parallel sampling parameters and adjust batch size if needed."""
        # Determine parallel sample count
        if self.sampling_params is None:
            self.parallel_sample_num = 1
            return
        # Validate before inputs are expanded n times; verify() runs too late.
        elif isinstance(self.sampling_params, dict):
            self.parallel_sample_num = validate_n(self.sampling_params.get("n", 1))
        else:  # isinstance(self.sampling_params, list):
            self.parallel_sample_num = validate_n(self.sampling_params[0].get("n", 1))
            for sampling_params in self.sampling_params:
                if self.parallel_sample_num != validate_n(sampling_params.get("n", 1)):
                    raise ValueError(
                        "The parallel_sample_num should be the same for all samples in sample params."
                    )

        self.parallel_sample_num = self._handle_beam_search_parallel_sampling()

        # If using parallel sampling with a single example, convert to batch
        if self.parallel_sample_num > 1 and self.is_single:
            self.is_single = False
            if self.text is not None:
                self.text = [self.text]
            if self.input_ids is not None:
                self.input_ids = [self.input_ids]
            if self.input_embeds is not None:
                self.input_embeds = [self.input_embeds]
            if self.mm_routing_labels is not None:
                self.mm_routing_labels = [self.mm_routing_labels]
            # keep each request's media and hashes together, including empty lists
            self.image_data = batch_single_media_input(self.image_data)
            self.video_data = batch_single_media_input(self.video_data)
            self.audio_data = batch_single_media_input(self.audio_data)
            self.mm_hashes = batch_single_media_input(self.mm_hashes)
            self.mm_content_hashes = batch_single_media_input(self.mm_content_hashes)

    def _normalize_single_inputs(self):
        """Normalize inputs for a single example."""
        if self.sampling_params is None:
            self.sampling_params = {}
        else:
            self.sampling_params = self.sampling_params.copy()
        if self.rid is None:
            self.rid = uuid.uuid4().hex
        elif not isinstance(self.rid, str):
            raise ValueError("rid should be a string for a single request.")
        if self.return_logprob is None:
            self.return_logprob = False
        if self.logprob_start_len is None:
            self.logprob_start_len = -1
        if self.top_logprobs_num is None:
            self.top_logprobs_num = 0
        if not self.token_ids_logprob:  # covers both None and []
            self.token_ids_logprob = None
        if self.return_sampling_mask is None:
            self.return_sampling_mask = False
        for field_name in ("extra_key", "cache_salt"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"{field_name} should be a string for a single request."
                )
            if value == "":
                setattr(self, field_name, None)
        if self.mm_routing_labels is not None:
            _check_mm_routing_labels(
                self.mm_routing_labels,
                "mm_routing_labels",
                _mm_input_count(self.image_data, self.video_data, self.audio_data),
            )
        if isinstance(self.kv_hints, list):
            raise ValueError("kv_hints should be a single envelope for one request.")
        self.kv_hints = (
            decode_kv_hints_envelope(self.kv_hints) if self.kv_hints else None
        )

    def _normalize_batch_inputs(self):
        """Normalize inputs for a batch of examples, including parallel sampling expansion."""
        if self.token_ids_logprob_rows is not None:
            raise ValueError(
                "token_ids_logprob_rows scores one input_ids sequence per request."
            )
        # Calculate expanded batch size
        if self.parallel_sample_num == 1:
            num = self.batch_size
        else:
            # Expand parallel_sample_num
            num = self.batch_size * self.parallel_sample_num

        # Expand input based on type
        self._expand_inputs(num)
        self._normalize_rid(num)
        self._normalize_lora_paths(num)
        self._normalize_image_data(num)
        self._normalize_mm_hashes(num)
        self._normalize_video_data(num)
        self._normalize_audio_data(num)
        self._normalize_mm_routing_labels(num)
        self._normalize_sampling_params(num)
        self._normalize_watermark(num)
        self._normalize_logprob_params(num)
        self._normalize_mm_token_expansion_start_len(num)
        self._normalize_return_hidden_states(num)
        self._normalize_custom_logit_processor(num)
        self._normalize_bidir_prefix_len(num)
        self._normalize_extra_key(num)
        self._normalize_cache_salt(num)
        self._normalize_kv_hints(num)
        self._normalize_bootstrap_params(num)

    def _expand_inputs(self, num):
        """Expand the main inputs (text, input_ids, input_embeds) for parallel sampling."""
        if self.text is not None:
            if not isinstance(self.text, list):
                raise ValueError("Text should be a list for batch processing.")
            self.text = self.text * self.parallel_sample_num
        elif self.input_ids is not None:
            if not isinstance(self.input_ids, list) or not isinstance(
                self.input_ids[0], list
            ):
                raise ValueError(
                    "input_ids should be a list of lists for batch processing."
                )
            self.input_ids = self.input_ids * self.parallel_sample_num
        elif self.input_embeds is not None:
            if not isinstance(self.input_embeds, list):
                raise ValueError("input_embeds should be a list for batch processing.")
            self.input_embeds = self.input_embeds * self.parallel_sample_num

    def _normalize_lora_paths(self, num):
        """Normalize LoRA paths for batch processing."""
        if self.lora_path is not None:
            if isinstance(self.lora_path, str):
                self.lora_path = [self.lora_path] * num
            elif isinstance(self.lora_path, list):
                self.lora_path = self.lora_path * self.parallel_sample_num
            else:
                raise ValueError("lora_path should be a list or a string.")

    def _normalize_image_data(self, num):
        """Normalize image data for batch processing."""
        if self.image_data is None:
            self.image_data = [None] * num
        elif not isinstance(self.image_data, list):
            # Single image, convert to list of single-image lists
            self.image_data = [[self.image_data]] * num
            self.modalities = ["image"] * num
        elif isinstance(self.image_data, list):
            # Handle empty list case - treat as no images
            if len(self.image_data) == 0:
                self.image_data = [None] * num
                return

            if len(self.image_data) != self.batch_size:
                raise ValueError(
                    "The length of image_data should be equal to the batch size."
                )

            self.modalities = []
            if len(self.image_data) > 0 and isinstance(self.image_data[0], list):
                # Already a list of lists, keep as is
                for i in range(len(self.image_data)):
                    if self.image_data[i] is None or self.image_data[i] == [None]:
                        self.modalities.append(None)
                    elif len(self.image_data[i]) == 1:
                        self.modalities.append("image")
                    elif len(self.image_data[i]) > 1:
                        self.modalities.append("multi-images")
                    else:
                        # Ensure len(self.modalities) == len(self.image_data)
                        self.modalities.append(None)
                # Expand parallel_sample_num
                self.image_data = self.image_data * self.parallel_sample_num
                self.modalities = self.modalities * self.parallel_sample_num
            else:
                # List of images for a batch, wrap each in a list
                wrapped_images = [[img] for img in self.image_data]
                # Expand for parallel sampling
                self.image_data = wrapped_images * self.parallel_sample_num
                self.modalities = ["image"] * num

    def _normalize_mm_hashes(self, num):
        """Align per-media hashes with normalized batched image inputs."""
        for field_name in ("mm_hashes", "mm_content_hashes"):
            hashes = getattr(self, field_name)
            if hashes is None:
                setattr(self, field_name, [None] * num)
                continue
            if not isinstance(hashes, list):
                raise ValueError(f"{field_name} must be a list")
            if len(hashes) != self.batch_size:
                raise ValueError(
                    f"The length of {field_name} should equal the batch size"
                )

            normalized = []
            for request_index, request_hashes in enumerate(hashes):
                images = self.image_data[request_index]
                image_count = len(images or [])
                if isinstance(request_hashes, list):
                    per_request = request_hashes
                elif image_count == 1:
                    per_request = [request_hashes]
                else:
                    raise ValueError(
                        f"{field_name}[{request_index}] must be a list with one "
                        "entry per image"
                    )
                if len(per_request) != image_count:
                    raise ValueError(
                        f"{field_name}[{request_index}] has {len(per_request)} "
                        f"entries for {image_count} images"
                    )
                normalized.append(per_request)
            setattr(self, field_name, normalized * self.parallel_sample_num)

    def _normalize_mm_routing_labels(self, num):
        """Split batched routing labels per request and validate them.

        Runs after image, video and audio normalization: each request's
        labels are counted against its inputs of every modality.
        """
        labels = self.mm_routing_labels
        if labels is None:
            self.mm_routing_labels = [None] * num
            return
        if not isinstance(labels, list) or len(labels) != self.batch_size:
            raise ValueError(
                "mm_routing_labels must be a list with one entry per request"
            )
        normalized = []
        for request_index, request_labels in enumerate(labels):
            if isinstance(request_labels, str):
                request_labels = [request_labels]
            if request_labels is not None:
                _check_mm_routing_labels(
                    request_labels,
                    f"mm_routing_labels[{request_index}]",
                    _mm_input_count(
                        self.image_data[request_index],
                        self.video_data[request_index],
                        self.audio_data[request_index],
                    ),
                )
            normalized.append(request_labels)
        self.mm_routing_labels = normalized * self.parallel_sample_num

    def _normalize_video_data(self, num):
        """Normalize video data for batch processing."""
        if self.video_data is None or (
            isinstance(self.video_data, list) and not self.video_data
        ):
            self.video_data = [None] * num
        elif not isinstance(self.video_data, list):
            self.video_data = [self.video_data] * num
        elif isinstance(self.video_data, list):
            self.video_data = self.video_data * self.parallel_sample_num

    def _normalize_audio_data(self, num):
        """Normalize audio data for batch processing."""
        if self.audio_data is None or (
            isinstance(self.audio_data, list) and not self.audio_data
        ):
            self.audio_data = [None] * num
        elif not isinstance(self.audio_data, list):
            self.audio_data = [self.audio_data] * num
        elif isinstance(self.audio_data, list):
            self.audio_data = self.audio_data * self.parallel_sample_num

    def _normalize_sampling_params(self, num):
        """Normalize sampling parameters for batch processing."""
        if self.sampling_params is None:
            self.sampling_params = [{} for _ in range(num)]
        elif isinstance(self.sampling_params, dict):
            self.sampling_params = [self.sampling_params.copy() for _ in range(num)]
        else:  # Already a list
            self.sampling_params = [
                params.copy()
                for params in self.sampling_params * self.parallel_sample_num
            ]
        self.__dict__.pop("_sub_obj_cache", None)

    def _normalize_watermark(self, num):
        if isinstance(self.watermark, list):
            if len(self.watermark) != self.batch_size:
                raise ValueError(
                    "The length of watermark should be equal to the batch size."
                )
            self.watermark = self.watermark * self.parallel_sample_num
        else:
            self.watermark = [self.watermark] * num

    def _normalize_rid(self, num):
        """Normalize request IDs for batch processing."""
        if self.rid is None:
            self.rid = [uuid.uuid4().hex for _ in range(num)]
        elif isinstance(self.rid, str):
            # Unpadded on purpose: clients and the Rust server rebuild `<rid>_<i>`.
            new_rids = [f"{self.rid}_{i}" for i in range(num)]
            self.rid = new_rids
        elif isinstance(self.rid, list):
            # Note: the length of rid shall be the same as the batch_size,
            # as the rid would be expanded for parallel sampling in tokenizer_manager
            if len(self.rid) != self.batch_size:
                raise ValueError(
                    "The specified rids length mismatch with the batch_size for batch processing."
                )
        else:
            raise ValueError("The rid should be a string or a list of strings.")

    def _normalize_logprob_params(self, num):
        """Normalize logprob-related parameters for batch processing."""

        # Helper function to normalize a parameter
        def normalize_param(param, default_value, param_name):
            if param is None:
                return [default_value] * num
            elif not isinstance(param, list):
                return [param] * num
            else:
                if self.parallel_sample_num > 1:
                    raise ValueError(
                        f"Cannot use list {param_name} with parallel_sample_num > 1"
                    )
                return param

        # Normalize each logprob parameter
        self.return_logprob = normalize_param(
            self.return_logprob, False, "return_logprob"
        )
        self.logprob_start_len = normalize_param(
            self.logprob_start_len, -1, "logprob_start_len"
        )
        self.top_logprobs_num = normalize_param(
            self.top_logprobs_num, 0, "top_logprobs_num"
        )
        self.return_sampling_mask = normalize_param(
            self.return_sampling_mask, False, "return_sampling_mask"
        )
        self.sampling_logprobs_mode = normalize_param(
            self.sampling_logprobs_mode, None, "sampling_logprobs_mode"
        )

        # Handle token_ids_logprob specially due to its nested structure
        if not self.token_ids_logprob:  # covers both None and []
            self.token_ids_logprob = [None] * num
        elif not isinstance(self.token_ids_logprob, list):
            self.token_ids_logprob = [[self.token_ids_logprob] for _ in range(num)]
        elif not isinstance(self.token_ids_logprob[0], list):
            self.token_ids_logprob = [
                copy.deepcopy(self.token_ids_logprob) for _ in range(num)
            ]
        elif self.parallel_sample_num > 1:
            raise ValueError(
                "Cannot use list token_ids_logprob with parallel_sample_num > 1"
            )

    def _normalize_mm_token_expansion_start_len(self, num):
        """Normalize mm_token_expansion_start_len for batch processing."""
        if not isinstance(self.mm_token_expansion_start_len, list):
            self.mm_token_expansion_start_len = [
                self.mm_token_expansion_start_len
            ] * num
        elif len(self.mm_token_expansion_start_len) != self.batch_size:
            raise ValueError(
                "The length of mm_token_expansion_start_len should be equal to the "
                "batch size."
            )
        else:
            self.mm_token_expansion_start_len = (
                self.mm_token_expansion_start_len * self.parallel_sample_num
            )

    def _normalize_return_hidden_states(self, num):
        """Normalize and validate per-request hidden-state return modes."""
        if isinstance(self.return_hidden_states, list):
            if len(self.return_hidden_states) != self.batch_size:
                raise ValueError(
                    "The length of return_hidden_states should be equal to the batch size."
                )
            for mode in self.return_hidden_states:
                get_return_hidden_states_mode(mode)
            self.return_hidden_states = (
                self.return_hidden_states * self.parallel_sample_num
            )
        else:
            get_return_hidden_states_mode(self.return_hidden_states)
            self.return_hidden_states = [self.return_hidden_states] * num

    def _normalize_bidir_prefix_len(self, num):
        if self.bidir_prefix_len is None:
            return
        if not isinstance(self.bidir_prefix_len, list):
            self.bidir_prefix_len = [self.bidir_prefix_len] * num
        elif self.parallel_sample_num > 1:
            raise ValueError(
                "Cannot use list bidir_prefix_len with parallel_sample_num > 1"
            )
        elif len(self.bidir_prefix_len) != num:
            raise ValueError(
                f"bidir_prefix_len has {len(self.bidir_prefix_len)} entries "
                f"for a batch of {num} prompts"
            )

    def _normalize_custom_logit_processor(self, num):
        """Normalize custom logit processor for batch processing."""
        if self.custom_logit_processor is None:
            self.custom_logit_processor = [None] * num
        elif not isinstance(self.custom_logit_processor, list):
            self.custom_logit_processor = [self.custom_logit_processor] * num
        elif self.parallel_sample_num > 1:
            raise ValueError(
                "Cannot use list custom_logit_processor with parallel_sample_num > 1"
            )

    def _normalize_extra_key(self, num):
        """Normalize extra_key for batch processing."""
        if self.extra_key is None:
            return
        if isinstance(self.extra_key, str):
            value = self.extra_key or None
            self.extra_key = [value] * num
        elif isinstance(self.extra_key, list):
            if len(self.extra_key) != self.batch_size:
                raise ValueError(
                    "The length of extra_key should be equal to the batch size."
                )
            if any(not isinstance(value, str) for value in self.extra_key):
                raise ValueError("Every extra_key should be a string.")
            self.extra_key = [value or None for value in self.extra_key]
            self.extra_key = self.extra_key * self.parallel_sample_num
        else:
            raise ValueError("extra_key should be a list or a string.")

    def _normalize_cache_salt(self, num):
        """Normalize cache_salt for batch processing."""
        if self.cache_salt is None:
            return
        if isinstance(self.cache_salt, str):
            value = self.cache_salt or None
            self.cache_salt = [value] * num
        elif isinstance(self.cache_salt, list):
            if len(self.cache_salt) != self.batch_size:
                raise ValueError(
                    "The length of cache_salt should be equal to the batch size."
                )
            if any(not isinstance(value, str) for value in self.cache_salt):
                raise ValueError("Every cache_salt should be a string.")
            self.cache_salt = [value or None for value in self.cache_salt]
            self.cache_salt = self.cache_salt * self.parallel_sample_num
        else:
            raise ValueError("cache_salt should be a list or a string.")

    def _normalize_kv_hints(self, num):
        """Normalize kv_hints for batch processing."""
        if self.kv_hints is None:
            return
        if isinstance(self.kv_hints, (dict, KvHintsEnvelope)):
            self.kv_hints = [decode_kv_hints_envelope(self.kv_hints)] * num
        elif isinstance(self.kv_hints, list):
            if len(self.kv_hints) != self.batch_size:
                raise ValueError(
                    "The length of kv_hints should be equal to the batch size."
                )
            self.kv_hints = [
                decode_kv_hints_envelope(value) if value else None
                for value in self.kv_hints
            ]
            self.kv_hints = self.kv_hints * self.parallel_sample_num
        else:
            raise ValueError("kv_hints should be a list or a dict.")

    def _normalize_bootstrap_params(self, num):
        """Normalize bootstrap parameters for batch processing."""
        # Normalize bootstrap_host
        if self.bootstrap_host is None:
            self.bootstrap_host = [None] * num
        elif not isinstance(self.bootstrap_host, list):
            self.bootstrap_host = [self.bootstrap_host] * num
        elif isinstance(self.bootstrap_host, list):
            self.bootstrap_host = self.bootstrap_host * self.parallel_sample_num

        # Normalize bootstrap_port
        if self.bootstrap_port is None:
            self.bootstrap_port = [None] * num
        elif not isinstance(self.bootstrap_port, list):
            self.bootstrap_port = [self.bootstrap_port] * num
        elif isinstance(self.bootstrap_port, list):
            self.bootstrap_port = self.bootstrap_port * self.parallel_sample_num

        # Normalize bootstrap_room
        if self.bootstrap_room is None:
            self.bootstrap_room = [None] * num
        elif not isinstance(self.bootstrap_room, list):
            self.bootstrap_room = [self.bootstrap_room + i for i in range(num)]
        elif isinstance(self.bootstrap_room, list):
            self.bootstrap_room = self.bootstrap_room * self.parallel_sample_num

        # Normalize bootstrap_pair_key
        if self.bootstrap_pair_key is None:
            self.bootstrap_pair_key = [None] * num
        elif not isinstance(self.bootstrap_pair_key, list):
            self.bootstrap_pair_key = [self.bootstrap_pair_key] * num
        elif isinstance(self.bootstrap_pair_key, list):
            self.bootstrap_pair_key = self.bootstrap_pair_key * self.parallel_sample_num

        # Normalize decode_tp_size
        if self.decode_tp_size is None:
            self.decode_tp_size = [None] * num
        elif not isinstance(self.decode_tp_size, list):
            self.decode_tp_size = [self.decode_tp_size] * num
        elif isinstance(self.decode_tp_size, list):
            self.decode_tp_size = self.decode_tp_size * self.parallel_sample_num

    def _get_positional_embed_overrides_item(
        self, i: int
    ) -> Optional[PositionalEmbeds]:
        """Extract the i-th item from positional_embed_overrides."""
        if self.positional_embed_overrides is None:
            return None
        if isinstance(self.positional_embed_overrides, PositionalEmbeds):
            return self.positional_embed_overrides
        return self.positional_embed_overrides[i]

    def __getitem__(self, i):
        # Cache sub-objects so that repeated obj[i] calls return the same instance.
        # This avoids subtle bugs where different call sites get divergent objects.
        cache = self.__dict__.setdefault("_sub_obj_cache", {})
        if i in cache:
            return cache[i]
        sub = GenerateReqInput(
            rid=self.rid[i],
            session_id=self.session_id,
            text=self.text[i] if self.text is not None else None,
            input_ids=self.input_ids[i] if self.input_ids is not None else None,
            mm_token_expansion_start_len=self.mm_token_expansion_start_len[i],
            input_embeds=(
                self.input_embeds[i] if self.input_embeds is not None else None
            ),
            image_data=self.image_data[i],
            video_data=self.video_data[i],
            audio_data=self.audio_data[i],
            mm_hashes=self.mm_hashes[i] if self.mm_hashes is not None else None,
            mm_routing_labels=(
                self.mm_routing_labels[i]
                if self.mm_routing_labels is not None
                else None
            ),
            mm_content_hashes=(
                self.mm_content_hashes[i]
                if self.mm_content_hashes is not None
                else None
            ),
            sampling_params=self.sampling_params[i],
            watermark=self.watermark[i],
            return_logprob=self.return_logprob[i],
            logprob_start_len=self.logprob_start_len[i],
            top_logprobs_num=self.top_logprobs_num[i],
            token_ids_logprob=self.token_ids_logprob[i],
            return_sampling_mask=self.return_sampling_mask[i],
            sampling_logprobs_mode=self.sampling_logprobs_mode[i],
            return_text_in_logprobs=self.return_text_in_logprobs,
            return_flat_raw_top_logprobs=self.return_flat_raw_top_logprobs,
            return_flat_raw_output_top_logprobs=self.return_flat_raw_output_top_logprobs,
            return_flat_raw_top_logprobs_b64=self.return_flat_raw_top_logprobs_b64,
            return_flat_raw_sampling_mask=self.return_flat_raw_sampling_mask,
            return_flat_raw_sampling_mask_b64=self.return_flat_raw_sampling_mask_b64,
            stream=self.stream,
            log_metrics=self.log_metrics,
            return_hidden_states=(
                self.return_hidden_states[i]
                if isinstance(self.return_hidden_states, list)
                else self.return_hidden_states
            ),
            return_routed_experts=self.return_routed_experts,
            routed_experts_start_len=self.routed_experts_start_len,
            return_indexer_topk=self.return_indexer_topk,
            return_outputs_via_store=self.return_outputs_via_store,
            replay_layer_splits=self.replay_layer_splits,
            routed_experts_session_key=self.routed_experts_session_key,
            modalities=self.modalities[i] if self.modalities else None,
            session_params=self.session_params,
            lora_path=self.lora_path[i] if self.lora_path is not None else None,
            lora_id=self.lora_id[i] if self.lora_id is not None else None,
            custom_logit_processor=(
                self.custom_logit_processor[i]
                if self.custom_logit_processor is not None
                else None
            ),
            mm_processor_kwargs=self.mm_processor_kwargs,
            bidir_prefix_len=(
                self.bidir_prefix_len[i] if self.bidir_prefix_len is not None else None
            ),
            positional_embed_overrides=self._get_positional_embed_overrides_item(i),
            decision_layout=(
                self.decision_layout[i] if self.decision_layout is not None else None
            ),
            # If `__getitem__` is called, these bootstrap fields must be lists.
            bootstrap_host=(
                self.bootstrap_host[i] if self.bootstrap_host is not None else None
            ),
            bootstrap_port=(
                self.bootstrap_port[i] if self.bootstrap_port is not None else None
            ),
            bootstrap_room=(
                self.bootstrap_room[i] if self.bootstrap_room is not None else None
            ),
            bootstrap_pair_key=(
                self.bootstrap_pair_key[i]
                if self.bootstrap_pair_key is not None
                else None
            ),
            decode_tp_size=(
                self.decode_tp_size[i] if self.decode_tp_size is not None else None
            ),
            routed_dp_rank=self.routed_dp_rank,
            disagg_prefill_dp_rank=self.disagg_prefill_dp_rank,
            conversation_id=self.conversation_id,
            http_worker_ipc=self.http_worker_ipc,
            require_reasoning=self.require_reasoning,
            initial_reasoning_state=self.initial_reasoning_state,
            max_thinking_tokens=self.max_thinking_tokens,
            priority=self.priority,
            extra_key=self.extra_key[i] if self.extra_key is not None else None,
            cache_salt=(self.cache_salt[i] if self.cache_salt is not None else None),
            kv_hints=(self.kv_hints[i] if self.kv_hints is not None else None),
            no_logs=self.no_logs,
            custom_labels=self.custom_labels,
            return_bytes=self.return_bytes,
            return_entropy=self.return_entropy,
            return_prompt_token_ids=self.return_prompt_token_ids,
            external_trace_header=self.external_trace_header,
            received_time=self.received_time,
            multi_item_delimiter_indices=(
                self.multi_item_delimiter_indices[i]
                if self.multi_item_delimiter_indices is not None
                else None
            ),
            token_indices_to_pool=(
                self.token_indices_to_pool[i]
                if self.token_indices_to_pool is not None
                else None
            ),
        )
        cache[i] = sub
        return sub


class TokenizedGenerateReqInput(BaseReq, kw_only=True):
    input_text: Optional[Union[str, List[Union[str, List[str]]]]]
    # The input token ids
    input_ids: Optional[array]  # Optional[array[int]]
    # The input embeds
    input_embeds: Optional[List[List[float]]]
    # The multimodal inputs
    mm_inputs: Optional[Union[MultimodalProcessorOutput, msgspec.msgpack.Ext]]
    token_type_ids: Optional[List[int]]
    # The sampling parameters
    sampling_params: SamplingParams
    # Whether to return the logprobs
    return_logprob: bool
    # If return logprobs, the start location in the prompt for returning logprobs.
    logprob_start_len: int
    # If return logprobs, the number of top logprobs to return at each position.
    top_logprobs_num: int
    # If return logprobs, the token id to return logprob for
    token_ids_logprob: Optional[List[int]]
    # Whether to stream output
    stream: bool
    # Whether to return sparse output-token support from top-k/top-p/min-p sampling.
    return_sampling_mask: bool = False
    # Assemble prompt top logprobs as flat arrays scheduler-side (see
    # GenerateReqInput.return_flat_raw_top_logprobs). The b64 flag stays
    # tokenizer-manager-side: the scheduler ships arrays either way.
    return_flat_raw_top_logprobs: bool = False

    # Whether to return hidden states
    return_hidden_states: ReturnHiddenStatesMode = False

    # Whether to return captured routed experts
    return_routed_experts: bool = False
    # See GenerateReqInput.routed_experts_start_len.
    routed_experts_start_len: int = 0
    return_indexer_topk: bool = False

    # Session info for continual prompting
    session_id: Optional[str] = None
    session_params: Optional[SessionParams] = None

    # LoRA related
    lora_id: Optional[str] = None  # None means just use the base model

    # Custom logit processor for advanced sampling control. Must be a serialized instance
    # of `CustomLogitProcessor` in python/sglang/srt/sampling/custom_logit_processor.py
    # Use the processor's `to_str()` method to generate the serialized string.
    custom_logit_processor: Optional[str] = None
    # Embedding overrides to place at specific token positions.
    positional_embed_overrides: Optional[PositionalEmbeds] = None

    # For disaggregated inference
    bootstrap_host: Optional[str] = None
    bootstrap_port: Optional[int] = None
    bootstrap_room: Optional[int] = None
    bootstrap_pair_key: Optional[str] = None
    decode_tp_size: Optional[int] = None

    # For DP routing
    routed_dp_rank: Optional[int] = None
    # For PD disagg — hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None

    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # Require reasoning for the request (hybrid reasoning model only)
    require_reasoning: bool = False

    # Priority for the request
    priority: Optional[int] = None

    # Extra cache key for caller-defined request classification.
    extra_key: Optional[str] = None

    # Whether to disallow logging for this request (e.g. due to ZDR)
    no_logs: bool = False

    # (Internal) Whether to return bytes for image generation
    return_bytes: bool = False
    # Whether to return entropy
    return_entropy: bool = False

    need_wait_for_mm_inputs: Optional[bool] = None
    num_items_assigned: Optional[Dict[Modality, List[int]]] = None
    # Encoder URL snapshot frozen at tokenizer-side dispatch time so that
    # encoder_idx assignments stay consistent in the scheduler subprocess.
    # Internal IPC only.
    encoder_urls: Optional[List[str]] = None

    # Pre-computed delimiter indices for multi-item scoring
    multi_item_delimiter_indices: Optional[List[int]] = None

    # Token positions for setwise pooling readout (CausalLM)
    token_indices_to_pool: Optional[List[int]] = None

    # For observability
    # Pickled Optional[Union[APIServerReqTimeStats, DPControllerReqTimeStats]]
    time_stats: Optional[PickleWrapper] = None

    # Cache namespace used to isolate otherwise-identical prefixes.
    cache_salt: Optional[str] = None

    # See GenerateReqInput.kv_hints. A defaulted tail field: the Rust server
    # stops emitting at disagg_prefill_dp_rank, so this slot decodes as None
    # from its shorter arrays.
    kv_hints: Optional[KvHintsEnvelope] = None

    # Internal PP control bit, set by PP0 before forwarding the request.
    # Keep tail fields append-only to preserve the positional Rust wire schema.
    pp_prefetch_ticketed: bool = False
    # Shape of output_token_sampling_logprobs for each output token. This is a
    # defaulted tail field so older IPC senders decode as selected mode.
    sampling_logprobs_mode: SamplingLogprobsMode = "selected"
    # LoRA adapter name; KV events namespace this request's blocks by it.
    lora_name: Optional[str] = None
    # GenerateReqInput.mm_routing_labels split by media type ("image",
    # "video", "audio"). Carried for multimodal inputs assembled in the
    # scheduler (encoder disaggregation). A defaulted tail field, so older
    # IPC senders decode as None.
    mm_routing_labels: Optional[Dict[str, List[str]]] = None
    # See GenerateReqInput.token_ids_logprob_rows.
    token_ids_logprob_rows: Optional[List[List[int]]] = None
    # Internal: the scheduler overwrites it on receipt; see Req.filler_seed.
    filler_seed: Optional[int] = None
    # Block-bidirectional attention boundary; -1 = causal.
    bidir_prefix_len: int = -1
    # Internal PP handoff: the absolute prefix boundary PP0 found in the
    # external cache; later stages reuse it instead of querying again.
    external_cache_hit_length: Optional[int] = None
    # Internal PP handoff: where the part of that boundary PP0 found in the
    # external store starts; None when the boundary lies on device.
    external_cache_store_start: Optional[int] = None
    # Append fields to preserve positional IPC compatibility with the Rust frontend.
    decision_layout: Optional[List[int]] = None
    initial_reasoning_state: Optional[InitialReasoningStateType] = None
    # See GenerateReqInput.routed_experts_session_key; a defaulted tail field for
    # the same reason.
    routed_experts_session_key: Optional[str] = None

    def wrap_pickle_fields(self):
        self.mm_inputs = encode_object_fields(self.mm_inputs)
        self.positional_embed_overrides = encode_object_fields(
            self.positional_embed_overrides
        )
        self.time_stats = wrap_as_pickle(self.time_stats)

    def unwrap_pickle_fields(self):
        self.mm_inputs = decode_object_fields(self.mm_inputs)
        self.positional_embed_overrides = decode_object_fields(
            self.positional_embed_overrides
        )
        self.time_stats = unwrap_from_pickle(self.time_stats)


class BatchTokenizedGenerateReqInput(BaseBatchReq, kw_only=True):
    # The batch of tokenized requests
    # Routing for request i is batch[i].http_worker_ipc, not http_worker_ipcs[i].
    batch: List[TokenizedGenerateReqInput]

    def __len__(self):
        return len(self.batch)

    def __getitem__(self, i):
        return self.batch[i]

    def __iter__(self):
        return iter(self.batch)


@dataclass
class EmbeddingReqInput:
    # Request ID(s). If omitted, generated during normalization. For batch
    # requests, a string is expanded to per-item IDs using it as a prefix.
    rid: Optional[Union[str, List[str]]] = field(default=None, kw_only=True)
    # The input prompt. It can be a single prompt or a batch of prompts.
    text: Optional[Union[List[List[str]], List[str], str]] = None
    # The token ids for text; one can either specify text or input_ids.
    input_ids: Optional[Union[List[List[int]], List[int]]] = None
    # Dummy input embeds for compatibility
    input_embeds: Optional[Union[List[List[List[float]]], List[List[float]]]] = None
    # The image input. It can be an image instance, file name, URL, or base64 encoded string.
    # Can be formatted as:
    # - Single image for a single request
    # - List of images (one per request in a batch)
    # - List of lists of images (multiple images per request)
    # See also python/sglang/srt/utils.py:load_image for more details.
    image_data: Optional[MultimodalDataInputFormat] = None
    # The video input. Like image data, it can be a file name, a url, or base64 encoded string.
    video_data: Optional[MultimodalDataInputFormat] = None
    # The audio input. Like image data, it can be a file name, a url, or base64 encoded string.
    audio_data: Optional[MultimodalDataInputFormat] = None
    # Placeholder token ID used to locate embedding override positions in input token IDs.
    embed_override_token_id: Optional[int] = None
    # Unresolved embedding overrides: per-input list of tensors.
    # Position resolution happens in the tokenizer manager after tokenization.
    # Shape: [num_inputs][num_replacements] where each entry is a torch.Tensor of [hidden_size].
    # Per-input entry may be None when only some inputs in a batch need overrides.
    # Runtime type: Optional[List[Optional[List[torch.Tensor]]]]
    # Typed as Any to avoid Pydantic/FastAPI schema errors (contains torch.Tensor).
    embed_overrides: Any = None
    # Dummy sampling params for compatibility
    sampling_params: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None
    # Whether to log metrics for this request (e.g. health_generate calls do not log metrics)
    log_metrics: bool = True
    # The modalities of the image data [image, multi-images, video]
    modalities: Optional[List[str]] = None
    # For cross-encoder requests
    is_cross_encoder_request: bool = False
    # The path to the LoRA adaptors
    lora_path: Optional[Union[List[Optional[str]], str]] = None
    # The uid of LoRA adaptors, should be initialized by tokenizer manager
    lora_id: Optional[Union[List[Optional[str]], str]] = None
    # {lora_name: disk path}: backfill source when this engine does not hold the adapter
    lora_backfill_paths: Optional[Dict[str, str]] = None
    # Resolved embedding overrides with positions (set by tokenizer manager or score mixin).
    # Runtime type: Optional[Union[PositionalEmbeds, List[Optional[PositionalEmbeds]]]]
    positional_embed_overrides: Any = None
    # Routing key for routing-key schedule policy
    routing_key: Optional[str] = None
    # Internal IPC endpoint of the HTTP/tokenizer worker that owns this request.
    # Used to route outputs back in multi-tokenizer mode.
    http_worker_ipc: Optional[str] = field(default=None, kw_only=True)

    # For background responses (OpenAI responses API)
    background: bool = False

    # Priority for the request
    priority: Optional[int] = None

    # The number of dimensions the resulting output embeddings should have. It is applicable for Matryoshka Embeddings.
    dimensions: Optional[int] = None
    # "float" (default / None) returns list[float]; "tensor" returns the raw
    # torch.Tensor at the engine's native compute dtype.
    encoding_format: Optional[str] = None
    # Request-scoped embedding input budget. None preserves legacy/native behavior.
    # Applied after multimodal processing, before the request reaches the scheduler.
    embedding_truncate: Optional[Literal["END", "START", "NONE"]] = None
    embedding_max_tokens: Optional[int] = None
    # Templates already contain special tokens; raw text keeps tokenizer defaults.
    embedding_add_special_tokens: Optional[bool] = None
    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False
    # Whether to return prompt token IDs without computing logprobs
    return_prompt_token_ids: bool = False

    # Propagates trace context via Engine.encode/async_encode
    external_trace_header: Optional[Dict[str, Any]] = None
    received_time: Optional[float] = None

    # Pre-computed delimiter indices for multi-item scoring.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    multi_item_delimiter_indices: Optional[Union[List[List[int]], List[int]]] = None

    # Token positions the pooler reads out AT (head / hidden states), instead of
    # the default LAST/CLS pooling. Generic multi-position primitive (setwise
    # scoring today). Unlike MIS, pooling is AT the position (no delimiter - 1).
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    token_indices_to_pool: Optional[Union[List[List[int]], List[int]]] = None

    # Question and option spans that a Clef checkpoint's joint schema head
    # scores, as packed by layers.joint_schema_head.pack_decision_layout.
    # Batch-level: List[List[int]] (one per request). After __getitem__: List[int].
    decision_layout: Optional[Union[List[List[int]], List[int]]] = None

    def regenerate_rid(self):
        """Generate a new request ID and return it."""
        if isinstance(self.rid, list):
            self.rid = [uuid.uuid4().hex for _ in range(len(self.rid))]
        else:
            self.rid = uuid.uuid4().hex
        return self.rid

    def _validate_rid_uniqueness(self):
        """Validate that request IDs within a batch are unique."""
        if isinstance(self.rid, list) and len(set(self.rid)) != len(self.rid):
            counts = Counter(self.rid)
            duplicates = [rid for rid, count in counts.items() if count > 1]
            raise ValueError(
                f"Duplicate request IDs detected within the request: {duplicates}"
            )

    def normalize_batch_and_arguments(self):
        # at least one of text, input_ids, image, video, or audio should be provided
        if (
            self.text is None
            and self.input_ids is None
            and self.image_data is None
            and self.video_data is None
            and self.audio_data is None
        ):
            raise ValueError(
                "At least one of text, input_ids, image, video, or audio should be provided"
            )

        # text and input_ids cannot be provided at the same time
        if self.text is not None and self.input_ids is not None:
            raise ValueError("text and input_ids cannot be provided at the same time")

        # Derive the batch size
        self.batch_size = 0
        self.is_single = True

        # check the batch size of text
        if self.text is not None:
            if isinstance(self.text, list):
                self.batch_size = len(self.text)
                self.is_single = False
            else:
                self.batch_size = 1
        elif self.input_ids is not None:
            if isinstance(self.input_ids[0], list):
                self.batch_size = len(self.input_ids)
                self.is_single = False
            else:
                self.batch_size = 1
        else:
            # Without text, a flat media list is one request carrying all items
            # (the HF processor reading); only a list of per-request lists is a batch.
            media = next(
                data
                for data in (self.image_data, self.video_data, self.audio_data)
                if data is not None
            )
            if (
                isinstance(media, list)
                and len(media) > 0
                and all(isinstance(item, list) for item in media)
            ):
                self.batch_size = len(media)
                self.is_single = False
            else:
                self.batch_size = 1
                self.is_single = True

        if not self.is_single:
            self._validate_mm_batch_lengths()

        # Fill in default arguments
        if self.is_single:
            if self.rid is None:
                self.rid = uuid.uuid4().hex
            elif not isinstance(self.rid, str):
                raise ValueError("rid should be a string for a single request.")
            if self.sampling_params is None:
                self.sampling_params = {}
            else:
                self.sampling_params = self.sampling_params.copy()
            self.sampling_params["max_new_tokens"] = 0
        else:
            if self.rid is None:
                self.rid = [uuid.uuid4().hex for _ in range(self.batch_size)]
            elif isinstance(self.rid, str):
                self.rid = expand_base_rid(self.rid, self.batch_size)
            else:
                assert isinstance(self.rid, list), "The rid should be a list."

            if self.sampling_params is None:
                self.sampling_params = [{} for _ in range(self.batch_size)]
            elif isinstance(self.sampling_params, dict):
                self.sampling_params = [
                    self.sampling_params.copy() for _ in range(self.batch_size)
                ]
            else:
                self.sampling_params = [
                    params.copy() for params in self.sampling_params
                ]
            for i in range(self.batch_size):
                self.sampling_params[i]["max_new_tokens"] = 0

            self._normalize_lora_paths(self.batch_size)

        self.__dict__.pop("_sub_obj_cache", None)
        self._validate_rid_uniqueness()

    def _validate_mm_batch_lengths(self):
        # A scalar media item is broadcast to every request; a list is per-request.
        for field_name, data in (
            ("image_data", self.image_data),
            ("video_data", self.video_data),
            ("audio_data", self.audio_data),
        ):
            if isinstance(data, list) and len(data) != self.batch_size:
                raise ValueError(
                    f"{field_name} has {len(data)} entries but the batch has "
                    f"{self.batch_size} requests; pass one entry (or None) per request."
                )

    def _normalize_lora_paths(self, num):
        """Normalize LoRA paths for batch processing."""
        if self.lora_path is not None:
            if isinstance(self.lora_path, str):
                self.lora_path = [self.lora_path] * num
            elif isinstance(self.lora_path, list):
                if len(self.lora_path) != num:
                    raise ValueError(
                        f"lora_path list length ({len(self.lora_path)}) must match batch size ({num})"
                    )
            else:
                raise ValueError("lora_path should be a list or a string.")

    def contains_mm_input(self) -> bool:
        return (
            has_valid_data(self.image_data)
            or has_valid_data(self.video_data)
            or has_valid_data(self.audio_data)
        )

    def _get_positional_embed_overrides_item(
        self, i: int
    ) -> Optional[PositionalEmbeds]:
        """Extract the i-th item from positional_embed_overrides."""
        if self.positional_embed_overrides is None:
            return None
        if isinstance(self.positional_embed_overrides, PositionalEmbeds):
            return self.positional_embed_overrides
        return self.positional_embed_overrides[i]

    def __getitem__(self, i):
        # Cache sub-objects so that repeated obj[i] calls return the same instance.
        cache = self.__dict__.setdefault("_sub_obj_cache", {})
        if i in cache:
            return cache[i]

        # Lengths were checked in _validate_mm_batch_lengths; scalars broadcast.
        image_item = (
            self.image_data[i] if isinstance(self.image_data, list) else self.image_data
        )
        video_item = (
            self.video_data[i] if isinstance(self.video_data, list) else self.video_data
        )
        audio_item = (
            self.audio_data[i] if isinstance(self.audio_data, list) else self.audio_data
        )

        if self.is_cross_encoder_request:
            sub = EmbeddingReqInput(
                rid=self.rid[i],
                text=[self.text[i]] if self.text is not None else None,
                sampling_params=self.sampling_params[i],
                is_cross_encoder_request=True,
                lora_path=self.lora_path[i] if self.lora_path is not None else None,
                lora_id=self.lora_id[i] if self.lora_id is not None else None,
                positional_embed_overrides=self._get_positional_embed_overrides_item(i),
                http_worker_ipc=self.http_worker_ipc,
                priority=self.priority,
                embedding_truncate=self.embedding_truncate,
                embedding_max_tokens=self.embedding_max_tokens,
                embedding_add_special_tokens=self.embedding_add_special_tokens,
                return_pooled_hidden_states=self.return_pooled_hidden_states,
                return_prompt_token_ids=self.return_prompt_token_ids,
                encoding_format=self.encoding_format,
                multi_item_delimiter_indices=(
                    self.multi_item_delimiter_indices[i]
                    if self.multi_item_delimiter_indices is not None
                    else None
                ),
                token_indices_to_pool=(
                    self.token_indices_to_pool[i]
                    if self.token_indices_to_pool is not None
                    else None
                ),
            )
        else:
            sub = EmbeddingReqInput(
                rid=self.rid[i],
                text=self.text[i] if self.text is not None else None,
                input_ids=self.input_ids[i] if self.input_ids is not None else None,
                image_data=image_item,
                video_data=video_item,
                audio_data=audio_item,
                embed_override_token_id=self.embed_override_token_id,
                embed_overrides=(
                    self.embed_overrides[i]
                    if self.embed_overrides is not None
                    else None
                ),
                sampling_params=self.sampling_params[i],
                lora_path=self.lora_path[i] if self.lora_path is not None else None,
                lora_id=self.lora_id[i] if self.lora_id is not None else None,
                positional_embed_overrides=self._get_positional_embed_overrides_item(i),
                http_worker_ipc=self.http_worker_ipc,
                priority=self.priority,
                embedding_truncate=self.embedding_truncate,
                embedding_max_tokens=self.embedding_max_tokens,
                embedding_add_special_tokens=self.embedding_add_special_tokens,
                dimensions=self.dimensions,
                encoding_format=self.encoding_format,
                return_pooled_hidden_states=self.return_pooled_hidden_states,
                return_prompt_token_ids=self.return_prompt_token_ids,
                external_trace_header=self.external_trace_header,
                received_time=self.received_time,
                multi_item_delimiter_indices=(
                    self.multi_item_delimiter_indices[i]
                    if self.multi_item_delimiter_indices is not None
                    else None
                ),
                token_indices_to_pool=(
                    self.token_indices_to_pool[i]
                    if self.token_indices_to_pool is not None
                    else None
                ),
                decision_layout=(
                    self.decision_layout[i]
                    if self.decision_layout is not None
                    else None
                ),
            )
        cache[i] = sub
        return sub


class TokenizedEmbeddingReqInput(BaseReq, kw_only=True):
    input_text: Optional[Union[str, List[Union[str, List[str]]]]]
    # The input token ids
    input_ids: Optional[array]  # array[int]
    # The multimodal inputs
    mm_inputs: Optional[Union[MultimodalProcessorOutput, msgspec.msgpack.Ext]]
    # The token type ids
    token_type_ids: Optional[List[int]]
    # Dummy sampling params for compatibility
    sampling_params: SamplingParams
    # LoRA related
    lora_id: Optional[str] = None  # None means just use the base model
    # Embedding overrides to place at specific token positions.
    positional_embed_overrides: Optional[PositionalEmbeds] = None
    # For DP routing
    routed_dp_rank: Optional[int] = None
    # Priority for the request
    priority: Optional[int] = None
    # The number of dimensions the resulting output embeddings should have. It is applicable for Matryoshka Embeddings.
    dimensions: Optional[int] = None
    # Encoding format for the returned embedding. See EmbeddingReqInput.
    encoding_format: Optional[str] = None
    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False
    # Pre-computed delimiter indices for multi-item scoring
    multi_item_delimiter_indices: Optional[List[int]] = None
    # Token positions for setwise pooling readout
    token_indices_to_pool: Optional[List[int]] = None
    # Question and option spans for a joint schema head
    decision_layout: Optional[List[int]] = None
    # For observability
    # Pickled Optional[Union[APIServerReqTimeStats, DPControllerReqTimeStats]]
    time_stats: Optional[PickleWrapper] = None
    # LoRA adapter name; KV events namespace this request's blocks by it.
    lora_name: Optional[str] = None

    def wrap_pickle_fields(self):
        self.mm_inputs = encode_object_fields(self.mm_inputs)
        self.positional_embed_overrides = encode_object_fields(
            self.positional_embed_overrides
        )
        self.time_stats = wrap_as_pickle(self.time_stats)

    def unwrap_pickle_fields(self):
        self.mm_inputs = decode_object_fields(self.mm_inputs)
        self.positional_embed_overrides = decode_object_fields(
            self.positional_embed_overrides
        )
        self.time_stats = unwrap_from_pickle(self.time_stats)


class BatchTokenizedEmbeddingReqInput(BaseBatchReq, kw_only=True):
    # The batch of tokenized embedding requests
    # Routing for request i is batch[i].http_worker_ipc, not http_worker_ipcs[i].
    batch: List[TokenizedEmbeddingReqInput]

    def __len__(self):
        return len(self.batch)

    def __getitem__(self, i):
        return self.batch[i]

    def __iter__(self):
        return iter(self.batch)


def tokenized_requests(obj: Any) -> tuple:
    """The tokenized generation or embedding requests ``obj`` carries: itself,
    a batch's members, or none for anything else."""
    if isinstance(obj, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
        return (obj,)
    if isinstance(
        obj, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
    ):
        return tuple(obj)
    return ()


def num_input_tokens(req: Any) -> int:
    """A tokenized request's input length: its input ids or, for a generation
    given as embeddings, its embedding rows."""
    if req.input_ids is not None:
        return len(req.input_ids)
    if isinstance(req, TokenizedGenerateReqInput) and req.input_embeds is not None:
        return len(req.input_embeds)
    return 0


TokenLogprobValues = Optional[List[Optional[List[Optional[float]]]]]
TokenLogprobIndices = Optional[List[Optional[List[Optional[int]]]]]
TopLogprobValues = Optional[List[Optional[List[Optional[List[float]]]]]]
TopLogprobIndices = Optional[List[Optional[List[Optional[List[int]]]]]]
TokenIdsLogprobValues = Optional[List[Optional[List[Optional[List[float]]]]]]
TokenIdsLogprobIndices = Optional[List[Optional[List[Optional[List[int]]]]]]
HiddenStateChunk = List[Optional[Union[float, List[float]]]]
# A row is one vector for return_hidden_states="last", else a list of chunks.
OutputHiddenStates = Optional[
    List[Optional[List[Optional[Union[float, HiddenStateChunk]]]]]
]
CachedTokensDetails = Dict[str, Union[int, str]]
# Serialized form of BaseFinishReason.to_json() — all values are primitives,
# except a length finish's ignored_stop object.
FinishReasonDict = Dict[str, Optional[Union[str, int, List[int], Dict[str, int]]]]


class RequestOutputStats(
    msgspec.Struct, frozen=True, kw_only=True, array_like=True, gc=False
):
    """A request's output values that change only at a few points. Sent on its
    first output, its first after each retraction, and its finished row; a value
    that changes at any other time shows only on the finished output."""

    prompt_tokens: int
    cached_tokens: int
    cached_tokens_details: Optional[CachedTokensDetails]
    retraction_count: int
    image_tokens: int
    audio_tokens: int
    video_tokens: int
    # None when metrics are off, for embedding, or when the request's own are off.
    time_stats: Optional[SchedulerOutputTimeStats]
    spec_target_only_ct: int = 0


def flat_top_logprobs_layout(
    top_logprobs_val: List[Optional[List[float]]], top_logprobs_num: int
) -> Tuple[int, int]:
    """(null_prefix, k) of nested per-position top logprob rows in the flat format.

    Raises ValueError when the rows are not representable by (shape,
    null_prefix): interior nulls or ragged k, e.g. multi-item scoring.
    """
    num_rows = len(top_logprobs_val)
    null_prefix = 0
    while null_prefix < num_rows and not top_logprobs_val[null_prefix]:
        null_prefix += 1
    val_rows = top_logprobs_val[null_prefix:]
    k = len(val_rows[0]) if val_rows else top_logprobs_num
    for offset, row in enumerate(val_rows):
        if row is None or len(row) != k:
            raise ValueError(
                "Flat top logprobs require rectangular rows with nulls only in "
                f"the leading prefix; row {null_prefix + offset} "
                f"has {None if row is None else len(row)} entries (expected {k})."
            )
    return null_prefix, k


def build_flat_top_logprobs_arrays(
    top_logprobs_val: List[Optional[List[float]]],
    top_logprobs_idx: List[Optional[List[int]]],
    top_logprobs_num: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Convert nested per-position top logprob rows (prompt or output) into
    the flat arrays of the flat raw top logprob response format.

    Returns (float32 values [rows, k], int32 token ids [rows, k],
    null_prefix). The leading null rows are counted into null_prefix and
    excluded from the arrays; see `flat_top_logprobs_layout` for the rows
    that raise ValueError.
    """
    null_prefix, k = flat_top_logprobs_layout(top_logprobs_val, top_logprobs_num)
    val_rows = top_logprobs_val[null_prefix:]
    idx_rows = top_logprobs_idx[null_prefix:]
    val_arr = np.asarray(val_rows, dtype=np.float32).reshape(len(val_rows), k)
    idx_arr = np.asarray(idx_rows, dtype=np.int32).reshape(len(idx_rows), k)
    return val_arr, idx_arr, null_prefix


class BatchTokenIDOutput(BaseBatchReq, kw_only=True):
    # http_worker_ipcs: by row, the route the row carries, else None to use its
    # stored DetokenizeHeader's. Every row carries one under OutputSink.TOKENIZER,
    # finished rows under DETOKENIZER, none under RUST; the field is None when no
    # row carries one, except on an idle TOKENIZER batch, which sends [].

    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # All rows' new output ids in row order; row i's are
    # output_ids_flat[output_ids_offsets[i] : output_ids_offsets[i + 1]]
    # (see row_output_ids).
    output_ids_flat: array  # array[int]
    output_ids_offsets: List[int]
    # By row, the request's DetokenizeHeader on its first output, else None;
    # the whole field is None when no row carries one.
    detokenize_headers: Optional[List[Optional[DetokenizeHeader]]] = None

    # Token counts
    reasoning_tokens: List[int]
    completion_tokens: List[int]

    # Logprobs
    input_token_logprobs_val: TokenLogprobValues
    input_token_logprobs_idx: TokenLogprobIndices
    output_token_logprobs_val: TokenLogprobValues
    output_token_logprobs_idx: TokenLogprobIndices
    input_top_logprobs_val: TopLogprobValues
    input_top_logprobs_idx: TopLogprobIndices
    output_top_logprobs_val: TopLogprobValues
    output_top_logprobs_idx: TopLogprobIndices
    input_token_ids_logprobs_val: TokenIdsLogprobValues
    input_token_ids_logprobs_idx: TokenIdsLogprobIndices
    output_token_ids_logprobs_val: TokenIdsLogprobValues
    output_token_ids_logprobs_idx: TokenIdsLogprobIndices
    output_token_entropy_val: Optional[List[Optional[float]]]
    output_token_sampling_mask: Optional[List[Optional[SamplingMaskChunk]]]

    # Hidden states
    output_hidden_states: OutputHiddenStates

    # Per-request routed experts (input + output tokens), numpy of shape
    # (token, layer, top_k). DetokenizerManager encodes them (routed_experts_codec)
    # into BatchStrOutput unless --output-store-backend is set (see
    # routed_experts_raw); on the skip_tokenizer_init path the scheduler sends this
    # straight to TokenizerManager, which encodes on demand.
    routed_experts: Optional[List[Optional[np.ndarray]]]

    indexer_topk: Optional[List[Optional[torch.Tensor]]]

    # The information of placeholder tokens (e.g., image token)
    # idx is the index of the token in the prompt after expansion.
    # val is the length of padded tokens after expansion.
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # Per-item beam carrier; None entries are non-beam items in a mixed
    # batch (the whole field is None when the batch has no beam item).
    beam_search_output: Optional[List[Optional[BeamSearchOutput]]] = None

    weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None
    prefill_weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None

    # The trainer step id. Used to know which step's weights are used for sampling.
    token_steps: Optional[List[List[int]]] = None

    # Customized info
    customized_info: Optional[PickleWrapper] = None
    # DP rank of the scheduler that processed each request
    dp_ranks: Optional[List[Optional[int]]] = None

    # Per row: the request's stats when due (see RequestOutputStats), else
    # None; None when no row carries any.
    request_stats: Optional[List[Optional[RequestOutputStats]]] = None

    # Rust server mode only: per-step header columns of
    # `RustServer.push_generation`; None otherwise.
    prompt_tokens: Optional[List[int]] = None
    cached_tokens: Optional[List[int]] = None

    # Number of indexer layers, set when indexer_topk is non-empty. The
    # rollout-indexer-replay consumer needs the layer count to reshape the
    # flattened per-token topk back into (token, layer, topk).
    indexer_topk_num_layers: Optional[int] = None
    image_tokens: Optional[List[int]] = None
    audio_tokens: Optional[List[int]] = None
    video_tokens: Optional[List[int]] = None

    # Verify count: number of verification forward passes
    spec_verify_ct: Optional[List[int]] = None
    # Accepted drafts
    spec_num_correct_drafts: Optional[List[int]] = None
    spec_num_block_accept_tokens: Optional[List[int]] = None
    spec_num_cap_tokens: Optional[List[int]] = None
    # Acceptance histogram
    spec_correct_drafts_histogram: Optional[List[List[int]]] = None
    spec_cap_lens_histogram: Optional[List[List[int]]] = None

    # Scheduler-side flat assembly of prompt top logprobs for requests with
    # return_flat_raw_top_logprobs: float32 / int32 [rows, k] arrays plus the
    # leading-null count (see build_flat_top_logprobs_arrays). For such
    # requests the nested input_top_logprobs_val/idx entry is empty. None when
    # no request in the batch uses the flat format.
    input_top_logprobs_val_flat: Optional[List[Optional[np.ndarray]]] = None
    input_top_logprobs_idx_flat: Optional[List[Optional[np.ndarray]]] = None
    input_top_logprobs_flat_null_prefix: Optional[List[Optional[int]]] = None
    # float32 [rows, k] weights of the prompt top logprob candidates of
    # requests with an input candidate selector: one row per non-null entry.
    # None when no request in the batch has a selector.
    input_top_logprobs_weights: Optional[List[Optional[np.ndarray]]] = None

    # Routed-experts forcing counters per finished keyed request.
    routed_experts_forcing: Optional[List[Optional[dict]]] = None


class DetokenizeReleaseReq(BaseReq, kw_only=True):
    """Drops the detokenizer's state of a request that ended outside the output
    stream; sent on the output socket, so it follows the request's last row."""


class BatchStrOutput(BaseBatchReq, kw_only=True):
    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # The output decoded strings
    output_strs: List[str]
    # See BatchTokenIDOutput.output_ids_flat.
    output_ids_flat: array  # array[int]
    output_ids_offsets: List[int]

    # Token counts
    completion_tokens: List[int]
    reasoning_tokens: List[int]

    # Logprobs
    input_token_logprobs_val: TokenLogprobValues
    input_token_logprobs_idx: TokenLogprobIndices
    output_token_logprobs_val: TokenLogprobValues
    output_token_logprobs_idx: TokenLogprobIndices
    input_top_logprobs_val: TopLogprobValues
    input_top_logprobs_idx: TopLogprobIndices
    output_top_logprobs_val: TopLogprobValues
    output_top_logprobs_idx: TopLogprobIndices
    input_token_ids_logprobs_val: TokenIdsLogprobValues
    input_token_ids_logprobs_idx: TokenIdsLogprobIndices
    output_token_ids_logprobs_val: TokenIdsLogprobValues
    output_token_ids_logprobs_idx: TokenIdsLogprobIndices
    output_token_entropy_val: Optional[List[Optional[float]]]
    output_token_sampling_mask: Optional[List[Optional[SamplingMaskChunk]]]

    # Hidden states
    output_hidden_states: OutputHiddenStates

    # Per-request routed experts, base64-encoded by DetokenizerManager off the
    # tokenizer hot path; None with --output-store-backend (see routed_experts_raw).
    # Underlying tensor shape is (token, layer, top_k);
    # see BatchTokenIDOutput.routed_experts.
    routed_experts: Optional[List[Optional[str]]]

    indexer_topk: Optional[List[Optional[str]]]

    # The information of placeholder tokens (e.g., image token)
    # idx is the index of the token in the prompt after expansion.
    # val is the length of padded tokens after expansion.
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # Per-item beam carrier; None entries are non-beam items in a mixed
    # batch (the whole field is None when the batch has no beam item).
    beam_search_output: Optional[List[Optional[BeamSearchOutput]]] = None

    weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None
    prefill_weight_versions: Optional[List[Optional[WeightVersionSpans]]] = None

    # The trainer step id. Used to know which step's weights are used for sampling.
    token_steps: Optional[List[List[int]]] = None

    # Customized info
    customized_info: Optional[PickleWrapper] = None
    # DP rank of the scheduler that processed each request
    dp_ranks: Optional[List[Optional[int]]] = None

    # See BatchTokenIDOutput.request_stats.
    request_stats: Optional[List[Optional[RequestOutputStats]]] = None

    # Number of indexer layers, set when indexer_topk is non-empty (see
    # BatchTokenIDOutput.indexer_topk_num_layers).
    indexer_topk_num_layers: Optional[int] = None

    # Verify count: number of verification forward passes
    spec_verify_ct: Optional[List[int]] = None
    # Accepted drafts
    spec_num_correct_drafts: Optional[List[int]] = None
    spec_num_block_accept_tokens: Optional[List[int]] = None
    spec_num_cap_tokens: Optional[List[int]] = None
    # Acceptance histogram
    spec_correct_drafts_histogram: Optional[List[List[int]]] = None
    spec_cap_lens_histogram: Optional[List[List[int]]] = None

    # Detokenizer pass-through for the scheduler-side flat prompt top logprob
    # arrays; see BatchTokenIDOutput.input_top_logprobs_val_flat.
    input_top_logprobs_val_flat: Optional[List[Optional[np.ndarray]]] = None
    input_top_logprobs_idx_flat: Optional[List[Optional[np.ndarray]]] = None
    input_top_logprobs_flat_null_prefix: Optional[List[Optional[int]]] = None
    input_top_logprobs_weights: Optional[List[Optional[np.ndarray]]] = None

    # Unencoded routed_experts / indexer_topk, sent instead of the base64 fields when
    # --output-store-backend is set; TokenizerManager encodes them per request.
    routed_experts_raw: Optional[List[Optional[np.ndarray]]] = None
    indexer_topk_raw: Optional[List[Optional[torch.Tensor]]] = None
    # See BatchTokenIDOutput.routed_experts_forcing.
    routed_experts_forcing: Optional[List[Optional[dict]]] = None


def row_output_ids(output: Union[BatchTokenIDOutput, BatchStrOutput], i: int) -> array:
    """Row i's new output ids, sliced from the batch's flat column."""
    offsets = output.output_ids_offsets
    return output.output_ids_flat[offsets[i] : offsets[i + 1]]


def flatten_output_ids(rows: Iterable[Sequence[int]]) -> Tuple[array, List[int]]:
    """The (output_ids_flat, output_ids_offsets) columns of rows of output ids."""
    flat = array("q")
    offsets = [0]
    for ids in rows:
        flat.extend(ids)
        offsets.append(len(flat))
    return flat, offsets


class BatchEmbeddingOutput(BaseBatchReq, kw_only=True):
    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
    # The output embedding
    embeddings: List[Union[List[Union[float, List[float]]], Dict[int, float], float]]
    # Tensor-format embeddings use a separate typed field because msgspec does not
    # allow a custom type such as torch.Tensor in a union with other value types.
    tensor_embeddings: Optional[List[Optional[torch.Tensor]]] = None
    # Each request is output once, so every row carries its stats.
    request_stats: List[RequestOutputStats]
    # Placeholder token info
    placeholder_tokens_idx: Optional[List[Optional[List[int]]]]
    placeholder_tokens_val: Optional[List[Optional[List[int]]]]

    # Optional pooled hidden states (pre-head transformer output).
    # Two IPC formats, disambiguated by len vs len(rids):
    #   Stacked:     [stacked_tensor(N, ...)] — len 1, reduces pickle overhead
    #   Non-stacked: [t0, t1, ..., tN]       — len N, when shapes differ or None entries exist
    pooled_hidden_states: Optional[List[Optional[torch.Tensor]]] = None


class ClearHiCacheReqInput(BaseReq, kw_only=True):
    pass


class ClearHiCacheReqOutput(BaseReq, kw_only=True):
    success: bool


class FlushCacheReqInput(BaseReq, kw_only=True):
    timeout_s: Optional[float] = None
    # Internal PP relay: PP0 asks the stages of this DP replica to vote.
    pp_probe: bool = False


class FlushCacheReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str = ""


class CheckpointReqType(Enum):
    # Also reports whether PREPARE would be refused, changing nothing.
    STATE = 1
    # Release the KV cache once the paused scheduler drains.
    PREPARE = 2
    RESTORE = 3


class CheckpointState(str, Enum):
    """Process checkpoint state of a scheduler. It serves only while RUNNING
    and may go through the cycle any number of times."""

    RUNNING = "running"
    PREPARING = "preparing"
    # Safe to capture.
    PREPARED = "prepared"
    # Only across ranks, while some restored and others are still prepared.
    RESTORING = "restoring"
    FAILED = "failed"


class CheckpointReqInput(BaseReq, kw_only=True):
    req_type: CheckpointReqType = CheckpointReqType.STATE
    # A step the first pipeline stage sends to every stage, not a caller's request.
    pp_probe: bool = False


class CheckpointReqOutput(BaseReq, kw_only=True):
    # False when the request was refused, with nothing changed.
    success: bool
    # Why it was refused, or why preparing or restoring failed.
    message: str = ""
    state: CheckpointState

    @staticmethod
    def merge(outputs: List[CheckpointReqOutput]) -> CheckpointReqOutput:
        """One output for several ranks, which may be mid-transition. Failed if
        any failed, otherwise the state all share or the transition."""
        states = {out.state for out in outputs}
        if CheckpointState.FAILED in states:
            state = CheckpointState.FAILED
        elif len(states) == 1:
            state = states.pop()
        elif CheckpointState.PREPARING in states:
            state = CheckpointState.PREPARING
        else:
            state = CheckpointState.RESTORING
        refused = [out for out in outputs if not out.success]
        message = next((out.message for out in refused or outputs if out.message), "")
        return CheckpointReqOutput(success=not refused, message=message, state=state)


class AddExternalCorpusReqInput(BaseReq, kw_only=True):
    corpus_id: Optional[str] = None
    file_path: Optional[str] = None
    documents: Optional[List[str]] = None
    token_chunks: Optional[List[List[int]]] = None


class AddExternalCorpusReqOutput(BaseReq, kw_only=True):
    success: bool
    corpus_id: str = ""
    message: str = ""
    loaded_token_count: int = 0


class RemoveExternalCorpusReqInput(BaseReq, kw_only=True):
    corpus_id: str


class RemoveExternalCorpusReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str = ""


class ListExternalCorporaReqInput(BaseReq, kw_only=True):
    pass


class ListExternalCorporaReqOutput(BaseReq, kw_only=True):
    success: bool
    corpus_token_counts: Dict[str, int] = msgspec.field(default_factory=dict)
    message: str = ""


class AttachHiCacheStorageReqInput(BaseReq, kw_only=True):
    """Dynamically attach (enable) HiCache storage backend at runtime.

    Note: `hicache_storage_backend_extra_config_json` is a JSON string. It may contain both:
    - backend-specific configs (e.g., mooncake master address)
    - prefetch-related knobs (prefetch_threshold, prefetch_timeout_*, hicache_storage_pass_prefix_keys)
    """

    hicache_storage_backend: str
    hicache_storage_backend_extra_config_json: Optional[str] = None
    hicache_storage_prefetch_policy: Optional[str] = None
    hicache_write_policy: Optional[str] = None


class AttachHiCacheStorageReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str = ""


class DetachHiCacheStorageReqInput(BaseReq, kw_only=True):
    """Dynamically detach (disable) HiCache storage backend at runtime."""

    pass


class DetachHiCacheStorageReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str = ""


class UpdateCacheLinkerReqInput(BaseReq, kw_only=True):
    attach: bool


class UpdateCacheLinkerReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str = ""


class PauseGenerationReqInput(BaseReq, kw_only=True):
    """
    Note that the PauseGenerationRequests is only supported in SGLang Server.
    abort: Abort and return all requests currently being processed.

    in_place: Pause the scheduler's event_loop from performing inference;
            only non-inference requests (e.g., control commands) will be handled.
            The requests in the engine will be paused and stay in the event_loop,
            then continue generation after continue_generation with the old kv cache.
            Note: In 'inplace' mode, flush_cache will fail if there are any requests
            in the running_batch.

    retract: Pause the scheduler's event loop from performing inference;
            only non-inference requests will be handled, and all currently running
            requests will be retracted back to the waiting_queue.
            Note: The KV cache can be flushed in this mode and will be automatically
            recomputed after continue_generation.
    """

    mode: Literal["abort", "retract", "in_place"] = "abort"
    control_id: Optional[str] = None


class ContinueGenerationReqInput(BaseReq, kw_only=True):
    # Call torch.cuda.empty_cache() before un-pausing. Returns blocks
    # cached by the PyTorch allocator (left over from transient allocs
    # during post-weight-update processing) back to the driver before
    # inference resumes, with no race against active streams. Set to
    # False to skip the empty_cache call.
    torch_empty_cache: bool = True
    control_id: Optional[str] = None


class TokenizerWorkerRegistrationReq(BaseReq, kw_only=True):
    """Sent by each tokenizer worker on startup to register its IPC name with the router."""

    worker_ipc_name: str


class PauseContinueBroadcastReq(BaseReq, kw_only=True):
    """Broadcast from router to all workers to set is_pause state."""

    is_pause: bool
    control_id: Optional[str] = None


class UpdateWeightFromDiskReqInput(BaseReq, kw_only=True):
    # The model path with the new weights
    model_path: str
    # The format to load the weights
    load_format: Optional[str] = None
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # Whether to update weights asynchronously
    is_async: bool = False
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False
    # Whether to keep the scheduler paused after weight update
    keep_pause: bool = False
    # Whether to recapture cuda graph after weight update
    recapture_cuda_graph: bool = False
    # The trainer step id. Used to know which step's weights are used for sampling.
    token_step: int = 0
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # Tensor metadata from the JSON request body, so it is already msgpack-native.
    manifest: Optional[Dict[str, Any]] = None


class UpdateWeightFromDiskReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str
    # Number of paused requests during weight sync.
    num_paused_requests: int = 0


class PullWeightsReqInput(BaseReq, kw_only=True):
    # Host-local checkpoint dir the pulled weights land in; seeded from the
    # server's model path when the published stream has no full version.
    local_checkpoint_dir: str
    # Shared dir the publisher writes weight_v{N:06d}/ version dirs under; each
    # version is a full HF checkpoint or a delta against the previous version.
    source_dir: str
    # The version to bring the local checkpoint up to.
    target_version: int
    # The publisher's stream target_version belongs to. A local checkpoint left
    # by another stream is re-seeded instead of compared by version number.
    stream_id: Optional[str] = None


class PullWeightsReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class UpdateWeightsFromDistributedReqInput(BaseReq, kw_only=True):
    names: List[str]
    dtypes: List[str]
    shapes: List[List[int]]
    # The group name
    group_name: str = "weight_update_group"
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # Optional format specification for loading
    load_format: Optional[str] = None
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


class UpdateWeightsFromDistributedReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class UpdateWeightsFromTensorReqInput(BaseReq, kw_only=True):
    """Internal IPC request for updating model weights from serialized tensors."""

    # Serialized named tensors, one per engine rank in world-rank order
    # (engine_world_rank), normalized to raw MultiprocessingSerializer
    # bytes before scheduler IPC. Python Engine callers construct this field
    # with bytes directly. FastAPI HTTP callers send base64 strings because JSON
    # has no bytes type; the Annotated Base64Bytes marker is used only by the
    # msgspec-to-Pydantic schema for the HTTP protocol to decode those strings.
    serialized_named_tensors: Annotated[List[bytes], Base64Bytes()]
    # Optional format specification for loading
    load_format: Optional[str] = None
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


class UpdateWeightsFromTensorReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class InitWeightsSendGroupForRemoteInstanceReqInput(BaseReq, kw_only=True):
    # The master address
    master_address: str
    # The ports for each rank's communication group
    ports: str
    # The rank in the communication group
    group_rank: int
    # The world size
    world_size: int
    # The group name
    group_name: str = "weight_send_group"
    # The backend
    backend: str = "nccl"


# Now UpdateWeightsFromIPCReqInput and UpdateWeightsFromIPCReqOutput
# are only used by Checkpoint Engine (https://github.com/MoonshotAI/checkpoint-engine)
class UpdateWeightsFromIPCReqInput(BaseReq, kw_only=True):
    # ZMQ socket paths for each device UUID
    zmq_handles: Dict[str, str]
    # Whether to flush cache after weight update
    flush_cache: bool = True
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


class UpdateWeightsFromIPCReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class InitWeightsSendGroupForRemoteInstanceReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class SendWeightsToRemoteInstanceReqInput(BaseReq, kw_only=True):
    # The master address
    master_address: str
    # The ports for each rank's communication group
    ports: str
    # The group name
    group_name: str = "weight_send_group"


class SendWeightsToRemoteInstanceReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class UpdateExpertBackupReq(BaseReq, kw_only=True):
    pass


class ExpertWeightPointer(msgspec.Struct, kw_only=True, array_like=True):
    # One expert weight's pointer + byte length in the DRAM backup buffer.
    # array_like: the map has tens of thousands of entries, so positional
    # encoding drops the repeated field names from the wire.
    weight_ptr: int
    byte_size: int


class BackupDramReq(BaseReq, kw_only=True):
    rank: int
    weight_pointer_map: Dict[str, ExpertWeightPointer]
    session_id: str
    buffer_size: int


class InitWeightsUpdateGroupReqInput(BaseReq, kw_only=True):
    # The master address
    master_address: str
    # The master port
    master_port: int
    # The rank offset
    rank_offset: int
    # The world size
    world_size: int
    # The group name
    group_name: str = "weight_update_group"
    # The backend
    backend: str = "nccl"


class InitWeightsUpdateGroupReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class DestroyWeightsUpdateGroupReqInput(BaseReq, kw_only=True):
    group_name: str = "weight_update_group"


class DestroyWeightsUpdateGroupReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class UpdateWeightVersionReqInput(BaseReq, kw_only=True):
    # The new weight version
    new_version: str
    # Whether to abort all running requests before updating
    abort_all_requests: bool = True


class UpdateWeightVersionReqOutput(BaseReq, kw_only=True):
    pass


class GetWeightsByNameReqInput(BaseReq, kw_only=True):
    name: str
    truncate_size: int = 100


class GetWeightsByNameReqOutput(BaseReq, kw_only=True):
    # A flat List[float] or a per-row List[List[float]]. The union is on the
    # element: Union[List[float], List[List[float]]] is invalid msgspec.
    parameter: Optional[List[Union[float, List[float]]]]


class ReleaseMemoryOccupationReqInput(BaseReq, kw_only=True):
    # Optional tags to identify the memory region, which is primarily used for RL
    # Currently we only support `weights` and `kv_cache`
    tags: Optional[List[str]] = None


class ReleaseMemoryOccupationReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class ResumeMemoryOccupationReqInput(BaseReq, kw_only=True):
    # Optional tags to identify the memory region, which is primarily used for RL
    # Currently we only support `weights` and `kv_cache`
    tags: Optional[List[str]] = None


class ResumeMemoryOccupationReqOutput(BaseReq, kw_only=True):
    pass


class BeginWeightUpdateReqInput(BaseReq, kw_only=True):
    """Open a weight-update session: restore in-place-packed weights so new ones can load."""

    selector: Literal["target", "draft", "all"] = "all"
    # Session scope: False = no base bytes will land this session (adapter-only
    # sync), so the quant unpack/repack round-trip is skipped and a base-named
    # tensor arriving in-session is an error.
    sync_base: bool = True


class BeginWeightUpdateReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class EndWeightUpdateReqInput(BaseReq, kw_only=True):
    """Close the weight-update session opened by BeginWeightUpdateReqInput:
    re-finalize base weights (sync_base sessions only) and apply the streamed
    LoRA stash accumulated by update_weights_from_* during the session."""

    # {lora_name: {hf_key: sha256}}; when set, each stashed adapter is verified
    # (set equality + per-tensor checksum) before it is applied.
    expected_lora_checksums: Optional[Dict[str, Dict[str, str]]] = None
    # discard the streamed LoRA stash and deferred publications; in-place base writes are not rolled back
    abort: bool = False


class EndWeightUpdateReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class PluginWeightUpdateReqInput(BaseReq, kw_only=True):
    """Receive weights through a platform transport and load them, as
    UpdateWeightsFromDistributedReqInput does over a torch.distributed group."""

    # a key of SRTPlatform.get_weight_update_handlers()
    handler: str
    # what the transport needs to receive this bucket, e.g. names, dtypes, shapes, sources
    payload: Dict[str, Any] = {}
    # Whether to flush the cache after updating weights
    flush_cache: bool = True
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False
    # Optional: Update weight version along with weights
    weight_version: Optional[str] = None
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    # Whether to call torch.cuda.empty_cache() during flush
    torch_empty_cache: bool = False


class PluginWeightUpdateReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str
    # how many tensors each TP rank received, in rank order; load_weights skips names the
    # model does not know, so this is not a count of parameters written
    received_tensor_counts: List[int] = []

    @classmethod
    def merged(cls, replies: List[PluginWeightUpdateReqOutput]):
        """One reply per attention-DP leader; all must succeed.

        Every leader gathered the same TP-wide counts, so the first reply's stand.
        """
        success = all(reply.success for reply in replies)
        return cls(
            success=success,
            message=" | ".join(reply.message for reply in replies),
            received_tensor_counts=replies[0].received_tensor_counts if success else [],
        )


class CheckWeightsReqInput(BaseReq, kw_only=True):
    action: str = "checksum"
    allow_quant_error: bool = False
    # Substrings of tensor names to exclude from reset/compare/checksum.
    skip_tensor_list: Optional[List[str]] = None
    # which runners the op applies to
    selector: Literal["target", "draft", "all"] = "all"
    names: Optional[List[str]] = None


# Wire versions of the pydantic ParallelismInfo/ChecksumInfo in
# sglang.srt.model_executor.weight_checker. Not array_like: the payload is read by field
# name and re-serialized to JSON, so it must stay a {field: value} map.
class ParallelismInfo(msgspec.Struct, kw_only=True):
    # "target", or a draft role such as "draft" / "draft_step_0"
    role: str
    tp_rank: int
    tp_size: int
    dp_rank: int
    dp_size: int
    pp_rank: int
    pp_size: int
    rank: int
    size: int


class ChecksumInfo(msgspec.Struct, kw_only=True):
    checksums: Dict[str, str]
    per_gpu_checksum: str
    # one entry per role (target plus each draft runner); all share the GPU rank
    parallelism_info: List[ParallelismInfo]


class CheckWeightsReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str
    # One ChecksumInfo per rank that ran the request in the same step: the TP
    # group, or the DP shard under local control broadcast. Always a list.
    payload: Optional[List[ChecksumInfo]] = None


class SlowDownReqInput(BaseReq, kw_only=True):
    forward_sleep_time: Optional[float]


class SlowDownReqOutput(BaseReq, kw_only=True):
    pass


class PdRoleSwitchReqInput(BaseReq, kw_only=True):
    # Target role; "" is an invalid sentinel rejected by the handler.
    new_role: Literal["prefill", "decode", ""] = ""
    # Optional decode bs to capture on a flip to decode (capture-to-fit);
    # None uses the server's configured decode bs list.
    decode_cuda_graph_bs: Optional[List[int]] = None
    # Measured graph footprint from a matching decode peer.
    decode_cuda_graph_memory_gb: Optional[float] = None
    # Internal preflight across DP workers; does not change roles.
    prepare_only: bool = False


class PdRoleSwitchReqOutput(BaseReq, kw_only=True):
    success: bool = False
    message: str = ""
    old_role: str = ""
    new_role: str = ""
    safe_to_restore: bool = False


class AbortReq(BaseReq, kw_only=True):
    # Whether to abort all requests
    abort_all: bool = False
    # The finished reason data (from BaseFinishReason.to_json())
    finished_reason: Optional[FinishReasonDict] = None
    abort_message: Optional[str] = None
    weight_versions: Optional[WeightVersionSpans] = None
    prefill_weight_versions: Optional[WeightVersionSpans] = None
    # The sending tokenizer worker does not hold this rid; read only by the router.
    from_non_owner: bool = False
    # Treat ``rid`` as a namespace prefix. Note this only relaxes the
    # tokenizer-side gate (which otherwise requires an exact live rid, with a
    # single tokenizer worker): once the request reaches the scheduler,
    # matching is prefix-based (``rid.startswith``) regardless of this flag,
    # because batch requests derive child rids as ``f"{rid}_{i}"`` and an
    # abort for the parent rid must cover them.
    prefix: bool = False

    def __post_init__(self):
        # FIXME: This is a hack to keep the same with the old code
        if self.rid is None:
            self.rid = ""

    def matches(self, rid: str) -> bool:
        """Whether this abort targets the request `rid`."""
        return self.abort_all or rid.startswith(self.rid)


class EncoderDispatchErrorReq(BaseReq, kw_only=True):
    """Tokenizer-to-scheduler failure for one EPD encoder dispatch."""

    error_msg: str
    error_code: int


class ActiveRanksOutput(BaseReq, kw_only=True):
    status: List[bool]


class ElasticScaleUpdateReq(BaseReq, kw_only=True):
    """Report scale completion in physical EP and logical DP-slot units."""

    success: bool
    # Public Elastic EP state remains physical.
    effective_ep_size: int
    # DPC capacity and worker activation use logical DP slots.
    slot_offset: int = 0
    slot_count: int = 0
    direction: str = "grow"  # "grow" adds DPC routing slots; "shrink" removes them.
    error: Optional[str] = None


class ElasticDrainClearReq(BaseReq, kw_only=True):
    """Tell the DPC to route to the retiring slots again: the shrink is off."""


class ScaleElasticEPReqInput(BaseReq, kw_only=True):
    """Request to scale EP by changing the effective EP size (dp_attention mode)."""

    new_ep_size: int
    operation_id: Optional[str] = None  # Caller tag echoed by /is_scaling_elastic_ep.


class ScaleElasticEPReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str
    old_ep_size: int = 0
    new_ep_size: int = 0
    pending_ep_size: Optional[int] = None
    scale_phase: str = "idle"
    required_ep_size: Optional[int] = None  # Width a waiting recover joiner sized for.
    retry_when_joiner_announces: bool = False  # No joiner announced yet; resend later.


class ElasticControlOutput(BaseReq, kw_only=True):
    """A control reply stamped with its sender's DP rank, so a fan-out that narrows
    mid-call can drop the replies retirees sent and wait on the survivors."""

    sender_dp_rank: int
    payload: PickleWrapper


class GetInternalStateReq(BaseReq, kw_only=True):
    pass


class GetInternalStateReqOutput(BaseReq, kw_only=True):
    # A vars() dump of ServerArgs, left untyped because a struct would drift. The
    # producer sanitizes it with msgspec_to_builtins so every value is
    # msgpack-native.
    internal_state: Dict[str, Any]


class SetInternalStateReq(BaseReq, kw_only=True):
    # Only numeric scheduler knobs are accepted (see Scheduler.set_internal_state);
    # None resets a knob that takes it, such as max_running_requests_cap.
    server_args: Dict[str, Optional[Union[int, float]]]


class SetInternalStateReqOutput(BaseReq, kw_only=True):
    updated: bool


class GetHiCacheL3LayoutReq(BaseReq, kw_only=True):
    pass


class GetHiCacheL3LayoutReqOutput(BaseReq, kw_only=True):
    """Carry the L3 availability envelope, including explicit disabled replies."""

    # Untyped on purpose, like GetInternalStateReqOutput: the layout dict is
    # sanitized with msgspec_to_builtins and can evolve without a migration.
    layout: Dict[str, Any]


class ProfileReqType(Enum):
    START_PROFILE = 1
    STOP_PROFILE = 2


class ProfileReq(BaseReq, kw_only=True):
    req_type: ProfileReqType = ProfileReqType.START_PROFILE
    # The output directory
    output_dir: Optional[str] = None
    # Specify the steps to start the profiling
    start_step: Optional[int] = None
    # If set, it profile as many as this number of steps.
    # If it is set, profiling is automatically stopped after this step, and
    # the caller doesn't need to run stop_profile.
    num_steps: Optional[int] = None
    # The activities to record. The choices are ["CPU", "GPU", "MEM", "CUDA_PROFILER", "ROCPROF", "RPD"]
    activities: Optional[List[str]] = None
    # Whether profile by stages (e.g., prefill and decode) separately
    profile_by_stage: bool = False
    # Whether to record source information (file and line number) for the ops.
    with_stack: Optional[bool] = None
    # Whether to save information about operator’s input shapes.
    record_shapes: Optional[bool] = None
    profile_id: Optional[str] = None
    # Merge profiles from all ranks into a single trace
    merge_profiles: bool = False
    # The prefix of the profile filenames
    profile_prefix: Optional[str] = None
    # Only profile these stages and ignore others
    profile_stages: Optional[List[str]] = None
    # Add iteration-level annotations (KV / request aggregates) for roofline-style analysis
    detailed_annotations: bool = False


class ProfileReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class FreezeGCReq(BaseReq, kw_only=True):
    gc_threshold: Optional[List[int]] = None


class ControlAckOutput(BaseReq, kw_only=True):
    """The reply for a control request whose handler returns nothing
    (pause/continue generation, freeze_gc, configure_logging, close_session).
    Sent only to the Rust frontend, which waits for one reply per control
    request; the Python TokenizerManager fire-and-forgets these."""

    success: bool = True


class ShutdownReq(BaseReq, kw_only=True):
    # Broadcast across TP ranks via the normal recv path, so all ranks break
    # the scheduler loop on the same iteration.
    pass


class ConfigureLoggingReq(BaseReq, kw_only=True):
    log_requests: Optional[bool] = None
    log_requests_level: Optional[int] = None
    log_requests_format: Optional[str] = None
    log_level: Optional[str] = None
    dump_requests_folder: Optional[str] = None
    dump_requests_threshold: Optional[int] = None
    crash_dump_folder: Optional[str] = None
    dump_requests_exclude_meta_keys: Optional[List[str]] = None


class OpenSessionReqInput(BaseReq, kw_only=True):
    capacity_of_str_len: int
    session_id: Optional[str] = None
    streaming: Optional[bool] = None
    timeout: Optional[float] = None
    attention_eviction: bool = False


class CloseSessionReqInput(BaseReq, kw_only=True):
    session_id: str


class ReleaseUocrDocReqInput(BaseReq, kw_only=True):
    """Free the KV a split document retained for its next window."""

    doc_id: str


class OpenSessionReqOutput(BaseReq, kw_only=True):
    session_id: Optional[str]
    success: bool


class HealthCheckOutput(BaseReq, kw_only=True):
    pass


class ExpertDistributionReqType(Enum):
    START_RECORD = 1
    STOP_RECORD = 2
    DUMP_RECORD = 3


class ExpertDistributionReq(BaseReq, kw_only=True):
    action: ExpertDistributionReqType


class ExpertDistributionReqOutput(BaseReq, kw_only=True):
    pass


class Function(msgspec.Struct, kw_only=True, array_like=True):
    description: Optional[str] = None
    name: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        return msgspec_struct_pydantic_core_schema(cls, handler)


class Tool(msgspec.Struct, kw_only=True, array_like=True):
    function: Function
    type: str = "function"

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        return msgspec_struct_pydantic_core_schema(cls, handler)


class ParseFunctionCallReq(BaseReq, kw_only=True):
    text: str  # The text to parse.
    tools: List[Tool] = msgspec.field(
        default_factory=list
    )  # A list of available function tools (name, parameters, etc.).
    tool_call_parser: Optional[str] = (
        None  # Specify the parser type, e.g. 'llama3', 'qwen', or 'mistral'. If not specified, tries all.
    )


class SeparateReasoningReqInput(BaseReq, kw_only=True):
    text: str  # The text to parse.
    reasoning_parser: str  # Specify the parser type, e.g., "deepseek-r1".
    return_blocks: bool = False  # If True, also return segmented reasoning blocks.


class VertexGenerateReqInput(BaseReq, kw_only=True):
    # Both fields come from the JSON request body, so they are already
    # msgpack-native.
    instances: List[Dict[str, Any]]
    parameters: Optional[Dict[str, Any]] = None


class RpcReqInput(BaseReq, kw_only=True):
    method: str
    # collective_rpc kwargs are flat scalars across all in-tree callers.
    parameters: Optional[Dict[str, Union[bool, int, float, str, None]]] = None


class RpcReqOutput(BaseReq, kw_only=True):
    success: bool
    message: str


class LoadLoRAAdapterReqInput(BaseReq, kw_only=True):
    # The name of the lora module to newly loaded.
    lora_name: str
    # The path of loading.
    lora_path: str
    # Whether to pin the LoRA adapter in memory.
    pinned: bool = False
    # The unique identifier for the LoRA adapter, which automatically generated in the `TokenizerManager`.
    lora_id: Optional[str] = None
    # Replace a same-name adapter in place (same lora_id, served slot rewritten)
    # instead of rejecting the duplicate name; a fresh name loads as usual.
    # The caller coordinates generation and KV/prefix-cache invalidation around
    # the swap; same-name path updates currently require PP=1.
    upsert: bool = False

    def to_ref(self) -> LoRARef:
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
            lora_path=self.lora_path,
            pinned=self.pinned,
        )


class UnloadLoRAAdapterReqInput(BaseReq, kw_only=True):
    # The name of lora module to unload.
    lora_name: str
    # The unique identifier for the LoRA adapter, which automatically generated in the `TokenizerManager`.
    lora_id: Optional[str] = None

    def to_ref(self) -> LoRARef:
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
        )


class RegisterLoRAAdapterReqInput(BaseReq, kw_only=True):
    """Create-or-refresh an adapter's identity and config (control plane).

    Weights are untouched by the caller: a new adapter starts zeroed, and
    re-registering an existing name re-zeroes it — a slot's new tenant must
    not serve its predecessor's weights. The weight bytes arrive later as
    ``{lora_name}:{hf_key}``-prefixed tensors in the ordinary
    update_weights_from_* stream and are applied at end_weight_update."""

    lora_name: str
    # The PEFT adapter_config.json fields (r, lora_alpha, target_modules, ...).
    config_dict: Dict[str, Any]
    # Unpinned: the pool refills a registered adapter lazily from its CPU copy,
    # and pinning every slot would trip the anti-starvation check.
    pinned: bool = False
    lora_id: Optional[str] = None
    # Disk artifact holding the same adapter (PEFT dir). With a path the
    # adapter is reloadable: it may be LRU-evicted and refilled from disk.
    lora_path: Optional[str] = None
    # keep the name unservable until end_weight_update commits its session; fresh names only
    defer_publish: bool = False

    def to_ref(self) -> LoRARef:
        return LoRARef(
            lora_id=self.lora_id,
            lora_name=self.lora_name,
            lora_path=self.lora_path or "__stream__",
            pinned=self.pinned,
            reloadable=self.lora_path is not None,
        )


class LoRAUpdateOutput(BaseReq, kw_only=True):
    success: bool
    error_message: Optional[str] = None
    loaded_adapters: Optional[Dict[str, Union[str, LoRARef]]] = None
    # acks a defer_publish registration; the trainer fails closed without it
    pending: bool = False


LoadLoRAAdapterReqOutput = UnloadLoRAAdapterReqOutput = RegisterLoRAAdapterReqOutput = (
    LoRAUpdateOutput
)


class BlockReqType(Enum):
    BLOCK = 1
    UNBLOCK = 2


class BlockReqInput(BaseReq, kw_only=True):
    req_type: BlockReqType


class DumperControlReqInput(BaseReq, kw_only=True):
    method: str
    # JSON request body (guarded to be a dict at the /dumper endpoint).
    body: Dict[str, Any]


class DumperControlReqOutput(BaseReq, kw_only=True):
    success: bool
    # JSON-native per-worker response dicts.
    response: List[Dict[str, Any]]
    error: str = ""


# The following request types are either defined in other files,
# or not subclasses of BaseReq/BaseBatchReq, so we skip the check for them.
_IGNORE_REQ_TYPES_CHECK = (
    GenerateReqInput.__name__,
    EmbeddingReqInput.__name__,
)


def _check_all_req_types():
    """A helper function to check all request types are defined in this file."""
    import inspect
    import sys

    all_classes = inspect.getmembers(sys.modules[__name__], inspect.isclass)
    for class_type in all_classes:
        # check its name
        name = class_type[0]
        if class_type[1].__module__ != __name__:
            continue
        if name in _IGNORE_REQ_TYPES_CHECK:
            continue
        is_io_struct = (
            name.endswith("Req") or name.endswith("Input") or name.endswith("Output")
        )
        is_base_req = issubclass(class_type[1], BaseReq) or issubclass(
            class_type[1], BaseBatchReq
        )
        if is_io_struct and not is_base_req:
            raise ValueError(f"{name} is not a subclass of BaseReq or BaseBatchReq.")
        if is_base_req and not is_io_struct:
            raise ValueError(
                f"{name} is a subclass of BaseReq but not follow the naming convention."
            )


_check_all_req_types()


@dataclass(frozen=True)
class WorkerPortHandshake:
    worker_ports: list[int]
    attn_tp_size: int
    attn_cp_size: int


_TIME_STATS_TYPES = {
    APIServerReqTimeStats.__name__: APIServerReqTimeStats,
    DPControllerReqTimeStats.__name__: DPControllerReqTimeStats,
}
_WRAPPER_RECORD_TYPES = (WorkerPortHandshake,)
_PLAIN_STATS_SCALARS = (float, bool, str, bytes, type(None))


def _is_plain_stats_value(value: object) -> bool:
    t = type(value)
    if t in _PLAIN_STATS_SCALARS:
        return True
    if t is int:
        return -(2**63) <= value < 2**64
    if t is dict:
        return all(
            type(k) is str and _is_plain_stats_value(v) for k, v in value.items()
        )
    return False


def wrap_as_pickle(obj: object) -> object:
    if obj is None:
        return None
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        return obj
    if uses_multimodal_ipc():
        # Keep the positional wrapper layout used by the IPC structs.
        obj_type = type(obj)
        if obj_type is APIServerReqTimeStats or obj_type is DPControllerReqTimeStats:
            state = obj.encode_json()
            if _is_plain_stats_value(state):
                return PickleWrapper(
                    _media_wire_encoder.encode(
                        _MediaWireMessage(
                            1, ["tuple", ["stats", obj_type.__name__, state]]
                        )
                    )
                )
            return PickleWrapper(encode_media(("stats", obj_type.__name__, state)))
        if isinstance(obj, (BaseReq, BaseBatchReq)):
            return PickleWrapper(
                _media_wire_encoder.encode(
                    _MediaWireMessage(1, ["tuple", ["message", msgpack_encode(obj)]])
                )
            )
        return PickleWrapper(encode_media(("data", obj)))
    return PickleWrapper(pickle.dumps(obj))


def unwrap_from_pickle(obj: Optional[object]) -> Optional[object]:
    if obj is None:
        return None
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        return obj
    if type(obj) is not PickleWrapper and not isinstance(obj, PickleWrapper):
        # Already materialized: the embedded Rust server attaches in-process
        # objects (native-MM `mm_inputs`) without a pickle hop.
        return obj
    if uses_multimodal_ipc():
        raw = _media_wire_decoder.decode(obj.data).value
        if type(raw) is list and len(raw) == 2 and raw[0] == "tuple":
            items = raw[1]
            if type(items) is list and items:
                tag = items[0]
                if tag == "stats" and len(items) == 3 and type(items[1]) is str:
                    cls = _TIME_STATS_TYPES.get(items[1])
                    if cls is None:
                        raise ValueError("Invalid multimodal IPC field")
                    raw_state = items[2]
                    state = (
                        raw_state
                        if _is_plain_stats_value(raw_state)
                        else MediaDecoder(_WRAPPER_RECORD_TYPES).unpack(raw_state)
                    )
                    stats = object.__new__(cls)
                    stats.decode_json(state)
                    return stats
                if tag == "message" and len(items) == 2 and type(items[1]) is bytes:
                    return _msgpack_decoder.decode(items[1])
                if tag == "data" and len(items) == 2:
                    return MediaDecoder(_WRAPPER_RECORD_TYPES).unpack(items[1])
        raise ValueError("Invalid multimodal IPC field")
    return pickle.loads(obj.data)


def encode_object_fields(
    obj: Optional[
        Union[
            MultimodalProcessorOutput,
            PositionalEmbeds,
            MMInputsProcessError,
            msgspec.msgpack.Ext,
        ]
    ],
):
    """Encode the object-typed values in obj that msgpack would not round-trip."""
    if obj is None or (_USE_PICKLE_IPC and not uses_multimodal_ipc()):
        return obj
    if isinstance(obj, MMInputsProcessError):
        return msgspec.msgpack.Ext(
            _MSGPACK_EXT_MM_INPUTS_ERROR, msgspec.msgpack.encode(obj.message)
        )
    if isinstance(obj, msgspec.msgpack.Ext):
        return obj
    return obj.map_object_fields(encode_object_values)


def decode_object_fields(
    obj: Optional[
        Union[
            MultimodalProcessorOutput,
            PositionalEmbeds,
            MMInputsProcessError,
            msgspec.msgpack.Ext,
        ]
    ],
):
    """Inverse of encode_object_fields."""
    if obj is None or (_USE_PICKLE_IPC and not uses_multimodal_ipc()):
        return obj
    if isinstance(obj, msgspec.msgpack.Ext):
        if obj.code != _MSGPACK_EXT_MM_INPUTS_ERROR:
            raise ValueError("Unknown multimodal input extension")
        return MMInputsProcessError(msgspec.msgpack.decode(obj.data, type=str))
    if isinstance(obj, MMInputsProcessError):
        return obj
    return obj.map_object_fields(decode_object_values)


_struct_types = tuple(
    cls
    for cls in BaseReq.__subclasses__()
    + BaseBatchReq.__subclasses__()
    + [PickleWrapper]
)
# Primitive types that msgpack can serialize directly without PickleWrapper.
# Do not include str here: msgspec rejects a Union containing both str and bytes
# as multiple str-like arms. Top-level strings use PickleWrapper; string fields
# inside typed structs are still decoded by their struct schemas.
_primitive_types = (int, float, bool, bytes)
_ipc_top_level_types = (msgspec.Struct, *_primitive_types)
_all_types = _struct_types + _primitive_types

_msgpack_encoder = msgspec.msgpack.Encoder(enc_hook=enc_hook)
_msgpack_decoder = msgspec.msgpack.Decoder(
    Union[_all_types], dec_hook=dec_hook, ext_hook=ext_hook
)
_msgpack_batch_decoder = msgspec.msgpack.Decoder(
    list[Union[_all_types]], dec_hook=dec_hook, ext_hook=ext_hook
)
_USE_PICKLE_IPC = envs.SGLANG_USE_PICKLE_IPC.get()


def hook_custom_types(*new_types: Type):
    global _msgpack_decoder, _msgpack_batch_decoder, _all_types
    _all_types = tuple(dict.fromkeys(_all_types + new_types))
    _msgpack_decoder = msgspec.msgpack.Decoder(
        Union[_all_types], dec_hook=dec_hook, ext_hook=ext_hook
    )
    _msgpack_batch_decoder = msgspec.msgpack.Decoder(
        list[Union[_all_types]], dec_hook=dec_hook, ext_hook=ext_hook
    )


def _maybe_wrap_pickle(obj: Any) -> Any:
    if isinstance(obj, _ipc_top_level_types):
        return obj

    raise TypeError(
        f"Cannot serialize object of type {type(obj)} over msgpack IPC. "
        "Add a precise msgspec-compatible type, or use an explicit PickleWrapper "
        "field via wrap_as_pickle(...) for the opaque payload."
    )


def _maybe_unwrap_pickle(obj: Any) -> Any:
    if type(obj) is PickleWrapper:
        obj = (
            unwrap_from_pickle(obj) if uses_multimodal_ipc() else pickle.loads(obj.data)
        )
        if envs.SGLANG_LOG_PICKLE_IPC_OBJECTS.get():
            logger.info(f"Object of type {type(obj)} is unwrapped from PickleWrapper.")
        return obj

    return obj


def msgpack_encode(obj: Any) -> bytes:
    return _msgpack_encoder.encode(_maybe_wrap_pickle(obj))


def msgpack_decode(data: bytes) -> Any:
    return _maybe_unwrap_pickle(_msgpack_decoder.decode(data))


def sock_send(socket: zmq.Socket, obj: Any, flags: int = 0):
    """Return enqueue completion for async sockets; sync sockets return None."""
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        return socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)

    return socket.send(msgpack_encode(obj), flags=flags)


def sock_recv(socket: zmq.Socket, flags: int = 0) -> Any:
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        return socket.recv_pyobj(flags=flags)

    data = socket.recv(flags=flags)
    return msgpack_decode(data)


async def async_sock_send(socket: zmq.asyncio.Socket, obj: Any, flags: int = 0) -> None:
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        await socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)
        return

    await socket.send(msgpack_encode(obj), flags=flags)


async def async_sock_recv(socket: zmq.asyncio.Socket, flags: int = 0) -> Any:
    if _USE_PICKLE_IPC and not uses_multimodal_ipc():
        return await socket.recv_pyobj(flags=flags)

    data = await socket.recv(flags=flags)
    return msgpack_decode(data)


class RequestBatchWire:
    """Keep request framing across tensor, attention and pipeline rank hops."""

    @staticmethod
    def _wire_copy(req):
        if isinstance(
            req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
        ):
            batch = [RequestBatchWire._wire_copy(x) for x in req.batch]
            if all(new is old for new, old in zip(batch, req.batch)):
                return req
            return msgspec.structs.replace(req, batch=batch)
        if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
            # Rust may supply native fields. PP relays may already have unpacked them.
            mm_inputs = encode_object_fields(req.mm_inputs)
            pos_overrides = encode_object_fields(req.positional_embed_overrides)
            time_stats = (
                req.time_stats
                if req.time_stats is None or isinstance(req.time_stats, PickleWrapper)
                else wrap_as_pickle(req.time_stats)
            )
            if (
                mm_inputs is req.mm_inputs
                and pos_overrides is req.positional_embed_overrides
                and time_stats is req.time_stats
            ):
                return req
            return msgspec.structs.replace(
                req,
                mm_inputs=mm_inputs,
                positional_embed_overrides=pos_overrides,
                time_stats=time_stats,
            )
        return req

    @staticmethod
    def dumps(reqs):
        return _msgpack_encoder.encode(
            [_maybe_wrap_pickle(RequestBatchWire._wire_copy(req)) for req in reqs]
        )

    @staticmethod
    def loads(data):
        return [
            _maybe_unwrap_pickle(req) for req in _msgpack_batch_decoder.decode(data)
        ]


class PreparedRequestBatchWire:
    """Fast path for requests already wrapped by TokenizerManager or a prior wire hop."""

    @staticmethod
    def dumps(reqs):
        return _msgpack_encoder.encode([_maybe_wrap_pickle(req) for req in reqs])

    loads = staticmethod(RequestBatchWire.loads)


def request_batch_wire(*, prepared: bool = False):
    if not uses_multimodal_ipc():
        return pickle
    return PreparedRequestBatchWire if prepared else RequestBatchWire
