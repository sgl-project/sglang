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
"""Pydantic models for OpenAI API protocol"""

from __future__ import annotations

import json
import logging
import time
import unicodedata
import uuid
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeAlias,
    Union,
    get_args,
    runtime_checkable,
)

import msgspec
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseInputItemParam,
    ResponseOutputItem,
)
from openai.types.responses import ResponseOutputMessage as OpenAIResponseOutputMessage
from openai.types.responses import (
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseTextConfig,
)
from openai.types.responses.easy_input_message_param import EasyInputMessageParam
from openai.types.responses.response_format_text_json_schema_config import (
    ResponseFormatTextJSONSchemaConfig,
)
from openai.types.responses.response_function_tool_call_param import (
    ResponseFunctionToolCallParam,
)
from openai.types.shared.response_format_json_object import ResponseFormatJSONObject
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializationInfo,
    StrictBool,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from typing_extensions import Literal

from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_ALLOWS_TOOLS,
    set_request_answer_frame,
)

try:
    from xgrammar import StructuralTag
except ImportError:
    StructuralTag = Any

if TYPE_CHECKING:
    # Importing it for real would cycle: web_tools builds these request models.
    from sglang.srt.entrypoints.search.web_tools import WebToolSession

logger = logging.getLogger(__name__)

# OpenAI's limit on n; SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ still applies after it.
OPENAI_MAX_N = 128

DEFAULT_MODEL_NAME = "default"


def convert_json_schema_to_str(json_schema: Union[dict, str, Type[BaseModel]]) -> str:
    """Convert a JSON schema to a string.
    Parameters
    ----------
    json_schema
        The JSON schema.
    Returns
    -------
    str
        The JSON schema converted to a string.
    Raises
    ------
    ValueError
        If the schema is not a dictionary, a string or a Pydantic class.
    """
    if isinstance(json_schema, dict):
        schema_str = json.dumps(json_schema)
    elif isinstance(json_schema, str):
        schema_str = json_schema
    elif issubclass(json_schema, BaseModel):
        schema_str = json.dumps(json_schema.model_json_schema())
    else:
        raise ValueError(
            f"Cannot parse schema {json_schema}. The schema must be either "
            + "a Pydantic class, a dictionary or a string that contains the JSON "
            + "schema specification"
        )
    return schema_str


class ModelCard(BaseModel):
    """Model cards."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "sglang"
    root: Optional[str] = None
    parent: Optional[str] = None
    max_model_len: Optional[int] = None


class ModelList(BaseModel):
    """Model list consists of model cards."""

    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    code: int


@runtime_checkable
class ParsedResponseFields(Protocol):
    """Protocol for parsed response fields from custom renderers."""

    content: Optional[str]
    tool_calls: Optional[List[Dict]]
    reasoning_content: Optional[str]


class ResponseParserProtocol(Protocol):
    """Protocol for custom response parsers.

    Implementations parse model output tokens into structured OpenAI response fields.
    """

    def parse_response(
        self, output_ids: List[int]
    ) -> Union[ParsedResponseFields, ErrorResponse]:
        """Parse complete response from output token IDs."""
        ...

    def build_streaming_sse_chunks(
        self,
        output_ids: List[int],
        index: int,
        chunk_id: str,
        model: str,
        usage: Optional[Dict],
    ) -> Tuple[List[str], bool, Optional[str]]:
        """Parse streaming tokens and build SSE chunks.

        Returns: (sse_chunks, has_tool_calls, error_message)
        """
        ...


class LogProbs(BaseModel):
    text_offset: List[int] = Field(default_factory=list)
    token_logprobs: List[Optional[float]] = Field(default_factory=list)
    tokens: List[str] = Field(default_factory=list)
    top_logprobs: List[Optional[Dict[str, float]]] = Field(default_factory=list)


class TopLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float
    top_logprobs: List[TopLogprob]


class ChoiceLogprobs(BaseModel):
    # build for v1/chat/completions response
    content: List[ChatCompletionTokenLogprob]


class CachedTokensDetails(BaseModel):
    """Detailed breakdown of cached tokens by cache source."""

    device: int = 0  # Tokens from device cache (GPU)
    host: int = 0  # Tokens from host cache (CPU memory)
    # L3 storage fields are only present when storage backend is enabled
    storage: Optional[int] = None  # Tokens from L3 storage backend
    storage_backend: Optional[str] = None  # Type of storage backend used

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        # Remove None fields so they don't appear in response when L3 is disabled
        if self.storage is None:
            data.pop("storage", None)
        if self.storage_backend is None:
            data.pop("storage_backend", None)
        return data


class PromptTokensDetails(BaseModel):
    """Details about prompt tokens."""

    cached_tokens: int = 0
    # Multimodal prompt token counts (only populated when present in the prompt)
    image_tokens: Optional[int] = None
    audio_tokens: Optional[int] = None
    video_tokens: Optional[int] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        # Drop multimodal fields when absent so text-only/cache-only responses
        # keep the original {"cached_tokens": N} shape.
        for key in ("image_tokens", "audio_tokens", "video_tokens"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class CompletionTokensDetails(BaseModel):
    """Details about completion tokens."""

    reasoning_tokens: int = 0


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0
    # Used to return cached tokens info when --enable-cache-report is set
    prompt_tokens_details: Optional[PromptTokensDetails] = None
    reasoning_tokens: Optional[int] = 0
    # The OpenAI location of reasoning_tokens; always set, so 0 means no reasoning.
    completion_tokens_details: Optional[CompletionTokensDetails] = None


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = None
    continuous_usage_stats: Optional[bool] = False
    # Kimi-K3 extension, ignored elsewhere: attach
    # choices[].internal_content[].token_ids to every increment frame.
    include_internal_content: Optional[bool] = False


class JsonSchemaResponseFormat(BaseModel):
    name: str
    description: Optional[str] = None
    # use alias to workaround pydantic conflict
    schema_: Optional[Dict[str, object]] = Field(alias="schema", default=None)
    # The OpenAI wire contract accepts JSON booleans only; StrictBool rejects
    # the values lax pydantic would coerce ("yes", "on", 0, 1, ...), matching
    # OpenAI's 422 behavior. Omitted (None) keeps its meaning.
    strict: Optional[StrictBool] = None


JSON_RESPONSE_FORMATS = ("json_object", "json_schema")


def has_answer_grammar(params: Dict[str, Any]) -> bool:
    return any(
        params.get(key) for key in ("regex", "ebnf", "structural_tag", "json_schema")
    )


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaResponseFormat] = None


def _set_answer_allows_tools(params: Dict, tools: Optional[list], tool_choice) -> None:
    """A JSON answer may give way to tool calls when the request offers tools."""
    if tools and tool_choice != "none":
        set_request_answer_frame(params, ANSWER_FRAME_ALLOWS_TOOLS)


class StructuresResponseFormat(BaseModel):
    begin: str
    schema_: Optional[Dict[str, object]] = Field(alias="schema", default=None)
    end: str


# NOTE(dark): keep this for backward compatibility
class LegacyStructuralTagResponseFormat(BaseModel):
    type: Literal["structural_tag"]
    structures: List[StructuresResponseFormat]
    triggers: List[str]
    at_least_one: bool = False


StructuralTagResponseFormat: TypeAlias = Union[
    LegacyStructuralTagResponseFormat, StructuralTag
]

ToolCallConstraint: TypeAlias = Union[
    Tuple[Literal["structural_tag"], Union[StructuralTagResponseFormat, str]],
    Tuple[Literal["json_schema"], Any],  # json_schema can be dict/str/None
    Tuple[Literal["ebnf"], str],
    Tuple[Literal["full_assistant_ebnf"], str],
]


class PDRoutingFields(BaseModel):
    """PD and DP routing fields a router may inject into a request."""

    # For PD disaggregation
    bootstrap_host: Optional[Union[List[str], str]] = None
    bootstrap_port: Optional[Union[List[Optional[int]], int]] = None
    bootstrap_room: Optional[Union[List[int], int]] = None

    # For DP routing -- external router assigns a specific DP worker
    routed_dp_rank: Optional[int] = None
    # For PD disagg -- hint telling decode which prefill DP worker has the KV cache
    disagg_prefill_dp_rank: Optional[int] = None

    def pd_routing_kwargs(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in PDRoutingFields.model_fields}


class CompletionRequest(PDRoutingFields):
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/completions/create
    model: str = Field(
        default=DEFAULT_MODEL_NAME,
        description="Model name. Supports LoRA adapters via 'base-model:adapter-name' syntax.",
    )
    prompt: Union[List[int], List[List[int]], str, List[str]]
    best_of: Optional[int] = None
    echo: bool = False
    frequency_penalty: float = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = None
    max_tokens: int = 16
    n: int = Field(default=1, ge=1, le=OPENAI_MAX_N)
    presence_penalty: float = 0.0
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    suffix: Optional[str] = None
    temperature: float = 1.0
    top_p: float = 1.0
    user: Optional[str] = None
    return_hidden_states: Union[bool, Literal["last"]] = False
    return_routed_experts: bool = False
    routed_experts_start_len: int = 0
    return_cached_tokens_details: bool = False
    return_spec_tokens_details: bool = False
    return_token_ids: bool = False

    # Extra parameters for SRT backend only and will be ignored by OpenAI models.
    top_k: int = -1
    min_p: float = 0.0
    min_tokens: int = 0
    json_schema: Optional[str] = None
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    repetition_penalty: float = 1.0
    stop_token_ids: Optional[List[int]] = None
    stop_regex: Optional[Union[str, List[str]]] = None
    no_stop_trim: bool = False
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None
    session_id: Optional[str] = None
    session_params: Optional[Dict] = None
    response_format: Optional[Union[ResponseFormat, StructuralTagResponseFormat]] = None
    custom_params: Optional[Dict] = None
    custom_logit_processor: Optional[str] = None
    watermark: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Per-request watermark settings: enabled, key, and context_window. "
            "A key implicitly enables watermarking."
        ),
    )

    images_config: Optional[Dict] = None
    # Per-request processor overrides; MiniCPM-V 4.7 reads them (downsample_mode,
    # max_slice_nums), flattening images_/videos_kwargs into one request-wide profile.
    # Unlimited-OCR v2 reads them as defaults under images_config.
    mm_processor_kwargs: Optional[Dict] = None

    # For request id
    rid: Optional[Union[List[str], str]] = None
    # Extra key for caller-defined request classification
    extra_key: Optional[Union[List[str], str]] = None
    # Cache salt for request caching
    cache_salt: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None

    # For custom metric labels
    custom_labels: Optional[Dict[str, str]] = None

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens_positive(cls, v):
        if v is not None and v <= 0:
            raise ValueError("max_tokens must be positive")
        return v


class SpecTokensDetails(BaseModel):
    """Per-request speculative decoding statistics."""

    spec_accept_rate: float = 0.0
    spec_accept_length: float = 0.0
    spec_cap_length: float = 0.0
    spec_block_accept_length: float = 0.0
    spec_num_correct_drafts: int = 0
    spec_num_proposed_drafts: int = 0
    spec_verify_ct: int = 0
    spec_correct_drafts_histogram: List[int] = Field(default_factory=list)
    spec_cap_lens_histogram: List[int] = Field(default_factory=list)


class SglExt(BaseModel):
    """SGLang extension fields for OpenAI-compatible responses.

    Future SGLang-specific extensions to OpenAI-compatible response objects
    should be added as fields here rather than directly on the choice object.
    """

    routed_experts: Optional[str] = None
    cached_tokens_details: Optional[CachedTokensDetails] = None
    spec_tokens_details: Optional[Union[SpecTokensDetails, List[SpecTokensDetails]]] = (
        None
    )
    input_ids: Optional[List[int]] = None
    output_ids: Optional[List[List[int]]] = None

    def split_ids(self) -> Tuple[Optional[SglExt], Optional[SglExt]]:
        """Split set fields into (non_ids, ids); a side with no set fields is None."""
        non_ids: Dict[str, Any] = {}
        ids: Dict[str, Any] = {}
        for name in type(self).model_fields:
            value = getattr(self, name)
            if value is None:
                continue
            (ids if name in ("input_ids", "output_ids") else non_ids)[name] = value
        return (
            type(self)(**non_ids) if non_ids else None,
            type(self)(**ids) if ids else None,
        )

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        # Remove None fields to keep response clean
        return {k: v for k, v in data.items() if v is not None}


class CompletionResponseChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[LogProbs] = None
    finish_reason: Optional[Literal["stop", "length", "content_filter", "abort"]] = None
    matched_stop: Union[None, int, str] = None
    hidden_states: Optional[object] = None
    token_ids: Optional[List[int]] = None
    prompt_token_ids: Optional[List[int]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.hidden_states is None:
            data.pop("hidden_states", None)
        if self.token_ids is None:
            data.pop("token_ids", None)
        if self.prompt_token_ids is None:
            data.pop("prompt_token_ids", None)
        return data


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo
    metadata: Optional[Dict[str, Any]] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data


class CompletionResponseStreamChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[LogProbs] = None
    finish_reason: Optional[Literal["stop", "length", "content_filter", "abort"]] = None
    matched_stop: Union[None, int, str] = None
    hidden_states: Optional[object] = None
    token_ids: Optional[List[int]] = None
    prompt_token_ids: Optional[List[int]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.hidden_states is None:
            data.pop("hidden_states", None)
        if self.token_ids is None:
            data.pop("token_ids", None)
        if self.prompt_token_ids is None:
            data.pop("prompt_token_ids", None)
        return data


class CompletionStreamResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data


class ChatCompletionMessageContentTextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatCompletionMessageContentThinkingPart(BaseModel):
    type: Literal["thinking", "reasoning"]
    thinking: Optional[str] = None
    text: Optional[str] = None

    @model_validator(mode="after")
    def validate_payload(self):
        if (self.thinking is None) == (self.text is None):
            raise ValueError(
                "thinking parts require exactly one of 'thinking' or 'text'"
            )
        return self


class ChatCompletionMessageContentImageURL(BaseModel):
    url: str
    detail: Optional[Literal["auto", "low", "high"]] = "auto"
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    max_long_side_pixel: Optional[int] = None
    content_hash: Optional[str] = None

    @field_validator("detail", mode="before")
    @classmethod
    def _default_detail_is_auto(cls, value: Any) -> Any:
        return "auto" if value == "default" else value

    @field_validator("content_hash")
    @classmethod
    def validate_content_hash(cls, value: Optional[str]) -> Optional[str]:
        from sglang.srt.multimodal.cache import parse_content_hash

        return parse_content_hash(value)


class ChatCompletionMessageContentVideoURL(BaseModel):
    url: str
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    fps: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    num_frames: Optional[int] = Field(default=None, strict=True, gt=0)
    nframes: Optional[int] = Field(default=None, strict=True, gt=0)
    min_frames: Optional[int] = Field(default=None, strict=True, ge=2)
    max_frames: Optional[int] = Field(default=None, gt=0)
    max_tokens_per_frame: Optional[int] = Field(default=None, gt=0)
    max_image_tokens: Optional[int] = Field(default=None, gt=0)
    min_pixels: Optional[int] = Field(default=None, strict=True, gt=0)
    max_pixels: Optional[int] = Field(default=None, strict=True, gt=0)
    total_pixels: Optional[int] = Field(default=None, strict=True, gt=0)
    max_long_side_pixel: Optional[int] = None
    use_audio: Optional[bool] = None
    audio: Optional[str] = None

    @model_validator(mode="after")
    def validate_frame_bounds(self):
        if (
            self.num_frames is not None
            and self.nframes is not None
            and self.num_frames != self.nframes
        ):
            raise ValueError("Conflicting num_frames and nframes")
        if self.min_frames is not None and self.max_frames is not None:
            if self.min_frames > self.max_frames:
                raise ValueError("min_frames must not exceed max_frames")
        return self

    @model_serializer(mode="wrap")
    def serialize_video_options(self, handler):
        # Unspecified WeMM options must leave the legacy URL payload unchanged
        # so server defaults and other models keep their existing behavior.
        value = handler(self)
        for key in (
            "fps",
            "num_frames",
            "nframes",
            "min_frames",
            "max_frames",
            "min_pixels",
            "max_pixels",
            "total_pixels",
            "use_audio",
            "audio",
        ):
            if value.get(key) is None:
                value.pop(key, None)
        return value


class ChatCompletionMessageContentAudioURL(BaseModel):
    url: str

    timestamp_interval_sec: Optional[float] = Field(
        default=None, strict=True, gt=0, allow_inf_nan=False
    )

    @model_validator(mode="before")
    @classmethod
    def validate_timestamp_interval_key(cls, values):
        if isinstance(values, dict) and "TIMESTAMP_INTERVAL_SEC" in values:
            raise ValueError("Use lowercase timestamp_interval_sec in audio options")
        return values


class ChatCompletionMessageContentImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ChatCompletionMessageContentImageURL
    modalities: Optional[Literal["image", "multi-images", "video"]] = "image"

    @field_validator("image_url", mode="before")
    @classmethod
    def _accept_bare_url(cls, value: Any) -> Any:
        return {"url": value} if isinstance(value, str) else value


class ChatCompletionMessageContentVideoPart(BaseModel):
    type: Literal["video_url", "video_audio_url"]
    video_url: Optional[Union[ChatCompletionMessageContentVideoURL, str]] = None
    audio_url: Optional[Union[ChatCompletionMessageContentAudioURL, str]] = None
    uuid: Optional[Union[str, int]] = None

    @model_serializer(mode="wrap")
    def serialize_media_options(self, handler):
        value = handler(self)
        for key in ("audio_url", "uuid"):
            if value.get(key) is None:
                value.pop(key, None)
        return value

    @model_validator(mode="after")
    def validate_media_sources(self):
        if not self.video_url and (self.type == "video_url" or not self.audio_url):
            raise ValueError(
                "Video part requires video_url; video_audio_url needs at least one media URL"
            )
        return self


class ChatCompletionMessageContentInputAudio(BaseModel):
    data: str
    format: Literal["wav", "mp3"]


_AUDIO_FORMAT_TO_MIME_TYPE = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
}


class ChatCompletionMessageContentAudioURLPart(BaseModel):
    type: Literal["audio_url"]
    audio_url: ChatCompletionMessageContentAudioURL

    timestamp_interval_sec: Optional[float] = Field(
        default=None, strict=True, gt=0, allow_inf_nan=False
    )

    @model_validator(mode="before")
    @classmethod
    def validate_timestamp_interval_key(cls, values):
        if isinstance(values, dict) and "TIMESTAMP_INTERVAL_SEC" in values:
            raise ValueError("Use lowercase timestamp_interval_sec in audio options")
        return values

    @model_validator(mode="after")
    def validate_timestamp_interval(self):
        values = [self.timestamp_interval_sec, self.audio_url.timestamp_interval_sec]
        values = [value for value in values if value is not None]
        if values and any(value != values[0] for value in values[1:]):
            raise ValueError("Conflicting timestamp interval options")
        return self


class ChatCompletionMessageContentAudioInlinePart(BaseModel):
    type: Literal["input_audio"]
    input_audio: ChatCompletionMessageContentInputAudio


def _to_audio_url_part(
    part: Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
) -> ChatCompletionMessageContentAudioURLPart:
    if isinstance(part, ChatCompletionMessageContentAudioURLPart):
        return part

    audio = part.input_audio
    return ChatCompletionMessageContentAudioURLPart(
        type="audio_url",
        audio_url=ChatCompletionMessageContentAudioURL(
            url=f"data:{_AUDIO_FORMAT_TO_MIME_TYPE[audio.format]};base64,{audio.data}"
        ),
    )


# Audio arrives by reference as `audio_url`, holding a URL or a data URI, or
# inline as OpenAI's `input_audio`, holding base64. Inline audio is converted to
# the equivalent data URI as it validates.
ChatCompletionMessageContentAudioPart = Annotated[
    Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
    AfterValidator(_to_audio_url_part),
]


class ChatCompletionMessageContentToolReferenceBlock(BaseModel):
    # GLM-specific extension used alongside `defer_loading` tools. The chat
    # template looks up `tools[*].function.name == tr.name` and renders the
    # referenced tool schemas inline for the current turn. Not part of any
    # OpenAI API; included here so Pydantic accepts the content through the
    # Chat Completions path (the Anthropic endpoint translates its
    # `tool_name` field to `name` before forwarding).
    type: Literal["tool_reference"]
    name: str


ChatCompletionMessageContentPart = Union[
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentThinkingPart,
    ChatCompletionMessageContentImagePart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageContentAudioPart,
    ChatCompletionMessageContentToolReferenceBlock,
]

# Rerank content types for multimodal reranking (e.g., Qwen3-VL-Reranker)
# Can be a simple string (text-only) or a list of multimodal content parts
RerankContentPart = Union[
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentImagePart,
    ChatCompletionMessageContentVideoPart,
]
RerankContent = Union[str, List[RerankContentPart]]


# Request messages reuse ToolCall and reach chat templates through model_dump(),
# so stream chunks drop null delta keys only under this context.
STREAM_DELTA_CONTEXT = {"stream_delta": True}


def _is_stream_delta(info: SerializationInfo) -> bool:
    return bool(info.context and info.context.get("stream_delta"))


class FunctionResponse(BaseModel):
    """Function response."""

    name: Optional[str] = None
    arguments: Optional[str | Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        # Continuation chunks must not carry a name key, not even null; the
        # arguments key must always be present.
        data = handler(self)
        if not _is_stream_delta(info):
            return data
        if data.get("name") is None:
            data.pop("name", None)
        if data.get("arguments") is None:
            data["arguments"] = ""
        return data


class ToolCall(BaseModel):
    """Tool call response."""

    id: Optional[str] = None
    index: Optional[int] = None
    type: Literal["function"] = "function"
    function: FunctionResponse

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        # Continuation chunks (id is None) may only carry index +
        # function.arguments; id/type must not appear, not even null.
        data = handler(self)
        if not _is_stream_delta(info):
            return data
        if data.get("id") is None:
            data.pop("id", None)
            data.pop("type", None)
        if data.get("index") is None:
            data.pop("index", None)
        return data


_GenericMessageRole = Literal[
    "system", "assistant", "tool", "function", "developer", "latest_reminder", "root"
]
_GENERIC_MESSAGE_ROLES: Tuple[str, ...] = get_args(_GenericMessageRole)


class ChatCompletionMessageGenericParam(BaseModel):
    role: _GenericMessageRole
    content: Union[str, List[ChatCompletionMessageContentPart], None] = Field(
        default=None
    )
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    phase: Optional[Literal["commentary", "final_answer"]] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    # DeepSeek API prefix completion: continue this final assistant message.
    prefix: Optional[bool] = None

    @model_validator(mode="after")
    def validate_assistant_tool_call_names(self):
        # FunctionResponse.name is optional for streaming deltas,
        # but request history must name each call so the chat template can render it.
        if self.role != "assistant" or not self.tool_calls:
            return self
        for index, tool_call in enumerate(self.tool_calls):
            name = tool_call.function.name
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool_calls[{index}]: 'function.name' is required")
        return self

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower not in _GENERIC_MESSAGE_ROLES:
                allowed = ", ".join(repr(r) for r in _GENERIC_MESSAGE_ROLES)
                raise ValueError(f"'role' must be one of {allowed} (case-insensitive).")
            return v_lower
        raise ValueError("'role' must be a string")

    @model_validator(mode="before")
    @classmethod
    def _reasoning_alias(cls, data):
        # Prior-turn reasoning may arrive as `reasoning`; reasoning_content wins
        # if both are given.
        if (
            isinstance(data, dict)
            and isinstance(data.get("role"), str)
            and data["role"].lower() == "assistant"
            and isinstance(data.get("reasoning"), str)
            and data.get("reasoning_content") is None
        ):
            data = {**data, "reasoning_content": data["reasoning"]}
        return data

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if self.role != "assistant" and isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError(
                        "thinking content parts are only valid in assistant messages"
                    )
        return self


class ChatCompletionMessageUserParam(BaseModel):
    role: Literal["user"]
    content: Union[str, List[ChatCompletionMessageContentPart]]

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError(
                        "thinking content parts are only valid in assistant messages"
                    )
        return self


ChatCompletionMessageParam = Union[
    ChatCompletionMessageGenericParam, ChatCompletionMessageUserParam
]


class Function(BaseModel):
    """Function descriptions."""

    description: Optional[str] = Field(default=None, examples=[None])
    name: str
    parameters: Optional[object] = None
    strict: Optional[bool] = None
    defer_loading: Optional[bool] = None
    key_order: List[str] = Field(default_factory=list, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _capture_key_order(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            data["key_order"] = list(data.keys())
        return data

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Chat templates render the tool schema as given; do not inject fields
        # the client left out or reorder the ones it sent.
        data = handler(self)
        if self.defer_loading is None:
            data.pop("defer_loading", None)
        if self.strict is None:
            data.pop("strict", None)
        order = self.key_order
        if order:
            rest = [k for k in data if k not in order]
            data = {k: data[k] for k in order + rest if k in data}
        return data


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function
    defer_loading: Optional[bool] = None

    @model_validator(mode="after")
    def _propagate_defer_loading(self) -> Tool:
        if self.defer_loading is not None and self.function.defer_loading is None:
            self.function.defer_loading = self.defer_loading
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Chat templates render this dict; do not inject a field the client left out.
        data = handler(self)
        if self.defer_loading is None:
            data.pop("defer_loading", None)
        return data


# Tool is defined after the message params that reference it, so the forward
# reference has to be resolved explicitly.
ChatCompletionMessageGenericParam.model_rebuild()


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""

    name: Optional[str] = None


class ToolChoice(BaseModel):
    """The tool choice definition."""

    function: ToolChoiceFuncName
    type: Literal["function"] = Field(default="function", examples=["function"])


# OpenAI-spec string tiers for reasoning effort (current Responses/Chat API):
# none/minimal/low/medium/high/xhigh/max, plus DeepSeek's ultra. Used as-is by
# /v1/responses.
ReasoningEffortTier = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"
]
# The typed /v1/responses stream events validate against OpenAI's narrower
# ``Reasoning.effort``; echoing a tier outside this set kills the stream.
ECHOABLE_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})


def _alias_off_effort(effort: Any) -> Any:
    """Map "off", Qwen4's documented name for the "none" tier, onto it."""
    return "none" if effort == "off" else effort


# Chat Completions and /v1/tokenize additionally accept a fine-grained float in
# [0.0, 0.99] as an sglang extension (not part of the OpenAI schema, so the
# /v1/responses surface deliberately keeps the string tiers only). Single-sourced
# so these surfaces cannot drift apart.
ReasoningEffortType = Annotated[
    Optional[
        Union[
            ReasoningEffortTier,
            Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)],
        ]
    ],
    BeforeValidator(_alias_off_effort),
]


def _parse_effort(effort: Any, field: str) -> Union[str, float]:
    effort = _alias_off_effort(effort)
    if isinstance(effort, str) and effort in get_args(ReasoningEffortTier):
        return effort
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        return float(effort)
    if isinstance(effort, str):
        # Keep parity with the top-level reasoning_effort field, whose
        # lax union coerces numeric strings; range checks then apply.
        try:
            return float(effort)
        except ValueError as exc:
            raise ValueError(f"invalid {field}: {effort!r}") from exc
    raise ValueError(f"invalid {field}: {effort!r}")


def _message_tools_indices(messages: Any) -> List[int]:
    if not isinstance(messages, list):
        return []
    return [
        index
        for index, message in enumerate(messages)
        if isinstance(message, dict) and message.get("tools")
    ]


class DocSplitOptions(BaseModel):
    """Options for splitting oversized document requests into page batches."""

    model_config = ConfigDict(extra="forbid")

    max_batch_pages: Optional[int] = Field(default=None, ge=1)
    overlap_pages: Optional[int] = Field(default=None, ge=0)
    lookahead_pages: Optional[int] = Field(default=None, ge=0)
    max_page_tokens: Optional[int] = Field(default=None, ge=1)


class WebSearchOptions(BaseModel):
    """OpenAI Chat Completions ``web_search_options`` configuration."""

    model_config = ConfigDict(extra="allow")

    search_context_size: Optional[Literal["low", "medium", "high"]] = None
    user_location: Optional[Dict[str, Any]] = None
    allowed_domains: Optional[List[str]] = None
    blocked_domains: Optional[List[str]] = None


class ChatCompletionRequest(PDRoutingFields):
    _is_anthropic_messages: bool = PrivateAttr(default=False)
    _response_parser_prefix: str = PrivateAttr(default="")
    # Set by an encoder that closed the final assistant turn's reasoning before
    # the continued text, so the continuation parses as answer text.
    _prompt_closed_reasoning: bool = PrivateAttr(default=False)
    _response_parser_grammar_start: Optional[str] = PrivateAttr(default=None)
    _response_parser_json_response_format: bool = PrivateAttr(default=False)
    _response_parser_tool_grammar: bool = PrivateAttr(default=False)
    _answer_or_tools_constrained: bool = PrivateAttr(default=False)
    _answer_grammar: bool = PrivateAttr(default=False)
    _format_add_generation_prompt: Optional[bool] = PrivateAttr(default=None)
    _format_add_special_tokens: bool = PrivateAttr(default=False)
    _continuation_prefix: Optional[str] = PrivateAttr(default=None)
    _enable_thinking_from_effort: bool = PrivateAttr(default=False)
    # Set once per request when web_search_options enables the built-in web
    # tools; the chat handlers run the server-side tool loop off it.
    _web_tools: Optional[WebToolSession] = PrivateAttr(default=None)

    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/chat/create
    messages: List[ChatCompletionMessageParam]
    model: str = Field(
        default=DEFAULT_MODEL_NAME,
        description="Model name. Supports LoRA adapters via 'base-model:adapter-name' syntax.",
    )
    frequency_penalty: float = 0.0
    # NOTE: OpenAI limits (temperature <= 2, top_logprobs <= 20, logit_bias in
    # [-100, 100], top_logprobs requires logprobs) are deliberately not enforced:
    # SGLang applies these values correctly and existing clients rely on that.
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: bool = False
    top_logprobs: Optional[int] = Field(default=None, ge=0)
    max_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        deprecated="max_tokens is deprecated in favor of the max_completion_tokens field",
        description="The maximum number of tokens that can be generated in the chat completion. ",
    )
    max_completion_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="The maximum number of completion tokens for a chat completion request, "
        "including visible output tokens and reasoning tokens. Input tokens are not included. ",
    )
    n: int = Field(default=1, ge=1, le=OPENAI_MAX_N)
    presence_penalty: float = 0.0
    response_format: Optional[Union[ResponseFormat, StructuralTagResponseFormat]] = None
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_p: Optional[float] = None
    user: Optional[str] = None
    web_search_options: Optional[WebSearchOptions] = None
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    # Set by /v1/responses when the request has namespace tools: the chat template
    # renders these, while ``tools`` (flattened to ``<namespace>.<function>``) still
    # drives tool-call parsing.
    _template_tools: Optional[List[Dict[str, Any]]] = PrivateAttr(default=None)
    # Set with ``input_ids`` by a caller that rendered them itself: the images the
    # prompt's placeholders stand for, in order.
    _input_image_data: Optional[List[Any]] = PrivateAttr(default=None)
    # Whether ``tools`` are the only tools the rendered prompt shows, so a call
    # to any other tool is dropped rather than returned.
    _drops_unlisted_tool_calls: bool = PrivateAttr(default=False)
    # Whether prompt construction left generation inside an open <think> block.
    _inline_reasoning_open: Optional[bool] = PrivateAttr(default=None)
    tool_choice: Union[ToolChoice, Literal["auto", "required", "none"]] = Field(
        default="auto", examples=["none"]
    )  # noqa
    # Whether the client sent tool_choice, as opposed to the default filled in
    # by set_tool_choice_default.
    _tool_choice_explicit: bool = PrivateAttr(default=False)
    # Indices of the messages the client sent a non-empty `tools` on, including
    # user messages, whose model drops the field.
    _message_tools_indices: List[int] = PrivateAttr(default_factory=list)
    _joined_assistant_indices: frozenset[int] = PrivateAttr(default=frozenset())
    parallel_tool_calls: bool = True
    return_hidden_states: Union[bool, Literal["last"]] = False
    return_routed_experts: bool = False
    routed_experts_start_len: int = 0
    return_cached_tokens_details: bool = False
    return_spec_tokens_details: bool = False
    return_prompt_token_ids: bool = False
    return_token_ids: bool = False
    return_meta_info: bool = False
    return_input_ids_in_sglext: bool = False
    return_output_ids_in_sglext: bool = False
    return_sampling_mask: bool = False
    sampling_logprobs_mode: Optional[Literal["selected", "support"]] = None
    # Flat output top logprobs in choices[].meta_info (requires return_meta_info);
    # choices[].logprobs top_logprobs are then empty.
    return_flat_raw_output_top_logprobs: bool = False
    # Base64 by default on chat, unlike /generate; false returns plain JSON lists.
    return_flat_raw_top_logprobs_b64: bool = True
    # Flat sampling masks in choices[].meta_info (requires return_meta_info); base64 by default as above.
    return_flat_raw_sampling_mask: bool = False
    return_flat_raw_sampling_mask_b64: bool = True
    reasoning_effort: ReasoningEffortType = Field(
        default=None,
        description="Constrains effort on reasoning for reasoning models. "
        "Accepts string levels ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max') or a "
        "float in [0.0, 0.99] for fine-grained control. "
        "'none' disables reasoning entirely, 'low' is the least effort, 'high' is the most effort. "
        "Reducing reasoning effort can result in faster responses and fewer tokens used on reasoning "
        "in a response. 'none' defaults thinking and enable_thinking to false in "
        "chat_template_kwargs (unless explicitly overridden). Not supported in the harmony path."
        "'max' is an sglang extension to the OpenAI schema for "
        "models that expose a maximum-effort tier above 'high'; models that don't "
        "support it treat it the same as 'high'.",
    )
    thinking: Optional[Any] = Field(
        default=None,
        description="Thinking config such as {'type': 'adaptive'}. 'type' "
        "(enabled, disabled, adaptive) sets the thinking toggle and 'effort' takes "
        "precedence over reasoning_effort; templates that define a thinking mode "
        "also read the dict itself.",
    )
    task: Optional[
        Literal["action", "query", "authority", "domain", "title", "read_url"]
    ] = Field(
        default=None,
        description="DeepSeek-V4 quick instruction task. When set, the last "
        "user/developer message is treated as a single-shot classification prompt "
        "and the corresponding task special token (e.g. `<｜domain｜>`) is appended "
        "before generation. Only honored by the dsv4/dsv41 chat encoders; ignored otherwise.",
    )

    # Extra parameters for SRT backend only and will be ignored by OpenAI models.
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    min_tokens: int = 0
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    repetition_penalty: Optional[float] = None
    stop_token_ids: Optional[List[int]] = None
    stop_regex: Optional[Union[str, List[str]]] = None
    no_stop_trim: bool = False
    ignore_stop_in_reasoning: bool = False
    ignore_eos: bool = False
    continue_final_message: bool = False
    skip_special_tokens: bool = True
    lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None
    session_id: Optional[str] = None
    session_params: Optional[Dict] = None
    separate_reasoning: bool = True
    stream_reasoning: bool = True
    chat_template_kwargs: Optional[Dict] = None

    # SGLang multimodal controls (extensions)
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    use_audio_in_video: bool = False

    images_config: Optional[Dict] = None
    video_config: Optional[Dict] = None
    # Per-request processor overrides; MiniCPM-V 4.7 reads them (downsample_mode,
    # max_slice_nums), flattening images_/videos_kwargs into one request-wide profile.
    # Unlimited-OCR v2 reads them as defaults under images_config.
    mm_processor_kwargs: Optional[Dict] = None
    doc_split_options: Optional[DocSplitOptions] = None

    # Custom logit processor for advanced sampling control
    custom_logit_processor: Optional[Union[List[Optional[str]], str]] = None
    custom_params: Optional[Dict] = None
    watermark: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Per-request watermark settings: enabled, key, and context_window. "
            "A key implicitly enables watermarking."
        ),
    )

    # Pre-computed prompt token IDs: when provided, bypasses chat template
    # tokenization entirely.  Messages are still used to derive stop tokens
    # and tool_call_constraint.
    input_ids: Optional[List[int]] = None

    # For request id
    rid: Optional[Union[List[str], str]] = None
    # Extra key for caller-defined request classification
    extra_key: Optional[Union[List[str], str]] = None
    # Cache salt for request caching
    cache_salt: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None

    # OpenAI/SGLang default sampling parameters
    _DEFAULT_SAMPLING_PARAMS = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }

    @model_validator(mode="wrap")
    @classmethod
    def set_tool_choice_default(cls, values, handler):
        if not isinstance(values, dict):
            return handler(values)
        explicit = values.get("tool_choice") is not None
        messages = values.get("messages")
        message_tools_indices = _message_tools_indices(messages)
        if not explicit:
            has_message_level_tools = any(
                isinstance(messages[index].get("role"), str)
                and messages[index]["role"].lower() in ("root", "system", "developer")
                for index in message_tools_indices
            )
            if (
                values.get("tools") is None
                and values.get("web_search_options") is None
                and not has_message_level_tools
            ):
                values["tool_choice"] = "none"
            else:
                values["tool_choice"] = "auto"
        request = handler(values)
        request._tool_choice_explicit = explicit
        request._message_tools_indices = message_tools_indices
        return request

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def validate_reasoning_effort_type(cls, value):
        if isinstance(value, bool):
            raise ValueError("reasoning_effort must not be a boolean")
        return value

    @field_validator("max_tokens", "max_completion_tokens", mode="before")
    @classmethod
    def validate_output_limit_type(cls, value, info):
        # Lax int parsing would read a boolean as a 0- or 1-token limit.
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must not be a boolean")
        return value

    @model_validator(mode="wrap")
    @classmethod
    def normalize_reasoning_inputs(cls, values, handler):
        if not isinstance(values, dict):
            return handler(values)
        values = values.copy()
        r = values.get("reasoning")
        thinking = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if effort is not None:
                values["reasoning_effort"] = _parse_effort(effort, "reasoning effort")

            enabled = (
                r.get("enabled")
                if r.get("enabled") is not None
                else r.get("enable", False)
            )
            if isinstance(enabled, str):
                enabled = enabled.strip().lower() in {"1", "true", "yes", "y", "on"}
            if enabled:
                thinking = True

        # thinking.effort outranks reasoning.effort and reasoning_effort;
        # chat_template_kwargs still wins, since renderers only fill unset keys.
        thinking_type = None
        thinking_config = values.get("thinking")
        if isinstance(thinking_config, dict):
            thinking_effort = thinking_config.get("effort")
            if thinking_effort is not None:
                values["reasoning_effort"] = _parse_effort(
                    thinking_effort, "thinking effort"
                )
            thinking_type = thinking_config.get("type")

        effort = _alias_off_effort(values.get("reasoning_effort"))
        if effort is not None:
            thinking = effort != "none"
        if thinking_type is not None:
            thinking = thinking_type != "disabled"
        elif isinstance(thinking_config, dict) and thinking is None:
            thinking = True

        enable_thinking_from_effort = False
        if thinking is not None:
            supplied_kwargs = values.get("chat_template_kwargs")
            ctk = dict(supplied_kwargs) if isinstance(supplied_kwargs, dict) else {}
            enable_thinking_from_effort = (
                "enable_thinking" not in ctk
                and effort is not None
                and thinking_type is None
            )
            # different models check different keys:
            # - "thinking" for deepseek-v3, kimi_k2
            # - "enable_thinking" for qwen3, glm45, nemotron_3, interns1
            ctk.setdefault("thinking", thinking)
            ctk.setdefault("enable_thinking", thinking)
            values["chat_template_kwargs"] = ctk

        request = handler(values)
        request._enable_thinking_from_effort = enable_thinking_from_effort
        return request

    @model_validator(mode="before")
    @classmethod
    def map_deepseek_prefix_completion(cls, values):
        # The DeepSeek API spells prefix completion as a final assistant message
        # carrying `prefix: true`; SGLang spells it `continue_final_message`.
        messages = values.get("messages")
        if not isinstance(messages, list) or not messages:
            return values
        last = messages[-1]
        if not isinstance(last, dict):
            return values
        role = last.get("role")
        # Raw input: the role is lowercased only later, by `_normalize_role`.
        if (
            isinstance(role, str)
            and role.lower() == "assistant"
            and last.get("prefix") is True
        ):
            # An explicit prefix wins over continue_final_message=False.
            values["continue_final_message"] = True
        return values

    @model_validator(mode="before")
    @classmethod
    def set_json_schema(cls, values):
        response_format = values.get("response_format")
        if not response_format:
            return values

        if response_format.get("type") != "json_schema":
            return values

        schema = response_format.pop("schema", None)
        json_schema = response_format.get("json_schema")

        if json_schema:
            return values

        if schema is not None:
            if not isinstance(schema, dict):
                raise ValueError("response_format.schema must be a JSON object")
            name_ = schema.get("title", "Schema")
            strict_ = None
            # A missing key is fine; an explicit null is as invalid as a list.
            properties = schema.get("properties", {})
            if not isinstance(properties, dict):
                raise ValueError(
                    "response_format.schema.properties must be a JSON object"
                )
            # Only a model field's subschema doubles as the strict switch.
            if isinstance(properties.get("strict"), dict):
                item = properties.pop("strict")
                strict_ = bool(item.get("default", False))

            response_format["json_schema"] = {
                "name": name_,
                "schema": schema,
                "strict": strict_,
            }

        return values

    def continuation_prefix(self) -> str:
        """The text continue_final_message resumes: the prefix rendering took from
        the final assistant message, else its string content. Content left as
        parts is not a prefix."""
        if self._continuation_prefix is not None:
            return self._continuation_prefix
        content = self.messages[-1].content if self.messages else None
        return content if isinstance(content, str) else ""

    @property
    def effective_max_tokens(self) -> Optional[int]:
        """Prefer max_completion_tokens when set, including an explicit zero."""
        return (
            self.max_completion_tokens
            if self.max_completion_tokens is not None
            else self.max_tokens
        )

    def to_sampling_params(
        self,
        stop: List[str],
        model_generation_config: Dict[str, Any],
        tool_call_constraint: Optional[ToolCallConstraint] = None,
        renderer_handles_response_format: bool = False,
        tool_call_constraint_covers_answer: bool = False,
    ) -> Dict[str, Any]:
        """
        Convert request to sampling parameters.
        Priority: user value > model generation_config > OpenAI defaults
        """

        def get_param(param_name: str):
            value = getattr(self, param_name)
            if value is None:
                return model_generation_config.get(
                    param_name, self._DEFAULT_SAMPLING_PARAMS[param_name]
                )
            return value

        # add per user request
        spaces_between_special_tokens = (
            True
            if self.chat_template_kwargs is None
            else self.chat_template_kwargs.get("spaces_between_special_tokens", True)
        )

        sampling_params = {
            "temperature": get_param("temperature"),
            "max_new_tokens": self.effective_max_tokens,
            "min_new_tokens": self.min_tokens,
            "stop": stop,
            "stop_token_ids": self.stop_token_ids,
            "stop_regex": self.stop_regex,
            "top_p": get_param("top_p"),
            "top_k": get_param("top_k"),
            "min_p": get_param("min_p"),
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": get_param("repetition_penalty"),
            "regex": self.regex,
            "ebnf": self.ebnf,
            "n": self.n,
            "no_stop_trim": self.no_stop_trim,
            "ignore_stop_in_reasoning": self.ignore_stop_in_reasoning,
            "ignore_eos": self.ignore_eos,
            "skip_special_tokens": self.skip_special_tokens,
            "logit_bias": self.logit_bias,
            "custom_params": self.custom_params,
            "sampling_seed": self.seed,
            "spaces_between_special_tokens": spaces_between_special_tokens,
            "watermark": self.watermark,
        }

        forces_tool_call = (
            tool_call_constraint is not None
            and tool_call_constraint[0] != "full_assistant_ebnf"
            and (
                self.tool_choice == "required"
                or isinstance(self.tool_choice, ToolChoice)
            )
        )
        response_format = self.response_format
        # A forced tool call leaves no content for a JSON response_format to
        # shape. When the renderer states response_format in the prompt, the
        # tool-call constraint replaces its grammar instead of conflicting.
        if (
            forces_tool_call
            and renderer_handles_response_format
            and response_format
            and response_format.type in JSON_RESPONSE_FORMATS
        ):
            response_format = None
        if tool_call_constraint_covers_answer:
            response_format = None

        if response_format and response_format.type == "json_schema":
            # strict=false may only go unconstrained when the renderer forwards
            # response_format to the model; plain chat templates never see it.
            if (
                response_format.json_schema.strict is not False
                or not renderer_handles_response_format
            ):
                sampling_params["json_schema"] = convert_json_schema_to_str(
                    response_format.json_schema.schema_
                )
        elif response_format and response_format.type == "json_object":
            sampling_params["json_schema"] = '{"type": "object"}'
        elif response_format and response_format.type == "structural_tag":
            sampling_params["structural_tag"] = convert_json_schema_to_str(
                response_format.model_dump(by_alias=True)
            )

        if "json_schema" in sampling_params:
            _set_answer_allows_tools(sampling_params, self.tools, self.tool_choice)

        # Check if there are already existing output constraints
        self._answer_grammar = has_answer_grammar(sampling_params)

        if tool_call_constraint and self._answer_grammar:
            if forces_tool_call:
                raise ValueError(
                    "tool_choice 'required' or a named tool cannot be combined with "
                    "response_format, regex, or ebnf: the tool-call constraint and the "
                    "output constraint cannot both be honored."
                )
            logger.warning("Constrained decoding is not compatible with tool calls.")
        elif tool_call_constraint:
            constraint_type, constraint_value = tool_call_constraint
            if constraint_type == "structural_tag":
                sampling_params[constraint_type] = convert_json_schema_to_str(
                    constraint_value
                    if isinstance(constraint_value, str)
                    else constraint_value.model_dump(by_alias=True)
                )
            elif constraint_type == "json_schema":
                sampling_params[constraint_type] = convert_json_schema_to_str(
                    constraint_value  # type: ignore
                )
            elif constraint_type == "full_assistant_ebnf":
                sampling_params["ebnf"] = constraint_value
                sampling_params["ebnf_full_assistant"] = True
            else:
                sampling_params[constraint_type] = constraint_value

        self._answer_grammar = has_answer_grammar(sampling_params)
        return sampling_params


class ChatMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])
    annotations: Optional[List[Dict[str, Any]]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.tool_calls is None:
            data.pop("tool_calls", None)
        if self.annotations is None:
            data.pop("annotations", None)
        return data


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    logprobs: Optional[Union[LogProbs, ChoiceLogprobs]] = None
    finish_reason: Optional[
        Literal[
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "function_call",
            "abort",
            "server_interrupted",
        ]
    ] = None
    matched_stop: Union[None, int, str] = None
    hidden_states: Optional[object] = None
    prompt_token_ids: Optional[List[int]] = None
    response_token_ids: Optional[List[int]] = None
    meta_info: Optional[Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.hidden_states is None:
            data.pop("hidden_states", None)
        if self.prompt_token_ids is None:
            data.pop("prompt_token_ids", None)
        if self.response_token_ids is None:
            data.pop("response_token_ids", None)
        if self.meta_info is None:
            data.pop("meta_info", None)
        return data


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo
    metadata: Optional[Dict[str, Any]] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])
    hidden_states: Optional[object] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info: SerializationInfo):
        data = handler(self)
        # Without the context, null keys stay: OpenAI SDK clients read
        # reasoning_content as an attribute.
        if _is_stream_delta(info):
            return {k: v for k, v in data.items() if v is not None}
        if self.hidden_states is None:
            data.pop("hidden_states", None)
        return data


class ChatCompletionResponseStreamChoice(BaseModel):
    index: int
    delta: DeltaMessage
    logprobs: Optional[Union[LogProbs, ChoiceLogprobs]] = None
    finish_reason: Optional[
        Literal[
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "function_call",
            "abort",
            "server_interrupted",
        ]
    ] = None
    matched_stop: Union[None, int, str] = None
    internal_content: Optional[List[Dict[str, Any]]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.internal_content is None:
            data.pop("internal_content", None)
        if self.delta.tool_calls is None:
            data["delta"].pop("tool_calls", None)
        return data


class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data


class MultimodalEmbeddingInput(BaseModel):
    text: Optional[str] = None
    image: Optional[str] = None
    video: Optional[str] = None


EmbeddingInput = Union[
    List[int], List[List[int]], str, List[str], List[MultimodalEmbeddingInput]
]


class EmbeddingRequest(BaseModel):
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/embeddings/create
    input: EmbeddingInput
    model: str = DEFAULT_MODEL_NAME
    encoding_format: str = "float"
    dimensions: Optional[int] = None
    user: Optional[str] = None

    # The request id.
    rid: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None
    # LoRA adapter path(s)
    lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None
    # Placeholder token id used to locate embedding override positions in input token IDs.
    embed_override_token_id: Optional[int] = None
    # Per-input embedding overrides (null entries skip that input).
    # Shape: [num_inputs][num_replacements][hidden_size]
    embed_overrides: Optional[List[Optional[List[List[float]]]]] = None


class EmbeddingObject(BaseModel):
    embedding: Union[List[float], str]
    index: int
    object: str = "embedding"


ClassifyInput = Union[str, List[str], List[int]]


class ClassifyRequest(BaseModel):
    # OpenAI-compatible classification request
    model: str = DEFAULT_MODEL_NAME
    input: ClassifyInput
    user: Optional[str] = None

    # The request id.
    rid: Optional[Union[List[str], str]] = None
    # Priority for the request
    priority: Optional[int] = None


class ClassifyData(BaseModel):
    index: int
    label: Union[str, List[str]]
    probs: Union[List[float], List[List[float]]]
    num_classes: int


class ClassifyResponse(BaseModel):
    id: str
    object: str = "list"
    created: int
    model: str
    data: List[ClassifyData]
    usage: UsageInfo


class EmbeddingResponse(BaseModel):
    data: List[EmbeddingObject]
    model: str
    object: str = "list"
    usage: Optional[UsageInfo] = None


class ScoringRequest(BaseModel):
    query: Optional[Union[str, List[int]]] = (
        None  # Query text or pre-tokenized token IDs
    )
    items: Optional[Union[str, List[str], List[List[int]]]] = (
        None  # Item text(s) or pre-tokenized token IDs
    )
    # Placeholder token id used to locate embedding override positions in query/items.
    embed_override_token_id: Optional[int] = None
    # Query embedding overrides.
    query_embed_overrides: Optional[List[List[float]]] = (
        None  # [num_query_embed_overrides][hidden_size]
    )
    # Per-item embedding overrides (null entries skip that item).
    item_embed_overrides: Optional[List[Optional[List[List[float]]]]] = (
        None  # [num_items][num_item_embed_overrides][hidden_size]
    )
    label_token_ids: Optional[Union[List[int], List[List[int]]]] = (
        None  # shared candidates or one candidate list per item
    )
    apply_softmax: bool = False
    temperature: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    return_token_logprobs: bool = False
    item_first: bool = False
    return_pooled_hidden_states: bool = False
    # Base request id; expanded to `<rid>_<i>` per item (`i` zero-padded).
    rid: Optional[str] = None

    # Setwise readout: when set, the readout is taken AT every occurrence of this
    # token in each `query + item` sequence instead of the last token, and `scores`
    # is returned nested (one `[Nᵢ x num_labels]` matrix per item). SeqCls pools the
    # head there; CausalLM reads label-token logprobs there. Both support batched
    # and --enable-mis.
    score_extraction_token: Optional[str] = None

    model: str = DEFAULT_MODEL_NAME


class ScoringResponse(BaseModel):
    # Pointwise (no `score_extraction_token`): a single [num_rows x num_labels]
    # matrix. Setwise: nested [num_items][Nᵢ x num_labels]. The nesting depth
    # disambiguates the two shapes.
    scores: Union[
        List[List[float]],  # pointwise: [num_rows x num_labels]
        List[List[List[float]]],  # setwise: [num_items][Nᵢ x num_labels]
    ]
    # Parallel to `scores`: flat [num_rows x hidden] (pointwise) or one such
    # matrix per item (setwise).
    pooled_hidden_states: Optional[
        Union[
            List[Optional[List[float]]],  # pointwise: [num_rows x hidden]
            List[List[Optional[List[float]]]],  # setwise: [num_items][Nᵢ x hidden]
        ]
    ] = None
    token_logprobs: Optional[List[List[float]]] = None
    model: str
    usage: Optional[UsageInfo] = None
    object: str = "scoring"


def is_blank_decision_text(value) -> bool:
    return not (value.strip() if isinstance(value, str) else value)


def _nonblank_decision_text(value):
    if is_blank_decision_text(value):
        raise ValueError("must not be blank")
    return value


def check_option_names(names) -> None:
    """Refuse option names that would make the rendered option lines ambiguous."""
    seen = set()
    for name in names:
        key = name.strip().casefold()
        if not key:
            raise ValueError("option names must be nonempty")
        # Each option is rendered as one prompt line.
        if any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in name):
            raise ValueError(
                f"option name {name!r} must not contain control or line break "
                "characters"
            )
        if key in seen:
            raise ValueError(f"option name {name!r} repeats another option")
        seen.add(key)


# Objects and arrays are rendered into the prompt as compact JSON.
DecisionText = Union[str, Dict[str, Any], List[Any]]
RequiredDecisionText = Annotated[DecisionText, AfterValidator(_nonblank_decision_text)]


def _to_image_url(
    image: Union[ChatCompletionMessageContentImageURL, str],
) -> ChatCompletionMessageContentImageURL:
    if isinstance(image, str):
        return ChatCompletionMessageContentImageURL(url=image)
    return image


# An image arrives as the chat image URL object or as its url alone, such as a
# data URI or base64 bytes. A url alone is converted to the object as it validates.
DecisionImage = Annotated[
    Union[ChatCompletionMessageContentImageURL, str], AfterValidator(_to_image_url)
]


class DecisionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: Optional[DecisionText] = None


class DecisionChoiceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, AfterValidator(_nonblank_decision_text)]
    type: Literal["choice"]
    question: RequiredDecisionText
    # Options are labeled A to Z in order, so at most 26.
    options: List[DecisionOption] = Field(min_length=2, max_length=26)

    @model_validator(mode="after")
    def _option_names_distinct(self):
        try:
            check_option_names(option.name for option in self.options)
        except ValueError as e:
            raise ValueError(f"question {self.id!r}: {e}") from None
        return self


class DecisionScoreQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, AfterValidator(_nonblank_decision_text)]
    type: Literal["score"]
    question: RequiredDecisionText
    # Levels are labeled 0 to 9 in order, so at most 10.
    levels: List[RequiredDecisionText] = Field(min_length=2, max_length=10)


class DecisionYesNoQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, AfterValidator(_nonblank_decision_text)]
    type: Literal["yes_no"]
    question: RequiredDecisionText
    yes: Optional[DecisionText] = None
    no: Optional[DecisionText] = None


DecisionQuestion = Annotated[
    Union[DecisionChoiceQuestion, DecisionScoreQuestion, DecisionYesNoQuestion],
    Field(discriminator="type"),
]


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: RequiredDecisionText
    images: List[DecisionImage] = Field(default_factory=list)
    questions: List[DecisionQuestion] = Field(min_length=1)
    # Scales option probabilities only, not label_mass.
    temperature: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # Applied over the server defaults, with the template reasoning toggle off.
    chat_template_kwargs: Dict[str, Any] = Field(default_factory=dict)
    # Pins the server-owned prompt wording. A different served version is refused.
    prompt_format_version: Optional[int] = None
    return_prompt_token_ids: bool = False
    read_kwargs: Optional[Dict[str, Any]] = Field(
        default=None, description="Model-specific options for decision reads."
    )
    model: str = DEFAULT_MODEL_NAME

    @field_validator("questions")
    @classmethod
    def _question_ids_distinct(cls, questions):
        seen = set()
        for question in questions:
            if question.id in seen:
                raise ValueError(
                    f"question id {question.id!r} repeats another question"
                )
            seen.add(question.id)
        return questions


class DecisionAnswer(BaseModel):
    type: Literal["choice", "score", "yes_no"]
    probabilities: Dict[str, float]
    # Full-vocabulary probability of all answer labels at the answer position.
    label_mass: float
    choice: Optional[str] = None
    score: Optional[float] = None
    # The exact /v1/score inputs, with return_prompt_token_ids.
    prompt_token_ids: Optional[List[int]] = None
    label_token_ids: Optional[List[int]] = None


class DecisionResponse(BaseModel):
    object: str = "decisions"
    model: str
    prompt_format_version: int
    answers: Dict[str, DecisionAnswer]
    usage: UsageInfo


class V1RerankReqInput(BaseModel):
    query: RerankContent = Field(
        ...,
        description="The query to match against documents. Can be a string (text-only) "
        "or a list of content parts for multimodal queries (text, image_url, video_url).",
    )
    documents: List[RerankContent] = Field(
        ...,
        description="List of documents to rank. Each document can be a string (text-only) "
        "or a list of content parts for multimodal documents (text, image_url, video_url).",
    )
    instruct: Optional[str] = Field(
        default=None,
        description="The instruct to the reranker model.",
    )
    top_n: Optional[int] = Field(
        default=None,
        description="Maximum number of documents to return. Defaults to returning all documents. "
        "If specified value is greater than the total number of documents, all documents will be returned.",
    )
    return_documents: bool = Field(
        default=True,
        description="Whether to return documents in the response. Only included when set to true.",
    )

    @field_validator("top_n")
    @classmethod
    def validate_top_n(cls, v):
        if v is not None and v < 1:
            raise ValueError("Value error, parameter top_n should be larger than 0.")
        return v

    def is_multimodal(self) -> bool:
        """Check if the request contains any multimodal content."""
        if isinstance(self.query, list):
            return True
        for doc in self.documents:
            if isinstance(doc, list):
                return True
        return False


class RerankResponse(BaseModel):
    score: float
    document: Optional[RerankContent] = None
    index: int
    meta_info: Optional[dict] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        # Exclude document field if it's None
        if self.document is None:
            data.pop("document", None)
        return data


class TokenizeRequest(BaseModel):
    """Request schema for the /tokenize endpoint."""

    model_config = ConfigDict(extra="allow")

    model: str = DEFAULT_MODEL_NAME
    prompt: Optional[Union[str, List[str]]] = None
    messages: Optional[List[ChatCompletionMessageParam]] = None
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    tool_choice: Optional[Union[ToolChoice, Literal["auto", "required", "none"]]] = (
        Field(default=None, examples=["auto"])
    )
    reasoning_effort: ReasoningEffortType = None
    continue_final_message: bool = False
    chat_template_kwargs: Optional[Dict] = None
    add_special_tokens: bool = Field(
        default=True,
        description="whether to add model-specific special tokens (e.g. BOS/EOS) during encoding.",
    )
    add_generation_prompt: Optional[bool] = Field(
        default=None,
        description=(
            "With messages: render them as given, passing this to the chat template, "
            "and encode with add_special_tokens (default false). Omitted, messages are "
            "rendered as for a chat completion."
        ),
    )

    @model_validator(mode="after")
    def validate_tokenize_input(self) -> TokenizeRequest:
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("Exactly one of 'prompt' or 'messages' must be provided.")
        return self

    def to_chat_completion_request(self) -> ChatCompletionRequest:
        data = self.model_dump(
            exclude={"prompt", "add_special_tokens"},
            exclude_none=True,
        )
        extra = getattr(self, "__pydantic_extra__", None)
        if extra:
            data.update(extra)
        request = ChatCompletionRequest.model_validate(data)
        if self.add_generation_prompt is not None:
            request._format_add_generation_prompt = self.add_generation_prompt
            request._format_add_special_tokens = (
                "add_special_tokens" in self.model_fields_set
                and self.add_special_tokens
            )
        return request


class TokenizeResponse(BaseModel):
    """Response schema for the /tokenize endpoint."""

    tokens: Union[List[int], List[List[int]]]
    count: Union[int, List[int]]
    max_model_len: int


class DetokenizeRequest(BaseModel):
    """Request schema for the /detokenize endpoint."""

    model: str = DEFAULT_MODEL_NAME
    tokens: Union[List[int], List[List[int]]]
    skip_special_tokens: bool = Field(
        default=True,
        description="whether to exclude special tokens (e.g. padding or EOS) during decoding.",
    )


class DetokenizeResponse(BaseModel):
    """Response schema for the /detokenize endpoint."""

    text: Union[str, List[str]]


OpenAIServingRequest = Union[
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    ClassifyRequest,
    ScoringRequest,
    DecisionRequest,
    V1RerankReqInput,
    TokenizeRequest,
    DetokenizeRequest,
]


# Response API protocol definitions
class ResponseReasoningParam(BaseModel):
    """Reasoning parameters for responses."""

    effort: Optional[ReasoningEffortTier] = Field(
        default="medium",
        description="Constrains effort on reasoning for reasoning models. "
        "Accepts the OpenAI string tiers "
        "('none','minimal','low','medium','high','xhigh','ultra','max').",
    )
    summary: Optional[Literal["auto", "concise", "detailed"]] = Field(
        default=None,
        description="Include a summary of the model's reasoning trace on the response.",
    )


# Only ``function`` / ``web_search*`` / ``web_fetch`` / ``code_interpreter`` are
# wired to execution paths; the rest pass validation so clients aren't rejected.
RESPONSE_TOOL_TYPES = Literal[
    "function",
    "web_search",
    "web_search_preview",
    "web_fetch",
    "code_interpreter",
    "file_search",
    "image_generation",
    "computer_use_preview",
    "local_shell",
    "shell",
    "mcp",
    "custom",
    "namespace",
    "tool_search",
]


class ResponseTool(BaseModel):
    """Tool definition for responses."""

    model_config = ConfigDict(extra="allow")

    type: RESPONSE_TOOL_TYPES = Field(description="Type of tool to enable")
    name: Optional[str] = None
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    strict: bool = False
    # Inner schemas for ``namespace`` tools.
    tools: Optional[List[Dict[str, Any]]] = None
    defer_loading: Optional[bool] = None
    # Input format of a ``custom`` tool: {"type": "text"} or
    # {"type": "grammar", "syntax": ..., "definition": ...}.
    format: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_function_tool(self) -> ResponseTool:
        if self.type == "function" and not self.name:
            raise ValueError("Function tools must include a name.")
        return self


class ResponseToolState(msgspec.Struct, frozen=True):
    """Public tool metadata and name mappings for one translated request."""

    public_tools: list[ResponseTool] | None = None
    public_choice: str | dict[str, Any] | None = None
    names: dict[str, dict[str, str]] = {}
    # The tools the model can call after the history, from a request rendered in
    # its own wire form; None when `tools` alone declares them.
    chat_tools: list[Tool] | None = None
    # ``custom`` tools a ``tool_search_output`` loaded, beside the declared ones.
    discovered_custom_names: frozenset[str] = frozenset()


class ResponseToolSearchCall(BaseModel):
    """A client-executed ``tool_search`` call; the pinned openai SDK has no type."""

    id: str
    type: Literal["tool_search_call"] = "tool_search_call"
    call_id: str
    execution: Literal["client"] = "client"
    arguments: Dict[str, Any]
    status: Literal["in_progress", "completed", "incomplete"]


class ResponseToolSearchCallEvent(BaseModel):
    """``response.output_item.added`` / ``.done`` for a tool search call, which the
    SDK's event types reject."""

    type: Literal["response.output_item.added", "response.output_item.done"]
    sequence_number: int
    output_index: int
    item: ResponseToolSearchCall


class ResponseInputMessageParam(EasyInputMessageParam, total=False):
    phase: Optional[Literal["commentary", "final_answer"]]


class ResponseFunctionCallInputParam(ResponseFunctionToolCallParam, total=False):
    # Set when the call targets a member of a ``namespace`` tool.
    namespace: str


class ResponseOutputMessage(OpenAIResponseOutputMessage):
    phase: Optional[Literal["commentary", "final_answer"]] = None


ResponseInputOutputItem: TypeAlias = Union[
    ResponseInputMessageParam,
    ResponseFunctionCallInputParam,
    ResponseOutputMessage,
    ResponseInputItemParam,
    "ResponseReasoningItem",
    ResponseFunctionToolCall,
]


class ResponsesRequest(PDRoutingFields):
    """Request body for v1/responses endpoint."""

    _tool_state: ResponseToolState = PrivateAttr(default_factory=ResponseToolState)
    # By call_id, the name the model called a tool by when the output item
    # reports another; the stored history replays the call under it.
    _called_tool_names: Dict[str, str] = PrivateAttr(default_factory=dict)
    # The history and stored namespace calls the request continues, as first read.
    _continued: Optional[Tuple[list, Dict[str, Any]]] = PrivateAttr(default=None)
    _response_parser_prefix: str = PrivateAttr(default="")
    _response_parser_grammar_start: Optional[str] = PrivateAttr(default=None)
    _response_parser_json_response_format: bool = PrivateAttr(default=False)
    _response_parser_tool_grammar: bool = PrivateAttr(default=False)
    _answer_or_tools_constrained: bool = PrivateAttr(default=False)
    _answer_grammar: bool = PrivateAttr(default=False)
    _enable_thinking_from_effort: bool = PrivateAttr(default=False)
    _inline_reasoning_open: bool = PrivateAttr(default=False)

    # Core OpenAI API fields (ordered by official documentation)
    background: Optional[bool] = False
    include: Optional[
        List[
            Literal[
                "code_interpreter_call.outputs",
                "computer_call_output.output.image_url",
                "file_search_call.results",
                "message.input_image.image_url",
                "message.output_text.logprobs",
                "reasoning.encrypted_content",
            ]
        ]
    ] = None
    # Preserve JSON input for downstream validation; SDK TypedDicts discard extra fields.
    input: Union[str, List[Dict[str, Any]], List[ResponseInputOutputItem]] = Field(
        union_mode="left_to_right"
    )
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    model: Optional[str] = None  # Made optional to match vLLM
    parallel_tool_calls: Optional[bool] = True
    previous_response_id: Optional[str] = None
    reasoning: Optional[ResponseReasoningParam] = None
    service_tier: Literal["auto", "default", "flex", "scale", "priority"] = "auto"
    store: Optional[bool] = True
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    text: Optional[ResponseTextConfig] = None
    tool_choice: Union[Literal["auto", "required", "none"], Dict[str, Any]] = "auto"
    tools: List[ResponseTool] = Field(default_factory=list)
    top_logprobs: Optional[int] = 0
    top_p: Optional[float] = None
    truncation: Optional[Literal["auto", "disabled"]] = "disabled"
    user: Optional[str] = None

    # Extra SGLang parameters
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    request_id: str = Field(
        default_factory=lambda: f"resp_{uuid.uuid4().hex}",
        description="The request_id related to this request. If the caller does not set it, a random uuid will be generated.",
    )
    session_id: Optional[str] = None
    priority: int = Field(default=0, description="Request priority")
    extra_key: Optional[str] = Field(
        default=None,
        description="Extra key for caller-defined request classification",
    )
    cache_salt: Optional[str] = Field(
        default=None, description="Cache salt for request caching"
    )

    # SGLang sampling extras. ``None`` defers to ``--preferred-sampling-params``.
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[Union[str, List[str]]] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repetition_penalty: Optional[float] = None

    # Default sampling parameters
    _DEFAULT_SAMPLING_PARAMS = {
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }

    @model_validator(mode="wrap")
    @classmethod
    def normalize_reasoning_to_thinking(cls, values, handler):
        """Turn reasoning.effort == "none" into a thinking toggle, as
        ChatCompletionRequest does. Both keys are set: families differ
        ("thinking" for deepseek/kimi, "enable_thinking" for qwen3/glm)."""
        if not isinstance(values, dict):
            return handler(values)
        # Inspect the raw dict or the parameter object used by Python callers.
        r = values.get("reasoning")
        effort = None
        if isinstance(r, dict):
            effort = r.get("effort") or r.get("reasoning_effort")
        elif isinstance(r, ResponseReasoningParam):
            effort = r.effort

        enable_thinking_from_effort = False
        if effort == "none":
            values = values.copy()
            existing = values.get("chat_template_kwargs")
            existing = existing if isinstance(existing, dict) else {}
            enable_thinking_from_effort = "enable_thinking" not in existing
            # existing last: an explicit caller value wins.
            values["chat_template_kwargs"] = {
                "thinking": False,
                "enable_thinking": False,
                **existing,
            }
        request = handler(values)
        request._enable_thinking_from_effort = enable_thinking_from_effort
        return request

    @model_validator(mode="before")
    @classmethod
    def normalize_responses_input(cls, values):
        if not isinstance(values, dict):
            return values

        input_value = values.get("input")
        if not isinstance(input_value, list):
            return values

        values = values.copy()
        values["input"] = [
            cls._normalize_input_item_for_validation(item) for item in input_value
        ]
        return values

    @staticmethod
    def _normalize_input_item_for_validation(item):
        if not isinstance(item, dict):
            return item

        # an output item replayed into input carries a string id; without this it'd
        # be read as an item-reference, drop its content, and fail as an empty {}.
        # input-item ids aren't resolved server-side, so just drop it.
        if isinstance(item.get("id"), str) and item.get("content") is not None:
            item = {k: v for k, v in item.items() if k != "id"}

        content = item.get("content")
        if not isinstance(content, list):
            return item

        item = dict(item)
        item["content"] = [
            ResponsesRequest._normalize_content_part_for_validation(part)
            for part in content
        ]
        return item

    @staticmethod
    def _normalize_content_part_for_validation(part):
        if not isinstance(part, dict):
            return part

        part_type = part.get("type")
        if part_type != "input_image" or part.get("detail") is not None:
            return part

        part = part.copy()
        part["detail"] = "auto"
        return part

    @staticmethod
    def _json_schema_from_text_format(
        text: Optional[ResponseTextConfig],
    ) -> Optional[str]:
        """Map a Responses ``text.format`` to a json_schema string, or None when
        no JSON constraint applies (``text`` and anything unrecognized)."""
        response_format = text.format if text is not None else None
        if isinstance(response_format, ResponseFormatJSONObject):
            return '{"type": "object"}'
        if not isinstance(response_format, ResponseFormatTextJSONSchemaConfig):
            return None
        schema = response_format.schema_
        return convert_json_schema_to_str(schema) if schema is not None else None

    def is_include_output_logprobs(self) -> bool:
        return bool(self.include and "message.output_text.logprobs" in self.include)

    def is_include_encrypted_reasoning(self) -> bool:
        return bool(self.include and "reasoning.encrypted_content" in self.include)

    def has_json_schema_constraint(self) -> bool:
        return self._json_schema_from_text_format(self.text) is not None

    def chat_response_format(self) -> Optional[ResponseFormat]:
        """``text.format`` in the Chat Completions ``response_format`` shape."""
        response_format = self.text.format if self.text is not None else None
        if isinstance(response_format, ResponseFormatJSONObject):
            return ResponseFormat(type="json_object")
        if isinstance(response_format, ResponseFormatTextJSONSchemaConfig):
            return ResponseFormat(
                type="json_schema",
                json_schema=JsonSchemaResponseFormat(
                    name=response_format.name,
                    description=response_format.description,
                    schema=response_format.schema_,
                    strict=response_format.strict,
                ),
            )
        return None

    def effective_tool_choice(self) -> Union[str, Dict[str, Any]]:
        """``tool_choice`` reduced to what the server can actually honor: of the
        object forms only a named ``function`` / ``custom`` tool survives, the
        rest (web_search, mcp, ...) can't be forced through the tool-call
        parser."""
        tool_choice = self.tool_choice
        if not isinstance(tool_choice, dict):
            return tool_choice
        name = tool_choice.get("name") or (tool_choice.get("function") or {}).get(
            "name"
        )
        if tool_choice.get("type") in ("function", "custom") and name:
            choice = {"type": tool_choice["type"], "name": name}
            if "namespace" in tool_choice:
                choice["namespace"] = tool_choice["namespace"]
            return choice
        return "auto"

    def to_sampling_params(
        self,
        default_max_tokens: Optional[int] = None,
        default_params: Optional[Dict] = None,
        stop: Optional[Union[str, List[str]]] = None,
        tool_call_constraint: Optional[ToolCallConstraint] = None,
        tool_call_constraint_covers_answer: bool = False,
    ) -> Dict[str, Any]:
        """Convert to sampling parameters for generation.

        ``default_max_tokens`` may be ``None``: when neither it nor
        ``max_output_tokens`` is set, ``max_new_tokens`` is left ``None`` so the
        scheduler clamps the budget against the real (post-expansion) input
        length, matching the Chat Completions path. See issue #29287.
        """
        if default_params is None:
            default_params = {}

        # Use max_output_tokens if available, otherwise use max_tokens for backwards compatibility
        if self.max_output_tokens is not None:
            max_tokens = self.max_output_tokens
            if default_max_tokens is not None:
                max_tokens = min(max_tokens, default_max_tokens)
        else:
            max_tokens = default_max_tokens

        temperature = self.temperature
        if temperature is None:
            temperature = default_params.get(
                "temperature", self._DEFAULT_SAMPLING_PARAMS["temperature"]
            )

        top_p = self.top_p
        if top_p is None:
            top_p = default_params.get("top_p", self._DEFAULT_SAMPLING_PARAMS["top_p"])

        # Omit None entries so they fall through to ``--preferred-sampling-params``
        # rather than overriding it with a literal default.
        params: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stop": self.stop if stop is None else stop,
        }
        if self.top_k is not None:
            params["top_k"] = self.top_k
        if self.min_p is not None:
            params["min_p"] = self.min_p
        if self.repetition_penalty is not None:
            params["repetition_penalty"] = self.repetition_penalty

        # Apply any additional default parameters
        for key, value in default_params.items():
            if key not in params or params[key] is None:
                params[key] = value

        json_schema = self._json_schema_from_text_format(self.text)
        if json_schema is not None and not tool_call_constraint_covers_answer:
            params["json_schema"] = json_schema
            _set_answer_allows_tools(params, self.tools, self.tool_choice)

        self._answer_grammar = has_answer_grammar(params)
        if tool_call_constraint and self._answer_grammar:
            if tool_call_constraint[0] == "full_assistant_ebnf":
                # Explicit output constraints take precedence over the default EBNF.
                logger.warning(
                    "Constrained decoding is not compatible with tool calls."
                )
                return params
            # Refuse rather than silently drop the tool-call grammar.
            raise ValueError(
                "Cannot combine tool calls with constrained decoding "
                "(text.format / regex / ebnf / structural_tag / json_schema). "
                "Remove one."
            )
        if tool_call_constraint:
            constraint_type, constraint_value = tool_call_constraint
            if constraint_type in ("structural_tag", "json_schema"):
                params[constraint_type] = convert_json_schema_to_str(
                    constraint_value.model_dump(by_alias=True)
                    if hasattr(constraint_value, "model_dump")
                    else constraint_value
                )
            elif constraint_type == "full_assistant_ebnf":
                params["ebnf"] = constraint_value
                params["ebnf_full_assistant"] = True
            else:
                params[constraint_type] = constraint_value

        self._answer_grammar = has_answer_grammar(params)
        return params


class PromptTokenUsageInfo(BaseModel):
    """Prompt token usage details."""

    cached_tokens: int = 0


class ResponsesResponse(BaseModel):
    """Response body for v1/responses endpoint."""

    id: str = Field(default_factory=lambda: f"resp_{time.time()}")
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    model: str

    output: List[
        Union[
            ResponseOutputMessage,
            ResponseOutputItem,
            ResponseReasoningItem,
            ResponseFunctionToolCall,
            ResponseToolSearchCall,
        ]
    ] = Field(default_factory=list)
    status: Literal[
        "queued", "in_progress", "completed", "incomplete", "failed", "cancelled"
    ]
    usage: Optional[UsageInfo] = None
    parallel_tool_calls: bool = True
    tool_choice: Union[str, Dict[str, Any]] = "auto"
    tools: List[ResponseTool] = Field(default_factory=list)

    # OpenAI compatibility fields. not all are used at the moment.
    # Recommend checking https://platform.openai.com/docs/api-reference/responses
    error: Optional[dict] = None
    incomplete_details: Optional[dict] = None  # TODO(v) support this input
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = None
    previous_response_id: Optional[str] = None
    reasoning: Optional[dict] = (
        # Unused. No model supports this. For GPT-oss, system prompt sets
        # the field, not server args.
        None  # {"effort": Optional[str], "summary": Optional[str]}
    )
    store: Optional[bool] = None
    temperature: Optional[float] = None
    text: Optional[dict] = None  # e.g. {"format": {"type": "text"}}
    top_p: Optional[float] = None
    truncation: Optional[str] = None
    user: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    @field_serializer("usage")
    def _serialize_usage(self, usage: Optional[UsageInfo], _info):
        """Emit the Responses usage shape, not the chat one UsageInfo carries."""
        if usage is None:
            return None
        cached = (
            usage.prompt_tokens_details.cached_tokens
            if usage.prompt_tokens_details
            else 0
        )
        return {
            "input_tokens": usage.prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": cached,
                # required (no default) in the SDK's InputTokensDetails model
                "cache_write_tokens": 0,
            },
            "output_tokens": usage.completion_tokens or 0,
            "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens or 0},
            "total_tokens": usage.total_tokens,
        }

    @classmethod
    def from_request(
        cls,
        request: ResponsesRequest,
        sampling_params: Any,
        model_name: str,
        created_time: int,
        output: List[
            Union[
                ResponseOutputMessage,
                ResponseOutputItem,
                ResponseReasoningItem,
                ResponseFunctionToolCall,
                ResponseToolSearchCall,
            ]
        ],
        status: str,
        usage: Optional[UsageInfo],
    ) -> ResponsesResponse:
        """Create a response from a request."""

        # Determine if the output is plain text only to set text.format
        def _is_text_only(
            items: List[
                Union[
                    ResponseOutputItem, ResponseReasoningItem, ResponseFunctionToolCall
                ]
            ],
        ) -> bool:
            if not items:
                return False
            for it in items:
                # tool call -> not pure text.
                if isinstance(it, ResponseReasoningItem) or isinstance(
                    it, ResponseFunctionToolCall
                ):
                    return False
                try:
                    if isinstance(it, ResponseOutputText):
                        continue
                    elif isinstance(it, OpenAIResponseOutputMessage):
                        if not it.content:
                            continue
                        for c in it.content:
                            if not isinstance(c, ResponseOutputText):
                                return False
                    else:
                        # Unknown type, not considered text-only
                        return False
                except AttributeError:
                    return False
            return True

        if request.text is not None:
            # by_alias keeps the wire key "schema" rather than the attr schema_.
            text_format = request.text.model_dump(by_alias=True, exclude_none=True)
        else:
            text_format = (
                {"format": {"type": "text"}} if _is_text_only(output) else None
            )

        tool_state = request._tool_state
        return cls(
            id=request.request_id,
            created_at=created_time,
            model=model_name,
            output=output,
            status=status,
            usage=usage,
            parallel_tool_calls=(
                request.parallel_tool_calls
                if request.parallel_tool_calls is not None
                else True
            ),
            tool_choice=(
                tool_state.public_choice
                if tool_state.public_choice is not None
                else request.effective_tool_choice()
            ),
            tools=(
                tool_state.public_tools
                if tool_state.public_tools is not None
                else request.tools
            ),
            # fields for parity with v1/responses
            error=None,
            incomplete_details=(
                {"reason": "max_output_tokens"} if status == "incomplete" else None
            ),
            instructions=request.instructions,
            max_output_tokens=request.max_output_tokens,
            previous_response_id=request.previous_response_id,  # TODO(v): ensure this is propagated if retrieved from store
            reasoning={
                "effort": (
                    request.reasoning.effort
                    if request.reasoning
                    and request.reasoning.effort in ECHOABLE_REASONING_EFFORTS
                    else None
                ),
                "summary": None,  # unused
            },
            store=request.store,
            temperature=request.temperature,
            text=text_format,  # TODO(v): Expand coverage per https://platform.openai.com/docs/api-reference/responses/list
            top_p=request.top_p,
            truncation=request.truncation,
            user=request.user,
            metadata=request.metadata or {},
        )


class ResponsesLifecycleEvent(BaseModel):
    """Response lifecycle event using SGLang's public response schema."""

    type: Literal[
        "response.created",
        "response.in_progress",
        "response.completed",
        "response.incomplete",
        "response.failed",
    ]
    response: ResponsesResponse
    sequence_number: int = -1


class RequestResponseMetadata(BaseModel):
    """Metadata for request/response tracking."""

    request_id: str
    final_usage_info: Optional[UsageInfo] = None


@dataclass
class MessageProcessingResult:
    prompt: str
    prompt_ids: Union[str, List[int]]
    image_data: Optional[Any]
    audio_data: Optional[Any]
    video_data: Optional[Any]
    modalities: List[str]
    stop: List[str]
    tool_call_constraint: Optional[ToolCallConstraint] = None
    tool_call_constraint_covers_answer: bool = False
    skip_special_tokens: bool = True
    require_reasoning: bool = False
    reasoning_end_token_ids: Optional[List[int]] = None
    # The tool-call constraint is the response template's own grammar.
    template_tool_call_grammar: bool = False
    # Derives the tool-call constraint for output that starts the assistant
    # message, so that only a prompt ending at the message start pays for it.
    message_start_tool_call_constraint: Optional[
        Callable[[], Optional[ToolCallConstraint]]
    ] = None
    uses_response_template: bool = False


class ToolCallProcessingResult(NamedTuple):
    """Result of processing tool calls in a response."""

    tool_calls: Optional[
        List[Any]
    ]  # List of ToolCall objects or None if parsing failed
    remaining_text: str  # Text remaining after parsing tool calls
    finish_reason: Dict[str, Any]  # Updated finish reason dictionary


class ResponseReasoningTextContent(BaseModel):
    text: str
    type: Literal["reasoning_text"] = "reasoning_text"


ResponseInputOutputItem: TypeAlias = Union[
    ResponseInputMessageParam,
    ResponseFunctionCallInputParam,
    ResponseOutputMessage,
    ResponseInputItemParam,
    "ResponseReasoningItem",
    ResponseFunctionToolCall,
]


# ================== Transcription API Protocol Definitions ==================


class TranscriptionRequest(BaseModel):
    """Request model for audio transcription (OpenAI-compatible)."""

    model: str = DEFAULT_MODEL_NAME
    language: Optional[str] = None
    response_format: str = "json"
    temperature: float = 0.0
    timestamp_granularities: Optional[List[str]] = None
    stream: bool = False
    # Internal fields (not from API)
    audio_data: Optional[bytes] = None
    audio_duration_s: float = 0.0


class TranscriptionUsage(BaseModel):
    """Usage info for transcription response (duration-based)."""

    type: Literal["duration"] = "duration"
    seconds: int  # Audio duration in seconds (rounded up)


class TranscriptionResponse(BaseModel):
    """Non-streaming transcription response (OpenAI-compatible)."""

    text: str
    usage: Optional[TranscriptionUsage] = None


class TranscriptionSegment(BaseModel):
    """A segment with timestamp information."""

    id: int
    start: float
    end: float
    text: str


class TranscriptionVerboseResponse(BaseModel):
    """Verbose transcription response with timestamps (OpenAI-compatible)."""

    task: str = "transcribe"
    language: Optional[str] = None
    duration: Optional[float] = None
    text: str
    segments: List[TranscriptionSegment] = []
    usage: Optional[TranscriptionUsage] = None


class TranscriptionStreamChoice(BaseModel):
    """Delta content for streaming transcription."""

    delta: DeltaMessage
    finish_reason: Optional[str] = None


class TranscriptionStreamResponse(BaseModel):
    """Streaming transcription chunk (OpenAI-compatible)."""

    id: str = Field(default_factory=lambda: f"trsc-{uuid.uuid4().hex}")
    object: Literal["transcription.chunk"] = "transcription.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[TranscriptionStreamChoice]
    usage: Optional[UsageInfo] = None
