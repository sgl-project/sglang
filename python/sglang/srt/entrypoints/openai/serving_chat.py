from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from contextlib import aclosing
from enum import Enum
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
)

from sglang.srt.runtime_context import get_disagg, get_model, get_serving


class ThinkingMode(str, Enum):
    """Mode for message encoding - chat vs thinking/reasoning."""

    CHAT = "chat"
    THINKING = "thinking"


import jinja2
import meteorjson
import msgspec
from fastapi import HTTPException, Request

try:
    from mistral_common.exceptions import MistralCommonException

    _MISTRAL_COMMON_ERRORS: tuple[type[BaseException], ...] = (MistralCommonException,)
except ImportError:
    _MISTRAL_COMMON_ERRORS = ()

_CHAT_TEMPLATE_CLIENT_ERRORS: tuple[type[BaseException], ...] = (
    jinja2.TemplateError,
    TypeError,
) + _MISTRAL_COMMON_ERRORS
from fastapi.responses import Response, StreamingResponse
from jsonschema import Draft202012Validator, SchemaError

from sglang.srt.constrained.base_grammar_backend import _grammar_key_contains_nul
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    validate_xgrammar_json_schema,
)
from sglang.srt.entrypoints.openai import (
    chat_encoding,
    chat_encoding_adapters,
    encoding_dsv32,
)
from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    encode_prompt_segments,
    parallel_prompt_encode,
)
from sglang.srt.entrypoints.openai.protocol import (
    JSON_RESPONSE_FORMATS,
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageGenericParam,
    ChatCompletionMessageUserParam,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    DeltaMessage,
    ErrorResponse,
    FunctionResponse,
    MessageProcessingResult,
    PromptTokensDetails,
    ResponseParserProtocol,
    ResponsesRequest,
    SglExt,
    StreamOptions,
    Tool,
    ToolCall,
    ToolCallConstraint,
    ToolCallProcessingResult,
    ToolChoice,
    TopLogprob,
    UsageInfo,
    convert_json_schema_to_str,
    has_answer_grammar,
)
from sglang.srt.entrypoints.openai.serving_base import (
    OpenAIServingBase,
    request_chat_template_error,
)
from sglang.srt.entrypoints.openai.sse_utils import build_sse_content
from sglang.srt.entrypoints.openai.tool_call_constraint_cache import (
    ToolCallConstraintCache,
    tool_call_constraint_key,
)
from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor
from sglang.srt.entrypoints.openai.utils import (
    cached_tokens_details_from_dict,
    process_cached_tokens_details_from_ret,
    process_hidden_states_for_response,
    process_hidden_states_from_ret,
    process_routed_experts_from_ret,
    process_spec_tokens_details_from_ret,
    should_include_usage,
    spec_tokens_details_from_meta_info,
    token_id_to_bytes,
)
from sglang.srt.entrypoints.request_headers import apply_header_overrides
from sglang.srt.entrypoints.search.web_tools import (
    MISSING_BACKEND_ERROR,
    MISSING_TOOL_PARSER_ERROR,
    WebToolBudget,
    WebToolCallStreamFilter,
    WebToolExecution,
    WebToolSession,
    append_web_tool_turn,
    build_builtin_chat_tools,
    build_url_citations,
    collect_existing_tool_names,
    execute_web_tool_calls,
    extract_chat_web_tool_config,
    split_web_tool_calls,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import ToolCallItem, ToolCallParseError
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.glm4_moe_detector import GlmSpecialTokenConfig
from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    CALL_CLOSE,
    THINK_CLOSE,
    TOOLS_CLOSE,
    strip_partial_marker_suffix,
    strip_response_markers,
)
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.utils import (
    get_json_schema_constraint,
    hoist_json_schema_defs,
    normalize_json_schema_types,
    strip_structural_tag_excludes,
    without_schema_identifiers,
)
from sglang.srt.hf_transformers.mistral_utils import (
    is_mistral_common_tokenizer,
    mistral_common_reasoning_effort_values,
    mistral_common_supports_thinking,
    mistral_template_renders_null_effort,
    normalize_mistral_reasoning_effort,
    prepare_mistral_common_template_inputs,
    uses_mistral_common_image_placeholders,
)
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    InitialReasoningState,
    InitialReasoningStateType,
)
from sglang.srt.models.unlimited_ocr_v2_support.chat import ChatDocSplitter
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.parser.conversation import generate_chat_conv
from sglang.srt.parser.deepseek_recipe_renderer import TASKS_AFTER_HEADER
from sglang.srt.parser.hunyuan_reasoning import (
    normalize_hunyuan_reasoning_effort,
    uses_hunyuan_reasoning_effort,
)
from sglang.srt.parser.jinja_template_utils import (
    MEDIA_URL_PART_TYPES,
    jinja_template_reads_reasoning_content,
    jinja_template_reads_variable,
    process_content_for_template_format,
)
from sglang.srt.parser.python_chat_template import render_chat_segments
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    IQuestQ1ReasoningDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import (
    GRAMMAR_AFTER_REASONING,
    GRAMMAR_AT_ANSWER,
    GRAMMAR_FROM_START,
    ResponseTemplateReasoningDetector,
    ResponseTemplateToolDetector,
    configure_response_template_request,
    grammar_holds_calls,
    tool_close_tokens,
)
from sglang.srt.parser.template_detection import (
    detect_inline_system_support,
    is_qwen4_checkpoint,
)
from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_OFF,
    SamplingParams,
    set_request_answer_frame,
    set_request_reasoning_end_token_ids,
    set_request_reasoning_in_grammar,
    set_request_reasoning_open,
    set_request_section_stop,
)
from sglang.srt.utils.json_response import (
    ORJSONResponse,
    dumps_json,
    loads_json,
    model_json_response,
)
from sglang.srt.utils.weight_versions import build_endpoint_weight_version_metadata

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.parser.template_manager import TemplateManager

logger = logging.getLogger(__name__)

_MEDIA_CONTENT_PART_TYPES = frozenset({"image_url", "video_url", "audio_url"})
_CHAT_TEMPLATE_CACHE_MAX_SIZE = 128
_TOOL_CALL_CONSTRAINT_CACHE_MAX_ENTRIES = 256
# A 177-tool strict tag with its key takes about 1 MiB.
_TOOL_CALL_CONSTRAINT_CACHE_MAX_BYTES = 64 << 20
_QWEN4_THINK_START_TOKEN = "<think>"
_QWEN4_THINK_END_TOKEN = "</think>"
_QWEN_TOOL_CLOSERS = ("</tool_call>", "\n</tool_call>", "</function>")


class _WebSearchUsage(msgspec.Struct):
    """Token totals summed over the turns one web-search request took.

    ``cached_tokens`` stays None until a turn reports prompt token details, so
    a server that reports an explicit zero keeps reporting it.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int | None = None
    image_tokens: int = 0
    audio_tokens: int = 0
    video_tokens: int = 0

    def add_response(self, usage: UsageInfo | None) -> int:
        """Add a non-streaming turn's usage, returning its completion tokens."""
        return self.add_stream_chunk(None if usage is None else usage.model_dump())

    def add_stream_chunk(self, usage: dict[str, Any] | None) -> int:
        """Add one turn's terminal usage, returning its completion tokens."""
        if usage is None:
            return 0
        turn_completion_tokens = usage.get("completion_tokens") or 0
        self.prompt_tokens += usage.get("prompt_tokens") or 0
        self.completion_tokens += turn_completion_tokens
        completion_details = usage.get("completion_tokens_details") or {}
        self.reasoning_tokens += (
            completion_details.get("reasoning_tokens")
            or usage.get("reasoning_tokens")
            or 0
        )
        prompt_details = usage.get("prompt_tokens_details")
        if prompt_details is not None:
            self.cached_tokens = (self.cached_tokens or 0) + (
                prompt_details.get("cached_tokens") or 0
            )
            self.image_tokens += prompt_details.get("image_tokens") or 0
            self.audio_tokens += prompt_details.get("audio_tokens") or 0
            self.video_tokens += prompt_details.get("video_tokens") or 0
        return turn_completion_tokens

    def to_usage_info(self) -> UsageInfo:
        return UsageProcessor.calculate_token_usage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            reasoning_tokens=self.reasoning_tokens,
            cached_tokens=(
                None
                if self.cached_tokens is None
                else PromptTokensDetails(cached_tokens=self.cached_tokens)
            ),
            image_tokens=self.image_tokens,
            audio_tokens=self.audio_tokens,
            video_tokens=self.video_tokens,
        )


class _WebTokenBudget(msgspec.Struct):
    """What a web-search answer has left of the one ceiling and floor it was
    asked for; every turn it takes, the server's own among them, spends from
    these. ``remaining_tokens`` is None when the caller set no ceiling."""

    remaining_tokens: int | None
    remaining_min_tokens: int

    @property
    def exhausted(self) -> bool:
        return self.remaining_tokens is not None and self.remaining_tokens <= 0

    def debit(self, completion_tokens: int) -> None:
        if self.remaining_tokens is not None:
            self.remaining_tokens -= completion_tokens
        self.remaining_min_tokens = max(
            0, self.remaining_min_tokens - completion_tokens
        )


class _LiveWebSearchTurn(msgspec.Struct):
    """The generation a web-search stream is on, None between its turns."""

    request: GenerateReqInput | None = None


class _ClosingStreamingResponse(StreamingResponse):
    """Close the body iterator however streaming ends.

    Starlette leaves the iterator suspended when a send fails, and on ASGI
    spec >= 2.4 it also skips the background task, so nothing would abort the
    request until the generator is garbage collected.
    """

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self.body_iterator.aclose()


def _incomplete_tool_call_indices(parser) -> set[int]:
    detector = getattr(parser, "detector", parser)
    return getattr(detector, "incomplete_tool_call_indices", set())


def normalize_tool_content(role: str, content):
    """Normalize tool message content from OpenAI array format to plain string.

    OpenAI clients may send tool content as a list of content parts
    (e.g. [{"type":"text","text":"..."}]) but most chat templates expect
    a plain string for tool messages. Only flatten when ALL items are
    pure OpenAI text parts; preserve lists containing non-text-type items
    that some templates intentionally iterate over.
    """
    if role != "tool" or not isinstance(content, list):
        return content
    parts = content
    is_openai_text_parts = all(
        (isinstance(p, dict) and p.get("type") == "text") or isinstance(p, str)
        for p in parts
    )
    if is_openai_text_parts:
        text_parts = [p.get("text", "") if isinstance(p, dict) else p for p in parts]
        return " ".join(text_parts)
    return content


def parse_tool_call_arguments(arguments: str) -> dict[str, Any]:
    """Parse OpenAI tool call arguments for chat templates."""
    try:
        parsed_arguments = loads_json(arguments)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Assistant tool call function.arguments must be valid JSON."
        ) from exc

    if not isinstance(parsed_arguments, dict):
        raise ValueError(
            "Assistant tool call function.arguments must be a JSON object."
        )

    return parsed_arguments


def normalize_assistant_tool_call_arguments(
    message: dict[str, Any], *, strict: bool = True
) -> None:
    """Normalize assistant history tool call arguments in-place."""
    if message.get("role") != "assistant" or not isinstance(
        message.get("tool_calls"), list
    ):
        return

    for item in message["tool_calls"]:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        if "arguments" in function and isinstance(function["arguments"], str):
            try:
                function["arguments"] = parse_tool_call_arguments(function["arguments"])
            except ValueError:
                if strict:
                    raise


def _inject_supernode_peer_hint(
    raw_request: Optional[Request], sampling_params: dict[str, Any]
) -> None:
    peer_hint = raw_request.headers.get("x-sgl-supernode-peer") if raw_request else None
    # Arbitrary cap to bound untrusted header length.
    if peer_hint and len(peer_hint) <= 256:
        sampling_params["custom_params"] = {
            **(sampling_params.get("custom_params") or {}),
            "supernode_peer": peer_hint,
        }


def _extract_max_dynamic_patch(request: ChatCompletionRequest):
    img_vals = []
    vid_vals = []
    for msg in request.messages or []:
        content = getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            # pydantic object or dict type
            if getattr(part, "type", None) == "image_url":
                iu = getattr(part, "image_url", None)
                mdp = getattr(iu, "max_dynamic_patch", None) if iu else None
                if mdp is not None:
                    img_vals.append(int(mdp))
            elif getattr(part, "type", None) == "video_url":
                vu = getattr(part, "video_url", None)
                mdp = getattr(vu, "max_dynamic_patch", None) if vu else None
                if mdp is not None:
                    vid_vals.append(int(mdp))

    # TODO(yuan-luo): per-item max_dynamic_patch for both image and video
    img_max_dynamic_patch = min(img_vals) if img_vals else None
    vid_max_dynamic_patch = min(vid_vals) if vid_vals else None
    return img_max_dynamic_patch, vid_max_dynamic_patch


_M3_THINKING_TYPES = ("adaptive", "enabled", "disabled")
_M3_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _validate_minimax_m3_request(request: ChatCompletionRequest) -> str | None:
    """Request rules of the M3 serving contract that the chat template cannot enforce."""
    thinking = request.thinking
    if thinking is not None:
        thinking_type = thinking.get("type") if isinstance(thinking, dict) else None
        if thinking_type not in _M3_THINKING_TYPES:
            return (
                "thinking.type must be 'adaptive', 'enabled' or 'disabled', "
                f"got {thinking_type!r}."
            )
    effort = request.reasoning_effort
    if effort is None:
        effort = (request.chat_template_kwargs or {}).get("reasoning_effort")
    if effort is not None and effort not in _M3_REASONING_EFFORTS:
        return (
            f"reasoning_effort must be one of {', '.join(_M3_REASONING_EFFORTS)}, "
            f"got {effort!r}."
        )
    root_positions = [
        position
        for position, message in enumerate(request.messages)
        if message.role == "root"
    ]
    if root_positions not in ([], [0]):
        return "A root message must be the first message, and at most one is allowed."
    return _tool_call_pairing_error(request.messages)


def _tool_call_pairing_error(messages: list) -> str | None:
    """Every assistant tool call is answered by exactly one following tool message,
    unless that assistant message is the last one."""
    pending: set[str] | None = None
    unpaired_ids = False
    for message in messages:
        if message.role == "tool":
            if unpaired_ids:
                continue
            if pending is None:
                return (
                    "A tool message must follow an assistant message with tool_calls."
                )
            if message.tool_call_id not in pending:
                return (
                    f"tool_call_id {message.tool_call_id!r} does not match an "
                    "unanswered tool call."
                )
            pending.discard(message.tool_call_id)
            continue
        if pending:
            return f"Tool calls {sorted(pending)} have no tool message answering them."
        pending, unpaired_ids = None, False
        if (
            isinstance(message, ChatCompletionMessageGenericParam)
            and message.role == "assistant"
            and message.tool_calls
        ):
            call_ids = [call.id for call in message.tool_calls]
            # Calls without ids cannot be paired; leave their results unchecked.
            unpaired_ids = None in call_ids
            pending = None if unpaired_ids else set(call_ids)
    if pending and messages[-1].role == "tool":
        return f"Tool calls {sorted(pending)} have no tool message answering them."
    return None


def _normalize_minimax_m3_request(request: ChatCompletionRequest) -> None:
    """Map the thinking config and effort aliases onto what the M3 template reads."""
    template_kwargs = dict(request.chat_template_kwargs or {})
    # A template-kwargs effort would override the normalized one when rendering;
    # entry points that skip the request conversion still carry it here.
    kwargs_effort = template_kwargs.pop("reasoning_effort", None)
    effort = (
        request.reasoning_effort
        if request.reasoning_effort is not None
        else kwargs_effort
    )
    if request.thinking is not None:
        template_kwargs.setdefault("thinking_mode", request.thinking["type"])
    if template_kwargs.get("thinking_mode") == "disabled":
        # An effort means nothing once thinking is off.
        effort = None
    request.reasoning_effort = effort if effort in _M3_REASONING_EFFORTS else None
    request.chat_template_kwargs = template_kwargs


def _extract_video_question(request: ChatCompletionRequest) -> str | None:
    """Return text paired with a video in the last user turn."""
    for message in reversed(request.messages or []):
        if not isinstance(message, ChatCompletionMessageUserParam):
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        has_video = any(
            isinstance(part, ChatCompletionMessageContentVideoPart) for part in content
        )
        if not has_video:
            continue
        return "".join(
            part.text
            for part in content
            if isinstance(part, ChatCompletionMessageContentTextPart)
        )
    return None


def _build_video_config(request: ChatCompletionRequest) -> dict[str, Any] | None:
    """Build request-scoped video processor config without model-specific fields."""
    config = dict(request.video_config or {})
    question = _extract_video_question(request)
    if question is not None:
        # Internal metadata derived from the message must not be overridden by
        # a model-specific public processor option.
        config["_question"] = question
    return config or None


def _continues_closed_thinking(
    request: ChatCompletionRequest, end_of_thinking: str
) -> bool:
    # The reasoning parser's test for a continued message, once rendered.
    return (
        request.continue_final_message
        and bool(request.messages)
        and request.messages[-1].role == "assistant"
        and end_of_thinking in request.continuation_prefix()
    )


_QWEN4_TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")
_QWEN4_CHAT_TEMPLATE_UNSUPPORTED_ERROR = (
    "Request-supplied chat_template is not supported with Qwen4Tokenizer."
)
_QWEN4_REASONING_EFFORTS = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}


def _qwen4_reasoning_effort(effort) -> str:
    if isinstance(effort, str) and (
        mapped := _QWEN4_REASONING_EFFORTS.get(effort.lower())
    ):
        return mapped
    if (
        isinstance(effort, (int, float))
        and not isinstance(effort, bool)
        and 0 <= effort <= 0.99
    ):
        if effort == 0:
            return "off"
        return "low" if effort < 1 / 3 else "high" if effort < 2 / 3 else "xhigh"
    raise ValueError(
        f"Unsupported reasoning_effort {effort!r} for Qwen4; expected one of "
        f"{sorted(_QWEN4_REASONING_EFFORTS)} or a number in [0, 0.99]"
    )


def _qwen4_thinking_kwargs(template_kwargs: dict) -> tuple[bool | None, str | None]:
    enable = template_kwargs.get("enable_thinking")
    if enable is not None and not isinstance(enable, bool):
        raise ValueError(
            f"Unsupported enable_thinking {enable!r} for Qwen4; expected true or false"
        )
    effort = template_kwargs.get("reasoning_effort")
    if effort is None:
        return enable, None
    effort = _qwen4_reasoning_effort(effort)
    if enable is not None and enable != (effort != "off"):
        raise ValueError(
            "Conflicting thinking settings for Qwen4: "
            f"enable_thinking={enable!r} with reasoning_effort={effort!r}"
        )
    return enable, effort


def _normalize_qwen4_request(
    request: ChatCompletionRequest, default_template_kwargs: dict
) -> None:
    """Resolve thinking inputs into Qwen4's template kwargs; explicit kwargs win over defaults."""
    kwargs = dict(request.chat_template_kwargs or {})
    if request._enable_thinking_from_effort:
        kwargs.pop("enable_thinking", None)
    enable, effort = _qwen4_thinking_kwargs(kwargs)
    if effort is None:
        if request.reasoning_effort is not None:
            effort = _qwen4_reasoning_effort(request.reasoning_effort)
        if enable is False:
            effort = "off"
        elif enable is True and effort == "off":
            effort = None
    if effort is None:
        def_enable, def_effort = _qwen4_thinking_kwargs(default_template_kwargs)
        if def_effort is None and def_enable is False:
            def_effort = "off"
        effort = (
            def_effort
            if enable is None
            else (def_effort if def_effort not in (None, "off") else "high")
        )
    if effort is not None:
        kwargs["reasoning_effort"] = effort
        kwargs["enable_thinking"] = effort != "off"
        if "thinking" in kwargs:
            kwargs["thinking"] = kwargs["enable_thinking"]
    request.chat_template_kwargs = kwargs
    request.reasoning_effort = None
    request._enable_thinking_from_effort = False


def _token_ids_for(tokenizer: Any, token: str) -> list[int] | None:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(convert := getattr(tokenizer, "convert_tokens_to_ids", None)):
        tid = convert(token)
        if type(tid) is int and tid >= 0 and tid != unk_id:
            return [tid]
    if not callable(encode := getattr(tokenizer, "encode", None)):
        return None
    try:
        ids = encode(token, add_special_tokens=False)
    except TypeError:
        try:
            ids = encode(token)
        except Exception:
            return None
    except Exception:
        return None
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if (
        isinstance(ids, list)
        and ids
        and ids != [unk_id]
        and all(type(tid) is int and tid >= 0 for tid in ids)
    ):
        return ids
    return None


def _text_opens_inline_reasoning(prompt: str, start_tok: str, end_tok: str) -> bool:
    if not prompt:
        return False
    turn = max(prompt.rfind("<|im_start|>"), prompt.rfind("<|im_end|>"))
    tail = prompt[turn:] if turn != -1 else prompt
    pos = tail.find(start_tok)
    return pos != -1 and end_tok not in tail[pos + len(start_tok) :]


def _prompt_opens_inline_reasoning(
    tokenizer: Any,
    prompt_ids: list[int],
    start_tok: str,
    end_tok: str,
    fallback_prompt: str = "",
) -> bool:
    """Infer in token-ID space whether a prompt leaves generation inside <think>."""
    if not prompt_ids or tokenizer is None:
        return _text_opens_inline_reasoning(fallback_prompt, start_tok, end_tok)

    start_seq = _token_ids_for(tokenizer, start_tok)
    end_seq = _token_ids_for(tokenizer, end_tok)
    if start_seq and end_seq and start_seq != end_seq:

        def _find(sub: list[int], start: int) -> int:
            n = len(sub)
            if n == 1:
                try:
                    return prompt_ids.index(sub[0], start)
                except ValueError:
                    return -1
            for i in range(start, len(prompt_ids) - n + 1):
                if prompt_ids[i : i + n] == sub:
                    return i
            return -1

        turn = 0
        for btok in ("<|im_start|>", "<|im_end|>"):
            bseq = _token_ids_for(tokenizer, btok)
            if bseq and bseq not in (start_seq, end_seq):
                n = len(bseq)
                for i in range(len(prompt_ids) - n, -1, -1):
                    if prompt_ids[i : i + n] == bseq:
                        turn = max(turn, i + n)
                        break
        pos = _find(start_seq, turn)
        return pos != -1 and _find(end_seq, pos + len(start_seq)) == -1

    if fallback_prompt:
        return _text_opens_inline_reasoning(fallback_prompt, start_tok, end_tok)
    if not callable(decode := getattr(tokenizer, "decode", None)):
        return False
    try:
        decoded = decode(prompt_ids, skip_special_tokens=False)
    except TypeError:
        decoded = decode(prompt_ids)
    return (
        _text_opens_inline_reasoning(decoded, start_tok, end_tok)
        if isinstance(decoded, str)
        else False
    )


class _InlineThinkSplitter:
    """Keep a Qwen4 think span inline in content while shielding tool parsing."""

    __slots__ = ("_end_token", "_end_first", "_max_prefix_len", "in_reasoning", "_buf")

    def __init__(self, end_token: str, in_reasoning: bool):
        self._end_token = end_token
        self._end_first = end_token[0]
        self._max_prefix_len = len(end_token) - 1
        self.in_reasoning = in_reasoning
        self._buf = ""

    def feed(self, delta: str, *, finishing: bool) -> tuple[str, str]:
        if not self.in_reasoning:
            return "", delta
        text = self._buf + delta if self._buf else delta
        self._buf = ""
        if self._end_token in text:
            head, sep, tail = text.partition(self._end_token)
            self.in_reasoning = False
            return head + sep, tail
        if finishing or not self._max_prefix_len:
            return text, ""
        pos = text.find(self._end_first, max(0, len(text) - self._max_prefix_len))
        while pos != -1:
            if self._end_token.startswith(text[pos:]):
                self._buf = text[pos:]
                return text[:pos], ""
            pos = text.find(self._end_first, pos + 1)
        return text, ""


class OpenAIServingChat(OpenAIServingBase):
    """Handler for /v1/chat/completions requests"""

    _default_sampling_params_logged = False

    async def handle_request(self, request, raw_request):
        if (
            isinstance(request, ChatCompletionRequest)
            and request.web_search_options is not None
            and request.tool_choice != "none"
        ):
            rejection = self._reject_web_search_request(request, raw_request)
            if rejection is not None:
                return rejection
            request = self._merge_builtin_web_tools(request)
        elif self._doc_splitter is not None:
            return await self._doc_splitter.handle_request(request, raw_request)
        return await super().handle_request(request, raw_request)

    def _reject_unservable_web_tools(
        self, subject: str, *, plural: bool, param: str | None = None
    ) -> ORJSONResponse | None:
        """The error response for a server that cannot run the built-in web
        tools at all, else None. ``subject`` names the option that asked for
        them, so /v1/chat/completions and /v1/responses each report their own."""
        for unservable, message in (
            (self.web_search_backend is None, MISSING_BACKEND_ERROR),
            (not self.tool_call_parser, MISSING_TOOL_PARSER_ERROR),
            (
                get_disagg().disaggregation_mode != "null",
                f"{subject} {'are' if plural else 'is'} not supported with "
                "prefill-decode disaggregation",
            ),
            (
                self.template_manager.chat_template_name is not None,
                f"{subject} {'need' if plural else 'needs'} a chat template that "
                "renders tool results; the server's --chat-template conversation "
                'template cannot render a role="tool" message.',
            ),
        ):
            if unservable:
                return self.create_error_response(message, param=param)
        return None

    def _reject_web_search_request(
        self, request: ChatCompletionRequest, raw_request: Request | None
    ) -> ORJSONResponse | None:
        """The error response for a request web search cannot serve, else None."""
        unservable = self._reject_unservable_web_tools(
            "web_search_options", plural=False
        )
        if unservable is not None:
            return unservable
        if request.n and request.n > 1:
            return self.create_error_response(
                "web_search_options is only supported with n=1"
            )
        if request.input_ids is not None:
            return self.create_error_response(
                "web_search_options cannot be combined with input_ids: the "
                "server appends tool results to the messages and re-renders "
                "the prompt on each turn.",
                err_type="invalid_request_error",
                param="input_ids",
            )
        per_generation_field = self._web_search_per_generation_field(
            request, raw_request
        )
        if per_generation_field is not None:
            return self.create_error_response(
                f"web_search_options cannot be combined with {per_generation_field}: "
                "the answer takes several generations, the server's own web tool "
                "calls among them, and this option reports a single one of them.",
                err_type="invalid_request_error",
                param=per_generation_field,
            )
        return None

    @staticmethod
    def _web_search_per_generation_field(
        request: ChatCompletionRequest, raw_request: Request | None
    ) -> str | None:
        """The requested per-generation echo the hidden web turns cannot serve;
        the header and the server default count, applied only at conversion."""
        headers = raw_request.headers if raw_request is not None else {}
        serving = get_serving()
        asked = {
            "logprobs": bool(request.logprobs),
            "return_input_ids_in_sglext": request.return_input_ids_in_sglext
            or headers.get("x-sglext-return-input-ids") == "1"
            or serving.return_input_ids,
            "return_output_ids_in_sglext": request.return_output_ids_in_sglext
            or headers.get("x-sglext-return-output-ids") == "1"
            or serving.return_output_ids,
            "return_token_ids": request.return_token_ids,
            "return_prompt_token_ids": request.return_prompt_token_ids,
            "return_meta_info": request.return_meta_info,
            "return_hidden_states": bool(request.return_hidden_states),
            "return_routed_experts": request.return_routed_experts,
            "return_cached_tokens_details": request.return_cached_tokens_details,
            "return_spec_tokens_details": request.return_spec_tokens_details,
        }
        return next((name for name, wanted in asked.items() if wanted), None)

    def _merge_builtin_web_tools(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionRequest:
        """Return the request the base handler runs, with the web tools merged in.

        Merging before the base validates keeps tool_choice="required" (or a
        named web_search choice) valid when the caller declared no tools.
        """
        client_tool_names = collect_existing_tool_names(request)
        config = extract_chat_web_tool_config(
            request.web_search_options, client_tool_names
        )
        user_tools = list(request.tools or [])
        builtin_tools = build_builtin_chat_tools(config)
        client_include_usage, continuous_usage_stats = should_include_usage(
            request.stream_options,
            get_serving().stream_response_default_include_usage,
        )
        web_request = request.model_copy(
            update={
                "tools": user_tools + builtin_tools,
                "web_search_options": None,
                # Set before the first turn, which the stream id is read from:
                # every turn runs under it, so /abort_request reaches each.
                "rid": request.rid or uuid.uuid4().hex,
                # Internal turns always report usage, so the token budget still
                # shrinks per turn when the caller asked for no usage chunk.
                "stream_options": StreamOptions(
                    include_usage=True,
                    continuous_usage_stats=continuous_usage_stats,
                    include_internal_content=bool(
                        request.stream_options
                        and request.stream_options.include_internal_content
                    ),
                ),
            }
        )
        web_request._web_tools = WebToolSession(
            config=config,
            user_tools=user_tools,
            builtin_tools=builtin_tools,
            client_tool_names=client_tool_names,
            client_include_usage=client_include_usage,
            continuous_usage_stats=continuous_usage_stats,
        )
        return web_request

    def _web_turn_request(
        self,
        request: ChatCompletionRequest,
        *,
        messages: list[Any],
        allow_builtins: bool,
        tokens: _WebTokenBudget,
        rid: str | None,
    ) -> ChatCompletionRequest:
        """The chat request a continuation turn of the web tool loop runs."""
        session = request._web_tools
        # The built-ins stay declared even on a wrap-up turn that hides them
        # from the prompt: a parser that meets a name it does not know leaks
        # the call it had buffered into content, markup and arguments and all.
        updates: dict[str, Any] = {
            "messages": list(messages),
            "tools": session.user_tools + session.builtin_tools,
            "tool_choice": (
                "auto" if allow_builtins or session.client_tool_names else "none"
            ),
            # Every turn answers the one public request, so cancelling it by
            # the id the caller holds reaches whichever turn is generating.
            "rid": rid,
            # The floor is on the whole answer: a turn cannot be asked for more
            # than its ceiling, which SamplingParams.verify rejects outright.
            "min_tokens": tokens.remaining_min_tokens,
        }
        if tokens.remaining_tokens is not None:
            updates["max_completion_tokens"] = tokens.remaining_tokens
            updates["max_tokens"] = None
        turn_request = request.model_copy(update=updates)
        if not allow_builtins:
            # With no caller tools, tool_choice="none" already renders no tool
            # block, and this keeps the parser on for the call it must swallow.
            turn_request._drops_unlisted_tool_calls = True
            turn_request._template_tools = [
                tool.model_dump() for tool in session.user_tools
            ]
        return turn_request

    async def _web_turn(
        self,
        request: ChatCompletionRequest,
        raw_request: Request,
        *,
        turn: int,
        adapted_request: GenerateReqInput,
        messages: list[Any],
        allow_builtins: bool,
        tokens: _WebTokenBudget,
    ) -> tuple[GenerateReqInput, ChatCompletionRequest]:
        """The request pair turn ``turn`` generates from; turn 0 is the one the
        base handler already converted."""
        if turn == 0:
            return adapted_request, request
        turn_request = self._web_turn_request(
            request,
            messages=messages,
            allow_builtins=allow_builtins,
            tokens=tokens,
            rid=adapted_request.rid,
        )
        received_time = monotonic_time()
        loop = asyncio.get_running_loop()
        turn_adapted, processed_request = await loop.run_in_executor(
            None, self._convert_to_internal_request, turn_request, raw_request
        )
        turn_adapted.received_time = received_time
        return turn_adapted, processed_request

    async def _chat_with_web_search(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
        wire: chat_encoding_adapters.ChatWireResponse,
    ) -> ChatCompletionResponse | ErrorResponse | ORJSONResponse:
        """Answer a non-streaming request, running web tools between turns."""
        session = request._web_tools
        config = session.config
        budget = WebToolBudget(parallel_tool_calls=request.parallel_tool_calls)
        max_turns = config.max_calls
        working_messages = list(request.messages)
        all_executions: list[WebToolExecution] = []
        usage = _WebSearchUsage()
        tokens = _WebTokenBudget(
            remaining_tokens=request.effective_max_tokens,
            remaining_min_tokens=request.min_tokens,
        )
        last_response: ChatCompletionResponse | None = None

        for turn in range(max_turns + 1):
            allow_builtins = turn < max_turns and not budget.exhausted(config)
            turn_adapted, turn_request = await self._web_turn(
                request,
                raw_request,
                turn=turn,
                adapted_request=adapted_request,
                messages=working_messages,
                allow_builtins=allow_builtins,
                tokens=tokens,
            )
            response = await self._chat_completion_response(
                turn_adapted, turn_request, raw_request, wire=wire
            )
            if not isinstance(response, ChatCompletionResponse):
                return response

            last_response = response
            tokens.debit(usage.add_response(response.usage))

            if not response.choices:
                break
            choice = response.choices[0]
            builtin_calls, client_calls = split_web_tool_calls(
                config, list(choice.message.tool_calls or [])
            )
            # Only the parser's own verdict runs a call: a turn cut short, or
            # one whose markup it could not close, reports its own reason.
            if (
                allow_builtins
                and builtin_calls
                and choice.finish_reason == "tool_calls"
                and not tokens.exhausted
                and not client_calls
            ):
                call_specs = [
                    (tc.id, tc.function.name or "", tc.function.arguments or "{}")
                    for tc in builtin_calls
                ]
                executions = await execute_web_tool_calls(
                    self.web_search_backend, call_specs, config, budget=budget
                )
                all_executions.extend(executions)
                append_web_tool_turn(
                    working_messages,
                    content=choice.message.content,
                    reasoning_content=choice.message.reasoning_content,
                    builtin_calls=call_specs,
                    executions=executions,
                )
                continue
            # The caller cannot answer a server-side call, so it never sees
            # one, and the calls it keeps are renumbered over the gap.
            choice.message.tool_calls = client_calls or None
            visible_call_id = self._visible_web_tool_call_id(request)
            for position, client_call in enumerate(client_calls):
                if client_call.index is not None:
                    client_call.index = position
                if visible_call_id is not None:
                    client_call.id = visible_call_id(
                        position, client_call.function.name or ""
                    )
            # A turn left with no client call did not really stop on tool_calls;
            # a turn the engine cut short keeps the reason it was cut short for.
            if not client_calls and choice.finish_reason == "tool_calls":
                choice.finish_reason = "length" if tokens.exhausted else "stop"
            break

        if last_response is None:
            raise RuntimeError(
                f"web_search_options produced no response, {adapted_request.rid=}"
            )
        last_response.usage = wire.finalize_usage(
            usage.to_usage_info(), cached_tokens=usage.cached_tokens or 0
        )
        if last_response.choices and all_executions:
            citations = build_url_citations(
                all_executions, last_response.choices[0].message.content or ""
            )
            if citations:
                last_response.choices[0].message.annotations = citations
        return last_response

    def _visible_web_tool_call_id(
        self, request: ChatCompletionRequest
    ) -> Callable[[int, str], str] | None:
        """Renames a client call whose id numbers the hidden web calls too.

        Kimi-K2 ids carry the call's ordinal in the conversation, which the
        caller replays without the turns it never saw; None elsewhere.
        """
        if self.tool_call_parser != "kimi_k2":
            return None
        history_count = self._get_history_tool_calls_cnt(request)

        def visible_call_id(position: int, name: str) -> str:
            return self._process_tool_call_id(
                ToolCallItem(tool_index=position, name=name, parameters=""),
                history_count,
            )

        return visible_call_id

    async def _stream_chat_with_web_search(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse:
        created = int(time.time())
        # The first turn's wire frames the outer response too: its id, finish
        # reasons and usage shape are the ones the caller sees.
        wire = self.chat_wire.new_response(request, created=created)
        live_turn = _LiveWebSearchTurn(request=adapted_request)
        generator = self._generate_web_search_stream(
            adapted_request,
            request,
            raw_request,
            wire=wire,
            created=created,
            live_turn=live_turn,
        )
        # Kick-start the generator so a failure with nothing streamed yet (a
        # prompt over max_model_len) is an HTTP error, not an SSE error body.
        first_chunk = await generator.__anext__()

        async def prepend_first_chunk():
            try:
                yield first_chunk
                async for chunk in generator:
                    yield chunk
            finally:
                await generator.aclose()

        return _ClosingStreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            # The first chunk is out, so the wire has seen the first engine event.
            headers=wire.headers() or None,
            # Every turn ran under the one rid, which a request the caller sends
            # next may hold by the time this cleanup runs.
            background=self.tokenizer_manager.create_abort_task(
                adapted_request, live_request=lambda: live_turn.request
            ),
        )

    async def _generate_web_search_stream(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
        wire: chat_encoding_adapters.ChatWireResponse,
        created: int,
        live_turn: _LiveWebSearchTurn,
    ) -> AsyncGenerator[str, None]:
        """Stream one answer, running web tools between the turns it takes."""
        session = request._web_tools
        config = session.config
        budget = WebToolBudget(parallel_tool_calls=request.parallel_tool_calls)
        max_turns = config.max_calls
        working_messages = list(request.messages)
        usage = _WebSearchUsage()
        tokens = _WebTokenBudget(
            remaining_tokens=request.effective_max_tokens,
            remaining_min_tokens=request.min_tokens,
        )
        stream_id = wire.response_id(adapted_request.rid)
        continuous_usage_stats = (
            session.continuous_usage_stats and wire.continuous_usage
        )
        visible_call_id = self._visible_web_tool_call_id(request)
        role_sent = False
        streamed_any = False
        final_finish_reason = "stop"
        final_matched_stop: None | int | str = None

        frame_fields = dict(
            omit_null_reasoning=wire.omit_null_delta,
            chunk_id=stream_id,
            created=created,
            model=request.model,
            index=0,
        )

        def sse_frame(*, turn_usage: dict[str, Any] | None = None, **delta: Any) -> str:
            running_usage = None
            if continuous_usage_stats:
                # The totals this frame sees: the turns already closed plus
                # whatever the running turn has reported so far.
                running = msgspec.structs.replace(usage)
                running.add_stream_chunk(turn_usage)
                running_usage = running.to_usage_info().model_dump(exclude_none=True)
            return build_sse_content(**frame_fields, usage=running_usage, **delta)

        for turn in range(max_turns + 1):
            allow_builtins = turn < max_turns and not budget.exhausted(config)
            tool_calls = WebToolCallStreamFilter(
                config, session.client_tool_names, visible_call_id=visible_call_id
            )
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            saw_reasoning = False
            turn_finish_reason = "stop"
            turn_usage: dict[str, Any] | None = None
            end_usage: dict[str, Any] | None = None
            try:
                turn_adapted, turn_request = await self._web_turn(
                    request,
                    raw_request,
                    turn=turn,
                    adapted_request=adapted_request,
                    messages=working_messages,
                    allow_builtins=allow_builtins,
                    tokens=tokens,
                )
                # A wire response tracks one generation: reusing the first
                # turn's would replay its reasoning boundary and provenance.
                turn_wire = (
                    wire
                    if turn == 0
                    else self.chat_wire.new_response(turn_request, created=created)
                )
                live_turn.request = turn_adapted
                async with aclosing(
                    self._generate_chat_stream(
                        turn_adapted, turn_request, raw_request, wire=turn_wire
                    )
                ) as child_stream:
                    async for raw_chunk in child_stream:
                        if not raw_chunk.startswith("data: "):
                            continue
                        payload = raw_chunk[6:].strip()
                        if payload == "[DONE]":
                            continue
                        try:
                            chunk = meteorjson.loads(payload)
                        except ValueError:
                            continue
                        if "error" in chunk:
                            if not streamed_any:
                                # Nothing is on the wire yet, so the caller can
                                # still be told the engine's real status.
                                error = chunk["error"] or {}
                                raise HTTPException(
                                    status_code=int(error.get("code") or 500),
                                    detail=str(error.get("message") or "")
                                    or "Web search generation failed",
                                )
                            yield raw_chunk
                            yield "data: [DONE]\n\n"
                            return

                        # Keep the last usage object only: continuous_usage_stats
                        # repeats a cumulative one on every frame of the turn.
                        if isinstance(chunk.get("usage"), dict):
                            turn_usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason") is not None:
                            turn_finish_reason = choice["finish_reason"]
                            final_matched_stop = choice.get("matched_stop")
                            # A turn the engine interrupted reports the tokens
                            # it did spend here, and sends no usage summary.
                            if isinstance(choice.get("usage"), dict):
                                end_usage = choice["usage"]

                        delta = choice.get("delta") or {}
                        # StreamDelta always serializes reasoning_content, so an
                        # empty delta reaches us as {"reasoning_content": null}.
                        if not any(value is not None for value in delta.values()):
                            continue

                        visible: dict[str, Any] = {}
                        if delta.get("role") and not role_sent:
                            visible["role"] = delta["role"]
                            role_sent = True
                        reasoning_delta = delta.get("reasoning_content")
                        if reasoning_delta is not None:
                            # An empty one is the K2 thinking frame, which the
                            # next turn's template needs replayed as a string.
                            saw_reasoning = True
                            reasoning_parts.append(reasoning_delta)
                            visible["reasoning_content"] = reasoning_delta
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                            visible["content"] = delta["content"]
                        internal_content = choice.get("internal_content")
                        if delta.get("tool_calls"):
                            # A held-back opening carries this frame's token
                            # ids, released with the delta they belong to.
                            visible_calls, internal_content = tool_calls.feed(
                                delta["tool_calls"], internal_content=internal_content
                            )
                            if visible_calls:
                                visible["tool_calls"] = visible_calls
                        if visible:
                            streamed_any = True
                            yield sse_frame(
                                **visible,
                                turn_usage=turn_usage,
                                internal_content=internal_content,
                            )

                # This turn's generation is over: a disconnect from here on has
                # nothing of ours to abort until the next turn starts one.
                live_turn.request = None
                held_back, held_internal = tool_calls.flush()
                if held_back:
                    streamed_any = True
                    yield sse_frame(
                        tool_calls=held_back,
                        turn_usage=turn_usage,
                        internal_content=held_internal,
                    )

                tokens.debit(usage.add_stream_chunk(turn_usage or end_usage))
                final_finish_reason = turn_finish_reason
                builtin_calls = tool_calls.builtin_calls()
                has_client_calls = tool_calls.has_client_calls()
                # Only the parser's own verdict runs a call: a turn cut short,
                # or one whose markup it could not close, keeps its own reason.
                if (
                    allow_builtins
                    and builtin_calls
                    and turn_finish_reason == "tool_calls"
                    and not tokens.exhausted
                    and not has_client_calls
                ):
                    executions = await execute_web_tool_calls(
                        self.web_search_backend, builtin_calls, config, budget=budget
                    )
                    append_web_tool_turn(
                        working_messages,
                        content="".join(content_parts) or None,
                        reasoning_content=(
                            "".join(reasoning_parts) if saw_reasoning else None
                        ),
                        builtin_calls=builtin_calls,
                        executions=executions,
                    )
                    continue
                if turn_finish_reason == "tool_calls" and not has_client_calls:
                    # Every call this turn was internal and was suppressed, so
                    # the caller is not waiting on a tool result.
                    final_finish_reason = "length" if tokens.exhausted else "stop"
                    final_matched_stop = None
                break
            except Exception as e:
                if not streamed_any:
                    raise
                logger.exception(
                    f"web_search_options stream failed, {adapted_request.rid=}"
                )
                message = str(e) or type(e).__name__
                yield f"data: {self.create_streaming_error_response(message)}\n\n"
                yield "data: [DONE]\n\n"
                return

        final_usage = wire.finalize_usage(
            usage.to_usage_info(), cached_tokens=usage.cached_tokens or 0
        )
        yield build_sse_content(
            **frame_fields,
            finish_reason=wire.finish_reason(final_finish_reason),
            matched_stop=final_matched_stop,
            choice_usage=wire.choice_usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cached_tokens=usage.cached_tokens or 0,
            ),
        )
        if session.client_include_usage:
            # Empty choices array as per OpenAI spec.
            usage_chunk = ChatCompletionStreamResponse(
                id=stream_id,
                created=created,
                choices=[],
                model=request.model,
                usage=final_usage,
            )
            yield f"data: {usage_chunk.model_dump_json(context=wire.serialization_context)}\n\n"
        yield "data: [DONE]\n\n"

    def __init__(
        self,
        tokenizer_manager: TokenizerManager,
        template_manager: TemplateManager,
    ):
        super().__init__(tokenizer_manager)
        self.template_manager = template_manager
        self.web_search_backend = None
        self.tool_call_parser = self.tokenizer_manager.config_value("tool_call_parser")
        self.reasoning_parser = self.tokenizer_manager.config_value("reasoning_parser")
        self.default_chat_template_kwargs = (
            get_serving().default_chat_template_kwargs or {}
        )
        self._reasoning_detector = None
        if self.reasoning_parser:
            try:
                rp = ReasoningParser(
                    model_type=self.reasoning_parser,
                    stream_reasoning=True,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                self._reasoning_detector = rp.detector
            except ValueError as e:
                logger.warning(
                    "Failed to initialize reasoning detector for parser '%s': %s",
                    self.reasoning_parser,
                    e,
                )

        # Get default sampling parameters from model's generation config
        self.default_sampling_params = (
            self.tokenizer_manager.model_config.get_default_sampling_params()
        )
        if (
            self.default_sampling_params
            and not OpenAIServingChat._default_sampling_params_logged
        ):
            logger.info(
                f"Using default chat sampling params from model generation config: {self.default_sampling_params}",
            )
            OpenAIServingChat._default_sampling_params_logged = True

        # Check if the model is a GPT-OSS model
        self.is_gpt_oss = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type == "gpt_oss"
        )
        self.is_gemma4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            in ("gemma4", "gemma4_text", "gemma4_unified")
        )
        self.is_minimax_m3 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            == "minimax_m3_vl"
        )
        self.is_gigachat4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type == "gigachat4"
        )
        self.is_qwen4_tokenizer = any(
            cls.__name__.startswith("Qwen4Tokenizer")
            for cls in type(getattr(self.tokenizer_manager, "tokenizer", None)).__mro__
        )
        # The checkpoint's tokenizer-compat/ Jinja template takes the same thinking
        # kwargs as Qwen4Tokenizer but loads as a generic fast tokenizer.
        self.uses_qwen4_thinking_kwargs = (
            self.is_qwen4_tokenizer
            or self.reasoning_parser == "qwen4"
            or (
                hasattr(self.tokenizer_manager.model_config, "hf_config")
                and is_qwen4_checkpoint(self.tokenizer_manager.model_config.hf_config)
            )
        )

        # Which Python-based chat encoder (if any) bypasses apply_chat_template.
        # Values: "dsv32", "dsv4", or custom values set by subclass. None for default.
        self.chat_encoding_spec = self._resolve_chat_encoding_spec()
        self.supports_inline_system = self._resolve_inline_system_support()
        self._encoding_adapter = self._build_chat_encoding_adapter()

        # Per-request response parser for custom decoding (set by _encode_messages)
        self._response_parser: ResponseParserProtocol | None = None

        # Probe whether ``encode("")`` returns specials. If it does, we must
        # keep ``add_special_tokens=False`` at the chat-template encode site
        # to avoid double BOS; otherwise the kwarg is a no-op and dropping it
        # lets slow tokenizers (e.g. Kimi's TikTokenTokenizer) stay on the
        # fast internal path.
        try:
            self._tokenizer_auto_adds_specials = (
                len(self.tokenizer_manager.tokenizer.encode("")) > 0
            )
        except Exception:
            self._tokenizer_auto_adds_specials = True
        # Qwen4Tokenizer encodes message text with special tokens disabled; a
        # rendered string re-encodes any control-token text in it as control ids,
        # which the probe's plain message cannot show.
        self._prompt_text_round_trip_is_lossy = (
            self.is_qwen4_tokenizer or self._probe_prompt_text_round_trip()
        )
        self._uses_mistral_common_tokenizer = is_mistral_common_tokenizer(
            self.tokenizer_manager.tokenizer
        )
        self._template_reads_reasoning_content = jinja_template_reads_reasoning_content(
            self._default_chat_template()
        )
        # An answer frame that constrains only the answer needs the template to
        # state the requested format; without that the grammar stays unframed.
        answer_frame = (
            self._reasoning_detector.get_answer_frame()
            if self._reasoning_detector is not None
            else None
        )
        self._template_states_response_format = (
            answer_frame is not None and answer_frame.reads_format_from_template
        )
        self._answer_frame_off = (
            self._template_states_response_format
            and not jinja_template_reads_variable(
                self._default_chat_template(), "response_format"
            )
        )
        # The decoded prompt is None until a request reads it.
        self._chat_template_cache: OrderedDict[
            bytes, tuple[tuple[int, ...], Optional[str]]
        ] = OrderedDict()
        self._tool_call_constraint_cache = ToolCallConstraintCache(
            max_entries=_TOOL_CALL_CONSTRAINT_CACHE_MAX_ENTRIES,
            max_bytes=_TOOL_CALL_CONSTRAINT_CACHE_MAX_BYTES,
        )
        self._doc_splitter = ChatDocSplitter.for_model(
            self, handle_window=super().handle_request
        )

    def _probe_prompt_text_round_trip(self) -> bool:
        """Does rendering the chat template to text and re-encoding lose anything?

        mistral_common tokenizers emit control tokens ([INST],
        [AVAILABLE_TOOLS], ...) that have no text form. Rendering to a string
        turns them into literal characters and re-encoding also prepends a
        second BOS, so the model sees the letters "AVAILABLE_TOOLS" instead of
        the control token that frames the tool block. Encoding straight to ids
        is the only faithful route on such tokenizers, so compare the two here
        once and remember which to trust.
        """
        probe = [{"role": "user", "content": "x"}]
        try:
            tokenizer = self.tokenizer_manager.tokenizer
            rendered = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, return_dict=False
            )
            encode_kwargs = (
                {"add_special_tokens": False}
                if self._tokenizer_auto_adds_specials
                else {}
            )
            via_text = tokenizer.encode(rendered, **encode_kwargs)
            via_ids = tokenizer.apply_chat_template(
                probe, tokenize=True, add_generation_prompt=True, return_dict=False
            )
            return list(via_text) != list(via_ids)
        except Exception:
            # A template that needs kwargs this probe does not supply tells us
            # nothing; keep the long-standing text path.
            return False

    def _default_chat_template(self) -> Optional[str]:
        template = self.default_chat_template_kwargs.get("chat_template")
        if template is None and self.tokenizer_manager.tokenizer is not None:
            template = self.tokenizer_manager.tokenizer.chat_template
        return template

    def _template_response_format(
        self, request: ChatCompletionRequest
    ) -> Optional[dict]:
        """The JSON response_format the chat template states to the model, only
        for an answer frame that relies on it; every other template renders as
        before."""
        response_format = request.response_format
        if (
            not self._template_states_response_format
            or response_format is None
            or response_format.type not in JSON_RESPONSE_FORMATS
        ):
            return None
        return response_format.model_dump(mode="json", by_alias=True, exclude_none=True)

    def _set_answer_frame_off(self, sampling_params: dict) -> None:
        if self._answer_frame_off and any(
            sampling_params.get(key) is not None
            for key in ("json_schema", "regex", "ebnf")
        ):
            set_request_answer_frame(sampling_params, ANSWER_FRAME_OFF)

    def _handle_last_assistant_message(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Handle continue_final_message feature: separate final assistant message.

        If continue_final_message is enabled and the last message is from assistant,
        extract its content and remove it from the message list.
        Otherwise, convert a final text reply to a user message only when
        it has no reasoning_content for the template to render.

        Only processes text-based content (strings), ignoring multimodal content (lists).

        Args:
            messages: List of message dictionaries
            request: ChatCompletionRequest with continue_final_message flag

        Returns:
            Tuple of (processed_messages, assistant_prefix)
            - processed_messages: Messages with last assistant message handled appropriately
            - assistant_prefix: Content of the last assistant message (string only), or None
        """
        assistant_prefix = None
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content")
            # Only process string content, ignore multimodal content (lists)
            if isinstance(last_content, str):
                if request.continue_final_message:
                    # Extract content and remove the assistant message
                    assistant_prefix = last_content
                    request._continuation_prefix = assistant_prefix
                    messages = messages[:-1]
                elif messages[-1].get("reasoning_content") is None:
                    # Convert the last assistant message to user message
                    messages[-1] = {"role": "user", "content": last_content}
        return messages, assistant_prefix

    def _continues_open_reasoning(
        self,
        request: ChatCompletionRequest,
        *,
        force_reasoning: Optional[bool] = None,
    ) -> bool:
        if not (
            self.reasoning_parser
            and request.continue_final_message
            and request.messages
            and request.messages[-1].role == "assistant"
        ):
            return False
        detector = ReasoningParser(
            model_type=self.reasoning_parser,
            force_reasoning=force_reasoning,
            request=request,
            tokenizer=self.tokenizer_manager.tokenizer,
        ).detector
        return (
            isinstance(detector, BaseReasoningFormatDetector) and detector.in_reasoning
        )

    @staticmethod
    def _prompt_ends_with_open_reasoning(
        detector: BaseReasoningFormatDetector,
        processed_messages: MessageProcessingResult,
    ) -> bool:
        start_tok = detector.think_start_token
        if not start_tok:
            return False
        prompt = processed_messages.prompt
        if isinstance(prompt, str) and prompt:
            return prompt.rstrip().endswith(start_tok)
        return False

    def _resolve_initial_reasoning_state(
        self,
        request: ChatCompletionRequest,
        processed_messages: MessageProcessingResult,
        *,
        require_reasoning: bool,
    ) -> InitialReasoningStateType:
        """Compute the single-source 3-state initial reasoning boundary once at ingress."""
        if not self.reasoning_parser:
            return InitialReasoningState.CLOSED

        detector = self._reasoning_detector
        if (
            request.continue_final_message
            and request.messages
            and request.messages[-1].role == "assistant"
        ):
            if request._inline_reasoning_open is not None:
                return (
                    InitialReasoningState.OPEN
                    if request._inline_reasoning_open
                    else InitialReasoningState.CLOSED
                )
            # When thinking is disabled, only an explicit unclosed think opener
            # inside the assistant continuation itself leaves reasoning open.
            return (
                InitialReasoningState.OPEN
                if self._continues_open_reasoning(
                    request,
                    force_reasoning=None if require_reasoning else False,
                )
                else InitialReasoningState.CLOSED
            )

        if isinstance(detector, ResponseTemplateReasoningDetector):
            if detector.starts_message(request._response_parser_prefix):
                return (
                    InitialReasoningState.SELF_OPENED
                    if require_reasoning
                    else InitialReasoningState.CLOSED
                )
            return (
                InitialReasoningState.OPEN
                if require_reasoning
                else InitialReasoningState.CLOSED
            )

        tokenizer = self.tokenizer_manager.tokenizer
        if require_reasoning:
            if (
                detector is not None
                and tokenizer is not None
                and detector.get_optional_think_start_token_id(tokenizer) is not None
                and not self._prompt_ends_with_open_reasoning(
                    detector, processed_messages
                )
            ):
                return InitialReasoningState.SELF_OPENED
            return InitialReasoningState.OPEN

        if (
            detector is not None
            and tokenizer is not None
            and detector.get_self_opened_think_start_token_ids(tokenizer)
        ):
            if (request.chat_template_kwargs or {}).get("thinking_mode") == "disabled":
                return InitialReasoningState.CLOSED
            return InitialReasoningState.SELF_OPENED

        return InitialReasoningState.CLOSED

    def _append_assistant_prefix_to_prompt_ids(
        self, prompt_ids: list[int], assistant_prefix: str
    ) -> list[int]:
        """
        Append assistant prefix to prompt_ids.

        Args:
            prompt_ids: Current prompt token IDs
            assistant_prefix: Assistant message content to append

        Returns:
            Updated prompt_ids with assistant prefix appended
        """
        detector = self._reasoning_detector
        if isinstance(detector, ResponseTemplateReasoningDetector):
            prompt = self.tokenizer_manager.tokenizer.decode(
                prompt_ids,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
            assistant_prefix = detector.answer_opener(prompt) + assistant_prefix
        encoded = self.tokenizer_manager.tokenizer.encode(assistant_prefix)
        if encoded and encoded[0] == self.tokenizer_manager.tokenizer.bos_token_id:
            encoded = encoded[1:]
        return prompt_ids + encoded

    def _resolve_inline_system_support(self) -> bool:
        if self.chat_encoding_spec is not None:
            return chat_encoding.spec_supports_inline_system(self.chat_encoding_spec)
        if self.template_manager.chat_template_name is not None:
            return False
        python_template = self.template_manager.python_chat_template
        if python_template is not None:
            return python_template.supports_inline_system
        if self.is_qwen4_tokenizer:
            # Its Python encoder renders a system message wherever it appears.
            return True
        tokenizer = self.tokenizer_manager.tokenizer
        return tokenizer is not None and detect_inline_system_support(
            tokenizer.chat_template
        )

    def _resolve_chat_encoding_spec(self) -> str | None:
        """Determine which chat encoding spec to use.

        Override in subclass to add custom encoding specs.
        """
        return chat_encoding.resolve_chat_encoding_spec(
            hf_config=self.tokenizer_manager.model_config.hf_config,
            tokenizer=self.tokenizer_manager.tokenizer,
            tool_call_parser=self.tool_call_parser,
        )

    @property
    def encoding_adapter(self) -> Optional[chat_encoding_adapters.ChatEncodingAdapter]:
        return self._encoding_adapter

    def _build_chat_encoding_adapter(
        self,
    ) -> Optional[chat_encoding_adapters.ChatEncodingAdapter]:
        if not chat_encoding_adapters.has_chat_encoding_adapter(
            self.chat_encoding_spec
        ):
            return None
        return chat_encoding_adapters.build_chat_encoding_adapter(
            chat_encoding_adapters.ChatEncodingAdapterContext(
                chat_encoding_spec=self.chat_encoding_spec,
                tokenizer=self.tokenizer_manager.tokenizer,
                reasoning_parser=self.reasoning_parser,
                tool_call_parser=self.tool_call_parser,
                chat_hooks=chat_encoding_adapters.ChatOutputHooks(
                    thinking_requested=self._thinking_requested,
                    tool_call_parsing_active=self._tool_call_parsing_active,
                    history_tool_calls_count=self._get_history_tool_calls_cnt,
                    tool_call_id=self._process_tool_call_id,
                    effective_tools=self._effective_tools,
                    split_assistant_prefix=self._handle_last_assistant_message,
                    append_assistant_prefix=self._append_assistant_prefix_to_prompt_ids,
                ),
                hf_config=self.tokenizer_manager.model_config.hf_config,
                model_path=self.tokenizer_manager.model_path,
                revision=get_model().revision,
                default_chat_template_kwargs=get_serving().default_chat_template_kwargs,
                inkling2_tool_call_author_name_mode=get_model().inkling2_tool_call_author_name_mode,
            )
        )

    def _encoding_output(
        self,
    ) -> Optional[chat_encoding_adapters.ChatEncodingOutputAdapter]:
        if self._encoding_adapter is None:
            return None
        return self._encoding_adapter.output

    @property
    def chat_wire(self) -> chat_encoding_adapters.ChatWire:
        if self._encoding_adapter is None:
            return chat_encoding_adapters.OPENAI_CHAT_WIRE
        return self._encoding_adapter.wire

    def _request_id_prefix(self) -> str:
        return "chatcmpl-"

    def _prompt_tools(self, request: ChatCompletionRequest) -> list[dict] | None:
        """The tools the chat template renders, which can be a subset of
        ``request.tools``: those drive tool-call parsing instead, as a
        web-search wrap-up turn needs for the built-ins it must swallow."""
        if not isinstance(request.tool_choice, str):
            return [
                item.model_dump()
                for item in request.tools or []
                if item.function.name == request.tool_choice.function.name
            ] or None
        if not request.tools:
            return None
        if request._drops_unlisted_tool_calls and request._template_tools is not None:
            return request._template_tools or None
        if self.tool_call_parser == "muse" and request._template_tools:
            return request._template_tools
        return [item.model_dump() for item in request.tools]

    def _effective_tools(self, request: ChatCompletionRequest) -> list[Tool]:
        tools = list(request.tools or [])
        for message in request.messages:
            if (
                isinstance(message, ChatCompletionMessageGenericParam)
                and message.role in ("root", "system", "developer")
                and message.tools
            ):
                tools.extend(message.tools)
        return tools

    def _encode_messages(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        thinking_mode: ThinkingMode,
        tools: list[dict] | None = None,
        *,
        image_data: list,
    ) -> list[int] | None:
        """Encode messages for custom chat_encoding_spec values.

        Returns prompt_ids if handled, None to use default encoding.
        """
        if self._encoding_adapter is not None:
            return self._encoding_adapter.encode_messages(
                messages=messages,
                request=request,
                tools=tools,
                thinking=thinking_mode == ThinkingMode.THINKING,
                image_data=image_data,
            )
        return None

    def _decode_response(self, ret_item: dict[str, Any]) -> str | ErrorResponse:
        """Extract text from response."""
        return ret_item["text"]

    def _get_parsed_response_fields(
        self,
        reasoning_text: str | None,
        tool_calls: list[dict] | None,
    ) -> tuple[str | None, list[dict] | None]:
        """Post-process reasoning and tool_calls before building response."""
        return reasoning_text, tool_calls

    def _should_return_input_ids(self, request: ChatCompletionRequest) -> bool:
        """Whether prompt (input) token ids should be returned via sglext."""
        return request.return_input_ids_in_sglext or get_serving().return_input_ids

    def _should_return_output_ids(self, request: ChatCompletionRequest) -> bool:
        """Whether sampled output token ids should be returned via sglext."""
        return request.return_output_ids_in_sglext or get_serving().return_output_ids

    def _continuous_usage_cached_details(
        self, content: dict[str, Any]
    ) -> PromptTokensDetails | None:
        if not get_serving().enable_cache_report:
            return None
        return PromptTokensDetails(
            cached_tokens=content["meta_info"].get("cached_tokens", 0)
        )

    def _uncounted_prompt_tokens(self) -> int:
        if self._encoding_adapter is None:
            return 0
        return self._encoding_adapter.uncounted_prompt_tokens

    def _reported_prompt_tokens(self, meta_info: dict[str, Any]) -> int:
        return chat_encoding_adapters.reported_prompt_tokens(
            meta_info, self._uncounted_prompt_tokens()
        )

    @staticmethod
    def _sort_tool_message_run(
        run: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        *,
        sort_text_runs: bool = False,
    ) -> list[dict[str, Any]]:
        """Order a tool-message run by tool_call position.

        Templates that associate results by tool_call_id render the run in
        tool_calls order; sorting the run upfront keeps extraction order and
        placeholder order the same. Runs the template itself would refuse to
        associate (missing/duplicate/unknown ids) are left untouched, as are
        text-only runs, whose order text-only templates may rely on, unless
        sort_text_runs is set for a template that pairs results by position.
        """
        if len(run) < 2:
            return run
        call_ids = [tc.get("id") for tc in tool_calls]
        if any(call_id is None for call_id in call_ids) or len(set(call_ids)) != len(
            call_ids
        ):
            return run
        result_ids = [message.get("tool_call_id") for message in run]
        if any(result_id not in call_ids for result_id in result_ids) or len(
            set(result_ids)
        ) != len(result_ids):
            return run
        has_media = any(
            isinstance(message.get("content"), list)
            and any(
                isinstance(part, dict) and part.get("type") in MEDIA_URL_PART_TYPES
                for part in message["content"]
            )
            for message in run
        )
        if not has_media and not sort_text_runs:
            return run
        position = {call_id: index for index, call_id in enumerate(call_ids)}
        return sorted(run, key=lambda message: position[message["tool_call_id"]])

    @classmethod
    def _canonicalize_tool_message_order(
        cls, messages: list[dict[str, Any]], *, sort_text_runs: bool = False
    ) -> list[dict[str, Any]]:
        canonical = []
        index = 0
        while index < len(messages):
            message = messages[index]
            canonical.append(message)
            index += 1
            tool_calls = message.get("tool_calls") or []
            if message.get("role") != "assistant" or not tool_calls:
                continue
            run = []
            while index < len(messages) and messages[index].get("role") in (
                "tool",
                "function",
            ):
                run.append(messages[index])
                index += 1
            canonical.extend(
                cls._sort_tool_message_run(
                    run, tool_calls, sort_text_runs=sort_text_runs
                )
            )
        return canonical

    async def _generate_stream_content(
        self,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        stream_offsets: dict[int, int],
        reasoning_parser_dict: dict,
        parser_dict: dict,
        has_tool_calls: dict[int, bool],
        choice_logprobs: dict | None,
        finish_reason_type: str | None,
        continuous_usage_stats: bool,
        prompt_tokens: dict[int, int],
        reasoning_tokens: dict[int, int],
        completion_tokens: dict[int, int],
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
        *,
        finish_reason: dict[str, Any] | None = None,
        stop_token_ids: list[int] | None = None,
        tool_call_parsing_active: bool | None = None,
        inline_think_splitters: dict[int, _InlineThinkSplitter | None] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate SSE chunks for streaming content."""
        encoding_output = self._encoding_output()
        if encoding_output is not None:
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=self._reported_prompt_tokens(content["meta_info"]),
                    reasoning_tokens=content["meta_info"].get("reasoning_tokens", 0),
                    completion_tokens=content["meta_info"].get("completion_tokens", 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                ).model_dump()
            for chunk in encoding_output.stream_chat_chunks(
                content=content,
                index=index,
                request=request,
                created=created,
                parser_dict=parser_dict,
                has_tool_calls=has_tool_calls,
                choice_logprobs=choice_logprobs,
                finish_reason_type=finish_reason_type,
                usage=usage,
            ):
                yield chunk
            return

        offset = stream_offsets.get(index, 0)
        if get_serving().incremental_streaming_output:
            delta = content["text"]
        else:
            delta = content["text"][offset:]
            stream_offsets[index] = len(content["text"])

        # Attach logprobs to the first chunk emitted this step (reasoning,
        # tool-call, or content) so they aren't dropped when a parser is active
        # nor duplicated across chunks; flush any leftover at the end.
        remaining_logprobs = choice_logprobs

        finishing = finish_reason_type is not None and finish_reason_type != "abort"
        in_inline_reasoning = False
        # Handle reasoning content
        if self.reasoning_parser and request.separate_reasoning:
            reasoning_text, delta = self._process_reasoning_stream(
                index,
                delta,
                reasoning_parser_dict,
                content,
                request,
                finish_reason_type,
            )
            if reasoning_text:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                    ).model_dump()

                yield build_sse_content(
                    omit_null_reasoning=wire.omit_null_delta,
                    chunk_id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=index,
                    reasoning_content=reasoning_text,
                    logprobs=remaining_logprobs,
                    usage=usage,
                    internal_content=wire.internal_content(
                        index, reasoning_text, kind="reasoning"
                    ),
                )
                remaining_logprobs = None

            reasoning_parser = reasoning_parser_dict.get(index)
            if reasoning_parser is not None and wire.ends_reasoning(
                index,
                reasoning_parser.detector,
                reasoning_text,
                finishing=finishing,
            ):
                yield build_sse_content(
                    omit_null_reasoning=wire.omit_null_delta,
                    chunk_id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=index,
                    reasoning_content="",
                )
        elif inline_think_splitters is not None:
            splitter = inline_think_splitters.get(index)
            if splitter is not None:
                # Drain any held </think> prefix on graceful abort too.
                inline_content, delta = splitter.feed(
                    delta, finishing=finish_reason_type is not None
                )
                in_inline_reasoning = splitter.in_reasoning
                if not in_inline_reasoning:
                    inline_think_splitters[index] = None
                if inline_content:
                    usage = None
                    if continuous_usage_stats:
                        usage = UsageProcessor.calculate_token_usage(
                            prompt_tokens=prompt_tokens.get(index, 0),
                            reasoning_tokens=reasoning_tokens.get(index, 0),
                            completion_tokens=completion_tokens.get(index, 0),
                            cached_tokens=self._continuous_usage_cached_details(
                                content
                            ),
                        ).model_dump()

                    yield build_sse_content(
                        omit_null_reasoning=wire.omit_null_delta,
                        chunk_id=wire.response_id(content["meta_info"]["id"]),
                        created=created,
                        model=request.model,
                        index=index,
                        content=inline_content,
                        logprobs=remaining_logprobs,
                        usage=usage,
                        internal_content=wire.internal_content(
                            index, inline_content, kind="content"
                        ),
                    )
                    remaining_logprobs = None

        # Handle tool calls
        if tool_call_parsing_active is None:
            tool_call_parsing_active = self._tool_call_parsing_active(request)
        if (
            tool_call_parsing_active
            and not in_inline_reasoning
            and not (
                self.reasoning_parser
                and request.separate_reasoning
                and self._answer_started(reasoning_parser_dict.get(index))
            )
        ):
            async for chunk in self._process_tool_call_stream(
                index,
                delta,
                parser_dict,
                content,
                request,
                has_tool_calls,
                created=created,
                continuous_usage_stats=continuous_usage_stats,
                flush=finishing,
                wire=wire,
                finish_reason=finish_reason,
                stop_token_ids=stop_token_ids,
            ):
                if chunk:
                    yield chunk

            # Send any remaining tool call arguments when generation finishes
            if finish_reason_type is not None and index in parser_dict:
                parser = parser_dict[index]
                remaining_chunk = self._check_for_unstreamed_tool_args(
                    parser, content, request, index, created=created, wire=wire
                )
                if remaining_chunk:
                    yield remaining_chunk

        else:
            # Regular content
            if delta:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                    ).model_dump()

                yield build_sse_content(
                    omit_null_reasoning=wire.omit_null_delta,
                    chunk_id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=index,
                    content=delta,
                    logprobs=remaining_logprobs,
                    usage=usage,
                    internal_content=wire.internal_content(
                        index, delta, kind="content"
                    ),
                )
                remaining_logprobs = None

        # Flush logprobs still unattached this step — only when a parser is
        # active, since _process_tool_call_stream may consume the delta and emit
        # no content chunk. On the plain path an empty-delta step has no chunk
        # to attach to either way, and a standalone empty-delta logprobs chunk
        # is not a shape clients expect.
        if remaining_logprobs is not None and (
            self.reasoning_parser or self.tool_call_parser
        ):
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=prompt_tokens.get(index, 0),
                    reasoning_tokens=reasoning_tokens.get(index, 0),
                    completion_tokens=completion_tokens.get(index, 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                ).model_dump()

            yield build_sse_content(
                omit_null_reasoning=wire.omit_null_delta,
                chunk_id=wire.response_id(content["meta_info"]["id"]),
                created=created,
                model=request.model,
                index=index,
                logprobs=remaining_logprobs,
                usage=usage,
            )

    def _tool_call_parsing_active(self, request: ChatCompletionRequest) -> bool:
        """Whether this request's output runs through the tool-call parser.

        The reasoning parser is told the same thing, so channel-framed formats
        keep their framing intact exactly when a tool-call parser consumes it.
        """
        if not self.tool_call_parser or request._response_parser_json_response_format:
            return False
        if request._drops_unlisted_tool_calls:
            # The model may call a tool it cannot call now, under `none` or before
            # the tool loads; parsing drops the call, where skipping it leaks markup.
            return True
        if not self._effective_tools(request):
            # With no tools declared, tool_choice only holds its default and limits nothing.
            detector = FunctionCallParser.ToolCallParserEnum[self.tool_call_parser]
            return detector.parses_without_tools()
        return request.tool_choice != "none"

    @staticmethod
    def _answer_started(reasoning_parser: ReasoningParser | None) -> bool:
        """Whether the output opened the answer that the template's grammar
        admits instead of calls, after which no text is a call."""
        return (
            reasoning_parser is not None
            and isinstance(reasoning_parser.detector, ResponseTemplateReasoningDetector)
            and reasoning_parser.detector.answer_started
        )

    def _inline_think_tokens(self) -> tuple[str, str]:
        if self._reasoning_detector is not None:
            return (
                self._reasoning_detector.think_start_token,
                self._reasoning_detector.think_end_token,
            )
        return _QWEN4_THINK_START_TOKEN, _QWEN4_THINK_END_TOKEN

    def _qwen4_inline_thinking_enabled(self, request: ChatCompletionRequest) -> bool:
        ctk = request.chat_template_kwargs or {}
        for enable, effort in (
            (ctk.get("enable_thinking"), ctk.get("reasoning_effort")),
            (None, request.reasoning_effort),
            (
                self.default_chat_template_kwargs.get("enable_thinking"),
                self.default_chat_template_kwargs.get("reasoning_effort"),
            ),
        ):
            if enable is not None:
                return bool(enable)
            if effort is not None:
                return not (
                    (isinstance(effort, str) and effort.lower() in ("off", "none"))
                    or (
                        isinstance(effort, (int, float))
                        and not isinstance(effort, bool)
                        and effort == 0
                    )
                )
        return True

    def _starts_in_inline_reasoning(
        self,
        request: ChatCompletionRequest,
        *,
        tool_call_parsing: bool | None = None,
    ) -> bool:
        if (
            not self.uses_qwen4_thinking_kwargs
            or (self.reasoning_parser and request.separate_reasoning)
            or not (
                self._tool_call_parsing_active(request)
                if tool_call_parsing is None
                else tool_call_parsing
            )
        ):
            return False
        if request._inline_reasoning_open is not None:
            return request._inline_reasoning_open
        start_tok, end_tok = self._inline_think_tokens()
        if request.input_ids is not None:
            return _prompt_opens_inline_reasoning(
                getattr(self.tokenizer_manager, "tokenizer", None),
                request.input_ids,
                start_tok,
                end_tok,
            )
        force_reasoning = self.template_manager.force_reasoning or (
            self._get_reasoning_from_request(request)
            if self.reasoning_parser
            else (
                self.template_manager.chat_template_name is None
                and self._qwen4_inline_thinking_enabled(request)
            )
        )
        return force_reasoning and not (
            request.continue_final_message
            and request.messages
            and request.messages[-1].role == "assistant"
            and end_tok in request.continuation_prefix()
        )

    def _validate_request(
        self,
        request: ChatCompletionRequest,
        *,
        validate_max_output_tokens: bool = True,
    ) -> str | None:
        """Validate that the input is valid."""
        if not request.messages:
            return "Messages cannot be empty."

        template_error = request_chat_template_error(
            request.chat_template_kwargs, self.default_chat_template_kwargs
        )
        if template_error is not None:
            return template_error
        if (
            self.is_qwen4_tokenizer
            and (request.chat_template_kwargs or {}).get("chat_template") is not None
        ):
            return _QWEN4_CHAT_TEMPLATE_UNSUPPORTED_ERROR

        if request.return_sampling_mask and not request.return_meta_info:
            return "return_sampling_mask requires return_meta_info=true."

        top_logprobs_error = self._top_logprobs_error(
            "top_logprobs", request.top_logprobs
        )
        if top_logprobs_error:
            return top_logprobs_error

        if self.is_minimax_m3:
            m3_error = _validate_minimax_m3_request(request)
            if m3_error:
                return m3_error
        if self._encoding_adapter is not None:
            encoding_error = self._encoding_adapter.validate_request(request)
            if encoding_error:
                return encoding_error
        if request.return_flat_raw_output_top_logprobs and not request.return_meta_info:
            return "return_flat_raw_output_top_logprobs requires return_meta_info=true."
        if request.return_flat_raw_sampling_mask and not request.return_meta_info:
            return "return_flat_raw_sampling_mask requires return_meta_info=true."

        media_error = self._validate_media_content(request)
        if media_error:
            return media_error

        effective_tools = self._effective_tools(request)
        has_message_tools = any(
            isinstance(message, ChatCompletionMessageGenericParam)
            and message.role in ("root", "system", "developer")
            and message.tools
            for message in request.messages
        )
        if (
            isinstance(request.tool_choice, str)
            and request.tool_choice.lower() == "required"
            and not effective_tools
        ):
            return "Tools cannot be empty if tool choice is set to required."

        if request.tool_choice is not None and not isinstance(request.tool_choice, str):
            if not effective_tools:
                return "Tools cannot be empty if tool choice is set to a specific tool."
            tool_name = request.tool_choice.function.name
            tool_exists = any(
                tool.function.name == tool_name for tool in effective_tools
            )
            if not tool_exists:
                return f"Tool '{tool_name}' not found in tools list."

        if has_message_tools:
            names = [tool.function.name for tool in effective_tools]
            if len(names) != len(set(names)):
                return "Tool names must be unique across request and message tools."

        # Validate tool definitions
        for i, tool in enumerate(effective_tools):
            if tool.function.parameters is None:
                continue
            try:
                # Rewrite DB/ORM-style aliases (e.g. "varchar", "enum", "int")
                # to standard JSON Schema types before validation. RecursionError
                # guards against hand-crafted cyclic schemas so the request gets
                # a 400 instead of crashing into a 500.
                normalize_json_schema_types(tool.function.parameters)
                hoist_json_schema_defs(tool.function.parameters)
                Draft202012Validator.check_schema(
                    without_schema_identifiers(tool.function.parameters)
                )
            except SchemaError as e:
                return f"Tool {i} function has invalid 'parameters' schema: {str(e)}"
            except RecursionError:
                return (
                    f"Tool {i} function 'parameters' schema is too deeply nested "
                    "or contains a cycle."
                )

        max_output_tokens = request.effective_max_tokens
        server_context_length = get_model().context_length
        if (
            validate_max_output_tokens
            and max_output_tokens
            and server_context_length
            and max_output_tokens > server_context_length
        ) and not get_serving().allow_auto_truncate:
            return (
                f"max_completion_tokens is too large: {max_output_tokens}."
                f"This model supports at most {server_context_length} completion tokens."
            )

        if request.response_format and request.response_format.type == "json_schema":
            schema = getattr(request.response_format.json_schema, "schema_", None)
            if schema is None:
                return "schema_ is required for json_schema response format request."

        return None

    def _validate_media_content(self, request: ChatCompletionRequest) -> str | None:
        if self.tokenizer_manager.model_config.is_multimodal:
            return None

        media_type = next(
            (
                part.type
                for message in request.messages
                if isinstance(message.content, list)
                for part in message.content
                if part.type in _MEDIA_CONTENT_PART_TYPES
            ),
            None,
        )
        if media_type is None:
            return None

        return (
            "Model only supports text input; "
            f"received unsupported content type '{media_type}'."
        )

    def _engine_prompt(
        self, processed_messages: MessageProcessingResult, is_multimodal: bool
    ) -> tuple[str, Any]:
        """Standard VLMs render a text prompt (with placeholder strings) for
        the MM processor to tokenize. Token-first encoders instead produce
        pre-rendered input_ids with single placeholder ids and leave the text
        empty; pass those through rather than re-tokenizing an empty prompt.
        """
        # Lossy tokenizers must preserve control-token IDs. Media usually needs text
        # expansion; Qwen4 processors and mistral-common image placeholders can be
        # expanded from IDs.
        has_media = (
            processed_messages.image_data
            or processed_messages.video_data
            or processed_messages.audio_data
        )
        prefers_prompt_ids = (
            self._prompt_text_round_trip_is_lossy
            and isinstance(processed_messages.prompt_ids, list)
            and processed_messages.prompt_ids
            and (
                getattr(self, "is_qwen4_tokenizer", False)
                or not has_media
                or uses_mistral_common_image_placeholders(
                    uses_mistral_common=self._uses_mistral_common_tokenizer,
                    lossy_round_trip=self._prompt_text_round_trip_is_lossy,
                    image_data=processed_messages.image_data,
                    video_data=processed_messages.video_data,
                    audio_data=processed_messages.audio_data,
                )
            )
        )
        if (
            is_multimodal
            and not chat_encoding.spec_renders_prompt_ids(self.chat_encoding_spec)
            and not prefers_prompt_ids
        ):
            return "text", processed_messages.prompt
        if isinstance(processed_messages.prompt_ids, str):
            return "text", processed_messages.prompt_ids
        return "input_ids", processed_messages.prompt_ids

    def _text_only_prompt_ids_are_reusable(
        self, is_multimodal: bool, *, has_media: bool
    ) -> bool:
        # Moss-VL invokes its processor for text-only requests, and that processor
        # requires the rendered text rather than pre-tokenized ids.
        is_moss_vl = (
            "MossVLForConditionalGeneration"
            in self.tokenizer_manager.model_config.hf_config.architectures
        )
        return (
            is_multimodal
            and not is_moss_vl
            and self.chat_encoding_spec is None
            and self.template_manager.chat_template_name is None
            and not self._prompt_text_round_trip_is_lossy
            and not self._tokenizer_auto_adds_specials
            and not has_media
        )

    def _can_reuse_text_only_prompt_ids(
        self, processed_messages: MessageProcessingResult, is_multimodal: bool
    ) -> bool:
        has_media = bool(
            processed_messages.image_data
            or processed_messages.video_data
            or processed_messages.audio_data
            or processed_messages.modalities
        )
        return (
            self._text_only_prompt_ids_are_reusable(is_multimodal, has_media=has_media)
            and isinstance(processed_messages.prompt_ids, list)
            and bool(processed_messages.prompt_ids)
        )

    def _needs_prompt_text(
        self,
        is_multimodal: bool,
        *,
        sends_text_only_prompt_as_ids: bool,
        has_media: bool,
    ) -> bool:
        if not is_multimodal:
            return False
        # A prompt that goes to the engine as ids has one reader of its text left:
        # _prompt_ends_with_open_reasoning, for a detector with an optional opener.
        detector = self._reasoning_detector
        tokenizer = self.tokenizer_manager.tokenizer
        if (
            isinstance(detector, BaseReasoningFormatDetector)
            and tokenizer is not None
            and detector.get_optional_think_start_token_id(tokenizer) is not None
        ):
            return True
        return not (
            sends_text_only_prompt_as_ids
            and self._text_only_prompt_ids_are_reusable(
                is_multimodal, has_media=has_media
            )
        )

    def _prepare_reasoning_effort(self, request: ChatCompletionRequest) -> None:
        reasoning_effort = None
        # Qwen4 and mistral-common resolve the field and kwargs together in
        # _process_messages, which rejects a conflict that copying the kwargs
        # value here would hide.
        if (
            not self.uses_qwen4_thinking_kwargs
            and not self._uses_mistral_common_tokenizer
            and not uses_hunyuan_reasoning_effort(
                self.reasoning_parser, self.template_manager.reasoning_config
            )
        ):
            template_kwargs = request.chat_template_kwargs or {}
            reasoning_effort = template_kwargs.get("reasoning_effort")
            # Keep an explicit effort for template rendering and output parsing.
            if (
                reasoning_effort is None
                or self.chat_encoding_spec is not None
                or self.template_manager.chat_template_name is not None
            ) and not mistral_template_renders_null_effort(
                request,
                uses_mistral_common=self._uses_mistral_common_tokenizer,
                reasoning_config=self.template_manager.reasoning_config,
            ):
                template_kwargs.pop("reasoning_effort", None)

        if self.is_gpt_oss and reasoning_effort == "none":
            raise ValueError(
                f"Harmony does not support reasoning effort {reasoning_effort}"
            )

        if reasoning_effort is not None:
            request.reasoning_effort = reasoning_effort

    def _convert_to_internal_request(
        self,
        request: ChatCompletionRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, ChatCompletionRequest]:

        # Header-based opt-in (same rationale as request_headers.py).
        if raw_request is not None and not request.return_input_ids_in_sglext:
            if raw_request.headers.get("x-sglext-return-input-ids") == "1":
                request.return_input_ids_in_sglext = True

        if raw_request is not None and not request.return_output_ids_in_sglext:
            if raw_request.headers.get("x-sglext-return-output-ids") == "1":
                request.return_output_ids_in_sglext = True

        self._prepare_reasoning_effort(request)

        if request.stream:
            if request.return_prompt_token_ids:
                raise ValueError(
                    "return_prompt_token_ids is not supported with streaming. "
                    "Please set stream=false when using return_prompt_token_ids=true."
                )
            if request.return_token_ids:
                raise ValueError(
                    "return_token_ids is not supported with streaming on "
                    "/v1/chat/completions. Please set stream=false when using "
                    "return_token_ids=true."
                )
            if request.return_meta_info:
                raise ValueError(
                    "return_meta_info is not supported with streaming. "
                    "Please set stream=false when using return_meta_info=true."
                )

        is_multimodal = self.tokenizer_manager.model_config.is_multimodal

        # Process messages and apply chat template
        processed_messages = self._process_messages(
            request, is_multimodal, sends_text_only_prompt_as_ids=True
        )
        # Build sampling parameters
        sampling_params = request.to_sampling_params(
            stop=processed_messages.stop,
            model_generation_config=self.default_sampling_params,
            tool_call_constraint=processed_messages.tool_call_constraint,
            renderer_handles_response_format=self._renders_response_format(),
            tool_call_constraint_covers_answer=(
                processed_messages.tool_call_constraint_covers_answer
            ),
            tool_call_constraint_covers_answer=(
                processed_messages.tool_call_constraint_covers_answer
            ),
        )
        set_request_section_stop(sampling_params, processed_messages.section_stop)
        set_request_reasoning_end_token_ids(
            sampling_params, processed_messages.reasoning_end_token_ids
        )
        self._set_answer_frame_off(sampling_params)
        set_request_reasoning_open(
            sampling_params,
            processed_messages.require_reasoning
            and self._continues_open_reasoning(request),
        )
        sampling_params = self._resolve_speculative_sampling_defaults(
            request, sampling_params
        )

        # Handle single vs multiple requests
        if request.input_ids is not None or self._can_reuse_text_only_prompt_ids(
            processed_messages, is_multimodal
        ):
            prompt_kwargs = {"input_ids": processed_messages.prompt_ids}
        else:
            prompt_key, prompt_value = self._engine_prompt(
                processed_messages, is_multimodal
            )
            prompt_kwargs = {prompt_key: prompt_value}

        # Extract custom labels from raw request headers
        custom_labels = self.extract_custom_labels(raw_request)
        _inject_supernode_peer_hint(raw_request, sampling_params)

        # Extract routed_dp_rank from header (has higher priority than body)
        effective_routed_dp_rank = self.extract_routed_dp_rank_from_header(
            raw_request, request.routed_dp_rank
        )

        # Resolve LoRA adapter from model parameter or explicit lora_path
        lora_path = self._resolve_lora_path(request.model, request.lora_path)
        img_max_dynamic_patch, vid_max_dynamic_patch = _extract_max_dynamic_patch(
            request
        )
        adapted_request = GenerateReqInput(
            **prompt_kwargs,
            image_data=processed_messages.image_data,
            video_data=processed_messages.video_data,
            audio_data=processed_messages.audio_data,
            sampling_params=sampling_params,
            return_logprob=request.logprobs,
            logprob_start_len=-1,
            top_logprobs_num=request.top_logprobs or 0,
            return_sampling_mask=request.return_sampling_mask,
            sampling_logprobs_mode=request.sampling_logprobs_mode,
            stream=request.stream,
            return_text_in_logprobs=True,
            return_flat_raw_output_top_logprobs=request.return_flat_raw_output_top_logprobs,
            # GenerateReqInput rejects b64 without a flat flag; chat has only the output one
            return_flat_raw_top_logprobs_b64=(
                request.return_flat_raw_output_top_logprobs
                and request.return_flat_raw_top_logprobs_b64
            ),
            return_flat_raw_sampling_mask=request.return_flat_raw_sampling_mask,
            return_flat_raw_sampling_mask_b64=(
                request.return_flat_raw_sampling_mask
                and request.return_flat_raw_sampling_mask_b64
            ),
            modalities=processed_messages.modalities,
            lora_path=lora_path,
            bootstrap_host=request.bootstrap_host,
            bootstrap_port=request.bootstrap_port,
            bootstrap_room=request.bootstrap_room,
            routed_dp_rank=effective_routed_dp_rank,
            disagg_prefill_dp_rank=request.disagg_prefill_dp_rank,
            return_hidden_states=request.return_hidden_states,
            return_routed_experts=request.return_routed_experts,
            routed_experts_start_len=request.routed_experts_start_len,
            rid=request.rid,
            session_id=request.session_id,
            extra_key=request.extra_key,
            cache_salt=request.cache_salt,
            require_reasoning=processed_messages.require_reasoning,
            priority=request.priority,
            routing_key=self.extract_routing_key(raw_request),
            custom_labels=custom_labels,
            custom_logit_processor=request.custom_logit_processor,
            images_config=request.images_config,
            video_config=_build_video_config(request),
            mm_processor_kwargs=request.mm_processor_kwargs,
            image_max_dynamic_patch=img_max_dynamic_patch,
            video_max_dynamic_patch=vid_max_dynamic_patch,
            max_dynamic_patch=request.max_dynamic_patch,
            use_audio_in_video=request.use_audio_in_video,
            return_prompt_token_ids=(
                request.return_prompt_token_ids
                or request.return_token_ids
                or self._should_return_input_ids(request)
            ),
        )
        if (
            raw_request is not None
            and envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get()
        ):
            apply_header_overrides(adapted_request, raw_request.headers)

        if processed_messages.uses_response_template:
            self._set_response_parser_context(
                request,
                adapted_request,
                tool_call_constraint=processed_messages.tool_call_constraint,
                tools=(
                    self._effective_tools(request)
                    if self._tool_call_parsing_active(request)
                    else []
                ),
                template_tool_call_grammar=processed_messages.template_tool_call_grammar,
                message_start_tool_call_constraint=(
                    processed_messages.message_start_tool_call_constraint
                ),
            )
        adapted_request.initial_reasoning_state = self._resolve_initial_reasoning_state(
            request,
            processed_messages,
            require_reasoning=adapted_request.require_reasoning,
        )
        # Match the tokenizer manager's effective sampling parameters.
        request._answer_grammar = has_answer_grammar(
            {
                **(get_serving().preferred_sampling_params or {}),
                **adapted_request.sampling_params,
            }
        )
        return adapted_request, request

    def _tool_call_stripped_excludes(self) -> tuple[str, str] | None:
        # The reasoning parser owns think tokens in free text. Hunyuan excludes
        # them inside tool arguments, where they must remain forbidden.
        if self._reasoning_detector is None or self.tool_call_parser == "hunyuan":
            return None
        return (
            self._reasoning_detector.think_start_token,
            self._reasoning_detector.think_end_token,
        )

    def _tool_call_constraint(
        self,
        request: ChatCompletionRequest,
        parser: FunctionCallParser,
        *,
        thinking_mode: bool,
        allow_auto_structural_tag: bool,
    ) -> ToolCallConstraint | None:
        """The tool-call constraint, serialized and cached across requests;
        response-template parsers build theirs per request."""
        # Check before cache lookup: the client grammar is not part of the tag key.
        if (
            request.tool_choice == "auto"
            and parser.detector.requires_native_tool_constraint
            and (
                not request.parallel_tool_calls or parser.constrains_auto_tool_choice()
            )
            and (
                not allow_auto_structural_tag
                or request.regex
                or request.ebnf
                or (
                    request.response_format is not None
                    and request.response_format.type != "text"
                )
            )
        ):
            raise ValueError(
                "Automatic tool choice with strict tools or parallel_tool_calls=False "
                "requires XGrammar without another output constraint."
            )
        template_parser = isinstance(parser.detector, ResponseTemplateToolDetector)
        # Template tags can use think literals as their own closers.
        stripped_excludes = (
            None if template_parser else self._tool_call_stripped_excludes()
        )
        full_assistant_constraint = parser.uses_full_assistant_constraint()
        key = None
        # Unconstrained automatic choice, the common case, stays unkeyed so it
        # never pays for the key.
        if not template_parser and (
            request.tool_choice != "auto"
            or parser.constrains_auto_tool_choice()
            or full_assistant_constraint
        ):
            key = tool_call_constraint_key(
                tool_call_parser=self.tool_call_parser,
                tools=parser.tools,
                tool_strict_level=parser.tool_strict_level,
                tool_choice=request.tool_choice,
                parallel_tool_calls=request.parallel_tool_calls,
                thinking_mode=thinking_mode,
                stripped_excludes=stripped_excludes,
                full_assistant_constraint=full_assistant_constraint,
            )
        if key is not None:
            cached = self._tool_call_constraint_cache.get(key)
            if cached is not None:
                return cached
        constraint = parser.get_structure_constraint(
            request.tool_choice,
            parallel_tool_calls=request.parallel_tool_calls,
            thinking_mode=thinking_mode,
            allow_auto_structural_tag=allow_auto_structural_tag,
        )
        if (
            constraint is not None
            and constraint[0] == "structural_tag"
            and stripped_excludes is not None
        ):
            strip_structural_tag_excludes(constraint[1], stripped_excludes)
        if key is None:
            return constraint
        return self._tool_call_constraint_cache.put(key, constraint)

    def _set_response_parser_context(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        *,
        tool_call_constraint: ToolCallConstraint | None,
        tools: List[Tool],
        template_tool_call_grammar: bool = False,
        message_start_tool_call_constraint: (
            Callable[[], ToolCallConstraint | None] | None
        ) = None,
    ) -> None:
        """Give response-template parsers the rendered assistant prefill.

        `tools` are the tools whose calls the tool-call parser reads."""
        prefix = adapted_request.text
        if not isinstance(prefix, str) and adapted_request.input_ids:
            prefix = self.tokenizer_manager.tokenizer.decode(
                adapted_request.input_ids,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
        prefix = prefix or ""
        request._response_parser_prefix = prefix
        request._response_parser_tool_grammar = template_tool_call_grammar
        sampling_params = adapted_request.sampling_params or {}
        if template_tool_call_grammar:
            self._fit_tool_call_grammar_to_prefix(
                request,
                adapted_request,
                sampling_params,
                prefix,
                message_start_tool_call_constraint,
            )
        # Structural tags, regex and EBNF can describe the template's own
        # framing, so only JSON-schema output bypasses the template.
        if sampling_params.get("json_schema"):
            self._set_json_grammar_start(
                request,
                adapted_request,
                sampling_params,
                prefix,
                tool_call_constraint,
                tools,
            )

    def _fit_tool_call_grammar_to_prefix(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        sampling_params: dict[str, Any],
        prefix: str,
        message_start_tool_call_constraint: (
            Callable[[], ToolCallConstraint | None] | None
        ),
    ) -> None:
        """Fit the template's tool-call grammar to where `prefix` leaves the
        output: at the message start, inside an answer, or after reasoning."""
        detector = self._reasoning_detector
        if not isinstance(detector, ResponseTemplateReasoningDetector):
            return
        starts_message = detector.starts_message(prefix)
        message_start_constraint = (
            message_start_tool_call_constraint()
            if starts_message and message_start_tool_call_constraint is not None
            else None
        )
        if message_start_constraint is not None:
            # Output that starts the assistant message may skip the reasoning,
            # so the grammar then covers the reasoning from the first token.
            tag = message_start_constraint[1]
            sampling_params["structural_tag"] = json.dumps(
                tag.model_dump(by_alias=True)
            )
            set_request_reasoning_in_grammar(
                sampling_params, adapted_request.require_reasoning
            )
        elif (
            request.tool_choice in ("auto", "none")
            and (rest := detector.answer_rest_structural_tag(prefix)) is not None
        ):
            # A continued answer never reaches the reasoning end the grammar
            # would wait for, so its grammar covers only the rest of the answer.
            sampling_params["structural_tag"] = json.dumps(rest)
            adapted_request.require_reasoning = False
        elif (
            request.tool_choice == "auto"
            and adapted_request.require_reasoning
            and starts_message
        ):
            # The grammar would wait for the reasoning end, which output that
            # skips the reasoning never reaches.
            raise ValueError(
                "cannot enforce automatic tool choice on output that may skip "
                "the reasoning for this response template"
            )

    def _set_json_grammar_start(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        sampling_params: dict[str, Any],
        prefix: str,
        tool_call_constraint: ToolCallConstraint | None,
        tools: List[Tool],
    ) -> None:
        """Record where JSON-schema output starts, framing a JSON answer with
        the template's own grammar where it can."""
        detector = self._reasoning_detector
        # The scheduler defers the grammar to the reasoning's end only when
        # the reasoning parser's think_end_token encodes to token ids.
        reasoning_gated = (
            adapted_request.require_reasoning
            and detector is not None
            and bool(detector.get_think_end_token_ids(self.tokenizer_manager.tokenizer))
        )
        request._response_parser_grammar_start = (
            GRAMMAR_AFTER_REASONING if reasoning_gated else GRAMMAR_FROM_START
        )
        # Unless the schema is the required/named tool call itself, the JSON
        # is response data, and template syntax inside its strings is literal.
        json_answer = (
            tool_call_constraint is None or tool_call_constraint[0] != "json_schema"
        )
        # A JSON answer released at the reasoning end still opens the answer;
        # the forced tool-call array stays bare JSON.
        if (
            reasoning_gated
            and json_answer
            and isinstance(detector, ResponseTemplateReasoningDetector)
        ):
            tag, from_start = self._json_answer_structural_tag(
                request,
                detector,
                json.loads(sampling_params["json_schema"]),
                prefix,
                tools,
            )
            if tag is not None:
                sampling_params["structural_tag"] = json.dumps(tag)
                del sampling_params["json_schema"]
                set_request_reasoning_in_grammar(sampling_params, from_start)
                request._response_parser_grammar_start = GRAMMAR_AT_ANSWER
        # The template's JSON-answer grammar admits native calls instead of
        # the answer, which tool extraction still reads.
        request._response_parser_json_response_format = (
            json_answer and request._response_parser_grammar_start != GRAMMAR_AT_ANSWER
        )

    def _json_answer_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        detector: ResponseTemplateReasoningDetector,
        json_schema: Any,
        prefix: str,
        tools: List[Tool],
    ) -> tuple[dict[str, Any] | None, bool]:
        """The template's tag for a JSON answer, and whether it covers the
        output from the first token."""
        # Calls instead of the answer take the template's framing, which only
        # a response-template tool parser reads.
        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        tool_dicts = []
        if (
            tools
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
        ):
            parser = FunctionCallParser(
                tools, self.tool_call_parser, tokenizer=self.tokenizer_manager.tokenizer
            )
            tool_dicts = [tool.model_dump() for tool in parser.structural_tag_tools()]
        parallel_tool_calls = request.parallel_tool_calls is not False
        from_start = detector.starts_message(prefix)
        tag = detector.json_answer_structural_tag(
            json_schema,
            tools=tool_dicts,
            parallel_tool_calls=parallel_tool_calls,
            message_start=from_start,
        )
        if tag is None and from_start:
            from_start = False
            tag = detector.json_answer_structural_tag(
                json_schema,
                tools=tool_dicts,
                parallel_tool_calls=parallel_tool_calls,
            )
        return tag, from_start

    def _takes_turn_grammar(
        self, request: ChatCompletionRequest, *, output_constrained: bool
    ) -> bool:
        """Whether a turn nothing else constrains takes the template's grammar."""
        return (
            request.tool_choice in ("auto", "none")
            and not (
                output_constrained
                or request.regex
                or request.ebnf
                or (
                    request.response_format is not None
                    and request.response_format.type != "text"
                )
            )
            and self._template_turn_grammar()
        )

    def _record_template_tool_call_grammar(
        self,
        request: ChatCompletionRequest,
        result: MessageProcessingResult,
        parser: FunctionCallParser,
    ) -> None:
        """Record whether the tool-call constraint is the template's own
        grammar, which parsing then relies on."""
        tool_call_constraint = result.tool_call_constraint
        client_grammar = (
            request.regex
            or request.ebnf
            or (
                request.response_format is not None
                and request.response_format.type == "structural_tag"
            )
        )
        # A client grammar replaces the tag that holds automatic calls to strictness
        # or count; a JSON answer is checked where its tag is derived.
        if (
            request.tool_choice == "auto"
            and tool_call_constraint is not None
            and client_grammar
        ):
            raise ValueError(
                "cannot enforce strict tools or parallel_tool_calls=False with "
                "automatic tool choice under another output constraint for "
                "this response template"
            )
        result.template_tool_call_grammar = (
            tool_call_constraint is not None
            and tool_call_constraint[0] == "structural_tag"
            # Another output constraint replaces the tool-call tag.
            and not (
                client_grammar
                or (
                    request.response_format is not None
                    and request.response_format.type != "text"
                )
            )
        )
        if result.template_tool_call_grammar:
            result.message_start_tool_call_constraint = lambda: (
                self._message_start_tool_call_constraint(request, result, parser)
            )

    def _message_start_tool_call_constraint(
        self,
        request: ChatCompletionRequest,
        result: MessageProcessingResult,
        parser: FunctionCallParser,
    ) -> ToolCallConstraint | None:
        """The template tool-call constraint for output that starts the
        assistant message, which it then covers from the first token."""
        tag = parser.detector.get_structural_tag(
            tools=parser.structural_tag_tools(),
            tool_choice=request.tool_choice,
            thinking_mode=result.require_reasoning,
            parallel_tool_calls=request.parallel_tool_calls,
            message_start=True,
        )
        return None if tag is None else ("structural_tag", tag)

    def _settle_response_template_stop(
        self,
        text: str,
        finish_reason: dict[str, Any] | None,
        request: ChatCompletionRequest | ResponsesRequest,
        output: str,
    ) -> str:
        """Restore a stopped call's closer or trim a stop after an answer."""
        if not isinstance(finish_reason, dict) or not (
            request._response_parser_tool_grammar
            or request._response_parser_grammar_start is not None
        ):
            return text
        matched = finish_reason.get("matched")
        tokenizer = self.tokenizer_manager.tokenizer
        closer = tool_close_tokens(self.tool_call_parser, tokenizer).get(matched)
        if request._response_parser_tool_grammar:
            if (
                finish_reason.get("type") != "stop"
                or not isinstance(matched, int)
                or (
                    # A caller's own stop token may end the call anywhere.
                    isinstance(request, ChatCompletionRequest)
                    and matched in (request.stop_token_ids or ())
                )
            ):
                return text
            detector = FunctionCallParser.ToolCallParserEnum[self.tool_call_parser](
                tokenizer=tokenizer,
                prefix=request._response_parser_prefix,
                tools=request.tools,
                constrained=True,
            )
            if closer is None:
                return text + (detector.open_call_closer(output) or "")
            trim = detector.open_call_closer(output[: -len(closer)]) is None
        else:
            trim = request._response_parser_grammar_start == GRAMMAR_FROM_START
        if (
            not closer
            or not text.endswith(closer)
            or (isinstance(request, ChatCompletionRequest) and request.no_stop_trim)
        ):
            return text
        if not request._response_parser_tool_grammar and not trim:
            # Check the whole output: an earlier streamed chunk may open JSON.
            detector = self._reasoning_detector
            if isinstance(detector, ResponseTemplateReasoningDetector):
                parser = ReasoningParser(
                    model_type=self.reasoning_parser,
                    request=request,
                    tokenizer=tokenizer,
                )
                trim = parser.detector.json_output_started(output)
            else:
                trim = detector.think_end_token in output
        return text[: -len(closer)] if trim else text

    def _template_turn_grammar(self) -> bool:
        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        return (
            envs.SGLANG_ENABLE_RESPONSE_TEMPLATE_TURN_GRAMMAR.get()
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
            and tool_detector.constrains_every_turn
            # Other backends cannot compile its structural tag.
            and self.tokenizer_manager.config_value("grammar_backend") == "xgrammar"
        )

    def _requires_response_template_detokenization(
        self, request: ChatCompletionRequest
    ) -> bool:
        if isinstance(self._reasoning_detector, ResponseTemplateReasoningDetector):
            return True

        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        return (
            request.tool_choice != "none"
            and bool(self._effective_tools(request))
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
        )

    def _renders_response_format(self) -> bool:
        return (
            self._encoding_adapter is not None
            and self._encoding_adapter.renders_response_format
        )

    def _answer_json_schema(self, request: ChatCompletionRequest) -> Optional[str]:
        """The JSON schema response_format holds the answer to, if any."""
        response_format = request.response_format
        if response_format is None or request.regex or request.ebnf:
            return None
        if response_format.type == "json_object":
            return '{"type": "object"}'
        if response_format.type != "json_schema":
            return None
        renderer_handles = (
            self._encoding_adapter is not None
            and self._encoding_adapter.renders_response_format
        )
        if response_format.json_schema.strict is False and renderer_handles:
            return None
        return convert_json_schema_to_str(response_format.json_schema.schema_)

    def _build_answer_tool_call_constraint(
        self,
        request: ChatCompletionRequest,
        parser: FunctionCallParser,
        answer_json_schema: str,
        *,
        thinking_mode: bool,
    ) -> Optional[ToolCallConstraint]:
        """Compose ``OrFormat(json_answer, tool_calls)`` on xgrammar; skips
        ``_tool_call_constraint_cache`` because ``GrammarManager`` caches
        compiled grammars by the full serialized structural tag."""
        if (
            self.tokenizer_manager.config_value("grammar_backend") != "xgrammar"
            or isinstance(parser.detector, ResponseTemplateToolDetector)
            or isinstance(self._reasoning_detector, ResponseTemplateReasoningDetector)
        ):
            return None
        serving = get_serving()
        constraint = parser.get_answer_structure_constraint(
            answer_json_schema,
            parallel_tool_calls=request.parallel_tool_calls,
            thinking_mode=thinking_mode,
            any_whitespace=not serving.constrained_json_disable_any_whitespace,
            max_whitespace_cnt=serving.constrained_json_max_whitespace_cnt,
        )
        stripped_excludes = self._tool_call_stripped_excludes()
        if (
            constraint is not None
            and constraint[0] == "structural_tag"
            and stripped_excludes is not None
        ):
            strip_structural_tag_excludes(constraint[1], stripped_excludes)
        return constraint

    def _process_messages(
        self,
        request: ChatCompletionRequest,
        is_multimodal: bool,
        *,
        output_constrained: bool = False,
        answer_json_schema: Optional[str] = None,
        sends_text_only_prompt_as_ids: bool = False,
    ) -> MessageProcessingResult:
        """Process chat messages and apply chat template"""
        self._apply_request_defaults(request)

        # GptOss model needs to keep special tokens for harmony parsing
        if self.is_gpt_oss or self.is_gemma4:
            request.skip_special_tokens = False

        self._patch_reasoning_skip_special_tokens(request)

        thinking_mode = self._get_reasoning_from_request(request)
        effective_tools = self._effective_tools(request)

        tools = None
        if effective_tools and request.tool_choice != "none":
            request.skip_special_tokens = False
            tools = self._prompt_tools(request)

        # When input_ids are provided, skip template tokenization entirely;
        # only stop tokens and tool_call_constraint are needed.
        if request.input_ids is not None:
            result = MessageProcessingResult(
                prompt="",
                prompt_ids=request.input_ids,
                image_data=request._input_image_data,
                audio_data=None,
                video_data=None,
                modalities=[],
                stop=request.stop or [],
            )
        elif self.template_manager.chat_template_name is None:
            result = self._apply_jinja_template(
                request,
                tools,
                is_multimodal,
                sends_text_only_prompt_as_ids=sends_text_only_prompt_as_ids,
            )
        else:
            result = self._apply_conversation_template(request, is_multimodal)

        # Share one prompt-derived state across XGrammar, the scheduler's reasoning
        # gate and inline output parsing.
        prompt_opens_reasoning = False
        if self.uses_qwen4_thinking_kwargs:
            start_tok, end_tok = self._inline_think_tokens()
            prompt_opens_reasoning = _prompt_opens_inline_reasoning(
                getattr(self.tokenizer_manager, "tokenizer", None),
                result.prompt_ids,
                start_tok,
                end_tok,
                result.prompt if isinstance(result.prompt, str) else "",
            )
            request._inline_reasoning_open = prompt_opens_reasoning

        # SGLang's ReasonerGrammarBackend owns the reasoning prefix
        # when --reasoning-parser is configured, so builtin xgrammar
        # tags must describe only the post-reasoning tool-call suffix.
        xgrammar_reasoning = (
            prompt_opens_reasoning if self.uses_qwen4_thinking_kwargs else thinking_mode
        ) and (self.reasoning_parser is None)
        # That prefix is unconstrained, and unseparated it reaches the tool parser.
        request._response_parser_unconstrained_thinking = (
            bool(self.reasoning_parser) and not request.separate_reasoning
        )
        tool_call_constraint = None
        tool_call_constraint_covers_answer = False
        template_tool_parser = None
        if answer_json_schema is None:
            answer_json_schema = self._answer_json_schema(request)
        tool_call_stop = None
        section_stop = None
        required_parsed_natively = False
        if answer_json_schema is None:
            answer_json_schema = self._answer_json_schema(request)
        kimi_k3_tool_grammar = (
            self.chat_encoding_spec == "kimi_k3" and self.tool_call_parser == "kimi_k3"
        )
        if effective_tools and request.tool_choice != "none":
            if self.tool_call_parser:
                parser = FunctionCallParser(
                    effective_tools,
                    self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                if self._continued_tool_call(request):
                    parser.validate_tool_call_prefill(
                        request,
                        output_constrained=output_constrained
                        or answer_json_schema is not None,
                    )
                    if request.stop_regex and not request.no_stop_trim:
                        self._validate_tool_stop_regex(request)
                if self.tool_call_parser == "hunyuan" and self.reasoning_parser is None:
                    # Both tool-only and answer-or-tools grammars must close an open span.
                    xgrammar_reasoning = self._prompt_ends_with(
                        result.prompt_ids, parser.detector.think_start_token
                    )
                if answer_json_schema is not None and request.tool_choice == "auto":
                    answer_parser: Optional[FunctionCallParser] = parser
                    if (
                        request._drops_unlisted_tool_calls
                        and request._template_tools is not None
                    ):
                        visible_names = {
                            (tool.get("function") or {}).get("name")
                            for tool in request._template_tools
                            if isinstance(tool, dict)
                        }
                        visible_tools = [
                            tool
                            for tool in effective_tools
                            if tool.function.name in visible_names
                        ]
                        answer_parser = (
                            FunctionCallParser(
                                visible_tools,
                                self.tool_call_parser,
                                tokenizer=self.tokenizer_manager.tokenizer,
                            )
                            if visible_tools
                            else None
                        )
                    if answer_parser is not None:
                        tool_call_constraint = self._build_answer_tool_call_constraint(
                            request,
                            answer_parser,
                            answer_json_schema,
                            thinking_mode=xgrammar_reasoning,
                        )
                    if tool_call_constraint is not None:
                        tool_call_constraint_covers_answer = True
                        # Enable the answer-branch output-parsing guard when text
                        # reaching the tool parser starts at the OrFormat boundary.
                        request._answer_or_tools_constrained = (
                            not xgrammar_reasoning
                            and (
                                self.reasoning_parser is None
                                or request.separate_reasoning
                            )
                        )
                if tool_call_constraint is None:
                    if parser.uses_full_assistant_constraint():
                        enable_thinking = (request.chat_template_kwargs or {}).get(
                            "enable_thinking"
                        )
                        constraint_thinking_mode = (
                            True if enable_thinking is None else bool(enable_thinking)
                        )
                    else:
                        constraint_thinking_mode = xgrammar_reasoning
                    tool_call_constraint = self._tool_call_constraint(
                        request,
                        parser,
                        thinking_mode=constraint_thinking_mode,
                        allow_auto_structural_tag=(
                            self.tokenizer_manager.config_value("grammar_backend")
                            == "xgrammar"
                        ),
                    )
                required_parsed_natively = parser.detector.parses_required_natively()
                if isinstance(parser.detector, ResponseTemplateToolDetector):
                    template_tool_parser = parser
                if (
                    self.chat_encoding_spec == "kimi_k3"
                    and not tool_call_constraint_covers_answer
                ):
                    tool_call_stop = parser.detector.eot_token
                    if (
                        isinstance(parser.detector, KimiK3Detector)
                        and tool_call_constraint is not None
                        and tool_call_constraint[0] == "structural_tag"
                    ):
                        # The grammar closes the section right after a call, so
                        # reasoning that quotes the closer does not end the turn.
                        tool_call_stop = None
                        section_stop = CALL_CLOSE + TOOLS_CLOSE
            if (
                tool_call_constraint is None
                and not required_parsed_natively
                and not kimi_k3_tool_grammar
                and (
                    request.tool_choice == "required"
                    or isinstance(request.tool_choice, ToolChoice)
                )
            ):
                json_schema = get_json_schema_constraint(
                    effective_tools,
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                )
                tool_call_constraint = ("json_schema", json_schema)
        elif effective_tools and kimi_k3_tool_grammar:
            if (
                answer_json_schema is not None
                and self.reasoning_parser == "kimi_k3"
                and request.separate_reasoning
            ):
                none_parser = FunctionCallParser(
                    [],
                    self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                tool_call_constraint = self._build_answer_tool_call_constraint(
                    request,
                    none_parser,
                    answer_json_schema,
                    thinking_mode=xgrammar_reasoning,
                )
                tool_call_constraint_covers_answer = tool_call_constraint is not None
            if tool_call_constraint is None:
                tool_call_constraint = (
                    "structural_tag",
                    KimiK3Detector().get_structural_tag(
                        effective_tools,
                        tool_choice="none",
                        thinking_mode=xgrammar_reasoning,
                    ),
                )

        if (
            tool_call_constraint is None
            and answer_json_schema is not None
            and request.tool_choice == "auto"
            and effective_tools
            and self.tool_call_parser
            and template_tool_parser is None
        ):
            logger.warning(
                "The %s tool-call parser cannot combine tool calls with a JSON "
                "response format; the format covers the whole output, so the "
                "model cannot call tools.",
                self.tool_call_parser,
            )

        if tool_call_constraint is None and self._takes_turn_grammar(
            request, output_constrained=output_constrained
        ):
            # Unconstrained turns still take the template's framing: reasoning,
            # then calls with any arguments or the answer.
            if template_tool_parser is None:
                template_tool_parser = FunctionCallParser(
                    [],
                    self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
            tag = template_tool_parser.detector.get_structural_tag(
                tools=template_tool_parser.structural_tag_tools(),
                tool_choice=request.tool_choice,
                thinking_mode=xgrammar_reasoning,
                parallel_tool_calls=request.parallel_tool_calls,
            )
            if tag is not None:
                tool_call_constraint = ("structural_tag", tag)

        if tool_call_stop is not None:
            if isinstance(result.stop, str):
                result.stop = [result.stop]
            elif result.stop is None:
                result.stop = []
            else:
                result.stop = list(result.stop)
            if tool_call_stop not in result.stop:
                result.stop.append(tool_call_stop)

        # Configured after rendering so the detokenization options never reach
        # the chat template.
        if self._requires_response_template_detokenization(request):
            configure_response_template_request(request)
            result.uses_response_template = True
        result.tool_call_constraint = tool_call_constraint
        result.tool_call_constraint_covers_answer = tool_call_constraint_covers_answer
        # A continued or pre-tokenized prompt may have closed its think block already;
        # the scheduler would then hold the grammar for a </think> that never comes.
        # Only Qwen4 fills this state today; None keeps the thinking setting.
        result.require_reasoning = (
            thinking_mode and request._inline_reasoning_open is not False
        )
        if template_tool_parser is not None and result.uses_response_template:
            self._record_template_tool_call_grammar(
                request, result, template_tool_parser
            )
        result.skip_special_tokens = request.skip_special_tokens
        result.section_stop = section_stop
        if self.reasoning_parser == "k2_horizon" and thinking_mode:
            parser = ReasoningParser(
                model_type=self.reasoning_parser,
                stream_reasoning=False,
                force_reasoning=True,
                request=request,
                tokenizer=self.tokenizer_manager.tokenizer,
            )
            token_ids = self.tokenizer_manager.tokenizer.encode(
                parser.detector.think_end_token,
                add_special_tokens=False,
            )
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            if (
                not isinstance(token_ids, list)
                or not token_ids
                or any(
                    type(token_id) is not int or token_id < 0 for token_id in token_ids
                )
            ):
                raise ValueError(
                    "The selected K2 reasoning terminator could not be encoded"
                )
            result.reasoning_end_token_ids = list(token_ids)
        return result

    def _apply_request_defaults(self, request: ChatCompletionRequest) -> None:
        """Reject a request-supplied chat_template, then settle the thinking and
        effort that rendering reads; repeating it changes nothing. Every render of
        a chat-shaped request starts here, including routes that build a
        ChatCompletionRequest without running _validate_request."""
        template_error = request_chat_template_error(
            request.chat_template_kwargs, self.default_chat_template_kwargs
        )
        if template_error is not None:
            raise ValueError(template_error)
        requested_efforts = (
            request.reasoning_effort,
            (request.chat_template_kwargs or {}).get("reasoning_effort"),
        )
        if self.is_minimax_m3:
            # Settle the request's own thinking and effort first; server defaults
            # only fill what it left unset.
            _normalize_minimax_m3_request(request)
        if self.uses_qwen4_thinking_kwargs:
            # As for M3: the request's own inputs settle before defaults merge in.
            _normalize_qwen4_request(request, self.default_chat_template_kwargs)
        if self.default_chat_template_kwargs:
            ctk = dict(request.chat_template_kwargs or {})
            for k, v in self.default_chat_template_kwargs.items():
                ctk.setdefault(k, v)
            request.chat_template_kwargs = ctk
        # Responses reaches here with its kwargs effort unpromoted; the template
        # renders it, so the checkpoint fallback below must not replace it.
        effort = (request.chat_template_kwargs or {}).get("reasoning_effort")
        if effort is not None and request.reasoning_effort is None:
            request.reasoning_effort = effort

        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)
        if self.uses_qwen4_thinking_kwargs:
            # The merge copied the resolved effort back onto the request.
            _normalize_qwen4_request(request, self.default_chat_template_kwargs)
        if self.is_qwen4_tokenizer and self.reasoning_parser:
            request.skip_special_tokens = False

        normalize_hunyuan_reasoning_effort(
            request, self.reasoning_parser, self.template_manager.reasoning_config
        )
        normalize_mistral_reasoning_effort(
            request,
            requested_efforts=requested_efforts,
            uses_mistral_common=self._uses_mistral_common_tokenizer,
            tokenizer=self.tokenizer_manager.tokenizer,
            reasoning_config=self.template_manager.reasoning_config,
            default_chat_template_kwargs=self.default_chat_template_kwargs,
        )

    @property
    def native_tool_loading(self) -> bool:
        """Whether Responses and Messages requests that load tools mid-conversation
        render from their own wire form (see `prepare_native_prompt`)."""
        return (
            self._encoding_adapter is not None
            and self._encoding_adapter.native_encoder is not None
        )

    def prepare_native_prompt(
        self,
        request: ChatCompletionRequest,
        *,
        protocol: chat_encoding_adapters.NativeProtocol,
        body: dict[str, Any],
        resolved_input_prefix: int = 0,
    ) -> chat_encoding_adapters.NativePrompt:
        """Render `body`, the Responses or Messages form of `request`, into its
        `input_ids` and images, and set its `tools` to the tools the model can call
        after the history; rendering then keeps only grammar, stops and parsing."""
        self._apply_request_defaults(request)
        response_format = request.response_format
        prompt = self._encoding_adapter.native_encoder.encode_native(
            protocol=protocol,
            body=body,
            thinking=self._get_reasoning_from_request(request),
            effort=request.reasoning_effort,
            resolved_input_prefix=resolved_input_prefix,
            response_schema=(
                response_format.json_schema.schema_
                if response_format is not None and response_format.json_schema
                else None
            ),
        )
        if prompt.image_data and not self.tokenizer_manager.model_config.is_multimodal:
            raise ValueError("image input is not supported for this model")
        request.input_ids = prompt.prompt_ids
        request.tools = prompt.tools or None
        request._input_image_data = prompt.image_data or None
        request._drops_unlisted_tool_calls = True
        return prompt

    def _string_content_media_placeholders(
        self, content_format: Optional[str], is_multimodal: bool
    ) -> Optional[Dict[str, str]]:
        if content_format != "string" or not is_multimodal:
            return None
        mm_processor = self.tokenizer_manager.mm_processor
        if mm_processor is None:
            return None
        return mm_processor.string_content_media_placeholders

    def _apply_jinja_template(
        self,
        request: ChatCompletionRequest,
        tools: list[dict] | None,
        is_multimodal: bool,
        *,
        sends_text_only_prompt_as_ids: bool = False,
    ) -> MessageProcessingResult:
        """Apply Jinja chat template"""
        prompt = ""
        prompt_ids = []
        decoded_prompt = None
        openai_compatible_messages = []
        image_data = []
        video_data = []
        audio_data = []
        modalities = []

        template_content_format = self.template_manager.jinja_template_content_format

        # Try custom encoding first (override in subclass for custom renderers)
        thinking_mode = (
            ThinkingMode.THINKING
            if self._thinking_requested(request)
            else ThinkingMode.CHAT
        )
        messages = [msg.model_dump() for msg in request.messages]
        history_tool_call_arguments = (
            self._encoding_adapter.history_tool_call_arguments
            if self._encoding_adapter is not None
            else "strict"
        )
        if history_tool_call_arguments != "as_sent":
            for message in messages:
                normalize_assistant_tool_call_arguments(
                    message, strict=history_tool_call_arguments == "strict"
                )

        prompt_ids = self._encode_messages(
            copy.deepcopy(messages),
            request,
            thinking_mode,
            tools=tools,
            image_data=image_data,
        )

        if prompt_ids is not None:
            if image_data and not is_multimodal:
                raise ValueError("image input is not supported for this model")
            if (
                self._encoding_adapter is not None
                and self._encoding_adapter.collects_openai_media
            ):
                for message in request.messages:
                    msg_dict = message.model_dump()
                    if msg_dict.get("content") is None:
                        msg_dict["content"] = ""
                    process_content_for_template_format(
                        msg_dict,
                        "openai",
                        image_data,
                        video_data,
                        audio_data,
                        modalities,
                    )
        elif self.chat_encoding_spec is not None:
            # DeepSeek V3.2 DSML omits tool call IDs and pairs results by position.
            messages = self._canonicalize_tool_message_order(
                messages, sort_text_runs=True
            )
            messages = copy.deepcopy(messages)
            for msg in messages:
                if msg.get("content") is None:
                    msg["content"] = ""

            # The dsv32 encoder is text-only, so parts-list content is flattened first.
            for i, msg in enumerate(messages):
                if isinstance(msg.get("content"), list):
                    messages[i] = process_content_for_template_format(
                        msg, "string", [], [], [], []
                    )

            for msg in messages:
                processed_msg = process_content_for_template_format(
                    msg,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                    use_dpsk_v32_encoding=self.chat_encoding_spec == "dsv32",
                )
                msg.update(processed_msg)

            # Handle continue_final_message: separate final assistant message
            messages, assistant_prefix = self._handle_last_assistant_message(
                messages, request
            )

            # Tool calls are not parsed under tool_choice="none", so a tool
            # declared on a message must not reach the prompt either.
            if request.tool_choice == "none":
                for msg in messages:
                    msg.pop("tools", None)

            # An empty system message hosts the tools the prompt renders, which
            # a web-search wrap-up turn trims to the ones the model may call.
            # Continuing a lone assistant message leaves no messages at all.
            if not messages or messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            if tools:
                messages[0]["tools"] = tools

            real_input = encoding_dsv32.encode_messages(
                messages, thinking_mode=thinking_mode
            )
            prompt_ids = self.tokenizer_manager.tokenizer.encode(real_input)

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )
        else:
            # These templates pair tool results by position.
            sort_text_runs = self.is_minimax_m3 or self.is_gigachat4
            template_kwargs = request.chat_template_kwargs or {}
            mm_processor = (
                self.tokenizer_manager.mm_processor if is_multimodal else None
            )
            normalized = (
                mm_processor.normalize_chat_messages(messages, template_kwargs)
                if mm_processor is not None
                else None
            )
            if normalized is not None:
                messages = normalized
            elif (
                self.template_manager.jinja_template_may_reorder_tool_results
                or sort_text_runs
            ):
                messages = self._canonicalize_tool_message_order(
                    messages, sort_text_runs=sort_text_runs
                )
            media_placeholders = self._string_content_media_placeholders(
                template_content_format, is_multimodal
            )
            for msg_dict in copy.deepcopy(messages):
                if msg_dict.get("content") is None:
                    msg_dict["content"] = ""

                # Process content based on detected template format
                processed_msg = process_content_for_template_format(
                    msg_dict,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                    media_placeholders=media_placeholders,
                )

                if not self.is_gigachat4:
                    processed_msg["content"] = normalize_tool_content(
                        processed_msg["role"], processed_msg.get("content")
                    )

                openai_compatible_messages.append(processed_msg)

            # Handle continue_final_message: separate final assistant message
            add_generation_prompt = request._format_add_generation_prompt
            assistant_prefix = None
            if add_generation_prompt is None or request.continue_final_message:
                openai_compatible_messages, assistant_prefix = (
                    self._handle_last_assistant_message(
                        openai_compatible_messages, request
                    )
                )
            extra_template_kwargs = {}
            if request.reasoning_effort is not None:
                extra_template_kwargs["reasoning_effort"] = request.reasoning_effort
            template_response_format = self._template_response_format(request)
            if template_response_format is not None:
                extra_template_kwargs["response_format"] = template_response_format
            extra_template_kwargs.update(template_kwargs)
            uses_image_placeholders = uses_mistral_common_image_placeholders(
                uses_mistral_common=self._uses_mistral_common_tokenizer,
                lossy_round_trip=self._prompt_text_round_trip_is_lossy,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
            )
            prepare_mistral_common_template_inputs(
                openai_compatible_messages,
                extra_template_kwargs,
                uses_mistral_common=self._uses_mistral_common_tokenizer,
                uses_image_placeholders=uses_image_placeholders,
                image_data=image_data,
                response_format=request.response_format,
            )

            rc = self.template_manager.reasoning_config
            if rc is not None and rc.effort_kwarg is not None:
                if request.reasoning_effort == "low":
                    extra_template_kwargs.setdefault(rc.effort_kwarg, True)
                elif request.reasoning_effort in ("medium", "high", "max"):
                    logger.warning(
                        "Model '%s' supports only 'low' reasoning effort; "
                        "requested '%s' treated as default thinking",
                        self.tokenizer_manager.served_model_name,
                        request.reasoning_effort,
                    )
            if self.is_qwen4_tokenizer:
                if extra_template_kwargs.get("chat_template") is not None:
                    raise ValueError(_QWEN4_CHAT_TEMPLATE_UNSUPPORTED_ERROR)
                extra_template_kwargs = {
                    k: v
                    for k, v in extra_template_kwargs.items()
                    if k in _QWEN4_TEMPLATE_KWARGS
                }

            # Split apply_chat_template(tokenize=True) into render + encode so we
            # can skip add_special_tokens=False on tokenizers that don't auto-add
            # specials (Kimi-like, OpenAI-chat analogue of #25265). Chat
            # templates already include role/special tokens, so the encode must
            # avoid double BOS on tokenizers that would add it.
            add_special_tokens = request._format_add_special_tokens
            if add_special_tokens and self._prompt_text_round_trip_is_lossy:
                raise ValueError(
                    "add_special_tokens is not supported with this tokenizer's "
                    "chat template"
                )
            encode_kwargs = (
                {"add_special_tokens": add_special_tokens}
                if self._tokenizer_auto_adds_specials or add_special_tokens
                else {}
            )
            needs_prompt_text = self._needs_prompt_text(
                is_multimodal,
                sends_text_only_prompt_as_ids=sends_text_only_prompt_as_ids,
                has_media=bool(image_data or video_data or audio_data or modalities),
            )
            try:
                prompt_ids, decoded_prompt = self._render_and_encode_chat_template(
                    openai_compatible_messages,
                    tools=tools,
                    template_kwargs=extra_template_kwargs,
                    encode_kwargs=encode_kwargs,
                    use_cache=is_multimodal and not uses_image_placeholders,
                    decode_prompt=needs_prompt_text,
                    add_generation_prompt=add_generation_prompt is not False,
                )
            except Exception:
                # If the first attempt fails, try with flat function-only format.
                # Some templates (e.g. Mistral) expect tools without the OpenAI wrapper.
                tools = (
                    [t["function"] if "function" in t else t for t in tools]
                    if tools
                    else None
                )
                try:
                    prompt_ids, decoded_prompt = self._render_and_encode_chat_template(
                        openai_compatible_messages,
                        tools=tools,
                        template_kwargs=extra_template_kwargs,
                        encode_kwargs=encode_kwargs,
                        use_cache=is_multimodal and not uses_image_placeholders,
                        decode_prompt=needs_prompt_text,
                        add_generation_prompt=add_generation_prompt is not False,
                    )
                except _CHAT_TEMPLATE_CLIENT_ERRORS as template_error:
                    # Template errors (e.g., from raise_exception in Jinja templates)
                    # and TypeError (e.g., tojson filter on Jinja2 Undefined variables)
                    # should be treated as client errors (400 BadRequest)
                    raise ValueError(str(template_error)) from template_error

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )
                # The cached decode corresponds to prompt_ids before the prefix.
                decoded_prompt = None

            # Ids that cannot be reused go to the engine as text.
            if needs_prompt_text or (
                is_multimodal and not (isinstance(prompt_ids, list) and prompt_ids)
            ):
                prompt = (
                    decoded_prompt
                    if decoded_prompt is not None
                    else self.tokenizer_manager.tokenizer.decode(prompt_ids)
                )

        stop = request.stop
        image_data = image_data if image_data else None
        audio_data = audio_data if audio_data else None
        video_data = video_data if video_data else None
        modalities = modalities if modalities else []
        return MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modalities=modalities,
            stop=stop,
        )

    def _render_and_encode_chat_template(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict]],
        template_kwargs: Dict[str, Any],
        encode_kwargs: Dict[str, Any],
        use_cache: bool,
        decode_prompt: bool = True,
        add_generation_prompt: bool = True,
    ) -> tuple[List[int], Optional[str]]:
        cache_key = None
        if use_cache:
            try:
                # Key order is part of the key: templates render dicts in their given order.
                cache_key = dumps_json(
                    (
                        getattr(
                            self.tokenizer_manager.tokenizer,
                            "chat_template",
                            None,
                        ),
                        messages,
                        tools,
                        template_kwargs,
                        encode_kwargs,
                        add_generation_prompt,
                    ),
                )
            except TypeError:
                pass

        if cache_key is not None:
            cached = self._chat_template_cache.get(cache_key)
            if cached is not None:
                self._chat_template_cache.move_to_end(cache_key)
                prompt_ids, decoded_prompt = cached
                if decoded_prompt is None and decode_prompt:
                    decoded_prompt = self.tokenizer_manager.tokenizer.decode(
                        list(prompt_ids)
                    )
                    self._chat_template_cache[cache_key] = (prompt_ids, decoded_prompt)
                return list(prompt_ids), decoded_prompt

        if self._prompt_text_round_trip_is_lossy:
            # Re-encoding rendered text would drop the template's control tokens.
            prompt_ids = self.tokenizer_manager.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                return_dict=False,
                **template_kwargs,
            )
        else:
            segments = None
            if self.template_manager.python_chat_template is not None:
                segments = render_chat_segments(
                    self.tokenizer_manager.tokenizer,
                    self.template_manager.python_chat_template,
                    messages,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                    template_kwargs=template_kwargs,
                )
            if segments is not None:
                prompt_ids = encode_prompt_segments(
                    self.tokenizer_manager.tokenizer, segments, encode_kwargs
                )
            else:
                rendered_prompt = self.tokenizer_manager.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    tools=tools,
                    return_dict=False,
                    **template_kwargs,
                )
                prompt_ids = parallel_prompt_encode(
                    self.tokenizer_manager.tokenizer, rendered_prompt, encode_kwargs
                )
        decoded_prompt = (
            self.tokenizer_manager.tokenizer.decode(prompt_ids)
            if cache_key is not None and decode_prompt
            else None
        )

        if cache_key is not None:
            self._chat_template_cache[cache_key] = (tuple(prompt_ids), decoded_prompt)
            if len(self._chat_template_cache) > _CHAT_TEMPLATE_CACHE_MAX_SIZE:
                self._chat_template_cache.popitem(last=False)

        return prompt_ids, decoded_prompt

    def _apply_conversation_template(
        self,
        request: ChatCompletionRequest,
        is_multimodal: bool,
    ) -> MessageProcessingResult:
        """Apply conversation template"""
        prompt = ""
        prompt_ids = []
        conv = generate_chat_conv(
            request,
            self.template_manager.chat_template_name,
            # Unlimited-OCR v2 prompts place "<PAGE><image>" per page in the text.
            inline_image_placeholders=self._doc_splitter is not None,
        )

        # If we should continue the final assistant message, adjust the conversation.
        if (
            request.continue_final_message
            and request.messages
            and request.messages[-1].role == "assistant"
        ):
            # Remove the auto-added blank assistant turn, if present.
            if conv.messages and conv.messages[-1][1] is None:
                conv.messages.pop()
            if conv.messages and isinstance(conv.messages[-1][1], str):
                request._continuation_prefix = conv.messages[-1][1]
            # Rebuild the prompt from the conversation.
            prompt = conv.get_prompt()
            # Strip trailing stop tokens or separators that indicate end-of-assistant.
            if isinstance(conv.stop_str, list):
                for stop_token in conv.stop_str:
                    if prompt.endswith(stop_token):
                        prompt = prompt[: -len(stop_token)]
            elif isinstance(conv.stop_str, str) and prompt.endswith(conv.stop_str):
                prompt = prompt[: -len(conv.stop_str)]
            if conv.sep and prompt.endswith(conv.sep):
                prompt = prompt[: -len(conv.sep)]
            if getattr(conv, "sep2", None) and prompt.endswith(conv.sep2):
                prompt = prompt[: -len(conv.sep2)]
        else:
            prompt = conv.get_prompt()
            reasoning = self._get_reasoning_from_request(request)
            enable_thinking = (request.chat_template_kwargs or {}).get(
                "enable_thinking"
            )
            if conv.enable_thinking_suffix and (
                enable_thinking is not None or reasoning
            ):
                # Left unset, it follows the reasoning parser
                thinking = (
                    reasoning if enable_thinking is None else bool(enable_thinking)
                )
                prompt += conv.enable_thinking_suffix[thinking]
            elif reasoning and (
                self._reasoning_detector is None
                or not self._reasoning_detector.thinks_internally
            ):
                # Models with thinks_internally=True think without a leading <think> token
                prompt += "<think>"  # Note(Xinyuan): hard code thinking token

        image_data = conv.image_data if conv.image_data else None
        video_data = conv.video_data if conv.video_data else None
        audio_data = conv.audio_data if conv.audio_data else None
        modalities = conv.modalities if conv.modalities else []
        stop = copy.copy(conv.stop_str or [] if not request.ignore_eos else [])

        if request.stop:
            # A template declares stop_str as a string, a tuple or a list.
            stop = [stop] if isinstance(stop, str) else list(stop)
            if isinstance(request.stop, str):
                stop.append(request.stop)
            else:
                stop.extend(request.stop)

        if not is_multimodal:
            prompt_ids = self.tokenizer_manager.tokenizer.encode(prompt)

        return MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modalities=modalities,
            stop=stop,
        )

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse:
        """Handle streaming chat completion request"""
        if request._web_tools is not None:
            return await self._stream_chat_with_web_search(
                adapted_request, request, raw_request
            )
        if (
            raw_request is not None
            and raw_request.headers.get("x-sgl-messages-stream") == "1"
        ):
            request._is_anthropic_messages = True
        wire_response = self.chat_wire.new_response(request, created=int(time.time()))
        generator = self._generate_chat_stream(
            adapted_request, request, raw_request, wire=wire_response
        )

        # Kick-start the generator to trigger validation before HTTP 200 is sent.
        # If validation fails (e.g., context length exceeded), we can still return
        # a proper HTTP 400 error response instead of streaming it as SSE payload.
        try:
            first_chunk = await generator.__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        async def prepend_first_chunk():
            try:
                yield first_chunk
                async for chunk in generator:
                    yield chunk
            finally:
                await generator.aclose()

        return _ClosingStreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            # The first chunk is out, so the wire has seen the first engine event.
            headers=wire_response.headers() or None,
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )

    async def _generate_chat_stream(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
    ) -> AsyncGenerator[str, None]:
        """Generate streaming chat completion response"""
        created = int(time.time())

        # Parsers for tool calls and reasoning
        parser_dict = {}
        reasoning_parser_dict = {}

        # State tracking for streaming
        is_firsts = {}
        stream_offsets = {}
        generated_parts = {}
        n_prev_tokens = {}
        has_tool_calls = {}
        finish_reasons = {}

        # Usage tracking
        prompt_tokens = {}
        reasoning_tokens = {}
        completion_tokens = {}
        cached_tokens = {}
        hidden_states = {}
        routed_experts = {}
        cached_tokens_details = {}
        spec_tokens_details = {}
        image_tokens = {}
        audio_tokens = {}
        video_tokens = {}
        input_ids: list[int] | None = None
        output_ids: dict[int, list[int]] = {}

        stream_started = False
        error_aborted = False
        interrupted = False
        ended_choices: set[int] = set()

        def end_frames(close_open_choices: bool):
            finishes = dict(finish_reasons)
            if close_open_choices:
                for idx in range(request.n):
                    finishes.setdefault(idx, {"type": "abort"})
            for idx, finish_reason_data in finishes.items():
                if idx in ended_choices:
                    continue
                ended_choices.add(idx)
                finish_reason_type = finish_reason_data["type"]

                # Change finish_reason to "tool_calls" if we had tool calls and stopped naturally
                final_finish_reason = finish_reason_type
                if (
                    has_tool_calls.get(idx, False)
                    and finish_reason_type == "stop"
                    and not _incomplete_tool_call_indices(parser_dict.get(idx))
                ):
                    final_finish_reason = "tool_calls"

                matched_stop = finish_reason_data.get("matched")
                yield build_sse_content(
                    omit_null_reasoning=wire.omit_null_delta,
                    chunk_id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=idx,
                    finish_reason=wire.finish_reason(final_finish_reason),
                    matched_stop=matched_stop,
                    choice_usage=wire.choice_usage(
                        prompt_tokens=prompt_tokens.get(idx, 0),
                        completion_tokens=completion_tokens.get(idx, 0),
                        reasoning_tokens=reasoning_tokens.get(idx, 0) or 0,
                        cached_tokens=cached_tokens.get(idx, 0) or 0,
                    ),
                )

        stream = self.tokenizer_manager.generate_request(adapted_request, raw_request)
        try:
            include_usage, continuous_usage_stats = should_include_usage(
                request.stream_options,
                get_serving().stream_response_default_include_usage,
            )
            kimi_messages = (
                request._is_anthropic_messages and self.chat_encoding_spec == "kimi_k3"
            )
            continuous_usage_stats &= wire.continuous_usage and not kimi_messages

            return_input_ids = self._should_return_input_ids(request)
            return_output_ids = self._should_return_output_ids(request)

            ids_framed = (
                raw_request is not None
                and raw_request.headers.get("x-sglext-ids-framed") == "1"
            )
            tool_call_parsing_active = self._tool_call_parsing_active(request)
            inline_think_splitters: dict[int, _InlineThinkSplitter | None] | None = None
            if tool_call_parsing_active and self._starts_in_inline_reasoning(
                request, tool_call_parsing=True
            ):
                end_token = self._inline_think_tokens()[1]
                inline_think_splitters = {
                    i: _InlineThinkSplitter(end_token, True) for i in range(request.n)
                }
            stop_token_ids = request.stop_token_ids

            async for content in stream:
                index = content.get("index", 0)

                prompt_tokens[index] = self._reported_prompt_tokens(
                    content["meta_info"]
                )
                completion_tokens[index] = content["meta_info"].get(
                    "completion_tokens", 0
                )
                reasoning_tokens[index] = content["meta_info"].get(
                    "reasoning_tokens", 0
                )
                cached_tokens[index] = content["meta_info"].get("cached_tokens", 0)
                hidden_states[index] = content["meta_info"].get("hidden_states", None)
                routed_experts[index] = content["meta_info"].get("routed_experts", None)
                cached_tokens_details[index] = content["meta_info"].get(
                    "cached_tokens_details", None
                )
                if request.return_spec_tokens_details:
                    spec_tokens_details[index] = spec_tokens_details_from_meta_info(
                        content["meta_info"]
                    )
                image_tokens[index] = content["meta_info"].get("image_tokens", 0)
                audio_tokens[index] = content["meta_info"].get("audio_tokens", 0)
                video_tokens[index] = content["meta_info"].get("video_tokens", 0)

                finish_reason = content["meta_info"].get("finish_reason", None)
                finish_reason_type = finish_reason["type"] if finish_reason else None

                if return_input_ids and input_ids is None:
                    # The prompt is the full, shared prompt (same across choices
                    # and constant across chunks), so capture it once.
                    chunk_input_ids = content.get("prompt_token_ids")
                    if chunk_input_ids is not None:
                        input_ids = list(chunk_input_ids)

                if return_output_ids:
                    chunk_output_ids = content.get("output_ids")
                    if chunk_output_ids is not None:
                        if get_serving().incremental_streaming_output:
                            accumulated = output_ids.setdefault(index, [])
                            if finish_reason_type == "abort":
                                # The abort chunk re-sends the last token plus any coalesced deltas;
                                # keep only what brings the total up to completion_tokens.
                                keep = completion_tokens[index] - len(accumulated)
                                chunk_output_ids = chunk_output_ids[: max(keep, 0)]
                            accumulated.extend(chunk_output_ids)
                        else:
                            # Intermediate chunks share the live state.output_ids
                            # list; the final chunk is a stable copy.
                            output_ids[index] = chunk_output_ids

                # Handle logprobs
                choice_logprobs = None
                if request.logprobs:
                    n_prev_token = n_prev_tokens.get(index, 0)
                    total_output_logprobs = content["meta_info"][
                        "output_token_logprobs_length"
                    ]
                    if n_prev_token < total_output_logprobs:
                        choice_logprobs = self._process_streaming_logprobs(
                            content, n_prev_token, total_output_logprobs
                        ).model_dump()
                    n_prev_tokens[index] = total_output_logprobs

                # Track finish_reason for each index
                if finish_reason_type:
                    # Abort with an explicit error status_code is a system error
                    # (timeout, OOM, validation): emit a streaming error chunk.
                    # A graceful abort (no status_code, e.g. user-initiated via
                    # /abort_request or session lifecycle cleanup) falls through
                    # to the normal chunk path, matching the non-stream behavior
                    # in tokenizer_manager._handle_abort_finish_reason.
                    if finish_reason_type == "abort" and isinstance(
                        finish_reason.get("status_code"), HTTPStatus
                    ):
                        wire.check_abort(finish_reason, stream_started=stream_started)
                        if wire.errors_end_choices:
                            finish_reasons[index] = finish_reason
                            interrupted = True
                            break
                        code = finish_reason["status_code"]
                        error = self.create_streaming_error_response(
                            finish_reason.get("message", "Generation aborted."),
                            code.name,
                            code.value,
                        )
                        yield f"data: {error}\n\n"
                        error_aborted = True
                        break
                    finish_reasons[index] = finish_reason

                wire.observe(index, content)

                # First chunk with role
                if is_firsts.get(index, True):
                    is_firsts[index] = False
                    # K2 templates require preserved thinking, including empty reasoning.
                    yield build_sse_content(
                        omit_null_reasoning=wire.omit_null_delta,
                        chunk_id=wire.response_id(content["meta_info"]["id"]),
                        created=created,
                        model=request.model,
                        index=index,
                        role="assistant",
                        content="",
                        usage=(
                            UsageProcessor.calculate_token_usage(
                                prompt_tokens=prompt_tokens[index],
                                completion_tokens=0,
                                cached_tokens=PromptTokensDetails(
                                    cached_tokens=min(
                                        cached_tokens[index] or 0, prompt_tokens[index]
                                    )
                                ),
                            ).model_dump()
                            if kimi_messages
                            else None
                        ),
                        reasoning_content=(
                            ""
                            if self.reasoning_parser == "k2_horizon"
                            and request.separate_reasoning
                            else None
                        ),
                    )
                    stream_started = True

                # Settle the stop token here, where the whole generated text is
                # known even when chunks carry only increments.
                if (
                    request._response_parser_grammar_start is not None
                    or request._response_parser_tool_grammar
                ):
                    incremental = get_serving().incremental_streaming_output
                    if incremental:
                        generated_parts.setdefault(index, []).append(content["text"])
                    if finish_reason_type is not None:
                        output = (
                            "".join(generated_parts[index])
                            if incremental
                            else content["text"]
                        )
                        text = self._settle_response_template_stop(
                            content["text"], finish_reason, request, output
                        )
                        content = {**content, "text": text}

                # Generate streaming content (override in subclass for custom behavior)
                async for chunk in self._generate_stream_content(
                    content=content,
                    index=index,
                    request=request,
                    created=created,
                    stream_offsets=stream_offsets,
                    reasoning_parser_dict=reasoning_parser_dict,
                    parser_dict=parser_dict,
                    has_tool_calls=has_tool_calls,
                    choice_logprobs=choice_logprobs,
                    finish_reason_type=finish_reason_type,
                    continuous_usage_stats=continuous_usage_stats,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    completion_tokens=completion_tokens,
                    wire=wire,
                    finish_reason=finish_reason,
                    stop_token_ids=stop_token_ids,
                    tool_call_parsing_active=tool_call_parsing_active,
                    inline_think_splitters=inline_think_splitters,
                ):
                    yield chunk

            # Send finish_reason chunks for each index that completed
            for chunk in end_frames(close_open_choices=interrupted):
                yield chunk

            # Send hidden states if requested
            if request.return_hidden_states and hidden_states:
                for index, choice_hidden_states in hidden_states.items():
                    if choice_hidden_states:
                        response_hidden_states = process_hidden_states_for_response(
                            choice_hidden_states, request.return_hidden_states
                        )
                        hidden_states_chunk = ChatCompletionStreamResponse(
                            id=wire.response_id(content["meta_info"]["id"]),
                            created=created,
                            choices=[
                                ChatCompletionResponseStreamChoice(
                                    index=index,
                                    delta=DeltaMessage(
                                        hidden_states=response_hidden_states
                                    ),
                                    finish_reason=None,  # Hidden states don't need finish_reason
                                )
                            ],
                            model=request.model,
                        )
                        yield f"data: {hidden_states_chunk.model_dump_json(context=wire.serialization_context)}\n\n"

            sglext_routed = None
            if request.return_routed_experts and routed_experts:
                sglext_routed = next(
                    (v for v in routed_experts.values() if v is not None), None
                )

            sglext_cached_tokens_details = None
            if request.return_cached_tokens_details and cached_tokens_details:
                first_details = next(
                    (v for v in cached_tokens_details.values() if v is not None), None
                )
                if first_details is not None:
                    sglext_cached_tokens_details = cached_tokens_details_from_dict(
                        first_details
                    )

            sglext_spec_tokens_details = None
            if request.return_spec_tokens_details and spec_tokens_details:
                spec_details = [
                    spec_tokens_details[index]
                    for index in sorted(spec_tokens_details)
                    if spec_tokens_details[index] is not None
                ]
                if spec_details:
                    sglext_spec_tokens_details = (
                        spec_details if request.n > 1 else spec_details[0]
                    )

            # Omit token ids after an error abort.
            sglext_input_ids = None
            if return_input_ids and input_ids and not error_aborted:
                sglext_input_ids = list(input_ids)

            sglext_output_ids = None
            if return_output_ids and output_ids and not error_aborted:
                sglext_output_ids = [
                    list(output_ids.get(i, [])) for i in range(request.n)
                ]

            sglext_full = SglExt(
                routed_experts=sglext_routed,
                cached_tokens_details=sglext_cached_tokens_details,
                spec_tokens_details=sglext_spec_tokens_details,
                input_ids=sglext_input_ids,
                output_ids=sglext_output_ids,
            )
            sglext_non_ids, sglext_ids = sglext_full.split_ids()

            if ids_framed:
                # A named SSE event lets transit hops pick the ids out without parsing JSON;
                # the other sglext fields keep the plain data-chunk shape.
                if sglext_non_ids is not None:
                    sglext_chunk = ChatCompletionStreamResponse(
                        id=wire.response_id(content["meta_info"]["id"]),
                        created=created,
                        choices=[],
                        model=request.model,
                        sglext=sglext_non_ids,
                    )
                    yield f"data: {sglext_chunk.model_dump_json(context=wire.serialization_context)}\n\n"
                if sglext_ids is not None:
                    sglext_ids_chunk = ChatCompletionStreamResponse(
                        id=wire.response_id(content["meta_info"]["id"]),
                        created=created,
                        choices=[],
                        model=request.model,
                        sglext=sglext_ids,
                    )
                    yield f"event: sglext_ids\ndata: {sglext_ids_chunk.model_dump_json(context=wire.serialization_context)}\n\n"
            elif sglext_non_ids is not None or sglext_ids is not None:
                sglext_chunk = ChatCompletionStreamResponse(
                    id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # sglext is at response level
                    model=request.model,
                    sglext=sglext_full,
                )
                yield f"data: {sglext_chunk.model_dump_json(context=wire.serialization_context)}\n\n"

            # Additional usage chunk
            if include_usage:
                # Multimodal tokens are per-prompt (input side), so aggregate
                # once per prompt (first choice), matching prompt/cached semantics.
                total_image_tokens = sum(
                    tok for idx, tok in image_tokens.items() if idx % request.n == 0
                )
                total_audio_tokens = sum(
                    tok for idx, tok in audio_tokens.items() if idx % request.n == 0
                )
                total_video_tokens = sum(
                    tok for idx, tok in video_tokens.items() if idx % request.n == 0
                )
                if kimi_messages:
                    cached_tokens = {
                        idx: min(count or 0, prompt_tokens[idx])
                        for idx, count in cached_tokens.items()
                    }
                usage = UsageProcessor.calculate_streaming_usage(
                    prompt_tokens,
                    reasoning_tokens,
                    completion_tokens,
                    cached_tokens=cached_tokens,
                    n_choices=request.n,
                    enable_cache_report=kimi_messages
                    or get_serving().enable_cache_report,
                    image_tokens=total_image_tokens,
                    audio_tokens=total_audio_tokens,
                    video_tokens=total_video_tokens,
                )
                usage = wire.finalize_usage(
                    usage,
                    cached_tokens=sum(
                        tok or 0
                        for idx, tok in cached_tokens.items()
                        if idx % request.n == 0
                    ),
                )
                usage_chunk = ChatCompletionStreamResponse(
                    id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # Empty choices array as per OpenAI spec
                    model=request.model,
                    usage=usage,
                )
                yield f"data: {usage_chunk.model_dump_json(context=wire.serialization_context)}\n\n"

        except Exception as e:
            if not stream_started or not (
                wire.errors_end_choices or isinstance(e, ValueError)
            ):
                raise
            if wire.errors_end_choices:
                logger.warning(
                    "Stream failed mid-response, ending its open choices: %s",
                    e,
                    exc_info=not isinstance(e, ValueError),
                )
                for chunk in end_frames(close_open_choices=True):
                    yield chunk
            elif isinstance(e, ToolCallParseError):
                logger.warning("Request %s: %s", adapted_request.rid, e)
                error = self.create_streaming_error_response(str(e), e.error_type, 500)
                yield f"data: {error}\n\n"
            else:
                error = self.create_streaming_error_response(str(e))
                yield f"data: {error}\n\n"
        finally:
            # Closing generate_request runs its cleanup, which aborts the
            # request only while this request still owns its rid.
            await stream.aclose()

        yield "data: [DONE]\n\n"

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> ChatCompletionResponse | ErrorResponse | Response:
        """Handle non-streaming chat completion request"""
        wire = self.chat_wire.new_response(request, created=int(time.time()))
        if request._web_tools is not None:
            response = await self._chat_with_web_search(
                adapted_request, request, raw_request, wire=wire
            )
            # The headers count what the body counts: every turn the answer
            # took, not the first turn the wire happened to observe.
            headers = wire.usage_headers(
                response.usage if isinstance(response, ChatCompletionResponse) else None
            )
        else:
            response = await self._chat_completion_response(
                adapted_request, request, raw_request, wire=wire
            )
            headers = wire.headers()
        if headers and isinstance(response, ChatCompletionResponse):
            # The body the route sends when there are no headers.
            json_response = model_json_response(response)
            json_response.headers.update(headers)
            return json_response
        return response

    async def _chat_completion_response(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
    ) -> ChatCompletionResponse | ErrorResponse | ORJSONResponse:
        try:
            ret = await self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            ).__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        if not isinstance(ret, list):
            ret = [ret]
        for index, ret_item in enumerate(ret):
            wire.observe(index, ret_item)

        response = self._build_chat_response(
            request,
            ret,
            int(time.time()),
            wire=wire,
        )

        return response

    def _build_chat_response(
        self,
        request: ChatCompletionRequest,
        ret: list[dict[str, Any]],
        created: int,
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
    ) -> ChatCompletionResponse | ORJSONResponse:
        """Build chat completion response from generation results"""
        if self._uncounted_prompt_tokens():
            ret = [
                {
                    **item,
                    "meta_info": {
                        **item["meta_info"],
                        "prompt_tokens": self._reported_prompt_tokens(
                            item["meta_info"]
                        ),
                    },
                }
                for item in ret
            ]

        choices = []

        # Build sglext at response level (from first ret_item, as these are per-request)
        first_ret = ret[0]
        routed_experts = (
            None
            if request.return_meta_info
            else process_routed_experts_from_ret(first_ret, request)
        )
        cached_tokens_details = process_cached_tokens_details_from_ret(
            first_ret, request
        )
        spec_details = [
            detail
            for detail in (
                process_spec_tokens_details_from_ret(item, request) for item in ret
            )
            if detail is not None
        ]
        spec_tokens_details = (
            spec_details
            if request.n > 1
            else (spec_details[0] if spec_details else None)
        )
        input_ids = None
        if self._should_return_input_ids(request) and "prompt_token_ids" in ret[0]:
            input_ids = list(ret[0]["prompt_token_ids"])
        output_ids = None
        if self._should_return_output_ids(request):
            output_ids = [list(ret_item["output_ids"]) for ret_item in ret]
        response_sglext = None
        if (
            routed_experts
            or cached_tokens_details
            or spec_tokens_details
            or input_ids is not None
            or output_ids is not None
        ):
            response_sglext = SglExt(
                routed_experts=routed_experts,
                cached_tokens_details=cached_tokens_details,
                spec_tokens_details=spec_tokens_details,
                input_ids=input_ids,
                output_ids=output_ids,
            )

        encoding_output = self._encoding_output()
        opening = self._continued_tool_call(request)
        for idx, ret_item in enumerate(ret):
            # Process logprobs
            choice_logprobs = None
            if request.logprobs:
                choice_logprobs = self._process_response_logprobs(ret_item)

            # Handle hidden states
            hidden_states = process_hidden_states_from_ret(ret_item, request)

            finish_reason = ret_item["meta_info"]["finish_reason"]

            text = self._decode_response(ret_item)
            if isinstance(text, ErrorResponse):
                return ORJSONResponse(content=text.model_dump(), status_code=text.code)
            text = self._settle_response_template_stop(
                text, finish_reason, request, text
            )

            # Handle reasoning content
            reasoning_text = None
            tool_calls = None
            answer_started = False
            response_unwrapped = False
            inline_reasoning_prefix = ""
            if encoding_output is not None:
                reasoning_text, text, tool_calls, finish_reason = (
                    encoding_output.parse_chat_response(
                        request=request,
                        output_ids=ret_item["output_ids"],
                        finish_reason=finish_reason,
                    )
                )
            elif opening:
                text = self._restore_tool_call_stop(text, finish_reason, request)
            elif self.reasoning_parser and request.separate_reasoning:
                try:
                    parser = ReasoningParser(
                        model_type=self.reasoning_parser,
                        stream_reasoning=False,
                        force_reasoning=self._output_starts_in_reasoning(request),
                        request=request,
                        tokenizer=self.tokenizer_manager.tokenizer,
                        eos_token_ids=self.tokenizer_manager.model_config.hf_eos_token_id,
                        tool_call_parser_active=self._tool_call_parsing_active(request),
                    )
                    reasoning_text, text = parser.parse_non_stream(
                        text, finish_reason=finish_reason
                    )
                    answer_started = self._answer_started(parser)
                    # The kimi_k3 parser already took the answer out of its
                    # response channel, so markers left in it are answer text.
                    response_unwrapped = (
                        self.reasoning_parser == "kimi_k3"
                        and not request._response_parser_json_answer_channel
                    )
                except Exception as e:
                    logger.error(f"Reasoning parsing error: {e}")
                    return self.create_error_response(
                        "Failed to parse reasoning content",
                        err_type="InternalServerError",
                        status_code=500,
                    )
            elif self._starts_in_inline_reasoning(request):
                head, sep, tail = text.partition(self._inline_think_tokens()[1])
                if sep:
                    inline_reasoning_prefix = head + sep
                    text = tail
                else:
                    inline_reasoning_prefix = text
                    text = ""

            # Handle tool calls
            effective_tools = self._effective_tools(request)
            if (
                encoding_output is None
                and self._tool_call_parsing_active(request)
                and not answer_started
                and not (inline_reasoning_prefix and not text)
            ):
                history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
                try:
                    tool_calls, text, finish_reason = self._process_tool_calls(
                        text,
                        effective_tools,
                        finish_reason,
                        request.tool_choice,
                        history_tool_calls_cnt,
                        request._response_parser_prefix,
                        grammar_holds_calls(
                            request._response_parser_tool_grammar,
                            request._response_parser_grammar_start,
                        ),
                        thinking_end=request._response_parser_thinking_end,
                        keep_thinking_before_calls=not request.separate_reasoning,
                        answer_excludes_calls=(
                            request._response_parser_answer_excludes_calls
                        ),
                        response_unwrapped=response_unwrapped,
                        json_answer_channel=request._response_parser_json_answer_channel,
                        json_answer_after_thinking=(
                            request._response_parser_answer_after_thinking
                        ),
                        unconstrained_thinking=(
                            request._response_parser_unconstrained_thinking
                        ),
                        stop_token_ids=request.stop_token_ids,
                        answer_or_tools=request._answer_or_tools_constrained,
                        strip_answer_framing=not (
                            self.reasoning_parser == "kimi_k3"
                            and request.separate_reasoning
                        ),
                        continued_tool_call=opening,
                    )
                except ToolCallParseError as e:
                    logger.warning("Request %s: %s", ret_item["meta_info"]["id"], e)
                    return self.create_error_response(
                        str(e), err_type=e.error_type, status_code=500
                    )

            if inline_reasoning_prefix:
                text = inline_reasoning_prefix + (text or "")

            # Extract prompt_token_ids if requested
            choice_prompt_token_ids = (
                ret_item.get("prompt_token_ids")
                if request.return_prompt_token_ids or request.return_token_ids
                else None
            )
            choice_token_ids = (
                ret_item["output_ids"] if request.return_token_ids else None
            )

            choice_meta_info = (
                ret_item["meta_info"] if request.return_meta_info else None
            )
            # NOTE: content should not be None but empty string to make sure retokenize consistency.
            reasoning_text, tool_calls = self._get_parsed_response_fields(
                reasoning_text, tool_calls
            )

            choice_data = ChatCompletionResponseChoice(
                index=idx,
                message=ChatMessage(
                    role="assistant",
                    content=text if text else "",
                    tool_calls=tool_calls,
                    # Only K2 templates replay empty reasoning; other parsers report None.
                    reasoning_content=(
                        reasoning_text
                        if reasoning_text or self.reasoning_parser == "k2_horizon"
                        else None
                    ),
                ),
                logprobs=choice_logprobs,
                finish_reason=(
                    wire.finish_reason(finish_reason["type"]) if finish_reason else None
                ),
                matched_stop=(
                    finish_reason["matched"]
                    if finish_reason and "matched" in finish_reason
                    else None
                ),
                hidden_states=hidden_states,
                prompt_token_ids=choice_prompt_token_ids,
                response_token_ids=choice_token_ids,
                meta_info=choice_meta_info,
            )
            choices.append(choice_data)

        # Calculate usage. Multimodal tokens are per-prompt (input side), so
        # aggregate once per prompt (stride by n), matching prompt/cached semantics.
        image_tokens = sum(
            ret[i]["meta_info"].get("image_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        audio_tokens = sum(
            ret[i]["meta_info"].get("audio_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        video_tokens = sum(
            ret[i]["meta_info"].get("video_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        usage = UsageProcessor.calculate_response_usage(
            ret,
            n_choices=request.n,
            enable_cache_report=get_serving().enable_cache_report,
            image_tokens=image_tokens,
            audio_tokens=audio_tokens,
            video_tokens=video_tokens,
        )
        usage = wire.finalize_usage(
            usage,
            cached_tokens=sum(
                ret[i]["meta_info"].get("cached_tokens", 0) or 0
                for i in range(0, len(ret), request.n)
            ),
        )

        return ChatCompletionResponse(
            id=wire.response_id(ret[0]["meta_info"]["id"]),
            created=created,
            model=request.model,
            choices=choices,
            usage=usage,
            metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]),
            sglext=response_sglext,
        )

    def _process_response_logprobs(self, ret_item: dict[str, Any]) -> ChoiceLogprobs:
        """Process logprobs for non-streaming response"""
        output_token_logprobs = ret_item["meta_info"]["output_token_logprobs"]
        output_top_logprobs = ret_item["meta_info"].get("output_top_logprobs", None)
        token_logprobs = self._build_token_logprobs_from_raw(
            output_token_logprobs, output_top_logprobs
        )
        return ChoiceLogprobs(content=token_logprobs)

    def _build_token_logprobs_from_raw(
        self,
        output_token_logprobs: list[Any],
        output_top_logprobs: list[Any] | None,
    ) -> list[ChatCompletionTokenLogprob]:
        """Build OpenAI ChatCompletionTokenLogprob from the engine's raw
        ``(logprob, token_id, token_text)`` triples.

        The engine always keeps the real token id in the triple; the token text
        is a *detokenized display* string that loses fragmentary byte-level
        tokens (e.g. the four single-byte BPE pieces of U+20BB7 decode to
        U+FFFD).  Recovering the OpenAI ``bytes`` field from the display text
        therefore corrupts fragments; we recover the true bytes from the token
        id through the GPT-2 byte decoder instead.

        Only byte-level BPE tokenizers (GPT-2 family) use the byte decoder;
        SentencePiece tokenizers (Mistral, Gemma) fall back to the display
        text, so multi-byte characters like é are NOT corrupted to [233].
        """
        tokenizer = self.tokenizer_manager.tokenizer
        from sglang.srt.entrypoints.openai.utils import _is_byte_level_tokenizer

        is_byte_level = _is_byte_level_tokenizer(tokenizer)
        token_logprobs: list[ChatCompletionTokenLogprob] = []

        for token_idx, item in enumerate(output_token_logprobs):
            # item = (logprob, token_id, token_text)
            logprob, token_id, token_text = item
            if is_byte_level:
                token_bytes = token_id_to_bytes(tokenizer, token_id)
            else:
                token_bytes = None
            if token_bytes is None:
                token_bytes = list((token_text or "").encode("utf-8"))

            top_logprobs: list[TopLogprob] = []
            if output_top_logprobs:
                # Both callers pass rows aligned with output_token_logprobs.
                if token_idx < len(output_top_logprobs):
                    top_row = output_top_logprobs[token_idx]
                    if top_row is not None:
                        for top_logprob, top_id, top_text in top_row:
                            if is_byte_level:
                                top_bytes = token_id_to_bytes(tokenizer, top_id)
                            else:
                                top_bytes = None
                            if top_bytes is None:
                                top_bytes = list((top_text or "").encode("utf-8"))
                            top_logprobs.append(
                                TopLogprob(
                                    token=top_text or "",
                                    bytes=top_bytes,
                                    logprob=top_logprob,
                                )
                            )

            token_logprobs.append(
                ChatCompletionTokenLogprob(
                    token=token_text or "",
                    bytes=token_bytes,
                    logprob=logprob,
                    top_logprobs=top_logprobs,
                )
            )

        return token_logprobs

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """An error in the shape of this handler's wire."""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        body = self.chat_wire.error_body(error)
        if body is None:
            return super().create_error_response(message, err_type, status_code, param)
        return ORJSONResponse(content=body, status_code=status_code)

    def _process_tool_call_id(
        self,
        call_item: ToolCallItem,
        history_tool_calls_cnt: int,
    ) -> str:
        """Process for generating a new and unique `tool_call_id`"""
        if self.tool_call_parser != "kimi_k2":
            # A simple uuid is sufficient for all models except Kimi-K2, whose
            # chat template requires `functions.{name}:{idx}`.
            tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
            return tool_call_id
        tool_call_id = (
            f"functions.{call_item.name}:"
            f"{history_tool_calls_cnt + call_item.tool_index}"
        )
        logger.debug(
            f"Process tool call idx, parser: {self.tool_call_parser}, tool_call_id: {tool_call_id}, history_cnt: {history_tool_calls_cnt}"
        )
        return tool_call_id

    def _process_tool_calls(
        self,
        text: str,
        tools: list[Any],
        finish_reason: dict[str, Any],
        tool_choice: str | ToolChoice | None = None,
        history_tool_calls_cnt: int = 0,
        response_parser_prefix: str = "",
        constrained: bool = False,
        *,
        thinking_end: str = "",
        keep_thinking_before_calls: bool = False,
        answer_excludes_calls: bool = False,
        response_unwrapped: bool = False,
        json_answer_channel: bool = False,
        json_answer_after_thinking: bool = False,
        unconstrained_thinking: bool = False,
        stop_token_ids: Sequence[int] | None = None,
        answer_or_tools: bool = False,
        strip_answer_framing: bool = True,
        continued_tool_call: str = "",
    ) -> ToolCallProcessingResult:
        """Process tool calls in the response"""

        is_required = tool_choice == "required" or isinstance(tool_choice, ToolChoice)

        # Try model-specific parser when output is in native format.
        # For required/named: only use parser when structural_tag was used
        # as constraint (mirrors the streaming path). For auto: always try.
        if self.tool_call_parser:
            parser = FunctionCallParser(
                tools,
                self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_choice=tool_choice,
                prefix=response_parser_prefix,
                constrained=constrained,
                thinking_end=thinking_end,
                keep_thinking_before_calls=keep_thinking_before_calls,
                answer_excludes_calls=answer_excludes_calls,
                json_answer_channel=json_answer_channel,
                json_answer_after_thinking=json_answer_after_thinking,
                unconstrained_thinking=unconstrained_thinking,
                answer_or_tools=answer_or_tools,
                strip_answer_framing=strip_answer_framing,
            )
            answers = parser.answers_without_calls(text)
            thinking, text = parser.split_thinking(text)
            if continued_tool_call:
                parser.detector.continued_tool_call = True
                text = continued_tool_call + text
            detector_owns_format = parser.owns_tool_format()
            should_try_parser = not is_required or detector_owns_format
            if should_try_parser and not answers and parser.has_tool_call(text):
                try:
                    text, call_info_list = parser.parse_non_stream(text)
                    text, thinking = thinking + text, ""
                    parser.raise_for_unparsed_call(
                        finish_reason, stop_token_ids=stop_token_ids
                    )
                    if not call_info_list:
                        logger.warning(
                            "Tool call marker present but no complete call parsed "
                            "from %s output; dropping the incomplete call",
                            self.tool_call_parser,
                        )
                        logger.debug(
                            "Unparsed tool call output (%d chars): %r",
                            len(text),
                            text[:2000],
                        )
                        return ToolCallProcessingResult(None, text, finish_reason)

                    tool_calls = []
                    for index, call_info in enumerate(call_info_list):
                        tool_id = self._process_tool_call_id(
                            call_info, history_tool_calls_cnt
                        )
                        # Call ordinal, as in the streaming deltas;
                        # tool_index is the tool's position in the request.
                        tool_calls.append(
                            ToolCall(
                                id=tool_id,
                                index=index,
                                function=FunctionResponse(
                                    name=call_info.name,
                                    arguments=call_info.parameters,
                                ),
                            )
                        )
                    if finish_reason["type"] == "stop":
                        finish_reason["type"] = "tool_calls"
                        finish_reason["matched"] = None
                    return ToolCallProcessingResult(tool_calls, text, finish_reason)
                except ToolCallParseError:
                    raise
                except Exception as e:
                    logger.error(f"Tool call parsing error: {e}")
                    return ToolCallProcessingResult(None, text, finish_reason)
            elif answer_or_tools and should_try_parser:
                text = parser.strip_answer_outer_markers(text)

            if is_required and detector_owns_format:
                logger.warning(
                    "Required tool call missing from %s output (%d chars)",
                    self.tool_call_parser,
                    len(text),
                )
                logger.debug("Unparsed required tool call output: %r", text[:2000])
                return ToolCallProcessingResult(None, text, finish_reason)

            if isinstance(parser.detector, KimiK3Detector) and not response_unwrapped:
                text = strip_response_markers(
                    text, json_answer_channel, json_answer_after_thinking
                )
                thinking = strip_partial_marker_suffix(thinking)
            text = thinking + text

        # json_schema constraint → JSON array output for required/named
        if is_required:
            original_finish_type = finish_reason["type"]
            if finish_reason["type"] == "stop":
                finish_reason["type"] = "tool_calls"
                finish_reason["matched"] = None
            try:
                tool_call_data = loads_json(text)
                if isinstance(tool_call_data, dict):
                    tool_call_data = [tool_call_data]
                if not isinstance(tool_call_data, list):
                    raise ValueError(
                        "expected a JSON array of tool calls, got "
                        f"{type(tool_call_data).__name__}"
                    )
                if not all(
                    isinstance(tool, dict) and "name" in tool for tool in tool_call_data
                ):
                    raise ValueError(
                        "every tool call must be a JSON object with a 'name'"
                    )
                tool_calls = []
                for i, tool in enumerate(tool_call_data):
                    parameters = json.dumps(
                        tool.get("parameters", {}), ensure_ascii=False
                    )
                    call_info = ToolCallItem(
                        tool_index=i,
                        name=tool["name"],
                        parameters=parameters,
                    )
                    tool_id = self._process_tool_call_id(
                        call_info, history_tool_calls_cnt
                    )
                    tool_calls.append(
                        ToolCall(
                            id=tool_id,
                            index=i,
                            function=FunctionResponse(
                                name=tool["name"],
                                arguments=parameters,
                            ),
                        )
                    )
                return ToolCallProcessingResult(tool_calls, "", finish_reason)
            except Exception as e:
                logger.error(f"Tool call parsing error: {e}")
                logger.debug("Unparsed required tool call output: %r", text[:2000])
                finish_reason["type"] = original_finish_type
                return ToolCallProcessingResult(None, text, finish_reason)

        return ToolCallProcessingResult(None, text, finish_reason)

    def _process_streaming_logprobs(
        self,
        content: dict[str, Any],
        n_prev_token: int,
        total_output_logprobs: int,
    ) -> ChoiceLogprobs:
        """Process logprobs for streaming response"""
        output_token_logprobs = content["meta_info"]["output_token_logprobs"]
        output_top_logprobs = content["meta_info"].get("output_top_logprobs", [])
        if not get_serving().incremental_streaming_output:
            output_token_logprobs = output_token_logprobs[
                n_prev_token:total_output_logprobs
            ]
            output_top_logprobs = output_top_logprobs[
                n_prev_token:total_output_logprobs
            ]
        token_logprobs = self._build_token_logprobs_from_raw(
            output_token_logprobs, output_top_logprobs
        )
        return ChoiceLogprobs(content=token_logprobs)

    def _output_starts_in_reasoning(self, request: ChatCompletionRequest) -> bool:
        # Set only for Qwen4: its prompt can be past </think> with thinking on, and
        # the output then has no </think> to end the reasoning.
        if request._inline_reasoning_open is False:
            return False
        return (
            self.template_manager.force_reasoning
            or self._get_reasoning_from_request(request)
        )

    def _process_reasoning_stream(
        self,
        index: int,
        delta: str,
        reasoning_parser_dict: dict[int, ReasoningParser | None],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        finish_reason_type: str | None = None,
    ) -> tuple[str | None, str]:
        """Process reasoning content in streaming response"""
        if index not in reasoning_parser_dict:
            if self._continued_tool_call(request):
                reasoning_parser_dict[index] = None
                return None, delta
            reasoning_parser_dict[index] = ReasoningParser(
                self.reasoning_parser,
                request.stream_reasoning,
                self._output_starts_in_reasoning(request),
                request,
                tokenizer=self.tokenizer_manager.tokenizer,
                eos_token_ids=self.tokenizer_manager.model_config.hf_eos_token_id,
                tool_call_parser_active=self._tool_call_parsing_active(request),
            )
        reasoning_parser = reasoning_parser_dict[index]
        if reasoning_parser is None:
            return None, delta
        reasoning_text, normal_text = reasoning_parser.parse_stream_chunk(delta)
        if finish_reason_type is not None and finish_reason_type != "abort":
            end_reasoning_text, end_normal_text = reasoning_parser.parse_stream_end(
                content.get("meta_info", {}).get("finish_reason")
            )
            if end_reasoning_text:
                reasoning_text = (reasoning_text or "") + end_reasoning_text
            if end_normal_text:
                normal_text = (normal_text or "") + end_normal_text
        return reasoning_text, normal_text

    def _get_history_tool_calls_cnt(self, request: ChatCompletionRequest) -> int:
        """Counts the number of tool calls in the request's message history.

        NOTE: This method is only useful for models that include self-increasing
        history tool call idx in tool calls id, such as kimi-k2

        Args:
            request: The chat completion request object.

        Returns:
            The total number of tool calls in the history, or 0 if not applicable.
        """
        messages = getattr(request, "messages", [])
        idx = 0
        for msg in messages:
            if msg.role == "assistant":
                tool_calls = getattr(msg, "tool_calls", None)
                idx += len(list(tool_calls)) if tool_calls is not None else 0  # noqa
        return idx

    def _patch_reasoning_skip_special_tokens(
        self, request: ChatCompletionRequest
    ) -> None:
        """Keep parser-specific reasoning markers in the decoded text.

        Some reasoning parsers rely on special-token delimiters that would be
        removed during detokenization when ``skip_special_tokens=True``.
        """
        parser = self.reasoning_parser
        if (
            parser in ("apertus2509", "kimi_k3", "xing4_0", "inkling", "muse", "qwen4")
            or self.chat_encoding_spec == "kimi_k3"
            or (
                (parser == "mistral" or self._uses_mistral_common_tokenizer)
                and request.reasoning_effort not in (None, "none")
            )
            or (parser == "gigachat4" and request.separate_reasoning)
        ):
            request.skip_special_tokens = False

    def supports_native_reasoning_history(self) -> bool:
        """Whether the chat encoder or template takes history as ``reasoning_content``
        rather than via :meth:`wrap_reasoning_history`; see
        :func:`chat_encoding.spec_owns_reasoning_history` for why. Rewrapping
        can change whitespace at the end marker and break prefix-cache reuse.
        """
        return chat_encoding.spec_owns_reasoning_history(self.chat_encoding_spec) or (
            self.template_manager.chat_template_name is None
            and (
                # Qwen4Tokenizer has no Jinja template; its Python encoder
                # renders reasoning_content as the turn's think block.
                self.is_qwen4_tokenizer
                or (
                    self._reasoning_detector is not None
                    and self._template_reads_reasoning_content
                )
            )
        )

    def wrap_reasoning_history(self, reasoning_text: str) -> str:
        """Wrap prior-turn reasoning in the detector's own start/end tokens.

        Pulling the delimiters from the detector keeps adapters in lockstep
        with any future parser that ships non-``<think>`` markers — Mistral's
        ``[THINK]``, Gemma4's ``think_start_self_label = "thought\\n"``, etc.
        Falling back to a plain string is unsafe: it would let prior
        thinking text reach a non-reasoning model as ordinary assistant
        content, so the caller must surface this state, not paper over it.
        """
        if self._reasoning_detector is None:
            raise ValueError(
                "Cannot rewrap thinking history: no reasoning detector is "
                "configured for this model"
            )
        d = self._reasoning_detector
        return (
            f"{d.think_start_token}{d.think_start_self_label}"
            f"{reasoning_text}\n{d.think_end_token}"
        )

    def _reasoning_default_mode(self) -> str | None:
        if self._reasoning_detector is None:
            return None
        return self._reasoning_detector.reasoning_default

    def _get_reasoning_toggle_param(self) -> str | None:
        """Resolve the chat-template kwarg that toggles reasoning, if any."""
        config = self.template_manager.reasoning_config
        if config is not None:
            return config.toggle_param

        mode = self._reasoning_default_mode()
        if mode in ("thinking", "enable_thinking", "reasoning"):
            return mode
        if mode in ("explicit_thinking", "explicit_enable_thinking"):
            return mode.replace("explicit_", "")
        return None

    @property
    def supports_mistral_common_thinking(self) -> bool:
        if (
            self.reasoning_parser != "mistral"
            or not self._uses_mistral_common_tokenizer
        ):
            return False
        config = self.template_manager.reasoning_config
        mode = (
            config.special_case
            if config is not None
            else self._reasoning_default_mode()
        )
        return mode == "mistral" and mistral_common_supports_thinking(
            self.tokenizer_manager.tokenizer
        )

    def apply_reasoning_enabled(
        self, request: ChatCompletionRequest, enabled: bool
    ) -> None:
        """Force the request into the requested reasoning-on/off mode.

        Mirrors the read-side logic in ``_get_reasoning_from_request``;
        the two must stay in sync. Always-on models cannot be disabled,
        so explicit ``enabled=False`` raises rather than silently leaving
        reasoning on.
        """
        if not self.reasoning_parser:
            if enabled:
                raise ValueError(
                    "Anthropic thinking is not supported for models without "
                    "a reasoning parser"
                )
            return

        if self.reasoning_parser == "hunyuan":
            config = self.template_manager.reasoning_config
            if config is not None and config.special_case == "hunyuan_effort":
                request.reasoning_effort = "high" if enabled else "no_think"
            else:
                request.reasoning_effort = "medium" if enabled else "no_think"
            return

        if self.reasoning_parser == "flint":
            if not enabled:
                raise ValueError(
                    "Reasoning parser 'flint' has no thinking toggle and cannot "
                    "be disabled via Anthropic thinking"
                )
            return

        if self.reasoning_parser == "iquest_q1":
            request.chat_template_kwargs = {
                **(request.chat_template_kwargs or {}),
                "thinking": enabled,
                "enable_thinking": enabled,
            }
            return

        if self.reasoning_parser == "inkling":
            # Effort-conditioned, not toggled: "none" (0.0) is the off switch.
            if not enabled:
                request.reasoning_effort = "none"
                return

        config = self.template_manager.reasoning_config
        is_mistral = (config is not None and config.special_case == "mistral") or (
            config is None and self._reasoning_default_mode() == "mistral"
        )
        if is_mistral:
            if not enabled and self._uses_mistral_common_tokenizer:
                supported = mistral_common_reasoning_effort_values(
                    self.tokenizer_manager.tokenizer
                )
                if supported and "none" not in supported:
                    raise ValueError(
                        "This Mistral model requires reasoning "
                        f"(supported reasoning_effort values: {list(supported)}) "
                        "and cannot be disabled via Anthropic thinking"
                    )
            # mistral-common uses "high" when enabled; Jinja Mistral templates keep "medium".
            on_effort = "high" if self._uses_mistral_common_tokenizer else "medium"
            request.reasoning_effort = on_effort if enabled else "none"
            return

        is_always_on = (config is not None and config.special_case == "always") or (
            config is None and self._reasoning_default_mode() == "always"
        )
        if is_always_on:
            if not enabled:
                raise ValueError(
                    f"Reasoning parser '{self.reasoning_parser}' is always-on "
                    f"and cannot be disabled via Anthropic thinking"
                )
            return

        toggle_param = self._get_reasoning_toggle_param()
        # The read side (``_get_reasoning_from_request``) returns False
        # whenever ``config.toggle_param is None`` OR
        # ``config.default_enabled is None``. The write side must mirror
        # both conditions: if ``default_enabled`` is unset we cannot
        # actually honor an ``enabled=True`` request even when the toggle
        # name itself is resolvable, so writing the kwarg would set up the
        # template to emit reasoning tokens while the parser ignores them
        # (literal ``<think>`` markers leak into the assistant text).
        config = self.template_manager.reasoning_config
        read_side_supported = toggle_param is not None and (
            config is None or config.default_enabled is not None
        )
        if not read_side_supported:
            if not enabled:
                return
            raise ValueError(
                f"Anthropic thinking is not supported for reasoning parser "
                f"'{self.reasoning_parser}'"
            )

        chat_template_kwargs = dict(request.chat_template_kwargs or {})
        chat_template_kwargs[toggle_param] = enabled
        request.chat_template_kwargs = chat_template_kwargs

    def _thinking_requested(self, request: ChatCompletionRequest) -> bool:
        return bool(
            (request.chat_template_kwargs or {}).get(
                "thinking", envs.SGLANG_DEFAULT_THINKING.get()
            )
        )

    def _prompt_ends_with(self, prompt_ids: str | list[int], token: str) -> bool:
        if isinstance(prompt_ids, str):
            tail = prompt_ids
        elif prompt_ids and self.tokenizer_manager.tokenizer is not None:
            tail = self.tokenizer_manager.tokenizer.decode(
                prompt_ids[-4:], skip_special_tokens=False
            )
        else:
            return False
        return tail.rstrip().endswith(token)

    def _get_reasoning_from_request(self, request: ChatCompletionRequest) -> bool:
        """Determine whether reasoning mode should be enabled for this request.

        NOTE: This is predefined based on model's chat template
        """
        if not self.reasoning_parser:
            return False

        if self.chat_encoding_spec in ("dsv4", "dsv41"):
            # Mirrors DeepSeekRecipe.parse_start: a task outside
            # TASKS_AFTER_HEADER replaces the think header, so the output is
            # answer-only whatever the resolved thinking setting.
            return self._thinking_requested(request) and (
                request.task is None or request.task in TASKS_AFTER_HEADER
            )

        if self.chat_encoding_spec == "dsv32":
            # The dsv32 encoder opens the prompt's thinking block from the
            # same resolved setting (_apply_jinja_template), like dsv4/dsv41.
            return self._thinking_requested(request)

        if (
            self.chat_encoding_spec == "ergo"
            and chat_encoding.continues_final_assistant(
                last_role=request.messages[-1].role if request.messages else None,
                continue_final_message=request.continue_final_message,
            )
        ):
            return False

        if self.reasoning_parser == "iquest_q1":
            return IQuestQ1ReasoningDetector.thinking_enabled(
                request.chat_template_kwargs or {}
            )

        if self.reasoning_parser == "minimax-m3":
            # M3 template prefills <mm:think> for thinking_mode=enabled, so it never
            # appears in output and reasoning must be forced. Mirrors reasoning_parser.py.
            return (request.chat_template_kwargs or {}).get(
                "thinking_mode"
            ) == "enabled"

        if self.reasoning_parser == "hunyuan":
            config = self.template_manager.reasoning_config
            if config is not None and config.special_case == "hunyuan_effort":
                return request.reasoning_effort not in ("none", "no_think")
            # Hy3-preview template emits no <think> when reasoning_effort is
            # "no_think" / "none" / unset; forcing reasoning would route all
            # output into reasoning_content.
            return request.reasoning_effort not in (None, "none", "no_think")

        config = self.template_manager.reasoning_config
        if config is None:
            # Fallback to parser-level defaults when template toggle config
            # cannot be inferred (e.g., parser-only <think> templates).
            mode = (
                self._reasoning_detector.reasoning_default
                if self._reasoning_detector is not None
                else None
            )
            if mode is None:
                return False
            if mode == "always":
                return True
            if mode == "mistral":
                return (
                    request.reasoning_effort is not None
                    and request.reasoning_effort != "none"
                )
            if mode in ("thinking", "enable_thinking", "reasoning"):
                return (
                    not request.chat_template_kwargs
                    or request.chat_template_kwargs.get(mode) is not False
                )
            if mode in ("explicit_thinking", "explicit_enable_thinking"):
                toggle = mode.replace("explicit_", "")
                return (
                    request.chat_template_kwargs is not None
                    and request.chat_template_kwargs.get(toggle) is True
                )
            logger.warning(
                "Unknown reasoning_default mode '%s', defaulting to reasoning disabled",
                mode,
            )
            return False

        if config.special_case == "always":
            return True

        if config.special_case == "mistral":
            return (
                request.reasoning_effort is not None
                and request.reasoning_effort != "none"
            )

        if config.toggle_param is None or config.default_enabled is None:
            return False

        if config.default_enabled:
            return (
                not request.chat_template_kwargs
                or request.chat_template_kwargs.get(config.toggle_param) is not False
            )
        return (
            request.chat_template_kwargs is not None
            and request.chat_template_kwargs.get(config.toggle_param) is True
        )

    def _continued_tool_call(self, request: ChatCompletionRequest) -> str:
        """Recover a native opening, not a quoted example or an earlier turn."""
        if (
            self.tool_call_parser not in ("qwen", "qwen3_coder")
            or not request.continue_final_message
            or not request.messages
            or request.messages[-1].role != "assistant"
            or request.tool_choice not in (None, "auto")
        ):
            return ""
        prefix = request.continuation_prefix()
        # Only trusted structure at the start of the continued assistant turn.
        # The incomplete JSON value is intentional; no generated content is replayed.
        if self.tool_call_parser == "qwen":
            opening = re.fullmatch(
                r'<tool_call>\n\s*\{\s*"name"\s*:\s*"([\w.-]+)"\s*,\s*'
                r'"arguments"\s*:\s*\{\s*"[\w.-]+"\s*:\s*"',
                prefix,
            )
        else:
            opening = re.fullmatch(
                r"<tool_call>\s*<function=([\w.-]+)>\s*<parameter=[\w.-]+>\s*",
                prefix,
            )
        if opening and any(
            tool.function.name == opening[1] for tool in self._effective_tools(request)
        ):
            return prefix
        return ""

    @staticmethod
    def _tool_stop_literal(pattern: str) -> str:
        return (
            pattern.removeprefix("^")
            .removesuffix("$")
            .removesuffix(r"\Z")
            .replace(r"\n", "\n")
        )

    def _validate_tool_stop_regex(self, request: ChatCompletionRequest) -> None:
        # Apply the normal regex cost limits before testing user patterns.
        params = SamplingParams(stop_regex=request.stop_regex)
        try:
            params.normalize(self.tokenizer_manager.tokenizer)
        except re.error as exc:
            raise ValueError(f"Invalid stop_regex: {exc}") from exc
        stops = [request.stop] if isinstance(request.stop, str) else request.stop or []
        for pattern in params.stop_regex_strs:
            literal = self._tool_stop_literal(pattern)
            if literal in _QWEN_TOOL_CLOSERS and (
                pattern == literal or pattern not in stops
            ):
                continue
            # Detokenization reports the pattern, not which alternative matched.
            if any(re.fullmatch(pattern, tag) for tag in _QWEN_TOOL_CLOSERS):
                raise ValueError(
                    "Cannot restore an ambiguous stop_regex on a prefilled tool call. "
                    "Use a literal closing tag or no_stop_trim=True."
                )

    def _restore_tool_call_stop(
        self,
        text: str,
        finish_reason: dict[str, Any],
        request: ChatCompletionRequest,
        *,
        stream_parser: FunctionCallParser | None = None,
    ) -> str:
        matched = finish_reason.get("matched")
        if finish_reason.get("type") != "stop" or request.no_stop_trim:
            return text
        raw_matched = matched
        patterns = request.stop_regex
        if patterns and (
            matched == patterns or isinstance(patterns, list) and matched in patterns
        ):
            matched = self._tool_stop_literal(matched)
        if matched in _QWEN_TOOL_CLOSERS and not text.endswith(matched):
            if stream_parser is not None and isinstance(
                stream_parser.detector, Qwen3CoderDetector
            ):
                return stream_parser.detector.restore_streaming_stop(
                    text,
                    matched,
                    stop_was_regex=raw_matched != matched,
                )
            return text + matched
        return text

    async def _process_tool_call_stream(
        self,
        index: int,
        delta: str,
        parser_dict: dict[int, FunctionCallParser],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        has_tool_calls: dict[int, bool],
        created: int,
        continuous_usage_stats: bool = False,
        flush: bool = False,
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
        finish_reason: dict[str, Any] | None = None,
        stop_token_ids: list[int] | None = None,
    ):
        """Process tool calls in streaming response.

        With flush=True (the terminal delta), the parser also drains text it
        held back waiting for a marker that can no longer arrive.
        """
        effective_tools = self._effective_tools(request)
        if index not in parser_dict:
            is_required = request.tool_choice == "required" or isinstance(
                request.tool_choice, ToolChoice
            )
            constrained = grammar_holds_calls(
                request._response_parser_tool_grammar,
                request._response_parser_grammar_start,
            )
            # For required/named tool choice: use JsonArrayParser when the
            # constrained output is plain JSON (detector doesn't support
            # structural_tag or no parser configured). Use FunctionCallParser
            # only when the detector supports structural_tag and will produce
            # native format output.
            if is_required:
                use_native_parser = False
                if self.tool_call_parser:
                    probe = FunctionCallParser(
                        tools=effective_tools,
                        tool_call_parser=self.tool_call_parser,
                        tokenizer=self.tokenizer_manager.tokenizer,
                        tool_choice=request.tool_choice,
                        prefix=request._response_parser_prefix,
                        constrained=constrained,
                    )
                    use_native_parser = probe.owns_tool_format()
                if use_native_parser:
                    parser_dict[index] = probe
                else:
                    parser_dict[index] = JsonArrayParser()
            else:
                parser_dict[index] = FunctionCallParser(
                    tools=effective_tools,
                    tool_call_parser=self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                    prefix=request._response_parser_prefix,
                    constrained=constrained,
                    thinking_end=request._response_parser_thinking_end,
                    keep_thinking_before_calls=not request.separate_reasoning,
                    answer_excludes_calls=(
                        request._response_parser_answer_excludes_calls
                    ),
                    json_answer_channel=request._response_parser_json_answer_channel,
                    json_answer_after_thinking=(
                        request._response_parser_answer_after_thinking
                    ),
                    unconstrained_thinking=(
                        request._response_parser_unconstrained_thinking
                    ),
                    answer_or_tools=request._answer_or_tools_constrained,
                    strip_answer_framing=not (
                        self.reasoning_parser == "kimi_k3"
                        and request.separate_reasoning
                    ),
                )
                if opening := self._continued_tool_call(request):
                    parser_dict[index].detector.continued_tool_call = True
                    delta = opening + delta

        parser = parser_dict[index]

        # Handle both FunctionCallParser and JsonArrayParser. Each segment is
        # sent text first, then calls; segments are in generation order.
        if isinstance(parser, JsonArrayParser):
            results = parser.parse_streaming_segments(delta, effective_tools)
            if flush:
                results.append(parser.finish(effective_tools))
            segments = [(result.normal_text, result.calls) for result in results]
        else:
            if flush and finish_reason and self._continued_tool_call(request):
                delta = self._restore_tool_call_stop(
                    delta, finish_reason, request, stream_parser=parser
                )
            segments = parser.parse_stream_segments(
                delta,
                finished=flush,
                finish_reason=finish_reason,
                stop_token_ids=stop_token_ids,
            )

        history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
        for normal_text, calls in segments:
            # Yield normal text
            if normal_text:
                choice_data = ChatCompletionResponseStreamChoice(
                    index=index,
                    delta=DeltaMessage(content=normal_text),
                    internal_content=wire.internal_content(
                        index, normal_text, kind="content"
                    ),
                    finish_reason=None,
                )
                chunk = ChatCompletionStreamResponse(
                    id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    choices=[choice_data],
                    model=request.model,
                )

                # Add usage stats if continuous_usage_stats is enabled
                if continuous_usage_stats:
                    prompt_tokens = self._reported_prompt_tokens(content["meta_info"])
                    completion_tokens = content["meta_info"].get("completion_tokens", 0)
                    reasoning_tokens = content["meta_info"].get("reasoning_tokens", 0)
                    chunk.usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cached_tokens=self._continuous_usage_cached_details(content),
                    )

                yield f"data: {chunk.model_dump_json(context=wire.serialization_context)}\n\n"

            # Yield tool calls
            for call_item in calls:
                # Mark that this choice has tool calls
                has_tool_calls[index] = True

                call_internal = wire.internal_content(
                    index, call_item.source_text, kind="tool"
                )

                # Tool call ID should be generated only once per tool call
                if call_item.name:
                    # First chunk: include ID and function name
                    tool_call_id = self._process_tool_call_id(
                        call_item, history_tool_calls_cnt
                    )
                    function_name = call_item.name
                else:
                    # Subsequent chunks: null ID and name for argument deltas
                    tool_call_id = None
                    function_name = None

                tool_call = ToolCall(
                    id=tool_call_id,
                    index=call_item.tool_index,
                    function=FunctionResponse(
                        name=function_name,
                        arguments=call_item.parameters,
                    ),
                )
                tool_call_deltas = [tool_call]
                if wire.split_tool_call_opening and function_name is not None:
                    tool_call_deltas = [
                        ToolCall(
                            id=tool_call_id,
                            index=call_item.tool_index,
                            function=FunctionResponse(name=function_name, arguments=""),
                        )
                    ]
                    if call_item.parameters:
                        tool_call_deltas.append(
                            ToolCall(
                                index=call_item.tool_index,
                                function=FunctionResponse(
                                    arguments=call_item.parameters
                                ),
                            )
                        )

                for position, tool_call in enumerate(tool_call_deltas):
                    choice_data = ChatCompletionResponseStreamChoice(
                        index=index,
                        delta=DeltaMessage(tool_calls=[tool_call]),
                        # The tokens behind this call delta go out once.
                        internal_content=call_internal if position == 0 else None,
                        finish_reason=None,
                    )
                    chunk = ChatCompletionStreamResponse(
                        id=wire.response_id(content["meta_info"]["id"]),
                        created=created,
                        choices=[choice_data],
                        model=request.model,
                    )

                    # Add usage stats if continuous_usage_stats is enabled
                    if continuous_usage_stats:
                        prompt_tokens = self._reported_prompt_tokens(
                            content["meta_info"]
                        )
                        completion_tokens = content["meta_info"].get(
                            "completion_tokens", 0
                        )
                        reasoning_tokens = content["meta_info"].get(
                            "reasoning_tokens", 0
                        )
                        chunk.usage = UsageProcessor.calculate_token_usage(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            reasoning_tokens=reasoning_tokens,
                            cached_tokens=self._continuous_usage_cached_details(
                                content
                            ),
                        )

                    yield f"data: {chunk.model_dump_json(context=wire.serialization_context)}\n\n"

    def _check_for_unstreamed_tool_args(
        self,
        parser: FunctionCallParser | JsonArrayParser,
        content: dict[str, Any],
        request: ChatCompletionRequest,
        index: int,
        created: int,
        wire: chat_encoding_adapters.ChatWireResponse = (
            chat_encoding_adapters.OPENAI_CHAT_WIRE
        ),
    ) -> str | None:
        """
        Check for any remaining tool call arguments that need to be streamed
        when generation finishes. This ensures tool calls are properly completed
        even if the model generates the final arguments in the last chunk.
        """
        # Get the detector - either from FunctionCallParser or directly if json detector
        detector = parser.detector if hasattr(parser, "detector") else parser

        # Only check if we have tool calls and the detector has tracked data
        if (
            not hasattr(detector, "prev_tool_call_arr")
            or not detector.prev_tool_call_arr
        ):
            return None

        if (
            not hasattr(detector, "streamed_args_for_tool")
            or not detector.streamed_args_for_tool
        ):
            return None

        # Get the last tool call that was being processed
        tool_index = len(detector.prev_tool_call_arr) - 1
        if tool_index < 0 or tool_index >= len(detector.streamed_args_for_tool):
            return None
        if tool_index in _incomplete_tool_call_indices(parser):
            return None

        # Get expected vs actual arguments
        expected_args = detector.prev_tool_call_arr[tool_index].get("arguments", {})
        if isinstance(expected_args, str):
            expected_call = expected_args
        else:
            expected_call = json.dumps(expected_args, ensure_ascii=False)
        actual_call = detector.streamed_args_for_tool[tool_index]

        # Check if there are remaining arguments to send
        remaining_call = (
            expected_call[len(actual_call) :]
            if expected_call.startswith(actual_call)
            else ""
        )

        if remaining_call:
            # Create tool call chunk with remaining arguments
            tool_call = ToolCall(
                id=None,  # No ID for argument deltas
                index=tool_index,
                function=FunctionResponse(
                    name=None,  # No name for argument deltas
                    arguments=remaining_call,
                ),
            )

            choice_data = ChatCompletionResponseStreamChoice(
                index=index,
                delta=DeltaMessage(tool_calls=[tool_call]),
                # A flush has no generated source of its own.
                internal_content=wire.internal_content(index, None, kind="tool"),
                finish_reason=None,  # Don't send finish_reason with this chunk
            )

            chunk = ChatCompletionStreamResponse(
                id=wire.response_id(content["meta_info"]["id"]),
                created=created,
                choices=[choice_data],
                model=request.model,
            )

            return (
                f"data: {chunk.model_dump_json(context=wire.serialization_context)}\n\n"
            )

        return None
