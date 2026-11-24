from __future__ import annotations

import functools
import json
import logging
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from sglang.srt.parser.inkling_tokenizer import (
    AUDIO_END,
    AUDIO_TOKEN_ID,
    CONTENT_AUDIO_INPUT,
    CONTENT_IMAGE,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_TEXT,
    IMAGE_TOKEN_ID,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)

logger = logging.getLogger(__name__)

INKLING_DEFAULT_REASONING_EFFORT = 0.9

# The TMLv0 tool-call header a checkpoint writes, between <|message_model|> and
# <|content_invoke_tool_json|>: "tool_name" writes the tool's name; "independent" writes the
# assistant message's own name (empty for an unnamed assistant); "drop_name" drops assistant
# message names, so every header is empty.
TOOL_CALL_AUTHOR_NAME_MODES = ("tool_name", "independent", "drop_name")

TML_RENDERERS_INSTALL_HINT = (
    "Serving Inkling requires the `tml-renderers` package (TML's reference "
    "TMLv0 renderer/parser; wheels for Linux and macOS arm64). Install it with "
    "`pip install tml-renderers`."
)

_IMAGE_PART_TYPES = frozenset({"image", "input_image", "image_url"})
_AUDIO_PART_TYPES = frozenset({"audio", "input_audio", "audio_url"})
_TEXT_PART_TYPES = frozenset({None, "text", "input_text"})

_IMAGE_LOCATION_PREFIX = "sglang-inkling-image://"
_AUDIO_LOCATION_PREFIX = "sglang-inkling-audio://"

# Inkling2 checkpoints keep these native audio IDs as unused reserved tokens.
_UNUSED_SPECIALS = {
    "inkling": (),
    "inkling2": ("content_audio_input", "audio", "audio_end"),
}


@functools.cache
def load_tml_renderers(spec: str = "inkling") -> SimpleNamespace:
    try:
        from tml_renderers import chat, tokenizers, v0
    except ImportError as exc:
        raise ImportError(TML_RENDERERS_INSTALL_HINT) from exc
    native_tokenizers = {
        "inkling": tokenizers.O200kBaseChatTokenizer,
        "inkling2": tokenizers.H200kBaseChatTokenizer,
    }
    tokenizer = native_tokenizers[spec]()
    return SimpleNamespace(
        chat=chat,
        v0=v0,
        tokenizer=tokenizer,
        renderer=v0.Renderer(tokenizer),
        unused_special_ids=frozenset(
            tokenizer.encode_special(name) for name in _UNUSED_SPECIALS[spec]
        ),
    )


@functools.cache
def tml_renderers_available(spec: str = "inkling") -> bool:
    """Whether tml-renderers binds against this torch build.

    Its extension resolves libtorch's stable ABI symbols, which torch builds older
    than 2.11 do not export, so the import fails even with the package installed.
    """
    try:
        load_tml_renderers(spec)
    except ImportError as exc:
        logger.debug("tml-renderers is unavailable: %s", exc)
        return False
    return True


_TOKENIZER_PROBE = "Hello, 世界! def f(x): return x**2\n\t  naïve 👩‍🚀 12345678901"


def check_served_tokenizer(tokenizer: Any, *, spec: str) -> None:
    # Prompts and outputs use tml-renderers' tokenizer, while the scheduler matches
    # stop strings and detokenizes with the served one; they must agree.
    tml = load_tml_renderers(spec)
    # encode() is the lookup both the HF and the tiktoken tokenizer wrappers share.
    mismatched = []
    for token in INKLING_SPECIAL_TOKEN_IDS:
        token_id = tml.tokenizer.encode_special(token[2:-2])
        if token_id not in tml.unused_special_ids and tokenizer.encode(
            token, add_special_tokens=False
        ) != [token_id]:
            mismatched.append(token)
    if tokenizer.encode(_TOKENIZER_PROBE, add_special_tokens=False) != list(
        tml.tokenizer.encode_ordinary(_TOKENIZER_PROBE)
    ):
        mismatched.append("ordinary text")
    if mismatched:
        raise ValueError(
            "The served tokenizer disagrees with tml-renderers' "
            f"{type(tml.tokenizer).__name__} on {', '.join(mismatched)}; "
            "Inkling prompts and outputs would be misencoded."
        )


def render_inkling_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = "auto",
    parallel_tool_calls: bool = True,
    reasoning_effort: float | None = None,
    spec: str = "inkling",
    tool_call_author_name_mode: str = "tool_name",
) -> list[int]:
    """Media parts emit one placeholder each; Inkling samples its own assistant header.
    The tool-choice instruction joins the first system message."""
    check_tool_call_author_name_mode(tool_call_author_name_mode, spec=spec)
    if tool_call_author_name_mode == "drop_name":
        messages = _drop_assistant_names(messages)
    tml = load_tml_renderers(spec)
    media_marker = f"sglang-inkling-media-{uuid.uuid4().hex}:"
    chat_messages, media_kinds = _to_chat_messages(messages, media_marker)
    tools = _tools_for_choice(tools=tools, tool_choice=tool_choice)
    effort = (
        INKLING_DEFAULT_REASONING_EFFORT
        if reasoning_effort is None
        else reasoning_effort
    )
    chat_messages.insert(
        _leading_system_count(chat_messages),
        _thinking_effort_message(tml=tml, effort=effort),
    )
    if tools:
        instruction = _tool_choice_instruction(
            tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls
        )
        if instruction is not None:
            chat_messages[0] = _with_appended_text(
                message=chat_messages[0], text=instruction
            )
    native = [
        _resolve_media(message, tml.chat, media_marker, media_kinds)
        for chat_message in tml.chat.OpenAIMessage.from_openai_chat_dicts(
            chat_messages, tools=tools
        )
        for message in chat_message.to_messages()
    ]
    if tool_call_author_name_mode == "tool_name":
        spans, _parser = tml.renderer.render_for_completion(native)
        return _spans_to_input_ids(spans, tml)
    # tml-renderers only writes tool_name headers and refuses any other author name on a
    # tool call, so render the calls unnamed, then write each call's own author name.
    native, header_names = _unname_tool_calls(native, tml.chat)
    spans, _parser = tml.renderer.render_for_completion(native)
    return _write_tool_call_header_names(
        _spans_to_input_ids(spans, tml), tml.tokenizer, header_names
    )


def check_tool_call_author_name_mode(mode: str, *, spec: str) -> None:
    if mode not in TOOL_CALL_AUTHOR_NAME_MODES:
        raise ValueError(
            f"tool_call_author_name_mode must be one of {TOOL_CALL_AUTHOR_NAME_MODES}, "
            f"got {mode!r}"
        )
    if mode != "tool_name" and spec != "inkling2":
        raise ValueError(
            f"tool_call_author_name_mode={mode!r} needs an inkling2 checkpoint"
        )


def _drop_assistant_names(
    messages: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        (
            {key: value for key, value in message.items() if key != "name"}
            if message.get("role") == "assistant"
            else message
        )
        for message in messages
    ]


def _unname_tool_calls(native: list[Any], chat: Any) -> tuple[list[Any], list[str]]:
    """Clear the author name of each tool-call message; return the names, in call order."""
    out, names = [], []
    for message in native:
        if isinstance(message.content, chat.InvokeTool):
            names.append(message.author.name or "")
            message = message.copy()
            message.author = chat.Author(message.author.kind, None)
        out.append(message)
    return out, names


def _write_tool_call_header_names(
    input_ids: list[int], tokenizer: Any, names: Sequence[str]
) -> list[int]:
    """Replace the name in each <|message_model|>NAME<|content_invoke_tool_json|> header,
    in order, with ``names``."""
    message_model = tokenizer.encode_special(_special_name(MESSAGE_MODEL))
    invoke_json = tokenizer.encode_special(_special_name(CONTENT_INVOKE_TOOL_JSON))
    out: list[int] = []
    remaining = iter(names)
    for token_id in input_ids:
        if token_id == invoke_json:
            start = len(out)
            while start > 0 and not tokenizer.is_special_token(out[start - 1]):
                start -= 1
            if start == 0 or out[start - 1] != message_model:
                raise ValueError("A rendered tool call has no <|message_model|> header")
            name = next(remaining, None)
            if name is None:
                raise ValueError("More rendered tool calls than tool-call messages")
            out[start:] = tokenizer.encode_ordinary(name) if name else []
        out.append(token_id)
    if next(remaining, None) is not None:
        raise ValueError("Fewer rendered tool calls than tool-call messages")
    return out


def render_inkling_assistant_prefix(prefix: str, *, spec: str = "inkling") -> list[int]:
    """TMLv0 has no prefill; continuation opens a model text block without a terminator."""
    tokenizer = load_tml_renderers(spec).tokenizer
    return [
        tokenizer.encode_special(_special_name(MESSAGE_MODEL)),
        tokenizer.encode_special(_special_name(CONTENT_TEXT)),
        *tokenizer.encode_ordinary(prefix),
    ]


@dataclass(frozen=True)
class InklingToolPrefill:
    ids: list[int]
    independent_author: str | None
    name: str
    arguments: str
    arguments_offset: int


_TOOL_PREFILL = re.compile(
    r"(?:<\|message_model\|><\|content_thinking\|>(?P<thinking>(?:(?!<\|).)*)<\|end_message\|>)?"
    r"<\|message_model\|>(?P<header>[\w.-]*)<\|content_invoke_tool_json\|>"
    r'(?P<payload>\s*\{\s*"name"\s*:\s*(?P<name>"(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:\s*'
    r'(?P<arguments>\{\s*"(?:[^"\\]|\\.)+"\s*:\s*"))',
    re.DOTALL,
)


def parse_inkling_tool_prefill(
    prefix: str,
    names: set[str],
    *,
    spec: str,
    tool_call_author_name_mode: str = "tool_name",
    assistant_name: str | None = None,
) -> InklingToolPrefill | None:
    """Recognize only an offered call opening up to its first string value."""
    match = _TOOL_PREFILL.fullmatch(prefix)
    if match is None:
        return None
    try:
        payload = json.loads(match["payload"] + '"}}')
    except ValueError:
        return None
    name = payload["name"]
    if tool_call_author_name_mode == "tool_name":
        header = name
    elif tool_call_author_name_mode == "independent":
        header = assistant_name or ""
    else:
        header = ""
    if name not in names or match["header"] != header:
        return None
    tokenizer = load_tml_renderers(spec).tokenizer
    ids = []
    if match["thinking"] is not None:
        ids += [
            tokenizer.encode_special("message_model"),
            tokenizer.encode_special("content_thinking"),
            *tokenizer.encode_ordinary(match["thinking"]),
            tokenizer.encode_special("end_message"),
        ]
    ids += [
        tokenizer.encode_special("message_model"),
        *tokenizer.encode_ordinary(match["header"]),
        tokenizer.encode_special("content_invoke_tool_json"),
        *tokenizer.encode_ordinary(match["payload"]),
    ]
    return InklingToolPrefill(
        ids,
        assistant_name if tool_call_author_name_mode == "independent" else None,
        name,
        match["arguments"],
        match.start("arguments") - match.start("payload"),
    )


def _to_chat_messages(
    messages: Sequence[Mapping[str, Any]], media_marker: str
) -> tuple[list[dict[str, Any]], list[str]]:
    media_kinds: list[str] = []
    chat_messages = []
    for message in messages:
        chat_message = {
            key: value for key, value in message.items() if value is not None
        }
        if chat_message.get("role") == "developer":
            chat_message["role"] = "system"
        if chat_message.get("role") != "assistant" or not chat_message.get(
            "reasoning_content"
        ):
            chat_message.pop("reasoning_content", None)
        # The library resolves a tool author from tool_call_id only when name is absent.
        if chat_message.get("name") == "":
            del chat_message["name"]
        content = chat_message.get("content")
        if isinstance(content, Sequence) and not isinstance(
            content, (str, bytes, bytearray)
        ):
            chat_message["content"] = [
                _to_chat_part(part, media_marker, media_kinds) for part in content
            ]
        chat_messages.append(chat_message)
    return chat_messages, media_kinds


def _to_chat_part(
    part: Any, media_marker: str, media_kinds: list[str]
) -> dict[str, Any]:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if not isinstance(part, Mapping):
        raise TypeError(f"content part must be mapping, got {type(part).__name__}")
    part_type = part.get("type")
    if part_type in _TEXT_PART_TYPES:
        return {"type": "text", "text": part.get("text") or ""}
    if part_type in _IMAGE_PART_TYPES or part_type in _AUDIO_PART_TYPES:
        media_kinds.append("image" if part_type in _IMAGE_PART_TYPES else "audio")
        return {"type": "text", "text": f"{media_marker}{len(media_kinds) - 1}"}
    raise ValueError(f"unsupported content part type: {part_type!r}")


def _resolve_media(message: Any, chat: Any, media_marker: str, media_kinds: list[str]):
    # Media bytes are encoded later by the MM processor, so each media part
    # travels through the renderer as a pointer whose span becomes ONE placeholder.
    content = message.content
    if not isinstance(content, chat.Text) or not content.text.startswith(media_marker):
        return message
    index = int(content.text.removeprefix(media_marker))
    if media_kinds[index] == "audio" and message.author.kind != chat.AuthorKind.User:
        raise ValueError("Inkling audio input is only supported in user messages")
    prefix = (
        _IMAGE_LOCATION_PREFIX
        if media_kinds[index] == "image"
        else _AUDIO_LOCATION_PREFIX
    )
    pointer = chat.ImagePointer(f"{prefix}{index}", chat.ImageFormat.Png, 1, 1)
    return message.copy(content=pointer)


def _leading_system_count(messages: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    while count < len(messages) and messages[count].get("role") == "system":
        count += 1
    return count


def _thinking_effort_message(*, tml: SimpleNamespace, effort: float) -> dict[str, Any]:
    if not math.isfinite(effort) or not 0.0 <= effort <= 1.0:
        raise ValueError(f"Inkling reasoning effort must be in [0, 1], got {effort}")
    # The library owns the effort quantization; take its directive text, between
    # the two header tokens and end_message, so a tool-choice instruction can join it.
    spans, _parser = tml.renderer.render_for_completion_with_effort([], effort)
    directive_ids = [token for wrapped in spans for token in wrapped.span.tokens]
    return {"role": "system", "content": tml.tokenizer.decode(directive_ids[2:-1])}


def _tools_for_choice(
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    tool_choice: str | Mapping[str, Any] | None,
) -> Sequence[Mapping[str, Any]] | None:
    if not tools or tool_choice == "none":
        return None
    name = _chosen_function_name(tool_choice)
    if name is None:
        return tools
    chosen = [
        tool for tool in tools if (tool.get("function") or {}).get("name") == name
    ]
    if not chosen:
        raise ValueError(f"tool_choice names an undeclared function: {name!r}")
    return chosen


def _tool_choice_instruction(
    *, tool_choice: str | Mapping[str, Any] | None, parallel_tool_calls: bool
) -> str | None:
    name = _chosen_function_name(tool_choice)
    if name is not None:
        target = f"the function named {json.dumps(name)}"
        if parallel_tool_calls:
            return f"Call {target} in your next response."
        return f"Call {target} exactly once in your next response."
    if tool_choice == "required":
        quantity = "at least one" if parallel_tool_calls else "exactly one"
        return f"Call {quantity} of the provided functions in your next response."
    if tool_choice not in (None, "auto"):
        raise ValueError(f"unsupported tool_choice: {tool_choice!r}")
    if parallel_tool_calls:
        return None
    return "If you call a function, call at most one function in your next response."


def _chosen_function_name(tool_choice: str | Mapping[str, Any] | None) -> str | None:
    if not isinstance(tool_choice, Mapping):
        return None
    name = (tool_choice.get("function") or {}).get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"named tool_choice needs a function name: {tool_choice!r}")
    return name


def _with_appended_text(*, message: Mapping[str, Any], text: str) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, str) and content:
        content = f"{content}\n\n{text}"
    elif content is None or isinstance(content, str):
        content = text
    else:
        content = [*content, {"type": "text", "text": text}]
    return {**message, "content": content}


def _spans_to_input_ids(spans: Sequence[Any], tml: SimpleNamespace) -> list[int]:
    input_ids: list[int] = []
    for wrapped in spans:
        span = wrapped.span
        if isinstance(span, tml.chat.EncodedTextTokenSpan):
            input_ids.extend(span.tokens)
        elif isinstance(span, tml.chat.ImageAssetPointerTokenSpan):
            _append_media_placeholder(
                input_ids,
                location=span.location,
                tokenizer=tml.tokenizer,
                unused_special_ids=tml.unused_special_ids,
            )
        else:
            raise ValueError(
                f"unexpected TMLv0 span in Inkling prompt: {type(span).__name__}"
            )
    return input_ids


def _append_media_placeholder(
    input_ids: list[int],
    *,
    location: str,
    tokenizer: Any,
    unused_special_ids: frozenset[int],
) -> None:
    if location.startswith(_IMAGE_LOCATION_PREFIX):
        input_ids.append(IMAGE_TOKEN_ID)
        return
    audio_input, audio_end = (
        tokenizer.encode_special(_special_name(token))
        for token in (CONTENT_AUDIO_INPUT, AUDIO_END)
    )
    if {audio_input, audio_end} & unused_special_ids:
        raise ValueError("This Inkling checkpoint does not accept audio input")
    # tml-renderers DMel-encodes audio at render time, so audio rides in an image
    # slot and gets the MM processor's audio framing here.
    if input_ids[-1] != tokenizer.encode_special(_special_name(CONTENT_IMAGE)):
        raise ValueError("Inkling audio placeholder is not framed as a content block")
    input_ids[-1] = audio_input
    input_ids.extend([AUDIO_TOKEN_ID, audio_end])


def _special_name(token: str) -> str:
    return token.removeprefix("<|").removesuffix("|>")
