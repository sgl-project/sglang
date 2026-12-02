"""Token-level chat encoding for the Ergo CONTROL-token protocol.

Message text is tokenized as ordinary text, which can never produce a CONTROL
id; the protocol boundaries are appended by id. Each message becomes
``<speaker><ctrl0><body><ctrl100>``, with messages joined by a newline, and an
assistant body is ``<ctrl1>{reasoning}<ctrl2>{content}{calls}`` where each call
is ``<ctrl3>{"name":...,"arguments":{...}}<ctrl4>``. Every assistant turn
carries the reasoning block, empty when the turn did not reason.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from sglang.srt.environ import envs
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

# Opens a conversation whose client sent no system turn.
DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)

# Per-message token cache. Agentic clients resend the whole history every turn, and encode_messages tokenizes each message on its
# own, so memoizing the ids of a message text gives exactly the ids a fresh encode would, while turning a ~200 ms render of a
# 200K-token history into a few ms. Bounded by total cached tokens (0 disables it).
_TOKEN_CACHE_MIN_CHARS = 512
_TOKEN_CACHE: OrderedDict[tuple[str, str], list[int]] = OrderedDict()
_TOKEN_CACHE_TOKENS = 0
_TOKEN_CACHE_LOCK = threading.Lock()


def _encode_text(tokenizer: ErgoTokenizer, text: str) -> list[int]:
    global _TOKEN_CACHE_TOKENS
    max_tokens = envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.get()
    if max_tokens <= 0 or len(text) < _TOKEN_CACHE_MIN_CHARS:
        return tokenizer.encode(text)
    key = (getattr(tokenizer, "name_or_path", ""), text)
    with _TOKEN_CACHE_LOCK:
        hit = _TOKEN_CACHE.get(key)
        if hit is not None:
            _TOKEN_CACHE.move_to_end(key)
            return hit
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        with _TOKEN_CACHE_LOCK:
            if key not in _TOKEN_CACHE:
                _TOKEN_CACHE[key] = ids
                _TOKEN_CACHE_TOKENS += len(ids)
                while _TOKEN_CACHE_TOKENS > max_tokens and _TOKEN_CACHE:
                    _, old = _TOKEN_CACHE.popitem(last=False)
                    _TOKEN_CACHE_TOKENS -= len(old)
    return ids


_ASSISTANT_LABEL = "Assistant"
_SPEAKER_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": _ASSISTANT_LABEL,
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}


def continues_final_assistant(
    *, last_role: Optional[str], continue_final_message: bool
) -> bool:
    """Whether generation resumes the trailing assistant message, which leaves
    the prompt outside any reasoning block."""
    return continue_final_message and last_role == "assistant"


def encode_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: ErgoTokenizer,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    thinking: bool = True,
    continue_final_message: bool = False,
) -> list[int]:
    """Encode OpenAI-style messages and open the assistant turn to generate.

    With ``thinking`` the new assistant turn opens inside a reasoning block, so
    the model reasons before it answers; without it the block is closed empty
    and the model answers directly. A continued final assistant message is left
    unterminated instead, encoded like any history turn.
    """
    protocol = tokenizer.control_protocol
    if protocol is None:
        raise ValueError(
            "This Ergo checkpoint's tokenizer has no CONTROL pieces to frame a chat "
            "with; it serves /generate and /v1/completions only."
        )
    ordered_messages = _order_tool_results([dict(message) for message in messages])
    if not any(message["role"] in ("system", "developer") for message in messages):
        ordered_messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    continues_last = continues_final_assistant(
        last_role=ordered_messages[-1]["role"],
        continue_final_message=continue_final_message,
    )

    encoded: list[int] = []
    # Tool definitions go on the first system turn only.
    pending_tools = list(tools or [])
    for index, message in enumerate(ordered_messages):
        role = message["role"]
        if role not in _SPEAKER_LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        if encoded:
            encoded += tokenizer.encode("\n")
        encoded += tokenizer.encode(_SPEAKER_LABELS[role])
        encoded.append(protocol.open_id)
        if role == "assistant":
            encoded += _encode_assistant_body(message, tokenizer)
        else:
            text = _content_to_text(message.get("content"), role=role)
            if role in ("system", "developer") and pending_tools:
                # One string: a system prompt ending in "\n" must merge with the
                # block's leading "\n" into one token, as in the training data.
                text += _format_tool_definitions(pending_tools)
                pending_tools = []
            encoded += _encode_text(tokenizer, text)
        if not (continues_last and index == len(ordered_messages) - 1):
            encoded.append(protocol.close_id)

    if not continues_last:
        encoded += tokenizer.encode("\n" + _ASSISTANT_LABEL)
        encoded.append(protocol.open_id)
        encoded.append(protocol.reasoning_open_id)
        if not thinking:
            encoded.append(protocol.reasoning_close_id)
    return encoded


def _order_tool_results(messages: list[dict]) -> list[dict]:
    """Put each run of tool messages in the order of the calls they answer.

    The protocol carries no call id: the n-th CodeExecutor turn answers the n-th
    call of the preceding Assistant turn, while clients may send results in
    completion order. Results matching no call keep their order after the rest.
    """
    ordered: list[dict] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        ordered.append(message)
        index += 1
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        call_positions = {
            call.get("id"): position
            for position, call in enumerate(message["tool_calls"])
        }
        run_start = index
        while index < len(messages) and messages[index]["role"] in ("tool", "function"):
            index += 1
        ordered.extend(
            sorted(
                messages[run_start:index],
                key=lambda result: call_positions.get(
                    result.get("tool_call_id"), len(call_positions)
                ),
            )
        )
    return ordered


def _encode_assistant_body(
    message: Mapping[str, Any], tokenizer: ErgoTokenizer
) -> list[int]:
    protocol = tokenizer.control_protocol
    encoded: list[int] = []
    encoded.append(protocol.reasoning_open_id)
    encoded += _encode_text(
        tokenizer,
        _content_to_text(message.get("reasoning_content"), role="assistant reasoning"),
    )
    encoded.append(protocol.reasoning_close_id)
    encoded += _encode_text(
        tokenizer, _content_to_text(message.get("content"), role="assistant")
    )
    for call in message.get("tool_calls") or []:
        encoded.append(protocol.function_open_id)
        encoded += _encode_text(
            tokenizer,
            json.dumps(
                _tool_call_payload(call), ensure_ascii=False, separators=(",", ":")
            ),
        )
        encoded.append(protocol.function_close_id)
    return encoded


def _content_to_text(content: Any, *, role: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"Ergo {role} content must be a string or a list of parts")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif part.get("type") == "text":
            parts.append(part["text"])
        else:
            raise ValueError(
                f"Ergo {role} content supports text parts only, got {part.get('type')!r}"
            )
    return "".join(parts)


def _tool_call_payload(call: Mapping[str, Any]) -> dict[str, Any]:
    function = call["function"]
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Ergo assistant tool call arguments must be a JSON object")
    return {"name": function["name"], "arguments": arguments}


def _format_tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    """Render full tool definitions in the Ergo system-message format."""
    return tool_definitions_block([_tool_definition(tool) for tool in tools])


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the tool name, description, and complete parameters schema."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump()
    if not isinstance(tool, Mapping):
        raise ValueError("Ergo tool definitions must be objects")
    function = tool.get("function") or {}
    return canonical_tool_definition(
        function.get("name"),
        function.get("description") or "",
        function.get("parameters"),
    )


def canonical_tool_definition(
    name: Any, description: Any, parameters: Any
) -> dict[str, Any]:
    """Preserve the full schema in client key order; add missing root defaults."""
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError(f"tool {name!r}: parameters must be a JSON object")
    parameters = dict(parameters)
    if "type" not in parameters:
        parameters = {"type": "object", **parameters}
    if "properties" not in parameters:
        items = list(parameters.items())
        at = list(parameters).index("type") + 1
        parameters = dict([*items[:at], ("properties", {}), *items[at:]])
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def tool_definitions_block(definitions: Sequence[dict[str, Any]]) -> str:
    """Serialize compact JSON without sorting or escaping Unicode to ASCII."""
    payload = json.dumps(list(definitions), ensure_ascii=False, separators=(",", ":"))
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"
