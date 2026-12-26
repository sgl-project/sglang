"""Python version of the Muse Spark Open chat template.

The output is byte-identical to the checkpoint's ``chat_template.jinja``. Where
the template fails on malformed input, the renderer fails at the same point,
raising ``ValueError`` for Jinja's ``UndefinedError`` and ``raise_exception``
and the very ``TypeError`` Jinja would raise, so the serving layer answers both
with 400 as it does for the Jinja template. Jinja semantics that are easy to
get wrong when reading the template source are called out inline;
``_UNDEFINED`` stands for Jinja's ``Undefined``.

Two differences: a template variable named like a Jinja global the template
calls (``namespace``, ``strftime_now``, ``raise_exception``) is ignored here,
where it breaks the Jinja render; and tool calls are indexed once rather than
scanned for every tool message, so input with several malformed tool calls,
which the OpenAI protocol models reject, may fail on another of them.

Control tokens are returned as strings of their own: the points where the
prompt is cut to be encoded one segment at a time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Optional

_UNDEFINED = object()

# sha256 of the reproduced chat_template.jinja, outer newlines stripped;
# amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 at c7bc74fd.
_TEMPLATE_SHA256 = frozenset(
    {"36644655aa8995e8ea699218d7aabf0ca13ab63afae4c0d75ab23472244f1675"}
)

_START = "<|start|>"
_MESSAGE = "<|message|>"
_EOT = "<|eot|>"
_EOM = "<|eom|>"

# Tuples rather than sets: Jinja's `in` compares with ==,
# so an unhashable part type must not raise here.
_IMAGE_PART_TYPES = ("image", "input_image", "image_url")
_VIDEO_PART_TYPES = ("video", "input_video", "video_url")
_AUDIO_PART_TYPES = ("audio", "input_audio", "audio_url")
_TEXT_PART_TYPES = ("text", "input_text", "output_text")
_SYSTEM_ROLES = ("system", "developer")

_DEFAULT_CUTOFF_DATE = "2026-01-04"
_REASONING_STRENGTH = {"minimal": 1, "low": 16, "medium": 64, "high": 256, "xhigh": 512}

_ARGUMENTS_ERROR = (
    "This chat template requires tool_call.function.arguments to be a dict "
    "(mapping). The jinja sandbox has no JSON parser, so deserialize the "
    "arguments string before calling apply_chat_template."
)
_TOOL_NAME_ERROR = "tool message has no name and no matching tool_call_id"

_TOOL_DEFS_HEADER = (
    "In this environment you have access to a set of tools you can use to answer "
    "the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like '
    "the following as part of your reply to the user:\n"
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
    "...\n</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and "
    "objects should use JSON format. Note that spaces for string values are not "
    "stripped. The output is not expected to be valid XML and is parsed with "
    "regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    '// Tool metadata\n{"name": "", "description": ""}\n'
    "// Function schemas"
)
_TOOL_DEFS_FOOTER = (
    "\n\n"
    "Here are examples of how to call functions in the tool set. To make parallel "
    "tool calls, emit each call as its own message (one tool call per message) in "
    "consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as "
    "`example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    "<atem:function_calls>\n"
    '<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    "<atem:function_calls>\n"
    '<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
    '<atem:parameter name="example_parameter_2">This is the value for the second '
    'parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)

_RECIPIENTS_HEADER = "Use the appropriate recipient for each message:\n\n"
_RECIPIENT_SELF = '- "self": private reasoning and tool planning.\n'
_RECIPIENT_COMMENTARY = (
    '- "commentary": user-visible intermediate updates while the assistant will '
    "continue working, including messages sent to the user before or between tool "
    "calls.\n"
)
_RECIPIENT_TOOL = '- "tool" or "[tool name]": the name of the tool to call.\n'
_RECIPIENT_USER = (
    '- "user": messages that end the assistant turn, such as a completed response '
    "or clarification question that waits for the user's reply; do not use for "
    "pre-tool updates or partial responses.\n"
)


def is_muse_spark_template(template: Optional[str]) -> bool:
    if not isinstance(template, str):
        return False
    digest = hashlib.sha256(template.strip("\n").encode("utf-8")).hexdigest()
    return digest in _TEMPLATE_SHA256


def _get(obj: Any, key: str) -> Any:
    # `obj.key` / `obj[key]` in Jinja: a mapping's item, else an attribute;
    # a member of Undefined raises.
    if obj is _UNDEFINED:
        raise ValueError(f"Cannot read `{key}` of an undefined value.")
    if isinstance(obj, Mapping):
        return obj[key] if key in obj else _UNDEFINED
    return getattr(obj, key, _UNDEFINED)


def _call_get(obj: Any, key: str, default: Any = None) -> Any:
    # `obj.get(key)`: the template calls the method, so a value without one fails.
    if not isinstance(obj, Mapping):
        raise ValueError(
            f"Expected a JSON object with `{key}`, got {type(obj).__name__}."
        )
    return obj.get(key, default)


def _string(value: Any) -> str:
    # `value | string` and `~` in Jinja: Undefined renders empty.
    return "" if value is _UNDEFINED else str(value)


def _is_iterable(value: Any) -> bool:
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _is_hashable(value: Any) -> bool:
    # A tuple that holds a list is a Hashable without a hash.
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _esc(value: Any) -> str:
    return (
        _string(value)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
        .replace("<audio>", "< audio>")
    )


def _esc_header(value: Any) -> str:
    return _esc(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value: Any) -> str:
    return (
        _esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _tojson(value: Any) -> str:
    # transformers' tojson filter; Undefined is not serializable there either.
    return json.dumps(value, ensure_ascii=False)


def _render_content(content: Any) -> list[str]:
    # The `render_content` macro; each media token is a string of its own.
    if isinstance(content, str):
        return [_esc(content)]
    # `content is not none` holds for Undefined, which then iterates as empty.
    if content is None or content is _UNDEFINED:
        return []
    parts = []
    for part in content:
        part_type = _call_get(part, "type", "")
        if part_type in _IMAGE_PART_TYPES:
            parts.append("<|patch|>")
        elif part_type in _VIDEO_PART_TYPES:
            parts.append("<|video|>")
        elif part_type in _AUDIO_PART_TYPES:
            parts.append("<|audio|>")
        elif part_type in _TEXT_PART_TYPES:
            parts.append(_esc(_call_get(part, "text", "")))
    return parts


def _render_argument(value: Any) -> str:
    # `v is boolean` is an identity test, so 1 and 0 render as numbers.
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, Mapping) or (
        _is_iterable(value) and not isinstance(value, str)
    ):
        return _esc(_tojson(value))
    return _esc(value)


def _render_tool_call(tool_call: Any) -> str:
    # The `render_atem` macro.
    function = _get(tool_call, "function")
    arguments = _get(function, "arguments")
    if not isinstance(arguments, Mapping):
        raise ValueError(_ARGUMENTS_ERROR)
    parts = [
        '<atem:function_calls>\n<atem:invoke name="',
        _esc_attr(_get(function, "name")),
        '">\n',
    ]
    for key, value in arguments.items():
        parts.append('<atem:parameter name="' + _esc_attr(key) + '">')
        parts.append(_render_argument(value))
        parts.append("</atem:parameter>\n")
    parts.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(parts)


def _function_of(tool: Any) -> Any:
    # `tool.function if tool.function is defined else tool`;
    # a present but null `function` still replaces the tool.
    function = _get(tool, "function")
    return tool if function is _UNDEFINED else function


def _render_tool_defs(tools: Any) -> str:
    parts = [_TOOL_DEFS_HEADER]
    for tool in tools:
        function = _function_of(tool)
        description = _get(function, "description")
        if description is _UNDEFINED or not description:
            description = ""
        parameters = _get(function, "parameters")
        if parameters is _UNDEFINED or not parameters:
            parameters = {}
        parts.append(
            '\n{"name": '
            + _esc(_tojson(_get(function, "name")))
            + ', "description": '
            + _esc(_tojson(description))
            + ', "parameters": '
            + _esc(_tojson(parameters))
            + "}"
        )
    parts.append(_TOOL_DEFS_FOOTER)
    return "".join(parts)


def _render_valid_recipients(tools: Any) -> str:
    recipients = ['"self"', '"commentary"']
    parts = [_RECIPIENTS_HEADER, _RECIPIENT_SELF, _RECIPIENT_COMMENTARY]
    if tools:
        # `tools | first`
        first_name = _get(_function_of(next(iter(tools))), "name")
        recipients.append('"[func_name] (e.g., ' + _esc_header(first_name) + ')"')
        parts.append(_RECIPIENT_TOOL)
    recipients.append('"user"')
    parts.append(_RECIPIENT_USER)
    parts.append("\n# Valid recipients: " + ", ".join(recipients) + ".")
    return "".join(parts)


def _render_instructions(message: Any) -> str:
    return (
        "".join(_render_content(_get(message, "content")))
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
    )


def _render_system(
    instructions: Optional[str],
    tools: Any,
    reasoning_effort: Any,
    cutoff_date: Any,
    current_date: Any,
) -> str:
    parts = [
        "You are a helpful AI assistant.",
        "Knowledge cutoff: " + _string(cutoff_date) + ".",
    ]
    if current_date:
        parts.append("Current date: " + _string(current_date) + ".")
    if instructions:
        parts.append(instructions)
    if tools:
        parts.append(_render_tool_defs(tools).strip())
    if (
        reasoning_effort in _REASONING_STRENGTH
        and "reasoning strength:" not in (instructions or "").lower()
    ):
        parts.append(f"Reasoning strength: {_REASONING_STRENGTH[reasoning_effort]}.")
    parts.append(_render_valid_recipients(tools).strip())
    return "\n\n".join(parts)


def _render_timestamp(message: Any) -> str:
    if not (_call_get(message, "render_timestamp") and _call_get(message, "timestamp")):
        return ""
    timestamp = _get(message, "timestamp")
    if isinstance(timestamp, str):
        return "[" + _esc_header(timestamp) + "] "
    strftime = _get(timestamp, "strftime")
    if strftime is _UNDEFINED:
        return ""
    return "[" + _string(strftime("%a %Y-%m-%d %H:%M %Z")).strip() + "] "


# Names a tool message after the tool call it answers; the template scans
# every tool call for each such message, this indexes them once.
class _ToolCallNames:
    def __init__(self, messages: Any):
        self._messages = messages
        self._by_id: Optional[dict[Any, list[Any]]] = None

    def _tool_calls(self):
        for message in self._messages:
            if _call_get(message, "tool_calls"):
                yield from _get(message, "tool_calls")

    def _matches(self, tool_call_id: Any) -> list[Any]:
        if not _is_hashable(tool_call_id):
            candidates = self._tool_calls()
        else:
            if self._by_id is None:
                by_id: dict[Any, list[Any]] = {}
                for tool_call in self._tool_calls():
                    call_id = _get(tool_call, "id")
                    if call_id is not _UNDEFINED and _is_hashable(call_id):
                        by_id.setdefault(call_id, []).append(tool_call)
                self._by_id = by_id
            candidates = self._by_id.get(tool_call_id, [])
        # The template compares with ==, which a NaN found by identity fails.
        return [tc for tc in candidates if _get(tc, "id") == tool_call_id]

    def name_for(self, tool_call_id: Any) -> Any:
        name = tool_call_id if tool_call_id else ""
        if tool_call_id is not None:
            # As in the template's loop: every equal-id call has its name read,
            # and the last one names the message.
            for tool_call in self._matches(tool_call_id):
                name = _get(_get(tool_call, "function"), "name")
        return name


def _render_tool_message(message: Any, tool_call_names: _ToolCallNames) -> list[str]:
    name = _call_get(message, "name")
    if not name:
        name = tool_call_names.name_for(_call_get(message, "tool_call_id"))
    if name is _UNDEFINED or not name:
        raise ValueError(_TOOL_NAME_ERROR)
    return [
        _START,
        "tool " + _esc_header(name),
        _MESSAGE,
        '<tool_output name="' + _esc_attr(name) + '">\n',
        *_render_content(_get(message, "content")),
        "\n</tool_output>",
        _EOT,
    ]


def _render_assistant_message(message: Any, end_token: str) -> list[str]:
    parts = []
    reasoning = _call_get(message, "reasoning_content") or _call_get(
        message, "reasoning"
    )
    if reasoning:
        parts += [_START, "assistant to=self", _MESSAGE, _esc(reasoning), _EOM]
    body = _render_content(_call_get(message, "content"))
    has_body = any(body)
    tool_calls = _call_get(message, "tool_calls")
    if tool_calls:
        if has_body:
            parts += [_START, "assistant to=commentary", _MESSAGE, *body, _EOM]
        tool_calls = list(_get(message, "tool_calls"))
        for index, tool_call in enumerate(tool_calls):
            name = _get(_get(tool_call, "function"), "name")
            parts += [
                _START,
                "assistant to=" + _esc_header(name),
                _MESSAGE,
                _render_tool_call(tool_call),
                end_token if index == len(tool_calls) - 1 else _EOM,
            ]
    elif has_body or not reasoning:
        recipient = _call_get(message, "recipient") or "user"
        if recipient == "user":
            end_turn = True
        elif recipient in ("self", "commentary"):
            end_turn = False
        elif _call_get(message, "end_turn") is not None:
            end_turn = _call_get(message, "end_turn")
        else:
            end_turn = False
        parts += [
            _START,
            "assistant to=" + _esc_header(recipient),
            _MESSAGE,
            *body,
            _EOT if end_turn else _EOM,
        ]
    return parts


def _render_message(
    message: Any, next_message: Any, tool_call_names: _ToolCallNames
) -> list[str]:
    role = _get(message, "role")
    if role in _SYSTEM_ROLES:
        return [
            _START,
            role,
            _MESSAGE,
            *_render_content(_get(message, "content")),
            _EOT,
        ]
    if role == "user":
        return [
            _START,
            "user",
            _MESSAGE,
            _render_timestamp(message),
            *_render_content(_get(message, "content")),
            _EOT,
        ]
    if role == "tool":
        return _render_tool_message(message, tool_call_names=tool_call_names)
    if role == "assistant":
        # The next message's role is only read when there is a next message.
        same_role = next_message is not None and _get(next_message, "role") == role
        return _render_assistant_message(message, end_token=_EOM if same_role else _EOT)
    return []


def render_muse_spark_segments(
    messages: list[Any],
    tools: Optional[list[Any]] = None,
    add_generation_prompt: bool = False,
    reasoning_effort: Any = _UNDEFINED,
    cutoff_date: Any = _UNDEFINED,
    current_date: Any = _UNDEFINED,
    bos_token: Any = _UNDEFINED,
    **_: Any,
) -> list[str]:
    # `x | default(v)` replaces Undefined only, so an explicit None stays None.
    if reasoning_effort is _UNDEFINED:
        reasoning_effort = "medium"
    if cutoff_date is _UNDEFINED:
        cutoff_date = _DEFAULT_CUTOFF_DATE
    if current_date is _UNDEFINED:
        # transformers' strftime_now('%Y-%m-%d')
        current_date = datetime.now().strftime("%Y-%m-%d")

    instructions = None
    rest = messages
    if messages and _get(messages[0], "role") in _SYSTEM_ROLES:
        instructions = _render_instructions(messages[0])
        rest = messages[1:]

    parts = [
        _string(bos_token),
        _START,
        "system",
        _MESSAGE,
        _render_system(
            instructions=instructions,
            tools=tools,
            reasoning_effort=reasoning_effort,
            cutoff_date=cutoff_date,
            current_date=current_date,
        ),
        _EOT,
    ]
    tool_call_names = _ToolCallNames(messages)
    for index, message in enumerate(rest):
        next_message = rest[index + 1] if index + 1 < len(rest) else None
        parts += _render_message(
            message, next_message=next_message, tool_call_names=tool_call_names
        )
    if add_generation_prompt:
        parts += [_START, "assistant"]
    return parts
