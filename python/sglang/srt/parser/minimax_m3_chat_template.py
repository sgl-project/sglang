"""Python version of the MiniMax-M3.1 chat template.

Only M3.1's template is here: MiniMax-M3 ships a different one, which still
renders through Jinja.

The output is byte-identical to the checkpoint's ``chat_template.jinja``. Where
the template fails on malformed input, the renderer fails at the same point,
raising ``ValueError`` for Jinja's ``UndefinedError`` and ``raise_exception``
and the very ``TypeError`` Jinja would raise, so the serving layer answers both
with 400 as it does for the Jinja template. Jinja semantics that are easy to
get wrong when reading the template source are called out inline;
``_UNDEFINED`` stands for Jinja's ``Undefined``.

Two differences: a template variable named like a Jinja global the template
calls (``namespace``, ``raise_exception``) is ignored here, where it breaks
the Jinja render; and tool-call arguments nested deeper than the template's
recursive macro can follow render here, where the Jinja render fails with
``RecursionError``.

Control tokens are returned as strings of their own: the points where the
prompt may be cut to be encoded one segment at a time. An assistant message's
content is the exception, since the template handles it as one string. The
checkpoint's tokenizer cuts at the think and tool-call tags only, as its
tokens in square brackets can overlap the text around them; every assistant
turn starts with a think tag, so a request still reuses the tokens of the
turns before it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Optional

# Its class is named as Jinja's is, since a JSON error quotes that name;
# a tool without a `function` then fails with Jinja's very message.
_UNDEFINED = type("Undefined", (), {})()

# sha256 of the reproduced chat_template.jinja, outer newlines stripped;
# MiniMaxAI/MiniMax-M3.1-Flash at 262ae683.
_TEMPLATE_SHA256 = frozenset(
    {"18d01c09d6bf794245a41e92d27c63b7fbeb3dd3f579f9207567a86203dd1277"}
)

_BOD = "]~!b["
_BOS = "]~b]"
_EOS = "[e~["
_NS = "]<]minimax[>["
_TOOL_CALL_BEGIN = "<tool_call>"
_TOOL_CALL_END = "</tool_call>"
_THINK_BEGIN = "<mm:think>"
_THINK_END = "</mm:think>"
_IMAGE = "]<]image[>["
_VIDEO = "]<]video[>["

# A tuple rather than a set: Jinja's `in` compares with ==,
# so an unhashable role must not raise here.
_DEVELOPER_ROLES = ("system", "developer")

_DEFAULT_SYSTEM = (
    "Your model version is MiniMax-M3.1, developed by MiniMax. Knowledge cutoff: "
    "January 2026. Founded in early 2022, MiniMax is a global AI foundation model "
    "company committed to advancing the frontiers of AI towards AGI."
)
_DEFAULT_MODEL_IDENTITY = "You are a helpful assistant."

_THINKING_INSTRUCTIONS = (
    "\n\n<thinking_instructions>\n"
    "You have a thinking capability that allows you to reason step by step "
    "before responding. When thinking is enabled, wrap your reasoning in ",
    _THINK_BEGIN,
    _THINK_END,
    " tags before your response. When thinking is disabled, begin your response "
    "directly after the ",
    _THINK_END,
    " prefix. When thinking is adaptive, decide on your own whether to think for "
    "the current turn.\n"
    "Current thinking mode: adaptive. You are encouraged to think for complex "
    "decision-making, multi-step reasoning, or when analyzing function/tool "
    "results.\n"
    "</thinking_instructions>\n\n"
    "<model_id>8bb8149fe</model_id>",
)

_TOOLS_HEADER = (
    "\n\n# Tools\n"
    "You may call one or more tools to assist with the user query.\n"
    "Here are the tools available in JSONSchema format:\n\n"
    "<tools>\n"
)
_TOOLS_FOOTER = (
    "</tools>\n\nTo call tools, wrap all invocations in a single ",
    _NS,
    _TOOL_CALL_BEGIN,
    _NS,
    _TOOL_CALL_END,
    " block. Parameter values containing nested objects or arrays are recursively "
    "expanded into XML elements. Example:\n\n",
    _NS,
    _TOOL_CALL_BEGIN,
    "\n",
    _NS,
    '<invoke name="tool-name-1">',
    _NS,
    "<param-1>value-1",
    _NS,
    "</param-1>",
    _NS,
    "<param-2>",
    _NS,
    "<item>",
    _NS,
    "<key-a>val-a",
    _NS,
    "</key-a>",
    _NS,
    "<key-b>val-b",
    _NS,
    "</key-b>",
    _NS,
    "</item>",
    _NS,
    "</param-2>",
    _NS,
    "</invoke>\n",
    _NS,
    '<invoke name="tool-name-2">',
    _NS,
    "<param-1>value-1",
    _NS,
    "</param-1>",
    _NS,
    "</invoke>\n",
    _NS,
    _TOOL_CALL_END,
)

_TOOL_CALL_NAME_ERROR = "A tool call has no `name`."
_TOOL_MESSAGE_ERROR = (
    "Message has tool role, but there was no previous assistant message with a "
    "tool call!"
)


def is_minimax_m31_template(template: Optional[str]) -> bool:
    if not isinstance(template, str):
        return False
    digest = hashlib.sha256(template.strip("\n").encode("utf-8")).hexdigest()
    return digest in _TEMPLATE_SHA256


def _get(obj: Any, key: str) -> Any:
    # Jinja's `obj.key` is the attribute, else the item;
    # no key read here is a mapping's attribute, and Undefined's members raise.
    if obj is _UNDEFINED:
        raise ValueError(f"Cannot read `{key}` of an undefined value.")
    if isinstance(obj, Mapping):
        return obj[key] if key in obj else _UNDEFINED
    return getattr(obj, key, _UNDEFINED)


def _last(value: Any) -> Any:
    # `value[-1]` in Jinja: Undefined when there is no item -1.
    try:
        return value[-1]
    except (TypeError, LookupError):
        return _UNDEFINED


def _truthy(value: Any) -> bool:
    # `{% if value %}` in Jinja: Undefined is false.
    return value is not _UNDEFINED and bool(value)


def _string(value: Any) -> str:
    # `{{ value }}` in Jinja: Undefined renders empty, None renders "None".
    return "" if value is _UNDEFINED else str(value)


def _is_iterable(value: Any) -> bool:
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _tojson(value: Any) -> str:
    # transformers' tojson filter; Undefined is not serializable there either.
    return json.dumps(value, ensure_ascii=False)


def _visible_text(content: Any) -> list[str]:
    # The `visible_text` macro; each media token is a string of its own.
    if isinstance(content, str):
        return [content]
    # Undefined iterates as empty; None has a branch of its own.
    if content is None or content is _UNDEFINED:
        return []
    if isinstance(content, Mapping) or not _is_iterable(content):
        return [str(content)]
    parts = []
    for item in content:
        if isinstance(item, Mapping):
            item_type = _get(item, "type")
            if item_type == "text":
                parts.append(_string(_get(item, "text")))
            elif item_type == "image":
                parts.append(_IMAGE)
            elif item_type == "video":
                parts.append(_VIDEO)
        elif isinstance(item, str):
            parts.append(item)
    return parts


def _render_xml(value: Any) -> list[str]:
    # The `to_xml` macro; each namespace token is a string of its own.
    if isinstance(value, Mapping):
        parts = []
        for key, item in value.items():
            if item is not None:
                parts += (_NS, "<" + str(key) + ">")
                parts += _render_xml(item)
                parts += (_NS, "</" + str(key) + ">")
        return parts
    if _is_iterable(value) and not isinstance(value, str):
        parts = []
        for item in value:
            parts += (_NS, "<item>")
            parts += _render_xml(item)
            parts += (_NS, "</item>")
        return parts
    if value is None:
        return []
    if value is True or value is False:
        return [_tojson(value)]
    return [str(value)]


def _called_function(tool_call: Any) -> Any:
    # `{% if tool_call.function %}`: an empty `function` leaves the call itself.
    function = _get(tool_call, "function")
    return function if _truthy(function) else tool_call


def _render_tool_call(tool_call: Any) -> list[str]:
    tool_call = _called_function(tool_call)
    name = _get(tool_call, "name")
    if name is _UNDEFINED:
        raise ValueError(_TOOL_CALL_NAME_ERROR)
    # The template joins these with Python's +; do not coerce them,
    # a non-string name or key raises the very same TypeError.
    parts = [_NS, '<invoke name="' + name + '">']
    # The template calls `arguments.items()`, which only a mapping has.
    arguments = _get(tool_call, "arguments")
    if not isinstance(arguments, Mapping):
        # A missing `arguments` is reported as None, not as the Undefined stand-in.
        got = None if arguments is _UNDEFINED else arguments
        raise ValueError(
            f"tool_call `arguments` must be a JSON object, got {type(got).__name__}."
        )
    for key, value in arguments.items():
        if value is not None:
            parts += (_NS, "<" + key + ">")
            parts += _render_xml(value)
            parts += (_NS, "</" + key + ">")
    parts += (_NS, "</invoke>\n")
    return parts


def _render_tools(tools: Any) -> list[str]:
    parts = [_TOOLS_HEADER]
    for tool in tools:
        parts.append("<tool>" + _tojson(_get(tool, "function")) + "</tool>\n")
    parts += _TOOLS_FOOTER
    return parts


def _render_system_message(
    system_message: Any, reasoning_effort: Any, effort: Any
) -> list[str]:
    # The `build_system_message` macro.
    content = _get(system_message, "content") if system_message else _UNDEFINED
    if _truthy(content):
        parts = _visible_text(content)
        # `'\n' ~ 'Current date: ' + date` joins the literals first,
        # then adds with Python's +: a non-string date raises TypeError.
        current_date = _get(system_message, "current_date")
        if _truthy(current_date):
            parts.append("\nCurrent date: " + current_date)
        current_location = _get(system_message, "current_location")
        if _truthy(current_location):
            parts.append("\nCurrent location: " + current_location)
    else:
        parts = [_DEFAULT_SYSTEM]
    parts += _THINKING_INSTRUCTIONS
    if reasoning_effort is not _UNDEFINED and reasoning_effort is not None:
        parts.append("\n\n<effort>" + str(reasoning_effort) + "</effort>")
    elif effort is not _UNDEFINED and effort is not None:
        parts.append("\n\n<effort>" + str(effort) + "</effort>")
    return parts


def _render_developer_message(developer_message: Any, model_identity: Any) -> list[str]:
    # The `build_developer_message` macro.
    content = _get(developer_message, "content") if developer_message else _UNDEFINED
    if _truthy(content):
        return _visible_text(content)
    # `model_identity is not defined` leaves an explicit None to print as "None".
    if model_identity is _UNDEFINED:
        return [_DEFAULT_MODEL_IDENTITY]
    return [str(model_identity)]


def _render_assistant_message(message: Any) -> tuple[list[str], Any]:
    # Returns the turn and the name of its last tool call, None without one.
    content = "".join(_visible_text(_get(message, "content")))
    reasoning = _get(message, "reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = ""
        if _THINK_END in content:
            before_end = content.split(_THINK_END)[0].strip("\n")
            reasoning = before_end.split(_THINK_BEGIN)[-1].strip("\n")
            content = content.split(_THINK_END)[-1].strip("\n")

    parts = [_BOS, "ai\n"]
    if reasoning:
        parts += (_THINK_BEGIN, reasoning, _THINK_END)
    else:
        parts.append(_THINK_END)
    if content:
        parts.append(content)

    last_tool_call_name = None
    tool_calls = _get(message, "tool_calls")
    if _truthy(tool_calls):
        parts += (_NS, _TOOL_CALL_BEGIN, "\n")
        for tool_call in tool_calls:
            parts += _render_tool_call(tool_call)
        parts += (_NS, _TOOL_CALL_END)
        # The template reads the last call again, by index.
        last_tool_call_name = _get(_called_function(_last(tool_calls)), "name")
    parts += (_EOS, "\n")
    return parts, last_tool_call_name


def _render_tool_response(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    # Undefined iterates as empty; None is not iterable and raises TypeError.
    if content is _UNDEFINED:
        return []
    parts = []
    for item in content:
        item_type = _get(item, "type")
        if isinstance(item, Mapping) and item_type == "image":
            parts.append(_IMAGE)
        elif isinstance(item, Mapping) and item_type == "video":
            parts.append(_VIDEO)
        elif _get(item, "output") is not _UNDEFINED:
            parts.append(str(_get(item, "output")))
        elif item_type == "text" and _get(item, "text") is not _UNDEFINED:
            parts.append(str(_get(item, "text")))
        else:
            # A part the template does not know prints as the Python object.
            parts.append(str(item))
    return parts


def render_minimax_m31_segments(
    messages: list[Any],
    tools: Optional[list[Any]] = None,
    add_generation_prompt: bool = False,
    reasoning_effort: Any = _UNDEFINED,
    effort: Any = _UNDEFINED,
    model_identity: Any = _UNDEFINED,
    **_: Any,
) -> list[str]:
    # A leading root message is the system prompt;
    # a system or developer message after it, or leading, is the developer prompt.
    system_message = None
    developer_message = None
    rest = messages
    if messages and _get(messages[0], "role") == "root":
        system_message = messages[0]
        rest = messages[1:]
        if rest and _get(rest[0], "role") in _DEVELOPER_ROLES:
            developer_message = rest[0]
            rest = rest[1:]
    elif messages and _get(messages[0], "role") in _DEVELOPER_ROLES:
        developer_message = messages[0]
        rest = messages[1:]

    parts = [_BOD, _BOS, "system\n"]
    parts += _render_system_message(
        system_message=system_message, reasoning_effort=reasoning_effort, effort=effort
    )
    parts += (_EOS, "\n", _BOS, "developer\n")
    parts += _render_developer_message(
        developer_message=developer_message, model_identity=model_identity
    )
    if tools:
        parts += _render_tools(tools)
    parts += (_EOS, "\n")

    # Only an assistant message changes it,
    # so a tool message may answer a call that other messages follow.
    last_tool_call_name = None
    for index, message in enumerate(rest):
        role = _get(message, "role")
        if role == "assistant":
            turn, last_tool_call_name = _render_assistant_message(message)
            parts += turn
        elif role == "tool":
            if last_tool_call_name is None:
                raise ValueError(_TOOL_MESSAGE_ERROR)
            # Consecutive tool messages share one turn.
            if index == 0 or _get(rest[index - 1], "role") != "tool":
                parts += (_BOS, "tool")
            parts.append("\n<response>")
            parts += _render_tool_response(_get(message, "content"))
            parts.append("</response>")
            if index == len(rest) - 1 or _get(rest[index + 1], "role") != "tool":
                parts += (_EOS, "\n")
        elif role in _DEVELOPER_ROLES:
            parts += (_BOS, "developer\n")
            parts += _render_developer_message(
                developer_message=message, model_identity=model_identity
            )
            parts += (_EOS, "\n")
        elif role == "user":
            parts += (_BOS, "user\n")
            parts += _visible_text(_get(message, "content"))
            parts += (_EOS, "\n")
    if add_generation_prompt:
        parts += (_BOS, "ai\n")
    return parts
