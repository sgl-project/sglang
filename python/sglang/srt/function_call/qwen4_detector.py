import json
import logging
import re
from functools import lru_cache
from typing import Any, Collection, Literal, NamedTuple, Optional, Tuple, Union

from jsonschema import Draft202012Validator
from referencing import Registry
from xgrammar import Grammar, StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    Format,
    JSONSchemaFormat,
    OrFormat,
    RegexFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TriggeredTagsFormat,
)

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    ToolCallParseError,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import _parse_finite_float, get_schema_properties

try:
    _regex = re._parser
except AttributeError:  # Python < 3.11
    import sre_parse as _regex

logger = logging.getLogger(__name__)

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

# The call grammar is the one the Qwen4 checkpoint ships in encoding_qwen4.py /
# qwen4_detector.py: markers count only on their own line, so the same markers
# inside a parameter value stay part of the value. It is read by a scanner
# rather than the checkpoint's regex, which backtracks cubically on repeated
# unclosed function lines.
_FUNCTION_HEADERS = ("\n<function=", "\r\n<function=")
_FUNCTION_CLOSE = "</function>"
_MAX_HEADER_LEN = max(len(header) for header in _FUNCTION_HEADERS)
_CALL_END_RE = re.compile(
    rf"{re.escape(_FUNCTION_CLOSE)}\r?\n{re.escape(TOOL_CALL_CLOSE)}"
)
_PARAMETER_OPEN = "<parameter="
_PARAMETER_CLOSE = "</parameter>"
# Lines that end a parameter or a call: a chunk may end inside one of them,
# and those trailing bytes are held back until the line is complete.
_CALL_MARKERS = (
    _PARAMETER_CLOSE,
    f"{_FUNCTION_CLOSE}\n{TOOL_CALL_CLOSE}",
    f"{_FUNCTION_CLOSE}\r\n{TOOL_CALL_CLOSE}",
)
_MAX_MARKER_LEN = max(len(marker) for marker in _CALL_MARKERS)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
# Where a parameter schema's reference to the whole parameters schema ("#")
# points once the parameter is constrained on its own.
_ROOT_SCHEMA_DEF = "__qwen4_parameters__"
# Order-free matching of required parameters repeats the optional ones once
# per gap of every order; past this many repeats the schema's order is used.
_ORDER_FREE_BUDGET = 512
# Longest string length bound written as a regex repetition.
_MAX_PATTERN_LENGTH = 256
# The most characters a pattern with an unbounded repetition may count before
# it is left to validation (see ``_whole_text_pattern``).
_MAX_COUNTED_WIDTH = 32

_STRING_ONLY = frozenset({"string"})
_JSON_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "object", "array", "null"}
)
_REJECTED = object()


class _Block(NamedTuple):
    """A ``<tool_call>`` block; ``body`` is None when the output ends inside it."""

    name_line: str
    body: Optional[str]


class _BlockProgress(NamedTuple):
    """The settled portion of a call that has not reached its closing tag."""

    name_line: str
    body: str


def _resolve_local_ref(ref: Any, root_schema: Optional[dict]) -> Any:
    """The schema a local ``$ref`` (``#``, ``#/$defs/X``, ``#/definitions/X``)
    points to; None for any other reference."""
    if not isinstance(ref, str) or root_schema is None:
        return None
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        return None
    target: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(target, dict):
            return None
        target = target.get(part.replace("~1", "/").replace("~0", "~"))
    return target


def _named_types(declared: Union[str, list]) -> Optional[frozenset[str]]:
    names = {
        str(name).lower()
        for name in ([declared] if isinstance(declared, str) else declared)
    }
    if not names <= _JSON_TYPES:
        # Not JSON Schema type names; nothing to check a value against.
        return None
    if "number" in names:
        names.add("integer")
    return frozenset(names)


def _value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, dict) else "array"


def _value_types(values: list) -> frozenset[str]:
    """The types of the values an ``enum`` or ``const`` lists."""
    types = {_value_type(value) for value in values}
    if "number" in types:
        types.add("integer")
    return frozenset(types)


def _schema_types(
    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
) -> Optional[frozenset[str]]:
    """JSON types a parameter schema admits; None when it does not constrain
    the type. Every keyword of the schema narrows the result, so a ``$ref`` is
    read together with its siblings and ``allOf`` is the intersection of its
    branches. A reference that cannot be resolved constrains nothing."""
    if not isinstance(schema, dict):
        return None
    constraints: list[Optional[frozenset[str]]] = []
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in open_refs:
        constraints.append(
            _schema_types(
                _resolve_local_ref(ref, root_schema), root_schema, open_refs | {ref}
            )
        )
    declared = schema.get("type")
    if isinstance(declared, str) or (isinstance(declared, list) and declared):
        constraints.append(_named_types(declared))
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list) and branches:
            admitted = [
                _schema_types(branch, root_schema, open_refs) for branch in branches
            ]
            if None not in admitted:
                constraints.append(frozenset().union(*admitted))
    branches = schema.get("allOf")
    if isinstance(branches, list):
        constraints.extend(
            _schema_types(branch, root_schema, open_refs) for branch in branches
        )
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        constraints.append(_value_types(schema["enum"]))
    if "const" in schema:
        constraints.append(_value_types([schema["const"]]))
    constraints = [types for types in constraints if types is not None]
    if constraints:
        return frozenset.intersection(*constraints)
    if "properties" in schema:
        return frozenset({"object"})
    if "items" in schema:
        return frozenset({"array"})
    return None


def _admitted_value(value: Any, types: frozenset[str]) -> Any:
    """``value`` as the type set admits it, or ``_REJECTED``."""
    kind = _value_type(value)
    if kind == "number":
        if "number" in types:
            return value
        return int(value) if "integer" in types and value.is_integer() else _REJECTED
    return value if kind in types else _REJECTED


def _is_valid(value: Any, schema: dict, root_schema: Optional[dict]) -> bool:
    try:
        return (
            Draft202012Validator(
                root_schema if root_schema is not None else schema,
                registry=Registry(),
            )
            .evolve(schema=schema)
            .is_valid(value)
        )
    except Exception:
        # The schema itself cannot be evaluated (such as an unresolvable
        # reference); the type check already admitted the value.
        return True


def _decode_python_literal(
    raw: str, types: frozenset[str], schema: dict, root_schema: Optional[dict]
) -> Any:
    """Fallback for Python-cased boolean/None literals (``True``, ``False``,
    ``None``, and case-insensitive booleans such as ``TRUE``/``FALSE``) when
    ``json.loads`` fails on a typed parameter."""
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered in ("true", "false") and "boolean" in types:
        candidate: Any = lowered == "true"
    elif stripped == "None" and "null" in types:
        candidate = None
    else:
        return raw
    if "string" in types:
        # Keep raw as a string whenever the schema admits it; only coerce when
        # only the Python literal is valid (e.g. enum: [true, "yes"] or [null, "a"]).
        if _is_valid(raw, schema, root_schema) or not _is_valid(
            candidate, schema, root_schema
        ):
            return raw
        return candidate
    return candidate if _is_valid(candidate, schema, root_schema) else raw


def _decode_value(raw: str, schema: Any, root_schema: Optional[dict]) -> Any:
    """Decode one parameter value: JSON first, kept as the raw string whenever
    the JSON value is not one the schema admits.

    The checkpoint writes a string and the JSON text of the same characters
    identically, so a schema that admits a string next to other types is
    ambiguous. A number, boolean, object or array that validates against the
    schema is taken as that value, whichever order the schema lists its types
    in; ``null`` and a quoted string stay the raw string, as the checkpoint
    reads them, while the schema admits that string.

    When ``json.loads`` fails on a typed parameter, Python-cased booleans
    (case-insensitive ``true``/``false``, e.g. ``True``/``False``/``TRUE``)
    and ``None`` are decoded when the schema admits ``boolean`` or ``null``
    respectively and the decoded value validates against the schema (including
    ``const``/``enum``). Parameters typed as ``string`` only, untyped
    parameters, and string unions that admit the raw text (such as
    ``["string", "boolean"]`` or ``["string", "null"]``) keep the raw string.
    """
    types = _schema_types(schema, root_schema)
    if types == _STRING_ONLY:
        return raw
    try:
        # A non-finite number would serialize to NaN/Infinity, which is not JSON.
        value = json.loads(
            raw, parse_constant=_parse_finite_float, parse_float=_parse_finite_float
        )
    except (ValueError, RecursionError):
        if types is None:
            return raw
        return _decode_python_literal(raw, types, schema, root_schema)
    if types is None:
        return value
    if "string" in types:
        if value is None or isinstance(value, str):
            # The text itself, unless only the JSON value is one the schema
            # admits (an enum that lists null but not "null").
            if _is_valid(raw, schema, root_schema) or not _is_valid(
                value, schema, root_schema
            ):
                return raw
            return value
        value = _admitted_value(value, types)
        if value is _REJECTED or not _is_valid(value, schema, root_schema):
            return raw
        return value
    if value is None:
        return None if "null" in types else raw
    value = _admitted_value(value, types)
    return raw if value is _REJECTED else value


def _function(name: str, tools: Optional[list[Tool]]) -> Optional[Any]:
    for tool in tools or []:
        if tool.type == "function" and tool.function.name == name:
            return tool.function
    return None


def _parameter_key(line: str) -> Optional[str]:
    if line.startswith(_PARAMETER_OPEN) and line.endswith(">"):
        return line[len(_PARAMETER_OPEN) : -1]
    return None


def _malformed(reason: str) -> ToolCallParseError:
    # The message reaches the client, so it never quotes the model's output.
    return ToolCallParseError(
        f"Malformed Qwen4 tool call: {reason}", error_type="malformed_tool_call"
    )


class _Parameters(NamedTuple):
    values: dict[str, str]
    repaired: bool
    # Parameters the body never opens, though a line inside another value
    # would open them: the body also reads as that parameter starting there.
    embedded: set[str]


def _parse_parameters(
    body: str, declared: Collection[str], *, repair: bool, split: bool = False
) -> _Parameters:
    """Read every line of a function body into ``{key: raw value}``.

    Without ``repair`` this is the checkpoint's format: each parameter ends at
    its first ``</parameter>`` line and only blank lines are outside one. With
    ``repair``, a parameter whose closing line is missing or misspelled is
    closed where the body can only continue outside it: at the end of the
    body and, with ``split``, at the opening line of a parameter in
    ``declared`` not read yet. Anything else raises ToolCallParseError;
    nothing is skipped. A parameter written more than once keeps its first
    value, so later text cannot change an argument already streamed.
    """
    lines = body.split("\n")
    if lines[-1] == "":
        # The newline before </function>.
        lines.pop()

    def ends_parameter(index: int) -> bool:
        """Whether the lines from ``index`` on are outside a parameter."""
        while index < len(lines) and not lines[index].strip():
            index += 1
        return index == len(lines) or _parameter_key(lines[index]) is not None

    values: dict[str, str] = {}
    repaired = False
    embedded: set[str] = set()
    key: Optional[str] = None
    value_lines: list[str] = []

    def close_unterminated() -> None:
        if not repair:
            raise _malformed(f"a parameter has no {_PARAMETER_CLOSE} line")
        if not value_lines:
            raise _malformed("a parameter has no value and no closing line")
        if value_lines[-1].startswith("</"):
            raise _malformed(
                f"a parameter ends with a closing line other than {_PARAMETER_CLOSE}"
            )
        values.setdefault(key, "\n".join(value_lines))

    for index, line in enumerate(lines):
        if key is None:
            key = _parameter_key(line)
            if key is not None:
                value_lines = []
            elif line.strip():
                raise _malformed("text outside a parameter")
            continue
        if line == _PARAMETER_CLOSE:
            values.setdefault(key, "\n".join(value_lines))
            key = None
            continue
        if (
            repair
            and line.startswith(_PARAMETER_CLOSE[:-1])
            and ends_parameter(index + 1)
        ):
            # A misspelled closing line such as </parameter1>.
            if not value_lines:
                raise _malformed("a parameter has no value")
            values.setdefault(key, "\n".join(value_lines))
            repaired = True
            key = None
            continue
        next_key = _parameter_key(line)
        if (
            next_key is not None
            and next_key != key
            and next_key in declared
            and next_key not in values
        ):
            if split:
                close_unterminated()
                repaired = True
                key, value_lines = next_key, []
                continue
            embedded.add(next_key)
        value_lines.append(line)
    if key is not None:
        close_unterminated()
        repaired = True
    return _Parameters(values, repaired, embedded - set(values))


def _read_arguments(
    body: str, root_schema: Optional[dict]
) -> tuple[dict[str, Any], bool]:
    """The arguments of a function body, and whether reading them took a repair.

    A body in the checkpoint's format is read as the checkpoint reads it. The
    one exception is a required parameter the body never opens while a line
    inside another value would open it: its predecessor was not closed, so the
    body is read with that parameter starting there, if that reading
    satisfies the function's schema. No other schema violation is a reason to
    read a closed value differently.
    """
    if not body or body.isspace():
        return {}, False
    properties = get_schema_properties(root_schema)
    additional = (root_schema or {}).get("additionalProperties")

    def read(declared: Collection[str], **mode: bool) -> tuple[dict, _Parameters]:
        parameters = _parse_parameters(body, declared, **mode)
        arguments = {
            key: _decode_value(
                value,
                # An undeclared parameter is an additional property.
                properties[key] if key in properties else additional,
                root_schema,
            )
            for key, value in parameters.values.items()
        }
        return arguments, parameters

    reading = None
    error: Optional[ToolCallParseError] = None
    for repair in (False, True):
        try:
            reading = read(properties, repair=repair)
            break
        except ToolCallParseError as exc:
            error = exc
    if reading is None:
        # No reading without cutting a value at another parameter's opening.
        try:
            arguments, parameters = read(properties, repair=True, split=True)
        except ToolCallParseError:
            raise error
        return arguments, parameters.repaired
    arguments, parameters = reading
    unopened = parameters.embedded & _required_keys(root_schema, root_schema)
    if unopened:
        try:
            split = read(unopened, repair=True, split=True)
        except ToolCallParseError:
            split = None
        if split is not None and _is_valid(split[0], root_schema, root_schema):
            return split[0], split[1].repaired
    return arguments, parameters.repaired


class _ArgumentStreamer:
    """Streams a call's arguments as a JSON prefix while its text arrives.

    The body of a call arrives in pieces of any size, split anywhere. Each
    piece is read once: a line is read as far as it has arrived, a string value
    is escaped as its characters arrive, a value of another type waits for its
    closing line, and the closing brace waits for the call to end. Whatever
    cannot be emitted with certainty stops the stream; the call is decoded as a
    whole when it closes, so every emitted prefix only has to be a prefix of
    that JSON.

    A value is streamed open only when its schema admits nothing but a string:
    a union such as ``["string", "integer"]`` may decode ``12`` as an integer,
    so the text of such a value is not known to be the value.
    """

    def __init__(self, name: str, tools: Optional[list[Tool]]):
        function = _function(name, tools)
        self._root_schema = (
            function.parameters
            if function is not None and isinstance(function.parameters, dict)
            else None
        )
        self._properties = get_schema_properties(self._root_schema)
        self._additional = (self._root_schema or {}).get("additionalProperties")
        self._declared = frozenset(self._properties)
        # Encoded arguments JSON pieces not taken yet, and whether a parameter
        # entry was started, so the next one is preceded by a comma.
        self._new: list[str] = []
        self._has_entry = False
        # The parameter being read, its complete value lines, and whether its
        # value may be streamed before the closing line.
        self._key: Optional[str] = None
        self._lines: list[str] = []
        self._streamable = False
        # The key of the open value, once part of it is streamed, and how many
        # of its line separators are in the stream.
        self._open_key: Optional[str] = None
        self._separators = 0
        # The line no newline has ended yet, in the pieces it arrived in;
        # whether it is known to be value text, and how much is streamed.
        self._line_parts: list[str] = []
        self._line_held = ""
        self._line_is_value = False
        self._line_sent = 0
        self._seen: set[str] = set()
        self._stopped = False

    def feed(self, text: str) -> None:
        """Read the next piece of the call's body."""
        if self._stopped or not text:
            return
        start = 0
        while True:
            newline = text.find("\n", start)
            if newline < 0:
                tail = text[start:]
                if tail:
                    at_line_start = not self._line_parts
                    self._line_parts.append(tail)
                else:
                    at_line_start = False
                self._stream_partial_line(tail, at_line_start)
                return
            line = text[start:newline]
            if self._line_parts:
                line = "".join(self._line_parts) + line
            self._line_parts = []
            self._line_held = ""
            if line.endswith("\r"):
                line = line[:-1]
            self._accept(line)
            if self._stopped:
                self._line_parts = []
                self._line_held = ""
                return
            start = newline + 1

    @property
    def started(self) -> bool:
        """Whether some of the arguments JSON has been produced."""
        return self._open_key is not None or bool(self._seen)

    def take(self) -> str:
        """The arguments JSON text not sent yet."""
        text = "".join(self._new)
        self._new = []
        return text

    def _accept(self, line: str) -> None:
        """Read one complete line, without its newline."""
        if self._key is None:
            key = _parameter_key(line)
            if key is not None:
                if key in self._seen:
                    # Written again: the first value is the one kept.
                    self._stopped = True
                    return
                self._key = key
                self._lines = []
                self._line_is_value = False
                self._line_sent = 0
                schema = self._properties.get(key, self._additional)
                self._streamable = (
                    _schema_types(schema, self._root_schema) == _STRING_ONLY
                )
                return
            if line.strip():
                self._stopped = True
            return
        if self._line_is_value:
            # The line started with a character no marker starts with.
            self._finish_value_line(line)
            return
        if line == _PARAMETER_CLOSE:
            self._close_value()
            return
        if line.startswith("</"):
            # A closing line that another reading may let close this value.
            self._stopped = True
            return
        key = _parameter_key(line)
        if (
            key is not None
            and key != self._key
            and key in self._declared
            and key not in self._seen
        ):
            # Here another parameter may start, or this value may continue.
            self._stopped = True
            return
        if line:
            self._start_value_line()
            # The line is complete: emit it and close the partial-line state.
            self._finish_value_line(line)
        else:
            self._lines.append(line)

    def _stream_partial_line(self, tail: str, at_line_start: bool) -> None:
        """Stream the part of the last line that can no longer change."""
        if self._stopped or self._key is None or not self._streamable:
            return
        segment = self._line_held + tail
        # A trailing carriage return may be the first half of a CRLF.
        end = len(segment) - 1 if segment.endswith("\r") else len(segment)
        if self._line_is_value:
            self._emit(segment[:end])
            self._line_sent += end
            self._line_held = segment[end:]
            return
        if not at_line_start or not segment or segment[0] == "<":
            return
        # A line that does not start with '<' is value text under every reading.
        self._start_value_line()
        self._emit(segment[:end])
        self._line_sent = end
        self._line_held = segment[end:]

    def _start_value_line(self) -> None:
        """Open the value entry and its separators, so a line can stream."""
        if not self._streamable or self._line_is_value:
            return
        if self._open_key is None:
            self._new.append(
                ("{" if not self._has_entry else ", ")
                + json.dumps(self._key, ensure_ascii=False)
                + ': "'
            )
            self._open_key = self._key
            self._has_entry = True
        missing = len(self._lines) - self._separators
        if missing:
            # Blank lines are read normally, and reach the stream only once a
            # line follows them, or the value closes. The newline joining two
            # value lines is written as the two characters JSON escapes it to.
            self._new.append("\\n" * missing)
            self._separators = len(self._lines)
        self._line_is_value = True

    def _finish_value_line(self, line: str) -> None:
        self._emit(line[self._line_sent :])
        self._lines.append(line)
        self._line_is_value = False
        self._line_sent = 0

    def _emit(self, text: str) -> None:
        if text and self._line_is_value:
            self._new.append(json.dumps(text, ensure_ascii=False)[1:-1])

    def _close_value(self) -> None:
        key = self._key
        value = _decode_value(
            "\n".join(self._lines),
            self._properties.get(key, self._additional),
            self._root_schema,
        )
        if self._open_key is not None:
            missing = len(self._lines) - 1 - self._separators
            if missing > 0:
                self._new.append("\\n" * missing)
            self._new.append('"')
        else:
            self._new.append(
                ("{" if not self._has_entry else ", ")
                + json.dumps(key, ensure_ascii=False)
                + ": "
                + json.dumps(value, ensure_ascii=False)
            )
            self._has_entry = True
        self._seen.add(key)
        self._key = None
        self._lines = []
        self._streamable = False
        self._open_key = None
        self._separators = 0
        self._line_is_value = False
        self._line_sent = 0


def _decode_block(
    block: _Block, tools: Optional[list[Tool]]
) -> tuple[dict[str, Any], bool]:
    """The call a closed block describes, and whether its body was repaired."""
    name_line = block.name_line.removesuffix("\r")
    name = name_line[:-1].strip() if name_line.endswith(">") else ""
    if not name:
        raise _malformed("the function line names no function")
    function = _function(name, tools)
    parameters = function.parameters if function is not None else None
    root_schema = parameters if isinstance(parameters, dict) else None
    arguments, repaired = _read_arguments(block.body.replace("\r\n", "\n"), root_schema)
    if (
        function is not None
        and function.strict
        and root_schema is not None
        and not _is_valid(arguments, root_schema, root_schema)
    ):
        # A strict function promises arguments of its schema, also where the
        # grammar cannot express a constraint or no grammar was installed.
        raise _malformed("the arguments do not match the function's strict schema")
    return {"name": name, "arguments": arguments}, repaired


def _one_of(formats: list[Format]) -> Format:
    return formats[0] if len(formats) == 1 else OrFormat(elements=formats)


def _refers_to_root(node: Any) -> bool:
    if isinstance(node, dict):
        return node.get("$ref") == "#" or any(map(_refers_to_root, node.values()))
    return isinstance(node, list) and any(map(_refers_to_root, node))


def _point_root_refs_at_def(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            key: (
                f"#/$defs/{_ROOT_SCHEMA_DEF}"
                if key == "$ref" and value == "#"
                else _point_root_refs_at_def(value)
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_point_root_refs_at_def(item) for item in node]
    return node


def _standalone_schema(schema: dict, root_schema: dict) -> dict:
    """``schema`` with what its local references need from ``root_schema``."""
    standalone = dict(schema)
    defs = dict(root_schema.get("$defs") or {})
    if _refers_to_root(root_schema):
        defs[_ROOT_SCHEMA_DEF] = {
            key: value
            for key, value in root_schema.items()
            if key not in ("$defs", "definitions")
        }
    if defs:
        standalone["$defs"] = defs
    if isinstance(root_schema.get("definitions"), dict):
        standalone["definitions"] = root_schema["definitions"]
    return _point_root_refs_at_def(standalone)


def _sequence(formats: list[Format]) -> Format:
    if not formats:
        return ConstStringFormat(value="")
    return formats[0] if len(formats) == 1 else SequenceFormat(elements=formats)


@lru_cache(maxsize=1024)
def _compiles(pattern: str) -> bool:
    try:
        Grammar.from_regex(pattern)
    except Exception:
        return False
    return True


def _regex_cost(items: Any, repeated: bool = False) -> Optional[Tuple[int, int, bool]]:
    """For one match of a parsed regex: the most variable repetitions (``*``,
    ``+``, ``?``, ``{m,n}``) it goes through, the most characters its counted
    parts cover (an unbounded repetition counts its minimum), and whether a
    repetition in it is unbounded. None for a regex the grammar is not given
    at all.

    Not given are a variable repetition or an alternation inside a repetition,
    and constructs whose meaning differs between the grammar and JSON Schema
    (``.`` and newlines, lookarounds, backreferences, lazy repetition, flags).
    """
    repeats = width = 0
    unbounded = False
    for op, argument in items:
        if op in (_regex.LITERAL, _regex.NOT_LITERAL, _regex.IN):
            width += 1
            continue
        times = 1
        if op is _regex.MAX_REPEAT:
            low, high, body = argument
            inner = _regex_cost(body, repeated or high > 1)
            if low != high:
                if repeated:
                    return None
                repeats += 1
            unbounded = unbounded or high == _regex.MAXREPEAT
            times = max(low, 1) if high == _regex.MAXREPEAT else high
        elif op is _regex.SUBPATTERN:
            _, add_flags, del_flags, body = argument
            inner = None if add_flags or del_flags else _regex_cost(body, repeated)
        elif op is _regex.BRANCH and not repeated:
            costs = [_regex_cost(branch) for branch in argument[1]]
            inner = None if None in costs else tuple(map(max, zip(*costs)))
        else:
            return None
        if inner is None:
            return None
        repeats += inner[0]
        width += inner[1] * times
        unbounded = unbounded or inner[2]
    return repeats, width, unbounded


def _whole_text_pattern(pattern: str) -> Optional[str]:
    """The regex between the anchors of ``^...$``; None for any other pattern
    and for one the grammar should not match.

    The grammar tracks every way a text matches, so what a pattern costs is
    how many ways its repetitions can share a run of characters:

    - Two variable repetitions in one match, however far apart, share it in
      a number of ways that grows with its length: ``(a+)+`` and ``a*aa*aa*``
      take seconds for a few kilobytes. A pattern has at most one.
    - An unbounded repetition shares it with the counted characters around it
      in as many ways as there are of those: ``a*a{4096}`` and ``a{1000,}``
      take a second for 5,000 characters. Such a pattern counts at most
      ``_MAX_COUNTED_WIDTH`` characters, and any other, whose text is no
      longer than what it counts, at most ``_MAX_PATTERN_LENGTH``.
    """
    try:
        parsed = _regex.parse(pattern)
    except Exception:
        return None
    items = list(parsed)
    if (
        len(items) < 2
        or items[0] != (_regex.AT, _regex.AT_BEGINNING)
        or items[-1] != (_regex.AT, _regex.AT_END)
        or parsed.state.flags & ~re.UNICODE
    ):
        return None
    cost = _regex_cost(items[1:-1])
    if cost is None:
        return None
    repeats, width, unbounded = cost
    if repeats > 1 or width > (
        _MAX_COUNTED_WIDTH if unbounded else _MAX_PATTERN_LENGTH
    ):
        return None
    return pattern[1:-1]


def _string_pattern(schema: dict) -> Optional[str]:
    """A regex for the whole text of a string schema's ``pattern`` or length
    bounds; None when it has none or they are not expressible, which leaves
    them to the validation of the decoded call."""
    pattern = schema.get("pattern")
    min_length = schema.get("minLength")
    max_length = schema.get("maxLength")
    has_length = min_length is not None or max_length is not None
    if isinstance(pattern, str) and not has_length:
        # A JSON Schema pattern matches anywhere unless it is anchored.
        regex = _whole_text_pattern(pattern)
        if regex is None:
            return None
    elif pattern is None and has_length:
        if not all(
            bound is None
            or (isinstance(bound, int) and 0 <= bound <= _MAX_PATTERN_LENGTH)
            for bound in (min_length, max_length)
        ) or (max_length is None and min_length > _MAX_COUNTED_WIDTH):
            return None
        upper = "" if max_length is None else max_length
        regex = rf"[\s\S]{{{min_length or 0},{upper}}}"
    else:
        return None
    return regex if _compiles(regex) else None


def _as_text(value: Any) -> str:
    """A value as the checkpoint writes it in a parameter."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _value_format(schema: Any, root_schema: dict) -> Optional[Format]:
    """The text of a parameter value of ``schema``; None when no value
    satisfies it. A value the decoder keeps as text is text here, any other
    value is JSON of its schema."""
    if schema is False:
        return None
    if not isinstance(schema, dict):
        return AnyTextFormat()
    choices = [schema["const"]] if "const" in schema else schema.get("enum")
    if isinstance(choices, list):
        texts = list(dict.fromkeys(_as_text(choice) for choice in choices))
        return (
            _one_of([ConstStringFormat(value=text) for text in texts])
            if texts
            else None
        )
    types = _schema_types(schema, root_schema)
    if types is None or "string" in types:
        pattern = _string_pattern(schema) if types == _STRING_ONLY else None
        return AnyTextFormat() if pattern is None else RegexFormat(pattern=pattern)
    if not types:
        return None
    return JSONSchemaFormat(json_schema=_standalone_schema(schema, root_schema))


def _parameter_tag(key: str, content: Format) -> TagFormat:
    return TagFormat(
        begin=f"{_PARAMETER_OPEN}{key}>\n", content=content, end="\n</parameter>\n"
    )


def _regex_literal(char: str) -> str:
    return char if char.isalnum() or char == "_" else "\\" + char


def _other_names_pattern(names: set[str]) -> str:
    """A regex for every parameter name that is none of ``names``."""

    def rest(suffixes: set[str]) -> str:
        """What may follow a prefix shared by ``suffixes`` of the names."""
        heads = sorted({suffix[0] for suffix in suffixes if suffix})
        excluded = "".join("\\" + head if head in "\\]^-" else head for head in heads)
        branches = [rf"[^>\n{excluded}][^>\n]*"]
        for head in heads:
            tails = {suffix[1:] for suffix in suffixes if suffix[:1] == head}
            # The prefix itself is another name unless it is one of the names.
            optional = "" if "" in tails else "?"
            branches.append(f"{_regex_literal(head)}({rest(tails)}){optional}")
        return "|".join(branches)

    return rest(names)


def _additional_parameter_format(names: set[str], content: Format) -> Optional[Format]:
    """A parameter the schema does not declare: any name but the declared ones."""
    pattern = _other_names_pattern(names)
    if not _compiles(pattern):
        return None
    return SequenceFormat(
        elements=[
            ConstStringFormat(value=_PARAMETER_OPEN),
            RegexFormat(pattern=pattern),
            TagFormat(begin=">\n", content=content, end="\n</parameter>\n"),
        ]
    )


def _required_keys(
    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
) -> set[str]:
    """Keys the schema requires, through ``allOf`` and local references."""
    if not isinstance(schema, dict):
        return set()
    required = schema.get("required")
    keys = (
        {key for key in required if isinstance(key, str)}
        if isinstance(required, list)
        else set()
    )
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in open_refs:
        keys |= _required_keys(
            _resolve_local_ref(ref, root_schema), root_schema, open_refs | {ref}
        )
    branches = schema.get("allOf")
    if isinstance(branches, list):
        for branch in branches:
            keys |= _required_keys(branch, root_schema, open_refs)
    return keys


def _order_free_size(required: int) -> int:
    """Gaps in the grammar that takes ``required`` parameters in any order."""
    return 1 if required == 0 else 1 + required * _order_free_size(required - 1)


def _in_any_order(required: list[Format], gap: list[Format]) -> list[Format]:
    """Every order of ``required``, each written once, with ``gap`` (the
    optional parameters) before, between and after them."""
    if not required:
        return gap
    return [
        *gap,
        _one_of(
            [
                _sequence(
                    [
                        first,
                        *_in_any_order(required[:index] + required[index + 1 :], gap),
                    ]
                )
                for index, first in enumerate(required)
            ]
        ),
    ]


def _parameters_format(parameters: Any, strict: bool) -> Optional[Format]:
    """The lines between a function line and ``</function>``; None when the
    schema admits no call.

    Each required parameter is written exactly once and the optional ones
    anywhere around them. Parameters come in any order while the grammar that
    tracks which required ones were written stays small; past that they follow
    the schema's order.
    """
    if not strict or not isinstance(parameters, dict):
        return StarFormat(content=_additional_parameter_format(set(), AnyTextFormat()))
    properties = dict(get_schema_properties(parameters))
    additional = parameters.get("additionalProperties")
    additional_allowed = additional not in (None, False)
    required_keys = _required_keys(parameters, parameters)
    for key in required_keys - set(properties):
        # Required and not declared: an additional property with a known name.
        properties[key] = additional if additional_allowed else False
    required: list[Format] = []
    optional: list[Format] = []
    for key, schema in properties.items():
        content = (
            _value_format(schema, parameters)
            if key and ">" not in key and "\n" not in key
            else None
        )
        if content is not None:
            tag = _parameter_tag(key, content)
            (required if key in required_keys else optional).append(tag)
        elif key in required_keys:
            return None
    if additional_allowed:
        content = _value_format(additional, parameters)
        other = content and _additional_parameter_format(set(properties), content)
        if other is not None:
            optional.append(other)
    gap: list[Format] = [StarFormat(content=_one_of(optional))] if optional else []
    if _order_free_size(len(required)) * (len(optional) + 1) <= _ORDER_FREE_BUDGET:
        return _sequence(_in_any_order(required, gap))
    return _sequence([*gap, *(part for tag in required for part in (tag, *gap))])


def _call_tag(tool: Tool) -> Optional[TagFormat]:
    function = tool.function
    content = _parameters_format(function.parameters, bool(function.strict))
    if content is None:
        return None
    return TagFormat(
        begin=f"{TOOL_CALL_OPEN}\n<function={function.name}>\n",
        content=content,
        end=f"</function>\n{TOOL_CALL_CLOSE}",
    )


class _CallScanner:
    """Splits generated text into content and ``<tool_call>`` blocks.

    Each character is read once: content is released as it arrives, and the
    text of a block is collected in pieces until its closing lines arrive.
    """

    def __init__(self):
        # Text not settled yet: a possible start of <tool_call>, of the
        # function line after it, or of a call's closing lines.
        self._held = ""
        # Pieces of the block being read; None outside a block.
        self._parts: Optional[list[str]] = None
        self._name_line: Optional[str] = None
        # How many bytes of the current block's body were reported already.
        self._reported = 0

    @staticmethod
    def _function_name_start(data: str, start: int) -> Optional[int]:
        """Where the function name starts when a function line follows
        ``<tool_call>``; -1 when one does not, None when more text decides."""
        for header in _FUNCTION_HEADERS:
            if data.startswith(header, start):
                return start + len(header)
        if len(data) - start < _MAX_HEADER_LEN:
            rest = data[start:]
            if any(header.startswith(rest) for header in _FUNCTION_HEADERS):
                return None
        return -1

    @staticmethod
    def _partial_open_len(data: str, start: int) -> int:
        for size in range(min(len(TOOL_CALL_OPEN) - 1, len(data) - start), 0, -1):
            if data.endswith(TOOL_CALL_OPEN[:size]):
                return size
        return 0

    @staticmethod
    def _partial_marker_len(data: str, start: int) -> int:
        """Length of the trailing bytes that may still become a line marker."""
        marker_start = data.find("<", max(start, len(data) - _MAX_MARKER_LEN))
        while marker_start >= 0:
            suffix = data[marker_start:]
            if any(marker.startswith(suffix) for marker in _CALL_MARKERS):
                return len(suffix)
            marker_start = data.find("<", marker_start + 1)
        return 0

    def feed(self, text: str) -> list[Union[str, _Block, _BlockProgress]]:
        events: list[Union[str, _Block, _BlockProgress]] = []
        data = self._held + text
        self._held = ""
        pos = 0
        while True:
            if self._parts is None:
                open_pos = data.find(TOOL_CALL_OPEN, pos)
                if open_pos < 0:
                    end = len(data) - self._partial_open_len(data, pos)
                    if end > pos:
                        events.append(data[pos:end])
                    self._held = data[end:]
                    return events
                if open_pos > pos:
                    events.append(data[pos:open_pos])
                name_start = self._function_name_start(
                    data, open_pos + len(TOOL_CALL_OPEN)
                )
                if name_start is None:
                    self._held = data[open_pos:]
                    return events
                if name_start < 0:
                    # Not followed by a function line: the tag is ordinary text.
                    events.append(TOOL_CALL_OPEN)
                    pos = open_pos + len(TOOL_CALL_OPEN)
                    continue
                self._parts = []
                self._name_line = None
                self._reported = 0
                pos = name_start
            if self._name_line is None:
                newline = data.find("\n", pos)
                if newline < 0:
                    self._parts.append(data[pos:])
                    return events
                self._parts.append(data[pos:newline])
                self._name_line = "".join(self._parts)
                self._parts = []
                pos = newline + 1
            call_end = _CALL_END_RE.search(data, pos)
            if call_end is None:
                # A line marker split across chunks is held back from the
                # block and the client until the line is complete.
                settled = len(data) - self._partial_marker_len(data, pos)
                if settled > pos:
                    chunk = data[pos:settled]
                    events.append(_BlockProgress(self._name_line, chunk))
                    self._parts.append(chunk)
                    self._reported += len(chunk)
                self._held = data[settled:]
                return events
            body = "".join(self._parts) + data[pos : call_end.start()]
            if len(body) > self._reported:
                events.append(_BlockProgress(self._name_line, body[self._reported :]))
            self._parts.append(data[pos : call_end.start()])
            events.append(_Block(self._name_line, "".join(self._parts)))
            self._parts = None
            self._reported = 0
            pos = call_end.end()

    def finish(self) -> list[Union[str, _Block, _BlockProgress]]:
        """End of the output: what is still held is content, unless a call was
        opened, which is then a block without a body."""
        events: list[Union[str, _Block, _BlockProgress]] = []
        if self._parts is not None or self._held.startswith(TOOL_CALL_OPEN):
            events.append(_Block(self._name_line or "", None))
        elif self._held:
            events.append(self._held)
        self._held = ""
        self._parts = None
        return events


class Qwen4Detector(BaseFormatDetector):
    """Detector for Qwen4's XML tool calls.

    Format (``<tool_call>`` and ``</tool_call>`` are control tokens):

        <tool_call>
        <function=NAME>
        <parameter=KEY>
        VALUE
        </parameter>
        </function>
        </tool_call>

    A function name is emitted when its arguments start streaming, and string
    arguments stream as escaped JSON fragments as their text arrives. A block
    that does not become a complete call (the output ends inside it, or its
    body is not a list of parameters) is dropped, and ``parse_error``
    describes it. ``incomplete_tool_call_indices`` holds the index a cut-off
    call would have had, and the index of a call the client saw announced but
    that was dropped. Serving raises ``parse_error`` when the model ended the
    turn itself, and keeps ``length`` otherwise.
    """

    def __init__(self):
        super().__init__()
        self.bot_token = TOOL_CALL_OPEN
        self.eot_token = TOOL_CALL_CLOSE
        self.parse_error: Optional[ToolCallParseError] = None
        self.incomplete_tool_call_indices: set[int] = set()
        self.repaired_tool_call_count = 0
        self._scanner = _CallScanner()
        # Reads the call's arguments as their text arrives; None between calls.
        self._streamer: Optional[_ArgumentStreamer] = None
        # Arguments JSON already passed to the client for the streaming call,
        # as pieces; joined when the call ends rather than per chunk.
        self._sent: list[str] = []
        # Text after a block is dropped while it is only whitespace.
        self._after_block = False
        self._held_space: list[str] = []

    def has_tool_call(self, text: str) -> bool:
        return TOOL_CALL_OPEN in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        stream = type(self)()
        results = [*stream.parse_streaming_segments(text, tools), stream.finish(tools)]
        self.parse_error = stream.parse_error
        self.repaired_tool_call_count = stream.repaired_tool_call_count
        calls = [call for call in stream.prev_tool_call_arr if call]
        # The calls are renumbered here; an index no returned call has is
        # reported past the last one, where marking an item cannot hit a call.
        self.incomplete_tool_call_indices = {
            len(calls) + rank
            for rank, _ in enumerate(sorted(stream.incomplete_tool_call_indices))
        }
        return StreamingParseResult(
            normal_text="".join(result.normal_text for result in results),
            calls=[
                ToolCallItem(
                    tool_index=index,
                    name=call["name"],
                    parameters=json.dumps(call["arguments"], ensure_ascii=False),
                )
                for index, call in enumerate(calls)
            ],
        )

    def _content(self, text: str) -> str:
        if not self._after_block:
            return text
        if not text or text.isspace():
            self._held_space.append(text)
            return ""
        text = "".join(self._held_space) + text
        self._held_space = []
        self._after_block = False
        return text

    def _call(self, block: _Block, tools: list[Tool]) -> Optional[ToolCallItem]:
        self._after_block = True
        self._held_space = []
        self._streamer = None
        announced = self.current_tool_name_sent
        tool_index = self.current_tool_id if announced else self.current_tool_id + 1
        sent = "".join(self._sent)
        self._sent = []
        if block.body is None:
            error = ToolCallParseError(
                "Incomplete Qwen4 tool call: the output ended inside a "
                f"{TOOL_CALL_OPEN} block",
                error_type="incomplete_tool_call",
            )
            if announced:
                self.streamed_args_for_tool[tool_index] = sent
            self.incomplete_tool_call_indices.add(tool_index)
        else:
            try:
                call, repaired = _decode_block(block, tools)
            except ToolCallParseError as exc:
                error = exc
                if announced:
                    # The client holds this call's name and arguments prefix.
                    self.streamed_args_for_tool[tool_index] = sent
                    self.incomplete_tool_call_indices.add(tool_index)
            else:
                self.current_tool_id = tool_index
                self.current_tool_name_sent = False
                self.repaired_tool_call_count += repaired
                self._reserve(tool_index)
                parameters = json.dumps(call["arguments"], ensure_ascii=False)
                if parameters.startswith(sent):
                    parameters = parameters[len(sent) :]
                self.streamed_args_for_tool[tool_index] = json.dumps(
                    call["arguments"], ensure_ascii=False
                )
                item = ToolCallItem(
                    tool_index=tool_index,
                    name=None if announced else call["name"],
                    parameters=parameters,
                )
                self.prev_tool_call_arr[tool_index] = call
                self.incomplete_tool_call_indices.discard(tool_index)
                return item if item.name is not None or item.parameters else None
        # Serving logs the error with its request when it raises it.
        logger.debug("%s; the block is dropped", error)
        # An announced call keeps the index the client was given; a block the
        # client never saw does not consume one.
        if announced:
            self.current_tool_id = tool_index
        self.current_tool_name_sent = False
        self.parse_error = self.parse_error or error
        return None

    def _reserve(self, tool_index: int) -> None:
        """Make ``tool_index`` addressable in the per-call arrays.

        An announced call keeps its index when it is dropped, so the calls
        after it stay aligned with the indices the client was given.
        """
        while len(self.streamed_args_for_tool) <= tool_index:
            self.streamed_args_for_tool.append("")
        while len(self.prev_tool_call_arr) <= tool_index:
            self.prev_tool_call_arr.append({})

    def _progress(self, event: _BlockProgress, tools: list[Tool]) -> list[ToolCallItem]:
        name_line = event.name_line.removesuffix("\r")
        name = name_line[:-1].strip() if name_line.endswith(">") else ""
        if not name:
            return []
        if self._streamer is None:
            self._streamer = _ArgumentStreamer(name, tools)
        self._streamer.feed(event.body)
        calls: list[ToolCallItem] = []
        if not self.current_tool_name_sent and self._streamer.started:
            # A call is announced once its arguments start streaming: a call cut
            # before that leaves nothing behind for the client.
            self.current_tool_id += 1
            self.current_tool_name_sent = True
            self._reserve(self.current_tool_id)
            self.incomplete_tool_call_indices.add(self.current_tool_id)
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=name,
                    parameters="",
                )
            )
        if self.current_tool_name_sent:
            arguments = self._streamer.take()
            if arguments:
                self._sent.append(arguments)
                calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        parameters=arguments,
                    )
                )
        return calls

    def _results(
        self, events: list[Union[str, _Block, _BlockProgress]], tools: list[Tool]
    ) -> list[StreamingParseResult]:
        """Results in generation order; each is sent text first, then calls."""
        results: list[tuple[list[str], list[ToolCallItem]]] = [([], [])]
        for event in events:
            if isinstance(event, _BlockProgress):
                calls = self._progress(event, tools)
                results[-1][1].extend(calls)
                continue
            if isinstance(event, _Block):
                call = self._call(event, tools)
                if call is not None:
                    results[-1][1].append(call)
                continue
            text = self._content(event)
            if text:
                if results[-1][1]:
                    results.append(([], []))
                results[-1][0].append(text)
        return [
            StreamingParseResult(normal_text="".join(texts), calls=calls)
            for texts, calls in results
        ]

    def parse_streaming_segments(
        self, new_text: str, tools: list[Tool]
    ) -> list[StreamingParseResult]:
        return self._results(self._scanner.feed(new_text), tools)

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        results = self.parse_streaming_segments(new_text, tools)
        return StreamingParseResult(
            normal_text="".join(result.normal_text for result in results),
            calls=[call for result in results for call in result.calls],
        )

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        result = self._results(self._scanner.finish(), tools)[0]
        self._held_space = []
        return result

    def supports_structural_tag(self) -> bool:
        # This is the legacy begin/schema/end tag, which cannot express a body
        # of parameter lines; get_structural_tag builds the Qwen4 grammar.
        return False

    def parses_required_natively(self) -> bool:
        # A required call is in the same format and read by this detector; the
        # JSON a json_schema constraint forces is not what the model was
        # trained to emit for a call.
        return True

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "Qwen4 function and parameter tags are parsed natively; "
            "legacy structural tags cannot represent them"
        )

    def get_structural_tag(
        self,
        tools: Optional[list[Tool]] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        """The grammar of Qwen4's own call format.

        The checkpoint writes calls right after ``</think>`` and after each
        other; up to two newlines before a call are accepted as well, since the
        model also separates them that way.
        """
        if isinstance(tool_choice, ToolChoice):
            tools = [
                tool
                for tool in tools or []
                if tool.function.name == tool_choice.function.name
            ]
        elif tool_choice not in ("auto", "required"):
            return None
        tags = [tag for tag in map(_call_tag, tools or []) if tag is not None]
        if not tags:
            return None
        calls: Format
        if tool_choice == "auto":
            calls = TriggeredTagsFormat(
                triggers=[f"{TOOL_CALL_OPEN}\n<function="],
                tags=tags,
                stop_after_first=not parallel_tool_calls,
            )
        else:
            call = SequenceFormat(
                elements=[RegexFormat(pattern="\n{0,2}"), _one_of(tags)]
            )
            calls = (
                SequenceFormat(elements=[call, StarFormat(content=call)])
                if parallel_tool_calls
                else call
            )
        if thinking_mode:
            # The prompt ends with <think>, so the output starts in reasoning.
            reasoning = TagFormat(
                begin="",
                content=AnyTextFormat(excludes=[_THINK_OPEN, _THINK_CLOSE]),
                end=_THINK_CLOSE,
            )
            calls = SequenceFormat(elements=[reasoning, calls])
        return StructuralTag(format=calls)
