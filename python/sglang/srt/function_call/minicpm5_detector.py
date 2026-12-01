import json
import logging
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import cached_property
from typing import Dict, List, Optional, Tuple

import regex
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, _GetInfoFunc
from sglang.srt.function_call.utils import (
    get_schema_properties,
    infer_type_from_json_schema,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)

_FUNC_OPEN_RE = regex.compile(r"<function\s+name=['\"]([^'\"]+)['\"][^>]*>")
_PARAM_OPEN_RE = regex.compile(r"<param\s+name=['\"]([^'\"]+)['\"][^>]*>")

_PARAM_BOUNDARY_RE = regex.compile(r"<!\[CDATA\[|</param>|<param|</function>")
_CDATA_SECTION_RE = regex.compile(r"<!\[CDATA\[(.*?)\]\]>", regex.DOTALL)

CDATA_START = "<![CDATA["
CDATA_END = "]]>"
PARAM_CLOSE = "</param>"
FUNCTION_CLOSE = "</function>"
PARAM_OPEN = "<param"


def _extract_param_value(text: str, start: int, block_end: int) -> Tuple[str, int]:
    pos = start
    while marker := _PARAM_BOUNDARY_RE.search(text, pos, block_end):
        if marker[0] != CDATA_START:
            end = marker.end() if marker[0] == PARAM_CLOSE else marker.start()
            return text[start : marker.start()].strip(), end
        close = text.find(CDATA_END, marker.end(), block_end)
        if close < 0:
            # Keep the existing recovery for a missing CDATA terminator.
            if marker.start() == start:
                start = marker.end()
            pos = marker.end()
        else:
            pos = close + len(CDATA_END)
    return text[start:block_end].strip(), block_end


def _parameter_text(raw: str, decoded: Optional[str]) -> str:
    if CDATA_START not in raw:
        return decoded if decoded is not None and "&" in raw else raw
    # Strip formatting outside the value before removing CDATA delimiters.
    # Whitespace and entity spellings inside a CDATA section are literal.
    parts = _CDATA_SECTION_RE.split(raw)
    if decoded is not None:
        for i in range(0, len(parts), 2):
            if "&" in parts[i]:
                parts[i] = ET.fromstring(f"<p>{parts[i]}</p>").text or ""
    return "".join(parts)


def _find_function_close(
    text: str, start: int, *, allow_broken_cdata: bool = True
) -> int:
    pos = start
    while True:
        idx = text.find(FUNCTION_CLOSE, pos)
        if idx == -1:
            return -1

        cdata_start = text.rfind(CDATA_START, start, idx)
        if cdata_start == -1:
            return idx

        cdata_end = text.find(CDATA_END, cdata_start)
        if cdata_end == -1:
            return idx if allow_broken_cdata else -1

        if cdata_end < idx:
            return idx

        pos = cdata_end + len(CDATA_END)


def _decoded_xml_params(block: str) -> dict[str, str]:
    """Read entity-bearing parameters with XML semantics only in well-formed calls."""
    if "&" not in block:
        return {}
    try:
        root = ET.fromstring(block)
    except ET.ParseError:
        return {}

    values = {}
    for param in root.findall("param"):
        key = param.get("name")
        if key and len(param) == 0:
            values.setdefault(key.strip(), (param.text or "").strip())
    return values


_COMBINATORS = ("allOf", "anyOf", "oneOf")
_UNRESOLVED = object()


def _subresource(resolver, schema):
    return resolver.in_subresource(DRAFT202012.create_resource(schema))


def _field_type(field, resolver, text, hints_by_node):
    """Infer a coercion hint and whether the original text can satisfy the type."""
    if not isinstance(field, dict):
        return None, True
    key = id(field)
    if key in hints_by_node:
        return hints_by_node[key]
    hints_by_node[key] = _UNRESOLVED, True
    unresolved = False
    hints = field.copy()
    declared = field.get("type")
    if isinstance(declared, list):
        allows_text = "string" in declared
        other_types = [t for t in declared if t not in ("string", "null")]
        if allows_text and other_types:
            # Mixed types prefer main's decoded value; nullable strings keep their text.
            hints["type"] = other_types
    else:
        allows_text = not isinstance(declared, str) or declared == "string"
    if "const" in field:
        hints.setdefault("enum", [field["const"]])
    if "enum" in hints:
        # An unmatched string literal cannot supply the string alternative.
        literals = [v for v in hints["enum"] if not isinstance(v, str) or v == text]
        if literals:
            hints["enum"] = literals
        else:
            del hints["enum"]
    for keyword in _COMBINATORS:
        if keyword in field:
            children = [
                _field_type(child, _subresource(resolver, child), text, hints_by_node)
                for child in field[keyword]
            ]
            if keyword == "allOf":
                allows_text = allows_text and all(allowed for _, allowed in children)
            types = [hint for hint, _ in children]
            unresolved |= _UNRESOLVED in types
            hints[keyword] = [{"type": t} for t in types if isinstance(t, str)]
            if not hints[keyword]:
                del hints[keyword]
    if "$ref" in field:
        try:
            target = resolver.lookup(field["$ref"])
            inherited, target_allows_text = _field_type(
                target.contents, target.resolver, text, hints_by_node
            )
            allows_text = allows_text and target_allows_text
            unresolved |= inherited is _UNRESOLVED
            if isinstance(inherited, str):
                hints.setdefault("allOf", []).append({"type": inherited})
        except Unresolvable:
            unresolved = True
    hint = infer_type_from_json_schema(hints) or (_UNRESOLVED if unresolved else None)
    hints_by_node[key] = hint, allows_text
    return hints_by_node[key]


class _ArgumentTypes:
    """Static field declarations for one tool call, independent of generated values."""

    def __init__(self, schema):
        self.schema = schema
        self.fields = defaultdict(list)
        self.required = set()
        self.base_properties = get_schema_properties(schema)
        self.known_names = set(self.base_properties)
        self.has_choices = False
        self.registry = Registry()
        resolver = self.registry.resolver_with_root(DRAFT202012.create_resource(schema))
        pending = [(schema, resolver, False)]
        visited = set()
        while pending:
            node, scope, conditional = pending.pop()
            key = (id(node), conditional)
            if not isinstance(node, dict) or key in visited:
                continue
            visited.add(key)
            if not conditional:
                self.required.update(node.get("required", ()))
            properties = node.get("properties", {})
            if not conditional or not self.base_properties:
                self.known_names.update(properties)
            for name, field in properties.items():
                self.fields[name].append(
                    (field, _subresource(scope, field), conditional)
                )
            self.has_choices |= "anyOf" in node or "oneOf" in node
            for keyword in _COMBINATORS:
                for child in node.get(keyword, ()):
                    pending.append(
                        (
                            child,
                            _subresource(scope, child),
                            conditional or keyword != "allOf",
                        )
                    )
            if "$ref" in node:
                try:
                    target = scope.lookup(node["$ref"])
                    pending.append((target.contents, target.resolver, conditional))
                except Unresolvable:
                    pass

    @cached_property
    def validator(self):
        return Draft202012Validator(self.schema, registry=self.registry)

    def decode(self, key, text):
        fields = self.fields.get(key, ())
        hints_by_node = {}
        typed = []
        allows_text = True
        for field, scope, conditional in fields:
            hint, field_allows_text = _field_type(field, scope, text, hints_by_node)
            if not conditional:
                allows_text = allows_text and field_allows_text
            if hint is not None:
                typed.append((hint, conditional))
        if not typed:
            return text
        fixed = [hint for hint, conditional in typed if not conditional]
        hints = fixed or [hint for hint, _ in typed]
        ambiguous = _UNRESOLVED in hints or (not fixed and len(set(hints)) > 1)
        if ambiguous:
            # Match main's direct-type coercion when the static alternatives disagree.
            base = self.base_properties.get(key)
            prefer_text = isinstance(base, dict) and base.get("type") == "string"
        else:
            prefer_text = hints[0] == "string"
        simple = (
            len(fields) == 1
            and isinstance(fields[0][0], dict)
            and isinstance(fields[0][0].get("type"), str)
            and not any(k in fields[0][0] for k in ("$ref", *_COMBINATORS))
        )
        if simple and prefer_text:
            return text
        try:
            parsed = json.loads(text)
        except ValueError:
            try:
                parsed = safe_literal_eval(text)
            except (TypeError, ValueError, SyntaxError):
                return text
        preferred, other = (text, parsed) if prefer_text else (parsed, text)
        if simple or ambiguous or preferred == other:
            return preferred
        # An unconditional type already rules out switching back to the raw text.
        if not prefer_text and not allows_text:
            return parsed

        def accepts(value):
            results = [
                next(self.validator.descend(value, field, resolver=scope), None) is None
                for field, scope, conditional in fields
                if not conditional
            ]
            if results:
                return all(results)
            return any(
                next(self.validator.descend(value, field, resolver=scope), None) is None
                for field, scope, _ in fields
            )

        try:
            if not accepts(preferred) and accepts(other):
                return other
        except (Unresolvable, SchemaError):
            pass
        return preferred


def _parse_function_block(
    text: str, start: int, tools_by_name: Dict[str, Tool]
) -> Tuple[Optional[dict], int, bool]:
    m = _FUNC_OPEN_RE.match(text, start)
    if not m:
        return None, start + 1, False

    func_name = (m.group(1) or "").strip()
    pos = m.end()
    raw_arguments = {}

    close_idx = _find_function_close(text, pos)
    if close_idx == -1:
        return None, len(text), False

    body_end = close_idx
    end_pos = close_idx + len(FUNCTION_CLOSE)
    tool = tools_by_name.get(func_name)
    if tool is None:
        return None, end_pos, True
    types = _ArgumentTypes(tool.function.parameters or {})
    props = types.known_names
    required = types.required
    decoded = _decoded_xml_params(text[start:end_pos])
    pos_in_body = pos

    while pos_in_body < body_end:
        remaining = text[pos_in_body:body_end]
        ws_len = len(remaining) - len(remaining.lstrip())
        if ws_len:
            pos_in_body += ws_len
            continue

        pm = _PARAM_OPEN_RE.match(text, pos_in_body)
        if pm:
            key = pm.group(1).strip()
            val_start = pm.end()
            val_text, val_end = _extract_param_value(text, val_start, end_pos)
            pos_in_body = val_end

            if key in raw_arguments:
                logger.warning(
                    "Ignoring duplicate param '%s' in tool call '%s'",
                    key,
                    func_name,
                )
                continue

            raw_arguments[key] = _parameter_text(val_text, decoded.get(key))
            continue

        if text.startswith(PARAM_OPEN, pos_in_body):
            logger.warning(
                "Ignoring param without name in tool call '%s'",
                func_name,
            )
            close = text.find(PARAM_CLOSE, pos_in_body, body_end)
            if close == -1:
                break
            pos_in_body = close + len(PARAM_CLOSE)
            continue

        break

    arguments = {}
    for key, value in raw_arguments.items():
        if props and key not in props and key not in required:
            if types.has_choices:
                # Main rejects this call; dropping only this parameter would truncate it.
                return None, end_pos, True
            logger.warning(
                "Ignoring unknown param '%s' in tool call '%s'",
                key,
                func_name,
            )
            continue

        arguments[key] = types.decode(key, value)

    if not required.issubset(arguments):
        logger.warning(
            "Dropped tool call '%s' due to missing required params", func_name
        )
        return None, end_pos, True
    return {"name": func_name, "parameters": arguments}, end_pos, True


class MiniCPM5Detector(BaseFormatDetector):
    """
    MiniCPM <function>/<param> tool calls scanned in order: a </function>
    inside CDATA does not close the call, unknown params are dropped, and
    calls missing a required param are dropped.

    Expected format example (multiple calls allowed):
      <function name="get_weather"><param name="city">北京</param><param name="date">2024-06-27</param></function>
      <function name="get_weather"><param name="city"><![CDATA[多行\n文本]]></param></function>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<function"
        self.eot_token = "</function>"

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        idx = text.find(self.bot_token)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_parts: List[str] = []
        calls = []
        name_to_tool = {t.function.name: t for t in tools if t.function.name}
        try:
            last_end = 0
            pos = 0
            while pos < len(text):
                opening = _FUNC_OPEN_RE.search(text, pos)
                if opening is None:
                    break

                start = opening.start()
                if start > last_end:
                    normal_parts.append(text[last_end:start])

                call_obj, end_pos, is_complete = _parse_function_block(
                    text, start, name_to_tool
                )

                if not is_complete:
                    normal_parts.append(text[start:])
                    last_end = len(text)
                    break

                if call_obj is not None:
                    calls.extend(self.parse_base_json(call_obj, tools))
                elif opening.group(1).strip() not in name_to_tool:
                    normal_parts.append(text[start:end_pos])

                last_end = end_pos
                pos = end_pos

            if last_end < len(text):
                normal_parts.append(text[last_end:])

            return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)
        except Exception as e:
            logger.error("Error in detect_and_parse: %s", e)
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        return self._merge_segments(self.parse_streaming_segments(new_text, tools))

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        return self._merge_segments(self.finish_streaming_segments(tools))

    @staticmethod
    def _merge_segments(segments: List[StreamingParseResult]) -> StreamingParseResult:
        return StreamingParseResult(
            normal_text="".join(segment.normal_text for segment in segments),
            calls=[call for segment in segments for call in segment.calls],
        )

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        self._buffer += new_text
        return self._drain_stream_buffer(tools, finished=False)

    def finish_streaming_segments(
        self, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        return self._drain_stream_buffer(tools, finished=True)

    def _drain_stream_buffer(
        self, tools: List[Tool], *, finished: bool
    ) -> List[StreamingParseResult]:
        segments = []
        while self._buffer:
            text = self._buffer
            opening = _FUNC_OPEN_RE.search(text, partial=not finished)
            if opening is None or opening.partial:
                # Only a suffix that can still become an opener needs more input.
                start = len(text) if opening is None else opening.start()
                if start:
                    segments.append(StreamingParseResult(normal_text=text[:start]))
                self._buffer = text[start:]
                break

            start = opening.start()
            close = _find_function_close(
                text, opening.end(), allow_broken_cdata=finished
            )
            if close == -1:
                end = len(text) if finished else start
                if end:
                    segments.append(StreamingParseResult(normal_text=text[:end]))
                self._buffer = text[end:]
                break

            block_end = close + len(self.eot_token)
            result = self.detect_and_parse(text[:block_end], tools)
            self._buffer = text[block_end:]
            for call in result.calls:
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                call.tool_index = self.current_tool_id
                self.prev_tool_call_arr.append(
                    {"name": call.name, "arguments": json.loads(call.parameters)}
                )
                self.streamed_args_for_tool.append(call.parameters)
                self.current_tool_id += 1
            segments.append(result)
        return segments

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()
