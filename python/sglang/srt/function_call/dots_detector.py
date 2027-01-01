import json
import logging
import re
from collections.abc import Iterator
from typing import Any

try:
    import json_repair
except ImportError:
    json_repair = None

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    _is_complete_json,
    get_schema_properties,
)

logger = logging.getLogger(__name__)


class _IncompleteBlock(Exception):
    """The block may become valid once more streamed text arrives."""


class _MalformedBlock(Exception):
    """The block cannot become valid by appending more text."""


class DotsToolDetector(BaseFormatDetector):
    """Detector for the dots function-call format.

    The canonical format contains one or more XML ``invoke`` elements inside a
    ``dots_function_call`` block::

        <dots_function_call>
        <invoke name="search">
        <parameter name="query">weather in Shanghai</parameter>
        </invoke>
        </dots_function_call>

    A JSON object with ``name`` and ``arguments`` is accepted as a fallback.
    Multiple wrapper blocks and multiple invokes in one block are supported.
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<dots_function_call>"
        self.eot_token = "</dots_function_call>"
        self.invoke_regex = re.compile(
            r"<invoke\s+name\s*=\s*(?P<name>[^>]+)>(?P<body>.*?)</invoke>",
            re.DOTALL,
        )
        self.parameter_regex = re.compile(
            r"<parameter\s+name\s*=\s*(?P<name>[^>]+)>(?P<value>.*?)</parameter>",
            re.DOTALL,
        )
        self.invoke_open_regex = re.compile(r"<invoke\s+name\s*=\s*(?P<name>[^>]+)>")
        self.parameter_open_regex = re.compile(
            r"<parameter\s+name\s*=\s*(?P<name>[^>]+)>"
        )

    @staticmethod
    def _extract_name(value: str) -> str:
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            return value[1:-1]
        return value

    @staticmethod
    def _load_json(value: str) -> Any:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            if json_repair is None:
                raise
            return json_repair.loads(value)

    @classmethod
    def _convert_param_value(cls, value: str, param_type: Any) -> Any:
        if value.lower() == "null":
            return None

        if isinstance(param_type, list):
            param_type = next((item for item in param_type if item != "null"), "string")
        if not isinstance(param_type, str):
            param_type = str(param_type)
        param_type = param_type.lower()

        if param_type in {"string", "str", "text"}:
            return value
        if param_type in {"integer", "int"}:
            try:
                return int(value)
            except (TypeError, ValueError):
                return value
        if param_type in {"number", "float"}:
            try:
                number = float(value)
                return int(number) if number.is_integer() else number
            except (TypeError, ValueError):
                return value
        if param_type in {"boolean", "bool"}:
            return value.lower() in {"true", "1"}

        try:
            return cls._load_json(value)
        except (json.JSONDecodeError, ValueError, TypeError):
            return value

    def _resolve_param_type(
        self, schema: Any, defs: dict[str, Any], depth: int = 0
    ) -> Any | None:
        """Resolve a parameter type through local refs and schema compositions."""
        if not isinstance(schema, dict) or depth > 10:
            return None
        if "type" in schema:
            return schema["type"]

        ref = schema.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            return self._resolve_param_type(
                defs.get(ref.rsplit("/", 1)[-1]), defs, depth + 1
            )

        for keyword in ("anyOf", "oneOf", "allOf"):
            alternatives = schema.get(keyword)
            if not isinstance(alternatives, list):
                continue
            for alternative in alternatives:
                if isinstance(alternative, dict) and alternative.get("type") == "null":
                    continue
                resolved = self._resolve_param_type(alternative, defs, depth + 1)
                if resolved is not None:
                    return resolved
        return None

    @staticmethod
    def _tool_schema(name: str, tools: list[Tool]) -> tuple[dict, dict]:
        for tool in tools:
            if tool.function.name != name:
                continue
            schema = tool.function.parameters
            if not isinstance(schema, dict):
                break
            defs = schema.get("$defs", {})
            return (
                get_schema_properties(schema),
                defs if isinstance(defs, dict) else {},
            )
        return {}, {}

    def _build_call(
        self, name: str, parameters: list[tuple[str, str]], tools: list[Tool]
    ) -> dict[str, Any]:
        properties, defs = self._tool_schema(name, tools)
        arguments: dict[str, Any] = {}

        for param_name, raw_value in parameters:
            value = raw_value.strip()
            param_type: Any = "string"
            if param_name in properties:
                param_type = (
                    self._resolve_param_type(properties[param_name], defs) or "string"
                )
            arguments[param_name] = self._convert_param_value(value, param_type)

        return {"name": name, "arguments": arguments}

    def _parse_xml_invoke(self, match: re.Match, tools: list[Tool]) -> dict[str, Any]:
        parameters = [
            (
                self._extract_name(parameter.group("name")),
                parameter.group("value"),
            )
            for parameter in self.parameter_regex.finditer(match.group("body"))
        ]
        return self._build_call(
            self._extract_name(match.group("name")), parameters, tools
        )

    def _parse_block(self, content: str, tools: list[Tool]) -> list[dict[str, Any]]:
        content = content.strip()
        if content.startswith("<invoke"):
            return [
                self._parse_xml_invoke(match, tools)
                for match in self.invoke_regex.finditer(content)
            ]

        parsed = self._load_json(content)
        if not isinstance(parsed, dict):
            raise TypeError("dots JSON tool call must be an object")
        return [parsed]

    # Structural XML parsing. A closing marker inside a parameter value is
    # text, not structure: a ``</parameter>`` candidate only closes the value
    # when the rest of the invoke and block still parses after it, so the
    # generators below backtrack over candidates in order and yield the
    # first complete parse. ``_IncompleteBlock`` means appended text could
    # still complete the block; ``_MalformedBlock`` means it cannot.

    @staticmethod
    def _skip_whitespace(text: str, pos: int) -> int:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        return pos

    def _skip_junk(self, text: str, pos: int, next_tokens: tuple[str, ...]) -> int:
        """Skip non-structural text up to the next expected token."""
        found = [
            index for token in next_tokens if (index := text.find(token, pos)) != -1
        ]
        if not found:
            if any(
                token in text[pos:]
                for token in (self.bot_token, self.eot_token)
                if token not in next_tokens
            ):
                raise _MalformedBlock
            raise _IncompleteBlock
        end = min(found)
        junk = text[pos:end]
        if any(
            token in junk
            for token in (
                self.bot_token,
                self.eot_token,
                "</invoke>",
                "</parameter>",
                "<invoke",
                "<parameter",
            )
        ):
            raise _MalformedBlock
        return end

    def _match_open_tag(self, pattern: re.Pattern, text: str, pos: int) -> re.Match:
        match = pattern.match(text, pos)
        if match is None:
            if ">" not in text[pos:]:
                raise _IncompleteBlock
            raise _MalformedBlock
        return match

    def _invoke_rest_possibilities(
        self,
        text: str,
        pos: int,
        name: str,
        parameters: list[tuple[str, str]],
        tools: list[Tool],
    ) -> Iterator[tuple[dict[str, Any], int]]:
        pos = self._skip_whitespace(text, pos)
        if text.startswith("</invoke>", pos):
            yield self._build_call(name, parameters, tools), pos + len("</invoke>")
            return
        if not text.startswith("<parameter", pos):
            pos = self._skip_junk(text, pos, ("<parameter", "</invoke>"))
            yield from self._invoke_rest_possibilities(
                text, pos, name, parameters, tools
            )
            return

        match = self._match_open_tag(self.parameter_open_regex, text, pos)
        param_name = self._extract_name(match.group("name"))
        value_start = match.end()
        candidates = []
        search_from = value_start
        while (index := text.find("</parameter>", search_from)) != -1:
            candidates.append(index)
            search_from = index + len("</parameter>")
        if not candidates:
            raise _IncompleteBlock

        for candidate in candidates:
            value = text[value_start:candidate]
            try:
                yield from self._invoke_rest_possibilities(
                    text,
                    candidate + len("</parameter>"),
                    name,
                    [*parameters, (param_name, value)],
                    tools,
                )
            except (_IncompleteBlock, _MalformedBlock):
                continue
        # Appending a later ``</parameter>`` can always extend the value
        # past every candidate seen so far, so exhaustion is never proof
        # of malformation while streaming.
        raise _IncompleteBlock

    def _block_rest_possibilities(
        self, text: str, pos: int, calls: list[dict[str, Any]], tools: list[Tool]
    ) -> Iterator[tuple[list[dict[str, Any]], int]]:
        pos = self._skip_whitespace(text, pos)
        if text.startswith(self.eot_token, pos):
            if not calls:
                raise _MalformedBlock
            yield calls, pos + len(self.eot_token)
            return
        if not text.startswith("<invoke", pos):
            pos = self._skip_junk(text, pos, ("<invoke", self.eot_token))
            yield from self._block_rest_possibilities(text, pos, calls, tools)
            return

        match = self._match_open_tag(self.invoke_open_regex, text, pos)
        name = self._extract_name(match.group("name"))
        incomplete = False
        possibilities = self._invoke_rest_possibilities(
            text, match.end(), name, [], tools
        )
        while True:
            try:
                call, end = next(possibilities)
            except StopIteration:
                break
            except _IncompleteBlock:
                incomplete = True
                break
            except _MalformedBlock:
                break
            try:
                yield from self._block_rest_possibilities(
                    text, end, [*calls, call], tools
                )
            except _IncompleteBlock:
                incomplete = True
            except _MalformedBlock:
                continue
        if incomplete:
            raise _IncompleteBlock
        raise _MalformedBlock

    def _parse_structural_block(
        self, text: str, pos: int, tools: list[Tool]
    ) -> tuple[list[dict[str, Any]], int]:
        """Parse invokes starting at ``pos`` through the closing marker."""
        for calls, end in self._block_rest_possibilities(text, pos, [], tools):
            return calls, end
        raise _MalformedBlock

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        marker_index = text.find(self.bot_token)
        if marker_index == -1:
            return StreamingParseResult(normal_text=text)

        calls: list[ToolCallItem] = []
        first_marker = marker_index
        pos = marker_index
        while (marker_index := text.find(self.bot_token, pos)) != -1:
            content_start = marker_index + len(self.bot_token)
            if text[content_start:].lstrip().startswith("<invoke"):
                try:
                    parsed_calls, pos = self._parse_structural_block(
                        text, content_start, tools
                    )
                except (_IncompleteBlock, _MalformedBlock):
                    pass
                else:
                    try:
                        for parsed in parsed_calls:
                            calls.extend(self.parse_base_json(parsed, tools))
                    except (json.JSONDecodeError, ValueError, TypeError) as exc:
                        logger.warning("Failed to parse dots tool call: %s", exc)
                    continue
            end_index = text.find(self.eot_token, content_start)
            if end_index == -1:
                break
            try:
                for parsed in self._parse_block(text[content_start:end_index], tools):
                    calls.extend(self.parse_base_json(parsed, tools))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                logger.warning("Failed to parse dots tool call: %s", exc)
            pos = end_index + len(self.eot_token)

        return StreamingParseResult(
            normal_text=text[:first_marker].strip(), calls=calls
        )

    def _append_stream_call(
        self, parsed: dict[str, Any], item: ToolCallItem
    ) -> ToolCallItem:
        self.current_tool_id += 1
        arguments = parsed.get("arguments", parsed.get("parameters", {})) or {}
        serialized = json.dumps(arguments, ensure_ascii=False)
        self.prev_tool_call_arr.append(
            {"name": parsed.get("name"), "arguments": arguments}
        )
        self.streamed_args_for_tool.append(serialized)
        item.tool_index = self.current_tool_id
        item.parameters = serialized
        return item

    def _emit_stream_block(
        self,
        parsed_calls: list[dict[str, Any]],
        content: str,
        tools: list[Tool],
        normal_parts: list[str],
        calls: list[ToolCallItem],
    ) -> None:
        try:
            if not parsed_calls:
                raise ValueError("dots tool-call block contains no invoke")
            block_calls: list[ToolCallItem] = []
            for index, parsed in enumerate(parsed_calls):
                validated = self.parse_base_json(parsed, tools)
                if index == 0 and self.current_tool_name_sent and validated:
                    item = validated[0]
                    arguments = item.parameters or ""
                    streamed = self.streamed_args_for_tool[self.current_tool_id]
                    remaining = arguments.removeprefix(streamed)
                    if remaining:
                        block_calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=remaining,
                            )
                        )
                    self.prev_tool_call_arr[self.current_tool_id] = parsed
                    self.streamed_args_for_tool[self.current_tool_id] = arguments
                else:
                    block_calls.extend(
                        self._append_stream_call(parsed, item) for item in validated
                    )
            if block_calls:
                calls.extend(block_calls)
            elif not self.current_tool_name_sent:
                normal_parts.append(content.strip())
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("Failed to parse streamed dots tool call: %s", exc)
            normal_parts.append(content.strip())

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """Buffer incomplete XML and emit every complete call in the new data."""
        self._buffer += new_text
        normal_parts: list[str] = []
        calls: list[ToolCallItem] = []

        while self._buffer:
            marker_index = self._buffer.find(self.bot_token)
            if marker_index == -1:
                partial_len = self._ends_with_partial_token(
                    self._buffer, self.bot_token
                )
                if partial_len:
                    normal_parts.append(self._buffer[:-partial_len])
                    self._buffer = self._buffer[-partial_len:]
                else:
                    normal_parts.append(self._buffer)
                    self._buffer = ""
                normal_parts = [
                    part.replace(self.eot_token, "") for part in normal_parts
                ]
                break

            if marker_index > 0:
                normal_parts.append(self._buffer[:marker_index])
                self._buffer = self._buffer[marker_index:]

            content_start = len(self.bot_token)
            stripped = self._buffer[content_start:].lstrip()
            if stripped.startswith("<invoke") or "<invoke".startswith(stripped):
                if not stripped:
                    break
                try:
                    parsed_calls, end_pos = self._parse_structural_block(
                        self._buffer, content_start, tools
                    )
                except _IncompleteBlock:
                    break
                except _MalformedBlock:
                    parsed_calls = None
                if parsed_calls is not None:
                    content = self._buffer[
                        content_start : end_pos - len(self.eot_token)
                    ]
                    self._buffer = self._buffer[end_pos:]
                    self._emit_stream_block(
                        parsed_calls, content, tools, normal_parts, calls
                    )
                    self.current_tool_name_sent = False
                    continue
                # Malformed XML falls through to the legacy handling below.

            end_index = self._buffer.find(self.eot_token, len(self.bot_token))
            if end_index == -1:
                self._stream_complete_json_body(tools, calls)
                break

            content = self._buffer[len(self.bot_token) : end_index]
            self._buffer = self._buffer[end_index + len(self.eot_token) :]
            try:
                parsed_calls = self._parse_block(content, tools)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                logger.warning("Failed to parse streamed dots tool call: %s", exc)
                normal_parts.append(content.strip())
            else:
                self._emit_stream_block(
                    parsed_calls, content, tools, normal_parts, calls
                )

            self.current_tool_name_sent = False

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)

    def _stream_complete_json_body(
        self, tools: list[Tool], calls: list[ToolCallItem]
    ) -> None:
        """Emit a complete JSON body while its closing XML tag is pending."""
        content = self._buffer[len(self.bot_token) :].strip()
        if not content or not _is_complete_json(content):
            return

        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return
        if not isinstance(parsed, dict):
            return

        validated = self.parse_base_json(parsed, tools)
        if not validated:
            return

        item = validated[0]
        arguments = item.parameters or ""
        if not self.current_tool_name_sent:
            self.current_tool_id += 1
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=item.name,
                    parameters="",
                )
            )
            self.prev_tool_call_arr.append(
                {"name": item.name, "arguments": parsed.get("arguments", {})}
            )
            self.streamed_args_for_tool.append("")
            self.current_tool_name_sent = True

        streamed = self.streamed_args_for_tool[self.current_tool_id]
        argument_diff = arguments.removeprefix(streamed)
        if argument_diff:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=None,
                    parameters=argument_diff,
                )
            )
            self.streamed_args_for_tool[self.current_tool_id] += argument_diff

    def flush_pending_normal_text(self) -> str:
        """Flush a partial opening marker as plain text at end of stream."""
        if not self._buffer or self.bot_token in self._buffer:
            return ""

        normal_text = self._buffer.replace(self.eot_token, "")
        self._buffer = ""
        return normal_text

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        # Kept for the detector interface. It is not used while structural tags
        # are disabled for dots' mixed XML/JSON format.
        return lambda name: StructureInfo(
            begin=f'{self.bot_token}{{"name": "{name}", "arguments": ',
            end=f"}}{self.eot_token}",
            trigger=self.bot_token,
        )
