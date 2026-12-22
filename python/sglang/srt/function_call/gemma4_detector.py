import json
import logging
import math
import re
from enum import Enum, auto
from typing import List, Optional

import regex

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)

# Gemma4 special tokens for tool calls
TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
STRING_DELIM = '<|"|>'
_VALUE_BOUNDARY = re.compile(r":|" + re.escape(STRING_DELIM))

_SHORT_OPENER = r"(?P<short><)call:(?P<name>[\w.-]+)\{"
_TOOL_START = regex.compile(regex.escape(TOOL_CALL_START) + "|" + _SHORT_OPENER)
_SHORT_LINE_START = regex.compile("^" + _SHORT_OPENER, regex.MULTILINE)
_ARGUMENT_START = regex.compile(r"\s*(?:\}|[\w.-]+\s*:)")


class _ShortenedToolCall(Enum):
    INCOMPLETE = auto()
    LITERAL = auto()
    CONFIRMED = auto()


def _classify_shortened_tool_call(text: str, args_start: int) -> _ShortenedToolCall:
    if not _ARGUMENT_START.match(text, args_start, partial=True):
        return _ShortenedToolCall.LITERAL

    end = text.find(TOOL_CALL_END, args_start)
    body = text[args_start:] if end == -1 else text[args_start:end]
    if TOOL_CALL_START in body:
        return _ShortenedToolCall.LITERAL

    brace = _find_matching_brace(body) if "}" in body else -1
    if brace == -1:
        return (
            _ShortenedToolCall.INCOMPLETE if end == -1 else _ShortenedToolCall.LITERAL
        )

    suffix = body[brace + 1 :].lstrip()
    if end == -1 and TOOL_CALL_END.startswith(suffix):
        return _ShortenedToolCall.INCOMPLETE
    if suffix:
        return _ShortenedToolCall.LITERAL

    args = body[:brace]
    if args.strip() and not _parse_gemma4_args(args):
        return _ShortenedToolCall.LITERAL
    return _ShortenedToolCall.CONFIRMED


def _next_tool_start(
    text: str,
    tools: List[Tool],
    pos: int,
    *,
    streaming: bool = False,
    at_call_boundary: bool,
) -> tuple[int, Optional[int]]:
    if text.find("<", pos) == -1:
        return len(text), None

    for match in _TOOL_START.finditer(text, pos, partial=streaming):
        start = match.start()
        inline = not at_call_boundary if start == pos else text[start - 1] != "\n"
        if match.partial:
            if inline and not TOOL_CALL_START.startswith(text[start:]):
                continue
            return start, None

        name = match["name"]
        if name is None:
            return match.span()
        if inline or not any(tool.function.name == name for tool in tools):
            continue

        status = _classify_shortened_tool_call(text, match.end())
        if status is _ShortenedToolCall.CONFIRMED:
            return match.span("short")
        if streaming and status is _ShortenedToolCall.INCOMPLETE:
            return start, None

    return len(text), None


def _skip_delimited_string(text: str, pos: int) -> int:
    """Skip a quoted string or a lone closing delimiter after a bare value."""
    previous = pos - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    start = pos + len(STRING_DELIM)
    if previous >= 0 and text[previous] not in ":[,{":
        return start
    end = text.find(STRING_DELIM, start)
    return len(text) if end == -1 else end + len(STRING_DELIM)


def _parse_gemma4_value(value_str: str) -> object:
    """Parse a single Gemma4 value (after key:) into a Python object."""
    value_str = value_str.strip()
    if not value_str:
        return value_str
    if value_str.endswith(STRING_DELIM):
        return value_str.removesuffix(STRING_DELIM).rstrip()

    # Boolean
    if value_str == "true":
        return True
    if value_str == "false":
        return False
    if value_str == "null":
        return None

    # Number (int or float, including exponent notation)
    try:
        if "." in value_str or ("e" in value_str.lower() and "_" not in value_str):
            number = float(value_str)
            # An out-of-range literal such as 1e999 overflows to inf, which
            # json.dumps would serialize as the invalid JSON token Infinity.
            return number if math.isfinite(number) else value_str
        return int(value_str)
    except ValueError:
        pass

    # Bare string (no <|"|> delimiters)
    return value_str


def _parse_gemma4_array(arr_str: str) -> list:
    """Parse a Gemma4 array content string into a Python list."""
    items: list = []
    i = 0
    n = len(arr_str)

    while i < n:
        while i < n and arr_str[i] in (" ", ",", "\n", "\t"):
            i += 1
        if i >= n:
            break

        # String element
        if arr_str[i : i + len(STRING_DELIM)] == STRING_DELIM:
            i += len(STRING_DELIM)
            end_pos = arr_str.find(STRING_DELIM, i)
            if end_pos == -1:
                items.append(arr_str[i:])
                break
            items.append(arr_str[i:end_pos])
            i = end_pos + len(STRING_DELIM)

        # Nested object
        elif arr_str[i] == "{":
            depth = 1
            obj_start = i + 1
            i += 1
            while i < n and depth > 0:
                if arr_str[i : i + len(STRING_DELIM)] == STRING_DELIM:
                    i = _skip_delimited_string(arr_str, i)
                    continue
                if arr_str[i] == "{":
                    depth += 1
                elif arr_str[i] == "}":
                    depth -= 1
                i += 1
            obj_end = i - 1 if depth == 0 else i
            items.append(_parse_gemma4_args(arr_str[obj_start:obj_end]))

        # Nested array
        elif arr_str[i] == "[":
            depth = 1
            sub_start = i + 1
            i += 1
            while i < n and depth > 0:
                if arr_str[i] == "[":
                    depth += 1
                elif arr_str[i] == "]":
                    depth -= 1
                i += 1
            sub_end = i - 1 if depth == 0 else i
            items.append(_parse_gemma4_array(arr_str[sub_start:sub_end]))

        # Bare value
        else:
            val_start = i
            # The enclosing brackets are already stripped. A stray closing
            # bracket can belong to a malformed bare element.
            while i < n and arr_str[i] != ",":
                i += 1
            items.append(_parse_gemma4_value(arr_str[val_start:i]))

    return items


def _parse_gemma4_args(args_str: str) -> dict:
    """Parse Gemma4's custom key:value format into a Python dict."""
    if not args_str or not args_str.strip():
        return {}

    result: dict = {}
    i = 0
    n = len(args_str)

    while i < n:
        # Skip whitespace and commas
        while i < n and args_str[i] in (" ", ",", "\n", "\t"):
            i += 1
        if i >= n:
            break

        # Parse key (unquoted, ends at ':')
        key_start = i
        while i < n and args_str[i] != ":":
            i += 1
        if i >= n:
            break
        key = args_str[key_start:i].strip()
        i += 1  # skip ':'

        # Parse value
        if i >= n:
            result[key] = ""
            break

        # Skip whitespace after ':'
        while i < n and args_str[i] in (" ", "\n", "\t"):
            i += 1
        if i >= n:
            result[key] = ""
            break

        # String value: <|"|>...<|"|>
        if args_str[i : i + len(STRING_DELIM)] == STRING_DELIM:
            i += len(STRING_DELIM)
            val_start = i
            end_pos = args_str.find(STRING_DELIM, i)
            if end_pos == -1:
                # Unterminated string — take rest
                result[key] = args_str[val_start:]
                break
            result[key] = args_str[val_start:end_pos]
            i = end_pos + len(STRING_DELIM)

        # Nested object: {...}
        elif args_str[i] == "{":
            depth = 1
            obj_start = i + 1
            i += 1
            while i < n and depth > 0:
                if args_str[i : i + len(STRING_DELIM)] == STRING_DELIM:
                    i = _skip_delimited_string(args_str, i)
                    continue
                if args_str[i] == "{":
                    depth += 1
                elif args_str[i] == "}":
                    depth -= 1
                i += 1
            obj_end = i - 1 if depth == 0 else i
            result[key] = _parse_gemma4_args(args_str[obj_start:obj_end])

        # Array: [...]
        elif args_str[i] == "[":
            depth = 1
            arr_start = i + 1
            i += 1
            while i < n and depth > 0:
                if args_str[i : i + len(STRING_DELIM)] == STRING_DELIM:
                    i = _skip_delimited_string(args_str, i)
                    continue
                if args_str[i] == "[":
                    depth += 1
                elif args_str[i] == "]":
                    depth -= 1
                i += 1
            arr_end = i - 1 if depth == 0 else i
            result[key] = _parse_gemma4_array(args_str[arr_start:arr_end])

        # Bare value (number, boolean, etc.)
        else:
            val_start = i
            # args_str never holds its own closing brace, so a bracket or brace
            # here is part of a bare string.
            while i < n and args_str[i] != ",":
                i += 1
            if i < n and args_str[i] == ",":
                # A lone closing delimiter can mark a string containing commas.
                boundary = _VALUE_BOUNDARY.search(args_str, i)
                if boundary is not None and boundary.group() == STRING_DELIM:
                    i = max(i, boundary.end())
            result[key] = _parse_gemma4_value(args_str[val_start:i])

    return result


def _find_matching_brace(text: str) -> int:
    """Find index of matching '}' in text, respecting STRING_DELIM and nesting.

    Assumes text starts just after the opening '{'.
    Returns index of closing brace, or -1 if not found (incomplete).
    """
    depth = 1
    i = 0
    n = len(text)
    while i < n and depth > 0:
        if text.startswith(STRING_DELIM, i):
            i = _skip_delimited_string(text, i)
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return (i - 1) if depth == 0 else -1


def _extract_arguments(text: str, *, block_closed: bool) -> Optional[tuple[str, int]]:
    """Return the arguments and consumed length within the current tool block."""
    match_idx = _find_matching_brace(text)
    if match_idx != -1:
        return text[:match_idx], match_idx + 1
    if block_closed:
        return text.rstrip().removesuffix("}"), len(text)
    return None


class Gemma4Detector(BaseFormatDetector):
    def __init__(self):
        super().__init__()
        self.tool_call_start_token = TOOL_CALL_START
        self.tool_call_end_token = TOOL_CALL_END

        # Streaming state
        self._at_call_boundary = True
        self.parsed_pos: int = 0
        self.is_inside_tool_call: bool = False
        self.current_func_name: Optional[str] = None
        # Before a call is parsed, a non-"call:" body makes the marker literal.
        self.call_parsed_in_block: bool = False

    @staticmethod
    def _extract_tool_calls(
        text: str, tools: List[Tool]
    ) -> tuple[str, list[tuple[str, str]]]:
        """Return text outside tool blocks and the parsed (name, arguments) pairs."""
        normal_text = []
        results = []
        search_from = 0
        at_call_boundary = True
        while True:
            start, body_start = _next_tool_start(
                text, tools, search_from, at_call_boundary=at_call_boundary
            )
            if body_start is None:
                normal_text.append(text[search_from:])
                break
            normal_text.append(text[search_from:start])
            end = text.find(TOOL_CALL_END, start)
            inner = text[body_start : end if end != -1 else None].lstrip(" \n\t")
            # Only "call:..." (or its unclosed prefix) opens a block;
            # otherwise the marker is literal text.
            is_tool_call = inner.startswith("call:") or (
                end == -1 and "call:".startswith(inner)
            )
            if not is_tool_call:
                normal_text.append(TOOL_CALL_START)
                at_call_boundary = False
                search_from = start + len(TOOL_CALL_START)
                continue
            if inner.startswith("call:"):
                brace = inner.find("{")
                if brace != -1:
                    func_name = inner[5:brace]
                    args_content = inner[brace + 1 :]
                    parsed = _extract_arguments(args_content, block_closed=end != -1)
                    if parsed is not None:
                        args_str, _ = parsed
                        results.append((func_name, args_str))
            # An unclosed block (output cut by max_tokens) is dropped from the text
            # unless its arguments are complete, as streaming does.
            if end == -1:
                break
            at_call_boundary = True
            search_from = end + len(TOOL_CALL_END)
        return "".join(normal_text), results

    def has_tool_call(self, text: str) -> bool:
        if TOOL_CALL_START in text:
            return True
        end = text.rfind(TOOL_CALL_END)
        return end != -1 and _SHORT_LINE_START.search(text, endpos=end) is not None

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        calls = []
        try:
            normal_text, matches = self._extract_tool_calls(text, tools)
            if not matches:
                return StreamingParseResult(normal_text=normal_text)

            tool_indices = self._get_tool_indices(tools)
            for func_name, args_str in matches:
                arguments = _parse_gemma4_args(args_str)
                calls.append(
                    ToolCallItem(
                        tool_index=tool_indices.get(func_name, -1),
                        name=func_name,
                        parameters=json.dumps(arguments, ensure_ascii=False),
                    )
                )

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except (ValueError, IndexError, TypeError, KeyError) as e:
            logger.error(f"Error in detect_and_parse: {e}", exc_info=True)
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        segments = self.parse_streaming_segments(new_text, tools)
        if len(segments) == 1:
            return segments[0]
        return StreamingParseResult(
            normal_text="".join(segment.normal_text for segment in segments),
            calls=[call for segment in segments for call in segment.calls],
        )

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        self._buffer += new_text
        segments = [StreamingParseResult()]

        def append_text(text: str) -> None:
            if segments[-1].calls:
                segments.append(StreamingParseResult())
            segments[-1].normal_text += text
            self._at_call_boundary = text.endswith("\n")

        try:
            while True:
                current_slice = self._buffer[self.parsed_pos :]
                if not current_slice:
                    break

                if not self.is_inside_tool_call:
                    start, body_start = _next_tool_start(
                        self._buffer,
                        tools,
                        self.parsed_pos,
                        streaming=True,
                        at_call_boundary=self._at_call_boundary,
                    )
                    if start > self.parsed_pos:
                        append_text(self._buffer[self.parsed_pos : start])
                    if body_start is None:
                        self.parsed_pos = start
                        break
                    self.parsed_pos = body_start
                    self.is_inside_tool_call = True
                    self.call_parsed_in_block = False
                    continue
                else:
                    # Inside tool call block

                    if current_slice.startswith(self.tool_call_end_token) and (
                        self.current_func_name or self.call_parsed_in_block
                    ):
                        self.parsed_pos += len(self.tool_call_end_token)
                        self._at_call_boundary = True
                        self.is_inside_tool_call = False
                        self.current_func_name = None
                        self.call_parsed_in_block = False
                        continue

                    if not self.current_func_name and (not self.call_parsed_in_block):
                        # Same rule as _extract_tool_calls; whitespace stays
                        # unconsumed for a literal marker.
                        body = current_slice.lstrip(" \n\t")
                        if not body:
                            break
                        if body.startswith(self.tool_call_end_token):
                            append_text(TOOL_CALL_START)
                            self.is_inside_tool_call = False
                            continue
                        if body.startswith("call:"):
                            brace_pos = body.find("{")
                            if brace_pos == -1:
                                # Incomplete call:name{
                                break
                            func_name = body[5:brace_pos]
                            self.current_tool_id += 1
                            self.current_func_name = func_name
                            self.current_tool_name_sent = True
                            segments[-1].calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id,
                                    name=func_name,
                                    parameters="",
                                )
                            )
                            self.parsed_pos += (
                                len(current_slice) - len(body) + brace_pos + 1
                            )
                            continue
                        if "call:".startswith(
                            body
                        ) or self.tool_call_end_token.startswith(body):
                            break
                        append_text(TOOL_CALL_START)
                        self.is_inside_tool_call = False
                        continue
                    elif not self.current_func_name:
                        # Skip junk after a parsed call, allowing another call.
                        if current_slice[0] in (" ", "\n", "\t"):
                            self.parsed_pos += 1
                            continue

                        if current_slice.startswith("call:"):
                            brace_pos = current_slice.find("{")
                            if brace_pos != -1:
                                func_name = current_slice[5:brace_pos]
                                self.current_tool_id += 1
                                self.current_func_name = func_name
                                self.current_tool_name_sent = True

                                segments[-1].calls.append(
                                    ToolCallItem(
                                        tool_index=self.current_tool_id,
                                        name=func_name,
                                        parameters="",
                                    )
                                )
                                self.parsed_pos += brace_pos + 1
                                continue
                            else:
                                # Incomplete call:name{
                                break
                        else:
                            # Check for partial matches
                            if "call:".startswith(
                                current_slice
                            ) or self.tool_call_end_token.startswith(current_slice):
                                break

                            # Unexpected content, skip
                            self.parsed_pos += 1
                            continue
                    else:
                        end = current_slice.find(self.tool_call_end_token)
                        block_closed = end != -1
                        args_content = (
                            current_slice[:end] if block_closed else current_slice
                        )
                        parsed = _extract_arguments(
                            args_content, block_closed=block_closed
                        )
                        if parsed is None:
                            break

                        args_str, consumed = parsed
                        arguments = _parse_gemma4_args(args_str)
                        segments[-1].calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                parameters=json.dumps(arguments, ensure_ascii=False),
                            )
                        )
                        self.parsed_pos += consumed
                        self.current_func_name = None
                        self.call_parsed_in_block = True

        except (ValueError, IndexError, TypeError, KeyError) as e:
            logger.error(f"Error in parse_streaming_increment: {e}", exc_info=True)
            # Reset parser state to prevent corruption
            self.is_inside_tool_call = False
            self.current_func_name = None
            self.call_parsed_in_block = False
            self._buffer = ""
            self.parsed_pos = 0

        if self.parsed_pos > 0:
            self._buffer = self._buffer[self.parsed_pos :]
            self.parsed_pos = 0

        return segments

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Release text held while waiting for a possible opening marker."""
        if not self.is_inside_tool_call:
            text = self._buffer
        elif not self.current_func_name and not self.call_parsed_in_block:
            # Drop a truncated call; release a held literal mention.
            body = self._buffer.lstrip(" \n\t")
            if body and not body.startswith("call:") and (not "call:".startswith(body)):
                text = TOOL_CALL_START + self._buffer
            else:
                text = ""
        else:
            text = ""
        self._buffer = ""
        self._at_call_boundary = True
        self.parsed_pos = 0
        self.is_inside_tool_call = False
        self.current_func_name = None
        self.call_parsed_in_block = False
        return StreamingParseResult(normal_text=text)

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError
