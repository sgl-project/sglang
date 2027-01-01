import json
import logging
import math
import re
from typing import List, Optional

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
_BRACE_OR_DELIM = re.compile(r"[{}]|" + re.escape(STRING_DELIM))


def _opens_string(text: str, pos: int, *, previous_char: str = "") -> bool:
    """Whether the delimiter at `pos` opens a string, not closes a bare value."""
    previous = pos - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    if previous >= 0:
        previous_char = text[previous]
    return not previous_char or previous_char in ":[,{"


def _skip_delimited_string(text: str, pos: int) -> int:
    """Skip a quoted string or a lone closing delimiter after a bare value."""
    start = pos + len(STRING_DELIM)
    if not _opens_string(text, pos):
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


class _ArgumentsScanner:
    """Finds where the arguments of one call end, given the text after its '{'.

    Both search offsets are relative to the unbuffered suffix.
    """

    def __init__(self):
        self._parts: list[str] = []
        self._previous_char = ""
        self._block_end_pos = 0
        self._pos = 0
        self._depth = 1
        self._in_string = False

    def save_prefix(self, text: str) -> int:
        # Keep a full marker so a split end token after arguments cannot look
        # like an empty call. Batch small chunks to bound the number of parts.
        cut = len(text) - len(TOOL_CALL_END)
        if cut < 1024:
            return 0
        part = text[:cut]
        self._parts.append(part)
        self._previous_char = part.rstrip()[-1:] or self._previous_char
        self._block_end_pos -= cut
        self._pos -= cut
        return cut

    def take_arguments(self, tail: str) -> str:
        if not self._parts:
            return tail
        self._parts.append(tail)
        args = "".join(self._parts)
        self._parts.clear()
        return args

    def find_block_end(self, text: str) -> int:
        end = text.find(TOOL_CALL_END, self._block_end_pos)
        if end == -1:
            self._block_end_pos = max(0, len(text) - len(TOOL_CALL_END) + 1)
        return end

    def find_closing_brace(self, text: str) -> int:
        while True:
            if self._in_string:
                delim = text.find(STRING_DELIM, self._pos)
                if delim == -1:
                    break
                self._pos = delim + len(STRING_DELIM)
                self._in_string = False
            match = _BRACE_OR_DELIM.search(text, self._pos)
            if match is None:
                break
            self._pos = match.end()
            if match.group() == STRING_DELIM:
                self._in_string = _opens_string(
                    text, match.start(), previous_char=self._previous_char
                )
            elif match.group() == "{":
                self._depth += 1
            else:
                self._depth -= 1
                if self._depth == 0:
                    return match.start()
        # The text may end inside a delimiter.
        self._pos = max(self._pos, len(text) - len(STRING_DELIM) + 1)
        return -1


def _extract_arguments(
    text: str, *, scanner: _ArgumentsScanner, block_closed: bool
) -> Optional[tuple[str, int]]:
    """Return the arguments and consumed length within the current tool block."""
    match_idx = scanner.find_closing_brace(text)
    if match_idx != -1:
        return scanner.take_arguments(text[:match_idx]), match_idx + 1
    if block_closed:
        return scanner.take_arguments(text).rstrip().removesuffix("}"), len(text)
    return None


class Gemma4Detector(BaseFormatDetector):
    def __init__(self):
        super().__init__()
        self.tool_call_start_token = TOOL_CALL_START
        self.tool_call_end_token = TOOL_CALL_END

        # Streaming state
        self.parsed_pos: int = 0
        self.is_inside_tool_call: bool = False
        self.current_func_name: Optional[str] = None
        self._args_scanner = _ArgumentsScanner()
        # Before a call is parsed, a non-"call:" body makes the marker literal.
        self.call_parsed_in_block: bool = False

    @staticmethod
    def _extract_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
        """Return text outside tool blocks and the parsed (name, arguments) pairs."""
        normal_text = []
        results = []
        search_from = 0
        while True:
            start = text.find(TOOL_CALL_START, search_from)
            if start == -1:
                normal_text.append(text[search_from:])
                break
            normal_text.append(text[search_from:start])
            end = text.find(TOOL_CALL_END, start)
            inner = text[
                start + len(TOOL_CALL_START) : end if end != -1 else None
            ].lstrip(" \n\t")
            # Only "call:..." (or its unclosed prefix) opens a block;
            # otherwise the marker is literal text.
            is_tool_call = inner.startswith("call:") or (
                end == -1 and "call:".startswith(inner)
            )
            if not is_tool_call:
                normal_text.append(TOOL_CALL_START)
                search_from = start + len(TOOL_CALL_START)
                continue
            if inner.startswith("call:"):
                brace = inner.find("{")
                if brace != -1:
                    func_name = inner[5:brace]
                    args_content = inner[brace + 1 :]
                    parsed = _extract_arguments(
                        args_content,
                        scanner=_ArgumentsScanner(),
                        block_closed=end != -1,
                    )
                    if parsed is not None:
                        args_str, _ = parsed
                        results.append((func_name, args_str))
            # An unclosed block (output cut by max_tokens) is dropped from the text
            # unless its arguments are complete, as streaming does.
            if end == -1:
                break
            search_from = end + len(TOOL_CALL_END)
        return "".join(normal_text), results

    def has_tool_call(self, text: str) -> bool:
        return self.tool_call_start_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        if self.tool_call_start_token not in text:
            return StreamingParseResult(normal_text=text)

        calls = []
        try:
            normal_text, matches = self._extract_tool_calls(text)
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
        self._buffer += new_text

        if not self._buffer:
            return StreamingParseResult()

        calls = []
        normal_text_chunks = []

        try:
            while True:
                current_slice = self._buffer[self.parsed_pos :]
                if not current_slice:
                    break

                if not self.is_inside_tool_call:
                    # Outside tool call block
                    next_start = current_slice.find(self.tool_call_start_token)
                    if next_start == -1:
                        # Check for partial match at the end
                        partial_len = self._ends_with_partial_token(
                            current_slice, self.tool_call_start_token
                        )
                        if partial_len > 0:
                            text_to_append = current_slice[:-partial_len]
                            if text_to_append:
                                normal_text_chunks.append(text_to_append)
                            self.parsed_pos += len(text_to_append)
                            break
                        else:
                            normal_text_chunks.append(current_slice)
                            self.parsed_pos += len(current_slice)
                            continue
                    elif next_start == 0:
                        self.parsed_pos += len(self.tool_call_start_token)
                        self.is_inside_tool_call = True
                        self.call_parsed_in_block = False
                        continue
                    else:
                        normal_text_chunks.append(current_slice[:next_start])
                        self.parsed_pos += next_start
                        continue
                else:
                    # Inside tool call block

                    if current_slice.startswith(self.tool_call_end_token) and (
                        self.current_func_name or self.call_parsed_in_block
                    ):
                        self.parsed_pos += len(self.tool_call_end_token)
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
                            normal_text_chunks.append(TOOL_CALL_START)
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
                            self._args_scanner = _ArgumentsScanner()
                            self.current_tool_name_sent = True
                            calls.append(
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
                        normal_text_chunks.append(TOOL_CALL_START)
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
                                self._args_scanner = _ArgumentsScanner()
                                self.current_tool_name_sent = True

                                calls.append(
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
                        end = self._args_scanner.find_block_end(current_slice)
                        block_closed = end != -1
                        args_content = (
                            current_slice[:end] if block_closed else current_slice
                        )
                        parsed = _extract_arguments(
                            args_content,
                            scanner=self._args_scanner,
                            block_closed=block_closed,
                        )
                        if parsed is None:
                            self.parsed_pos += self._args_scanner.save_prefix(
                                current_slice
                            )
                            break

                        args_str, consumed = parsed
                        arguments = _parse_gemma4_args(args_str)
                        calls.append(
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
            self._args_scanner = _ArgumentsScanner()
            self._buffer = ""
            self.parsed_pos = 0

        if self.parsed_pos > 0:
            self._buffer = self._buffer[self.parsed_pos :]
            self.parsed_pos = 0

        normal_text = "".join(normal_text_chunks) if normal_text_chunks else ""
        return StreamingParseResult(calls=calls, normal_text=normal_text)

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
        self._args_scanner = _ArgumentsScanner()
        self._buffer = ""
        self.parsed_pos = 0
        self.is_inside_tool_call = False
        self.current_func_name = None
        self.call_parsed_in_block = False
        return StreamingParseResult(normal_text=text)

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError
