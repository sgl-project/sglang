import functools
import json
import logging
import re
from typing import Any, List, Optional, Tuple

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)

_JSON_SCAN_OBJ_RE = re.compile(r'[\\"{}]')
_JSON_SCAN_ARR_RE = re.compile(r'[\\"\[\]]')


def _scan_json_balanced(
    text: str,
    pos: int,
    opening: str,
    depth: int,
    in_string: bool,
    escape_next: bool,
) -> Tuple[Optional[int], int, int, bool, bool]:
    """Advance a balanced JSON bracket scan from `pos` over `text`."""
    n = len(text)
    if escape_next:
        if pos >= n:
            return None, pos, depth, in_string, True
        escape_next = False
        pos += 1

    pattern = _JSON_SCAN_OBJ_RE if opening == "{" else _JSON_SCAN_ARR_RE
    while True:
        match = pattern.search(text, pos)
        if match is None:
            return None, n, depth, in_string, False
        idx = match.start()
        ch = text[idx]
        if ch == "\\":
            if idx + 1 < n:
                pos = idx + 2
            else:
                return None, n, depth, in_string, True
        elif ch == '"':
            in_string = not in_string
            pos = idx + 1
        elif in_string:
            pos = idx + 1
        elif ch == opening:
            depth += 1
            pos = idx + 1
        else:
            depth -= 1
            pos = idx + 1
            if depth == 0:
                return pos, pos, 0, in_string, False


# get_vocab() materializes the full vocab dict, and parsers are created per request.
# Keyed by tokenizer identity; tokenizers are not mutated after load.
@functools.lru_cache(maxsize=8)
def _has_args_token(tokenizer) -> bool:
    return "[ARGS]" in tokenizer.get_vocab()


# get_vocab() materializes the full vocab dict, and parsers are created per request.
# Keyed by tokenizer identity; tokenizers are not mutated after load.
@functools.lru_cache(maxsize=8)
def _has_args_token(tokenizer) -> bool:
    return "[ARGS]" in tokenizer.get_vocab()


class MistralDetector(BaseFormatDetector):
    """
    Detector for Mistral tool/function call formats.

    Supported formats:

    1) JSON-array format:
       `[TOOL_CALLS] [{"name": "...", "arguments": {...}}, ...]`

    2) Compact format (common in newer templates/models, especially in streaming):
       `[TOOL_CALLS]tool_name[ARGS]{...}`
       (also tolerates missing delimiters like `]` after `[TOOL_CALLS` and/or `[ARGS]` while streaming)

    Reference: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3?chat_template=default
    """

    def __init__(self, tokenizer=None):
        """Initialize tokens and streaming state."""
        super().__init__()
        # Canonical Mistral prefix for JSON-array tool calls.
        self.bot_token = "[TOOL_CALLS] ["
        # Common marker shared by both JSON-array and compact formats.
        self._tool_calls_marker = "[TOOL_CALLS"
        self.eot_token = "]"
        self.tool_call_separator = ", "
        # Models whose tokenizer has [ARGS] (Mistral tokenizer v11+) were trained on
        # the compact format; older ones on the JSON array. Without a tokenizer, keep
        # the JSON array.
        self._compact_format = tokenizer is not None and _has_args_token(tokenizer)
        # True between a completed JSON-array call and the bracket closing the array.
        self._array_close_pending = False
        self._reset_compact_scan()

    def _reset_compact_scan(self) -> None:
        self._compact_func_name: Optional[str] = None
        self._compact_json_start: int = -1
        self._compact_scan_pos: int = 0
        self._compact_depth: int = 0
        self._compact_in_string: bool = False
        self._compact_escape: bool = False
        self._compact_opening: str = ""
        self._compact_failed: bool = False

    def has_tool_call(self, text: str) -> bool:
        """Return True if the text contains either supported tool-call marker."""
        return self._tool_calls_marker in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: StreamingParseResult with normal text and parsed tool calls.
        """
        marker_idx = text.find(self._tool_calls_marker)
        if marker_idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_text = text[:marker_idx].strip()
        tool_part = text[marker_idx:]

        # Canonical: `[TOOL_CALLS] [{...}, ...]`
        bot_idx = tool_part.find(self.bot_token)
        if bot_idx != -1:
            json_array_str, end_idx = self._extract_json_array_span(tool_part, bot_idx)
            if not json_array_str:
                return StreamingParseResult(normal_text=normal_text, calls=[])

            calls: list = []
            try:
                function_call_arr = json.loads(json_array_str)
                if not isinstance(function_call_arr, list):
                    function_call_arr = [function_call_arr]
                calls = self.parse_base_json(function_call_arr, tools)
            except json.JSONDecodeError as e:
                logger.warning(
                    f"Failed to parse JSON part: {json_array_str}, JSON parse error: {str(e)}"
                )
            trailing_text = tool_part[end_idx:].strip()
            combined_normal = (
                (normal_text + " " + trailing_text).strip()
                if trailing_text
                else normal_text
            )
            return StreamingParseResult(normal_text=combined_normal, calls=calls)

        # Compact: `[TOOL_CALLS]tool_name[ARGS]{...}`
        # Loop to extract all consecutive compact tool calls.
        all_calls: list = []
        remaining = tool_part
        while remaining:
            parsed = self._try_parse_compact_args_format(remaining)
            if not parsed:
                break
            func_name, args_obj, consumed = parsed
            new_calls = self.parse_base_json(
                {"name": func_name, "arguments": args_obj}, tools
            )
            all_calls.extend(new_calls)
            remaining = remaining[consumed:].strip()

        if not all_calls:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        combined_normal = (
            (normal_text + " " + remaining).strip() if remaining else normal_text
        )
        return StreamingParseResult(normal_text=combined_normal, calls=all_calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming parsing for both JSON-array and compact formats.

        For the compact format, this buffers until the JSON arguments payload is complete,
        then emits two items: tool name (with empty parameters) and a full arguments JSON
        chunk (OpenAI streaming semantics).
        """
        self._buffer += new_text
        current_text = self._buffer

        # No marker: either flush as normal text or keep buffering a partial marker.
        marker_pos = current_text.find(self._tool_calls_marker)
        if marker_pos == -1:
            if not self._ends_with_partial_token(current_text, self._tool_calls_marker):
                normal_text = current_text
                self._buffer = ""
                self._reset_compact_scan()
                if self._array_close_pending and normal_text.strip():
                    self._array_close_pending = False
                    stripped = normal_text.lstrip()
                    if stripped.startswith(self.eot_token):
                        normal_text = stripped[len(self.eot_token) :]
                return StreamingParseResult(normal_text=normal_text)
            return StreamingParseResult()

        # If there's leading normal text before the marker, stream it out first.
        if marker_pos > 0:
            normal_text = current_text[:marker_pos]
            self._buffer = current_text[marker_pos:]
            self._reset_compact_scan()
            return StreamingParseResult(normal_text=normal_text)

        # Build tool indices if not already built.
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        # Try compact first; JSON-array requires `] [` and often arrives later in streaming.
        compact = self._try_parse_compact_streaming(current_text)
        if compact:
            func_name, args_obj, consumed = compact
            if func_name not in self._tool_indices:
                # Unknown tool: treat as normal text and reset state.
                normal_text = self._buffer
                self._buffer = ""
                self._reset_compact_scan()
                return StreamingParseResult(normal_text=normal_text)

            # Initialize state if this is the first tool call.
            if self.current_tool_id == -1:
                self.current_tool_id = 0
                self.prev_tool_call_arr = []
                self.streamed_args_for_tool = []

            args_json = json.dumps(args_obj, ensure_ascii=False)
            tool_id = self.current_tool_id

            # Ensure arrays are large enough.
            while len(self.prev_tool_call_arr) <= tool_id:
                self.prev_tool_call_arr.append({})
            while len(self.streamed_args_for_tool) <= tool_id:
                self.streamed_args_for_tool.append("")

            self.prev_tool_call_arr[tool_id] = {
                "name": func_name,
                "arguments": args_obj,
            }
            self.streamed_args_for_tool[tool_id] = args_json

            calls: List[ToolCallItem] = [
                ToolCallItem(tool_index=tool_id, name=func_name, parameters=""),
                ToolCallItem(tool_index=tool_id, name=None, parameters=args_json),
            ]

            # Consume parsed content from buffer.
            self._buffer = current_text[consumed:]
            self._reset_compact_scan()
            self.current_tool_id += 1
            self.current_tool_name_sent = False
            return StreamingParseResult(normal_text="", calls=calls)

        # Canonical format delegates to the BaseFormatDetector JSON streaming logic.
        if (
            self._compact_json_start == -1 or self._compact_failed
        ) and self.bot_token in current_text:
            tool_id_before = self.current_tool_id
            result = super().parse_streaming_increment(new_text="", tools=tools)
            self._reset_compact_scan()
            if tool_id_before >= 0 and self.current_tool_id > tool_id_before:
                self._array_close_pending = True
            return result

        # Otherwise, keep buffering.
        return StreamingParseResult()

    def _parse_compact_header(self, text: str, start: int) -> Optional[Tuple[str, int]]:
        n = len(text)
        i = start + len(self._tool_calls_marker)  # position after "[TOOL_CALLS"
        if i < n and text[i] == "]":
            i += 1
        while i < n and text[i].isspace():
            i += 1

        args_marker = "[ARGS"
        args_pos = text.find(args_marker, i)
        if args_pos == -1:
            return None

        func_name = text[i:args_pos].strip()
        if not func_name:
            return None

        j = args_pos + len(args_marker)
        if j < n and text[j] == "]":
            j += 1
        while j < n and text[j].isspace():
            j += 1

        if j >= n or text[j] not in "{[":
            return None
        return func_name, j

    def _try_parse_compact_streaming(self, text: str) -> Optional[Tuple[str, Any, int]]:
        if self._compact_failed:
            return None
        if self._compact_json_start == -1:
            header = self._parse_compact_header(text, 0)
            if header is None:
                return None
            func_name, json_start = header
            opening = text[json_start]
            self._compact_func_name = func_name
            self._compact_json_start = json_start
            self._compact_scan_pos = json_start
            self._compact_depth = 0
            self._compact_in_string = False
            self._compact_escape = False
            self._compact_opening = opening

        end_idx, next_pos, depth, in_string, escape_next = _scan_json_balanced(
            text,
            self._compact_scan_pos,
            self._compact_opening,
            self._compact_depth,
            self._compact_in_string,
            self._compact_escape,
        )
        self._compact_scan_pos = next_pos
        self._compact_depth = depth
        self._compact_in_string = in_string
        self._compact_escape = escape_next

        if end_idx is None:
            return None

        json_str = text[self._compact_json_start : end_idx]
        try:
            args_obj = json.loads(json_str)
        except json.JSONDecodeError:
            self._compact_failed = True
            return None

        return self._compact_func_name, args_obj, end_idx

    def _try_parse_compact_args_format(
        self, text: str
    ) -> Optional[Tuple[str, Any, int]]:
        """
        Parse the compact tool call format:
            `[TOOL_CALLS]tool_name[ARGS]{...}`

        Tolerates common streaming variants where delimiters are missing:
            `[TOOL_CALLStool_name[ARGS{...}`

        Returns:
            (tool_name, arguments_obj, consumed_end_index) if a complete JSON arguments
            payload is present; otherwise None.
        """
        start = text.find(self._tool_calls_marker)
        if start == -1:
            return None

        header = self._parse_compact_header(text, start)
        if header is None:
            return None
        func_name, j = header

        json_str, end_idx = self._extract_json_value(text, j)
        if not json_str:
            return None

        try:
            args_obj = json.loads(json_str)
        except json.JSONDecodeError:
            return None

        return func_name, args_obj, end_idx

    def _extract_json_value(
        self, text: str, json_start: int
    ) -> Tuple[Optional[str], int]:
        """
        Extract a JSON value (object or array) starting at json_start using bracket counting,
        robust to nested braces/brackets inside strings.

        Returns:
            (json_str_or_None, end_index_exclusive)
        """
        if json_start >= len(text) or text[json_start] not in "{[":
            return None, json_start

        opening = text[json_start]
        end_idx, _, _, _, _ = _scan_json_balanced(
            text, json_start, opening, 0, False, False
        )
        if end_idx is None:
            return None, json_start
        return text[json_start:end_idx], end_idx

    def _extract_json_array_span(
        self, text: str, start_idx: int
    ) -> Tuple[Optional[str], int]:
        # Start from the opening bracket after [TOOL_CALLS]
        json_start = (
            start_idx + len(self.bot_token) - 1
        )  # -1 to include the opening bracket
        end_idx, _, _, _, _ = _scan_json_balanced(
            text, json_start, "[", 0, False, False
        )
        if end_idx is None:
            return None, json_start
        return text[json_start:end_idx], end_idx

    def structure_info(self) -> _GetInfoFunc:
        if self._compact_format:
            # `[TOOL_CALLS]name[ARGS]{...}` has no closing marker; repeated calls
            # parse as separate calls.
            return lambda name: StructureInfo(
                begin="[TOOL_CALLS]" + name + "[ARGS]",
                end="",
                trigger="[TOOL_CALLS]",
            )
        return lambda name: StructureInfo(
            begin='[TOOL_CALLS] [{"name":"' + name + '", "arguments":',
            end="}]",
            trigger="[TOOL_CALLS]",
        )
