"""Parser for Solar Open's tool-call groups and model-generated IDs."""

import json
import re
from typing import Optional

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    ToolCallParseError,
)

_GROUP_START = "<|tool_calls|>"
_GROUP_END = "<|calls|>"
_CALL_START = "<|tool_call:begin|>"
_CALL_END = "<|tool_call:end|>"
_CALL_NAME = "<|tool_call:name|>"
_CALL_ARGS = "<|tool_call:args|>"
_ID_PATTERN = re.compile(r"[a-z0-9]{10}")


def _has_call_end(buffer: str) -> bool:
    """Find a close marker that is not part of a quoted JSON argument."""
    header, _, arguments = buffer.partition(_CALL_ARGS)
    if _CALL_END in header:
        return True

    in_string = escaped = False
    for index, char in enumerate(arguments):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif arguments.startswith(_CALL_END, index):
            return True
    return False


class SolarOpenDetector(BaseFormatDetector):
    """Emit each complete JSON-object call atomically across split markers."""

    def __init__(self):
        super().__init__()
        self.bot_token = _GROUP_START
        self.eot_token = _GROUP_END
        self._inside_group = False
        self._after_bare_call = False
        self._seen_ids: set[str] = set()
        self._group_has_call = False
        self.parse_error: Optional[ToolCallParseError] = None

    def has_tool_call(self, text: str) -> bool:
        return _GROUP_START in text or _CALL_START in text

    def supports_structural_tag(self) -> bool:
        # The checkpoint's native tags have a model-generated ID before the
        # function name. Required/named choices may use the JSON fallback.
        return False

    def structure_info(self):
        raise NotImplementedError("Solar Open native grammar is not implemented")

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        stream = type(self)()
        results = [*stream.parse_streaming_segments(text, tools), stream.finish(tools)]
        self.parse_error = stream.parse_error
        return StreamingParseResult(
            normal_text="".join(result.normal_text for result in results),
            calls=[call for result in results for call in result.calls],
        )

    def _set_error(self, message: str, *, incomplete: bool = False):
        self.parse_error = self.parse_error or ToolCallParseError(
            message,
            error_type="incomplete_tool_call" if incomplete else "malformed_tool_call",
        )

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        if self._after_bare_call:
            tail = self._buffer.lstrip()
            # Bare calls may end at the same EOS marker as a group. Only
            # consume it if it directly follows the call, allowing whitespace.
            if tail.startswith(_GROUP_END):
                self._after_bare_call = False
                self._buffer = tail[len(_GROUP_END) :]
                return StreamingParseResult()
            if _GROUP_END.startswith(tail):
                return StreamingParseResult()
            self._after_bare_call = False
        if not self._inside_group:
            openers = (_GROUP_START, _CALL_START)
            starts = [self._buffer.find(marker) for marker in openers]
            start = min((pos for pos in starts if pos >= 0), default=-1)
            if start < 0:
                # Hold only the longest suffix that may complete the opener.
                hold = max(
                    (
                        n
                        for marker in openers
                        for n in range(1, len(marker))
                        if self._buffer.endswith(marker[:n])
                    ),
                    default=0,
                )
                end = len(self._buffer) - hold
                result = StreamingParseResult(normal_text=self._buffer[:end])
                self._buffer = self._buffer[end:]
                return result
            if start:
                result = StreamingParseResult(normal_text=self._buffer[:start])
                self._buffer = self._buffer[start:]
                return result
            if self._buffer.startswith(_GROUP_START):
                self._inside_group = True
                self._group_has_call = False
                self._buffer = self._buffer[len(_GROUP_START) :]
                return StreamingParseResult()
            # The checkpoint's tool instructions also describe bare call
            # blocks; its reference parser accepts them without a group opener.

        if self._inside_group:
            # Formatting whitespace inside the group is not assistant content.
            self._buffer = self._buffer.lstrip()
            if self._buffer.startswith(_GROUP_END):
                self._buffer = self._buffer[len(_GROUP_END) :]
                self._inside_group = False
                if not self._group_has_call:
                    self._set_error("Empty Solar Open tool call group")
                return StreamingParseResult()
        if not self._buffer.startswith(_CALL_START):
            return StreamingParseResult()
        call_id, name_marker, rest = self._buffer[len(_CALL_START) :].partition(
            _CALL_NAME
        )
        if not name_marker:
            return StreamingParseResult()
        name, args_marker, args_text = rest.partition(_CALL_ARGS)
        if not args_marker:
            return StreamingParseResult()
        args_text = args_text.lstrip()
        try:
            arguments, end = json.JSONDecoder().raw_decode(args_text)
        except json.JSONDecodeError:
            # A subsequent chunk may complete the object. At stream end, a
            # complete close marker distinguishes malformed from incomplete.
            return StreamingParseResult()
        tail = args_text[end:].lstrip()
        if not tail.startswith(_CALL_END):
            return StreamingParseResult()
        self._buffer = tail[len(_CALL_END) :]
        if self._inside_group:
            self._group_has_call = True
        else:
            self._after_bare_call = True

        if (
            not isinstance(arguments, dict)
            or not _ID_PATTERN.fullmatch(call_id)
            or not name
        ):
            self._set_error("Malformed Solar Open tool call")
            return StreamingParseResult()
        if call_id in self._seen_ids:
            self._set_error("Duplicate Solar Open tool-call ID")
            return StreamingParseResult()
        self._seen_ids.add(call_id)
        if self._drops_undefined_tool(name, tools):
            return StreamingParseResult()
        self.current_tool_id += 1
        parameters = json.dumps(arguments, ensure_ascii=False)
        self.prev_tool_call_arr.append({"name": name, "arguments": arguments})
        self.streamed_args_for_tool.append(parameters)
        return StreamingParseResult(
            calls=[
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=name,
                    parameters=parameters,
                    tool_call_id=call_id,
                )
            ]
        )

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        if not self._inside_group and not self._buffer.startswith(_CALL_START):
            tail = self._buffer.lstrip()
            normal_text = self._buffer
            if self._after_bare_call and tail and _GROUP_END.startswith(tail):
                normal_text = ""
            self._buffer = ""
            return StreamingParseResult(normal_text=normal_text)
        # The public generation_config uses <|calls|> as an EOS token. It may
        # be removed from the decoded output after the final complete call.
        if self._buffer.strip() and not _GROUP_END.startswith(self._buffer.strip()):
            self._set_error(
                "Unparsed Solar Open tool call",
                incomplete=not _has_call_end(self._buffer),
            )
        elif not self._group_has_call:
            self._set_error("Empty Solar Open tool call group", incomplete=True)
        self._buffer = ""
        return StreamingParseResult()
