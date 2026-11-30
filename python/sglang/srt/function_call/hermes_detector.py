import json
import logging
from json.decoder import WHITESPACE
from typing import List, Optional

from partial_json_parser.core.exceptions import MalformedJSON
from partial_json_parser.core.options import Allow

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import _partial_json_loads

logger = logging.getLogger(__name__)


class HermesDetector(BaseFormatDetector):
    """
    Detector for Hermes tool call format.

    Format:
        <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self._normal_text_buffer = ""

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    @staticmethod
    def _raw_decode_at(decoder: json.JSONDecoder, text: str, start: int):
        """Decode one JSON value at ``start``, skipping leading whitespace.

        ``JSONDecoder.raw_decode`` does not skip whitespace. Hermes calls are
        often ``<tool_call>\\n{...}\\n</tool_call>``.
        """
        idx = WHITESPACE.match(text, start).end()
        return decoder.raw_decode(text, idx)

    def _malformed_span_end(
        self, text: str, start: int, *, allow_unclosed: bool
    ) -> Optional[int]:
        """End index of a call whose JSON failed, scanning forward once.

        The span stops at the closer or at the next call marker, whichever
        comes first. ``</tool_call>`` inside a successfully decoded string is
        not this path: ``raw_decode`` consumes it before the closer is checked.
        While streaming, an unclosed span stays buffered until a marker arrives.
        """
        eot_at = text.find(self.eot_token, start)
        next_bot = text.find(self.bot_token, start)
        if eot_at == -1 and next_bot == -1:
            return len(text) if allow_unclosed else None
        if eot_at != -1 and (next_bot == -1 or eot_at < next_bot):
            return eot_at + len(self.eot_token)
        return next_bot

    def _finished_malformed_end(self, text: str) -> Optional[int]:
        """End index of a finished malformed call at ``text``, else None.

        Incomplete JSON returns None so the streaming parser can keep waiting.
        """
        if not text.startswith(self.bot_token):
            return None
        json_start = len(self.bot_token)
        try:
            self._raw_decode_at(json.JSONDecoder(), text, json_start)
        except json.JSONDecodeError:
            pass
        else:
            return None
        try:
            # A prefix of real JSON (including a closer inside an open string)
            # is incomplete, not malformed.
            _partial_json_loads(text[json_start:], Allow.ALL)
        except (MalformedJSON, json.JSONDecodeError):
            return self._malformed_span_end(text, json_start, allow_unclosed=False)
        return None

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        Each ``<tool_call>`` is scanned with ``JSONDecoder.raw_decode``, which
        treats a literal ``</tool_call>`` inside a string as data. The closer
        is required after that value. A span that fails stays in ``normal_text``
        and does not drop calls decoded from the other spans.
        """
        bot_at = text.find(self.bot_token)
        if bot_at == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        decoder = json.JSONDecoder()
        calls = []
        bad_parts: List[str] = []
        pos = bot_at
        while pos < len(text):
            start = text.find(self.bot_token, pos)
            if start == -1:
                break
            json_start = start + len(self.bot_token)
            try:
                parsed, end = self._raw_decode_at(decoder, text, json_start)
            except json.JSONDecodeError as exc:
                logger.error(f"Error in detect_and_parse: {exc}")
                bad_end = self._malformed_span_end(
                    text, json_start, allow_unclosed=True
                )
                bad_parts.append(text[start:bad_end])
                pos = bad_end
                continue

            tail = text[end:]
            gap = len(tail) - len(tail.lstrip())
            if not tail.lstrip().startswith(self.eot_token):
                logger.error(
                    "Error in detect_and_parse: tool call JSON is not closed "
                    f"by {self.eot_token}"
                )
                bad_end = self._malformed_span_end(text, end, allow_unclosed=True)
                bad_parts.append(text[start:bad_end])
                pos = bad_end
                continue

            call_end = end + gap + len(self.eot_token)
            try:
                calls.extend(self.parse_base_json(parsed, tools))
            except Exception as exc:
                logger.error(f"Error in detect_and_parse: {exc}")
                bad_parts.append(text[start:call_end])
            pos = call_end

        leading = text[:bot_at].strip()
        return StreamingParseResult(
            normal_text=leading + "".join(bad_parts), calls=calls
        )

    def _clean_normal_text(self, text: str) -> str:
        if not text:
            return text

        self._normal_text_buffer += text

        if self.eot_token in self._normal_text_buffer:
            cleaned = self._normal_text_buffer.replace(self.eot_token, "")
            self._normal_text_buffer = ""
            return cleaned

        partial_len = self._ends_with_partial_token(
            self._normal_text_buffer, self.eot_token
        )
        if partial_len:
            safe_text = self._normal_text_buffer[:-partial_len]
            self._normal_text_buffer = self._normal_text_buffer[-partial_len:]
            return safe_text

        cleaned = self._normal_text_buffer
        self._normal_text_buffer = ""
        return cleaned

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming parsing: handle normal text, partial tags, and tool calls.
        """
        self._buffer += new_text
        return self._parse_buffered(tools)

    def _parse_buffered(self, tools: List[Tool]) -> StreamingParseResult:
        current_text = self._buffer

        if self.bot_token not in current_text:
            partial_len = self._ends_with_partial_token(current_text, self.bot_token)
            if partial_len:
                safe_text = current_text[:-partial_len]
                self._buffer = current_text[-partial_len:]
            else:
                safe_text = current_text
                self._buffer = ""
            return StreamingParseResult(normal_text=self._clean_normal_text(safe_text))

        bot_pos = current_text.find(self.bot_token)
        if bot_pos > 0:
            # The closer of the previous call sits in front of the next marker
            # when several calls arrive in one chunk. It is markup, not content.
            normal_text = current_text[:bot_pos].replace(self.eot_token, "")
            self._buffer = current_text[bot_pos:]
            return StreamingParseResult(normal_text=normal_text)

        bad_end = self._finished_malformed_end(current_text)
        if bad_end is not None:
            bad = current_text[:bad_end]
            self._buffer = current_text[bad_end:]
            logger.error("Error in parse_streaming_increment: malformed tool call")
            rest = self._parse_buffered(tools)
            rest.normal_text = bad + rest.normal_text
            return rest

        result = super().parse_streaming_increment(new_text="", tools=tools)
        if result.normal_text:
            result.normal_text = self._clean_normal_text(result.normal_text)
        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>{"name":"' + name + '", "arguments":',
            end="}</tool_call>",
            trigger="<tool_call>",
        )
