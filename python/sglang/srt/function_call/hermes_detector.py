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

    def _span_end(self, text: str, start: int, closed_only: bool) -> Optional[int]:
        eot_at = text.find(self.eot_token, start)
        next_bot = text.find(self.bot_token, start)
        if eot_at == -1 and next_bot == -1:
            return None if closed_only else len(text)
        if eot_at != -1 and (next_bot == -1 or eot_at < next_bot):
            return eot_at + len(self.eot_token)
        return next_bot

    def _raw_decode(self, decoder: json.JSONDecoder, text: str, start: int):
        # raw_decode does not skip the newline models put after <tool_call>.
        idx = WHITESPACE.match(text, start).end()
        return decoder.raw_decode(text, idx)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.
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
                parsed, end = self._raw_decode(decoder, text, json_start)
            except json.JSONDecodeError as exc:
                logger.error(f"Error in detect_and_parse: {exc}")
                bad_end = self._span_end(text, json_start, closed_only=False)
                bad_parts.append(text[start:bad_end])
                pos = bad_end
                continue

            tail = text[end:]
            rest = tail.lstrip()
            gap = len(tail) - len(rest)
            # </tool_call> is a stop sequence; EOS leaves only whitespace.
            if rest.startswith(self.eot_token):
                call_end = end + gap + len(self.eot_token)
            elif not rest:
                call_end = end + gap
            else:
                logger.error(
                    "Error in detect_and_parse: tool call JSON is not closed "
                    f"by {self.eot_token}"
                )
                bad_end = self._span_end(text, end, closed_only=False)
                bad_parts.append(text[start:bad_end])
                pos = bad_end
                continue

            try:
                calls.extend(self.parse_base_json(parsed, tools))
            except Exception as exc:
                logger.error(f"Error in detect_and_parse: {exc}")
                bad_parts.append(text[start:call_end])
            pos = call_end

        return StreamingParseResult(
            normal_text=text[:bot_at].strip() + "".join(bad_parts), calls=calls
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

    def _malformed_end(self, text: str) -> Optional[int]:
        if not text.startswith(self.bot_token):
            return None
        json_start = len(self.bot_token)
        try:
            self._raw_decode(json.JSONDecoder(), text, json_start)
        except json.JSONDecodeError:
            pass
        else:
            return None
        try:
            _partial_json_loads(text[json_start:], Allow.ALL)
        except (MalformedJSON, json.JSONDecodeError):
            return self._span_end(text, json_start, closed_only=True)
        return None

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
            # The tail of a split </tool_call> sits in front of this call.
            # Clean it with the parked prefix, then release any remainder:
            # the next character is "<", so a leftover prefix cannot be a closer.
            normal_text = self._clean_normal_text(current_text[:bot_pos])
            normal_text += self._normal_text_buffer
            self._normal_text_buffer = ""
            self._buffer = current_text[bot_pos:]
            return StreamingParseResult(normal_text=normal_text)

        bad_end = self._malformed_end(current_text)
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
