import json
import logging
from typing import List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)


class Qwen25Detector(BaseFormatDetector):
    """
    Detector for Qwen 2.5 and Qwen 3 model function call format.

    Format Structure:
    ```
    <tool_call>\n{"name":"func1", "arguments":{...}}\n</tool_call>\n<tool_call>\n{"name":"func2", "arguments":{...}}\n</tool_call>
    ```

    Key Components:
    - Tool Call Tags: `<tool_call>` and `</tool_call>` wrap each individual call
    - Function Call Object: JSON object with "name" and "arguments" fields

    Reference: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct?chat_template=default
    """

    def __init__(self):
        """
        Initializes the detector with necessary state variables.
        """
        super().__init__()
        self.bot_token = "<tool_call>\n"
        self.eot_token = "\n</tool_call>"
        self.tool_call_separator = "\n"
        # True right after a tool-call JSON completes until its closing tag is consumed.
        self._expecting_eot = False
        # True right after a closing tag is consumed while holding inter-call whitespace.
        self._after_eot = False

    @property
    def _eot_tag(self) -> str:
        return self.eot_token.lstrip("\n")

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Qwen 2.5 format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: StreamingParseResult with normal text and parsed tool calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if idx == -1:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        # Find all <tool_call>\n...</tool_call> blocks, tolerating optional
        # whitespace/newline before the closing tag.
        decoder = json.JSONDecoder()
        eot_tag = self._eot_tag
        calls = []
        pos = idx
        while True:
            bot_idx = text.find(self.bot_token, pos)
            if bot_idx == -1:
                break
            content_start = bot_idx + len(self.bot_token)
            json_start = content_start
            while json_start < len(text) and text[json_start].isspace():
                json_start += 1
            if json_start >= len(text):
                break
            try:
                parsed_call, json_end = decoder.raw_decode(text, json_start)
            except json.JSONDecodeError as e:
                eot_idx = text.find(eot_tag, content_start)
                snippet = (
                    text[content_start:eot_idx]
                    if eot_idx != -1
                    else text[content_start:]
                )
                logger.warning(
                    f"Failed to parse JSON part: {snippet}, JSON parse error: {str(e)}"
                )
                pos = content_start
                continue

            close_pos = json_end
            while close_pos < len(text) and text[close_pos].isspace():
                close_pos += 1
            if not text.startswith(eot_tag, close_pos):
                eot_idx = text.find(eot_tag, json_end)
                if eot_idx != -1:
                    logger.warning(
                        f"Failed to parse JSON part: {text[content_start:eot_idx]}, "
                        f"unexpected trailing content before {eot_tag}"
                    )
                pos = content_start
                continue

            calls.extend(self.parse_base_json(parsed_call, tools))
            pos = close_pos + len(eot_tag)

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing for Qwen 2.5 tool calls.
        Tracks tool-call boundaries so closing tags are only consumed right after
        a completed tool call and never stripped from plain assistant text.
        """
        self._buffer += new_text
        eot_tag = self._eot_tag

        # Consume the closing tag (with optional leading whitespace/newline)
        # only when we just completed a tool call.
        if self._expecting_eot:
            stripped = self._buffer.lstrip()
            if not stripped:
                return StreamingParseResult()
            if stripped.startswith(eot_tag):
                self._buffer = stripped[len(eot_tag) :]
                self._expecting_eot = False
                self._after_eot = True
            elif eot_tag.startswith(stripped):
                # Partial closing tag at chunk boundary; wait for more text.
                return StreamingParseResult()
            else:
                # Model did not emit a closing tag after the JSON object.
                self._expecting_eot = False

        # Hold inter-call whitespace right after a closing tag until we know
        # whether another tool call or plain assistant text follows.
        if self._after_eot:
            stripped = self._buffer.lstrip()
            if not stripped:
                return StreamingParseResult()
            if stripped.startswith(self.bot_token):
                self._buffer = stripped
                self._after_eot = False
            elif self.bot_token.startswith(stripped):
                # Partial opening tag after whitespace; wait for more text.
                return StreamingParseResult()
            else:
                self._after_eot = False

        # Plain text before any tool call opener (never strips </tool_call>).
        bot_pos = self._buffer.find(self.bot_token)
        if bot_pos == -1:
            partial_len = self._ends_with_partial_token(self._buffer, self.bot_token)
            if partial_len:
                normal_text = self._buffer[:-partial_len]
                self._buffer = self._buffer[-partial_len:]
            else:
                normal_text = self._buffer
                self._buffer = ""
            return StreamingParseResult(normal_text=normal_text)

        prefix = ""
        if bot_pos > 0:
            prefix = self._buffer[:bot_pos]
            self._buffer = self._buffer[bot_pos:]

        prev_tool_id = self.current_tool_id
        prev_name_sent = self.current_tool_name_sent
        result = super().parse_streaming_increment("", tools)
        if (
            prev_name_sent
            and not self.current_tool_name_sent
            and self.current_tool_id > prev_tool_id
        ):
            self._expecting_eot = True

        if prefix:
            result.normal_text = prefix + result.normal_text
        return result

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        # Flush held-back plain text (e.g. a partial opening tag at stream end),
        # while dropping any unclosed tool call body, truncated closing tag, or
        # trailing whitespace after the final closing tag.
        buf = self._buffer
        expecting_eot = self._expecting_eot
        after_eot = self._after_eot
        self._buffer = ""
        self._expecting_eot = False
        self._after_eot = False

        if expecting_eot:
            eot_tag = self._eot_tag
            stripped = buf.lstrip()
            if not stripped or eot_tag.startswith(stripped):
                return StreamingParseResult()
            if stripped.startswith(eot_tag):
                buf = stripped[len(eot_tag) :]
                after_eot = True

        if not buf or self.bot_token in buf:
            return StreamingParseResult()
        if after_eot and not buf.strip():
            return StreamingParseResult()
        return StreamingParseResult(normal_text=buf)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>\n{"name":"' + name + '", "arguments":',
            end="}\n</tool_call>",
            trigger="<tool_call>",
        )
