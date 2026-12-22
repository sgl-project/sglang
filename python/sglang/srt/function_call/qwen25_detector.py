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
    - Tool Call Tags: `<tool_call>` and `</tool_call>` wrap each individual call.
      The newline before the closing tag is optional.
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
        self._expecting_close = False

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
        prefix, *blocks = text.split(self.bot_token)
        if not blocks:
            return StreamingParseResult(normal_text=text)

        # A closing tag inside a JSON string is part of the argument.
        decoder = json.JSONDecoder()
        calls = []
        for block in blocks:
            block = block.lstrip()
            try:
                parsed_call, end = decoder.raw_decode(block)
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse tool call: %s", e)
                continue
            if block[end:].lstrip().startswith(self.eot_token.lstrip()):
                calls.extend(self.parse_base_json(parsed_call, tools))
        return StreamingParseResult(normal_text=prefix.strip(), calls=calls)

    def _consume_close(self, *, finished: bool = False) -> bool:
        """Wait for the end tag and distinguish a call separator from text."""
        tail = self._buffer.lstrip()
        close = self.eot_token.lstrip()
        if tail.startswith(close):
            suffix = tail[len(close) :]
            next_call = self.tool_call_separator + self.bot_token
            if not finished and next_call.startswith(suffix):
                return False
            if suffix == self.tool_call_separator or suffix.startswith(next_call):
                suffix = suffix[len(self.tool_call_separator) :]
            self._buffer = suffix
        elif close.startswith(tail):
            return False
        self._expecting_close = False
        return True

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing for Qwen 2.5 tool calls.
        Uses base class implementation with buffering to handle partial end tokens.
        """
        self._buffer += new_text
        # Only the tag immediately following a completed JSON value is markup.
        if self._expecting_close and not self._consume_close():
            return StreamingParseResult()

        # The base parser strips end tokens from plain text. Delegate only
        # when we have an opening tag, including for the next parallel call.
        start = self._buffer.find(self.bot_token)
        if start == -1:
            if self._ends_with_partial_token(self._buffer, self.bot_token):
                return StreamingParseResult()
            text, self._buffer = self._buffer, ""
            return StreamingParseResult(normal_text=text)

        # The base parser can read bare JSON after a separator. Qwen requires
        # a fresh opening tag, so emit any intervening text before delegating.
        if start and self.current_tool_id > 0:
            text, self._buffer = self._buffer[:start], self._buffer[start:]
            return StreamingParseResult(normal_text=text)

        previous_id = self.current_tool_id
        result = super().parse_streaming_increment("", tools)
        # The base parser advances the tool index after consuming the JSON.
        self._expecting_close = (
            self.current_tool_id > 0 and self.current_tool_id != previous_id
        )
        return result

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        # Flush a possible opening prefix, but not trailing markup or an
        # unfinished tool call.
        if self._expecting_close and not self._consume_close(finished=True):
            return StreamingParseResult()
        if self.bot_token in self._buffer:
            return StreamingParseResult()
        text, self._buffer = self._buffer, ""
        return StreamingParseResult(normal_text=text)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>\n{"name":"' + name + '", "arguments":',
            end="}\n</tool_call>",
            trigger="<tool_call>",
        )
