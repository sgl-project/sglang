import logging
from typing import List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.core_types import StreamingParseResult
from sglang.srt.function_call.qwen25_detector import Qwen25Detector

logger = logging.getLogger(__name__)

_THINK_TAGS = ("<think>", "</think>")


class TrinityDetector(Qwen25Detector):
    """
    Detector for Trinity models using Qwen-style function call format.

    This detector extends Qwen25Detector to handle tool calls that may appear
    inside <think> sections by stripping the think tags before parsing.

    Reference: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct?chat_template=default
    """

    def __init__(self):
        super().__init__()
        self._think_tag_buffer = ""

    def _strip_think_tags(self, text: str) -> str:
        """Remove <think> and </think> tags, keeping the content inside."""
        return text.replace("<think>", "").replace("</think>", "")

    def _strip_think_tags_incremental(self, new_text: str) -> str:
        """
        Strip think tags from a stream chunk while holding back a trailing
        partial tag so a tag split across chunks is removed the same way as
        one that arrives whole.
        """
        buf = self._think_tag_buffer + new_text
        out = []
        i = 0
        while i < len(buf):
            matched = False
            for tag in _THINK_TAGS:
                if buf.startswith(tag, i):
                    i += len(tag)
                    matched = True
                    break
            if matched:
                continue
            if buf[i] == "<" and any(tag.startswith(buf[i:]) for tag in _THINK_TAGS):
                break
            out.append(buf[i])
            i += 1
        self._think_tag_buffer = buf[i:]
        return "".join(out)

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a tool call."""
        return super().has_tool_call(self._strip_think_tags(text))

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.
        """
        return super().detect_and_parse(self._strip_think_tags(text), tools)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing for tool calls.
        """
        return super().parse_streaming_increment(
            self._strip_think_tags_incremental(new_text), tools
        )

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        result = super().finish(tools)
        if self._think_tag_buffer:
            tail, self._think_tag_buffer = self._think_tag_buffer, ""
            result.normal_text = (result.normal_text or "") + tail
        return result
