import re

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.core_types import StreamingParseResult
from sglang.srt.function_call.glm4_moe_detector import Glm4MoeDetector


class Ling3Detector(Glm4MoeDetector):
    """
    Detector for Ling3 tool calls.

    Ling3 uses the GLM-4.5 XML format, but model outputs may either put a newline
    after the function name, emit the first argument tag immediately, or close a
    no-argument tool call immediately.
    """

    # Anchored at the first opener for the same reason as the parent patterns: a
    # later opener sees a subset of the text, so it cannot match when the first fails.
    # `(?:\s*(?=\S))?` rather than `\s*`: a bare `\s*(.*?)` retries the lazy
    # scan from every split of a whitespace run, quadratic in its length.
    _STREAMING_PARTIAL_PATTERN = re.compile(
        r"\A(?:(?!<tool_call>).)*<tool_call>(?:\s*(?=\S))?(.*?)"
        r"(?:(?:\\n|\n)\s*|(?=<arg_key>)|(?=</tool_call>))"
        r"(.*?)(</tool_call>|$)",
        re.DOTALL,
    )

    def __init__(self):
        super().__init__()
        self._pending_whitespace = ""
        self._after_tool_call = False
        self.func_detail_regex = re.compile(
            r"\A<tool_call>(?:\s*(?=\S))?(.*?)"
            r"(?:(?:\\n|\n)\s*|(?=<arg_key>)|(?=</tool_call>))"
            r"(<arg_key>.*?)?</tool_call>",
            re.DOTALL,
        )

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        result = super().detect_and_parse(text, tools)
        # Leave prose-only input and the parent's parse-error fallback alone.
        if result.normal_text == text:
            return result

        # Use the same call boundaries as the parent (including an unfinished
        # final call), but keep the prose between them. Whitespace immediately
        # before a call is framing, as it is in the streaming parser.
        parts = []
        end = 0
        for match in re.finditer(self.func_call_regex, text, re.DOTALL):
            parts.append(text[end : match.start()].replace(self.eot_token, "").rstrip())
            end = match.end()
        tail = text[end:].replace(self.eot_token, "")
        if tail.strip():
            parts.append(tail)
        result.normal_text = "".join(parts)
        return result

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        start = self._buffer.find(self.bot_token)
        if start != -1:
            self._after_tool_call = True
            prefix = ""
            if start > 0:
                prefix, self._buffer = self._buffer[:start], self._buffer[start:]
            # Drop framing whitespace immediately before <tool_call> so it
            # neither trails pre-call text nor crosses into post-call text.
            pre_text = (
                self._pending_whitespace + prefix.replace(self.eot_token, "")
            ).rstrip()
            self._pending_whitespace = ""
            result = super().parse_streaming_increment("", tools)
            result.normal_text = pre_text + result.normal_text
            return result

        partial_len = self._ends_with_partial_token(self._buffer, self.bot_token)
        if partial_len:
            confirmed = self._buffer[:-partial_len]
            self._buffer = self._buffer[-partial_len:]
        else:
            confirmed = self._buffer
            self._buffer = ""

        # Hold trailing whitespace until we know whether normal text or a
        # tool call follows.
        text = self._pending_whitespace + confirmed.replace(self.eot_token, "")
        normal_text = text.rstrip()
        self._pending_whitespace = text[len(normal_text) :]
        if normal_text:
            self._after_tool_call = False
        return StreamingParseResult(normal_text=normal_text)

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        # A partial opening tag is ordinary text at EOF. A full opening tag
        # starts a call, whose unfinished payload must stay out of content.
        tail = self._buffer.partition(self.bot_token)[0].replace(self.eot_token, "")
        text = self._pending_whitespace + tail
        if self._after_tool_call and not tail.strip():
            text = text.rstrip()
        self._buffer = self._pending_whitespace = ""
        self._after_tool_call = False
        return StreamingParseResult(normal_text=text)
