import json
import re
from typing import List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)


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
        self.bot_token = "<tool_call>"
        self.eot_token = "\n</tool_call>"
        self.tool_call_separator = "\n"
        self._pending_end = ""
        self._decoder = json.JSONDecoder()

    def has_tool_call(self, text: str) -> bool:
        return re.search(r"<tool_call>\s*[\[{]", text) is not None

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        calls, normal = [], []
        consumed = 0
        for match in re.finditer(r"<tool_call>\s*(?=[\[{])", text):
            if match.start() < consumed:
                continue
            try:
                payload, end = self._decoder.raw_decode(text, match.end())
            except json.JSONDecodeError:
                continue
            items = payload if isinstance(payload, list) else [payload]
            if not all(
                isinstance(item, dict) and isinstance(item.get("name"), str)
                for item in items
            ):
                continue
            closing = re.match(r"\s*</tool_call>", text[end:])
            if closing is None:
                continue
            normal.append(text[consumed : match.start()])
            calls.extend(self.parse_base_json(payload, tools))
            consumed = end + closing.end()
        normal.append(text[consumed:])
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        if self._pending_end:
            closing = self._buffer.lstrip()
            end_token = self.eot_token.lstrip()
            if closing.startswith(end_token):
                self._buffer = closing[len(end_token) :]
                self._pending_end = ""
            elif not end_token.startswith(closing):
                text = self._pending_end + self._buffer
                self._pending_end = self._buffer = ""
                return StreamingParseResult(normal_text=text)
            else:
                return StreamingParseResult()

        start = self._buffer.find(self.bot_token)
        if start == -1:
            held = self._ends_with_partial_token(self._buffer, self.bot_token)
            end = len(self._buffer) - held
            text, self._buffer = self._buffer[:end], self._buffer[end:]
            return StreamingParseResult(normal_text=text)
        if start:
            text, self._buffer = self._buffer[:start], self._buffer[start:]
            result = self.parse_streaming_increment("", tools)
            result.normal_text = text + result.normal_text
            return result
        payload = self._buffer[len(self.bot_token) :].lstrip()
        if not payload:
            return StreamingParseResult()
        if payload[0] not in "{[":
            self._buffer = self._buffer[len(self.bot_token) :]
            return StreamingParseResult(normal_text=self.bot_token)

        if payload[0] == "[":
            try:
                items, end = self._decoder.raw_decode(payload)
            except json.JSONDecodeError:
                return StreamingParseResult()
            if not all(
                isinstance(item, dict) and isinstance(item.get("name"), str)
                for item in items
            ):
                return StreamingParseResult()
            calls = self.parse_base_json(items, tools)
            for call in calls:
                call.tool_index = len(self.prev_tool_call_arr)
                self.prev_tool_call_arr.append(
                    {"name": call.name, "arguments": json.loads(call.parameters)}
                )
                self.streamed_args_for_tool.append(call.parameters)
            self.current_tool_id = len(self.prev_tool_call_arr)
            consumed = len(self._buffer) - len(payload) + end
            self._pending_end, self._buffer = (
                self._buffer[:consumed],
                self._buffer[consumed:],
            )
            return StreamingParseResult(calls=calls)

        # The base parser decodes JSON incrementally; quoted closing tags are
        # argument data. Retain consumed input until the real closing tag arrives.
        before = self._buffer
        result = super().parse_streaming_increment("", tools)
        if self._buffer != before:
            self._pending_end = before[: len(before) - len(self._buffer)]
        return result

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        result = StreamingParseResult()
        for part in self.parse_streaming_segments("", tools):
            result.normal_text += part.normal_text
            result.calls.extend(part.calls)
        result.normal_text += self._pending_end + self._buffer
        self._pending_end = self._buffer = ""
        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>\n{"name":"' + name + '", "arguments":',
            end="}\n</tool_call>",
            trigger="<tool_call>",
        )
