import json
import logging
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

MESSAGE_SEP = "<|message_sep|>"
FUNCTION_CALL_MARKERS = ("function call<|role_sep|>\n", "<|function_call|>")

REGEX_FUNCTION_CALL = re.compile(
    r"(?:function call<\|role_sep\|>\n|<\|function_call\|>)(.*)",
    re.DOTALL,
)

REGEX_CONTENT_PATTERN = re.compile(
    r"^(.*?)(?:<\|message_sep\|>|<\|function_call\|>)",
    re.DOTALL,
)

_JSON_DECODER = json.JSONDecoder(strict=False)


def _find_top_level_value_start(text: str, target_key: str) -> Optional[int]:
    """Find where a top-level key's value starts in a partial JSON object.

    Skips complete sibling values so nested keys (e.g. ``arguments.name``)
    are never mistaken for the outer tool-call field.
    """
    n = len(text)
    i = 0
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "{":
        return None
    i += 1
    while i < n:
        while i < n and (text[i].isspace() or text[i] == ","):
            i += 1
        if i >= n or text[i] != '"':
            return None
        try:
            key, i = _JSON_DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            return None
        while i < n and text[i].isspace():
            i += 1
        if i >= n or text[i] != ":":
            return None
        i += 1
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            return None
        if key == target_key:
            return i
        try:
            _, i = _JSON_DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            return None
    return None


def _partial_marker_suffix_len(text: str) -> int:
    max_len = 0
    for marker in (MESSAGE_SEP, *FUNCTION_CALL_MARKERS):
        for i in range(1, min(len(text) + 1, len(marker))):
            if marker.startswith(text[-i:]):
                max_len = max(max_len, i)
                break
    return max_len


class GigaChat3Detector(BaseFormatDetector):
    def __init__(self) -> None:
        super().__init__()
        self.tool_started: bool = False
        self.tool_name_sent: bool = False
        self.end_content: bool = False
        self._buffer: str = ""
        self.prev_tool_call_arr: list[dict] = []

    def has_tool_call(self, text: str) -> bool:
        """Check if text contains a tool call marker"""
        return "function call<|role_sep|>\n" in text or "<|function_call|>" in text

    def detect_and_parse(
        self,
        text: str,
        tools: List[Tool],
    ) -> StreamingParseResult:
        """
        Non-streaming parsing of complete model output.
        Extracts tool calls and content from the full text.
        """
        logger.debug(f"[GigaChat3] detect_and_parse: {text}")
        model_output = text
        function_call = None
        content = None
        if model_output.rstrip().endswith("</s>"):
            model_output = model_output[: model_output.rfind("</s>")]
        m_func = REGEX_FUNCTION_CALL.search(model_output)
        if m_func:
            try:
                function_call = json.loads(m_func.group(1), strict=False)
                if not (
                    isinstance(function_call, dict)
                    and "name" in function_call
                    and "arguments" in function_call
                ):
                    function_call = None
                elif not isinstance(function_call["arguments"], dict):
                    function_call = None
            except json.JSONDecodeError as e:
                logger.warning(f"[GigaChat3] JSON decode error: {e}")
                return StreamingParseResult(
                    normal_text=model_output,
                    calls=[],
                )
        if function_call:
            prefix = model_output[: m_func.start()]
            sep_pos = prefix.find(MESSAGE_SEP)
            content = prefix[:sep_pos] if sep_pos >= 0 else prefix
        else:
            m_content = REGEX_CONTENT_PATTERN.search(model_output)
            content = m_content.group(1) if m_content else model_output
        if not function_call:
            return StreamingParseResult(normal_text=content, calls=[])
        name = function_call["name"]
        args = function_call["arguments"]
        match_result = {"name": name, "arguments": args}
        calls = self.parse_base_json(match_result, tools)
        return StreamingParseResult(normal_text=content, calls=calls)

    def parse_streaming_increment(
        self,
        new_text: str,
        tools: List[Tool],
    ) -> StreamingParseResult:
        """
        Streaming parser for incremental text chunks.
        Maintains state across calls to build complete tool calls.
        """
        logger.debug(f"[GigaChat3] parse_streaming_increment: '{new_text}'")
        self._buffer += new_text
        content = ""
        if not self.tool_started:
            if not self.end_content:
                marker_positions = [
                    (pos, marker)
                    for marker in (MESSAGE_SEP, *FUNCTION_CALL_MARKERS)
                    if (pos := self._buffer.find(marker)) >= 0
                ]
                if marker_positions:
                    pos, marker = min(marker_positions, key=lambda item: item[0])
                    content = self._buffer[:pos]
                    self._buffer = self._buffer[pos + len(marker) :]
                    self.end_content = True
                    if marker in FUNCTION_CALL_MARKERS:
                        self.tool_started = True
                        logger.debug("[GigaChat3] Tool call started")
                else:
                    hold = _partial_marker_suffix_len(self._buffer)
                    end = len(self._buffer) - hold
                    content = self._buffer[:end]
                    self._buffer = self._buffer[end:]
                    return StreamingParseResult(normal_text=content)
            if not self.tool_started:
                m_func = REGEX_FUNCTION_CALL.search(self._buffer)
                if not m_func:
                    return StreamingParseResult(normal_text=content)
                self._buffer = self._buffer[m_func.start(1) :]
                self.tool_started = True
                logger.debug("[GigaChat3] Tool call started")

        json_tail = self._buffer.lstrip()
        func_name = None
        name_start = _find_top_level_value_start(json_tail, "name")
        if name_start is not None:
            try:
                parsed_name, _ = _JSON_DECODER.raw_decode(json_tail, name_start)
                if isinstance(parsed_name, str):
                    func_name = parsed_name
            except json.JSONDecodeError:
                pass
        cur_args = None
        args_start = _find_top_level_value_start(json_tail, "arguments")
        if args_start is not None:
            raw_args = json_tail[args_start:]
            try:
                _, args_end = _JSON_DECODER.raw_decode(raw_args)
                cur_args = raw_args[:args_end]
            except json.JSONDecodeError:
                cur_args = raw_args
                if cur_args.endswith("</s>"):
                    cur_args = cur_args[: -len("</s>")]
        calls: List[ToolCallItem] = []
        if not self.prev_tool_call_arr:
            self.prev_tool_call_arr.append({})
        if not self.streamed_args_for_tool:
            self.streamed_args_for_tool.append("")
        if not self.tool_name_sent:
            if not func_name:
                return StreamingParseResult(normal_text=content)
            self.tool_name_sent = True
            self.prev_tool_call_arr[0]["name"] = func_name
            logger.debug(f"[GigaChat3] Sending tool name: {func_name}")
            calls.append(
                ToolCallItem(
                    tool_index=0,
                    name=func_name,
                    parameters="",
                )
            )
        if not cur_args:
            return StreamingParseResult(normal_text=content, calls=calls)
        prev_args = self.prev_tool_call_arr[0].get("arguments_str", "")
        if not prev_args:
            delta_args = cur_args
        elif cur_args.startswith(prev_args):
            delta_args = cur_args[len(prev_args) :]
        else:
            logger.warning(
                f"[GigaChat3] Arguments overlap mismatch. "
                f"prev='{prev_args[:50]}...' cur='{cur_args[:50]}...'"
            )
            return StreamingParseResult(normal_text=content, calls=calls)
        if delta_args:
            self.prev_tool_call_arr[0]["arguments_str"] = cur_args
            self.streamed_args_for_tool[0] += delta_args
            try:
                args_dict = json.loads(cur_args, strict=False)
                self.prev_tool_call_arr[0]["arguments"] = args_dict
            except json.JSONDecodeError:
                self.prev_tool_call_arr[0]["arguments"] = {}
            logger.debug(f"[GigaChat3] Sending args delta: '{delta_args[:100]}...'")
            calls.append(
                ToolCallItem(
                    tool_index=0,
                    name=None,
                    parameters=delta_args,
                )
            )
        return StreamingParseResult(normal_text=content, calls=calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        leftover = "" if self.tool_started else self._buffer
        self._buffer = ""
        return StreamingParseResult(normal_text=leftover)

    def supports_structural_tag(self) -> bool:
        """GigaChat3 does not use structural tags"""
        return False

    def structure_info(self) -> _GetInfoFunc:
        """Not applicable for GigaChat3"""
        raise NotImplementedError(
            "GigaChat3Detector does not support structural_tag format."
        )
