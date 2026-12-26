import json
import logging
import re
from typing import Any, Dict, List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)

_GCML_OPEN = "<｜GCML｜tool_calls>"
_GCML_CLOSE = "</｜GCML｜tool_calls>"
_GCML_PARAM_CLOSE = "</｜GCML｜parameter>"
_GCML_TOP_LEVEL_RE = re.compile(
    r"<｜GCML｜invoke\s+name=\"(?P<name>[^\"]*)\"\s*>"
    r"|(?P<block_close></｜GCML｜tool_calls>)"
)
_GCML_INVOKE_TOKEN_RE = re.compile(
    r"<｜GCML｜parameter\s+name=\"(?P<name>[^\"]*)\"\s+"
    r"string=\"(?P<is_string>true|false)\"\s*>"
    r"|(?P<invoke_close></｜GCML｜invoke>)"
    r"|(?P<block_close></｜GCML｜tool_calls>)"
)
_TRAILING_MARKER_RE = re.compile(r"(?:<\|message_sep\|>|</s>)+\s*$")


def _strip_trailing_markers(text: str) -> str:
    return _TRAILING_MARKER_RE.sub("", text)


def _parse_gcml_param_value(raw: str, is_string: bool) -> Any:
    if is_string:
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _parse_gcml_invokes(text: str) -> List[Dict[str, Any]]:
    invokes: List[Dict[str, Any]] = []
    pos = 0
    while True:
        top_match = _GCML_TOP_LEVEL_RE.search(text, pos)
        if top_match is None or top_match.group("block_close") is not None:
            break
        invoke_name = top_match.group("name")
        pos = top_match.end()
        args: Dict[str, Any] = {}
        while True:
            token = _GCML_INVOKE_TOKEN_RE.search(text, pos)
            if token is None or token.group("block_close") is not None:
                return invokes
            if token.group("invoke_close") is not None:
                invokes.append({"name": invoke_name, "arguments": args})
                pos = token.end()
                break
            val_start = token.end()
            close_pos = text.find(_GCML_PARAM_CLOSE, val_start)
            if close_pos == -1:
                return invokes
            args[token.group("name")] = _parse_gcml_param_value(
                text[val_start:close_pos], token.group("is_string") == "true"
            )
            pos = close_pos + len(_GCML_PARAM_CLOSE)
    return invokes


class GigaChat35Detector(BaseFormatDetector):
    def __init__(self) -> None:
        super().__init__()
        self.bot_token = _GCML_OPEN
        self.eot_token = _GCML_CLOSE
        self._tool_region_started: bool = False
        self._emitted_invokes: int = 0

    def has_tool_call(self, text: str) -> bool:
        """True if the text contains the GCML tool-call opening marker."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Non-streaming parse of a complete model output."""
        if self.bot_token not in text:
            return StreamingParseResult(
                normal_text=_strip_trailing_markers(text), calls=[]
            )

        leading, _, after_open = text.partition(self.bot_token)
        actions = _parse_gcml_invokes(after_open)
        if not actions:
            return StreamingParseResult(
                normal_text=_strip_trailing_markers(text), calls=[]
            )

        calls = self.parse_base_json(actions, tools)
        normal_text = _strip_trailing_markers(leading).rstrip("\n")
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        current_text = self._buffer

        if not self._tool_region_started and self.bot_token not in current_text:
            if self._ends_with_partial_token(current_text, self.bot_token):
                return StreamingParseResult()
            self._buffer = ""
            return StreamingParseResult(normal_text=current_text)

        if not self._tool_region_started:
            leading, _, rest = current_text.partition(self.bot_token)
            self._tool_region_started = True
            self._buffer = self.bot_token + rest
            current_text = self._buffer
            if leading:
                return StreamingParseResult(normal_text=leading)

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        _, _, after_open = current_text.partition(self.bot_token)
        invokes = _parse_gcml_invokes(after_open)
        calls: List[ToolCallItem] = []
        for i in range(self._emitted_invokes, len(invokes)):
            invoke = invokes[i]
            name = invoke["name"]
            if name not in self._tool_indices:
                logger.warning(f"[GigaChat35] undefined function call: {name}")
                continue
            args = invoke["arguments"]
            args_json = json.dumps(args, ensure_ascii=False)
            calls.append(ToolCallItem(tool_index=i, name=name, parameters=args_json))
            while len(self.prev_tool_call_arr) <= i:
                self.prev_tool_call_arr.append({})
            self.prev_tool_call_arr[i] = {"name": name, "arguments": args}
            while len(self.streamed_args_for_tool) <= i:
                self.streamed_args_for_tool.append("")
            self.streamed_args_for_tool[i] = args_json

        self._emitted_invokes = len(invokes)
        return StreamingParseResult(calls=calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        result = self.parse_streaming_increment("", tools)
        leftover, self._buffer = self._buffer, ""
        if leftover and not self._tool_region_started:
            result.normal_text += leftover
        return result

    def supports_structural_tag(self) -> bool:
        """GigaChat 3.5 GCML does not use structural tags."""
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "GigaChat35Detector does not support structural_tag format."
        )
