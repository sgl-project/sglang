import json
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import regex

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, _GetInfoFunc
from sglang.srt.function_call.utils import (
    get_schema_properties,
    infer_type_from_json_schema,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)

_FUNC_OPEN_RE = regex.compile(r"<function\s+name=['\"]([^'\"]+)['\"][^>]*>")
_PARAM_OPEN_RE = regex.compile(r"<param\s+name=['\"]([^'\"]+)['\"][^>]*>")

_PARAM_BOUNDARY_RE = regex.compile(r"<!\[CDATA\[|</param>|<param|</function>")
_CDATA_SECTION_RE = regex.compile(r"<!\[CDATA\[(.*?)\]\]>", regex.DOTALL)

CDATA_START = "<![CDATA["
CDATA_END = "]]>"
PARAM_CLOSE = "</param>"
FUNCTION_CLOSE = "</function>"
PARAM_OPEN = "<param"


def _extract_param_value(text: str, start: int, block_end: int) -> Tuple[str, int]:
    pos = start
    while marker := _PARAM_BOUNDARY_RE.search(text, pos, block_end):
        if marker[0] != CDATA_START:
            end = marker.end() if marker[0] == PARAM_CLOSE else marker.start()
            return text[start : marker.start()].strip(), end
        close = text.find(CDATA_END, marker.end(), block_end)
        if close < 0:
            # Keep the existing recovery for a missing CDATA terminator.
            if marker.start() == start:
                start = marker.end()
            pos = marker.end()
        else:
            pos = close + len(CDATA_END)
    return text[start:block_end].strip(), block_end


def _parameter_text(raw: str, decoded: Optional[str]) -> str:
    if CDATA_START not in raw:
        return decoded if decoded is not None and "&" in raw else raw
    # Strip formatting outside the value before removing CDATA delimiters.
    # Whitespace and entity spellings inside a CDATA section are literal.
    parts = _CDATA_SECTION_RE.split(raw)
    if decoded is not None:
        for i in range(0, len(parts), 2):
            if "&" in parts[i]:
                parts[i] = ET.fromstring(f"<p>{parts[i]}</p>").text or ""
    return "".join(parts)


def _find_function_close(
    text: str, start: int, *, allow_broken_cdata: bool = True
) -> int:
    pos = start
    while True:
        idx = text.find(FUNCTION_CLOSE, pos)
        if idx == -1:
            return -1

        cdata_start = text.rfind(CDATA_START, start, idx)
        if cdata_start == -1:
            return idx

        cdata_end = text.find(CDATA_END, cdata_start)
        if cdata_end == -1:
            return idx if allow_broken_cdata else -1

        if cdata_end < idx:
            return idx

        pos = cdata_end + len(CDATA_END)


def _decoded_xml_params(block: str) -> dict[str, str]:
    """Read entity-bearing parameters with XML semantics only in well-formed calls."""
    if "&" not in block:
        return {}
    try:
        root = ET.fromstring(block)
    except ET.ParseError:
        return {}

    values = {}
    for param in root.findall("param"):
        key = param.get("name")
        if key and len(param) == 0:
            values.setdefault(key.strip(), (param.text or "").strip())
    return values


def parse_arguments(json_value):
    try:
        return json.loads(json_value), True
    except ValueError:
        try:
            return safe_literal_eval(json_value), True
        except (TypeError, ValueError, SyntaxError):
            return json_value, False


def _convert_param_value(key: str, val_text: str, props: dict) -> object:
    arg_type = infer_type_from_json_schema(props.get(key, {}))
    if arg_type is None or arg_type == "string":
        return val_text
    parsed_val, _ = parse_arguments(val_text)
    return parsed_val


def _parse_function_block(
    text: str, start: int, tools_by_name: Dict[str, Tool]
) -> Tuple[Optional[dict], int, bool]:
    m = _FUNC_OPEN_RE.match(text, start)
    if not m:
        return None, start + 1, False

    func_name = (m.group(1) or "").strip()
    pos = m.end()
    arguments: Dict[str, object] = {}

    close_idx = _find_function_close(text, pos)
    if close_idx == -1:
        return None, len(text), False

    body_end = close_idx
    end_pos = close_idx + len(FUNCTION_CLOSE)
    tool = tools_by_name.get(func_name)
    if tool is None:
        return None, end_pos, True
    params = (
        tool.function.parameters if isinstance(tool.function.parameters, dict) else {}
    )
    props = get_schema_properties(params)
    required = set(params.get("required") or ())
    decoded = _decoded_xml_params(text[start:end_pos])
    pos_in_body = pos

    while pos_in_body < body_end:
        remaining = text[pos_in_body:body_end]
        ws_len = len(remaining) - len(remaining.lstrip())
        if ws_len:
            pos_in_body += ws_len
            continue

        pm = _PARAM_OPEN_RE.match(text, pos_in_body)
        if pm:
            key = pm.group(1).strip()
            val_start = pm.end()
            val_text, val_end = _extract_param_value(text, val_start, end_pos)
            pos_in_body = val_end

            if key in arguments:
                logger.warning(
                    "Ignoring duplicate param '%s' in tool call '%s'",
                    key,
                    func_name,
                )
                continue

            if props and key not in props and key not in required:
                logger.warning(
                    "Ignoring unknown param '%s' in tool call '%s'",
                    key,
                    func_name,
                )
                continue

            val_text = _parameter_text(val_text, decoded.get(key))
            arguments[key] = _convert_param_value(key, val_text, props)
            continue

        if text.startswith(PARAM_OPEN, pos_in_body):
            logger.warning(
                "Ignoring param without name in tool call '%s'",
                func_name,
            )
            close = text.find(PARAM_CLOSE, pos_in_body, body_end)
            if close == -1:
                break
            pos_in_body = close + len(PARAM_CLOSE)
            continue

        break

    if not required.issubset(arguments):
        logger.warning(
            "Dropped tool call '%s' due to missing required params", func_name
        )
        return None, end_pos, True
    return {"name": func_name, "parameters": arguments}, end_pos, True


class MiniCPM5Detector(BaseFormatDetector):
    """
    MiniCPM <function>/<param> tool calls scanned in order: a </function>
    inside CDATA does not close the call, unknown params are dropped, and
    calls missing a required param are dropped.

    Expected format example (multiple calls allowed):
      <function name="get_weather"><param name="city">北京</param><param name="date">2024-06-27</param></function>
      <function name="get_weather"><param name="city"><![CDATA[多行\n文本]]></param></function>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<function"
        self.eot_token = "</function>"

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        idx = text.find(self.bot_token)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_parts: List[str] = []
        calls = []
        name_to_tool = {t.function.name: t for t in tools if t.function.name}
        try:
            last_end = 0
            pos = 0
            while pos < len(text):
                opening = _FUNC_OPEN_RE.search(text, pos)
                if opening is None:
                    break

                start = opening.start()
                if start > last_end:
                    normal_parts.append(text[last_end:start])

                call_obj, end_pos, is_complete = _parse_function_block(
                    text, start, name_to_tool
                )

                if not is_complete:
                    normal_parts.append(text[start:])
                    last_end = len(text)
                    break

                if call_obj is not None:
                    calls.extend(self.parse_base_json(call_obj, tools))
                elif opening.group(1).strip() not in name_to_tool:
                    normal_parts.append(text[start:end_pos])

                last_end = end_pos
                pos = end_pos

            if last_end < len(text):
                normal_parts.append(text[last_end:])

            return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)
        except Exception as e:
            logger.error("Error in detect_and_parse: %s", e)
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        return self._merge_segments(self.parse_streaming_segments(new_text, tools))

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        return self._merge_segments(self.finish_streaming_segments(tools))

    @staticmethod
    def _merge_segments(segments: List[StreamingParseResult]) -> StreamingParseResult:
        return StreamingParseResult(
            normal_text="".join(segment.normal_text for segment in segments),
            calls=[call for segment in segments for call in segment.calls],
        )

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        self._buffer += new_text
        return self._drain_stream_buffer(tools, finished=False)

    def finish_streaming_segments(
        self, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        return self._drain_stream_buffer(tools, finished=True)

    def _drain_stream_buffer(
        self, tools: List[Tool], *, finished: bool
    ) -> List[StreamingParseResult]:
        segments = []
        while self._buffer:
            text = self._buffer
            opening = _FUNC_OPEN_RE.search(text, partial=not finished)
            if opening is None or opening.partial:
                # Only a suffix that can still become an opener needs more input.
                start = len(text) if opening is None else opening.start()
                if start:
                    segments.append(StreamingParseResult(normal_text=text[:start]))
                self._buffer = text[start:]
                break

            start = opening.start()
            close = _find_function_close(
                text, opening.end(), allow_broken_cdata=finished
            )
            if close == -1:
                end = len(text) if finished else start
                if end:
                    segments.append(StreamingParseResult(normal_text=text[:end]))
                self._buffer = text[end:]
                break

            block_end = close + len(self.eot_token)
            result = self.detect_and_parse(text[:block_end], tools)
            self._buffer = text[block_end:]
            for call in result.calls:
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                call.tool_index = self.current_tool_id
                self.prev_tool_call_arr.append(
                    {"name": call.name, "arguments": json.loads(call.parameters)}
                )
                self.streamed_args_for_tool.append(call.parameters)
                self.current_tool_id += 1
            segments.append(result)
        return segments

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        """Release only user-visible text when the stream ends.

        A buffer that reaches the opening marker holds a truncated tool call:
        the closing marker can no longer arrive, so the protocol block is
        dropped and only the prose in front of the marker is returned (already
        streamed in the normal case). A buffer without the marker is a
        truncated marker prefix or trailing prose, which is safe to release as
        normal text. Same rule as the Spark2.5 / Kimi-K3 / DeepSeek-V3.2
        detectors.
        """
        if not self._buffer:
            return StreamingParseResult()
        buffered = self._buffer
        self._buffer = ""
        open_idx = buffered.find(self.bot_token)
        if open_idx != -1:
            buffered = buffered[:open_idx]
        if buffered:
            return StreamingParseResult(normal_text=buffered)
        return StreamingParseResult()
