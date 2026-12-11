import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Union

from xgrammar import StructuralTag

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_THEN_RESPONSE,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    closing_markers_len,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_markers,
    strip_response_wrappers,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_answer_structural_tag,
    get_kimik3_auto_tool_call_structural_tag,
    get_kimik3_structural_tag,
)

logger = logging.getLogger(__name__)

_CALL_RE = re.compile(
    r"<\|open\|>call\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>"
    r"(?P<body>.*?)<\|close\|>call<\|sep\|>",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"<\|open\|>argument\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>"
    r"(?P<val>.*?)<\|close\|>argument<\|sep\|>",
    re.DOTALL,
)
_ATTR_RE = re.compile(r'(?P<k>\w+)="(?P<v>[^"]*)"')


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _parse_attrs(attrs: str) -> dict:
    return {m["k"]: _unescape_attr(m["v"]) for m in _ATTR_RE.finditer(attrs)}


class KimiK3Detector(BaseFormatDetector):
    """Detector for the Kimi K3 XTML tool-call format.

    K3 emits tool calls in a ``tools`` channel built from dedicated special
    tokens; the plain reply lives in a preceding ``response`` channel:

    ```
    <|open|>response<|sep|>text<|close|>response<|sep|>
    <|open|>tools<|sep|>
      <|open|>call tool="name" index="1"<|sep|>
        <|open|>argument key="k" type="string"<|sep|>raw text<|close|>argument<|sep|>
      <|close|>call<|sep|>
    <|close|>tools<|sep|>
    ```

    ``type="string"`` argument values are raw text; other types are
    JSON-decoded. Attribute values reverse the template's ``&amp;``/``&quot;``
    escaping.
    """

    def __init__(self):
        super().__init__()
        self.bot_token = TOOLS_OPEN
        self.eot_token = TOOLS_CLOSE
        self._sent_normal_idx = 0
        self._tool_pos = None
        self._in_call = False
        self._argument_type = None
        self._argument_value = ""
        self._argument_count = 0
        self.incomplete_tool_call_indices: set[int] = set()

    def _find_tools_open(self, text: str) -> int:
        return text.find(self.bot_token)

    def has_tool_call(self, text: str) -> bool:
        return self._find_tools_open(text) != -1

    def supports_structural_tag(self) -> bool:
        return True

    def parses_required_natively(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "Kimi K3 uses its model-native structural tag implementation"
        )

    def get_auto_tool_call_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        return get_kimik3_auto_tool_call_structural_tag(
            tools or [],
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def get_answer_structural_tag(
        self,
        tools: List[Tool],
        answer_json_schema: Dict[str, Any],
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
        strict_arguments: bool = False,
        any_whitespace: bool = True,
        max_whitespace_cnt: Optional[int] = None,
    ) -> Optional[StructuralTag]:
        return get_kimik3_answer_structural_tag(
            tools,
            answer_json_schema,
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
            strict_arguments=strict_arguments,
            any_whitespace=any_whitespace,
            max_whitespace_cnt=max_whitespace_cnt,
        )

    def get_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required", "none"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> StructuralTag:
        return get_kimik3_structural_tag(
            tools=tools or [],
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def _decode_call(self, attrs: str, body: str) -> dict | None:
        call_attrs = _parse_attrs(attrs)
        tool_name = call_attrs.get("tool", "")
        if not tool_name:
            return None
        arguments = {}
        for arg in _ARG_RE.finditer(body):
            arg_attrs = _parse_attrs(arg["attrs"])
            key = arg_attrs.get("key", "")
            arg_type = arg_attrs.get("type", "string")
            raw_value = arg["val"]
            if arg_type == "string":
                arguments[key] = raw_value
            else:
                try:
                    arguments[key] = json.loads(raw_value)
                except json.JSONDecodeError:
                    arguments[key] = raw_value
        return {
            "name": tool_name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        }

    def _parse_calls(self, section: str) -> List[dict]:
        return [
            call
            for m in _CALL_RE.finditer(section)
            if (call := self._decode_call(m["attrs"], m["body"])) is not None
        ]

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        open_idx = self._find_tools_open(text)
        if open_idx == -1:
            return StreamingParseResult(normal_text=strip_response_wrappers(text))
        # Computed outside the try so the error path can reuse it instead of
        # falling back to raw text, which would ship the XTML tools markup to
        # the client.
        before = strip_response_wrappers(text[:open_idx])
        try:
            section_start = open_idx + len(self.bot_token)
            close_idx = text.find(self.eot_token, section_start)
            section = (
                text[section_start:]
                if close_idx == -1
                else text[section_start:close_idx]
            )
            calls = [
                ToolCallItem(
                    tool_index=i,
                    name=call["name"],
                    parameters=call["arguments"],
                )
                for i, call in enumerate(self._parse_calls(section))
            ]
            return StreamingParseResult(normal_text=before, calls=calls)
        except Exception as e:
            logger.error("Error in Kimi K3 detect_and_parse: %s", e, exc_info=True)
            return StreamingParseResult(normal_text=before)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        try:
            open_idx = self._find_tools_open(self._buffer)
            if open_idx == -1:
                return StreamingParseResult(normal_text=self._emit_normal_text())

            normal_text = self._emit_normal_text(limit=open_idx)
            if self._tool_pos is None:
                self._tool_pos = open_idx + len(self.bot_token)
            calls = self._stream_calls()
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(
                "Error in Kimi K3 parse_streaming_increment: %s", e, exc_info=True
            )
            # _sent_normal_idx indexes into _buffer, so it must be reset with it;
            # otherwise every later _emit_normal_text sees limit <= _sent_normal_idx
            # and silently drops the rest of the response.
            self._buffer = ""
            self._sent_normal_idx = 0
            self._tool_pos = None
            self._in_call = False
            self._argument_type = None
            self._argument_value = ""
            self._argument_count = 0
            return StreamingParseResult()

    def _stream_calls(self) -> list[ToolCallItem]:
        """Convert XTML to JSON as it arrives; a non-string argument waits for its
        close marker so invalid JSON falls back to a string as in `_decode_call`."""
        calls = []
        argument_close = "<|close|>argument<|sep|>"
        call_close = "<|close|>call<|sep|>"

        def emit(fragment: str, source: str, name: str | None = None):
            if fragment or name:
                self.streamed_args_for_tool[self.current_tool_id] += fragment
                calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        name=name,
                        parameters=fragment,
                        source_text=source,
                    )
                )

        while self._tool_pos < len(self._buffer):
            remaining = self._buffer[self._tool_pos :]
            if self._argument_type is not None:
                end = remaining.find(argument_close)
                count = (
                    end
                    if end >= 0
                    else len(remaining)
                    - partial_suffix_len(remaining, [argument_close])
                )
                value = remaining[:count]
                self._tool_pos += count
                if self._argument_type == "string":
                    emit(json.dumps(value, ensure_ascii=False)[1:-1], value)
                else:
                    self._argument_value += value
                if end < 0:
                    break
                if self._argument_type == "string":
                    emit('"', argument_close)
                else:
                    try:
                        value = json.loads(self._argument_value)
                    except json.JSONDecodeError:
                        value = self._argument_value
                    emit(
                        json.dumps(value, ensure_ascii=False),
                        self._argument_value + argument_close,
                    )
                self._tool_pos += len(argument_close)
                self._argument_type = None
                self._argument_value = ""
                continue

            # Whitespace between XTML elements is not part of any argument.
            stripped = remaining.lstrip()
            self._tool_pos += len(remaining) - len(stripped)
            remaining = stripped
            if self._in_call and remaining.startswith(call_close):
                emit("}", call_close)
                self.prev_tool_call_arr[self.current_tool_id]["arguments"] = json.loads(
                    self.streamed_args_for_tool[self.current_tool_id]
                )
                self.incomplete_tool_call_indices.discard(self.current_tool_id)
                self._in_call = False
                self._tool_pos += len(call_close)
                continue

            tag = "argument" if self._in_call else "call"
            header = re.match(
                rf"<\|open\|>{tag}\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>",
                remaining,
                re.DOTALL,
            )
            if header is None:
                break  # Incomplete header, tools close, or malformed XTML.
            attrs = _parse_attrs(header["attrs"])
            if not self._in_call:
                name = attrs.get("tool", "")
                if not name:
                    # Skip the whole call, as the non-streaming decoder does.
                    end = remaining.find(call_close, header.end())
                    if end < 0:
                        break
                    self._tool_pos += end + len(call_close)
                    continue
                self.current_tool_id += 1
                self.prev_tool_call_arr.append({"name": name})
                self.streamed_args_for_tool.append("")
                self.incomplete_tool_call_indices.add(self.current_tool_id)
                self._argument_count = 0
                self._in_call = True
                emit("{", header[0], name=name)
            else:
                prefix = ", " if self._argument_count else ""
                prefix += json.dumps(attrs.get("key", ""), ensure_ascii=False) + ": "
                self._argument_type = attrs.get("type", "string")
                if self._argument_type == "string":
                    prefix += '"'
                emit(prefix, header[0])
                self._argument_count += 1
            self._tool_pos += header.end()
        return calls

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        open_idx = self._find_tools_open(self._buffer)
        if open_idx != -1:
            section = self._buffer[open_idx + len(self.bot_token) :]
            if not self._parse_calls(section):
                logger.warning(
                    "Kimi K3 tools section ended with no complete tool call; "
                    "dropping %d buffered chars",
                    len(section),
                )
            return StreamingParseResult()
        pending = self._emit_normal_text(limit=len(self._buffer))
        return StreamingParseResult(normal_text=strip_partial_marker_suffix(pending))

    def _emit_normal_text(self, limit: int | None = None) -> str:
        if limit is None:
            holdback = partial_suffix_len(
                self._buffer,
                [self.bot_token, RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE],
            )
            limit = len(self._buffer) - holdback
        if limit <= self._sent_normal_idx:
            return ""
        pending = self._buffer[self._sent_normal_idx : limit]
        for marker in (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE):
            if marker in pending:
                pending = pending.replace(marker, "")
        self._sent_normal_idx = limit
        return pending


class KimiK3JsonAnswerDetector(KimiK3Detector):
    """KimiK3Detector for a turn whose response channel holds a JSON answer:
    only the channel's own opener and the closers that end it are markers, so
    any others in the output are quoted text."""

    def __init__(self, after_thinking: bool = False):
        super().__init__()
        # As the answer grammar lays it out, the opener starts the output or,
        # when the output thinks first, follows the first think closer; that
        # thinking is unconstrained, so it may also be skipped.
        self._after_thinking = after_thinking
        self._start_checked = False
        self._answer_opener_seen = False
        self._in_json_answer = False
        self._emitted_len = 0

    def _scan_for_tools_open(self, text: str) -> tuple[int, bool]:
        """Return `(tools_open_idx, json_answer_started)`. Once the JSON
        answer begins, any later `<|open|>tools<|sep|>` is quoted text."""
        pos = 0
        if self._after_thinking:
            tc_idx = text.find(THINK_CLOSE)
            to_idx = text.find(self.bot_token)
            ro_idx = text.find(RESPONSE_OPEN)
            if (
                to_idx != -1
                and (tc_idx == -1 or to_idx < tc_idx)
                and (ro_idx == -1 or to_idx < ro_idx)
            ):
                return to_idx, False
            if ro_idx != -1 and (tc_idx == -1 or ro_idx < tc_idx):
                pos = ro_idx
            elif tc_idx != -1:
                pos = tc_idx + len(THINK_CLOSE)
            else:
                return -1, False

        def skip_space(pos: int) -> int:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            return pos

        pos = skip_space(pos)
        if text.startswith(RESPONSE_OPEN, pos):
            pos = skip_space(pos + len(RESPONSE_OPEN))
            if not text.startswith(RESPONSE_CLOSE, pos):
                if pos < len(text) and not RESPONSE_CLOSE.startswith(text[pos:]):
                    return -1, True
                return -1, False
        if text.startswith(RESPONSE_CLOSE, pos):
            # An empty response, opened above or by the prompt, may precede the
            # calls; a JSON answer cannot start with a marker.
            pos = skip_space(pos + len(RESPONSE_CLOSE))
            if text.startswith(self.bot_token, pos):
                return pos, False
            if pos < len(text) and not self.bot_token.startswith(text[pos:]):
                return -1, True
            return -1, False
        if text.startswith(self.bot_token, pos):
            return pos, False
        if pos < len(text) and not (
            self.bot_token.startswith(text[pos:])
            or RESPONSE_OPEN.startswith(text[pos:])
            or RESPONSE_CLOSE.startswith(text[pos:])
        ):
            return -1, True
        return -1, False

    def opens_tool_calls(self, text: str) -> Optional[bool]:
        """Whether output `text` is a turn that calls tools rather than
        answers, or None while its start can still go either way."""
        idx, json_answer_started = self._scan_for_tools_open(text)
        if idx != -1:
            return True
        return False if json_answer_started else None

    def _find_tools_open(self, text: str) -> int:
        if text is self._buffer:
            if self._in_json_answer:
                return -1
            idx, in_json = self._scan_for_tools_open(text)
            if in_json:
                self._in_json_answer = True
            return idx
        idx, _ = self._scan_for_tools_open(text)
        return idx

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        if self._find_tools_open(self._buffer) != -1:
            return super().finish(tools)
        answer = strip_response_markers(self._buffer, True, self._after_thinking)
        return StreamingParseResult(normal_text=answer[self._emitted_len :])

    def _emit_normal_text(self, limit: int | None = None) -> str:
        text = self._take_normal_text(limit)
        self._emitted_len += len(text)
        return text

    def _take_normal_text(self, limit: int | None) -> str:
        # A given limit ends the text, so closers there end the answer; until
        # then they are held, with any marker they run into, since quoted text
        # may still follow them.
        start = self._sent_normal_idx
        end = len(self._buffer) if limit is None else limit
        pending = self._buffer[start:end]
        if limit is None:
            if self._in_json_answer:
                partial = 0
            else:
                partial = partial_suffix_len(
                    pending, [self.bot_token, RESPONSE_OPEN, THINK_THEN_RESPONSE]
                )
            holdback = partial + closing_markers_len(pending[: len(pending) - partial])
            pending = pending[: len(pending) - holdback]
            self._sent_normal_idx = start + len(pending)
        else:
            pending = pending[: len(pending) - closing_markers_len(pending)]
            self._sent_normal_idx = end
        if self._answer_opener_seen or not pending:
            return pending
        if not self._start_checked:
            self._start_checked = True
            if pending.startswith(RESPONSE_OPEN) or not self._after_thinking:
                self._answer_opener_seen = True
                return pending.removeprefix(RESPONSE_OPEN)
        idx = pending.find(THINK_CLOSE)
        if idx == -1:
            return pending
        self._answer_opener_seen = True
        idx += len(THINK_CLOSE)
        if not pending.startswith(RESPONSE_OPEN, idx):
            return pending
        return pending[:idx] + pending[idx + len(RESPONSE_OPEN) :]
