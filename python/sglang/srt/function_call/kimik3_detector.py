import json
import logging
import re
from typing import List, Literal, Optional, Union

from xgrammar import StructuralTag

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.kimik3_format import (
    CALL_OPEN,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_wrappers,
)
from sglang.srt.function_call.kimik3_structural_tag import (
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
_ARG_OPEN_RE = re.compile(r'<\|open\|>argument\s+\w+="')
_ARG_OPEN_TAIL_RE = re.compile(r"<\|open\|>argument(?:\s+(?:\w+=?)?)?$")


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _parse_attrs(attrs: str) -> dict:
    return {m["k"]: _unescape_attr(m["v"]) for m in _ATTR_RE.finditer(attrs)}


def _has_unclosed_argument(body: str) -> bool:
    """Whether ``body`` contains an ``<|open|>argument`` without a matching close."""
    last_end = 0
    for arg in _ARG_RE.finditer(body):
        if (
            "<|open|>argument" in body[last_end : arg.start()]
            or _ARG_OPEN_RE.search(arg["attrs"])
            or _ARG_OPEN_RE.search(arg["val"])
        ):
            return True
        last_end = arg.end()
    return "<|open|>argument" in body[last_end:]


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
        self._call_malformed = False
        self._argument_type = None
        self._argument_value = ""
        self._argument_count = 0
        self.incomplete_tool_call_indices: set[int] = set()
        self.has_malformed_closed_call = False

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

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

    def _scan_section(
        self, text: str, open_idx: int
    ) -> tuple[list[ToolCallItem], set[int]]:
        section_start = open_idx + len(self.bot_token)
        close_idx = text.find(self.eot_token, section_start)
        section = (
            text[section_start:] if close_idx == -1 else text[section_start:close_idx]
        )
        calls: list[ToolCallItem] = []
        dropped = 0
        last_end = 0
        for m in _CALL_RE.finditer(section):
            last_end = m.end()
            body = m["body"]
            if _has_unclosed_argument(body):
                dropped += 1
                continue
            decoded = self._decode_call(m["attrs"], body)
            if decoded is not None:
                calls.append(
                    ToolCallItem(
                        tool_index=len(calls),
                        name=decoded["name"],
                        parameters=decoded["arguments"],
                    )
                )
        self.has_malformed_closed_call = dropped > 0
        incomplete = set(range(len(calls), len(calls) + dropped))
        trailing = section[last_end:]
        if (
            "<|open|>" in trailing
            or partial_suffix_len(trailing.rstrip(), [CALL_OPEN]) > 2
            or (close_idx == -1 and not calls and dropped == 0)
        ):
            incomplete.add(len(calls) + dropped)
        return calls, incomplete

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        self.incomplete_tool_call_indices.clear()
        self.has_malformed_closed_call = False
        open_idx = text.find(self.bot_token)
        if open_idx == -1:
            return StreamingParseResult(normal_text=strip_response_wrappers(text))
        # Computed outside the try so the error path can reuse it instead of
        # falling back to raw text, which would ship the XTML tools markup to
        # the client.
        before = strip_response_wrappers(text[:open_idx])
        try:
            calls, incomplete = self._scan_section(text, open_idx)
            self.incomplete_tool_call_indices.update(incomplete)
            return StreamingParseResult(normal_text=before, calls=calls)
        except Exception as e:
            logger.error("Error in Kimi K3 detect_and_parse: %s", e, exc_info=True)
            self.incomplete_tool_call_indices.add(0)
            return StreamingParseResult(normal_text=before)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        try:
            open_idx = self._buffer.find(self.bot_token)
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
            self._call_malformed = False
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
            if not self._call_malformed and (fragment or name):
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
                call_end = remaining.find(call_close)
                if call_end >= 0 and (end < 0 or call_end < end):
                    self.has_malformed_closed_call = True
                    self._argument_type, self._argument_value = None, ""
                    self._in_call = self._call_malformed = False
                    self._tool_pos += call_end + len(call_close)
                    continue
                if end >= 0:
                    count = end
                else:
                    hold = partial_suffix_len(
                        remaining, [argument_close, "<|open|>argument", call_close]
                    )
                    tail = _ARG_OPEN_TAIL_RE.search(remaining)
                    if tail is not None:
                        hold = max(hold, len(remaining) - tail.start())
                    count = len(remaining) - hold
                value = remaining[:count]
                if _ARG_OPEN_RE.search(value):
                    self._call_malformed = True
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
                if not self._call_malformed:
                    self.prev_tool_call_arr[self.current_tool_id]["arguments"] = (
                        json.loads(self.streamed_args_for_tool[self.current_tool_id])
                    )
                    self.incomplete_tool_call_indices.discard(self.current_tool_id)
                else:
                    self.has_malformed_closed_call = True
                self._in_call = self._call_malformed = False
                self._tool_pos += len(call_close)
                continue

            if self._in_call:
                call_end = remaining.find(call_close)
                sep_idx = remaining.find("<|sep|>")
                if call_end >= 0 and (sep_idx < 0 or call_end < sep_idx):
                    self.has_malformed_closed_call = True
                    self._in_call = self._call_malformed = False
                    self._tool_pos += call_end + len(call_close)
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
                self._call_malformed = False
                emit("{", header[0], name=name)
            else:
                if _ARG_OPEN_RE.search(header["attrs"]):
                    self._call_malformed = True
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
        if self._tool_pos is not None:
            if not self.incomplete_tool_call_indices:
                rest = self._buffer[self._tool_pos :]
                close_idx = rest.find(self.eot_token)
                trailing = rest if close_idx == -1 else rest[:close_idx]
                if (
                    "<|open|>" in trailing
                    or partial_suffix_len(trailing.rstrip(), [CALL_OPEN]) > 2
                    or (close_idx == -1 and self.current_tool_id < 0)
                ):
                    self.incomplete_tool_call_indices.add(self.current_tool_id + 1)
            has_complete_call = self.current_tool_id >= (1 if self._in_call else 0)
            if not has_complete_call:
                logger.warning(
                    "Kimi K3 tools section ended with no complete tool call; "
                    "dropping %d buffered chars",
                    len(self._buffer) - self._tool_pos,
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
