import json
import logging
import re
from typing import Any, List, Literal, Optional, Union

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
    TOOLS_CLOSE,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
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
_SEP = "<|sep|>"


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _parse_attrs(attrs: str) -> dict:
    return {m["k"]: _unescape_attr(m["v"]) for m in _ATTR_RE.finditer(attrs)}


def _skippable_len(text: str, opener: str, stops: tuple[str, ...]) -> int:
    """How much of ``text`` to skip before the next element can start.

    The next element is an ``opener`` header (the tag, whitespace, then
    attributes up to ``<|sep|>``) or one of ``stops``. Stray text, a header
    without whitespace after its tag and a header that a stop cuts short are
    skipped, as the non-streaming ``finditer`` skips them. Returns 0 when
    ``text`` starts with a stop or may still grow into an element.
    """
    markers = (opener, *stops)
    if (
        text.startswith(stops)
        or any(marker.startswith(text) for marker in markers)
        # A header still waiting for its <|sep|>; with one, it matched or a
        # stop cut it short.
        or (re.match(re.escape(opener) + r"\s", text) and _SEP not in text)
    ):
        return 0
    starts = [i for marker in markers if (i := text.find(marker, 1)) >= 0]
    if starts:
        return min(starts)
    # Keep a marker the next chunk may complete.
    return len(text) - partial_suffix_len(text, list(markers))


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

    def get_answer_structural_tag(
        self,
        tools: List[Tool],
        answer_format: Any,
        *,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
        strict_arguments: bool = False,
        any_whitespace: bool = True,
        max_whitespace_cnt: Optional[int] = None,
    ) -> Optional[StructuralTag]:
        return get_kimik3_answer_structural_tag(
            tools=tools,
            answer_format=answer_format,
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
        open_idx = text.find(self.bot_token)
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
            # Where the non-streaming decoder ends the call or the section.
            stops = (call_close, TOOLS_CLOSE) if self._in_call else (TOOLS_CLOSE,)
            header = re.match(
                rf"<\|open\|>{tag}\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>",
                remaining,
                re.DOTALL,
            )
            if header is not None and any(stop in header[0] for stop in stops):
                # A stop cut the header short: its <|sep|> is the stop's.
                header = None
            if header is None:
                # Skip what cannot start the next element, as the non-streaming
                # decoder does; wait on an incomplete header or the tools close.
                skip = _skippable_len(remaining, f"<|open|>{tag}", stops)
                if not skip:
                    break
                self._tool_pos += skip
                continue
            attrs = _parse_attrs(header["attrs"])
            if not self._in_call:
                name = attrs.get("tool", "")
                if not name:
                    # Skip the whole call, as the non-streaming decoder does;
                    # the tools close before its close ends the section.
                    end = remaining.find(call_close, header.end())
                    cut = remaining.find(TOOLS_CLOSE, header.end())
                    if cut >= 0 and (end < 0 or cut < end):
                        self._tool_pos += cut
                        continue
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
        open_idx = self._buffer.find(self.bot_token)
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


class KimiK3UnwrappedDetector(KimiK3Detector):
    """KimiK3Detector for content the kimi_k3 reasoning parser has already
    taken out of its response channel, so markers left in it are answer text."""

    def _emit_normal_text(self, limit: int | None = None) -> str:
        if limit is None:
            limit = len(self._buffer) - partial_suffix_len(
                self._buffer, [self.bot_token]
            )
        if limit <= self._sent_normal_idx:
            return ""
        pending = self._buffer[self._sent_normal_idx : limit]
        self._sent_normal_idx = limit
        return pending
