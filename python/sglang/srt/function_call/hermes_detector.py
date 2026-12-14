import json
import logging
import re
from enum import Enum, auto

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)

_WS_CHARS = frozenset(" \t\r\n")
_WS_RE = re.compile(r"[ \t\r\n]*")
_STRING_SPECIAL_RE = re.compile(r'["\\\x00-\x1f]')
_SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

# Incremental JSON value scanner statuses
_SCAN_NEED_MORE = 0
_SCAN_COMPLETE = 1
_SCAN_ERROR = 2

# Incremental JSON value scanner modes
_VAL_EXPECT = 0
_VAL_OBJ_KEY = 1
_VAL_OBJ_COLON = 2
_VAL_AFTER = 3
_VAL_STRING = 4
_VAL_NUMBER = 5
_VAL_LITERAL = 6

# Container stack frame tags
_OBJ_START = 0
_OBJ_KEY = 1
_OBJ_VAL = 2
_ARR_START = 3
_ARR_VAL = 4

# Number DFA states
_NUM_SIGN = 0
_NUM_ZERO = 1
_NUM_INT = 2
_NUM_DOT = 3
_NUM_FRAC = 4
_NUM_EXP = 5
_NUM_EXP_SIGN = 6
_NUM_EXP_DIGITS = 7


class _StreamState(Enum):
    OUTSIDE = auto()
    IN_CALL_OBJ = auto()
    EXPECT_EOT = auto()
    DRAIN_TO_EOT = auto()


class _CallObjState(Enum):
    EXPECT_OPEN_BRACE = auto()
    EXPECT_KEY_OR_END = auto()
    EXPECT_KEY = auto()
    IN_KEY_STRING = auto()
    EXPECT_COLON = auto()
    EXPECT_VALUE = auto()
    IN_NAME_STRING = auto()
    IN_VALUE_SCAN = auto()
    AFTER_VALUE = auto()


class _ValueAction(Enum):
    STREAM = auto()
    BUFFER = auto()
    SKIP = auto()


def _skip_ws(buf: str, pos: int) -> int:
    n = len(buf)
    if pos < n and buf[pos] in _WS_CHARS:
        return _WS_RE.match(buf, pos).end()
    return pos


def _scan_json_string_body(buf: str, pos: int) -> tuple[int, int]:
    """Scan characters inside a JSON string starting after its opening quote.

    Returns ``(new_pos, status)`` where:
      - ``_SCAN_COMPLETE``: closing quote was consumed; ``new_pos`` is right after ``"``.
      - ``_SCAN_NEED_MORE``: need more input; ``buf[pos:new_pos]`` is valid string content
        and any trailing incomplete escape (1..5 bytes) is left at ``buf[new_pos:]``.
      - ``_SCAN_ERROR``: invalid escape or unescaped control character encountered.
    """
    n = len(buf)
    while pos < n:
        m = _STRING_SPECIAL_RE.search(buf, pos)
        if m is None:
            return n, _SCAN_NEED_MORE
        idx = m.start()
        ch = m.group()
        if ch == '"':
            return idx + 1, _SCAN_COMPLETE
        if ch == "\\":
            if idx + 1 >= n:
                return idx, _SCAN_NEED_MORE
            nxt = buf[idx + 1]
            if nxt == "u":
                end_hex = min(idx + 6, n)
                for k in range(idx + 2, end_hex):
                    if buf[k] not in _HEX_DIGITS:
                        return idx, _SCAN_ERROR
                if idx + 6 > n:
                    return idx, _SCAN_NEED_MORE
                pos = idx + 6
                continue
            if nxt in _SIMPLE_ESCAPES:
                pos = idx + 2
                continue
            return idx, _SCAN_ERROR
        return idx, _SCAN_ERROR
    return n, _SCAN_NEED_MORE


class _IncrementalJsonValueScanner:
    """Single-pass O(n) RFC 8259 incremental scanner for a single JSON value.

    Never re-parses previously consumed text: advances strictly forward through
    each incoming chunk, jumping across string interiors in C via regex.
    """

    __slots__ = ("in_key", "lit_pos", "lit_target", "mode", "num_state", "stack")

    def __init__(self) -> None:
        self.stack: list[int] = []
        self.mode: int = _VAL_EXPECT
        self.in_key: bool = False
        self.num_state: int = _NUM_SIGN
        self.lit_target: str = ""
        self.lit_pos: int = 0

    def reset(self) -> None:
        self.stack.clear()
        self.mode = _VAL_EXPECT
        self.in_key = False
        self.num_state = _NUM_SIGN
        self.lit_target = ""
        self.lit_pos = 0

    def advance(self, buf: str, pos: int) -> tuple[int, int]:
        """Advance through ``buf`` starting at ``pos``.

        Returns ``(new_pos, status)`` where ``buf[pos:new_pos]`` is the consumed
        slice of the JSON value and ``status`` is ``_SCAN_NEED_MORE``,
        ``_SCAN_COMPLETE``, or ``_SCAN_ERROR``.
        """
        n = len(buf)
        stack = self.stack
        mode = self.mode

        while True:
            if mode == _VAL_AFTER and not stack:
                self.mode = mode
                return pos, _SCAN_COMPLETE
            if pos >= n:
                self.mode = mode
                return pos, _SCAN_NEED_MORE

            if mode == _VAL_STRING:
                pos, status = _scan_json_string_body(buf, pos)
                if status == _SCAN_COMPLETE:
                    mode = _VAL_OBJ_COLON if self.in_key else _VAL_AFTER
                    continue
                self.mode = mode
                return pos, status

            if mode == _VAL_EXPECT:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    self.mode = mode
                    return pos, _SCAN_NEED_MORE
                ch = buf[pos]
                if ch == "{":
                    pos += 1
                    stack.append(_OBJ_START)
                    mode = _VAL_OBJ_KEY
                    continue
                if ch == "[":
                    pos += 1
                    stack.append(_ARR_START)
                    continue
                if ch == "]" and stack and stack[-1] == _ARR_START:
                    pos += 1
                    stack.pop()
                    mode = _VAL_AFTER
                    continue
                if ch == '"':
                    pos += 1
                    self.in_key = False
                    mode = _VAL_STRING
                    continue
                if ch == "t":
                    pos += 1
                    self.lit_target = "true"
                    self.lit_pos = 1
                    mode = _VAL_LITERAL
                    continue
                if ch == "f":
                    pos += 1
                    self.lit_target = "false"
                    self.lit_pos = 1
                    mode = _VAL_LITERAL
                    continue
                if ch == "n":
                    pos += 1
                    self.lit_target = "null"
                    self.lit_pos = 1
                    mode = _VAL_LITERAL
                    continue
                if ch == "-":
                    pos += 1
                    self.num_state = _NUM_SIGN
                    mode = _VAL_NUMBER
                    continue
                if ch == "0":
                    pos += 1
                    self.num_state = _NUM_ZERO
                    mode = _VAL_NUMBER
                    continue
                if "1" <= ch <= "9":
                    pos += 1
                    self.num_state = _NUM_INT
                    mode = _VAL_NUMBER
                    continue
                self.mode = mode
                return pos, _SCAN_ERROR

            if mode == _VAL_OBJ_KEY:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    self.mode = mode
                    return pos, _SCAN_NEED_MORE
                ch = buf[pos]
                if ch == "}" and stack[-1] == _OBJ_START:
                    pos += 1
                    stack.pop()
                    mode = _VAL_AFTER
                    continue
                if ch == '"':
                    pos += 1
                    self.in_key = True
                    mode = _VAL_STRING
                    continue
                self.mode = mode
                return pos, _SCAN_ERROR

            if mode == _VAL_OBJ_COLON:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    self.mode = mode
                    return pos, _SCAN_NEED_MORE
                if buf[pos] == ":":
                    pos += 1
                    stack[-1] = _OBJ_VAL
                    mode = _VAL_EXPECT
                    continue
                self.mode = mode
                return pos, _SCAN_ERROR

            if mode == _VAL_AFTER:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    self.mode = mode
                    return pos, _SCAN_NEED_MORE
                ch = buf[pos]
                top = stack[-1]
                if top == _OBJ_VAL:
                    if ch == ",":
                        pos += 1
                        stack[-1] = _OBJ_KEY
                        mode = _VAL_OBJ_KEY
                        continue
                    if ch == "}":
                        pos += 1
                        stack.pop()
                        continue
                else:
                    if ch == ",":
                        pos += 1
                        stack[-1] = _ARR_VAL
                        mode = _VAL_EXPECT
                        continue
                    if ch == "]":
                        pos += 1
                        stack.pop()
                        continue
                self.mode = mode
                return pos, _SCAN_ERROR

            if mode == _VAL_LITERAL:
                rem = len(self.lit_target) - self.lit_pos
                avail = min(rem, n - pos)
                if (
                    buf[pos : pos + avail]
                    != self.lit_target[self.lit_pos : self.lit_pos + avail]
                ):
                    self.mode = mode
                    return pos, _SCAN_ERROR
                pos += avail
                self.lit_pos += avail
                if self.lit_pos == len(self.lit_target):
                    mode = _VAL_AFTER
                    continue
                self.mode = mode
                return pos, _SCAN_NEED_MORE

            if mode == _VAL_NUMBER:
                ns = self.num_state
                while pos < n:
                    ch = buf[pos]
                    if ns == _NUM_SIGN:
                        if ch == "0":
                            ns = _NUM_ZERO
                            pos += 1
                        elif "1" <= ch <= "9":
                            ns = _NUM_INT
                            pos += 1
                        else:
                            self.num_state = ns
                            self.mode = mode
                            return pos, _SCAN_ERROR
                    elif ns == _NUM_ZERO:
                        if ch == ".":
                            ns = _NUM_DOT
                            pos += 1
                        elif ch in "eE":
                            ns = _NUM_EXP
                            pos += 1
                        elif "0" <= ch <= "9":
                            self.num_state = ns
                            self.mode = mode
                            return pos, _SCAN_ERROR
                        else:
                            mode = _VAL_AFTER
                            break
                    elif ns == _NUM_INT:
                        if "0" <= ch <= "9":
                            pos += 1
                        elif ch == ".":
                            ns = _NUM_DOT
                            pos += 1
                        elif ch in "eE":
                            ns = _NUM_EXP
                            pos += 1
                        else:
                            mode = _VAL_AFTER
                            break
                    elif ns == _NUM_DOT:
                        if "0" <= ch <= "9":
                            ns = _NUM_FRAC
                            pos += 1
                        else:
                            self.num_state = ns
                            self.mode = mode
                            return pos, _SCAN_ERROR
                    elif ns == _NUM_FRAC:
                        if "0" <= ch <= "9":
                            pos += 1
                        elif ch in "eE":
                            ns = _NUM_EXP
                            pos += 1
                        else:
                            mode = _VAL_AFTER
                            break
                    elif ns == _NUM_EXP:
                        if ch in "+-":
                            ns = _NUM_EXP_SIGN
                            pos += 1
                        elif "0" <= ch <= "9":
                            ns = _NUM_EXP_DIGITS
                            pos += 1
                        else:
                            self.num_state = ns
                            self.mode = mode
                            return pos, _SCAN_ERROR
                    elif ns == _NUM_EXP_SIGN:
                        if "0" <= ch <= "9":
                            ns = _NUM_EXP_DIGITS
                            pos += 1
                        else:
                            self.num_state = ns
                            self.mode = mode
                            return pos, _SCAN_ERROR
                    else:  # _NUM_EXP_DIGITS
                        if "0" <= ch <= "9":
                            pos += 1
                        else:
                            mode = _VAL_AFTER
                            break
                self.num_state = ns
                continue


class HermesDetector(BaseFormatDetector):
    """
    Detector for Hermes tool call format.

    Format:
        <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.tool_call_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL
        )
        self._normal_text_buffer = ""

        # Incremental O(n) streaming parser state.
        self._stream_state: _StreamState = _StreamState.OUTSIDE
        self._call_state: _CallObjState = _CallObjState.EXPECT_OPEN_BRACE
        self._value_scanner = _IncrementalJsonValueScanner()
        self._value_action: _ValueAction = _ValueAction.SKIP
        self._token_chunks: list[str] = []
        self._current_key: str | None = None
        self._call_name: str | None = None
        self._name_seen: bool = False
        self._args_seen: bool = False
        self._drop_current_call: bool = False
        self._deferred_args_chunks: list[str] = []
        self._active_tool_id: int = -1
        self._active_args_chunks: list[str] = []
        self._eot_ws_chunks: list[str] = []

    @property
    def streamed_args_for_tool(self) -> list[str]:
        self._flush_active_streamed_args()
        return self._streamed_args_for_tool

    @streamed_args_for_tool.setter
    def streamed_args_for_tool(self, value: list[str]) -> None:
        self._streamed_args_for_tool = value

    def _flush_active_streamed_args(self) -> None:
        active_id = getattr(self, "_active_tool_id", -1)
        chunks = getattr(self, "_active_args_chunks", None)
        if active_id >= 0 and chunks:
            self._streamed_args_for_tool[active_id] += "".join(chunks)
            chunks.clear()

    def _reset_call_state(self) -> None:
        self._call_state = _CallObjState.EXPECT_OPEN_BRACE
        self._value_scanner.reset()
        self._value_action = _ValueAction.SKIP
        self._token_chunks.clear()
        self._current_key = None
        self._call_name = None
        self._name_seen = False
        self._args_seen = False
        self._drop_current_call = False
        self._deferred_args_chunks.clear()
        self._active_tool_id = -1
        self._active_args_chunks.clear()

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        calls = []
        try:
            for match in self.tool_call_regex.findall(text):
                raw = match[0] or match[1]
                if not raw:
                    continue
                parsed = json.loads(raw.strip())
                calls.extend(self.parse_base_json(parsed, tools))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            return StreamingParseResult(normal_text=text)

    def _clean_normal_text(self, text: str) -> str:
        if not text:
            return text

        self._normal_text_buffer += text

        if self.eot_token in self._normal_text_buffer:
            cleaned = self._normal_text_buffer.replace(self.eot_token, "")
            self._normal_text_buffer = ""
            return cleaned

        partial_len = self._ends_with_partial_token(
            self._normal_text_buffer, self.eot_token
        )
        if partial_len:
            safe_text = self._normal_text_buffer[:-partial_len]
            self._normal_text_buffer = self._normal_text_buffer[-partial_len:]
            return safe_text

        cleaned = self._normal_text_buffer
        self._normal_text_buffer = ""
        return cleaned

    @staticmethod
    def _emit_normal(segments: list[StreamingParseResult], text: str) -> None:
        if not text:
            return
        if segments[-1].calls:
            segments.append(StreamingParseResult())
        segments[-1].normal_text += text

    @staticmethod
    def _emit_call(segments: list[StreamingParseResult], item: ToolCallItem) -> None:
        segments[-1].calls.append(item)

    @staticmethod
    def _merge_segments(segments: list[StreamingParseResult]) -> StreamingParseResult:
        if len(segments) == 1:
            return segments[0]
        return StreamingParseResult(
            normal_text="".join(seg.normal_text for seg in segments),
            calls=[call for seg in segments for call in seg.calls],
        )

    def _validate_tool_name(self, name: str, tools: list[Tool]) -> bool:
        tool_indices = self._get_tool_indices(tools)
        if name and name in tool_indices:
            return True
        logger.warning(f"Model attempted to call undefined function: {name}")
        return bool(name) and bool(envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get())

    def _open_tool_call(self, name: str, segments: list[StreamingParseResult]) -> None:
        if self.current_tool_id == -1:
            self.current_tool_id = 0
        tool_id = self.current_tool_id
        while len(self._streamed_args_for_tool) <= tool_id:
            self._streamed_args_for_tool.append("")
        while len(self.prev_tool_call_arr) <= tool_id:
            self.prev_tool_call_arr.append({})
        self.prev_tool_call_arr[tool_id] = {"name": name, "arguments": ""}
        self._active_tool_id = tool_id
        self._active_args_chunks.clear()
        self.current_tool_name_sent = True
        self._call_name = name
        self._emit_call(
            segments,
            ToolCallItem(tool_index=tool_id, name=name, parameters=""),
        )
        if self._deferred_args_chunks:
            deferred = "".join(self._deferred_args_chunks)
            self._deferred_args_chunks.clear()
            if deferred:
                self._active_args_chunks.append(deferred)
                self._emit_call(
                    segments,
                    ToolCallItem(tool_index=tool_id, name=None, parameters=deferred),
                )

    def _finalize_tool_call(
        self, segments: list[StreamingParseResult], *, malformed: bool = False
    ) -> None:
        if self.current_tool_name_sent and self._active_tool_id >= 0:
            tool_id = self._active_tool_id
            if not malformed and not self._args_seen:
                self._active_args_chunks.append("{}")
                self._emit_call(
                    segments,
                    ToolCallItem(tool_index=tool_id, name=None, parameters="{}"),
                )
            self._flush_active_streamed_args()
            raw_args = self._streamed_args_for_tool[tool_id]
            if not malformed and raw_args:
                try:
                    parsed_args = json.loads(raw_args)
                except (json.JSONDecodeError, RecursionError, ValueError):
                    parsed_args = raw_args
                self.prev_tool_call_arr[tool_id] = {
                    "name": self._call_name,
                    "arguments": parsed_args,
                }
            self.current_tool_name_sent = False
            self.current_tool_id += 1
        self._reset_call_state()

    def _abort_malformed_call(self, segments: list[StreamingParseResult]) -> None:
        self._finalize_tool_call(segments, malformed=True)
        self._stream_state = _StreamState.DRAIN_TO_EOT

    def _advance_outside(self, segments: list[StreamingParseResult]) -> bool:
        buf = self._buffer
        bot_pos = buf.find(self.bot_token)
        if bot_pos == -1:
            partial_bot = self._ends_with_partial_token(buf, self.bot_token)
            partial_eot = self._ends_with_partial_token(buf, self.eot_token)
            keep = max(partial_bot, partial_eot)
            if keep:
                safe = buf[:-keep]
                self._buffer = buf[-keep:]
            else:
                safe = buf
                self._buffer = ""
            cleaned = self._clean_normal_text(safe)
            self._emit_normal(segments, cleaned)
            return False

        if bot_pos > 0:
            cleaned = self._clean_normal_text(buf[:bot_pos])
            self._emit_normal(segments, cleaned)
        if self._normal_text_buffer:
            self._emit_normal(segments, self._normal_text_buffer)
            self._normal_text_buffer = ""
        self._buffer = buf[bot_pos + len(self.bot_token) :]
        self._reset_call_state()
        self._stream_state = _StreamState.IN_CALL_OBJ
        return True

    def _advance_expect_eot(self, segments: list[StreamingParseResult]) -> bool:
        buf = self._buffer
        pos = _skip_ws(buf, 0)
        if pos > 0:
            self._eot_ws_chunks.append(buf[:pos])
            buf = buf[pos:]
            self._buffer = buf
        if not buf:
            return False
        if buf.startswith(self.eot_token):
            self._eot_ws_chunks.clear()
            self._buffer = buf[len(self.eot_token) :]
            self._stream_state = _StreamState.OUTSIDE
            return True
        if self.eot_token.startswith(buf):
            return False
        # Non-EOT content immediately followed the closed JSON object.
        if self._eot_ws_chunks:
            self._emit_normal(segments, "".join(self._eot_ws_chunks))
            self._eot_ws_chunks.clear()
        self._stream_state = _StreamState.OUTSIDE
        return True

    def _advance_drain_to_eot(self) -> bool:
        buf = self._buffer
        eot_pos = buf.find(self.eot_token)
        bot_pos = buf.find(self.bot_token)
        if eot_pos != -1 and (bot_pos == -1 or eot_pos < bot_pos):
            self._buffer = buf[eot_pos + len(self.eot_token) :]
            self._stream_state = _StreamState.OUTSIDE
            return True
        if bot_pos != -1:
            self._buffer = buf[bot_pos + len(self.bot_token) :]
            self._reset_call_state()
            self._stream_state = _StreamState.IN_CALL_OBJ
            return True
        keep = max(
            self._ends_with_partial_token(buf, self.eot_token),
            self._ends_with_partial_token(buf, self.bot_token),
        )
        self._buffer = buf[-keep:] if keep else ""
        return False

    def _advance_call_obj(
        self, tools: list[Tool], segments: list[StreamingParseResult]
    ) -> bool:
        buf = self._buffer
        n = len(buf)
        pos = 0

        while pos < n:
            st = self._call_state

            if st is _CallObjState.EXPECT_OPEN_BRACE:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    break
                if buf[pos] == "{":
                    pos += 1
                    self._call_state = _CallObjState.EXPECT_KEY_OR_END
                    continue
                self._buffer = buf[pos:]
                self._abort_malformed_call(segments)
                return True

            if st is _CallObjState.EXPECT_KEY_OR_END or st is _CallObjState.EXPECT_KEY:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    break
                ch = buf[pos]
                if ch == "}" and st is _CallObjState.EXPECT_KEY_OR_END:
                    pos += 1
                    self._buffer = buf[pos:]
                    self._finalize_tool_call(segments)
                    self._eot_ws_chunks.clear()
                    self._stream_state = _StreamState.EXPECT_EOT
                    return True
                if ch == '"':
                    pos += 1
                    self._token_chunks = ['"']
                    self._call_state = _CallObjState.IN_KEY_STRING
                    continue
                self._buffer = buf[pos:]
                self._abort_malformed_call(segments)
                return True

            if st is _CallObjState.IN_KEY_STRING:
                new_pos, status = _scan_json_string_body(buf, pos)
                if new_pos > pos:
                    self._token_chunks.append(buf[pos:new_pos])
                pos = new_pos
                if status == _SCAN_NEED_MORE:
                    break
                if status == _SCAN_ERROR:
                    self._buffer = buf[pos:]
                    self._abort_malformed_call(segments)
                    return True
                raw_key = "".join(self._token_chunks)
                self._token_chunks.clear()
                try:
                    self._current_key = json.loads(raw_key)
                except (json.JSONDecodeError, ValueError):
                    self._buffer = buf[pos:]
                    self._abort_malformed_call(segments)
                    return True
                self._call_state = _CallObjState.EXPECT_COLON
                continue

            if st is _CallObjState.EXPECT_COLON:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    break
                if buf[pos] == ":":
                    pos += 1
                    self._call_state = _CallObjState.EXPECT_VALUE
                    continue
                self._buffer = buf[pos:]
                self._abort_malformed_call(segments)
                return True

            if st is _CallObjState.EXPECT_VALUE:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    break
                key = self._current_key
                if key == "name" and not self._name_seen:
                    if buf[pos] == '"':
                        pos += 1
                        self._token_chunks = ['"']
                        self._call_state = _CallObjState.IN_NAME_STRING
                        continue
                    self._name_seen = True
                    self._drop_current_call = True
                    self._deferred_args_chunks.clear()
                    self._value_action = _ValueAction.SKIP
                elif key in ("arguments", "parameters") and not self._args_seen:
                    self._args_seen = True
                    if self._drop_current_call:
                        self._value_action = _ValueAction.SKIP
                    elif self.current_tool_name_sent:
                        self._value_action = _ValueAction.STREAM
                    else:
                        self._value_action = _ValueAction.BUFFER
                else:
                    self._value_action = _ValueAction.SKIP
                self._value_scanner.reset()
                self._call_state = _CallObjState.IN_VALUE_SCAN
                continue

            if st is _CallObjState.IN_NAME_STRING:
                new_pos, status = _scan_json_string_body(buf, pos)
                if new_pos > pos:
                    self._token_chunks.append(buf[pos:new_pos])
                pos = new_pos
                if status == _SCAN_NEED_MORE:
                    break
                if status == _SCAN_ERROR:
                    self._buffer = buf[pos:]
                    self._abort_malformed_call(segments)
                    return True
                raw_name = "".join(self._token_chunks)
                self._token_chunks.clear()
                try:
                    func_name = json.loads(raw_name)
                except (json.JSONDecodeError, ValueError):
                    self._buffer = buf[pos:]
                    self._abort_malformed_call(segments)
                    return True
                self._name_seen = True
                if isinstance(func_name, str) and self._validate_tool_name(
                    func_name, tools
                ):
                    self._open_tool_call(func_name, segments)
                else:
                    self._drop_current_call = True
                    self._deferred_args_chunks.clear()
                self._call_state = _CallObjState.AFTER_VALUE
                continue

            if st is _CallObjState.IN_VALUE_SCAN:
                new_pos, status = self._value_scanner.advance(buf, pos)
                if status == _SCAN_ERROR:
                    self._buffer = buf[new_pos:]
                    self._abort_malformed_call(segments)
                    return True
                if new_pos > pos:
                    chunk = buf[pos:new_pos]
                    if self._value_action is _ValueAction.STREAM:
                        self._active_args_chunks.append(chunk)
                        self._emit_call(
                            segments,
                            ToolCallItem(
                                tool_index=self._active_tool_id,
                                name=None,
                                parameters=chunk,
                            ),
                        )
                    elif self._value_action is _ValueAction.BUFFER:
                        self._deferred_args_chunks.append(chunk)
                pos = new_pos
                if status == _SCAN_NEED_MORE:
                    break
                self._call_state = _CallObjState.AFTER_VALUE
                continue

            if st is _CallObjState.AFTER_VALUE:
                pos = _skip_ws(buf, pos)
                if pos >= n:
                    break
                ch = buf[pos]
                if ch == ",":
                    pos += 1
                    self._call_state = _CallObjState.EXPECT_KEY
                    continue
                if ch == "}":
                    pos += 1
                    self._buffer = buf[pos:]
                    self._finalize_tool_call(segments)
                    self._eot_ws_chunks.clear()
                    self._stream_state = _StreamState.EXPECT_EOT
                    return True
                self._buffer = buf[pos:]
                self._abort_malformed_call(segments)
                return True

        self._buffer = buf[pos:]
        return False

    def parse_streaming_segments(
        self, new_text: str, tools: list[Tool]
    ) -> list[StreamingParseResult]:
        """Single-pass O(n) streaming parser preserving generation order."""
        if new_text:
            self._buffer += new_text
        segments = [StreamingParseResult()]
        while self._buffer:
            state = self._stream_state
            if state is _StreamState.OUTSIDE:
                if not self._advance_outside(segments):
                    break
            elif state is _StreamState.IN_CALL_OBJ:
                if not self._advance_call_obj(tools, segments):
                    break
            elif state is _StreamState.EXPECT_EOT:
                if not self._advance_expect_eot(segments):
                    break
            else:
                if not self._advance_drain_to_eot():
                    break
        return segments

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """
        Streaming parsing: handle normal text, partial tags, and tool calls.
        """
        return self._merge_segments(self.parse_streaming_segments(new_text, tools))

    def finish_streaming_segments(
        self, tools: list[Tool]
    ) -> list[StreamingParseResult]:
        del tools
        segments = [StreamingParseResult()]
        if self._stream_state is _StreamState.OUTSIDE:
            pending = self._normal_text_buffer + self._buffer
            self._normal_text_buffer = ""
            self._buffer = ""
            if pending:
                self._emit_normal(segments, pending.replace(self.eot_token, ""))
        elif self._stream_state is _StreamState.EXPECT_EOT:
            self._eot_ws_chunks.clear()
            self._buffer = ""
            self._stream_state = _StreamState.OUTSIDE
        else:
            self._flush_active_streamed_args()
            self._buffer = ""
        return segments

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        return self._merge_segments(self.finish_streaming_segments(tools))

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>{"name":"' + name + '", "arguments":',
            end="}</tool_call>",
            trigger="<tool_call>",
        )
