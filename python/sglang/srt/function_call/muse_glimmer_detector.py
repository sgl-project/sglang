import json
import logging
import re
from typing import Dict, List, Optional, Set
from xml.sax.saxutils import unescape

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.muse_glimmer_format import (
    EOM,
    EOT,
    FUNCTION_CALLS_CLOSE,
    FUNCTION_CALLS_OPEN,
    INVOKE_CLOSE,
    INVOKE_OPEN,
    MAX_MARKER,
    MESSAGE,
    RECIPIENT_RE,
    START,
    could_start_header,
    has_atem_markers,
    partial_marker_len,
)

logger = logging.getLogger(__name__)

_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>')
_PARAM_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)'
    r"</atem:parameter>",
    re.DOTALL,
)

# Recipients whose bodies are prose, never tool calls.
_NON_TOOL_RECIPIENTS = frozenset({"commentary", "self", "user"})


def _is_tool_channel(recipient: Optional[str]) -> bool:
    """True when this channel routes to a tool."""
    return recipient is not None and recipient not in _NON_TOOL_RECIPIENTS


def _decode_name(name: str) -> str:
    # Invert the template's esc_attr once. Argument bodies are not attributes.
    return unescape(name, {"&quot;": '"', "&#39;": "'"})


def _decode_value(raw: str):
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _normalize_name(emitted: str, registered: Set[str]) -> str:
    """Map ``Bash.Bash``, ``Bash.command`` or ``Bash.`` to a declared ``Bash``.

    Muse can treat a bare tool name as a namespace and add a suffix of its own.
    Next to a declared ``Bash.run``, only the doubled form is unambiguous.
    """
    if not registered or emitted in registered:
        return emitted
    head, dot, tail = emitted.partition(".")
    if (
        dot
        and "." not in tail
        and head in registered
        and (head == tail or not any(n.startswith(f"{head}.") for n in registered))
    ):
        return head
    # Matching the last component alone can route a call to another namespace.
    return emitted


class MuseGlimmerDetector(BaseFormatDetector):
    """Format detector for Muse Glimmer's ATEM tool-call blocks."""

    def __init__(self, required_name: Optional[str] = None):
        super().__init__()
        self._required_name = required_name
        # Streaming channel state.
        self._recipient: Optional[str] = None
        self._in_body = False
        self._at_stream_start = True
        # Name of the invoke whose arguments are still arriving, if any.
        self._open_invoke: Optional[str] = None

    def get_required_tool_parser(self, tool_choice):
        # Named calls use native ATEM without a grammar to enforce the name.
        if isinstance(tool_choice, ToolChoice):
            return MuseGlimmerDetector(required_name=tool_choice.function.name)
        return None

    def has_tool_call(self, text: str) -> bool:
        return has_atem_markers(text)

    def _registered_names(self, tools: Optional[List[Tool]]) -> Set[str]:
        return {t.function.name for t in tools or [] if t.function and t.function.name}

    def _emit_call(
        self, name: str, args: Dict, registered: Set[str]
    ) -> Optional[ToolCallItem]:
        """Build one ToolCallItem, honoring the unknown-tool policy."""
        name = _normalize_name(name, registered)
        if self._required_name is not None and name != self._required_name:
            logger.warning("Skipping function %s outside the named tool choice", name)
            return None
        if name not in registered:
            logger.warning("Model attempted to call undefined function: %s", name)
            if not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
                return None
        self.current_tool_id += 1
        parameters = json.dumps(args, ensure_ascii=False)
        self.prev_tool_call_arr.append({"name": name, "arguments": args})
        self.streamed_args_for_tool.append(parameters)
        return ToolCallItem(
            tool_index=self.current_tool_id, name=name, parameters=parameters
        )

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        result = self.parse_streaming_increment(text, tools)
        end = self.finish(tools)
        return StreamingParseResult(
            normal_text=result.normal_text + end.normal_text,
            calls=result.calls + end.calls,
        )

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        registered = self._registered_names(tools)
        calls: List[ToolCallItem] = []
        normal_parts: List[str] = []

        if self._buffer:
            if self._in_body:
                self._consume_body(
                    self._buffer,
                    registered,
                    calls,
                    normal_parts,
                    final=True,
                )
            else:
                # Truncated header: no body ever arrived, keep it as text.
                normal_parts.append(self._buffer)
            self._buffer = ""

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)

    def _held_back(self, text: str) -> int:
        markers = (MESSAGE, EOM, EOT, START, FUNCTION_CALLS_OPEN, INVOKE_OPEN)
        return partial_marker_len(text, markers, MAX_MARKER)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        registered = self._registered_names(tools)
        calls: List[ToolCallItem] = []
        normal_parts: List[str] = []

        while self._buffer:
            if not self._in_body:
                # Resolve the channel header before anything can be emitted.
                if self._at_stream_start and could_start_header(self._buffer):
                    pass
                else:
                    ws = len(self._buffer) - len(self._buffer.lstrip())
                    head = self._buffer[ws : ws + len(START)]
                    if not START.startswith(head):
                        # Unframed prose: no header is coming.
                        self._in_body = True
                        self._recipient = None
                        self._at_stream_start = False
                        continue
                    if ws:
                        normal_parts.append(self._buffer[:ws])
                        self._buffer = self._buffer[ws:]
                    if len(head) < len(START):
                        break  # Partial "<|start|>", wait for the rest.

                idx = self._buffer.find(MESSAGE)
                if idx == -1:
                    break
                header = self._buffer[:idx]
                m = RECIPIENT_RE.search(header)
                self._recipient = m.group(1) if m else "user"
                self._buffer = self._buffer[idx + len(MESSAGE) :]
                self._in_body = True
                self._at_stream_start = False
                continue

            # Inside a body: find the terminator, if it has arrived.
            end_at, end_len = -1, 0
            for tok in (EOM, EOT):
                i = self._buffer.find(tok)
                if i != -1 and (end_at == -1 or i < end_at):
                    end_at, end_len = i, len(tok)

            if end_at == -1:
                keep = self._held_back(self._buffer)
                chunk = self._buffer[: len(self._buffer) - keep]
                if not chunk:
                    break
                consumed = self._consume_body(
                    chunk, registered, calls, normal_parts, final=False
                )
                if consumed == 0:
                    break
                self._buffer = self._buffer[consumed:]
                continue

            self._consume_body(
                self._buffer[:end_at],
                registered,
                calls,
                normal_parts,
                final=True,
            )
            self._buffer = self._buffer[end_at + end_len :]
            self._in_body = False
            self._recipient = None
            self._open_invoke = None

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)

    def _consume_body(
        self,
        chunk: str,
        registered: Set[str],
        calls: List[ToolCallItem],
        normal_parts: List[str],
        final: bool,
    ) -> int:
        if not _is_tool_channel(self._recipient):
            normal_parts.append(chunk)
            return len(chunk)

        pos = 0
        while pos < len(chunk):
            if self._open_invoke is None:
                m = _INVOKE_OPEN_RE.search(chunk, pos)
                if m is None:
                    return pos if not final else len(chunk)
                self._open_invoke = _decode_name(m.group("name"))
                pos = m.end()
                continue

            close_at = chunk.find(INVOKE_CLOSE, pos)
            if close_at == -1:
                return pos if not final else len(chunk)
            body = chunk[pos:close_at]
            args = {
                _decode_name(pm.group("key")): _decode_value(pm.group("value"))
                for pm in _PARAM_RE.finditer(body)
            }
            item = self._emit_call(self._open_invoke, args, registered)
            if item is not None:
                calls.append(item)
            self._open_invoke = None
            pos = close_at + len(INVOKE_CLOSE)

        return len(chunk)

    def supports_structural_tag(self) -> bool:
        return False

    def parses_required_natively(self) -> bool:
        """The model only ever emits ATEM tool calls, so the JSON-array grammar
        the default required/named path forces cannot parse its output."""
        return True

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=f'{FUNCTION_CALLS_OPEN}\n{INVOKE_OPEN} name="{name}">',
            end=f"{INVOKE_CLOSE}\n{FUNCTION_CALLS_CLOSE}",
            trigger=FUNCTION_CALLS_OPEN,
        )
