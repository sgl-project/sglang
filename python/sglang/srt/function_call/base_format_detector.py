import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import orjson
from partial_json_parser.core.exceptions import MalformedJSON
from partial_json_parser.core.options import Allow

try:
    from xgrammar import StructuralTag, get_model_structural_tag
except ImportError:
    StructuralTag = Any
    get_model_structural_tag = None

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    _find_common_prefix,
    _is_complete_json,
    _partial_json_loads,
    localize_root_refs,
)

logger = logging.getLogger(__name__)

# A call takes a few steps; the bound only stops a detector that never idles.
_MAX_STEPS_PER_CHUNK = 1024


class BaseFormatDetector(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(self):
        # Streaming state management
        # Buffer for accumulating incomplete patterns that arrive across multiple streaming chunks
        self._buffer = ""
        # Stores complete tool call info (name and arguments) for each tool being parsed.
        # Used by serving layer for completion handling when streaming ends.
        # Format: [{"name": str, "arguments": dict}, ...]
        self.prev_tool_call_arr: List[Dict] = []
        # Index of currently streaming tool call. Starts at -1 (no active tool),
        # increments as each tool completes. Tracks which tool's arguments are streaming.
        self.current_tool_id: int = -1
        # Flag for whether current tool's name has been sent to client.
        # Tool names sent first with empty parameters, then arguments stream incrementally.
        self.current_tool_name_sent: bool = False
        # Tracks raw JSON string content streamed to client for each tool's arguments.
        # Critical for serving layer to calculate remaining content when streaming ends.
        # Each index corresponds to a tool_id. Example: ['{"location": "San Francisco"', '{"temp": 72']
        self.streamed_args_for_tool: List[str] = []

        # Open-string streaming fast-path state (O(1) per chunk inside string arguments)
        self._open_arg_key: Optional[str] = None
        self._open_arg_consumed_pos: int = 0
        self._open_arg_quote_pos: int = -1
        self._open_arg_pending_delta: str = ""

        # Token configuration (override in subclasses)
        self.bot_token = ""
        self.eot_token = ""
        self.tool_call_separator = ", "

    def _get_tool_indices(self, tools: List[Tool]) -> Dict[str, int]:
        """
        Get a mapping of tool names to their indices in the tools list.

        This utility method creates a dictionary mapping function names to their
        indices in the tools list, which is commonly needed for tool validation
        and ToolCallItem creation.

        Args:
            tools: List of available tools

        Returns:
            Dictionary mapping tool names to their indices
        """
        return {
            tool.function.name: i for i, tool in enumerate(tools) if tool.function.name
        }

    def parse_base_json(self, action: Any, tools: List[Tool]) -> List[ToolCallItem]:
        tool_indices = self._get_tool_indices(tools)
        if not isinstance(action, list):
            action = [action]

        results = []
        for act in action:
            name = act.get("name")
            if not (name and name in tool_indices):
                logger.warning(f"Model attempted to call undefined function: {name}")
                if not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
                    continue  # Skip unknown tools (default legacy behavior)

            results.append(
                ToolCallItem(
                    tool_index=tool_indices.get(name, -1),
                    name=name,
                    parameters=json.dumps(
                        act.get("parameters") or act.get("arguments", {}),
                        ensure_ascii=False,
                    ),
                )
            )

        return results

    @abstractmethod
    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Parses the text in one go. Returns success=True if the format matches, otherwise False.
        Note that leftover_text here represents "content that this parser will not consume further".
        """
        action = orjson.loads(text)
        return StreamingParseResult(calls=self.parse_base_json(action, tools))

    def _ends_with_partial_token(self, buffer: str, bot_token: str) -> int:
        """
        Check if buffer ends with a partial bot_token.
        Return the length of the partial bot_token.

        For some format, the bot_token is not a token in model's vocabulary, such as
        `[TOOL_CALLS] [` in Mistral.
        """
        for i in range(1, min(len(buffer) + 1, len(bot_token))):
            if bot_token.startswith(buffer[-i:]):
                return i
        return 0

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing with tool validation.

        This base implementation works best with formats where:
        1. bot_token is followed immediately by JSON (e.g., bot_token + JSON_array)
        2. JSON can be parsed incrementally using partial_json_loads
        3. Multiple tool calls are separated by "; " or ", "

        Examples of incompatible formats (need custom implementation, may reuse some logic from this class):
        - Each tool call is wrapped in a separate block: See Qwen25Detector
        - Multiple separate blocks: [TOOL_CALLS] [...] \n [TOOL_CALLS] [...]
        - Tool call is Pythonic style

        For incompatible formats, detectors should override this method with custom logic.
        """
        # Append new text to buffer
        self._buffer += new_text
        current_text = self._buffer

        # Fast path: when streaming inside an open top-level string argument,
        # extend the open string in O(|delta|) without re-running partial_json_parser
        # and json.dumps over the entire accumulated buffer on every chunk.
        open_key = getattr(self, "_open_arg_key", None)
        if (
            open_key is not None
            and self.current_tool_name_sent
            and 0 <= self.current_tool_id < len(self.prev_tool_call_arr)
        ):
            try:
                consumed_pos = self._open_arg_consumed_pos
                quote_pos = self._open_arg_quote_pos
                reject_sq = self.bot_token == "<|python_tag|>"
                if len(current_text) >= consumed_pos and (
                    not reject_sq or quote_pos == -1 or current_text[quote_pos] == "'"
                ):
                    raw_tail = current_text[consumed_pos:]
                    decoded_info = _decode_simple_json_str_delta(
                        raw_tail, reject_single_quote=reject_sq
                    )
                    if decoded_info is not None:
                        consumed_len, encoded_delta, decoded_delta = decoded_info
                        if consumed_len == 0:
                            return StreamingParseResult()
                        self._open_arg_consumed_pos = consumed_pos + consumed_len
                        prev_args = self.prev_tool_call_arr[self.current_tool_id][
                            "arguments"
                        ]
                        prev_args[open_key] = prev_args[open_key] + decoded_delta
                        argument_diff = self._open_arg_pending_delta
                        self._open_arg_pending_delta = encoded_delta
                        self.streamed_args_for_tool[self.current_tool_id] += (
                            argument_diff
                        )
                        return StreamingParseResult(
                            calls=[
                                ToolCallItem(
                                    tool_index=self.current_tool_id,
                                    parameters=argument_diff,
                                )
                            ],
                        )
            except Exception:
                pass
            self._open_arg_key = None

        # The current_text has tool_call if it is the start of a new tool call sequence
        # or it is the start of a new tool call after a tool call separator, when there is a previous tool call
        if not (
            self.has_tool_call(current_text)
            or (
                self.current_tool_id > 0
                and current_text.startswith(self.tool_call_separator)
            )
        ):
            # Only clear buffer if we're sure no tool call is starting
            if not self._ends_with_partial_token(self._buffer, self.bot_token):
                normal_text = self._buffer
                self._buffer = ""
                if self.eot_token in normal_text:
                    normal_text = normal_text.replace(self.eot_token, "")
                return StreamingParseResult(normal_text=normal_text)
            else:
                # Might be partial bot_token, keep buffering
                return StreamingParseResult()

        # Build tool indices if not already built
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        flags = Allow.ALL if self.current_tool_name_sent else Allow.ALL & ~Allow.STR

        try:
            try:
                # Priority check: if we're processing a subsequent tool (current_tool_id > 0),
                # first check if text starts with the tool separator. This is critical for
                # parallel tool calls because the bot_token (e.g., '[') can also
                # appear inside array parameters of the current tool, and we must not
                # mistakenly identify that as the start of a new tool.
                used_separator_branch = False
                if self.current_tool_id > 0 and current_text.startswith(
                    self.tool_call_separator
                ):
                    start_idx = len(self.tool_call_separator)
                    used_separator_branch = True
                else:
                    tool_call_pos = current_text.find(self.bot_token)
                    if tool_call_pos != -1:
                        start_idx = tool_call_pos + len(self.bot_token)
                    else:
                        start_idx = 0

                if start_idx >= len(current_text):
                    return StreamingParseResult()

                try:
                    obj, end_idx = _partial_json_loads(current_text[start_idx:], flags)
                except (MalformedJSON, json.JSONDecodeError):
                    # Separator landed on non-JSON markup; fall back to
                    # bot_token which skips past all inter-object markup.
                    # e.g. Qwen25: separator "," matches between eot/bot tags.
                    if used_separator_branch and self.bot_token in current_text:
                        start_idx = current_text.find(self.bot_token) + len(
                            self.bot_token
                        )
                        if start_idx >= len(current_text):
                            return StreamingParseResult()
                        obj, end_idx = _partial_json_loads(
                            current_text[start_idx:], flags
                        )
                    else:
                        raise

                raw_slice = current_text[start_idx : start_idx + end_idx]
                is_current_complete = _is_complete_json(raw_slice)

                # Validate tool name if present
                if "name" in obj and obj["name"] not in self._tool_indices:
                    # Invalid tool name - reset state
                    self._buffer = ""
                    self.current_tool_id = -1
                    self.current_tool_name_sent = False
                    self._open_arg_key = None
                    if self.streamed_args_for_tool:
                        self.streamed_args_for_tool.pop()
                    return StreamingParseResult()

                # Handle parameters/arguments consistency
                # NOTE: we assume here that the obj is always partial of a single tool call
                if "parameters" in obj:
                    assert "arguments" not in obj, (
                        "model generated both parameters and arguments"
                    )
                    obj["arguments"] = obj["parameters"]

                current_tool_call = obj

            except (MalformedJSON, json.JSONDecodeError):
                return StreamingParseResult()

            if not current_tool_call:
                return StreamingParseResult()

            # Case 1: Handle tool name streaming
            # This happens when we encounter a tool but haven't sent its name yet
            if not self.current_tool_name_sent:
                function_name = current_tool_call.get("name")

                if function_name and function_name in self._tool_indices:
                    # If this is a new tool (current_tool_id was -1), initialize it
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                        self.streamed_args_for_tool.append("")
                    # If this is a subsequent tool, ensure streamed_args_for_tool is large enough
                    elif self.current_tool_id >= len(self.streamed_args_for_tool):
                        while len(self.streamed_args_for_tool) <= self.current_tool_id:
                            self.streamed_args_for_tool.append("")

                    # Send the tool name with empty parameters
                    res = StreamingParseResult(
                        calls=[
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=function_name,
                                parameters="",
                            )
                        ],
                    )
                    self.current_tool_name_sent = True
                else:
                    res = StreamingParseResult()

            # Case 2: Handle streaming arguments
            # This happens when we've already sent the tool name and now need to stream arguments incrementally
            else:
                cur_arguments = current_tool_call.get("arguments")
                res = StreamingParseResult()

                if cur_arguments is not None:
                    # Calculate how much of the arguments we've already streamed
                    sent = len(self.streamed_args_for_tool[self.current_tool_id])
                    cur_args_json = json.dumps(cur_arguments, ensure_ascii=False)
                    prev_arguments = None
                    if self.current_tool_id < len(self.prev_tool_call_arr):
                        prev_arguments = self.prev_tool_call_arr[
                            self.current_tool_id
                        ].get("arguments")

                    argument_diff = None

                    # If the current tool's JSON is complete, send all remaining arguments
                    if is_current_complete:
                        argument_diff = cur_args_json[sent:]
                        completing_tool_id = (
                            self.current_tool_id
                        )  # Save the ID of the tool that's completing

                        # Only remove the processed portion, keep unprocessed content
                        self._buffer = current_text[start_idx + end_idx :]
                        self._open_arg_key = None

                    # If the tool is still being parsed, send incremental changes
                    elif prev_arguments:
                        prev_args_json = json.dumps(prev_arguments, ensure_ascii=False)
                        if cur_args_json != prev_args_json:
                            prefix = _find_common_prefix(prev_args_json, cur_args_json)
                            argument_diff = prefix[sent:]

                    # Update prev_tool_call_arr with current state
                    if self.current_tool_id >= 0:
                        # Ensure prev_tool_call_arr is large enough
                        while len(self.prev_tool_call_arr) <= self.current_tool_id:
                            self.prev_tool_call_arr.append({})
                        self.prev_tool_call_arr[self.current_tool_id] = (
                            current_tool_call
                        )

                    # Advance to next tool if complete
                    if is_current_complete:
                        self.current_tool_name_sent = False
                        self.current_tool_id += 1

                    # Send the argument diff if there's something new
                    if argument_diff is not None:
                        # Use the correct tool_index: completing_tool_id for completed tools, current_tool_id for ongoing
                        tool_index_to_use = (
                            completing_tool_id
                            if is_current_complete
                            else self.current_tool_id
                        )
                        res = StreamingParseResult(
                            calls=[
                                ToolCallItem(
                                    tool_index=tool_index_to_use,
                                    parameters=argument_diff,
                                )
                            ],
                        )
                        self.streamed_args_for_tool[tool_index_to_use] += argument_diff

                    if (
                        not is_current_complete
                        and isinstance(cur_arguments, dict)
                        and cur_arguments
                    ):
                        last_key = next(reversed(cur_arguments))
                        if isinstance(cur_arguments[last_key], str):
                            consumed_in_slice = _check_open_top_level_arg_string(
                                raw_slice, last_key
                            )
                            if consumed_in_slice is not None:
                                new_sent = len(
                                    self.streamed_args_for_tool[self.current_tool_id]
                                )
                                if (
                                    cur_args_json.endswith('"}')
                                    and new_sent <= len(cur_args_json) - 2
                                ):
                                    self._open_arg_key = last_key
                                    self._open_arg_consumed_pos = (
                                        start_idx + consumed_in_slice
                                    )
                                    self._open_arg_quote_pos = current_text.rfind(
                                        "'", 0, start_idx + consumed_in_slice
                                    )
                                    self._open_arg_pending_delta = cur_args_json[
                                        new_sent:-2
                                    ]

            return res

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult()

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        """Parse a streamed chunk, stepping until a step makes no progress.

        A step of parse_streaming_increment can emit as little as one name or
        one argument diff, while a chunk can hold whole calls (batched
        detokenization, stream_interval > 1, speculative decoding).

        A result is sent text first, then calls, so text that follows calls
        opens a new result; the results are in generation order.
        """
        results = [StreamingParseResult()]
        for i in range(_MAX_STEPS_PER_CHUNK):
            text = new_text if i == 0 else ""
            held = self._buffer + text
            step = self.parse_streaming_increment(text, tools)
            if (
                not step.calls
                and self._buffer == held
                and not (text and step.normal_text)
            ):
                # The step consumed nothing, so the next step would repeat it:
                # send nothing, or resend the buffer as several detectors'
                # error paths do. A detector that keeps its text outside
                # _buffer must send it in one step.
                break
            if step.normal_text and results[-1].calls:
                results.append(StreamingParseResult())
            results[-1].normal_text += step.normal_text
            results[-1].calls.extend(step.calls)
        else:
            logger.error(
                "%s still makes progress after %d steps on one chunk; the rest "
                "of the chunk waits for the next one",
                type(self).__name__,
                _MAX_STEPS_PER_CHUNK,
            )
        return results

    @abstractmethod
    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains function call markers specific to this format.
        """
        raise NotImplementedError()

    def finish_streaming_segments(
        self, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        """Flush buffered output in generation order."""
        return [self.finish(tools)]

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Called once when the stream ends; flush any buffered state.

        Detectors that hold text back while waiting for a marker that can no
        longer arrive (the stream is over) override this to release it.
        """
        return StreamingParseResult()

    def supports_structural_tag(self) -> bool:
        """Return True if this detector supports structural tag format."""
        return True

    def parses_required_natively(self) -> bool:
        """Return True if ``tool_choice="required"`` must skip grammar
        constraints and parse the model's native output format instead."""
        return False

    @classmethod
    def parses_without_tools(cls) -> bool:
        """Return True if tool-call markup is parsed even when a request
        declares no tools, so a call to an undeclared tool is not left in content."""
        return False

    def get_required_tool_parser(self, tool_choice):
        return None

    @abstractmethod
    def structure_info(self) -> _GetInfoFunc:
        """
        Return a function that creates StructureInfo for constrained generation.

        The returned function takes a tool name and returns a StructureInfo object
        containing the begin/end patterns and trigger tokens needed for constrained
        generation of function calls in this format.

        Returns:
            A function that takes a tool name (str) and returns StructureInfo
        """
        raise NotImplementedError()

    def get_structural_tag_name(self) -> Optional[str]:
        """Return the XGrammar model name for native structural tags, if supported."""
        return None

    def get_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        """
        Return a model-native XGrammar structural tag when supported.

        Args:
            tools: List of available tools
            tool_choice: The tool choice setting from the request
            thinking_mode: Whether to include the model's reasoning prefix in
                the returned structural tag. Pass False when SGLang's
                ReasonerGrammarBackend will own the <think>...</think> prefix
                (the typical case when --reasoning-parser is configured) so
                only one layer constrains the reasoning section.
            parallel_tool_calls: Whether multiple tool calls may appear in one
                assistant response. Forwarded to XGrammar to constrain the
                number of tool calls in the generated structural tag.

        Returns:
            StructuralTag if this detector supports model-native tags, otherwise None
        """
        structural_tag_name = self.get_structural_tag_name()
        if not structural_tag_name or get_model_structural_tag is None:
            return None

        converted_tools = []
        for tool in tools or []:
            dumped = tool.model_dump()
            function = dumped.get("function")
            if isinstance(function, dict) and isinstance(
                function.get("parameters"), dict
            ):
                parameters = function["parameters"]
                function["parameters"] = localize_root_refs(parameters, parameters)
            converted_tools.append(dumped)
        converted_tool_choice = (
            tool_choice.model_dump()
            if isinstance(tool_choice, ToolChoice)
            else tool_choice
        )
        return get_model_structural_tag(
            model=structural_tag_name,
            tools=converted_tools,
            tool_choice=converted_tool_choice,
            reasoning=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def get_auto_tool_call_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        """Return an always-on structural tag for automatic tool choice.

        Most formats leave unconstrained text generation enabled for
        ``tool_choice="auto"`` unless strict mode is requested. Formats with a
        token that unambiguously starts a tool payload can override this hook
        to constrain only the payload after that token.
        """
        return None


_SIMPLE_ESCAPE_MAP = {
    '"': '"',
    "\\": "\\",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_STRUCTURAL_TOKEN_RE = re.compile(r'["\[\]{}]')
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SURROGATE_RE = re.compile(r"\\u[dD][89abABcdefCDEF]")


def _is_escaped(text: str, index: int) -> bool:
    bs = 0
    k = index - 1
    while k >= 0 and text[k] == "\\":
        bs += 1
        k -= 1
    return (bs % 2) == 1


def _check_open_top_level_arg_string(
    raw_json: str, expected_key: Optional[str] = None
) -> Optional[int]:
    """Return the consumed prefix length if ``raw_json`` ends inside an open
    top-level string value of ``arguments``/``parameters`` (brace depth 2),
    or ``None`` if full partial-JSON parsing is required."""
    in_string = False
    prev_string_start = -1
    last_string_start = -1
    last_string_end = -1
    top_stack: List[Tuple[int, str, int, int]] = []
    for match in _STRUCTURAL_TOKEN_RE.finditer(raw_json):
        i = match.start()
        ch = match.group()
        if ch == '"':
            if not in_string:
                in_string = True
                last_string_start = i
            elif not _is_escaped(raw_json, i):
                in_string = False
                prev_string_start = last_string_start
                last_string_end = i
        elif not in_string:
            if ch in "{[":
                top_stack.append((i, ch, prev_string_start, last_string_end))
            else:
                if not top_stack:
                    return None
                top_stack.pop()
                if not top_stack:
                    return None

    if not in_string or len(top_stack) != 2:
        return None
    if top_stack[0][1] != "{" or top_stack[1][1] != "{":
        return None
    arg_obj_pos, _, arg_key_start, arg_key_end = top_stack[1]
    if arg_key_start <= top_stack[0][0]:
        return None
    if raw_json[arg_key_end + 1 : arg_obj_pos].strip() != ":":
        return None
    if raw_json[arg_key_start + 1 : arg_key_end] not in ("arguments", "parameters"):
        return None

    if prev_string_start <= arg_obj_pos:
        return None
    if raw_json[last_string_end + 1 : last_string_start].strip() != ":":
        return None
    if (
        expected_key is not None
        and raw_json[prev_string_start + 1 : last_string_end] != expected_key
    ):
        return None

    # partial_json_parser strips trailing whitespace before completing open strings.
    stripped_end = len(raw_json.rstrip())
    tail_window = raw_json[max(last_string_start + 1, stripped_end - 12) : stripped_end]
    if (
        "\\U" in tail_window
        or "\\x" in tail_window
        or _SURROGATE_RE.search(tail_window) is not None
    ):
        return None
    _u = raw_json.rfind(
        "\\u", max(last_string_start + 1, stripped_end - 5), stripped_end
    )
    if _u != -1 and not _is_escaped(raw_json, _u):
        if stripped_end < len(raw_json):
            return None
        return _u
    bs_count = stripped_end - len(raw_json[:stripped_end].rstrip("\\"))
    if bs_count % 2 == 1:
        if stripped_end < len(raw_json):
            return None
        return stripped_end - 1
    return stripped_end


def _decode_simple_json_str_delta(
    raw_tail: str, reject_single_quote: bool = False
) -> Optional[Tuple[int, str, str]]:
    """Incrementally decode a chunk suffix inside an open JSON string value.

    Returns ``(consumed_len, encoded_delta, decoded_delta)`` when ``raw_tail``
    only contains characters and simple escapes whose ``json.dumps``
    representation can be computed directly, or ``None`` if ``raw_tail``
    closes the string or contains escapes requiring the full parser."""
    if not raw_tail:
        return 0, "", ""
    stripped_len = len(raw_tail.rstrip())
    n = len(raw_tail)
    i = 0
    encoded_chars: List[str] = []
    decoded_chars: List[str] = []
    while i < n:
        ch = raw_tail[i]
        if ch == '"':
            return None
        if ch == "\\":
            if i + 1 >= n:
                if i < stripped_len:
                    break
                return None
            nxt = raw_tail[i + 1]
            if nxt in _SIMPLE_ESCAPE_MAP:
                if nxt == "/":
                    return None
                if i < stripped_len:
                    encoded_chars.append(raw_tail[i : i + 2])
                    decoded_chars.append(_SIMPLE_ESCAPE_MAP[nxt])
                i += 2
                continue
            if nxt == "u":
                if i + 6 > n:
                    if stripped_len == n and all(
                        c in _HEX_DIGITS for c in raw_tail[i + 2 : n]
                    ):
                        break
                    return None
                hex4 = raw_tail[i + 2 : i + 6]
                if not all(c in _HEX_DIGITS for c in hex4):
                    return None
                code = int(hex4, 16)
                if code < 0x20 or (0xD800 <= code <= 0xDFFF):
                    return None
                dec = chr(code)
                if dec == '"' or dec == "\\" or (reject_single_quote and dec == "'"):
                    return None
                if i < stripped_len:
                    encoded_chars.append(dec)
                    decoded_chars.append(dec)
                i += 6
                continue
            return None
        if (
            ord(ch) < 0x20
            or (reject_single_quote and ch == "'")
            or (0xD800 <= ord(ch) <= 0xDFFF)
        ):
            return None
        if i < stripped_len:
            encoded_chars.append(ch)
            decoded_chars.append(ch)
        i += 1
    return min(i, stripped_len), "".join(encoded_chars), "".join(decoded_chars)
