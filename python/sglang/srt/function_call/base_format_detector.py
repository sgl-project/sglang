import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Union

import msgspec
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
from sglang.srt.utils.json_response import loads_json

logger = logging.getLogger(__name__)

# A call takes a few steps; the bound only stops a detector that never idles.
_MAX_STEPS_PER_CHUNK = 1024

# JSON string content (group 1), then at most one escape cut off by the chunk end.
_OPEN_STRING_CONTENT = re.compile(
    r'([^"\\\x00-\x1f]*(?:\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*)'
    r"(?:\\(?:u[0-9a-fA-F]{0,3})?)?"
)


class _OpenString(msgspec.Struct):
    """The string value of a streamed tool call that the model is still writing."""

    # Raw JSON of the call, up to the last decoded character.
    raw: str
    # container[key] is the decoded value, inside prev_tool_call_arr.
    container: Union[Dict[str, Any], List[Any]]
    key: Union[str, int]
    # Serialized arguments decoded by the last step but not streamed yet.
    unsent: str


class BaseFormatDetector(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    # A missing or overridden native tag would break a requested constraint.
    requires_native_tool_constraint = False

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
        # Lets a chunk that only extends a string value skip the full parse.
        self._open_string: Optional[_OpenString] = None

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

    def _drops_undefined_tool(self, name: str, tools: List[Tool]) -> bool:
        """Whether a streamed call to `name` is dropped, as parse_base_json drops
        it in detect_and_parse: `name` is not one of the request's tools and
        SGLANG_FORWARD_UNKNOWN_TOOLS is off."""
        if envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
            return False
        return not any(tool.function.name == name for tool in tools)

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
        action = loads_json(text)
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

    def _track_open_string(
        self, raw: str, call: Dict[str, Any], args_json: str
    ) -> None:
        """Set _open_string if `raw` ends inside a string value of the arguments."""
        open_json = args_json.rstrip("]}")
        closers = args_json[len(open_json) :]
        open_json = open_json[:-1]
        sent = self.streamed_args_for_tool[self.current_tool_id]
        if not isinstance(call["arguments"], dict) or not open_json.startswith(sent):
            return

        # One more raw character must extend the arguments by that character. It
        # does not in a key, another field, or an overwritten duplicate key.
        raw = raw.rstrip()
        try:
            probe = json.loads(raw + 'x"' + closers + "}")
        except json.JSONDecodeError:
            return
        probe_args = probe.get("parameters", probe.get("arguments"))
        if json.dumps(probe_args, ensure_ascii=False) != open_json + 'x"' + closers:
            return

        container, key = call, "arguments"
        while isinstance(container[key], (dict, list)):
            container = container[key]
            key = next(reversed(container)) if isinstance(container, dict) else -1
        self._open_string = _OpenString(
            raw=raw, container=container, key=key, unsent=open_json[len(sent) :]
        )

    def _extend_open_string(
        self, text: str, start_idx: int
    ) -> Optional[StreamingParseResult]:
        """Stream a chunk that only extends the open string, else return None."""
        state = self._open_string
        if (
            state is None
            or not self.current_tool_name_sent
            # Some detectors rewrite the buffer between chunks.
            or not text.startswith(state.raw, start_idx)
        ):
            return None

        # The partial parser also drops trailing whitespace and a cut-off escape.
        tail = text[start_idx + len(state.raw) :].rstrip()
        match = _OPEN_STRING_CONTENT.fullmatch(tail)
        if match is None:
            return None
        content = match.group(1)
        if not content:
            return StreamingParseResult()
        value = state.container[state.key]
        if "\ud800" <= value[-1:] <= "\udbff":
            # The next escape can complete this surrogate pair.
            return None

        added = json.loads('"' + content + '"')
        state.container[state.key] = value + added
        # As in the full parse, arguments are streamed one step late.
        parameters = state.unsent
        state.raw += content
        state.unsent = json.dumps(added, ensure_ascii=False)[1:-1]
        self.streamed_args_for_tool[self.current_tool_id] += parameters
        return StreamingParseResult(
            calls=[ToolCallItem(tool_index=self.current_tool_id, parameters=parameters)]
        )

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

                extended = self._extend_open_string(current_text, start_idx)
                if extended is not None:
                    return extended
                self._open_string = None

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

                is_current_complete = _is_complete_json(
                    current_text[start_idx : start_idx + end_idx]
                )

                # Validate tool name if present
                if "name" in obj and obj["name"] not in self._tool_indices:
                    # Invalid tool name - reset state
                    self._buffer = ""
                    self.current_tool_id = -1
                    self.current_tool_name_sent = False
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

                    if not is_current_complete:
                        self._track_open_string(
                            raw=current_text[start_idx:],
                            call=current_tool_call,
                            args_json=cur_args_json,
                        )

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

    def get_inline_reasoning_format(self):
        """Close the reasoning span opened by the prompt before the answer or calls."""
        from xgrammar.structural_tag import AnyTextFormat, TagFormat

        return TagFormat(
            begin="",
            content=AnyTextFormat(excludes=["<think>", "</think>"]),
            end="</think>",
        )

    def supports_json_answer_or_tools(self) -> bool:
        """Whether this detector's tool calls can be combined with a JSON
        ``response_format`` in an ``OrFormat(json_answer, tool_calls)`` grammar.

        Detectors whose tool syntax collides with bare JSON (e.g. Llama 3.2),
        use explicit answer channels without a custom override (e.g. Harmony),
        or use token-ID framing override this to ``False``.
        """
        return True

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
        """Return a model-native structural tag for automatic tool choice that
        admits either tool calls or a final answer matching ``answer_format``.

        Detectors with explicit answer channels (e.g. Kimi-K3) override this;
        standard detectors return ``None`` and use generic ``OrFormat``
        composition in ``FunctionCallParser``.
        """
        return None


class InvokeFormatDetector(BaseFormatDetector):
    """Parse non-streaming <invoke> blocks with model-specific parameter types."""

    def __init__(self):
        super().__init__()
        self.tool_call_function_regex = re.compile(
            r"<invoke name=\"(.*?)</invoke>|<invoke name=\"(.*)$", re.DOTALL
        )
        self.tool_call_parameter_regex = re.compile(
            r"<parameter name=\"(.*?)</parameter>|<parameter name=\"(.*?)$", re.DOTALL
        )

    @abstractmethod
    def _parse_parameter(
        self, fname: str, pname: str, pval: str, tools: List[Tool]
    ) -> Any: ...

    def _parse_block(self, block: str, tools: List[Tool]) -> List[ToolCallItem]:
        res: List[ToolCallItem] = []
        for m in self.tool_call_function_regex.findall(block):
            txt = m[0] or m[1]
            if '">' not in txt:
                continue
            idx = txt.index('">')
            fname = txt[:idx].strip()
            body = txt[idx + 2 :]
            params: Dict[str, Any] = {}
            for pm in self.tool_call_parameter_regex.findall(body):
                ptxt = pm[0] or pm[1]
                if '">' not in ptxt:
                    continue
                pidx = ptxt.index('">')
                pname = ptxt[:pidx].strip()
                pval = ptxt[pidx + 2 :].lstrip("\n").rstrip("\n")
                params[pname] = self._parse_parameter(fname, pname, pval, tools)
            raw = {"name": fname, "arguments": params}
            try:
                res.extend(self.parse_base_json(raw, tools))
            except Exception:
                logging.getLogger(type(self).__module__).warning(
                    "invalid tool call for %s dropped", fname
                )
        return res
