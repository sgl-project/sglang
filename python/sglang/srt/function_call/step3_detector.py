import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    get_schema_properties,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)


def get_argument_type(func_name: str, arg_key: str, defined_tools: List[Tool]) -> str:
    """Get the expected type for a function argument from tool schema."""
    name2tool = {tool.function.name: tool for tool in defined_tools}
    if func_name not in name2tool:
        return None
    tool = name2tool[func_name]
    parameters = tool.function.parameters or {}
    properties = get_schema_properties(parameters)
    if arg_key not in properties:
        return None
    return properties[arg_key].get("type", None)


def parse_arguments(value: str) -> tuple[Any, bool]:
    """Parse a string value to appropriate type. Returns (parsed_value, success)."""
    try:
        try:
            parsed_value = json.loads(value)
        except:
            parsed_value = safe_literal_eval(value)
        return parsed_value, True
    except:
        return value, False


class Step3Detector(BaseFormatDetector):
    """
    Detector for Step3 model function call format.

    The Step3 format uses special Unicode tokens to delimit function calls
    with steptml XML format for invocations.

    Format Structure:
    ```
    <｜tool_calls_begin｜>
    <｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="function_name">
    <steptml:parameter name="param1">value1</steptml:parameter>
    <steptml:parameter name="param2">value2</steptml:parameter>
    </steptml:invoke><｜tool_call_end｜>
    <｜tool_calls_end｜>
    ```
    """

    INVOKE_OPEN_RE = re.compile(r'<steptml:invoke name="([^"]+)">')
    INVOKE_CLOSE = "</steptml:invoke>"
    PARAM_OPEN_RE = re.compile(r'<steptml:parameter name="([^"]+)">')
    PARAM_CLOSE = "</steptml:parameter>"

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜tool_calls_begin｜>"
        self.eot_token = "<｜tool_calls_end｜>"
        self.tool_call_begin = "<｜tool_call_begin｜>"
        self.tool_call_end = "<｜tool_call_end｜>"
        self.tool_sep = "<｜tool_sep｜>"

        # Regex for parsing steptml invocations
        self.invoke_regex = re.compile(
            r'<steptml:invoke name="([^"]+)">(.+?)</steptml:invoke>', re.DOTALL
        )
        self.param_regex = re.compile(
            r'<steptml:parameter name="([^"]+)">(.*?)</steptml:parameter>', re.DOTALL
        )

        # Streaming state variables
        self._in_tool_block: bool = False
        self._tool_block_finished: bool = False
        self._current_function_name: str = ""
        self._current_parameters: Dict[str, Any] = {}
        self._in_tool_call: bool = False
        self._function_name_sent: bool = False
        self._in_invoke: bool = False
        self._in_param: bool = False
        self._current_param_name: str = ""
        self._awaiting_tool_call_end: bool = False
        self._skipping_tool_call: bool = False

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Step3 format tool call."""
        return self.bot_token in text

    def _convert_param_value(
        self,
        func_name: str,
        param_name: str,
        raw_value: str,
        tools: Optional[List[Tool]],
    ) -> Any:
        param_value = raw_value.strip()
        if tools:
            arg_type = get_argument_type(func_name, param_name, tools)
            if arg_type and arg_type != "string":
                parsed_value, _ = parse_arguments(param_value)
                return parsed_value
            return param_value
        parsed_value, _ = parse_arguments(param_value)
        return parsed_value

    def _scan_steptml_invoke(
        self,
        text: str,
        start: int = 0,
        tools: Optional[List[Tool]] = None,
    ) -> Optional[Tuple[str, Dict[str, Any], int]]:
        """Scan a single ``<steptml:invoke>...</steptml:invoke>`` block structurally.

        Closing markers such as ``</steptml:invoke>``, ``<｜tool_call_end｜>``, and
        ``<｜tool_calls_end｜>`` inside an open ``<steptml:parameter>`` value are
        ignored until the matching ``</steptml:parameter>``.
        """
        invoke_match = self.INVOKE_OPEN_RE.search(text, start)
        if not invoke_match:
            return None

        call_end_before = text.find(self.tool_call_end, start)
        if call_end_before != -1 and call_end_before < invoke_match.start():
            return None

        func_name = invoke_match.group(1)
        pos = invoke_match.end()
        params: Dict[str, Any] = {}

        while True:
            param_match = self.PARAM_OPEN_RE.search(text, pos)
            close_idx = text.find(self.INVOKE_CLOSE, pos)

            if close_idx != -1 and (
                param_match is None or close_idx < param_match.start()
            ):
                return func_name, params, close_idx + len(self.INVOKE_CLOSE)

            if param_match is None:
                return None

            param_name = param_match.group(1)
            val_start = param_match.end()
            val_end = text.find(self.PARAM_CLOSE, val_start)
            if val_end == -1:
                return None

            params[param_name] = self._convert_param_value(
                func_name, param_name, text[val_start:val_end], tools
            )
            pos = val_end + len(self.PARAM_CLOSE)

    def _parse_steptml_invoke(
        self, text: str, tools: List[Tool] = None
    ) -> tuple[str, dict]:
        """Parse steptml invoke format to extract function name and parameters."""
        scanned = self._scan_steptml_invoke(text, 0, tools)
        if scanned is None:
            return None, {}
        func_name, params, _ = scanned
        return func_name, params

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.
        """
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=text, calls=[])

        try:
            pre_text, rest = text.split(self.bot_token, 1)

            # If no end token appears anywhere, return everything as normal text
            if self.eot_token not in rest:
                return StreamingParseResult(normal_text=text, calls=[])

            calls: List[ToolCallItem] = []
            pos = 0
            while True:
                begin_idx = rest.find(self.tool_call_begin, pos)
                eot_idx = rest.find(self.eot_token, pos)

                if eot_idx != -1 and (begin_idx == -1 or eot_idx < begin_idx):
                    post_text = rest[eot_idx + len(self.eot_token) :]
                    return StreamingParseResult(
                        normal_text=pre_text + post_text, calls=calls
                    )

                if begin_idx == -1:
                    return StreamingParseResult(normal_text=text, calls=[])

                pos = begin_idx + len(self.tool_call_begin)
                sep_idx = rest.find(self.tool_sep, pos)
                end_idx = rest.find(self.tool_call_end, pos)

                if sep_idx == -1 or (end_idx != -1 and end_idx < sep_idx):
                    if end_idx == -1:
                        return StreamingParseResult(normal_text=text, calls=[])
                    pos = end_idx + len(self.tool_call_end)
                    continue

                type_part = rest[pos:sep_idx].strip()
                after_sep = sep_idx + len(self.tool_sep)
                if type_part != "function":
                    end_idx = rest.find(self.tool_call_end, after_sep)
                    if end_idx == -1:
                        return StreamingParseResult(normal_text=text, calls=[])
                    pos = end_idx + len(self.tool_call_end)
                    continue

                scanned = self._scan_steptml_invoke(rest, after_sep, tools)
                if scanned is None:
                    return StreamingParseResult(normal_text=text, calls=[])

                func_name, params, after_invoke = scanned
                call_end = rest.find(self.tool_call_end, after_invoke)
                if call_end == -1:
                    return StreamingParseResult(normal_text=text, calls=[])

                action = {"name": func_name, "arguments": params}
                calls.extend(self.parse_base_json(action, tools))
                pos = call_end + len(self.tool_call_end)

        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # Return the original text if parsing fails
            return StreamingParseResult(normal_text=text)

    def _emit_param_diff(
        self, new_params: Dict[str, Any], calls: List[ToolCallItem]
    ) -> None:
        if new_params == self._current_parameters:
            return

        if not self._current_parameters:
            params_content = json.dumps(new_params, ensure_ascii=False)
            if len(params_content) > 2:
                diff = params_content[:-1]
            else:
                diff = "{"
        else:
            old_json = json.dumps(self._current_parameters, ensure_ascii=False)
            new_json = json.dumps(new_params, ensure_ascii=False)
            old_without_brace = old_json[:-1]
            new_without_brace = new_json[:-1]
            if new_without_brace.startswith(old_without_brace):
                diff = new_without_brace[len(old_without_brace) :]
            else:
                diff = ""

        if diff:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    parameters=diff,
                )
            )
            self.streamed_args_for_tool[self.current_tool_id] += diff

        self._current_parameters = new_params
        self.prev_tool_call_arr[self.current_tool_id]["arguments"] = new_params

    def _finish_streaming_tool_call(
        self, end_idx: int, calls: List[ToolCallItem]
    ) -> None:
        if self.streamed_args_for_tool[self.current_tool_id]:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    parameters="}",
                )
            )
            self.streamed_args_for_tool[self.current_tool_id] += "}"
        else:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    parameters="{}",
                )
            )
            self.streamed_args_for_tool[self.current_tool_id] = "{}"

        self._buffer = self._buffer[end_idx + len(self.tool_call_end) :]
        self._reset_streaming_state()
        self.current_tool_id += 1

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing for Step3 format.
        """
        self._buffer += new_text

        # Build tool indices for validation
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        normal_text = ""
        calls: List[ToolCallItem] = []

        while True:
            # If we've finished the tool block, everything is normal text
            if self._tool_block_finished:
                normal_text += self._buffer
                self._buffer = ""
                break

            # Check if tool block hasn't started yet
            if not self._in_tool_block:
                idx = self._buffer.find(self.bot_token)
                if idx != -1:
                    normal_text += self._buffer[:idx]
                    self._buffer = self._buffer[idx + len(self.bot_token) :]
                    self._in_tool_block = True
                    continue

                partial_len = self._ends_with_partial_token(
                    self._buffer, self.bot_token
                )
                if partial_len:
                    flush_len = len(self._buffer) - partial_len
                    if flush_len > 0:
                        normal_text += self._buffer[:flush_len]
                        self._buffer = self._buffer[flush_len:]
                else:
                    normal_text += self._buffer
                    self._buffer = ""
                break

            # Inside tool block, waiting for a tool call or block end
            if not self._in_tool_call:
                begin_idx = self._buffer.find(self.tool_call_begin)
                eot_idx = self._buffer.find(self.eot_token)

                if eot_idx != -1 and (begin_idx == -1 or eot_idx < begin_idx):
                    self._buffer = self._buffer[eot_idx + len(self.eot_token) :]
                    self._in_tool_block = False
                    self._tool_block_finished = True
                    self._reset_streaming_state()
                    continue

                if begin_idx != -1:
                    self._buffer = self._buffer[begin_idx + len(self.tool_call_begin) :]
                    self._reset_streaming_state()
                    self._in_tool_call = True
                    continue

                break

            # Inside an invalid/non-function tool call: skip until its real end
            if self._skipping_tool_call:
                if self._in_param:
                    close_idx = self._buffer.find(self.PARAM_CLOSE)
                    if close_idx == -1:
                        break
                    self._buffer = self._buffer[close_idx + len(self.PARAM_CLOSE) :]
                    self._in_param = False
                    continue

                param_match = self.PARAM_OPEN_RE.search(self._buffer)
                end_idx = self._buffer.find(self.tool_call_end)
                if param_match is not None and (
                    end_idx == -1 or param_match.start() < end_idx
                ):
                    self._buffer = self._buffer[param_match.end() :]
                    self._in_param = True
                    continue
                if end_idx != -1:
                    self._buffer = self._buffer[end_idx + len(self.tool_call_end) :]
                    self._reset_streaming_state()
                    continue
                break

            # Inside a tool call, waiting for function name
            if not self._function_name_sent:
                sep_idx = self._buffer.find(self.tool_sep)
                if sep_idx == -1:
                    break

                type_part = self._buffer[:sep_idx].strip()
                after_sep = self._buffer[sep_idx + len(self.tool_sep) :]
                if type_part != "function":
                    self._buffer = after_sep
                    self._skipping_tool_call = True
                    continue

                name_match = self.INVOKE_OPEN_RE.search(after_sep)
                if not name_match:
                    break

                func_name = name_match.group(1)
                self._buffer = after_sep[name_match.end() :]

                if func_name not in self._tool_indices:
                    logger.warning(f"Invalid function name: {func_name}")
                    self._skipping_tool_call = True
                    continue

                self._current_function_name = func_name
                self._function_name_sent = True
                self._in_invoke = True

                if self.current_tool_id == -1:
                    self.current_tool_id = 0

                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                self.prev_tool_call_arr[self.current_tool_id] = {
                    "name": func_name,
                    "arguments": {},
                }
                calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        name=func_name,
                        parameters="",
                    )
                )
                continue

            # Inside <steptml:invoke>: only honor closing markers outside an open parameter
            if self._in_invoke:
                if self._in_param:
                    close_idx = self._buffer.find(self.PARAM_CLOSE)
                    if close_idx == -1:
                        break

                    raw_value = self._buffer[:close_idx]
                    self._buffer = self._buffer[close_idx + len(self.PARAM_CLOSE) :]
                    self._in_param = False

                    parsed_value = self._convert_param_value(
                        self._current_function_name,
                        self._current_param_name,
                        raw_value,
                        tools,
                    )
                    new_params = dict(self._current_parameters)
                    new_params[self._current_param_name] = parsed_value
                    self._emit_param_diff(new_params, calls)
                    self._current_param_name = ""
                    continue

                param_match = self.PARAM_OPEN_RE.search(self._buffer)
                invoke_close_idx = self._buffer.find(self.INVOKE_CLOSE)
                call_end_idx = self._buffer.find(self.tool_call_end)

                candidates = []
                if param_match is not None:
                    candidates.append((param_match.start(), "param", param_match))
                if invoke_close_idx != -1:
                    candidates.append((invoke_close_idx, "invoke_close", None))
                if call_end_idx != -1:
                    candidates.append((call_end_idx, "call_end", None))

                if not candidates:
                    break

                pos, kind, match_obj = min(candidates, key=lambda item: item[0])
                if kind == "param":
                    self._current_param_name = match_obj.group(1)
                    self._buffer = self._buffer[match_obj.end() :]
                    self._in_param = True
                    continue
                if kind == "invoke_close":
                    self._buffer = self._buffer[pos + len(self.INVOKE_CLOSE) :]
                    self._in_invoke = False
                    self._awaiting_tool_call_end = True
                    continue

                # Fallback if tool_call_end arrived without </steptml:invoke>
                self._finish_streaming_tool_call(pos, calls)
                continue

            # After </steptml:invoke>, waiting for <｜tool_call_end｜>
            if self._awaiting_tool_call_end:
                end_idx = self._buffer.find(self.tool_call_end)
                if end_idx == -1:
                    break
                self._finish_streaming_tool_call(end_idx, calls)
                continue

            break

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _reset_streaming_state(self):
        """Reset streaming state for the next tool call"""
        self._in_tool_call = False
        self._function_name_sent = False
        self._current_function_name = ""
        self._current_parameters = {}
        self._in_invoke = False
        self._in_param = False
        self._current_param_name = ""
        self._awaiting_tool_call_end = False
        self._skipping_tool_call = False

    def supports_structural_tag(self) -> bool:
        """Return True if this detector supports structural tag format."""
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()
