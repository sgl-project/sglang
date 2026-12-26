# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import html
import json
import logging
import re
from typing import Any, Dict, List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, _GetInfoFunc
from sglang.srt.function_call.utils import (
    get_schema_properties,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)


def _get_param_type(func_name: str, param_name: str, tools: List[Tool]) -> str:
    """Get parameter type from tool schema."""
    for tool in tools:
        if tool.function.name == func_name:
            props = get_schema_properties(tool.function.parameters)
            if param_name in props:
                return props[param_name].get("type", "string")
    return "string"


def _convert_param_value(
    param_value: str, param_name: str, func_name: str, tools: List[Tool]
) -> Any:
    """
    Convert parameter value based on its type in the schema.
    Adapted from vllm-project/vllm (vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py)
    """
    param_value = html.unescape(param_value)

    # Handle null value for any type
    if param_value.lower() == "null":
        return None

    param_type = _get_param_type(func_name, param_name, tools)

    if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
        return param_value
    elif (
        param_type.startswith("int")
        or param_type.startswith("integer")
        or param_type.startswith("uint")
        or param_type.startswith("long")
        or param_type.startswith("short")
        or param_type.startswith("unsigned")
    ):
        try:
            return int(param_value)
        except (ValueError, TypeError):
            logger.warning(
                "Parsed value '%s' of parameter '%s' is not an "
                "integer in tool '%s', degenerating to string.",
                param_value,
                param_name,
                func_name,
            )
            return param_value
    elif param_type.startswith("num") or param_type.startswith("float"):
        try:
            float_param_value = float(param_value)
            return (
                float_param_value
                if float_param_value - int(float_param_value) != 0
                else int(float_param_value)
            )
        except (ValueError, TypeError):
            logger.warning(
                "Parsed value '%s' of parameter '%s' is not a float "
                "in tool '%s', degenerating to string.",
                param_value,
                param_name,
                func_name,
            )
            return param_value
    elif param_type in ["boolean", "bool", "binary"]:
        param_value = param_value.lower()
        if param_value not in ["true", "false"]:
            logger.warning(
                "Parsed value '%s' of parameter '%s' is not a boolean "
                "(`true` or `false`) in tool '%s', degenerating to "
                "false.",
                param_value,
                param_name,
                func_name,
            )
        return param_value == "true"
    else:
        if (
            param_type in ["object", "array", "arr"]
            or param_type.startswith("dict")
            or param_type.startswith("list")
        ):
            try:
                param_value = json.loads(param_value)
                return param_value
            except (json.JSONDecodeError, TypeError, ValueError):
                logger.warning(
                    "Parsed value '%s' of parameter '%s' cannot be "
                    "parsed with json.loads in tool '%s', will try "
                    "other methods to parse it.",
                    param_value,
                    param_name,
                    func_name,
                )
        try:
            param_value = safe_literal_eval(param_value)
        except (ValueError, SyntaxError, TypeError):
            logger.warning(
                "Parsed value '%s' of parameter '%s' cannot be "
                "converted via Python `ast.literal_eval()` in tool "
                "'%s', degenerating to string.",
                param_value,
                param_name,
                func_name,
            )
        return param_value


class MiMoDetector(BaseFormatDetector):
    """
    Detector for MiMo function call format.

    Format:
        <tool_call>
        <function=execute_bash>
        <parameter=command>pwd && ls</parameter>
        </function>
        </tool_call>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.tool_call_regex = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
        self.func_regex = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
        self.param_regex = re.compile(
            r"<parameter=([^>]+)>(.*?)</parameter>",
            re.DOTALL,
        )
        self._func_open_re = re.compile(r"<function=([^>]+)>")
        self._func_close_token = "</function>"
        self._param_open_re = re.compile(r"<parameter=([^>]+)>")
        self._param_close_token = "</parameter>"
        self._mimo_token_re = re.compile(
            r"<tool_call>|</tool_call>|<function=[^>]+>|</function>|<parameter=[^>]+>|</parameter>"
        )
        self._waiting_for_tag_close = False

    def _scan_parameter_value_end(
        self, text: str, param_body: int, *, final: bool = True
    ) -> tuple[int, int, bool]:
        """Return ``(val_end, next_cursor, is_closed)`` for ``<parameter=...>`` body starting at ``param_body``."""
        tokens = list(self._mimo_token_re.finditer(text, param_body))
        if not tokens:
            return len(text), len(text), False

        n = len(tokens)
        nested_end_memo: dict[int, int | None] = {}
        dp_ready = False
        dp_no_eot = [not final] * (n + 2)
        dp_eot = [not final] * (n + 2)

        def consume_nested_block(start_idx: int) -> int | None:
            if start_idx in nested_end_memo:
                return nested_end_memo[start_idx]
            open_tok = tokens[start_idx].group(0)
            tc = 1 if open_tok == self.bot_token else 0
            fn = 0 if open_tok == self.bot_token else 1
            pm = 0
            res: int | None = None
            mismatch = False
            for k in range(start_idx + 1, n):
                tk = tokens[k].group(0)
                if tk == self.bot_token:
                    tc += 1
                elif tk.startswith("<function="):
                    fn += 1
                elif tk.startswith("<parameter="):
                    pm += 1
                elif tk == self._param_close_token:
                    if pm == 0:
                        mismatch = True
                        break
                    pm -= 1
                elif tk == self._func_close_token:
                    if fn == 0 or pm != 0:
                        mismatch = True
                        break
                    fn -= 1
                    if tc == 0 and fn == 0:
                        res = k
                        break
                elif tk == self.eot_token:
                    if tc == 0 or fn != 0 or pm != 0:
                        mismatch = True
                        break
                    tc -= 1
                    if tc == 0 and fn == 0:
                        res = k
                        break
            if res is None and not mismatch and not final:
                res = n
            nested_end_memo[start_idx] = res
            return res

        def has_outer_param_close(idx: int, saw_unmatched_eot: bool = False) -> bool:
            nonlocal dp_ready
            if not dp_ready:
                for cur in range(n - 1, -1, -1):
                    tok_c = tokens[cur].group(0)
                    pos_c = tokens[cur].start()
                    if tok_c == self._param_close_token:
                        dp_no_eot[cur] = True
                        dp_eot[cur] = True
                    elif tok_c == self.eot_token:
                        dp_no_eot[cur] = dp_eot[cur + 1]
                        dp_eot[cur] = dp_eot[cur + 1]
                    elif tok_c == self._func_close_token:
                        dp_no_eot[cur] = dp_no_eot[cur + 1]
                        dp_eot[cur] = dp_eot[cur + 1]
                    elif tok_c == self.bot_token:
                        dp_eot[cur] = False
                        if dp_no_eot[cur + 1]:
                            dp_no_eot[cur] = True
                        else:
                            end_k = consume_nested_block(cur)
                            dp_no_eot[cur] = end_k is not None and dp_no_eot[end_k + 1]
                    elif tok_c.startswith("<function="):
                        end_k = None
                        if dp_no_eot[cur + 1]:
                            dp_no_eot[cur] = True
                        else:
                            end_k = consume_nested_block(cur)
                            dp_no_eot[cur] = end_k is not None and dp_no_eot[end_k + 1]
                        if dp_eot[cur + 1]:
                            dp_eot[cur] = True
                        else:
                            if end_k is None and dp_no_eot[cur + 1]:
                                end_k = consume_nested_block(cur)
                            dp_eot[cur] = end_k is not None and dp_eot[end_k + 1]
                    else:
                        dp_eot[cur] = dp_eot[cur + 1]
                        if pos_c > param_body and text[pos_c - 1] == "\n":
                            if (
                                cur + 1 < n
                                and tokens[cur + 1].group(0) == self._param_close_token
                                and dp_no_eot[cur + 2]
                            ):
                                dp_no_eot[cur] = True
                            elif not final and cur + 1 == n:
                                dp_no_eot[cur] = True
                            else:
                                dp_no_eot[cur] = False
                        else:
                            dp_no_eot[cur] = dp_no_eot[cur + 1]
                dp_ready = True
            return dp_eot[idx] if saw_unmatched_eot else dp_no_eot[idx]

        first_unmatched_func_close = -1
        first_unmatched_eot_close = -1
        i = 0
        while i < n:
            match = tokens[i]
            tok = match.group(0)
            pos = match.start()

            if tok == self._param_close_token:
                return pos, match.end(), True
            if tok == self._func_close_token:
                if first_unmatched_func_close == -1:
                    first_unmatched_func_close = pos
                i += 1
                continue
            if tok == self.eot_token:
                if first_unmatched_eot_close == -1:
                    first_unmatched_eot_close = pos
                i += 1
                continue
            if tok == self.bot_token:
                if first_unmatched_eot_close != -1:
                    break
                end_k = consume_nested_block(i)
                if end_k is not None and has_outer_param_close(end_k + 1, False):
                    i = end_k + 1
                    continue
                i += 1
                continue
            if tok.startswith("<function="):
                end_k = consume_nested_block(i)
                if end_k is not None and has_outer_param_close(
                    end_k + 1, first_unmatched_eot_close != -1
                ):
                    i = end_k + 1
                    continue
                i += 1
                continue
            # tok is <parameter=...>
            if (
                pos > param_body
                and text[pos - 1] == "\n"
                and first_unmatched_func_close == -1
                and first_unmatched_eot_close == -1
            ):
                if (
                    i + 1 < n
                    and tokens[i + 1].group(0) == self._param_close_token
                    and has_outer_param_close(i + 2, False)
                ):
                    i += 2
                    continue
                return pos, pos, False
            i += 1

        if first_unmatched_func_close != -1 and (
            first_unmatched_eot_close == -1
            or first_unmatched_func_close < first_unmatched_eot_close
        ):
            val_end = first_unmatched_func_close
        elif first_unmatched_eot_close != -1:
            val_end = first_unmatched_eot_close
        else:
            val_end = len(text)
        return val_end, val_end, False

    def _find_outside_parameter(
        self, text: str, marker: str, start: int = 0, *, final: bool = True
    ) -> int:
        """Find first ``marker`` at or after ``start`` outside a closed ``<parameter=...>``."""
        idx = start
        while idx <= len(text):
            marker_pos = text.find(marker, idx)
            if marker_pos == -1:
                return -1
            open_match = self._param_open_re.search(text, idx)
            if open_match is None or marker_pos < open_match.start():
                return marker_pos

            param_body = open_match.end()
            val_end, next_idx, is_closed = self._scan_parameter_value_end(
                text, param_body, final=final
            )
            if is_closed:
                idx = next_idx
                continue

            if marker_pos < val_end:
                idx = val_end
                continue

            if next_idx < len(text) and text.startswith("<parameter=", next_idx):
                if marker_pos < next_idx:
                    return marker_pos
                idx = next_idx
                continue

            if final:
                return marker_pos
            after_marker = text[marker_pos + len(marker) :].lstrip()
            if after_marker.startswith(self.bot_token) and (
                self.eot_token in after_marker[len(self.bot_token) :]
            ):
                return marker_pos
            return -1
        return -1

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Parse complete text for tool calls."""
        idx = text.find(self.bot_token)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_text = text[:idx]
        tool_indices = self._get_tool_indices(tools)

        calls = []
        last_end = idx
        cursor = idx

        while True:
            call_start = text.find(self.bot_token, cursor)
            if call_start == -1:
                break
            body_start = call_start + len(self.bot_token)
            call_end = self._find_outside_parameter(text, self.eot_token, body_start)
            if call_end == -1:
                break
            block_end = call_end + len(self.eot_token)
            tool_call_body = text[body_start:call_end]

            parsed = self._parse_tool_call(tool_call_body, tools)

            if parsed:
                func_name = parsed.get("name")
                if func_name not in tool_indices:
                    # Unknown function
                    logger.warning(f"Unknown function: {func_name}")
                    if not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
                        # Return tool call block as normal text
                        normal_text += text[last_end:block_end]
                        last_end = block_end
                        cursor = block_end
                        continue
                calls.extend(self.parse_base_json(parsed, tools))

            last_end = block_end
            cursor = block_end

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming parsing: buffer until complete tool call block.
        """
        prev_len = len(self._buffer)
        self._buffer += new_text
        if self._waiting_for_tag_close:
            tail_start = max(0, prev_len - len(self.eot_token))
            if "tool_call>" not in self._buffer[tail_start:]:
                return StreamingParseResult()
        return self._drain_streaming_buffer(tools, final=False)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush any complete tool call remaining at end-of-stream (e.g. missing ``</parameter>``)."""
        self._waiting_for_tag_close = False
        if not self._buffer or self.bot_token not in self._buffer:
            return StreamingParseResult()
        return self._drain_streaming_buffer(tools, final=True)

    def _drain_streaming_buffer(
        self, tools: List[Tool], *, final: bool
    ) -> StreamingParseResult:
        normal_parts: list[str] = []
        all_calls = []
        self._waiting_for_tag_close = False

        while self._buffer:
            current_text = self._buffer
            start = current_text.find(self.bot_token)
            if start == -1:
                if self.current_tool_id >= 0:
                    # Already processing tool calls, keep buffering
                    # (more tool calls might come, don't discard text yet)
                    self._waiting_for_tag_close = not final
                    break
                self._buffer = ""
                normal_parts.append(current_text)
                break

            if start > 0:
                prefix = current_text[:start]
                if self.current_tool_id == -1 or prefix.strip():
                    normal_parts.append(prefix)
                self._buffer = current_text[start:]
                current_text = self._buffer
                start = 0

            # Find end token AFTER the start token, ignoring occurrences inside closed <parameter=...>
            end = self._find_outside_parameter(
                current_text,
                self.eot_token,
                len(self.bot_token),
                final=final,
            )
            if end == -1:
                self._waiting_for_tag_close = not final
                break

            # Parse the complete tool call block
            result = self.detect_and_parse(
                current_text[: end + len(self.eot_token)], tools
            )
            if result.normal_text:
                normal_parts.append(result.normal_text)

            if result.calls:
                # Valid tool call - initialize tracking if first one
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                for call in result.calls:
                    while len(self.prev_tool_call_arr) <= self.current_tool_id:
                        self.prev_tool_call_arr.append({})
                    while len(self.streamed_args_for_tool) <= self.current_tool_id:
                        self.streamed_args_for_tool.append("")

                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": call.name,
                        "arguments": (
                            json.loads(call.parameters) if call.parameters else {}
                        ),
                    }
                    self.streamed_args_for_tool[self.current_tool_id] = call.parameters
                    call.tool_index = self.current_tool_id
                    self.current_tool_id += 1
                    all_calls.append(call)

            self._buffer = current_text[end + len(self.eot_token) :]

        return StreamingParseResult(
            normal_text="".join(normal_parts),
            calls=all_calls,
        )

    def _parse_tool_call(
        self, tool_call_body: str, tools: List[Tool]
    ) -> Dict[str, Any]:
        """
        Parse content inside <tool_call>...</tool_call>.

        Structure:
            tool_call_body contains: <function=name>...params...</function>
        """
        # Match complete <function=name>body</function> block outside open <parameter=...>
        func_open = self._func_open_re.search(tool_call_body)
        if not func_open:
            return None
        func_end = self._find_outside_parameter(
            tool_call_body, self._func_close_token, func_open.end()
        )
        if func_end == -1:
            return None

        func_name = func_open.group(1).strip()
        func_body = tool_call_body[func_open.end() : func_end]

        params = {}
        idx = 0
        while idx < len(func_body):
            open_match = self._param_open_re.search(func_body, idx)
            if open_match is None:
                break
            param_name = open_match.group(1).strip()
            param_body = open_match.end()
            val_end, next_idx, is_closed = self._scan_parameter_value_end(
                func_body, param_body
            )
            param_value = func_body[param_body:val_end]
            if not is_closed and param_value.endswith("\n"):
                param_value = param_value[:-1]
            params[param_name] = _convert_param_value(
                param_value, param_name, func_name, tools
            )
            idx = max(next_idx, param_body)

        return {"name": func_name, "parameters": params}

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError
