import json
import logging
import re
from typing import Any, List, Literal, Optional, Union

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    convert_string_union_value,
    get_schema_properties,
    infer_type_from_json_schema,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)


class Qwen3CoderDetector(BaseFormatDetector):
    def __init__(self):
        super().__init__()

        # Sentinel tokens
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_prefix: str = "<function="
        self.function_end_token: str = "</function>"
        self.parameter_prefix: str = "<parameter="
        self.parameter_end_token: str = "</parameter>"

        # Regex for non-streaming fallback
        self.tool_call_regex = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
        self.tool_call_function_regex = re.compile(
            r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL
        )
        self.tool_call_parameter_regex = re.compile(
            r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
            re.DOTALL,
        )

        # Streaming State
        # Base class already initializes _buffer, we just use it directly
        # No need to check with hasattr - we control the lifecycle through inheritance

        # Index pointing to the next character to be processed in buffer
        self.parsed_pos: int = 0
        # Parameter count inside the current tool being processed, used to determine whether to add comma
        self.current_tool_param_count: int = 0
        # Flag indicating whether current tool has already sent '{'
        self.json_started: bool = False

        # [FIX] New state flag: mark whether inside tool_call structure block
        self.is_inside_tool_call: bool = False

        # Initialize attributes that were missing in the original PR
        self.current_func_name: Optional[str] = None

    def has_tool_call(self, text: str) -> bool:
        return self.tool_call_start_token in text

    def _get_arguments_config(
        self, func_name: str, tools: Optional[list[Tool]]
    ) -> tuple[dict, dict]:
        """Return argument properties and their enclosing schema."""
        if tools is None:
            return {}, {}
        for config in tools:
            try:
                config_type = config.type
                config_function = config.function
                config_function_name = config_function.name
            except AttributeError:
                continue

            if config_type == "function" and config_function_name == func_name:
                try:
                    params = config_function.parameters
                except AttributeError:
                    return {}, {}

                if isinstance(params, dict):
                    properties = get_schema_properties(params)
                    if properties or "properties" in params:
                        return properties, params
                    return params, params
                else:
                    return {}, {}
        logger.warning(f"Tool '{func_name}' is not defined in the tools list.")
        return {}, {}

    def _get_param_type(self, param_schema: Any) -> str:
        """Infer the parser conversion type from a JSON schema parameter."""
        inferred_type = infer_type_from_json_schema(param_schema)
        if inferred_type is None:
            return "string"
        return str(inferred_type).strip().lower()

    def _convert_param_value(
        self,
        param_value: str,
        param_name: str,
        param_config: dict,
        func_name: str,
        parameters: Optional[dict] = None,
    ) -> Any:
        """Convert parameter value based on its type in the schema."""
        # Handle null value for any type
        if param_value.lower() == "null":
            return None

        if param_name not in param_config:
            if param_config != {}:
                logger.warning(
                    f"Parsed parameter '{param_name}' is not defined in the tool "
                    f"parameters for tool '{func_name}', directly returning the string value."
                )
            return param_value

        param_type = self._get_param_type(param_config[param_name])
        if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
            return convert_string_union_value(
                value=param_value,
                schema=param_config[param_name],
                root_schema=parameters,
            )
        elif (
            param_type.startswith("int")
            or param_type.startswith("uint")
            or param_type.startswith("long")
            or param_type.startswith("short")
            or param_type.startswith("unsigned")
        ):
            try:
                param_value = int(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not an integer in tool "
                    f"'{func_name}', degenerating to string."
                )
            return param_value
        elif param_type.startswith("num") or param_type.startswith("float"):
            try:
                maybe_convert = (
                    False if "." in param_value or "e" in param_value.lower() else True
                )
                param_value: float = float(param_value)
                if maybe_convert and param_value.is_integer():
                    param_value = int(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not a float in tool "
                    f"'{func_name}', degenerating to string."
                )
            return param_value
        elif param_type in ["boolean", "bool", "binary"]:
            param_value = param_value.lower()
            if param_value not in ["true", "false"]:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not a boolean (`true` of `false`) in tool '{func_name}', degenerating to false."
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
                except Exception:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' cannot be parsed with json.loads in tool "
                        f"'{func_name}', will try other methods to parse it."
                    )
            try:
                param_value = safe_literal_eval(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' cannot be converted via Python `ast.literal_eval()` in tool '{func_name}', degenerating to string."
                )
            return param_value

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-shot parsing for non-streaming scenarios."""
        first_tc = text.find(self.tool_call_start_token)
        if first_tc == -1:
            return StreamingParseResult(normal_text=text)

        calls: List[ToolCallItem] = []
        try:
            normal_text = text[:first_tc]
            pos = first_tc
            n = len(text)
            tool_idx = 0
            in_tool_call = False
            active_func_name: Optional[str] = None
            active_param_config: dict = {}
            active_root_schema: dict = {}
            active_params: dict = {}

            def _emit_active() -> None:
                nonlocal \
                    tool_idx, \
                    active_func_name, \
                    active_param_config, \
                    active_root_schema, \
                    active_params
                if active_func_name is None:
                    return
                calls.append(
                    ToolCallItem(
                        tool_index=tool_idx,
                        name=active_func_name,
                        parameters=json.dumps(active_params, ensure_ascii=False),
                    )
                )
                tool_idx += 1
                active_func_name = None
                active_param_config = {}
                active_root_schema = {}
                active_params = {}

            while pos < n:
                if not in_tool_call:
                    tc_start = text.find(self.tool_call_start_token, pos)
                    if tc_start == -1:
                        break
                    in_tool_call = True
                    pos = tc_start + len(self.tool_call_start_token)
                    continue

                if active_func_name is None:
                    cands = [
                        (idx, kind)
                        for idx, kind in (
                            (text.find(self.tool_call_prefix, pos), "func"),
                            (text.find(self.tool_call_end_token, pos), "tc_end"),
                            (text.find(self.tool_call_start_token, pos), "tc_start"),
                        )
                        if idx != -1
                    ]
                    if not cands:
                        break
                    first_idx, kind = min(cands, key=lambda x: x[0])
                    if kind == "tc_end":
                        in_tool_call = False
                        pos = first_idx + len(self.tool_call_end_token)
                    elif kind == "tc_start":
                        pos = first_idx + len(self.tool_call_start_token)
                    else:
                        name_start = first_idx + len(self.tool_call_prefix)
                        name_end = text.find(">", name_start)
                        if name_end == -1:
                            break
                        active_func_name = text[name_start:name_end]
                        active_param_config, active_root_schema = (
                            self._get_arguments_config(active_func_name, tools)
                        )
                        active_params = {}
                        pos = name_end + 1
                    continue

                cands = [
                    (idx, kind)
                    for idx, kind in (
                        (text.find(self.parameter_prefix, pos), "param"),
                        (text.find(self.function_end_token, pos), "func_end"),
                        (text.find(self.tool_call_prefix, pos), "func_next"),
                        (text.find(self.tool_call_end_token, pos), "tc_end"),
                        (text.find(self.tool_call_start_token, pos), "tc_start"),
                    )
                    if idx != -1
                ]
                if not cands:
                    _emit_active()
                    break
                first_idx, kind = min(cands, key=lambda x: x[0])
                if kind == "param":
                    p_name_start = first_idx + len(self.parameter_prefix)
                    p_name_end = text.find(">", p_name_start)
                    if p_name_end == -1:
                        _emit_active()
                        break
                    p_name = text[p_name_start:p_name_end]
                    val_start = p_name_end + 1
                    end_cands = []
                    cand_end_param = text.find(self.parameter_end_token, val_start)
                    if cand_end_param != -1:
                        end_cands.append(
                            (cand_end_param, len(self.parameter_end_token))
                        )
                    cand_next_param = text.find(self.parameter_prefix, val_start)
                    if cand_next_param != -1:
                        end_cands.append((cand_next_param, 0))
                    cand_end_func = text.find(self.function_end_token, val_start)
                    if cand_end_func != -1:
                        end_cands.append((cand_end_func, 0))
                    if end_cands:
                        val_end, end_tok_len = min(end_cands, key=lambda x: x[0])
                    else:
                        val_end, end_tok_len = n, 0
                    p_val = text[val_start:val_end]
                    if p_val.startswith("\n"):
                        p_val = p_val[1:]
                    if p_val.endswith("\n"):
                        p_val = p_val[:-1]
                    active_params[p_name] = self._convert_param_value(
                        p_val,
                        p_name,
                        active_param_config,
                        active_func_name,
                        active_root_schema,
                    )
                    pos = val_end + end_tok_len
                elif kind == "func_end":
                    _emit_active()
                    pos = first_idx + len(self.function_end_token)
                elif kind == "func_next":
                    _emit_active()
                    pos = first_idx
                elif kind == "tc_end":
                    _emit_active()
                    in_tool_call = False
                    pos = first_idx + len(self.tool_call_end_token)
                else:
                    _emit_active()
                    pos = first_idx + len(self.tool_call_start_token)

            _emit_active()
            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            return StreamingParseResult(normal_text=text)

    def _close_current_function(self, calls: List[ToolCallItem]) -> None:
        """Close the active function's JSON arguments and reset per-function state."""
        if self.current_func_name is None:
            return
        if not self.json_started:
            calls.append(ToolCallItem(tool_index=self.current_tool_id, parameters="{"))
        calls.append(ToolCallItem(tool_index=self.current_tool_id, parameters="}"))
        self.current_func_name = None
        self.json_started = False
        self.current_tool_param_count = 0

    def _active_possible_tags(self) -> List[str]:
        """Return tags that can validly advance the parser in its current state."""
        if self.current_func_name is not None:
            return [
                self.parameter_prefix,
                self.function_end_token,
                self.tool_call_end_token,
                self.tool_call_prefix,
                self.tool_call_start_token,
            ]
        if self.is_inside_tool_call:
            return [
                self.tool_call_start_token,
                self.tool_call_prefix,
                self.tool_call_end_token,
            ]
        return [self.tool_call_start_token]

    def _parse_streaming_step(
        self,
        new_text: str,
        tools: List[Tool],
        *,
        stop_on_post_call_text: bool,
    ) -> StreamingParseResult:
        """
        Robust cursor-based streaming parser.
        """
        self._buffer += new_text

        # Guard against empty buffer
        if not self._buffer:
            return StreamingParseResult()

        calls = []
        normal_text_chunks = []

        while True:
            # Working text slice
            current_slice = self._buffer[self.parsed_pos :]

            # Optimization: If almost empty, wait for more
            if not current_slice:
                break

            # -------------------------------------------------------
            # 1. Priority detection: check if it's the start of Tool Call
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_start_token):
                if self.current_func_name is not None:
                    self._close_current_function(calls)
                self.parsed_pos += len(self.tool_call_start_token)
                self.is_inside_tool_call = True
                continue

            # -------------------------------------------------------
            # 2. Function Name: <function=name>
            # -------------------------------------------------------
            if self.is_inside_tool_call and current_slice.startswith(
                self.tool_call_prefix
            ):
                end_angle = current_slice.find(">")
                if end_angle != -1:
                    if self.current_func_name is not None:
                        self._close_current_function(calls)
                    func_name = current_slice[len(self.tool_call_prefix) : end_angle]

                    self.current_tool_id += 1
                    self.current_tool_name_sent = True
                    self.current_tool_param_count = 0
                    self.json_started = False
                    self.current_func_name = func_name

                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )

                    self.parsed_pos += end_angle + 1
                    continue
                else:
                    # Incomplete tag
                    break

            # -------------------------------------------------------
            # 3. Parameter: <parameter=name>value...
            # -------------------------------------------------------
            if self.current_func_name is not None and current_slice.startswith(
                self.parameter_prefix
            ):
                name_end = current_slice.find(">")
                if name_end != -1:
                    value_start_idx = name_end + 1
                    rest_of_slice = current_slice[value_start_idx:]

                    # A parameter can end in multiple ways:
                    # 1. [Normal] Encounter </parameter>
                    # 2. [Abnormal] Encounter next <parameter=
                    # 3. [Abnormal] Encounter </function>
                    # So we need to find the smallest one as the parameter end position.
                    cand_end_param = rest_of_slice.find(self.parameter_end_token)
                    cand_next_param = rest_of_slice.find(self.parameter_prefix)
                    cand_end_func = rest_of_slice.find(self.function_end_token)

                    candidates = []
                    if cand_end_param != -1:
                        candidates.append(
                            (cand_end_param, len(self.parameter_end_token))
                        )
                    if cand_next_param != -1:
                        candidates.append((cand_next_param, 0))
                    if cand_end_func != -1:
                        candidates.append((cand_end_func, 0))

                    if candidates:
                        best_cand = min(candidates, key=lambda x: x[0])
                        end_pos = best_cand[0]
                        end_token_len = best_cand[1]

                        param_name = current_slice[
                            len(self.parameter_prefix) : name_end
                        ]
                        raw_value = rest_of_slice[:end_pos]

                        # Cleanup value
                        if raw_value.startswith("\n"):
                            raw_value = raw_value[1:]
                        if raw_value.endswith("\n"):
                            raw_value = raw_value[:-1]

                        # JSON Construction
                        if not self.json_started:
                            calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id, parameters="{"
                                )
                            )
                            self.json_started = True

                        param_config, parameters = self._get_arguments_config(
                            self.current_func_name, tools
                        )
                        converted_val = self._convert_param_value(
                            raw_value,
                            param_name,
                            param_config,
                            self.current_func_name,
                            parameters,
                        )

                        # Construct JSON fragment: "key": value
                        # Note: We must be careful with json.dumps to ensure valid JSON streaming
                        json_key_val = f"{json.dumps(param_name)}: {json.dumps(converted_val, ensure_ascii=False)}"

                        if self.current_tool_param_count > 0:
                            fragment = f", {json_key_val}"
                        else:
                            fragment = json_key_val

                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id, parameters=fragment
                            )
                        )
                        self.current_tool_param_count += 1

                        # Advance cursor
                        total_len = (name_end + 1) + end_pos + end_token_len
                        self.parsed_pos += total_len
                        continue

                # Incomplete parameter tag or value
                break

            # -------------------------------------------------------
            # 4. Function End: </function>
            # -------------------------------------------------------
            if self.current_func_name is not None and current_slice.startswith(
                self.function_end_token
            ):
                self._close_current_function(calls)
                self.parsed_pos += len(self.function_end_token)
                continue

            # -------------------------------------------------------
            # 5. Tool Call End: </tool_call>
            # -------------------------------------------------------
            if self.is_inside_tool_call and current_slice.startswith(
                self.tool_call_end_token
            ):
                if self.current_func_name is not None:
                    self._close_current_function(calls)
                self.parsed_pos += len(self.tool_call_end_token)
                self.is_inside_tool_call = False
                continue

            # -------------------------------------------------------
            # 6. Handling content / whitespace / normal text
            # -------------------------------------------------------
            # When called from parse_streaming_segments, pause before emitting
            # trailing normal text after calls so generation order is preserved.
            if stop_on_post_call_text and calls and not self.is_inside_tool_call:
                break

            # If current position is not the start of a tag (i.e., doesn't start with <), it might be plain text,
            # or a newline between two tags.
            # But we need to be careful not to output truncated tags like "<tool" as text.

            next_open_angle = current_slice.find("<")

            if next_open_angle == -1:
                # This entire segment is plain text
                if not self.is_inside_tool_call:
                    normal_text_chunks.append(current_slice)
                # [FIX] If inside tool call, discard this text (usually \n), don't append
                self.parsed_pos += len(current_slice)
                continue

            elif next_open_angle == 0:
                # Looks like a Tag, but doesn't match any known Tag above
                possible_tags = self._active_possible_tags()

                is_potential_tag = any(
                    tag.startswith(current_slice) for tag in possible_tags
                )

                if is_potential_tag:
                    break  # Wait for more
                else:
                    if self.is_inside_tool_call and current_slice.startswith(
                        (self.parameter_prefix, self.function_end_token)
                    ):
                        logger.warning(
                            "Ignoring stray tag outside an active <function=...> block in Qwen3CoderDetector."
                        )
                    # Just a plain '<' symbol (or stray tag outside an open function)
                    if not self.is_inside_tool_call:
                        normal_text_chunks.append("<")
                    self.parsed_pos += 1
                    continue

            else:
                # '<' is in the middle
                text_segment = current_slice[:next_open_angle]
                if not self.is_inside_tool_call:
                    normal_text_chunks.append(text_segment)
                # [FIX] If inside tool call, discard whitespace/text before Tag
                self.parsed_pos += next_open_angle
                continue

        # Memory Cleanup: Slice the buffer
        # Keep unparsed part, discard parsed part
        if self.parsed_pos > 0:
            self._buffer = self._buffer[self.parsed_pos :]
            self.parsed_pos = 0

        normal_text = "".join(normal_text_chunks) if normal_text_chunks else ""
        return StreamingParseResult(calls=calls, normal_text=normal_text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        return self._parse_streaming_step(new_text, tools, stop_on_post_call_text=False)

    def parse_streaming_segments(
        self, new_text: str, tools: List[Tool]
    ) -> List[StreamingParseResult]:
        results = [StreamingParseResult()]
        text = new_text
        while True:
            held = self._buffer + text
            step = self._parse_streaming_step(text, tools, stop_on_post_call_text=True)
            text = ""
            if not step.calls and not step.normal_text and self._buffer == held:
                break
            if step.normal_text and results[-1].calls:
                results.append(StreamingParseResult())
            results[-1].normal_text += step.normal_text
            results[-1].calls.extend(step.calls)
            if not self._buffer or self._buffer == held:
                break
        return results

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush buffered plain text or close a completed function at EOS."""
        remaining = self._buffer[self.parsed_pos :]
        self._buffer = ""
        self.parsed_pos = 0

        if self.current_func_name is not None:
            # Close the active function if no incomplete parameter is pending
            # (empty/whitespace remainder or unambiguous closing-tag prefix).
            stripped = remaining.strip()
            is_closing_prefix = stripped.startswith("</") and (
                self.function_end_token.startswith(stripped)
                or self.tool_call_end_token.startswith(stripped)
            )
            if not stripped or is_closing_prefix:
                calls: List[ToolCallItem] = []
                self._close_current_function(calls)
                self.is_inside_tool_call = False
                return StreamingParseResult(calls=calls)
            return StreamingParseResult()

        if not self.is_inside_tool_call and remaining:
            return StreamingParseResult(normal_text=remaining)
        return StreamingParseResult()

    def supports_structural_tag(self) -> bool:
        return True

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError

    def get_structural_tag_name(self) -> str:
        return "qwen_3_coder"

    @staticmethod
    def _is_empty_object_schema(schema: Any) -> bool:
        if not isinstance(schema, dict) or schema.get("type") != "object":
            return False
        if any(
            k in schema
            for k in (
                "$ref",
                "allOf",
                "anyOf",
                "oneOf",
                "if",
                "then",
                "else",
                "dependentSchemas",
                "patternProperties",
            )
        ):
            return False
        additional = schema.get("additionalProperties")
        if additional is True or isinstance(additional, dict):
            return False
        properties = schema.get("properties")
        if isinstance(properties, dict):
            return len(properties) == 0
        return properties is None and additional is False

    @classmethod
    def _normalize_structural_tag_format(cls, fmt: Any) -> None:
        # Workaround for xgrammar (verified through 0.2.9) qwen_3_coder preset:
        # 1. `end` starts with `\n` while `begin` ends with `>\n`, rejecting
        #    chat-template-native single-newline zero-parameter calls.
        # 2. Strict empty-object schemas leave `max_whitespace_cnt=None`,
        #    allowing unbounded whitespace loops.
        # 3. `triggers` uses `<tool_call>\n<function=`, letting malformed
        #    `<tool_call>\n<parameter=...>` bypass grammar validation.
        fmt_type = getattr(fmt, "type", None)
        if fmt_type in ("sequence", "or"):
            for elem in getattr(fmt, "elements", []):
                cls._normalize_structural_tag_format(elem)
        elif fmt_type == "optional":
            cls._normalize_structural_tag_format(getattr(fmt, "content", None))
        elif fmt_type == "tags_with_separator":
            for tag in getattr(fmt, "tags", []):
                cls._normalize_structural_tag_format(tag)
        elif fmt_type == "triggered_tags":
            tags = getattr(fmt, "tags", [])
            if (
                getattr(fmt, "triggers", None) == ["<tool_call>\n<function="]
                and tags
                and all(
                    isinstance(getattr(t, "begin", None), str)
                    and t.begin.startswith("<tool_call>")
                    for t in tags
                )
            ):
                fmt.triggers = ["<tool_call>"]
            for tag in tags:
                cls._normalize_structural_tag_format(tag)
        elif fmt_type == "tag":
            begin = getattr(fmt, "begin", None)
            end = getattr(fmt, "end", None)
            if (
                isinstance(begin, str)
                and begin.endswith(">\n")
                and end == "\n</function>\n</tool_call>"
            ):
                fmt.end = "</function>\n</tool_call>"
            content = getattr(fmt, "content", None)
            if (
                getattr(content, "type", None) == "json_schema"
                and getattr(content, "max_whitespace_cnt", None) is None
                and cls._is_empty_object_schema(getattr(content, "json_schema", None))
            ):
                content.max_whitespace_cnt = 2

    def get_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ):
        # Function._serialize omits `strict` when None so chat templates receive
        # the raw client payload, but XGrammar treats omitted `strict` as True.
        # Qwen3-Coder XML parameters are always object-shaped (`<parameter=k>`),
        # so normalizing omitted `strict` to False preserves OpenAI non-strict
        # semantics without affecting sibling JSON-argument detectors.
        normalized_tools = (
            [
                (
                    tool.model_copy(
                        update={
                            "function": tool.function.model_copy(
                                update={"strict": False}
                            )
                        }
                    )
                    if tool.function.strict is None
                    else tool
                )
                for tool in tools
            ]
            if tools is not None
            else None
        )
        structural_tag = super().get_structural_tag(
            tools=normalized_tools,
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )
        if structural_tag is not None:
            self._normalize_structural_tag_format(structural_tag.format)
        return structural_tag
