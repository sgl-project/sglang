import json
import logging
import re
from typing import Any, List, Optional

from sglang.srt.entrypoints.openai.protocol import Tool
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

_STRING_PARAM_TYPES = frozenset({"string", "str", "text", "varchar", "char", "enum"})


def _is_pure_string_type(raw_type: Any) -> bool:
    """Return True iff an explicit JSON Schema ``type`` only allows strings (or null)."""
    if isinstance(raw_type, str):
        return raw_type.strip().lower() in _STRING_PARAM_TYPES
    if isinstance(raw_type, list) and raw_type:
        has_string = False
        for item in raw_type:
            if not isinstance(item, str):
                return False
            norm = item.strip().lower()
            if norm == "null":
                continue
            if norm in _STRING_PARAM_TYPES:
                has_string = True
            else:
                return False
        return has_string
    return False


def _is_pure_string_enum(enum_vals: Any) -> bool:
    """Return True iff a JSON Schema ``enum`` is a non-empty list of strings (or null)."""
    if not isinstance(enum_vals, list) or not enum_vals:
        return False
    has_string = False
    for val in enum_vals:
        if val is None:
            continue
        if isinstance(val, str):
            has_string = True
        else:
            return False
    return has_string


def _is_pure_string_schema(schema: Any) -> bool:
    """Return True iff ``schema`` can only resolve to a string (or nullable string).

    Evaluates explicit ``type`` before ``anyOf``/``oneOf`` to match
    ``infer_type_from_json_schema`` precedence, and rejects mixed unions
    (e.g. ``anyOf: [string, object]``), ``$ref``s, and untyped schemas so they
    keep full-parameter buffering and preserve structured-value decoding.
    """
    if not isinstance(schema, dict):
        return False
    if any(k in schema for k in ("$ref", "properties", "items")):
        return False
    has_string = False
    if "type" in schema:
        if not _is_pure_string_type(schema["type"]):
            return False
        has_string = True
    for union_key in ("anyOf", "oneOf"):
        if union_key in schema:
            branches = schema[union_key]
            if not isinstance(branches, list) or not branches:
                return False
            union_has_string = False
            for branch in branches:
                if not isinstance(branch, dict):
                    return False
                if branch.get("type") == "null" and not any(
                    k in branch
                    for k in ("anyOf", "oneOf", "allOf", "$ref", "properties", "items")
                ):
                    continue
                if _is_pure_string_schema(branch):
                    union_has_string = True
                else:
                    return False
            if not union_has_string:
                return False
            has_string = True
    if "allOf" in schema:
        branches = schema["allOf"]
        if not isinstance(branches, list) or not branches:
            return False
        for branch in branches:
            if not isinstance(branch, dict):
                return False
            if any(
                k in branch
                for k in ("$ref", "properties", "items", "allOf", "anyOf", "oneOf")
            ):
                return False
            if "type" in branch:
                if not _is_pure_string_type(branch["type"]):
                    return False
                has_string = True
            if "enum" in branch:
                if not _is_pure_string_enum(branch["enum"]):
                    return False
                has_string = True
    if has_string:
        return True
    if "enum" in schema:
        return _is_pure_string_enum(schema["enum"])
    return False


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
        self.continued_tool_call = False
        self._string_open = False
        self._properties: dict = {}
        self._parameters: dict = {}

    @property
    def incomplete_tool_call_indices(self) -> set[int]:
        if self.current_func_name is not None and self.current_tool_id >= 0:
            return {self.current_tool_id}
        return set()

    def restore_streaming_stop(
        self, delta: str, matched: str, *, stop_was_regex: bool = False
    ) -> str:
        # Only </function> can terminate an open parameter. A regex stop may
        # already have streamed part of that tag into the detector's buffer.
        if matched != self.function_end_token:
            return delta
        partial_len = self._ends_with_partial_token(self._buffer, matched)
        # A lone "<" is ambiguous. Treat it as argument text when stop
        # trimming removed the rest of the closer, but keep it as a prefix
        # when the remaining closer is still present in this delta.
        if partial_len == 1 and not delta and stop_was_regex:
            partial_len = 0
        missing = matched[partial_len:]
        if not delta or delta == missing:
            return missing
        return delta + matched

    def _parameter_boundary(self, value: str, start: int = 0) -> tuple[int, int, bool]:
        """Return the safe end offset, consumed tag length, and whether it ended."""
        tags = (
            self.parameter_end_token,
            self.parameter_prefix,
            self.function_end_token,
        )
        ends = [(i, t) for t in tags if (i := value.find(t, start)) >= 0]
        if ends:
            end, tag = min(ends)
            return end, len(tag) if tag == self.parameter_end_token else 0, True
        # Keep only a possible partial end tag, and the optional framing newline.
        end = len(value)
        tag_start = value.rfind("<", max(start, end - max(map(len, tags))))
        if tag_start != -1 and any(t.startswith(value[tag_start:]) for t in tags):
            end = tag_start
        return end - int(end > start and value[end - 1] == "\n"), 0, False

    def _is_streamable_string_param(self, param_name: str) -> bool:
        """Whether ``param_name`` can stream JSON string deltas before ``</parameter>``."""
        if self.current_func_name is None:
            return False
        if param_name not in self._properties:
            return True
        return _is_pure_string_schema(self._properties[param_name])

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
        if self.tool_call_start_token not in text:
            return StreamingParseResult(normal_text=text)

        calls = []
        try:
            # Simple cleanup of the text to find tool calls
            # Note: This is a simplified regex approach consistent with vLLM
            raw_tool_calls = self.tool_call_regex.findall(text)
            if not raw_tool_calls:
                # Fallback: maybe the whole text is inside the tag or tags are stripped
                if self.tool_call_prefix in text:
                    raw_tool_calls = [text]

            tool_idx = 0
            for tool_content in raw_tool_calls:
                # Find function calls
                funcs = self.tool_call_function_regex.findall(tool_content)
                for func_match in funcs:
                    if self.continued_tool_call and not func_match[0]:
                        continue
                    func_body = func_match[0] or func_match[1]
                    if ">" not in func_body:
                        continue

                    name_end = func_body.index(">")
                    func_name = func_body[:name_end]
                    params_str = func_body[name_end + 1 :]

                    param_config, parameters = self._get_arguments_config(
                        func_name, tools
                    )
                    parsed_params = {}

                    for p_match in self.tool_call_parameter_regex.findall(params_str):
                        if ">" not in p_match:
                            continue
                        p_idx = p_match.index(">")
                        p_name = p_match[:p_idx]
                        p_val = p_match[p_idx + 1 :]
                        # Remove prefixing and trailing \n
                        if p_val.startswith("\n"):
                            p_val = p_val[1:]
                        if p_val.endswith("\n"):
                            p_val = p_val[:-1]

                        parsed_params[p_name] = self._convert_param_value(
                            p_val, p_name, param_config, func_name, parameters
                        )

                    calls.append(
                        ToolCallItem(
                            tool_index=tool_idx,
                            name=func_name,
                            parameters=json.dumps(parsed_params, ensure_ascii=False),
                        )
                    )
                    tool_idx += 1

            # Determine normal text (text before the first tool call)
            start_idx = text.find(self.tool_call_start_token)
            if start_idx == -1:
                start_idx = text.find(self.tool_call_prefix)
            normal_text = text[:start_idx] if start_idx > 0 else ""

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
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

            if self._string_open:
                end, tag_length, closed = self._parameter_boundary(current_slice)
                value = current_slice[:end]
                if closed:
                    value = value.removesuffix("\n")
                fragment = json.dumps(value, ensure_ascii=False)[1:-1]
                if fragment or closed:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            parameters=fragment + ('"' if closed else ""),
                        )
                    )
                self.parsed_pos += end + tag_length
                if not closed:
                    break
                self._string_open = False
                self.current_tool_param_count += 1
                continue

            # -------------------------------------------------------
            # 1. Priority detection: check if it's the start of Tool Call
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_start_token):
                self.parsed_pos += len(self.tool_call_start_token)
                self.is_inside_tool_call = True
                continue

            # -------------------------------------------------------
            # 2. Function Name: <function=name>
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_prefix):
                end_angle = current_slice.find(">")
                if end_angle != -1:
                    func_name = current_slice[len(self.tool_call_prefix) : end_angle]

                    self.current_tool_id += 1
                    self.current_tool_name_sent = True
                    self.current_tool_param_count = 0
                    self.json_started = False
                    self.current_func_name = func_name
                    self._properties, self._parameters = self._get_arguments_config(
                        func_name, tools
                    )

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
            if current_slice.startswith(self.parameter_prefix):
                name_end = current_slice.find(">")
                if name_end != -1:
                    value_start_idx = name_end + 1
                    end_pos, end_token_len, closed = self._parameter_boundary(
                        current_slice, value_start_idx
                    )
                    param_name = current_slice[len(self.parameter_prefix) : name_end]
                    if not closed:
                        if not self._is_streamable_string_param(param_name):
                            break
                        if current_slice.startswith("\n", value_start_idx):
                            value_start_idx += 1
                        # Even string parameters convert a literal null to None.
                        if end_pos - value_start_idx <= 4 and "null".startswith(
                            current_slice[value_start_idx:end_pos].lower()
                        ):
                            break
                        if (
                            param_name not in self._properties
                            and self._properties != {}
                        ):
                            logger.warning(
                                f"Parsed parameter '{param_name}' is not defined in the tool "
                                f"parameters for tool '{self.current_func_name}', directly returning the string value."
                            )
                        prefix = ", " if self.current_tool_param_count else "{"
                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                parameters=f'{prefix}{json.dumps(param_name)}: "',
                            )
                        )
                        self.json_started = self._string_open = True
                        self.parsed_pos += value_start_idx
                        continue
                    else:
                        raw_value = current_slice[value_start_idx:end_pos]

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

                        converted_val = self._convert_param_value(
                            raw_value,
                            param_name,
                            self._properties,
                            self.current_func_name,
                            self._parameters,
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
                        total_len = end_pos + end_token_len
                        self.parsed_pos += total_len
                        continue

                # Incomplete parameter tag or value
                break

            # -------------------------------------------------------
            # 4. Function End: </function>
            # -------------------------------------------------------
            if current_slice.startswith(self.function_end_token):
                if not self.json_started:
                    calls.append(
                        ToolCallItem(tool_index=self.current_tool_id, parameters="{")
                    )
                    self.json_started = True

                calls.append(
                    ToolCallItem(tool_index=self.current_tool_id, parameters="}")
                )
                self.parsed_pos += len(self.function_end_token)
                self.current_func_name = None
                continue

            # -------------------------------------------------------
            # 5. Tool Call End: </tool_call>
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_end_token):
                self.parsed_pos += len(self.tool_call_end_token)
                self.is_inside_tool_call = False  # [FIX] Exit tool call region
                continue

            # -------------------------------------------------------
            # 6. Handling content / whitespace / normal text
            # -------------------------------------------------------
            # If current position is not the start of a tag (i.e., doesn't start with <), it might be plain text,
            # or a newline between two tags.
            # But we need to be careful not to output truncated tags like "<fun" as text.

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

                possible_tags = [
                    self.tool_call_start_token,
                    self.tool_call_end_token,
                    self.tool_call_prefix,
                    self.function_end_token,
                    self.parameter_prefix,
                    self.parameter_end_token,
                ]

                is_potential_tag = False
                for tag in possible_tags:
                    if tag.startswith(current_slice):
                        is_potential_tag = True
                        break

                if is_potential_tag:
                    break  # Wait for more
                else:
                    # Just a plain '<' symbol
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

    def supports_structural_tag(self) -> bool:
        return True

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError

    def get_structural_tag_name(self) -> str:
        return "qwen_3_coder"
