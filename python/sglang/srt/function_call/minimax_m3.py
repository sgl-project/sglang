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
from sglang.srt.function_call.utils import get_schema_properties

logger = logging.getLogger(__name__)


MINIMAX_NS_TOKEN = "]<]minimax[>["
STRING_TYPES = {"string", "str"}
INTEGER_TYPES = {"integer", "int"}
NUMBER_TYPES = {"number", "float"}
BOOLEAN_TYPES = {"boolean", "bool"}
SCALAR_TYPES = STRING_TYPES | INTEGER_TYPES | NUMBER_TYPES | BOOLEAN_TYPES | {"null"}
CONTAINER_TYPES = {"object", "array"}
# Exact-case only; "none"/"nil" are valid string enum values, never null-coerced.
NULL_STRINGS = {"null", "Null", "NULL"}
UNTYPED_LITERALS = {"true": True, "false": False, "null": None}


class MinimaxM3Detector(BaseFormatDetector):
    TOOL_CALL_START = MINIMAX_NS_TOKEN + "<tool_call>"
    TOOL_CALL_END = MINIMAX_NS_TOKEN + "</tool_call>"

    INVOKE_PREFIX = MINIMAX_NS_TOKEN + '<invoke name="'
    INVOKE_SUFFIX = MINIMAX_NS_TOKEN + "</invoke>"
    PARAM_START_PREFIX = MINIMAX_NS_TOKEN + "<"
    PARAM_CLOSING_PREFIX = MINIMAX_NS_TOKEN + "</"
    TAG_SPACING_CHARS = " \t\r\n"
    TAG_SPACING_RE = re.compile(re.escape(MINIMAX_NS_TOKEN) + r"[ \t\r\n]+(?=<)")

    def __init__(self):
        super().__init__()
        self._in_tool_call = False
        self._current_function_name: Optional[str] = None
        self._current_function_schema: Optional[Dict[str, Any]] = None
        self._current_param_name: Optional[str] = None
        self._current_param_schema: Optional[Dict[str, Any]] = None
        self._current_param_buffer = ""
        self._current_param_is_complex = False
        self._current_string_started = False
        self._is_first_param = True

    @classmethod
    def _normalize_tag_spacing(cls, text: str) -> str:
        return cls.TAG_SPACING_RE.sub(MINIMAX_NS_TOKEN, text)

    @classmethod
    def _flushable_prefix_length(cls, text: str, token: str) -> int:
        for length in range(min(len(token) - 1, len(text)), 0, -1):
            if token.startswith(text[-length:]):
                return len(text) - length

        namespace_start = text.rfind(MINIMAX_NS_TOKEN)
        if namespace_start == -1:
            return len(text)

        suffix = text[namespace_start + len(MINIMAX_NS_TOKEN) :]
        if suffix and all(ch in cls.TAG_SPACING_CHARS for ch in suffix):
            return namespace_start
        return len(text)

    def has_tool_call(self, text: str) -> bool:
        return self.TOOL_CALL_START in self._normalize_tag_spacing(text)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        original_text = text
        try:
            text = self._normalize_tag_spacing(text)
            normal_text, calls = self._extract(text, tools)
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as exc:
            logger.warning(
                "invalid MiniMax M3 tool call returned as content: %s",
                exc,
                exc_info=True,
            )
            return StreamingParseResult(normal_text=original_text, calls=[])

    @classmethod
    def parses_without_tools(cls) -> bool:
        return True

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError

    def _extract(self, text: str, tools: List[Tool]) -> Tuple[str, List[ToolCallItem]]:
        normal_parts: List[str] = []
        calls: List[ToolCallItem] = []
        cursor = 0
        while True:
            start = text.find(self.TOOL_CALL_START, cursor)
            if start == -1:
                normal_parts.append(text[cursor:])
                break

            normal_parts.append(text[cursor:start])

            block_start = start + len(self.TOOL_CALL_START)
            if self.TOOL_CALL_END not in text[block_start:]:
                normal_parts.append(text[start:])
                break

            parsed = self._parse_tool_call_block(text, block_start, tools)
            if parsed is None:
                normal_parts.append(text[start:])
                break

            block_calls, cursor = parsed
            calls.extend(block_calls)

        return "".join(normal_parts), calls

    def _parse_tool_call_block(
        self, text: str, pos: int, tools: List[Tool]
    ) -> Optional[Tuple[List[ToolCallItem], int]]:
        results: List[ToolCallItem] = []
        while True:
            pos = self._skip_tag_spacing(text, pos)
            if text.startswith(self.TOOL_CALL_END, pos):
                return results, pos + len(self.TOOL_CALL_END)

            if not text.startswith(self.INVOKE_PREFIX, pos):
                invoke_start = text.find(self.INVOKE_PREFIX, pos)
                block_end = text.find(self.TOOL_CALL_END, pos)
                if block_end != -1 and (invoke_start == -1 or block_end < invoke_start):
                    return results, block_end + len(self.TOOL_CALL_END)
                if invoke_start == -1:
                    return None
                pos = invoke_start

            name_start = pos + len(self.INVOKE_PREFIX)
            name_end = text.find('">', name_start)
            if name_end == -1:
                return None

            func_name = text[name_start:name_end]
            body_start = name_end + len('">')
            params, pos = self._parse_container(
                text,
                body_start,
                self._get_function_parameters_schema(func_name, tools),
                close_tag="invoke",
            )
            action = {"name": func_name, "arguments": params}
            try:
                # With no tools declared the call is kept as sent; the history names it.
                parsed_calls = (
                    self.parse_base_json(action, tools)
                    if tools
                    else [
                        ToolCallItem(
                            tool_index=-1,
                            name=func_name,
                            parameters=json.dumps(params, ensure_ascii=False),
                        )
                    ]
                )
                for call in parsed_calls:
                    call.tool_index = len(results)
                    results.append(call)
            except Exception:
                logger.warning("invalid tool call for %s dropped", func_name)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        self._buffer = self._normalize_tag_spacing(self._buffer)
        normal_text = ""
        calls: List[ToolCallItem] = []

        while True:
            if not self._in_tool_call:
                start = self._buffer.find(self.TOOL_CALL_START)
                if start == -1:
                    flush_length = self._flushable_prefix_length(
                        self._buffer, self.TOOL_CALL_START
                    )
                    normal_text += self._buffer[:flush_length]
                    self._buffer = self._buffer[flush_length:]
                    break

                normal_text += self._buffer[:start]
                self._buffer = self._buffer[start + len(self.TOOL_CALL_START) :]
                self._in_tool_call = True
                self._current_function_name = None
                continue

            if self._current_function_name is None:
                if self._consume_tool_call_end():
                    continue
                if not self._consume_invoke_start(tools, calls):
                    break
                continue

            if self._current_param_name is None:
                if self._consume_invoke_end(calls):
                    continue
                if not self._consume_param_start(calls):
                    break
                continue

            if self._current_param_is_complex:
                if not self._consume_complex_param(calls):
                    break
            elif not self._consume_scalar_param(calls):
                break

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        # Outside a tool call the buffer only holds a possible marker prefix
        # (e.g. a trailing "]"); the stream is over, so release it as text.
        if self._in_tool_call or not self._buffer:
            return StreamingParseResult()
        normal_text, self._buffer = self._buffer, ""
        return StreamingParseResult(normal_text=normal_text)

    def _consume_tool_call_end(self) -> bool:
        start = self._buffer.find(self.TOOL_CALL_END)
        invoke_start = self._buffer.find(self.INVOKE_PREFIX)
        if start == -1 or (invoke_start != -1 and invoke_start < start):
            return False

        self._buffer = self._buffer[start + len(self.TOOL_CALL_END) :]
        self._in_tool_call = False
        return True

    def _consume_invoke_start(
        self, tools: List[Tool], calls: List[ToolCallItem]
    ) -> bool:
        start = self._buffer.find(self.INVOKE_PREFIX)
        if start == -1:
            return False

        name_start = start + len(self.INVOKE_PREFIX)
        name_end = self._buffer.find('">', name_start)
        if name_end == -1:
            return False

        function_name = self._buffer[name_start:name_end]
        self._buffer = self._buffer[name_end + len('">') :]
        self._current_function_name = function_name
        self._current_function_schema = self._get_function_parameters_schema(
            function_name, tools
        )
        self._is_first_param = True

        if self.current_tool_id == -1:
            self.current_tool_id = 0
        self._append_stream_call(calls, "", name=function_name)
        self._append_stream_call(calls, "{")
        return True

    def _consume_invoke_end(self, calls: List[ToolCallItem]) -> bool:
        start = self._buffer.find(self.INVOKE_SUFFIX)
        param_start = self._buffer.find(self.PARAM_START_PREFIX)
        if start == -1 or (param_start != -1 and param_start < start):
            return False

        self._buffer = self._buffer[start + len(self.INVOKE_SUFFIX) :]
        self._append_stream_call(calls, "}")
        self.current_tool_id += 1
        self._current_function_name = None
        self._current_function_schema = None
        return True

    def _consume_param_start(self, calls: List[ToolCallItem]) -> bool:
        start = self._buffer.find(self.PARAM_START_PREFIX)
        if start == -1:
            return False

        gt = self._buffer.find(">", start + len(self.PARAM_START_PREFIX))
        if gt == -1:
            return False

        tag = self._buffer[start + len(self.PARAM_START_PREFIX) : gt].strip()
        param_schema = self._get_child_schema(self._current_function_schema, tag)
        rest = self._buffer[gt + 1 :]
        if self._is_untyped_schema(param_schema):
            # The value's first tag decides container vs scalar; if it has not
            # arrived yet, wait instead of streaming nested markup as a string.
            head = rest.lstrip(self.TAG_SPACING_CHARS)
            if len(head) < len(self.PARAM_CLOSING_PREFIX) and (
                self.PARAM_START_PREFIX.startswith(head)
                or head == self.PARAM_START_PREFIX
            ):
                return False
            # Spacing before a nested tag is markup; a string value keeps it.
            if self._starts_with_opening_tag(head, 0):
                rest = head

        self._buffer = rest
        self._current_param_name = tag
        self._current_param_schema = param_schema
        self._current_param_buffer = ""
        self._current_param_is_complex = self._schema_has_type(
            self._current_param_schema, ("object", "array")
        ) or (
            not self._is_scalar_schema(self._current_param_schema)
            and self._starts_with_opening_tag(self._buffer, 0)
        )
        self._current_string_started = False

        prefix = "{}{}: ".format(
            "" if self._is_first_param else ", ",
            json.dumps(tag, ensure_ascii=False),
        )
        self._append_stream_call(calls, prefix)
        self._is_first_param = False
        return True

    def _consume_complex_param(self, calls: List[ToolCallItem]) -> bool:
        end_token = self._parameter_end_token(self._current_param_name)
        end = self._buffer.find(end_token)
        if end == -1:
            flush_length = self._flushable_prefix_length(self._buffer, end_token)
            self._current_param_buffer += self._buffer[:flush_length]
            self._buffer = self._buffer[flush_length:]
            return False

        self._current_param_buffer += self._buffer[:end]
        value = self._parse_parameter(
            self._current_param_buffer, self._current_param_schema
        )
        self._append_stream_call(calls, json.dumps(value, ensure_ascii=False))
        self._buffer = self._buffer[end + len(end_token) :]
        self._clear_current_param()
        return True

    def _consume_scalar_param(self, calls: List[ToolCallItem]) -> bool:
        end_token = self._parameter_end_token(self._current_param_name)
        end = self._buffer.find(end_token)
        if end == -1:
            flush_length = self._flushable_prefix_length(self._buffer, end_token)
            text = self._buffer[:flush_length]
            self._buffer = self._buffer[flush_length:]
            self._stream_scalar_text(text, calls)
            return False

        self._stream_scalar_text(self._buffer[:end], calls)
        if self._schema_has_type(self._current_param_schema, tuple(STRING_TYPES)):
            if not self._current_string_started:
                self._append_stream_call(calls, '"')
            self._append_stream_call(calls, '"')
        else:
            value = self._convert_leaf_value(
                self._current_param_buffer, self._current_param_schema
            )
            self._append_stream_call(calls, json.dumps(value, ensure_ascii=False))

        self._buffer = self._buffer[end + len(end_token) :]
        self._clear_current_param()
        return True

    def _stream_scalar_text(self, text: str, calls: List[ToolCallItem]) -> None:
        if not text:
            return

        if self._schema_has_type(self._current_param_schema, tuple(STRING_TYPES)):
            escaped = json.dumps(text, ensure_ascii=False)[1:-1]
            if self._current_string_started:
                self._append_stream_call(calls, escaped)
            else:
                self._append_stream_call(calls, '"' + escaped)
                self._current_string_started = True
        else:
            self._current_param_buffer += text

    def _clear_current_param(self) -> None:
        self._current_param_name = None
        self._current_param_schema = None
        self._current_param_buffer = ""
        self._current_param_is_complex = False
        self._current_string_started = False

    def _append_stream_call(
        self, calls: List[ToolCallItem], parameters: str, *, name: Optional[str] = None
    ) -> None:
        if (
            name is None
            and calls
            and calls[-1].tool_index == self.current_tool_id
            and calls[-1].name is None
        ):
            calls[-1].parameters += parameters
        else:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=name,
                    parameters=parameters,
                )
            )

    def _parameter_end_token(self, tag: Optional[str]) -> str:
        return MINIMAX_NS_TOKEN + f"</{tag}>"

    def _get_function_parameters_schema(
        self, function_name: str, tools: List[Tool]
    ) -> Optional[Dict[str, Any]]:
        for tool in tools:
            if tool.function.name == function_name:
                parameters = tool.function.parameters
                if isinstance(parameters, dict):
                    return parameters
                break
        return None

    def _get_child_schema(
        self, parent_schema: Any, child_tag: str, parent_value: Any = None
    ) -> Optional[Dict]:
        if not isinstance(parent_schema, dict):
            return None

        if self._schema_has_type(parent_schema, ("array",)) and child_tag == "item":
            return self._get_array_item_schema(parent_schema, parent_value)

        properties = get_schema_properties(parent_schema)
        if child_tag in properties:
            child_schema = properties[child_tag]
            return child_schema if isinstance(child_schema, dict) else None

        additional_properties = parent_schema.get("additionalProperties")
        if isinstance(additional_properties, dict):
            return additional_properties

        return None

    def _get_array_item_schema(
        self, array_schema: Dict[str, Any], array_value: Any
    ) -> Optional[Dict]:
        item_index = len(array_value) if isinstance(array_value, list) else 0

        prefix_items = array_schema.get("prefixItems")
        if isinstance(prefix_items, list) and item_index < len(prefix_items):
            item_schema = prefix_items[item_index]
            return item_schema if isinstance(item_schema, dict) else None

        additional_items = array_schema.get("additionalItems")
        if isinstance(additional_items, dict):
            return additional_items

        items = array_schema.get("items")
        if isinstance(items, dict):
            return items

        if isinstance(prefix_items, list) and prefix_items:
            item_schema = prefix_items[-1]
            return item_schema if isinstance(item_schema, dict) else None

        return None

    def _schema_types(self, schema: Any) -> List[str]:
        if not isinstance(schema, dict):
            return []

        schema_type = schema.get("type")
        if isinstance(schema_type, str):
            return [schema_type.lower()]
        if isinstance(schema_type, list):
            return [t.lower() for t in schema_type if isinstance(t, str)]
        return []

    def _schema_has_type(self, schema: Any, schema_types: Tuple[str, ...]) -> bool:
        return any(t in self._schema_types(schema) for t in schema_types)

    def _is_scalar_schema(self, schema: Any) -> bool:
        schema_types = set(self._schema_types(schema))
        return bool(schema_types & SCALAR_TYPES) and not schema_types & CONTAINER_TYPES

    def _new_container_for_schema(self, schema: Any) -> Any:
        if self._schema_has_type(schema, ("array",)):
            return []
        return {}

    def _convert_leaf_value(self, value: str, schema: Any) -> Any:
        if self._is_untyped_schema(schema):
            # Only the JSON literals are unambiguous without a schema; a numeric
            # leaf could equally be a string ("521"), so it stays verbatim.
            return UNTYPED_LITERALS.get(value.strip(), value)

        schema_types = set(self._schema_types(schema))
        null_permitted = "null" in schema_types

        # Return verbatim; streaming emits strings literally, so null-coercing
        # here would diverge the non-streaming path from streaming.
        if schema_types & STRING_TYPES and not null_permitted:
            return value

        if null_permitted:
            if value in NULL_STRINGS:
                return None
            if value == "":
                return None

        lower_value = value.lower().strip()

        if schema_types & INTEGER_TYPES:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass

        if schema_types & NUMBER_TYPES:
            try:
                parsed = float(value)
                return parsed if parsed != int(parsed) else int(parsed)
            except (TypeError, ValueError):
                pass

        if schema_types & BOOLEAN_TYPES:
            if lower_value in ("true", "1", "yes", "on"):
                return True
            if lower_value in ("false", "0", "no", "off"):
                return False

        return value

    def _assign_child(
        self, parent_value: Any, child_tag: str, child_value: Any
    ) -> None:
        if isinstance(parent_value, list):
            parent_value.append(child_value)
            return

        if child_tag in parent_value:
            existing_value = parent_value[child_tag]
            if isinstance(existing_value, list):
                existing_value.append(child_value)
            else:
                parent_value[child_tag] = [existing_value, child_value]
            return

        parent_value[child_tag] = child_value

    def _parse_parameter(self, body: str, parameters_schema: Optional[Dict]) -> Any:
        value, _ = self._parse_container(body, 0, parameters_schema, close_tag=None)
        return value

    def _parse_container(
        self,
        text: str,
        pos: int,
        parameters_schema: Optional[Dict],
        close_tag: Optional[str],
    ) -> Tuple[Any, int]:
        first_pos = self._skip_tag_spacing(text, pos)
        if self._schema_has_type(parameters_schema, ("array",)) and (
            self._starts_with_item_at(text, first_pos)
            or (
                not self._schema_has_type(parameters_schema, ("object",))
                and not self._starts_with_opening_tag(text, first_pos)
            )
        ):
            root: Any = []
        else:
            root = {}

        frame: Dict[str, Any] = {
            "value": root,
            "inferred_list": False,
        }
        untyped_parent = self._is_untyped_schema(parameters_schema)
        pos = first_pos

        while True:
            pos = self._skip_tag_spacing(text, pos)
            if pos >= len(text):
                if close_tag is None:
                    return frame["value"], pos
                raise ValueError(f"unclosed tag: {close_tag}")

            if text.startswith(self.PARAM_CLOSING_PREFIX, pos):
                gt = text.find(">", pos + len(self.PARAM_CLOSING_PREFIX))
                if gt == -1:
                    raise ValueError("unclosed closing tag")
                tag = text[pos + len(self.PARAM_CLOSING_PREFIX) : gt].strip()
                if close_tag is None:
                    raise ValueError(f"unexpected closing tag: {tag}")
                if tag != close_tag:
                    raise ValueError(
                        f"mismatched closing tag: expected {close_tag}, got {tag}"
                    )
                return frame["value"], gt + 1

            if text.startswith(self.PARAM_START_PREFIX, pos):
                gt = text.find(">", pos + len(self.PARAM_START_PREFIX))
                if gt == -1:
                    raise ValueError("unclosed opening tag")
                tag = text[pos + len(self.PARAM_START_PREFIX) : gt].strip()
                value_pos = gt + 1
                if untyped_parent:
                    self._infer_untyped_container(frame, tag)
                child_schema = self._get_child_schema(
                    parameters_schema, tag, frame["value"]
                )
                child_value, pos = self._parse_element_value(
                    text, value_pos, tag, child_schema
                )
                self._assign_child(frame["value"], tag, child_value)
                continue

            raise ValueError(f"unexpected content inside tag: {close_tag or 'root'}")

    def _parse_element_value(
        self, text: str, pos: int, tag: str, child_schema: Any
    ) -> Tuple[Any, int]:
        end_token = self._parameter_end_token(tag)
        if self._is_scalar_schema(child_schema):
            end = text.find(end_token, pos)
            if end == -1:
                raise ValueError(f"unclosed tag: {tag}")
            raw_value = text[pos:end]
            return self._convert_leaf_value(raw_value, child_schema), end + len(
                end_token
            )

        is_container_schema = self._schema_has_type(child_schema, ("object", "array"))
        has_scalar_schema = self._schema_has_type(child_schema, tuple(SCALAR_TYPES))
        if is_container_schema and not has_scalar_schema:
            return self._parse_container(text, pos, child_schema, close_tag=tag)

        peek = self._skip_tag_spacing(text, pos)
        if self._starts_with_opening_tag(text, peek):
            return self._parse_container(text, peek, child_schema, close_tag=tag)

        if is_container_schema and text.startswith(end_token, peek):
            if "null" in self._schema_types(child_schema):
                return self._convert_leaf_value(
                    text[pos:peek], child_schema
                ), peek + len(end_token)
            return self._new_container_for_schema(child_schema), peek + len(end_token)

        end = text.find(end_token, pos)
        if end == -1:
            raise ValueError(f"unclosed tag: {tag}")
        raw_value = text[pos:end]
        return self._convert_leaf_value(raw_value, child_schema), end + len(end_token)

    def _skip_tag_spacing(self, text: str, pos: int) -> int:
        while pos < len(text) and text[pos] in self.TAG_SPACING_CHARS:
            pos += 1
        return pos

    def _starts_with_opening_tag(self, text: str, pos: int) -> bool:
        return text.startswith(self.PARAM_START_PREFIX, pos) and not text.startswith(
            self.PARAM_CLOSING_PREFIX, pos
        )

    def _starts_with_item_at(self, text: str, pos: int) -> bool:
        pos = self._skip_tag_spacing(text, pos)
        if not self._starts_with_opening_tag(text, pos):
            return False
        gt = text.find(">", pos + len(self.PARAM_START_PREFIX))
        if gt == -1:
            return False
        return text[pos + len(self.PARAM_START_PREFIX) : gt].strip() == "item"

    def _is_untyped_schema(self, schema: Any) -> bool:
        # No schema to resolve XML children against, e.g. the members of a
        # bare {"type": "object"} parameter.
        if not isinstance(schema, dict):
            return True
        return not self._schema_types(schema) and not any(
            key in schema for key in ("properties", "items", "prefixItems")
        )

    def _infer_untyped_container(self, frame: Dict[str, Any], child_tag: str) -> None:
        # The chat template renders array elements as <item>: a leading <item>
        # implies an array; a later named sibling folds items back under "item".
        value = frame["value"]
        if child_tag == "item":
            if isinstance(value, dict) and not value:
                frame["value"] = []
                frame["inferred_list"] = True
        elif frame["inferred_list"]:
            frame["value"] = {"item": value[0] if len(value) == 1 else value}
            frame["inferred_list"] = False
