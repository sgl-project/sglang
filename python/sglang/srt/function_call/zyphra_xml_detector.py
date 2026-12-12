import json
import logging
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, List, Optional

from jsonschema import Draft202012Validator, ValidationError, validators
from referencing import Registry

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.core_types import StreamingParseResult, ToolCallItem
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector

logger = logging.getLogger(__name__)

_MAX_UNCLOSED_TOOL_CALL_CHARS = 1 << 20
_INT_TEXT_RE = re.compile(r"^[+-]?\d+$")
_DECIMAL_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_STRING_PARAM_TYPES = frozenset({"string", "str", "text", "varchar", "char", "enum"})


def _is_json_number(_checker: Any, instance: Any) -> bool:
    if isinstance(instance, bool):
        return False
    if isinstance(instance, int):
        return True
    if isinstance(instance, float):
        return math.isfinite(instance)
    if isinstance(instance, Decimal):
        return instance.is_finite()
    return False


def _decimal_is_integer(value: Decimal) -> bool:
    if not value.is_finite():
        return False
    tup = value.as_tuple()
    exp = tup.exponent
    if exp >= 0:
        return True
    frac_len = -exp
    digits = tup.digits
    if frac_len > len(digits):
        return all(d == 0 for d in digits)
    return all(d == 0 for d in digits[-frac_len:])


def _is_json_integer(_checker: Any, instance: Any) -> bool:
    if isinstance(instance, bool):
        return False
    if isinstance(instance, int):
        return True
    if isinstance(instance, float):
        return math.isfinite(instance) and instance.is_integer()
    if isinstance(instance, Decimal):
        return _decimal_is_integer(instance)
    return False


def _decimal_to_mantissa_exp(val: Any) -> Optional[tuple[int, int]]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return abs(val), 0
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        val = Decimal(str(val))
    if not isinstance(val, Decimal) or not val.is_finite():
        return None
    tup = val.as_tuple()
    mantissa = int("".join(str(d) for d in tup.digits)) if tup.digits else 0
    return mantissa, int(tup.exponent)


def _is_exact_decimal_multiple(instance: Any, divisor: Any) -> bool:
    a = _decimal_to_mantissa_exp(instance)
    b = _decimal_to_mantissa_exp(divisor)
    if a is None or b is None:
        return False
    m_a, e_a = a
    m_b, e_b = b
    if m_b == 0:
        return False
    if m_a == 0:
        return True
    g = math.gcd(m_a, m_b)
    p = m_a // g
    q = m_b // g
    q2 = 0
    while q % 2 == 0:
        q //= 2
        q2 += 1
    q5 = 0
    while q % 5 == 0:
        q //= 5
        q5 += 1
    if q != 1:
        return False
    p2 = 0
    while p % 2 == 0:
        p //= 2
        p2 += 1
    p5 = 0
    while p % 5 == 0:
        p //= 5
        p5 += 1
    k = e_a - e_b
    return (p2 - q2 + k) >= 0 and (p5 - q5 + k) >= 0


def _validate_multiple_of(validator: Any, dB: Any, instance: Any, schema: Any):
    if not validator.is_type(instance, "number"):
        return
    if not _is_exact_decimal_multiple(instance, dB):
        yield ValidationError(f"{instance!r} is not a multiple of {dB!r}")


_STRICT_VALIDATOR_CLS = validators.extend(
    Draft202012Validator,
    validators={"multipleOf": _validate_multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "number", _is_json_number
    ).redefine("integer", _is_json_integer),
)


_SCHEMA_MAP_KEYWORDS = frozenset(
    {"$defs", "definitions", "properties", "patternProperties", "dependentSchemas"}
)


def _collect_local_anchors(root_schema: dict) -> dict[str, dict]:
    anchors: dict[str, dict] = {}
    stack: list[tuple[Any, bool]] = [(root_schema, True)]
    while stack:
        node, is_root = stack.pop()
        if isinstance(node, dict):
            if not is_root:
                sub_id = node.get("$id")
                if isinstance(sub_id, str) and not sub_id.startswith("#"):
                    continue
            anchor = node.get("$anchor")
            if isinstance(anchor, str) and anchor and anchor not in anchors:
                anchors[anchor] = node
            sub_id = node.get("$id")
            if isinstance(sub_id, str) and sub_id.startswith("#") and len(sub_id) > 1:
                anchors.setdefault(sub_id[1:], node)
            for key, val in node.items():
                if key in ("const", "enum", "default", "examples"):
                    continue
                if key in _SCHEMA_MAP_KEYWORDS and isinstance(val, dict):
                    for sub_schema in val.values():
                        if isinstance(sub_schema, dict):
                            stack.append((sub_schema, False))
                elif isinstance(val, (dict, list)):
                    stack.append((val, False))
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, False))
    return anchors


def _resolve_local_ref(schema: Any, root_schema: Optional[dict]) -> Any:
    if not isinstance(schema, dict) or not isinstance(root_schema, dict):
        return schema
    seen: set[str] = set()
    anchors: Optional[dict[str, dict]] = None
    current = schema
    while isinstance(current, dict) and isinstance(current.get("$ref"), str):
        ref = current["$ref"]
        if not ref.startswith("#") or ref in seen:
            break
        seen.add(ref)
        if ref == "#":
            target: Any = root_schema
        elif ref.startswith("#/"):
            target = root_schema
            for raw_part in ref[2:].split("/"):
                part = raw_part.replace("~1", "/").replace("~0", "~")
                if isinstance(target, dict) and part in target:
                    target = target[part]
                elif isinstance(target, list) and part.isdigit():
                    idx = int(part)
                    if 0 <= idx < len(target):
                        target = target[idx]
                    else:
                        target = None
                        break
                else:
                    target = None
                    break
        else:
            if anchors is None:
                anchors = _collect_local_anchors(root_schema)
            target = anchors.get(ref[1:])
        if not isinstance(target, dict):
            break
        siblings = {k: v for k, v in current.items() if k != "$ref"}
        current = {**target, **siblings}
    return current


def _convert_schema_floats(obj: Any) -> Any:
    if isinstance(obj, float) and math.isfinite(obj):
        return Decimal(str(obj))
    if isinstance(obj, dict):
        return {k: _convert_schema_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_schema_floats(v) for v in obj]
    return obj


def _dumps_json_exact(obj: Any, *, allow_nan: bool) -> str:
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            if not allow_nan:
                raise ValueError("Non-finite Decimal value is not valid JSON")
            return json.dumps(float(obj), allow_nan=True)
        return str(obj)
    if isinstance(obj, dict):
        items = [
            f"{json.dumps(str(k), ensure_ascii=False)}: "
            f"{_dumps_json_exact(v, allow_nan=allow_nan)}"
            for k, v in obj.items()
        ]
        return "{" + ", ".join(items) + "}"
    if isinstance(obj, (list, tuple)):
        return (
            "["
            + ", ".join(_dumps_json_exact(v, allow_nan=allow_nan) for v in obj)
            + "]"
        )
    return json.dumps(obj, ensure_ascii=False, allow_nan=allow_nan)


def _schema_allows_null(
    schema: Any,
    root_schema: Optional[dict] = None,
) -> bool:
    if schema is None or schema is True:
        return True
    if schema is False or not isinstance(schema, dict):
        return False
    if schema.get("nullable") is True:
        return True
    try:
        base = root_schema if isinstance(root_schema, dict) else schema
        return (
            Draft202012Validator(base, registry=Registry())
            .evolve(schema=schema)
            .is_valid(None)
        )
    except Exception:
        return False


def _find_tool(name: Optional[str], tools: Optional[List[Tool]]) -> Optional[Tool]:
    if not tools or not name:
        return None
    for tool in tools:
        fn = tool.function
        if tool.type == "function" and fn is not None and fn.name == name:
            return tool
    return None


def _is_param_strict(tool: Optional[Tool]) -> bool:
    if envs.SGLANG_TOOL_STRICT_LEVEL.get() >= ToolStrictLevel.PARAMETER:
        return True
    if tool is None or tool.function is None:
        return False
    return bool(tool.function.strict)


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {constant!r} is disallowed")


def _validate_tool_call(call: ToolCallItem, tools: Optional[List[Tool]]) -> bool:
    if not tools:
        return True
    matched_tool = _find_tool(call.name, tools)
    if matched_tool is None:
        return bool(envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get())
    if not _is_param_strict(matched_tool):
        return True
    schema = (
        matched_tool.function.parameters if matched_tool.function is not None else None
    )
    if not isinstance(schema, dict):
        return True
    try:
        parsed = json.loads(
            call.parameters,
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
        )
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    try:
        return _STRICT_VALIDATOR_CLS(
            _convert_schema_floats(schema), registry=Registry()
        ).is_valid(parsed)
    except Exception:
        return False


def _trailing_tag_prefix_len(text: str, tag: str) -> int:
    max_len = min(len(text), len(tag) - 1)
    for length in range(max_len, 0, -1):
        if text.endswith(tag[:length]):
            return length
    return 0


class ZyphraXmlDetector(Qwen3CoderDetector):
    """Tool-call detector for Zyphra Zaya XML tool blocks.

    Uses linear ``str.find`` extraction over ``<zyphra_tool_call>`` blocks with
    ``<function=...>`` and ``<parameter=...>`` bodies and Draft 2020-12 strict
    JSON schema validation.
    """

    def __init__(self):
        super().__init__()
        self.tool_call_start_token: str = "<zyphra_tool_call>"
        self.tool_call_end_token: str = "</zyphra_tool_call>"
        self._stream_scan_pos: int = 0
        self._stream_tool_index: int = 0

    def _convert_param_value_for_block(
        self,
        param_value: str,
        param_name: str,
        param_config: dict,
        func_name: str,
        parameters: Optional[dict],
        *,
        strict_mode: bool,
    ) -> Any:
        if param_name in param_config:
            param_schema = param_config[param_name]
            resolved_schema = _resolve_local_ref(param_schema, parameters)
            param_type = self._get_param_type(resolved_schema)
            if param_value.lower() == "null":
                if _schema_allows_null(param_schema, parameters):
                    return None
                if param_type in _STRING_PARAM_TYPES:
                    return param_value
                return param_value if strict_mode else None
            if strict_mode and param_type in ("boolean", "bool", "binary"):
                low = param_value.lower()
                if low == "true":
                    return True
                if low == "false":
                    return False
                return param_value
            if param_type.startswith(("int", "uint", "long", "short", "unsigned")):
                stripped = param_value.strip()
                if _INT_TEXT_RE.match(stripped):
                    try:
                        return int(stripped)
                    except ValueError:
                        return param_value
                if _DECIMAL_NUM_RE.match(stripped):
                    try:
                        dec = Decimal(stripped)
                    except InvalidOperation:
                        return param_value
                    if _decimal_is_integer(dec):
                        if dec == 0:
                            return 0
                        if abs(dec.adjusted()) <= 1000:
                            return int(dec)
                        return dec
                return param_value
            if param_type.startswith("num") or param_type.startswith("float"):
                stripped = param_value.strip()
                if _INT_TEXT_RE.match(stripped):
                    try:
                        return int(stripped)
                    except ValueError:
                        return param_value
                if _DECIMAL_NUM_RE.match(stripped):
                    try:
                        dec = Decimal(stripped)
                    except InvalidOperation:
                        return param_value
                    if dec.is_finite():
                        return dec
                try:
                    val = float(stripped)
                except Exception:
                    return param_value
                if not math.isfinite(val):
                    return param_value
                return val
            if strict_mode and (
                param_type in ("object", "array", "arr")
                or param_type.startswith(("dict", "list"))
            ):
                try:
                    return json.loads(
                        param_value,
                        parse_float=Decimal,
                        parse_constant=_reject_json_constant,
                    )
                except Exception:
                    return param_value
            if resolved_schema is not param_schema:
                param_config = {**param_config, param_name: resolved_schema}
        elif param_value.lower() == "null":
            return None
        return self._convert_param_value(
            param_value, param_name, param_config, func_name, parameters
        )

    def _parse_block_content(
        self, block_content: str, tools: List[Tool]
    ) -> tuple[bool, List[ToolCallItem]]:
        # Parse all <function=...> entries inside one tool-call block in O(N).
        pos = 0
        found_function = False
        parsed_calls: List[ToolCallItem] = []
        fn_prefix = self.tool_call_prefix
        fn_end = self.function_end_token
        p_prefix = self.parameter_prefix
        p_end = self.parameter_end_token

        while True:
            fn_start = block_content.find(fn_prefix, pos)
            if fn_start == -1:
                break
            body_start = fn_start + len(fn_prefix)
            fn_close = block_content.find(fn_end, body_start)
            if fn_close == -1:
                func_body = block_content[body_start:]
                pos = len(block_content)
            else:
                func_body = block_content[body_start:fn_close]
                pos = fn_close + len(fn_end)

            name_end = func_body.find(">")
            if name_end == -1:
                continue
            found_function = True
            func_name = func_body[:name_end]
            params_str = func_body[name_end + 1 :]
            matched_tool = _find_tool(func_name, tools)
            strict_mode = _is_param_strict(matched_tool)
            param_config, parameters = self._get_arguments_config(func_name, tools)
            parsed_params: dict[str, Any] = {}

            p_pos = 0
            while True:
                p_start = params_str.find(p_prefix, p_pos)
                if p_start == -1:
                    break
                p_body_start = p_start + len(p_prefix)
                p_name_end = params_str.find(">", p_body_start)
                if p_name_end == -1:
                    break
                p_name = params_str[p_body_start:p_name_end]
                val_start = p_name_end + 1
                c_end = params_str.find(p_end, val_start)
                c_next = params_str.find(p_prefix, val_start)
                if c_end != -1 and (c_next == -1 or c_end < c_next):
                    p_val = params_str[val_start:c_end]
                    p_pos = c_end + len(p_end)
                elif c_next != -1:
                    p_val = params_str[val_start:c_next]
                    p_pos = c_next
                else:
                    p_val = params_str[val_start:]
                    p_pos = len(params_str)

                if p_val.startswith("\n"):
                    p_val = p_val[1:]
                if p_val.endswith("\n"):
                    p_val = p_val[:-1]

                parsed_params[p_name] = self._convert_param_value_for_block(
                    p_val,
                    p_name,
                    param_config,
                    func_name,
                    parameters,
                    strict_mode=strict_mode,
                )

            try:
                encoded = _dumps_json_exact(
                    parsed_params,
                    allow_nan=False,
                )
            except ValueError:
                continue

            parsed_calls.append(
                ToolCallItem(
                    tool_index=len(parsed_calls),
                    name=func_name,
                    parameters=encoded,
                )
            )
        return found_function, parsed_calls

    def _emit_block(
        self,
        raw_block: str,
        block_content: str,
        tools: List[Tool],
        normal_chunks: List[str],
        out_calls: List[ToolCallItem],
        *,
        next_index: int,
    ) -> int:
        found_fn, parsed_calls = self._parse_block_content(block_content, tools)
        if not found_fn:
            normal_chunks.append(raw_block)
            return next_index

        for call in parsed_calls:
            if _validate_tool_call(call, tools):
                out_calls.append(
                    ToolCallItem(
                        tool_index=next_index,
                        name=call.name,
                        parameters=call.parameters,
                    )
                )
                next_index += 1
            else:
                logger.warning(
                    "Dropping tool call '%s' that is undeclared or violates its parameter schema.",
                    call.name,
                )
        return next_index

    def _parse_complete_text(
        self, text: str, tools: List[Tool], *, next_index: int = 0
    ) -> tuple[StreamingParseResult, int]:
        start_tag = self.tool_call_start_token
        end_tag = self.tool_call_end_token
        if start_tag not in text:
            return StreamingParseResult(normal_text=text, calls=[]), next_index

        normal_chunks: List[str] = []
        valid_calls: List[ToolCallItem] = []
        pos = 0
        n = len(text)

        while pos < n:
            start_idx = text.find(start_tag, pos)
            if start_idx == -1:
                normal_chunks.append(text[pos:])
                break
            if start_idx > pos:
                normal_chunks.append(text[pos:start_idx])

            content_start = start_idx + len(start_tag)
            end_idx = text.find(end_tag, content_start)
            if end_idx == -1:
                raw_block = text[start_idx:]
                block_content = text[content_start:]
                next_index = self._emit_block(
                    raw_block,
                    block_content,
                    tools,
                    normal_chunks,
                    valid_calls,
                    next_index=next_index,
                )
                break

            block_end = end_idx + len(end_tag)
            raw_block = text[start_idx:block_end]
            block_content = text[content_start:end_idx]
            next_index = self._emit_block(
                raw_block,
                block_content,
                tools,
                normal_chunks,
                valid_calls,
                next_index=next_index,
            )
            pos = block_end

        return (
            StreamingParseResult(
                normal_text="".join(normal_chunks),
                calls=valid_calls,
            ),
            next_index,
        )

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        result, _ = self._parse_complete_text(text, tools, next_index=0)
        return result

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        normal_chunks: List[str] = []
        emitted_calls: List[ToolCallItem] = []
        start_tag = self.tool_call_start_token
        end_tag = self.tool_call_end_token

        while self._buffer:
            if emitted_calls:
                # Yield after emitting a tool call so trailing text opens a new
                # segment in generation order under parse_streaming_segments.
                break
            if not self._buffer.startswith(start_tag):
                start_idx = self._buffer.find(start_tag)
                if start_idx == -1:
                    hold = _trailing_tag_prefix_len(self._buffer, start_tag)
                    emit_end = len(self._buffer) - hold
                    if emit_end > 0:
                        normal_chunks.append(self._buffer[:emit_end])
                        self._buffer = self._buffer[emit_end:]
                    self._stream_scan_pos = 0
                    break
                normal_chunks.append(self._buffer[:start_idx])
                self._buffer = self._buffer[start_idx:]
                self._stream_scan_pos = len(start_tag)

            # Advance scan cursor incrementally so unclosed blocks stay O(N) total.
            search_from = max(len(start_tag), self._stream_scan_pos - len(end_tag) + 1)
            end_idx = self._buffer.find(end_tag, search_from)
            if end_idx == -1:
                if len(self._buffer) > _MAX_UNCLOSED_TOOL_CALL_CHARS:
                    logger.warning(
                        "Flushing unclosed zyphra_tool_call buffer exceeding %d chars.",
                        _MAX_UNCLOSED_TOOL_CALL_CHARS,
                    )
                    normal_chunks.append(self._buffer)
                    self._buffer = ""
                    self._stream_scan_pos = 0
                    break
                self._stream_scan_pos = len(self._buffer)
                break

            block_end = end_idx + len(end_tag)
            raw_block = self._buffer[:block_end]
            block_content = self._buffer[len(start_tag) : end_idx]
            self._buffer = self._buffer[block_end:]
            self._stream_scan_pos = 0
            self._stream_tool_index = self._emit_block(
                raw_block,
                block_content,
                tools,
                normal_chunks,
                emitted_calls,
                next_index=self._stream_tool_index,
            )

        return StreamingParseResult(
            normal_text="".join(normal_chunks),
            calls=emitted_calls,
        )

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush trailing tag prefixes or truncated tool calls at stream end."""
        rem = self._buffer
        self._buffer = ""
        self._stream_scan_pos = 0
        if not rem:
            return StreamingParseResult()
        result, self._stream_tool_index = self._parse_complete_text(
            rem, tools, next_index=self._stream_tool_index
        )
        return result

    def supports_structural_tag(self) -> bool:
        return False

    def get_structural_tag_name(self) -> Optional[str]:
        return None
