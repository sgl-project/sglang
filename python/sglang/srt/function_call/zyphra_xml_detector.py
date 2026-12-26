import json
import logging
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, List, Optional

from jsonschema import Draft202012Validator, ValidationError, validators
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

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
    # Check divisibility without constructing a potentially huge 10**exponent.
    shift = e_a - e_b
    if shift >= 0:
        return (m_a * pow(10, shift, m_b)) % m_b == 0
    quotient, remainder = divmod(m_a, m_b)
    if remainder:
        return False
    return (
        str(quotient).endswith("0" * -shift)
        if -shift < quotient.bit_length()
        else False
    )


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


def _resolve_local_ref(schema: Any, root_schema: Optional[dict]) -> Any:
    """Resolve local types for coercion. Validate against the original schema."""
    if not isinstance(schema, dict) or "$ref" not in schema or not root_schema:
        return schema
    resolver = Registry().resolver_with_root(DRAFT202012.create_resource(root_schema))
    seen = set()
    while isinstance(ref := schema.get("$ref"), str) and ref.startswith("#"):
        if ref in seen:
            break
        seen.add(ref)
        try:
            target = resolver.lookup(ref).contents
        except (Unresolvable, ValueError):
            break
        if not isinstance(target, dict):
            break
        schema = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
    return schema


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
        self._stream_scan_state: Optional[tuple[int, bool]] = None
        self._stream_tool_index: int = 0

    def _scan_for_tag_outside_parameter(
        self,
        text: str,
        tag: str,
        cursor: int,
        in_parameter: bool = False,
    ) -> tuple[int, tuple[int, bool]]:
        """Find ``tag`` outside ``<parameter=key>...</parameter>``, returning ``(match_pos, resume_state)``."""
        param_prefix = self.parameter_prefix
        param_end = self.parameter_end_token
        outside_overlap = max(len(param_prefix), len(tag)) - 1
        inside_overlap = len(param_end) - 1

        while cursor < len(text):
            if in_parameter:
                close_param = text.find(param_end, cursor)
                if close_param < 0:
                    safe_cursor = max(cursor, len(text) - inside_overlap)
                    return -1, (safe_cursor, True)
                cursor = close_param + len(param_end)
                in_parameter = False
            else:
                param_idx = text.find(param_prefix, cursor)
                end_idx = text.find(tag, cursor)
                if end_idx >= 0 and (param_idx < 0 or end_idx < param_idx):
                    return end_idx, (end_idx, False)
                if param_idx < 0:
                    safe_cursor = max(cursor, len(text) - outside_overlap)
                    return -1, (safe_cursor, False)
                key_start = param_idx + len(param_prefix)
                gt_idx = text.find(">", key_start)
                if gt_idx < 0:
                    if "<" in text[key_start:]:
                        cursor = key_start
                        continue
                    return -1, (param_idx, False)
                key = text[key_start:gt_idx]
                if not key.strip() or "<" in key:
                    cursor = key_start
                    continue
                cursor = gt_idx + 1
                in_parameter = True

        return -1, (cursor, in_parameter)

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

    def _parse_block(
        self, body: str, tools: List[Tool], next_index: int
    ) -> Optional[List[ToolCallItem]]:
        """Return None for malformed XML. Never execute part of a broken block."""
        calls = []
        pos = 0
        while pos < len(body):
            start = body.find(self.tool_call_prefix, pos)
            if start < 0:
                if body[pos:].strip():
                    return None
                break
            if body[pos:start].strip():
                return None
            start += len(self.tool_call_prefix)
            name_end = body.find(">", start)
            if name_end < 0:
                return None
            name = body[start:name_end]
            if not name.strip() or "<" in name:
                return None
            params_start = name_end + 1
            close, _ = self._scan_for_tag_outside_parameter(
                body, self.function_end_token, params_start
            )
            if close < 0:
                return None
            params = body[params_start:close]
            pos = close + len(self.function_end_token)
            strict = _is_param_strict(_find_tool(name, tools))
            config, schema = self._get_arguments_config(name, tools)
            values = {}
            cursor = 0
            while cursor < len(params):
                start = params.find(self.parameter_prefix, cursor)
                if start < 0:
                    if params[cursor:].strip():
                        return None
                    break
                if params[cursor:start].strip():
                    return None
                start += len(self.parameter_prefix)
                end = params.find(self.parameter_end_token, start)
                if end < 0:
                    return None
                key, sep, value = params[start:end].partition(">")
                if not sep or not key.strip() or "<" in key or key in values:
                    return None
                if self.parameter_prefix in value or self.tool_call_prefix in value:
                    return None
                cursor = end + len(self.parameter_end_token)
                values[key] = self._convert_param_value_for_block(
                    value.removeprefix("\n").removesuffix("\n"),
                    key,
                    config,
                    name,
                    schema,
                    strict_mode=strict,
                )

            try:
                encoded = _dumps_json_exact(values, allow_nan=False)
            except ValueError:
                return None
            call = ToolCallItem(
                tool_index=next_index + len(calls), name=name, parameters=encoded
            )
            if _validate_tool_call(call, tools):
                calls.append(call)
            else:
                logger.warning("Dropping undeclared or invalid tool call: %s", name)
        return calls if pos else None

    def _find_fallback_end(self, text: str, content: int, limit: int) -> int:
        """Return the earliest ``</zyphra_tool_call>`` not inside a valid closed ``<parameter=...>``."""
        end_tag = self.tool_call_end_token
        param_prefix = self.parameter_prefix
        param_end = self.parameter_end_token
        cursor = content
        while cursor < limit:
            end_idx = text.find(end_tag, cursor, limit)
            param_idx = text.find(param_prefix, cursor, limit)
            if end_idx < 0:
                return -1
            if param_idx < 0 or end_idx < param_idx:
                return end_idx
            key_start = param_idx + len(param_prefix)
            gt_idx = text.find(">", key_start, limit)
            if gt_idx < 0:
                return end_idx
            key = text[key_start:gt_idx]
            if not key.strip() or "<" in key:
                cursor = key_start
                continue
            val_start = gt_idx + 1
            close_param = text.find(param_end, val_start, limit)
            if close_param < 0:
                return text.find(end_tag, val_start, limit)
            value = text[val_start:close_param]
            if param_prefix in value or self.tool_call_prefix in value:
                return text.find(end_tag, val_start, limit)
            cursor = close_param + len(param_end)
        return -1

    def _parse(
        self, text: str, tools: List[Tool], *, streaming: bool, next_index: int
    ) -> StreamingParseResult:
        start_tag = self.tool_call_start_token
        end_tag = self.tool_call_end_token
        normal, calls = [], []
        pos = 0
        while pos < len(text):
            start = text.find(start_tag, pos)
            if start < 0:
                hold = (
                    _trailing_tag_prefix_len(text[pos:], start_tag) if streaming else 0
                )
                pos_end = len(text) - hold
                normal.append(text[pos:pos_end])
                pos = pos_end
                break
            normal.append(text[pos:start])
            pos = start
            content = start + len(start_tag)
            # Resume the end-tag scan incrementally even if a delimiter crosses chunks.
            search = content
            in_param = False
            if streaming and self._stream_scan_state is not None:
                saved_offset, saved_in_param = self._stream_scan_state
                self._stream_scan_state = None
                resumed = start + saved_offset
                if resumed >= content:
                    search = resumed
                    in_param = saved_in_param
            end, (next_cursor, next_in_param) = self._scan_for_tag_outside_parameter(
                text, end_tag, search, in_param
            )
            if end < 0:
                if streaming and len(text) - start <= _MAX_UNCLOSED_TOOL_CALL_CHARS:
                    self._stream_scan_state = (next_cursor - start, next_in_param)
                else:
                    fallback_end = self._find_fallback_end(text, content, len(text))
                    if fallback_end >= 0:
                        pos = fallback_end + len(end_tag)
                        normal.append(text[start:pos])
                        continue
                    normal.append(text[start:])
                    pos = len(text)
                break
            pos = end + len(end_tag)
            parsed = self._parse_block(
                text[content:end], tools, next_index + len(calls)
            )
            if parsed is None:
                fallback_end = self._find_fallback_end(text, content, end)
                if 0 <= fallback_end < end:
                    pos = fallback_end + len(end_tag)
                normal.append(text[start:pos])
            else:
                calls.extend(parsed)
                if streaming and calls:
                    # The next segment must follow the call in generation order.
                    break
        if streaming:
            self._buffer = text[pos:]
            self._stream_tool_index += len(calls)
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        return self._parse(text, tools, streaming=False, next_index=0)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        return self._parse(
            self._buffer + new_text,
            tools,
            streaming=True,
            next_index=self._stream_tool_index,
        )

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        rem, self._buffer = self._buffer, ""
        self._stream_scan_state = None
        result = self._parse(
            rem, tools, streaming=False, next_index=self._stream_tool_index
        )
        self._stream_tool_index += len(result.calls)
        return result

    def supports_structural_tag(self) -> bool:
        return False

    def get_structural_tag_name(self) -> Optional[str]:
        return None
