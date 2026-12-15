import json
import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from pydantic import BaseModel, Field


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {constant}")


def loads_strict_json(raw: str) -> Any:
    """``json.loads`` rejecting NaN, Infinity, -Infinity, and overflowing floats."""
    return json.loads(
        raw,
        parse_float=_parse_finite_float,
        parse_constant=_reject_json_constant,
    )


def is_truncated_json_object(
    raw: Optional[str], exc: Optional[BaseException] = None
) -> bool:
    if not isinstance(raw, str):
        return False
    if exc is None:
        try:
            loads_strict_json(raw)
            return False
        except Exception as err:
            exc = err
    if not isinstance(exc, json.JSONDecodeError) or not raw.lstrip().startswith("{"):
        return False
    if exc.pos >= len(raw) or exc.msg.startswith("Unterminated string"):
        return True
    tail = raw[exc.pos :]
    hex_chars = "0123456789abcdefABCDEF"
    if "\\uXXXX" in exc.msg and tail[:1] == "u" and len(tail) <= 5:
        return all(c in hex_chars for c in tail[1:])
    if tail == "-" or any(s.startswith(tail) for s in ("true", "false", "null")):
        return True
    return (
        exc.pos > 0
        and raw[exc.pos - 1].isdigit()
        and tail in {".", "e", "E", "e+", "e-", "E+", "E-"}
    )


class ToolCallParseError(ValueError):
    """Model output that opens a tool call and cannot be parsed into one.

    ``error_type`` is the error type the client receives: ``incomplete_tool_call``
    for a call the output ends inside, ``malformed_tool_call`` for a closed call
    whose body is not valid.
    """

    def __init__(self, message: str, *, error_type: str):
        super().__init__(message)
        self.error_type = error_type


class ToolCallItem(BaseModel):
    """Simple encapsulation of the parsed ToolCall result for easier usage in streaming contexts."""

    tool_index: int
    name: Optional[str] = None
    parameters: str  # JSON string
    source_text: Optional[str] = Field(default=None, exclude=True)


class StreamingParseResult(BaseModel):
    """Result of streaming incremental parsing."""

    normal_text: str = ""
    calls: List[ToolCallItem] = []


@dataclass
class StructureInfo:
    begin: str
    end: str
    trigger: str


"""
Helper alias of function
Usually it is a function that takes a name string and returns a StructureInfo object,
which can be used to construct a structural_tag object
"""
_GetInfoFunc = Callable[[str], StructureInfo]
