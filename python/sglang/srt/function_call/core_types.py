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
