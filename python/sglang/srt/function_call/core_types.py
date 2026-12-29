from dataclasses import dataclass
from typing import Callable, List, Optional

from pydantic import BaseModel, Field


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
    # Only mixed increments need boundaries. The grouped fields remain available
    # to callers that consume text and arguments independently.
    text_breaks: Optional[list[tuple[int, int]]] = Field(default=None, exclude=True)

    def append_text(self, text: str) -> None:
        if not text:
            return
        if self.calls:
            if self.text_breaks is None:
                self.text_breaks = []
            if not self.text_breaks or self.text_breaks[-1][1] != len(self.calls):
                self.text_breaks.append((len(self.normal_text), len(self.calls)))
        self.normal_text += text

    def segments(self) -> list["StreamingParseResult"]:
        if not self.text_breaks:
            return [self]
        results = []
        text_start = call_start = 0
        for text_end, call_end in self.text_breaks:
            results.append(
                StreamingParseResult(
                    normal_text=self.normal_text[text_start:text_end],
                    calls=self.calls[call_start:call_end],
                )
            )
            text_start, call_start = text_end, call_end
        results.append(
            StreamingParseResult(
                normal_text=self.normal_text[text_start:], calls=self.calls[call_start:]
            )
        )
        return results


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
