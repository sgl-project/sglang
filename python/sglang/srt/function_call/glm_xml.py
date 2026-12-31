"""Argument parsing shared by the GLM-4.5 and GLM-4.7 detectors."""

import re
from enum import Enum

from sglang.srt.function_call.core_types import ToolCallParseError


class StreamState(str, Enum):
    """State machine states for XML to JSON streaming conversion."""

    INIT = "INIT"
    BETWEEN = "BETWEEN"
    IN_KEY = "IN_KEY"
    WAITING_VALUE = "WAITING_VALUE"
    IN_VALUE = "IN_VALUE"
    SKIP_VALUE = "SKIP_VALUE"


KEY_START_STATES = (StreamState.INIT, StreamState.BETWEEN, StreamState.WAITING_VALUE)
ARG_VALUE_END_TAG = "</arg_value>"
ARG_PAIR_RE = re.compile(
    r"<arg_key>(.*?)</arg_key>(?:\\n|\s)*<arg_value>(.*?)</arg_value>",
    re.DOTALL,
)


def unique_argument_pairs(raw: str) -> list[tuple[str, str]]:
    # Streaming cannot retract an earlier value. Keep the first one here too,
    # before any duplicate discriminator can affect sibling type resolution.
    pairs = ARG_PAIR_RE.findall(raw)
    first = {}
    for key, value in pairs:
        # A missing value lets the regex span through the next key.
        if "</arg_key>" in key:
            key = key.rsplit("<arg_key>", 1)[-1]
        first.setdefault(key.strip(), value)
    return list(first.items())


def closed_call_error(raw: str) -> ToolCallParseError | None:
    # A stream may already have emitted a value that the pair parser dropped.
    key = raw.find("<arg_key>", raw.rfind(ARG_VALUE_END_TAG) + 1)
    if key >= 0 and raw.find("<arg_value>", key) >= 0:
        return ToolCallParseError(
            "GLM tool call closed with an unfinished argument value",
            error_type="malformed_tool_call",
        )
    return None
