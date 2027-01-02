"""Argument parsing shared by the GLM-4.5 and GLM-4.7 detectors."""

import re
from enum import Enum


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
