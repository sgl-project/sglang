"""Parsing helpers for Ascend visible-device environment variables."""

import re

_TRAILING_DIGITS_RE = re.compile(r"(\d+)$")

# A device name may carry no trailing card index at all ("Ascend1980"), which
# would otherwise derive a port past 65535. Cap the fallback so every derived
# port stays valid.
_MAX_DEVICE_NAME_INDEX = 100


def parse_visible_device_index(
    value: str | None, first_char_for_numeric: bool = False
) -> int:
    """Return a port-offset index for the first entry of a visible-device list.

    ASCEND_RT_VISIBLE_DEVICES normally carries numeric IDs ("0,1"), but some
    offline clusters inject device names such as "Ascend1980-10" through
    ASCEND_VISIBLE_DEVICES. Numeric entries return the ID (or its first digit
    when first_char_for_numeric keeps the legacy port behaviour); device names
    fall back to their trailing digits, or 0 when those are absent.
    """
    first = (value or "").split(",", 1)[0].strip()
    if not first:
        return 0
    # isdecimal() accepts only the digits int() also accepts; isdigit() also
    # matches characters such as "²" that int() rejects.
    if first.isdecimal():
        return int(first[0]) if first_char_for_numeric else int(first)
    match = _TRAILING_DIGITS_RE.search(first)
    if not match:
        return 0
    return int(match.group(1)) % _MAX_DEVICE_NAME_INDEX
