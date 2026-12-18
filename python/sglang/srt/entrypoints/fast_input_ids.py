"""Parse a ``/generate`` body's ``input_ids`` straight into ``array('q')``
(``SGLANG_FAST_INPUT_IDS``).

On the stock route the JSON decoder builds one Python int per token, the
``GenerateReqInput`` validator copies the list into ``array('q')`` to type
check it, the API contract check walks every id again in Python, and the
tokenizer manager copies the ids into ``array('q')`` once more; all on the
request's TTFT path (several ms for a 131072-token prompt). Here the ids'
byte span is cut out of the raw body, ``numpy.fromstring`` reads the decimal
ids in C into an int64 buffer that becomes the ``array('q')`` the tokenizer
manager would have built, and the stock request's JSON decoder parses the
rest of the body with the ids replaced by a placeholder string. The ids are
the same ints, so the scheduler sees exactly what it sees on the stock path.

Only a flat list of plain non-negative decimal int64 ids (one prompt) or a
list of non-empty flat lists (a batch), in strict JSON, is taken. Anything
else returns ``None`` and the caller keeps the stock path, which then
produces the stock result or error: a nested-deeper or mixed shape, an empty
prompt, ``-``, ``+``, ``.``, exponents, leading zeros, a non-int element, a
malformed separator, a repeated key, a key that is not on the top-level
object, or a key more than 1 MiB into the body (behind large media fields,
where scanning the prefix would cost more than the ids save). The decoder
has the last word on which ``input_ids`` it keeps: when it does not keep the
one the scanner cut (another spelling of the key, ``"input\u005fids"``,
came later in the object), the body goes to the stock path unchanged.
``contract_body`` gives the API contract check a one-id stand-in per prompt,
so the contract keeps judging the other fields without walking the ids.
"""

from __future__ import annotations

import secrets
from array import array
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

InputIds = Union[array, List[array]]

_KEY = b'"input_ids"'
# Stands in for the ids in the body the decoder sees. Unique to the process,
# so no body can carry it: ``input_ids`` decoding to it proves the decoder
# kept the key the scanner cut and not a later spelling of the same key.
_PLACEHOLDER_TEXT = "sglang.fast_input_ids." + secrets.token_hex(16)
_PLACEHOLDER = b'"' + _PLACEHOLDER_TEXT.encode() + b'"'
_WS = b" \t\r\n"
# Ids above this cannot be token ids and a 19+ digit run may have saturated
# ``fromstring``; whatever the stock decoder makes of >64-bit ints (an error
# or a float), it must be the one to say so.
_MAX_ID = 10**18
# The fast path is for bodies that are mostly ids. A key this far in sits
# behind a large field (tens of MB of base64 media): scanning that prefix
# for the top-level check would cost more than the ids save, and the byte
# masks over it would be a multiple of the body in memory. Stock path.
_MAX_KEY_OFFSET = 1 << 20


def _skip_ws(body: bytes, i: int) -> int:
    n = len(body)
    while i < n and body[i] in _WS:
        i += 1
    return i


def _key_is_top_level(body: bytes, key: int) -> bool:
    """``body[key]`` starts a key of the top-level object: not inside a
    string, with exactly one unclosed ``{`` / ``[`` before it (the ``:``
    and the decoder behind the scanner reject a top-level array)."""
    if key == 0 or key > _MAX_KEY_OFFSET:
        return False
    buf = np.frombuffer(body, dtype=np.uint8, count=key)
    quote = buf == 34
    if quote.any():
        if ((buf[:-1] == 92) & quote[1:]).any():
            # A quote preceded by an odd run of backslashes is escaped.
            idx = np.arange(key)
            last_non_backslash = np.maximum.accumulate(np.where(buf == 92, -1, idx))
            run_before = np.empty(key, dtype=np.int64)
            run_before[0] = 0
            run_before[1:] = idx[1:] - 1 - last_non_backslash[:-1]
            quote &= (run_before & 1) == 0
        if np.count_nonzero(quote) & 1:
            return False  # the key text is inside a string value
        in_string = (np.cumsum(quote) & 1).astype(bool)
    else:
        in_string = None
    opens = (buf == 123) | (buf == 91)
    closes = (buf == 125) | (buf == 93)
    if in_string is not None:
        opens &= ~in_string
        closes &= ~in_string
    return int(np.count_nonzero(opens)) - int(np.count_nonzero(closes)) == 1


def _parse_row(body: bytes, start: int, end: int) -> Optional[np.ndarray]:
    """The ids of ``body[start:end]`` (the text between a ``[`` and its ``]``)
    as int64, or None if it is not a strict-JSON list of plain non-negative
    ints with at least one element."""
    inner = body[start:end]
    buf = np.frombuffer(inner, dtype=np.uint8)
    if buf.size == 0:
        return None
    digit = (buf >= 48) & (buf <= 57)
    comma = buf == 44
    allowed = digit | comma | (buf == 32)
    if not allowed.all():
        allowed |= (buf == 9) | (buf == 10) | (buf == 13)
        if not allowed.all():
            return None  # '-', '+', '.', 'e', '[', a string, ...
    # Strict JSON has exactly one number between consecutive commas, so the
    # digit runs must number the commas plus one. This rejects "1 2",
    # "12 3 4", "1,,2", ",1", "1," and "  " on its own, whatever fromstring
    # makes of them (older numpy returns a partial read with a
    # DeprecationWarning where numpy 2.3 raises ValueError).
    run_start = digit.copy()
    run_start[1:] &= ~digit[:-1]
    runs = int(np.count_nonzero(run_start))
    if runs == 0 or runs != int(np.count_nonzero(comma)) + 1:
        return None
    try:
        values = np.fromstring(inner, dtype=np.int64, sep=",")
    except ValueError:
        return None
    if values.size != runs:
        return None
    # Leading zeros ("007") are not JSON; fromstring reads them as 7.
    zero_start = run_start & (buf == 48)
    if zero_start[-1]:
        zero_start[-1] = False  # a bare trailing '0' is fine
    if zero_start.any() and (zero_start[:-1] & digit[1:]).any():
        return None
    if int(values.max()) >= _MAX_ID:
        return None
    return values


def _as_array(values: np.ndarray) -> array:
    ids = array("q")
    ids.frombytes(memoryview(values).cast("B"))
    return ids


def split_input_ids(body: bytes) -> Optional[Tuple[bytes, InputIds]]:
    """(body with the ids replaced by the placeholder string, the ids as
    ``array('q')`` or a list of them) or None to keep the stock path."""
    key = body.find(_KEY)
    if key < 0 or body.find(_KEY, key + len(_KEY)) >= 0:
        return None
    if not _key_is_top_level(body, key):
        return None
    n = len(body)
    i = _skip_ws(body, key + len(_KEY))
    if i >= n or body[i] != 58:  # ':'
        return None
    i = _skip_ws(body, i + 1)
    if i >= n or body[i] != 91:  # '['
        return None
    j = _skip_ws(body, i + 1)
    if j < n and body[j] == 91:
        rows: List[array] = []
        while True:
            close = body.find(b"]", j + 1)
            if close < 0:
                return None
            values = _parse_row(body, j + 1, close)
            if values is None:
                return None
            rows.append(_as_array(values))
            j = _skip_ws(body, close + 1)
            if j >= n:
                return None
            if body[j] == 93:  # ']' closes the batch
                end = j
                break
            if body[j] != 44:  # ','
                return None
            j = _skip_ws(body, j + 1)
            if j >= n or body[j] != 91:
                return None
        ids: InputIds = rows
    else:
        end = body.find(b"]", i + 1)
        if end < 0:
            return None
        values = _parse_row(body, i + 1, end)
        if values is None:
            return None
        ids = _as_array(values)
    return body[:i] + _PLACEHOLDER + body[end + 1 :], ids


def parse_generate_body(
    body: bytes, decode: Callable[[bytes], Any]
) -> Optional[Dict[str, Any]]:
    """The body as ``decode`` (the stock request's JSON decoder) parses it,
    with ``input_ids`` already an ``array('q')`` (or a list of them for a
    batch), or None to keep the stock path. Raises nothing the stock decoder
    would not: a body whose rest ``decode`` rejects returns None and the
    stock decode of the whole body reports it."""
    split = split_input_ids(body)
    if split is None:
        return None
    rest, ids = split
    try:
        data = decode(rest)
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("input_ids") != _PLACEHOLDER_TEXT:
        # The decoder kept another ``input_ids`` than the one the scanner cut
        # (a later ``"input\u005fids"``); its value, not the ids, is the request's.
        return None
    data["input_ids"] = ids
    return data


def contract_body(body: Any) -> Any:
    """``body`` for the API contract check: a one-id stand-in per prompt
    replaces ids that ``parse_generate_body`` already read, so the contract
    judges the other fields without walking the ids again."""
    if not isinstance(body, dict):
        return body
    ids = body.get("input_ids")
    if isinstance(ids, array):
        return {**body, "input_ids": [0]}
    if isinstance(ids, list) and ids and isinstance(ids[0], array):
        return {**body, "input_ids": [[0]] * len(ids)}
    return body
