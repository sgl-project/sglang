"""Per-id byte tables for byte-level BPE tokenizers.

A Hugging Face tokenizer whose decoder is ``ByteLevel`` decodes ids by joining
each id's bytes and decoding the result as UTF-8 with replacement. With every
id's bytes in a table, a stream decodes only each new row's ids, and the bytes
of an incomplete trailing character carry over to the next row
(``decode_utf8``). Re-decoding a window instead costs O(output length) per row
on a stream whose text never completes: skipped special tokens decode to
nothing, and stray bytes keep the text ending in U+FFFD.

``build_byte_tables`` makes the tables once at startup and checks them against
the tokenizer's own decode: every id, and ``CHECK_SEQUENCES`` random sequences,
with special tokens kept and skipped. A tokenizer it does not cover, or any
difference, yields no tables. The Rust server's detokenizer does the same
(``rust/sglang-server/src/tokenizer_manager/byte_tables.rs``), under the same
switch, ``SGLANG_DETOKENIZER_BYTE_TABLES``.
"""

from __future__ import annotations

import codecs
import json
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
from transformers import PreTrainedTokenizerFast

# Random id sequences checked at startup, on top of every single id.
CHECK_SEQUENCES = 512
# Every pattern transformers' clean_up_tokenization rewrites by context; the
# check decodes its ids, so a tokenizer with the cleanup on gets no tables.
_CLEANUP_PROBE = "a . b ? c ! d , e ' f n't g 'm h 's i 've j 're k"

_Utf8Decoder = codecs.getincrementaldecoder("utf-8")


def decode_utf8(tail: bytes, data: bytes, final: bool) -> Tuple[str, bytes]:
    """Decode ``tail + data`` as UTF-8 with replacement; return the text and the
    bytes of an incomplete trailing character (at most 3), which the next call
    takes as ``tail``. With ``final``, those bytes decode to U+FFFD instead.
    The texts of a split stream join to the stream's one-shot decode."""
    decoder = _Utf8Decoder("replace")
    if tail:
        decoder.setstate((tail, 0))
    text = decoder.decode(data, final)
    return text, decoder.getstate()[0]


class ByteTables(msgspec.Struct, frozen=True, gc=False):
    """Every id's bytes, with special tokens kept and skipped."""

    kept: List[bytes]
    skipped: List[bytes]

    def join(self, ids: Sequence[int], skip_special_tokens: bool) -> bytes:
        # The detokenizer clamps ids into [0, len(tokenizer)) (_clamp_decode_ids).
        table = self.skipped if skip_special_tokens else self.kept
        return b"".join([table[i] for i in ids])


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2's byte-to-unicode map, which the ``ByteLevel`` decoder inverts."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _token_bytes(token: str, byte_of: Dict[str, int]) -> bytes:
    """A token's bytes as the ``ByteLevel`` decoder maps them: each character to
    its byte, or the token's own UTF-8 when a character has no byte."""
    try:
        return bytes(byte_of[c] for c in token)
    except KeyError:
        return token.encode()


def build_byte_tables(tokenizer: Any) -> Tuple[Optional[ByteTables], str]:
    """The tokenizer's byte tables, or None; and a summary for the startup log
    (what was checked, or why there are no tables)."""
    try:
        return _build_byte_tables(tokenizer)
    except Exception as e:
        return None, f"the byte-table check raised {e!r}"


def _build_byte_tables(tokenizer: Any) -> Tuple[Optional[ByteTables], str]:
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return None, "the tokenizer is not a fast Hugging Face tokenizer"
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    if (spec.get("decoder") or {}).get("type") != "ByteLevel":
        return None, "the tokenizer decoder is not ByteLevel"
    model = spec.get("model") or {}
    if model.get("type") != "BPE":
        return None, "the tokenizer model is not BPE"
    n = len(tokenizer)
    if n <= 0:
        return None, "the vocabulary is empty"

    kept, added, error = _kept_bytes(tokenizer, spec=spec, n=n)
    if error:
        return None, error
    tables, error = _checked_tables(tokenizer, kept=kept)
    if error:
        return None, error
    error = _check_sequences(tokenizer, tables=tables, added=added)
    if error:
        return None, error
    return tables, f"checked {n} ids and {CHECK_SEQUENCES} sequences"


def _kept_bytes(
    tokenizer: Any, *, spec: Dict[str, Any], n: int
) -> Tuple[List[bytes], List[int], Optional[str]]:
    """Every id's bytes with special tokens kept, and the added ids."""
    byte_of = {c: b for b, c in _bytes_to_unicode().items()}
    kept: List[Optional[bytes]] = [None] * n
    for token, i in spec["model"]["vocab"].items():
        if 0 <= i < n:
            kept[i] = _token_bytes(token, byte_of)
    added = []
    # An added token wins over the model's token with its id, as in the
    # tokenizer's own id-to-token lookup.
    for t in spec.get("added_tokens") or []:
        i = t["id"]
        if 0 <= i < n:
            kept[i] = _token_bytes(t["content"], byte_of)
            added.append(i)
    for i in range(n):
        if kept[i] is None:
            # An id outside tokenizer.json (one tokenizer_config.json declares):
            # its text stands for its bytes only when it holds no U+FFFD.
            text = tokenizer.decode([i])
            if "\ufffd" in text:
                return [], [], f"id {i}, not in tokenizer.json, decodes to {text!r}"
            kept[i] = text.encode()
            added.append(i)
    return kept, sorted(set(added)), None


def _checked_tables(
    tokenizer: Any, *, kept: List[bytes]
) -> Tuple[Optional[ByteTables], Optional[str]]:
    """The tables, if every id's bytes decode to the tokenizer's decode of it;
    an id that decodes to nothing with skip_special_tokens has no bytes then."""
    n = len(kept)
    kept_texts = [tokenizer.decode([i], skip_special_tokens=False) for i in range(n)]
    skipped_texts = [tokenizer.decode([i], skip_special_tokens=True) for i in range(n)]
    skipped = [b"" if text == "" else kept[i] for i, text in enumerate(skipped_texts)]
    for skip, table, texts in (
        (False, kept, kept_texts),
        (True, skipped, skipped_texts),
    ):
        for i, text in enumerate(texts):
            if text != table[i].decode("utf-8", "replace"):
                return None, (
                    f"id {i} decodes to {text!r}, its bytes to {table[i]!r} "
                    f"(skip_special_tokens={skip})"
                )
    return ByteTables(kept=kept, skipped=skipped), None


def _check_sequences(
    tokenizer: Any, *, tables: ByteTables, added: List[int]
) -> Optional[str]:
    """Why some sequence's bytes do not decode to the tokenizer's decode of it,
    single or batched (the detokenizer uses either): the space-cleanup probe,
    each added id between ordinary ids and beside the next added id, and random
    sequences weighted to added ids and to ids that split a character."""
    n = len(tables.kept)
    rng = random.Random(0)
    sequences = [tokenizer.encode(_CLEANUP_PROBE, add_special_tokens=False)]
    for k, i in enumerate(added):
        sequences.append(
            [rng.randrange(n), i, added[(k + 1) % len(added)], rng.randrange(n)]
        )
    splitting = [i for i in range(n) if not _is_whole_utf8(tables.kept[i])]
    pools = [pool for pool in (added, splitting) if pool]
    for _ in range(CHECK_SEQUENCES):
        sequences.append(
            [
                rng.choice(rng.choice(pools))
                if pools and rng.random() < 0.5
                else rng.randrange(n)
                for _ in range(rng.randint(2, 24))
            ]
        )
    for skip in (False, True):
        wants = [tables.join(ids, skip).decode("utf-8", "replace") for ids in sequences]
        for spaces in (False, True):
            flags = dict(skip_special_tokens=skip, spaces_between_special_tokens=spaces)
            batched = tokenizer.batch_decode(sequences, **flags)
            for ids, want, batch_text in zip(sequences, wants, batched):
                text = tokenizer.decode(ids, **flags)
                if text != want or batch_text != want:
                    return (
                        f"ids {ids} decode to {text!r} ({batch_text!r} batched), "
                        f"their bytes to {want!r} ({flags})"
                    )
    return None


def _is_whole_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False
