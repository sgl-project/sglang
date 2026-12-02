"""Exact fast path for the Kimi K3 TikTokenTokenizer prompt encoder.

The K3 tokenizer (remote code ``tokenization_kimi.py``) renders a chat as a list
of ``EncodeSegment(text, allow_special)`` and encodes every segment
independently with ``_encode_text_piece``. That function is a pure function of
``(text, allow_special)`` and the immutable tiktoken model, so

1. **Segment memoisation** returns exactly the ids a fresh call would return.
   Multi-turn chat requests repeat every earlier message verbatim, so only the
   new messages are encoded again.
2. **Run check**: ``_split_whitespaces_or_nonwhitespaces`` walks the string one
   character at a time in Python (~0.1 us/char) only to find runs of more than
   25,000 whitespace or non-whitespace characters. When no such run exists the
   reference yields the whole string unchanged. ``str.split()`` and ``re``'s
   ``\\s`` use the same ``Py_UNICODE_ISSPACE`` predicate as ``str.isspace()``;
   the patch checks the run lengths at C speed and falls back to the reference
   generator whenever a long run exists, so its output is identical.

Nothing changes unless ``SGLANG_KIMI_ENCODE_CACHE`` is set to a positive
character budget (per process). The cache evicts least recently used segments
to stay within it. ``0`` or unset keeps the reference behaviour.
"""

from __future__ import annotations

import logging
import re
import threading
from array import array
from collections import OrderedDict

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_WS_RUN = re.compile(r"\s+")


def has_run_longer_than(s: str, n: int) -> bool:
    """True iff ``s`` has more than ``n`` consecutive whitespace or non-whitespace chars."""
    if len(s) <= n:
        return False
    words = s.split()
    if words and len(max(words, key=len)) > n:
        return True
    runs = _WS_RUN.findall(s)
    return bool(runs) and len(max(runs, key=len)) > n


class _SegmentCache:
    def __init__(self, max_chars: int):
        self.max_chars = max_chars
        self.chars = 0
        self.d: OrderedDict[tuple[bool, str], array] = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0
        self.hit_chars = self.miss_chars = 0

    def get(self, key):
        with self.lock:
            v = self.d.get(key)
            if v is not None:
                self.d.move_to_end(key)
                self.hits += 1
                self.hit_chars += len(key[1])
            else:
                self.misses += 1
                self.miss_chars += len(key[1])
            return v

    def put(self, key, ids):
        n = len(key[1])
        if n > self.max_chars:
            return
        with self.lock:
            if key in self.d:
                return
            self.d[key] = array("i", ids)
            self.chars += n
            while self.chars > self.max_chars and self.d:
                (_, t), _v = self.d.popitem(last=False)
                self.chars -= len(t)

    def stats(self) -> dict:
        return dict(
            entries=len(self.d),
            chars=self.chars,
            hits=self.hits,
            misses=self.misses,
            hit_chars=self.hit_chars,
            miss_chars=self.miss_chars,
        )


class KimiEncodeFastPatcher:
    _PATCHED_FLAG = "_sglang_kimi_encode_fast_patched"

    @classmethod
    def patch(cls, tokenizer, max_chars: int | None = None):
        tokenizer_cls = type(tokenizer)
        if max_chars is None:
            max_chars = envs.SGLANG_KIMI_ENCODE_CACHE.get()
        if max_chars <= 0 or getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer
        for name in (
            "_encode_text_piece",
            "_encode_chat_segments",
            "_split_whitespaces_or_nonwhitespaces",
        ):
            if not hasattr(tokenizer_cls, name):
                logger.warning(
                    "Kimi encode fast path not applied: %s lacks %s",
                    tokenizer_cls,
                    name,
                )
                return tokenizer

        original_split = tokenizer_cls._split_whitespaces_or_nonwhitespaces
        original_encode_chat_segments = tokenizer_cls._encode_chat_segments
        cache = _SegmentCache(max_chars)

        def fast_split(s, max_consecutive_slice_len):
            if not has_run_longer_than(s, max_consecutive_slice_len):
                yield s
                return
            yield from original_split(s, max_consecutive_slice_len)

        def cached_encode_chat_segments(self, segments):
            token_ids = []
            encode_piece = self._encode_text_piece
            for segment in segments:
                key = (bool(segment.allow_special), segment.text)
                ids = cache.get(key)
                if ids is None:
                    ids = encode_piece(
                        segment.text, allow_special_tokens=segment.allow_special
                    )
                    cache.put(key, ids)
                token_ids.extend(ids)
            return token_ids

        tokenizer_cls._sglang_original_split = original_split
        tokenizer_cls._sglang_original_encode_chat_segments = (
            original_encode_chat_segments
        )
        tokenizer_cls._split_whitespaces_or_nonwhitespaces = staticmethod(fast_split)
        tokenizer_cls._encode_chat_segments = cached_encode_chat_segments
        tokenizer_cls._sglang_kimi_segment_cache = cache
        setattr(tokenizer_cls, cls._PATCHED_FLAG, True)
        logger.info(
            "Kimi encode fast path enabled (segment cache budget %d chars per process)",
            max_chars,
        )
        return tokenizer

    @classmethod
    def unpatch(cls, tokenizer):
        tokenizer_cls = type(tokenizer)
        if not getattr(tokenizer_cls, cls._PATCHED_FLAG, False):
            return tokenizer
        tokenizer_cls._split_whitespaces_or_nonwhitespaces = staticmethod(
            tokenizer_cls._sglang_original_split
        )
        tokenizer_cls._encode_chat_segments = (
            tokenizer_cls._sglang_original_encode_chat_segments
        )
        for attr in (
            "_sglang_original_split",
            "_sglang_original_encode_chat_segments",
            "_sglang_kimi_segment_cache",
        ):
            delattr(tokenizer_cls, attr)
        delattr(tokenizer_cls, cls._PATCHED_FLAG)
        return tokenizer
