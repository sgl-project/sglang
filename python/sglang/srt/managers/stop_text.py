"""The text that stop strings and stop regexes are matched against.

The detokenizer hides special tokens from the response when a request sets
``skip_special_tokens``. A stop may match the text the client receives, or name
a hidden token in full (``stop=["<|eot_id|>"]``). It must not match part of a
hidden token. Matches are located in the client's text, because the detokenizer
trims by a character count from the end of that text.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import msgspec

from sglang.srt.utils.patch_tokenizer import decode_without_hf_kwargs


class StopMatch(msgspec.Struct, frozen=True):
    text: str
    # Characters the client receives after the match.
    suffix_len: int


def _decode_visible(
    tokenizer: Any, token_ids: Sequence[int], spaces_between_special_tokens: bool
) -> str:
    # Same split as DetokenizerManager: only fast tokenizers take the HF kwargs.
    if getattr(tokenizer, "is_fast", False):
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )
    return decode_without_hf_kwargs(tokenizer, token_ids, True)


def _hidden_token_texts(tokenizer: Any) -> Dict[int, str]:
    """Token id -> raw text if decoding hides the token, else "". Filled on use."""
    try:
        return tokenizer._sglang_hidden_token_texts
    except AttributeError:
        texts: Dict[int, str] = {}
    try:
        tokenizer._sglang_hidden_token_texts = texts
    except (AttributeError, TypeError):
        pass
    return texts


def _find_hidden(tokenizer: Any, token_ids: Sequence[int]) -> List[Tuple[int, str]]:
    """The (position, raw text) of each token that decoding hides."""
    texts = _hidden_token_texts(tokenizer)
    hidden = []
    for i, token_id in enumerate(token_ids):
        text = texts.get(token_id)
        if text is None:
            # Ask `decode`: `all_special_ids` omits added tokens that are flagged
            # special and that `decode` still skips.
            visible = _decode_visible(tokenizer, [token_id], True)
            text = "" if visible else tokenizer.decode([token_id])
            texts[token_id] = text
        if text:
            hidden.append((i, text))
    return hidden


def _iter_str(stop_str: str, text: str) -> Iterator[Tuple[int, int]]:
    start = text.find(stop_str)
    while start != -1:
        yield start, start + len(stop_str)
        start = text.find(stop_str, start + 1)


class StopText:
    """A decoded token window, as raw text and as the text the client receives."""

    def __init__(
        self,
        tokenizer: Any,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        spaces_between_special_tokens: bool,
    ):
        self._tokenizer = tokenizer
        self._token_ids = token_ids
        self.raw: str = tokenizer.decode(token_ids)
        self._hidden = _find_hidden(tokenizer, token_ids) if skip_special_tokens else []
        self.visible: str = (
            _decode_visible(tokenizer, token_ids, spaces_between_special_tokens)
            if self._hidden
            else self.raw
        )

    def ends_with_prefix_of(self, stop_str: str) -> bool:
        """Whether the text contains the stop string or may be starting it."""
        return any(
            stop_str in text
            or any(
                text.endswith(stop_str[:i])
                for i in range(1, min(len(text), len(stop_str)) + 1)
            )
            for text in {self.raw, self.visible}
        )

    def find_str(self, stop_str: str) -> Optional[StopMatch]:
        return self._find(lambda text: _iter_str(stop_str, text))

    def find_regex(self, pattern: str) -> Optional[StopMatch]:
        return self._find(lambda text: (m.span() for m in re.finditer(pattern, text)))

    def _find(
        self, iter_matches: Callable[[str], Iterator[Tuple[int, int]]]
    ) -> Optional[StopMatch]:
        if self.visible:
            for start, end in iter_matches(self.visible):
                return StopMatch(self.visible[start:end], len(self.visible) - end)
        if not self._hidden or next(iter_matches(self.raw), None) is None:
            return None

        spans = list(self._hidden_spans())
        for start, end in iter_matches(self.raw):
            if any(start <= s and e <= end for s, e in spans):
                return StopMatch(
                    self._visible_part(spans, start, end),
                    len(self._visible_part(spans, end, len(self.raw))),
                )
        return None

    def _hidden_spans(self) -> Iterator[Tuple[int, int]]:
        """Character ranges of the hidden tokens in the raw text."""
        for i, text in self._hidden:
            # A slow tokenizer may put a space before the special token.
            start = self.raw.find(
                text, len(self._tokenizer.decode(self._token_ids[:i]))
            )
            if start != -1:
                yield start, start + len(text)

    def _visible_part(self, spans: List[Tuple[int, int]], start: int, end: int) -> str:
        parts = []
        for s, e in spans:
            if e <= start or s >= end:
                continue
            parts.append(self.raw[start:s])
            start = e
        parts.append(self.raw[start:end])
        return "".join(parts)
