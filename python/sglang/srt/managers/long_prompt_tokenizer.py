"""Tokenize long prompts off the event loop, in parallel over context-free cut points.

A tokenizer worker serves HTTP, streams outputs and tokenizes inputs on one
asyncio loop. A fast (Rust) tokenizer called on that loop holds it for the
whole encode -- about 2.3 us per token on a Xeon 8469C, ~0.4 s for a
180K-token prompt -- so every stream of the worker stalls and a PD prefill
carries the whole encode in its TTFT. This collaborator removes both costs and
keeps the token ids exact:

1. Off the loop. ``encode_batch`` of the tokenizers library releases the GIL,
   so the encode runs in a thread pool while the loop keeps serving.
2. In parallel. A long prompt is cut at points where the tokenizer provably
   produces a token boundary, the parts are encoded concurrently, and their
   ids are concatenated: the result equals encoding the whole prompt.

Cut point: position ``i`` with ``text[i - 1] == "\\n"`` and ``text[i]`` an ASCII
letter. It is exact for the tokenizer shape that ``split_safe`` accepts (the
DeepSeek-V3/V4 byte-level BPE, no normalizer):

* Added tokens are matched before pre-tokenization. None of the accepted ones
  contains a newline or strips its neighbors, so no added-token match can
  cover ``text[i - 1:i + 1]``; matches on either side are unchanged.
* Pre-tokenization splits by three isolated regexes, then maps bytes. The digit
  and CJK runs cannot contain ``text[i - 1]`` or ``text[i]``. In the third
  regex no alternative can match a newline followed by a letter (newlines only
  ever end a match), and none can start at the newline and reach the letter
  (the letter alternative's optional lead excludes ``\\r\\n``; the punctuation
  lead needs punctuation). So a match ends exactly at ``i`` and the next starts
  there; the only lookahead, ``(?!\\S)``, never peeks past ``i`` from the left
  side. Byte mapping and BPE work within one pre-token.
* The post-processor and the HF wrapper add no special tokens (checked).

A tokenizer of any other shape is still encoded off the loop, whole, on a
single thread.

Chat completions encode while the request is converted, already off the loop
(``serving_base``). DeepSeek-V4.1 renders its prompt as text, and
``encode_ids_blocking`` splits that encode. ``encode_segments`` takes a prompt
rendered by deepseek-recipe, which parses added tokens only inside the
renderer's special segments: plain text goes through a copy of the tokenizer
without its added vocabulary, where the first bullet above holds vacuously.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Sequence, Tuple

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

# Arbitrary: about 3 ms of encode; shorter prompts stay on the loop.
_OFFLOAD_MIN_CHARS = 4096
_MAX_PARTS = 8
# Arbitrary: ~10K tokens, ~25 ms of encode on a Xeon 8469C per part.
_MIN_PART_CHARS = 32768

# Context-free cut: the char before is a newline, the char at the cut an ASCII letter.
_CUT = re.compile(r"(?<=\n)[A-Za-z]")

# Pre-tokenizer regexes (Split, behavior Isolated) the cut rule is proven for.
_DEEPSEEK_SPLIT_REGEXES = (
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?"
    "[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)


def _backend(tokenizer: Any) -> Optional[Any]:
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return None
    return tokenizer.backend_tokenizer


def split_safe(tokenizer: Any) -> bool:
    """Whether the cut rule is exact for this tokenizer (see the module docstring)."""
    backend = _backend(tokenizer)
    if backend is None:
        return False
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        return False
    if cfg.get("truncation") is not None or cfg.get("padding") is not None:
        return False
    norm = cfg.get("normalizer")
    if norm is not None and not (
        norm.get("type") == "Sequence" and not norm.get("normalizers")
    ):
        return False
    pre = cfg.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not steps or len(steps) != len(_DEEPSEEK_SPLIT_REGEXES) + 1:
        return False
    for step, regex in zip(steps, _DEEPSEEK_SPLIT_REGEXES):
        if not (
            step.get("type") == "Split"
            and step.get("behavior") == "Isolated"
            and not step.get("invert")
            and (step.get("pattern") or {}).get("Regex") == regex
        ):
            return False
    byte_level = steps[-1]
    if not (
        byte_level.get("type") == "ByteLevel"
        and not byte_level.get("add_prefix_space")
        and not byte_level.get("use_regex")
    ):
        return False
    post = cfg.get("post_processor")
    if post is not None and post.get("type") != "ByteLevel":
        return False
    model = cfg.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout"):
        return False
    for tok in cfg.get("added_tokens") or []:
        if (
            "\n" in tok["content"]
            or "\r" in tok["content"]
            or tok.get("lstrip")
            or tok.get("rstrip")
            or tok.get("single_word")
        ):
            return False
    # The HF wrapper must add nothing on top of the backend encode.
    probe = "Hello\nworld 123 你好"
    try:
        wrapped = list(tokenizer(probe)["input_ids"])
        encoded = list(tokenizer.encode(probe))
    except Exception:
        return False
    return wrapped == encoded == backend.encode(probe, add_special_tokens=False).ids


def cut_points(text: str, max_parts: int, min_part_chars: int) -> List[int]:
    """Up to ``max_parts - 1`` cut points near equal spacing, no part under
    ``min_part_chars``."""
    parts = min(max_parts, len(text) // min_part_chars)
    cuts: List[int] = []
    last = 0
    for j in range(1, parts):
        m = _CUT.search(text, len(text) * j // parts)
        if m is None:
            break
        i = m.start()
        if i - last < min_part_chars or len(text) - i < min_part_chars:
            continue
        cuts.append(i)
        last = i
    return cuts


def _without_added_tokens(backend: Any) -> Tokenizer:
    cfg = json.loads(backend.to_str())
    cfg["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(cfg))


def _balanced_runs(
    segments: Sequence[Tuple[str, bool]], max_runs: int
) -> List[Sequence[Tuple[str, bool]]]:
    """Contiguous runs of about equal chars: a prompt of many short turns costs
    one pool task per run instead of one per segment."""
    target = sum(len(text) for text, _ in segments) / max_runs
    runs, start, chars = [], 0, 0
    for i, (text, _) in enumerate(segments):
        chars += len(text)
        if chars >= target:
            runs.append(segments[start : i + 1])
            start, chars = i + 1, 0
    if start < len(segments):
        runs.append(segments[start:])
    return runs


class LongPromptTokenizer:
    """Encodes single text prompts of ``offload_min_chars`` or more off the loop."""

    @classmethod
    def for_role(cls, tokenizer: Any, role: str) -> LongPromptTokenizer:
        # Decode and mix run HTTP workers alongside latency-sensitive GPU processes.
        default_parts = 2 if role in ("decode", "mix") else _MAX_PARTS
        workers = int(
            os.environ.get("SGLANG_LONG_PROMPT_TOKENIZER_WORKERS", str(default_parts))
        )
        return cls(tokenizer, max_parts=workers)

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_parts: int = _MAX_PARTS,
        min_part_chars: int = _MIN_PART_CHARS,
        offload_min_chars: int = _OFFLOAD_MIN_CHARS,
    ):
        if max_parts < 1:
            raise ValueError("LongPromptTokenizer max_parts must be positive")
        self.tokenizer = tokenizer
        self.max_parts = max_parts
        self.min_part_chars = min_part_chars
        self.offload_min_chars = offload_min_chars
        self.backend = _backend(tokenizer) if split_safe(tokenizer) else None
        self.plain_backend = (
            _without_added_tokens(self.backend) if self.backend is not None else None
        )
        # A non-split-safe tokenizer may not be thread-safe: keep it on one thread.
        workers = self.max_parts if self.backend is not None else 1
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="sglang-tokenize"
        )
        logger.info(
            "Long-prompt tokenizer: offload >= %d chars, split %s "
            "(max %d parts of >= %d chars)",
            offload_min_chars,
            "on" if self.backend is not None else "off (tokenizer shape not proven)",
            self.max_parts,
            self.min_part_chars,
        )

    def applies(self, text: str) -> bool:
        return len(text) >= self.offload_min_chars

    def _encode_part(self, part: str) -> List[int]:
        return self.backend.encode_batch([part], add_special_tokens=False)[0].ids

    def _encode_whole(self, text: str) -> List[int]:
        return list(self.tokenizer(text)["input_ids"])

    async def encode(self, text: str) -> List[int]:
        loop = asyncio.get_running_loop()
        cuts = (
            cut_points(text, self.max_parts, self.min_part_chars)
            if self.backend is not None
            else []
        )
        if not cuts:
            return await loop.run_in_executor(self._pool, self._encode_whole, text)
        bounds = [0, *cuts, len(text)]
        parts = await asyncio.gather(
            *(
                loop.run_in_executor(self._pool, self._encode_part, text[a:b])
                for a, b in zip(bounds, bounds[1:])
            )
        )
        return [i for part in parts for i in part]

    def encode_ids_blocking(self, text: str) -> List[int]:
        """``tokenizer.encode(text)`` for a caller already off the event loop:
        the DeepSeek-V4.1 chat encode, which renders the prompt as text."""
        cuts = (
            cut_points(text, self.max_parts, self.min_part_chars)
            if self.backend is not None
            else []
        )
        if not cuts:
            return list(self.tokenizer.encode(text))
        bounds = [0, *cuts, len(text)]
        parts = self._pool.map(
            self._encode_part, [text[a:b] for a, b in zip(bounds, bounds[1:])]
        )
        return [i for part in parts for i in part]

    def _encode_run(self, run: Sequence[Tuple[str, bool]]) -> List[int]:
        special = [text for text, allow_special in run if allow_special]
        plain = [text for text, allow_special in run if not allow_special]
        special_ids = iter(self.backend.encode_batch(special, add_special_tokens=False))
        plain_ids = iter(
            self.plain_backend.encode_batch(plain, add_special_tokens=False)
        )
        ids: List[int] = []
        for _, allow_special in run:
            ids.extend(next(special_ids if allow_special else plain_ids).ids)
        return ids

    def encode_segments(self, segments: Sequence[Tuple[str, bool]]) -> List[int]:
        """Ids of a prompt given as ``(text, allow_special)`` segments in order,
        where only ``allow_special`` text may parse added tokens. For a caller
        already off the event loop, and only with ``backend`` set."""
        parts: List[Tuple[str, bool]] = []
        for text, allow_special in segments:
            if allow_special:
                parts.append((text, True))
                continue
            cuts = cut_points(text, self.max_parts, self.min_part_chars)
            bounds = [0, *cuts, len(text)]
            parts.extend((text[a:b], False) for a, b in zip(bounds, bounds[1:]))
        encoded = self._pool.map(
            self._encode_run, _balanced_runs(parts, self.max_parts)
        )
        return [i for run in encoded for i in run]
