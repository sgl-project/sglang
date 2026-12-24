r"""Encode a long rendered chat prompt in parallel with ids identical to
``tokenizer.encode(text, **encode_kwargs)``.

A HF fast tokenizer first splits the text at added tokens and runs the
normalizer, pre-tokenizer and model on each piece in between independently.
Cutting the text right after an added-token match therefore cannot change the
ids, so the pieces go through the backend's ``encode_batch``, which runs on the
tokenizers (rayon) thread pool. Where that pool is off (TOKENIZERS_PARALLELISM=false,
which multimodal servers set, or a fork), threads of our own each encode a share.

A single message is often most of the prompt, so long gaps between added
tokens are also cut at pre-token boundaries, but only for the exact
Split-regex + ByteLevel + BPE pipelines below. For GLM / Llama-3 tokenizers
(``_INTRA_SPLIT_REGEX``), a match containing a letter ends at
the last letter of a run (only the ``'s``-style and ``?\p{L}+`` alternatives
contain letters) and a match containing ``\n`` never continues into a letter,
so "letter|space letter" and "\n|letter" are always pre-token boundaries.
Truncating a chunk after a letter cannot change any match; after ``\n`` the
only lookahead that could flip (``\s+(?!\S)``) is shadowed by the earlier
``\s*[\r\n]+`` alternative. BPE never merges across pre-tokens.

Any configuration where that argument does not hold falls back to the original
encode: slow or wrapped tokenizers, specials added by the post-processor,
post-processors that can rewrite sequence ids, lstrip / rstrip / single_word
added tokens, pre-tokenizers that treat the first piece of a sequence
differently (Metaspace), split_special_tokens, and truncation or padding left
enabled on the backend.

``encode_prompt_segments`` serves renderers that hand over the prompt as
segments with their special tokens on their own. Those are the cut points, so
the prompt is not scanned and no length threshold applies, and the ids of the
text between them are cached per tokenizer: text that recurs across requests,
like the system prompt, the tool list and earlier turns, is encoded once.

Gated by SGLANG_PARALLEL_PROMPT_ENCODE and SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.
"""

import json
import logging
import os
import re
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Adjacent pieces are merged up to this size; tiny inputs only add per-input
# overhead in encode_batch.
_MIN_CHUNK_CHARS = 2048
_MAX_CHUNKS = 64
# Threads per process when tokenizers' own pool is off. encode_batch releases the GIL.
_MAX_THREADS = 8

# Per tokenizer; a text longer than the entry limit is encoded but not kept.
_SEGMENT_CACHE_MAX_TOKENS = 1 << 20
_SEGMENT_CACHE_MAX_ENTRY_TOKENS = _SEGMENT_CACHE_MAX_TOKENS // 8

# Pre-tokenizers that act on each piece independently of its position in the
# sequence. Metaspace (prepend_scheme="first") and anything unknown are not.
_SAFE_PRE_TOKENIZERS = {
    "ByteLevel",
    "Split",
    "Digits",
    "Punctuation",
    "Whitespace",
    "WhitespaceSplit",
    "BertPreTokenizer",
    "CharDelimiterSplit",
    "UnicodeScripts",
}

_ID_PRESERVING_POST_PROCESSORS = {
    "BertProcessing",
    "ByteLevel",
    "RobertaProcessing",
}

# Pre-token regex for which the intra-gap cut points below were verified.
_INTRA_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# ASCII letters only: Python and Oniguruma agree on them for \p{L}.
_INTRA_CUT = re.compile(r"(?<=[A-Za-z])(?= [A-Za-z])|(?<=\n)(?=[A-Za-z])")

# MiniMax M3.1 uses NFC followed by an inverted, removed o200k split.
# Neither word alternative nor a contraction spans a space after a letter.
# A newline cannot consume a following letter, as for _INTRA_CUT. Space and
# LF are NFC boundaries here. Require two ASCII letters on the right so a
# combining mark cannot change the first one into a non-ASCII character.
_O200K_SPLIT_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_CUT = re.compile(r"(?<=[A-Za-z])(?= [A-Za-z]{2})|(?<=\n)(?=[A-Za-z]{2})")

_RAYON_OFF = ("", "off", "false", "f", "no", "n", "0")

_plans = weakref.WeakKeyDictionary()
_segment_encoders = weakref.WeakKeyDictionary()
# None: not yet checked; False: encode_batch did its work on the calling thread
# (rayon disabled, e.g. after a fork). The PID prevents inheriting the parent's result.
_parallel_pid = os.getpid()
_parallel_ok = None
_threads = None


def _pre_tokenizer_safe(cfg):
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_pre_tokenizer_safe(c) for c in cfg.get("pretokenizers", []))
    return cfg.get("type") in _SAFE_PRE_TOKENIZERS


def _template_post_processor_safe(cfg):
    sequences = 0
    for item in cfg.get("single", []):
        if not isinstance(item, dict) or len(item) != 1:
            return False
        if isinstance(item.get("SpecialToken"), dict):
            continue
        sequence = item.get("Sequence")
        if not isinstance(sequence, dict) or sequence.get("id") != "A":
            return False
        sequences += 1
    return sequences == 1


def _post_processor_safe(cfg):
    if cfg is None:
        return True
    processor_type = cfg.get("type")
    if processor_type == "Sequence":
        return all(_post_processor_safe(c) for c in cfg.get("processors", []))
    if processor_type == "TemplateProcessing":
        return _template_post_processor_safe(cfg)
    return processor_type in _ID_PRESERVING_POST_PROCESSORS


def _intra_cut_pattern(cfg, has_normalized_tokens):
    pre = cfg.get("pre_tokenizer") or {}
    subs = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not subs or len(subs) != 2:
        return None
    split, bl = subs
    model = cfg.get("model") or {}
    if not (
        split.get("type") == "Split"
        and bl.get("type") == "ByteLevel"
        and not bl.get("add_prefix_space")
        and not bl.get("use_regex")
        and model.get("type") == "BPE"
        and model.get("dropout") is None
    ):
        return None
    if (
        cfg.get("normalizer") is None
        and split.get("pattern") == {"Regex": _INTRA_SPLIT_REGEX}
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
    ):
        return _INTRA_CUT
    # With NFC we cannot locate second-pass added tokens on the raw text.
    if (
        not has_normalized_tokens
        and cfg.get("normalizer") == {"type": "NFC"}
        and split.get("pattern") == {"Regex": _O200K_SPLIT_REGEX}
        and split.get("behavior") == "Removed"
        and split.get("invert") is True
    ):
        return _O200K_CUT
    return None


def _alternation(tokens):
    if not tokens:
        return None
    # Longest first: Python's leftmost-first alternation then equals the
    # backend's leftmost-longest added-token match.
    alts = sorted(set(tokens), key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in alts))


def _build_plan(tokenizer):
    """Return (backend, specials_added, pattern, normalized_pattern, intra)
    or None."""
    try:
        from tokenizers.processors import PostProcessor
        from transformers import PreTrainedTokenizerBase
    except ImportError:
        return None
    backend = getattr(tokenizer, "_tokenizer", None)
    if not getattr(tokenizer, "is_fast", False) or backend is None:
        return None
    if not hasattr(backend, "encode_batch") or not hasattr(backend, "to_str"):
        return None
    # Only the stock HF fast path: encode -> _encode_plus -> backend.encode_batch.
    if type(tokenizer).encode is not PreTrainedTokenizerBase.encode:
        return None
    if "encode" in vars(tokenizer) or "_encode_plus" in vars(tokenizer):
        return None
    enc_plus = type(tokenizer)._encode_plus
    if enc_plus.__module__ != "transformers.tokenization_utils_tokenizers":
        return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        return None
    if not _pre_tokenizer_safe(cfg.get("pre_tokenizer")):
        return None
    if not _post_processor_safe(cfg.get("post_processor")):
        return None
    added = backend.get_added_tokens_decoder().values()
    if any(t.lstrip or t.rstrip or t.single_word for t in added):
        return None
    raw = [t.content for t in added if not t.normalized and t.content]
    normed = [t.content for t in added if t.normalized and t.content]
    pattern = _alternation(raw)
    # Normalized added tokens are matched on normalized text in a second pass.
    # Without a normalizer that text is the original, so their ends are cut
    # points too; with one, only the first-pass (raw) tokens are used.
    npattern = _alternation(normed) if backend.normalizer is None else None
    intra = _intra_cut_pattern(cfg, bool(normed))
    if pattern is None and npattern is None and intra is None:
        return None
    pp = backend.post_processor
    if pp is None:
        specials_added = 0
    elif isinstance(pp, PostProcessor):
        specials_added = pp.num_special_tokens_to_add(False)
    else:
        return None
    return backend, specials_added, pattern, npattern, intra


def _plan_for(tokenizer):
    try:
        return _plans[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return _build_plan(tokenizer)
    plan = _build_plan(tokenizer)
    _plans[tokenizer] = plan
    return plan


def _added_spans(text, pattern, npattern):
    """(start, end) of the backend's added-token matches (first pass, then
    second pass inside the gaps), in ascending order."""
    if pattern is None:
        if npattern is None:
            return []
        return [m.span() for m in npattern.finditer(text)]
    spans, pos = [], 0
    for m in pattern.finditer(text):
        if npattern is not None:
            spans.extend(m2.span() for m2 in npattern.finditer(text, pos, m.start()))
        spans.append(m.span())
        pos = m.end()
    if npattern is not None:
        spans.extend(m2.span() for m2 in npattern.finditer(text, pos))
    return spans


def split_prompt(
    text, pattern, npattern, intra=None, max_chunks=_MAX_CHUNKS, *, stable=False
):
    """Cut at added-token ends and optionally at intra matches inside gaps.

    Aim for max_chunks pieces unless stable boundaries are requested.
    """
    n = len(text)
    # For cache lookups the boundaries of previous turns must not shift as
    # the conversation grows. Group short pieces up to a fixed minimum.
    target = _MIN_CHUNK_CHARS if stable else max(_MIN_CHUNK_CHARS, -(-n // max_chunks))
    chunks, start, pos = [], 0, 0
    for s, e in _added_spans(text, pattern, npattern) + [(n, n)]:
        # Gap [pos, s): both characters around an intra cut must lie in it.
        while intra is not None:
            m = intra.search(text, max(start + target, pos + 1), s)
            if m is None:
                break
            chunks.append(text[start : m.start()])
            start = m.start()
        if e - start >= target and e < n:
            chunks.append(text[start:e])
            start = e
        pos = e
    chunks.append(text[start:])
    return chunks


def _rayon_switched_off():
    """Whether tokenizers reads its own switch as off (its ``get_env_parallelism``)."""
    value = os.environ.get("TOKENIZERS_PARALLELISM")
    return value is not None and value.lower() in _RAYON_OFF


def _encode_batch_ids(backend, chunks):
    """The ids of each chunk, encoded in parallel. HTTP workers call this on several
    executor threads at once."""
    global _parallel_ok, _parallel_pid, _threads
    pid = os.getpid()
    if pid != _parallel_pid:
        # Neither rayon's threads nor ours survive a fork.
        _parallel_pid, _parallel_ok, _threads = pid, None, None
    size = sum(map(len, chunks))
    serial = _parallel_ok is False or _rayon_switched_off()
    if not serial or size < 2 * _MIN_CHUNK_CHARS or len(chunks) < 2:
        check = not serial and _parallel_ok is None
        if check:
            w0, c0 = time.perf_counter(), time.thread_time()
        encodings = backend.encode_batch(chunks, add_special_tokens=False)
        if check:
            wall, cpu = time.perf_counter() - w0, time.thread_time() - c0
            # The caller sleeps while rayon's threads encode. The process's CPU time
            # would also count other requests' encodes.
            # A shorter call shows nothing; the next one is measured instead.
            if wall > 0.005:
                _parallel_ok = cpu < 0.5 * wall
        return [e.ids for e in encodings]

    pool = _threads
    if pool is None:
        logger.info(
            "parallel_prompt_encode: tokenizers encode_batch runs serially in this "
            "process (TOKENIZERS_PARALLELISM off or process forked after tokenizers "
            "used its pool); encoding on up to %d Python threads.",
            _MAX_THREADS,
        )
        pool = _threads = ThreadPoolExecutor(
            _MAX_THREADS, thread_name_prefix="prompt-encode"
        )
    share = max(_MIN_CHUNK_CHARS, -(-size // _MAX_THREADS))
    groups, group, chars = [], [], 0
    for chunk in chunks:
        group.append(chunk)
        chars += len(chunk)
        if chars >= share:
            groups.append(group)
            group, chars = [], 0
    if group:
        groups.append(group)

    def encode(group):
        return [e.ids for e in backend.encode_batch(group, add_special_tokens=False)]

    return list(chain.from_iterable(pool.map(encode, groups)))


def parallel_prompt_encode(tokenizer, text, encode_kwargs=None):
    """Drop-in for ``tokenizer.encode(text, **encode_kwargs)``."""
    encode_kwargs = encode_kwargs or {}
    cache_budget = envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.get()
    if (
        not envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        or set(encode_kwargs) - {"add_special_tokens"}
    ):
        return tokenizer.encode(text, **encode_kwargs)
    plan = _plan_for(tokenizer)
    if plan is None:
        return tokenizer.encode(text, **encode_kwargs)
    backend, specials_added, pattern, npattern, intra = plan
    if encode_kwargs.get("add_special_tokens", True) and specials_added:
        return tokenizer.encode(text, **encode_kwargs)
    if (
        backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens
    ):
        return tokenizer.encode(text, **encode_kwargs)
    if cache_budget > 0 and pattern is not None:
        # Match raw added tokens on the whole prompt before cutting. These
        # boundaries are independent even with NFC and overlapping specials.
        # The segment encoder can split a long miss further for encode_batch.
        encoder = _segment_encoder_for(tokenizer)
        if encoder is not None and not getattr(backend.model, "dropout", None):
            # Reuse the unchanged part of a long MiniMax turn. This plan
            # excludes normalized added tokens, so only raw spans are needed.
            stable_intra = intra if intra is _O200K_CUT else None
            chunks = split_prompt(text, pattern, None, stable_intra, stable=True)
            if len(chunks) > 1:
                return encoder.encode_layout(chunks, cache_budget)
    chunks = split_prompt(text, pattern, npattern, intra)
    if len(chunks) < 2:
        return tokenizer.encode(text, **encode_kwargs)
    return list(chain.from_iterable(_encode_batch_ids(backend, chunks)))


def _cuts_at(token, added_tokens):
    """Whether encoding the whole prompt matches ``token`` wherever a renderer
    put it, whatever text surrounds it: no added token contains it, and none
    can begin in the text before it and end inside it."""
    prefixes = tuple(token[:i] for i in range(1, len(token) + 1))
    return not any(
        (other != token and token in other) or other[1:].endswith(prefixes)
        for other in added_tokens
    )


class _SegmentEncoder:
    def __init__(self, plan):
        (
            self.backend,
            self.specials_added,
            self.pattern,
            self.npattern,
            self.intra,
        ) = plan
        added = self.backend.get_added_tokens_decoder()
        self.added_tokens = [t.content for t in added.values() if t.content]
        self.raw_ids = {
            t.content: i for i, t in added.items() if t.content and not t.normalized
        }
        self.max_cut_len = max(map(len, self.raw_ids), default=0)
        self.cuts = {}
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.cached_tokens = 0

    def cut_id(self, segment):
        token_id = self.raw_ids.get(segment)
        if token_id is None:
            return None
        cuts = self.cuts.get(segment)
        if cuts is None:
            cuts = self.cuts[segment] = _cuts_at(segment, self.added_tokens)
        return token_id if cuts else None

    def encode(self, segments):
        layout, run = [], []
        for segment in segments:
            if len(segment) <= self.max_cut_len:
                token_id = self.cut_id(segment)
                if token_id is not None:
                    if run:
                        layout.append("".join(run))
                        run = []
                    layout.append(token_id)
                    continue
            if segment:
                run.append(segment)
        if run:
            layout.append("".join(run))

        return self.encode_layout(layout, _SEGMENT_CACHE_MAX_TOKENS)

    def encode_layout(self, layout, budget):
        """Join cached text chunks and any literal token IDs in prompt order."""
        texts = [item for item in layout if isinstance(item, str)]
        known = {}
        with self.lock:
            for text in texts:
                ids = self.cache.get(text)
                if ids is not None:
                    self.cache.move_to_end(text)
                    known[text] = ids
        missing = list(dict.fromkeys(text for text in texts if text not in known))
        if missing:
            known.update(self._encode(missing, budget))

        ids = []
        for item in layout:
            if isinstance(item, str):
                ids.extend(known[item])
            else:
                ids.append(item)
        return ids

    def _encode(self, texts, budget):
        min_chars = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        chunks, counts = [], []
        for text in texts:
            pieces = (
                split_prompt(text, self.pattern, self.npattern, self.intra)
                if len(text) >= min_chars
                else [text]
            )
            chunks.extend(pieces)
            counts.append(len(pieces))
        chunk_ids = _encode_batch_ids(self.backend, chunks)
        encoded, start = {}, 0
        for text, count in zip(texts, counts):
            encoded[text] = tuple(chain.from_iterable(chunk_ids[start : start + count]))
            start += count

        with self.lock:
            for text, ids in encoded.items():
                if (
                    text not in self.cache
                    and 0 < len(ids) <= min(budget, _SEGMENT_CACHE_MAX_ENTRY_TOKENS)
                    # A normalizer may discard arbitrary amounts of input.
                    and len(text) <= 32 * len(ids)
                ):
                    self.cache[text] = ids
                    self.cached_tokens += len(ids)
            while self.cached_tokens > budget:
                self.cached_tokens -= len(self.cache.popitem(last=False)[1])
        return encoded


def _segment_encoder_for(tokenizer):
    try:
        return _segment_encoders[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return None
    plan = _plan_for(tokenizer)
    encoder = None if plan is None else _SegmentEncoder(plan)
    _segment_encoders[tokenizer] = encoder
    return encoder


def encode_prompt_segments(tokenizer, segments, encode_kwargs=None):
    """Drop-in for ``parallel_prompt_encode(tokenizer, "".join(segments),
    encode_kwargs)``."""
    encode_kwargs = encode_kwargs or {}
    encoder = None
    if envs.SGLANG_PARALLEL_PROMPT_ENCODE.get() and not (
        set(encode_kwargs) - {"add_special_tokens"}
    ):
        encoder = _segment_encoder_for(tokenizer)
    if (
        encoder is None
        or (encode_kwargs.get("add_special_tokens", True) and encoder.specials_added)
        or encoder.backend.truncation is not None
        or encoder.backend.padding is not None
        or encoder.backend.encode_special_tokens
    ):
        return parallel_prompt_encode(tokenizer, "".join(segments), encode_kwargs)
    return encoder.encode(segments)
