# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The baseclass of a backend for reasoner grammar-guided constrained decoding."""

import logging
from collections import OrderedDict
from concurrent.futures import Future
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from sglang.srt.environ import envs
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ErgoReasoningDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import ResponseTemplateReasoningDetector
from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_ALLOWS_TOOLS,
    ANSWER_FRAME_OFF,
)
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

from .base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)

logger = logging.getLogger(__name__)

_OPEN_ANSWER_VARIANT = "open_answer"
_THINK_BUDGET_VARIANT = "think_budget="
_TOOLS_VARIANT = "tools"
_UNFRAMED_VARIANT = "unframed"
# Arbitrary bound; budgets are a per-request knob, so only recent variants stay cached.
_BUDGET_VARIANT_CACHE_SIZE = 32


def _normalize_token_ids(raw: object) -> List[int]:
    if isinstance(raw, bool) or raw is None:
        return []
    if isinstance(raw, int):
        return [raw] if raw >= 0 else []
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [
            tid
            for tid in raw
            if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0
        ]
    return []


def _get_backend_stop_token_ids(grammar_backend: BaseGrammarBackend) -> Tuple[int, ...]:
    override = getattr(grammar_backend, "override_stop_tokens", None)
    if override is not None:
        ids = _normalize_token_ids(override)
        if ids:
            return tuple(dict.fromkeys(ids))
    tokenizer_info = getattr(grammar_backend, "_tokenizer_info", None)
    if tokenizer_info is not None:
        ids = _normalize_token_ids(getattr(tokenizer_info, "stop_token_ids", None))
        if ids:
            return tuple(dict.fromkeys(ids))
    llguidance_tok = getattr(grammar_backend, "llguidance_tokenizer", None)
    if llguidance_tok is not None:
        ids = _normalize_token_ids(getattr(llguidance_tok, "eos_token", None))
        if ids:
            return tuple(dict.fromkeys(ids))
    outlines_tok = getattr(grammar_backend, "outlines_tokenizer", None)
    if outlines_tok is not None:
        ids = _normalize_token_ids(getattr(outlines_tok, "eos_token_id", None))
        if ids:
            return tuple(dict.fromkeys(ids))
    return ()


def _collect_stop_token_ids(
    backend_stop_ids: Sequence[int],
    eos_token_ids: Optional[Iterable[int]],
    tokenizer: object,
) -> Tuple[int, ...]:
    ids: List[int] = []
    ids.extend(_normalize_token_ids(backend_stop_ids))
    ids.extend(_normalize_token_ids(eos_token_ids))
    ids.extend(_normalize_token_ids(getattr(tokenizer, "eos_token_id", None)))
    ids.extend(
        _normalize_token_ids(getattr(tokenizer, "additional_stop_token_ids", None))
    )
    return tuple(dict.fromkeys(ids))


def _mask_allows_any(vocab_mask: torch.Tensor, token_ids: Sequence[int]) -> bool:
    width = vocab_mask.shape[-1]
    if vocab_mask.dtype == torch.bool:
        # Outlines uses a boolean mask where True means masked out.
        return any(
            tid < width and not bool(vocab_mask[0, tid].item()) for tid in token_ids
        )
    return any(
        (tid // 32) < width
        and bool((int(vocab_mask[0, tid // 32].item()) >> (tid % 32)) & 1)
        for tid in token_ids
    )


def _build_text_boundary_index(
    framed_specs: Sequence[Tuple[str, str, str, str]],
    grammar_backend: BaseGrammarBackend,
    tokenizer: object,
) -> Tuple[
    Tuple[Tuple[str, str, str], ...],
    Tuple[str, ...],
    Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]],
    Optional[frozenset[int]],
    Tuple[int, ...],
]:
    text_markers = tuple(
        (open_tok + body, close_tok, kind)
        for open_tok, body, close_tok, kind in framed_specs
    )
    control_delimiters = tuple(
        dict.fromkeys(
            tok
            for open_tok, _, close_tok, _ in framed_specs
            for tok in (open_tok, close_tok)
        )
    )
    open_first_chars = frozenset(
        open_tok[0] for open_tok, _, _, _ in framed_specs if open_tok
    )
    close_last_chars = frozenset(
        close_tok[-1] for _, _, close_tok, _ in framed_specs if close_tok
    )
    suffixes = tuple(
        dict.fromkeys(
            close_tok[i:]
            for _, _, close_tok, _ in framed_specs
            for i in range(len(close_tok))
        )
    )

    by_suffix: Dict[str, List[int]] = {s: [] for s in suffixes}
    exact_by_suffix: Dict[str, List[int]] = {s: [] for s in suffixes}
    start_ids: Optional[List[int]] = None

    vocab_iter = None
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab_dict = get_vocab()
        if isinstance(vocab_dict, dict):
            vocab_iter = ((tid, piece) for piece, tid in vocab_dict.items())
    if vocab_iter is None:
        decoded_vocab = getattr(
            getattr(grammar_backend, "_tokenizer_info", None), "decoded_vocab", None
        )
        if decoded_vocab is not None:
            vocab_iter = (
                (tid, raw.decode("utf-8", errors="ignore"))
                for tid, raw in enumerate(decoded_vocab)
            )

    if vocab_iter is not None:
        start_ids = []
        for tid, piece in vocab_iter:
            if any(ch in piece for ch in open_first_chars):
                start_ids.append(tid)
            if any(ch in piece for ch in close_last_chars):
                for s in suffixes:
                    if piece.startswith(s):
                        by_suffix[s].append(tid)
                        if piece == s:
                            exact_by_suffix[s].append(tid)
    else:
        for s in suffixes:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                by_suffix[s].append(ids[0])
                exact_by_suffix[s].append(ids[0])

    close_suffix_tokens = {
        s: (tuple(by_suffix[s]), tuple(exact_by_suffix[s])) for s in suffixes
    }
    marker_start_ids = frozenset(start_ids) if start_ids is not None else None
    content_probe_ids = tuple(tokenizer.encode("a", add_special_tokens=False))
    return (
        text_markers,
        control_delimiters,
        close_suffix_tokens,
        marker_start_ids,
        content_probe_ids,
    )


class ReasonerGrammarObject(BaseGrammarObject):
    """Defers constraints until a reasoning end or native tool-start sequence."""

    def __init__(
        self,
        grammar: Optional[BaseGrammarObject],
        think_end_ids: Sequence[int],
        think_excluded_token_ids: Optional[List[int]] = None,
        max_think_tokens: int = -1,
        enable_token_filter: bool = False,
        token_filter_fn=None,
        allocate_vocab_mask_fn=None,
        move_vocab_mask_fn=None,
        apply_vocab_mask_fn=None,
        think_starts: Sequence[str] = (),
        decode: Optional[Callable[[List[int]], str]] = None,
        think_start_id: Optional[int] = None,
        tool_start_ids: Optional[List[int]] = None,
        implicit_end_id_sequences: Sequence[Sequence[int]] = (),
        text_boundary_markers: Sequence[Tuple[str, str, str]] = (),
        control_delimiters: Sequence[str] = (),
        text_close_suffix_tokens: Optional[
            Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]]
        ] = None,
        text_marker_start_ids: Optional[frozenset[int]] = None,
        content_probe_ids: Sequence[int] = (),
        backend_stop_token_ids: Sequence[int] = (),
        stop_token_ids: Sequence[int] = (),
    ):
        super().__init__()
        self.grammar = grammar
        self.think_start_id = think_start_id
        self.think_end_ids = tuple(think_end_ids)
        # Decoded openers match every tokenization the grammar admits; without any,
        # the reasoning starts at the first token.
        self.think_starts = tuple(think_starts)
        self.decode = decode
        self._think_end_matcher = TokenSequenceMatcher(self.think_end_ids)
        raw_implicit_seqs: Sequence[Sequence[int]] = (
            implicit_end_id_sequences
            if implicit_end_id_sequences
            else (
                (tool_start_ids,)
                if tool_start_ids and not text_boundary_markers
                else ()
            )
        )
        self._implicit_end_id_sequences: Tuple[Tuple[int, ...], ...] = tuple(
            dict.fromkeys(tuple(seq) for seq in raw_implicit_seqs if seq)
        )
        self.tool_start_ids = (
            tuple(tool_start_ids)
            if tool_start_ids
            else (
                self._implicit_end_id_sequences[0]
                if self._implicit_end_id_sequences
                else ()
            )
        )
        self._implicit_end_matchers = tuple(
            TokenSequenceMatcher(seq) for seq in self._implicit_end_id_sequences
        )
        self._text_boundary_markers: Tuple[Tuple[str, str, str], ...] = tuple(
            text_boundary_markers
        )
        self._text_full_markers: Tuple[Tuple[str, str], ...] = tuple(
            (body_prefix + close_tok, kind)
            for body_prefix, close_tok, kind in self._text_boundary_markers
        )
        prefixes: set[str] = set()
        for full_marker, _ in self._text_full_markers:
            for end in range(1, len(full_marker)):
                prefixes.add(full_marker[:end])
        self._text_marker_prefixes: frozenset[str] = frozenset(prefixes)
        self._max_text_prefix_len = max((len(p) for p in prefixes), default=0)
        self._text_open_first_chars: frozenset[str] = frozenset(
            full_marker[0] for full_marker, _ in self._text_full_markers if full_marker
        )
        self._control_delimiters: Tuple[str, ...] = tuple(control_delimiters)
        self._text_close_suffix_tokens: Dict[
            str, Tuple[Tuple[int, ...], Tuple[int, ...]]
        ] = text_close_suffix_tokens if text_close_suffix_tokens is not None else {}
        self._text_marker_start_ids: Optional[frozenset[int]] = text_marker_start_ids
        self._content_probe_ids: Tuple[int, ...] = tuple(content_probe_ids)
        self._has_content_close = any(
            kind == "content_close" for _, _, kind in self._text_boundary_markers
        )
        self._backend_stop_token_ids: Tuple[int, ...] = tuple(backend_stop_token_ids)
        self._stop_token_ids: Tuple[int, ...] = tuple(stop_token_ids)
        self.think_excluded_token_ids = think_excluded_token_ids
        self.max_think_tokens = max_think_tokens
        self.enable_token_filter = enable_token_filter
        self.token_filter_fn = token_filter_fn
        self.allocate_vocab_mask_fn = allocate_vocab_mask_fn
        self.move_vocab_mask_fn = move_vocab_mask_fn
        self.apply_vocab_mask_fn = apply_vocab_mask_fn

        self.tokens_in_think = -1
        self.tokens_after_end = -1
        self._matched_think_end_tokens = 0
        self._thinking_match_history: List[int] = []
        # The grammar also covers output that skips reasoning; reasoning opened by an
        # opener stays bounded by the budget and strict thinking filter.
        self.reasoning_in_grammar = False
        self._opening: List[int] = []
        self._opening_text = ""
        self._generated = 0
        # The model may skip its reasoning block: the first token either opens it
        # or starts the constrained answer, and rolling back to zero reopens the choice.
        self._awaits_opener = False
        self._opener_optional = False
        self._num_accepted = 0
        self._matched_implicit_tokens: List[int] = [0] * len(
            self._implicit_end_matchers
        )
        self._implicit_match_history: List[Tuple[int, ...]] = []
        # Unlike </think>, an implicit boundary marker (e.g. tool or response
        # channel opener) belongs to the inner grammar. Track the replay
        # separately from tokens emitted after the boundary.
        self._implicit_prefix_len = 0
        self._implicit_rejected: List[Optional[bool]] = [None] * len(
            self._implicit_end_matchers
        )
        # Rolling decoded-text buffer for markers whose delimiters or bodies may
        # split across BPE/ASCII tokenizations; stores (token_id, decoded_len) pairs.
        self._text_buf_tokens: Tuple[Tuple[int, int], ...] = ()
        self._text_buf: str = ""
        self._text_history: List[Tuple[Tuple[Tuple[int, int], ...], str]] = []
        self._first_content_step: Optional[int] = None
        self._text_probe_cache: Dict[Tuple[Tuple[int, ...], bool], bool] = {}
        self._think_blocks_stop_tokens: Optional[bool] = None

    def maybe_init_reasoning(self, reasoning: bool):
        self._matched_think_end_tokens = 0
        self._thinking_match_history.clear()
        self._matched_implicit_tokens = [0] * len(self._implicit_end_matchers)
        self._implicit_match_history.clear()
        self._implicit_prefix_len = 0
        self._text_buf_tokens = ()
        self._text_buf = ""
        self._text_history.clear()
        self._first_content_step = None
        self._num_accepted = 0
        self._opener_optional = reasoning and self.think_start_id is not None
        self._awaits_opener = self._opener_optional
        if self._awaits_opener:
            self.tokens_in_think = -1
            self.tokens_after_end = -1
        elif reasoning:
            self.tokens_in_think = 0
            self.tokens_after_end = -1
        else:
            self.tokens_in_think = -1
            self.tokens_after_end = 0

    def set_request_think_end_ids(self, think_end_ids: Sequence[int]) -> None:
        """Select one request-specific reasoning terminator before decoding."""
        token_ids = tuple(think_end_ids)
        if not token_ids:
            raise ValueError("request reasoning terminator must not be empty")
        if any(type(token_id) is not int or token_id < 0 for token_id in token_ids):
            raise ValueError("request reasoning terminator must contain token IDs")
        if self._decoding_started():
            raise RuntimeError(
                "request reasoning terminator must be selected before decoding"
            )

        self.think_end_ids = token_ids
        self._think_end_matcher = TokenSequenceMatcher(token_ids)
        self._matched_think_end_tokens = 0

    def set_reasoning_in_grammar(self) -> None:
        """Apply the grammar from the first token, as it also describes the
        reasoning."""
        if self._decoding_started():
            raise RuntimeError(
                "the grammar must cover the reasoning before decoding starts"
            )
        self.reasoning_in_grammar = True

    def continue_open_reasoning(self) -> None:
        """Start inside the reasoning block the prompt left open, rather than
        offering the optional opener; rolling back to the start stays inside it."""
        if self._decoding_started():
            raise RuntimeError(
                "the prompt's reasoning state must be applied before decoding starts"
            )
        if self._opener_optional:
            self._opener_optional = False
            self._awaits_opener = False
            self.tokens_in_think = 0

    def _decoding_started(self) -> bool:
        return (
            self.current_token is not None
            or bool(self._thinking_match_history)
            or not (
                self._awaits_opener
                or (self.tokens_in_think, self.tokens_after_end) in ((0, -1), (-1, 0))
            )
        )

    def _grammar_active(self) -> bool:
        return self.grammar is not None and (
            self.reasoning_in_grammar or self._is_generation()
        )

    def _reasoning_opened(self) -> bool:
        """Whether the output so far opens the reasoning it may skip."""
        text = self._opening_text
        return not self.think_starts or any(
            text.startswith(start) or start.startswith(text)
            for start in self.think_starts
        )

    def _opening_undecided(self) -> bool:
        text = self._opening_text
        return any(
            start.startswith(text) and start != text for start in self.think_starts
        )

    def _is_thinking(self):
        return self.tokens_in_think >= 0 and self.tokens_after_end == -1

    def _is_generation(self):
        return self.tokens_after_end >= 0

    def _has_real_content(self, text: str) -> bool:
        for delim in self._control_delimiters:
            text = text.replace(delim, "")
        return bool(text.strip())

    def _trim_buf_tokens(
        self, tokens: Tuple[Tuple[int, int], ...], drop_chars: int
    ) -> Tuple[Tuple[int, int], ...]:
        skipped = 0
        idx = 0
        while idx < len(tokens) and skipped + tokens[idx][1] <= drop_chars:
            skipped += tokens[idx][1]
            idx += 1
        return tokens[idx:]

    def _step_text_buffer(
        self, token: int
    ) -> Tuple[
        Optional[Tuple[Tuple[int, ...], str]],
        Tuple[Tuple[int, int], ...],
        str,
        str,
    ]:
        """Advance the rolling text-marker buffer by ``token``.

        Returns ``(completed, next_buf_tokens, next_buf, flushed_text)`` where
        ``completed`` is ``(candidate_token_ids, kind)`` if a full marker ended.
        """
        if (
            not self._text_buf
            and self._text_marker_start_ids is not None
            and token not in self._text_marker_start_ids
        ):
            flushed = (
                self.decode([token])
                if (
                    self._has_content_close
                    and self._first_content_step is None
                    and self.decode is not None
                )
                else ""
            )
            return None, (), "", flushed
        if self.decode is None:
            return None, (), "", ""
        piece = self.decode([token])
        combined = self._text_buf + piece
        next_tokens = (*self._text_buf_tokens, (token, len(piece)))

        best_match: Optional[Tuple[int, str, str]] = None
        for full_marker, kind in self._text_full_markers:
            pos = combined.find(full_marker)
            if pos != -1 and (best_match is None or pos < best_match[0]):
                best_match = (pos, full_marker, kind)
        if best_match is not None:
            pos, _, kind = best_match
            trimmed = self._trim_buf_tokens(next_tokens, pos)
            candidate = tuple(tid for tid, _ in trimmed)
            return (candidate, kind), (), "", combined[:pos]

        scan_start = max(0, len(combined) - self._max_text_prefix_len)
        for start in range(scan_start, len(combined)):
            if (
                combined[start] in self._text_open_first_chars
                and combined[start:] in self._text_marker_prefixes
            ):
                trimmed = self._trim_buf_tokens(next_tokens, start)
                return None, trimmed, combined[start:], combined[:start]
        return None, (), "", combined

    def _text_completion_replay(
        self, candidate: Tuple[int, ...], kind: str
    ) -> Optional[int]:
        if self.reasoning_in_grammar or self.grammar is None:
            return 0
        if self.grammar.try_accept_tokens(list(candidate)):
            return len(candidate)
        if (
            kind == "content_close"
            and self._first_content_step is not None
            and self._content_probe_ids
        ):
            # Replay a valid ASCII content token rather than an arbitrary
            # thinking token that may be a partial UTF-8 byte sequence (e.g. emoji).
            with_content = [*self._content_probe_ids, *candidate]
            if self.grammar.try_accept_tokens(with_content):
                return len(with_content)
        return None

    def _text_completion_accepted_probe(
        self, candidate: Tuple[int, ...], kind: str
    ) -> bool:
        has_content = (
            kind == "content_close"
            and self._first_content_step is not None
            and bool(self._content_probe_ids)
        )
        cache_key = (candidate, has_content)
        cached = self._text_probe_cache.get(cache_key)
        if cached is not None:
            return cached
        accepted = self.grammar.copy().try_accept_tokens(list(candidate))
        if not accepted and has_content:
            accepted = self.grammar.copy().try_accept_tokens(
                [*self._content_probe_ids, *candidate]
            )
        self._text_probe_cache[cache_key] = accepted
        return accepted

    def _enter_generation(self, implicit_prefix_len: int = 0) -> None:
        self._matched_think_end_tokens = 0
        self._matched_implicit_tokens = [0] * len(self._implicit_end_matchers)
        self._text_buf_tokens = ()
        self._text_buf = ""
        self._implicit_prefix_len = implicit_prefix_len
        self.tokens_after_end = 0

    def transfer_state(self, token: int) -> None:
        if self._is_thinking():
            previous_match = self._matched_think_end_tokens
            matched = self._think_end_matcher.advance(previous_match, token)
            previous_implicit = (
                tuple(self._matched_implicit_tokens)
                if self._implicit_end_matchers
                else ()
            )
            previous_text = (self._text_buf_tokens, self._text_buf)
            text_think_end = False
            text_replay_len: Optional[int] = None
            next_text_tokens: Tuple[Tuple[int, int], ...] = ()
            next_text_buf = ""
            flushed_text = ""
            if self._text_boundary_markers:
                completed, next_text_tokens, next_text_buf, flushed_text = (
                    self._step_text_buffer(token)
                )
                if completed is not None:
                    candidate, kind = completed
                    if kind == "think_end":
                        text_think_end = True
                    elif kind != "control" and matched != len(self._think_end_matcher):
                        text_replay_len = self._text_completion_replay(candidate, kind)
            implicit_matches = [
                matcher.advance(prev, token)
                for matcher, prev in zip(
                    self._implicit_end_matchers, self._matched_implicit_tokens
                )
            ]
            implicit_end_idx: Optional[int] = None
            if (
                matched != len(self._think_end_matcher)
                and not text_think_end
                and text_replay_len is None
            ):
                for idx, (matcher, match_len) in enumerate(
                    zip(self._implicit_end_matchers, implicit_matches)
                ):
                    if match_len == len(matcher):
                        if self._accept_implicit_end(idx):
                            implicit_end_idx = idx
                            break
                        # A constraint that cannot start with this marker (e.g. a
                        # JSON schema or named tool choice rejecting response open)
                        # keeps it as reasoning text.
                        implicit_matches[idx] = matcher.prefix_lengths[-1]
            self._thinking_match_history.append(previous_match)
            if self._implicit_end_matchers:
                self._implicit_match_history.append(previous_implicit)
            if self._text_boundary_markers:
                self._text_history.append(previous_text)
            if matched == len(self._think_end_matcher) or text_think_end:
                self._enter_generation()
            elif text_replay_len is not None:
                self._enter_generation(text_replay_len)
            elif implicit_end_idx is not None:
                self._enter_generation(
                    0
                    if self.reasoning_in_grammar
                    else len(self._implicit_end_id_sequences[implicit_end_idx])
                )
            else:
                self.tokens_in_think += previous_match + 1 - matched
                self._matched_think_end_tokens = matched
                self._matched_implicit_tokens = implicit_matches
                if self._text_boundary_markers:
                    self._text_buf_tokens = next_text_tokens
                    self._text_buf = next_text_buf
                if (
                    self._has_content_close
                    and self._first_content_step is None
                    and flushed_text
                    and self._has_real_content(flushed_text)
                ):
                    self._first_content_step = len(self._thinking_match_history) - 1
        elif self._is_generation():
            self.tokens_after_end += 1

    def _accept_implicit_end(self, idx: int) -> bool:
        return (
            self.reasoning_in_grammar
            or self.grammar is None
            or self.grammar.try_accept_tokens(
                list(self._implicit_end_id_sequences[idx])
            )
        )

    def _is_implicit_end_rejected(self, idx: int) -> bool:
        if self._implicit_rejected[idx] is None:
            # While thinking the inner grammar has consumed nothing, so a copy
            # probes its start state without touching it.
            self._implicit_rejected[idx] = not self.grammar.copy().try_accept_tokens(
                list(self._implicit_end_id_sequences[idx])
            )
        return self._implicit_rejected[idx]

    def _completes_think_end(self, token: int) -> bool:
        if self._think_end_matcher.advance(
            self._matched_think_end_tokens, token
        ) == len(self._think_end_matcher):
            return True
        if self._text_buf:
            for body_prefix, close_tok, kind in self._text_boundary_markers:
                if kind != "think_end":
                    continue
                full_marker = body_prefix + close_tok
                if len(self._text_buf) >= len(body_prefix) and full_marker.startswith(
                    self._text_buf
                ):
                    rem = full_marker[len(self._text_buf) :]
                    _, exact_ids = self._text_close_suffix_tokens.get(rem, ((), ()))
                    if token in exact_ids:
                        return True
        return False

    def _rejected_implicit_completion_tokens(self) -> List[int]:
        if self.reasoning_in_grammar or self.grammar is None:
            return []
        blocked: List[int] = []
        if self._text_buf:
            buf_token_ids = tuple(tid for tid, _ in self._text_buf_tokens)
            for body_prefix, close_tok, kind in self._text_boundary_markers:
                if kind in ("think_end", "control"):
                    continue
                full_marker = body_prefix + close_tok
                if len(self._text_buf) < len(body_prefix) or not full_marker.startswith(
                    self._text_buf
                ):
                    continue
                rem = full_marker[len(self._text_buf) :]
                all_ids, exact_ids = self._text_close_suffix_tokens.get(rem, ((), ()))
                if not all_ids:
                    continue
                accepted = bool(exact_ids) and self._text_completion_accepted_probe(
                    (*buf_token_ids, exact_ids[0]), kind
                )
                to_block = (
                    tuple(tid for tid in all_ids if tid not in exact_ids)
                    if accepted
                    else all_ids
                )
                for tid in to_block:
                    if not self._completes_think_end(tid) and tid not in blocked:
                        blocked.append(tid)
        for idx, (seq, matched) in enumerate(
            zip(self._implicit_end_id_sequences, self._matched_implicit_tokens)
        ):
            if matched != len(seq) - 1:
                continue
            final_token = seq[-1]
            if self._completes_think_end(final_token):
                continue
            if self._is_implicit_end_rejected(idx) and final_token not in blocked:
                blocked.append(final_token)
        return blocked

    def _blocks_think_stop_tokens(self, vocab_mask: torch.Tensor) -> bool:
        if (
            not self._stop_token_ids
            or not self._backend_stop_token_ids
            or self.reasoning_in_grammar
            or self.grammar is None
        ):
            return False
        if self._think_blocks_stop_tokens is None:
            # Probe the inner grammar's initial mask (uniform across XGrammar,
            # LLGuidance, and Outlines, where try_accept_tokens rejects terminal
            # EOS transitions even when fill_vocab_mask allows them).
            if vocab_mask.dtype == torch.bool:
                probe = torch.zeros(
                    (1, vocab_mask.shape[-1]),
                    dtype=torch.bool,
                    device=vocab_mask.device,
                )
            else:
                probe = torch.full(
                    (1, vocab_mask.shape[-1]),
                    -1,
                    dtype=vocab_mask.dtype,
                    device=vocab_mask.device,
                )
            self.grammar.fill_vocab_mask(probe, 0)
            self._think_blocks_stop_tokens = not _mask_allows_any(
                probe, self._backend_stop_token_ids
            )
        return self._think_blocks_stop_tokens

    def rollback_state(self):
        if self._num_accepted > 0:
            self._num_accepted -= 1
        if self._is_thinking():
            if self._thinking_match_history:
                previous_match = self._thinking_match_history.pop()
                self.tokens_in_think -= (
                    previous_match + 1 - self._matched_think_end_tokens
                )
                self._matched_think_end_tokens = previous_match
                if self._implicit_end_matchers:
                    self._matched_implicit_tokens = list(
                        self._implicit_match_history.pop()
                    )
                if self._text_boundary_markers:
                    self._text_buf_tokens, self._text_buf = self._text_history.pop()
                if (
                    self._first_content_step is not None
                    and len(self._thinking_match_history) <= self._first_content_step
                ):
                    self._first_content_step = None
        elif self._is_generation():
            if self.tokens_after_end == 0:
                if self._thinking_match_history:
                    self.tokens_after_end = -1
                    self._matched_think_end_tokens = self._thinking_match_history.pop()
                    if self._implicit_end_matchers:
                        self._matched_implicit_tokens = list(
                            self._implicit_match_history.pop()
                        )
                    if self._text_boundary_markers:
                        self._text_buf_tokens, self._text_buf = self._text_history.pop()
                    if (
                        self._first_content_step is not None
                        and len(self._thinking_match_history)
                        <= self._first_content_step
                    ):
                        self._first_content_step = None
                    self._implicit_prefix_len = 0
            elif self.tokens_after_end > 0:
                self.tokens_after_end -= 1
        if self._opener_optional and self._num_accepted == 0:
            self.maybe_init_reasoning(True)

    def accept_token(self, token: int):
        # Track the last accepted token on the wrapper itself (mirroring
        # XGrammarGrammar.accept_token). Disaggregation's process_prebuilt uses
        # `grammar.current_token is None` to detect a retracted request whose
        # token was already accepted and must not be re-accepted. Without this,
        # a ReasonerGrammarObject's current_token stays None forever (the inner
        # grammar's is updated, not the wrapper's), so the guard never fires and
        # the token is accepted twice -> "Tokens not accepted" -> FINISH_ABORT.
        self.current_token = token
        if self._awaits_opener:
            self._awaits_opener = False
            if token == self.think_start_id:
                self.tokens_in_think = 0
            else:
                self.tokens_after_end = 0
        self._num_accepted += 1
        if self._grammar_active():
            self.grammar.accept_token(token)
        if self.reasoning_in_grammar:
            if (
                self.think_starts
                and self._generated == len(self._opening)
                and self._opening_undecided()
            ):
                self._opening.append(token)
                self._opening_text = self.decode(self._opening)
            self._generated += 1
        self.transfer_state(token)

    def is_terminated(self):
        if self._grammar_active():
            return self.grammar.is_terminated()
        return False

    def rollback(self, k):
        if self.grammar is not None:
            if self.reasoning_in_grammar:
                steps_after = k
            else:
                steps_after = min(k, max(0, self.tokens_after_end))
                if self._is_generation() and k > self.tokens_after_end:
                    # Undo the whole marker replay even when only its last token is
                    # rolled back; re-accepting that token replays it exactly once.
                    steps_after += self._implicit_prefix_len
            if steps_after > 0:
                self.grammar.rollback(steps_after)
        if self.reasoning_in_grammar:
            self._generated -= k
            if len(self._opening) > self._generated:
                del self._opening[self._generated :]
                self._opening_text = self.decode(self._opening)
        for _ in range(k):
            self.rollback_state()

    def _can_think_more(self):
        return (
            self.max_think_tokens < 0
            or self.tokens_in_think + self._matched_think_end_tokens
            < self.max_think_tokens
        )

    def _do_token_filter(
        self, vocab_mask, token_ids, idx, is_allowed=True, reset_vocab_mask=True
    ):
        if self.token_filter_fn is not None:
            self.token_filter_fn(
                vocab_mask,
                token_ids,
                idx,
                is_allowed,
                reset_vocab_mask=reset_vocab_mask,
            )

    def _filter_reasoning_in_grammar(self, vocab_mask: torch.Tensor, idx: int):
        # Budget and strict filters can narrow, but never widen, the grammar mask.
        if self._can_think_more():
            if self.think_excluded_token_ids is not None:
                self._do_token_filter(
                    vocab_mask,
                    self.think_excluded_token_ids,
                    idx,
                    is_allowed=False,
                    reset_vocab_mask=False,
                )
            return
        token = self.think_end_ids[self._matched_think_end_tokens]
        if (int(vocab_mask[idx, token // 32]) >> (token % 32)) & 1:
            self._do_token_filter(vocab_mask, [token], idx, is_allowed=True)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        if self._awaits_opener:
            if self.grammar is not None:
                self.grammar.fill_vocab_mask(vocab_mask, idx)
                self.token_filter_fn(
                    vocab_mask,
                    [self.think_start_id],
                    idx,
                    is_allowed=True,
                    reset_vocab_mask=False,
                )
            return
        if self.reasoning_in_grammar and self.grammar is not None:
            self.grammar.fill_vocab_mask(vocab_mask, idx)
            if (
                self._is_thinking()
                and self.enable_token_filter
                and self._reasoning_opened()
            ):
                self._filter_reasoning_in_grammar(vocab_mask, idx)
            return
        if self._is_thinking():
            extra_blocked = self._rejected_implicit_completion_tokens()
            if self._blocks_think_stop_tokens(vocab_mask):
                for token_id in self._stop_token_ids:
                    if token_id not in extra_blocked and not self._completes_think_end(
                        token_id
                    ):
                        extra_blocked.append(token_id)
            if self.enable_token_filter:
                if self._can_think_more():
                    if self.think_excluded_token_ids is not None:
                        excluded = (
                            self.think_excluded_token_ids
                            if not extra_blocked
                            else list(
                                dict.fromkeys(
                                    [*self.think_excluded_token_ids, *extra_blocked]
                                )
                            )
                        )
                        self._do_token_filter(
                            vocab_mask,
                            excluded,
                            idx,
                            is_allowed=False,
                        )
                        return
                else:
                    self._do_token_filter(
                        vocab_mask,
                        [self.think_end_ids[self._matched_think_end_tokens]],
                        idx,
                        is_allowed=True,
                    )
                    return
            if extra_blocked:
                # Prevent markers the inner grammar rejects from ending reasoning
                # in the parser, and prevent early EOS before mandatory constrained
                # output has started.
                self._do_token_filter(
                    vocab_mask,
                    extra_blocked,
                    idx,
                    is_allowed=False,
                    reset_vocab_mask=False,
                )
            return
        if self._is_generation() and self.grammar is not None:
            self.grammar.fill_vocab_mask(vocab_mask, idx)

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        if self.grammar is not None:
            return self.grammar.allocate_vocab_mask(vocab_size, batch_size, device)
        if self.allocate_vocab_mask_fn is not None:
            return self.allocate_vocab_mask_fn(vocab_size, batch_size, device)
        return None

    def move_vocab_mask(self, vocab_mask, device):
        if self.grammar is not None:
            return self.grammar.move_vocab_mask(vocab_mask, device)
        if self.move_vocab_mask_fn is not None:
            return self.move_vocab_mask_fn(vocab_mask, device)
        return vocab_mask

    @property
    def apply_vocab_mask(self):
        if self.grammar is not None:
            return self.grammar.apply_vocab_mask
        return self.apply_vocab_mask_fn

    def copy(self):
        new_obj = type(self)(
            grammar=self.grammar.copy() if self.grammar is not None else None,
            think_end_ids=self.think_end_ids,
            think_excluded_token_ids=self.think_excluded_token_ids,
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self.token_filter_fn,
            allocate_vocab_mask_fn=self.allocate_vocab_mask_fn,
            move_vocab_mask_fn=self.move_vocab_mask_fn,
            apply_vocab_mask_fn=self.apply_vocab_mask_fn,
            think_starts=self.think_starts,
            decode=self.decode,
            think_start_id=self.think_start_id,
            tool_start_ids=list(self.tool_start_ids) if self.tool_start_ids else None,
            implicit_end_id_sequences=self._implicit_end_id_sequences,
            text_boundary_markers=self._text_boundary_markers,
            control_delimiters=self._control_delimiters,
            text_close_suffix_tokens=self._text_close_suffix_tokens,
            text_marker_start_ids=self._text_marker_start_ids,
            content_probe_ids=self._content_probe_ids,
            backend_stop_token_ids=self._backend_stop_token_ids,
            stop_token_ids=self._stop_token_ids,
        )
        new_obj._awaits_opener = self._awaits_opener
        new_obj._opener_optional = self._opener_optional
        new_obj._num_accepted = self._num_accepted
        new_obj.tokens_in_think = self.tokens_in_think
        new_obj.tokens_after_end = self.tokens_after_end
        new_obj._matched_think_end_tokens = self._matched_think_end_tokens
        new_obj._thinking_match_history = list(self._thinking_match_history)
        new_obj._matched_implicit_tokens = list(self._matched_implicit_tokens)
        new_obj._implicit_match_history = list(self._implicit_match_history)
        new_obj._implicit_prefix_len = self._implicit_prefix_len
        new_obj._implicit_rejected = list(self._implicit_rejected)
        new_obj._text_buf_tokens = self._text_buf_tokens
        new_obj._text_buf = self._text_buf
        new_obj._text_history = list(self._text_history)
        new_obj._first_content_step = self._first_content_step
        new_obj._text_probe_cache = dict(self._text_probe_cache)
        new_obj._think_blocks_stop_tokens = self._think_blocks_stop_tokens
        new_obj._finished = self._finished
        new_obj.current_token = self.current_token
        new_obj.reasoning_in_grammar = self.reasoning_in_grammar
        new_obj._opening = list(self._opening)
        new_obj._opening_text = self._opening_text
        new_obj._generated = self._generated
        return new_obj

    def memory_size_bytes(self) -> Optional[int]:
        if self.grammar is None:
            return 0  # the wrapper alone holds no compiled artifact
        return self.grammar.memory_size_bytes()

    @property
    def finished(self):
        if self.grammar is not None:
            return self.grammar.finished
        return self._finished

    @finished.setter
    def finished(self, finished):
        if self.grammar is not None:
            self.grammar.finished = finished
        else:
            self._finished = finished


class ErgoReasonerGrammarObject(ReasonerGrammarObject):
    def __init__(self, *args, think_open_id: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.think_open_id = think_open_id
        self._block_start = self._grammar_tokens = 0
        self._reopen_stack: List[Tuple[int, int, int]] = []
        self._grammar_steps: List[bool] = []

    def maybe_init_reasoning(self, reasoning: bool):
        super().maybe_init_reasoning(reasoning)
        self._block_start = self._grammar_tokens = 0
        self._reopen_stack, self._grammar_steps = [], []

    def _block_is_empty(self) -> bool:
        t0 = self._block_start + len(self._opening)
        no_end = not self._matched_think_end_tokens
        return self._is_thinking() and no_end and self.tokens_in_think == t0

    def _grammar_allows_reopen(self, token: int) -> bool:
        g, c, b = self.grammar, type(self.grammar), BaseGrammarObject
        if g.is_terminated():
            return False
        no_try = c.try_accept_tokens is b.try_accept_tokens
        if self.tokens_in_think >= 0 and (not self._grammar_tokens or no_try):
            return True
        if no_try or c.rollback is b.rollback:
            return False
        prev = g.current_token
        if not g.try_accept_tokens([token]):
            return False
        g.rollback(1)
        g.current_token = prev
        return True

    def transfer_state(self, token: int) -> None:
        can = self._is_generation() and token == self.think_open_id
        if can and not self.is_terminated():
            s = (self.tokens_in_think, self.tokens_after_end, self._block_start)
            self._reopen_stack.append(s)
            self.tokens_in_think = self._block_start = max(0, self.tokens_in_think)
            self.tokens_after_end = -1
            self._matched_think_end_tokens = 0
            self._matched_implicit_tokens = [0] * len(self._implicit_end_matchers)
            return
        super().transfer_state(token)

    def rollback_state(self):
        if self._is_thinking() and self._reopen_stack and self._block_is_empty():
            s = self._reopen_stack.pop()
            self.tokens_in_think, self.tokens_after_end, self._block_start = s
            self._matched_think_end_tokens = 0
            self._matched_implicit_tokens = [0] * len(self._implicit_end_matchers)
            return
        super().rollback_state()

    def accept_token(self, token: int):
        if self.grammar is not None and not self.reasoning_in_grammar:
            can_re = self._is_generation() and token == self.think_open_id
            if can_re and self._grammar_allows_reopen(token):
                self.current_token = token
                self._grammar_steps.append(False)
                self.transfer_state(token)
                return
            active = self._grammar_active()
            super().accept_token(token)
            self._grammar_steps.append(active)
            self._grammar_tokens += int(active)
            return
        super().accept_token(token)

    def rollback(self, k):
        if self.grammar is not None and not self.reasoning_in_grammar:
            n = min(k, len(self._grammar_steps))
            steps = sum(self._grammar_steps.pop() for _ in range(n))
            self._grammar_tokens -= steps
            if self._is_generation() and k > self.tokens_after_end:
                steps += self._implicit_prefix_len
            if steps > 0:
                self.grammar.rollback(steps)
            for _ in range(k):
                self.rollback_state()
            return
        super().rollback(k)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        super().fill_vocab_mask(vocab_mask, idx)
        if self._is_generation() and (oid := self.think_open_id) is not None:
            mtt, g, t = self.max_think_tokens, self.grammar, self.tokens_in_think
            if self.enable_token_filter and 0 <= mtt <= max(0, t):
                self._do_token_filter(vocab_mask, [oid], idx, False, g is None)
            elif g is not None and t >= 0 and not self._grammar_tokens:
                if not self.reasoning_in_grammar and not g.is_terminated():
                    self._do_token_filter(vocab_mask, [oid], idx, True, False)
            return
        if self.enable_token_filter and self._block_is_empty():
            if self._can_think_more():
                reset = self.grammar is None and self.think_excluded_token_ids is None
                ends = list(self.think_end_ids)
                self._do_token_filter(vocab_mask, ends, idx, False, reset)

    def copy(self):
        n = super().copy()
        n.think_open_id, n._block_start = self.think_open_id, self._block_start
        n._grammar_tokens, n._reopen_stack = self._grammar_tokens, [*self._reopen_stack]
        n._grammar_steps = [*self._grammar_steps]
        return n


class ReasonerGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        grammar_backend: BaseGrammarBackend,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        enable_strict_thinking: bool = False,
        cache_limit_bytes: Optional[int] = None,
        eos_token_ids: Optional[Iterable[int]] = None,
    ):
        # This wrapper owns the cache the scheduler fills, so it takes the
        # wrapped backend's budget unless given one explicitly.
        if cache_limit_bytes is None:
            cache_limit_bytes = getattr(grammar_backend, "cache_limit_bytes", None)
        super().__init__(cache_limit_bytes=cache_limit_bytes)
        self.grammar_backend = grammar_backend
        self._budget_variant_keys: OrderedDict[Tuple[str, str], None] = OrderedDict()
        think_end_ids = reasoning_parser.detector.get_think_end_token_ids(tokenizer)
        if not think_end_ids:
            raise ValueError(
                f"think_end_token '{reasoning_parser.detector.think_end_token}' "
                f"could not be encoded by the tokenizer."
            )
        self.think_end_ids = think_end_ids
        detector = reasoning_parser.detector
        # Answering without a reasoning block needs the opening token added to
        # the grammar's mask, which only token-filter backends can do.
        self.think_start_id = (
            detector.get_optional_think_start_token_id(tokenizer)
            if self.grammar_backend.is_support_token_filter
            and isinstance(detector, BaseReasoningFormatDetector)
            else None
        )
        self.think_starts = ()
        if isinstance(detector, ResponseTemplateReasoningDetector):
            self.think_starts = tuple(detector.message_start_think_openers)
        self._decode = lambda token_ids: tokenizer.decode(
            token_ids, skip_special_tokens=False, spaces_between_special_tokens=False
        )
        tool_start_token = getattr(detector, "tool_start_token", None)
        get_implicit_end_tokens = getattr(detector, "get_implicit_end_tokens", None)
        if callable(get_implicit_end_tokens):
            implicit_end_tokens = tuple(get_implicit_end_tokens())
        elif tool_start_token and not getattr(
            detector, "tool_start_at_line_start", False
        ):
            # A token mask cannot see line starts, so a line-anchored marker would end
            # thinking where the reasoning parser does not.
            implicit_end_tokens = (tool_start_token,)
        else:
            implicit_end_tokens = ()
        framed_marker_texts: set[str] = set()
        self._text_boundary_markers: Tuple[Tuple[str, str, str], ...] = ()
        self._control_delimiters: Tuple[str, ...] = ()
        self._text_close_suffix_tokens: Dict[
            str, Tuple[Tuple[int, ...], Tuple[int, ...]]
        ] = {}
        self._text_marker_start_ids: Optional[frozenset[int]] = None
        self._content_probe_ids: Tuple[int, ...] = ()
        get_framed = getattr(detector, "get_framed_boundary_markers", None)
        if callable(get_framed) and callable(getattr(tokenizer, "decode", None)):
            framed_specs = tuple(get_framed())
            if framed_specs:
                (
                    self._text_boundary_markers,
                    self._control_delimiters,
                    self._text_close_suffix_tokens,
                    self._text_marker_start_ids,
                    self._content_probe_ids,
                ) = _build_text_boundary_index(
                    framed_specs, self.grammar_backend, tokenizer
                )
                framed_marker_texts = {
                    open_tok + body + close_tok
                    for open_tok, body, close_tok, _ in framed_specs
                }
        implicit_end_id_sequences: List[Tuple[int, ...]] = []
        self.tool_start_ids = None
        for marker in implicit_end_tokens:
            marker_ids = tokenizer.encode(marker, add_special_tokens=False)
            if not marker_ids:
                label = (
                    "tool_start_token"
                    if marker == tool_start_token
                    else "implicit_end_token"
                )
                raise ValueError(
                    f"{label} '{marker}' could not be encoded by the tokenizer."
                )
            marker_tuple = tuple(marker_ids)
            if marker == tool_start_token and self.tool_start_ids is None:
                self.tool_start_ids = list(marker_tuple)
            if (
                marker not in framed_marker_texts
                and marker_tuple not in implicit_end_id_sequences
            ):
                implicit_end_id_sequences.append(marker_tuple)
        self.implicit_end_id_sequences = tuple(implicit_end_id_sequences)
        self._backend_stop_token_ids = _get_backend_stop_token_ids(self.grammar_backend)
        self._stop_token_ids = _collect_stop_token_ids(
            self._backend_stop_token_ids, eos_token_ids, tokenizer
        )
        self._enable_strict_thinking = enable_strict_thinking
        is_ergo = isinstance(detector, ErgoReasoningDetector)
        cls = ErgoReasonerGrammarObject if is_ergo else ReasonerGrammarObject
        self._grammar_object_cls = cls
        proto = getattr(tokenizer, "control_protocol", None) if is_ergo else None
        self._think_open_id = getattr(proto, "reasoning_open_id", None)
        self._answer_frame = reasoning_parser.detector.get_answer_frame()
        if self._answer_frame is not None:
            self.grammar_backend.reserve_framing_tokens(
                self._answer_frame.framing_token_ids()
            )
        self.think_excluded_token_ids = self._get_think_excluded_token_ids(
            reasoning_parser, tokenizer
        )
        self.max_think_tokens = envs.SGLANG_MAX_THINK_TOKENS.get()
        self.enable_token_filter = self.enable_strict_thinking and (
            self.think_excluded_token_ids is not None or self.max_think_tokens >= 0
        )
        if (
            self.enable_token_filter
            and not self.grammar_backend.is_support_token_filter
        ):
            raise ValueError(
                "Strict reasoning format requested but the grammar backend does not "
                "support token filtering. Use a grammar backend that supports token "
                "filtering (e.g., xgrammar) or disable strict reasoning mode."
            )
        self._token_filter_fn = self.grammar_backend.set_token_filter

    def _get_think_excluded_token_ids(
        self,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    ) -> Optional[List[int]]:
        excluded_ids = []
        if not self.enable_strict_thinking:
            return None
        detector = reasoning_parser.detector
        get_excluded_ids = getattr(detector, "get_think_excluded_token_ids", None)
        if get_excluded_ids is not None:
            # A detector framing by token ids names them; no text encodes to them.
            return get_excluded_ids(tokenizer) or None
        if not detector.think_excluded_tokens:
            return None
        for token in detector.think_excluded_tokens:
            new_ids = tokenizer.encode(token, add_special_tokens=False)
            if not new_ids:
                raise ValueError(
                    f"think_excluded_token '{token}' could not be encoded by the "
                    f"tokenizer. All excluded tokens must be encodable for strict "
                    f"reasoning mode to function correctly."
                )
            excluded_ids += new_ids
        return excluded_ids

    def _make_grammar_object(
        self, grammar: Optional[BaseGrammarObject], reasoning: bool
    ) -> ReasonerGrammarObject:
        mask_fns = {}
        if grammar is None:
            # Without an inner grammar the object masks through the backend;
            # only backends with token filtering define these.
            mask_fns = dict(
                allocate_vocab_mask_fn=self.grammar_backend.allocate_vocab_mask,
                move_vocab_mask_fn=self.grammar_backend.move_vocab_mask,
                apply_vocab_mask_fn=self.grammar_backend.apply_vocab_mask,
            )
        if self._grammar_object_cls is ErgoReasonerGrammarObject:
            mask_fns["think_open_id"] = self._think_open_id
        obj = self._grammar_object_cls(
            grammar=grammar,
            think_end_ids=self.think_end_ids,
            think_excluded_token_ids=self.think_excluded_token_ids,
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self._token_filter_fn,
            think_starts=self.think_starts,
            decode=self._decode,
            think_start_id=self.think_start_id,
            tool_start_ids=self.tool_start_ids,
            implicit_end_id_sequences=self.implicit_end_id_sequences,
            text_boundary_markers=self._text_boundary_markers,
            control_delimiters=self._control_delimiters,
            text_close_suffix_tokens=self._text_close_suffix_tokens,
            text_marker_start_ids=self._text_marker_start_ids,
            content_probe_ids=self._content_probe_ids,
            backend_stop_token_ids=self._backend_stop_token_ids,
            stop_token_ids=self._stop_token_ids,
            **mask_fns,
        )
        obj.maybe_init_reasoning(reasoning)
        return obj

    def init_strict_reasoning_grammar(
        self, reasoning: bool
    ) -> Optional[BaseGrammarObject]:
        """Create a grammar object for strict token filtering only (no inner grammar)."""
        if not self.enable_strict_thinking:
            return None
        return self._make_grammar_object(None, reasoning)

    def get_request_grammar_key(
        self,
        key: Tuple[str, str],
        *,
        input_ids: Sequence[int],
        thinking_budget: Optional[int],
        answer_frame: Optional[str] = None,
    ) -> Tuple[str, str]:
        key_type, key_string = key
        if not self._is_framed(key_type):
            return key
        if answer_frame == ANSWER_FRAME_OFF:
            return (f"{key_type}:{_UNFRAMED_VARIANT}", key_string)
        if self._answer_frame.ends_in_open_answer_block(input_ids):
            return (f"{key_type}:{_OPEN_ANSWER_VARIANT}", key_string)
        variants = [_TOOLS_VARIANT] if answer_frame == ANSWER_FRAME_ALLOWS_TOOLS else []
        # Mirrors the strict wrapper, which applies a request budget only while filtering.
        if self.enable_token_filter and thinking_budget is not None:
            budget = max(thinking_budget, -1)
            if budget != max(self.max_think_tokens, -1):
                variants.append(f"{_THINK_BUDGET_VARIANT}{budget}")
        if not variants:
            return key
        return (f"{key_type}:{','.join(variants)}", key_string)

    def _is_framed(self, key_type: str) -> bool:
        return (
            self._answer_frame is not None
            and key_type in self._answer_frame.framed_key_types
        )

    def get_cached_or_future_value(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> Tuple[BaseGrammarObject | Future[BaseGrammarObject], bool]:
        if key in self._budget_variant_keys:
            self._budget_variant_keys.move_to_end(key)
        return super().get_cached_or_future_value(key, require_reasoning)

    def set_cache(self, key: Tuple[str, str], value: BaseGrammarObject):
        super().set_cache(key, value)
        if _THINK_BUDGET_VARIANT not in key[0]:
            return
        self._budget_variant_keys[key] = None
        self._budget_variant_keys.move_to_end(key)
        while len(self._budget_variant_keys) > _BUDGET_VARIANT_CACHE_SIZE:
            evicted, _ = self._budget_variant_keys.popitem(last=False)
            self.discard_cache(evicted)

    def reset(self):
        super().reset()
        self._budget_variant_keys.clear()
        # /flush_cache must reach the wrapped backend too: with a reasoning
        # parser configured, the xgrammar compiler cache lives there.
        self.grammar_backend.reset()

    def _init_value_dispatch(
        self, key: Tuple[str, str], reasoning: bool
    ) -> Optional[BaseGrammarObject]:
        key_type, _, variant = key[0].partition(":")
        key = (key_type, key[1])
        ret = self.grammar_backend._init_value_dispatch(key, reasoning)
        if ret is None or isinstance(ret, InvalidGrammarObject):
            return ret
        if key[0] == "full_assistant_ebnf":
            return ret
        if self._is_framed(key[0]) and variant != _UNFRAMED_VARIANT:
            # The frame delimits thinking by message kind, so it owns the whole
            # turn; strict thinking only caps the thinking message.
            framed = self._frame_answer(ret, variant)
            if framed is not None:
                return framed
        if (
            not self.enable_strict_thinking
            and key[0] == "structural_tag"
            and self._answer_frame is not None
            and self._answer_frame.owns_turn(key[1])
        ):
            return ret
        return self._make_grammar_object(ret, reasoning)

    def _frame_answer(
        self, grammar: BaseGrammarObject, variant: str
    ) -> Optional[BaseGrammarObject]:
        variants = variant.split(",") if variant else []
        in_answer_block = _OPEN_ANSWER_VARIANT in variants
        budget = next(
            (v for v in variants if v.startswith(_THINK_BUDGET_VARIANT)), None
        )
        if budget is not None:
            max_think_tokens = int(budget.removeprefix(_THINK_BUDGET_VARIANT))
        elif self.enable_strict_thinking:
            max_think_tokens = self.max_think_tokens
        else:
            max_think_tokens = -1
        return self.grammar_backend.compile_framed_grammar(
            grammar,
            lambda content: self._answer_frame.structural_tag(
                content,
                in_answer_block=in_answer_block,
                max_think_tokens=max_think_tokens,
                allows_tools=_TOOLS_VARIANT in variants,
            ),
        )
