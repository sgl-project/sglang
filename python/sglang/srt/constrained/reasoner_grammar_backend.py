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
import os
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
# Tokens that start an implicit end, their concatenated text, and match offset.
_Spelling = Tuple[Tuple[int, ...], str, int]


def _build_implicit_end_vocab(
    grammar_backend: BaseGrammarBackend,
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    implicit_end_texts: Sequence[str],
) -> Tuple[Optional[frozenset[int]], Dict[int, str], Dict[str, Tuple[int, ...]]]:
    """Precompute implicit-end start tokens, pieces, and finisher tokens."""
    pieces: Dict[int, str] = {}
    finishers_by_suffix: Dict[str, List[int]] = {}
    if not implicit_end_texts:
        return frozenset(), pieces, {}
    suffixes = tuple(
        dict.fromkeys(text[i:] for text in implicit_end_texts for i in range(len(text)))
    )
    prefixes = tuple(
        dict.fromkeys(
            text[:i] for text in implicit_end_texts for i in range(1, len(text))
        )
    )
    first_bytes = frozenset(
        b for text in implicit_end_texts for b in text.encode("utf-8")
    )
    end_bytes = tuple(text.encode("utf-8") for text in implicit_end_texts)
    token_items: Optional[Iterable[Tuple[int, str]]] = None
    tokenizer_info = getattr(grammar_backend, "_tokenizer_info", None)
    if tokenizer_info is not None and hasattr(tokenizer_info, "decoded_vocab"):
        token_items = (
            (tid, raw.decode("utf-8", errors="replace"))
            for tid, raw in enumerate(tokenizer_info.decoded_vocab)
            if raw
            and (
                raw[0] in first_bytes
                or raw[-1] in first_bytes
                or any(eb in raw for eb in end_bytes)
            )
        )
    elif hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
        vocab = tokenizer.get_vocab()
        if isinstance(vocab, dict) and vocab:
            ids = list(vocab.values())
            if hasattr(tokenizer, "batch_decode"):
                decoded = tokenizer.batch_decode(
                    [[tid] for tid in ids],
                    skip_special_tokens=False,
                    spaces_between_special_tokens=False,
                )
            else:
                decoded = [
                    tokenizer.decode(
                        [tid],
                        skip_special_tokens=False,
                        spaces_between_special_tokens=False,
                    )
                    for tid in ids
                ]
            token_items = zip(ids, decoded)
    if token_items is None:
        for text in implicit_end_texts:
            for start in range(1, len(text)):
                ids = tokenizer.encode(text[start:], add_special_tokens=False)
                if len(ids) == 1:
                    finishers_by_suffix.setdefault(text[start:], []).append(ids[0])
        return (
            None,
            pieces,
            {k: tuple(dict.fromkeys(v)) for k, v in finishers_by_suffix.items()},
        )
    start_ids: set[int] = set()
    for tid, text in token_items:
        if not text:
            continue
        has_prefix_tail = any(text.endswith(pre) for pre in prefixes)
        has_full_end = any(end in text for end in implicit_end_texts)
        if has_prefix_tail or has_full_end:
            start_ids.add(tid)
        matched = [suf for suf in suffixes if text.startswith(suf)]
        if has_full_end:
            for end in implicit_end_texts:
                if end in text and not text.startswith(end):
                    matched.append(end)
        if has_prefix_tail or matched or any(text in end for end in implicit_end_texts):
            pieces[tid] = text
            for suf in matched:
                finishers_by_suffix.setdefault(suf, []).append(tid)
    return (
        frozenset(start_ids),
        pieces,
        {k: tuple(dict.fromkeys(v)) for k, v in finishers_by_suffix.items()},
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
        extra_tool_start_ids: Sequence[Sequence[int]] = (),
        implicit_end_texts: Sequence[str] = (),
        implicit_end_pieces: Optional[Dict[int, str]] = None,
        implicit_end_finishers: Optional[Dict[str, Sequence[int]]] = None,
        implicit_end_start_ids: Optional[frozenset[int]] = None,
        unchecked_end_probe: Sequence[int] = (),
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
        self.tool_start_ids = tuple(tool_start_ids or ())
        self.extra_tool_start_ids = tuple(
            tuple(ids) for ids in extra_tool_start_ids if ids
        )
        self._implicit_end_ids: Tuple[Tuple[int, ...], ...] = tuple(
            seq for seq in (self.tool_start_ids, *self.extra_tool_start_ids) if seq
        )
        # The last implicit end may instead be the closer of an answer given without
        # ending the thinking, which the grammar never saw. It stays thinking, and
        # is masked unless the grammar admits the probe: free text with that closer.
        self._unchecked_end_probe = tuple(unchecked_end_probe)
        self._unchecked_end = (
            len(self._implicit_end_ids) - 1 if self._unchecked_end_probe else None
        )
        self._implicit_end_matchers = [
            TokenSequenceMatcher(seq) for seq in self._implicit_end_ids
        ]
        # The text of each implicit end, which the reasoning parser matches in any
        # tokenization: a channel name split in two or a marker token written out.
        # Another spelling is matched when its tokens decode to exactly that text.
        self.implicit_end_texts = tuple(implicit_end_texts)
        self._respelling_cap = (
            max(len(text.encode()) for text in self.implicit_end_texts)
            if decode is not None
            and len(self.implicit_end_texts) == len(self._implicit_end_ids)
            and self.implicit_end_texts
            else 0
        )
        self._implicit_end_first_ids = frozenset(
            seq[0] for seq in self._implicit_end_ids
        )
        # Shared by the backend's objects: each token's text if it occurs in or
        # finishes an implicit end, else "", finisher tokens by suffix, and the
        # precomputed set of token IDs that can start an implicit end from idle.
        self._implicit_end_pieces = (
            {} if implicit_end_pieces is None else implicit_end_pieces
        )
        self._implicit_end_finishers: Dict[str, Tuple[int, ...]] = {
            suf: (tids,) if isinstance(tids, int) else tuple(tids)
            for suf, tids in (implicit_end_finishers or {}).items()
        }
        self._implicit_end_start_ids = implicit_end_start_ids
        self._implicit_end_prefixes = frozenset(
            text[:i] for text in self.implicit_end_texts for i in range(1, len(text))
        )
        # Matched prefix of each encoded implicit end, and the latest run of
        # tokens with its text that starts one, if any.
        self._implicit_end_idle: Tuple[Tuple[int, ...], Optional[_Spelling]] = (
            (0,) * len(self._implicit_end_matchers),
            None,
        )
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
        self._implicit_end_state = self._implicit_end_idle
        # Immutable states, so recording one per thinking token copies nothing.
        self._implicit_end_history: List[
            Tuple[Tuple[int, ...], Optional[_Spelling]]
        ] = []
        # Unlike </think>, a tool/channel-start marker belongs to the inner grammar.
        # Track the replay separately from tokens emitted after the boundary.
        self._tool_start_prefix_len = 0
        self._implicit_end_rejected: List[Optional[bool]] = [None] * len(
            self._implicit_end_matchers
        )
        # Whether the inner grammar rejects each respelling probed for the mask.
        self._respelling_rejected: Dict[Tuple[int, Tuple[int, ...]], bool] = {}
        self._idle_rejected: Optional[List[int]] = None

    def maybe_init_reasoning(self, reasoning: bool):
        self._matched_think_end_tokens = 0
        self._thinking_match_history.clear()
        self._implicit_end_state = self._implicit_end_idle
        self._implicit_end_history.clear()
        self._tool_start_prefix_len = 0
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
        if self._opener_optional:
            self._opener_optional = False
            self._awaits_opener = False
            self.tokens_in_think = 0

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

    def transfer_state(self, token: int) -> None:
        if self._is_thinking():
            previous_match = self._matched_think_end_tokens
            matched = self._think_end_matcher.advance(previous_match, token)
            state = self._implicit_end_state
            end_ids = None
            # Most thinking tokens neither continue nor start an implicit end.
            if self._implicit_end_start_ids is not None:
                should_advance = (
                    state is not self._implicit_end_idle
                    or token in self._implicit_end_start_ids
                )
            else:
                should_advance = (
                    state is not self._implicit_end_idle
                    or token in self._implicit_end_first_ids
                    or (
                        bool(self._respelling_cap)
                        and bool(piece := self._implicit_end_piece(token))
                        and self._trim_spelling((token,), piece, 0) is not None
                    )
                )
            if should_advance:
                self._implicit_end_state, end_ids = self._advance_implicit_ends(
                    token, can_end=matched != len(self._think_end_matcher)
                )
            self._thinking_match_history.append(previous_match)
            if self._implicit_end_matchers:
                self._implicit_end_history.append(state)
            if matched == len(self._think_end_matcher):
                self._matched_think_end_tokens = 0
                self._implicit_end_state = self._implicit_end_idle
                self.tokens_after_end = 0
            elif end_ids is not None:
                self._matched_think_end_tokens = 0
                self._implicit_end_state = self._implicit_end_idle
                self._tool_start_prefix_len = (
                    0 if self.reasoning_in_grammar else len(end_ids)
                )
                self.tokens_after_end = 0
            else:
                self.tokens_in_think += previous_match + 1 - matched
                self._matched_think_end_tokens = matched
        elif self._is_generation():
            self.tokens_after_end += 1

    def _advance_implicit_ends(
        self, token: int, can_end: bool
    ) -> Tuple[Tuple[Tuple[int, ...], Optional[_Spelling]], Optional[Tuple[int, ...]]]:
        """The implicit-end state after `token`, and the tokens of the implicit
        end it completes, if any."""
        matches, spelling = self._implicit_end_state
        new_matches = [
            matcher.advance(cur, token)
            for matcher, cur in zip(self._implicit_end_matchers, matches)
        ]
        if self._respelling_cap:
            spelling = self._extend_spelling(spelling, token)
        end_ids = None
        if can_end:
            for i, matcher in enumerate(self._implicit_end_matchers):
                if new_matches[i] == len(matcher):
                    ids = self._implicit_end_ids[i]
                elif self._respells_implicit_end(i, spelling):
                    ids = spelling[0]
                else:
                    continue
                if i != self._unchecked_end and self._accept_implicit_end(ids):
                    end_ids = ids
                    break
                # A constraint that cannot start with the marker (e.g. a JSON
                # schema) keeps it as reasoning text.
                if new_matches[i] == len(matcher):
                    new_matches[i] = matcher.prefix_lengths[-1]
        if end_ids is None and spelling is not None:
            spelling = self._trim_spelling(*spelling, allow_full=False)
        state = (tuple(new_matches), spelling)
        if state == self._implicit_end_idle:
            state = self._implicit_end_idle
        return state, end_ids

    def _implicit_end_piece(self, token: int) -> str:
        if self._implicit_end_start_ids is not None:
            return self._implicit_end_pieces.get(token, "")
        piece = self._implicit_end_pieces.get(token)
        if piece is None:
            piece = self.decode([token])
            if not (
                any(piece in text or text in piece for text in self.implicit_end_texts)
                or any(piece.endswith(pre) for pre in self._implicit_end_prefixes)
                or any(
                    piece.startswith(text[i:])
                    for text in self.implicit_end_texts
                    for i in range(len(text))
                )
            ):
                piece = ""
            self._implicit_end_pieces[token] = piece
        return piece

    def _trim_spelling(
        self,
        tokens: Tuple[int, ...],
        text: str,
        lead: int = 0,
        *,
        allow_full: bool = True,
    ) -> Optional[_Spelling]:
        while tokens:
            tail = text[lead:]
            if tail and (
                tail in self._implicit_end_prefixes
                or (
                    allow_full
                    and any(tail.startswith(end) for end in self.implicit_end_texts)
                )
            ):
                return (tokens, text, lead)
            head_len = len(self._implicit_end_pieces[tokens[0]])
            if lead + 1 < head_len:
                lead += 1
            else:
                text = text[head_len:]
                tokens = tokens[1:]
                lead = 0
        return None

    def _extend_spelling(
        self, spelling: Optional[_Spelling], token: int
    ) -> Optional[_Spelling]:
        """The longest run of tokens ending at `token` whose text starts an
        implicit end, with that text and match offset."""
        piece = self._implicit_end_piece(token)
        if not piece:
            return None
        tokens, text, lead = spelling or ((), "", 0)
        return self._trim_spelling(tokens + (token,), text + piece, lead)

    def _respells_implicit_end(self, index: int, spelling: Optional[_Spelling]) -> bool:
        # The reasoning parser reads text, so it ends the thinking there too.
        if spelling is None:
            return False
        text = self.implicit_end_texts[index]
        tokens, raw, lead = spelling
        return raw[lead:].startswith(text) and text in self.decode(list(tokens))

    def _accept_implicit_end(self, ids: Tuple[int, ...]) -> bool:
        return (
            self.reasoning_in_grammar
            or self.grammar is None
            or self.grammar.try_accept_tokens(list(ids))
        )

    def _rejected_implicit_end_next_tokens(self) -> List[int]:
        if self.reasoning_in_grammar or self.grammar is None:
            return []
        idle = self._implicit_end_state is self._implicit_end_idle
        if idle and self._idle_rejected is not None:
            return self._idle_rejected
        blocked: List[int] = []
        matches, spelling = self._implicit_end_state
        for i, ids in enumerate(self._implicit_end_ids):
            matched = matches[i]
            if (
                matched == len(ids) - 1
                or i == self._unchecked_end
                # Steer to the think closer as soon as the two part ways.
                and matched >= len(os.path.commonprefix([ids, self.think_end_ids])) > 0
            ) and self._rejects_implicit_end(i):
                blocked.append(ids[matched])
        if self._respelling_cap:
            blocked += self._rejected_respelling_finishers(*(spelling or ((), "", 0)))
        if idle:
            self._idle_rejected = list(dict.fromkeys(blocked))
            return self._idle_rejected
        return list(dict.fromkeys(blocked))

    def _rejects_implicit_end(self, index: int) -> bool:
        rejected = self._implicit_end_rejected[index]
        if rejected is None:
            # While thinking the inner grammar has consumed nothing, so a copy
            # probes its start state without touching it.
            ids = (
                self._unchecked_end_probe
                if index == self._unchecked_end
                else self._implicit_end_ids[index]
            )
            rejected = not self.grammar.copy().try_accept_tokens(list(ids))
            self._implicit_end_rejected[index] = rejected
        return rejected

    def _rejected_respelling_finishers(
        self, tokens: Tuple[int, ...], text: str, lead: int = 0
    ) -> List[int]:
        """Tokens that would finish another spelling of an implicit end the inner
        grammar rejects; the reasoning parser would end the thinking there too."""
        blocked: List[int] = []
        prefix = text[lead:]
        prefix_ok = None
        for i, end in enumerate(self.implicit_end_texts):
            suffixes = [end[len(prefix) :]] if end.startswith(prefix) else []
            if prefix:
                suffixes.append(end)
            finishers = [
                f for suf in suffixes for f in self._implicit_end_finishers.get(suf, ())
            ]
            if not finishers:
                continue
            for finisher in dict.fromkeys(finishers):
                spelling = (*tokens, finisher)
                if spelling in self._implicit_end_ids:
                    continue
                key = (i, spelling)
                rejected = self._respelling_rejected.get(key)
                if rejected is None:
                    if end not in self.decode(list(spelling)):
                        rejected = False
                    elif i == self._unchecked_end:
                        rejected = self._rejects_implicit_end(i)
                    else:
                        if prefix_ok is None:
                            prefix_ok = (
                                self.grammar.copy().try_accept_tokens(list(tokens))
                                if tokens
                                else True
                            )
                        if not prefix_ok:
                            rejected = True
                        else:
                            rejected = not self.grammar.copy().try_accept_tokens(
                                list(spelling)
                            )
                    self._respelling_rejected[key] = rejected
                if rejected:
                    blocked.append(finisher)
        return blocked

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
                    self._implicit_end_state = self._implicit_end_history.pop()
        elif self._is_generation():
            if self.tokens_after_end == 0:
                if self._thinking_match_history:
                    self.tokens_after_end = -1
                    self._matched_think_end_tokens = self._thinking_match_history.pop()
                    if self._implicit_end_matchers:
                        self._implicit_end_state = self._implicit_end_history.pop()
                    self._tool_start_prefix_len = 0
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
                    steps_after += self._tool_start_prefix_len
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
            if self.enable_token_filter:
                if self._can_think_more():
                    if self.think_excluded_token_ids is not None:
                        self._do_token_filter(
                            vocab_mask,
                            self.think_excluded_token_ids,
                            idx,
                            is_allowed=False,
                        )
                else:
                    self._do_token_filter(
                        vocab_mask,
                        [self.think_end_ids[self._matched_think_end_tokens]],
                        idx,
                        is_allowed=True,
                    )
            rejected_tokens = (
                self._rejected_implicit_end_next_tokens()
                if self._implicit_end_matchers
                else None
            )
            if rejected_tokens:
                # The reasoning parser ends reasoning at the marker, but a constraint
                # that cannot start with it would keep it as reasoning here.
                self.token_filter_fn(
                    vocab_mask,
                    rejected_tokens,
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
            tool_start_ids=self.tool_start_ids,
            extra_tool_start_ids=self.extra_tool_start_ids,
            implicit_end_texts=self.implicit_end_texts,
            implicit_end_pieces=self._implicit_end_pieces,
            implicit_end_finishers=self._implicit_end_finishers,
            implicit_end_start_ids=self._implicit_end_start_ids,
            unchecked_end_probe=self._unchecked_end_probe,
        )
        new_obj._awaits_opener = self._awaits_opener
        new_obj._opener_optional = self._opener_optional
        new_obj._num_accepted = self._num_accepted
        new_obj.tokens_in_think = self.tokens_in_think
        new_obj.tokens_after_end = self.tokens_after_end
        new_obj._matched_think_end_tokens = self._matched_think_end_tokens
        new_obj._thinking_match_history = list(self._thinking_match_history)
        # The states are immutable; only the idle one is compared by identity.
        new_obj._implicit_end_state = (
            new_obj._implicit_end_idle
            if self._implicit_end_state is self._implicit_end_idle
            else self._implicit_end_state
        )
        new_obj._implicit_end_history = list(self._implicit_end_history)
        new_obj._tool_start_prefix_len = self._tool_start_prefix_len
        new_obj._implicit_end_rejected = list(self._implicit_end_rejected)
        new_obj._respelling_rejected = dict(self._respelling_rejected)
        new_obj._idle_rejected = self._idle_rejected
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
            self._matched_think_end_tokens = self._matched_tool_start_tokens = 0
            return
        super().transfer_state(token)

    def rollback_state(self):
        if self._is_thinking() and self._reopen_stack and self._block_is_empty():
            s = self._reopen_stack.pop()
            self.tokens_in_think, self.tokens_after_end, self._block_start = s
            self._matched_think_end_tokens = self._matched_tool_start_tokens = 0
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
                steps += self._tool_start_prefix_len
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
        self.tool_start_ids = None
        self.extra_tool_start_ids: List[List[int]] = []
        self.implicit_end_texts: List[str] = []
        # A token mask cannot see line starts, so a line-anchored marker would end
        # thinking where the reasoning parser does not.
        if tool_start_token and not getattr(
            detector, "tool_start_at_line_start", False
        ):
            self.tool_start_ids = tokenizer.encode(
                tool_start_token, add_special_tokens=False
            )
            if not self.tool_start_ids:
                raise ValueError(
                    f"tool_start_token '{tool_start_token}' could not be encoded "
                    "by the tokenizer."
                )
            self.implicit_end_texts.append(tool_start_token)
        for token in getattr(detector, "extra_tool_start_tokens", ()) or ():
            ids = tokenizer.encode(token, add_special_tokens=False)
            if ids:
                self.extra_tool_start_ids.append(ids)
                self.implicit_end_texts.append(token)
        self._unchecked_end_probe: List[int] = []
        closer = getattr(detector, "unclosed_think_answer_end", None)
        if closer:
            ids = tokenizer.encode(closer, add_special_tokens=False)
            probe = tokenizer.encode("x" + closer, add_special_tokens=False)
            if ids and probe:
                self.extra_tool_start_ids.append(ids)
                self.implicit_end_texts.append(closer)
                self._unchecked_end_probe = probe
        (
            self._implicit_end_start_ids,
            self._implicit_end_pieces,
            self._implicit_end_finishers,
        ) = _build_implicit_end_vocab(
            self.grammar_backend, tokenizer, self.implicit_end_texts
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
            extra_tool_start_ids=self.extra_tool_start_ids,
            implicit_end_texts=self.implicit_end_texts,
            implicit_end_pieces=self._implicit_end_pieces,
            implicit_end_finishers=self._implicit_end_finishers,
            implicit_end_start_ids=self._implicit_end_start_ids,
            unchecked_end_probe=self._unchecked_end_probe,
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
