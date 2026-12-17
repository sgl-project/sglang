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
import unicodedata
from collections import OrderedDict
from concurrent.futures import Future
from typing import Callable, List, Optional, Sequence, Tuple, Union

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
from sglang.srt.utils.token_sequence_matcher import (
    TokenSequenceMatcher,
    at_token_line_start,
)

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
# Keep enough context to decode a UTF-8 character split across byte tokens.
_TEXT_DECODE_WINDOW = 8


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
        observe_think_start_id: Optional[int] = None,
        reasoning_start_ids: Sequence[int] = (),
        think_end_whitespace_tail_ids: Sequence[int] = (),
        tool_start_sequences: Sequence[Sequence[int]] = (),
        prefer_reasoning_text: bool = False,
        eos_token_ids: Sequence[int] = (),
        special_token_ids: Sequence[int] = (),
        track_tool_start_prefix: bool = False,
        tool_start_at_line_start: bool = False,
        think_excluded_sequences: Sequence[Sequence[int]] = (),
    ):
        super().__init__()
        self.grammar = grammar
        self.think_start_id = think_start_id
        self.observe_think_start_id = observe_think_start_id
        self.reasoning_start_ids = tuple(reasoning_start_ids)
        self._required_thinking_header = self.reasoning_start_ids
        self.think_end_ids = tuple(think_end_ids)
        self.think_end_whitespace_tail_ids = tuple(think_end_whitespace_tail_ids)
        # Decoded openers match every tokenization the grammar admits; without any,
        # the reasoning starts at the first token.
        self.think_starts = tuple(think_starts)
        self.decode = decode
        self._think_end_matcher = TokenSequenceMatcher(self.think_end_ids)
        # Prefer the longest match if two tool markers end at the same token.
        self._tool_start_matchers = tuple(
            TokenSequenceMatcher(ids)
            for ids in sorted(tool_start_sequences, key=len, reverse=True)
        )
        self.think_excluded_token_ids = think_excluded_token_ids
        self._excluded_matchers = tuple(
            TokenSequenceMatcher(ids) for ids in think_excluded_sequences
        )
        self._excluded_matches = (0,) * len(self._excluded_matchers)
        self._excluded_match_history: List[Tuple[int, ...]] = []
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
        self._grammar_owns_thinking_budget = False
        self._continued_reasoning = False
        self._opening: List[int] = []
        self._opening_text = ""
        self._generated = 0
        # The model may skip its reasoning block: the first token either opens it
        # or starts the constrained answer, and rolling back to zero reopens the choice.
        self._awaits_opener = False
        self._opener_optional = False
        self._reasoning_requested = False
        self._opener_token_id = None
        self._num_accepted = 0
        self._tool_start_matches = (0,) * len(self._tool_start_matchers)
        self._tool_start_match_history: List[Tuple[int, ...]] = []
        # Unlike </think>, a tool-start marker belongs to the inner grammar.
        # Track the replay separately from tokens emitted after the boundary.
        self._tool_start_prefix_len = 0
        self._tool_start_rejected: dict[Tuple[int, ...], bool] = {}
        self.prefer_reasoning_text = prefer_reasoning_text
        self.eos_token_ids = tuple(eos_token_ids)
        self.special_token_ids = frozenset(special_token_ids)
        self.track_tool_start_prefix = track_tool_start_prefix
        self.tool_start_at_line_start = tool_start_at_line_start
        self._thinking_token_history: List[int] = []
        self._thinking_text_tail: Tuple[int, ...] = ()
        self._thinking_text_history: List[Tuple[int, ...]] = []
        self._has_thinking_text = False

    def _prefers_reasoning_text(self) -> bool:
        return self.prefer_reasoning_text and (
            not self.reasoning_in_grammar
            or bool(self.think_starts)
            or self._continued_reasoning
        )

    def _opened_whole_turn_reasoning(self) -> bool:
        return self._continued_reasoning or (
            bool(self.think_starts)
            and any(
                self._opening_text.startswith(opener) for opener in self.think_starts
            )
        )

    def _track_thinking_text(
        self,
        token: int,
        previous_match: int,
        matched: int,
        tool_matches: Tuple[int, ...],
    ) -> None:
        if self._has_thinking_text:
            return
        self._thinking_text_history.append(self._thinking_text_tail)
        if self.reasoning_in_grammar and not self._continued_reasoning:
            if not self._opened_whole_turn_reasoning():
                return
            if self._generated == len(self._opening):
                # A single token can complete a text opener and begin its body.
                for opener in self.think_starts:
                    if self._opening_text.startswith(opener):
                        self._has_thinking_text = self._has_visible_text(
                            self._opening_text[len(opener) :]
                        )
                        break
                return
        # Both matchers describe suffixes of the same stream. Keep the longer
        # pending suffix and release only the tokens neither matcher is holding.
        pending_prefix = self.think_end_ids[:previous_match]
        if self.track_tool_start_prefix:
            for matcher, length in zip(
                self._tool_start_matchers, self._tool_start_matches
            ):
                if length > len(pending_prefix):
                    pending_prefix = matcher.pattern[:length]
            matched = max((matched, *tool_matches))
        released_count = len(pending_prefix) + 1 - matched
        if (
            self.track_tool_start_prefix
            and pending_prefix
            and pending_prefix[0] in self.special_token_ids
        ):
            # An abandoned native marker is protocol framing. Its interior
            # channel name (e.g. "tools") is not a reasoning segment.
            pending_prefix = ()
            released_count = int(matched == 0)
        if released_count == 0:
            return
        candidates = (*pending_prefix, token)
        for text_token in candidates[:released_count]:
            if text_token in self.special_token_ids:
                self._thinking_text_tail = ()
                continue
            self._thinking_text_tail = (*self._thinking_text_tail, text_token)[
                -_TEXT_DECODE_WINDOW:
            ]
            if self._thinking_tail_has_visible_text():
                self._has_thinking_text = True
                break

    def _thinking_tail_has_visible_text(self) -> bool:
        text = self.decode(list(self._thinking_text_tail)).lstrip()
        for opener in self.think_starts:
            if opener.startswith(text):
                return False
            if text.startswith(opener):
                text = text[len(opener) :]
                break
        return self._has_visible_text(text)

    @staticmethod
    def _has_visible_text(text: str) -> bool:
        return any(
            char != "\ufffd" and unicodedata.category(char)[0] not in ("C", "M", "Z")
            for char in text
        )

    def maybe_init_reasoning(self, reasoning: bool):
        self._thinking_text_tail = ()
        self._thinking_text_history.clear()
        self._has_thinking_text = False
        self._matched_think_end_tokens = 0
        self._thinking_match_history.clear()
        self._thinking_token_history.clear()
        self._excluded_matches = (0,) * len(self._excluded_matchers)
        self._excluded_match_history.clear()
        self._tool_start_matches = (0,) * len(self._tool_start_matchers)
        self._tool_start_match_history.clear()
        self._tool_start_prefix_len = 0
        self._num_accepted = 0
        self._reasoning_requested = reasoning
        self._opener_token_id = (
            self.think_start_id if reasoning else self.observe_think_start_id
        )
        self._opener_optional = self._opener_token_id is not None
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

        if token_ids != self.think_end_ids:
            self.think_end_whitespace_tail_ids = ()
        self.think_end_ids = token_ids
        self._think_end_matcher = TokenSequenceMatcher(token_ids)
        self._matched_think_end_tokens = 0

    def apply_reasoning_prompt(self, input_ids: Sequence[int]) -> None:
        """Continue a channel header already supplied by the prompt, if any."""
        header = self.reasoning_start_ids
        for length in range(min(len(header), len(input_ids)), 0, -1):
            if tuple(input_ids[-length:]) == header[:length]:
                self._required_thinking_header = header[length:]
                return

    @property
    def thinking_header_length(self) -> int:
        if self.reasoning_in_grammar:
            return 0
        return len(self._required_thinking_header)

    def _awaits_thinking_header(self) -> bool:
        return (
            self._is_thinking()
            and not self.reasoning_in_grammar
            and self._num_accepted < len(self._required_thinking_header)
        )

    def set_reasoning_in_grammar(self, *, owns_thinking_budget: bool = False) -> None:
        """Apply the grammar from the first token, as it also describes the
        reasoning."""
        if self._decoding_started():
            raise RuntimeError(
                "the grammar must cover the reasoning before decoding starts"
            )
        self.reasoning_in_grammar = True
        self._grammar_owns_thinking_budget |= owns_thinking_budget

    def continue_open_reasoning(self) -> None:
        """Start inside the reasoning block the prompt left open, rather than
        offering the optional opener; rolling back to the start stays inside it."""
        if self._decoding_started():
            raise RuntimeError(
                "the prompt's reasoning state must be applied before decoding starts"
            )
        if self.prefer_reasoning_text:
            self._continued_reasoning = True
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
            boundary_token = token
            if (
                (self.grammar is None or self.reasoning_in_grammar)
                and previous_match == len(self.think_end_ids) - 1
                and token in self.think_end_whitespace_tail_ids
            ):
                boundary_token = self.think_end_ids[-1]
            matched = self._think_end_matcher.advance(previous_match, boundary_token)
            tool_matches = []
            tool_start = ()
            for matcher, length in zip(
                self._tool_start_matchers, self._tool_start_matches
            ):
                if self.tool_start_at_line_start:
                    length = matcher.advance_at_line_start(
                        length, token, self._thinking_token_history, self.decode
                    )
                else:
                    length = matcher.advance(length, token)
                if length == len(matcher):
                    if (
                        not tool_start
                        and matched != len(self._think_end_matcher)
                        and not (
                            self.prefer_reasoning_text
                            and self._forces_think_end()
                            and token == self.think_end_ids[previous_match]
                        )
                        and self._accept_tool_start(matcher.pattern)
                    ):
                        tool_start = matcher.pattern
                    length = matcher.prefix_lengths[-1]
                tool_matches.append(length)
            self._thinking_match_history.append(previous_match)
            if self.tool_start_at_line_start:
                self._thinking_token_history.append(token)
            if self._tool_start_matchers:
                self._tool_start_match_history.append(self._tool_start_matches)
            if self._excluded_matchers:
                self._excluded_match_history.append(self._excluded_matches)
                matches = []
                for matcher, length in zip(
                    self._excluded_matchers, self._excluded_matches
                ):
                    length = matcher.advance(length, token)
                    # A forced closer can complete a normally forbidden sequence.
                    matches.append(
                        length if length < len(matcher) else matcher.prefix_lengths[-1]
                    )
                self._excluded_matches = tuple(matches)
            if matched == len(self._think_end_matcher):
                self._matched_think_end_tokens = 0
                self._tool_start_matches = (0,) * len(self._tool_start_matchers)
                self.tokens_after_end = 0
            elif tool_start:
                self._matched_think_end_tokens = 0
                self._tool_start_matches = (0,) * len(self._tool_start_matchers)
                self._tool_start_prefix_len = (
                    0 if self.reasoning_in_grammar else len(tool_start)
                )
                self.tokens_after_end = 0
            else:
                if self._prefers_reasoning_text():
                    self._track_thinking_text(
                        token, previous_match, matched, tuple(tool_matches)
                    )
                self.tokens_in_think += previous_match + 1 - matched
                self._matched_think_end_tokens = matched
                self._tool_start_matches = tuple(tool_matches)
        elif self._is_generation():
            self.tokens_after_end += 1

    def _accept_tool_start(self, tool_start: Tuple[int, ...]) -> bool:
        return (
            self.reasoning_in_grammar
            or self.grammar is None
            or self.grammar.try_accept_tokens(list(tool_start))
        )

    def _rejects_tool_start(self, tool_start: Tuple[int, ...]) -> bool:
        if self.grammar is None:
            return False
        if tool_start not in self._tool_start_rejected:
            # The inner grammar has consumed nothing while thinking.
            self._tool_start_rejected[
                tool_start
            ] = not self.grammar.copy().try_accept_tokens(list(tool_start))
        return self._tool_start_rejected[tool_start]

    def rollback_state(self):
        if self._num_accepted > 0:
            self._num_accepted -= 1
        if self._awaits_thinking_header():
            return
        if self._is_thinking():
            if self._thinking_match_history:
                previous_match = self._thinking_match_history.pop()
                if self.tool_start_at_line_start:
                    self._thinking_token_history.pop()
                if self._excluded_matchers:
                    self._excluded_matches = self._excluded_match_history.pop()
                self.tokens_in_think -= (
                    previous_match + 1 - self._matched_think_end_tokens
                )
                self._matched_think_end_tokens = previous_match
                if self._tool_start_matchers:
                    self._tool_start_matches = self._tool_start_match_history.pop()
        elif self._is_generation():
            if self.tokens_after_end == 0:
                if self._thinking_match_history:
                    self.tokens_after_end = -1
                    self._matched_think_end_tokens = self._thinking_match_history.pop()
                    if self.tool_start_at_line_start:
                        self._thinking_token_history.pop()
                    if self._excluded_matchers:
                        self._excluded_matches = self._excluded_match_history.pop()
                    if self._tool_start_matchers:
                        self._tool_start_matches = self._tool_start_match_history.pop()
                    self._tool_start_prefix_len = 0
            elif self.tokens_after_end > 0:
                self.tokens_after_end -= 1
        if self._opener_optional and self._num_accepted == 0:
            self.maybe_init_reasoning(self._reasoning_requested)

    def accept_token(self, token: int):
        # Track the last accepted token on the wrapper itself (mirroring
        # XGrammarGrammar.accept_token). Disaggregation's process_prebuilt uses
        # `grammar.current_token is None` to detect a retracted request whose
        # token was already accepted and must not be re-accepted. Without this,
        # a ReasonerGrammarObject's current_token stays None forever (the inner
        # grammar's is updated, not the wrapper's), so the guard never fires and
        # the token is accepted twice -> "Tokens not accepted" -> FINISH_ABORT.
        self.current_token = token
        if self._awaits_thinking_header():
            self._num_accepted += 1
            return
        if self._awaits_opener:
            self._awaits_opener = False
            if token == self._opener_token_id:
                self.tokens_in_think = 0
                if self.prefer_reasoning_text and not self.reasoning_in_grammar:
                    self._num_accepted += 1
                    return  # The opening marker is framing, not reasoning body.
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
            if len(self._thinking_match_history) < len(self._thinking_text_history):
                self._thinking_text_tail = self._thinking_text_history.pop()
                self._has_thinking_text = False

    def _can_think_more(self):
        opening_tokens = (
            len(self._opening)
            if self.prefer_reasoning_text and self.reasoning_in_grammar
            else 0
        )
        return (
            self.max_think_tokens < 0
            or self.tokens_in_think + self._matched_think_end_tokens - opening_tokens
            < self.max_think_tokens
        )

    def _forces_think_end(self):
        return (
            self.enable_token_filter
            and not self.reasoning_in_grammar
            and not self._can_think_more()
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

    def _can_complete_tool_start(
        self, matcher: TokenSequenceMatcher, length: int
    ) -> bool:
        return length == len(matcher) - 1 and (
            length > 0
            or not self.tool_start_at_line_start
            or at_token_line_start(
                self._thinking_token_history,
                len(self._thinking_token_history),
                self.decode,
            )
        )

    def _strictly_excluded_tokens(self) -> Optional[List[int]]:
        if not self._excluded_matchers:
            return self.think_excluded_token_ids
        end = (
            self.think_end_ids[-1]
            if self._matched_think_end_tokens == len(self.think_end_ids) - 1
            else None
        )
        return [
            *(self.think_excluded_token_ids or ()),
            *(
                matcher.pattern[-1]
                for matcher, length in zip(
                    self._excluded_matchers, self._excluded_matches
                )
                if length == len(matcher) - 1 and matcher.pattern[-1] != end
            ),
        ]

    def _early_exit_tokens(self) -> List[int]:
        tokens = list(self.eos_token_ids)
        if self._matched_think_end_tokens == len(self.think_end_ids) - 1:
            tokens.append(self.think_end_ids[-1])
            tokens.extend(self.think_end_whitespace_tail_ids)
        tokens.extend(
            matcher.pattern[-1]
            for matcher, length in zip(
                self._tool_start_matchers, self._tool_start_matches
            )
            if self._can_complete_tool_start(matcher, length)
            and (len(matcher) == 1 or self.track_tool_start_prefix)
        )
        return tokens

    def _filter_reasoning_in_grammar(self, vocab_mask: torch.Tensor, idx: int):
        # Budget and strict filters can narrow, but never widen, the grammar mask.
        if not self._grammar_owns_thinking_budget:
            if not self._can_think_more():
                token = self.think_end_ids[self._matched_think_end_tokens]
                if (int(vocab_mask[idx, token // 32]) >> (token % 32)) & 1:
                    self._do_token_filter(vocab_mask, [token], idx, is_allowed=True)
                return
            blocked = self._strictly_excluded_tokens()
            if blocked is not None:
                self._do_token_filter(
                    vocab_mask,
                    blocked,
                    idx,
                    is_allowed=False,
                    reset_vocab_mask=False,
                )
        if (
            self._prefers_reasoning_text()
            and not self._has_thinking_text
            and self._opened_whole_turn_reasoning()
        ):
            row = vocab_mask[idx]
            # The compiled grammar can require an immediate close, e.g. when it
            # has reached its own token cap. In that case use its original mask.
            original = row.clone()
            self._do_token_filter(
                vocab_mask,
                self._early_exit_tokens(),
                idx,
                is_allowed=False,
                reset_vocab_mask=False,
            )
            if not row.any():
                row.copy_(original)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        if self._awaits_thinking_header():
            self._do_token_filter(
                vocab_mask,
                [self._required_thinking_header[self._num_accepted]],
                idx,
            )
            return
        if self._awaits_opener:
            if self.grammar is not None:
                self.grammar.fill_vocab_mask(vocab_mask, idx)
                if self._reasoning_requested:
                    self.token_filter_fn(
                        vocab_mask,
                        [self._opener_token_id],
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
                and (self._reasoning_opened() or self._continued_reasoning)
            ):
                self._filter_reasoning_in_grammar(vocab_mask, idx)
            return
        if self._is_thinking():
            if self.enable_token_filter:
                if self._can_think_more():
                    blocked = self._strictly_excluded_tokens()
                    if self._prefers_reasoning_text() and not self._has_thinking_text:
                        blocked = [*(blocked or ()), *self._early_exit_tokens()]
                    if (
                        self.grammar is not None
                        and self.think_end_whitespace_tail_ids
                        and self._matched_think_end_tokens
                        == len(self.think_end_ids) - 1
                    ):
                        # One token cannot both complete the marker and pass
                        # bytes to the next grammar. Leave the canonical exit.
                        blocked = [
                            *(blocked or ()),
                            *self.think_end_whitespace_tail_ids,
                        ]
                    if blocked is not None or self.prefer_reasoning_text:
                        self._do_token_filter(
                            vocab_mask,
                            blocked or [],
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
                    if self.prefer_reasoning_text:
                        return
            tool_completions = {}
            for matcher, length in zip(
                self._tool_start_matchers, self._tool_start_matches
            ):
                if not self._can_complete_tool_start(matcher, length):
                    continue
                token = matcher.pattern[-1]
                if (
                    self.prefer_reasoning_text
                    and self._matched_think_end_tokens == len(self.think_end_ids) - 1
                    and token == self.think_end_ids[-1]
                ):
                    continue  # The explicit end wins.
                if tool_completions.get(token, True):
                    tool_completions[token] = self._rejects_tool_start(matcher.pattern)
            rejected = [token for token, reject in tool_completions.items() if reject]
            if rejected:
                self.token_filter_fn(
                    vocab_mask,
                    rejected,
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
            think_excluded_sequences=[m.pattern for m in self._excluded_matchers],
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self.token_filter_fn,
            allocate_vocab_mask_fn=self.allocate_vocab_mask_fn,
            move_vocab_mask_fn=self.move_vocab_mask_fn,
            apply_vocab_mask_fn=self.apply_vocab_mask_fn,
            think_starts=self.think_starts,
            decode=self.decode,
            think_start_id=self.think_start_id,
            observe_think_start_id=self.observe_think_start_id,
            reasoning_start_ids=self.reasoning_start_ids,
            think_end_whitespace_tail_ids=self.think_end_whitespace_tail_ids,
            tool_start_sequences=[m.pattern for m in self._tool_start_matchers],
            prefer_reasoning_text=self.prefer_reasoning_text,
            eos_token_ids=self.eos_token_ids,
            special_token_ids=self.special_token_ids,
            track_tool_start_prefix=self.track_tool_start_prefix,
            tool_start_at_line_start=self.tool_start_at_line_start,
        )
        new_obj._thinking_text_tail = self._thinking_text_tail
        new_obj._thinking_text_history = list(self._thinking_text_history)
        new_obj._has_thinking_text = self._has_thinking_text
        new_obj._awaits_opener = self._awaits_opener
        new_obj._opener_optional = self._opener_optional
        new_obj._reasoning_requested = self._reasoning_requested
        new_obj._opener_token_id = self._opener_token_id
        new_obj._num_accepted = self._num_accepted
        new_obj.tokens_in_think = self.tokens_in_think
        new_obj.tokens_after_end = self.tokens_after_end
        new_obj._matched_think_end_tokens = self._matched_think_end_tokens
        new_obj._thinking_match_history = list(self._thinking_match_history)
        new_obj._thinking_token_history = list(self._thinking_token_history)
        new_obj._excluded_matches = self._excluded_matches
        new_obj._excluded_match_history = list(self._excluded_match_history)
        new_obj._tool_start_matches = self._tool_start_matches
        new_obj._tool_start_match_history = list(self._tool_start_match_history)
        new_obj._tool_start_prefix_len = self._tool_start_prefix_len
        new_obj._tool_start_rejected = self._tool_start_rejected.copy()
        new_obj._finished = self._finished
        new_obj.current_token = self.current_token
        new_obj.reasoning_in_grammar = self.reasoning_in_grammar
        new_obj._grammar_owns_thinking_budget = self._grammar_owns_thinking_budget
        new_obj._continued_reasoning = self._continued_reasoning
        new_obj._required_thinking_header = self._required_thinking_header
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
            self._tool_start_matches = (0,) * len(self._tool_start_matchers)
            return
        super().transfer_state(token)

    def rollback_state(self):
        if self._is_thinking() and self._reopen_stack and self._block_is_empty():
            s = self._reopen_stack.pop()
            self.tokens_in_think, self.tokens_after_end, self._block_start = s
            self._matched_think_end_tokens = 0
            self._tool_start_matches = (0,) * len(self._tool_start_matchers)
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
        *,
        prefer_reasoning_text: bool = False,
        eos_token_ids: Sequence[int] = (),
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
        elif prefer_reasoning_text and getattr(detector, "think_start_self_label", ""):
            label = detector.think_start_self_label
            self.think_starts = (detector.think_start_token + label, label)
        self._decode = lambda token_ids: tokenizer.decode(
            token_ids, skip_special_tokens=False, spaces_between_special_tokens=False
        )
        tool_start_token = getattr(detector, "tool_start_token", None)
        native_tool_sequences = (
            detector.get_think_end_tool_sequences(tokenizer)
            if prefer_reasoning_text
            and isinstance(
                detector,
                (BaseReasoningFormatDetector, ResponseTemplateReasoningDetector),
            )
            else []
        )
        if any(not sequence for sequence in native_tool_sequences):
            raise ValueError(
                "A reasoning tool opener could not be encoded by the tokenizer."
            )
        self.track_tool_start_prefix = bool(native_tool_sequences)
        self.tool_start_at_line_start = bool(native_tool_sequences) and getattr(
            detector, "tool_start_at_line_start", False
        )
        self.tool_start_sequences = native_tool_sequences
        # A token mask cannot see line starts, so a line-anchored marker would end
        # thinking where the reasoning parser does not.
        if (
            not self.tool_start_sequences
            and tool_start_token
            and not getattr(detector, "tool_start_at_line_start", False)
        ):
            tool_start_ids = tokenizer.encode(
                tool_start_token, add_special_tokens=False
            )
            if not tool_start_ids:
                raise ValueError(
                    f"tool_start_token '{tool_start_token}' could not be encoded "
                    "by the tokenizer."
                )
            self.tool_start_sequences = [tool_start_ids]
        self._enable_strict_thinking = enable_strict_thinking
        self.prefer_reasoning_text = prefer_reasoning_text
        self.reasoning_start_ids = ()
        self.observe_think_start_id = None
        self.think_end_whitespace_tail_ids = ()
        channel_stops = ()
        if prefer_reasoning_text and isinstance(detector, BaseReasoningFormatDetector):
            self.reasoning_start_ids = tuple(
                detector.get_required_think_start_token_ids(tokenizer)
            )
            self_opened = detector.get_self_opened_think_start_token_ids(tokenizer)
            if self_opened and len(self_opened) == 1:
                self.observe_think_start_id = self_opened[0]
            channel_stops = tuple(detector.get_think_preference_stop_ids(tokenizer))
            self.think_end_whitespace_tail_ids = tuple(
                detector.get_think_end_whitespace_tail_ids(tokenizer, think_end_ids)
            )
        tokenizer_eos = (
            getattr(tokenizer, "eos_token_id", None) if prefer_reasoning_text else None
        )
        self.eos_token_ids = (
            (*eos_token_ids, tokenizer_eos)
            if (tokenizer_eos is not None and tokenizer_eos not in eos_token_ids)
            else tuple(eos_token_ids)
        )
        self.eos_token_ids = tuple(dict.fromkeys((*self.eos_token_ids, *channel_stops)))
        self.special_token_ids = ()
        if prefer_reasoning_text:
            start_ids = tokenizer.encode(
                detector.think_start_token, add_special_tokens=False
            )
            self.special_token_ids = (
                *tokenizer.all_special_ids,
                *(start_ids if len(start_ids) == 1 else ()),
            )
        is_ergo = isinstance(detector, ErgoReasoningDetector)
        cls = ErgoReasonerGrammarObject if is_ergo else ReasonerGrammarObject
        self._grammar_object_cls = cls
        proto = getattr(tokenizer, "control_protocol", None) if is_ergo else None
        self._think_open_id = getattr(proto, "reasoning_open_id", None)
        self._answer_frame = reasoning_parser.detector.get_answer_frame()
        if self._answer_frame is not None:
            framing_ids = self._answer_frame.framing_token_ids()
            self.grammar_backend.reserve_framing_tokens(framing_ids)
            if prefer_reasoning_text:
                self.think_starts = self._answer_frame.thinking_openers
                self.special_token_ids = (*self.special_token_ids, *framing_ids)
        self.think_excluded_token_ids, self.think_excluded_sequences = (
            self._get_think_exclusions(reasoning_parser, tokenizer)
        )
        self.max_think_tokens = envs.SGLANG_MAX_THINK_TOKENS.get()
        self.enable_token_filter = self.enable_strict_thinking and (
            self.think_excluded_token_ids is not None
            or self.max_think_tokens >= 0
            or self.prefer_reasoning_text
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

    def _get_think_exclusions(
        self,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    ) -> Tuple[Optional[List[int]], List[List[int]]]:
        excluded_ids = []
        excluded_sequences = []
        if not self.enable_strict_thinking:
            return None, excluded_sequences
        detector = reasoning_parser.detector
        get_excluded_ids = getattr(detector, "get_think_excluded_token_ids", None)
        if get_excluded_ids is not None:
            # A detector framing by token ids names them; no text encodes to them.
            return get_excluded_ids(tokenizer) or None, excluded_sequences
        if not detector.think_excluded_tokens:
            return None, excluded_sequences
        for token in detector.think_excluded_tokens:
            new_ids = tokenizer.encode(token, add_special_tokens=False)
            if not new_ids:
                raise ValueError(
                    f"think_excluded_token '{token}' could not be encoded by the "
                    f"tokenizer. All excluded tokens must be encodable for strict "
                    f"reasoning mode to function correctly."
                )
            if self.prefer_reasoning_text and len(new_ids) > 1:
                excluded_sequences.append(new_ids)
            else:
                excluded_ids.extend(new_ids)
        return excluded_ids, excluded_sequences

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
            think_excluded_sequences=self.think_excluded_sequences,
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self._token_filter_fn,
            think_starts=self.think_starts,
            decode=self._decode,
            think_start_id=self.think_start_id,
            observe_think_start_id=self.observe_think_start_id,
            reasoning_start_ids=self.reasoning_start_ids,
            think_end_whitespace_tail_ids=self.think_end_whitespace_tail_ids,
            tool_start_sequences=self.tool_start_sequences,
            prefer_reasoning_text=self.prefer_reasoning_text,
            eos_token_ids=self.eos_token_ids,
            special_token_ids=self.special_token_ids,
            track_tool_start_prefix=self.track_tool_start_prefix,
            tool_start_at_line_start=self.tool_start_at_line_start,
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
            return self._prefer_in_whole_turn(ret, reasoning)
        if self._is_framed(key[0]) and variant != _UNFRAMED_VARIANT:
            # The frame delimits thinking by message kind and owns the budget.
            framed = self._frame_answer(ret, variant)
            if framed is not None:
                if variant == _OPEN_ANSWER_VARIANT:
                    return framed
                return self._prefer_in_whole_turn(framed, reasoning, owns_budget=True)
        if (
            self.prefer_reasoning_text
            and key[0] == "structural_tag"
            and self._answer_frame is not None
            and self._answer_frame.owns_turn(key[1])
        ):
            return self._prefer_in_whole_turn(ret, reasoning)
        if (
            not self.enable_strict_thinking
            and key[0] == "structural_tag"
            and self._answer_frame is not None
            and self._answer_frame.owns_turn(key[1])
        ):
            return ret
        return self._make_grammar_object(ret, reasoning)

    def _prefer_in_whole_turn(
        self, grammar: BaseGrammarObject, reasoning: bool, *, owns_budget: bool = False
    ) -> BaseGrammarObject:
        if not self.prefer_reasoning_text or not self.think_starts:
            return grammar
        # Cache the same wrapper for both kinds of request. The cache hit path
        # initializes the actual request's thinking state on a copy.
        obj = self._make_grammar_object(grammar, reasoning)
        obj.set_reasoning_in_grammar(owns_thinking_budget=owns_budget)
        return obj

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
