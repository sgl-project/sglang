"""Phase-aware sampling for explicit token-delimited reasoning."""

from typing import Sequence

from sglang.srt.sampling.sampling_params import (
    _SAMPLING_EPS,
    SamplingParams,
    get_request_reasoning_end_token_ids,
)
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

_START_IDS = "__sglang_thinking_temperature_start_ids"
_END_IDS = "__sglang_thinking_temperature_end_ids"


def resolve_thinking_delimiters(params, parser_name, tokenizer, vocab_size):
    """Resolve server-owned delimiter IDs, never trust client supplied IDs."""
    if not parser_name or tokenizer is None:
        raise ValueError(
            "thinking_temperature requires --reasoning-parser and a tokenizer"
        )
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    detector = ReasoningParser(
        model_type=parser_name, stream_reasoning=False, tokenizer=tokenizer
    ).detector
    start = (
        tokenizer.encode(detector.think_start_token, add_special_tokens=False)
        if detector.think_start_token
        else []
    )
    end = detector.get_think_end_token_ids(tokenizer)
    allowed = [
        tokenizer.encode(token, add_special_tokens=False)
        for token in getattr(detector, "request_selectable_think_end_tokens", ())
    ]
    end = (
        get_request_reasoning_end_token_ids(
            params.custom_params, allowed_sequences=allowed, vocab_size=vocab_size
        )
        or end
    )
    if (
        not start
        or not end
        or start == end
        or any(not 0 <= token < vocab_size for token in (*start, *end))
    ):
        raise ValueError(
            "thinking_temperature requires distinct, usable thinking delimiters"
        )
    params.custom_params = {
        **(params.custom_params or {}),
        _START_IDS: list(start),
        _END_IDS: list(end),
    }


class ThinkingPhase:
    """Scan the prompt once, then consume only newly committed output tokens.

    Match state is bounded by the delimiter lengths, including when a
    multi-token delimiter spans the prompt/output boundary.
    """

    def __init__(self, start: Sequence[int], end: Sequence[int]):
        self.start = TokenSequenceMatcher(start)
        self.end = TokenSequenceMatcher(end)
        self.start_matched = self.end_matched = 0
        self.in_thinking = False
        self.output_cursor = 0
        self._initialized = False

    @classmethod
    def from_params(cls, params: SamplingParams):
        if params.thinking_temperature is None:
            return None
        custom = params.custom_params or {}
        if not custom.get(_START_IDS) or not custom.get(_END_IDS):
            raise ValueError(
                "thinking_temperature requires resolved thinking delimiters"
            )
        return cls(custom[_START_IDS], custom[_END_IDS])

    def advance(self, tokens: Sequence[int]) -> None:
        for token in tokens:
            self.start_matched = self.start.advance(self.start_matched, token)
            self.end_matched = self.end.advance(self.end_matched, token)
            if self.start_matched == len(self.start):
                self.in_thinking = True
                self.start_matched = self.start.prefix_lengths[-1]
            if self.end_matched == len(self.end):
                self.in_thinking = False
                self.end_matched = self.end.prefix_lengths[-1]

    def active_params(self, params, prompt, output):
        # The first call is after prompt truncation/expansion. A retraction
        # may discard output; reset to the original prompt in that case.
        if not self._initialized or len(output) < self.output_cursor:
            self.start_matched = self.end_matched = 0
            self.in_thinking = False
            self.advance(prompt)
            self.output_cursor = 0
            self._initialized = True
        self.advance(output[self.output_cursor :])
        self.output_cursor = len(output)
        temperature = (
            params.thinking_temperature if self.in_thinking else params.temperature
        )
        return normalize_phase_temperature(temperature, params.top_k)


def normalize_phase_temperature(temperature: float, top_k: int):
    """Match SGLang's greedy convention without changing the other phase."""
    return (1.0, 1) if 0 <= temperature < _SAMPLING_EPS else (temperature, top_k)
