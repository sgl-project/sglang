"""Token-level output parsing for the Ergo CONTROL-token protocol.

SentencePiece decodes CONTROL ids to empty text, so reasoning and tool-call
boundaries are only visible in the generated token ids. Text that merely looks
like a marker is ordinary content.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Optional

import msgspec

from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

# Arbitrary; enough preceding tokens for SentencePiece to keep word-boundary spaces.
_DECODE_CONTEXT_TOKENS = 5


class ErgoToolCall(msgspec.Struct, frozen=True):
    index: int
    name: str
    # JSON object text.
    arguments: str


class ErgoOutputDelta(msgspec.Struct, frozen=True):
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[ErgoToolCall, ...] = ()


class ErgoOutputParser:
    """One choice's generated ids split into reasoning, content and tool calls."""

    def __init__(
        self,
        tokenizer: ErgoTokenizer,
        *,
        starts_in_reasoning: bool,
        parse_tool_calls: bool,
        separate_reasoning: bool = True,
    ):
        """Without ``separate_reasoning`` the reasoning text leads the content."""
        self._tokenizer = tokenizer
        self._protocol = tokenizer.control_protocol
        self._end_ids = (self._protocol.close_id, tokenizer.eos_token_id)
        self._parse_tool_calls = parse_tool_calls
        self._separate_reasoning = separate_reasoning
        self._in_reasoning = starts_in_reasoning
        self._payload_ids: Optional[list[int]] = None
        self._num_tool_calls = 0
        self._ended = False
        self._decode_context_ids: list[int] = []
        self._undecoded_ids: list[int] = []
        self.num_consumed_tokens = 0

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> ErgoOutputDelta:
        """``final`` flushes text held back for an incomplete character or tool
        call."""
        self.num_consumed_tokens += len(token_ids)
        reasoning: list[str] = []
        content: list[str] = []
        tool_calls: list[ErgoToolCall] = []
        for token_id in token_ids:
            if self._ended:
                break
            if token_id in self._end_ids:
                self._ended = True
            elif self._in_reasoning:
                self._feed_reasoning(token_id, reasoning)
            elif self._payload_ids is not None:
                self._feed_payload(token_id, content, tool_calls)
            elif token_id == self._protocol.reasoning_open_id:
                content.append(self._flush_text())
                self._in_reasoning = True
            elif token_id == self._protocol.function_open_id:
                content.append(self._flush_text())
                self._payload_ids = []
            elif token_id != self._protocol.function_close_id:
                content.append(self._decode_text([token_id]))
        if final or self._ended:
            self._finish(reasoning, content)
        if not self._separate_reasoning:
            # A block only ever precedes the content parsed in the same step.
            reasoning, content = [], reasoning + content
        return ErgoOutputDelta(
            reasoning="".join(reasoning),
            content="".join(content),
            tool_calls=tuple(tool_calls),
        )

    def _feed_reasoning(self, token_id: int, reasoning: list[str]) -> None:
        # Every other id, CONTROL or not, stays in the block: only the close exits.
        if token_id == self._protocol.reasoning_close_id:
            reasoning.append(self._flush_text())
            self._in_reasoning = False
        elif token_id != self._protocol.reasoning_open_id:
            reasoning.append(self._decode_text([token_id]))

    def _feed_payload(
        self, token_id: int, content: list[str], tool_calls: list[ErgoToolCall]
    ) -> None:
        if token_id != self._protocol.function_close_id:
            self._payload_ids.append(token_id)
            return
        payload = self._tokenizer.decode(self._payload_ids)
        self._payload_ids = None
        call = self._parse_tool_call(payload)
        if call is None:
            content.append(payload)
        else:
            tool_calls.append(call)
            self._num_tool_calls += 1

    def _parse_tool_call(self, payload: str) -> Optional[ErgoToolCall]:
        """None for a payload that stays content."""
        if not self._parse_tool_calls:
            return None
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("name"), str)
            or not isinstance(value.get("arguments"), dict)
        ):
            return None
        return ErgoToolCall(
            index=self._num_tool_calls,
            name=value["name"],
            arguments=json.dumps(value["arguments"], ensure_ascii=False),
        )

    def _finish(self, reasoning: list[str], content: list[str]) -> None:
        text = self._flush_text()
        if self._in_reasoning:
            # A block cut off by max_tokens stays reasoning; it is never content.
            reasoning.append(text)
        else:
            content.append(text)
        if self._payload_ids is not None:
            content.append(self._tokenizer.decode(self._payload_ids))
            self._payload_ids = None
        self._ended = True

    def _decode_text(self, token_ids: Sequence[int]) -> str:
        """The text ``token_ids`` add to the current span, decoded with the
        span's preceding ids as context."""
        self._undecoded_ids += token_ids
        context_text = self._tokenizer.decode(self._decode_context_ids)
        text = self._tokenizer.decode(self._decode_context_ids + self._undecoded_ids)
        # A character split across byte-fallback tokens decodes to U+FFFD until
        # its last token arrives.
        if text.endswith("�"):
            return ""
        self._decode_context_ids = (self._decode_context_ids + self._undecoded_ids)[
            -_DECODE_CONTEXT_TOKENS:
        ]
        self._undecoded_ids = []
        return text[len(context_text) :]

    def _flush_text(self) -> str:
        """End the current text span, releasing an incomplete character as is."""
        context_text = self._tokenizer.decode(self._decode_context_ids)
        text = self._tokenizer.decode(self._decode_context_ids + self._undecoded_ids)
        self._decode_context_ids = []
        self._undecoded_ids = []
        return text[len(context_text) :]
