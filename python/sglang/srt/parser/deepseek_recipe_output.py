"""Token-level output parsing for DeepSeek-V4 / V4.1 through deepseek-recipe's
StreamProcessor: `</think>` and the DSML tags are recognized by token ID, as the API
parses them, and tool-call arguments arrive as the API streams them."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Optional

import msgspec

from sglang.srt.function_call.core_types import loads_strict_json
from sglang.srt.parser.deepseek_recipe_renderer import (
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    DeepSeekRecipe,
    load_deepseek_recipe,
)

logger = logging.getLogger(__name__)

# The most tokens one UTF-8 character can span, a byte each.
_MAX_UTF8_BYTES = 4


class RecipeToolCallDelta(msgspec.Struct, frozen=True):
    """A piece of one call's JSON arguments; the first piece also names the call."""

    index: int
    arguments: str
    name: Optional[str] = None


class RecipeOutputDelta(msgspec.Struct, frozen=True):
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[RecipeToolCallDelta, ...] = ()

    def merge(self, other: RecipeOutputDelta) -> RecipeOutputDelta:
        return RecipeOutputDelta(
            reasoning=self.reasoning + other.reasoning,
            content=self.content + other.content,
            tool_calls=self.tool_calls + other.tool_calls,
        )


class RecipeToolCall(msgspec.Struct, frozen=True):
    index: int
    name: str
    arguments: str


def _is_valid_json_object(raw: str) -> bool:
    try:
        return isinstance(loads_strict_json(raw), dict)
    except (ValueError, TypeError):
        return False


_STRING_SCAN_RE = re.compile(r'[\\"]')
_STRUCT_SCAN_RE = re.compile(r'["{}]')


class _OpenToolCallTracker:
    """Lightweight streaming tracker for a single open tool call's JSON object.

    Tracks brace depth and string/escape state in C-speed regex hops while
    holding argument fragments only until the outer ``{...}`` closes. On close
    it validates once with ``json.loads`` and drops the buffered fragments, so
    completed calls retain no fragments and unclosed calls never need a final
    ``json.loads`` pass.
    """

    __slots__ = (
        "index",
        "fragments",
        "depth",
        "in_string",
        "escape",
        "saw_open",
        "closed",
        "valid",
        "invalid",
    )

    def __init__(self, index: int) -> None:
        self.index = index
        self.fragments: list[str] | None = []
        self.depth = 0
        self.in_string = False
        self.escape = False
        self.saw_open = False
        self.closed = False
        self.valid = False
        self.invalid = False

    def push(self, fragment: str) -> None:
        if not fragment:
            return
        if self.invalid:
            return
        if self.closed:
            if fragment.strip():
                self.valid = False
                self.invalid = True
            return

        if self.fragments is not None:
            self.fragments.append(fragment)

        pos = 0
        n = len(fragment)
        if self.escape:
            self.escape = False
            pos = 1

        while pos < n:
            if self.in_string:
                match = _STRING_SCAN_RE.search(fragment, pos)
                if match is None:
                    return
                idx = match.start()
                if fragment[idx] == "\\":
                    if idx + 1 < n:
                        pos = idx + 2
                    else:
                        self.escape = True
                        return
                else:
                    self.in_string = False
                    pos = idx + 1
            elif self.closed:
                if fragment[pos:].strip():
                    self.valid = False
                    self.invalid = True
                    self.fragments = None
                break
            else:
                match = _STRUCT_SCAN_RE.search(fragment, pos)
                if match is None:
                    if not self.saw_open and fragment[pos:].strip():
                        self.invalid = True
                        self.fragments = None
                    return
                idx = match.start()
                ch = fragment[idx]
                if not self.saw_open:
                    if fragment[pos:idx].strip() or ch != "{":
                        self.invalid = True
                        self.fragments = None
                        return
                    self.saw_open = True
                    self.depth = 1
                    pos = idx + 1
                elif ch == '"':
                    self.in_string = True
                    pos = idx + 1
                elif ch == "{":
                    self.depth += 1
                    pos = idx + 1
                else:  # ch == "}"
                    self.depth -= 1
                    pos = idx + 1
                    if self.depth < 0:
                        self.invalid = True
                        self.fragments = None
                        return
                    if self.depth == 0:
                        self.closed = True

        if self.closed and not self.invalid:
            fragments = self.fragments
            self.fragments = None
            raw = (
                ""
                if not fragments
                else fragments[0]
                if len(fragments) == 1
                else "".join(fragments)
            )
            if _is_valid_json_object(raw):
                self.valid = True
            else:
                self.invalid = True


def whole_tool_calls(delta: RecipeOutputDelta) -> list[RecipeToolCall]:
    calls: dict[int, list[str]] = {}
    for piece in delta.tool_calls:
        if piece.name is not None:
            calls[piece.index] = [piece.name, piece.arguments]
        else:
            calls[piece.index][1] += piece.arguments
    return [
        RecipeToolCall(index=index, name=name, arguments=arguments)
        for index, (name, arguments) in sorted(calls.items())
    ]


class DeepSeekRecipeOutputParser:
    """One choice's output through recipe's StreamProcessor, fed the engine's token
    ids. Stops stay SGLang's: the scheduler matches them and `finish` cuts the match.
    `thinking_stage` is recipe's ThinkingInitialStage, None after a non-thinking
    prompt."""

    def __init__(
        self,
        deepseek_recipe: DeepSeekRecipe,
        *,
        thinking_stage: Any,
        parse_tool_calls: bool,
        parse_json_output: bool = False,
        separate_reasoning: bool = True,
        stream_reasoning: bool = True,
        stop: Sequence[str] = (),
        callable_names: Optional[frozenset[str]] = None,
    ):
        recipe = load_deepseek_recipe()
        options = recipe.ParsingOptions(
            parse_tool_calls=parse_tool_calls,
            parse_json_output=parse_json_output,
            thinking_initial_stage=thinking_stage,
            special_tokens=deepseek_recipe.special_tokens,
        )
        # The generator only frames chunks; what is parsed follows `options`.
        request = recipe.ConversationRequest(
            recipe.Conversation(), deepseek_recipe.model_version
        )
        generator = recipe.ChatCompletionRequest.chunk_generator(
            request, "", deepseek_recipe.model
        )
        self._recipe = recipe
        self._processor = recipe.StreamProcessor(
            generator, options, deepseek_recipe.tokenizer
        )
        self._hf_tokenizer = deepseek_recipe.hf_tokenizer
        self._reasoning_as_content = not separate_reasoning
        self._hold_reasoning = separate_reasoning and not stream_reasoning
        self._held_reasoning = ""
        # Ids a stop string may still start in wait until the scheduler rules it
        # out, so a matched stop is cut before recipe has emitted any of it.
        self._stop_hold_chars = max(map(len, stop), default=1) - 1
        self._pending_ids: list[int] = []
        self._callable_names = callable_names
        # recipe's index of each call so far, mapped to the index it is reported
        # at; None for a dropped call.
        self._call_indices: dict[int, Optional[int]] = {}
        self._open_call: Optional[_OpenToolCallTracker] = None
        self.incomplete_tool_call_indices: set[int] = set()
        self.num_consumed_tokens = 0

    def feed(self, token_ids: Sequence[int]) -> RecipeOutputDelta:
        self.num_consumed_tokens += len(token_ids)
        if self._processor.finished:
            return RecipeOutputDelta()
        self._pending_ids += token_ids
        ready = self._release_pending_ids()
        if not ready:
            return RecipeOutputDelta()
        return self._deltas(
            self._processor.push(self._recipe.InferenceChunk.tokens(ready))
        )

    def _release_pending_ids(self) -> list[int]:
        held = len(self._pending_ids)
        while held > 0 and self._stop_hold_chars > len(
            self._hf_tokenizer.decode(
                self._pending_ids[held:], skip_special_tokens=False
            )
        ):
            held -= 1
        # Keep the unfinished character here so recipe never buffers the
        # entire chunk containing it and loses it at a length finish.
        held = self._char_boundary(self._pending_ids, held)
        ready, self._pending_ids = self._pending_ids[:held], self._pending_ids[held:]
        return ready

    def _char_boundary(self, token_ids: list[int], end: int) -> int:
        for cut in range(end, 0, -1):
            tail = self._hf_tokenizer.decode(
                token_ids[max(cut - _MAX_UTF8_BYTES, 0) : cut],
                skip_special_tokens=False,
            )
            if not tail.endswith("�"):
                return cut
        return 0

    def finish(
        self,
        token_ids: Sequence[int],
        finish_reason: dict[str, Any],
        *,
        keep_matched_stop: bool = False,
    ) -> RecipeOutputDelta:
        """The last engine chunk: its ids, less the matched stop, and its reason."""
        self.num_consumed_tokens += len(token_ids)
        if self._processor.finished:
            self._open_call = None
            return RecipeOutputDelta()  # a sticky finish_reason re-sent
        token_ids = self._pending_ids + list(token_ids)
        self._pending_ids = []
        matched = finish_reason.get("matched")
        if isinstance(matched, str):
            token_ids = self._cut_at_stop_string(
                token_ids, matched, keep_stop=keep_matched_stop
            )
        elif (
            isinstance(matched, int)
            and not keep_matched_stop
            and token_ids
            and token_ids[-1] == matched
        ):
            token_ids = token_ids[:-1]
        token_ids = self._without_split_char(token_ids)
        chunks = (
            self._processor.push(self._recipe.InferenceChunk.tokens(token_ids))
            if token_ids
            else []
        )
        if not self._processor.finished:
            reason = {
                "stop": self._recipe.InferenceFinishReason.Stop,
                "length": self._recipe.InferenceFinishReason.Length,
            }.get(finish_reason["type"])
            if reason is None:  # abort: flush the parse without a backend finish
                chunks += self._processor.finish()
            else:
                chunks += self._processor.push(
                    self._recipe.InferenceChunk.finish(reason)
                )
        delta = self._deltas(chunks)
        self._open_call = None
        return delta

    def _track_tool_call_delta(self, call: RecipeToolCallDelta) -> None:
        if call.name is not None:
            tracker = _OpenToolCallTracker(call.index)
            self._open_call = tracker
            self.incomplete_tool_call_indices.add(call.index)
            if call.arguments:
                tracker.push(call.arguments)
                if tracker.valid:
                    self.incomplete_tool_call_indices.discard(call.index)
            return

        tracker = self._open_call
        if tracker is not None and tracker.index == call.index:
            was_valid = tracker.valid
            tracker.push(call.arguments)
            if tracker.valid and not was_valid:
                self.incomplete_tool_call_indices.discard(call.index)
            elif was_valid and not tracker.valid:
                self.incomplete_tool_call_indices.add(call.index)
        elif call.arguments.strip():
            # Trailing non-whitespace delta for an earlier already-closed call.
            self.incomplete_tool_call_indices.add(call.index)

    def _without_split_char(self, token_ids: list[int]) -> list[int]:
        cut = self._char_boundary(token_ids, len(token_ids))
        if cut == len(token_ids):
            return token_ids
        text = self._hf_tokenizer.decode(token_ids[cut:], skip_special_tokens=False)
        return (
            token_ids[:cut]
            + self._hf_tokenizer.encode(text.rstrip("�"), add_special_tokens=False).ids
        )

    def _cut_at_stop_string(
        self, token_ids: list[int], stop: str, *, keep_stop: bool
    ) -> list[int]:
        # The scheduler matched `stop` in the decoded text and ended on the token
        # completing it; the earliest match ending there starts at most
        # len(stop) - 1 characters before that token. A stop not found there, as
        # a `stop_regex` pattern is not, is not cut.
        decode = self._hf_tokenizer.decode
        start = len(token_ids) - 1
        text = decode(token_ids[start:], skip_special_tokens=False)
        reach = len(text) + len(stop) - 1
        tokens_past_reach = 0
        while start > 0 and (stop not in text or len(text) < reach):
            if len(text) >= reach:
                # A character split across tokens decodes whole only with all of them.
                if tokens_past_reach == _MAX_UTF8_BYTES:
                    break
                tokens_past_reach += 1
            start -= 1
            text = decode(token_ids[start:], skip_special_tokens=False)
        cut = text.find(stop)
        if cut == -1:
            return token_ids
        if keep_stop:
            cut += len(stop)
        return (
            token_ids[:start]
            + self._hf_tokenizer.encode(text[:cut], add_special_tokens=False).ids
        )

    def _reported_call(
        self, call: RecipeToolCallDelta
    ) -> Optional[RecipeToolCallDelta]:
        """`call` at the index it is reported at; None when it belongs to a call
        outside `callable_names`."""
        if self._callable_names is None:
            return call
        if call.name is not None:
            index = None
            if call.name in self._callable_names:
                index = sum(kept is not None for kept in self._call_indices.values())
            # No callable name is `tool_choice: none`, which drops calls by design.
            elif self._callable_names:
                logger.warning(
                    "Model attempted to call undefined function: %s", call.name
                )
            self._call_indices[call.index] = index
        index = self._call_indices[call.index]
        if index is None:
            return None
        return msgspec.structs.replace(call, index=index)

    def _deltas(self, chunks: list[Any]) -> RecipeOutputDelta:
        delta = RecipeOutputDelta()
        for chunk in chunks:
            choice = json.loads(chunk.to_json())["choices"][0]
            piece = choice["delta"]
            if piece.get("role"):  # the handler emits its own role chunk
                continue
            reasoning = piece.get("reasoning_content") or ""
            content = piece.get("content") or ""
            tool_calls = tuple(
                call
                for call in map(
                    self._reported_call,
                    (
                        RecipeToolCallDelta(
                            index=call["index"],
                            arguments=call["function"]["arguments"],
                            name=call["function"].get("name"),
                        )
                        for call in piece.get("tool_calls") or ()
                    ),
                )
                if call is not None
            )
            for call in tool_calls:
                self._track_tool_call_delta(call)
            if self._reasoning_as_content:
                content, reasoning = reasoning + content, ""
            if self._hold_reasoning:
                self._held_reasoning += reasoning
                reasoning = ""
                if content or tool_calls or choice["finish_reason"]:
                    reasoning, self._held_reasoning = self._held_reasoning, ""
            delta = delta.merge(
                RecipeOutputDelta(
                    reasoning=reasoning, content=content, tool_calls=tool_calls
                )
            )
        return delta


def parse_output_text(
    deepseek_recipe: DeepSeekRecipe,
    text: str,
    *,
    parse_tool_calls: bool,
    thinking: Optional[bool] = None,
) -> RecipeOutputDelta:
    """`text` parsed as a whole output; the markers it spells count as the tokens
    the model would have sampled. With `thinking` None, text that opens with
    `<think>` or closes a thinking block is reasoning up to `</think>`."""
    tokenizer = deepseek_recipe.hf_tokenizer
    output_ids = tokenizer.encode(text, add_special_tokens=False).ids
    if thinking is None:
        thinking = output_ids[:1] == [tokenizer.token_to_id(THINK_START_TOKEN)]
        if thinking:
            output_ids = output_ids[1:]
        thinking = thinking or tokenizer.token_to_id(THINK_END_TOKEN) in output_ids
    parser = DeepSeekRecipeOutputParser(
        deepseek_recipe,
        thinking_stage=deepseek_recipe.parse_start(thinking=thinking),
        parse_tool_calls=parse_tool_calls,
    )
    return parser.finish(output_ids, {"type": "stop"})
