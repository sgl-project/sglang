import inspect
import re
from typing import Dict, List, Optional, Tuple, Type

from transformers import PreTrainedTokenizerBase

from sglang.srt.entrypoints.openai.protocol import (
    JSON_RESPONSE_FORMATS,
    ChatCompletionMessageContentTextPart,
    ChatCompletionRequest,
    ResponsesRequest,
)
from sglang.srt.function_call.hunyuan_detector import resolve_hunyuan_tokens
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_wrappers,
)
from sglang.srt.function_call.muse_glimmer_format import (
    COMMENTARY_RECIPIENT,
    EOM,
    EOT,
    MAX_CHANNEL_MARKER,
    MESSAGE,
    REASONING_RECIPIENT,
    RECIPIENT_RE,
    START,
    could_start_header,
    has_atem_markers,
    partial_marker_len,
)
from sglang.srt.parser.answer_frame import (
    AnswerFrame,
    InklingAnswerFrame,
    MuseAnswerFrame,
)
from sglang.srt.parser.beam import BeamReasoningDetector
from sglang.srt.parser.harmony_parser import HarmonyParser
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_CONTROL_TOKENS,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)
from sglang.srt.parser.response_template import (
    ResponseTemplateReasoningDetector,
    grammar_holds_calls,
)


class StreamingParseResult:
    """Result of streaming incremental parsing."""

    def __init__(
        self,
        normal_text: Optional[str] = None,
        reasoning_text: Optional[str] = None,
    ):
        self.normal_text = normal_text or ""
        self.reasoning_text = reasoning_text or ""


class BaseReasoningFormatDetector:
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(
        self,
        think_start_token: str,
        think_end_token: str,
        think_excluded_tokens: Optional[List[str]] = None,
        force_reasoning: bool = False,
        stream_reasoning: bool = True,
        tool_start_token: Optional[str] = None,
        continue_final_message: bool = False,
        previous_content: str = "",
        thinks_internally: bool = False,
        reasoning_default: str = "always",
        force_nonempty_content: bool = False,
        tool_start_at_line_start: bool = False,
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.think_excluded_tokens = think_excluded_tokens
        self.tool_start_token = tool_start_token
        # Only a tool_start_token that begins a line interrupts reasoning, so
        # the model mentioning the tag mid-sentence does not end the block.
        self.tool_start_at_line_start = tool_start_at_line_start
        self.force_reasoning = force_reasoning
        self._in_reasoning = force_reasoning
        self.stream_reasoning = stream_reasoning
        self.thinks_internally = thinks_internally
        self.reasoning_default = reasoning_default

        self._buffer = ""
        self._streamed_reasoning_tail = ""
        self.stripped_think_start = False
        self.think_start_self_label = ""

        self._force_nonempty_content = force_nonempty_content
        self._accumulated_reasoning = ""

        self.continue_final_message = continue_final_message
        if self.continue_final_message:
            self.previous_content = previous_content
            self.previous_count = len(previous_content)
        else:
            self.previous_content = ""
            self.previous_count = 0

        last_start = (
            self.previous_content.rfind(self.think_start_token)
            if self.think_start_token
            else -1
        )
        last_end = (
            self.previous_content.rfind(self.think_end_token)
            if self.think_end_token
            else -1
        )
        if last_start != -1 and last_start > last_end:
            self._in_reasoning = True
        elif last_end != -1:
            self._in_reasoning = False

    @property
    def in_reasoning(self) -> bool:
        return self._in_reasoning

    def observe_output_ids(self, token_ids: Optional[List[int]]) -> None:
        """Record newly generated output token IDs before parsing their text."""

    def get_think_end_token_ids(self, tokenizer: PreTrainedTokenizerBase) -> List[int]:
        return tokenizer.encode(self.think_end_token, add_special_tokens=False)

    def get_think_end_lookahead_id(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> Optional[int]:
        """Token that ends the reasoning without belonging to it; None if none."""
        return None

    def get_optional_think_start_token_id(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> Optional[int]:
        """Optional reasoning opener; None means reasoning starts with the first token.
        A token ID allows the model to begin with either reasoning or an answer."""
        return None

    def get_self_opened_think_start_token_ids(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> Optional[List[int]]:
        """Start tag the model emits itself when it chooses to think unforced; None if it never does."""
        return None

    def get_think_implicit_end_tokens(self) -> tuple[tuple[str, bool], ...]:
        """Markers that implicitly close reasoning without emitting think_end_token.

        Each entry is ``(marker, skip_in_stop_search)`` where ``skip_in_stop_search``
        is True for hidden channel wrappers stripped from visible output (so stop
        matching resumes after the marker rather than matching inside it).
        """
        return ((self.tool_start_token, False),) if self.tool_start_token else ()

    def get_answer_frame(self) -> Optional[AnswerFrame]:
        return None

    def _maybe_apply_force_nonempty_content(
        self, ret: StreamingParseResult
    ) -> StreamingParseResult:
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def _find_tool_start(self, text: str, preceded_by: str = "") -> int:
        """Index of the first tool_start_token that interrupts reasoning, or -1.

        `preceded_by` is the character just before `text`, for a streaming
        buffer whose leading newline was already emitted as reasoning."""
        if not self.tool_start_token:
            return -1
        idx = text.find(self.tool_start_token)
        while idx != -1:
            prev = text[idx - 1] if idx > 0 else preceded_by
            # Nothing precedes the token at the absolute start of generation;
            # that counts as line start too.
            if not self.tool_start_at_line_start or prev in ("", "\n"):
                return idx
            idx = text.find(self.tool_start_token, idx + 1)
        return -1

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses reasoning sections in the provided text.
        Returns both reasoning content and normal text separately.
        """
        return self._maybe_apply_force_nonempty_content(
            self._detect_and_parse_impl(text)
        )

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        in_reasoning = self._in_reasoning or self.think_start_token in text

        if not in_reasoning:
            return StreamingParseResult(normal_text=text)

        # The text is considered to be in a reasoning block.
        think_start_text = self.think_start_token + self.think_start_self_label
        processed_text = text
        while processed_text.startswith(think_start_text):
            processed_text = processed_text[len(think_start_text) :]

        end_idx = processed_text.find(self.think_end_token)
        if self._in_reasoning or self.think_end_token not in self.previous_content:
            # Check for tool_start_token interruption. A marker before the think end
            # still ends the block: streaming and the grammar cannot see that end yet.
            tool_idx = self._find_tool_start(processed_text)
            if tool_idx != -1 and (end_idx == -1 or tool_idx < end_idx):
                reasoning_text = processed_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = processed_text[tool_idx:]
                return StreamingParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            if end_idx == -1:
                # Assume reasoning was truncated before end token
                return StreamingParseResult(
                    reasoning_text=self._strip_partial_tool_start(processed_text)
                )

        # Extract reasoning content
        if end_idx != -1:
            splits = processed_text.split(self.think_end_token, maxsplit=1)
            reasoning_text = splits[0]
            normal_text = splits[1]

            return StreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )
        else:
            # think_end_token is in self.previous_content for continue_final_message=True case
            return StreamingParseResult(normal_text=processed_text)

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        """
        Streaming incremental parsing for reasoning content.
        Handles partial reasoning tags and content.

        If stream_reasoning is False:
            Accumulates reasoning content until the end tag is found
        If stream_reasoning is True:
            Streams reasoning content as it arrives
        """
        ret = self._parse_streaming_increment_impl(new_text)
        if self._force_nonempty_content:
            if self._in_reasoning:
                self._accumulated_reasoning += ret.reasoning_text
            else:
                self._accumulated_reasoning = ""
        return ret

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        self._buffer += new_text
        current_text = self._buffer

        think_start_text = self.think_start_token + self.think_start_self_label

        # If the current text is a prefix of the think token, keep buffering
        tokens_to_check = [think_start_text, self.think_end_token]
        if self.tool_start_token:
            tokens_to_check.append(self.tool_start_token)
        if any(
            token.startswith(current_text) and token != current_text
            for token in tokens_to_check
        ):
            return StreamingParseResult()

        # Strip `<think>` token if present
        if not self.stripped_think_start and think_start_text in current_text:
            current_text = current_text.replace(think_start_text, "", 1)
            # Write back, or stream_reasoning=False carries the token into finish().
            self._buffer = current_text
            self.stripped_think_start = True
            self._in_reasoning = True

        end_idx = current_text.find(self.think_end_token) if self._in_reasoning else -1
        tool_idx = (
            self._find_tool_start(current_text, self._streamed_reasoning_tail)
            if self._in_reasoning
            else -1
        )

        # Handle end of reasoning block; an earlier tool_start_token ends it instead,
        # as it does when the two arrive in separate chunks.
        if end_idx != -1 and (tool_idx == -1 or end_idx < tool_idx):
            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            return StreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )

        # Continue with reasoning content
        if self._in_reasoning:
            # Check for tool_start_token interruption
            if tool_idx != -1:
                reasoning_text = current_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = current_text[tool_idx:]
                self._buffer = ""
                self._in_reasoning = False
                return StreamingParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            if self.stream_reasoning:
                # Minus any trailing slice that could be a token split across chunks.
                holdback_tokens = [self.think_end_token]
                if self.tool_start_token:
                    holdback_tokens.append(self.tool_start_token)
                if not self.stripped_think_start:
                    # force_reasoning never saw the opening token; it can still split.
                    holdback_tokens.append(think_start_text)
                holdback = max(
                    self._ends_with_partial_token(current_text, token)
                    for token in holdback_tokens
                )
                self._buffer = current_text[len(current_text) - holdback :]
                reasoning_text = current_text[: len(current_text) - holdback]
                if reasoning_text:
                    self._streamed_reasoning_tail = reasoning_text[-1]
                return StreamingParseResult(reasoning_text=reasoning_text)
            else:
                return StreamingParseResult()

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return StreamingParseResult(normal_text=current_text)

        return StreamingParseResult()

    def _strip_leading_think_start(self, text: str) -> str:
        think_start_text = self.think_start_token + self.think_start_self_label
        if text.startswith(think_start_text):
            return text[len(think_start_text) :]
        return text

    @staticmethod
    def _ends_with_partial_token(buffer: str, token: str) -> int:
        """Length of the longest trailing slice of `buffer` that is a strict prefix
        of `token`. Longest, so a token whose prefix repeats inside itself does not
        get cut short and leak the rest of the marker."""
        for i in range(min(len(buffer), len(token) - 1), 0, -1):
            if token.startswith(buffer[-i:]):
                return i
        return 0

    def _strip_partial_tool_start(self, text: str, preceded_by: str = "") -> str:
        """Drop a trailing partial tool-start token that begins a line: generation
        ended mid-tag, and flushing the fragment as reasoning would surface raw
        markup to the client. `preceded_by` is as in `_find_tool_start`."""
        if not self.tool_start_at_line_start or not text:
            return text
        n = self._ends_with_partial_token(text, self.tool_start_token or "")
        if n == 0:
            return text
        start = len(text) - n
        prev = text[start - 1] if start > 0 else preceded_by
        if prev in ("", "\n"):
            return text[:start]
        return text

    def finish(self) -> StreamingParseResult:
        """Flush reasoning still buffered when the stream ends before the end token
        (e.g. max_tokens cut it short), instead of dropping it: the whole block under
        stream_reasoning=False, the held-back token suffix under stream_reasoning=True.
        force_nonempty_content emits it as normal_text, else as reasoning_text."""
        if not self._in_reasoning:
            # Same as the reasoning-side flush below: a held-back slice that never
            # became a token is content.
            leftover = self._buffer
            self._buffer = ""
            return StreamingParseResult(normal_text=leftover)

        # Defensive: subclasses that fill _buffer themselves may not have stripped
        # the opening think token that _parse_streaming_increment_impl removes.
        buffer = self._strip_leading_think_start(self._buffer)
        buffer = self._strip_partial_tool_start(buffer, self._streamed_reasoning_tail)
        self._buffer = ""

        if self._force_nonempty_content:
            normal_text = self._accumulated_reasoning + buffer
            self._accumulated_reasoning = ""
            if normal_text:
                return StreamingParseResult(normal_text=normal_text)
            return StreamingParseResult()

        if buffer:
            return StreamingParseResult(reasoning_text=buffer)

        return StreamingParseResult()


class DeepSeekR1Detector(BaseReasoningFormatDetector):
    """
    Detector for DeepSeek-R1 model.
    Assumes reasoning format:
      (<think>)*(.*)</think>
    Returns all the text before the </think> tag as `reasoning_text`
    and the rest of the text as `normal_text`.

    Supported models:
      - DeepSeek-R1: Always generates thinking content without <think> start tag
      - DeepSeek-R1-0528: Generates thinking content with <think> start tag

    Format patterns:
      - DeepSeek-R1: "I need to think about this...</think>The answer is 42."
      - DeepSeek-R1-0528: "<think>I need to think about this...</think>The answer is 42."

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        # DeepSeek-R1 is assumed to be reasoning until `</think>` token
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        # https://github.com/sgl-project/sglang/pull/3202#discussion_r1950153599


class GigaChat4Detector(BaseReasoningFormatDetector):
    """Split the template-prefilled think block according to the request's mode."""

    _end_markers = ("</s>", "<|message_sep|>")
    _trailing_markers = re.compile(r"(?:</s>|<\|message_sep\|>)+\s*$")

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="reasoning",
            force_nonempty_content=force_nonempty_content,
        )
        self._terminal_buffer = ""
        self._finishing = False

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        text = self._trailing_markers.sub("", text)
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=text)
        text = text.removeprefix(self.think_start_token)
        reasoning_text, _, normal_text = text.partition(self.think_end_token)
        return StreamingParseResult(
            reasoning_text=reasoning_text, normal_text=normal_text
        )

    def _strip_leading_think_start(self, text: str) -> str:
        return text

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        new_text = self._terminal_buffer + new_text
        self._terminal_buffer = ""
        if not self._finishing:
            holdback = max(
                self._ends_with_partial_token(new_text, marker)
                for marker in self._end_markers
            )
            end = len(new_text) - holdback
            trailing = self._trailing_markers.search(new_text[:end])
            if trailing is not None:
                end = trailing.start()
            self._terminal_buffer = new_text[end:]
            new_text = new_text[:end]

        # The template prefills the think block; answer text cannot reopen it.
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=new_text)
        pending = self._buffer + new_text
        if not (
            pending.startswith(self.think_start_token)
            or self.think_start_token.startswith(pending)
        ):
            self.stripped_think_start = True
        return super()._parse_streaming_increment_impl(new_text)

    def finish(self) -> StreamingParseResult:
        self._finishing = True
        self._terminal_buffer = self._trailing_markers.sub("", self._terminal_buffer)
        result = self.parse_streaming_increment("")
        end = super().finish()
        return StreamingParseResult(
            reasoning_text=result.reasoning_text + end.reasoning_text,
            normal_text=result.normal_text + end.normal_text,
        )


class IQuestQ1ReasoningDetector(BaseReasoningFormatDetector):
    @staticmethod
    def thinking_enabled(chat_kwargs):
        thinking = chat_kwargs.get("thinking")
        enable_thinking = chat_kwargs.get("enable_thinking")
        return (
            True
            if thinking is None and enable_thinking is None
            else bool(thinking or enable_thinking)
        )

    def __init__(
        self,
        stream_reasoning=True,
        force_reasoning=True,
        continue_final_message=False,
        previous_content="",
        force_nonempty_content=False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
        )


class Step5Detector(BaseReasoningFormatDetector):
    """Step5 always reasons first; ``<tool_call>`` also ends the reasoning."""

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str | list | None = "",
        force_nonempty_content: bool = False,
    ):
        if isinstance(previous_content, list):
            previous_content = " ".join(
                part.text
                for part in previous_content
                if isinstance(part, ChatCompletionMessageContentTextPart)
            )
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content or "",
            force_nonempty_content=force_nonempty_content,
        )
        if self._find_tool_start(self.previous_content) != -1:
            self._in_reasoning = False

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        # The template opens the think block; text after it ends cannot reopen it,
        # and only a leading <think> is the model's own opening tag.
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=new_text)
        pending = self._buffer + new_text
        if not (
            pending.startswith(self.think_start_token)
            or self.think_start_token.startswith(pending)
        ):
            self.stripped_think_start = True
        return super()._parse_streaming_increment_impl(new_text)


class Qwen3Detector(BaseReasoningFormatDetector):
    """
    Detector for Qwen3 models (e.g., Qwen/Qwen3-235B-A22B).
    Assumes reasoning format:
      (<think>)*(.*)</think>

    Qwen3 models released before 07/2025 supports switching between thinking mode and normal
    mode using `enable_thinking` parameter in the request parameter.
      - enable_thinking=True: "<think>reasoning content</think>The answer is 42."
      - enable_thinking=False: "The answer is 42." (no thinking tokens)

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        think_excluded_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<|im_end|>",
            "<|endoftext|>",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            # Qwen3.5 sometimes opens ``<tool_call>`` without closing
            # ``</think>``; treat it as an implicit reasoning close.
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )


class Qwen4ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning of Qwen4: the prompt opens the think block and ``</think>`` closes it.

    The generation prompt ends with ``<think>``, or with ``<think></think>`` when
    thinking is off, so the output never opens a block itself: with thinking off
    all of it is the answer, and with thinking on only ``</think>`` ends the
    reasoning. A ``<think>`` or ``<tool_call>`` written inside either part is text.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ):
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=[
                "<tool_call>",
                "</tool_call>",
                "<|im_end|>",
                "<|endoftext|>",
            ],
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        # A continued assistant message never reopens the block either.
        self._in_reasoning = force_reasoning and (
            self.think_end_token not in self.previous_content
        )
        # An echoed opening token is dropped only at the very start of the output.
        self._at_output_start = not self.previous_content
        self._tokenizer = tokenizer
        self._think_start_token_id = (
            _single_token_id(tokenizer, self.think_start_token)
            if tokenizer is not None
            else None
        )
        self._think_end_token_id = (
            _single_token_id(tokenizer, self.think_end_token)
            if tokenizer is not None
            else None
        )
        self._has_observed_ids = False
        self._pending_ids: List[int] = []
        self._reasoning_ids: List[int] = []
        self._after_think_end_ids: List[int] = []
        self._awaiting_think_end_text = False
        self._expected_spelled_before_end = 0
        self._emitted_reasoning_len = 0
        self._emitted_reasoning_tail = ""
        self._emitted_spelled_end_count = 0
        self._strip_pending_think_start = False

    def get_think_end_token_ids(self, tokenizer: PreTrainedTokenizerBase) -> List[int]:
        token_id = _single_token_id(tokenizer, self.think_end_token)
        if token_id is None:
            return super().get_think_end_token_ids(tokenizer)
        return [token_id]

    def observe_output_ids(self, token_ids: Optional[List[int]]) -> None:
        if token_ids:
            self._has_observed_ids = True
            self._pending_ids.extend(token_ids)

    def _use_token_ids(self) -> bool:
        return self._think_end_token_id is not None and self._has_observed_ids

    def _decode_ids(
        self, token_ids: List[int], *, skip_special_tokens: bool = False
    ) -> str:
        if not token_ids or self._tokenizer is None:
            return ""
        try:
            return self._tokenizer.decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
                spaces_between_special_tokens=False,
            )
        except TypeError:
            return self._tokenizer.decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
            )

    def _record_emitted_reasoning(self, text: str) -> None:
        if not text:
            return
        tail_len = len(self.think_end_token) - 1
        window = self._emitted_reasoning_tail + text
        self._emitted_spelled_end_count += window.count(self.think_end_token)
        self._emitted_reasoning_len += len(text)
        self._emitted_reasoning_tail = window[-tail_len:] if tail_len > 0 else ""

    def _clear_token_id_buffers(self) -> None:
        self._reasoning_ids.clear()
        self._after_think_end_ids.clear()
        self._awaiting_think_end_text = False
        self._strip_pending_think_start = False

    def _consume_pending_think_start(self, text: str) -> Optional[str]:
        buf = self._buffer + text
        if not buf:
            return None
        if buf.startswith(self.think_start_token):
            self._strip_pending_think_start = False
            self._buffer = ""
            return buf[len(self.think_start_token) :]
        if self.think_start_token.startswith(buf):
            self._buffer = buf
            return None
        # Special start token was omitted from text (e.g. skip_special_tokens=True).
        self._strip_pending_think_start = False
        self._buffer = ""
        return buf

    def _record_token_ids_for_reasoning(self, ids: List[int]) -> None:
        if not ids:
            return
        if self._awaiting_think_end_text:
            self._after_think_end_ids.extend(ids)
            return
        try:
            end_idx = ids.index(self._think_end_token_id)
        except ValueError:
            self._reasoning_ids.extend(ids)
            return
        self._reasoning_ids.extend(ids[:end_idx])
        self._after_think_end_ids.extend(ids[end_idx + 1 :])
        self._expected_spelled_before_end = self._decode_ids(self._reasoning_ids).count(
            self.think_end_token
        )
        self._awaiting_think_end_text = True

    def _split_buffered_at_omitted_think_end(self, buf: str) -> Tuple[str, str]:
        if not self._reasoning_ids:
            return "", buf
        before_text = self._decode_ids(self._reasoning_ids, skip_special_tokens=True)
        rem_reasoning = before_text[self._emitted_reasoning_len :]
        if rem_reasoning and buf.startswith(rem_reasoning):
            return rem_reasoning, buf[len(rem_reasoning) :]
        if not rem_reasoning:
            return "", buf
        if not self._after_think_end_ids:
            return buf, ""
        after_text = self._decode_ids(
            self._after_think_end_ids, skip_special_tokens=True
        )
        if after_text and buf.endswith(after_text):
            return buf[: len(buf) - len(after_text)], after_text
        split_at = min(len(rem_reasoning), len(buf))
        return buf[:split_at], buf[split_at:]

    def _try_resolve_pending_think_end(self) -> Optional[StreamingParseResult]:
        buf = self._buffer
        tail = self._emitted_reasoning_tail
        remaining_spelled = max(
            0, self._expected_spelled_before_end - self._emitted_spelled_end_count
        )
        search_text = tail + buf
        pos = -1
        search_from = 0
        for _ in range(remaining_spelled + 1):
            pos = search_text.find(self.think_end_token, search_from)
            if pos == -1:
                break
            search_from = pos + len(self.think_end_token)
        if pos != -1 and pos >= len(tail):
            split_pos = pos - len(tail)
            chunk_reasoning = buf[:split_pos]
            normal_text = buf[split_pos + len(self.think_end_token) :]
            self._buffer = ""
            self._in_reasoning = False
            self._clear_token_id_buffers()
            return StreamingParseResult(
                reasoning_text=chunk_reasoning, normal_text=normal_text
            )

        # Real </think> text has not arrived yet. When output_ids run ahead of
        # text (e.g. detokenizer holding back an incomplete UTF-8 character),
        # keep buffering any spelled </think> until the real delimiter arrives.
        # Only fall back to skip_special_tokens splitting once text strictly
        # past the reasoning prefix diverges from </think>.
        if not buf:
            return None
        before_skip = self._decode_ids(self._reasoning_ids, skip_special_tokens=True)
        rem_reasoning = before_skip[self._emitted_reasoning_len :]
        if len(buf) <= len(rem_reasoning):
            return None
        if rem_reasoning and not buf.startswith(rem_reasoning):
            return None
        suffix = buf[len(rem_reasoning) :]
        if self.think_end_token.startswith(suffix):
            return None
        chunk_reasoning, normal_text = self._split_buffered_at_omitted_think_end(buf)
        self._buffer = ""
        self._in_reasoning = False
        self._clear_token_id_buffers()
        return StreamingParseResult(
            reasoning_text=chunk_reasoning, normal_text=normal_text
        )

    def _split_at_think_end(
        self, text: str, before_ids: List[int], after_ids: List[int]
    ) -> Tuple[str, str]:
        spelled_before = (
            self._decode_ids(before_ids).count(self.think_end_token)
            if before_ids
            else 0
        )
        pos = -1
        search_from = 0
        for _ in range(spelled_before + 1):
            pos = text.find(self.think_end_token, search_from)
            if pos == -1:
                break
            search_from = pos + len(self.think_end_token)
        if pos != -1:
            return text[:pos], text[pos + len(self.think_end_token) :]
        # The special token was omitted from `text` (e.g. skip_special_tokens=True).
        if not before_ids:
            return "", text
        if not after_ids:
            return text, ""
        before_text = self._decode_ids(before_ids, skip_special_tokens=True)
        if text.startswith(before_text):
            return before_text, text[len(before_text) :]
        after_text = self._decode_ids(after_ids, skip_special_tokens=True)
        if text.endswith(after_text):
            return text[: len(text) - len(after_text)], after_text
        return before_text, after_text

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        ids = self._pending_ids
        self._pending_ids = []
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=text)
        if self._use_token_ids():
            if self._at_output_start and ids:
                if (
                    self._think_start_token_id is not None
                    and ids[0] == self._think_start_token_id
                ):
                    ids = ids[1:]
                    text = text.removeprefix(self.think_start_token)
                self._at_output_start = False
            try:
                end_idx = ids.index(self._think_end_token_id)
            except ValueError:
                return StreamingParseResult(reasoning_text=text)
            reasoning_text, normal_text = self._split_at_think_end(
                text, ids[:end_idx], ids[end_idx + 1 :]
            )
            return StreamingParseResult(
                reasoning_text=reasoning_text, normal_text=normal_text
            )
        if self._at_output_start:
            text = text.removeprefix(self.think_start_token)
        reasoning_text, _, normal_text = text.partition(self.think_end_token)
        return StreamingParseResult(
            reasoning_text=reasoning_text, normal_text=normal_text
        )

    def _strip_leading_think_start(self, text: str) -> str:
        return text

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        ids = self._pending_ids
        self._pending_ids = []
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=new_text)
        if self._use_token_ids():
            if self._at_output_start and (ids or new_text):
                if (
                    ids
                    and self._think_start_token_id is not None
                    and ids[0] == self._think_start_token_id
                ):
                    ids = ids[1:]
                    self._strip_pending_think_start = True
                self._at_output_start = False
            self._record_token_ids_for_reasoning(ids)
            if self._strip_pending_think_start:
                stripped = self._consume_pending_think_start(new_text)
                if stripped is None:
                    return StreamingParseResult()
                new_text = stripped
            if self._awaiting_think_end_text:
                self._buffer += new_text
                resolved = self._try_resolve_pending_think_end()
                return resolved if resolved is not None else StreamingParseResult()
            if not self.stream_reasoning:
                self._buffer += new_text
                return StreamingParseResult()
            self._record_emitted_reasoning(new_text)
            return StreamingParseResult(reasoning_text=new_text)
        current_text = self._buffer + new_text
        if self._at_output_start:
            if (
                self.think_start_token.startswith(current_text)
                and current_text != self.think_start_token
            ):
                self._buffer = current_text
                return StreamingParseResult()
            current_text = current_text.removeprefix(self.think_start_token)
            self._at_output_start = False

        reasoning_text, end_token, normal_text = current_text.partition(
            self.think_end_token
        )
        if end_token:
            self._buffer = ""
            self._in_reasoning = False
            return StreamingParseResult(
                reasoning_text=reasoning_text, normal_text=normal_text
            )
        if not self.stream_reasoning:
            self._buffer = current_text
            return StreamingParseResult()
        holdback = self._ends_with_partial_token(current_text, self.think_end_token)
        self._buffer = current_text[len(current_text) - holdback :]
        return StreamingParseResult(
            reasoning_text=current_text[: len(current_text) - holdback]
        )

    def finish(self) -> StreamingParseResult:
        if self._strip_pending_think_start:
            self._strip_pending_think_start = False
            if self._buffer.startswith(self.think_start_token):
                self._buffer = self._buffer[len(self.think_start_token) :]
        if self._awaiting_think_end_text:
            resolved = self._try_resolve_pending_think_end()
            if resolved is not None:
                self._accumulated_reasoning = ""
                return resolved
            buf = self._buffer
            chunk_reasoning, normal_text = self._split_buffered_at_omitted_think_end(
                buf
            )
            self._buffer = ""
            self._in_reasoning = False
            self._accumulated_reasoning = ""
            self._clear_token_id_buffers()
            return StreamingParseResult(
                reasoning_text=chunk_reasoning, normal_text=normal_text
            )
        self._clear_token_id_buffers()
        return super().finish()


class Ernie5_5ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning of ERNIE 5.5 Flash: ``<ernie:think> ... </ernie:think>``.

    A tool-call start inside the think block closes it implicitly.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
        prompt_closed_reasoning: bool = False,
    ):
        super().__init__(
            "<ernie:think>",
            "</ernie:think>",
            think_excluded_tokens=[
                "<ernie:tool_call>",
                "</ernie:tool_call>",
                "<|ernie:im_end|>",
                "<|ERNIE_MASK|>",
            ],
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<ernie:tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        if continue_final_message and prompt_closed_reasoning:
            # Other renderers append the prefix as is, left to the base detection.
            self._in_reasoning = False


class KimiDetector(BaseReasoningFormatDetector):
    """
    Detector for Kimi Thinking model.
    Assumes reasoning format:
      ◁think▷*(.*)◁/think▷
    Returns all the text before the ◁/think▷ tag as `reasoning_text`
    and the rest of the text as `normal_text`.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "◁think▷",
            "◁/think▷",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )


class KimiK2Detector(BaseReasoningFormatDetector):
    """
    Detector for Kimi K2 models.
    Assumes reasoning format:
      (<think>)*(.*)</think>

    Kimi K2 can switch from reasoning to tool-call section with
    `<|tool_calls_section_begin|>` before emitting `</think>`.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        think_excluded_tokens = [
            "<think>",
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>",
            "<|tool_call_argument_begin|>",
            "<|tool_call_section_end|>",
            "<|tool_call_end|>",
            "[EOS]",
            "<|im_end|>",
            "<|end_header_id|>",
            "[EOT]",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<|tool_calls_section_begin|>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="thinking",
            force_nonempty_content=force_nonempty_content,
        )


class K2V3Detector(BaseReasoningFormatDetector):
    """Reasoning detector for canonical K2 Horizon IFM tokens.

    K2 Horizon's template prefills the opening token, so generated text starts
    inside reasoning and this parser is always forced on. ``reasoning_effort``
    selects the matching IFM token pair.
    """

    _EFFORT_TOKENS = {
        "high": ("<ifm|think>", "</ifm|think>"),
        "medium": ("<ifm|think_fast>", "</ifm|think_fast>"),
        "low": ("<ifm|think_faster>", "</ifm|think_faster>"),
    }

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
        reasoning_effort: object = "high",
    ):
        if not force_reasoning:
            raise ValueError("K2-v3 reasoning parser requires force_reasoning=True")

        # Five release templates reject unsupported levels. The 0.9B template's
        # fallback emits the medium token, so medium is the only possible wire
        # format for an unsupported value that reaches generation.
        effort = (
            reasoning_effort
            if isinstance(reasoning_effort, str)
            and reasoning_effort in self._EFFORT_TOKENS
            else "medium"
        )
        start_token, end_token = self._EFFORT_TOKENS[effort]
        super().__init__(
            start_token,
            end_token,
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
            # Common prefix of the singular and plural tool-call open tags.
            # This also closes reasoning for a malformed turn that omits its
            # explicit </ifm|think...> token.
            tool_start_token="<ifm|tool_call",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="always",
            force_nonempty_content=force_nonempty_content,
        )
        # Catalog only: scheduler-side request validation encodes these, but
        # the active matcher must use just the delimiter selected above.
        self.request_selectable_think_end_tokens = tuple(
            tokens[1] for tokens in self._EFFORT_TOKENS.values()
        )


class KimiK3Detector(BaseReasoningFormatDetector):
    """Detector for the Kimi K3 XTML think channel.

    K3 wraps reasoning as ``<|open|>think<|sep|>...<|close|>think<|sep|>``
    where each marker is a multi-token special sequence, so partial markers
    can straddle streaming chunks and must be held back. In thinking mode
    the serving layer may feed the open marker as the generation prefix, so
    output can begin inside the think channel with no open marker
    (``force_reasoning=True`` covers this).

    Post-reasoning content is unwrapped from the XTML ``response`` /
    ``message`` markers; a ``tools`` channel is passed through raw for the
    kimi_k3 tool-call detector.

    The model does not always honour the pre-filled think channel: on very long
    prompts (~1M tokens) it sometimes emits a zero-length think section and
    writes the reply directly, closing with
    ``<|close|>response<|sep|><|close|>message<|sep|>`` and never producing
    ``<|close|>think<|sep|>`` or ``<|open|>response<|sep|>``. A bare
    ``<|close|>response<|sep|>`` therefore proves the preceding text was the
    response channel, and it is reported as content rather than reasoning
    (see :meth:`_skipped_think_channel`).
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        # strict-thinking flattens these to single token ids, so the full marker
        # "<|open|>response<|sep|>" is inexpressible. The bare name works: it
        # follows <|open|> unspaced, so it tokenizes to the no-space variant, not
        # the " response"/" message" tokens prose uses -- at the cost of not being
        # able to start those words unspaced mid-reasoning. tools is left out on
        # purpose: the model may jump from think straight into that channel.
        think_excluded_tokens = [
            "response",
            "message",
            "<|end_of_msg|>",
            "[EOS]",
            "[EOT]",
        ]
        super().__init__(
            THINK_OPEN,
            THINK_CLOSE,
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token=TOOLS_OPEN,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="thinking",
        )
        # Unlike the base class, K3 cannot use `normal_text == ""` alone:
        # skipped-think and truncated marker-free reasoning end up identical.
        self._force_nonempty_content = force_nonempty_content
        self._reasoning_done = False
        self._tools_passthrough = False
        self._stream_text = ""
        self._streamed_reasoning: list[str] = []
        self.replayed_reasoning_chars = 0
        self._discard_delayed_think_close = False
        # Matches every channel marker stripped by `strip_partial_marker_suffix`.
        self._holdback_markers = [
            self.think_end_token,
            self.tool_start_token,
            TOOLS_CLOSE,
            RESPONSE_OPEN,
            RESPONSE_CLOSE,
            MESSAGE_CLOSE,
        ]

    def get_think_implicit_end_tokens(self) -> tuple[tuple[str, bool], ...]:
        return ((TOOLS_OPEN, False), (RESPONSE_OPEN, True))

    def _clean_content(self, text: str) -> str:
        tools_idx = text.find(TOOLS_OPEN)
        if tools_idx != -1:
            return strip_response_wrappers(text[:tools_idx]) + text[tools_idx:]
        return strip_response_wrappers(text)

    def _next_channel_idx(self, text: str, start: int = 0) -> int:
        found = [
            idx
            for token in (RESPONSE_OPEN, self.tool_start_token)
            if (idx := text.find(token, start)) != -1
        ]
        return min(found) if found else -1

    @staticmethod
    def _skipped_think_channel(
        text: str,
        start: int = 0,
        think_close_idx: int = -1,
        next_channel_idx: int = -1,
    ) -> bool:
        response_close_idx = text.find(RESPONSE_CLOSE, start)
        return response_close_idx != -1 and all(
            boundary_idx == -1 or response_close_idx < boundary_idx
            for boundary_idx in (think_close_idx, next_channel_idx)
        )

    def _clean_skipped_think_content(self, text: str) -> str:
        return self._clean_content(text.replace(self.think_end_token, ""))

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        in_reasoning = self._in_reasoning or self.think_start_token in text
        if not in_reasoning and self.think_end_token not in text:
            return StreamingParseResult(normal_text=self._clean_content(text))
        if self._force_nonempty_content and self._is_skipped_think_answer(text):
            return StreamingParseResult(normal_text=self._clean_content(text))

        open_idx = text.find(self.think_start_token)
        start = open_idx + len(self.think_start_token) if open_idx != -1 else 0
        close_idx = text.find(self.think_end_token, start)
        tools_idx = text.find(self.tool_start_token, start)
        channel_idx = self._next_channel_idx(text, start)
        if self._skipped_think_channel(text, start, close_idx, channel_idx):
            return StreamingParseResult(
                normal_text=self._clean_skipped_think_content(text[start:])
            )
        if close_idx != -1 and tools_idx != -1 and tools_idx < close_idx:
            return StreamingParseResult(
                reasoning_text=strip_partial_marker_suffix(text[start:tools_idx]),
                normal_text=self._clean_content(text[tools_idx:]),
            )
        if close_idx == -1:
            if channel_idx != -1:
                return StreamingParseResult(
                    reasoning_text=strip_partial_marker_suffix(text[start:channel_idx]),
                    normal_text=self._clean_content(text[channel_idx:]),
                )
            return StreamingParseResult(
                reasoning_text=strip_partial_marker_suffix(text[start:])
            )

        reasoning_text = text[start:close_idx]
        rest = text[close_idx + len(self.think_end_token) :]
        return StreamingParseResult(
            reasoning_text=reasoning_text, normal_text=self._clean_content(rest)
        )

    def _is_skipped_think_answer(self, text: str) -> bool:
        return (
            self.think_start_token not in text
            and self.think_end_token not in text
            and self.think_start_token.removesuffix("<|sep|>") not in text
            and self.think_end_token.removesuffix("<|sep|>") not in text
            and (RESPONSE_CLOSE in text or MESSAGE_CLOSE in text)
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        self.replayed_reasoning_chars = 0
        self._buffer += new_text
        if self._force_nonempty_content:
            self._stream_text += new_text

        if not self._in_reasoning and not self._reasoning_done:
            open_idx = self._buffer.find(self.think_start_token)
            if open_idx != -1:
                self._buffer = self._buffer[open_idx + len(self.think_start_token) :]
                self._in_reasoning = True
                self.stripped_think_start = True
            elif self.think_start_token.startswith(self._buffer):
                return StreamingParseResult()
            else:
                self._reasoning_done = True

        if self._in_reasoning:
            buf = self._buffer
            if not self.stripped_think_start:
                open_idx = buf.find(self.think_start_token)
                if open_idx != -1:
                    buf = buf[open_idx + len(self.think_start_token) :]
                    self._buffer = buf
                    self.stripped_think_start = True

            close_idx = buf.find(self.think_end_token)
            tools_idx = buf.find(self.tool_start_token)
            channel_idx = self._next_channel_idx(buf)
            if self._skipped_think_channel(
                buf,
                think_close_idx=close_idx,
                next_channel_idx=channel_idx,
            ):
                replay = "".join(self._streamed_reasoning)
                self.replayed_reasoning_chars = len(replay)
                self._streamed_reasoning.clear()
                self._in_reasoning = False
                self._reasoning_done = True
                self._discard_delayed_think_close = True
                return StreamingParseResult(
                    normal_text=(replay + self._drain_content()) or None
                )

            if close_idx != -1 and not (tools_idx != -1 and tools_idx < close_idx):
                reasoning_text = buf[:close_idx]
                self._buffer = buf[close_idx + len(self.think_end_token) :]
                self._in_reasoning = False
                self._reasoning_done = True
                self._streamed_reasoning.clear()
                return StreamingParseResult(
                    reasoning_text=reasoning_text or None,
                    normal_text=self._drain_content() or None,
                )

            if channel_idx != -1:
                reasoning_text = strip_partial_marker_suffix(buf[:channel_idx])
                self._buffer = buf[channel_idx:]
                self._in_reasoning = False
                self._reasoning_done = True
                self._streamed_reasoning.clear()
                self._tools_passthrough = buf.startswith(
                    self.tool_start_token, channel_idx
                )
                return StreamingParseResult(
                    reasoning_text=reasoning_text or None,
                    normal_text=self._drain_content() or None,
                )

            if not self.stream_reasoning:
                return StreamingParseResult()
            markers = (
                self._holdback_markers
                if self.stripped_think_start
                else [*self._holdback_markers, self.think_start_token]
            )
            holdback = partial_suffix_len(buf, markers)
            emit = buf[: len(buf) - holdback] if holdback else buf
            emit = strip_partial_marker_suffix(emit)
            self._buffer = buf[len(emit) :]
            self._streamed_reasoning.append(emit)
            return StreamingParseResult(reasoning_text=emit)

        return StreamingParseResult(normal_text=self._drain_content())

    def finish(self) -> StreamingParseResult:
        if not self._tools_passthrough:
            self._buffer = strip_partial_marker_suffix(self._buffer)
        streamed_chars = sum(map(len, self._streamed_reasoning))
        self._streamed_reasoning.clear()
        text, self._stream_text = self._stream_text, ""
        if (
            self._force_nonempty_content
            and self._in_reasoning
            and self._is_skipped_think_answer(text)
        ):
            # _in_reasoning means no channel decision happened mid-stream, so the
            # answer went out as reasoning; without this gate the re-emit duplicates
            # answers already streamed as content (RESPONSE_OPEN / force_reasoning=False).
            self._buffer = ""
            self.replayed_reasoning_chars = streamed_chars
            return StreamingParseResult(normal_text=self._clean_content(text))
        buffer, self._buffer = self._buffer, ""
        if not buffer:
            return StreamingParseResult()
        if self._in_reasoning:
            if not self.stripped_think_start:
                buffer = self._strip_leading_think_start(buffer)
            return StreamingParseResult(reasoning_text=buffer)
        return StreamingParseResult(normal_text=buffer)

    def _drain_content(self) -> str:
        buf = self._buffer
        if not buf:
            return ""
        if self._tools_passthrough:
            holdback = (
                partial_suffix_len(buf, [self.think_end_token])
                if self._discard_delayed_think_close
                else 0
            )
            emit = buf[: len(buf) - holdback] if holdback else buf
            self._buffer = buf[len(emit) :]
            if self._discard_delayed_think_close:
                emit = emit.replace(self.think_end_token, "")
            return emit

        tools_idx = buf.find(TOOLS_OPEN)
        if tools_idx != -1:
            holdback = (
                partial_suffix_len(buf, [self.think_end_token])
                if self._discard_delayed_think_close
                else 0
            )
            emit = buf[: len(buf) - holdback] if holdback else buf
            self._buffer = buf[len(emit) :]
            head = emit[:tools_idx]
            tail = emit[tools_idx:]
            for marker in (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE):
                head = head.replace(marker, "")
            if self._discard_delayed_think_close:
                head = head.replace(self.think_end_token, "")
                tail = tail.replace(self.think_end_token, "")
            self._tools_passthrough = True
            return head + tail

        holdback = partial_suffix_len(buf, self._holdback_markers)
        emit = buf[: len(buf) - holdback] if holdback else buf
        self._buffer = buf[len(emit) :]
        for marker in (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE):
            emit = emit.replace(marker, "")
        if self._discard_delayed_think_close:
            emit = emit.replace(self.think_end_token, "")
        return emit


class Glm45Detector(BaseReasoningFormatDetector):
    """
    Detector for GLM-4.5 models.
    Assumes reasoning format:
      (<think>)*(.*)</think>

    GLM-4.5 uses `<tool_call>` as the tool start token to switch from reasoning mode to normal mode.

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        force_nonempty_content: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        reasoning_default: str = "enable_thinking",
    ):
        think_excluded_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<eop>",
            "<|user|>",
            "<|endoftext|>",
            "<|observation|>",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            thinks_internally=True,
            reasoning_default=reasoning_default,
            force_nonempty_content=force_nonempty_content,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )


class Ling3Detector(Glm45Detector):
    """
    Detector for Ling3 models.

    Ling3 is a hybrid-thinking model whose chat template defaults to thinking
    on (the template sets `thinking_option='on'` when `enable_thinking` is
    omitted, which the generic template detector cannot infer). Tool calls also
    terminate reasoning when the model omits </think>.

    If non-streaming output only contains reasoning text and no tool call, Ling3
    moves that text into normal content as a client-experience fallback. Streaming
    parsing still emits reasoning increments as they arrive because this parser
    does not receive a final end-of-generation signal.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = True,
    ):
        super().__init__(
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="enable_thinking",
        )
        self._force_nonempty_content = force_nonempty_content

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        ret = super().detect_and_parse(text)
        if (
            self._force_nonempty_content
            and ret.reasoning_text
            and not ret.normal_text
            and self.tool_start_token not in text
        ):
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret


class GptOssDetector(BaseReasoningFormatDetector):
    """
    Detector for T4-style reasoning format (GPT-OSS), using the HarmonyParser.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<|channel|>analysis<|message|>",
            "<|end|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        self.parser = HarmonyParser()

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        events = self.parser.parse(text)
        # Flush the buffer for one-shot parsing
        events += self.parser.parse("")

        reasoning_text = "".join(
            [e.content for e in events if e.event_type == "reasoning"]
        )
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)
        # Tool call events preserve raw text with structural markers

        return self._maybe_apply_force_nonempty_content(
            StreamingParseResult(
                normal_text=normal_text,
                reasoning_text=reasoning_text,
            )
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        events = self.parser.parse(new_text)

        reasoning_text = "".join(
            [e.content for e in events if e.event_type == "reasoning"]
        )
        normal_parts = []
        for e in events:
            if e.event_type == "normal":
                normal_parts.append(e.content)
            elif e.event_type == "tool_call":
                # Use raw_text to preserve structural markers for function call detector
                normal_parts.append(e.raw_text if e.raw_text else e.content)
        normal_text = "".join(normal_parts)

        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )


class MiniMaxAppendThinkDetector(BaseReasoningFormatDetector):
    """
    Append `<think>` token to the beginning of the text.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        # scheduler.py need `reasoning_parser.detector.think_end_token`
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        self.is_first_chunk = False

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        if not self.is_first_chunk:
            self.is_first_chunk = True
            new_text = self.think_start_token + new_text
        return StreamingParseResult(normal_text=new_text)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        return StreamingParseResult(normal_text=self.think_start_token + text)


class Nemotron3Detector(BaseReasoningFormatDetector):
    """
    Detector for Nemotron3 model.
    Uses the same reasoning format as DeepSeek-R1: (<think>)*(.*)</think>

    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )


class GraniteThinkingDetector(BaseReasoningFormatDetector):
    """Detector for Granite 4.2 thinking models (ibm-granite/granite-4.2-*).

    Strips leading newlines from content after </think> — the Granite chat
    template writes ``\\n</think>\\n``, so content starts with ``\\n``.
    Matches the behavior of the HF plugin ``granite_thinking_parser.py``.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        self._content_started = False
        self._reasoning_seen = False

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        ret = self._detect_and_parse_impl(text)
        think_end_present = self.think_end_token in text
        # HF plugin swaps when parsed content is absent (text ends at </think>);
        # newline-only content the plugin strips itself, without swapping.
        content_absent = think_end_present and not ret.normal_text
        if think_end_present and ret.normal_text:
            ret.normal_text = ret.normal_text.lstrip("\n")
        if (
            self._force_nonempty_content
            and not ret.normal_text
            and (content_absent or not think_end_present)
        ):
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        was_in_reasoning = self._in_reasoning
        ret = super().parse_streaming_increment(new_text)
        # Sampling only the pre-call state misses a whole think block arriving
        # in one chunk; post-call evidence keeps stripping chunk-independent.
        if (
            was_in_reasoning
            or self._in_reasoning
            or self.stripped_think_start
            or ret.reasoning_text
        ):
            self._reasoning_seen = True
        if self._reasoning_seen and not self._content_started and ret.normal_text:
            ret.normal_text = ret.normal_text.lstrip("\n")
            if ret.normal_text:
                self._content_started = True
        return ret


class MiniMaxM3Detector(BaseReasoningFormatDetector):
    """MiniMax-M3 detector. Format: (<mm:think>)*(.*)</mm:think>.

    In multi-turn chats M3 prefixes earlier non-thinking turns with a bare
    ``</mm:think>``, so a non-thinking reply may open with one stray closer; drop it unless thinking.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<mm:think>",
            "</mm:think>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )
        self._lead_buffer = ""
        self._checked_leading_close = False
        self._force_nonempty_content = force_nonempty_content

    def get_self_opened_think_start_token_ids(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> Optional[List[int]]:
        # Without thinking_mode=enabled the template does not prefill <mm:think>,
        # so an adaptive reply that thinks opens with it.
        return tokenizer.encode(self.think_start_token, add_special_tokens=False)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        if not self._in_reasoning and text.lstrip().startswith(self.think_end_token):
            text = text.lstrip()[len(self.think_end_token) :]
        ret = super().detect_and_parse(text)
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        # ``</mm:think>`` is a single token, so a stray leading closer arrives whole.
        if not self._checked_leading_close and not self._in_reasoning:
            self._lead_buffer += new_text
            stripped = self._lead_buffer.lstrip()
            if not stripped:
                return StreamingParseResult()
            self._checked_leading_close = True
            if stripped.startswith(self.think_end_token):
                new_text = stripped[len(self.think_end_token) :]
            else:
                new_text = self._lead_buffer
            self._lead_buffer = ""
            if not new_text:
                return StreamingParseResult()
        return super().parse_streaming_increment(new_text)


def _single_token_id(tokenizer: PreTrainedTokenizerBase, marker: str) -> Optional[int]:
    # mistral-common encodes marker text as plain pieces ([/THINK] -> "[/", "TH",
    # "INK", "]"), while the model emits the marker as one control token.
    convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
    convert_ids_to_tokens = getattr(tokenizer, "convert_ids_to_tokens", None)
    if convert_tokens_to_ids is None or convert_ids_to_tokens is None:
        return None
    token_id = convert_tokens_to_ids(marker)
    if (
        isinstance(token_id, int)
        and not isinstance(token_id, bool)
        and convert_ids_to_tokens(token_id) == marker
    ):
        return token_id
    return None


# The tool-call framing the Mistral tool parser accepts, including the forms
# streaming leaves without their closing "]".
_MISTRAL_TOOL_CALLS = "[TOOL_CALLS"
_MISTRAL_ARGS = "[ARGS"
_JSON_VALUE_START = re.compile(r"[{\[]")


class MistralDetector(BaseReasoningFormatDetector):
    """
    Detector for Mistral models with reasoning (e.g., Mistral-Small-4-119B-2603).
    Assumes reasoning format:
      [THINK]reasoning content[/THINK]answer

    Reasoning is optional — it only appears when reasoning_effort="high" is set.
    When reasoning_effort="none", the model outputs directly without thinking tokens.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        # The model opens its own [THINK] block; forcing reasoning would route a
        # think-free reply (e.g. under a JSON response_format) into reasoning.
        super().__init__(
            "[THINK]",
            "[/THINK]",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="mistral",
            force_nonempty_content=force_nonempty_content,
        )
        self._pending_reasoning = ""
        # Tool-call framing: reasoning markers in a payload's JSON strings are
        # argument text.
        self._in_tool_header = False
        self._payload_depth = 0
        self._payload_in_string = False
        self._payload_escaped = False
        if self.previous_content:
            # A continued message may close and reopen blocks; its last marker counts.
            self._in_reasoning = False
            self._split(self.previous_content, hold_partial=False)

    def get_think_end_token_ids(self, tokenizer: PreTrainedTokenizerBase) -> List[int]:
        token_id = _single_token_id(tokenizer, self.think_end_token)
        if token_id is None:
            return super().get_think_end_token_ids(tokenizer)
        return [token_id]

    def get_optional_think_start_token_id(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> Optional[int]:
        return _single_token_id(tokenizer, self.think_start_token)

    def _split(self, text: str, hold_partial: bool) -> StreamingParseResult:
        reasoning, normal = [], []
        while text:
            end, marker = self._scan(text, hold_partial)
            (reasoning if self._in_reasoning else normal).append(text[:end])
            text = text[end:]
            if marker is not None:
                text = text[len(marker) :]
                self._enter(marker, normal)
            elif end == 0:
                break
        self._buffer = text
        return StreamingParseResult(
            normal_text="".join(normal), reasoning_text="".join(reasoning)
        )

    def _scan(self, text: str, hold_partial: bool) -> Tuple[int, Optional[str]]:
        """Length of content before the next marker, and that marker; None with
        a held-back tail, or where a tool-call payload starts or ends."""
        think = (self.think_start_token, self.think_end_token)
        if self._in_reasoning:
            return self._find_marker(text, think, hold_partial)
        if self._payload_depth:
            return self._scan_payload(text, hold_partial)
        if not self._in_tool_header:
            return self._find_marker(text, think + (_MISTRAL_TOOL_CALLS,), hold_partial)
        end, marker = self._find_marker(
            text, think + (_MISTRAL_TOOL_CALLS, _MISTRAL_ARGS), hold_partial
        )
        payload = _JSON_VALUE_START.search(text, 0, end)
        if payload is None:
            return end, marker
        self._in_tool_header = False
        self._payload_depth = 1
        return payload.end(), None

    def _find_marker(
        self, text: str, markers: Tuple[str, ...], hold_partial: bool
    ) -> Tuple[int, Optional[str]]:
        hits = [(text.find(m), m) for m in markers if m in text]
        if hits:
            return min(hits)
        keep = (
            max(self._ends_with_partial_token(text, m) for m in markers)
            if hold_partial
            else 0
        )
        return len(text) - keep, None

    def _scan_payload(self, text: str, hold_partial: bool) -> Tuple[int, Optional[str]]:
        think = (self.think_start_token, self.think_end_token)
        for i, ch in enumerate(text):
            if self._payload_in_string:
                if self._payload_escaped:
                    self._payload_escaped = False
                elif ch == "\\":
                    self._payload_escaped = True
                elif ch == '"':
                    self._payload_in_string = False
                continue
            if ch == "[":
                # Outside strings a marker is not JSON, so it still ends a malformed payload.
                for marker in think:
                    head = text[i : i + len(marker)]
                    if head == marker:
                        return i, marker
                    if (
                        hold_partial
                        and len(head) < len(marker)
                        and marker.startswith(head)
                    ):
                        return i, None
            if ch == '"':
                self._payload_in_string = True
            elif ch in "{[":
                self._payload_depth += 1
            elif ch in "}]":
                self._payload_depth -= 1
                if self._payload_depth == 0:
                    return i + 1, None
        return len(text), None

    def _enter(self, marker: str, normal: List[str]) -> None:
        if marker in (_MISTRAL_TOOL_CALLS, _MISTRAL_ARGS):
            normal.append(marker)
            self._in_tool_header = True
            return
        self._in_reasoning = marker == self.think_start_token
        self._in_tool_header = False
        self._payload_depth = 0
        self._payload_in_string = False
        self._payload_escaped = False

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        return self._split(text, hold_partial=False)

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        ret = self._split(self._buffer + new_text, hold_partial=True)
        if not self.stream_reasoning:
            self._pending_reasoning += ret.reasoning_text
            ret.reasoning_text = ""
            if not self._in_reasoning:
                ret.reasoning_text, self._pending_reasoning = (
                    self._pending_reasoning,
                    "",
                )
        return ret

    def finish(self) -> StreamingParseResult:
        self._buffer = self._pending_reasoning + self._buffer
        self._pending_reasoning = ""
        return super().finish()


class HunyuanDetector(BaseReasoningFormatDetector):
    """
    Detector for Hunyuan models (e.g., tencent/Hunyuan-A13B-Instruct).

    Like Glm45Detector but uses ``<tool_calls>`` (plural) as the tool start token.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        tokenizer=None,
        force_nonempty_content: bool = False,
    ):
        t = resolve_hunyuan_tokens(tokenizer)
        think_open = t["think"]
        think_close = (
            "</" + think_open[1:] if think_open.startswith("<") else think_open
        )
        super().__init__(
            think_open,
            think_close,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token=t["tool_calls"],
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )


class Gemma4Detector(BaseReasoningFormatDetector):
    """Gemma4 reasoning detector."""

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<|channel>",
            "<channel|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            reasoning_default="explicit_enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        self.think_start_self_label = "thought\n"


_INKLING_CONTENT_KINDS = {
    CONTENT_THINKING: "reasoning",
    CONTENT_TEXT: "content",
}
_INKLING_END_TOKENS = {
    CONTENT_MODEL_END_SAMPLING,
    END_MESSAGE,
}
_INKLING_CONTROL_TOKENS = INKLING_CONTROL_TOKENS
_INKLING_CONTROL_RE = re.compile(
    "|".join(re.escape(t) for t in sorted(_INKLING_CONTROL_TOKENS))
)


class InklingDetector(BaseReasoningFormatDetector):
    """Detector for Inkling typed content blocks."""

    # Parse the model's sequence of typed content blocks, for example:
    #   <|message_model|><|content_thinking|>reasoning<|end_message|>
    #   <|message_model|><|content_text|>visible answer<|end_message|>
    #   <|content_model_end_sampling|>
    # Special tokens must decode literally so thinking and visible text can be
    # routed to their respective response fields.
    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        del force_nonempty_content
        super().__init__(
            CONTENT_THINKING,
            END_MESSAGE,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=False,
            reasoning_default="always",
        )

        self._kind: str | None = None
        self._pending_header = ""
        self._pending_reasoning = ""

    def get_think_end_token_ids(self, tokenizer: PreTrainedTokenizerBase) -> List[int]:
        del tokenizer
        # Native framing IDs differ from encoding their printed names as plain text.
        return [INKLING_SPECIAL_TOKEN_IDS[self.think_end_token]]

    def get_answer_frame(self) -> Optional[AnswerFrame]:
        return InklingAnswerFrame()

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        self._buffer = ""
        self._kind = None
        self._pending_header = ""
        self._pending_reasoning = ""
        ret = self._parse_blocks(text)
        if self._kind == "reasoning" and not self.stream_reasoning:
            ret.reasoning_text += self._pending_reasoning
        self._kind = None
        self._pending_header = ""
        self._pending_reasoning = ""
        return ret

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        text = self._buffer + new_text
        partial_len = self._partial_control_length(text)
        if partial_len:
            self._buffer = text[-partial_len:]
            text = text[:-partial_len]
        else:
            self._buffer = ""
        return self._parse_blocks(text)

    def finish(self) -> StreamingParseResult:
        # Flush reasoning buffered under stream_reasoning=False when the stream
        # ends before a control/end token closes the block (e.g. max_tokens cut
        # a thinking block short). Mirrors the non-streaming flush in
        # detect_and_parse; without it the trailing reasoning trace is dropped.
        reasoning_text = ""
        if self._kind == "reasoning" and not self.stream_reasoning:
            reasoning_text = self._pending_reasoning
        self._buffer = ""
        self._pending_reasoning = ""
        self._pending_header = ""
        self._kind = None
        return StreamingParseResult(reasoning_text=reasoning_text)

    @staticmethod
    def _partial_control_length(text: str) -> int:
        max_token_len = max(map(len, _INKLING_CONTROL_TOKENS))
        for length in range(min(len(text), max_token_len - 1), 0, -1):
            suffix = text[-length:]
            if any(
                len(suffix) < len(token) and token.startswith(suffix)
                for token in _INKLING_CONTROL_TOKENS
            ):
                return length
        return 0

    def _parse_blocks(self, text: str) -> StreamingParseResult:
        reasoning: list[str] = []
        content: list[str] = []
        saw_control = False
        pos = 0

        def emit(text: str) -> None:
            if self._kind == "reasoning":
                if self.stream_reasoning:
                    reasoning.append(text)
                else:
                    self._pending_reasoning += text
            elif self._kind == "content":
                content.append(text)
            elif self._kind == "tool":
                content.append(text)
            elif self._kind == "header":
                self._pending_header += text
            elif text:
                # No open block — e.g. a continue_final_message stream resuming
                # mid text block. Route to visible content, matching the
                # no-control-token path below.
                content.append(text)

        def flush_reasoning() -> None:
            if self._kind == "reasoning" and not self.stream_reasoning:
                reasoning.append(self._pending_reasoning)
                self._pending_reasoning = ""

        for match in _INKLING_CONTROL_RE.finditer(text):
            saw_control = True
            emit(text[pos : match.start()])

            token = match.group(0)
            pos = match.end()
            if token == MESSAGE_MODEL:
                if self._kind in (None, "header"):
                    flush_reasoning()
                    self._pending_header = ""
                    self._kind = "header"
                else:
                    # Inside an open block a decoded <|message_model|> string
                    # is payload the model wrote (e.g. quoting the protocol) —
                    # a real header can only follow an end token. Preserve it
                    # instead of rerouting the rest of the block into a header.
                    emit(token)
            elif token in (CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT):
                # Preserve the tool-invocation framing (json and headerless raw
                # text) in content so the tool-call detector receives it.
                flush_reasoning()
                if self._kind == "header":
                    content.extend((MESSAGE_MODEL, self._pending_header, token))
                    self._pending_header = ""
                else:
                    content.append(token)
                self._kind = "tool"
            elif self._kind == "tool":
                content.append(token)
                if token in _INKLING_END_TOKENS:
                    self._kind = None
            elif token in _INKLING_CONTENT_KINDS:
                flush_reasoning()
                self._pending_header = ""
                self._kind = _INKLING_CONTENT_KINDS[token]
            elif token in _INKLING_END_TOKENS:
                flush_reasoning()
                self._pending_header = ""
                self._kind = None

        tail = text[pos:]
        if saw_control or self._kind is not None:
            emit(tail)
        else:
            content.append(text)

        return StreamingParseResult(
            normal_text="".join(content),
            reasoning_text="".join(reasoning),
        )


class _DeepSeekV3Detector(Qwen3Detector):
    """DeepSeek-V3 reuses Qwen3 tokens but requires explicit thinking=True to enable."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_thinking"


class _FlintDetector(Qwen3Detector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = None


DSV4_EOS_TOKEN = "<｜end▁of▁sentence｜>"
DSV4_THINK_START_TOKEN = "<think>"
DSV4_THINK_END_TOKEN = "</think>"
DSV4_DSML_TOKEN = "｜DSML｜"


class DeepSeekV4Detector(BaseReasoningFormatDetector):
    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            DSV4_THINK_START_TOKEN,
            DSV4_THINK_END_TOKEN,
            think_excluded_tokens=[DSV4_EOS_TOKEN, DSV4_DSML_TOKEN],
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="explicit_thinking",
            force_nonempty_content=force_nonempty_content,
        )


class _MimoDetector(Qwen3Detector):
    """MIMO reuses Qwen3 tokens but requires explicit enable_thinking=True to enable."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_enable_thinking"


class _PoolsideV1Detector(Qwen3Detector):
    """Poolside v1 (Laguna-XS.2) reuses Qwen3 <think> tokens but the HF chat template
    defaults `enable_thinking=False`; reasoning is opt-in via `enable_thinking=True`."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reasoning_default = "explicit_enable_thinking"


class Xing4_0Detector(Qwen3Detector):
    """Detector for Xing4_0 models.

    Xing4_0 reuses Qwen3's reasoning markers, injected into the prompt via
    the template's ``enable_thinking`` parameter, and emits Qwen3-compatible
    tool-call tokens, so Qwen3Detector's parsing rules apply unchanged.

    When ``enable_thinking=True``:
      The model generates reasoning content followed by the close marker and
      then the answer.

    When ``enable_thinking=False``:
      The model generates the answer directly without any markers.

    ``force_nonempty_content=True`` acts as a safety net: if the model omits
    the close tag, the accumulated reasoning is reclassified as normal text
    so the answer is never lost in the text field.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = True,
    ):
        super().__init__(
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )


class Apertus2509Detector(BaseReasoningFormatDetector):
    """
    Detector for Apertus 2509 models

    Reasoning blocks are delimited by:
        <|inner_prefix|> ... <|inner_suffix|>
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<|inner_prefix|>",
            "<|inner_suffix|>",
            force_reasoning=False,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        self._tool_start_token = "<|tools_prefix|>["
        self._tool_end_token = "<|tools_suffix|>"
        self._reasoning_acc: str = ""
        self._in_inner_tool: bool = False

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        blocks = self.detect_and_parse_block_sequence(text)
        reasoning_parts = [t for k, t in blocks if k == "reasoning"]
        text_parts = [t for k, t in blocks if k == "text"]
        ret = StreamingParseResult(
            normal_text="".join(text_parts),
            reasoning_text="".join(reasoning_parts),
        )
        return self._maybe_apply_force_nonempty_content(ret)

    def detect_and_parse_block_sequence(self, text: str) -> list[tuple[str, str]]:
        """Return an ordered sequence of blocks: [("reasoning"|"text", content), ...]"""
        start_tok = self.think_start_token
        end_tok = self.think_end_token
        blocks: list[tuple[str, str]] = []
        cursor = 0

        # continue_final_message can resume inside an existing inner
        if self._in_reasoning:
            if (e := text.find(end_tok, cursor)) == -1:
                blocks.extend(self._split_inner_reasoning(text[cursor:]))
                blocks.append(("text", ""))
                return blocks
            blocks.extend(self._split_inner_reasoning(text[cursor:e]))
            cursor = e + len(end_tok)

        while True:
            if (s := text.find(start_tok, cursor)) == -1:
                # Always include the trailing text block (may be empty)
                blocks.append(("text", text[cursor:]))
                break
            if s > cursor:
                blocks.append(("text", text[cursor:s]))

            cursor = s + len(start_tok)
            if (e := text.find(end_tok, cursor)) == -1:
                blocks.extend(self._split_inner_reasoning(text[cursor:]))
                blocks.append(("text", ""))
                break
            blocks.extend(self._split_inner_reasoning(text[cursor:e]))
            cursor = e + len(end_tok)

        last_idx = len(blocks) - 1
        blocks = [
            (k, t)
            for i, (k, t) in enumerate(blocks)
            if not (k == "text" and t == "" and i != last_idx)
        ]

        return blocks

    def _split_inner_reasoning(self, inner_text: str) -> list[tuple[str, str]]:
        """
        Split content inside <|inner_prefix|>...<|inner_suffix|> into:
          - ("reasoning", <thoughts text>)
          - ("text", <|tools_prefix|>[...]<|tools_suffix|>) for any tool calls inside reasoning
        """
        tool_start = self._tool_start_token
        tool_end = self._tool_end_token
        out: list[tuple[str, str]] = []
        cursor = 0

        while True:
            if (s := inner_text.find(tool_start, cursor)) == -1:
                if (tail := inner_text[cursor:]) != "":
                    out.append(("reasoning", tail))
                break
            if s > cursor:
                out.append(("reasoning", inner_text[cursor:s]))

            if (e := inner_text.find(tool_end, s)) == -1:
                out.append(("text", inner_text[s:]))
                break

            out.append(("text", inner_text[s : e + len(tool_end)]))
            cursor = e + len(tool_end)

        return out

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        self._buffer += new_text

        out_reasoning = ""
        out_normal = ""

        start_tok = self.think_start_token
        end_tok = self.think_end_token
        tool_start = self._tool_start_token
        tool_end = self._tool_end_token

        while True:
            if not self._in_reasoning:
                if (s := self._buffer.find(start_tok)) == -1:
                    if partial := self._ends_with_partial_token(
                        self._buffer, start_tok
                    ):
                        out_normal += self._buffer[:-partial]
                        self._buffer = self._buffer[-partial:]
                    else:
                        out_normal += self._buffer
                        self._buffer = ""
                    return StreamingParseResult(
                        normal_text=out_normal, reasoning_text=out_reasoning
                    )

                out_normal += self._buffer[:s]
                self._buffer = self._buffer[s + len(start_tok) :]
                self._in_reasoning = True
                self._reasoning_acc = ""
                self._in_inner_tool = False
                continue

            if self._in_inner_tool:
                if (end_pos := self._buffer.find(tool_end)) == -1:
                    if (
                        hold := self._ends_with_partial_token(self._buffer, tool_end)
                    ) != 0:
                        out_normal += self._buffer[:-hold]
                        self._buffer = self._buffer[-hold:]
                    else:
                        out_normal += self._buffer
                        self._buffer = ""
                    return StreamingParseResult(
                        normal_text=out_normal, reasoning_text=out_reasoning
                    )

                out_normal += self._buffer[: end_pos + len(tool_end)]
                self._buffer = self._buffer[end_pos + len(tool_end) :]
                self._in_inner_tool = False
                continue

            pos_tool = self._buffer.find(tool_start)
            pos_end = self._buffer.find(end_tok)

            if pos_tool == -1 and pos_end == -1:
                if self.stream_reasoning:
                    if (
                        hold := max(
                            self._ends_with_partial_token(self._buffer, end_tok),
                            self._ends_with_partial_token(self._buffer, tool_start),
                        )
                    ) != 0:
                        out_reasoning += self._buffer[:-hold]
                        self._buffer = self._buffer[-hold:]
                    else:
                        out_reasoning += self._buffer
                        self._buffer = ""
                return StreamingParseResult(
                    normal_text=out_normal, reasoning_text=out_reasoning
                )

            next_pos = min(p for p in [pos_tool, pos_end] if p != -1)

            if pos_end != -1 and pos_end == next_pos:
                reasoning_chunk = self._buffer[:pos_end]
                if self.stream_reasoning:
                    out_reasoning += reasoning_chunk
                else:
                    self._reasoning_acc += reasoning_chunk
                    out_reasoning += self._reasoning_acc
                    self._reasoning_acc = ""
                self._buffer = self._buffer[pos_end + len(end_tok) :]
                self._in_reasoning = False
                continue

            reasoning_chunk = self._buffer[:pos_tool]
            if self.stream_reasoning:
                out_reasoning += reasoning_chunk
            else:
                self._reasoning_acc += reasoning_chunk
            self._buffer = self._buffer[pos_tool:]
            self._in_inner_tool = True
            continue


class CohereCommand4Detector(BaseReasoningFormatDetector):
    """Detector for Cohere Command4 / Command-A family (incl. cohere2_moe and
    cohere2_vision Command-A-Plus).

    Generated format (the assistant prefix in the chat template already emits
    ``<|START_THINKING|>`` when ``reasoning=True``, so the *generated* text
    typically begins inside the thinking block):

        thinking_content<|END_THINKING|><|START_TEXT|>final_answer<|END_TEXT|>

    When ``reasoning=False`` the chat template emits both START/END_THINKING
    in the prefix and the generated text is just::

        <|START_TEXT|>final_answer<|END_TEXT|>

    This detector returns:
      - ``reasoning_text`` = the thinking block (between START_THINKING and
        END_THINKING, with the START tag stripped if the model echoed it).
      - ``normal_text`` = the content between ``<|START_TEXT|>`` and
        ``<|END_TEXT|>``, with both markers stripped. If no ``<|START_TEXT|>``
        appears (the model exhausted max_new_tokens still inside thinking),
        ``normal_text`` is the empty string.

    Matches the public token names from the model's
    ``special_tokens_map.json`` (``<|START_THINKING|>`` etc.).
    """

    TEXT_START_TOKEN = "<|START_TEXT|>"
    TEXT_END_TOKEN = "<|END_TEXT|>"
    # When the model decides to call tools instead of producing a final text
    # block, it emits an action block instead of a text block. The reasoning
    # parser must leave that block intact so the downstream tool-call parser
    # can pick it up.
    ACTION_START_TOKEN = "<|START_ACTION|>"

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = True,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        # The chat template puts <|START_THINKING|> in the assistant prefix
        # when reasoning is enabled, so the *generated* text usually starts
        # already inside thinking. ``force_reasoning=True`` makes the base
        # detector treat the leading bytes as reasoning even though the
        # generated stream typically does not echo <|START_THINKING|>.
        super().__init__(
            think_start_token="<|START_THINKING|>",
            think_end_token="<|END_THINKING|>",
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        # Streaming state machine. The model emits, in order:
        #   1. reasoning  (between START_THINKING [in prefix] and END_THINKING)
        #   2. either ``<|START_TEXT|>...<|END_TEXT|>`` (final answer) or
        #      ``<|START_ACTION|>...<|END_ACTION|>`` (tool calls) -- never both.
        # When ``reasoning=False`` the chat template emits both START/END
        # thinking in the prefix and step 1 is empty; the generated stream
        # then starts directly with the text or action block.
        self._reasoning_done = False
        self._saw_text_start = False
        self._saw_text_end = False
        self._in_action_mode = False

    @classmethod
    def _strip_text_markers(cls, raw: str) -> str:
        """Extract the substring between ``<|START_TEXT|>`` and
        ``<|END_TEXT|>``. If ``<|START_TEXT|>`` is absent but a
        ``<|START_ACTION|>`` block is present, the model produced a tool
        call instead of a text answer -- return the raw text untouched so
        the downstream tool-call parser can pick up the action block. If
        neither marker is present (ran out of tokens still inside
        thinking) return ``""``. If ``<|END_TEXT|>`` is absent (stop token
        or max_new_tokens cut the stream off inside the text block) return
        everything after ``<|START_TEXT|>``.
        """
        if not raw:
            return ""
        s = raw.find(cls.TEXT_START_TOKEN)
        if s == -1:
            if cls.ACTION_START_TOKEN in raw:
                return raw
            return ""
        s += len(cls.TEXT_START_TOKEN)
        tail = raw[s:]
        e = tail.find(cls.TEXT_END_TOKEN)
        if e == -1:
            return tail
        return tail[:e]

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        # Direct parse: split on the (single) ``<|END_THINKING|>`` token if
        # present. Anything before is reasoning, anything after is the
        # final-text block. If no END_THINKING but a START_TEXT exists,
        # we're in the reasoning=False case (chat template emitted both
        # START/END thinking in the prefix; the model only generated the
        # text block). Otherwise the model exhausted tokens still thinking
        # and ``normal_text`` ends up empty -- matching the convention of
        # the other detectors in this module (DeepSeekR1, Qwen3, ...). The
        # empty content is propagated as ``message.content = None`` by
        # serving_chat, and downstream code is expected to treat that as
        # "no answer" rather than falling back to ``reasoning_content``.
        end_think_idx = text.find(self.think_end_token)
        text_start_idx = text.find(self.TEXT_START_TOKEN)
        action_start_idx = text.find(self.ACTION_START_TOKEN)
        if end_think_idx != -1:
            reasoning = text[:end_think_idx]
            rest = text[end_think_idx + len(self.think_end_token) :]
        elif text_start_idx != -1:
            reasoning = text[:text_start_idx]
            rest = text[text_start_idx:]
        elif action_start_idx != -1:
            # reasoning=False + tool call: chat template emitted both
            # START/END thinking in the prefix, the model only generated
            # an action block. Treat the prefix before the action block as
            # (probably empty) reasoning so the action block reaches the
            # tool-call parser intact.
            reasoning = text[:action_start_idx]
            rest = text[action_start_idx:]
        else:
            reasoning = text
            rest = ""

        # Some checkpoints echo the START_THINKING token even though the
        # chat template put it in the prefix; drop it if so.
        think_start_text = self.think_start_token + self.think_start_self_label
        if reasoning.startswith(think_start_text):
            reasoning = reasoning[len(think_start_text) :]

        return self._maybe_apply_force_nonempty_content(
            StreamingParseResult(
                normal_text=self._strip_text_markers(rest),
                reasoning_text=reasoning,
            )
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        """Streaming parse. Custom state machine -- we don't reuse the base
        class because Cohere's "reasoning=False" path (the model emits no
        ``<|END_THINKING|>``, just goes straight to a text or action block)
        is fundamentally incompatible with the base detector's
        ``force_reasoning`` semantics."""
        self._buffer += new_text
        buf = self._buffer

        if not self._reasoning_done:
            # Look for any marker that ends reasoning: an explicit
            # END_THINKING, or an implicit transition via the start of the
            # final-text or action block (reasoning=False case).
            markers = (
                (self.think_end_token, "think_end"),
                (self.TEXT_START_TOKEN, "text"),
                (self.ACTION_START_TOKEN, "action"),
            )
            first_pos = None
            first_marker = None
            first_kind = None
            for marker_text, kind in markers:
                p = buf.find(marker_text)
                if p != -1 and (first_pos is None or p < first_pos):
                    first_pos, first_marker, first_kind = p, marker_text, kind
            if first_pos is None:
                # No marker seen yet. Stream the reasoning prefix, but keep
                # enough tail in the buffer to recognise a marker split
                # across chunk boundaries.
                if not self.stream_reasoning:
                    return StreamingParseResult()
                max_keep = max(len(m) for m, _ in markers) - 1
                if len(buf) > max_keep:
                    head = buf[:-max_keep]
                    self._buffer = buf[-max_keep:]
                    return StreamingParseResult(reasoning_text=head)
                return StreamingParseResult()

            reasoning_chunk = buf[:first_pos]
            if first_kind == "think_end":
                self._buffer = buf[first_pos + len(first_marker) :]
            else:
                # Implicit reasoning-end: leave the start-of-block marker in
                # the buffer for the post-thinking branch below to consume.
                self._buffer = buf[first_pos:]
            self._reasoning_done = True
            if reasoning_chunk:
                return StreamingParseResult(reasoning_text=reasoning_chunk)
            buf = self._buffer

        # Reasoning is closed. Decide between text-stripping and
        # action-passthrough on first sight of a marker.
        if self._in_action_mode:
            if not buf:
                return StreamingParseResult()
            self._buffer = ""
            return StreamingParseResult(normal_text=buf)

        if not self._saw_text_start:
            s_text = buf.find(self.TEXT_START_TOKEN)
            s_action = buf.find(self.ACTION_START_TOKEN)
            picks = [
                (p, k) for p, k in ((s_text, "text"), (s_action, "action")) if p != -1
            ]
            if not picks:
                max_keep = (
                    max(len(self.TEXT_START_TOKEN), len(self.ACTION_START_TOKEN)) - 1
                )
                if len(buf) > max_keep:
                    self._buffer = buf[-max_keep:]
                return StreamingParseResult()
            picks.sort()
            first_pos, first_kind = picks[0]
            if first_kind == "action":
                self._in_action_mode = True
                out_normal = buf[first_pos:]
                self._buffer = ""
                return StreamingParseResult(normal_text=out_normal)
            # Found <|START_TEXT|>. Drop everything up to and including the
            # marker -- text content streams next.
            self._buffer = buf[first_pos + len(self.TEXT_START_TOKEN) :]
            self._saw_text_start = True
            buf = self._buffer

        if self._saw_text_start and not self._saw_text_end:
            e = buf.find(self.TEXT_END_TOKEN)
            if e == -1:
                # Emit everything except a possible partial END_TEXT tail.
                keep = len(self.TEXT_END_TOKEN) - 1
                if len(buf) > keep:
                    out_normal = buf[:-keep]
                    self._buffer = buf[-keep:]
                    return StreamingParseResult(normal_text=out_normal)
                return StreamingParseResult()
            out_normal = buf[:e]
            self._buffer = buf[e + len(self.TEXT_END_TOKEN) :]
            self._saw_text_end = True
            return StreamingParseResult(normal_text=out_normal)

        return StreamingParseResult()

    def finish(self) -> StreamingParseResult:
        # _in_reasoning stays pinned True here (phase tracked via _reasoning_done), so
        # the base finish() would misfile a truncated answer tail as reasoning.
        buffer = self._buffer
        self._buffer = ""
        if not self._reasoning_done:
            ret = StreamingParseResult(
                reasoning_text=self._strip_leading_think_start(buffer)
            )
        elif self._saw_text_start and not self._saw_text_end:
            ret = StreamingParseResult(normal_text=buffer)
        else:
            return StreamingParseResult()
        return self._maybe_apply_force_nonempty_content(ret)


class MuseGlimmerDetector(BaseReasoningFormatDetector):
    """Detector for Muse Glimmer's recipient-channel format.

    The chat template ends the generation prompt at ``<|start|>assistant`` with no
    recipient and no ``<|message|>``, so the model itself emits the channel header as
    ordinary text. A full turn looks like::

        " to=self<|message|>"    <reasoning>   "<|eom|>"
        "<|start|>assistant to=user<|message|>"  <answer>  "<|eot|>"

    Reasoning is the ``to=self`` channel; ``to=user`` and ``to=commentary`` are visible
    content. Any other recipient is a tool call (``to=functions.get_weather``), whose
    body is an ATEM block that must reach the function-call detector with its markers
    intact — so those channels are emitted as normal text including their header,
    following GptOssDetector's precedent of preserving raw structural text for tool calls.

    When a tool-call parser consumes this detector's normal text
    (``tool_call_parser_active=True``), the visible-content channels keep their framing
    too, so the downstream detector sees every channel boundary and can tell a real tool
    channel from one merely *quoted* inside the answer — unwrapping here would make a
    quoted ``<|start|>assistant to=<tool><|message|>`` indistinguishable from a real
    header and turn quoted markup into a live call. The tool detector unwraps
    ``to=user`` and ``to=commentary`` itself, so nothing framed leaks to the client.
    Non-streaming additionally requires that a turn *without* any ATEM block come out
    unwrapped, because serving bypasses the tool detector entirely when ``has_tool_call()`` is
    false — hence the ATEM-presence branch in ``detect_and_parse``, mirroring the
    vendor's reference reasoning parser.

    Keying on ``<|message|>`` rather than the literal " to=self" mirrors the vendor's own
    reference implementation (which slices past the last ``<|message|>`` token),
    and is robust to the header varying with
    the recipient. It does require the delimiters to survive detokenization, which is why
    ``muse`` is registered in ``_patch_reasoning_skip_special_tokens``.

    A single channel may also be cut short by the token cap, in which case there is no
    terminator and the partial body is still attributed to whichever channel was open.
    """

    def get_answer_frame(self) -> Optional[AnswerFrame]:
        return MuseAnswerFrame()

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
        tool_call_parser_active: bool = False,
        commentary_is_reasoning: bool = False,
    ):
        super().__init__(
            " to=self" + MESSAGE,
            EOM,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
        self._recipient: Optional[str] = None
        self._in_body = False
        self._at_stream_start = True
        self._pending_reasoning = ""
        self._tool_call_parser_active = tool_call_parser_active
        self._saw_reasoning_block = False
        # With constrained output the visible content is the constrained answer
        # alone, so `to=commentary` updates are returned as reasoning instead.
        self._reasoning_recipients = (
            (REASONING_RECIPIENT, COMMENTARY_RECIPIENT)
            if commentary_is_reasoning
            else (REASONING_RECIPIENT,)
        )

    def _sink(self, recipient: Optional[str]) -> str:
        return "reasoning" if recipient in self._reasoning_recipients else "normal"

    def _consume(self, flush: bool, preserve_channels: bool = False) -> Tuple[str, str]:
        """Drain self._buffer into (reasoning, normal).

        With flush=False, holds back a short tail that could be the prefix of a marker
        split across chunk boundaries; with flush=True, emits everything.

        With preserve_channels=True, visible-content channels keep their header and
        terminator like tool channels do (see the class docstring for why the
        function-call detector needs the framing intact); reasoning is always
        extracted and never framed.
        """
        reasoning_parts: List[str] = []
        normal_parts: List[str] = []

        while self._buffer:
            if not self._in_body:
                # Without this, unframed prose never streams: it buffers
                # forever waiting for a <|message|> that never arrives.
                if not (self._at_stream_start and could_start_header(self._buffer)):
                    ws = len(self._buffer) - len(self._buffer.lstrip())
                    head = self._buffer[ws : ws + len(START)]
                    if not START.startswith(head):
                        self._in_body = True
                        self._recipient = None
                        self._at_stream_start = False
                        continue
                    if ws:
                        normal_parts.append(self._buffer[:ws])
                        self._buffer = self._buffer[ws:]
                    if len(head) < len(START):
                        break

                idx = self._buffer.find(MESSAGE)
                if idx == -1:
                    if flush:
                        normal_parts.append(self._buffer)
                        self._buffer = ""
                    break
                self._at_stream_start = False
                header = self._buffer[:idx]
                m = RECIPIENT_RE.search(header)
                self._recipient = m.group(1) if m else "user"
                self._buffer = self._buffer[idx + len(MESSAGE) :]
                self._in_body = True
                if self._sink(self._recipient) == "reasoning":
                    if self._saw_reasoning_block:
                        reasoning_parts.append("\n")
                    self._saw_reasoning_block = True
                elif self._recipient not in ("user", "commentary") or preserve_channels:
                    # Keep the header so the function-call detector sees it.
                    normal_parts.append(header + MESSAGE)
                continue

            end_idx, end_tok = -1, ""
            for tok in (EOM, EOT):
                i = self._buffer.find(tok)
                if i != -1 and (end_idx == -1 or i < end_idx):
                    end_idx, end_tok = i, tok

            if end_idx != -1:
                body = self._buffer[:end_idx]
                self._buffer = self._buffer[end_idx + len(end_tok) :]
                self._in_body = False
                if self._sink(self._recipient) == "reasoning":
                    reasoning_parts.append(body)
                else:
                    normal_parts.append(body)
                    if (
                        self._recipient not in ("user", "commentary")
                        or preserve_channels
                    ):
                        normal_parts.append(end_tok)
                self._recipient = None
                continue

            # Hold back only a genuine marker prefix.
            if flush:
                body, self._buffer = self._buffer, ""
            else:
                keep = partial_marker_len(
                    self._buffer, (EOM, EOT, START), MAX_CHANNEL_MARKER
                )
                if keep == len(self._buffer):
                    break
                body = self._buffer[: len(self._buffer) - keep]
                self._buffer = self._buffer[len(self._buffer) - keep :]
            if not body:
                break
            if self._sink(self._recipient) == "reasoning":
                reasoning_parts.append(body)
            else:
                normal_parts.append(body)

        return "".join(reasoning_parts), "".join(normal_parts)

    def detect_and_parse(self, text: str) -> StreamingParseResult:
        self._buffer += text
        raw = self._buffer
        reasoning, normal = self._consume(flush=True)
        if self._tool_call_parser_active and has_atem_markers(normal):
            self._buffer = raw
            self._recipient = None
            self._in_body = False
            self._at_stream_start = True
            self._saw_reasoning_block = False
            reasoning, normal = self._consume(flush=True, preserve_channels=True)
        return self._maybe_apply_force_nonempty_content(
            StreamingParseResult(normal_text=normal, reasoning_text=reasoning)
        )

    def parse_streaming_increment(self, new_text: str) -> StreamingParseResult:
        self._buffer += new_text
        reasoning, normal = self._consume(
            flush=False, preserve_channels=self._tool_call_parser_active
        )
        if not self.stream_reasoning:
            self._pending_reasoning += reasoning
            reasoning = ""
            if not self._in_body and self._pending_reasoning:
                reasoning, self._pending_reasoning = self._pending_reasoning, ""
        if self._force_nonempty_content:
            # Kept so finish() can promote it to content if the turn produces
            # none. Dropped on real content, NOT when the channel closes --
            # <|eom|> lands in the same chunk as the last reasoning text.
            self._accumulated_reasoning += reasoning
            if normal:
                self._accumulated_reasoning = ""
        return StreamingParseResult(normal_text=normal, reasoning_text=reasoning)

    def finish(self) -> StreamingParseResult:
        reasoning, normal = self._consume(
            flush=True, preserve_channels=self._tool_call_parser_active
        )
        if self._pending_reasoning:
            reasoning = self._pending_reasoning + reasoning
            self._pending_reasoning = ""
        if self._force_nonempty_content:
            promoted = self._accumulated_reasoning + reasoning
            self._accumulated_reasoning = ""
            if not normal and promoted:
                return StreamingParseResult(normal_text=promoted)
        return StreamingParseResult(normal_text=normal, reasoning_text=reasoning)


class ErgoReasoningDetector(BaseReasoningFormatDetector):
    def __init__(self, **kwargs):
        kw = {"thinks_internally": True, "reasoning_default": "explicit_thinking"}
        super().__init__("<ctrl1>", "<ctrl2>", **kw, **kwargs)

    def get_think_end_token_ids(self, tokenizer: PreTrainedTokenizerBase) -> List[int]:
        p = getattr(tokenizer, "control_protocol", None)
        return [] if p is None else [p.reasoning_close_id]

    def get_think_excluded_token_ids(self, tokenizer) -> List[int]:
        close_ids = self.get_think_end_token_ids(tokenizer)
        return [tid for tid in tokenizer.all_special_ids if tid not in close_ids]


class ReasoningParser:
    """
    Parser that handles both streaming and non-streaming scenarios for extracting
    reasoning content from model outputs.

    Args:
        model_type (str): Type of model to parse reasoning from
        stream_reasoning (bool): If False, accumulates reasoning content until complete.
            If True, streams reasoning content as it arrives.
        tool_call_parser_active (bool): True when this parser's normal text feeds a
            function-call parser rather than going straight to the client. Passed on
            to detectors that accept it (channel-framed formats keep tool framing
            intact for the downstream detector).
    """

    DetectorMap: Dict[str, Type[BaseReasoningFormatDetector]] = {
        "apertus2509": Apertus2509Detector,
        "beam": BeamReasoningDetector,
        "deepseek-r1": DeepSeekR1Detector,
        "deepseek-v3": _DeepSeekV3Detector,
        "deepseek-v4": DeepSeekV4Detector,
        "deepseek-v41": DeepSeekV4Detector,
        "dots": Qwen3Detector,
        "glm45": Glm45Detector,
        "ling3": Ling3Detector,
        "hunyuan": HunyuanDetector,
        "gpt-oss": GptOssDetector,
        "k2_horizon": K2V3Detector,
        "kimi": KimiDetector,
        "kimi_k2": KimiK2Detector,
        "kimi_k3": KimiK3Detector,
        "mimo": _MimoDetector,
        "muse": MuseGlimmerDetector,
        "poolside_v1": _PoolsideV1Detector,
        "qwen3": Qwen3Detector,
        "qwen3-thinking": Qwen3Detector,
        "qwen4": Qwen4ReasoningDetector,
        "ernie55": Ernie5_5ReasoningDetector,
        "minimax": Qwen3Detector,
        "minimax-append-think": MiniMaxAppendThinkDetector,
        "minimax-m3": MiniMaxM3Detector,
        "nanbeige": Qwen3Detector,
        "step3": DeepSeekR1Detector,
        "step3p5": DeepSeekR1Detector,
        "step5": Step5Detector,
        "mistral": MistralDetector,
        "nemotron_3": Nemotron3Detector,
        "granite_thinking_parser": GraniteThinkingDetector,
        "interns1": Qwen3Detector,
        "gemma4": Gemma4Detector,
        "gigachat35": DeepSeekR1Detector,
        "gigachat4": GigaChat4Detector,
        "inkling": InklingDetector,
        "iquest_q1": IQuestQ1ReasoningDetector,
        "flint": _FlintDetector,
        "ergo": ErgoReasoningDetector,
        "cohere_command4": CohereCommand4Detector,
        "response_template": ResponseTemplateReasoningDetector,
        "xing4_0": Xing4_0Detector,
    }

    def __init__(
        self,
        model_type: Optional[str] = None,
        stream_reasoning: bool = True,
        force_reasoning: Optional[bool] = None,
        request: ChatCompletionRequest = None,
        tokenizer=None,
        tool_call_parser_active: bool = False,
        prefix: str | None = None,
    ):
        if not model_type:
            raise ValueError("Model type must be specified")

        detector_class = self.DetectorMap.get(model_type.lower())
        if not detector_class:
            raise ValueError(f"Unsupported model type: {model_type}")

        chat_template_kwargs = getattr(request, "chat_template_kwargs", None) or {}

        if model_type.lower() == "iquest_q1" and (
            request is not None or force_reasoning is None
        ):
            force_reasoning = IQuestQ1ReasoningDetector.thinking_enabled(
                chat_template_kwargs
            )

        # Special cases where we override force_reasoning
        if model_type.lower() in {
            "qwen3-thinking",
            "gpt-oss",
            "minimax",
        }:
            force_reasoning = True

        # M3 consumes the <mm:think> start tag only for thinking_mode=enabled
        # (absent from output → must force); mirror serving_chat's M3 branch.
        if model_type.lower() == "minimax-m3" and force_reasoning is None:
            force_reasoning = chat_template_kwargs.get("thinking_mode") == "enabled"

        # Only pass force_reasoning if explicitly set, let detectors use their defaults
        kwargs = {"stream_reasoning": stream_reasoning}
        if force_reasoning is not None:
            kwargs["force_reasoning"] = force_reasoning

        if (
            request is not None
            and isinstance(request, ChatCompletionRequest)
            and request.continue_final_message
            and request.messages[-1].role == "assistant"
        ):
            kwargs["continue_final_message"] = True
            kwargs["previous_content"] = request.continuation_prefix()

        if chat_template_kwargs.get("force_nonempty_content") is True:
            kwargs["force_nonempty_content"] = True

        if model_type.lower() == "granite_thinking_parser":
            if chat_template_kwargs.get("enable_thinking") is False:
                kwargs["force_nonempty_content"] = True

        if model_type.lower() == "k2_horizon":
            # Template kwargs are the final values passed to Jinja and therefore
            # take precedence over the convenience fields on API requests.
            effort = chat_template_kwargs.get("reasoning_effort")
            if effort is None:
                effort = getattr(request, "reasoning_effort", None)
            if effort is None:
                # The Responses API carries the same value in its standard
                # nested shape (``reasoning.effort``). Prompt rendering already
                # mirrors it into a ChatCompletionRequest; parsing must select
                # the matching IFM delimiter as well.
                reasoning = getattr(request, "reasoning", None)
                effort = getattr(reasoning, "effort", None)
            if effort is not None:
                kwargs["reasoning_effort"] = effort

        if tokenizer is not None:
            sig = inspect.signature(detector_class)
            if "tokenizer" in sig.parameters:
                kwargs["tokenizer"] = tokenizer

        if (
            isinstance(request, ChatCompletionRequest)
            and request._prompt_closed_reasoning
            and "prompt_closed_reasoning"
            in inspect.signature(detector_class).parameters
        ):
            kwargs["prompt_closed_reasoning"] = True

        if tool_call_parser_active:
            sig = inspect.signature(detector_class)
            if "tool_call_parser_active" in sig.parameters:
                kwargs["tool_call_parser_active"] = True
        if (
            isinstance(request, ChatCompletionRequest)
            and (
                request.regex is not None
                or request.ebnf is not None
                or (
                    request.response_format is not None
                    and request.response_format.type in JSON_RESPONSE_FORMATS
                )
            )
        ) or (
            isinstance(request, ResponsesRequest)
            and request.has_json_schema_constraint()
        ):
            sig = inspect.signature(detector_class)
            if "commentary_is_reasoning" in sig.parameters:
                kwargs["commentary_is_reasoning"] = True

        if prefix is None:
            prefix = getattr(request, "_response_parser_prefix", "")
        if issubclass(detector_class, ResponseTemplateReasoningDetector):
            if prefix:
                kwargs["prefix"] = prefix
            if isinstance(request, (ChatCompletionRequest, ResponsesRequest)):
                kwargs["grammar_start"] = request._response_parser_grammar_start
                kwargs["tools"] = request.tools
                kwargs["constrained"] = grammar_holds_calls(
                    request._response_parser_tool_grammar,
                    request._response_parser_grammar_start,
                )

        self.detector = detector_class(**kwargs)
        self._seen_output_ids = 0

    def observe_stream_output_ids(
        self,
        output_ids: Optional[List[int]],
        *,
        cumulative: bool = False,
    ) -> None:
        """Feed output token IDs for the next streaming chunk."""
        if not output_ids:
            return
        if cumulative:
            new_ids = output_ids[self._seen_output_ids :]
            self._seen_output_ids = len(output_ids)
        else:
            new_ids = output_ids
        self.detector.observe_output_ids(new_ids)

    def parse_non_stream(
        self,
        full_text: str,
        output_ids: Optional[List[int]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Non-streaming call: one-time parsing"""
        if output_ids is not None:
            self.detector.observe_output_ids(output_ids)
        ret = self.detector.detect_and_parse(full_text)
        return ret.reasoning_text, ret.normal_text

    def parse_non_stream_blocks(
        self,
        full_text: str,
        output_ids: Optional[List[int]] = None,
    ) -> list[dict]:
        """Non-streaming call: return an ordered sequence of reasoning/text blocks"""
        if output_ids is not None:
            self.detector.observe_output_ids(output_ids)
        if hasattr(self.detector, "detect_and_parse_block_sequence"):
            seq = self.detector.detect_and_parse_block_sequence(full_text)
            return [{"type": k, "text": t} for k, t in seq]

        ret = self.detector.detect_and_parse(full_text)
        blocks: list[dict] = []
        if ret.reasoning_text:
            blocks.append({"type": "reasoning", "text": ret.reasoning_text})
        blocks.append({"type": "text", "text": ret.normal_text or ""})
        return blocks

    def parse_stream_chunk(
        self,
        chunk_text: str,
        output_ids: Optional[List[int]] = None,
        *,
        cumulative_output_ids: bool = False,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: incremental parsing"""
        if output_ids is not None:
            self.observe_stream_output_ids(
                output_ids, cumulative=cumulative_output_ids
            )
        ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_end(self) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: flush any detector-specific buffered state once
        the stream ends."""
        ret = self.detector.finish()
        return ret.reasoning_text, ret.normal_text
