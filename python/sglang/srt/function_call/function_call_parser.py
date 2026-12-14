import inspect
import json
import logging
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple, Type, Union

from sglang.srt.arg_groups.choices import removed_choice_message
from sglang.srt.entrypoints.openai.protocol import (
    LegacyStructuralTagResponseFormat,
    StructuralTagResponseFormat,
    StructuresResponseFormat,
    Tool,
    ToolCallConstraint,
    ToolChoice,
)
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.apertus2509_detector import Apertus2509Detector
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.beam_detector import BeamDetector
from sglang.srt.function_call.cohere_command4_detector import CohereCommand4Detector
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.deepseekv3_detector import DeepSeekV3Detector
from sglang.srt.function_call.deepseekv4_detector import DeepSeekV4Detector
from sglang.srt.function_call.deepseekv31_detector import DeepSeekV31Detector
from sglang.srt.function_call.deepseekv32_detector import DeepSeekV32Detector
from sglang.srt.function_call.deepseekv41_detector import DeepSeekV41Detector
from sglang.srt.function_call.dots_detector import DotsToolDetector
from sglang.srt.function_call.ergo_detector import ErgoDetector
from sglang.srt.function_call.ernie55_detector import Ernie5_5Detector
from sglang.srt.function_call.gemma4_detector import Gemma4Detector
from sglang.srt.function_call.gigachat3_detector import GigaChat3Detector
from sglang.srt.function_call.gigachat4_detector import GigaChat4Detector
from sglang.srt.function_call.gigachat35_detector import GigaChat35Detector
from sglang.srt.function_call.glm4_moe_detector import (
    Glm4MoeDetector,
    GlmSpecialTokenConfig,
    generate_glm_answer_grammar,
    generate_glm_grammar,
)
from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector
from sglang.srt.function_call.gpt_oss_detector import GptOssDetector
from sglang.srt.function_call.granite_toolcall_detector import GraniteToolCallDetector
from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.srt.function_call.inkling2_detector import Inkling2Detector
from sglang.srt.function_call.inkling_detector import InklingDetector
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.srt.function_call.iquest_q1_detector import IQuestQ1Detector
from sglang.srt.function_call.k2_v3_detector import K2V3Detector
from sglang.srt.function_call.kimik2_detector import KimiK2Detector
from sglang.srt.function_call.kimik3_detector import (
    KimiK3Detector,
    KimiK3JsonAnswerDetector,
)
from sglang.srt.function_call.kimik3_format import RESPONSE_OPEN
from sglang.srt.function_call.lfm2_detector import Lfm2Detector
from sglang.srt.function_call.ling3_detector import Ling3Detector
from sglang.srt.function_call.llama32_detector import Llama32Detector
from sglang.srt.function_call.mimo_detector import MiMoDetector
from sglang.srt.function_call.minicpm5_detector import MiniCPM5Detector
from sglang.srt.function_call.minimax_m2 import MinimaxM2Detector
from sglang.srt.function_call.minimax_m3 import MinimaxM3Detector
from sglang.srt.function_call.mistral_detector import MistralDetector
from sglang.srt.function_call.muse_glimmer_detector import MuseGlimmerDetector
from sglang.srt.function_call.poolside_v1_detector import PoolsideV1Detector
from sglang.srt.function_call.pythonic_detector import PythonicDetector
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.qwen4_detector import Qwen4Detector
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
from sglang.srt.function_call.spark25_detector import Spark25Detector
from sglang.srt.function_call.step3_detector import Step3Detector
from sglang.srt.function_call.trinity_detector import TrinityDetector
from sglang.srt.function_call.utils import (
    _get_tool_schema_defs,
    get_json_schema_constraint,
)
from sglang.srt.function_call.xing4_0_detector import Xing4_0Detector
from sglang.srt.function_call.zyphra_xml_detector import ZyphraXmlDetector
from sglang.srt.parser.response_template import ResponseTemplateToolDetector

logger = logging.getLogger(__name__)


class FunctionCallParser:
    """
    Parser for function/tool calls in model outputs.

    This class handles both streaming and non-streaming parsing of function calls using a detector.
    In streaming scenarios, each time new_text is received, it calls detector.parse_streaming_segments
    and returns the resulting normal_text and calls to the upper layer (or SSE).
    """

    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        "apertus2509": Apertus2509Detector,
        "beam": BeamDetector,
        "cohere_command4": CohereCommand4Detector,
        "deepseekv3": DeepSeekV3Detector,
        "deepseekv31": DeepSeekV31Detector,
        "deepseekv32": DeepSeekV32Detector,
        "deepseekv4": DeepSeekV4Detector,
        "deepseekv41": DeepSeekV41Detector,
        "dots": DotsToolDetector,
        "ernie55": Ernie5_5Detector,
        "glm": Glm4MoeDetector,
        "glm47": Glm47MoeDetector,
        "flint": Glm47MoeDetector,
        "ergo": ErgoDetector,
        "gpt-oss": GptOssDetector,
        "granite_toolcall_parser": GraniteToolCallDetector,
        "k2_horizon": K2V3Detector,
        "kimi_k2": KimiK2Detector,
        "kimi_k3": KimiK3Detector,
        "lfm2": Lfm2Detector,
        "ling3": Ling3Detector,
        "llama3": Llama32Detector,
        "mimo": MiMoDetector,
        "minicpm5": MiniCPM5Detector,
        "mistral": MistralDetector,
        "muse": MuseGlimmerDetector,
        "poolside_v1": PoolsideV1Detector,
        "pythonic": PythonicDetector,
        "qwen": Qwen25Detector,
        "qwen3_coder": Qwen3CoderDetector,
        "qwen4": Qwen4Detector,
        "spark25": Spark25Detector,
        "step3": Step3Detector,
        "step3p5": Qwen3CoderDetector,
        "step5": Qwen3CoderDetector,
        "xing4_0": Xing4_0Detector,
        "minimax-m2": MinimaxM2Detector,
        "minimax-m3": MinimaxM3Detector,
        "nanbeige": Qwen3CoderDetector,
        "trinity": TrinityDetector,
        "interns1": InternlmDetector,
        "hermes": HermesDetector,
        "hunyuan": HunyuanDetector,
        "gigachat3": GigaChat3Detector,
        "gigachat35": GigaChat35Detector,
        "gigachat4": GigaChat4Detector,
        "gemma4": Gemma4Detector,
        "inkling": InklingDetector,
        "inkling2": Inkling2Detector,
        "iquest_q1": IQuestQ1Detector,
        "response_template": ResponseTemplateToolDetector,
        "zyphra_xml": ZyphraXmlDetector,
    }

    def __init__(
        self,
        tools: List[Tool],
        tool_call_parser: str,
        tokenizer=None,
        tool_choice=None,
        prefix: str = "",
        constrained: bool = False,
        thinking_end: str = "",
        keep_thinking_before_calls: bool = False,
        answer_excludes_calls: bool = False,
        json_answer_channel: bool = False,
        json_answer_after_thinking: bool = False,
        unconstrained_thinking: bool = False,
    ):
        self.tools = tools
        self.tool_strict_level = envs.SGLANG_TOOL_STRICT_LEVEL.get()
        # The output opens with a thinking block ending at thinking_end that no
        # reasoning parser took out; it is dropped, or with
        # keep_thinking_before_calls dropped only on a turn that answers.
        self._thinking_end = thinking_end
        self._keep_thinking_before_calls = keep_thinking_before_calls
        # A reasoning parser's grammar wrapper leaves the thinking unconstrained,
        # so it also ends the block at an earlier call marker, as the parser does.
        self._calls_end_thinking = bool(thinking_end) and unconstrained_thinking
        self._json_answer_channel = json_answer_channel
        self._answer_opener = (
            RESPONSE_OPEN if json_answer_channel and self._calls_end_thinking else ""
        )
        # The grammar makes a turn either start with a tool call or answer
        # without any, so an answer is never parsed for calls.
        self._answer_excludes_calls = answer_excludes_calls or bool(thinking_end)
        # Where the stream is before the detector takes over: in the thinking
        # block, undecided between a call and an answer, or in an answer.
        self._stream_phase: Optional[Literal["thinking", "undecided", "answer"]] = (
            "thinking"
            if thinking_end
            else "undecided"
            if answer_excludes_calls
            else None
        )
        self._thinking_tail = ""
        self._held_thinking: List[str] = []
        # Whether a marker ended the thinking before thinking_end; that turn
        # answers unless it calls tools, as in split_thinking.
        self._thinking_ended_at_marker = False
        self._undecided_text = ""
        detector_class = self.ToolCallParserEnum.get(tool_call_parser)
        if detector_class:
            kwargs = {}
            if tokenizer is not None:
                sig = inspect.signature(detector_class)
                if "tokenizer" in sig.parameters:
                    kwargs["tokenizer"] = tokenizer
            if issubclass(detector_class, ResponseTemplateToolDetector):
                if prefix:
                    kwargs["prefix"] = prefix
                kwargs["constrained"] = constrained
                # Forced calls are parsed in the format of the tag for these tools.
                kwargs["tools"] = self.structural_tag_tools()
            if detector_class is KimiK3Detector and json_answer_channel:
                detector_class = KimiK3JsonAnswerDetector
                kwargs["after_thinking"] = json_answer_after_thinking
            detector = detector_class(**kwargs)
        else:
            message = removed_choice_message("tool_call_parser", tool_call_parser)
            raise ValueError(
                message or f"Unsupported tool_call_parser: {tool_call_parser}"
            )

        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = not (
                self.tool_strict_level >= ToolStrictLevel.PARAMETER
                or any(tool.function.strict for tool in tools)
            )
        if isinstance(tool_choice, dict):
            tool_choice = ToolChoice(function={"name": tool_choice["name"]})
        self._required_tool_parser = detector.get_required_tool_parser(tool_choice)
        self.detector = self._required_tool_parser or detector

    def owns_tool_format(self) -> bool:
        return (
            self._required_tool_parser is not None
            or self.detector.supports_structural_tag()
            or self.detector.parses_required_natively()
        )

    def strip_thinking(self, text: str) -> str:
        """Non-streaming `text` without the thinking block it opens with; text
        cut off inside the block has no content unless the block is kept."""
        return "".join(self.split_thinking(text))

    def split_thinking(self, text: str) -> Tuple[str, str]:
        """Non-streaming `text` as the thinking block it keeps, if any, and the
        rest, which alone is parsed for tool calls."""
        if not self._thinking_end:
            return "", text
        idx, is_call = self._implicit_end_in_thinking(text)
        if idx != -1:
            if is_call:
                return (
                    text[:idx] if self._keep_thinking_before_calls else "",
                    text[idx:],
                )
            return "", text[idx:]
        thinking, end, answer = text.partition(self._thinking_end)
        if not self._keep_thinking_before_calls:
            return "", answer
        if not end:
            return text, ""
        if not self._starts_answer(answer):
            return thinking + end, answer
        return "", answer

    def answers_without_calls(self, text: str) -> bool:
        """Whether non-streaming `text`, thinking block included, is a turn
        that the grammar let end without any tool call."""
        if not self._answer_excludes_calls:
            return False
        if self._thinking_end:
            idx, is_call = self._implicit_end_in_thinking(text)
            if idx != -1:
                return not is_call
            _, end, text = text.partition(self._thinking_end)
            if not end:
                return True
        return not self._starts_with_call(text)

    def _implicit_end_in_thinking(self, text: str) -> Tuple[int, bool]:
        # Earliest call or response marker before thinking_end, and whether the
        # turn calls tools from there.
        if not self._calls_end_thinking:
            return -1, False
        end = text.find(self._thinking_end)
        call = text.find(self.detector.bot_token)
        resp = text.find(self._answer_opener) if self._answer_opener else -1
        best_idx = -1
        best_is_call = False
        for idx, is_call in ((call, True), (resp, False)):
            if idx != -1 and (end == -1 or idx < end):
                if best_idx == -1 or idx < best_idx:
                    best_idx = idx
                    best_is_call = is_call
        if resp != -1 and best_idx == resp:
            # An empty response may still close before the calls.
            best_is_call = self._opens_calls(text[resp:]) is True
        return best_idx, best_is_call

    def _opens_calls(self, text: str) -> Optional[bool]:
        """Whether `text`, the output after any thinking, is a turn that calls
        tools, or None while its start can still go either way."""
        if isinstance(self.detector, KimiK3JsonAnswerDetector):
            return self.detector.opens_tool_calls(text)
        head = text.lstrip()
        bot_token = self.detector.bot_token
        if head.startswith(bot_token):
            return True
        return None if bot_token.startswith(head) else False

    def _starts_with_call(self, text: str) -> bool:
        return self._opens_calls(text) is True

    def _starts_answer(self, text: str) -> bool:
        # Neither a tool call nor text that could still open one.
        return self._opens_calls(text) is False

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a tool call in the format supported by this parser.
        This delegates to the detector's implementation.

        Args:
            text: The text to check for tool calls

        Returns:
            True if the text contains a tool call, False otherwise
        """
        if not self.tools and not self.detector.parses_without_tools():
            return False
        return self.detector.has_tool_call(text)

    def parse_non_stream(
        self, full_text: str, *, preserve_incomplete: bool = False
    ) -> Tuple[str, list[ToolCallItem]]:
        """
        One-time parsing of the full text to extract tool calls.

        Args:
            full_text: The complete text to parse
            preserve_incomplete: Keep a call that a response-template parser
                recognized but the text cut off, as streaming does

        Returns:
            A tuple containing:
            - The remaining text after parsing that was not consumed by the detector (can be treated as normal text)
            - A list of tool calls parsed from the text
        """
        if not self.tools and not self.detector.parses_without_tools():
            return full_text, []
        if preserve_incomplete and isinstance(
            self.detector, ResponseTemplateToolDetector
        ):
            normal_text, streamed = self.parse_stream_chunk(full_text)
            end_text, end_calls = self.parse_stream_end()
            calls: dict[int, ToolCallItem] = {}
            for call in [*streamed, *end_calls]:
                if call.tool_index not in calls:
                    calls[call.tool_index] = call.model_copy()
                else:
                    merged = calls[call.tool_index]
                    merged.name = call.name or merged.name
                    merged.parameters += call.parameters
            return normal_text + end_text, list(calls.values())
        has_tool_call = self.detector.has_tool_call(full_text)
        parsed_result = self.detector.detect_and_parse(full_text, self.tools)
        tool_call_list = parsed_result.calls
        if tool_call_list or has_tool_call:
            return parsed_result.normal_text, tool_call_list
        else:
            return full_text, []

    def parse_stream_segments(
        self,
        chunk_text: str,
        *,
        finished: bool = False,
        finish_reason: Optional[dict] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> list[Tuple[str, list[ToolCallItem]]]:
        """Parse a streamed chunk into (normal_text, calls) segments.

        Each segment is sent text first, then calls; the segments are in
        generation order.
        """
        if self._stream_phase is not None:
            segments = self._parse_phased_chunk_segments(chunk_text)
        elif not self.tools and not self.detector.parses_without_tools():
            segments = [(chunk_text, [])]
        else:
            # Plain auto-tool streams take main's path, with no extra call.
            segments = [
                (result.normal_text, result.calls)
                for result in self.detector.parse_streaming_segments(
                    chunk_text, self.tools
                )
            ]
        if finished:
            segments.extend(self._finish_stream_segments())
            if finish_reason is not None:
                self.raise_for_unparsed_call(
                    finish_reason, stop_token_ids=stop_token_ids
                )
        return segments

    def _parse_phased_chunk_segments(
        self, chunk_text: str
    ) -> list[Tuple[str, list[ToolCallItem]]]:
        leading_text, chunk_text = self._advance_stream_phase(chunk_text)
        if chunk_text is None:
            return [(leading_text, [])]
        if not self.tools and not self.detector.parses_without_tools():
            return [(leading_text + chunk_text, [])]
        segments = [
            (result.normal_text, result.calls)
            for result in self.detector.parse_streaming_segments(chunk_text, self.tools)
        ]
        if leading_text:
            # It precedes anything the detector parsed in the chunk.
            text, calls = segments[0] if segments else ("", [])
            segments[:1] = [(leading_text + text, calls)]
        return segments

    def parse_stream_chunk(self, chunk_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        Streaming incremental parsing of chunks of text as they arrive.

        parse_stream_segments merged into one pair, for callers that do not
        depend on the order of text and calls.

        Args:
            chunk_text: The new chunk of text to parse

        Returns:
            A tuple containing:
            - The normal text that should be displayed to the user
            - A list of tool calls parsed from the chunk
        """
        normal_text, calls = "", []
        for text, segment_calls in self.parse_stream_segments(chunk_text):
            normal_text += text
            calls.extend(segment_calls)
        return normal_text, calls

    def _advance_stream_phase(self, chunk_text: str) -> Tuple[str, Optional[str]]:
        # Returns the text to emit as is, and the text for the detector or None.
        if self._stream_phase == "answer":
            return chunk_text, None
        if self._stream_phase == "thinking":
            chunk_text = self._end_streamed_thinking(chunk_text)
            if chunk_text is None:
                return "", None
        text = self._undecided_text + chunk_text
        opens_calls = self._opens_calls(text)
        if opens_calls is None:
            self._undecided_text = text
            return "", None
        self._undecided_text = ""
        thinking = "".join(self._held_thinking)
        self._held_thinking = []
        if opens_calls:
            self._stream_phase = None
            return thinking, text
        if self._json_answer_channel:
            self._stream_phase = None
            return "", text
        self._stream_phase = "answer"
        return text, None

    def _end_streamed_thinking(self, chunk_text: str) -> Optional[str]:
        # The text after the thinking block once the block ends, else None; a
        # marker that ends it implicitly belongs to the turn after it.
        text = self._thinking_tail + chunk_text
        end, _ = self._implicit_end_in_thinking(text)
        if end != -1:
            self._thinking_ended_at_marker = True
        else:
            end = text.find(self._thinking_end)
            if end == -1:
                # Keep what may be the start of a marker split across chunks.
                markers = [self._thinking_end]
                if self._calls_end_thinking:
                    markers.append(self.detector.bot_token)
                    if self._answer_opener:
                        markers.append(self._answer_opener)
                tail = max(map(len, markers)) - 1
                self._thinking_tail = text[-tail:]
                if self._keep_thinking_before_calls:
                    self._held_thinking.append(
                        text[: len(text) - len(self._thinking_tail)]
                    )
                return None
            end += len(self._thinking_end)
        self._thinking_tail = ""
        if self._keep_thinking_before_calls:
            self._held_thinking.append(text[:end])
        self._stream_phase = "undecided"
        return text[end:]

    def parse_stream_end(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush detector state once the stream ends.

        Text a detector held back waiting for a marker (which can no longer
        arrive) is released as normal text; see BaseFormatDetector.finish().
        """
        normal_text, calls = "", []
        for text, segment_calls in self._finish_stream_segments():
            normal_text += text
            calls.extend(segment_calls)
        return normal_text, calls

    def _finish_stream_segments(self) -> list[Tuple[str, list[ToolCallItem]]]:
        # parse_stream_end's flush, in generation order.
        # A kept thinking block stays when the stream ends before the answer
        # starts, the same as a turn that calls a tool.
        normal_text = ""
        undecided_text = ""
        if self._stream_phase == "thinking" and self._keep_thinking_before_calls:
            normal_text = "".join(self._held_thinking) + self._thinking_tail
        elif self._stream_phase == "undecided":
            if not self._thinking_ended_at_marker:
                normal_text = "".join(self._held_thinking)
            undecided_text = self._undecided_text
        self._stream_phase = None
        self._thinking_tail = ""
        self._held_thinking = []
        self._thinking_ended_at_marker = False
        self._undecided_text = ""
        if not self.tools and not self.detector.parses_without_tools():
            return [(normal_text + undecided_text, [])]
        if not self._json_answer_channel:
            normal_text += undecided_text
        elif undecided_text:
            # That detector drops the response markers the held text may hold.
            for result in self.detector.parse_streaming_segments(
                undecided_text, self.tools
            ):
                normal_text += result.normal_text
        segments = [
            (result.normal_text, result.calls)
            for result in self.detector.finish_streaming_segments(self.tools)
        ]
        if normal_text:
            text, calls = segments[0] if segments else ("", [])
            segments[:1] = [(normal_text + text, calls)]
        return segments

    def raise_for_unparsed_call(
        self,
        finish_reason: Optional[dict],
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Raise the ToolCallParseError the detector recorded for a call it
        dropped, when the model ended the turn itself.

        A response cut by the token limit, an abort, a stop string, or a
        caller stop token id may end inside a call; its finish reason already
        says so.
        """
        error = getattr(self.detector, "parse_error", None)
        if (
            error is None
            or not isinstance(finish_reason, dict)
            or finish_reason.get("type") != "stop"
        ):
            return
        matched = finish_reason.get("matched")
        if isinstance(matched, str):
            return
        if stop_token_ids and isinstance(matched, int) and matched in stop_token_ids:
            return
        raise error

    def get_legacy_structural_tag(
        self, at_least_one: bool = False
    ) -> StructuralTagResponseFormat:
        """
        Generate a structural tag response format for all available tools.

        This creates the necessary structural tags that guide the model's output format.

        Args:
            at_least_one: If True, the grammar forces at least one tool call
                (no free text allowed). Used for required/named tool_choice.

        Raises:
            ValueError: If tools have conflicting $defs schemas.
        """
        # Validate $defs consistency before building structural tags
        _get_tool_schema_defs(self.tools)

        tool_structures: List[StructuresResponseFormat] = list()
        tool_trigger_set: Set[str] = set()

        get_structure_info = self.detector.structure_info()
        for tool in self.tools:
            function = tool.function
            name = function.name
            assert name is not None
            info = get_structure_info(name)

            # accept all if not strict, otherwise only accept the schema
            is_strict = (
                function.strict or self.tool_strict_level >= ToolStrictLevel.PARAMETER
            )
            schema = function.parameters if is_strict else {}

            tool_structures.append(
                StructuresResponseFormat(
                    begin=info.begin,
                    schema=schema or {},  # type: ignore
                    end=info.end,
                )
            )
            tool_trigger_set.add(info.trigger)

        # TODO(dark): move this into new structural tag format
        # This requires all grammar backend support the new format
        return LegacyStructuralTagResponseFormat(
            type="structural_tag",
            structures=tool_structures,
            triggers=list(tool_trigger_set),
            at_least_one=at_least_one,
        )

    def structural_tag_tools(self) -> List[Tool]:
        """The tools as structural tags constrain them: all strict at the
        PARAMETER strict level."""
        if self.tool_strict_level < ToolStrictLevel.PARAMETER or not self.tools:
            return self.tools
        return [
            tool.model_copy(
                update={"function": tool.function.model_copy(update={"strict": True})}
            )
            for tool in self.tools
        ]

    def get_structure_constraint(
        self,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]],
        parallel_tool_calls: bool = True,
        thinking_mode: bool = False,
        allow_auto_structural_tag: bool = True,
    ) -> Optional[ToolCallConstraint]:
        """
        Returns the appropriate structure constraint for tool calls based on the tool_choice.
        The constraint is used to guide the model's output format.

        Args:
            tool_choice: The tool choice setting from the request

        Returns:
            A tuple of (constraint_type, constraint_value) to be added to sampling parameters,
            or None if no constraint applies.
        """
        is_required = tool_choice == "required" or isinstance(tool_choice, ToolChoice)
        should_constrain_auto = (
            tool_choice == "auto" and self._constrains_auto_arguments()
        )
        structural_tag_tools = self.structural_tag_tools()
        if isinstance(self.detector, ResponseTemplateToolDetector):
            structural_tag = self.detector.validate_structure_constraint_request(
                tool_choice,
                parallel_tool_calls,
                should_constrain_auto,
                tools=structural_tag_tools,
                thinking_mode=thinking_mode,
            )
            if structural_tag is not None:
                return ("structural_tag", structural_tag)
            should_constrain_auto = False

        try:
            if (
                isinstance(self.detector, Glm47MoeDetector)
                and self.detector.parses_required_natively()
            ):
                functions = (
                    [
                        tool.function
                        for tool in self.tools
                        if not isinstance(tool_choice, ToolChoice)
                        or tool.function.name == tool_choice.function.name
                    ]
                    if self.tools and tool_choice != "none"
                    else None
                )
                return (
                    "full_assistant_ebnf",
                    generate_glm_grammar(
                        enable_thinking=thinking_mode,
                        functions=functions,
                        special_tokens=GlmSpecialTokenConfig(),
                        chat_template_version="glm47",
                        accommodate_chat_template=True,
                        allow_multiple_assistant_turns=False,
                        required=is_required,
                        parallel_tool_calls=parallel_tool_calls,
                    ),
                )
            # Highest priority: model-native structural_tag when available.
            if (
                allow_auto_structural_tag
                and tool_choice == "auto"
                and not should_constrain_auto
            ):
                structural_tag = self.detector.get_auto_tool_call_structural_tag(
                    tools=self.tools,
                    thinking_mode=thinking_mode,
                    parallel_tool_calls=parallel_tool_calls,
                )
                if structural_tag is not None:
                    return ("structural_tag", structural_tag)

            if is_required or should_constrain_auto:
                structural_tag = self.detector.get_structural_tag(
                    tools=structural_tag_tools,
                    thinking_mode=thinking_mode,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                )
                if structural_tag is not None:
                    return ("structural_tag", structural_tag)

                # Fallback to legacy structural tag if model-native tag is not supported.
                if self.detector.supports_structural_tag():
                    # For "required"/named: always use structural_tag to preserve the
                    # model's native tool call format. Schema is only included when
                    # strict=True, per OpenAI protocol semantics.
                    # For "auto": only constrain when strict is enabled.
                    tag = self.get_legacy_structural_tag(at_least_one=is_required)
                    return ("structural_tag", tag)

            if (
                tool_choice == "required" or isinstance(tool_choice, ToolChoice)
            ) and not self.detector.parses_required_natively():
                required_parser = self.detector.get_required_tool_parser(tool_choice)
                if required_parser is not None:
                    return (
                        "json_schema",
                        required_parser.get_json_schema_constraint(
                            self.tools, tool_choice, parallel_tool_calls
                        ),
                    )
                json_schema = get_json_schema_constraint(
                    self.tools, tool_choice, parallel_tool_calls=parallel_tool_calls
                )
                return ("json_schema", json_schema)
        except Exception as e:
            logger.error(f"Error getting structure constraint: {e}")
            return None

    def get_answer_structure_constraint(
        self,
        answer_json_schema: str,
        parallel_tool_calls: bool = True,
        thinking_mode: bool = False,
        any_whitespace: bool = True,
        max_whitespace_cnt: Optional[int] = None,
        allow_full_assistant_grammar: bool = True,
    ) -> Optional[ToolCallConstraint]:
        """
        Returns a constraint for tool_choice="auto" that admits tool calls or a
        final answer matching answer_json_schema, or None if the format cannot
        express both.
        """
        if not self.tools:
            return None
        if (
            isinstance(self.detector, Glm47MoeDetector)
            and self.detector.parses_required_natively()
        ):
            if not allow_full_assistant_grammar:
                return None
            try:
                grammar = generate_glm_answer_grammar(
                    enable_thinking=thinking_mode,
                    functions=[tool.function for tool in self.tools],
                    special_tokens=GlmSpecialTokenConfig(),
                    answer_json_schema=answer_json_schema,
                    parallel_tool_calls=parallel_tool_calls,
                    any_whitespace=any_whitespace,
                    max_whitespace_cnt=max_whitespace_cnt,
                )
            except RuntimeError:
                # An invalid schema keeps the plain json path, where the
                # grammar backend rejects the request with a 400.
                return None
            return ("full_assistant_ebnf", grammar)
        if max_whitespace_cnt is not None and max_whitespace_cnt <= 0:
            # xgrammar rejects it, as it does for the plain json path.
            return None
        strict_arguments = self._constrains_auto_arguments()
        try:
            structural_tag = self.detector.get_answer_structural_tag(
                tools=self.structural_tag_tools() if strict_arguments else self.tools,
                answer_json_schema=json.loads(answer_json_schema),
                thinking_mode=thinking_mode,
                parallel_tool_calls=parallel_tool_calls,
                strict_arguments=strict_arguments,
                any_whitespace=any_whitespace,
                max_whitespace_cnt=max_whitespace_cnt,
            )
        except (RuntimeError, ValueError):
            # Keep the plain json path: the grammar backend rejects an invalid
            # answer schema there with a 400, and still enforces a valid one when
            # it is the tool schema that cannot be expressed.
            return None
        if structural_tag is None:
            return None
        return ("structural_tag", structural_tag)

    def _constrains_auto_arguments(self) -> bool:
        return (
            any(tool.function.strict for tool in self.tools)
            or self.tool_strict_level >= ToolStrictLevel.FUNCTION
        )
