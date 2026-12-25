import inspect
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Type, Union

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
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
)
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

_JSON_PRIMITIVE_CHARS = frozenset("0123456789-+eE.truefalsn")


class _KimiAnswerFramingTrimmer:
    """Strips Kimi-K3 closing response/message framing strictly after the root
    JSON answer value ends, leaving any marker text inside JSON strings intact."""

    def __init__(self) -> None:
        self._mode: Literal[
            "leading_ws", "structured", "string", "primitive", "after_json"
        ] = "leading_ws"
        self._depth = 0
        self._in_string = False
        self._escape = False
        self._tail_buf = ""

    def _emit_after_json(self, tail: str, *, finished: bool) -> str:
        buf = self._tail_buf + tail
        buf = buf.replace(RESPONSE_CLOSE, "").replace(MESSAGE_CLOSE, "")
        if finished:
            self._tail_buf = ""
            return strip_partial_marker_suffix(buf)
        holdback = partial_suffix_len(buf, [RESPONSE_CLOSE, MESSAGE_CLOSE])
        if holdback:
            self._tail_buf = buf[-holdback:]
            return buf[:-holdback]
        self._tail_buf = ""
        return buf

    def feed(self, text: str, *, finished: bool = False) -> str:
        if self._mode == "after_json":
            return self._emit_after_json(text, finished=finished)

        for idx, ch in enumerate(text):
            if self._mode == "leading_ws":
                if ch in " \t\r\n":
                    continue
                if ch in "{[":
                    self._mode = "structured"
                    self._depth = 1
                elif ch == '"':
                    self._mode = "string"
                elif ch in _JSON_PRIMITIVE_CHARS:
                    self._mode = "primitive"
                else:
                    self._mode = "after_json"
                    return text[:idx] + self._emit_after_json(
                        text[idx:], finished=finished
                    )
            elif self._mode == "structured":
                if self._in_string:
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch == '"':
                        self._in_string = False
                elif ch == '"':
                    self._in_string = True
                elif ch in "{[":
                    self._depth += 1
                elif ch in "}]":
                    self._depth -= 1
                    if self._depth == 0:
                        self._mode = "after_json"
                        return text[: idx + 1] + self._emit_after_json(
                            text[idx + 1 :], finished=finished
                        )
            elif self._mode == "string":
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._mode = "after_json"
                    return text[: idx + 1] + self._emit_after_json(
                        text[idx + 1 :], finished=finished
                    )
            elif self._mode == "primitive":
                if ch not in _JSON_PRIMITIVE_CHARS:
                    self._mode = "after_json"
                    return text[:idx] + self._emit_after_json(
                        text[idx:], finished=finished
                    )
        return text


# These return a call to an undeclared tool from detect_and_parse whatever
# SGLANG_FORWARD_UNKNOWN_TOOLS says; the other detectors drop it.
_UNDECLARED_CALL_DETECTORS = (
    Gemma4Detector,
    GraniteToolCallDetector,
    InklingDetector,
    KimiK2Detector,
    KimiK3Detector,
    Qwen3CoderDetector,
    Qwen4Detector,
)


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
        answer_or_tools: bool = False,
        strip_answer_framing: bool = True,
        parallel_tool_calls: bool = True,
    ):
        self.tools = tools
        self.tool_strict_level = envs.SGLANG_TOOL_STRICT_LEVEL.get()
        self._answer_branch_state: Optional[Literal["undecided", "answer", "tools"]] = (
            "undecided" if answer_or_tools else None
        )
        self._answer_branch_buf = ""
        self._strip_answer_framing = strip_answer_framing
        self._kimi_answer_trimmer: Optional[_KimiAnswerFramingTrimmer] = None
        # Grammar constraints cap a turn at one call only for required/named
        # tool_choice and strict tools; plain auto output is unconstrained, so
        # parallel_tool_calls=False is also enforced on the parsed result.
        self.parallel_tool_calls = parallel_tool_calls
        # Detector index of the one call kept, and whether the items now
        # streaming belong to it.
        self._kept_call_index: Optional[int] = None
        self._in_kept_call = False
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
            detector = detector_class(**kwargs)
        else:
            message = removed_choice_message("tool_call_parser", tool_call_parser)
            raise ValueError(
                message or f"Unsupported tool_call_parser: {tool_call_parser}"
            )

        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = (
                envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.get()
                and not any(tool.function.strict for tool in tools)
            )
        if isinstance(tool_choice, dict):
            tool_choice = ToolChoice(function={"name": tool_choice["name"]})
        self._required_tool_parser = detector.get_required_tool_parser(tool_choice)
        self.detector = self._required_tool_parser or detector
        # Several detectors stream a call to an undeclared tool that their
        # detect_and_parse drops. None: any name may be kept.
        self._keepable_names: Optional[frozenset[str]] = None
        if (
            tools
            and not parallel_tool_calls
            and not isinstance(self.detector, _UNDECLARED_CALL_DETECTORS)
            and not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get()
        ):
            self._keepable_names = frozenset(
                tool.function.name for tool in tools if tool.function.name
            )

    def owns_tool_format(self) -> bool:
        return (
            self._required_tool_parser is not None
            or self.detector.supports_structural_tag()
            or self.detector.parses_required_natively()
        )

    def _starts_as_json_answer(self, text: str) -> Optional[bool]:
        """When an ``OrFormat(json_answer, tool_calls)`` grammar constrains the
        turn, decide from the opening characters whether this turn is the JSON
        answer branch (``True``), tool calls (``False``), or still undecided
        (``None`` while only whitespace or a partial opener has arrived)."""
        head = text.lstrip()
        if not head:
            return None
        if isinstance(self.detector, KimiK3Detector):
            if head.startswith(RESPONSE_OPEN):
                body = head[len(RESPONSE_OPEN) :].lstrip()
                if not body:
                    return None
                if body.startswith(RESPONSE_CLOSE):
                    return False
                if RESPONSE_CLOSE.startswith(body):
                    return None
                return True
            if RESPONSE_OPEN.startswith(head):
                return None
            if head.startswith((TOOLS_OPEN, RESPONSE_CLOSE)):
                return False
            if TOOLS_OPEN.startswith(head) or RESPONSE_CLOSE.startswith(head):
                return None
            return head[0] in '{["-0123456789tfn'
        return head[0] in '{["-0123456789tfn'

    def strip_answer_outer_markers(self, text: str) -> str:
        """Strip detector-specific outer response framing when the constrained
        JSON-answer branch ran without a reasoning parser stripping it first."""
        if (
            self._answer_branch_state is not None
            and self._strip_answer_framing
            and isinstance(self.detector, KimiK3Detector)
        ):
            head = text.lstrip()
            if head.startswith(RESPONSE_OPEN):
                text = head[len(RESPONSE_OPEN) :]
            return _KimiAnswerFramingTrimmer().feed(text, finished=True)
        return text

    def _emit_answer_chunk(self, text: str, *, finished: bool = False) -> str:
        """Emit an answer-branch stream chunk, stripping Kimi-K3 outer closing
        markers strictly after the JSON value ends when no reasoning parser
        stripped them upstream."""
        if not self._strip_answer_framing or not isinstance(
            self.detector, KimiK3Detector
        ):
            return text
        if self._kimi_answer_trimmer is None:
            self._kimi_answer_trimmer = _KimiAnswerFramingTrimmer()
        return self._kimi_answer_trimmer.feed(text, finished=finished)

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
        if (
            self._answer_branch_state is not None
            and self._starts_as_json_answer(text) is True
        ):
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
        if (
            self._answer_branch_state is not None
            and self._starts_as_json_answer(full_text) is True
        ):
            return self.strip_answer_outer_markers(full_text), []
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
        if not self.parallel_tool_calls:
            tool_call_list = tool_call_list[:1]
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
        if not self.tools and not self.detector.parses_without_tools():
            return [(chunk_text, [])]
        if self._answer_branch_state == "answer":
            return [(self._emit_answer_chunk(chunk_text, finished=finished), [])]
        if self._answer_branch_state == "undecided":
            self._answer_branch_buf += chunk_text
            decision = self._starts_as_json_answer(self._answer_branch_buf)
            if decision is None:
                if finished:
                    flushed = self._answer_branch_buf
                    self._answer_branch_buf = ""
                    self._answer_branch_state = "answer"
                    return [(self.strip_answer_outer_markers(flushed), [])]
                return [("", [])]
            buffered = self._answer_branch_buf
            self._answer_branch_buf = ""
            if decision:
                self._answer_branch_state = "answer"
                if self._strip_answer_framing and isinstance(
                    self.detector, KimiK3Detector
                ):
                    head = buffered.lstrip()
                    if head.startswith(RESPONSE_OPEN):
                        buffered = head[len(RESPONSE_OPEN) :]
                return [(self._emit_answer_chunk(buffered, finished=finished), [])]
            self._answer_branch_state = "tools"
            chunk_text = buffered
        results = self.detector.parse_streaming_segments(chunk_text, self.tools)
        if finished:
            results.extend(self.detector.finish_streaming_segments(self.tools))
            if finish_reason is not None:
                self.raise_for_unparsed_call(
                    finish_reason, stop_token_ids=stop_token_ids
                )
        if self.parallel_tool_calls:
            return [(result.normal_text, result.calls) for result in results]
        return [
            (result.normal_text, self._keep_first_call(result.calls))
            for result in results
        ]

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

    def _keep_first_call(self, calls: list[ToolCallItem]) -> list[ToolCallItem]:
        """The items of the first call that may be kept, sent as call 0.

        A name opens a call and its argument deltas follow without one, at the
        same index. The index alone cannot tell calls apart: pythonic restarts
        it for every list.
        """
        kept = []
        for call in calls:
            if call.name is not None:
                self._in_kept_call = self._kept_call_index is None and (
                    self._keepable_names is None or call.name in self._keepable_names
                )
                if self._in_kept_call:
                    self._kept_call_index = call.tool_index
            # cohere_command4 can forward a call without a name, at its own index.
            if self._in_kept_call and call.tool_index == self._kept_call_index:
                kept.append(
                    call.model_copy(update={"tool_index": 0})
                    if call.tool_index
                    else call
                )
        return kept

    def sent_tool_index(self, tool_index: int) -> Optional[int]:
        """The index the client got for the detector's streamed call, or None
        if parallel_tool_calls=False dropped it."""
        if self.parallel_tool_calls:
            return tool_index
        return 0 if tool_index == self._kept_call_index else None

    def last_streamed_call_dropped(self) -> bool:
        """Whether parallel_tool_calls=False dropped the call streamed last. It
        can sit at the kept call's index: hermes restarts the index after an
        unknown name."""
        return not self.parallel_tool_calls and not self._in_kept_call

    def parse_stream_end(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush detector state once the stream ends.

        Text a detector held back waiting for a marker (which can no longer
        arrive) is released as normal text; see BaseFormatDetector.finish().
        """
        if not self.tools and not self.detector.parses_without_tools():
            return "", []
        if self._answer_branch_state == "answer":
            return self._emit_answer_chunk("", finished=True), []
        if self._answer_branch_state == "undecided":
            flushed = self._answer_branch_buf
            self._answer_branch_buf = ""
            self._answer_branch_state = "answer"
            return self.strip_answer_outer_markers(flushed), []
        sp_result = self.detector.finish(self.tools)
        if self.parallel_tool_calls:
            return sp_result.normal_text, sp_result.calls
        return sp_result.normal_text, self._keep_first_call(sp_result.calls)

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

    def constrains_auto_tool_choice(self) -> bool:
        """Whether automatic tool choice takes the tools' structural tag."""
        return (
            any(tool.function.strict for tool in self.tools)
            or self.tool_strict_level >= ToolStrictLevel.FUNCTION
        )

    def uses_full_assistant_constraint(self) -> bool:
        """Whether this parser generates a full-assistant EBNF constraint."""
        return (
            isinstance(self.detector, Glm47MoeDetector)
            and self.detector.parses_required_natively()
        )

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
            tool_choice == "auto" and self.constrains_auto_tool_choice()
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
            if self.uses_full_assistant_constraint():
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
        *,
        parallel_tool_calls: bool = True,
        thinking_mode: bool = False,
        any_whitespace: bool = True,
        max_whitespace_cnt: Optional[int] = None,
    ) -> Optional[ToolCallConstraint]:
        """Build an ``OrFormat(json_answer, tool_calls)`` structural tag for
        ``tool_choice="auto"`` combined with a JSON ``response_format``.

        Returns ``None`` when the schema is invalid, the detector does not
        support safe OR composition, or xgrammar is unavailable, letting the
        caller fall back to the existing plain ``json_schema`` path.
        """
        if not self.detector.supports_json_answer_or_tools():
            return None
        if max_whitespace_cnt is not None and max_whitespace_cnt <= 0:
            return None

        from sglang.srt.constrained.base_grammar_backend import (
            _grammar_key_contains_nul,
        )
        from sglang.srt.constrained.json_schema_validation import (
            UnsupportedJSONSchemaFeature,
            validate_xgrammar_json_schema,
        )

        if _grammar_key_contains_nul("json", answer_json_schema):
            return None
        try:
            schema_obj = json.loads(answer_json_schema)
            validate_xgrammar_json_schema(schema_obj)
        except (UnsupportedJSONSchemaFeature, json.JSONDecodeError, ValueError):
            return None

        try:
            from xgrammar import Grammar, StructuralTag
            from xgrammar.structural_tag import (
                AnyTextFormat,
                ConstStringFormat,
                GrammarFormat,
                JSONSchemaFormat,
                OrFormat,
                RegexFormat,
                SequenceFormat,
                StarFormat,
                TagFormat,
                TriggeredTagsFormat,
            )
        except ImportError:
            return None

        try:
            if any_whitespace:
                answer_format: Any = JSONSchemaFormat(
                    json_schema=schema_obj,
                    style="json",
                    max_whitespace_cnt=max_whitespace_cnt,
                )
            else:
                answer_format = GrammarFormat(
                    grammar=str(
                        Grammar.from_json_schema(
                            answer_json_schema,
                            any_whitespace=False,
                            max_whitespace_cnt=max_whitespace_cnt,
                        )
                    )
                )

            strict_arguments = self.constrains_auto_tool_choice()
            tools_for_tag = (
                self.structural_tag_tools() if strict_arguments else self.tools
            )

            # Path A: detector-native override (e.g. Kimi-K3 channel-framed answer/tools).
            override = self.detector.get_answer_structural_tag(
                tools=tools_for_tag,
                answer_format=answer_format,
                thinking_mode=thinking_mode,
                parallel_tool_calls=parallel_tool_calls,
                strict_arguments=strict_arguments,
                any_whitespace=any_whitespace,
                max_whitespace_cnt=max_whitespace_cnt,
            )
            if override is not None:
                return ("structural_tag", override)

            if not self.tools:
                return None

            if max_whitespace_cnt is not None:
                ws_pattern = rf"[ \t\r\n]{{0,{max_whitespace_cnt}}}"
            elif not any_whitespace:
                ws_pattern = r"[ \t\r\n]{0,2}"
            else:
                ws_pattern = r"[ \t\r\n]*"
            ws = RegexFormat(pattern=ws_pattern)

            def _repeat_calls(call_tags: List[Any]) -> Any:
                call_one = (
                    call_tags[0]
                    if len(call_tags) == 1
                    else OrFormat(elements=call_tags)
                )
                if parallel_tool_calls:
                    calls: Any = SequenceFormat(
                        elements=[
                            call_one,
                            StarFormat(content=SequenceFormat(elements=[ws, call_one])),
                        ]
                    )
                else:
                    calls = call_one
                return SequenceFormat(elements=[ws, calls])

            # Path B: model-native required structural tag, normalized to forbid
            # leading/inter-call prose while allowing optional leading whitespace.
            tool_fmt: Any = None
            native_tag = self.detector.get_structural_tag(
                tools=tools_for_tag,
                tool_choice="required",
                thinking_mode=False,
                parallel_tool_calls=parallel_tool_calls,
            )
            if native_tag is not None:
                fmt = native_tag.format
                if isinstance(fmt, TriggeredTagsFormat):
                    tool_fmt = _repeat_calls(list(fmt.tags))
                elif (
                    isinstance(fmt, SequenceFormat)
                    and fmt.elements
                    and isinstance(fmt.elements[0], ConstStringFormat)
                ):
                    stripped = fmt.elements[0].value.lstrip(" \t\r\n")
                    tool_fmt = SequenceFormat(
                        elements=[
                            ws,
                            ConstStringFormat(value=stripped),
                            *fmt.elements[1:],
                        ]
                    )
                else:
                    tool_fmt = fmt
            # Path C: legacy structure_info() detectors (Hermes, Qwen2.5, etc.).
            elif self.detector.supports_structural_tag():
                get_structure_info = self.detector.structure_info()
                call_tags = []
                for tool in self.tools:
                    function = tool.function
                    name = function.name
                    assert name is not None
                    info = get_structure_info(name)
                    if not self.detector.has_tool_call(info.begin):
                        return None
                    is_strict = (
                        bool(function.strict)
                        or self.tool_strict_level >= ToolStrictLevel.PARAMETER
                    )
                    schema: Any = (
                        function.parameters
                        if is_strict and function.parameters is not None
                        else {"type": "object"}
                    )
                    call_tags.append(
                        TagFormat(
                            begin=info.begin,
                            content=JSONSchemaFormat(json_schema=schema, style="json"),
                            end=info.end,
                        )
                    )
                tool_fmt = _repeat_calls(call_tags)

            if tool_fmt is None:
                return None

            combined: Any = OrFormat(
                elements=[SequenceFormat(elements=[ws, answer_format]), tool_fmt]
            )
            if thinking_mode:
                # Only reachable when reasoning_parser is unset and the prompt
                # opens inline reasoning (currently Qwen4, which closes with </think>).
                combined = SequenceFormat(
                    elements=[
                        TagFormat(
                            begin="",
                            content=AnyTextFormat(excludes=["<think>", "</think>"]),
                            end="</think>",
                        ),
                        combined,
                    ]
                )
            return ("structural_tag", StructuralTag(format=combined))
        except Exception as e:
            logger.error(f"Error getting answer structure constraint: {e}")
            return None
