import json
import logging
import re
from typing import List, Optional

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.parser.harmony_parser import (
    CanonicalStrategy,
    HarmonyParser,
    prefix_hold,
)

logger = logging.getLogger(__name__)

_HARMONY_GUARD_TOKENS = (
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|end|>",
    "<|call|>",
    "<|return|>",
)
_TEXT_STRATEGY_PREFIXES = (
    "assistant",
    "analysis",
    "commentary",
    "assistantfinal",
)


def _could_be_text_strategy_prefix(text: str) -> bool:
    stripped = text.lstrip().lower()
    if not stripped:
        return True
    if stripped.startswith("assistant"):
        rest = stripped[len("assistant") :]
        if not rest:
            return True
        if rest[0].isspace():
            tail = rest.lstrip()
            return not tail or any(
                prefix.startswith(tail)
                for prefix in ("analysis", "commentary", "assistantfinal")
            )
    return any(prefix.startswith(stripped) for prefix in _TEXT_STRATEGY_PREFIXES)


class GptOssDetector(BaseFormatDetector):
    """
    Detector for T4-style function calls using HarmonyParser.

    Handles tool calls in the format:
    <|channel|>commentary to={namespace.function}<|constrain|>json<|message|>{args}<|call|>
    """

    def __init__(self):
        super().__init__()
        self.harmony_parser = HarmonyParser()
        self.bot_token = "<|start|>assistant<|channel|>commentary"
        self.eot_token = "<|call|>"

        # Pattern to extract function name and JSON from tool_call event content
        self.tool_extract_pattern = re.compile(
            r"to=([a-zA-Z_][a-zA-Z0-9_.-]*)\s*<\|constrain\|>json<\|message\|>(.*?)(?:<\|call\|>|$)",
            re.DOTALL,
        )

    def has_tool_call(self, text: str) -> bool:
        """Check if text contains TypeScript-style function call markers."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Parse TypeScript-style function calls from complete text."""
        if not self.has_tool_call(text):
            return StreamingParseResult(normal_text=text, calls=[])

        # Parse with HarmonyParser
        events = self.harmony_parser.parse(text)
        # Flush buffer for complete parsing
        events += self.harmony_parser.parse("")

        tool_indices = self._get_tool_indices(tools)
        calls = []
        normal_parts = []
        tool_index = 0

        for event in events:
            if event.event_type == "tool_call":
                # Extract tool call from event content
                tool_call = self._extract_tool_call_from_event(
                    event.raw_text if event.raw_text else event.content,
                    tool_indices,
                    tool_index,
                )
                if tool_call:
                    calls.append(tool_call)
                    tool_index += 1
            elif event.event_type == "normal":
                normal_parts.append(event.content)
            # Ignore reasoning events in function call context

        normal_text = " ".join(normal_parts).strip()
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """Parse incremental streaming text for TypeScript-style function calls."""
        events = self.harmony_parser.parse(new_text)

        # While HarmonyParser has not matched any Harmony framing yet, pass
        # plain text through while holding any trailing partial marker prefix,
        # and switch to CanonicalStrategy once non-whitespace plain text is
        # emitted so later ordinary words like "analysis" cannot trigger
        # TextStrategy and replay or swallow buffered text.
        if not events and self.harmony_parser.strategy is None:
            buf = self.harmony_parser._buffer
            if _could_be_text_strategy_prefix(buf):
                return StreamingParseResult(normal_text="", calls=[])
            emit, hold = prefix_hold(buf, _HARMONY_GUARD_TOKENS)
            if not emit:
                return StreamingParseResult(normal_text="", calls=[])
            self.harmony_parser._buffer = hold
            if emit.strip():
                self.harmony_parser.strategy = CanonicalStrategy()
            return StreamingParseResult(normal_text=emit, calls=[])

        if not events:
            # No complete events yet
            return StreamingParseResult(normal_text="", calls=[])

        # Initialize state if needed
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls = []
        normal_text = ""

        for event in events:
            if event.event_type == "tool_call":
                # We got a complete tool call from HarmonyParser
                tool_call_info = self._extract_tool_call_from_event(
                    event.raw_text if event.raw_text else event.content,
                    self._tool_indices,
                    self.current_tool_id if self.current_tool_id >= 0 else 0,
                )

                if tool_call_info:
                    # Initialize state if first tool
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                        self.prev_tool_call_arr = []
                        self.streamed_args_for_tool = [""]

                    # Ensure arrays are large enough
                    while len(self.prev_tool_call_arr) <= self.current_tool_id:
                        self.prev_tool_call_arr.append({})
                    while len(self.streamed_args_for_tool) <= self.current_tool_id:
                        self.streamed_args_for_tool.append("")

                    # Store tool call info
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": tool_call_info.name,
                        "arguments": json.loads(tool_call_info.parameters),
                    }

                    # Emit the complete tool call at once
                    # (Could be modified to emit name first, then args, if needed)
                    calls.append(tool_call_info)

                    # Mark as streamed
                    self.streamed_args_for_tool[self.current_tool_id] = (
                        tool_call_info.parameters
                    )

                    # Move to next tool
                    self.current_tool_id += 1
                    self.current_tool_name_sent = False

            elif event.event_type == "normal":
                normal_text += event.content

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush any held plain-text prefix at end of stream without emitting incomplete Harmony blocks."""
        buf = self.harmony_parser._buffer
        if not buf:
            return StreamingParseResult()
        if self.harmony_parser.strategy is None:
            self.harmony_parser._buffer = ""
            return StreamingParseResult(normal_text=buf, calls=[])
        if isinstance(self.harmony_parser.strategy, CanonicalStrategy) and any(
            len(buf) < len(tok) and tok.startswith(buf) for tok in _HARMONY_GUARD_TOKENS
        ):
            self.harmony_parser._buffer = ""
            return StreamingParseResult(normal_text=buf, calls=[])
        return StreamingParseResult()

    def _extract_tool_call_from_event(
        self, content: str, tool_indices: dict, tool_index: int
    ) -> Optional[ToolCallItem]:
        """
        Extract tool call information from HarmonyParser event content.

        Content format: "commentary to=functions.get_weather<|constrain|>json<|message|>{...}"
        """
        match = self.tool_extract_pattern.search(content)

        if not match:
            logger.debug(f"Could not extract tool call from: {content[:100]}")
            return None

        full_function_name = match.group(1)
        json_content = match.group(2)

        # Extract function name (last part after .)
        function_name = (
            full_function_name.split(".")[-1]
            if "." in full_function_name
            else full_function_name
        )

        # Check if tool exists
        if function_name not in tool_indices:
            logger.debug(f"Function {function_name} not in available tools")
            if not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get():
                return None  # Skip unknown tools (default legacy behavior)

        # Parse JSON arguments
        try:
            arguments = json.loads(json_content) if json_content.strip() else {}
        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse JSON arguments: {e}")
            return None

        return ToolCallItem(
            tool_index=tool_index,
            name=function_name,
            parameters=json.dumps(arguments, ensure_ascii=False),
        )

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError("structure_info not used with HarmonyParser")

    def supports_json_answer_or_tools(self) -> bool:
        # Harmony wraps final answers in <|channel|>final<|message|> and its xgrammar
        # required tag uses at_least_one=False.
        return False

    def get_structural_tag_name(self) -> str:
        return "harmony"
