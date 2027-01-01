import json
import logging
import re

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import _parse_finite_float

logger = logging.getLogger(__name__)


class DeepSeekV32Detector(BaseFormatDetector):
    """
    Detector for DeepSeek V3.2 model function call format.

    The DeepSeek V3.2 format uses XML-like DSML tags to delimit function calls.
    Supports two parameter formats:

    Format 1 - XML Parameter Tags:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        <｜DSML｜parameter name="param_name" string="true">value</｜DSML｜parameter>
        ...
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Format 2 - Direct JSON:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="function_name">
        {
            "param_name": "value"
        }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Examples:
    ```
    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>

    <｜DSML｜function_calls>
        <｜DSML｜invoke name="get_favorite_tourist_spot">
        { "city": "San Francisco" }
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜DSML｜function_calls>` and `</｜DSML｜function_calls>`
    - Individual Tool Call: Wrapped between `<｜DSML｜invoke name="...">` and `</｜DSML｜invoke>`
    - Parameters: Either XML tags or direct JSON format
    - Supports multiple tool calls

    Reference: DeepSeek V3.2 format specification
    """

    # Stream a declared tool's name once `<invoke name="...">` is complete,
    # ahead of its arguments, which still wait for the closing tag.
    stream_tool_name_early: bool = False

    # Tag names after the DSML marker; subclasses override for newer formats.
    dsml_token = "｜DSML｜"
    tool_calls_block_name = "function_calls"
    invoke_tag_name = "invoke"
    parameter_tag_name = "parameter"

    def __init__(self):
        super().__init__()
        block = f"{self.dsml_token}{self.tool_calls_block_name}"
        invoke = f"{self.dsml_token}{self.invoke_tag_name}"
        parameter = f"{self.dsml_token}{self.parameter_tag_name}"
        self.bot_token = f"<{block}>"
        self.eot_token = f"</{block}>"
        self.invoke_start_token = f"<{invoke}"
        self.invoke_end_token = f"</{invoke}>"
        self.parameter_regex = (
            rf'<{parameter}\s+name="([^"]+)"\s+string="([^"]+)"\s*>(.*?)</{parameter}>'
        )
        self.function_calls_regex = rf"<{block}>(.*?)</{block}>"
        # Long-form `<｜DSML｜invoke name="x">...</｜DSML｜invoke>` and the
        # self-closing `<｜DSML｜invoke name="x"/>` shape V4 emits for zero-arg
        # tools. The `end` group is empty when the closer hasn't streamed in.
        self.invoke_regex = (
            rf'<{invoke}\s+name="(?P<name>[^"]+)"\s*'
            r"(?:(?P<self_close>/>)"
            rf"|>(?P<body>.*?)(?P<end>(?:</{invoke}>|$)))"
        )
        self.current_tool_id = -1
        # Index whose name is on the wire and whose arguments are pending.
        self._named_tool_id: int | None = None

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek v32 format tool call."""
        return self.bot_token in text or self.invoke_start_token in text

    def _text_before_dsml(self, text: str) -> str:
        """Prose preceding the first DSML tag, with the trailing blank line the
        chat template inserts before a tool call removed."""
        idx = text.find(self.dsml_token)
        if idx == -1:
            return text
        if idx >= 2 and text[idx - 2 : idx] == "</":
            idx -= 2
        elif idx >= 1 and text[idx - 1] == "<":
            idx -= 1
        return text[:idx].removesuffix("\n\n")

    @staticmethod
    def _unpack_invoke_match(m: "re.Match[str]") -> tuple[str, str, bool]:
        """Returns (name, body, is_complete) for an invoke_regex match.

        Self-closing invokes have empty body and are always complete.
        Long-form bodies are always strings (possibly empty); they're
        incomplete when matched against `$` because the closing tag
        hasn't streamed in yet.
        """
        name = m.group("name").strip()
        if m.group("self_close"):
            return name, "", True
        return name, m.group("body"), bool(m.group("end"))

    @staticmethod
    def _check_utf8(text: str) -> None:
        # Lone surrogates like "\ud800" parse fine but can't be encoded as UTF-8.
        # UnicodeEncodeError is a ValueError, so the caller drops the invoke.
        if not text.isascii():
            text.encode("utf-8")

    def _parse_parameters_from_xml(self, invoke_content: str) -> str:
        """
        Parse parameters from either XML-like format or JSON format to str.

        Supports two formats:
        1. XML parameter tags: <｜DSML｜parameter name="..." string="...">value</｜DSML｜parameter>
        2. Direct JSON: { "key": "value" }
        """
        # First, try to parse as direct JSON (new format)
        invoke_content_stripped = invoke_content.strip()
        if invoke_content_stripped.startswith("{"):
            parsed = json.loads(
                invoke_content_stripped,
                parse_constant=_parse_finite_float,
                parse_float=_parse_finite_float,
            )
            if not isinstance(parsed, dict):
                raise ValueError("DeepSeek tool arguments must be a JSON object")
            # Streaming returns the original escapes, so check the decoded strings.
            self._check_utf8(
                json.dumps(parsed, ensure_ascii=False)
                if "\\u" in invoke_content_stripped
                else invoke_content_stripped
            )
            return invoke_content_stripped

        # Fall back to XML parameter tag parsing (original format)
        parameters = {}
        # Find all complete parameter matches
        param_matches = list(
            re.finditer(self.parameter_regex, invoke_content, re.DOTALL)
        )

        # Stray prose around the parameter tags is ignored, as before. Leftover
        # text holding a DSML fragment is a parameter tag that did not match
        # (unclosed, self-closing, missing `string=`), and emitting the call
        # without that argument would be worse than emitting no call.
        last_match_end = 0
        leftover = []
        for match in param_matches:
            leftover.append(invoke_content[last_match_end : match.start()])
            param_name = match.group(1)
            param_type = match.group(2)
            param_value = match.group(3)
            last_match_end = match.end()
            # Convert value based on type
            if param_type == "true":  # string type
                # DeepSeek's reference parser preserves string values verbatim.
                parameters[param_name] = param_value
            else:
                # Try to parse as JSON for other types
                try:
                    parameters[param_name] = json.loads(
                        param_value.strip(),
                        parse_constant=_parse_finite_float,
                        parse_float=_parse_finite_float,
                    )
                except (json.JSONDecodeError, ValueError):
                    parameters[param_name] = param_value.strip()
        leftover.append(invoke_content[last_match_end:])

        leftover_text = "".join(leftover)
        if self.dsml_token in leftover_text or (
            not param_matches and leftover_text.strip()
        ):
            raise ValueError("Malformed DeepSeek tool parameter")

        arguments = json.dumps(parameters, ensure_ascii=False)
        self._check_utf8(arguments)
        return arguments

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: StreamingParseResult with normal text and parsed tool calls.
        """
        idx = text.find(self.bot_token)
        if idx != -1:
            normal_text = text[:idx].removesuffix("\n\n")
            sections = re.findall(self.function_calls_regex, text, re.DOTALL)
        else:
            # The streaming path accepts bare invokes without the outer
            # wrapper; parse them here too instead of leaking raw DSML.
            start = text.find(self.invoke_start_token)
            if start == -1:
                return StreamingParseResult(normal_text=text, calls=[])
            normal_text = self._text_before_dsml(text)
            sections = [text[start:]]

        if not sections:
            return StreamingParseResult(normal_text=normal_text, calls=[])

        calls = []
        try:
            # Find all invoke blocks
            for function_calls_content in sections:
                for invoke_match in re.finditer(
                    self.invoke_regex, function_calls_content, re.DOTALL
                ):
                    func_name, invoke_content, is_complete = self._unpack_invoke_match(
                        invoke_match
                    )
                    if not is_complete:
                        logger.warning(
                            f"Dropping unclosed DeepSeek invoke '{func_name}'"
                        )
                        continue
                    try:
                        func_args = self._parse_parameters_from_xml(invoke_content)
                        match_result = {
                            "name": func_name,
                            "parameters": json.loads(func_args),
                        }
                        calls.extend(self.parse_base_json(match_result, tools))
                    except (ValueError, RecursionError) as e:
                        logger.warning(f"Dropping malformed DeepSeek invoke: {e}")

            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # Fail closed: keep the prose, never surface DSML as content.
            return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for DeepSeekV32 format.
        Supports multiple consecutive invoke blocks.
        """
        self._buffer += new_text
        current_text = self._buffer

        # Check if buffer contains any DSML markers or ends with potential tag prefix
        # This handles partial/streaming DSML content
        bar = self.dsml_token[0]
        dsml_markers = [self.dsml_token, f"<{bar}", f"</{bar}"]
        potentially_dsml = any(marker in current_text for marker in dsml_markers)

        # Also check if text ends with start of a tag (to handle "<" arriving separately)
        dsml_prefixes = ["<", f"<{bar}", "</", f"</{bar}"]
        ends_with_prefix = any(
            current_text.rstrip().endswith(prefix) for prefix in dsml_prefixes
        )

        if (
            not self.has_tool_call(current_text)
            and not potentially_dsml
            and not ends_with_prefix
        ):
            # Trailing whitespace may be the blank line ahead of a DSML block;
            # hold it so it is trimmed with the preamble or dropped with the block.
            stripped = current_text.rstrip()
            if not stripped:
                return StreamingParseResult()
            self._buffer = current_text[len(stripped) :]
            current_text = stripped
            for e_token in [self.eot_token, self.invoke_end_token]:
                if e_token in current_text:
                    current_text = current_text.replace(e_token, "")
            return StreamingParseResult(normal_text=current_text)

        all_calls: list[ToolCallItem] = []
        # Only recovered for the first call: the DSML guard above never releases a
        # buffer that still holds a marker, so later prose stays buffered.
        preamble = ""
        try:
            # Loop to handle multiple consecutive invoke blocks
            while True:
                # Try to match an invoke block (may be partial)
                invoke_match = re.search(
                    pattern=self.invoke_regex,
                    string=current_text,
                    flags=re.DOTALL,
                )
                if not invoke_match:
                    break

                func_name, invoke_content, is_tool_end = self._unpack_invoke_match(
                    invoke_match
                )
                name_streamed = self._named_tool_id is not None
                if not is_tool_end:
                    if (
                        self.stream_tool_name_early
                        and not name_streamed
                        and func_name in self._get_tool_indices(tools)
                    ):
                        # The name is complete and declared. Release the prose
                        # ahead of the block and the name now; the arguments
                        # still wait for the closing tag and full validation.
                        if self.current_tool_id == -1:
                            preamble = self._begin_tool_calls(
                                current_text, invoke_match
                            )
                        self._ensure_tool_slot()
                        all_calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=func_name,
                                parameters="",
                            )
                        )
                        # Empty, not "{}": _check_for_unstreamed_tool_args sends
                        # the difference at finish, and an invoke that never
                        # closes must not be completed as a zero-argument call.
                        self.prev_tool_call_arr[self.current_tool_id] = {
                            "name": func_name,
                            "arguments": "",
                        }
                        self.streamed_args_for_tool[self.current_tool_id] = ""
                        self._named_tool_id = self.current_tool_id
                        # The released prose must not be scanned or sent again.
                        self._buffer = current_text[invoke_match.start() :]
                    break

                # Initialize state on the first complete invoke, malformed or
                # not: the preamble is released once and the trailing DSML is
                # withheld by finish() either way.
                if self.current_tool_id == -1:
                    preamble = self._begin_tool_calls(current_text, invoke_match)

                try:
                    current_params = self._parse_parameters_from_xml(invoke_content)
                except (ValueError, RecursionError) as e:
                    # Fail closed: drop this invoke, keep going for the next one.
                    logger.warning(f"Dropping malformed DeepSeek invoke: {e}")
                    self._buffer = current_text[invoke_match.end() :]
                    current_text = self._buffer
                    if name_streamed:
                        # Its name is already on the wire, so the index cannot be
                        # reused; the client keeps a call that has no arguments.
                        logger.warning(
                            f"DeepSeek invoke '{func_name}' was dropped after its "
                            "name was streamed; no arguments were sent"
                        )
                        self._named_tool_id = None
                        self.current_tool_id += 1
                    continue

                self._ensure_tool_slot()
                all_calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        name=None if name_streamed else func_name,
                        parameters=current_params,
                    )
                )
                self.streamed_args_for_tool[self.current_tool_id] = current_params

                # Update the stored arguments
                self.prev_tool_call_arr[self.current_tool_id] = {
                    "name": func_name,
                    "arguments": current_params,
                }
                self._named_tool_id = None

                # Remove the completed tool call from buffer and check for another.
                self._buffer = current_text[invoke_match.end() :]
                current_text = self._buffer
                self.current_tool_id += 1

            # No more invoke blocks found
            return StreamingParseResult(normal_text=preamble, calls=all_calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            # Fail closed: drop the buffer, keep any prose ahead of the DSML,
            # and never surface DSML as content.
            self._buffer = ""
            if self.current_tool_id == -1:
                preamble = self._text_before_dsml(current_text)
            if self._named_tool_id is not None:
                # The buffer holding the open invoke is gone; a later invoke
                # must not be read as its continuation or reuse its index.
                self._named_tool_id = None
                self.current_tool_id += 1
            return StreamingParseResult(normal_text=preamble, calls=all_calls)

    def _begin_tool_calls(self, text: str, invoke_match: "re.Match[str]") -> str:
        """Start call bookkeeping at the first invoke and return the prose ahead
        of its block."""
        self.current_tool_id = 0
        self.prev_tool_call_arr = []
        self.streamed_args_for_tool = []
        call_start = invoke_match.start()
        bot_pos = text.rfind(self.bot_token, 0, call_start)
        if bot_pos != -1:
            call_start = bot_pos
        # Same trailing-newline trim as detect_and_parse, so both agree.
        return text[:call_start].removesuffix("\n\n")

    def _ensure_tool_slot(self) -> None:
        while len(self.prev_tool_call_arr) <= self.current_tool_id:
            self.prev_tool_call_arr.append({})
        while len(self.streamed_args_for_tool) <= self.current_tool_id:
            self.streamed_args_for_tool.append("")

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        if self._named_tool_id is not None:
            name = self.prev_tool_call_arr[self._named_tool_id].get("name")
            logger.warning(
                f"DeepSeek invoke '{name}' never closed after its name was "
                "streamed; no arguments were sent"
            )
            self._named_tool_id = None

        if not self._buffer:
            return StreamingParseResult()

        buffered = self._buffer
        self._buffer = ""
        if self.current_tool_id != -1:
            return StreamingParseResult()

        return StreamingParseResult(normal_text=self._text_before_dsml(buffered))

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=f'{self.invoke_start_token} name="{name}">',
            end=self.invoke_end_token,
            trigger=self.invoke_start_token,
        )

    def get_structural_tag_name(self) -> str:
        return "deepseek_v3_2"
