"""Tool-call grammar for Ergo, whose calls are JSON framed by CONTROL ids.

Decoded text never shows the framing, so the ``ergo`` chat encoding adapter
parses calls from token ids; this detector only builds the constraint.
"""

from __future__ import annotations

import json
from typing import Literal, Optional, Union

from xgrammar.structural_tag import (
    ConstStringFormat,
    JSONSchemaFormat,
    SequenceFormat,
    StructuralTag,
    TagFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
)

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, _GetInfoFunc
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = "Ergo tool calls are parsed from token ids, not from text"


class ErgoDetector(BaseFormatDetector):
    def __init__(self, tokenizer: ErgoTokenizer):
        super().__init__()
        self._protocol = tokenizer.control_protocol
        # Between calls the turn may only end or open a call: no reasoning block,
        # stray call close or reserved CONTROL id.
        self._text_excluded_ids = sorted(
            set(tokenizer.all_special_ids)
            - {
                self._protocol.function_open_id,
                self._protocol.close_id,
                tokenizer.eos_token_id,
            }
        )

    def has_tool_call(self, text: str) -> bool:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def get_auto_tool_call_structural_tag(
        self,
        tools: Optional[list[Tool]] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        # Text stays free; only what follows a sampled function-open id is held
        # to a declared tool.
        return self.get_structural_tag(
            tools=tools, tool_choice="auto", parallel_tool_calls=parallel_tool_calls
        )

    def get_structural_tag(
        self,
        tools: Optional[list[Tool]] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        """``thinking_mode`` is unused: the reasoner grammar backend holds this
        tag back until the reasoning block closes."""
        selected_name = (
            tool_choice.function.name if isinstance(tool_choice, ToolChoice) else None
        )
        tags = [
            self._call_tag(tool)
            for tool in tools or []
            if selected_name is None or tool.function.name == selected_name
        ]
        if not tags:
            return None
        return StructuralTag(
            format=TokenTriggeredTagsFormat(
                trigger_tokens=[self._protocol.function_open_id],
                tags=tags,
                exclude_tokens=self._text_excluded_ids,
                at_least_one=tool_choice != "auto",
                stop_after_first=not parallel_tool_calls,
            )
        )

    def _call_tag(self, tool: Tool) -> TagFormat:
        function = tool.function
        arguments_schema = (
            function.parameters if function.strict and function.parameters else None
        ) or {"type": "object"}
        return TagFormat(
            begin=TokenFormat(token=self._protocol.function_open_id),
            content=SequenceFormat(
                elements=[
                    ConstStringFormat(
                        value='{"name":'
                        + json.dumps(function.name, ensure_ascii=False)
                        + ',"arguments":'
                    ),
                    # Clients declare schema keys in their own order.
                    JSONSchemaFormat(
                        json_schema=arguments_schema,
                        any_order=True,
                        max_whitespace_cnt=4,
                    ),
                    ConstStringFormat(value="}"),
                ]
            ),
            end=TokenFormat(token=self._protocol.function_close_id),
        )
