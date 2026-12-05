from __future__ import annotations

import json
from typing import Literal, Optional, Union

from xgrammar import structural_tag as st

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, _GetInfoFunc
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = "Ergo tool calls are parsed from token ids, not from text"


class ErgoDetector(BaseFormatDetector):
    def __init__(self, tokenizer: ErgoTokenizer):
        super().__init__()
        self._protocol = p = getattr(tokenizer, "control_protocol", None)
        if p is None:
            raise ValueError(
                "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only."
            )
        eos = tokenizer.eos_token_id
        allowed = {p.reasoning_open_id, p.function_open_id, p.close_id, eos}
        self._text_excluded_ids = sorted(set(tokenizer.all_special_ids) - allowed)

    def has_tool_call(self, text: str) -> bool:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    def get_auto_tool_call_structural_tag(
        self, tools=None, thinking_mode: bool = False, parallel_tool_calls: bool = True
    ) -> Optional[st.StructuralTag]:
        return self.get_structural_tag(tools, "auto", False, parallel_tool_calls)

    def get_structural_tag(
        self,
        tools: Optional[list[Tool]] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[st.StructuralTag]:
        sel = tool_choice.function.name if isinstance(tool_choice, ToolChoice) else None
        tags = [
            self._call_tag(t) for t in tools or [] if sel in (None, t.function.name)
        ]
        if not tags:
            return None
        fmt = st.TokenTriggeredTagsFormat(
            trigger_tokens=[self._protocol.function_open_id],
            tags=tags,
            exclude_tokens=self._text_excluded_ids,
            at_least_one=tool_choice != "auto",
            stop_after_first=not parallel_tool_calls,
        )
        return st.StructuralTag(format=fmt)

    def _call_tag(self, tool: Tool) -> st.TagFormat:
        fn, p = tool.function, self._protocol
        schema = fn.parameters if fn.strict and fn.parameters else {"type": "object"}
        pre = '{"name":' + json.dumps(fn.name, ensure_ascii=False) + ',"arguments":'
        js = st.JSONSchemaFormat(
            json_schema=schema, any_order=True, max_whitespace_cnt=4
        )
        elems = [st.ConstStringFormat(value=pre), js, st.ConstStringFormat(value="}")]
        return st.TagFormat(
            begin=st.TokenFormat(token=p.function_open_id),
            content=st.SequenceFormat(elements=elems),
            end=st.TokenFormat(token=p.function_close_id),
        )
