from __future__ import annotations

import json
from typing import TYPE_CHECKING

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector

if TYPE_CHECKING:
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = "Ergo tool calls are parsed from token ids, not from text"


class ErgoDetector(BaseFormatDetector):
    def __init__(self, tokenizer: ErgoTokenizer):
        super().__init__()
        self._protocol = p = getattr(tokenizer, "control_protocol", None)
        if p is None:
            raise ValueError("Ergo tokenizer has no CONTROL pieces; completion only.")
        eos = tokenizer.eos_token_id
        allowed = {
            p.reasoning_open_id,
            p.reasoning_close_id,
            p.function_open_id,
            p.close_id,
            eos,
        }
        self._text_excluded_ids = sorted(set(tokenizer.all_special_ids) - allowed)

    def _no_text(self, *_, **__):
        raise NotImplementedError(_TEXT_PARSING_ERROR)

    has_tool_call = detect_and_parse = structure_info = _no_text

    def supports_json_answer_or_tools(self) -> bool:
        return False

    def get_auto_tool_call_structural_tag(
        self, tools=None, thinking_mode=False, parallel_tool_calls=True
    ):
        return self.get_structural_tag(tools, "auto", False, parallel_tool_calls)

    def get_structural_tag(
        self,
        tools=None,
        tool_choice="auto",
        thinking_mode=False,
        parallel_tool_calls=True,
    ):
        # lazy: xgrammar is an optional constrained-decoding dependency.
        from xgrammar import structural_tag as st

        sel = tool_choice.function.name if isinstance(tool_choice, ToolChoice) else None
        tags = [
            self._call_tag(st, t) for t in tools or [] if sel in (None, t.function.name)
        ]
        if not tags:
            return None
        kw = {"trigger_tokens": [self._protocol.function_open_id], "tags": tags}
        kw |= {"exclude_tokens": self._text_excluded_ids}
        kw |= {"at_least_one": tool_choice != "auto"}
        kw["stop_after_first"] = not parallel_tool_calls
        return st.StructuralTag(format=st.TokenTriggeredTagsFormat(**kw))

    def _call_tag(self, st, tool: Tool):
        fn, p = tool.function, self._protocol
        schema = fn.parameters if fn.strict and fn.parameters else {"type": "object"}
        pre = '{"name":' + json.dumps(fn.name, ensure_ascii=False) + ',"arguments":'
        js = st.JSONSchemaFormat(
            json_schema=schema, any_order=True, max_whitespace_cnt=4
        )
        elems = [st.ConstStringFormat(value=pre), js, st.ConstStringFormat(value="}")]
        b = st.TokenFormat(token=p.function_open_id)
        e = st.TokenFormat(token=p.function_close_id)
        return st.TagFormat(begin=b, content=st.SequenceFormat(elements=elems), end=e)
