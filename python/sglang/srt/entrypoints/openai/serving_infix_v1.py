from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Optional, Union

from sglang.srt.entrypoints.openai import encoding_infix_v1
from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
    DeepSeekRecipeChatEncodingAdapter,
    _null_content_as_empty,
)

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.chat_encoding_adapters import ChatOutputHooks
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

_OPENAI_FUNCTION_FIELD_ORDER = ("name", "description", "parameters")


def _dump_tool(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        payload = copy.deepcopy(tool)
        payload = {key: value for key, value in payload.items() if value is not None}
    else:
        payload = tool.model_dump(exclude_none=True)
    function = {
        key: value
        for key, value in (payload.get("function") or {}).items()
        if value is not None
    }
    if function.get("strict") is False:
        function.pop("strict")
    ordered = {
        key: function.pop(key)
        for key in _OPENAI_FUNCTION_FIELD_ORDER
        if key in function
    }
    ordered.update(function)
    payload["function"] = ordered
    return payload


def _flatten_text_content(content: Any) -> Any:
    if not isinstance(content, list):
        return content if content is not None else ""
    parts = []
    for block in content:
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        else:
            parts.append(f"[Unsupported {block.get('type')}]")
    return "\n\n".join(parts)


class InfiXChatEncodingAdapter(DeepSeekRecipeChatEncodingAdapter):
    def __init__(
        self,
        *,
        tokenizer: Any,
        reasoning_parser: Optional[str],
        tool_call_parser: Optional[str],
        chat_hooks: ChatOutputHooks,
        default_chat_template_kwargs: Optional[dict[str, Any]],
        hf_config: Any,
    ):
        self._tokenizer = tokenizer
        self._uses_infix_reasoning_parser = (
            reasoning_parser == "infix_v1" and hf_config.model_type == "infix_v1"
        )
        super().__init__(
            chat_encoding_spec="dsv4",
            tokenizer=tokenizer,
            reasoning_parser=reasoning_parser,
            tool_call_parser=tool_call_parser,
            chat_hooks=chat_hooks,
            default_chat_template_kwargs=default_chat_template_kwargs,
        )

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        kwargs = dict(request.chat_template_kwargs or {})
        if "thinking" not in kwargs and "enable_thinking" in kwargs:
            kwargs["thinking"] = kwargs["enable_thinking"]
            request.chat_template_kwargs = kwargs
        if self._uses_infix_reasoning_parser:
            request.skip_special_tokens = False
        return super().validate_request(request)

    def _effort(
        self, effort: Union[str, int, float, None]
    ) -> tuple[Optional[str], Optional[int]]:
        return "low", None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        use_infix_tool_prompt = (
            request.task is not None
            or bool(self._hooks.effective_tools(request))
            or any(
                message.get("role") == "tool" or message.get("tool_calls")
                for message in messages
            )
        )
        if not use_infix_tool_prompt:
            return super().encode_messages(
                messages=messages,
                request=request,
                tools=tools,
                thinking=thinking,
                image_data=image_data,
            )

        wire = _null_content_as_empty(copy.deepcopy(messages))
        for message in wire:
            if message.get("role") != "tool":
                message["content"] = _flatten_text_content(message.get("content"))
        wire, assistant_prefix = self._hooks.split_assistant_prefix(wire, request)
        if wire and wire[0]["role"] != "system":
            wire.insert(0, {"role": "system", "content": ""})

        if tools:
            wire[0]["tools"] = [_dump_tool(tool) for tool in tools]

        if request.task is not None:
            encoding_infix_v1.attach_task_to_last_user_message(wire, request.task)

        real_input = encoding_infix_v1.encode_messages(
            wire,
            thinking_mode="thinking" if thinking else "chat",
        )
        prompt_ids = self._tokenizer.encode(real_input)
        if assistant_prefix:
            prompt_ids = self._hooks.append_assistant_prefix(
                prompt_ids, assistant_prefix
            )
        return prompt_ids
