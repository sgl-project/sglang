# SPDX-License-Identifier: Apache-2.0
# Copied from vLLM
import logging
from abc import ABC, abstractmethod
from typing import Any, Union

import meteorjson

logger = logging.getLogger(__name__)

try:
    from mcp import ClientSession
except ImportError:
    pass

from openai_harmony import Author, Message, Role, TextContent

from sglang.srt.entrypoints.harmony_utils import (
    get_encoding,
    get_streamable_parser_for_assistant,
    render_for_completion,
)
from sglang.srt.entrypoints.tool import Tool


def _builtin_tool_for(recipient: str | None) -> str | None:
    """Return the builtin tool a Harmony recipient addresses, if any."""
    if recipient is None:
        return None
    if recipient.startswith("browser."):
        return "browser"
    if recipient.startswith("python"):
        return "python"
    return None


def _tool_message(recipient: str, text: str) -> list[Message]:
    author = Author(role=Role.TOOL, name=recipient)
    return [
        Message(
            author=author, content=[TextContent(text=text)], recipient=Role.ASSISTANT
        )
    ]


class ConversationContext(ABC):
    # Scratch space for a Tool to keep its per-request state, since a tool
    # instance is shared by every request the server serves.
    tool_state: dict[str, Any]

    @abstractmethod
    def append_output(self, output) -> None:
        pass

    @abstractmethod
    async def call_tool(self) -> list[Message]:
        pass

    @abstractmethod
    def need_builtin_tool_call(self) -> bool:
        pass

    @abstractmethod
    def render_for_completion(self) -> list[int]:
        pass


class SimpleContext(ConversationContext):
    def __init__(self):
        self.last_output = None
        self.tool_state = {}

    def append_output(self, output) -> None:
        self.last_output = output

    def need_builtin_tool_call(self) -> bool:
        return False

    async def call_tool(self) -> list[Message]:
        raise NotImplementedError("Should not be called.")

    def render_for_completion(self) -> list[int]:
        raise NotImplementedError("Should not be called.")


class HarmonyContext(ConversationContext):
    def __init__(
        self,
        messages: list,
        tool_sessions: dict[str, Union["ClientSession", Tool]],
    ):
        # TODO: Remove the hack of Union[ClientSession, Tool] by using MCP
        # when demo.
        self._messages = messages
        self.tool_sessions = tool_sessions
        self.tool_state = {}

        self.parser = get_streamable_parser_for_assistant()
        self.num_init_messages = len(messages)
        # TODO
        self.num_prompt_tokens = 0
        self.num_cached_tokens = 0
        self.num_output_tokens = 0
        self.num_reasoning_tokens = 0
        self.finish_reason = None

    def append_output(self, output) -> None:
        if isinstance(output, dict) and "output_ids" in output:
            output_token_ids = output["output_ids"]

            for token_id in output_token_ids:
                self.parser.process(token_id)
            output_msgs = self.parser.messages

            meta_info = output["meta_info"]

            if isinstance(meta_info, dict):
                if "prompt_tokens" in meta_info:
                    self.num_prompt_tokens = meta_info["prompt_tokens"]
                if "cached_tokens" in meta_info:
                    self.num_cached_tokens = meta_info["cached_tokens"]
                if "completion_tokens" in meta_info:
                    self.num_output_tokens += meta_info["completion_tokens"]
                self._record_finish_reason(meta_info)

        else:
            output_msgs = output

        self._messages.extend(output_msgs)

    def _record_finish_reason(self, meta_info: dict) -> None:
        # Last non-null wins: a builtin-tool continuation turn supersedes the
        # reason recorded for the turn before it.
        reason = meta_info.get("finish_reason")
        if reason is not None:
            self.finish_reason = reason

    @property
    def messages(self) -> list:
        return self._messages

    def need_builtin_tool_call(self) -> bool:
        if not self.messages:
            return False
        return _builtin_tool_for(self.messages[-1].recipient) is not None

    async def call_tool(self) -> list[Message]:
        if not self.messages:
            return []
        last_msg = self.messages[-1]
        recipient = last_msg.recipient
        tool_name = _builtin_tool_for(recipient)
        if tool_name is None:
            raise ValueError("No tool call found")

        tool_session = self.tool_sessions.get(tool_name)
        if tool_session is None:
            # The model called a builtin the request never declared, so no
            # session was opened. Tell it instead of failing the response.
            logger.warning("Tool %s is not available for this request", recipient)
            return _tool_message(
                recipient, f"The {tool_name} tool is not available for this request."
            )

        if tool_name == "browser":
            return await self.call_search_tool(tool_session, last_msg)
        return await self.call_python_tool(tool_session, last_msg)

    def render_for_completion(self) -> list[int]:
        return render_for_completion(self.messages)

    async def call_search_tool(
        self, tool_session: Union["ClientSession", Tool], last_msg: Message
    ) -> list[Message]:
        if isinstance(tool_session, Tool):
            return await tool_session.get_result(self)
        tool_name = last_msg.recipient.split(".")[1]
        args = meteorjson.loads(last_msg.content[0].text)
        result = await tool_session.call_tool(tool_name, args)
        result_str = result.content[0].text
        content = TextContent(text=result_str)
        author = Author(role=Role.TOOL, name=last_msg.recipient)
        return [Message(author=author, content=[content], recipient=Role.ASSISTANT)]

    async def call_python_tool(
        self, tool_session: Union["ClientSession", Tool], last_msg: Message
    ) -> list[Message]:
        if isinstance(tool_session, Tool):
            return await tool_session.get_result(self)
        param = {
            "code": last_msg.content[0].text,
        }
        result = await tool_session.call_tool("python", param)
        result_str = result.content[0].text

        content = TextContent(text=result_str)
        author = Author(role=Role.TOOL, name="python")

        return [
            Message(
                author=author,
                content=[content],
                channel=last_msg.channel,
                recipient=Role.ASSISTANT,
            )
        ]


class StreamingHarmonyContext(HarmonyContext):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_output = None

        self.parser = get_streamable_parser_for_assistant()
        self.encoding = get_encoding()
        self.last_tok = None
        self.num_processed_tokens = 0
        # Output tokens of the generation turns before the current one.
        self.num_prior_turns_output_tokens = 0

    @property
    def messages(self) -> list:
        return self.parser.messages

    def append_output(self, output) -> None:
        if isinstance(output, dict) and "output_ids" in output:
            # RequestOutput from SGLang with outputs
            output_token_ids = output["output_ids"]

            # Check if we need to handle cumulative tokens
            meta_info = output.get("meta_info", {})
            completion_tokens = meta_info.get("completion_tokens")
            if (
                completion_tokens is not None
                and len(output_token_ids) == completion_tokens
            ):
                # Case 1: When --incremental-streaming-output is not set.
                # The output_ids contains all tokens generated so far.
                # We only need to process the new tokens.
                new_token_ids = output_token_ids[self.num_processed_tokens :]
                self.num_processed_tokens = len(output_token_ids)
            else:
                # Case 2: When --incremental-streaming-output is set.
                # The output_ids contains only the new tokens.
                new_token_ids = output_token_ids
                self.num_processed_tokens += len(output_token_ids)

            if "prompt_tokens" in meta_info:
                self.num_prompt_tokens = meta_info["prompt_tokens"]
            if "cached_tokens" in meta_info:
                self.num_cached_tokens = meta_info["cached_tokens"]
            if completion_tokens is not None:
                # completion_tokens is cumulative within one generation turn.
                self.num_output_tokens = (
                    self.num_prior_turns_output_tokens + completion_tokens
                )
            self._record_finish_reason(meta_info)

            for token_id in new_token_ids:
                self.parser.process(token_id)

        else:
            # Handle the case of tool output in direct message format
            assert len(output) == 1, "Tool output should be a single message"
            # The next turn is a new request whose output_ids start over.
            self.num_processed_tokens = 0
            self.num_prior_turns_output_tokens = self.num_output_tokens
            msg = output[0]
            # Sometimes the recipient is not set for tool messages,
            # so we set it to "assistant"
            if msg.author.role == Role.TOOL and msg.recipient is None:
                msg.recipient = "assistant"
            toks = self.encoding.render(msg)
            for tok in toks:
                self.parser.process(tok)
            self.last_tok = toks[-1]

    def render_for_completion(self) -> list[int]:
        # now this list of tokens as next turn's starting tokens
        # `<|start|>assistant``,
        # we need to process them in parser.
        rendered_tokens = render_for_completion(self._messages + self.parser.messages)

        last_n = -1
        to_process = []
        while rendered_tokens[last_n] != self.last_tok:
            to_process.append(rendered_tokens[last_n])
            last_n -= 1
        for tok in reversed(to_process):
            self.parser.process(tok)

        return rendered_tokens
