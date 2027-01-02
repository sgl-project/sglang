# SPDX-License-Identifier: Apache-2.0
# Copied from vLLM
import logging
from abc import ABC, abstractmethod
from typing import Any, Union

try:
    from mcp import ClientSession
except ImportError:
    pass

from openai_harmony import Author, HarmonyError, Message, Role, TextContent

from sglang.srt.entrypoints.harmony_utils import (
    get_encoding,
    get_streamable_parser_for_assistant,
    recover_harmony_header,
    recover_harmony_missing_message,
    render_for_completion,
)
from sglang.srt.entrypoints.tool import Tool
from sglang.srt.utils.json_response import loads_json

logger = logging.getLogger(__name__)


def _builtin_tool_for(recipient: str | None) -> str | None:
    if recipient is None:
        return None
    if recipient.startswith("browser."):
        return "browser"
    if recipient.startswith("python"):
        return "python"
    return None


class ConversationContext(ABC):
    # One tool instance serves every request, so its per-request state lives here.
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
        *,
        max_tool_calls: int | None = None,
        max_output_tokens: int | None = None,
        function_names: set[str] | None = None,
    ):
        # TODO: Remove the hack of Union[ClientSession, Tool] by using MCP
        # when demo.
        self._messages = messages
        self.tool_sessions = tool_sessions
        self.tool_state = {}
        self.max_tool_calls = max_tool_calls
        self.max_output_tokens = max_output_tokens
        self.num_tool_calls = 0
        # Indices into ``messages`` of tool calls this server will not dispatch.
        self.unexecuted_tool_calls: set[int] = set()

        self.parser = get_streamable_parser_for_assistant()
        self.function_names = function_names
        self.num_init_messages = len(messages)
        self._num_checked_messages = self.num_history_messages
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
                self._process_token(token_id)
            meta_info = output["meta_info"]

            if isinstance(meta_info, dict):
                if "prompt_tokens" in meta_info:
                    self.num_prompt_tokens = meta_info["prompt_tokens"]
                if "cached_tokens" in meta_info:
                    self.num_cached_tokens = meta_info["cached_tokens"]
                if "completion_tokens" in meta_info:
                    self.num_output_tokens += meta_info["completion_tokens"]
                self._record_finish_reason(meta_info)
                if meta_info.get("finish_reason") is not None:
                    self._finish_parser()

            output_msgs = self.parser.messages

        else:
            output_msgs = output
            # The next turn is a new completion that starts inside the assistant
            # header, which the parser cannot reach from the <|call|> that ended
            # the turn before it.
            self.parser = get_streamable_parser_for_assistant()

        self._messages.extend(output_msgs)
        self._record_unexecutable_tool_call()

    @property
    def num_history_messages(self) -> int:
        """How many of ``messages`` this request replayed rather than generated."""
        return self.num_init_messages

    def _generated_index(self) -> int:
        """Index of the newest message this request generated, or -1 for none.

        The history a follow-up replays can itself end in a tool call this
        server already refused, so only a generated message may be dispatched.
        """
        index = len(self.messages) - 1
        return index if index >= self.num_history_messages else -1

    @property
    def remaining_output_tokens(self) -> int | None:
        if self.max_output_tokens is None:
            return None
        return max(0, self.max_output_tokens - self.num_output_tokens)

    def _record_unexecutable_tool_call(self) -> None:
        """Flag a trailing tool call this server will not dispatch.

        A call needs a declared tool and both tool and output budget.
        Streaming serializes it as soon as its turn ends.
        """
        messages = self.messages
        if len(messages) == self._num_checked_messages:
            return
        # The count starts at the history boundary, so the newest message here
        # is always one this request generated.
        self._num_checked_messages = len(messages)
        index = len(messages) - 1

        tool_name = _builtin_tool_for(messages[index].recipient)
        if tool_name is None:
            return
        if self.remaining_output_tokens == 0:
            self.unexecuted_tool_calls.add(index)
            return
        if tool_name in self.tool_sessions and (
            self.max_tool_calls is None or self.num_tool_calls < self.max_tool_calls
        ):
            return
        logger.warning(
            "Not dispatching %s: the request did not declare the tool, or spent "
            "its max_tool_calls budget",
            messages[index].recipient,
        )
        self.unexecuted_tool_calls.add(index)

    def ends_with_unexecuted_tool_call(self) -> bool:
        """Whether the response stopped on a refused call, so it carries no answer."""
        return self._generated_index() in self.unexecuted_tool_calls

    def _process_token(self, token_id: int) -> None:
        try:
            self.parser.process(token_id)
        except HarmonyError:
            repaired = recover_harmony_header(self.parser)
            if repaired is None:
                raise
            self.parser = repaired

    def _finish_parser(self) -> None:
        repaired = recover_harmony_missing_message(self.parser, self.function_names)
        if repaired is not None:
            self.parser = repaired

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
        index = self._generated_index()
        if index < 0 or index in self.unexecuted_tool_calls:
            return False
        return _builtin_tool_for(self.messages[index].recipient) is not None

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
            # need_builtin_tool_call() already refused this call, so getting here
            # is a caller bug rather than a missing key.
            raise ValueError(f"No {tool_name} tool session for {recipient}")

        self.num_tool_calls += 1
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
        args = loads_json(last_msg.content[0].text)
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

        self.encoding = get_encoding()
        # Reading the parser's messages rebuilds the whole list, so only look
        # when a token that ends a message landed in the chunk.
        self._message_end_tokens = frozenset(self.encoding.stop_tokens())
        self.last_tok = None
        self.num_processed_tokens = 0
        # Output tokens of the generation turns before the current one.
        self.num_prior_turns_output_tokens = 0

    @property
    def num_history_messages(self) -> int:
        # ``messages`` is the parser's, which holds only this request's own.
        return 0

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

            ended_a_message = False
            for token_id in new_token_ids:
                self._process_token(token_id)
                ended_a_message |= token_id in self._message_end_tokens
            if meta_info.get("finish_reason") is not None:
                self._finish_parser()
            if ended_a_message:
                self._record_unexecutable_tool_call()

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
