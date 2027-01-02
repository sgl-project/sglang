"""Opt-in diagnostics for the arguments delivered to a Chat Completions client."""

from __future__ import annotations

import json
import re

import msgspec
from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.exceptions import Unresolvable

from sglang.srt.entrypoints.openai.protocol import Tool, ToolCallValidationError
from sglang.srt.utils.json_response import loads_json


class _StreamedCall(msgspec.Struct):
    name: str | None = None
    fragments: list[str] = msgspec.field(default_factory=list)


class ToolCallValidator:
    def __init__(self, tools: list[Tool]):
        # Local references work without fetching schemas supplied by a client.
        self._validators = {
            tool.function.name: Draft202012Validator(
                tool.function.parameters, registry=Registry()
            )
            for tool in tools
            if tool.function.parameters is not None
        }
        self._pending: dict[int, dict[int, _StreamedCall]] = {}
        self.errors: list[ToolCallValidationError] = []

    def collect(self, chunk: str) -> None:
        # Token-level adapters and text parsers share the outgoing delta format.
        if '"tool_calls"' not in chunk:
            return
        for choice in loads_json(chunk.removeprefix("data: "))["choices"]:
            for delta in choice["delta"].get("tool_calls") or ():
                calls = self._pending.setdefault(choice["index"], {})
                index = delta["index"]
                if index not in calls:
                    calls[index] = _StreamedCall()
                call = calls[index]
                function = delta["function"]
                if function.get("name"):
                    call.name = function["name"]
                if function.get("arguments"):
                    call.fragments.append(function["arguments"])

    def finish_choice(self, choice_index: int, incomplete: set[int] | None) -> None:
        calls = self._pending.pop(choice_index, {})
        # Without a completion marker, only the final call may end mid-JSON.
        last = next(reversed(calls), None) if incomplete is None else None
        for index, call in calls.items():
            if incomplete is None or index not in incomplete:
                self.validate(
                    choice_index=choice_index,
                    tool_index=index,
                    name=call.name,
                    arguments="".join(call.fragments),
                    may_be_truncated=index == last,
                )

    def validate(
        self,
        *,
        choice_index: int,
        tool_index: int,
        name: str | None,
        arguments: str | dict | None,
        may_be_truncated: bool = False,
    ) -> None:
        validator = self._validators.get(name)
        if validator is None:
            return
        path = ""
        try:
            value = loads_json(arguments) if isinstance(arguments, str) else arguments
            error = next(validator.iter_errors(value), None)
            if error is None:
                return
            keyword = error.validator or "false_schema"
            path = "".join(
                "/" + str(part).replace("~", "~0").replace("/", "~1")
                for part in error.absolute_path
            )
        except json.JSONDecodeError:
            if may_be_truncated:
                return
            keyword = "invalid_json"
        except (Unresolvable, RecursionError, re.error):
            keyword = "invalid_schema"
        self.errors.append(
            ToolCallValidationError(
                choice_index=choice_index,
                tool_index=tool_index,
                path=path,
                keyword=keyword,
            )
        )
