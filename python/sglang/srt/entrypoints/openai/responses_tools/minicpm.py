# SPDX-License-Identifier: Apache-2.0
"""Adapt MiniCPM Responses tools via Beam's flat format; drop search items MiniCPM's template cannot render."""

import msgspec

from sglang.srt.entrypoints.openai.responses_adapters import tool_search_output_tools
from sglang.srt.entrypoints.openai.responses_tools.beam import (
    BeamToolAdapter,
    flatten_response_tools,
)


def tools_with_search_results(request, input_items):
    from sglang.srt.entrypoints.openai.protocol import ResponseTool

    loaded_names = set()
    tools = list(request.tools)
    indices = {(tool.type, tool.name): i for i, tool in enumerate(tools)}
    for item in input_items:
        if not isinstance(item, dict) or item.get("type") != "tool_search_output":
            continue
        for raw_tool in tool_search_output_tools(item):
            tool = ResponseTool.model_validate(raw_tool)
            _, found = flatten_response_tools([tool])
            loaded_names.update(found)
            key = (tool.type, tool.name)
            index = indices.get(key)
            if index is None:
                indices[key] = len(tools)
                tools.append(tool)
                continue
            if tool.type == "namespace":
                existing = tools[index]
                members = list(existing.tools or [])
                seen = {(member.get("type"), member.get("name")) for member in members}
                for member in tool.tools or []:
                    member_key = (member.get("type"), member.get("name"))
                    if member_key not in seen:
                        members.append(member)
                        seen.add(member_key)
                tools[index] = existing.model_copy(update={"tools": members})
    return tools, loaded_names


class MiniCPMToolAdapter(BeamToolAdapter):
    @classmethod
    def from_request(cls, request, *, tool_call_parser, input_items=None):
        if input_items is None:
            input_items = request.input if isinstance(request.input, list) else []
        tools, loaded_names = tools_with_search_results(request, input_items)
        translated, adapter = super().from_request(
            request.model_copy(update={"tools": tools}),
            tool_call_parser=tool_call_parser,
            loaded_names=loaded_names,
        )
        # Public responses echo the tools declared by the client.
        translated._tool_state = msgspec.structs.replace(
            translated._tool_state, public_tools=request.tools
        )
        return translated, adapter

    def input_item(self, item):
        if isinstance(item, dict) and item.get("type") in (
            "tool_search_call",
            "tool_search_output",
        ):
            return None
        return super().input_item(item)
