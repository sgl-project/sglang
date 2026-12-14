import asyncio
import json
import unittest

from transformers.utils.chat_template_utils import _compile_jinja_template
from utils import (
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

QUERY = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}
BROWSER = {
    "type": "namespace",
    "name": "browser",
    "description": "Browse the web",
    "defer_loading": True,
    "tools": [
        {
            "type": "function",
            "name": "search",
            "description": "Search the web",
            "parameters": QUERY,
            "defer_loading": False,
        }
    ],
}
LOOKUP = {
    "type": "function",
    "name": "lookup",
    "description": "Look up a record.",
    "parameters": QUERY,
    "defer_loading": True,
}


def _request(**kwargs) -> ResponsesRequest:
    payload = {
        "model": "x",
        "input": "search",
        "tools": [BROWSER, LOOKUP],
        "store": False,
    }
    payload.update(kwargs)
    return ResponsesRequest(**payload)


def _muse_serving():
    serving = make_serving()
    serving.tool_call_parser = "muse"
    return serving


class NamespaceToolChatToolsTestCase(CustomTestCase):
    def test_function_tool_keeps_defer_loading(self):
        """``defer_loading`` on a Responses function tool used to be dropped while
        parsing the request, so the chat template rendered a deferred tool in full."""
        tools = _muse_serving()._response_tools_to_chat_tools(_request())
        by_name = {tool.function.name: tool.function for tool in tools}
        self.assertTrue(by_name["lookup"].defer_loading)

    def test_namespace_members_are_registered_under_qualified_names(self):
        """The tool-call parser only accepts registered names, and the model calls
        namespace members as ``<namespace>.<function>``."""
        tools = _muse_serving()._response_tools_to_chat_tools(_request())
        self.assertEqual(
            [tool.function.name for tool in tools], ["browser.search", "lookup"]
        )


class NamespaceToolTemplateTestCase(CustomTestCase):
    def _template_tools(self, request, tool_call_parser="muse"):
        serving = make_serving()
        serving.tool_call_parser = tool_call_parser
        serving.template_manager.chat_template_name = None
        serving.template_manager.jinja_template_content_format = "string"
        serving._prompt_text_round_trip_is_lossy = False
        tokenizer = serving.tokenizer_manager.tokenizer
        template = _compile_jinja_template("{{ tools | tojson }}")
        tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: (
            template.render(messages=messages, **kwargs)
        )
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode("utf-8"))
        _, _, _, processed = asyncio.run(
            serving._make_request(request, None, tokenizer)
        )
        return json.loads(bytes(processed.prompt_ids).decode("utf-8"))

    def test_requests_without_namespaces_keep_the_flattened_tools(self):
        (tool,) = self._template_tools(_request(tools=[LOOKUP]))
        self.assertEqual(tool["function"]["name"], "lookup")
        self.assertTrue(tool["function"]["defer_loading"])

    def test_namespace_does_not_hide_custom_tool_schema(self):
        """Adding a namespace must not remove a custom tool from the prompt."""
        for tool_format in (
            {"type": "text"},
            {"type": "grammar", "syntax": "lark", "definition": 'start: "pwd"'},
        ):
            with self.subTest(tool_format=tool_format):
                custom = {
                    "type": "custom",
                    "name": "execute",
                    "description": "Execute a command.",
                    "format": tool_format,
                    "defer_loading": True,
                }
                tools = self._template_tools(_request(tools=[BROWSER, custom]))
                self.assertEqual(len(tools), 2)
                function = tools[1]["function"]
                self.assertEqual(function["name"], "execute")
                self.assertEqual(function["parameters"]["required"], ["input"])
                self.assertEqual(
                    function["parameters"]["properties"]["input"]["type"], "string"
                )
                self.assertTrue(function["defer_loading"])
                self.assertIn("Execute a command.", function["description"])
                if tool_format["type"] == "grammar":
                    self.assertIn('start: "pwd"', function["description"])


if __name__ == "__main__":
    unittest.main()
