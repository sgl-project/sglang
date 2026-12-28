import asyncio
import json
import unittest

from fastapi.responses import JSONResponse
from transformers.utils.chat_template_utils import _compile_jinja_template
from utils import engine_chunk, make_serving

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
    def _template_serving(self, tool_call_parser="muse"):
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

        async def generate(adapted, raw_request):
            yield engine_chunk(
                ' to=browser.search<|message|><atem:invoke name="browser.search">'
                "</atem:invoke>",
                finish=True,
            )

        serving.tokenizer_manager.generate_request = generate
        return serving

    def _template_tools(self, request, tool_call_parser="muse"):
        serving = self._template_serving(tool_call_parser)
        tokenizer = serving.tokenizer_manager.tokenizer
        _, _, _, processed = asyncio.run(
            serving._make_request(request, None, tokenizer)
        )
        return json.loads(bytes(processed.prompt_ids).decode("utf-8"))

    def test_namespace_tool_choice(self):
        choice = {"type": "function", "namespace": "browser", "name": "search"}
        other = {"type": "function", "name": "ping"}
        for selection, tools in (
            ("required", [{**BROWSER, "defer_loading": False}]),
            (choice, [BROWSER]),
            (choice, [BROWSER, {"type": "function", "name": "search"}]),
            (choice, [BROWSER, other, {**other, "type": "custom"}]),
        ):
            with self.subTest(selection=selection, tools=tools):
                serving = self._template_serving()
                request = _request(
                    input="please help", tools=tools, tool_choice=selection
                )
                response = asyncio.run(serving.create_responses(request))
                self.assertNotIsInstance(response, JSONResponse)
                self.assertEqual(response.tool_choice, selection)
                (call,) = response.output
                self.assertEqual((call.namespace, call.name), ("browser", "search"))
                (tool,) = self._template_tools(request)
                if selection == "required":
                    self.assertEqual(tool, {**BROWSER, "defer_loading": False})
                else:
                    self.assertEqual(tool["function"]["name"], "browser.search")

    def test_malformed_namespace_member(self):
        """A bad member must return 400 even when forcing another tool."""
        search = {"type": "function", "name": "search"}
        namespace = {**BROWSER, "tools": [{"name": "f", "description": 42}]}
        request = _request(tools=[namespace, search], tool_choice=search)
        response = asyncio.run(self._template_serving().create_responses(request))
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"description", response.body)

    def test_invalid_tool_choice_is_refused_before_generation(self):
        """A forced call must not select a malformed member or the wrong tool."""
        member = {"type": "function", "namespace": "browser", "name": "search"}
        collision = {"type": "custom", "name": "browser.search"}
        function = {"type": "function", "name": "search"}
        custom = {"type": "custom", "name": "search"}
        bad = {"name": 42}
        for parser, tools, choice in (
            ("muse", [], "required"),
            ("muse", [{**BROWSER, "tools": [bad]}], "required"),
            ("muse", [{**BROWSER, "tools": [{"name": "search"}, bad]}], "required"),
            ("muse", [BROWSER, collision], member),
            ("muse", [function], custom),
            ("muse", [custom], function),
            ("muse", [BROWSER], {**member, "type": "custom"}),
            ("muse", [LOOKUP], {**member, "namespace": "missing", "name": "lookup"}),
            # Other parsers do not render namespace members.
            ("qwen3_coder", [BROWSER], "required"),
            ("qwen3_coder", [BROWSER], member),
        ):
            for stream in (False, True):
                with self.subTest(
                    parser=parser, tools=tools, choice=choice, stream=stream
                ):
                    serving = self._template_serving(parser)
                    request = _request(tools=tools, tool_choice=choice, stream=stream)
                    response = asyncio.run(serving.create_responses(request))
                    self.assertIsInstance(response, JSONResponse)
                    self.assertEqual(response.status_code, 400)
                    if choice != "required":
                        self.assertIn(b"tool_choice", response.body)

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
