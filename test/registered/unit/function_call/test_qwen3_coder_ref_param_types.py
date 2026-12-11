"""Unit tests for ``$ref``-typed parameters in the Qwen3-Coder-format tool
parsers — no server, no model loading.

A tool argument typed by a Pydantic model (FastMCP, the OpenAI Agents SDK) is a
local ``$ref`` into ``$defs``. Under a strict tool or a forced tool_choice the
``qwen_3_coder`` structural tag resolves that ``$ref``, so XGrammar makes the
model write a JSON object, integer or array for it. Qwen3CoderDetector
(qwen3_coder, step3p5, step5, nanbeige) and GraniteToolCallDetector pick the
conversion type with ``infer_type_from_json_schema``, which does not follow
``$ref``; the type falls back to "string" and the client gets the
grammar-forced JSON back as a string.
"""

import json
import unittest

from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.protocol import (
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2, "base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="place",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "where": {"$ref": "#/$defs/Point"},
                    "count": {"$ref": "#/$defs/Count"},
                    "tags": {"$ref": "#/$defs/Tags"},
                },
                "required": ["title", "where", "count", "tags"],
                "$defs": {
                    "Point": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                        },
                        "required": ["x", "y"],
                    },
                    "Count": {"type": "integer"},
                    "Tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        ),
    )
]
NAMED = ToolChoice(function=ToolChoiceFuncName(name="place"))

CALL = (
    "<tool_call>\n<function=place>\n"
    "<parameter=title>\nHome\n</parameter>\n"
    '<parameter=where>\n{"x": 1.5, "y": 2}\n</parameter>\n'
    "<parameter=count>\n7\n</parameter>\n"
    '<parameter=tags>\n["a", "b"]\n</parameter>\n'
    "</function>\n</tool_call>"
)
EXPECTED = {
    "title": "Home",
    "where": {"x": 1.5, "y": 2},
    "count": 7,
    "tags": ["a", "b"],
}
PARSERS = ("qwen3_coder", "step3p5", "step5", "nanbeige", "granite_toolcall_parser")

# Same param shapes as TOOLS, but typed inline instead of through ``$ref``, to
# check the fix does not disturb plain (non-``$ref``) schema type inference.
PLAIN_TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="place",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "where": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                        },
                        "required": ["x", "y"],
                    },
                    "count": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "where", "count", "tags"],
            },
        ),
    )
]


class TestRefTypedParametersMatchTheGrammar(unittest.TestCase):
    def test_grammar_forces_json_values_for_ref_parameters(self):
        for parser_name in PARSERS:
            with self.subTest(parser=parser_name):
                constraint = FunctionCallParser(
                    TOOLS, parser_name
                ).get_structure_constraint(NAMED)
                self.assertEqual(constraint[0], "structural_tag")
                grammar = Grammar.from_structural_tag(constraint[1])
                self.assertTrue(_is_grammar_accept_string(grammar, CALL))
                # The grammar does not let the model quote these values.
                quoted = CALL.replace("\n7\n", '\n"7"\n')
                self.assertFalse(_is_grammar_accept_string(grammar, quoted))

    def test_non_stream_returns_ref_parameters_with_their_schema_type(self):
        for parser_name in PARSERS:
            with self.subTest(parser=parser_name):
                parser = FunctionCallParser(TOOLS, parser_name, tool_choice=NAMED)
                _, calls = parser.parse_non_stream(CALL)
                self.assertEqual([c.name for c in calls], ["place"])
                self.assertEqual(json.loads(calls[0].parameters), EXPECTED)

    def test_stream_returns_ref_parameters_with_their_schema_type(self):
        for parser_name in PARSERS:
            with self.subTest(parser=parser_name):
                parser = FunctionCallParser(TOOLS, parser_name, tool_choice=NAMED)
                arguments = ""
                for line in CALL.splitlines(keepends=True):
                    _, calls = parser.parse_stream_chunk(line)
                    arguments += "".join(c.parameters or "" for c in calls)
                self.assertEqual(json.loads(arguments), EXPECTED)

    def test_plain_parameters_are_still_converted_correctly(self):
        for parser_name in PARSERS:
            with self.subTest(parser=parser_name):
                parser = FunctionCallParser(PLAIN_TOOLS, parser_name, tool_choice=NAMED)
                _, calls = parser.parse_non_stream(CALL)
                self.assertEqual([c.name for c in calls], ["place"])
                self.assertEqual(json.loads(calls[0].parameters), EXPECTED)


if __name__ == "__main__":
    unittest.main()
