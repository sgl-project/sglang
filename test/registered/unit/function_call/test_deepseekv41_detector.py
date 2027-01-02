"""Unit tests for DeepSeekV41Detector (spaced DSML tags) -- no server, no model loading."""

import itertools
import json
import unittest
from typing import get_args

import xgrammar as xgr
from xgrammar.structural_tag import JSONSchemaFormat
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import (
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.function_call.deepseekv41_detector import DeepSeekV41Detector
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.deepseek_recipe_renderer import load_deepseek_recipe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DSML = "｜DSML｜"
EOS = "<｜end▁of▁sentence｜>"


def _tools():
    return [
        function_tool(
            name="get_weather",
            description="Get weather information",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
        function_tool(
            name="lookup",
            description="Look up a value",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "flags": {"type": "array"},
                },
            },
        ),
    ]


def _render_assistant(message, *, thinking):
    """The assistant turn as deepseek-recipe renders it, minus the generation
    header (`<think>` / `</think>`) that ends the prompt before it."""
    recipe = load_deepseek_recipe()
    calls = [
        {**call, "id": f"call_{i}"} for i, call in enumerate(message["tool_calls"])
    ]
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in calls
    ]
    body = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [
            {"role": "user", "content": "question"},
            {**message, "tool_calls": calls},
            *results,
        ],
        "thinking": {"type": "enabled" if thinking else "disabled"},
        # Declared tools keep the turn's reasoning in the rendered history.
        "tools": [tool.model_dump(exclude_none=True) for tool in _tools()],
    }
    converted = recipe.ChatCompletionRequest(body).convert(recipe.ConversionOptions())
    prompt = recipe.DeepseekV41Encoding().render_conversation(converted.conversation)
    turn = prompt.prompt.split("<｜User｜>question<｜Assistant｜>", 1)[1]
    turn = turn[: turn.index(EOS) + len(EOS)]
    return turn.removeprefix("<think>" if thinking else "</think>")


class TestDeepSeekV41ConstrainedDecoding(CustomTestCase):
    """A forced call must open the calls block before the first invoke; the
    per-tool legacy tag started the grammar at the invoke trigger, the model
    closed a block it had not opened, and the parser dropped the call."""

    def setUp(self):
        self.tools = _tools()
        self.detector = DeepSeekV41Detector()

    def test_body_uses_available_xgrammar_style(self):
        """Older XGrammar must keep a compilable, schema-constrained JSON fallback."""
        self.tools[0].function.strict = True
        tag = self.detector.get_structural_tag(self.tools, "required")
        grammar = xgr.Grammar.from_structural_tag(tag)
        native_xml = tag.format.elements[1].tags[0].content.style == "deepseek_v4_1_xml"
        begin = f'\n\n<{DSML} calls>\n<{DSML} invoke name="get_weather">\n'
        end = f"</{DSML} invoke>\n</{DSML} calls>"
        xml = f'<{DSML} parameter name="city" string="true">Paris</{DSML} parameter>\n'
        self.assertEqual(
            _is_grammar_accept_string(grammar, begin + xml + end), native_xml
        )
        self.assertEqual(
            _is_grammar_accept_string(grammar, begin + '{"city":"Paris"}' + end),
            not native_xml,
        )
        self.assertFalse(_is_grammar_accept_string(grammar, begin + end))
        self.assertFalse(_is_grammar_accept_string(grammar, begin + "{}" + end))


@unittest.skipUnless(
    "deepseek_v4_1_xml" in get_args(JSONSchemaFormat.model_fields["style"].annotation),
    "Requires XGrammar's DeepSeek V4.1 XML style",
)
class TestDeepSeekV41ParameterGrammar(CustomTestCase):
    """The encoder emits DSML parameters; a JSON invoke body rejects valid output."""

    def setUp(self):
        self.tools = _tools()
        self.tools[1].function.parameters["properties"]["flags"]["items"] = True
        for tool in self.tools:
            tool.function.strict = True
            tool.function.parameters["additionalProperties"] = False

    @staticmethod
    def _render(arguments, *, thinking=False, count=1, name="get_weather"):
        return _render_assistant(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "reason",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ]
                * count,
            },
            thinking=thinking,
        ).removesuffix(EOS)

    def _grammar(self, choice="required", thinking=False, parallel=True):
        constraint = FunctionCallParser(
            self.tools, "deepseekv41"
        ).get_structure_constraint(
            choice, thinking_mode=thinking, parallel_tool_calls=parallel
        )
        self.assertIsNotNone(constraint)
        self.assertEqual(constraint[0], "structural_tag")
        return xgr.Grammar.from_structural_tag(constraint[1])

    def test_encoder_output_matches_the_grammar(self):
        arguments = {"query": '{"a": 1}', "limit": 2, "flags": [True, None, 1.5]}
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                output = self._render(arguments, thinking=thinking, name="lookup")
                grammar = self._grammar(thinking=thinking)
                self.assertTrue(_is_grammar_accept_string(grammar, output))

    def test_strict_schema_rejects_missing_extra_and_wrong_type(self):
        for choice in (
            "auto",
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            grammar = self._grammar(choice)
            self.assertTrue(
                _is_grammar_accept_string(grammar, self._render({"city": "杭州"}))
            )
            for arguments in ({}, {"city": 42}, {"city": "Paris", "extra": True}):
                with self.subTest(choice=choice, arguments=arguments):
                    self.assertFalse(
                        _is_grammar_accept_string(grammar, self._render(arguments))
                    )
            self.assertFalse(
                _is_grammar_accept_string(
                    grammar,
                    self._render({"city": "Paris"}).replace(
                        'string="true">Paris', 'string="false">42'
                    ),
                )
            )

    def test_parallel_and_named_choice_limit_calls(self):
        for parallel in (False, True):
            grammar = self._grammar(parallel=parallel)
            self.assertTrue(
                _is_grammar_accept_string(grammar, self._render({"city": "Paris"}))
            )
            self.assertEqual(
                _is_grammar_accept_string(
                    grammar, self._render({"city": "Paris"}, count=2)
                ),
                parallel,
            )
        grammar = self._grammar(
            ToolChoice(function=ToolChoiceFuncName(name="get_weather"))
        )
        self.assertFalse(
            _is_grammar_accept_string(grammar, self._render({"city": "Paris"}, count=2))
        )
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, self._render({"query": "Paris"}, name="lookup")
            )
        )

    def test_non_strict_still_uses_native_parameters(self):
        self.tools[0].function.strict = False
        grammar = self._grammar()
        self.assertTrue(
            _is_grammar_accept_string(grammar, self._render({"extra": [True, None, 2]}))
        )
        self.assertFalse(
            _is_grammar_accept_string(
                grammar,
                self._render({"extra": [True, None, 2]}).replace(
                    "[true, null, 2]", "invalid"
                ),
            )
        )

    def _served_grammar(self, parameters):
        """The grammar the backend compiles for one strict tool."""
        tool = function_tool(name="f", parameters=parameters, strict=True)
        _, tag = FunctionCallParser([tool], "deepseekv41").get_structure_constraint(
            "required"
        )
        tag = json.loads(tag if isinstance(tag, str) else tag.model_dump_json())
        XGrammarGrammarBackend._sanitize_structural_format(tag["format"])
        return xgr.Grammar.from_structural_tag(json.dumps(tag))

    def test_optional_parameters_stay_reachable_in_any_order(self):
        values = {"n": 42, "b": True, "s1": "alpha", "s2": "beta"}
        types = {"n": "integer", "b": "boolean", "s1": "string", "s2": "string"}

        def accepts(grammar, keys):
            output = self._render({key: values[key] for key in keys}, name="f")
            return _is_grammar_accept_string(grammar, output)

        for required in ([], ["s1"], ["s1", "s2"]):
            grammar = self._served_grammar(
                {
                    "type": "object",
                    "properties": {key: {"type": types[key]} for key in types},
                    "required": required,
                    "additionalProperties": False,
                }
            )
            for size in range(len(types) + 1):
                for keys in itertools.permutations(types, size):
                    written = [key for key in keys if key in required]
                    with self.subTest(required=required, keys=keys):
                        self.assertEqual(accepts(grammar, keys), written == required)

    def test_optional_object_parameters_are_still_checked(self):
        cfg = {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": False,
        }
        schemas = {
            "object": (cfg, "%s"),
            "array": ({"type": "array", "items": cfg}, "[%s]"),
            "nullable": ({"anyOf": [cfg, {"type": "null"}]}, "%s"),
        }
        for name, (schema, wrap) in schemas.items():
            for required in ([], ["q"]):
                grammar = self._served_grammar(
                    {
                        "type": "object",
                        "properties": {
                            "q": {"type": "string"},
                            "n": {"type": "integer"},
                            "cfg": schema,
                        },
                        "required": required,
                        "additionalProperties": False,
                    }
                )
                for value, valid in (
                    ('{"a": 1}', True),
                    ('{"a": 1, "b": 2}', True),
                    ('{"b": 2}', False),
                    ('{"a": 1, "a": 2}', False),
                ):
                    for keys in itertools.permutations(("q", "n", "cfg")):
                        with self.subTest(name=name, required=required, keys=keys):
                            values = {"q": "x", "n": 1, "cfg": 0}
                            output = self._render(
                                {k: values[k] for k in keys}, name="f"
                            )
                            output = output.replace(">0<", f">{wrap % value}<")
                            self.assertEqual(
                                _is_grammar_accept_string(grammar, output), valid
                            )

    def test_call_without_parameters(self):
        """The rendered call has a blank line where the parameters would be."""
        output = self._render({}, name="f")
        item = {"type": "object", "properties": {"a": {"type": "integer"}}}
        for schema in ({"type": "integer"}, item):
            for required in ([], ["x"]):
                with self.subTest(schema=schema, required=required):
                    grammar = self._served_grammar(
                        {
                            "type": "object",
                            "properties": {"x": schema, "y": schema},
                            "required": required,
                        }
                    )
                    self.assertEqual(
                        _is_grammar_accept_string(grammar, output), not required
                    )

    def test_split_object_keeps_references_and_rejects_repeated_required(self):
        grammar = self._served_grammar(
            {
                "type": "object",
                "properties": {
                    "child": {"$ref": "#/properties/node"},
                    "node": {"$ref": "#/$defs/Node"},
                },
                "required": ["node"],
                "additionalProperties": False,
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                        "additionalProperties": False,
                    }
                },
            }
        )
        good = self._render({"node": {"id": 1}, "child": {"id": 2}}, name="f")
        self.assertTrue(_is_grammar_accept_string(grammar, good))
        bad = self._render({"node": {"id": 1}, "child": {"id": "x"}}, name="f")
        self.assertFalse(_is_grammar_accept_string(grammar, bad))
        self.assertFalse(
            _is_grammar_accept_string(grammar, good.replace('"child"', '"node"'))
        )

    def test_dsv41_root_ref_structural_tag_accepts_json_nested_child(self):
        schema = {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "child": {
                    "anyOf": [
                        {"$ref": "#"},
                        {"type": "null"},
                    ]
                },
            },
            "required": ["label", "child"],
            "additionalProperties": False,
        }
        tree_tool = function_tool(
            name="create_tree",
            description="Create a recursive tree node",
            parameters=schema,
            strict=True,
        )
        begin = f'\n\n<{DSML} calls>\n<{DSML} invoke name="create_tree">\n'
        end = f"</{DSML} invoke>\n</{DSML} calls>"
        nested_child_output = (
            begin
            + f'<{DSML} parameter name="label" string="true">root</{DSML} parameter>\n'
            + f'<{DSML} parameter name="child" string="false">'
            + '{"label":"leaf","child":null}'
            + f"</{DSML} parameter>\n"
            + end
        )
        deep_nested_output = (
            begin
            + f'<{DSML} parameter name="label" string="true">root</{DSML} parameter>\n'
            + f'<{DSML} parameter name="child" string="false">'
            + '{"label":"mid","child":{"label":"leaf","child":null}}'
            + f"</{DSML} parameter>\n"
            + end
        )
        null_child_output = (
            begin
            + f'<{DSML} parameter name="label" string="true">root</{DSML} parameter>\n'
            + f'<{DSML} parameter name="child" string="false">null</{DSML} parameter>\n'
            + end
        )
        xml_child_output = (
            begin
            + f'<{DSML} parameter name="label" string="true">root</{DSML} parameter>\n'
            + f'<{DSML} parameter name="child" string="false">'
            + f'<{DSML} parameter name="label" string="true">leaf</{DSML} parameter>'
            + f'<{DSML} parameter name="child" string="false">null</{DSML} parameter>'
            + f"</{DSML} parameter>\n"
            + end
        )
        extra_key_child_output = (
            begin
            + f'<{DSML} parameter name="label" string="true">root</{DSML} parameter>\n'
            + f'<{DSML} parameter name="child" string="false">'
            + '{"label":"leaf","child":null,"extra":1}'
            + f"</{DSML} parameter>\n"
            + end
        )

        for choice in (
            ToolChoice(function=ToolChoiceFuncName(name="create_tree")),
            "required",
            "auto",
        ):
            with self.subTest(choice=choice):
                constraint = FunctionCallParser(
                    [tree_tool], "deepseekv41"
                ).get_structure_constraint(choice)
                self.assertIsNotNone(constraint)
                self.assertEqual(constraint[0], "structural_tag")
                grammar = xgr.Grammar.from_structural_tag(constraint[1])
                self.assertTrue(_is_grammar_accept_string(grammar, nested_child_output))
                self.assertTrue(_is_grammar_accept_string(grammar, deep_nested_output))
                self.assertTrue(_is_grammar_accept_string(grammar, null_child_output))
                self.assertFalse(_is_grammar_accept_string(grammar, xml_child_output))
                self.assertFalse(
                    _is_grammar_accept_string(grammar, extra_key_child_output)
                )

        # Input tool schema must not be mutated in place.
        self.assertNotIn("$defs", schema)
        self.assertEqual(schema["properties"]["child"]["anyOf"][0], {"$ref": "#"})

        detector = DeepSeekV41Detector()
        parsed_nested = detector.detect_and_parse(nested_child_output, [tree_tool])
        self.assertEqual(len(parsed_nested.calls), 1)
        self.assertEqual(parsed_nested.calls[0].name, "create_tree")
        self.assertEqual(
            json.loads(parsed_nested.calls[0].parameters),
            {"label": "root", "child": {"label": "leaf", "child": None}},
        )

        parsed_null = detector.detect_and_parse(null_child_output, [tree_tool])
        self.assertEqual(len(parsed_null.calls), 1)
        self.assertEqual(
            json.loads(parsed_null.calls[0].parameters),
            {"label": "root", "child": None},
        )

    def test_dsv41_indirect_defs_root_ref_and_collision(self):
        schema = {
            "type": "object",
            "$defs": {
                "root_ref_0": {"type": "integer"},
                "Wrap": {
                    "type": "object",
                    "properties": {"node": {"$ref": "#"}},
                    "required": ["node"],
                    "additionalProperties": False,
                },
            },
            "properties": {
                "count": {"$ref": "#/$defs/root_ref_0"},
                "wrap": {
                    "anyOf": [
                        {"$ref": "#/$defs/Wrap"},
                        {"type": "null"},
                    ]
                },
            },
            "required": ["count", "wrap"],
            "additionalProperties": False,
        }
        tool = function_tool(
            name="wrap_tree",
            description="Wrap a recursive node",
            parameters=schema,
            strict=True,
        )
        constraint = FunctionCallParser([tool], "deepseekv41").get_structure_constraint(
            ToolChoice(function=ToolChoiceFuncName(name="wrap_tree"))
        )
        self.assertIsNotNone(constraint)
        tag = constraint[1]
        compiled_schema = tag.format.elements[1].content.json_schema
        self.assertEqual(compiled_schema["$defs"]["root_ref_0"], {"type": "integer"})
        self.assertIn("root_ref_1", compiled_schema["$defs"])
        self.assertNotIn("$defs", compiled_schema["$defs"]["root_ref_1"])
        self.assertEqual(
            compiled_schema["$defs"]["Wrap"]["properties"]["node"],
            {"$ref": "#/$defs/root_ref_1"},
        )
        grammar = xgr.Grammar.from_structural_tag(tag)

        begin = f'\n\n<{DSML} calls>\n<{DSML} invoke name="wrap_tree">\n'
        end = f"</{DSML} invoke>\n</{DSML} calls>"
        valid_output = (
            begin
            + f'<{DSML} parameter name="count" string="false">1</{DSML} parameter>\n'
            + f'<{DSML} parameter name="wrap" string="false">'
            + '{"node":{"count":2,"wrap":null}}'
            + f"</{DSML} parameter>\n"
            + end
        )
        invalid_output = (
            begin
            + f'<{DSML} parameter name="count" string="false">1</{DSML} parameter>\n'
            + f'<{DSML} parameter name="wrap" string="false">'
            + '{"node":{"count":"not-an-int","wrap":null}}'
            + f"</{DSML} parameter>\n"
            + end
        )
        self.assertTrue(_is_grammar_accept_string(grammar, valid_output))
        self.assertFalse(_is_grammar_accept_string(grammar, invalid_output))

        parsed = DeepSeekV41Detector().detect_and_parse(valid_output, [tool])
        self.assertEqual(len(parsed.calls), 1)
        self.assertEqual(
            json.loads(parsed.calls[0].parameters),
            {"count": 1, "wrap": {"node": {"count": 2, "wrap": None}}},
        )


class TestDeepSeekV41StringArgumentRoundTrip(CustomTestCase):
    """V4.1 string arguments retain whitespace through a DSML round trip."""

    def setUp(self):
        self.tools = _tools()
        self.query = "  def f():\n\treturn 1\n"
        self.output = _render_assistant(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": json.dumps({"query": self.query, "limit": 2}),
                        },
                    }
                ],
            },
            thinking=False,
        ).removesuffix(EOS)

    def test_non_streaming_keeps_whitespace(self):
        calls = DeepSeekV41Detector().detect_and_parse(self.output, self.tools).calls
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            json.loads(calls[0].parameters), {"query": self.query, "limit": 2}
        )

    def test_streaming_keeps_whitespace(self):
        detector = DeepSeekV41Detector()
        arguments = ""
        for char in self.output:
            for call in detector.parse_streaming_increment(char, self.tools).calls:
                arguments += call.parameters or ""
        self.assertEqual(json.loads(arguments), {"query": self.query, "limit": 2})


if __name__ == "__main__":
    import unittest

    unittest.main()
