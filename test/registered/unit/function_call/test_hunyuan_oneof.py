import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.srt.function_call.utils import resolve_schema_properties
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHunyuanOneOf(unittest.TestCase):
    def test_discriminator_in_either_position(self):
        branches = [
            {
                "type": "object",
                "properties": {"kind": {"const": kind}, "payload": {"type": typ}},
                "required": ["kind", "payload"],
            }
            for kind, typ in [("acme", "object"), ("other", "string")]
        ]
        tools = [Tool(function=Function(name="acme", parameters={"oneOf": branches}))]
        plain = json.dumps({"value": "hello"})
        escaped = json.dumps(plain)[1:-1]
        path = json.dumps({"path": r"C:\Users\test", "text": 'say "hello"'})
        invalid = r"{\"value\": missing}"
        for kind, raw, expected in [
            ("other", plain, plain),
            ("other", escaped, plain),
            ("other", path, path),
            ("other", json.dumps(path)[1:-1], path),
            ("other", invalid, invalid),
            ("other", r"C:\Users\test", r"C:\Users\test"),
            ("acme", plain, {"value": "hello"}),
        ]:
            for reverse in (False, True):
                with self.subTest(kind=kind, raw=raw, reverse=reverse):
                    fields = [("kind", kind), ("payload", raw)]
                    if reverse:
                        fields.reverse()
                    body = "".join(
                        f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
                        for key, value in fields
                    )
                    text = (
                        f"<tool_calls><tool_call>acme<tool_sep>{body}"
                        "</tool_call></tool_calls>"
                    )
                    target = {"kind": kind, "payload": expected}
                    call = HunyuanDetector().detect_and_parse(text, tools).calls[0]
                    self.assertEqual(json.loads(call.parameters), target)
                    detector = HunyuanDetector()
                    chunks = [
                        item.parameters
                        for char in text
                        for item in detector.parse_streaming_increment(
                            char, tools
                        ).calls
                    ]
                    self.assertEqual(json.loads("".join(chunks)), target)

    def test_enum_and_ambiguous_branches(self):
        branches = [
            {"properties": {"kind": {"enum": [tag]}, "value": {"type": typ}}}
            for tag, typ in [("count", "integer"), ("text", "string")]
        ]
        for order in (branches, branches[::-1]):
            schema = {"oneOf": order, "properties": {"id": {"type": "integer"}}}
            props = resolve_schema_properties(schema, {"kind": "text", "value": "7"})
            self.assertEqual(props["value"], {"type": "string"})
            self.assertEqual(props["id"], {"type": "integer"})
            self.assertEqual(resolve_schema_properties(schema, {})["value"], {})

    def test_plain_string_streams_before_call_closes(self):
        schema = {"type": "object", "properties": {"text": {"type": "string"}}}
        tools = [Tool(function=Function(name="echo", parameters=schema))]
        detector = HunyuanDetector()
        prefix = "<tool_calls><tool_call>echo<tool_sep><arg_key>text</arg_key><arg_value>hello"
        chunks = [
            item.parameters
            for char in prefix
            for item in detector.parse_streaming_increment(char, tools).calls
        ]
        self.assertIn("hello", "".join(chunks))


if __name__ == "__main__":
    unittest.main()
