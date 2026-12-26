"""Unit tests for MiMoDetector — no server, no model loading."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.mimo_detector import MiMoDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tool(name: str, properties: dict) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description="test tool",
            parameters={"type": "object", "properties": properties},
        ),
    )


def _stream_parse(body: str, tools: list[Tool], chunk_size: int):
    detector = MiMoDetector()
    chunks = [
        "<tool_call>",
        *(body[i : i + chunk_size] for i in range(0, len(body), chunk_size)),
        "</tool_call>",
    ]
    name = None
    args_parts = []
    for chunk in chunks:
        res = detector.parse_streaming_increment(chunk, tools)
        for call in res.calls:
            if call.name:
                name = call.name
            if call.parameters:
                args_parts.append(call.parameters)
    return name, json.loads("".join(args_parts))


class TestMiMoDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            _tool(
                "fetch_and_save",
                {
                    "url": {"type": "string"},
                    "html_body": {"type": "string"},
                    "unicode_text": {"type": "string"},
                    "empty_str": {"type": "string"},
                    "nested": {"type": "object"},
                    "items": {"type": "array"},
                    "retries": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "verify": {"type": "boolean"},
                    "tag": {"type": "string"},
                },
            )
        ]

    def test_preserves_literal_ampersands_entities_and_types_non_streaming(self):
        url = "https://example.com/api?user=7&region=us&section=2&copy=1"
        html_body = "<p>Tom &amp; Jerry &lt;3</p>"
        unicode_text = "नमस्ते &amp; 日本語 &copy;"
        raw = (
            "<tool_call>\n"
            "<function=fetch_and_save>\n"
            f"<parameter=url>{url}</parameter>\n"
            f"<parameter=html_body>{html_body}</parameter>\n"
            f"<parameter=unicode_text>{unicode_text}</parameter>\n"
            "<parameter=empty_str></parameter>\n"
            '<parameter=nested>{"q": "a&region=1", "html": "&lt;div&gt;"}</parameter>\n'
            '<parameter=items>["&copy", "&reg"]</parameter>\n'
            "<parameter=retries>3</parameter>\n"
            "<parameter=ratio>2.5</parameter>\n"
            "<parameter=verify>true</parameter>\n"
            "<parameter=tag>null</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )

        res = MiMoDetector().detect_and_parse(raw, self.tools)
        self.assertEqual(len(res.calls), 1)
        self.assertEqual(res.calls[0].name, "fetch_and_save")
        self.assertEqual(
            json.loads(res.calls[0].parameters),
            {
                "url": url,
                "html_body": html_body,
                "unicode_text": unicode_text,
                "empty_str": "",
                "nested": {"q": "a&region=1", "html": "&lt;div&gt;"},
                "items": ["&copy", "&reg"],
                "retries": 3,
                "ratio": 2.5,
                "verify": True,
                "tag": None,
            },
        )

    def test_preserves_literal_ampersands_and_entities_streaming(self):
        url = "https://example.com/api?user=7&region=us&section=2&copy=1"
        html_body = "<p>Tom &amp; Jerry &lt;3</p>"
        body = (
            "\n<function=fetch_and_save>\n"
            f"<parameter=url>{url}</parameter>\n"
            f"<parameter=html_body>{html_body}</parameter>\n"
            "</function>\n"
        )
        for chunk_size in (1, 7, 32):
            with self.subTest(chunk_size=chunk_size):
                name, parsed = _stream_parse(body, self.tools, chunk_size)
                self.assertEqual(name, "fetch_and_save")
                self.assertEqual(parsed, {"url": url, "html_body": html_body})


if __name__ == "__main__":
    unittest.main()
