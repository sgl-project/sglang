"""trim_schema must pass boolean JSON Schemas through unchanged.

A boolean property schema (``{"properties": {"url": false}}``) is valid
JSON Schema; indexing it like a dict raised TypeError and crashed MCP
tool-server startup. Boolean anyOf branches likewise survive.
"""

import unittest

from sglang.srt.entrypoints.openai.tool_server import trim_schema
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTrimSchemaBoolean(CustomTestCase):
    def test_boolean_schemas_pass_through(self):
        self.assertIs(trim_schema(False), False)
        self.assertIs(trim_schema(True), True)

    def test_boolean_property_schema(self):
        schema = {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}, "url": False},
        }
        trimmed = trim_schema(schema)
        self.assertIs(trimmed["properties"]["url"], False)
        self.assertEqual(trimmed["properties"]["query"], {"type": "string"})

    def test_boolean_anyof_branch(self):
        schema = {"anyOf": [{"type": "string"}, False, {"type": "null"}]}
        trimmed = trim_schema(schema)
        self.assertEqual(trimmed["anyOf"], [{"type": "string"}, False])


if __name__ == "__main__":
    unittest.main()
