"""Unit tests for backend-specific JSON Schema prevalidation."""

import unittest
from unittest.mock import MagicMock

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    validate_outlines_json_schema,
    validate_xgrammar_json_schema,
)
from sglang.srt.constrained.outlines_backend import OutlinesGrammarBackend
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2, "base-a-test-cpu")


class TestXGrammarJSONSchemaValidation(unittest.TestCase):
    def test_accepts_supported_schema(self):
        validate_xgrammar_json_schema(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "created": {"type": "string", "format": "date-time"},
                    "score": {"type": "number", "minimum": 0},
                },
                "required": ["name"],
                "additionalProperties": False,
            }
        )

    def test_rejects_every_silently_ignored_keyword(self):
        for keyword in (
            "contains",
            "dependentRequired",
            "dependentSchemas",
            "else",
            "if",
            "maxContains",
            "minContains",
            "multipleOf",
            "not",
            "then",
            "uniqueItems",
        ):
            with self.subTest(keyword=keyword):
                with self.assertRaisesRegex(
                    UnsupportedJSONSchemaFeature, rf"keyword\(s\) {keyword}"
                ):
                    validate_xgrammar_json_schema({keyword: {}})

    def test_rejects_unknown_format(self):
        with self.assertRaisesRegex(
            UnsupportedJSONSchemaFeature, "format 'regex' is not implemented"
        ):
            validate_xgrammar_json_schema({"type": "string", "format": "regex"})

    def test_accepts_non_string_format(self):
        validate_xgrammar_json_schema({"type": "integer", "format": "int64"})
        validate_xgrammar_json_schema({"type": "number", "format": "double"})
        validate_xgrammar_json_schema({"type": ["integer", "null"], "format": "int64"})

    def test_checks_format_when_schema_can_describe_string(self):
        for schema in (
            {"format": "markdown"},
            {"type": ["string", "null"], "format": "markdown"},
        ):
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(
                    UnsupportedJSONSchemaFeature,
                    "format 'markdown' is not implemented",
                ):
                    validate_xgrammar_json_schema(schema)

    def test_rejects_lossy_string_constraint_combinations(self):
        cases = (
            {"type": "string", "pattern": "^[a-z]+$", "minLength": 2},
            {"type": "string", "format": "uuid", "maxLength": 36},
            {"type": "string", "format": "uuid", "pattern": "^a"},
        )
        for schema in cases:
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(
                    UnsupportedJSONSchemaFeature, "cannot be enforced together"
                ):
                    validate_xgrammar_json_schema(schema)

    def test_checks_nested_schema_without_walking_instance_data(self):
        schema = {
            "type": "object",
            "properties": {
                "nested": {"type": "array", "items": {"multipleOf": 2}},
            },
            "const": {"multipleOf": 2},
            "default": {"multipleOf": 2},
            "enum": [{"multipleOf": 2}],
            "examples": [{"multipleOf": 2}],
        }
        with self.assertRaisesRegex(
            UnsupportedJSONSchemaFeature, "#/properties/nested/items"
        ):
            validate_xgrammar_json_schema(schema)

        validate_xgrammar_json_schema(
            {
                "const": {"multipleOf": 2},
                "default": {"multipleOf": 2},
                "enum": [{"multipleOf": 2}],
                "examples": [{"multipleOf": 2}],
            }
        )

    def test_accepts_single_branch_all_of(self):
        validate_xgrammar_json_schema(
            {
                "$defs": {
                    "Item": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                    }
                },
                "allOf": [
                    {
                        "type": "object",
                        "properties": {
                            "item": {"allOf": [{"$ref": "#/$defs/Item"}]},
                            "tags": {
                                "type": "array",
                                "items": {"allOf": [{"type": "string"}]},
                            },
                        },
                        "required": ["item"],
                    }
                ],
            }
        )
        # Leave malformed non-array allOf to XGrammar's native schema parser.
        for malformed in ("not-an-array", None, {}, 1):
            validate_xgrammar_json_schema({"allOf": malformed})
        with self.assertRaisesRegex(
            UnsupportedJSONSchemaFeature,
            r"JSON Schema at #/allOf/0 is not supported by xgrammar: "
            r"keyword\(s\) multipleOf would be ignored",
        ):
            validate_xgrammar_json_schema(
                {"allOf": [{"type": "integer", "multipleOf": 2}]}
            )

    def test_rejects_non_singleton_all_of(self):
        """Empty and multi-branch allOf must be rejected instead of unconstrained."""
        cases = (
            (
                {
                    "allOf": [
                        {"type": "integer", "minimum": 5},
                        {"type": "integer", "maximum": 10},
                    ]
                },
                r"JSON Schema at # is not supported by xgrammar: allOf with 2 branches",
            ),
            (
                {
                    "allOf": [
                        {"type": "object", "properties": {"a": {"type": "integer"}}},
                        {"type": "object", "properties": {"b": {"type": "string"}}},
                        {"required": ["a", "b"]},
                    ]
                },
                r"JSON Schema at # is not supported by xgrammar: allOf with 3 branches",
            ),
            (
                {"allOf": []},
                r"JSON Schema at # is not supported by xgrammar: allOf with 0 branches",
            ),
            (
                {
                    "$defs": {
                        "Base": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"],
                        },
                        "Person": {
                            "allOf": [
                                {"$ref": "#/$defs/Base"},
                                {
                                    "type": "object",
                                    "properties": {"age": {"type": "integer"}},
                                    "required": ["age"],
                                },
                            ]
                        },
                    },
                    "$ref": "#/$defs/Person",
                },
                r"JSON Schema at #/\$defs/Person is not supported by xgrammar: "
                r"allOf with 2 branches",
            ),
            (
                {
                    "type": "object",
                    "properties": {
                        "values": {
                            "type": "array",
                            "items": {"allOf": [{"type": "integer"}, {"minimum": 0}]},
                        }
                    },
                },
                r"JSON Schema at #/properties/values/items is not supported by "
                r"xgrammar: allOf with 2 branches",
            ),
            (
                {
                    "allOf": [
                        {
                            "allOf": [
                                {"type": "string", "minLength": 1},
                                {"type": "string", "maxLength": 4},
                            ]
                        }
                    ]
                },
                r"JSON Schema at #/allOf/0 is not supported by xgrammar: "
                r"allOf with 2 branches",
            ),
            (
                {
                    "properties": {
                        "a/b~c": {"allOf": [{"type": "integer"}, {"maximum": 10}]}
                    }
                },
                r"JSON Schema at #/properties/a~1b~0c is not supported by xgrammar: "
                r"allOf with 2 branches",
            ),
        )
        for schema, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(UnsupportedJSONSchemaFeature, pattern):
                    validate_xgrammar_json_schema(schema)

        validate_xgrammar_json_schema(
            {
                "const": {"allOf": []},
                "default": {"allOf": [{"type": "integer"}, {"minimum": 1}]},
                "enum": [{"allOf": []}],
                "examples": [{"allOf": [{"type": "string"}, {"minLength": 1}]}],
            }
        )


class TestOutlinesJSONSchemaValidation(unittest.TestCase):
    def test_accepts_supported_schema(self):
        validate_outlines_json_schema(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "pattern": "^[a-z]+$"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            }
        )

    def test_rejects_constraints_outlines_silently_weakens(self):
        cases = (
            {"type": "number", "minimum": 0},
            {"type": "array", "uniqueItems": True},
            {"type": "object", "patternProperties": {"^x": {}}},
            {"allOf": [{"type": "string"}, {"minLength": 2}]},
            {"oneOf": [{"type": "number"}, {"minimum": 0}]},
        )
        for schema in cases:
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(
                    UnsupportedJSONSchemaFeature, "not supported by outlines"
                ):
                    validate_outlines_json_schema(schema)

    def test_rejects_constraints_shadowed_by_outlines_dispatch_order(self):
        cases = (
            {
                "type": "string",
                "pattern": "^[a-z]+$",
                "minLength": 2,
            },
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "additionalProperties": True,
            },
            {
                "type": "array",
                "prefixItems": [{"type": "string"}],
                "minItems": 2,
            },
            {"type": "object", "required": ["name"]},
        )
        for schema in cases:
            with self.subTest(schema=schema):
                with self.assertRaises(UnsupportedJSONSchemaFeature):
                    validate_outlines_json_schema(schema)

    def test_accepts_non_string_format_and_string_keywords(self):
        validate_outlines_json_schema(
            {
                "type": "integer",
                "format": "int64",
                "pattern": "ignored-for-integers",
                "minLength": 1,
            }
        )

    def test_escapes_nested_json_pointer(self):
        with self.assertRaisesRegex(
            UnsupportedJSONSchemaFeature, r"#/properties/a~1b~0c"
        ):
            validate_outlines_json_schema(
                {"properties": {"a/b~c": {"type": "integer", "multipleOf": 2}}}
            )


class TestBackendJSONSchemaPrevalidation(unittest.TestCase):
    def test_xgrammar_rejects_before_compilation(self):
        backend = object.__new__(XGrammarGrammarBackend)
        backend.grammar_compiler = MagicMock()

        for schema in (
            '{"type":"string","pattern":"^[a-z]+$","minLength":2}',
            '{"allOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":10}]}',
            '{"allOf":[]}',
        ):
            with self.subTest(schema=schema):
                backend.grammar_compiler.reset_mock()
                result = backend.dispatch_json(schema)
                self.assertIsInstance(result, InvalidGrammarObject)
                backend.grammar_compiler.compile_json_schema.assert_not_called()

    def test_outlines_rejects_before_regex_compilation(self):
        backend = object.__new__(OutlinesGrammarBackend)
        backend._compile_regex = MagicMock()

        result = backend.dispatch_json('{"type":"number","minimum":0}')

        self.assertIsInstance(result, InvalidGrammarObject)
        backend._compile_regex.assert_not_called()


if __name__ == "__main__":
    unittest.main()
