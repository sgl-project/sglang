"""Unit tests for XGrammar XML unquoted string minLength/maxLength sanitization."""

from __future__ import annotations

import copy
import json
import unittest

try:
    from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo, VocabType

    _HAS_REAL_XGRAMMAR = getattr(VocabType, "__module__", "").startswith("xgrammar")
except Exception:
    GrammarCompiler = None
    GrammarMatcher = None
    TokenizerInfo = None
    VocabType = None
    _HAS_REAL_XGRAMMAR = False

from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestXGrammarXmlStringLengthSanitize(CustomTestCase):
    def test_sanitize_deepseek_v41_xml_strips_top_level_but_preserves_nested_and_defs(
        self,
    ) -> None:
        structural_format = {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "\n\n<"},
                {"type": "token", "token": 128825},
                {"type": "const_string", "value": " calls>\n"},
                {
                    "type": "json_schema",
                    "style": "deepseek_v4_1_xml",
                    "any_order": False,
                    "json_schema": {
                        "$defs": {
                            "SharedBounded": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 80,
                            }
                        },
                        "type": "object",
                        "properties": {
                            "summary": {
                                "type": "string",
                                "minLength": 5,
                                "maxLength": 160,
                            },
                            "union_str": {
                                "type": ["string", "null"],
                                "maxLength": 90,
                            },
                            "nullable_note": {
                                "anyOf": [
                                    {"type": "string", "maxLength": 120},
                                    {"type": "null"},
                                ]
                            },
                            "shared_top": {
                                "$ref": "#/$defs/SharedBounded",
                                "description": "override-desc",
                            },
                            "val_ref": {"oneOf": [{"$ref": "#/$defs/SharedBounded"}]},
                            "code_pattern": {
                                "type": "string",
                                "pattern": "^[A-Z0-9_]+$",
                                "maxLength": 32,
                            },
                            "non_dict": "ignored",
                            "items": {
                                "type": "array",
                                "maxItems": 4,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "reason": {
                                            "type": "string",
                                            "maxLength": 60,
                                        },
                                        "shared_nested": {
                                            "$ref": "#/$defs/SharedBounded"
                                        },
                                    },
                                    "required": ["reason", "shared_nested"],
                                },
                            },
                        },
                        "anyOf": [
                            {
                                "properties": {
                                    "branch_str": {
                                        "type": "string",
                                        "maxLength": 50,
                                    }
                                }
                            }
                        ],
                        "required": ["summary", "items"],
                    },
                },
            ],
        }

        XGrammarGrammarBackend._sanitize_structural_format(structural_format)
        schema = structural_format["elements"][3]["json_schema"]
        props = schema["properties"]

        self.assertNotIn("minLength", props["summary"])
        self.assertNotIn("maxLength", props["summary"])
        self.assertNotIn("maxLength", props["union_str"])
        self.assertNotIn("maxLength", props["nullable_note"]["anyOf"][0])
        self.assertNotIn("minLength", props["shared_top"])
        self.assertNotIn("maxLength", props["shared_top"])
        self.assertEqual(props["shared_top"]["description"], "override-desc")
        self.assertNotIn("maxLength", props["val_ref"]["oneOf"][0])
        self.assertNotIn("maxLength", schema["anyOf"][0]["properties"]["branch_str"])
        # Explicit regex pattern keeps its schema untouched.
        self.assertEqual(props["code_pattern"].get("maxLength"), 32)
        # Nested JSON properties and shared $defs remain intact.
        self.assertEqual(
            props["items"]["items"]["properties"]["reason"].get("maxLength"), 60
        )
        self.assertEqual(schema["$defs"]["SharedBounded"].get("minLength"), 1)
        self.assertEqual(schema["$defs"]["SharedBounded"].get("maxLength"), 80)

    def test_sanitize_preserves_json_style_and_handles_qwen_minimax_and_cyclic_refs(
        self,
    ) -> None:
        json_fmt = {
            "type": "json_schema",
            "style": "json",
            "json_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string", "maxLength": 160}},
                "required": ["summary"],
            },
        }
        json_copy = copy.deepcopy(json_fmt)
        XGrammarGrammarBackend._sanitize_structural_format(json_copy)
        self.assertEqual(
            json_copy["json_schema"]["properties"]["summary"].get("maxLength"), 160
        )

        qwen_param = {
            "type": "qwen_xml_parameter",
            "json_schema": {"type": "string", "minLength": 2, "maxLength": 64},
        }
        XGrammarGrammarBackend._sanitize_structural_format(qwen_param)
        self.assertNotIn("minLength", qwen_param["json_schema"])
        self.assertNotIn("maxLength", qwen_param["json_schema"])

        minimax_fmt = {
            "type": "json_schema",
            "style": "minimax_m3_xml",
            "json_schema": {
                "$defs": {"Loop": {"$ref": "#/$defs/Loop"}},
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"leaf": {"type": "string", "maxLength": 140}},
                    },
                    "loop": {"$ref": "#/$defs/Loop"},
                    "unknown_ref": {"$ref": "https://example.com/external.json"},
                },
            },
        }
        XGrammarGrammarBackend._sanitize_structural_format(minimax_fmt)
        self.assertNotIn(
            "maxLength",
            minimax_fmt["json_schema"]["properties"]["nested"]["properties"]["leaf"],
        )

    @unittest.skipUnless(_HAS_REAL_XGRAMMAR, "xgrammar not installed")
    def test_xgrammar_deepseek_v41_xml_bridged_close_tag_does_not_dead_end(
        self,
    ) -> None:
        vocab = [
            "<eos>",  # 0
            "\n\n",  # 1
            "<",  # 2
            "｜DSML｜",  # 3
            " calls",  # 4
            ">\n",  # 5
            ">",  # 6
            "</",  # 7
            " invoke",  # 8
            ' invoke name="review_knowledge">\n',  # 9
            ' parameter name="summary" string="true">',  # 10
            " parameter",  # 11
            "a",  # 12
            "。</",  # 13  <-- bridged BPE token crossing string end + "</"
        ]
        dsml_id = 3
        eos_id = 0
        info = TokenizerInfo(
            vocab,
            VocabType.RAW,
            vocab_size=len(vocab),
            stop_token_ids=[eos_id],
        )
        compiler = GrammarCompiler(tokenizer_info=info, cache_enabled=False)

        raw_tag = {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "\n\n<"},
                    {"type": "token", "token": dsml_id},
                    {"type": "const_string", "value": " calls>\n"},
                    {"type": "const_string", "value": "<"},
                    {"type": "token", "token": dsml_id},
                    {
                        "type": "const_string",
                        "value": ' invoke name="review_knowledge">\n',
                    },
                    {
                        "type": "json_schema",
                        "style": "deepseek_v4_1_xml",
                        "any_order": False,
                        "json_schema": {
                            "type": "object",
                            "properties": {
                                "summary": {"type": "string", "maxLength": 160}
                            },
                            "required": ["summary"],
                        },
                    },
                    {"type": "const_string", "value": "</"},
                    {"type": "token", "token": dsml_id},
                    {"type": "const_string", "value": " invoke>\n"},
                    {"type": "const_string", "value": "</"},
                    {"type": "token", "token": dsml_id},
                    {"type": "const_string", "value": " calls>"},
                ],
            },
        }

        prefix_129_and_invoke_close = (
            [1, 2, dsml_id, 4, 5, 2, dsml_id, 9, 2, dsml_id, 10]
            + [12] * 128
            + [13, dsml_id, 11, 5, 7, dsml_id, 8, 5]
        )

        # Without sanitization, XGrammar dead-ends into an all-zero bitmask.
        unsanitized_ctx = compiler.compile_structural_tag(json.dumps(raw_tag))
        unsanitized_matcher = GrammarMatcher(unsanitized_ctx)
        for tok_id in prefix_129_and_invoke_close:
            self.assertTrue(unsanitized_matcher.accept_token(tok_id))
        unsanitized_mask = XGrammarGrammarBackend.allocate_vocab_mask(
            len(vocab), 1, "cpu"
        )
        unsanitized_matcher.fill_next_token_bitmask(unsanitized_mask, 0)
        allowed_unsanitized = [
            v
            for v in range(len(vocab))
            if (int(unsanitized_mask[0, v >> 5]) & (1 << (v & 31))) != 0
        ]
        self.assertEqual(allowed_unsanitized, [])

        # With sanitization, XGrammar compiles via TagDispatch, allows "</", and terminates.
        sanitized_tag = copy.deepcopy(raw_tag)
        XGrammarGrammarBackend._sanitize_structural_format(sanitized_tag["format"])
        sanitized_ctx = compiler.compile_structural_tag(json.dumps(sanitized_tag))
        self.assertIn("TagDispatch", str(sanitized_ctx.grammar))
        grammar = XGrammarGrammar(
            GrammarMatcher(sanitized_ctx),
            len(vocab),
            sanitized_ctx,
            None,
            json.dumps(sanitized_tag),
        )
        for tok_id in prefix_129_and_invoke_close:
            grammar.accept_token(tok_id)
        sanitized_mask = grammar.allocate_vocab_mask(len(vocab), 1, "cpu")
        grammar.fill_vocab_mask(sanitized_mask, 0)
        allowed_sanitized = [
            v
            for v in range(len(vocab))
            if (int(sanitized_mask[0, v >> 5]) & (1 << (v & 31))) != 0
        ]
        self.assertIn(7, allowed_sanitized)
        for tok_id in [7, dsml_id, 4, 6, eos_id]:
            grammar.accept_token(tok_id)
        self.assertTrue(grammar.is_terminated())


if __name__ == "__main__":
    unittest.main()
