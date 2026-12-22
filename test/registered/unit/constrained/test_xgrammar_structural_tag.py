"""CPU regression tests for JSON Schema validation inside XGrammar structural tags."""

import json
import sys
from types import SimpleNamespace

import pytest
from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def backend():
    vocab = [chr(i) for i in range(128)] + ["<eos>"]
    info = TokenizerInfo(vocab, stop_token_ids=[128])
    tokenizer = SimpleNamespace(init_xgrammar=lambda: (info, [128]))
    backend = XGrammarGrammarBackend(tokenizer, len(vocab))
    yield backend
    backend.executor.shutdown(wait=True)


def _tag(schema):
    return {
        "type": "tag",
        "begin": "<a>",
        "content": {"type": "json_schema", "json_schema": schema},
        "end": "</a>",
    }


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
        {"type": "object", "properties": {"s": {"not": {"const": "banana"}}}},
        {"type": "string", "pattern": "^[a-z]+$", "maxLength": 3},
    ],
)
def test_tag_rejects_the_same_constraints_as_json(backend, schema):
    plain = backend.dispatch_json(json.dumps(schema))
    tagged = backend.dispatch_structural_tag(json.dumps({"format": _tag(schema)}))
    assert isinstance(plain, InvalidGrammarObject)
    assert isinstance(tagged, InvalidGrammarObject)
    assert tagged.error_message == plain.error_message


@pytest.mark.parametrize(
    "wrapper",
    [
        lambda tag: {"type": "optional", "content": tag},
        lambda tag: {"type": "sequence", "elements": [tag]},
        lambda tag: {"type": "triggered_tags", "tags": [tag], "triggers": ["<a>"]},
        lambda tag: {"type": "dispatch", "rules": [["trigger", tag]]},
    ],
)
def test_nested_tag_rejects_ignored_constraint(backend, wrapper):
    schema = {"type": "array", "items": {"type": "integer"}, "uniqueItems": True}
    key = json.dumps({"format": wrapper(_tag(schema))})
    result = backend.dispatch_structural_tag(key)
    assert isinstance(result, InvalidGrammarObject)
    assert "uniqueItems" in result.error_message


def test_legacy_tag_rejects_ignored_constraints(backend):
    schema = {"type": "array", "contains": {"type": "integer"}}
    tag = {
        "structures": [{"begin": "<a>", "schema": schema, "end": "</a>"}],
        "triggers": ["<a>"],
    }
    result = backend.dispatch_structural_tag(json.dumps(tag))
    assert isinstance(result, InvalidGrammarObject)
    assert "contains" in result.error_message


@pytest.mark.parametrize(
    "schema", [None, {"type": "object", "properties": {"not": {"type": "string"}}}]
)
def test_supported_tag_still_compiles(backend, schema):
    result = backend.dispatch_structural_tag(json.dumps({"format": _tag(schema)}))
    assert not isinstance(result, InvalidGrammarObject)
    assert result.try_accept_tokens(list(b'<a>{"not":"ok"}</a>'))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
