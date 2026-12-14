# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo chat prompt encoder: the per-message token cache gives the ids of an
uncached encode, is bounded by total cached tokens, skips short texts and can be
disabled (SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS)."""

import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import pytest
import sentencepiece as spm

from sglang.srt.entrypoints.openai import serving_ergo
from sglang.srt.environ import envs
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PROTOCOL_PIECES = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
_CORPUS = [
    "System User Assistant CodeExecutor the quick brown fox",
    'call {"name":"get_weather","arguments":{"city":"Paris"}} now',
    "The tool definition is: ```json [ ] ``` sunny 21C",
    "You are Ergo, a model built by Amazon. helpful assistant agent",
]


@pytest.fixture(scope="module")
def tokenizer():
    with tempfile.TemporaryDirectory() as model_dir:
        prefix = Path(model_dir) / "tokenizer"
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(_CORPUS * 20),
            model_prefix=str(prefix),
            vocab_size=400,
            model_type="bpe",
            byte_fallback=True,
            add_dummy_prefix=False,
            normalization_rule_name="identity",
            pad_id=0,
            eos_id=1,
            bos_id=2,
            unk_id=3,
            minloglevel=2,
            control_symbols=_PROTOCOL_PIECES,
        )
        yield ErgoTokenizer(str(prefix) + ".model")


@pytest.fixture
def fresh_token_cache(monkeypatch):
    monkeypatch.setattr(serving_ergo, "_TOKEN_CACHE", OrderedDict())
    monkeypatch.setattr(serving_ergo, "_TOKEN_CACHE_TOKENS", 0)
    with envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.override(8_000_000):
        yield


def _long_messages():
    """Messages above the cache's minimum length (512 characters), with reasoning and tool calls."""
    body = "the quick brown fox now call sunny 21C " * 30
    call = {"id": "a", "function": {"name": "f", "arguments": '{"x": 1}'}}
    return [
        {"role": "user", "content": body},
        {
            "role": "assistant",
            "reasoning_content": body + "brown",
            "content": body + "now",
            "tool_calls": [call],
        },
        {"role": "tool", "tool_call_id": "a", "content": body + "21C"},
        {"role": "user", "content": "the quick fox"},
    ]


def _encode(tokenizer, messages):
    return serving_ergo.encode_messages(messages, tokenizer=tokenizer, thinking=True)


def test_token_cache_gives_the_ids_of_a_fresh_encode(tokenizer, fresh_token_cache):
    messages = _long_messages()
    cold = _encode(tokenizer, messages)
    assert serving_ergo._TOKEN_CACHE_TOKENS > 0
    long_encodes, encode = [], tokenizer.encode
    count = lambda text, **kw: long_encodes.append(len(text) >= 512) or encode(text)
    tokenizer.encode = count
    try:
        hit = _encode(tokenizer, messages)
    finally:
        del tokenizer.encode
    assert long_encodes and not any(long_encodes)  # every long text was a hit
    # The next agentic turn resends the history and adds one message.
    grown = messages + [{"role": "assistant", "content": "the quick brown fox " * 40}]
    grown_cached = _encode(tokenizer, grown)
    with envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.override(0):
        assert cold == hit == _encode(tokenizer, messages)
        assert grown_cached == _encode(tokenizer, grown)


def test_token_cache_does_not_alias_the_cached_ids(tokenizer, fresh_token_cache):
    messages = _long_messages()
    first = _encode(tokenizer, messages)
    first.clear()  # a caller mutating its result must not corrupt the cache
    assert _encode(tokenizer, messages) != []


def test_token_cache_is_bounded_by_total_tokens(tokenizer, fresh_token_cache):
    # Each text is several hundred tokens, so the cap holds a few and evicts the oldest.
    texts = [f"fox {i} " * 200 for i in range(12)]
    with envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.override(2000):
        for text in texts:
            _encode(tokenizer, [{"role": "user", "content": text}])
            assert serving_ergo._TOKEN_CACHE_TOKENS <= 2000
    cached = sum(len(v) for v in serving_ergo._TOKEN_CACHE.values())
    assert serving_ergo._TOKEN_CACHE_TOKENS == cached
    keys = [text for _, text in serving_ergo._TOKEN_CACHE]
    assert 0 < len(keys) < len(texts) and keys == texts[-len(keys) :]
    # A text longer than the whole cap is encoded but not kept.
    with envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.override(100):
        _encode(tokenizer, [{"role": "user", "content": "brown " * 200}])
    assert ("brown " * 200) not in {text for _, text in serving_ergo._TOKEN_CACHE}


def test_token_cache_skips_short_texts_and_can_be_disabled(
    tokenizer, fresh_token_cache
):
    _encode(tokenizer, [{"role": "user", "content": "the quick fox"}])
    assert not serving_ergo._TOKEN_CACHE
    with envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.override(0):
        _encode(tokenizer, _long_messages())
    assert not serving_ergo._TOKEN_CACHE


def test_token_cache_default_matches_the_release():
    assert envs.SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS.default == 8_000_000


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
