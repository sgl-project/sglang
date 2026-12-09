import asyncio
import time
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

from sglang.srt.entrypoints.openai.protocol import (
    DetokenizeRequest,
    TokenizeRequest,
    TokenizeResponse,
)
from sglang.srt.entrypoints.openai.serving_tokenize import (
    OpenAIServingDetokenize,
    OpenAIServingTokenize,
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("gpt2")


def _make(handler_cls, tokenizer):
    tokenizer_manager = SimpleNamespace(
        tokenizer=tokenizer,
        model_config=SimpleNamespace(
            context_len=8192, vocab_size=tokenizer.vocab_size, is_multimodal=False
        ),
    )
    handler = object.__new__(handler_cls)
    handler.tokenizer_manager = tokenizer_manager
    if handler_cls is OpenAIServingTokenize:
        handler.chat_serving = None
    return handler


@pytest.fixture()
def handler(tokenizer):
    return _make(OpenAIServingTokenize, tokenizer)


@pytest.fixture()
def detok_handler(tokenizer):
    return _make(OpenAIServingDetokenize, tokenizer)


def _tokenize(handler, prompt):
    request = TokenizeRequest(model="gpt2", prompt=prompt)
    return asyncio.run(
        handler._handle_non_streaming_request(request, request, None)
    )


def _detokenize(handler, tokens):
    request = DetokenizeRequest(model="gpt2", tokens=tokens)
    return asyncio.run(
        handler._handle_non_streaming_request(request, request, None)
    )


def test_short_prompt_still_tokenizes(handler):
    resp = _tokenize(handler, "hello world")
    assert isinstance(resp, TokenizeResponse)
    assert resp.count == 2


def test_oversize_prompt_rejected_before_encode(handler):
    start = time.time()
    resp = _tokenize(handler, "x" * 4_000_000)
    assert getattr(resp, "status_code", None) == 400
    assert time.time() - start < 2.0


def test_prompt_just_under_limit_still_passes(handler):
    resp = _tokenize(handler, "hello world " * 2730)
    assert isinstance(resp, TokenizeResponse)


def test_high_ratio_prompt_within_context_still_passes(handler):
    # 36,000 characters but only 6,001 tokens with gpt2: a fixed
    # chars-per-token ratio would reject this; the vocab-derived bound must
    # not.
    resp = _tokenize(handler, "hello world " * 3000)
    assert isinstance(resp, TokenizeResponse)
    assert resp.count <= 8192


def test_prompt_over_context_tokens_rejected(handler):
    resp = _tokenize(handler, "!@# " * 8000)
    assert getattr(resp, "status_code", None) == 400


def test_detokenize_oversize_rejected(detok_handler):
    resp = _detokenize(detok_handler, [0] * 10_000)
    assert getattr(resp, "status_code", None) == 400


def test_detokenize_normal_request_works(detok_handler):
    resp = _detokenize(detok_handler, [15496, 11, 995])
    assert getattr(resp, "text", None) == "Hello, world"
