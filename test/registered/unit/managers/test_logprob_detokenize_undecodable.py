"""Unit tests: logprob detokenization must survive token ids the tokenizer
cannot decode (e.g. padded-vocab ids in top-k), instead of raising inside
TokenizerManager.handle_loop and taking the whole server down."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    _decode_logprob_token_texts,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_VOCAB = {1: "a", 2: "b", 3: "c"}


class _FakeTokenizer:
    """Mimics a remote-code tokenizer whose id -> token map has holes: the
    token for an unmapped id is None and the string join raises TypeError."""

    def decode(self, ids):
        return "".join(_VOCAB.get(i) for i in ids)

    def batch_decode(self, batch):
        return [self.decode(ids) for ids in batch]


class _TokenizerManagerStub:
    detokenize_logprob_tokens = TokenizerManager.detokenize_logprob_tokens
    detokenize_top_logprobs_tokens = TokenizerManager.detokenize_top_logprobs_tokens

    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class TestLogprobDetokenizeUndecodable(CustomTestCase):
    def test_all_decodable_unchanged(self):
        out = _TokenizerManagerStub().detokenize_logprob_tokens(
            [-0.1, -0.2], [1, 2], decode_to_text=True
        )
        self.assertEqual(out, [(-0.1, 1, "a"), (-0.2, 2, "b")])

    def test_undecodable_id_gets_empty_text(self):
        with self.assertRaises(TypeError):
            _FakeTokenizer().batch_decode([[1], [999]])
        out = _TokenizerManagerStub().detokenize_logprob_tokens(
            [-0.1, -9.0, -0.3], [1, 999, 3], decode_to_text=True
        )
        self.assertEqual(out, [(-0.1, 1, "a"), (-9.0, 999, ""), (-0.3, 3, "c")])

    def test_top_logprobs_with_undecodable_id(self):
        out = _TokenizerManagerStub().detokenize_top_logprobs_tokens(
            [None, [-0.1, -9.0]], [None, [2, 163839]], decode_to_text=True
        )
        self.assertEqual(out, [None, [(-0.1, 2, "b"), (-9.0, 163839, "")]])

    def test_helper_falls_back_per_id(self):
        texts = _decode_logprob_token_texts(_FakeTokenizer(), [3, 999, 1])
        self.assertEqual(texts, ["c", "", "a"])

    def test_no_text_requested_skips_tokenizer(self):
        stub = _TokenizerManagerStub()
        stub.tokenizer = None
        out = stub.detokenize_logprob_tokens([-0.1], [999], decode_to_text=False)
        self.assertEqual(out, [(-0.1, 999, None)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
