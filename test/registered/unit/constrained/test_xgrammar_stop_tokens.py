"""Stop tokens under a real XGrammar matcher: a stop token is masked while the
grammar is incomplete and allowed once the grammar can end."""

import unittest

import xgrammar
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.constrained.base_grammar_backend import create_grammar_backend
from sglang.srt.hf_transformers.common import attach_additional_stop_token_ids
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# "<" and "|" are inside the regex body, so a stop token's text such as
# "<|eom_id|>" also matches the grammar as ordinary text.
REGEX = r"\{[a-z<|>_]*\}"


def _byte_level_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(
        models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="</s>",
        additional_special_tokens=["<|eom_id|>"],
    )
    attach_additional_stop_token_ids(hf_tokenizer)
    return hf_tokenizer


class _InitXGrammarTokenizer:
    """Builds its own TokenizerInfo with stop_token_ids=[eos], like the
    tiktoken and Mistral tokenizers."""

    vocab = ["{", "}", "</s>", "a", "<|eom_id|>"]
    eos_token_id = 2
    additional_stop_token_ids = {4}

    def init_xgrammar(self):
        stop = [self.eos_token_id]
        return xgrammar.TokenizerInfo(self.vocab, stop_token_ids=stop), stop


class TestXGrammarStopTokens(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            grammar_backend="xgrammar",
            reasoning_parser=None,
            constrained_json_disable_any_whitespace=False,
            constrained_json_max_whitespace_cnt=None,
        )
        override.install()
        self.addCleanup(override.restore)

    def _assert_stop_masked_until_grammar_can_end(
        self, tokenizer, vocab_size, eos_token_ids, stop_id, open_id, close_id
    ):
        backend = create_grammar_backend(None, tokenizer, vocab_size, eos_token_ids)
        grammar = backend.dispatch_regex(REGEX)
        mask = grammar.allocate_vocab_mask(vocab_size, 1, "cpu")

        def allowed(token_id):
            grammar.fill_vocab_mask(mask, 0)
            return bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)

        grammar.accept_token(open_id)
        self.assertFalse(allowed(stop_id))
        grammar.accept_token(close_id)
        self.assertTrue(allowed(stop_id))

    def test_from_huggingface_masks_additional_stop_token(self):
        tokenizer = _byte_level_tokenizer()
        (stop_id,) = tokenizer.additional_stop_token_ids
        open_id, close_id = tokenizer.convert_tokens_to_ids(["{", "}"])
        self._assert_stop_masked_until_grammar_can_end(
            tokenizer,
            len(tokenizer),
            {tokenizer.eos_token_id},
            stop_id,
            open_id,
            close_id,
        )

    def test_init_xgrammar_masks_additional_stop_token(self):
        tokenizer = _InitXGrammarTokenizer()
        self._assert_stop_masked_until_grammar_can_end(
            tokenizer, len(tokenizer.vocab), None, 4, 0, 1
        )

    def test_out_of_vocab_stop_id_is_ignored(self):
        # GrammarMatcher rejects an override stop id outside the vocab.
        tokenizer = _InitXGrammarTokenizer()
        self._assert_stop_masked_until_grammar_can_end(
            tokenizer, len(tokenizer.vocab), {2, 100}, 4, 0, 1
        )


if __name__ == "__main__":
    unittest.main()
