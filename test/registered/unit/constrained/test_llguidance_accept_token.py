"""A rejected GuidanceGrammar.accept_token must leave the matcher usable:
traverse_tree's prune-on-reject keeps verifying siblings and rolling back on it.
"""

import json
import unittest

import torch
from llguidance import LLTokenizer, grammar_from
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.llguidance_backend import GuidanceBackend, GuidanceGrammar
from sglang.srt.sampling.grammar_mask import traverse_tree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGuidanceAcceptTokenReject(CustomTestCase):
    def setUp(self):
        self.tokenizer = LLTokenizer("byte")
        self.grammar = GuidanceGrammar(
            llguidance_tokenizer=self.tokenizer,
            serialized_grammar=grammar_from("regex", "ab|ac"),
        )

    def _tok(self, text):
        ids = self.tokenizer.tokenize_str(text)
        self.assertEqual(len(ids), 1)
        return ids[0]

    def test_rejected_token_leaves_matcher_at_current_state(self):
        grammar = self.grammar
        grammar.accept_token(self._tok("a"))
        with self.assertRaises(ValueError):
            grammar.accept_token(self._tok("x"))
        self.assertFalse(grammar.ll_matcher.is_error())
        # Still parked after "a": both continuations stay reachable.
        grammar.accept_token(self._tok("b"))
        grammar.rollback(1)
        grammar.accept_token(self._tok("c"))

    def test_traverse_tree_survives_reject_below_root(self):
        # Tree: root -> "a" -> {"x", "b"}. Mask rows all-allow, so the matcher
        # (not the parent row) rejects "x"; "a" must still roll back cleanly.
        grammar = self.grammar
        grammar.fill_vocab_mask = lambda vocab_mask, idx: None
        a, x, b = self._tok("a"), self._tok("x"), self._tok("b")
        retrieve_next_token = torch.tensor([1, 2, -1, -1], dtype=torch.int32)
        retrieve_next_sibling = torch.tensor([-1, -1, 3, -1], dtype=torch.int32)
        draft_tokens = torch.tensor([0, a, x, b], dtype=torch.int64)
        bitmask = grammar.allocate_vocab_mask(self.tokenizer.vocab_size, 4, "cpu")
        bitmask.fill_(-1)

        traverse_tree(
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
            grammar,
            bitmask,
        )

        self.assertFalse(grammar.ll_matcher.is_error())
        # "x" is masked off its parent row; its valid sibling "b" is not.
        self.assertEqual(int(bitmask[1, x // 32] & (1 << (x % 32))), 0)
        self.assertNotEqual(int(bitmask[1, b // 32] & (1 << (b % 32))), 0)


class TestGuidanceAcceptEosLiteral(CustomTestCase):
    """A grammar may end on a literal token that is also an EOS id."""

    def setUp(self):
        self.tokenizer = LLTokenizer("byte")
        self.eos = self.tokenizer.eos_tokens[0]
        self.grammar = GuidanceGrammar(
            llguidance_tokenizer=self.tokenizer,
            serialized_grammar=grammar_from(
                "lark", f'start: "ab" end\nend: <[{self.eos}]>'
            ),
        )

    def _accept(self, text):
        for char in text:
            self.grammar.accept_token(self.tokenizer.tokenize_str(char)[0])

    def test_closing_eos_literal_terminates(self):
        self._accept("ab")
        self.grammar.accept_token(self.eos)
        self.assertTrue(self.grammar.is_terminated())

    def test_early_eos_literal_is_rejected(self):
        self._accept("a")
        with self.assertRaises(ValueError):
            self.grammar.accept_token(self.eos)
        self.assertFalse(self.grammar.ll_matcher.is_error())


def _build_byte_level_fast_tokenizer(
    special_tokens: list[str], added_non_special: list[str] = ()
) -> PreTrainedTokenizerFast:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab = {chr(c): i for i, c in enumerate(cs)}
    added_tokens = []
    for tok in special_tokens:
        tid = len(vocab)
        vocab[tok] = tid
        added_tokens.append(
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    for tok in added_non_special:
        tid = len(vocab)
        vocab[tok] = tid
        added_tokens.append(
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        )
    tok_json = json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": True,
            },
            "post_processor": None,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": True,
                "trim_offsets": True,
                "use_regex": True,
            },
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(tok_json),
        eos_token="<|endoftext|>",
    )


class TestGuidanceStructuralTagSpecialTokens(CustomTestCase):
    """Legacy structural tags must accept special token IDs in triggers, begin,
    and end delimiters, enforce at_least_one, and handle shared triggers cleanly."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _build_byte_level_fast_tokenizer(
            special_tokens=[
                "<|endoftext|>",
                "<tool_call>",
                "</tool_call>",
                "[TOOL_CALLS]",
                "<|message_model|>",
                "<|content_invoke_tool_json|>",
                "<|end_message|>",
            ],
            added_non_special=["<non_special>"],
        )
        cls.backend = GuidanceBackend(cls.tokenizer)
        cls.eos_id = cls.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        cls.open_id = cls.tokenizer.convert_tokens_to_ids("<tool_call>")
        cls.close_id = cls.tokenizer.convert_tokens_to_ids("</tool_call>")

    @classmethod
    def tearDownClass(cls):
        cls.backend.executor.shutdown(wait=True)

    def _is_token_allowed(self, grammar: GuidanceGrammar, token_id: int) -> bool:
        mask = grammar.allocate_vocab_mask(
            grammar.llguidance_tokenizer.vocab_size, 1, "cpu"
        )
        grammar.fill_vocab_mask(mask, 0)
        return bool(int(mask[0, token_id // 32]) & (1 << (token_id % 32)))

    def _accept_all(self, grammar: GuidanceGrammar, token_ids: list[int]) -> None:
        for tid in token_ids:
            grammar.accept_token(tid)

    def test_qwen_required_tool_call_accepts_closing_special_token_and_multiple_calls(
        self,
    ):
        key = json.dumps(
            {
                "type": "structural_tag",
                "triggers": ["<tool_call>"],
                "at_least_one": True,
                "structures": [
                    {
                        "begin": '<tool_call>\n{"name": "get_weather", "arguments": ',
                        "schema": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                        "end": "}\n</tool_call>",
                    }
                ],
            }
        )
        grammar = self.backend.dispatch_structural_tag(key)
        self.assertIsInstance(grammar, GuidanceGrammar)
        ll_tok = grammar.llguidance_tokenizer
        # at_least_one=True must force a tool call immediately: block EOS and
        # leading free text (matching xgrammar's legacy structural tag behavior).
        self.assertFalse(self._is_token_allowed(grammar, self.eos_id))
        self.assertFalse(self._is_token_allowed(grammar, ll_tok.tokenize_str("T")[0]))
        self.assertFalse(self._is_token_allowed(grammar, ll_tok.tokenize_str("\n")[0]))
        self.assertTrue(self._is_token_allowed(grammar, self.open_id))

        first_call = (
            [self.open_id]
            + ll_tok.tokenize_str(
                '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
            )
            + [self.close_id]
        )
        second_call = (
            ll_tok.tokenize_str("\n")
            + [self.open_id]
            + ll_tok.tokenize_str(
                '\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n'
            )
            + [self.close_id]
        )
        self._accept_all(grammar, first_call)
        self.assertTrue(self._is_token_allowed(grammar, self.eos_id))
        self._accept_all(grammar, second_call)
        grammar.accept_token(self.eos_id)
        self.assertTrue(grammar.is_terminated())

        # at_least_one=False (auto) continues allowing leading free text and EOS.
        auto_key = json.dumps({**json.loads(key), "at_least_one": False})
        auto_grammar = self.backend.dispatch_structural_tag(auto_key)
        self.assertIsInstance(auto_grammar, GuidanceGrammar)
        self.assertTrue(self._is_token_allowed(auto_grammar, self.eos_id))
        self.assertTrue(
            self._is_token_allowed(auto_grammar, ll_tok.tokenize_str("T")[0])
        )
        self._accept_all(auto_grammar, ll_tok.tokenize_str("Tokyo") + first_call)
        auto_grammar.accept_token(self.eos_id)
        self.assertTrue(auto_grammar.is_terminated())

    def test_distinct_multi_special_token_triggers_and_end_tokens(self):
        msg_id = self.tokenizer.convert_tokens_to_ids("<|message_model|>")
        invoke_id = self.tokenizer.convert_tokens_to_ids("<|content_invoke_tool_json|>")
        end_id = self.tokenizer.convert_tokens_to_ids("<|end_message|>")
        key = json.dumps(
            {
                "type": "structural_tag",
                "triggers": [
                    "<|message_model|>alpha<|content_invoke_tool_json|>",
                    "<|message_model|>beta<|content_invoke_tool_json|>",
                ],
                "structures": [
                    {
                        "begin": '<|message_model|>alpha<|content_invoke_tool_json|>{"name":"alpha","args":',
                        "schema": {"type": "object"},
                        "end": "}<|end_message|>",
                    },
                    {
                        "begin": '<|message_model|>beta<|content_invoke_tool_json|>{"name":"beta","args":',
                        "schema": {"type": "object"},
                        "end": "}<|end_message|>",
                    },
                ],
            }
        )
        grammar = self.backend.dispatch_structural_tag(key)
        self.assertIsInstance(grammar, GuidanceGrammar)
        ll_tok = grammar.llguidance_tokenizer
        seq = (
            [msg_id]
            + ll_tok.tokenize_str("beta")
            + [invoke_id]
            + ll_tok.tokenize_str('{"name":"beta","args":{}}')
            + [end_id]
        )
        self._accept_all(grammar, seq)
        grammar.accept_token(self.eos_id)
        self.assertTrue(grammar.is_terminated())

    def test_non_angle_bracket_special_trigger_and_non_special_tag(self):
        mistral_id = self.tokenizer.convert_tokens_to_ids("[TOOL_CALLS]")
        mistral_key = json.dumps(
            {
                "type": "structural_tag",
                "triggers": ["[TOOL_CALLS]"],
                "structures": [
                    {
                        "begin": '[TOOL_CALLS] [{"name":"lookup","arguments":',
                        "schema": {"type": "object"},
                        "end": "}]",
                    }
                ],
            }
        )
        grammar = self.backend.dispatch_structural_tag(mistral_key)
        self.assertIsInstance(grammar, GuidanceGrammar)
        ll_tok = grammar.llguidance_tokenizer
        self._accept_all(
            grammar,
            [mistral_id] + ll_tok.tokenize_str(' [{"name":"lookup","arguments":{}}]'),
        )
        grammar.accept_token(self.eos_id)
        self.assertTrue(grammar.is_terminated())

        plain_key = json.dumps(
            {
                "type": "structural_tag",
                "triggers": ["<non_special>"],
                "structures": [
                    {
                        "begin": "<non_special>",
                        "schema": {"type": "object"},
                        "end": "</non_special>",
                    }
                ],
            }
        )
        plain_grammar = self.backend.dispatch_structural_tag(plain_key)
        self.assertIsInstance(plain_grammar, GuidanceGrammar)
        self.assertNotIsInstance(plain_grammar, InvalidGrammarObject)
        self._accept_all(
            plain_grammar,
            ll_tok.tokenize_str("<non_special>{}</non_special>"),
        )
        plain_grammar.accept_token(self.eos_id)
        self.assertTrue(plain_grammar.is_terminated())

    def test_many_tools_sharing_trigger_stay_within_row_limits(self):
        key = json.dumps(
            {
                "type": "structural_tag",
                "triggers": ["<fn="],
                "structures": [
                    {
                        "begin": f"<fn=tool_{i}>",
                        "schema": {
                            "type": "object",
                            "properties": {"x": {"type": "string"}},
                        },
                        "end": "</tool_call>",
                    }
                    for i in range(700)
                ],
            }
        )
        grammar = self.backend.dispatch_structural_tag(key)
        self.assertIsInstance(grammar, GuidanceGrammar)
        ll_tok = grammar.llguidance_tokenizer
        seq = ll_tok.tokenize_str('<fn=tool_699>{"x":"ok"}') + [self.close_id]
        self._accept_all(grammar, seq)
        grammar.accept_token(self.eos_id)
        self.assertTrue(grammar.is_terminated())


if __name__ == "__main__":
    unittest.main()
