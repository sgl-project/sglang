import inspect
import itertools
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from llguidance import LLTokenizer
from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
)
from sglang.srt.constrained.llguidance_backend import GuidanceBackend
from sglang.srt.constrained.reasoner_grammar_backend import (
    ErgoReasonerGrammarObject,
    ReasonerGrammarBackend,
    ReasonerGrammarObject,
)
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
    set_token_filter_torch,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.inkling_detector import (
    InklingDetector as InklingToolDetector,
)
from sglang.srt.function_call.kimik3_format import (
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_answer_structural_tag,
)
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ErgoReasoningDetector,
    InklingDetector,
)
from sglang.srt.parser.reasoning_parser import KimiK3Detector as KimiK3ReasoningDetector
from sglang.srt.parser.reasoning_parser import (
    Qwen3Detector,
)
from sglang.srt.parser.response_template import ResponseTemplateReasoningDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(12, "base-a-test-cpu")
register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")


class _DummyTokenizer:
    def __init__(self, token_map):
        self._token_map = token_map

    def encode(self, text, add_special_tokens=False):
        return list(self._token_map.get(text, []))

    def decode(self, token_ids, **_):
        return ""


class _DummyGrammarBackend(BaseGrammarBackend):
    def __init__(self, support_token_filter=True):
        super().__init__()
        self._support_token_filter = support_token_filter
        self._dispatch_result = None

    @property
    def is_support_token_filter(self):
        return self._support_token_filter

    @staticmethod
    def allocate_vocab_mask(vocab_size, batch_size, device):
        return torch.zeros((batch_size, (vocab_size + 31) // 32), dtype=torch.int32)

    @staticmethod
    def move_vocab_mask(vocab_mask, device):
        return vocab_mask

    @staticmethod
    def apply_vocab_mask(logits, vocab_mask):
        return None

    @staticmethod
    def set_token_filter(
        vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        set_token_filter_torch(
            vocab_mask, token_ids, batch_idx, is_allowed, reset_vocab_mask
        )

    def _init_value_dispatch(self, key, reasoning):
        return self._dispatch_result


def _allowed_token_ids(vocab_mask, token_ids):
    allowed = []
    for token_id in token_ids:
        elem = token_id // 32
        bit = token_id % 32
        if int(vocab_mask[0, elem].item()) & (1 << bit):
            allowed.append(token_id)
    return allowed


class TestReasonerGrammarObject(CustomTestCase):
    def _make_strict_object(self):
        return ReasonerGrammarObject(
            grammar=None,
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            max_think_tokens=2,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            allocate_vocab_mask_fn=lambda vocab_size, batch_size, device: torch.zeros(
                (batch_size, (vocab_size + 31) // 32), dtype=torch.int32
            ),
            move_vocab_mask_fn=lambda vocab_mask, device: vocab_mask,
            apply_vocab_mask_fn=lambda logits, vocab_mask: None,
        )

    def test_strict_thinking_phase_excludes_configured_tokens(self):
        obj = self._make_strict_object()
        obj.maybe_init_reasoning(True)
        mask = obj.allocate_vocab_mask(64, 1, "cpu")

        obj.fill_vocab_mask(mask, 0)

        allowed = _allowed_token_ids(mask, [0, 1, 3, 5, 7, 8])
        self.assertEqual(allowed, [0, 1, 7, 8])

    def test_budget_exhaustion_allows_only_think_end(self):
        obj = self._make_strict_object()
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)
        obj.accept_token(11)
        mask = obj.allocate_vocab_mask(64, 1, "cpu")

        obj.fill_vocab_mask(mask, 0)

        allowed = _allowed_token_ids(mask, [0, 1, 3, 5, 7, 8, 10, 11])
        self.assertEqual(allowed, [7])

    def test_strict_only_wrapper_exposes_backend_mask_hooks(self):
        obj = self._make_strict_object()
        mask = obj.allocate_vocab_mask(64, 2, "cpu")

        self.assertEqual(mask.shape, (2, 2))
        self.assertIs(obj.move_vocab_mask(mask, "cpu"), mask)
        self.assertIsNotNone(obj.apply_vocab_mask)

    def test_budget_exhaustion_walks_multi_token_end(self):
        obj = ReasonerGrammarObject(
            grammar=None,
            think_end_ids=[7, 8],
            max_think_tokens=1,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
        )
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)

        first_mask = torch.zeros((1, 2), dtype=torch.int32)
        obj.fill_vocab_mask(first_mask, 0)
        self.assertEqual(_allowed_token_ids(first_mask, [7, 8, 10]), [7])

        obj.accept_token(7)
        second_mask = torch.zeros((1, 2), dtype=torch.int32)
        obj.fill_vocab_mask(second_mask, 0)
        self.assertEqual(_allowed_token_ids(second_mask, [7, 8, 10]), [8])


class TestReasonerGrammarBackend(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._prev_budget = os.environ.get("SGLANG_MAX_THINK_TOKENS")

    def tearDown(self):
        if self._prev_budget is None:
            os.environ.pop("SGLANG_MAX_THINK_TOKENS", None)
        else:
            os.environ["SGLANG_MAX_THINK_TOKENS"] = self._prev_budget

    def _make_parser(self):
        detector = SimpleNamespace(
            think_start_token="<think>",
            think_end_token="</think>",
            think_excluded_tokens=["<tool_call>", "</tool_call>"],
            tool_start_token=None,
            get_think_end_token_ids=lambda tokenizer: tokenizer.encode(
                "</think>", add_special_tokens=False
            ),
            get_answer_frame=lambda: None,
        )
        return SimpleNamespace(detector=detector)

    def _make_tokenizer(self, start_ids=None, end_ids=None):
        return _DummyTokenizer(
            {
                "<think>": [1] if start_ids is None else start_ids,
                "</think>": [2] if end_ids is None else end_ids,
                "<tool_call>": [3],
                "</tool_call>": [4],
            }
        )

    def test_init_strict_reasoning_grammar_uses_token_filter_and_budget(self):
        os.environ["SGLANG_MAX_THINK_TOKENS"] = "2"
        backend = _DummyGrammarBackend(support_token_filter=True)
        reasoner = ReasonerGrammarBackend(
            backend,
            self._make_parser(),
            self._make_tokenizer(),
            enable_strict_thinking=True,
        )

        obj = reasoner.init_strict_reasoning_grammar(reasoning=True)

        self.assertIsInstance(obj, ReasonerGrammarObject)
        self.assertTrue(obj.enable_token_filter)
        self.assertEqual(obj.max_think_tokens, 2)
        self.assertEqual(obj.think_excluded_token_ids, [3, 4])

    def test_kimi_k3_excluded_tokens_spare_the_xtml_control_tokens(self):
        """Kimi K3 bans bare channel names, never the marker-composing tokens.

        The excluded list is flattened into single token ids, so listing a whole
        marker such as "<|open|>response<|sep|>" would ban <|open|> and <|sep|>
        individually -- which also blocks the think-end sequence and the jump
        into the tools channel, leaving the model unable to stop thinking.
        """
        control_ids = {"<|open|>": [1], "<|close|>": [2], "<|sep|>": [3]}
        think_end_ids = [2, 4, 3]
        tokenizer = _DummyTokenizer(
            {
                THINK_CLOSE: think_end_ids,
                TOOLS_OPEN: [1, 15, 3],
                "response": [10],
                "message": [11],
                "<|end_of_msg|>": [12],
                "[EOS]": [13],
                "[EOT]": [14],
                **control_ids,
            }
        )
        reasoner = ReasonerGrammarBackend(
            _DummyGrammarBackend(support_token_filter=True),
            SimpleNamespace(detector=KimiK3ReasoningDetector()),
            tokenizer,
            enable_strict_thinking=True,
        )

        excluded = reasoner.think_excluded_token_ids

        self.assertEqual(excluded, [10, 11, 12, 13, 14])
        for token, ids in control_ids.items():
            for token_id in ids:
                self.assertNotIn(token_id, excluded, f"{token} must stay generatable")
        self.assertEqual(set(think_end_ids) & set(excluded), set())

    def test_ergo_strict_thinking_and_reopen(self):
        rp = SimpleNamespace(detector=ErgoReasoningDetector())
        p0 = SimpleNamespace(reasoning_close_id=12)
        t0 = SimpleNamespace(control_protocol=p0, all_special_ids=[10, 11, 12, 13, 100])
        rb0 = ReasonerGrammarBackend(_DummyGrammarBackend(True), rp, t0, True)
        obj = rb0.init_strict_reasoning_grammar(reasoning=True)
        self.assertIsInstance(obj, ErgoReasonerGrammarObject)
        probe = [5, 10, 11, 12, 13, 100]
        al0 = lambda: _allowed_token_ids(self._vocab_mask(obj, 128), probe)
        self.assertEqual(al0(), [5])
        obj.accept_token(5)
        self.assertEqual(al0(), [5, 12])
        obj.rollback(1)
        self.assertEqual(al0(), [5])
        obj.max_think_tokens = 0
        self.assertEqual(al0(), [12])
        vocab = [chr(i) if i < 128 else f"<ctrl{i - 127}>" for i in range(131)]
        info = TokenizerInfo(vocab, stop_token_ids=[130])
        p1 = SimpleNamespace(reasoning_open_id=128, reasoning_close_id=129)
        t1 = SimpleNamespace(control_protocol=p1, all_special_ids=[128, 129, 130])
        t1.init_xgrammar = lambda: (info, None)
        xb = XGrammarGrammarBackend(t1, 131, model_eos_token_ids=[130])
        rb = ReasonerGrammarBackend(xb, rp, t1, True)
        key = ("json", '{"type":"object"}')
        al = lambda g, ids: _allowed_token_ids(self._vocab_mask(g, 131), ids)
        g0 = rb._init_value_dispatch(key, reasoning=False)
        self.assertEqual(al(g0, [128, 123]), [123])
        self.assertRaises(ValueError, g0.accept_token, 128)
        self.assertFalse(g0._is_thinking())
        g1 = rb._init_value_dispatch(key, reasoning=True)
        g1.accept_token(ord("x"))
        g1.accept_token(129)
        self.assertEqual(al(g1, [128, 123]), [128, 123])
        g1.accept_token(128)
        self.assertTrue(g1._is_thinking())
        g1.rollback(1)
        self.assertTrue(g1._is_generation() and g1.tokens_in_think == 1)
        g1.accept_token(123)
        self.assertEqual(al(g1, [128]), [])
        self.assertRaises(ValueError, g1.accept_token, 128)

    def test_init_strict_reasoning_grammar_none_when_strict_disabled(self):
        backend = _DummyGrammarBackend(support_token_filter=True)
        reasoner = ReasonerGrammarBackend(
            backend,
            self._make_parser(),
            self._make_tokenizer(),
            enable_strict_thinking=False,
        )

        self.assertIsNone(reasoner.init_strict_reasoning_grammar(reasoning=True))

    def test_wraps_inner_grammar_with_reasoning_state_machine(self):
        os.environ["SGLANG_MAX_THINK_TOKENS"] = "1"
        backend = _DummyGrammarBackend(support_token_filter=True)
        inner_grammar = MagicMock()
        backend._dispatch_result = inner_grammar
        reasoner = ReasonerGrammarBackend(
            backend,
            self._make_parser(),
            self._make_tokenizer(),
            enable_strict_thinking=True,
        )

        for key in (("json", "{}"), ("ebnf", 'root ::= "OK"')):
            with self.subTest(key=key):
                inner_grammar.reset_mock()
                wrapped = reasoner._init_value_dispatch(key, reasoning=True)
                self.assertIsInstance(wrapped, ReasonerGrammarObject)
                wrapped.accept_token(10)
                inner_grammar.accept_token.assert_not_called()
                wrapped.accept_token(2)
                wrapped.accept_token(42)
                inner_grammar.accept_token.assert_called_once_with(42)

        bare = reasoner._init_value_dispatch(
            ("full_assistant_ebnf", 'root ::= "OK"'), reasoning=True
        )
        self.assertIs(bare, inner_grammar)

    def test_wraps_a_backend_that_masks_only_through_its_grammars(self):
        """llguidance and outlines define the mask operations on the grammar
        object, not on the backend. With a reasoning parser, a regex / JSON /
        EBNF request on such a backend must still compile and mask through
        the compiled grammar."""
        backend = object.__new__(GuidanceBackend)
        BaseGrammarBackend.__init__(backend)
        backend.llguidance_tokenizer = LLTokenizer("byte")
        reasoner = ReasonerGrammarBackend(
            backend, self._make_parser(), self._make_tokenizer()
        )

        wrapped = reasoner._init_value_dispatch(("regex", "[0-9]{1,8}"), False)

        self.assertIsInstance(wrapped, ReasonerGrammarObject)
        vocab_size = backend.llguidance_tokenizer.vocab_size
        mask = wrapped.allocate_vocab_mask(vocab_size, 1, "cpu")
        wrapped.fill_vocab_mask(mask, 0)
        logits = torch.zeros(1, vocab_size)
        wrapped.apply_vocab_mask(logits, wrapped.move_vocab_mask(mask, "cpu"))
        allowed = (logits[0] == 0).nonzero().flatten().tolist()
        self.assertEqual(allowed, [ord(digit) for digit in "0123456789"])

    def _make_xgrammar_backend(self):
        # ASCII plus native framing IDs keeps these checks independent of model files.
        vocab = [""] * (max(INKLING_SPECIAL_TOKEN_IDS.values()) + 1)
        for token_id in range(128):
            vocab[token_id] = chr(token_id)
        vocab[128] = "</think>"
        for token, token_id in INKLING_SPECIAL_TOKEN_IDS.items():
            vocab[token_id] = token
        info = TokenizerInfo(
            vocab,
            stop_token_ids=[INKLING_SPECIAL_TOKEN_IDS[CONTENT_MODEL_END_SAMPLING]],
        )
        tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: (
                [128] if text == "</think>" else list(text.encode())
            ),
            init_xgrammar=lambda: (info, None),
        )
        return XGrammarGrammarBackend(tokenizer, len(vocab)), tokenizer

    def test_strict_thinking_without_a_grammar_masks_cpu_logits(self):
        """A strict-thinking request with no grammar masks through the backend.
        That path must apply its mask to CPU logits like a grammar object
        does: the MLX runner builds its mask rows on the CPU."""
        backend, tokenizer = self._make_xgrammar_backend()
        reasoner = ReasonerGrammarBackend(
            backend, self._make_parser(), tokenizer, enable_strict_thinking=True
        )
        strict = reasoner.init_strict_reasoning_grammar(reasoning=True)
        mask = strict.allocate_vocab_mask(backend.vocab_size, 1, "cpu")
        strict.fill_vocab_mask(mask, 0)
        logits = torch.zeros(1, backend.vocab_size)

        strict.apply_vocab_mask(logits, mask)

        # "<tool_call>" is excluded while thinking; the tokenizer is byte-level.
        self.assertEqual(logits[0, ord("<")].item(), float("-inf"))
        self.assertEqual(logits[0, ord("x")].item(), 0.0)

    def _vocab_mask(self, grammar, vocab_size):
        mask = torch.full((1, (vocab_size + 31) // 32), -1, dtype=torch.int32)
        grammar.fill_vocab_mask(mask, 0)
        return mask

    def _accept_allowed_tokens(self, grammar, token_ids, vocab_size):
        for token_id in token_ids:
            mask = self._vocab_mask(grammar, vocab_size)
            self.assertEqual(_allowed_token_ids(mask, [token_id]), [token_id])
            grammar.accept_token(token_id)

    def test_inkling_tool_masks_cover_the_whole_stream(self):
        """Incomplete tool JSON must not terminate, even without a thinking block."""
        backend, tokenizer = self._make_xgrammar_backend()
        tag = InklingToolDetector().get_auto_tool_call_structural_tag()
        request = ChatCompletionRequest(
            model="inkling", messages=[], tool_choice="auto"
        )
        params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            tool_call_constraint=("structural_tag", tag),
        )
        reasoner = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=InklingDetector()), tokenizer
        )
        ids = INKLING_SPECIAL_TOKEN_IDS
        prefixes = [
            [],
            [ids[MESSAGE_MODEL], ids[CONTENT_THINKING]]
            + tokenizer.encode("thinking")
            + [ids[END_MESSAGE]],
            [ids[MESSAGE_MODEL], ids[CONTENT_TEXT]]
            + tokenizer.encode("calling a tool")
            + [ids[END_MESSAGE]],
        ]
        for reasoning in (False, True):
            for prefix in prefixes:
                with self.subTest(reasoning=reasoning, prefix=prefix):
                    grammar = reasoner._init_value_dispatch(
                        ("structural_tag", params["structural_tag"]),
                        reasoning=reasoning,
                    )
                    self._accept_allowed_tokens(
                        grammar,
                        prefix
                        + [ids[MESSAGE_MODEL], ids[CONTENT_INVOKE_TOOL_JSON]]
                        + tokenizer.encode('{"name":"tool","args":{}'),
                        backend.vocab_size,
                    )
                    mask = self._vocab_mask(grammar, backend.vocab_size)
                    self.assertEqual(
                        _allowed_token_ids(
                            mask, [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]]
                        ),
                        [],
                    )
                    self._accept_allowed_tokens(
                        grammar,
                        tokenizer.encode("}")
                        + [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
                        backend.vocab_size,
                    )
                    self.assertTrue(grammar.is_terminated())

    def test_inkling_plain_text_and_literal_markers_can_terminate(self):
        """Printed marker strings must remain text rather than opening a tool payload."""
        backend, tokenizer = self._make_xgrammar_backend()
        tag = InklingToolDetector().get_auto_tool_call_structural_tag()
        reasoner = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=InklingDetector()), tokenizer
        )
        ids = INKLING_SPECIAL_TOKEN_IDS
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                grammar = reasoner._init_value_dispatch(
                    ("structural_tag", tag.model_dump_json()), reasoning=True
                )
                prefix = (
                    [ids[MESSAGE_MODEL], ids[CONTENT_THINKING]]
                    + tokenizer.encode("thinking")
                    + [ids[END_MESSAGE]]
                    if thinking
                    else []
                )
                self._accept_allowed_tokens(
                    grammar,
                    prefix
                    + [ids[MESSAGE_MODEL], ids[CONTENT_TEXT]]
                    + tokenizer.encode(
                        CONTENT_INVOKE_TOOL_JSON + " {not JSON " + END_MESSAGE
                    )
                    + [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
                    backend.vocab_size,
                )
                self.assertTrue(grammar.is_terminated())

    def test_generic_token_triggered_masks_preserve_reasoning_deferral(self):
        """Answer-only schema restrictions must not constrain the reasoning prefix."""
        backend, tokenizer = self._make_xgrammar_backend()
        reasoner = ReasonerGrammarBackend(backend, self._make_parser(), tokenizer)
        think_end_id = tokenizer.encode("</think>")[0]
        ids = INKLING_SPECIAL_TOKEN_IDS
        for variant in ("required", "excluded_end", "ordinary_trigger"):
            with self.subTest(variant=variant):
                tag = (
                    InklingToolDetector()
                    .get_auto_tool_call_structural_tag()
                    .model_dump()
                )
                trigger_id = ids[CONTENT_INVOKE_TOOL_JSON]
                if variant == "required":
                    tag["format"]["at_least_one"] = True
                elif variant == "excluded_end":
                    tag["format"]["exclude_tokens"] = [think_end_id]
                else:
                    trigger_id = ord("x")
                    tag["format"]["trigger_tokens"] = [trigger_id]
                    tag["format"]["tags"][0]["begin"]["token"] = trigger_id
                grammar = reasoner._init_value_dispatch(
                    ("structural_tag", json.dumps(tag)), reasoning=True
                )

                self._accept_allowed_tokens(
                    grammar,
                    tokenizer.encode("x reasoning") + [think_end_id],
                    backend.vocab_size,
                )
                mask = self._vocab_mask(grammar, backend.vocab_size)
                if variant == "required":
                    self.assertEqual(
                        _allowed_token_ids(mask, [ord("r"), trigger_id]), [trigger_id]
                    )
                elif variant == "excluded_end":
                    self.assertEqual(_allowed_token_ids(mask, [think_end_id]), [])
                self._accept_allowed_tokens(
                    grammar,
                    [trigger_id]
                    + tokenizer.encode('{"name":"tool","args":{}}')
                    + [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
                    backend.vocab_size,
                )
                self.assertTrue(grammar.is_terminated())

    def test_inkling_auto_grammar_owns_its_boundaries_unless_strict(self):
        tag = InklingToolDetector().get_auto_tool_call_structural_tag()
        tokenizer = _DummyTokenizer({END_MESSAGE: [27, 91, 406, 62, 65752, 91, 29]})
        for reasoning in (False, True):
            for strict in (False, True):
                with self.subTest(reasoning=reasoning, strict=strict):
                    backend = _DummyGrammarBackend()
                    inner_grammar = MagicMock()
                    backend._dispatch_result = inner_grammar
                    reasoner = ReasonerGrammarBackend(
                        backend,
                        SimpleNamespace(detector=InklingDetector()),
                        tokenizer,
                        enable_strict_thinking=strict,
                    )
                    grammar = reasoner._init_value_dispatch(
                        (
                            "structural_tag",
                            json.dumps(tag.model_dump(), sort_keys=True, indent=2),
                        ),
                        reasoning=reasoning,
                    )

                    if strict:
                        self.assertIsInstance(grammar, ReasonerGrammarObject)
                        self.assertIs(grammar.grammar, inner_grammar)
                    else:
                        self.assertIs(grammar, inner_grammar)

    def test_inkling_output_constraints_keep_message_framing(self):
        """Constrained Inkling output is a framed text message after optional thinking."""
        backend, tokenizer = self._make_xgrammar_backend()
        ids = INKLING_SPECIAL_TOKEN_IDS
        keys = {
            ("json", '{"type":"object","properties":{"a":{"type":"integer"}}}'): (
                '{"a": 1}'
            ),
            ("regex", "Answer: [0-9]+"): "Answer: 42",
            ("ebnf", 'root ::= "yes" | "no"'): "yes",
        }
        thinking = (
            [ids[MESSAGE_MODEL], ids[CONTENT_THINKING]]
            + tokenizer.encode("reason")
            + [ids[END_MESSAGE]]
        )
        for (key, payload), reasoning, prefix, strict in itertools.product(
            keys.items(), (False, True), ([], thinking), (False, True)
        ):
            with self.subTest(
                key=key, reasoning=reasoning, prefix=bool(prefix), strict=strict
            ):
                reasoner = ReasonerGrammarBackend(
                    backend,
                    SimpleNamespace(detector=InklingDetector()),
                    tokenizer,
                    enable_strict_thinking=strict,
                )
                grammar = reasoner._init_value_dispatch(key, reasoning=reasoning)
                self._accept_allowed_tokens(grammar, prefix, backend.vocab_size)
                mask = self._vocab_mask(grammar, backend.vocab_size)
                self.assertEqual(
                    _allowed_token_ids(mask, [ord(payload[0]), ids[MESSAGE_MODEL]]),
                    [ids[MESSAGE_MODEL]],
                )
                self._accept_allowed_tokens(
                    grammar, [ids[MESSAGE_MODEL]], backend.vocab_size
                )
                kinds = [ids[CONTENT_TEXT], ids[CONTENT_THINKING]]
                mask = self._vocab_mask(grammar, backend.vocab_size)
                self.assertEqual(
                    _allowed_token_ids(mask, kinds), kinds[:1] if prefix else kinds
                )
                self._accept_allowed_tokens(
                    grammar,
                    [ids[CONTENT_TEXT]] + tokenizer.encode(payload),
                    backend.vocab_size,
                )
                mask = self._vocab_mask(grammar, backend.vocab_size)
                self.assertEqual(
                    _allowed_token_ids(
                        mask, [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]]
                    ),
                    [ids[END_MESSAGE]],
                )
                self._accept_allowed_tokens(
                    grammar,
                    [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
                    backend.vocab_size,
                )
                self.assertTrue(grammar.is_terminated())

    def test_inkling_continuation_constraint_starts_inside_the_text_block(self):
        """A prompt ending in an open text block constrains the payload directly,
        also after an ordinary framed grammar compiled on the same backend."""
        backend, tokenizer = self._make_xgrammar_backend()
        ids = INKLING_SPECIAL_TOKEN_IDS
        reasoner = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=InklingDetector()), tokenizer
        )
        user_turn = [ids[MESSAGE_MODEL], *tokenizer.encode("hi"), ids[END_MESSAGE]]
        open_block = [*user_turn, ids[MESSAGE_MODEL], ids[CONTENT_TEXT]]
        key = ("regex", "yes")
        self.assertEqual(
            reasoner.get_request_grammar_key(
                key, input_ids=user_turn, thinking_budget=None
            ),
            key,
        )
        turn = reasoner._init_value_dispatch(key, reasoning=True)
        self._accept_allowed_tokens(
            turn,
            [ids[MESSAGE_MODEL], ids[CONTENT_TEXT]]
            + tokenizer.encode("yes")
            + [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
            backend.vocab_size,
        )

        block_key = reasoner.get_request_grammar_key(
            key, input_ids=open_block, thinking_budget=None
        )
        self.assertNotEqual(block_key, key)
        grammar = reasoner._init_value_dispatch(block_key, reasoning=True)
        mask = self._vocab_mask(grammar, backend.vocab_size)
        self.assertEqual(
            _allowed_token_ids(mask, [ord("y"), ids[MESSAGE_MODEL]]), [ord("y")]
        )
        self._accept_allowed_tokens(
            grammar,
            tokenizer.encode("yes")
            + [ids[END_MESSAGE], ids[CONTENT_MODEL_END_SAMPLING]],
            backend.vocab_size,
        )
        self.assertTrue(grammar.is_terminated())

    def test_inkling_framing_tokens_never_match_payload_text(self):
        """Control tokens decode to their spellings; inside a JSON string an Inkling
        constraint must not admit <|end_message|>, which would close the message."""
        ids = INKLING_SPECIAL_TOKEN_IDS
        key = ("json", '{"type":"object","properties":{"a":{"type":"string"}}}')
        for inkling in (True, False):
            with self.subTest(inkling=inkling):
                backend, tokenizer = self._make_xgrammar_backend()
                if inkling:
                    parser = SimpleNamespace(detector=InklingDetector())
                    reasoner = ReasonerGrammarBackend(backend, parser, tokenizer)
                    head = [ids[MESSAGE_MODEL], ids[CONTENT_TEXT]]
                else:
                    reasoner = ReasonerGrammarBackend(
                        backend, self._make_parser(), tokenizer
                    )
                    head = tokenizer.encode("</think>")
                grammar = reasoner._init_value_dispatch(key, reasoning=True)
                self._accept_allowed_tokens(
                    grammar, head + tokenizer.encode('{"a": "x'), backend.vocab_size
                )
                mask = self._vocab_mask(grammar, backend.vocab_size)
                self.assertEqual(
                    _allowed_token_ids(mask, [ord("y"), ids[END_MESSAGE]]),
                    [ord("y")] if inkling else [ord("y"), ids[END_MESSAGE]],
                )

    def test_inkling_required_tool_tag_matches_native_markers(self):
        """Required and named tool tags spell Inkling's markers as strings; the native
        marker tokens must still match them while payload framing is enabled."""
        backend, tokenizer = self._make_xgrammar_backend()
        ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=InklingDetector()), tokenizer
        )
        tools = [Tool(type="function", function={"name": "f", "parameters": {}})]
        request = ChatCompletionRequest(
            model="inkling", messages=[], tools=tools, tool_choice="required"
        )
        params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            tool_call_constraint=FunctionCallParser(
                tools, "inkling"
            ).get_structure_constraint("required"),
        )
        grammar = backend.dispatch_structural_tag(params["structural_tag"])
        ids = INKLING_SPECIAL_TOKEN_IDS
        self._accept_allowed_tokens(
            grammar,
            [ids[MESSAGE_MODEL], *tokenizer.encode("f"), ids[CONTENT_INVOKE_TOOL_JSON]]
            + tokenizer.encode('{"name":"f","args":{}}')
            + [ids[END_MESSAGE]],
            backend.vocab_size,
        )

    def test_inkling_strict_budget_caps_thinking_and_cannot_reopen_it(self):
        """Strict thinking caps the thinking message; after its end a header may only
        open the answer, and a turn that skips thinking is held to the payload."""
        backend, tokenizer = self._make_xgrammar_backend()
        ids = INKLING_SPECIAL_TOKEN_IDS
        with patch.dict(os.environ, {"SGLANG_MAX_THINK_TOKENS": "3"}):
            reasoner = ReasonerGrammarBackend(
                backend,
                SimpleNamespace(detector=InklingDetector()),
                tokenizer,
                enable_strict_thinking=True,
            )
        grammar = reasoner._init_value_dispatch(("regex", "yes"), reasoning=True)
        self._accept_allowed_tokens(
            grammar,
            [ids[MESSAGE_MODEL], ids[CONTENT_THINKING], *tokenizer.encode("xxx")],
            backend.vocab_size,
        )
        mask = self._vocab_mask(grammar, backend.vocab_size)
        self.assertEqual(
            _allowed_token_ids(mask, [ord("x"), ids[END_MESSAGE]]), [ids[END_MESSAGE]]
        )
        self._accept_allowed_tokens(
            grammar, [ids[END_MESSAGE], ids[MESSAGE_MODEL]], backend.vocab_size
        )
        mask = self._vocab_mask(grammar, backend.vocab_size)
        self.assertEqual(
            _allowed_token_ids(mask, [ids[CONTENT_TEXT], ids[CONTENT_THINKING]]),
            [ids[CONTENT_TEXT]],
        )

        skipped = reasoner._init_value_dispatch(("regex", "yes"), reasoning=True)
        self._accept_allowed_tokens(
            skipped, [ids[MESSAGE_MODEL], ids[CONTENT_TEXT]], backend.vocab_size
        )
        mask = self._vocab_mask(skipped, backend.vocab_size)
        self.assertEqual(_allowed_token_ids(mask, [ord("h"), ord("y")]), [ord("y")])

    def test_inkling_backend_matches_native_think_end_id(self):
        """Strict mode and other constraints must see the native END_MESSAGE id."""
        tokenizer = _DummyTokenizer({END_MESSAGE: [27, 91, 406, 62, 65752, 91, 29]})
        for strict in (False, True):
            with self.subTest(strict=strict):
                reasoner = ReasonerGrammarBackend(
                    _DummyGrammarBackend(),
                    SimpleNamespace(detector=InklingDetector()),
                    tokenizer,
                    enable_strict_thinking=strict,
                )
                self.assertEqual(
                    reasoner.think_end_ids, [INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE]]
                )

                grammar = reasoner._make_grammar_object(MagicMock(), reasoning=True)
                self.assertFalse(grammar._is_generation())
                grammar.accept_token(INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE])
                self.assertTrue(grammar._is_generation())

    def test_other_grammars_still_defer_until_reasoning_ends(self):
        canonical = InklingToolDetector().get_auto_tool_call_structural_tag()
        tag = canonical.model_dump()
        tag["format"] = {"type": "sequence", "elements": [tag["format"]]}
        keys = [
            ("json", "{}"),
            ("structural_tag", '{"structures": [], "triggers": []}'),
            ("structural_tag", json.dumps(tag)),
            # The canonical schema owns the full turn only under the Inkling detector.
            ("structural_tag", canonical.model_dump_json()),
        ]
        for key in keys:
            with self.subTest(key=key):
                backend = _DummyGrammarBackend()
                backend._dispatch_result = MagicMock()
                reasoner = ReasonerGrammarBackend(
                    backend, self._make_parser(), self._make_tokenizer()
                )
                grammar = reasoner._init_value_dispatch(key, reasoning=True)

                self.assertIsInstance(grammar, ReasonerGrammarObject)
                self.assertIs(grammar.grammar, backend._dispatch_result)
                self.assertFalse(grammar._is_generation())

    def test_inkling_constraint_defers_on_a_backend_that_cannot_frame(self):
        """Backends without compile_framed_grammar keep the deferred constraint."""
        backend = _DummyGrammarBackend()
        backend._dispatch_result = MagicMock()
        reasoner = ReasonerGrammarBackend(
            backend,
            SimpleNamespace(detector=InklingDetector()),
            _DummyTokenizer({}),
        )
        grammar = reasoner._init_value_dispatch(("json", "{}"), reasoning=True)

        self.assertIsInstance(grammar, ReasonerGrammarObject)
        self.assertIs(grammar.grammar, backend._dispatch_result)
        self.assertFalse(grammar._is_generation())

    def test_full_assistant_ebnf_still_owns_its_boundaries(self):
        """Whole-assistant EBNF must keep control of the reasoning prefix."""
        for strict in (False, True):
            with self.subTest(strict=strict):
                backend = _DummyGrammarBackend()
                backend._dispatch_result = MagicMock()
                reasoner = ReasonerGrammarBackend(
                    backend,
                    self._make_parser(),
                    self._make_tokenizer(),
                    enable_strict_thinking=strict,
                )
                grammar = reasoner._init_value_dispatch(
                    ("full_assistant_ebnf", 'root ::= "answer"'), reasoning=True
                )
                self.assertIs(grammar, backend._dispatch_result)

    def _init_scheduler_tokenizer(self, tokenizer, reasoning_parser):
        from sglang.srt.managers.scheduler import Scheduler

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = SimpleNamespace(skip_tokenizer_init=False)
        scheduler.skip_tokenizer_init = False
        scheduler.model_config = SimpleNamespace(
            is_generation=True, is_multimodal=False, think_end_ids=None
        )
        serving = SimpleNamespace(
            tokenizer_path="unused",
            tokenizer_mode="auto",
            tokenizer_backend="default",
            reasoning_parser=reasoning_parser,
        )
        with (
            patch(
                "sglang.srt.managers.scheduler.get_tokenizer", return_value=tokenizer
            ),
            patch("sglang.srt.managers.scheduler.get_serving", return_value=serving),
            patch(
                "sglang.srt.managers.scheduler.get_model",
                return_value=SimpleNamespace(trust_remote_code=False, revision=None),
            ),
        ):
            scheduler.init_tokenizer()
        return scheduler.model_config

    def test_inkling_scheduler_uses_native_reasoning_end(self):
        tokenizer = _DummyTokenizer({END_MESSAGE: [27, 91, 406, 62, 65752, 91, 29]})
        config = self._init_scheduler_tokenizer(tokenizer, "inkling")
        self.assertEqual(
            config.think_end_ids,
            [INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE]],
        )

    def test_scheduler_records_response_template_lookahead(self):
        """The scheduler counts reasoning up to the tool opener the closer looks ahead to."""
        vocab = {"</think>": 248069, "<tool_call>": 248058}
        tokenizer = _DummyTokenizer({text: [token] for text, token in vocab.items()})
        tokenizer.get_added_vocab = lambda: vocab
        tokenizer.response_template = {
            "start_anchor": "<assistant>",
            "fields": {
                "thinking": {
                    "open": "<think>",
                    "close_pattern": "</think>|(?=<tool_call>)",
                }
            },
        }
        config = self._init_scheduler_tokenizer(tokenizer, "response_template")
        self.assertEqual(config.think_end_ids, [248069])
        self.assertEqual(config.think_end_lookahead_id, 248058)

    def test_response_template_reasoning_gives_the_thinking_opener(self):
        """Output that skips the reasoning must not escape the grammar for want of a
        thinking opener."""
        backend = _DummyGrammarBackend(support_token_filter=True)
        backend._dispatch_result = MagicMock()
        template = {
            "start_anchor": "<assistant>",
            "fields": {"thinking": {"open": "<think>", "close": "</think>"}},
        }
        detector = ResponseTemplateReasoningDetector(response_template=template)
        reasoner = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=detector), self._make_tokenizer()
        )
        grammar = reasoner._init_value_dispatch(("structural_tag", "{}"), True)

        self.assertEqual(grammar.think_starts, ("<think>",))

    def test_accepts_multi_token_think_start_marker(self):
        """think_start_token can be multi-token (e.g., GPT-OSS) since it's not used."""
        backend = _DummyGrammarBackend(support_token_filter=True)
        reasoner = ReasonerGrammarBackend(
            backend,
            self._make_parser(),
            self._make_tokenizer(start_ids=[1, 2]),
            enable_strict_thinking=True,
        )
        self.assertIsNotNone(reasoner)

    def test_accepts_multi_token_think_end_marker(self):
        backend = _DummyGrammarBackend(support_token_filter=True)
        reasoner = ReasonerGrammarBackend(
            backend,
            self._make_parser(),
            self._make_tokenizer(end_ids=[2, 3]),
            enable_strict_thinking=True,
        )
        self.assertEqual(reasoner.think_end_ids, [2, 3])

    def test_rejects_unencodable_excluded_token(self):
        backend = _DummyGrammarBackend(support_token_filter=True)
        parser = self._make_parser()
        parser.detector.think_excluded_tokens = ["<unknown>"]
        tokenizer = _DummyTokenizer(
            {
                "<think>": [1],
                "</think>": [2],
            }
        )

        with self.assertRaisesRegex(ValueError, "could not be encoded"):
            ReasonerGrammarBackend(
                backend,
                parser,
                tokenizer,
                enable_strict_thinking=True,
            )

    def test_strict_mode_fails_when_backend_lacks_token_filter(self):
        backend = _DummyGrammarBackend(support_token_filter=False)

        with self.assertRaisesRegex(ValueError, "does not support token filtering"):
            ReasonerGrammarBackend(
                backend,
                self._make_parser(),
                self._make_tokenizer(),
                enable_strict_thinking=True,
            )


class _RecordingGrammar(BaseGrammarObject):
    def __init__(self):
        super().__init__()
        self.tokens = []
        self.rejected_token = None
        self.mask_calls = 0

    def accept_token(self, token):
        if token == self.rejected_token:
            raise ValueError("Token not accepted")
        self.tokens.append(token)

    def rollback(self, k):
        assert 0 < k <= len(self.tokens)
        del self.tokens[-k:]

    def try_accept_tokens(self, tokens):
        if self.rejected_token in tokens:
            return False
        self.tokens.extend(tokens)
        return True

    def fill_vocab_mask(self, mask, idx):
        self.mask_calls += 1

    def copy(self):
        result = _RecordingGrammar()
        result.tokens = list(self.tokens)
        return result


class TestImplicitToolReasoningBoundary(CustomTestCase):
    """A tool marker ends thinking but also belongs to the inner grammar."""

    def _make_object(self, tool_ids=(3, 4), reasoning=True, at_line_start=False):
        backend = _DummyGrammarBackend()
        backend._dispatch_result = _RecordingGrammar()
        parser = SimpleNamespace(
            detector=SimpleNamespace(
                think_end_token="</think>",
                think_excluded_tokens=None,
                tool_start_token="<tool_call>",
                tool_start_at_line_start=at_line_start,
                get_think_end_token_ids=lambda tokenizer: tokenizer.encode(
                    "</think>", add_special_tokens=False
                ),
                get_answer_frame=lambda: None,
            )
        )
        tokenizer = _DummyTokenizer({"</think>": [7, 8], "<tool_call>": list(tool_ids)})
        reasoner = ReasonerGrammarBackend(backend, parser, tokenizer)
        return reasoner._init_value_dispatch(
            ("structural_tag", json.dumps({"type": "test"})), reasoning
        )

    def test_tool_start_enables_inner_grammar_without_think_end(self):
        for tool_ids in ((3,), (3, 4)):
            with self.subTest(tool_ids=tool_ids):
                obj = self._make_object(tool_ids)
                obj.accept_token(10)
                for token in tool_ids[:-1]:
                    obj.accept_token(token)
                obj.fill_vocab_mask(None, 0)
                self.assertEqual(obj.grammar.mask_calls, 0)
                obj.accept_token(tool_ids[-1])
                self.assertTrue(obj._is_generation())
                self.assertEqual(obj.grammar.tokens, list(tool_ids))
                obj.fill_vocab_mask(None, 0)
                self.assertEqual(obj.grammar.mask_calls, 1)
                obj.accept_token(20)
                self.assertEqual(obj.grammar.tokens, [*tool_ids, 20])

    def test_constrained_text_is_what_the_reasoning_parser_returns(self):
        """With a think end after a tool call opened in the think block, the
        grammar constrains from the tool marker, so the reasoning parser must hand
        that same text on as content rather than keep the call as reasoning."""
        pieces = ["<think>", "thinking", "<tool_call>", '{"x":1}', "</tool_call>"]
        pieces += ["</think>", "answer"]
        token_ids = {piece: [token] for token, piece in enumerate(pieces, start=10)}
        backend = _DummyGrammarBackend()
        backend._dispatch_result = _RecordingGrammar()
        reasoner = ReasonerGrammarBackend(
            backend,
            SimpleNamespace(detector=Qwen3Detector()),
            _DummyTokenizer(token_ids),
        )
        obj = reasoner._init_value_dispatch(
            ("structural_tag", json.dumps({"type": "test"})), True
        )
        for piece in pieces:
            obj.accept_token(token_ids[piece][0])

        constrained = "".join(pieces[token - 10] for token in obj.grammar.tokens)
        parsed = Qwen3Detector().detect_and_parse("".join(pieces))
        self.assertEqual(constrained, '<tool_call>{"x":1}</tool_call></think>answer')
        self.assertEqual(parsed.normal_text, constrained)

    def test_reasoning_in_grammar_does_not_replay_tool_start(self):
        obj = self._make_object()
        obj.set_reasoning_in_grammar()
        for token in (10, 3, 4, 20):
            obj.accept_token(token)
        self.assertTrue(obj._is_generation())
        self.assertEqual(obj.grammar.tokens, [10, 3, 4, 20])

        obj.rollback(4)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.grammar.tokens, [])
        for token in (10, 3, 4, 20):
            obj.accept_token(token)
        self.assertEqual(obj.grammar.tokens, [10, 3, 4, 20])

    def test_explicit_end_and_non_reasoning_do_not_replay_marker_twice(self):
        for reasoning in (True, False):
            with self.subTest(reasoning=reasoning):
                obj = self._make_object(reasoning=reasoning)
                for token in ([10, 7, 8] if reasoning else []) + [3, 4, 20]:
                    obj.accept_token(token)
                self.assertTrue(obj._is_generation())
                self.assertEqual(obj.grammar.tokens, [3, 4, 20])

    def test_partial_and_overlapping_tool_markers(self):
        obj = self._make_object((3, 3, 4))
        for token in (3, 3, 9, 3, 3, 3):
            obj.accept_token(token)
            self.assertTrue(obj._is_thinking())
            self.assertEqual(obj.grammar.tokens, [])
        obj.accept_token(4)
        self.assertTrue(obj._is_generation())
        self.assertEqual(obj.grammar.tokens, [3, 3, 4])

    def test_rollback_across_implicit_boundary_matches_fresh_replay(self):
        for tokens in ([10, 3, 4, 20, 21], [10, 3, 9, 7, 8, 20, 21]):
            for k in range(1, len(tokens) + 1):
                with self.subTest(tokens=tokens, rollback=k):
                    obj = self._make_object()
                    expected = self._make_object()
                    for token in tokens:
                        obj.accept_token(token)
                    for token in tokens[:-k]:
                        expected.accept_token(token)
                    obj.rollback(k)
                    self.assertEqual(obj.grammar.tokens, expected.grammar.tokens)
                    for field in (
                        "tokens_in_think",
                        "tokens_after_end",
                        "_matched_think_end_tokens",
                    ):
                        self.assertEqual(getattr(obj, field), getattr(expected, field))
                    for token in tokens[-k:]:
                        obj.accept_token(token)
                        expected.accept_token(token)
                    self.assertEqual(obj.grammar.tokens, expected.grammar.tokens)
                    self.assertTrue(obj._is_generation())

    def test_copy_preserves_partial_marker_and_boundary_rollback(self):
        obj = self._make_object()
        obj.accept_token(3)
        partial_copy = obj.copy()
        partial_copy.accept_token(4)
        self.assertEqual(partial_copy.grammar.tokens, [3, 4])
        self.assertEqual(obj.grammar.tokens, [])
        boundary_copy = partial_copy.copy()
        boundary_copy.rollback(1)
        self.assertTrue(boundary_copy._is_thinking())
        self.assertEqual(boundary_copy.grammar.tokens, [])
        boundary_copy.accept_token(4)
        self.assertEqual(boundary_copy.grammar.tokens, [3, 4])
        self.assertTrue(partial_copy._is_generation())

    def test_marker_rejected_by_inner_grammar_stays_reasoning(self):
        obj = self._make_object()
        obj.grammar.rejected_token = 4
        for token in (3, 4):
            obj.accept_token(token)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.grammar.tokens, [])
        obj.rollback(1)
        obj.grammar.rejected_token = None
        obj.accept_token(4)
        self.assertTrue(obj._is_generation())
        self.assertEqual(obj.grammar.tokens, [3, 4])

    def test_line_anchored_tool_start_does_not_end_thinking(self):
        obj = self._make_object(at_line_start=True)
        for token in (10, 3, 4):
            obj.accept_token(token)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.grammar.tokens, [])

    def test_unencodable_tool_start_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tool_start_token"):
            self._make_object(())


class TestRespelledImplicitEnd(CustomTestCase):
    """The reasoning parser reads text, so it ends the thinking at an implicit
    end however the model tokenizes it; the grammar must take over there too."""

    _OPEN, _TOOLS, _RESPONSE, _SEP, _CLOSE, _THINK = 3, 4, 5, 6, 7, 8
    _RES, _PONSE, _OTHER = 11, 12, 20
    # Ordinary tokens that write out the marker tokens, plus mid-token starters.
    _BAR, _SEP_TEXT, _OPEN_TEXT = 13, 14, 15
    _SPACE_LT, _CLOSE_REST = 16, 17
    _SINGLE_MID_CLOSE = 18
    _PIECES = {
        3: "<|open|>",
        4: "tools",
        5: "response",
        6: "<|sep|>",
        7: "<|close|>",
        8: "think",
        11: "res",
        12: "ponse",
        13: "<|",
        14: "sep|>",
        15: "open|>",
        16: " <",
        17: "|close|>response<|sep|>",
        18: " {}" + RESPONSE_CLOSE,
        20: "x",
    }

    _UNCHECKED_ANSWER = [_OTHER, _CLOSE, _RESPONSE, _SEP]

    class _Tokenizer(_DummyTokenizer):
        def __init__(self, token_map, pieces):
            super().__init__(token_map)
            self._pieces = pieces

        def decode(self, token_ids, **_):
            return "".join(self._pieces[token] for token in token_ids)

    def _make_object(self, reasoning=True):
        backend = _DummyGrammarBackend()
        backend._dispatch_result = _RecordingGrammar()
        tokenizer = self._Tokenizer(
            {
                THINK_CLOSE: [self._CLOSE, self._THINK, self._SEP],
                TOOLS_OPEN: [self._OPEN, self._TOOLS, self._SEP],
                RESPONSE_OPEN: [self._OPEN, self._RESPONSE, self._SEP],
                RESPONSE_CLOSE: [self._CLOSE, self._RESPONSE, self._SEP],
                "x" + RESPONSE_CLOSE: self._UNCHECKED_ANSWER,
                "<|sep|>": [self._SEP],
                "sep|>": [self._SEP_TEXT],
                "|close|>response<|sep|>": [self._CLOSE_REST],
            },
            self._PIECES,
        )
        reasoner = ReasonerGrammarBackend(
            backend, SimpleNamespace(detector=KimiK3ReasoningDetector()), tokenizer
        )
        return reasoner._init_value_dispatch(
            ("structural_tag", json.dumps({"type": "test"})), reasoning
        )

    def test_response_opener_ends_thinking_however_it_is_split(self):
        for respelled in (
            [self._OPEN, self._RESPONSE, self._SEP],
            [self._OPEN, self._RES, self._PONSE, self._SEP],
            [self._OPEN, self._RESPONSE, self._BAR, self._SEP_TEXT],
            [self._BAR, self._OPEN_TEXT, self._RES, self._PONSE, self._SEP],
        ):
            with self.subTest(respelled=respelled):
                obj = self._make_object()
                for token in [self._BAR, self._OTHER, *respelled]:
                    obj.accept_token(token)
                self.assertTrue(obj._is_generation())
                self.assertEqual(obj.grammar.tokens, respelled)
                obj.accept_token(self._OTHER)
                self.assertEqual(obj.grammar.tokens, [*respelled, self._OTHER])

    def test_other_text_between_the_same_tokens_stays_thinking(self):
        for middle in ([self._RES], [self._RES, self._OTHER], [self._PONSE]):
            with self.subTest(middle=middle):
                obj = self._make_object()
                for token in [self._OPEN, *middle, self._SEP]:
                    obj.accept_token(token)
                self.assertTrue(obj._is_thinking())
                self.assertEqual(obj.grammar.tokens, [])

    def test_respelling_rejected_by_inner_grammar_stays_thinking(self):
        obj = self._make_object()
        obj.grammar.rejected_token = self._RES
        for token in (self._OPEN, self._RES, self._PONSE, self._SEP):
            obj.accept_token(token)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.grammar.tokens, [])

    class _RejectingGrammar(_RecordingGrammar):
        """Rejects its rejected token in copies too, as a real grammar would."""

        def copy(self):
            result = type(self)()
            result.tokens = list(self.tokens)
            result.rejected_token = self.rejected_token
            return result

    def test_mask_blocks_the_last_token_of_a_rejected_respelling(self):
        """A split channel name the inner grammar rejects must be masked like the
        encoded one, or the parser ends thinking while the grammar stays out."""
        for rejected, prefix, blocked in (
            (self._RES, [self._OPEN, self._RES, self._PONSE], [self._SEP]),
            (self._RESPONSE, [self._OPEN, self._RESPONSE], [self._SEP]),
            (self._BAR, [self._OPEN, self._RESPONSE, self._BAR], [self._SEP_TEXT]),
            (self._BAR, [self._BAR, self._OPEN_TEXT, self._RESPONSE], [self._SEP]),
            (None, [self._OPEN, self._RESPONSE, self._BAR], []),
            (self._RES, [self._OPEN, self._RES], []),
            (self._RES, [self._OPEN, self._PONSE], []),
            (None, [self._OPEN, self._RES, self._PONSE], []),
            # Closing a response while thinking makes the reasoning the answer,
            # so a grammar that rejects free text must not let the turn end there.
            (self._OTHER, [self._CLOSE], [self._RESPONSE]),
            (self._OTHER, [self._CLOSE, self._RES, self._PONSE], [self._SEP]),
            (self._OTHER, [self._CLOSE, self._THINK], []),
            (None, [self._CLOSE, self._RESPONSE], []),
            (None, self._UNCHECKED_ANSWER, []),
            # An unchecked closer that starts partway through a token (` <` then
            # `|close|>response<|sep|>`) must still be masked when the grammar
            # rejects free text.
            (self._OTHER, [self._SPACE_LT], [self._CLOSE_REST]),
            (None, [self._SPACE_LT], []),
        ):
            with self.subTest(rejected=rejected, prefix=prefix):
                obj = self._make_object()
                obj.grammar = self._RejectingGrammar()
                obj.grammar.rejected_token = rejected
                obj.accept_token(self._OTHER)
                for token in prefix:
                    obj.accept_token(token)
                self.assertTrue(obj._is_thinking())
                self.assertEqual(obj._rejected_implicit_end_next_tokens(), blocked)
                # A copy, as the scheduler makes, masks the same way.
                self.assertEqual(
                    obj.copy()._rejected_implicit_end_next_tokens(), blocked
                )

    def test_rollback_matches_fresh_replay(self):
        """Every sequence over the marker tokens, rolled back by any amount,
        leaves the state a fresh replay of the kept tokens reaches."""
        alphabet = (
            self._OPEN,
            self._RESPONSE,
            self._BAR,
            self._SEP_TEXT,
            self._SEP,
            self._SPACE_LT,
            self._CLOSE_REST,
        )
        fields = (
            "tokens_in_think",
            "tokens_after_end",
            "_matched_think_end_tokens",
            "_implicit_end_state",
            "_tool_start_prefix_len",
        )

        def snapshot(obj):
            return obj.grammar.tokens, [getattr(obj, field) for field in fields]

        for tokens in itertools.product(alphabet, repeat=5):
            obj = self._make_object()
            for token in tokens:
                obj.accept_token(token)
            for k in range(1, len(tokens) + 1):
                rolled = obj.copy()
                rolled.rollback(k)
                fresh = self._make_object()
                for token in tokens[:-k]:
                    fresh.accept_token(token)
                self.assertEqual(snapshot(rolled), snapshot(fresh), (tokens, k))
                for token in tokens[-k:]:
                    rolled.accept_token(token)
                self.assertEqual(snapshot(rolled), snapshot(obj), (tokens, k))

    def test_precomputed_vocab_skips_decode_and_masks_opener_suffix_token(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        vocab = {
            "<eos>": 0,
            THINK_CLOSE: 1,
            TOOLS_OPEN: 2,
            RESPONSE_OPEN: 3,
            "<|open|>": 4,
            "response": 5,
            "<|sep|": 6,
            ">": 7,
            ">\n": 8,
            ">{}": 9,
            ">{": 10,
            "}": 11,
            "{}": 12,
            '"word"': 13,
            ":": 14,
            '"ok"': 15,
            "<|close|>": 16,
            "alpha": 17,
            "beta": 18,
        }
        bt = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
        bt.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        bt.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=bt, eos_token="<eos>", pad_token="<eos>"
        )
        decode_calls = []
        orig_decode = tok.decode
        tok.decode = lambda *a, **kw: (
            decode_calls.append(a[0]),
            orig_decode(*a, **kw),
        )[1]

        reasoner = ReasonerGrammarBackend(
            XGrammarGrammarBackend(tok, len(vocab)),
            SimpleNamespace(detector=KimiK3ReasoningDetector()),
            tok,
        )
        tag = get_kimik3_answer_structural_tag(
            [
                Tool(
                    type="function",
                    function=Function(
                        name="ping", parameters={"type": "object", "properties": {}}
                    ),
                )
            ],
            {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        )
        obj = reasoner._init_value_dispatch(
            ("structural_tag", json.dumps(tag.model_dump(by_alias=True))), True
        )
        decode_calls.clear()
        for tid in (17, 18):
            obj.accept_token(tid)
        self.assertEqual(decode_calls, [])

        for tid in (4, 5, 6):
            obj.accept_token(tid)
        mask = obj.allocate_vocab_mask(len(vocab), 1, "cpu")
        obj.fill_vocab_mask(mask, 0)
        self.assertEqual(_allowed_token_ids(mask, [7, 8, 9, 10]), [7, 8, 10])

        obj.accept_token(8)  # ">\n" opens the answer and enters the grammar
        self.assertTrue(obj._is_generation())
        mask2 = obj.allocate_vocab_mask(len(vocab), 1, "cpu")
        obj.fill_vocab_mask(mask2, 0)
        self.assertEqual(_allowed_token_ids(mask2, [12, 16]), [16])

        obj.rollback(1)
        self.assertTrue(obj._is_thinking())
        obj.accept_token(10)  # ">{" opens the answer directly into JSON
        self.assertTrue(obj._is_generation())
        mask3 = obj.allocate_vocab_mask(len(vocab), 1, "cpu")
        obj.fill_vocab_mask(mask3, 0)
        self.assertEqual(_allowed_token_ids(mask3, [11, 13]), [13])

    def test_precomputed_vocab_masks_mid_token_closer(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        vocab = {
            "<eos>": 0,
            THINK_CLOSE: 1,
            TOOLS_OPEN: 2,
            RESPONSE_OPEN: 3,
            RESPONSE_CLOSE: 4,
            " <": 5,
            "|close|>response<|sep|>": 6,
            " {}<|close|>response<|sep|>": 7,
            "{}": 8,
            "<|close|>": 9,
            "response": 10,
            "<|sep|>": 11,
            "x": 12,
        }
        bt = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
        bt.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        bt.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=bt, eos_token="<eos>", pad_token="<eos>"
        )
        reasoner = ReasonerGrammarBackend(
            XGrammarGrammarBackend(tok, len(vocab)),
            SimpleNamespace(detector=KimiK3ReasoningDetector()),
            tok,
        )
        tag = get_kimik3_answer_structural_tag(
            [
                Tool(
                    type="function",
                    function=Function(
                        name="ping", parameters={"type": "object", "properties": {}}
                    ),
                )
            ],
            {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        )
        obj = reasoner._init_value_dispatch(
            ("structural_tag", json.dumps(tag.model_dump(by_alias=True))), True
        )
        # Single-token mid-token closer is masked from idle while thinking.
        mask0 = obj.allocate_vocab_mask(len(vocab), 1, "cpu")
        obj.fill_vocab_mask(mask0, 0)
        self.assertEqual(_allowed_token_ids(mask0, [5, 7, 8]), [5, 8])

        # After `{} <`, `|close|>response<|sep|>` is masked instead of closing
        # an unvalidated `{}` answer.
        obj.accept_token(8)
        obj.accept_token(5)
        mask1 = obj.allocate_vocab_mask(len(vocab), 1, "cpu")
        obj.fill_vocab_mask(mask1, 0)
        self.assertEqual(_allowed_token_ids(mask1, [6, 8, 12]), [8, 12])


class TestImplicitToolStartOnRealBackends(CustomTestCase):
    """A tool-start marker the inner grammar rejects must leave every backend's
    matcher usable; one it accepts must start the constrained generation."""

    TOOL, THINK_END, LBRACE, RBRACE = 0, 1, 2, 3

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        vocab = {"<tool_call>": 0, "</think>": 1, "{": 2, "}": 3, "<eos>": 4}
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        tokenizer.decoder = decoders.ByteLevel()
        cls.hf_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<eos>"
        )

    def _llguidance(self, regex):
        from llguidance import grammar_from
        from llguidance.hf import from_tokenizer

        from sglang.srt.constrained.llguidance_backend import GuidanceGrammar

        return GuidanceGrammar(
            llguidance_tokenizer=from_tokenizer(self.hf_tokenizer),
            serialized_grammar=grammar_from("regex", regex),
        )

    def _outlines(self, regex):
        from outlines.fsm.guide import RegexGuide
        from outlines.models.transformers import TransformerTokenizer

        from sglang.srt.constrained.outlines_backend import OutlinesGrammar

        guide = RegexGuide.from_regex(regex, TransformerTokenizer(self.hf_tokenizer))
        parameters = inspect.signature(OutlinesGrammar.__init__).parameters
        if "jump_forward_map" in parameters:
            return OutlinesGrammar(guide, None)
        return OutlinesGrammar(guide)

    def _xgrammar(self, regex):
        import xgrammar as xgr

        from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar

        info = xgr.TokenizerInfo.from_huggingface(self.hf_tokenizer, vocab_size=5)
        compiled = xgr.GrammarCompiler(info).compile_regex(regex)
        return XGrammarGrammar(xgr.GrammarMatcher(compiled), 5, compiled, None)

    def _wrap(self, inner, token_filter_fn=None):
        wrapper = ReasonerGrammarObject(
            inner,
            think_end_ids=[self.THINK_END],
            tool_start_ids=[self.TOOL],
            token_filter_fn=token_filter_fn,
        )
        wrapper.maybe_init_reasoning(True)
        return wrapper

    def test_rejected_marker_keeps_inner_grammar_usable(self):
        for name, make in (
            ("xgrammar", self._xgrammar),
            ("llguidance", self._llguidance),
            ("outlines", self._outlines),
        ):
            with self.subTest(backend=name):
                wrapper = self._wrap(make(r"\{\}"))
                wrapper.accept_token(self.TOOL)
                self.assertTrue(wrapper._is_thinking())
                wrapper.accept_token(self.THINK_END)
                self.assertTrue(wrapper._is_generation())
                self.assertTrue(
                    wrapper.grammar.try_accept_tokens([self.LBRACE, self.RBRACE])
                )

    def test_partially_accepted_probe_leaves_grammar_untouched(self):
        def plain_fields(grammar):
            return {
                key: list(value) if isinstance(value, list) else value
                for key, value in vars(grammar).items()
                if value is None or isinstance(value, (bool, int, list))
            }

        for name, make in (
            ("xgrammar", self._xgrammar),
            ("llguidance", self._llguidance),
            ("outlines", self._outlines),
        ):
            with self.subTest(backend=name):
                grammar = make(r"\{\}")
                before = plain_fields(grammar)
                self.assertFalse(grammar.try_accept_tokens([self.LBRACE, self.TOOL]))
                self.assertEqual(plain_fields(grammar), before)
                self.assertTrue(grammar.try_accept_tokens([self.LBRACE, self.RBRACE]))

    def test_accepted_marker_starts_constrained_generation(self):
        for name, make in (
            ("xgrammar", self._xgrammar),
            ("llguidance", self._llguidance),
            ("outlines", self._outlines),
        ):
            with self.subTest(backend=name):
                wrapper = self._wrap(make(r"<tool_call>\{\}"))
                wrapper.accept_token(self.TOOL)
                self.assertTrue(wrapper._is_generation())
                self.assertFalse(wrapper.grammar.try_accept_tokens([self.TOOL]))
                self.assertTrue(
                    wrapper.grammar.try_accept_tokens([self.LBRACE, self.RBRACE])
                )

    def _xgrammar_reasoner(self, regex):
        reasoner = ReasonerGrammarBackend(
            XGrammarGrammarBackend(self.hf_tokenizer, 5),
            SimpleNamespace(detector=Qwen3Detector(force_reasoning=True)),
            self.hf_tokenizer,
        )
        return reasoner._init_value_dispatch(("regex", regex), True)

    def _constrained_tokens(self, wrapper, tokens):
        """Tokens the inner grammar constrains when `tokens` are generated, or None
        if the thinking-phase mask rejects one; the inner grammar checks the rest."""
        constrained = None
        for token in tokens:
            was_thinking = wrapper._is_thinking()
            if was_thinking:
                mask = wrapper.allocate_vocab_mask(5, 1, "cpu")
                wrapper.fill_vocab_mask(mask, 0)
                if mask.dtype == torch.bool:
                    allowed = not bool(mask[0, token])
                else:
                    allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
                if not allowed:
                    return None
            wrapper.accept_token(token)
            if constrained is not None:
                constrained.append(token)
            elif was_thinking and wrapper._is_generation():
                # A tool marker belongs to the constraint; the think end does not.
                constrained = [] if token == self.THINK_END else [token]
        return constrained

    def test_generated_output_splits_where_the_grammar_released_it(self):
        """Whatever the masks let a request generate, the reasoning parser's
        content is exactly the text the constraint governed. A marker the
        constraint cannot start with would end reasoning in the parser while the
        grammar kept it as reasoning, so it must not be generated while thinking;
        one the constraint accepts still ends reasoning on both sides."""
        from sglang.srt.constrained.llguidance_backend import GuidanceBackend
        from sglang.srt.constrained.outlines_backend import OutlinesGrammarBackend

        wrappers = {
            "xgrammar": self._xgrammar_reasoner,
            "llguidance": lambda regex: self._wrap(
                self._llguidance(regex), GuidanceBackend.set_token_filter
            ),
            "outlines": lambda regex: self._wrap(
                self._outlines(regex), OutlinesGrammarBackend.set_token_filter
            ),
        }
        tool, end, lbrace, rbrace = self.TOOL, self.THINK_END, self.LBRACE, self.RBRACE
        text = {tool: "<tool_call>", end: "</think>", lbrace: "{", rbrace: "}"}
        cases = (
            (r"\{\}", [tool, end, lbrace, rbrace], False),
            (r"\{\}", [end, lbrace, rbrace], True),
            (r"<tool_call>\{\}", [tool, lbrace, rbrace], True),
            (r"<tool_call>\{\}", [end, tool, lbrace, rbrace], True),
        )
        for name, make_wrapper in wrappers.items():
            for regex, tokens, generated in cases:
                with self.subTest(backend=name, regex=regex, tokens=tokens):
                    constrained = self._constrained_tokens(make_wrapper(regex), tokens)
                    self.assertEqual(constrained is not None, generated)
                    if constrained is None:
                        continue
                    parsed = Qwen3Detector(force_reasoning=True).detect_and_parse(
                        "".join(text[token] for token in tokens)
                    )
                    self.assertEqual(
                        parsed.normal_text,
                        "".join(text[token] for token in constrained),
                    )


class TestReasonerGrammarObjectRollback(CustomTestCase):
    """Tests for rollback correctness at the THINKING→GENERATION boundary."""

    def _make_object_with_mock_grammar(self):
        inner_grammar = MagicMock()
        inner_grammar.is_terminated.return_value = False
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            max_think_tokens=-1,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            allocate_vocab_mask_fn=lambda vs, bs, d: torch.zeros(
                (bs, (vs + 31) // 32), dtype=torch.int32
            ),
            move_vocab_mask_fn=lambda vm, d: vm,
            apply_vocab_mask_fn=lambda l, vm: None,
        )
        return obj, inner_grammar

    def test_rollback_at_generation_boundary_returns_to_thinking(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        obj.accept_token(10)
        obj.accept_token(11)
        obj.accept_token(12)
        obj.accept_token(7)

        self.assertTrue(obj._is_generation())
        self.assertEqual(obj.tokens_after_end, 0)

        # Rollback 1 step: should return to THINKING
        obj.rollback(1)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.tokens_in_think, 3)
        self.assertEqual(obj.tokens_after_end, -1)
        # Grammar should not have been rolled back (no generation tokens were accepted)
        inner_grammar.rollback.assert_not_called()

    def test_rollback_spanning_both_phases(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        # 2 thinking tokens + think_end + 3 generation tokens
        obj.accept_token(10)  # think
        obj.accept_token(11)  # think
        obj.accept_token(7)
        obj.accept_token(20)  # gen 1
        obj.accept_token(21)  # gen 2
        obj.accept_token(22)  # gen 3

        self.assertEqual(obj.tokens_after_end, 3)

        # Rollback 5: should roll back 3 generation tokens + think_end + 1 thinking token
        obj.rollback(5)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.tokens_in_think, 1)
        # Grammar should be rolled back by 3 (only generation tokens)
        inner_grammar.rollback.assert_called_once_with(3)

    def test_rollback_generation_tokens_only(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        obj.accept_token(10)  # think
        obj.accept_token(7)
        obj.accept_token(20)  # gen 1
        obj.accept_token(21)  # gen 2

        # Rollback 1: should only roll back 1 generation token
        obj.rollback(1)
        self.assertTrue(obj._is_generation())
        self.assertEqual(obj.tokens_after_end, 1)
        inner_grammar.rollback.assert_called_once_with(1)

    def test_rollback_thinking_tokens_does_not_touch_grammar(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        obj.accept_token(10)
        obj.accept_token(11)
        obj.accept_token(12)

        obj.rollback(2)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj.tokens_in_think, 1)
        inner_grammar.rollback.assert_not_called()
        inner_grammar.accept_token.assert_not_called()

    def test_copy_preserves_state(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        obj.accept_token(10)
        obj.accept_token(7)
        obj.accept_token(20)

        self.assertEqual(obj.tokens_in_think, 1)
        self.assertEqual(obj.tokens_after_end, 1)

        copy = obj.copy()
        # State counters must be preserved for speculative decoding
        self.assertEqual(copy.tokens_in_think, 1)
        self.assertEqual(copy.tokens_after_end, 1)
        self.assertTrue(copy._is_generation())
        self.assertIsNotNone(copy.grammar)
        inner_grammar.copy.assert_called_once()

    def test_copy_preserves_thinking_state(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)

        obj.accept_token(10)
        obj.accept_token(11)

        copy = obj.copy()
        self.assertEqual(copy.tokens_in_think, 2)
        self.assertEqual(copy.tokens_after_end, -1)
        self.assertTrue(copy._is_thinking())

    def test_multi_token_marker_survives_rollback(self):
        obj = ReasonerGrammarObject(grammar=None, think_end_ids=[2, 3])
        obj.maybe_init_reasoning(True)
        obj.accept_token(2)
        obj.accept_token(9)
        obj.rollback(1)
        obj.accept_token(3)
        self.assertTrue(obj._is_generation())

        obj.rollback(1)
        self.assertTrue(obj._is_thinking())
        self.assertEqual(obj._matched_think_end_tokens, 1)

    def test_self_overlapping_marker_is_matched(self):
        obj = ReasonerGrammarObject(grammar=None, think_end_ids=[2, 2, 3])
        obj.maybe_init_reasoning(True)
        for token in (2, 2, 2, 3):
            obj.accept_token(token)
        self.assertTrue(obj._is_generation())


class TestReasonerGrammarObjectFillVocabMask(CustomTestCase):
    """Tests for fill_vocab_mask behavior in different states."""

    def test_thinking_phase_does_not_consult_inner_grammar(self):
        inner_grammar = MagicMock()
        # Must return a real tensor for allocate_vocab_mask since fill_vocab_mask
        # delegates to allocate_vocab_mask via self.grammar when grammar is not None
        inner_grammar.allocate_vocab_mask.side_effect = lambda vs, bs, d: torch.zeros(
            (bs, (vs + 31) // 32), dtype=torch.int32
        )
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            max_think_tokens=-1,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            allocate_vocab_mask_fn=lambda vs, bs, d: torch.zeros(
                (bs, (vs + 31) // 32), dtype=torch.int32
            ),
            move_vocab_mask_fn=lambda vm, d: vm,
            apply_vocab_mask_fn=lambda l, vm: None,
        )
        obj.maybe_init_reasoning(True)
        mask = obj.allocate_vocab_mask(64, 1, "cpu")

        obj.fill_vocab_mask(mask, 0)

        inner_grammar.fill_vocab_mask.assert_not_called()
        # Excluded tokens (3, 5) should be blocked
        allowed = _allowed_token_ids(mask, [0, 1, 3, 5, 7, 8])
        self.assertEqual(allowed, [0, 1, 7, 8])

    def test_generation_phase_consults_inner_grammar(self):
        inner_grammar = MagicMock()
        inner_grammar.allocate_vocab_mask.side_effect = lambda vs, bs, d: torch.zeros(
            (bs, (vs + 31) // 32), dtype=torch.int32
        )
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            max_think_tokens=-1,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            allocate_vocab_mask_fn=lambda vs, bs, d: torch.zeros(
                (bs, (vs + 31) // 32), dtype=torch.int32
            ),
            move_vocab_mask_fn=lambda vm, d: vm,
            apply_vocab_mask_fn=lambda l, vm: None,
        )
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)
        obj.accept_token(7)

        mask = obj.allocate_vocab_mask(64, 1, "cpu")
        obj.fill_vocab_mask(mask, 0)

        inner_grammar.fill_vocab_mask.assert_called_once_with(mask, 0)

    def test_non_strict_thinking_is_noop(self):
        inner_grammar = MagicMock()
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=None,
            max_think_tokens=-1,
            enable_token_filter=False,
            token_filter_fn=None,
        )
        obj.maybe_init_reasoning(True)
        mask = torch.zeros((1, 2), dtype=torch.int32)

        obj.fill_vocab_mask(mask, 0)

        inner_grammar.fill_vocab_mask.assert_not_called()
        # Mask should remain all zeros (no filtering)
        self.assertTrue(torch.all(mask == 0))


class TestReasonerGrammarObjectReasoningInGrammar(CustomTestCase):
    """A grammar that also describes the reasoning applies from the first
    token, while the reasoning end still bounds the thinking controls."""

    _PIECES = {1: "<th", 2: "ink>", 4: "<a>", 10: "a", 11: "b", 12: "<think>"}

    def _make_object(self, allowed, max_think_tokens=-1, think_starts=()):
        inner_grammar = MagicMock()
        inner_grammar.allocate_vocab_mask.side_effect = lambda vs, bs, d: torch.zeros(
            (bs, (vs + 31) // 32), dtype=torch.int32
        )
        inner_grammar.fill_vocab_mask.side_effect = lambda mask, idx: (
            set_token_filter_torch(mask, allowed, idx)
        )
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            max_think_tokens=max_think_tokens,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            think_starts=think_starts,
            decode=lambda ids: "".join(self._PIECES[i] for i in ids),
        )
        obj.maybe_init_reasoning(True)
        obj.set_reasoning_in_grammar()
        return obj, inner_grammar

    def test_grammar_applies_from_the_first_token(self):
        obj, inner_grammar = self._make_object(allowed=[1, 3, 7, 10])
        mask = obj.allocate_vocab_mask(64, 1, "cpu")

        obj.fill_vocab_mask(mask, 0)

        # Strict thinking only removes its excluded tokens from the grammar's.
        self.assertEqual(_allowed_token_ids(mask, [1, 3, 5, 7, 10, 11]), [1, 7, 10])
        for token_id in (10, 7, 11):
            obj.accept_token(token_id)
        self.assertEqual(
            [call.args[0] for call in inner_grammar.accept_token.call_args_list],
            [10, 7, 11],
        )
        self.assertTrue(obj._is_generation())
        obj.rollback(3)
        inner_grammar.rollback.assert_called_once_with(3)
        self.assertTrue(obj._is_thinking())
        self.assertTrue(obj.copy().reasoning_in_grammar)

    def test_budget_ends_reasoning_only_where_the_grammar_allows(self):
        for allowed, expected in (([7, 10], [7]), ([10, 11], [10, 11])):
            with self.subTest(allowed=allowed):
                obj, _ = self._make_object(allowed, max_think_tokens=1)
                obj.accept_token(10)
                mask = obj.allocate_vocab_mask(64, 1, "cpu")

                obj.fill_vocab_mask(mask, 0)

                self.assertEqual(_allowed_token_ids(mask, [7, 10, 11]), expected)

    def test_thinking_controls_need_the_opener(self):
        """Budget and strict thinking filters must not bound output that skipped the
        reasoning."""
        obj, _ = self._make_object(
            [7, 10, 11], max_think_tokens=1, think_starts=("<think>", "<a><think>")
        )
        for opening, expected in (
            ((10, 2), [7, 10, 11]),
            ((4, 10), [7, 10, 11]),
            ((1, 2), [7]),
            ((12, 10), [7]),
            ((4, 1, 2), [7]),
        ):
            with self.subTest(opening=opening):
                obj.rollback(obj._generated)
                for token_id in opening:
                    obj.accept_token(token_id)
                mask = obj.allocate_vocab_mask(64, 1, "cpu")

                obj.fill_vocab_mask(mask, 0)

                self.assertEqual(_allowed_token_ids(mask, [7, 10, 11]), expected)

    def test_is_set_before_decoding(self):
        obj = ReasonerGrammarObject(grammar=MagicMock(), think_end_ids=[7])
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)

        with self.assertRaises(RuntimeError):
            obj.set_reasoning_in_grammar()


class TestReasonerGrammarObjectCurrentToken(CustomTestCase):
    """`current_token` must be tracked on the wrapper so that disaggregation's
    process_prebuilt dedup guard (`grammar.current_token is None`) works for
    reasoning requests. Without it the guard never fires and a retracted/
    re-prebuilt request re-accepts an already-accepted token -> grammar raises
    "Tokens not accepted" -> FINISH_ABORT (the disagg tool_choice abort)."""

    def _make_object_with_mock_grammar(self):
        inner_grammar = MagicMock()
        inner_grammar.is_terminated.return_value = False
        obj = ReasonerGrammarObject(
            grammar=inner_grammar,
            think_end_ids=[7],
            think_excluded_token_ids=None,
            max_think_tokens=-1,
            enable_token_filter=False,
            token_filter_fn=None,
        )
        return obj, inner_grammar

    def test_current_token_none_before_any_accept(self):
        obj, _ = self._make_object_with_mock_grammar()
        # Fresh grammar: the dedup guard must treat it as "not yet accepted".
        self.assertIsNone(obj.current_token)

    def test_current_token_tracked_in_generation_phase(self):
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)  # thinking token
        obj.accept_token(7)
        obj.accept_token(58)  # generation token "["
        self.assertEqual(obj.current_token, 58)

    def test_current_token_tracked_in_thinking_phase(self):
        obj, _ = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)
        obj.accept_token(10)  # thinking token (inner grammar untouched)
        # Even in the thinking phase the wrapper records progress, so a
        # re-prebuilt request is not mistaken for a fresh one.
        self.assertEqual(obj.current_token, 10)

    def test_dedup_guard_skips_reaccept_after_generation(self):
        """Reproduces the disagg double-accept: a generation token accepted once
        must not be re-accepted; with current_token tracked, the guard skips."""
        obj, inner_grammar = self._make_object_with_mock_grammar()
        obj.maybe_init_reasoning(True)
        obj.accept_token(7)
        obj.accept_token(58)  # "[" accepted into inner grammar
        obj.accept_token(4913)  # '{"' accepted into inner grammar
        inner_grammar.accept_token.reset_mock()

        # Mirror disaggregation/decode_schedule_batch_mixin.py:process_prebuilt
        last_token = 4913
        if obj.current_token is None:  # guard
            obj.accept_token(last_token)

        # Guard must have fired -> no second accept of 4913 into the inner grammar.
        inner_grammar.accept_token.assert_not_called()


class _MaskedRecordingGrammar(_RecordingGrammar):
    def __init__(self, allowed, rejected_token=None):
        super().__init__()
        self.allowed = list(allowed)
        self.rejected_token = rejected_token

    def fill_vocab_mask(self, mask, idx):
        super().fill_vocab_mask(mask, idx)
        set_token_filter_torch(mask, self.allowed, idx, is_allowed=True)

    def copy(self):
        result = _MaskedRecordingGrammar(self.allowed, self.rejected_token)
        result.tokens = list(self.tokens)
        return result


class _OptionalThinkDetector(BaseReasoningFormatDetector):
    def __init__(self, tool_start_token=None):
        super().__init__("<think>", "</think>")
        self.tool_start_token = tool_start_token

    def get_optional_think_start_token_id(self, tokenizer):
        ids = tokenizer.encode(self.think_start_token, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None


class TestOptionalThinkStart(CustomTestCase):
    """Optional `think_start_id` lets step 0 either open reasoning or answer."""

    def _make_object(
        self,
        allowed=(20,),
        *,
        rejected_token=None,
        tool_ids=None,
        support_token_filter=True,
        reasoning=True,
    ):
        backend = _DummyGrammarBackend(support_token_filter=support_token_filter)
        backend._dispatch_result = _MaskedRecordingGrammar(
            allowed, rejected_token=rejected_token
        )
        detector = _OptionalThinkDetector(
            tool_start_token="<tool_call>" if tool_ids is not None else None
        )
        token_map = {"<think>": [1], "</think>": [7, 8]}
        if tool_ids is not None:
            token_map["<tool_call>"] = list(tool_ids)
        reasoner = ReasonerGrammarBackend(
            backend,
            SimpleNamespace(detector=detector),
            _DummyTokenizer(token_map),
            enable_strict_thinking=False,
        )
        return reasoner._init_value_dispatch(
            ("structural_tag", json.dumps({"type": "test"})), reasoning
        )

    def _mask(self, obj, probe):
        mask = torch.full((1, 2), -1, dtype=torch.int32)
        obj.fill_vocab_mask(mask, 0)
        return _allowed_token_ids(mask, probe)

    def _feed(self, obj, tokens):
        for token in tokens:
            obj.accept_token(token)

    def test_optional_opener_accepted_and_skipped(self):
        obj = self._make_object(allowed=(20,))
        self.assertEqual((obj.think_start_id, obj._awaits_opener), (1, True))
        self.assertEqual(self._mask(obj, [1, 7, 10, 20]), [1, 20])

        obj.accept_token(1)
        self.assertEqual(
            (obj._is_thinking(), obj._is_generation(), obj.grammar.tokens),
            (True, False, []),
        )
        mask_calls = obj.grammar.mask_calls
        obj.accept_token(10)
        self._mask(obj, [1, 20])
        self.assertEqual((obj.grammar.mask_calls, obj.grammar.tokens), (mask_calls, []))

        self._feed(obj, (7, 8))
        self.assertTrue(obj._is_generation())
        self.assertEqual(self._mask(obj, [1, 10, 20]), [20])
        obj.accept_token(20)
        self.assertEqual(obj.grammar.tokens, [20])

        no_filter = self._make_object(support_token_filter=False)
        self.assertEqual(
            (
                no_filter.think_start_id,
                no_filter._awaits_opener,
                no_filter._is_thinking(),
            ),
            (None, False, True),
        )

        skipped = self._make_object(allowed=(20,))
        skipped.accept_token(20)
        self.assertEqual(
            (skipped._is_generation(), skipped._is_thinking(), skipped.grammar.tokens),
            (True, False, [20]),
        )
        self.assertEqual(self._mask(skipped, [1, 10, 20]), [20])
        skipped.accept_token(21)
        self.assertEqual(skipped.grammar.tokens, [20, 21])

    def test_optional_opener_with_tool_start_marker(self):
        cases = (
            (
                "skipped_emits_tool",
                (3,),
                None,
                (3, 4),
                [1, 3, 10],
                [1, 3],
                (3, 4, 20),
                [3, 4, 20],
            ),
            ("skipped_rejects_tool", (20,), 3, (3,), [1, 3, 20], [1, 20], (20,), [20]),
        )
        for (
            name,
            allowed,
            rejected,
            tool_ids,
            probe,
            init_mask,
            tokens,
            expected,
        ) in cases:
            with self.subTest(case=name):
                obj = self._make_object(
                    allowed=allowed, rejected_token=rejected, tool_ids=tool_ids
                )
                self.assertEqual(self._mask(obj, probe), init_mask)
                self._feed(obj, tokens)
                self.assertTrue(obj._is_generation())
                self.assertEqual(obj.grammar.tokens, expected)

        with self.subTest(case="opened_implicit_tool_end_and_rollback"):
            obj = self._make_object(allowed=(3,), tool_ids=(3, 4))
            self._feed(obj, (1, 10, 3))
            self.assertEqual((obj._is_thinking(), obj.grammar.tokens), (True, []))
            self._feed(obj, (4, 20))
            self.assertEqual(
                (obj._is_generation(), obj.grammar.tokens), (True, [3, 4, 20])
            )
            obj.rollback(5)
            self.assertEqual((obj._awaits_opener, obj.grammar.tokens), (True, []))
            self.assertEqual(self._mask(obj, [1, 3, 10]), [1, 3])

    def test_optional_opener_rollback_and_continue_open_reasoning(self):
        for name, tokens, partial_rb, next_tok, expect_gen, expected in (
            ("from_thinking", (1, 10, 7, 8, 20), 0, 20, True, [20]),
            ("from_skipped", (20, 21), 1, 1, False, []),
        ):
            with self.subTest(case=name):
                obj = self._make_object(allowed=(20,))
                self.assertTrue(obj.copy()._awaits_opener)
                self._feed(obj, tokens)
                if partial_rb:
                    obj.rollback(partial_rb)
                    self.assertEqual(
                        (obj._awaits_opener, obj._is_generation(), obj.grammar.tokens),
                        (False, True, [20]),
                    )
                obj.rollback(len(tokens) - partial_rb)
                self.assertEqual((obj._awaits_opener, obj.grammar.tokens), (True, []))
                self.assertEqual(self._mask(obj, [1, 10, 20]), [1, 20])
                obj.accept_token(next_tok)
                self.assertEqual(
                    (obj._is_generation(), obj.grammar.tokens), (expect_gen, expected)
                )

        with self.subTest(case="continue_open_reasoning_stays_in_thinking_on_rollback"):
            obj = self._make_object(allowed=(20,))
            obj.continue_open_reasoning()
            self._mask(obj, [1, 20])
            self.assertEqual(
                (obj._awaits_opener, obj._is_thinking(), obj.grammar.mask_calls),
                (False, True, 0),
            )
            self._feed(obj, (10, 7, 8, 20))
            self.assertEqual(obj.grammar.tokens, [20])
            obj.rollback(4)
            self.assertEqual(
                (obj._awaits_opener, obj._is_thinking(), obj.grammar.tokens),
                (False, True, []),
            )
            obj.accept_token(10)
            with self.assertRaises(RuntimeError):
                obj.continue_open_reasoning()


if __name__ == "__main__":
    unittest.main()
