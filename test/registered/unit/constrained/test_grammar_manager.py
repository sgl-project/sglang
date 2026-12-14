"""
Unit tests for sglang.srt.constrained.grammar_manager.

Test Coverage:
- GrammarManager initialization, queue management, len, clear
- process_req_with_grammar: dispatch by constraint type (json, regex, ebnf,
  structural_tag), no-constraint requests, no-backend error, cache hits,
  cached invalid grammar abort
- abort: single abort, abort all, future cancellation
- get_ready_grammar_requests: future completion, invalid grammar handling,
  timeout with max poll iterations, aborted request handling, returned
  requests left queued for the caller to move

Usage:
    python -m pytest test_grammar_manager.py -v
"""

import os
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from xgrammar import TokenizerInfo, VocabType

from sglang.srt.constrained import reasoner_grammar_backend
from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.constrained.reasoner_grammar_backend import (
    ReasonerGrammarBackend,
    ReasonerGrammarObject,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Tool
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)
from sglang.srt.parser.reasoning_parser import (
    InklingDetector,
    MistralDetector,
    ReasoningParser,
)
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.sampling.sampling_params import (
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    REQUEST_REASONING_GATED_EBNF_KEY,
    REQUEST_REASONING_IN_GRAMMAR_KEY,
    REQUEST_REASONING_OPEN_KEY,
    SamplingParams,
    set_request_reasoning_gated_ebnf,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import enter_override, enter_scope

register_cpu_ci(9, "base-a-test-cpu")


register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")


def _make_scheduler(grammar_backend_name="none", skip_tokenizer=False):
    """Create a mock scheduler and publish its configuration and placement.

    The caller must reset the context during teardown.
    """
    reset_context()
    server_args = ServerArgs(
        model_path="dummy",
        grammar_backend=grammar_backend_name,
        skip_tokenizer_init=skip_tokenizer,
        reasoning_parser=None,
        constrained_json_whitespace_pattern=None,
        constrained_json_disable_any_whitespace=False,
    )
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=0),
    )
    scheduler = MagicMock()
    scheduler.server_args = server_args
    scheduler.model_config.request_selectable_think_end_id_sequences = None

    # Distributed group mocks
    scheduler.dp_tp_cpu_group = MagicMock()
    scheduler.dp_tp_group.world_size = 1
    scheduler.dp_tp_group.first_rank = 0
    scheduler.dp_tp_group.is_first_rank = True
    scheduler.pp_group = None

    return scheduler


def _make_req(
    json_schema=None,
    regex=None,
    ebnf=None,
    structural_tag=None,
    rid="req-1",
    custom_params=None,
):
    """Create a mock request with sampling params."""
    req = MagicMock(rid=rid, owner_list=None)
    req.sampling_params.json_schema = json_schema
    req.sampling_params.regex = regex
    req.sampling_params.ebnf = ebnf
    req.sampling_params.ebnf_full_assistant = False
    req.sampling_params.structural_tag = structural_tag
    req.sampling_params.custom_params = custom_params
    req.require_reasoning = False
    req.grammar = None
    req.grammar_key = None
    req.grammar_wait_ct = 0
    req.finished.return_value = False
    return req


_INKLING_VOCAB_SIZE = max(INKLING_SPECIAL_TOKEN_IDS.values()) + 1


def _make_strict_inkling_backend(max_think_tokens):
    vocab = [""] * _INKLING_VOCAB_SIZE
    for token_id in range(128):
        vocab[token_id] = chr(token_id)
    for token, token_id in INKLING_SPECIAL_TOKEN_IDS.items():
        vocab[token_id] = token
    info = TokenizerInfo(
        vocab, stop_token_ids=[INKLING_SPECIAL_TOKEN_IDS[CONTENT_MODEL_END_SAMPLING]]
    )
    tokenizer = SimpleNamespace(init_xgrammar=lambda: (info, None))
    with patch.dict(os.environ, {"SGLANG_MAX_THINK_TOKENS": str(max_think_tokens)}):
        return ReasonerGrammarBackend(
            XGrammarGrammarBackend(tokenizer, _INKLING_VOCAB_SIZE),
            SimpleNamespace(detector=InklingDetector()),
            tokenizer,
            enable_strict_thinking=True,
        )


def _token_allowed(grammar, token_id, vocab_size=_INKLING_VOCAB_SIZE):
    mask = grammar.allocate_vocab_mask(vocab_size, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)


# Mistral's [THINK] and [/THINK] are single control tokens after the ASCII range.
_MISTRAL_VOCAB = [chr(token_id) for token_id in range(128)] + [
    "[THINK]",
    "[/THINK]",
    "</s>",
]
_MISTRAL_THINK, _MISTRAL_END_THINK, _MISTRAL_EOS = 128, 129, 130


def _make_mistral_backend():
    info = TokenizerInfo(_MISTRAL_VOCAB, stop_token_ids=[_MISTRAL_EOS])
    tokenizer = SimpleNamespace(
        init_xgrammar=lambda: (info, None),
        convert_tokens_to_ids=_MISTRAL_VOCAB.index,
        convert_ids_to_tokens=_MISTRAL_VOCAB.__getitem__,
    )
    return ReasonerGrammarBackend(
        XGrammarGrammarBackend(tokenizer, len(_MISTRAL_VOCAB)),
        SimpleNamespace(detector=MistralDetector()),
        tokenizer,
    )


class TestGrammarManagerInit(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test GrammarManager initialization."""

    def test_init_skip_tokenizer(self):
        scheduler = _make_scheduler(skip_tokenizer=True)
        mgr = GrammarManager(scheduler)
        self.assertIsNone(mgr.grammar_backend)

    @patch("sglang.srt.constrained.grammar_manager.create_grammar_backend")
    def test_len_and_has_waiting(self, mock_create):
        mock_create.return_value = None
        scheduler = _make_scheduler()
        mgr = GrammarManager(scheduler)
        self.assertEqual(len(mgr), 0)
        self.assertFalse(mgr.has_waiting_grammars())

    @patch("sglang.srt.constrained.grammar_manager.create_grammar_backend")
    def test_clear_no_backend(self, mock_create):
        mock_create.return_value = None
        scheduler = _make_scheduler()
        mgr = GrammarManager(scheduler)
        mgr.clear()  # Should not raise


class TestProcessReqWithGrammar(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test process_req_with_grammar dispatch and caching."""

    def _make_mgr(self):
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = MagicMock(spec=BaseGrammarBackend)
        mgr.grammar_backend.get_request_grammar_key.side_effect = lambda key, **_: key
        return mgr

    def test_no_constraint_returns_false(self):
        mgr = self._make_mgr()
        req = _make_req()  # No constraints
        result = mgr.process_req_with_grammar(req)
        self.assertFalse(result)
        self.assertEqual(len(mgr.grammar_queue), 0)

    def test_json_schema_cache_miss(self):
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(json_schema='{"type": "object"}')
        result = mgr.process_req_with_grammar(req)

        self.assertTrue(result)
        self.assertEqual(len(mgr.grammar_queue), 1)
        self.assertEqual(req.grammar_key, ("json", '{"type": "object"}'))

    def test_regex_cache_miss(self):
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(regex="[a-z]+")
        result = mgr.process_req_with_grammar(req)

        self.assertTrue(result)
        self.assertEqual(req.grammar_key, ("regex", "[a-z]+"))

    def test_backend_specializes_the_key_from_the_request(self):
        """The backend may pick a grammar variant from the prompt and the thinking
        budget; that key, not the sampling-param key, is looked up and cached."""
        mgr = self._make_mgr()
        mgr.grammar_backend.get_request_grammar_key.side_effect = lambda key, **_: (
            key[0] + ":variant",
            key[1],
        )
        mgr.grammar_backend.get_cached_or_future_value.return_value = (Future(), False)

        req = _make_req(regex="[a-z]+", custom_params={"thinking_budget": 3})
        req.origin_input_ids = [1, 2, 3]
        mgr.process_req_with_grammar(req)

        mgr.grammar_backend.get_request_grammar_key.assert_called_once_with(
            ("regex", "[a-z]+"),
            input_ids=[1, 2, 3],
            thinking_budget=3,
            answer_frame=None,
        )
        mgr.grammar_backend.get_cached_or_future_value.assert_called_once_with(
            ("regex:variant", "[a-z]+"), False
        )
        self.assertEqual(req.grammar_key, ("regex:variant", "[a-z]+"))

    def test_ebnf_cache_miss(self):
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        for full_assistant, key_type in (
            (False, "ebnf"),
            (True, "full_assistant_ebnf"),
        ):
            with self.subTest(full_assistant=full_assistant):
                req = _make_req(ebnf='root ::= "hello"')
                req.sampling_params.ebnf_full_assistant = full_assistant
                result = mgr.process_req_with_grammar(req)
                self.assertTrue(result)
                self.assertEqual(req.grammar_key, (key_type, 'root ::= "hello"'))

    def test_reasoning_gated_variant_needs_a_gating_backend(self):
        """A whole-turn EBNF yields to its post-reasoning variant only on a
        backend that ends the reasoning at the token ids, and only for output
        that opens in the reasoning; anywhere else the grammar must keep
        describing the reasoning itself."""
        mgr = self._make_mgr()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (Future(), False)
        whole, gated = 'root ::= "whole"', 'root ::= "gated"'
        for gates, reasoning, full_assistant, expected in (
            (True, True, True, ("ebnf", gated)),
            (False, True, True, ("full_assistant_ebnf", whole)),
            (True, False, True, ("full_assistant_ebnf", whole)),
            (True, True, False, ("ebnf", whole)),
        ):
            with self.subTest(
                gates=gates, reasoning=reasoning, full_assistant=full_assistant
            ):
                mgr.grammar_backend.gates_reasoning_by_token_ids = gates
                req = _make_req(
                    ebnf=whole,
                    custom_params={REQUEST_REASONING_GATED_EBNF_KEY: gated},
                )
                req.sampling_params.ebnf_full_assistant = full_assistant
                req.require_reasoning = reasoning
                mgr.process_req_with_grammar(req)
                self.assertEqual(req.grammar_key, expected)

    def test_structural_tag_cache_miss(self):
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(structural_tag='{"structures": [], "triggers": []}')
        result = mgr.process_req_with_grammar(req)

        self.assertTrue(result)
        self.assertEqual(
            req.grammar_key,
            ("structural_tag", '{"structures": [], "triggers": []}'),
        )

    def test_falsy_structural_tag_still_resolves_a_key(self):
        """The selection chain must cover every value the entry condition admits.
        A falsy-but-set constraint used to match no branch and hit the key lookup
        with nothing assigned.
        """
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(structural_tag="")
        result = mgr.process_req_with_grammar(req)

        self.assertTrue(result)
        self.assertEqual(req.grammar_key, ("structural_tag", ""))

    def test_cache_hit_returns_false(self):
        """Cache hit should NOT add to grammar queue."""
        mgr = self._make_mgr()
        grammar_obj = MagicMock(spec=BaseGrammarObject)
        mgr.grammar_backend.get_cached_or_future_value.return_value = (
            grammar_obj,
            True,
        )

        req = _make_req(json_schema='{"type": "object"}')
        result = mgr.process_req_with_grammar(req)

        self.assertFalse(result)
        self.assertEqual(len(mgr.grammar_queue), 0)
        self.assertIs(req.grammar, grammar_obj)

    def test_cache_hit_invalid_grammar_aborts(self):
        """Cache hit with InvalidGrammarObject should abort the request."""
        mgr = self._make_mgr()
        invalid = InvalidGrammarObject("bad schema")
        mgr.grammar_backend.get_cached_or_future_value.return_value = (invalid, True)

        req = _make_req(json_schema="bad")
        result = mgr.process_req_with_grammar(req)

        self.assertFalse(result)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("bad schema", req.set_finish_with_abort.call_args[0][0])

    def test_no_backend_aborts(self):
        """No grammar backend should abort request."""
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = None

        req = _make_req(json_schema='{"type": "object"}')
        result = mgr.process_req_with_grammar(req)

        self.assertFalse(result)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("not supported", req.set_finish_with_abort.call_args[0][0])

    def test_json_takes_priority_over_other_constraints(self):
        """When json_schema is set, it should be used regardless of other fields."""
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(json_schema='{"type": "object"}', regex="[a-z]+")
        mgr.process_req_with_grammar(req)
        self.assertEqual(req.grammar_key, ("json", '{"type": "object"}'))

    def test_require_reasoning_forwarded_to_backend(self):
        """require_reasoning from the request should be passed to the backend."""
        mgr = self._make_mgr()
        grammar_obj = MagicMock(spec=BaseGrammarObject)
        mgr.grammar_backend.get_cached_or_future_value.return_value = (
            grammar_obj,
            True,
        )

        req = _make_req(json_schema="schema")
        req.require_reasoning = True
        mgr.process_req_with_grammar(req)

        mgr.grammar_backend.get_cached_or_future_value.assert_called_once_with(
            ("json", "schema"), True
        )

    def test_has_waiting_grammars_after_enqueue(self):
        mgr = self._make_mgr()
        future = Future()
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        self.assertFalse(mgr.has_waiting_grammars())
        req = _make_req(json_schema="schema")
        mgr.process_req_with_grammar(req)
        self.assertTrue(mgr.has_waiting_grammars())
        self.assertEqual(len(mgr), 1)

    def test_cache_hit_applies_request_thinking_budget(self):
        mgr = self._make_mgr()
        grammar_obj = ReasonerGrammarObject(
            grammar=None, think_end_ids=[0], max_think_tokens=99
        )
        mgr.grammar_backend.get_cached_or_future_value.return_value = (
            grammar_obj,
            True,
        )

        req = _make_req(
            json_schema="schema",
            custom_params={"thinking_budget": 7},
        )
        mgr.process_req_with_grammar(req)

        self.assertEqual(req.grammar.max_think_tokens, 7)

    def test_cache_hit_applies_only_request_selected_terminator(self):
        mgr = self._make_mgr()
        mgr.scheduler.model_config.request_selectable_think_end_id_sequences = [
            [2, 3],
            [8, 9],
        ]
        grammar_obj = ReasonerGrammarObject(
            grammar=None,
            think_end_ids=[2, 3],
        )
        grammar_obj.maybe_init_reasoning(True)
        mgr.grammar_backend.get_cached_or_future_value.return_value = (
            grammar_obj,
            True,
        )

        req = _make_req(
            json_schema="schema",
            custom_params={REQUEST_REASONING_END_TOKEN_IDS_KEY: [8, 9]},
        )
        req.require_reasoning = True
        mgr.process_req_with_grammar(req)

        self.assertEqual(req.grammar.think_end_ids, (8, 9))

        for token_id in (2, 3):
            req.grammar.accept_token(token_id)
        self.assertTrue(req.grammar._is_thinking())

        for token_id in (8, 9):
            req.grammar.accept_token(token_id)
        self.assertTrue(req.grammar._is_generation())

    def test_cache_hit_applies_only_a_request_reasoning_in_grammar(self):
        for value, expected in ((True, True), ("true", False)):
            with self.subTest(value=value):
                mgr = self._make_mgr()
                grammar_obj = ReasonerGrammarObject(
                    grammar=MagicMock(), think_end_ids=[7]
                )
                grammar_obj.maybe_init_reasoning(True)
                mgr.grammar_backend.get_cached_or_future_value.return_value = (
                    grammar_obj,
                    True,
                )

                req = _make_req(
                    structural_tag="tag",
                    custom_params={REQUEST_REASONING_IN_GRAMMAR_KEY: value},
                )
                req.require_reasoning = True
                mgr.process_req_with_grammar(req)

                self.assertIs(req.grammar.reasoning_in_grammar, expected)

    def test_strict_reasoning_grammar_applies_request_thinking_budget(self):
        mgr = self._make_mgr()
        mgr._enable_strict_thinking = True
        grammar_obj = ReasonerGrammarObject(
            grammar=None, think_end_ids=[0], max_think_tokens=99
        )
        mgr.grammar_backend.init_strict_reasoning_grammar.return_value = grammar_obj

        req = _make_req(custom_params={"thinking_budget": 3})
        req.require_reasoning = True
        mgr.process_req_with_grammar(req)

        self.assertIs(req.grammar, grammar_obj)
        self.assertEqual(req.grammar.max_think_tokens, 3)


class TestAbortRequests(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test grammar queue abort handling."""

    def _make_mgr_with_queue(self):
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = MagicMock(spec=BaseGrammarBackend)
        return mgr

    def test_abort_by_rid_prefix(self):
        mgr = self._make_mgr_with_queue()
        req = _make_req(rid="req-123")
        future = MagicMock(spec=Future)
        req.grammar = future
        move([req], mgr.grammar_queue)

        abort_req = AbortReq(rid="req-123", abort_all=False)

        mgr.grammar_queue.abort(abort_req)
        future.cancel.assert_called_once()
        req.set_finish_with_abort.assert_called_once()

    def test_abort_non_matching_rid(self):
        mgr = self._make_mgr_with_queue()
        req = _make_req(rid="req-999")
        req.grammar = MagicMock(spec=Future)
        move([req], mgr.grammar_queue)

        abort_req = AbortReq(rid="req-123", abort_all=False)

        mgr.grammar_queue.abort(abort_req)
        req.set_finish_with_abort.assert_not_called()

    def test_abort_all(self):
        mgr = self._make_mgr_with_queue()
        reqs = []
        for i in range(3):
            req = _make_req(rid=f"req-{i}")
            req.grammar = MagicMock(spec=Future)
            move([req], mgr.grammar_queue)
            reqs.append(req)

        abort_req = AbortReq(rid="", abort_all=True)

        mgr.grammar_queue.abort(abort_req)
        for req in reqs:
            req.set_finish_with_abort.assert_called_once()

    def test_abort_empty_queue(self):
        """Aborting on an empty queue should not raise."""
        mgr = self._make_mgr_with_queue()
        abort_req = AbortReq(rid="", abort_all=True)
        mgr.grammar_queue.abort(abort_req)  # Should not raise

    def test_abort_prefix_match(self):
        """rid.startswith means prefix matching, not exact matching."""
        mgr = self._make_mgr_with_queue()
        req = _make_req(rid="req-123-suffix")
        req.grammar = MagicMock(spec=Future)
        move([req], mgr.grammar_queue)

        abort_req = AbortReq(rid="req-123", abort_all=False)

        mgr.grammar_queue.abort(abort_req)
        req.set_finish_with_abort.assert_called_once()


class TestGetReadyGrammarRequests(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test get_ready_grammar_requests polling and result handling."""

    def _make_mgr(self):
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = MagicMock(spec=BaseGrammarBackend)
        # Use very short poll interval for tests
        mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.01
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 3
        return mgr

    def test_ready_future_returns_req(self):
        mgr = self._make_mgr()

        grammar_obj = MagicMock(spec=BaseGrammarObject)
        grammar_obj.copy.return_value = grammar_obj
        future = Future()
        future.set_result(grammar_obj)

        req = _make_req(json_schema="schema")
        req.grammar = future
        req.grammar_key = ("json", "schema")
        move([req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], req)
        self.assertIs(req.grammar, grammar_obj)
        # Cache should be set
        mgr.grammar_backend.set_cache.assert_called_once()
        # The caller moves it out of the queue.
        self.assertEqual(list(mgr.grammar_queue), [req])

    def test_invalid_grammar_aborts_req(self):
        mgr = self._make_mgr()

        invalid = InvalidGrammarObject("compile error")
        invalid_copy = InvalidGrammarObject("compile error")
        invalid.copy = MagicMock(return_value=invalid_copy)
        future = Future()
        future.set_result(invalid)

        req = _make_req(json_schema="bad")
        req.grammar = future
        req.grammar_key = ("json", "bad")
        move([req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 1)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("compile error", req.set_finish_with_abort.call_args[0][0])
        mgr.grammar_backend.set_cache.assert_called_once_with(
            ("json", "bad"), invalid_copy
        )

    def test_aborted_req_is_returned(self):
        mgr = self._make_mgr()

        req = _make_req(json_schema="schema")
        req.finished.return_value = True  # Already aborted
        req.grammar = None
        move([req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()
        self.assertEqual(result, [req])

    def test_timeout_aborts_req(self):
        mgr = self._make_mgr()
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 1

        future = Future()  # Never completes
        req = _make_req(json_schema="slow")
        req.grammar = future
        req.grammar_key = ("json", "slow")
        req.grammar_wait_ct = 0
        move([req], mgr.grammar_queue)

        # First call: not ready, increments wait_ct to 1 (== max_poll)
        result = mgr.get_ready_grammar_requests()
        # Should timeout and abort
        self.assertEqual(len(result), 1)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("timed out", req.set_finish_with_abort.call_args[0][0])

    def test_timeout_does_not_poison_cache(self):
        """A grammar that times out once must not abort later requests with the same schema."""
        mgr = self._make_mgr()
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 1
        backend = BaseGrammarBackend()
        # Compiles never finish, so every request for the key times out.
        backend.executor = MagicMock()
        backend.executor.submit.side_effect = lambda *args: Future()
        mgr.grammar_backend = backend

        req1 = _make_req(json_schema="slow", rid="r1")
        self.assertTrue(mgr.process_req_with_grammar(req1))
        mgr.get_ready_grammar_requests()
        req1.set_finish_with_abort.assert_called_once()
        self.assertIn("timed out", req1.set_finish_with_abort.call_args[0][0])

        req2 = _make_req(json_schema="slow", rid="r2")
        self.assertTrue(mgr.process_req_with_grammar(req2))
        req2.set_finish_with_abort.assert_not_called()

    def test_pending_future_stays_in_queue(self):
        """Futures that aren't done stay in the queue."""
        mgr = self._make_mgr()
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 100  # High to avoid timeout

        future = Future()  # Never completes
        req = _make_req(json_schema="pending")
        req.grammar = future
        req.grammar_key = ("json", "pending")
        req.grammar_wait_ct = 0
        move([req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 0)
        self.assertEqual(len(mgr.grammar_queue), 1)
        self.assertEqual(req.grammar_wait_ct, 1)

    def test_mixed_ready_and_pending(self):
        mgr = self._make_mgr()
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 100

        # Ready request
        grammar_obj = MagicMock(spec=BaseGrammarObject)
        grammar_obj.copy.return_value = grammar_obj
        done_future = Future()
        done_future.set_result(grammar_obj)
        ready_req = _make_req(json_schema="ready", rid="r1")
        ready_req.grammar = done_future
        ready_req.grammar_key = ("json", "ready")

        # Pending request
        pending_future = Future()
        pending_req = _make_req(json_schema="pending", rid="r2")
        pending_req.grammar = pending_future
        pending_req.grammar_key = ("json", "pending")
        pending_req.grammar_wait_ct = 0

        move([ready_req, pending_req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], ready_req)
        self.assertIn(pending_req, mgr.grammar_queue)

    def test_empty_queue(self):
        """get_ready_grammar_requests on empty queue should return empty list."""
        mgr = self._make_mgr()
        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 0)
        self.assertEqual(len(mgr.grammar_queue), 0)

    def test_progressive_timeout(self):
        """Request with partial wait_ct should timeout after remaining iterations."""
        mgr = self._make_mgr()
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 3

        future = Future()  # Never completes
        req = _make_req(json_schema="slow")
        req.grammar = future
        req.grammar_key = ("json", "slow")
        req.grammar_wait_ct = 2  # Already waited 2 iterations
        move([req], mgr.grammar_queue)

        # wait_ct increments to 3 (== max), should timeout
        result = mgr.get_ready_grammar_requests()
        self.assertEqual(len(result), 1)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("timed out", req.set_finish_with_abort.call_args[0][0])

    def test_ready_future_applies_request_budget_without_polluting_cache(self):
        mgr = self._make_mgr()

        grammar_obj = ReasonerGrammarObject(
            grammar=None, think_end_ids=[0], max_think_tokens=99
        )
        future = Future()
        future.set_result(grammar_obj)

        req = _make_req(json_schema="schema", custom_params={"thinking_budget": 4})
        req.grammar = future
        req.grammar_key = ("json", "schema")
        move([req], mgr.grammar_queue)

        result = mgr.get_ready_grammar_requests()

        self.assertEqual(len(result), 1)
        self.assertEqual(req.grammar.max_think_tokens, 4)
        cached_key, cached_value = mgr.grammar_backend.set_cache.call_args[0]
        self.assertEqual(cached_key, ("json", "schema"))
        self.assertEqual(cached_value.max_think_tokens, 99)

    @patch("sglang.srt.constrained.grammar_manager.torch.distributed.all_gather_object")
    def test_multi_rank_sync_intersects_ready_unions_failed(self, mock_all_gather):
        """With multiple ranks, ready = intersection, failed = union."""
        mgr = self._make_mgr()
        mgr.grammar_sync_size = 2  # Enable multi-rank path

        # Two requests: idx 0 ready on both ranks, idx 1 ready only on rank 0
        grammar_obj = MagicMock(spec=BaseGrammarObject)
        grammar_obj.copy.return_value = grammar_obj
        done_future = Future()
        done_future.set_result(grammar_obj)

        req0 = _make_req(json_schema="s0", rid="r0")
        req0.grammar = done_future
        req0.grammar_key = ("json", "s0")

        pending_future = Future()
        req1 = _make_req(json_schema="s1", rid="r1")
        req1.grammar = pending_future
        req1.grammar_key = ("json", "s1")
        req1.grammar_wait_ct = 0

        move([req0, req1], mgr.grammar_queue)
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 100

        # Simulate all_gather: rank 0 has {0} ready, rank 1 has {0,1} ready
        def fake_all_gather(output_list, _obj, group=None):  # noqa: ARG001
            output_list[0] = ({0}, set())  # rank 0: only idx 0 ready
            output_list[1] = ({0, 1}, set())  # rank 1: both ready

        mock_all_gather.side_effect = fake_all_gather

        result = mgr.get_ready_grammar_requests()
        # Intersection of ready: {0} ∩ {0,1} = {0}
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], req0)
        self.assertIn(req1, mgr.grammar_queue)

    @patch("sglang.srt.constrained.grammar_manager.torch.distributed.all_gather_object")
    def test_multi_rank_sync_unions_failed(self, mock_all_gather):
        """Failed requests from any rank should be unioned."""
        mgr = self._make_mgr()
        mgr.grammar_sync_size = 2
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 1

        pending_future = Future()  # Never completes
        req = _make_req(json_schema="slow", rid="r0")
        req.grammar = pending_future
        req.grammar_key = ("json", "slow")
        req.grammar_wait_ct = 0

        move([req], mgr.grammar_queue)

        # Simulate: rank 0 has no ready and idx 0 failed, rank 1 has no ready/failed
        def fake_all_gather(output_list, _obj, group=None):  # noqa: ARG001
            output_list[0] = (set(), {0})  # rank 0: idx 0 timed out
            output_list[1] = (set(), set())  # rank 1: nothing

        mock_all_gather.side_effect = fake_all_gather

        result = mgr.get_ready_grammar_requests()
        # Union of failed: {} ∪ {0} = {0}
        self.assertEqual(len(result), 1)
        req.set_finish_with_abort.assert_called_once()
        self.assertIn("timed out", req.set_finish_with_abort.call_args[0][0])


class _FakePPSendWork:
    def __init__(self):
        self.waited = False
        self.work = self

    def wait(self):
        self.waited = True


class _FakePPGroup:
    def __init__(self, recv_data=None):
        self.recv_data = recv_data
        self.recv_calls = []
        self.send_calls = []
        self.sent_works = []

    def recv_object(self, *, src, tag):
        self.recv_calls.append((src, tag))
        return self.recv_data

    def send_object(self, data, *, dst, async_send, tag):
        self.send_calls.append((data, dst, async_send, tag))
        work = _FakePPSendWork()
        self.sent_works.append(work)
        return [work]


class TestGrammarManagerPPSync(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test PP synchronization of grammar ready/failed indexes."""

    def _make_mgr_for_pp(self, pp_rank, pp_size, pp_group, pp_async_batch_depth=0):
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        # Override ranks after the server-args override rebuilds the config bags.
        enter_scope(
            self,
            get_parallel().override(
                pp_size=pp_size,
                pp_rank=pp_rank,
                pp_async_batch_depth=pp_async_batch_depth,
            ),
        )
        scheduler.pp_group = pp_group
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = MagicMock(spec=BaseGrammarBackend)
        return mgr

    def test_pp0_sends_ready_failed_without_recv(self):
        pp_group = _FakePPGroup()
        mgr = self._make_mgr_for_pp(pp_rank=0, pp_size=3, pp_group=pp_group)

        data = mgr._pp_sync_ready_failed({1}, {3})

        self.assertEqual(data, ({1}, {3}))
        self.assertEqual(pp_group.recv_calls, [])
        self.assertEqual(
            pp_group.send_calls,
            [(({1}, {3}), 1, True, P2PTag.GRAMMAR_PP_SYNC)],
        )

    def test_middle_pp_rank_receives_and_forwards_pp0_result(self):
        pp0_data = ({1, 2}, {4})
        pp_group = _FakePPGroup(recv_data=pp0_data)
        mgr = self._make_mgr_for_pp(pp_rank=1, pp_size=3, pp_group=pp_group)

        data = mgr._pp_sync_ready_failed(set(), set())

        self.assertEqual(data, pp0_data)
        self.assertEqual(pp_group.recv_calls, [(0, P2PTag.GRAMMAR_PP_SYNC)])
        self.assertEqual(
            pp_group.send_calls,
            [(pp0_data, 2, True, P2PTag.GRAMMAR_PP_SYNC)],
        )

    def test_last_pp_rank_receives_without_forwarding(self):
        pp0_data = ({0}, {2})
        pp_group = _FakePPGroup(recv_data=pp0_data)
        mgr = self._make_mgr_for_pp(pp_rank=2, pp_size=3, pp_group=pp_group)

        data = mgr._pp_sync_ready_failed(set(), set())

        self.assertEqual(data, pp0_data)
        self.assertEqual(pp_group.recv_calls, [(1, P2PTag.GRAMMAR_PP_SYNC)])
        self.assertEqual(pp_group.send_calls, [])

    def test_pp_sync_waits_sends_only_behind_the_pipeline_depth(self):
        """The forwards of a sync stay un-waited for pp_size + pp_async_batch_depth
        syncs; waiting at every sync tied each rank's round to the next rank's
        (the lock-step of #45351)."""
        pp_group = _FakePPGroup()
        mgr = self._make_mgr_for_pp(
            pp_rank=0, pp_size=2, pp_group=pp_group, pp_async_batch_depth=1
        )
        for _ in range(3):
            mgr._pp_sync_ready_failed({1}, set())
        self.assertEqual([w.waited for w in pp_group.sent_works], [False] * 3)

        mgr._pp_sync_ready_failed({1}, set())
        self.assertEqual(
            [w.waited for w in pp_group.sent_works], [True, False, False, False]
        )


class TestStrictReasoningPaths(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    """Test _enable_strict_thinking code paths in GrammarManager."""

    def _make_mgr(self):
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = MagicMock(spec=BaseGrammarBackend)
        mgr._enable_strict_thinking = True
        return mgr

    def test_strict_unconstrained_request_gets_strict_grammar(self):
        """Request without json_schema/regex/ebnf should get strict-only grammar."""
        mgr = self._make_mgr()
        grammar_obj = MagicMock()
        mgr.grammar_backend.init_strict_reasoning_grammar.return_value = grammar_obj

        req = _make_req()  # No constraint
        req.require_reasoning = True
        result = mgr.process_req_with_grammar(req)

        self.assertFalse(result)  # Not added to grammar queue
        self.assertIs(req.grammar, grammar_obj)
        mgr.grammar_backend.init_strict_reasoning_grammar.assert_called_once_with(True)

    def test_strict_unconstrained_no_reasoning_flag(self):
        """Unconstrained request with require_reasoning=False still gets strict grammar."""
        mgr = self._make_mgr()
        grammar_obj = MagicMock()
        mgr.grammar_backend.init_strict_reasoning_grammar.return_value = grammar_obj

        req = _make_req()
        req.require_reasoning = False
        mgr.process_req_with_grammar(req)

        self.assertIs(req.grammar, grammar_obj)
        mgr.grammar_backend.init_strict_reasoning_grammar.assert_called_once_with(False)

    def test_strict_unconstrained_none_grammar_is_fine(self):
        """If init_strict_reasoning_grammar returns None, req.grammar stays None."""
        mgr = self._make_mgr()
        mgr.grammar_backend.init_strict_reasoning_grammar.return_value = None

        req = _make_req()
        req.require_reasoning = True
        mgr.process_req_with_grammar(req)

        self.assertIsNone(req.grammar)

    def _serve_inkling_regex(self, mgr, budget):
        params = None if budget is None else {"thinking_budget": budget}
        req = _make_req(regex="yes", custom_params=params)
        req.require_reasoning = True
        req.origin_input_ids = []
        compiled = mgr.process_req_with_grammar(req)
        if compiled:
            # As the scheduler does, which moves the ready requests to waiting.
            move(mgr.get_ready_grammar_requests(), IndexedReqList(ListKind.WAITING))
        return compiled, req.grammar

    def _thinking_tokens_allowed(self, grammar, limit=16):
        ids = INKLING_SPECIAL_TOKEN_IDS
        for token_id in [ids[MESSAGE_MODEL], ids[CONTENT_THINKING]]:
            grammar.accept_token(token_id)
        count = 0
        while count < limit and _token_allowed(grammar, ord("x")):
            grammar.accept_token(ord("x"))
            count += 1
        self.assertTrue(_token_allowed(grammar, ids[END_MESSAGE]))
        return count

    def test_inkling_constraint_caps_thinking_at_the_request_budget(self):
        """An Inkling constraint compiles to a framed grammar, not a reasoning
        wrapper; the request's thinking budget must still cap its thinking message,
        both when compiled for the request and when served from the cache."""
        mgr = self._make_mgr()
        mgr.grammar_backend = _make_strict_inkling_backend(max_think_tokens=10)
        mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 5
        served = [self._serve_inkling_regex(mgr, budget) for budget in (3, 3, 12)]
        self.assertEqual([compiled for compiled, _ in served], [True, False, True])
        self.assertEqual(
            [self._thinking_tokens_allowed(grammar) for _, grammar in served],
            [3, 3, 12],
        )

    def test_inkling_budget_variants_stay_bounded(self):
        """Equivalent budgets share one cached frame and only recent budget variants
        stay cached; an evicted budget recompiles with its exact cap."""
        mgr = self._make_mgr()
        mgr.grammar_backend = _make_strict_inkling_backend(max_think_tokens=10)
        mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 5
        budgets = [0, 1, 2, 3, 4, 5, 6, 12, None, 10, -1, -2, 0]
        with patch.object(reasoner_grammar_backend, "_BUDGET_VARIANT_CACHE_SIZE", 4):
            served = [self._serve_inkling_regex(mgr, budget) for budget in budgets]
        self.assertEqual(
            [compiled for compiled, _ in served],
            [True] * 9 + [False, True, False, True],
        )
        self.assertEqual(
            [self._thinking_tokens_allowed(grammar) for _, grammar in served],
            [0, 1, 2, 3, 4, 5, 6, 12, 10, 10, 16, 16, 0],
        )
        self.assertEqual(len(mgr.grammar_backend.cache), 1 + 4)

    def test_strict_constrained_request_uses_normal_dispatch(self):
        """Request with json_schema should go through normal dispatch, not strict path."""
        mgr = self._make_mgr()
        future = MagicMock(spec=Future)
        mgr.grammar_backend.get_cached_or_future_value.return_value = (future, False)

        req = _make_req(json_schema='{"type": "object"}')
        req.require_reasoning = True
        result = mgr.process_req_with_grammar(req)

        self.assertTrue(result)  # Added to grammar queue
        mgr.grammar_backend.init_strict_reasoning_grammar.assert_not_called()

    def test_strict_not_set_skips_strict_path(self):
        """When _enable_strict_thinking=False, unconstrained requests get no grammar."""
        mgr = self._make_mgr()
        mgr._enable_strict_thinking = False

        req = _make_req()
        req.require_reasoning = True
        mgr.process_req_with_grammar(req)

        self.assertIsNone(req.grammar)
        mgr.grammar_backend.init_strict_reasoning_grammar.assert_not_called()

    def test_future_exception_creates_invalid_grammar(self):
        """Future.result() raising should create InvalidGrammarObject, not crash."""
        mgr = self._make_mgr()

        future = Future()
        future.set_exception(RuntimeError("compilation failed"))

        req = _make_req(json_schema='{"type": "object"}')
        req.require_reasoning = True
        req.grammar = future
        req.grammar_key = ("json", '{"type": "object"}')
        move([req], mgr.grammar_queue)

        mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.001
        result = mgr.get_ready_grammar_requests()

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0].grammar, InvalidGrammarObject)
        req.set_finish_with_abort.assert_called_once()


class TestGlm47ToolGrammarReasoningEnd(unittest.TestCase):
    """The glm47 tool grammar must end the reasoning only at the `</think>` token.

    Its whole-turn EBNF matched the end of thinking as text, and the reasoning
    grammar backend passed that grammar through unwrapped. Reasoning that
    spelled the tag with ordinary tokens then left the reasoning, and the real
    token was rejected for the rest of the turn.
    """

    # Bytes plus single-token GLM markers, so a spelled tag is byte tokens.
    MARKERS = (
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<eop>",
        "<|user|>",
        "<|endoftext|>",
    )

    def setUp(self):
        scheduler = _make_scheduler()
        self.addCleanup(reset_context)
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        self.mgr = GrammarManager(scheduler)
        self.mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.01
        self.ids = {marker: 256 + i for i, marker in enumerate(self.MARKERS)}
        self.vocab = [bytes([i]) for i in range(256)] + [
            marker.encode() for marker in self.MARKERS
        ]
        info = TokenizerInfo(
            self.vocab,
            vocab_type=VocabType.RAW,
            stop_token_ids=[self.ids["<|endoftext|>"]],
        )
        self.tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: (
                [self.ids[text]] if text in self.ids else list(text.encode())
            ),
            init_xgrammar=lambda: (info, None),
        )

    def _sampling_params(self, *, gated=True, custom_params=None):
        # The serving layer's own steps: build the constraint, then the params.
        tool = {
            "type": "function",
            "function": {"name": "alpha", "parameters": {"type": "object"}},
        }
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Call alpha."}],
            tools=[tool],
        )
        chat = OpenAIServingChat.__new__(OpenAIServingChat)
        chat.tool_call_parser = "glm47"
        chat.reasoning_parser = "glm45"
        chat._reasoning_detector = None
        # As with a reasoning parser that splits at the token ids too.
        chat._reasoning_parser_splits_at_token_ids = True
        constraint, build_gated = chat._glm47_tool_constraint(
            request, [Tool.model_validate(tool)], thinking_mode=True
        )
        params = request.to_sampling_params(
            stop=[], model_generation_config={}, tool_call_constraint=constraint
        )
        if custom_params:
            params["custom_params"] = {
                **(params.get("custom_params") or {}),
                **custom_params,
            }
        if gated:
            set_request_reasoning_gated_ebnf(params, build_gated)
        return params

    def _grammar(self, backend, **params_kwargs):
        self.mgr.grammar_backend = backend
        req = _make_req()
        params = self._sampling_params(**params_kwargs)
        req.sampling_params = SamplingParams(**params)
        req.require_reasoning = True
        req.origin_input_ids = [1, 2, 3]
        if self.mgr.process_req_with_grammar(req):
            req.grammar.result(timeout=30)
            # As the scheduler does, which moves the ready requests to waiting.
            move(
                self.mgr.get_ready_grammar_requests(),
                IndexedReqList(ListKind.WAITING),
            )
        return req.grammar

    def _allowed(self, grammar, token):
        mask = grammar.allocate_vocab_mask(len(self.vocab), 1, "cpu")
        grammar.fill_vocab_mask(mask, 0)
        return bool((int(mask[0, token // 32]) >> (token % 32)) & 1)

    def _walk(self, grammar, text_or_ids):
        for token in text_or_ids:
            self.assertTrue(self._allowed(grammar, token), self.vocab[token])
            grammar.accept_token(token)

    def _cases(self):
        think_end = self.ids["</think>"]
        call = (
            [self.ids["<tool_call>"]]
            + list(b"alpha")
            + [self.ids["</tool_call>"], self.ids["<tool_call>"]]
        )
        return think_end, call

    def _reasoner(self, enable_strict_thinking=False):
        return ReasonerGrammarBackend(
            XGrammarGrammarBackend(self.tokenizer, len(self.vocab)),
            ReasoningParser("glm45", stream_reasoning=False),
            self.tokenizer,
            enable_strict_thinking=enable_strict_thinking,
        )

    def test_reasoning_wrapper_applies_to_the_variant_only(self):
        """Pins what the reasoning wrapper changes for the variant: the
        reasoning phase follows the wrapper's rules (free, or strict thinking's
        exclusions and budget), not the whole-turn grammar's."""
        eos, user = self.ids["<|endoftext|>"], self.ids["<|user|>"]
        think_end = self.ids["</think>"]
        budget = {"thinking_budget": 2}
        for strict in (False, True):
            with self.subTest(strict=strict):
                # Whole-turn grammar, unwrapped: it alone constrains the
                # reasoning; strict thinking and the budget do not apply.
                whole = self._grammar(
                    self._reasoner(strict), gated=False, custom_params=budget
                )
                self.assertNotIsInstance(whole, ReasonerGrammarObject)
                self._walk(whole, list(b"abc"))
                self.assertFalse(self._allowed(whole, eos))
                self.assertTrue(self._allowed(whole, ord("d")))

                variant = self._grammar(self._reasoner(strict), custom_params=budget)
                self.assertIsInstance(variant, ReasonerGrammarObject)
                if not strict:
                    # Unconstrained reasoning: EOS and <|user|> are allowed, and
                    # the budget is not enforced without strict thinking.
                    self._walk(variant, list(b"abc"))
                    self.assertTrue(self._allowed(variant, eos))
                    self.assertTrue(self._allowed(variant, user))
                    self.assertTrue(self._allowed(variant, ord("d")))
                    continue
                # Strict thinking: the glm45 exclusions apply, then the budget
                # leaves only the think end.
                self.assertEqual(variant.max_think_tokens, 2)
                self.assertFalse(self._allowed(variant, eos))
                self.assertFalse(self._allowed(variant, user))
                self._walk(variant, list(b"ab"))
                self.assertFalse(self._allowed(variant, ord("c")))
                self.assertTrue(self._allowed(variant, think_end))

    def test_reasoner_backend_ends_reasoning_at_the_token(self):
        reasoner = self._reasoner()
        think_end, call = self._cases()
        for name, tokens, closed in (
            ("real tag", list(b"plan") + [think_end] + call, True),
            (
                "spelled, then real",
                list(b"cite </think> so") + [think_end] + call,
                True,
            ),
            ("spelled only", list(b"cite </think> then answer"), False),
        ):
            with self.subTest(name):
                grammar = self._grammar(reasoner)
                self._walk(grammar, tokens)
                if closed:
                    # The tool-call grammar is active: an undeclared tool is not.
                    self.assertFalse(self._allowed(grammar, ord("b")))
                else:
                    # Still reasoning, so the real tag can still close it.
                    self.assertTrue(self._allowed(grammar, think_end))

    def test_unwrapped_backend_keeps_the_whole_turn_grammar(self):
        """A backend that does not gate the reasoning by token ids (a custom
        one, or none wrapped because the end marker does not encode) still
        gets the grammar that describes the reasoning, as before."""
        think_end, call = self._cases()
        grammar = self._grammar(XGrammarGrammarBackend(self.tokenizer, len(self.vocab)))
        self.assertNotIsInstance(grammar, ReasonerGrammarObject)
        self._walk(grammar, list(b"plan</think>") + call)
        self.assertFalse(self._allowed(grammar, ord("b")))


class TestContinuedReasoningGrammar(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _serve_json(self, mgr, continued):
        params = {REQUEST_REASONING_OPEN_KEY: True} if continued else None
        req = _make_req(json_schema='{"type": "object"}', custom_params=params)
        req.require_reasoning = True
        req.origin_input_ids = []
        if mgr.process_req_with_grammar(req):
            mgr.get_ready_grammar_requests()
        return req.grammar

    def _allowed(self, grammar, token):
        token_id = token if isinstance(token, int) else ord(token)
        return _token_allowed(grammar, token_id, vocab_size=len(_MISTRAL_VOCAB))

    def test_continued_reasoning_runs_until_its_closer(self):
        """Bug regression: continuing an assistant message whose [THINK] block is
        still open was constrained like a fresh turn, which must open reasoning or
        start the JSON answer, so the reasoning could neither continue nor close."""
        scheduler = _make_scheduler()
        enter_override(
            self, get_context().override_server_args(skip_tokenizer_init=True)
        )
        mgr = GrammarManager(scheduler)
        mgr.grammar_backend = _make_mistral_backend()
        mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 5
        # Compiled for a continued request, then served from the cache to both kinds.
        for continued in (True, False, True):
            with self.subTest(continued=continued):
                grammar = self._serve_json(mgr, continued)
                if not continued:
                    self.assertTrue(self._allowed(grammar, _MISTRAL_THINK))
                    self.assertTrue(self._allowed(grammar, "{"))
                    self.assertFalse(self._allowed(grammar, "x"))
                    self.assertFalse(self._allowed(grammar, _MISTRAL_END_THINK))
                    continue
                self.assertTrue(self._allowed(grammar, "x"))
                self.assertTrue(self._allowed(grammar, _MISTRAL_END_THINK))
                for token in (ord("x"), _MISTRAL_END_THINK):
                    grammar.accept_token(token)
                self.assertFalse(self._allowed(grammar, "x"))
                self.assertTrue(self._allowed(grammar, "{"))
                grammar.rollback(2)
                self.assertTrue(self._allowed(grammar, "x"))
                self.assertTrue(self._allowed(grammar, _MISTRAL_END_THINK))


if __name__ == "__main__":
    unittest.main()
