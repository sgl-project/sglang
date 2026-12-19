"""Unit tests for srt/sampling/custom_logit_processor.py — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import UocrReqState
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_SPECIAL_TOKEN_IDS,
)
from sglang.srt.sampling.custom_logit_processor import (
    NGRAM_OUTPUT_ONLY_KEY,
    UNCOMMITTED_OUTPUT_IDS_KEY,
    CustomLogitProcessor,
    DeepseekOCRNoRepeatNGramLogitProcessor,
    DeepSeekR1ThinkingBudgetLogitProcessor,
    DisallowedTokensLogitsProcessor,
    InklingThinkingBudgetLogitProcessor,
    Qwen3ThinkingBudgetLogitProcessor,
    _uncommitted_output_ids,
    apply_custom_logit_processor,
    output_ids_with_uncommitted,
)
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_params_pool import SamplingRows
from sglang.test.test_utils import CustomTestCase


# Helper: mock a Req object (used by ThinkingBudget and NGram processors)
def _make_req(
    origin_input_ids=None,
    output_ids=None,
    *,
    eos_token_ids=None,
    tokenizer=None,
    stop_token_ids=None,
):
    req = MagicMock()
    req.origin_input_ids = array("q", origin_input_ids or [])
    req.output_ids = array("q", output_ids or [])
    # A real Req declares these as None; a MagicMock would hand out a Mock.
    req.page_guard_state = None
    req.uocr_doc = None
    req.eos_token_ids = eos_token_ids
    req.tokenizer = tokenizer
    req.sampling_params.stop_token_ids = stop_token_ids
    return req


class TestApplyCustomLogitProcessor(CustomTestCase):
    def test_repeats_request_params_for_each_token(self):
        batch_size = 3
        num_tokens = 2
        params = [{"value": 1.0}, {"value": 2.0}, {"value": 3.0}]

        def processor(logits, custom_params):
            self.assertEqual(
                custom_params, [params[0], params[0], params[2], params[2]]
            )
            for row, param in zip(logits, custom_params, strict=True):
                row.fill_(param["value"])
            return logits

        sampling_info = SamplingBatchInfo(
            temperatures=torch.ones(batch_size, 1),
            top_ps=torch.ones(batch_size),
            top_ks=torch.zeros(batch_size, dtype=torch.int32),
            min_ps=torch.zeros(batch_size),
            vocab_size=4,
            facts=SamplingFacts(custom_logit_processor=True),
            custom_params=params,
            custom_logit_processors=[
                ProcessorRows(
                    processor=processor, rows_host=[0, 2], rows=torch.tensor([0, 2])
                )
            ],
            device="cpu",
        )
        logits = torch.zeros(batch_size * num_tokens, 4)

        apply_custom_logit_processor(logits, sampling_info, rows_per_request=num_tokens)

        expected = torch.tensor(
            [[1.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4, [3.0] * 4, [3.0] * 4]
        )
        self.assertTrue(torch.equal(logits, expected))


class _WriteRowId(CustomLogitProcessor):
    def __call__(self, logits, custom_param_list=None):
        for i, params in enumerate(custom_param_list):
            logits[i, 0] = params["row"]
        return logits


class TestCustomLogitProcessorRows(CustomTestCase):
    def test_a_reordered_batch_keeps_each_row_on_its_own_params(self):
        """Retraction reorders the running batch in keep-preference order, not
        ascending. A row then fed another request's params, so the page guard
        forced or allowed EOS on the wrong document. Covers both the all-rows
        and the gathered-rows path."""
        processor_str = _WriteRowId.to_str()
        exec_context = SimpleNamespace(
            features=SimpleNamespace(enable_custom_logit_processor=True),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        )
        # Row j holds request order[j].
        order = [2, 0, 1]
        for opted_in in ([0, 1, 2], [0, 2]):
            with self.subTest(opted_in=opted_in):
                reqs = [
                    SimpleNamespace(
                        custom_logit_processor=(
                            processor_str if rid in opted_in else None
                        ),
                        grammar=None,
                        return_sampling_mask=False,
                        sampling_params=SimpleNamespace(
                            custom_params={"row": rid},
                            logit_bias=None,
                            sampling_seed=None,
                        ),
                    )
                    for rid in order
                ]
                info = SamplingBatchInfo(vocab_size=4, device="cpu")
                with patch(
                    "sglang.srt.sampling.sampling_batch_info.get_exec",
                    return_value=exec_context,
                ):
                    rows = SamplingRows(**dict.fromkeys(SamplingRows._fields))
                    rows = rows._replace(facts=SamplingFacts())
                    info.set_launch_state(reqs, rows, num_prefill_rows=0)
                logits = torch.full((3, 4), -1.0)
                apply_custom_logit_processor(logits, info)
                want = [float(rid) if rid in opted_in else -1.0 for rid in order]
                self.assertEqual(logits[:, 0].tolist(), want)


# Serialization round-trip
class TestCustomLogitProcessorSerialization(CustomTestCase):
    def test_round_trip_serialization(self):
        """Test serialize then deserialize produces a usable processor."""
        s = DisallowedTokensLogitsProcessor.to_str()
        processor = CustomLogitProcessor.from_str(s)
        self.assertIsInstance(processor, DisallowedTokensLogitsProcessor)


# DisallowedTokensLogitsProcessor
class TestDisallowedTokensLogitsProcessor(CustomTestCase):
    def setUp(self):
        self.processor = DisallowedTokensLogitsProcessor()

    def test_disallowed_tokens_set_to_neg_inf(self):
        """Test that disallowed token positions are set to -inf for all batch items."""
        logits = torch.zeros(2, 10)
        params = [{"token_ids": [2, 5]}, {"token_ids": [2, 5]}]
        result = self.processor(logits, params)
        self.assertTrue(torch.isinf(result[0, 2]) and result[0, 2] < 0)
        self.assertTrue(torch.isinf(result[0, 5]) and result[0, 5] < 0)
        self.assertTrue(torch.isinf(result[1, 2]) and result[1, 2] < 0)

    def test_allowed_tokens_unchanged(self):
        """Test that non-disallowed tokens keep their original logit values."""
        logits = torch.ones(1, 10)
        params = [{"token_ids": [3]}]
        result = self.processor(logits, params)
        self.assertEqual(result[0, 0].item(), 1.0)
        self.assertEqual(result[0, 4].item(), 1.0)
        self.assertTrue(torch.isinf(result[0, 3]) and result[0, 3] < 0)

    def test_mismatched_params_raises(self):
        """Test that mismatched token_ids across batch items raises AssertionError."""
        logits = torch.zeros(2, 10)
        params = [{"token_ids": [1, 2]}, {"token_ids": [3, 4]}]
        with self.assertRaises(AssertionError):
            self.processor(logits, params)


# ThinkingBudgetLogitProcessor (using Qwen3 variant)
class TestThinkingBudgetLogitProcessor(CustomTestCase):
    """Test thinking budget enforcement using Qwen3 token IDs.

    Qwen3 tokens:
        THINKING_START = 151667
        THINKING_END   = 151668
        NEW_LINE       = 198
    """

    START = Qwen3ThinkingBudgetLogitProcessor.THINKING_START_TOKEN_ID
    END = Qwen3ThinkingBudgetLogitProcessor.THINKING_END_TOKEN_ID
    NL = Qwen3ThinkingBudgetLogitProcessor.NEW_LINE_TOKEN_ID
    VOCAB = 200000

    def setUp(self):
        self.processor = Qwen3ThinkingBudgetLogitProcessor()

    def _logits(self, batch_size=1):
        return torch.zeros(batch_size, self.VOCAB)

    def test_budget_not_exceeded_no_change(self):
        """Test no modification when thinking tokens are within budget."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100, 101],  # 2 tokens after start
        )
        params = [{"thinking_budget": 10, "__req__": req}]
        logits = self._logits()
        result = self.processor(logits, params)
        self.assertEqual(result[0, 0].item(), 0.0)  # unchanged

    def test_budget_exceeded_forces_newline_first(self):
        """Test forcing newline when budget exceeded and last token is not newline."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100] * 5,  # 5 tokens, budget=5 → exceeded
        )
        params = [{"thinking_budget": 5, "__req__": req}]
        logits = self._logits()
        result = self.processor(logits, params)
        # newline should be the only non-neg-inf token
        self.assertEqual(result[0, self.NL].item(), 0.0)
        self.assertTrue(torch.isinf(result[0, 0]) and result[0, 0] < 0)

    def test_budget_exceeded_with_newline_forces_end_token(self):
        """Test forcing end token when budget exceeded and last token is newline."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100] * 5 + [self.NL],  # 6 tokens, last is newline
        )
        params = [{"thinking_budget": 5, "__req__": req}]
        logits = self._logits()
        result = self.processor(logits, params)
        self.assertEqual(result[0, self.END].item(), 0.0)
        self.assertTrue(torch.isinf(result[0, 0]) and result[0, 0] < 0)

    def test_skips_when_not_in_thinking(self):
        """Test skip when THINKING_START is absent (no thinking phase)."""
        req = _make_req(origin_input_ids=[100, 101], output_ids=[102])
        params = [{"thinking_budget": 0, "__req__": req}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_skips_when_thinking_already_ended(self):
        """Test skip when THINKING_END already appeared."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100, self.END, 200],
        )
        params = [{"thinking_budget": 0, "__req__": req}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_skips_when_budget_is_none(self):
        """Test that thinking_budget=None is ignored even during thinking phase."""
        req = _make_req(origin_input_ids=[self.START], output_ids=[100] * 10)
        params = [{"thinking_budget": None, "__req__": req}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_skips_when_budget_is_negative(self):
        """Test that negative thinking_budget is treated as disabled (no enforcement)."""
        req = _make_req(origin_input_ids=[self.START], output_ids=[100] * 10)
        params = [{"thinking_budget": -1, "__req__": req}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_none_params_returns_unchanged(self):
        """Test that passing None as param list returns logits unchanged."""
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, None)
        self.assertTrue(torch.equal(result, original))

    def test_empty_params_returns_unchanged(self):
        """Test that passing empty param list returns logits unchanged."""
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, [])
        self.assertTrue(torch.equal(result, original))

    def test_budget_zero_forces_immediate_end(self):
        """Test that budget=0 forces thinking to end immediately."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100],  # 1 token after start > budget=0
        )
        params = [{"thinking_budget": 0, "__req__": req}]
        logits = self._logits()
        result = self.processor(logits, params)
        # Should force newline since last token (100) is not newline
        self.assertEqual(result[0, self.NL].item(), 0.0)

    def test_none_param_dict_in_list_skipped(self):
        """Test that None entry in param list is skipped gracefully."""
        req = _make_req(
            origin_input_ids=[self.START],
            output_ids=[100] * 10,
        )
        params = [None, {"thinking_budget": 0, "__req__": req}]
        logits = self._logits(batch_size=2)
        result = self.processor(logits, params)
        # Batch 0 (None param) should be unchanged
        self.assertEqual(result[0, 0].item(), 0.0)
        # Batch 1 should have been modified (budget exceeded)
        self.assertEqual(result[1, self.NL].item(), 0.0)
        self.assertTrue(torch.isinf(result[1, 0]) and result[1, 0] < 0)

    def test_multiple_thinking_start_counts_from_most_recent(self):
        """Test that budget counts from the most recent THINKING_START occurrence."""
        req = _make_req(
            origin_input_ids=[self.START, 100, 101],
            output_ids=[self.START, 200, 201],  # second START in output
        )
        # cur_ids = [START, 100, 101, START, 200, 201]
        # Most recent START at index 3, tokens_after_start = 2
        # Budget=4 → 2 < 4 → no modification (index 0 would have given 5)
        params = [{"thinking_budget": 4, "__req__": req}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_inkling_end_token_in_prompt_does_not_disable_budget(self):
        proc = InklingThinkingBudgetLogitProcessor()
        start, end = proc.THINKING_START_TOKEN_ID, proc.THINKING_END_TOKEN_ID
        self.assertEqual(start, INKLING_SPECIAL_TOKEN_IDS[CONTENT_THINKING])
        self.assertEqual(end, INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE])

        req = _make_req(
            origin_input_ids=[100, end, 101, end],
            output_ids=[start] + [100] * 5,
        )
        params = [{"thinking_budget": 5, "__req__": req}]
        for forced_token in (proc.NEW_LINE_TOKEN_ID, end):
            result = proc(torch.zeros(1, end + 1), params)
            self.assertEqual(
                torch.isfinite(result[0]).nonzero().flatten().tolist(), [forced_token]
            )
            req.output_ids.append(forced_token)

    def test_deepseek_r1_variant_forces_end(self):
        """Test DeepSeekR1 variant with its own token IDs."""
        proc = DeepSeekR1ThinkingBudgetLogitProcessor()
        START = proc.THINKING_START_TOKEN_ID  # 128798
        NL = proc.NEW_LINE_TOKEN_ID  # 201
        VOCAB = 200000

        req = _make_req(origin_input_ids=[START], output_ids=[100] * 5)
        params = [{"thinking_budget": 5, "__req__": req}]
        logits = torch.zeros(1, VOCAB)
        result = proc(logits, params)
        # Budget exceeded, last token (100) is not newline → force newline
        self.assertEqual(result[0, NL].item(), 0.0)
        self.assertTrue(torch.isinf(result[0, 0]) and result[0, 0] < 0)

    def test_unclosed_thinking_in_prior_turn_does_not_leak_past_eos(self):
        """An unclosed <think> from an earlier turn must not trigger past a turn EOS."""
        eos = 151645  # Qwen3 <|im_end|>
        sources = (
            ("req_eos_token_ids", {"eos_token_ids": {eos}}),
            (
                "tokenizer_eos_token_id",
                {
                    "tokenizer": SimpleNamespace(
                        eos_token_id=eos, additional_stop_token_ids=None
                    )
                },
            ),
            (
                "tokenizer_additional_stop_token_ids",
                {
                    "tokenizer": SimpleNamespace(
                        eos_token_id=None, additional_stop_token_ids={eos}
                    )
                },
            ),
        )
        for name, kwargs in sources:
            with self.subTest(source=name):
                req = _make_req(
                    origin_input_ids=[self.START, 100, 101, eos, 200, 201],
                    output_ids=[],
                    **kwargs,
                )
                logits = self._logits()
                original = logits.clone()
                result = self.processor(
                    logits, [{"thinking_budget": 1, "__req__": req}]
                )
                self.assertTrue(torch.equal(result, original))

    def test_prompt_tail_thinking_after_prior_eos_still_enforced(self):
        """Budget still counts from the active turn's prompt-tail <think> after prior EOS."""
        eos = 151645
        req = _make_req(
            origin_input_ids=[self.START, 100, 101, eos, 200, self.START, 300],
            output_ids=[301, 302],  # 3 tokens after active-turn START
            eos_token_ids={eos},
        )
        # Under budget=4: untouched.
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, [{"thinking_budget": 4, "__req__": req}])
        self.assertTrue(torch.equal(result, original))

        # At budget=3: forces newline, then forces END once newline is emitted.
        for forced in (self.NL, self.END):
            result = self.processor(
                self._logits(), [{"thinking_budget": 3, "__req__": req}]
            )
            self.assertEqual(
                torch.isfinite(result[0]).nonzero().flatten().tolist(), [forced]
            )
            req.output_ids.append(forced)

    def test_user_stop_token_ids_do_not_hide_active_prompt_thinking(self):
        """User sampling_params.stop_token_ids (e.g. newline) must not mask prompt <think>."""
        req = _make_req(
            origin_input_ids=[self.START, self.NL, 100],
            output_ids=[101],  # 3 tokens after START: NL, 100, 101
            eos_token_ids={151645},
            stop_token_ids={self.NL},
        )
        result = self.processor(
            self._logits(), [{"thinking_budget": 3, "__req__": req}]
        )
        self.assertEqual(
            torch.isfinite(result[0]).nonzero().flatten().tolist(), [self.NL]
        )

    def test_output_state_skips_origin_input_scan(self):
        """Once output_ids closes or opens thinking, origin_input_ids is never touched."""

        class _ForbiddenSeq:
            def __len__(self):
                raise AssertionError("origin_input_ids should not be accessed")

            def __getitem__(self, idx):
                raise AssertionError("origin_input_ids should not be accessed")

            def __iter__(self):
                raise AssertionError("origin_input_ids should not be accessed")

        # Case 1: thinking already closed in output_ids -> untouched without reading prompt.
        req_closed = _make_req(output_ids=[100, self.END, 200])
        req_closed.origin_input_ids = _ForbiddenSeq()
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, [{"thinking_budget": 1, "__req__": req_closed}])
        self.assertTrue(torch.equal(result, original))

        # Case 2: thinking opened in output_ids -> enforced without reading prompt.
        req_open = _make_req(output_ids=[self.START, 100, 101])
        req_open.origin_input_ids = _ForbiddenSeq()
        result = self.processor(
            self._logits(), [{"thinking_budget": 2, "__req__": req_open}]
        )
        self.assertEqual(
            torch.isfinite(result[0]).nonzero().flatten().tolist(), [self.NL]
        )

    def test_none_req_skips(self):
        """Missing __req__ entry is skipped gracefully."""
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, [{"thinking_budget": 5}])
        self.assertTrue(torch.equal(result, original))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_edits_match_and_do_not_sync(self):
        """Forcing newline/end tokens on CUDA must batch edits without host sync."""
        params = [
            {
                "thinking_budget": 2,
                "__req__": _make_req(
                    origin_input_ids=[self.START], output_ids=[100, 101]
                ),
            },
            {
                "thinking_budget": 2,
                "__req__": _make_req(
                    origin_input_ids=[self.START], output_ids=[100, 101, self.NL]
                ),
            },
            {
                "thinking_budget": 2,
                "__req__": _make_req(
                    origin_input_ids=[self.START, 100, 101, 151645, 200],
                    output_ids=[],
                    eos_token_ids={151645},
                ),
            },
        ]
        expected = self.processor(torch.zeros(3, self.VOCAB), params)
        logits = torch.zeros(3, self.VOCAB, device="cuda")
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            result = self.processor(logits, params)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        self.assertTrue(torch.equal(result.cpu(), expected))


# DeepseekOCRNoRepeatNGramLogitProcessor
class TestDeepseekOCRNoRepeatNGramLogitProcessor(CustomTestCase):
    def test_window_tail_preserves_ngrams_crossing_the_prompt_boundary(self):
        """Trimming history must retain prompt/output boundary n-grams and window limits."""
        prompt = [9] * 10000 + [2, 3, 4, 2]
        output = [3, 4, 2, 3]
        for output_only in (False, True):
            for ngram_size in (1, 2, 3, 5):
                for window_size in (1, 3, 6, 16):
                    with self.subTest(
                        output_only=output_only, n=ngram_size, window=window_size
                    ):
                        sequence = output if output_only else prompt + output
                        ngrams = zip(*(sequence[i:] for i in range(ngram_size)))
                        prefix = (
                            tuple(sequence[-(ngram_size - 1) :])
                            if ngram_size > 1
                            else ()
                        )
                        banned = {
                            gram[-1]
                            for i, gram in enumerate(ngrams)
                            if i >= len(sequence) - window_size and gram[:-1] == prefix
                        } - {4}
                        logits = self.processor(
                            self._logits(),
                            [
                                {
                                    "__req__": _make_req(prompt, output),
                                    "ngram_size": ngram_size,
                                    "window_size": window_size,
                                    NGRAM_OUTPUT_ONLY_KEY: output_only,
                                    "whitelist_token_ids": [4],
                                }
                            ],
                        )
                        self.assertEqual(
                            set(torch.isneginf(logits[0]).nonzero().flatten().tolist()),
                            banned,
                        )

    VOCAB = 100

    def setUp(self):
        self.processor = DeepseekOCRNoRepeatNGramLogitProcessor()

    def _logits(self, batch_size=1):
        return torch.zeros(batch_size, self.VOCAB)

    def test_bans_repeated_bigrams(self):
        """Test banning token that completes a repeated bigram."""
        req = _make_req(output_ids=[1, 2, 3, 1, 2])
        params = [
            {
                "__req__": req,
                "ngram_size": 2,
                "window_size": 100,
            }
        ]
        logits = self._logits()
        result = self.processor(logits, params)
        self.assertTrue(torch.isinf(result[0, 3]) and result[0, 3] < 0)

    def test_non_repeated_tokens_unchanged(self):
        """Test that tokens not completing a repeated ngram are unchanged."""
        req = _make_req(output_ids=[1, 2, 3, 1, 2])
        params = [{"__req__": req, "ngram_size": 2, "window_size": 100}]
        logits = self._logits()
        result = self.processor(logits, params)
        # Token 1 is not banned (prefix (2) was followed by 3, not 1)
        self.assertEqual(result[0, 1].item(), 0.0)

    def test_window_size_limits_search(self):
        """Test that ngrams outside the window are not considered."""
        # Sequence: [1,2,3,...,1,2] but window only covers the last 3 tokens
        req = _make_req(output_ids=[1, 2, 3, 4, 5, 1, 2])
        params = [{"__req__": req, "ngram_size": 2, "window_size": 3}]
        logits = self._logits()
        result = self.processor(logits, params)
        # Window covers [5, 1, 2]. The bigram (1,2) from index 0-1 is outside.
        # Within window: bigrams are (5,1), (1,2). Current prefix is (2).
        # No bigram starting with prefix (2) in window → nothing banned.
        self.assertEqual(result[0, 3].item(), 0.0)

    def test_whitelist_protects_tokens(self):
        """Test that whitelisted tokens are not banned despite repeated ngrams."""
        req = _make_req(output_ids=[1, 2, 3, 1, 2])
        params = [
            {
                "__req__": req,
                "ngram_size": 2,
                "window_size": 100,
                "whitelist_token_ids": [3],
            }
        ]
        logits = self._logits()
        result = self.processor(logits, params)
        # Token 3 would be banned but is whitelisted
        self.assertEqual(result[0, 3].item(), 0.0)

    def test_ngram_size_zero_skips(self):
        """ngram_size=0 is invalid and should be skipped (no modification)."""
        req = _make_req(output_ids=[1, 2, 1, 2])
        params = [{"__req__": req, "ngram_size": 0, "window_size": 100}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_window_size_zero_skips(self):
        """Test that window_size=0 disables ngram checking (no modification)."""
        req = _make_req(output_ids=[1, 2, 1, 2])
        params = [{"__req__": req, "ngram_size": 2, "window_size": 0}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_empty_params_returns_unchanged(self):
        """Test that None param list returns logits unchanged (early return)."""
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, None)
        self.assertTrue(torch.equal(result, original))

    def test_short_sequence_skips(self):
        """Sequence shorter than ngram_size should be skipped."""
        req = _make_req(output_ids=[1])
        params = [{"__req__": req, "ngram_size": 3, "window_size": 100}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_unigram_mode(self):
        """ngram_size=1 bans any token already seen in the window."""
        req = _make_req(output_ids=[5, 10, 15])
        params = [{"__req__": req, "ngram_size": 1, "window_size": 100}]
        logits = self._logits()
        result = self.processor(logits, params)
        # All tokens in [5, 10, 15] should be banned
        self.assertTrue(torch.isinf(result[0, 5]) and result[0, 5] < 0)
        self.assertTrue(torch.isinf(result[0, 10]) and result[0, 10] < 0)
        self.assertTrue(torch.isinf(result[0, 15]) and result[0, 15] < 0)
        # Other tokens should be fine
        self.assertEqual(result[0, 0].item(), 0.0)

    def test_none_req_skips(self):
        """If __req__ is missing, the batch item should be skipped."""
        params = [{"ngram_size": 2, "window_size": 100}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_invalid_ngram_size_type_skips(self):
        """Non-numeric ngram_size should be handled gracefully."""
        req = _make_req(output_ids=[1, 2, 1, 2])
        params = [{"__req__": req, "ngram_size": "invalid", "window_size": 100}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_falsy_params_in_list_skipped(self):
        """A falsy entry (None, {}, 0) in param list should be skipped."""
        req = _make_req(output_ids=[1, 2, 1, 2])
        params = [None, {"__req__": req, "ngram_size": 2, "window_size": 100}]
        logits = self._logits(batch_size=2)
        result = self.processor(logits, params)
        # Batch 0 (None) unchanged
        self.assertEqual(result[0, 0].item(), 0.0)
        # Batch 1 has ban applied
        self.assertTrue(torch.isinf(result[1, 1]) and result[1, 1] < 0)

    def test_search_end_leq_search_start_skips(self):
        """Test skip when window is too small for the ngram_size."""
        # sequence length=4, ngram_size=3, window_size=2
        # search_start = max(0, 4-2) = 2
        # search_end = 4 - 3 + 1 = 2
        # search_end (2) <= search_start (2) → skip
        req = _make_req(output_ids=[1, 2, 3, 4])
        params = [{"__req__": req, "ngram_size": 3, "window_size": 2}]
        logits = self._logits()
        original = logits.clone()
        result = self.processor(logits, params)
        self.assertTrue(torch.equal(result, original))

    def test_invalid_whitelist_type_handled(self):
        """Test graceful handling of non-iterable whitelist_token_ids."""
        req = _make_req(output_ids=[1, 2, 1, 2])
        params = [
            {
                "__req__": req,
                "ngram_size": 2,
                "window_size": 100,
                "whitelist_token_ids": 999,  # int, not iterable
            }
        ]
        logits = self._logits()
        result = self.processor(logits, params)
        # Should still ban token 1 (whitelist parse fails, falls back to empty set)
        self.assertTrue(torch.isinf(result[0, 1]) and result[0, 1] < 0)

    def test_batch_processing(self):
        """Test that multiple batch items are processed independently."""
        req1 = _make_req(output_ids=[1, 2, 1, 2])  # will ban token 2 (bigram repeat)
        req2 = _make_req(output_ids=[3, 4, 5])  # no repeat
        params = [
            {"__req__": req1, "ngram_size": 2, "window_size": 100},
            {"__req__": req2, "ngram_size": 2, "window_size": 100},
        ]
        logits = self._logits(batch_size=2)
        result = self.processor(logits, params)
        # Batch 0: bigram (1,2) appeared, prefix is (2) → ban token that followed (2) = 1
        # Also (2,1) appeared, prefix is (2) → already covered
        # Actually: sequence is [1,2,1,2], prefix is last (ngram_size-1)=1 token = (2)
        # Scanning: index 0: (1,2) prefix=(1); index 1: (2,1) prefix=(2)→bans 1; index 2: (1,2) prefix=(1)
        # So prefix (2) appeared at index 1, followed by token 1. Ban token 1.
        self.assertTrue(torch.isinf(result[0, 1]) and result[0, 1] < 0)
        # Batch 1: prefix is (5), no matching prefix in window → no bans
        self.assertEqual(result[1, 3].item(), 0.0)
        self.assertEqual(result[1, 4].item(), 0.0)

    def test_output_only_domain_is_opt_in(self):
        """The n-gram search domain is the generated tokens only on request.

        vLLM passes the processor generated tokens only (both the v0
        `logits_processors` API and the v1 adapter), which Unlimited-OCR v2
        serving asks for; DeepSeek-OCR and Unlimited-OCR v1 callers keep the
        prompt+output domain this processor always searched.
        """
        # Prompt ends (2, 9); the output's last token is (2), so the prompt's
        # bigram (2, 9) bans 9 under the prompt+output domain.
        req = _make_req(origin_input_ids=[1, 2, 9], output_ids=[2])
        params = [{"__req__": req, "ngram_size": 2, "window_size": 100}]

        result = self.processor(self._logits(), params)
        self.assertTrue(torch.isinf(result[0, 9]) and result[0, 9] < 0)

        params[0][NGRAM_OUTPUT_ONLY_KEY] = True
        result = self.processor(self._logits(), params)
        self.assertEqual(result[0, 9].item(), 0.0)


class TestPageLengthCap(CustomTestCase):
    """The page guard holds a window to one output page per prompt page and
    cuts a diverging page instead of spending every later page's budget."""

    VOCAB, PAGE, EOS, IMG = 100, 7, 1, 50

    def _row(
        self,
        prompt_pages,
        output_ids,
        cap=4,
        context_pages=0,
        req=None,
        stop_only=False,
    ):
        if req is None:
            prompt = []
            for _ in range(prompt_pages):
                prompt += [self.PAGE, self.IMG, self.IMG]
            req = _make_req(origin_input_ids=prompt, output_ids=[])
            req.uocr_doc = UocrReqState(context_pages=context_pages)
        req.output_ids = output_ids
        params = [
            {
                "__req__": req,
                "max_page_tokens": cap,
                "page_token_id": self.PAGE,
                "eos_token_id": self.EOS,
                "page_stop_only": stop_only,
            }
        ]
        row = DeepseekOCRNoRepeatNGramLogitProcessor()(
            torch.zeros(1, self.VOCAB), params
        )[0]
        return row, req

    def _forced(self, prompt_pages, output_ids, cap=4, context_pages=0):
        row, _ = self._row(prompt_pages, output_ids, cap, context_pages)
        finite = torch.isfinite(row).nonzero().flatten().tolist()
        return finite[0] if len(finite) == 1 else None

    def _banned(self, row):
        return {i for i in (self.PAGE, self.EOS) if row[i] == -float("inf")}

    def test_long_page_turns_to_next_page_then_stops_on_last(self):
        P = self.PAGE
        self.assertEqual(self._forced(3, [P, 10, 11, 12, 13]), P)
        self.assertEqual(self._forced(3, [P, 10, P, 11, P, 12, 13, 14, 15]), self.EOS)

    def test_page_under_the_cap_is_untouched(self):
        P = self.PAGE
        self.assertIsNone(self._forced(3, [P, 10, 11, 12, 13, P, 20, 21, 22]))
        self.assertIsNone(self._forced(3, [P, 10, 11, 12, 13], cap=0))

    def test_stopping_a_page_short_is_not_allowed(self):
        """A window that merges two pages into one body emits one marker too
        few and then stops, which drops a page from the document."""
        P = self.PAGE
        row, _ = self._row(3, [P, 10, P, 11])
        self.assertEqual(self._banned(row), {self.EOS})
        # The cap is off: the gate still holds, it just cannot turn a long page.
        row, _ = self._row(3, [P, 10, P, 11], cap=0)
        self.assertEqual(self._banned(row), {self.EOS})

    def test_a_prompt_without_pages_is_left_alone(self):
        """Plain text or an untagged image has no page to count; banning EOS
        there would never let the request stop."""
        req = _make_req(origin_input_ids=[10, 11], output_ids=[])
        row, _ = self._row(0, [10, 11, 12, 13, 14], req=req)
        self.assertEqual(self._banned(row), set())

    def test_a_window_cannot_open_more_pages_than_the_prompt_asks_for(self):
        """Divergence also comes out as a run of tiny pages, which the length cap
        never sees: a 10-page window wrote 87 pages of a few tokens each."""
        P = self.PAGE
        row, req = self._row(2, [P, 10, P, 11])
        self.assertEqual(self._banned(row), {P})
        # Everything else is still on the table, including EOS.
        self.assertTrue(torch.isfinite(row[self.EOS]) and torch.isfinite(row[10]))
        # One page still to open: the marker stays available.
        row, _ = self._row(3, [P, 10, P, 11])
        self.assertTrue(torch.isfinite(row[P]))

    def test_a_marker_past_the_last_page_stops_the_window(self):
        """The mask cannot catch a marker that is already in output_ids: a
        reuse window is pre-filled with the previous window's text."""
        P = self.PAGE
        self.assertEqual(self._forced(2, [P, 10, P, 11, P]), self.EOS)

    def test_the_marker_count_survives_across_steps(self):
        """The count is kept per request, so a 100k-token output is not rescanned
        every step; the tail that arrived since the last call is enough."""
        P = self.PAGE
        out = [P, 10]
        row, req = self._row(2, out)
        self.assertTrue(torch.isfinite(row[P]))
        out = out + [11, P]
        row, _ = self._row(2, out, req=req)
        self.assertEqual(self._banned(row), {P})
        st = req.page_guard_state
        self.assertEqual((st.seen, st.marks, st.last), (4, 2, 3))

    def test_a_reuse_window_counts_only_the_pages_it_owns(self):
        """A reused window's prompt opens with two context pages whose text is
        spliced in rather than decoded by Unlimited-OCR v2 reuse. Counting
        them would turn the page instead of stopping on the window's last."""
        P = self.PAGE
        spliced = [30, 31, P]  # the previous window's text tail and its marker
        # Prompt = block 0 + image tail + one owned page: one page to emit.
        self.assertEqual(
            self._forced(3, spliced + [40, 41, 42, 43], context_pages=2), self.EOS
        )
        # Counting the context pages turns the page and writes one page too many.
        self.assertEqual(self._forced(3, spliced + [40, 41, 42, 43]), P)
        # Two owned pages: the first long page turns, the last one stops.
        self.assertEqual(
            self._forced(4, spliced + [40, 41, 42, 43], context_pages=2), P
        )
        self.assertEqual(
            self._forced(4, spliced + [40, P, 50, 51, 52, 53], context_pages=2),
            self.EOS,
        )

    def test_a_window_without_instruction_ends_on_the_extra_marker(self):
        """Dropping the instruction made a reuse window's last page loop to the
        token cap: <PAGE> was masked there and the model never chose EOS."""
        P = self.PAGE
        spliced = [30, 31, P]  # previous window's text tail + the forced marker
        # Prompt = <PAGE> image tail + one owned page; the forced marker opens it.
        _, req = self._row(2, [], cap=0, context_pages=1)
        req.uocr_doc.end_on_marker = True
        row, _ = self._row(2, spliced + [40, 41], cap=0, req=req)
        # The last owned page may turn: neither <PAGE> nor EOS is masked.
        self.assertEqual(self._banned(row), set())
        # That marker is past the window's pages, so the next step stops.
        row, _ = self._row(2, spliced + [40, 41, P, 42], cap=0, req=req)
        finite = torch.isfinite(row).nonzero().flatten().tolist()
        self.assertEqual(finite, [self.EOS])

    def test_stop_only_guard_ends_a_reuse_window_and_nothing_else(self):
        """--uocr-max-page-tokens 0 turned the guard off, so a reuse
        window without an instruction never stopped."""
        P = self.PAGE
        spliced = [30, 31, P]
        _, req = self._row(2, [], cap=0, context_pages=1, stop_only=True)
        req.uocr_doc.end_on_marker = True
        # Owed pages do not ban EOS and a long page is not cut: no threshold.
        row, _ = self._row(2, spliced + [40] * 50, cap=0, req=req, stop_only=True)
        self.assertEqual(self._banned(row), set())
        row, _ = self._row(2, spliced + [40, P, 41], cap=0, req=req, stop_only=True)
        finite = torch.isfinite(row).nonzero().flatten().tolist()
        self.assertEqual(finite, [self.EOS])
        # A window that fell back to its full prompt is left alone.
        _, plain = self._row(2, [], cap=0, stop_only=True)
        plain.uocr_doc.end_on_marker = False
        row, _ = self._row(2, [P, 40, P, 41, P, 42], cap=0, req=plain, stop_only=True)
        self.assertEqual(self._banned(row), set())

    def test_a_lookahead_page_ends_the_window_on_its_marker(self):
        """Window pages 2 + 1 lookahead: the lookahead page must not be
        transcribed, and the last own page may still turn (it is the boundary
        the cross-page markers live on)."""
        P = self.PAGE
        prompt = [P, self.IMG, self.IMG] * 3
        req = _make_req(origin_input_ids=prompt, output_ids=[])

        def row(out):
            req.output_ids = out
            params = [
                {
                    "__req__": req,
                    "max_page_tokens": 0,
                    "page_stop_only": True,
                    "page_token_id": P,
                    "eos_token_id": self.EOS,
                    "uocr_doc_lookahead": 1,
                }
            ]
            return DeepseekOCRNoRepeatNGramLogitProcessor()(
                torch.zeros(1, self.VOCAB), params
            )[0]

        self.assertEqual(self._banned(row([P, 40, P, 41])), set())
        finite = torch.isfinite(row([P, 40, P, 41, P, 42])).nonzero().flatten().tolist()
        self.assertEqual(finite, [self.EOS])


class TestNGramProcessorBatchEdits(CustomTestCase):
    """A batch mixing forced, page-banned and n-gram-banned rows.

    Regression: the edits were written row by row through Python indices; on
    CUDA every write blocked the host on the forward that produced the logits.
    """

    PAGE, EOS, VOCAB = 7, 1, 64

    def _batch(self):
        """Two forced rows, two rows with a page and an n-gram ban, one skipped."""
        P = self.PAGE

        def req(output_ids):
            r = _make_req(origin_input_ids=[P, 50, P, 50], output_ids=output_ids)
            r.uocr_doc = UocrReqState(context_pages=0)
            return r

        common = {
            "page_token_id": P,
            "eos_token_id": self.EOS,
            "ngram_size": 2,
            "window_size": 100,
            NGRAM_OUTPUT_ONLY_KEY: True,
        }
        return [
            # Page cap reached on the last page: forced to EOS.
            {"__req__": req([P, 3, P, 4, 4, 4]), "max_page_tokens": 3, **common},
            # Repeating tail: forced to EOS.
            {
                "__req__": req([P, 2, 5, 2, 5, 2, 5]),
                "max_page_tokens": 0,
                "rep_max_pattern_size": 2,
                "rep_min_count": 3,
                **common,
            },
            # A page short: EOS banned, plus the n-gram ban of 3 after 2.
            {"__req__": req([P, 2, 3, 2]), "max_page_tokens": 0, **common},
            None,
            # Last page: <PAGE> banned, plus the n-gram ban of 9 after 8.
            {"__req__": req([P, 8, 9, P, 8]), "max_page_tokens": 0, **common},
        ]

    def _expected(self):
        """What the per-row edits leave on all-zero logits."""
        out = torch.zeros(5, self.VOCAB)
        for row in (0, 1):
            out[row] = -float("inf")
            out[row, self.EOS] = 0.0
        out[2, [self.EOS, 3]] = -float("inf")
        out[4, [self.PAGE, 9]] = -float("inf")
        return out

    def test_every_row_gets_its_own_edits(self):
        result = DeepseekOCRNoRepeatNGramLogitProcessor()(
            torch.zeros(5, self.VOCAB), self._batch()
        )
        self.assertTrue(torch.equal(result, self._expected()))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_edits_match_and_do_not_sync(self):
        logits = torch.zeros(5, self.VOCAB, device="cuda")
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            result = DeepseekOCRNoRepeatNGramLogitProcessor()(logits, self._batch())
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        self.assertTrue(torch.equal(result.cpu(), self._expected()))


class TestUncommittedOutputIdsReadAsOutput(CustomTestCase):
    """A row's uncommitted output ids read as a request whose output holds them."""

    def _check(self, processor, params, prompt, output, uncommitted_cases, vocab):
        for uncommitted in uncommitted_cases:
            with self.subTest(
                processor=type(processor).__name__, uncommitted=uncommitted
            ):
                as_uncommitted = processor(
                    torch.zeros(1, vocab),
                    [
                        {
                            **params,
                            "__req__": _make_req(prompt, output),
                            UNCOMMITTED_OUTPUT_IDS_KEY: uncommitted,
                        }
                    ],
                )
                as_output = processor(
                    torch.zeros(1, vocab),
                    [{**params, "__req__": _make_req(prompt, output + uncommitted)}],
                )
                self.assertTrue(torch.equal(as_uncommitted, as_output))

    def test_thinking_budget(self):
        p = Qwen3ThinkingBudgetLogitProcessor
        # Under the budget, at it without a newline, at it after one.
        self._check(
            p(),
            {"thinking_budget": 4},
            [p.THINKING_START_TOKEN_ID],
            [100, 101, 102],
            [[], [103], [103, p.NEW_LINE_TOKEN_ID]],
            vocab=200000,
        )

    def test_page_guard(self):
        page, eos, img = 7, 1, 50
        params = {"max_page_tokens": 3, "page_token_id": page, "eos_token_id": eos}
        # One page open of two, then the page's cap, then the last page open.
        self._check(
            DeepseekOCRNoRepeatNGramLogitProcessor(),
            params,
            [page, img, page, img],
            [page, 10],
            [[], [11, 12], [page]],
            vocab=100,
        )

    def test_page_guard_state_counts_committed_output_only(self):
        page = 7
        req = _make_req([page, 50, page, 50], [page, 10])
        DeepseekOCRNoRepeatNGramLogitProcessor()(
            torch.zeros(1, 100),
            [
                {
                    "__req__": req,
                    "max_page_tokens": 3,
                    "page_token_id": page,
                    "eos_token_id": 1,
                    UNCOMMITTED_OUTPUT_IDS_KEY: [page, 11],
                }
            ],
        )
        st = req.page_guard_state
        self.assertEqual((st.seen, st.marks, st.last), (2, 1, 0))


class TestUncommittedOutputIdsMalformed(CustomTestCase):
    """A malformed __uncommitted_output_ids__ (e.g. the int 1 from a client)
    must read as no uncommitted tokens, not raise inside the forward pass."""

    def test_malformed_uncommitted_reads_as_none(self):
        req = SimpleNamespace(output_ids=array("q", [7, 8]))
        for value in (1, "ab", [1, "x"], {"a": 1}, [2**70]):
            self.assertEqual(
                list(
                    output_ids_with_uncommitted(
                        req, {UNCOMMITTED_OUTPUT_IDS_KEY: value}
                    )
                ),
                [7, 8],
            )
        self.assertEqual(
            list(output_ids_with_uncommitted(req, {UNCOMMITTED_OUTPUT_IDS_KEY: [9]})),
            [7, 8, 9],
        )

    def test_uncommitted_reaches_page_guard_uncopied(self):
        """The per-row page-guard read must hand the engine's list through as
        is; converting it to an array cost 5-10x per verify row."""
        uncommitted = [9, 10, 11]
        self.assertIs(
            _uncommitted_output_ids({UNCOMMITTED_OUTPUT_IDS_KEY: uncommitted}),
            uncommitted,
        )
        self.assertEqual(_uncommitted_output_ids({UNCOMMITTED_OUTPUT_IDS_KEY: 1}), ())


if __name__ == "__main__":
    unittest.main()
