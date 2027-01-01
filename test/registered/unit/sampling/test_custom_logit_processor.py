"""Custom logit processor dispatch, built-in processors, page guard, and uncommitted-id contracts."""

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

import unittest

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
from sglang.srt.sampling.sampling_params import REQUEST_REASONING_END_TOKEN_IDS_KEY
from sglang.test.sampling_test_utils import make_sampling_req, publish_sampling_context
from sglang.test.test_utils import CustomTestCase


def _make_req(origin_input_ids=(), output_ids=()):
    return make_sampling_req(origin_input_ids=origin_input_ids, output_ids=output_ids)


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
            vocab_size=4,
            device="cpu",
            facts=SamplingFacts(custom_logit_processor=True),
            custom_params=params,
            custom_logit_processors=[
                ProcessorRows(
                    processor=processor, rows_host=[0, 2], rows=torch.tensor([0, 2])
                )
            ],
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
        publish_sampling_context(self, enable_custom_logit_processor=True)
        processor_str = _WriteRowId.to_str()
        order = [2, 0, 1]
        for opted_in in ([0, 1, 2], [0, 2]):
            with self.subTest(opted_in=opted_in):
                reqs = [
                    make_sampling_req(
                        custom_logit_processor=(
                            processor_str if rid in opted_in else None
                        ),
                        custom_params={"row": rid},
                    )
                    for rid in order
                ]
                info = SamplingBatchInfo.for_launch(reqs, vocab_size=4, device="cpu")
                logits = torch.full((3, 4), -1.0)
                apply_custom_logit_processor(logits, info)
                want = [float(rid) if rid in opted_in else -1.0 for rid in order]
                self.assertEqual(logits[:, 0].tolist(), want)


class TestDisallowedTokensLogitsProcessor(CustomTestCase):
    def setUp(self):
        self.processor = DisallowedTokensLogitsProcessor()

    def test_masks_disallowed_tokens_and_leaves_unmasked_rows_untouched(self):
        """Disallowed tokens become -inf, allowed tokens keep their logits, and
        rows without token_ids stay unmasked without crashing."""
        result = self.processor(torch.ones(1, 10), [None])
        torch.testing.assert_close(result, torch.ones(1, 10))

        params = [
            {"token_ids": [2, 5]},
            None,
            {REQUEST_REASONING_END_TOKEN_IDS_KEY: [7]},
            {"token_ids": [2, 5]},
        ]
        result = self.processor(torch.ones(4, 10), params)
        expected = torch.ones(4, 10)
        expected[0, [2, 5]] = -float("inf")
        expected[3, [2, 5]] = -float("inf")
        torch.testing.assert_close(result, expected)

    def test_mismatched_params_raises(self):
        with self.assertRaises(AssertionError):
            self.processor(
                torch.zeros(2, 10), [{"token_ids": [1, 2]}, {"token_ids": [3, 4]}]
            )


class TestThinkingBudgetLogitProcessor(CustomTestCase):
    START = Qwen3ThinkingBudgetLogitProcessor.THINKING_START_TOKEN_ID
    END = Qwen3ThinkingBudgetLogitProcessor.THINKING_END_TOKEN_ID
    NL = Qwen3ThinkingBudgetLogitProcessor.NEW_LINE_TOKEN_ID
    VOCAB = Qwen3ThinkingBudgetLogitProcessor.THINKING_END_TOKEN_ID + 2

    def setUp(self):
        self.processor = Qwen3ThinkingBudgetLogitProcessor()

    def _finite_tokens(self, params, batch_size=1):
        result = self.processor(torch.zeros(batch_size, self.VOCAB), params)
        return [
            torch.isfinite(result[row]).nonzero().flatten().tolist()
            for row in range(batch_size)
        ]

    def test_budget_state_machine_and_most_recent_start(self):
        """Under budget leaves logits alone; exceeding forces newline then end
        token; budget counts from the most recent THINKING_START."""
        under = _make_req([self.START], [100, 101])
        logits = torch.zeros(1, self.VOCAB)
        self.assertTrue(
            torch.equal(
                self.processor(
                    logits.clone(), [{"thinking_budget": 10, "__req__": under}]
                ),
                logits,
            )
        )

        at_budget = _make_req([self.START], [100] * 5)
        self.assertEqual(
            self._finite_tokens([{"thinking_budget": 5, "__req__": at_budget}]),
            [[self.NL]],
        )
        at_budget.output_ids.append(self.NL)
        self.assertEqual(
            self._finite_tokens([{"thinking_budget": 5, "__req__": at_budget}]),
            [[self.END]],
        )

        immediate = _make_req([self.START], [100])
        self.assertEqual(
            self._finite_tokens([{"thinking_budget": 0, "__req__": immediate}]),
            [[self.NL]],
        )

        # Multiple START tokens count from the most recent one (2 < 4, vs 5 from first).
        restarted = _make_req([self.START, 100, 101], [self.START, 200, 201])
        self.assertTrue(
            torch.equal(
                self.processor(
                    logits.clone(), [{"thinking_budget": 4, "__req__": restarted}]
                ),
                logits,
            )
        )

    def test_inactive_and_disabled_cases_leave_logits_unchanged(self):
        cases = (
            None,
            [],
            [{"thinking_budget": 0, "__req__": _make_req([100, 101], [102])}],
            [
                {
                    "thinking_budget": 0,
                    "__req__": _make_req([self.START], [100, self.END, 200]),
                }
            ],
            [
                {
                    "thinking_budget": None,
                    "__req__": _make_req([self.START], [100] * 10),
                }
            ],
            [{"thinking_budget": -1, "__req__": _make_req([self.START], [100] * 10)}],
        )
        logits = torch.zeros(1, self.VOCAB)
        for params in cases:
            with self.subTest(params=params):
                self.assertTrue(
                    torch.equal(self.processor(logits.clone(), params), logits)
                )

        exceeded = _make_req([self.START], [100] * 10)
        batch_logits = self.processor(
            torch.zeros(2, self.VOCAB),
            [None, {"thinking_budget": 0, "__req__": exceeded}],
        )
        self.assertTrue(torch.equal(batch_logits[0], torch.zeros(self.VOCAB)))
        self.assertEqual(
            torch.isfinite(batch_logits[1]).nonzero().flatten().tolist(), [self.NL]
        )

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


class TestDeepseekOCRNoRepeatNGramLogitProcessor(CustomTestCase):
    VOCAB = 100

    def setUp(self):
        self.processor = DeepseekOCRNoRepeatNGramLogitProcessor()

    def _logits(self, batch_size=1):
        return torch.zeros(batch_size, self.VOCAB)

    def test_window_tail_preserves_ngrams_crossing_the_prompt_boundary(self):
        """Trimming history must retain prompt/output boundary n-grams, window
        limits, output-only domain selection, and whitelist exclusions."""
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

    def test_disabled_and_malformed_params_are_ignored(self):
        req = _make_req(output_ids=[1, 2, 1, 2])
        unchanged_cases = (
            None,
            [{"ngram_size": 2, "window_size": 100}],
            [{"__req__": req, "ngram_size": 0, "window_size": 100}],
            [{"__req__": req, "ngram_size": 2, "window_size": 0}],
            [
                {
                    "__req__": _make_req(output_ids=[1]),
                    "ngram_size": 3,
                    "window_size": 100,
                }
            ],
            [{"__req__": req, "ngram_size": "invalid", "window_size": 100}],
        )
        for params in unchanged_cases:
            with self.subTest(params=params):
                logits = self._logits()
                self.assertTrue(
                    torch.equal(self.processor(logits.clone(), params), logits)
                )

        # Non-iterable whitelist_token_ids falls back to empty whitelist.
        result = self.processor(
            self._logits(),
            [
                {
                    "__req__": req,
                    "ngram_size": 2,
                    "window_size": 100,
                    "whitelist_token_ids": 999,
                }
            ],
        )
        self.assertEqual(torch.isneginf(result[0]).nonzero().flatten().tolist(), [1])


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
        row, _ = self._row(2, [P, 10, P, 11])
        self.assertEqual(self._banned(row), {P})
        self.assertTrue(torch.isfinite(row[self.EOS]) and torch.isfinite(row[10]))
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
        spliced = [30, 31, P]
        self.assertEqual(
            self._forced(3, spliced + [40, 41, 42, 43], context_pages=2), self.EOS
        )
        self.assertEqual(self._forced(3, spliced + [40, 41, 42, 43]), P)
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
        spliced = [30, 31, P]
        _, req = self._row(2, [], cap=0, context_pages=1)
        req.uocr_doc.end_on_marker = True
        row, _ = self._row(2, spliced + [40, 41], cap=0, req=req)
        self.assertEqual(self._banned(row), set())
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
        row, _ = self._row(2, spliced + [40] * 50, cap=0, req=req, stop_only=True)
        self.assertEqual(self._banned(row), set())
        row, _ = self._row(2, spliced + [40, P, 41], cap=0, req=req, stop_only=True)
        finite = torch.isfinite(row).nonzero().flatten().tolist()
        self.assertEqual(finite, [self.EOS])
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
            {"__req__": req([P, 3, P, 4, 4, 4]), "max_page_tokens": 3, **common},
            {
                "__req__": req([P, 2, 5, 2, 5, 2, 5]),
                "max_page_tokens": 0,
                "rep_max_pattern_size": 2,
                "rep_min_count": 3,
                **common,
            },
            {"__req__": req([P, 2, 3, 2]), "max_page_tokens": 0, **common},
            None,
            {"__req__": req([P, 8, 9, P, 8]), "max_page_tokens": 0, **common},
        ]

    def _expected(self):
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
        self._check(
            p(),
            {"thinking_budget": 4},
            [p.THINKING_START_TOKEN_ID],
            [100, 101, 102],
            [[], [103], [103, p.NEW_LINE_TOKEN_ID]],
            vocab=p.THINKING_END_TOKEN_ID + 2,
        )

    def test_page_guard(self):
        page, eos, img = 7, 1, 50
        params = {"max_page_tokens": 3, "page_token_id": page, "eos_token_id": eos}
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
        req = _make_req(output_ids=[7, 8])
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
