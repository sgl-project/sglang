"""Sampling pipeline stage ordering, grammar-mask dispatch, and SamplingBatchInfo launch state."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.custom_logit_processor import (
    UOCR_PAGE_GUARD_PROCESSOR,
    DisallowedTokensLogitsProcessor,
    apply_custom_logit_processor,
)
from sglang.srt.sampling.grammar_mask import build_grammar_mask
from sglang.srt.sampling.penalties import PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import (
    SamplingPipeline,
    VerifyStep,
    _adjust_before_watermark,
)
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.test.sampling_test_utils import (
    build_penalty_rows,
    dense_logit_bias_rows,
    make_sampling_req,
    publish_sampling_context,
)
from sglang.test.test_utils import CustomTestCase

VOCAB_SIZE = 32
DEVICE = "cpu"


def _make_info(**overrides):
    return SamplingBatchInfo(vocab_size=VOCAB_SIZE, device=DEVICE, **overrides)


def _real_penalties(reqs):
    pool = PenaltyStatePool(VOCAB_SIZE, DEVICE)
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return build_penalty_rows(reqs, pool)


class _StepGrammar(BaseGrammarObject):
    def __init__(self, vocab_mask, on_apply):
        super().__init__()
        self._vocab_mask = vocab_mask
        self._on_apply = on_apply

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        return self._vocab_mask

    def fill_vocab_mask(self, vocab_mask, idx):
        pass

    @staticmethod
    def move_vocab_mask(vocab_mask, device):
        return vocab_mask

    def apply_vocab_mask(self, logits, vocab_mask):
        self._on_apply(logits, vocab_mask)


class _BatchedGrammar(BaseGrammarObject):
    def __init__(self, *, finished=False, terminated=False):
        super().__init__()
        self.finished = finished
        self._terminated = terminated

    def is_terminated(self):
        return self._terminated

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        return torch.zeros((batch_size, vocab_size), dtype=torch.int32, device=device)

    def fill_vocab_mask(self, vocab_mask, idx):
        raise AssertionError(
            "serial fill_vocab_mask must not run for a batched backend"
        )

    @staticmethod
    def fill_vocab_mask_batched(entries, vocab_mask):
        for entry in entries:
            vocab_mask[entry.row, entry.row] = 1

    @staticmethod
    def move_vocab_mask(vocab_mask, device):
        return vocab_mask.to(device)


class TestSamplingPipelineOrder(CustomTestCase):
    def test_sample_runs_every_stage_in_one_fixed_order(self):
        """The NaN probe reads the model's logits before the stages, which run in
        non-speculative sampling's order; the custom processor and sanitize also
        process the watermark's logprob logits, and Sampler receives forward_batch."""
        events = []
        seen_forward_batches = []
        info = _make_info(
            grammars=[
                _StepGrammar(
                    torch.zeros(1, 4),
                    lambda logits, vocab_mask: events.append("grammar"),
                )
            ],
            penalties=SimpleNamespace(
                apply=lambda logits: events.append("penalty"),
                commit=lambda token_ids: events.append("penalty commit"),
            ),
            facts=SamplingFacts(custom_logit_processor=True),
        )
        logits_output = LogitsProcessorOutput(next_token_logits=torch.zeros(1, 4))
        logprob_logits = torch.zeros(1, 4)

        def named(logits):
            return "logits" if logits is logits_output.next_token_logits else "logprob"

        class Watermark:
            request_filtered_rows = None

            def sample_if_fused(self, logits, *, keep_logits):
                return None

            def apply(self, logits, *, keep_logits):
                events.append("watermark")
                return logprob_logits

            def commit(self, token_ids):
                events.append("watermark commit")

        def sampler(*args, logprob_logits, forward_batch=None, **_kwargs):
            events.append("sampler")
            seen_forward_batches.append(forward_batch)
            return torch.tensor([0])

        pipeline = SamplingPipeline(
            sampler=SimpleNamespace(forward=sampler),
            watermark=SimpleNamespace(bind_sample=lambda forward_batch: Watermark()),
        )
        forward_batch = SimpleNamespace(
            sampling_info=info,
            return_logprob=True,
            top_logprobs_nums=[0],
            token_ids_logprobs=[None],
            positions=torch.tensor([0]),
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        )
        module = "sglang.srt.sampling.sampling_pipeline"
        with (
            patch(
                f"{module}.apply_logit_bias",
                side_effect=lambda *args, **kwargs: events.append("logit_bias"),
            ),
            patch(
                f"{module}.apply_custom_logit_processor",
                side_effect=lambda logits, info, **kwargs: events.append(
                    f"custom {named(logits)}"
                ),
            ),
            patch(
                f"{module}.sanitize_nan_logits",
                side_effect=lambda logits, msg: events.append(
                    f"sanitize {named(logits)}"
                ),
            ),
            patch(
                f"{module}.maybe_detect_nan",
                side_effect=lambda logits, msg: events.append(f"probe {named(logits)}"),
            ),
        ):
            pipeline.sample(logits_output, forward_batch, observer=None)

        self.assertEqual(seen_forward_batches, [forward_batch])
        self.assertEqual(
            events,
            [
                "probe logits",
                "penalty",
                "grammar",
                "logit_bias",
                "watermark",
                "custom logits",
                "custom logprob",
                "sanitize logits",
                "sanitize logprob",
                "sampler",
                "watermark commit",
                "penalty commit",
            ],
        )

    def test_verify_runs_the_watermark_before_the_custom_processor(self):
        """Verify probes the target's logits, then runs sampling's order; the
        custom processor, with the rows' uncommitted output ids, and sanitize also
        process the unwatermarked logits the watermark keeps for the logprobs."""
        events = []
        logits = torch.zeros(2, 4)
        watermarked = torch.zeros(2, 4)
        uncommitted_output_ids = [[], [0]]

        def apply_watermark(logits, *, sampling_info, **kwargs):
            events.append("watermark")
            return watermarked

        step = VerifyStep(
            batch=SimpleNamespace(
                sampling_info=_make_info(
                    facts=SamplingFacts(custom_logit_processor=True)
                ),
                reqs=[],
                req_pool_indices=None,
                return_logprob=False,
                forward_mode=SimpleNamespace(is_idle=lambda: False),
            ),
            rows=VerifyRows.block(torch.zeros(1, 2, dtype=torch.long)),
            watermark=SimpleNamespace(
                apply=apply_watermark, request_filtered_rows=None
            ),
        )

        module = "sglang.srt.sampling.sampling_pipeline"
        with (
            patch(
                f"{module}.apply_logit_bias",
                side_effect=lambda *args, **kwargs: events.append("logit_bias"),
            ),
            patch(
                f"{module}.apply_custom_logit_processor",
                side_effect=lambda t, info, **kwargs: events.append(
                    "custom "
                    + ("logits" if t is logits else "watermarked")
                    + (
                        ""
                        if kwargs["uncommitted_output_ids"] is uncommitted_output_ids
                        else " no uncommitted ids"
                    )
                ),
            ),
            patch(
                f"{module}.sanitize_nan_logits",
                side_effect=lambda t, msg: events.append(
                    "sanitize " + ("logits" if t is logits else "watermarked")
                ),
            ),
            patch(
                f"{module}.maybe_detect_nan",
                side_effect=lambda t, msg: events.append(
                    "probe " + ("logits" if t is logits else "other")
                ),
            ),
        ):
            verify_logits, _ = step.adjust(
                SimpleNamespace(
                    next_token_logits=logits, gather_vocab_shard=lambda: logits
                ),
                host_tree=SimpleNamespace(
                    uncommitted_output_ids=lambda pending: uncommitted_output_ids
                ),
                barrier=None,
            )

        self.assertIs(verify_logits, watermarked)
        self.assertEqual(
            events,
            [
                "probe logits",
                "logit_bias",
                "watermark",
                "custom watermarked",
                "custom logits",
                "sanitize watermarked",
                "sanitize logits",
            ],
        )

    def test_sampler_draws_request_filtered_rows_unfiltered(self):
        """Rows whose request filters the watermark already ran reach the sampler
        with top_p=1 and min_p=0; the frozen batch info keeps its params."""

        class Watermark:
            request_filtered_rows = torch.tensor([0])

            def sample_if_fused(self, logits, *, keep_logits):
                return None

            def apply(self, logits, *, keep_logits=False, **kwargs):
                return logits

            def commit(self, token_ids):
                pass

        drawn_with = []

        def sampler(logits_output, sampler_info, *args, **kwargs):
            drawn_with.append(sampler_info)
            return torch.tensor([0, 0])

        info = _make_info(
            top_ps=torch.tensor([0.75, 0.5]), min_ps=torch.tensor([0.25, 0.125])
        )
        pipeline = SamplingPipeline(
            sampler=SimpleNamespace(forward=sampler),
            watermark=SimpleNamespace(bind_sample=lambda forward_batch: Watermark()),
        )
        pipeline.sample(
            LogitsProcessorOutput(next_token_logits=torch.zeros(2, 4)),
            SimpleNamespace(
                sampling_info=info,
                return_logprob=False,
                top_logprobs_nums=None,
                token_ids_logprobs=None,
                positions=torch.zeros(2),
                forward_mode=SimpleNamespace(is_decode=lambda: True),
            ),
            observer=None,
        )
        self.assertEqual(drawn_with[0].top_ps.tolist(), [1.0, 0.5])
        self.assertEqual(drawn_with[0].min_ps.tolist(), [0.0, 0.125])
        self.assertEqual(info.top_ps.tolist(), [0.75, 0.5])
        self.assertEqual(info.min_ps.tolist(), [0.25, 0.125])

    def test_observer_sees_production_constraint_boundary(self):
        events = []

        class Observer:
            def before_grammar(self, logits, sampling_info):
                events.append(logits.clone())
                return object()

        req = make_sampling_req(output_ids=range(VOCAB_SIZE), presence_penalty=-1.0)
        grammar = _StepGrammar(
            torch.ones(1, VOCAB_SIZE),
            lambda logits, vocab_mask: logits.fill_(-4.0),
        )
        info = _make_info(
            penalties=_real_penalties([req]),
            grammars=[grammar],
            logit_bias=dense_logit_bias_rows(torch.full((1, VOCAB_SIZE), 2.0)),
        )
        logits = torch.zeros(1, VOCAB_SIZE)

        state = _adjust_before_watermark(logits, info, observer=Observer())

        self.assertIsNotNone(state)
        self.assertEqual(len(events), 1)
        self.assertTrue(torch.equal(events[0], torch.ones_like(logits)))
        self.assertTrue(torch.equal(logits, torch.full_like(logits, -2.0)))

    def test_observer_path_preserves_production_logit_transforms(self):
        class Observer:
            def before_grammar(self, logits, sampling_info):
                return object()

        def make_info():
            req = make_sampling_req(
                output_ids=[0, 1, 1, 5, 10],
                frequency_penalty=0.5,
                repetition_penalty=1.4,
            )
            grammar = _StepGrammar(
                torch.linspace(-2.0, 0.0, VOCAB_SIZE).unsqueeze(0),
                lambda logits, vocab_mask: logits.add_(vocab_mask),
            )
            return _make_info(
                penalties=_real_penalties([req]),
                grammars=[grammar],
                logit_bias=dense_logit_bias_rows(
                    torch.linspace(0.0, 1.0, VOCAB_SIZE).unsqueeze(0)
                ),
            )

        ordinary_logits = torch.linspace(-3.0, 3.0, VOCAB_SIZE).unsqueeze(0)
        observed_logits = ordinary_logits.clone()

        _adjust_before_watermark(ordinary_logits, make_info(), observer=None)
        _adjust_before_watermark(observed_logits, make_info(), observer=Observer())

        self.assertTrue(torch.equal(observed_logits, ordinary_logits))


class TestBuildGrammarMask(CustomTestCase):
    def test_no_grammars_builds_no_mask(self):
        for grammars in (None, [], [None, None]):
            self.assertIsNone(
                build_grammar_mask(grammars, vocab_size=VOCAB_SIZE, device=DEVICE)
            )

    def test_batched_fill_dispatches_active_rows_and_skips_serial_loop(self):
        """A backend overriding fill_vocab_mask_batched fills only active rows
        and never invokes per-row fill_vocab_mask."""
        grammars = [
            _BatchedGrammar(),
            _BatchedGrammar(finished=True),
            _BatchedGrammar(terminated=True),
            _BatchedGrammar(),
        ]
        grammar_mask = build_grammar_mask(
            grammars, vocab_size=VOCAB_SIZE, device=DEVICE
        )
        self.assertIsNotNone(grammar_mask)
        expected = torch.zeros((4, VOCAB_SIZE), dtype=torch.int32)
        expected[0, 0] = 1
        expected[3, 3] = 1
        self.assertTrue(torch.equal(grammar_mask.vocab_mask, expected))


class TestStepBuilds(CustomTestCase):
    def setUp(self):
        super().setUp()
        publish_sampling_context(self)

    def test_mask_rows(self):
        reqs = [
            make_sampling_req(top_k=5),
            make_sampling_req(top_k=7, return_sampling_logprobs=True),
            make_sampling_req(
                top_k=50, return_sampling_logprobs=True, return_sampling_mask=True
            ),
            make_sampling_req(
                top_k=3, return_sampling_logprobs=True, return_sampling_mask=True
            ),
        ]
        info = SamplingBatchInfo.for_launch(reqs, vocab_size=VOCAB_SIZE, device=DEVICE)
        self.assertEqual(info.sampling_mask_batch_indices.tolist(), [1, 2, 3])
        self.assertEqual(
            info.sampling_support_logprobs_capture_indices.tolist(), [1, 2]
        )
        self.assertEqual(info.sampling_mask_top_ks, [0, 0, 50, 3])

        info = SamplingBatchInfo.for_launch(
            reqs[:2], vocab_size=VOCAB_SIZE, device=DEVICE
        )
        self.assertEqual(info.sampling_mask_batch_indices.tolist(), [1])
        self.assertIsNone(info.sampling_support_logprobs_capture_indices)

        info = SamplingBatchInfo.for_launch(
            reqs[:1], vocab_size=VOCAB_SIZE, device=DEVICE
        )
        self.assertIsNone(info.sampling_mask_batch_indices)
        self.assertIsNone(info.sampling_mask_top_ks)

    def test_a_step_of_unfinished_prompt_chunks_captures_nothing(self):
        chunk = make_sampling_req(
            origin_input_ids=[1, 2, 3], return_sampling_logprobs=True
        )
        chunk.full_untruncated_fill_ids = chunk.origin_input_ids
        running = make_sampling_req(return_sampling_logprobs=True)
        for reqs, extend_end, captured in (
            ([chunk], 2, None),
            ([chunk], 3, [0]),
            ([chunk, running], 2, [0, 1]),
        ):
            with self.subTest(reqs=len(reqs), extend_end=extend_end):
                chunk.extend_end = extend_end
                rows = SamplingBatchInfo.for_launch(
                    reqs, vocab_size=VOCAB_SIZE, device=DEVICE, num_prefill_rows=1
                ).sampling_mask_batch_indices
                self.assertEqual(None if rows is None else rows.tolist(), captured)

    def test_only_a_captured_top_p_one_row_skips_the_renorm(self):
        for top_ps, captured, skips in (
            ((1.0, 0.9), 0, True),
            ((1.0, 0.9), 1, False),
            ((0.8, 0.9), 0, False),
        ):
            with self.subTest(top_ps=top_ps, captured=captured):
                info = SamplingBatchInfo.for_launch(
                    [
                        make_sampling_req(
                            top_p=top_p, return_sampling_logprobs=i == captured
                        )
                        for i, top_p in enumerate(top_ps)
                    ],
                    vocab_size=VOCAB_SIZE,
                    device=DEVICE,
                    facts=SamplingFacts(need_top_p=True),
                )
                self.assertEqual(info.facts.top_p_one_skips_renorm, skips)

    def test_builtin_page_guard_runs_without_external_processor_flag(self):
        page_guard_req = make_sampling_req(
            origin_input_ids=[7, 20],
            output_ids=[7, 10, 11, 12, 13],
            custom_logit_processor=UOCR_PAGE_GUARD_PROCESSOR,
            custom_params=dict(page_token_id=7, eos_token_id=1, max_page_tokens=3),
        )
        info = SamplingBatchInfo.for_launch(
            [page_guard_req], vocab_size=VOCAB_SIZE, device=DEVICE
        )
        self.assertTrue(info.facts.custom_logit_processor)
        logits = torch.zeros(1, VOCAB_SIZE)
        apply_custom_logit_processor(logits, info)
        self.assertEqual(torch.isfinite(logits[0]).nonzero().flatten().tolist(), [1])

        external_req = make_sampling_req(
            custom_logit_processor=DisallowedTokensLogitsProcessor.to_str()
        )
        external_info = SamplingBatchInfo.for_launch(
            [external_req], vocab_size=VOCAB_SIZE, device=DEVICE
        )
        self.assertFalse(external_info.facts.custom_logit_processor)
        self.assertIsNone(external_info.custom_logit_processors)

    def test_grammars_are_set_only_when_a_request_has_one(self):
        reqs = [make_sampling_req(), make_sampling_req()]
        info = SamplingBatchInfo.for_launch(reqs, vocab_size=VOCAB_SIZE, device=DEVICE)
        self.assertIsNone(info.grammars)
        self.assertFalse(info.facts.grammar)

        grammar = object()
        reqs[1].grammar = grammar
        info = SamplingBatchInfo.for_launch(reqs, vocab_size=VOCAB_SIZE, device=DEVICE)
        self.assertEqual(info.grammars, [None, grammar])
        self.assertTrue(info.facts.grammar)

    def test_stage_facts_follow_the_rows_and_keep_the_param_facts(self):
        greedy = SamplingFacts(all_greedy=True)
        info = SamplingBatchInfo.for_launch(
            [make_sampling_req()],
            vocab_size=VOCAB_SIZE,
            device=DEVICE,
            facts=greedy,
        )
        self.assertEqual(info.facts, greedy)

        penalties = object()
        info = SamplingBatchInfo.for_launch(
            [make_sampling_req()],
            vocab_size=VOCAB_SIZE,
            device=DEVICE,
            facts=greedy,
            penalties=penalties,
            watermark=object(),
            sampling_seeds=torch.zeros(1, dtype=torch.int64),
        )
        self.assertIs(info.penalties, penalties)
        self.assertEqual(
            info.facts,
            SamplingFacts(all_greedy=True, watermark=True, penalties=True, seeded=True),
        )

        with envs.SGLANG_SANITIZE_NAN_LOGITS.override(True):
            info = SamplingBatchInfo.for_launch(
                [make_sampling_req()],
                vocab_size=VOCAB_SIZE,
                device=DEVICE,
                facts=greedy,
            )
        self.assertTrue(info.facts.edits_logits)

    def test_custom_logit_processor_grouping(self):
        publish_sampling_context(self, enable_custom_logit_processor=True)

        req1 = make_sampling_req(
            custom_logit_processor=DisallowedTokensLogitsProcessor.to_str(),
            custom_params={"token_ids": [1]},
        )
        req2 = make_sampling_req()

        info = SamplingBatchInfo.for_launch(
            [req1, req2], vocab_size=VOCAB_SIZE, device=DEVICE
        )

        self.assertTrue(info.facts.custom_logit_processor)
        self.assertEqual(len(info.custom_logit_processors), 1)
        entry = info.custom_logit_processors[0]
        self.assertIsInstance(entry.processor, DisallowedTokensLogitsProcessor)
        self.assertEqual(entry.rows_host, [0])
        self.assertEqual(entry.rows.tolist(), entry.rows_host)
        self.assertEqual(entry.rows.dtype, torch.long)
        self.assertEqual(len(info.custom_params), 2)


if __name__ == "__main__":
    unittest.main()
