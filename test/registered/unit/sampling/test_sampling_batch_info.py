"""Unit tests for srt/sampling/sampling_batch_info.py — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=26, suite="base-a-test-cpu")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")

import dataclasses
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.custom_logit_processor import (
    UOCR_PAGE_GUARD_PROCESSOR,
    DisallowedTokensLogitsProcessor,
)
from sglang.srt.sampling.grammar_mask import build_grammar_mask
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params_pool import SamplingRows
from sglang.srt.sampling.sampling_pipeline import (
    SamplingPipeline,
    VerifyStep,
    _adjust_before_watermark,
)
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.test.sampling_test_utils import dense_logit_bias_rows
from sglang.test.test_utils import CustomTestCase

VOCAB_SIZE = 32
DEVICE = "cpu"


# Helper: construct a minimal SamplingBatchInfo
def _tables_step(additive, scaling=None):
    """A step whose penalty tables are given."""
    step = SimpleNamespace(logit_penalties=lambda: (additive, scaling))
    step.apply = partial(PenaltyRows.apply, step)
    return step


def _make_info(**overrides):
    """Create a SamplingBatchInfo with sane defaults for testing."""
    return SamplingBatchInfo(vocab_size=VOCAB_SIZE, device=DEVICE, **overrides)


def _rows(**overrides):
    """Gathered rows with no seeds, penalties, or watermark unless given."""
    rows = SamplingRows(**dict.fromkeys(SamplingRows._fields))
    return rows._replace(**{"facts": SamplingFacts(), **overrides})


def _serial_batched_fill(entries, vocab_mask):
    for entry in entries:
        entry.grammar.fill_vocab_mask(vocab_mask, entry.row)


def _grammar(vocab_mask, apply_vocab_mask):
    """An active grammar whose step mask is `vocab_mask`."""
    grammar = MagicMock(finished=False)
    grammar.is_terminated.return_value = False
    grammar.allocate_vocab_mask.return_value = vocab_mask
    grammar.move_vocab_mask.side_effect = lambda mask, device: mask
    grammar.apply_vocab_mask.side_effect = apply_vocab_mask
    return grammar


# SamplingPipeline
class TestSamplingPipelineOrder(CustomTestCase):
    def _deferred_decode_case(self):
        from sglang.srt.layers.sampler import Sampler

        self.enterContext(patch("sglang.srt.layers.sampler._is_hip", True))
        self.enterContext(patch("sglang.srt.layers.sampler._use_aiter", False))
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        full = torch.arange(VOCAB_SIZE, dtype=torch.float32).reshape(1, -1)
        peer = full[:, VOCAB_SIZE // 2 :]

        class Processor:
            def deferred_argmax(self, local, *, torch_compatible):
                assert torch_compatible
                return torch.cat((local, peer), -1).argmax(-1)

            def finish_deferred_gather(self, local):
                return torch.cat((local, peer), -1)

        info = _make_info(facts=SamplingFacts(all_greedy=True))
        output = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_logits_shard=full[:, : VOCAB_SIZE // 2],
            next_token_logits_deferred_processor=Processor(),
        )
        batch = SimpleNamespace(
            sampling_info=info,
            return_logprob=False,
            top_logprobs_nums=[0],
            token_ids_logprobs=[None],
            positions=torch.tensor([0]),
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        )
        return (
            SamplingPipeline(
                sampler=sampler, watermark=None, sharded_greedy_allowed=True
            ),
            output,
            batch,
        )

    def test_deferred_greedy_selects_global_token_and_releases_shard(self):
        """Decode's local shard must select the peer winner and expose no partial logits."""
        from contextlib import ExitStack

        from sglang.srt.environ import envs

        pipeline, output, batch = self._deferred_decode_case()
        with ExitStack() as stack:
            for name in (
                "SGLANG_SANITIZE_NAN_LOGITS",
                "SGLANG_ENABLE_NAN_LOGITS_CHECK",
                "SGLANG_ENABLE_ASYNC_ASSERT",
            ):
                stack.enter_context(getattr(envs, name).override(False))
            stack.enter_context(
                patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False)
            )
            ids = pipeline.sample(output, batch, observer=None, graph_token_ids=None)
        self.assertEqual(ids.tolist(), [VOCAB_SIZE - 1])
        self.assertIsNone(output.next_token_logits)
        self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_deferred_decode_gathers_before_global_logit_bias(self):
        """A bias on a peer token needs full logits before the pipeline applies it."""
        pipeline, output, batch = self._deferred_decode_case()
        batch.sampling_info.logit_bias = LogitBiasRows(
            rows=torch.tensor([0]),
            token_ids=torch.tensor([VOCAB_SIZE - 2]),
            values=torch.tensor([100.0]),
        )
        batch.sampling_info.facts = SamplingFacts(all_greedy=True, logit_bias=True)
        with patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False):
            ids = pipeline.sample(output, batch, observer=None, graph_token_ids=None)
        self.assertEqual(ids.tolist(), [VOCAB_SIZE - 2])
        self.assertEqual(output.next_token_logits.shape, (1, VOCAB_SIZE))
        self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_deferred_decode_peer_veto_preserves_full_logits(self):
        """A consumer on the other rank must force the full gather on this rank too."""
        pipeline, output, batch = self._deferred_decode_case()
        pipeline = SamplingPipeline(
            sampler=pipeline.sampler, watermark=None, sharded_greedy_allowed=False
        )
        with patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False):
            ids = pipeline.sample(output, batch, observer=None, graph_token_ids=None)
        self.assertEqual(ids.tolist(), [VOCAB_SIZE - 1])
        self.assertEqual(output.next_token_logits.shape, (1, VOCAB_SIZE))
        self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_deferred_sample_does_not_clear_cached_graph_output(self):
        """Each replay slices into a new output object; its cleanup must spare the cache."""
        import dataclasses
        from contextlib import ExitStack

        from sglang.srt.environ import envs

        pipeline, cached, batch = self._deferred_decode_case()
        with ExitStack() as stack:
            for name in (
                "SGLANG_SANITIZE_NAN_LOGITS",
                "SGLANG_ENABLE_NAN_LOGITS_CHECK",
                "SGLANG_ENABLE_ASYNC_ASSERT",
            ):
                stack.enter_context(getattr(envs, name).override(False))
            stack.enter_context(
                patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False)
            )
            for _ in range(2):
                output = dataclasses.replace(
                    cached, next_token_logits_shard=cached.next_token_logits_shard[:1]
                )
                ids = pipeline.sample(
                    output, batch, observer=None, graph_token_ids=None
                )
                self.assertEqual(ids.tolist(), [VOCAB_SIZE - 1])
                self.assertIsNone(output.next_token_logits)
                self.assertIsNotNone(cached.next_token_logits_shard)
                self.assertIsNotNone(cached.next_token_logits_deferred_processor)

    def test_sample_runs_every_stage_in_one_fixed_order(self):
        """The NaN probe reads the model's logits before the stages, which run in
        non-speculative sampling's order; the custom processor and sanitize also
        process the watermark's logprob logits."""
        events = []
        info = _make_info()
        info.grammars = [
            _grammar(
                torch.zeros(1, 4),
                lambda logits, vocab_mask: events.append("grammar"),
            )
        ]
        info.penalties = SimpleNamespace(
            apply=lambda logits: events.append("penalty"),
            commit=lambda token_ids: events.append("penalty commit"),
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

        def sampler(*args, logprob_logits):
            events.append("sampler")
            return torch.tensor([0])

        pipeline = SamplingPipeline(
            sampler=sampler,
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
        info.facts = SamplingFacts(custom_logit_processor=True)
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
            pipeline.sample(
                logits_output, forward_batch, observer=None, graph_token_ids=None
            )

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
                    next_token_logits=logits, resolve_next_token_logits=lambda: logits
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
        with top_p=1 and min_p=0; the batch keeps its params."""
        filters = dict(
            top_ps=torch.tensor([0.75, 0.5]), min_ps=torch.tensor([0.25, 0.125])
        )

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

        info = _make_info(**filters)
        pipeline = SamplingPipeline(
            sampler=sampler,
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
            graph_token_ids=None,
        )
        self.assertEqual(drawn_with[0].top_ps.tolist(), [1.0, 0.5])
        self.assertEqual(drawn_with[0].min_ps.tolist(), [0.0, 0.125])
        self.assertEqual(info.top_ps.tolist(), [0.75, 0.5])

    def test_observer_sees_production_constraint_boundary(self):
        events = []

        class Observer:
            def before_grammar(self, logits, sampling_info):
                events.append(("before", logits.clone()))
                return object()

        grammar = _grammar(
            torch.ones(1, VOCAB_SIZE),
            lambda logits, vocab_mask: logits.fill_(-4.0),
        )
        info = _make_info()
        info.penalties = _tables_step(torch.ones(1, VOCAB_SIZE))
        info.grammars = [grammar]
        info.logit_bias = dense_logit_bias_rows(torch.full((1, VOCAB_SIZE), 2.0))
        logits = torch.zeros(1, VOCAB_SIZE)

        state = _adjust_before_watermark(logits, info, observer=Observer())

        self.assertIsNotNone(state)
        self.assertTrue(torch.equal(events[0][1], torch.ones_like(logits)))
        self.assertEqual(len(events), 1)
        self.assertTrue(torch.equal(logits, torch.full_like(logits, -2.0)))
        grammar.apply_vocab_mask.assert_called_once()

    def test_observer_path_preserves_production_logit_transforms(self):
        class Observer:
            def before_grammar(self, logits, sampling_info):
                return object()

        def make_info():
            grammar = _grammar(
                torch.linspace(-2.0, 0.0, VOCAB_SIZE).unsqueeze(0),
                lambda logits, vocab_mask: logits.add_(vocab_mask),
            )
            info = _make_info()
            info.penalties = _tables_step(
                torch.linspace(-0.5, 0.5, VOCAB_SIZE).unsqueeze(0),
                torch.linspace(1.0, 1.5, VOCAB_SIZE).unsqueeze(0),
            )
            info.grammars = [grammar]
            info.logit_bias = dense_logit_bias_rows(
                torch.linspace(0.0, 1.0, VOCAB_SIZE).unsqueeze(0)
            )
            return info

        ordinary = make_info()
        observed = make_info()
        ordinary_logits = torch.linspace(-3.0, 3.0, VOCAB_SIZE).unsqueeze(0)
        observed_logits = ordinary_logits.clone()

        _adjust_before_watermark(ordinary_logits, ordinary, observer=None)
        _adjust_before_watermark(observed_logits, observed, observer=Observer())

        self.assertTrue(torch.equal(observed_logits, ordinary_logits))


# build_grammar_mask
class TestBuildGrammarMask(CustomTestCase):
    def test_no_grammars_builds_no_mask(self):
        for grammars in (None, []):
            self.assertIsNone(
                build_grammar_mask(grammars, vocab_size=VOCAB_SIZE, device=DEVICE)
            )

    def test_mixed_grammars_only_active_fills(self):
        """Test that finished, terminated, and None grammars are skipped."""
        active = MagicMock()
        active.finished = False
        active.is_terminated.return_value = False
        active.fill_vocab_mask_batched.side_effect = _serial_batched_fill
        active.allocate_vocab_mask.return_value = torch.zeros(4, VOCAB_SIZE)
        active.move_vocab_mask.return_value = torch.zeros(4, VOCAB_SIZE)

        finished = MagicMock()
        finished.finished = True

        terminated = MagicMock()
        terminated.finished = False
        terminated.is_terminated.return_value = True

        build_grammar_mask(
            [None, active, finished, terminated], vocab_size=VOCAB_SIZE, device=DEVICE
        )

        active.fill_vocab_mask_batched.assert_called_once()
        active.fill_vocab_mask.assert_called_once_with(ANY, 1)
        finished.fill_vocab_mask.assert_not_called()
        terminated.fill_vocab_mask.assert_not_called()

    def test_batched_fill_skips_serial_loop(self):
        """A backend with a batched kernel must not also run the serial fill."""
        active = MagicMock()
        active.finished = False
        active.is_terminated.return_value = False
        active.allocate_vocab_mask.return_value = torch.zeros(2, VOCAB_SIZE)
        active.move_vocab_mask.return_value = torch.zeros(2, VOCAB_SIZE)

        other = MagicMock()
        other.finished = False
        other.is_terminated.return_value = False

        build_grammar_mask([active, other], vocab_size=VOCAB_SIZE, device=DEVICE)

        # The batched call happened with both active rows; serial fill skipped.
        active.fill_vocab_mask_batched.assert_called_once()
        entries, _mask = active.fill_vocab_mask_batched.call_args.args
        self.assertEqual([e.row for e in entries], [0, 1])
        active.fill_vocab_mask.assert_not_called()
        other.fill_vocab_mask.assert_not_called()


# copy_for_forward
class TestCopyForForward(CustomTestCase):
    def test_copy_matches_dataclasses_replace(self):
        """The one-dict-update copy holds exactly what dataclasses.replace holds,
        and leaves the step's penalty tables to sampling."""
        info = _make_info()
        step = MagicMock()
        info.penalties = step
        copied = info.copy_for_forward()
        replaced = dataclasses.replace(info)
        step.logit_penalties.assert_not_called()
        self.assertIs(type(copied), SamplingBatchInfo)
        self.assertIsNot(copied, info)
        self.assertEqual(copied.__dict__.keys(), replaced.__dict__.keys())
        for name, value in replaced.__dict__.items():
            self.assertIs(copied.__dict__[name], value, name)
        # The copy skips __init__: a __post_init__ or an init=False field would
        # make it differ from dataclasses.replace.
        self.assertNotIn("__post_init__", dir(SamplingBatchInfo))
        self.assertTrue(all(f.init for f in dataclasses.fields(SamplingBatchInfo)))


class TestStepBuilds(CustomTestCase):
    def setUp(self):
        super().setUp()
        # These read a flag from the exec bag; give each test a mutable
        # stand-in so it does not depend on a published (or leaked) process
        # context.
        self._exec_ns = SimpleNamespace(
            features=SimpleNamespace(enable_custom_logit_processor=False),
        )
        exec_patch = patch(
            "sglang.srt.sampling.sampling_batch_info.get_exec",
            return_value=self._exec_ns,
        )
        exec_patch.start()
        self.addCleanup(exec_patch.stop)

    def _make_req(
        self,
        top_k=-1,
        freq=0.0,
        presence=0.0,
        min_tokens=0,
        stop_ids=None,
        eos_id=2,
        mask_mode=None,
    ):
        req = MagicMock()
        req.sampling_params.top_k = top_k
        req.sampling_params.frequency_penalty = freq
        req.sampling_params.presence_penalty = presence
        req.sampling_params.min_new_tokens = min_tokens
        req.sampling_params.logit_bias = None
        req.sampling_params.stop_token_ids = stop_ids
        req.sampling_params.custom_params = None
        req.custom_logit_processor = None
        req.grammar = None
        req.return_sampling_mask = mask_mode is not None
        req.sampling_logprobs_mode = mask_mode
        req.tokenizer.additional_stop_token_ids = None
        req.tokenizer.eos_token_id = eos_id
        return req

    def test_mask_rows(self):
        """Mask rows index the batch; support rows index the mask rows."""
        reqs = [
            self._make_req(top_k=5),
            self._make_req(top_k=7, mask_mode="full"),
            self._make_req(top_k=50, mask_mode="support"),
            self._make_req(top_k=3, mask_mode="support"),
        ]
        info = _make_info()
        info.set_launch_state(reqs, _rows(), num_prefill_rows=0)
        self.assertEqual(info.sampling_mask_batch_indices.tolist(), [1, 2, 3])
        self.assertEqual(
            info.sampling_support_logprobs_capture_indices.tolist(), [1, 2]
        )
        self.assertEqual(info.sampling_mask_top_ks, [1, 7, 50, 3])

        info.set_launch_state(reqs[:2], _rows(), num_prefill_rows=0)
        self.assertEqual(info.sampling_mask_batch_indices.tolist(), [1])
        self.assertIsNone(info.sampling_support_logprobs_capture_indices)

        info.set_launch_state(reqs[:1], _rows(), num_prefill_rows=0)
        self.assertIsNone(info.sampling_mask_batch_indices)
        self.assertIsNone(info.sampling_mask_top_ks)

    def test_builtin_page_guard_reaches_logits_with_external_processors_disabled(self):
        from array import array

        from sglang.srt.sampling.custom_logit_processor import (
            apply_custom_logit_processor,
        )

        req = self._make_req()
        req.origin_input_ids = array("q", [7, 20])
        req.output_ids = array("q", [7, 10, 11, 12, 13])
        req.uocr_doc = None
        req.page_guard_state = None
        req.custom_logit_processor = UOCR_PAGE_GUARD_PROCESSOR
        req.sampling_params.custom_params = dict(
            __req__=req,
            page_token_id=7,
            eos_token_id=1,
            max_page_tokens=3,
        )
        info = _make_info()
        info.set_launch_state([req], _rows(), num_prefill_rows=0)
        self.assertTrue(info.facts.custom_logit_processor)
        logits = torch.zeros(1, VOCAB_SIZE)
        apply_custom_logit_processor(logits, info)
        self.assertEqual(torch.isfinite(logits[0]).nonzero().flatten().tolist(), [1])
        self.assertFalse(self._exec_ns.features.enable_custom_logit_processor)

    def test_grammars_are_set_only_when_a_request_has_one(self):
        reqs = [self._make_req(), self._make_req()]
        info = _make_info()
        info.set_launch_state(reqs, _rows(), num_prefill_rows=0)
        self.assertIsNone(info.grammars)
        self.assertFalse(info.facts.grammar)

        grammar = object()
        reqs[1].grammar = grammar
        info.set_launch_state(reqs, _rows(), num_prefill_rows=0)
        self.assertEqual(info.grammars, [None, grammar])
        self.assertTrue(info.facts.grammar)

    def test_stage_facts_follow_the_rows_and_keep_the_param_facts(self):
        info = _make_info()
        greedy = SamplingFacts(all_greedy=True)
        info.set_launch_state(
            [self._make_req()], _rows(facts=greedy), num_prefill_rows=0
        )
        self.assertEqual(info.facts, greedy)

        penalties = object()
        rows = _rows(
            facts=greedy,
            penalties=penalties,
            watermark=object(),
            sampling_seeds=torch.zeros(1, dtype=torch.int64),
        )
        info.set_launch_state([self._make_req()], rows, num_prefill_rows=0)
        self.assertIs(info.penalties, penalties)
        self.assertEqual(
            info.facts,
            SamplingFacts(all_greedy=True, watermark=True, penalties=True, seeded=True),
        )

        with envs.SGLANG_SANITIZE_NAN_LOGITS.override(True):
            info.set_launch_state(
                [self._make_req()], _rows(facts=greedy), num_prefill_rows=0
            )
        self.assertTrue(info.facts.edits_logits)

    def test_external_processor_still_requires_the_enable_flag(self):
        req = self._make_req()
        req.custom_logit_processor = DisallowedTokensLogitsProcessor.to_str()
        info = _make_info()
        info.set_launch_state([req], _rows(), num_prefill_rows=0)
        self.assertFalse(info.facts.custom_logit_processor)
        self.assertIsNone(info.custom_logit_processors)

    def test_custom_logit_processor_grouping(self):
        """Test deserialization and grouping of custom logit processors."""
        self._exec_ns.features.enable_custom_logit_processor = True

        proc_str = DisallowedTokensLogitsProcessor.to_str()
        req1 = self._make_req()
        req1.custom_logit_processor = proc_str
        req1.sampling_params.custom_params = {"token_ids": [1]}
        req2 = self._make_req()
        req2.custom_logit_processor = None  # no processor
        req2.sampling_params.custom_params = None

        info = _make_info()
        info.set_launch_state([req1, req2], _rows(), num_prefill_rows=0)

        self.assertTrue(info.facts.custom_logit_processor)
        self.assertIsNotNone(info.custom_logit_processors)
        self.assertEqual(len(info.custom_logit_processors), 1)
        entry = info.custom_logit_processors[0]
        self.assertIsInstance(entry.processor, DisallowedTokensLogitsProcessor)
        self.assertEqual(entry.rows_host, [0])
        self.assertEqual(entry.rows.tolist(), entry.rows_host)
        self.assertEqual(entry.rows.dtype, torch.long)
        # custom_params should be collected for all reqs
        self.assertEqual(len(info.custom_params), 2)


if __name__ == "__main__":
    unittest.main()
