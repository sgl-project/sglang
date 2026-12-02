"""A speculative mixed step samples its grammar rows after the sampling barrier."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _run_step(forward_mode: ForwardMode, has_grammar: bool) -> MagicMock:
    """Run one non-verify target step; return the mock recording barrier and
    sample calls in order."""
    calls = MagicMock()
    worker = TpModelWorker.__new__(TpModelWorker)
    worker.sampling_barrier = calls.barrier
    worker.dllm_algorithm = None
    worker.hicache_layer_transfer_counter = None
    worker.pp_group = SimpleNamespace(is_last_rank=True)
    worker.enable_overlap = True
    worker.enable_spec = True
    model_runner = worker._model_runner = MagicMock(forward_observer=None)
    model_runner.sample = calls.sample

    forward_batch = MagicMock(forward_mode=forward_mode, is_prefill_only=False)

    def forward(fb, **kwargs):
        # The eager runner runs a mixed batch as EXTEND.
        fb.forward_mode = ForwardMode.EXTEND
        return SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=None),
            can_run_graph=False,
            expert_distribution_metrics=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )

    model_runner.forward.side_effect = forward
    batch = SimpleNamespace(
        forward_mode=forward_mode,
        has_grammar=has_grammar,
        hicache_consumer_index=-1,
        beam_tail=None,
        reqs=[SimpleNamespace(beam_group=None)],
    )
    with (
        patch("sglang.srt.managers.tp_worker.get_exec") as get_exec,
        patch(
            "sglang.srt.managers.tp_worker.ForwardBatch.init_new",
            return_value=forward_batch,
        ),
    ):
        get_exec.return_value.features.enable_encoder_swa_bounded_replay = False
        worker.forward_batch_generation(batch)
    return calls


class TestMixedGrammarSamplingBarrier(CustomTestCase):
    def test_mixed_grammar_step_samples_after_the_barrier(self):
        calls = _run_step(ForwardMode.MIXED, has_grammar=True)
        self.assertEqual(
            [name for name, _, _ in calls.mock_calls], ["barrier", "sample"]
        )

    def test_other_steps_skip_the_barrier(self):
        for forward_mode, has_grammar in (
            (ForwardMode.EXTEND, True),
            (ForwardMode.MIXED, False),
        ):
            with self.subTest(forward_mode=forward_mode, has_grammar=has_grammar):
                calls = _run_step(forward_mode, has_grammar)
                self.assertEqual([name for name, _, _ in calls.mock_calls], ["sample"])


if __name__ == "__main__":
    unittest.main()
