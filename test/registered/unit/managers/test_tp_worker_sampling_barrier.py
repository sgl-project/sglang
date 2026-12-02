"""A step whose decode rows read a queued result samples after the sampling
barrier; a first-row-only custom logit processor still delays the sample."""

import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Req:
    beam_group = None


def _run_step(
    forward_mode: ForwardMode,
    *,
    spec: bool,
    num_prefill_rows: int,
    grammar: bool = False,
    row_prefix_processor: Optional[bool] = None,
):
    """Run one non-verify target step of two requests; return the mock recording
    barrier and sample calls in order, the requests, and the step's result."""
    calls = MagicMock()
    reqs = [_Req(), _Req()]
    calls.barrier.return_value = {reqs[1]: [5, 6]}
    worker = TpModelWorker.__new__(TpModelWorker)
    worker.sampling_barrier = calls.barrier
    worker.dllm_algorithm = None
    worker.hicache_layer_transfer_counter = None
    worker.pp_group = SimpleNamespace(is_last_rank=True)
    worker.enable_overlap = True
    worker.enable_spec = spec
    model_runner = worker._model_runner = MagicMock(forward_observer=None)
    model_runner.sample = calls.sample

    processors = (
        None
        if row_prefix_processor is None
        else [
            SimpleNamespace(
                processor=SimpleNamespace(supports_row_prefix=row_prefix_processor)
            )
        ]
    )
    forward_batch = MagicMock(
        forward_mode=forward_mode,
        is_prefill_only=False,
        sampling_info=SimpleNamespace(
            facts=SimpleNamespace(
                grammar=grammar, custom_logit_processor=processors is not None
            ),
            custom_logit_processors=processors,
        ),
    )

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
        hicache_consumer_index=-1,
        beam_tail=None,
        reqs=reqs,
        num_prefill_rows=lambda: num_prefill_rows,
    )
    with (
        patch("sglang.srt.managers.tp_worker.get_exec") as get_exec,
        patch(
            "sglang.srt.managers.tp_worker.ForwardBatch.init_new",
            return_value=forward_batch,
        ),
    ):
        get_exec.return_value.features.enable_encoder_swa_bounded_replay = False
        result = worker.forward_batch_generation(batch)
    return calls, result


class TestTpWorkerSamplingBarrier(CustomTestCase):
    def test_decode_rows_sample_after_the_barrier(self):
        for forward_mode, spec, num_prefill_rows, kwargs, row_prefixes in (
            (ForwardMode.DECODE, False, 0, dict(grammar=True), None),
            (
                ForwardMode.DECODE,
                False,
                0,
                dict(row_prefix_processor=True),
                [[], [5, 6]],
            ),
            # A DP rank's decode rows run as an extend.
            (ForwardMode.EXTEND, False, 0, dict(grammar=True), None),
            (ForwardMode.MIXED, False, 1, dict(grammar=True), None),
            (ForwardMode.MIXED, True, 1, dict(grammar=True), None),
        ):
            with self.subTest(forward_mode=forward_mode, spec=spec, **kwargs):
                calls, _ = _run_step(
                    forward_mode, spec=spec, num_prefill_rows=num_prefill_rows, **kwargs
                )
                self.assertEqual(
                    [name for name, _, _ in calls.mock_calls], ["barrier", "sample"]
                )
                self.assertEqual(
                    calls.sample.call_args.kwargs["row_prefixes"], row_prefixes
                )

    def test_other_steps_sample_without_the_barrier(self):
        for forward_mode, spec, num_prefill_rows, kwargs in (
            (ForwardMode.EXTEND, False, 2, dict(grammar=True)),
            (ForwardMode.EXTEND, True, 2, dict(grammar=True)),
            (ForwardMode.DECODE, True, 0, dict(grammar=True)),
            (ForwardMode.MIXED, True, 1, dict(row_prefix_processor=True)),
            (ForwardMode.DECODE, False, 0, dict()),
        ):
            with self.subTest(forward_mode=forward_mode, spec=spec, **kwargs):
                calls, _ = _run_step(
                    forward_mode, spec=spec, num_prefill_rows=num_prefill_rows, **kwargs
                )
                self.assertEqual([name for name, _, _ in calls.mock_calls], ["sample"])
                self.assertIsNone(calls.sample.call_args.kwargs["row_prefixes"])

    def test_a_first_row_only_processor_delays_the_sample(self):
        calls, result = _run_step(
            ForwardMode.DECODE,
            spec=False,
            num_prefill_rows=0,
            grammar=True,
            row_prefix_processor=False,
        )
        self.assertEqual(calls.mock_calls, [])
        self.assertIsNotNone(result.delay_sample_func)


if __name__ == "__main__":
    unittest.main()
