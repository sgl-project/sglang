"""Unit tests for Scheduler.should_process_last_batch_early: when the overlap loop
processes the last batch's result before scheduling the next one."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(
    forward_mode=ForwardMode.EXTEND,
    num_reqs=1,
    chunked_req=None,
    after_idle_gap=True,
    stream=True,
):
    reqs = [SimpleNamespace(stream=stream) for _ in range(num_reqs)]
    return SimpleNamespace(
        forward_mode=forward_mode,
        is_extend_in_batch=forward_mode.is_extend(),
        after_idle_gap=after_idle_gap,
        chunked_req=chunked_req,
        dllm_config=None,
        spec_algorithm=None,
        has_grammar=False,
        reqs=reqs,
        is_empty=lambda: not reqs,
        grammar_needs_sync=lambda: False,
        custom_logit_processor_needs_sync=lambda mixed_chunk=False: False,
    )


def _scheduler(
    num_decoding=0,
    require_mlp_sync=False,
    disaggregation_mode=DisaggregationMode.NULL,
    is_generation=True,
    waiting_queue=(),
):
    return SimpleNamespace(
        is_generation=is_generation,
        require_mlp_sync=require_mlp_sync,
        disaggregation_mode=disaggregation_mode,
        is_mixed_chunk=False,
        waiting_queue=list(waiting_queue),
        running_batch=_batch(forward_mode=ForwardMode.DECODE, num_reqs=num_decoding),
    )


class TestIdlePrefillOnRocm(CustomTestCase):
    """Issue 50920: on ROCm, a prefill launched from an idle server had its result
    processed only after the next prefill's host-bound launch, so the first request
    of a burst waited for the second's launch before its first token."""

    def _early(self, scheduler, last_batch, is_hip=True, switch=True):
        with (
            patch("sglang.srt.managers.scheduler._is_hip", is_hip),
            patch(
                "sglang.srt.managers.scheduler.decode_tracking_needs_sync",
                return_value=False,
            ),
            envs.SGLANG_ENABLE_ROCM_EARLY_PREFILL_RESULT_WHEN_IDLE.override(switch),
            envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
        ):
            return Scheduler.should_process_last_batch_early(scheduler, last_batch)

    def test_prefill_with_nothing_decoding_is_processed_early(self):
        self.assertTrue(self._early(_scheduler(), _batch()))

    def test_back_to_back_prefill_keeps_overlap(self):
        # The previous prefill's requests finished at prefill (max_new_tokens 1),
        # so nothing is decoding, but the server was not idle.
        last_batch = _batch(after_idle_gap=False)
        self.assertFalse(self._early(_scheduler(), last_batch))

    def test_non_generation_model_keeps_overlap(self):
        # Embedding and reward requests finish at prefill: nothing ever decodes.
        scheduler = _scheduler(is_generation=False)
        self.assertFalse(self._early(scheduler, _batch()))

    def test_prefill_next_to_decodes_keeps_overlap(self):
        self.assertFalse(self._early(_scheduler(num_decoding=3), _batch()))

    def test_unfinished_chunked_prefill_keeps_overlap(self):
        last_batch = _batch(chunked_req=object())
        self.assertFalse(self._early(_scheduler(), last_batch))

    def test_dp_attention_keeps_overlap(self):
        # Running-batch emptiness differs between DP ranks; deciding on it
        # would desync them.
        scheduler = _scheduler(require_mlp_sync=True)
        self.assertFalse(self._early(scheduler, _batch()))

    def test_disaggregation_decode_unchanged(self):
        scheduler = _scheduler(disaggregation_mode=DisaggregationMode.DECODE)
        self.assertFalse(self._early(scheduler, _batch()))

    def test_decode_batch_unchanged(self):
        last_batch = _batch(forward_mode=ForwardMode.DECODE)
        self.assertFalse(self._early(_scheduler(), last_batch))

    def test_switch_off_keeps_overlap(self):
        self.assertFalse(self._early(_scheduler(), _batch(), switch=False))

    def test_cuda_unchanged(self):
        self.assertFalse(self._early(_scheduler(), _batch(), is_hip=False))

    def test_no_last_batch(self):
        self.assertFalse(self._early(_scheduler(), None))

    def test_mixed_batch_after_idle_gap_keeps_overlap(self):
        mixed = _batch(forward_mode=ForwardMode.MIXED, after_idle_gap=True)
        self.assertFalse(self._early(_scheduler(), mixed))

    def test_non_streaming_alone_keeps_overlap_until_waiting_prefill(self):
        non_stream = _batch(stream=False)
        self.assertFalse(self._early(_scheduler(waiting_queue=[]), non_stream))
        self.assertTrue(self._early(_scheduler(waiting_queue=[object()]), non_stream))


if __name__ == "__main__":
    unittest.main()
