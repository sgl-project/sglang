"""Scheduler admission: the speculative algorithm validates each request."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.scheduler_test_utils import idle_penalty_status_pool

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestSchedulerSpecRequestValidation(CustomTestCase):
    def _new_scheduler(self, spec_algorithm) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_session_radix_cache = False
        scheduler.model_config = SimpleNamespace(
            hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=128
        )
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.tokenizer = None
        scheduler.dllm_config = None
        scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
        scheduler._record_kv_event_lora_name = MagicMock()
        scheduler.spec_algorithm = spec_algorithm
        scheduler.enable_overlap = False
        scheduler.init_req_max_new_tokens = MagicMock()
        scheduler._add_request_to_queue = MagicMock()
        scheduler.output_streamer = MagicMock()
        scheduler.tree_cache = MagicMock()
        scheduler.beam_coordinator = MagicMock()
        scheduler.hisparse_coordinator = None
        scheduler.uocr_runtime = None
        scheduler.send_abort_output = MagicMock()
        scheduler.penalty_status_pool = idle_penalty_status_pool()
        scheduler.init_request_retirer()
        return scheduler

    def _handle(self, scheduler: Scheduler, mm_inputs=None) -> MagicMock:
        recv_req = MagicMock(
            session_params=None,
            session_id=None,
            input_embeds=None,
            bootstrap_port=1,
            mm_inputs=mm_inputs,
            pp_prefetch_ticketed=False,
        )
        req = MagicMock(return_sampling_mask=False, return_logprob=False)
        with (
            patch(
                "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
                return_value=1,
            ),
            patch("sglang.srt.managers.scheduler.Req", return_value=req),
        ):
            scheduler.handle_generate_request(recv_req)
        return req

    def _assert_aborted(self, scheduler: Scheduler, req: MagicMock, error: str):
        req.set_finish_with_abort.assert_called_once_with(error)
        scheduler.init_req_max_new_tokens.assert_called_once_with(req)
        scheduler._add_request_to_queue.assert_called_once_with(req)

    def test_builtin_algorithms_admit_every_request(self):
        """The builtins' own checks stay in the scheduler; their
        validate_request rejects nothing, multimodal requests included."""
        for algo in (SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.EAGLE3):
            with self.subTest(algo=algo):
                self.assertIsNone(
                    algo.validate_request(
                        MagicMock(), has_mm_inputs=True, enable_overlap=True
                    )
                )

    def test_plugin_algorithm_rejection_is_aborted_before_admission(self):
        """A plugin algorithm's validate_request reaches the scheduler's abort
        path, with the request's multimodal-ness, which ``req`` does not carry
        yet."""
        error = "Plugin algorithm cannot serve this request."
        seen = []

        class _Algo(CustomSpecAlgo):
            def validate_request(self, req, *, has_mm_inputs, enable_overlap):
                seen.append((has_mm_inputs, enable_overlap))
                return error

        scheduler = self._new_scheduler(_Algo("MY_SPEC", factory=MagicMock()))
        req = self._handle(scheduler, mm_inputs=MagicMock())

        self.assertEqual(seen, [(True, False)])
        self._assert_aborted(scheduler, req, error)

    def test_plugin_algorithm_without_multimodal_support_rejects_mm_requests(self):
        """supports_mm_inputs() False is enough: the default validate_request
        turns it into the rejection, and admits text requests."""

        class _TextOnly(CustomSpecAlgo):
            def supports_mm_inputs(self) -> bool:
                return False

        algo = _TextOnly("TEXT_ONLY_SPEC", factory=MagicMock())
        scheduler = self._new_scheduler(algo)
        req = self._handle(scheduler, mm_inputs=MagicMock())
        self._assert_aborted(
            scheduler,
            req,
            "Speculative algorithm TEXT_ONLY_SPEC does not support multimodal inputs.",
        )

        self.assertIsNone(
            algo.validate_request(
                MagicMock(), has_mm_inputs=False, enable_overlap=False
            )
        )


if __name__ == "__main__":
    unittest.main()
