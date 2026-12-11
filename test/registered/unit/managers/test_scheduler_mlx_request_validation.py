"""Scheduler containment for unsupported MLX output logprobs."""

import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestSchedulerMlxRequestValidation(CustomTestCase):
    def test_mlx_logprob_requires_sampling_before_admission(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_session_radix_cache = False
        scheduler.model_config = SimpleNamespace(
            hf_eos_token_id={1},
            token_id_vocab_size=128,
        )
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.kv_events_publisher = SimpleNamespace(
            enable_kv_cache_events=False, storage_publishes_kv_events=False
        )
        scheduler.tokenizer = None
        scheduler.uocr_runtime = None
        scheduler.dllm_config = None
        scheduler.validate_dllm_request = MagicMock(return_value=None)
        scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.request_retirer = MagicMock()

        recv_req = MagicMock(
            session_params=None,
            session_id=None,
            input_embeds=None,
            bootstrap_port=1,
            return_logprob=True,
            logprob_start_len=-1,
            token_ids_logprob=None,
            mm_inputs=None,
        )
        req = MagicMock(return_logprob=True, return_sampling_mask=False, kv_hints=None)
        with (
            patch(
                "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
                return_value=1,
            ),
            patch("sglang.srt.managers.scheduler.Req", return_value=req),
            patch("sglang.srt.managers.scheduler.use_mlx", return_value=True),
            patch(
                "sglang.srt.managers.scheduler.get_device",
                return_value=SimpleNamespace(mlx_enable_sampling=False),
            ),
        ):
            scheduler.handle_generate_request(recv_req)

        reason = req.finish_outside_step.call_args.args[0]
        self.assertEqual(reason.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(
            reason.message,
            "Output logprobs on the MLX backend require --mlx-enable-sampling.",
        )
        scheduler.request_retirer.retire_unadmitted.assert_called_once_with(req)


if __name__ == "__main__":
    unittest.main()
