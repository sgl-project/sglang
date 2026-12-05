"""Reject PD requests the metadata buffers cannot carry before entering transfer queues."""

import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.test.scheduler_test_utils import idle_penalty_status_pool

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _handle_pd_request(mode, req):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.enable_session_radix_cache = False
    scheduler.model_config = SimpleNamespace(
        hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=120
    )
    scheduler.disaggregation_mode = mode
    scheduler.transfer_backend = TransferBackend.MOONCAKE
    scheduler.disagg_metadata_buffers = SimpleNamespace(enable_sampling_mask=False)
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.tokenizer = None
    scheduler.dllm_config = None
    scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
    scheduler._record_kv_event_lora_name = MagicMock()
    scheduler.spec_algorithm = SimpleNamespace(
        is_dflash_family=lambda: False,
        is_uno=lambda: False,
    )
    scheduler._add_request_to_queue = MagicMock()
    scheduler.output_streamer = MagicMock()
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.send_abort_output = MagicMock()
    scheduler.penalty_status_pool = idle_penalty_status_pool()
    scheduler.init_request_retirer()
    recv_req = MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        bootstrap_port=1,
        bootstrap_room=9,
    )
    req.exit_via = req.send_via = req.kv.retraction_backup = None
    req.kv.holds_kv = req.kv.holds_mamba = False
    with (
        patch(
            "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
            return_value=1,
        ),
        patch("sglang.srt.managers.scheduler.Req", return_value=req) as make_req,
        patch("sglang.srt.managers.scheduler.prepare_abort") as abort,
    ):
        scheduler.handle_generate_request(recv_req)
    return abort, scheduler._add_request_to_queue, make_req


class TestSchedulerSamplingMaskValidation(CustomTestCase):
    def test_disabled_pd_masks_return_bad_request_before_admission(self):
        """Neither PD role may queue mask requests without metadata buffers."""
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                abort, add_to_queue, make_req = _handle_pd_request(
                    mode, MagicMock(return_sampling_mask=True, return_logprob=False)
                )
                self.assertEqual(make_req.call_args.kwargs["vocab_size"], 120)
                abort.assert_called_once()
                self.assertEqual(
                    abort.call_args.kwargs["status_code"], HTTPStatus.BAD_REQUEST
                )
                add_to_queue.assert_not_called()

    def test_pd_top_logprobs_beyond_capacity_return_bad_request_before_admission(
        self,
    ):
        capacity = 8
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            for top_logprobs_num in (capacity, capacity + 1):
                with (
                    self.subTest(mode=mode, top_logprobs_num=top_logprobs_num),
                    get_context().override_server_args(
                        disaggregation_max_top_logprobs_num=capacity
                    ),
                ):
                    req = MagicMock(return_sampling_mask=True, return_logprob=True)
                    req.logprob.top_logprobs_num = top_logprobs_num
                    abort, add_to_queue, _ = _handle_pd_request(mode, req)
                    abort.assert_called_once()
                    self.assertIn(
                        (
                            "top_logprobs_num"
                            if top_logprobs_num > capacity
                            else "return_sampling_mask"
                        ),
                        abort.call_args.args[1],
                    )
                    self.assertEqual(
                        abort.call_args.kwargs["status_code"], HTTPStatus.BAD_REQUEST
                    )
                    add_to_queue.assert_not_called()

    def test_rejected_streaming_turn_leaves_session_idle(self):
        """A turn rejected after `create_req` must not wedge its streaming session."""
        for name in ("sampling_mask", "dllm"):
            with self.subTest(rejection=name):
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.enable_session_radix_cache = False
                scheduler.model_config = SimpleNamespace(
                    hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=128
                )
                scheduler.disaggregation_mode = DisaggregationMode.NULL
                scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
                scheduler.tokenizer = None
                scheduler.dllm_config = None
                scheduler.validate_dllm_request = lambda req: (
                    "dllm rejection" if name == "dllm" else None
                )
                scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
                scheduler._record_kv_event_lora_name = MagicMock()
                scheduler.spec_algorithm = SimpleNamespace(
                    is_dflash_family=lambda: False,
                    is_uno=lambda: False,
                    is_none=lambda: True,
                )
                scheduler.send_abort_output = MagicMock()
                scheduler.output_streamer = MagicMock()
                scheduler.tree_cache = MagicMock()
                scheduler.beam_coordinator = MagicMock()
                scheduler.hisparse_coordinator = None
                scheduler.uocr_runtime = None
                scheduler.penalty_status_pool = idle_penalty_status_pool()
                scheduler.init_request_retirer()
                scheduler.server_args = SimpleNamespace(sampling_mask_max_tokens=64)
                scheduler._create_generation_req = lambda recv_req, **kw: Req(**kw)
                scheduler.session_controller = SessionController(MagicMock())
                scheduler.session_controller.open(
                    SimpleNamespace(
                        session_id="s",
                        capacity_of_str_len=0,
                        streaming=True,
                        timeout=None,
                    )
                )
                session = scheduler.session_controller.get("s")
                recv_req = MagicMock(
                    rid="r",
                    input_ids=array("q", [5, 6, 7]),
                    input_text="",
                    mm_inputs=None,
                    session_id=None,
                    session_params=SimpleNamespace(
                        id="s",
                        rid=None,
                        offset=None,
                        replace=False,
                        drop_previous_output=False,
                    ),
                    # The default top_k is invalid together with a sampling mask.
                    sampling_params=SamplingParams(max_new_tokens=8),
                    return_sampling_mask=name == "sampling_mask",
                    return_logprob=False,
                    return_hidden_states=False,
                    pp_prefetch_ticketed=False,
                    bootstrap_port=1,
                )
                with (
                    patch(
                        "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
                        return_value=1,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.make_abort_req"
                    ),
                ):
                    scheduler.handle_generate_request(recv_req)
                self.assertFalse(session._inflight)

    def test_session_create_req_abort_retires_unadmitted_early(self):
        """A turn aborted inside `Session.create_req` sets `req.to_finish`
        (not `req.finished_reason`); `_handle_generate_request` must retire it
        immediately instead of falling through or queuing a dummy prefill."""
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_rank=0),
        ):
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.enable_session_radix_cache = False
            scheduler.model_config = SimpleNamespace(
                hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=120
            )
            scheduler.disaggregation_mode = DisaggregationMode.NULL
            scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
            scheduler.tokenizer = None
            scheduler.dllm_config = None
            scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
            scheduler._record_kv_event_lora_name = MagicMock()
            scheduler._add_request_to_queue = MagicMock()
            scheduler.send_abort_output = MagicMock()
            scheduler.output_streamer = MagicMock()
            scheduler.tree_cache = MagicMock()
            scheduler.beam_coordinator = MagicMock()
            scheduler.hisparse_coordinator = None
            scheduler.uocr_runtime = None
            scheduler.penalty_status_pool = idle_penalty_status_pool()
            scheduler.init_request_retirer()
            scheduler._create_generation_req = lambda recv_req, **kw: Req(**kw)
            scheduler.session_controller = SessionController(MagicMock())
            scheduler.session_controller.open(
                SimpleNamespace(
                    session_id="s",
                    capacity_of_str_len=0,
                    streaming=False,
                    timeout=None,
                )
            )
            recv_req = MagicMock(
                rid="r-invalid-parent",
                input_ids=array("q", [5, 6, 7]),
                input_text="",
                mm_inputs=None,
                session_id=None,
                session_params=SimpleNamespace(
                    id="s",
                    rid="missing-parent-rid",
                    offset=None,
                    replace=False,
                    drop_previous_output=False,
                ),
                sampling_params=SamplingParams(max_new_tokens=8),
                return_logprob=False,
                return_hidden_states=False,
                pp_prefetch_ticketed=False,
                bootstrap_port=1,
            )
            scheduler.handle_generate_request(recv_req)

        scheduler._add_request_to_queue.assert_not_called()
        scheduler._maybe_namespace_elastic_radix_cache.assert_not_called()
        scheduler.output_streamer.stream_output.assert_called_once()
        streamed_reqs = scheduler.output_streamer.stream_output.call_args.args[0]
        self.assertEqual(len(streamed_reqs), 1)
        self.assertIsInstance(streamed_reqs[0].finished_reason, FINISH_ABORT)


if __name__ == "__main__":
    unittest.main()
