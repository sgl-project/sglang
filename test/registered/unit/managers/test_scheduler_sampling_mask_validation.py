"""Reject requests the scheduler cannot serve before they enter any queue."""

import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import idle_sampling_params_pool

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _handle_request(mode, req, *, spec_algorithm=SpeculativeAlgorithm.NONE):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.enable_session_radix_cache = False
    scheduler.model_config = SimpleNamespace(
        hf_eos_token_id={1},
        vocab_size=128,
        token_id_vocab_size=120,
        hf_config=SimpleNamespace(architectures=None),
    )
    scheduler.transfer_backend = TransferBackend.MOONCAKE
    scheduler.disagg_metadata_buffers = SimpleNamespace(enable_sampling_mask=False)
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.tokenizer = None
    scheduler.dllm_config = None
    scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
    scheduler._record_kv_event_lora_name = MagicMock()
    scheduler.spec_algorithm = spec_algorithm
    scheduler._add_request_to_queue = MagicMock()
    scheduler.output_streamer = MagicMock()
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.send_abort_output = MagicMock()
    scheduler.sampling_params_pool = idle_sampling_params_pool()
    scheduler.init_request_retirer()
    recv_req = MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        bootstrap_port=1,
        bootstrap_room=9,
        disagg_local_prefill=False,
    )
    req.exit_via = req.send_via = req.kv.retraction_backup = None
    req.disagg_local_prefill = False
    req.kv.holds_kv = req.kv.holds_mamba = False
    with (
        get_disagg().override(disaggregation_mode=mode.value),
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
        enter_scope(self, published_topology())
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                abort, add_to_queue, make_req = _handle_request(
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
                    abort, add_to_queue, _ = _handle_request(mode, req)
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

    def test_dfly_refusal_returns_bad_request_before_admission(self):
        """A DFly-refused request must not be queued: its prefill would still
        sample with the refused custom logit processor."""
        enter_scope(self, published_topology())
        req = MagicMock(
            return_sampling_mask=False,
            return_logprob=False,
            grammar=None,
            custom_logit_processor="processor",
            sampling_params=SamplingParams(top_k=1),
        )
        abort, add_to_queue, _ = _handle_request(
            DisaggregationMode.NULL, req, spec_algorithm=SpeculativeAlgorithm.DFLY
        )
        abort.assert_called_once_with(
            req,
            "DFLY speculative decoding does not support custom logit processors.",
            status_code=HTTPStatus.BAD_REQUEST,
        )
        add_to_queue.assert_not_called()

    def test_aborted_append_needs_no_free_row(self):
        """The previous turn can hold the only row until another turn or close."""
        from sglang.srt.managers.req_types import FINISH_ABORT
        from sglang.srt.session.session_controller import Session
        from sglang.test.scheduler_test_utils import release_only_retirer

        enter_scope(self, published_topology())
        session = Session(128, "s", streaming=True)
        req = Req("rejected", "", array("q", [2]), SamplingParams(), session=session)
        session._inflight_req = req
        req.set_finish_with_abort("input too long")
        sent = []
        retirer = release_only_retirer(MagicMock())
        retirer.stream_output = lambda reqs, _: sent.extend(reqs)
        scheduler = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            _flush_linker_ingress_batch=lambda: None,
            _uses_pp_linker_boundary=lambda: False,
            _set_or_validate_priority=lambda req: True,
            invariant_checker=MagicMock(),
            request_retirer=retirer,
        )
        Scheduler._add_request_to_queue(scheduler, req)
        self.assertEqual(sent, [req])
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertFalse(session._inflight)

    def test_rejected_streaming_turn_leaves_session_idle(self):
        """A turn rejected after `create_req` must not wedge its streaming session."""
        enter_scope(self, published_topology())
        for name in ("sampling_mask", "dllm"):
            with self.subTest(rejection=name):
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.enable_session_radix_cache = False
                scheduler.model_config = SimpleNamespace(
                    hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=128
                )
                scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
                scheduler.tokenizer = None
                scheduler.dllm_config = None
                scheduler.validate_dllm_request = lambda req: (
                    "dllm rejection" if name == "dllm" else None
                )
                scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
                scheduler._record_kv_event_lora_name = MagicMock()
                scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
                scheduler.send_abort_output = MagicMock()
                scheduler.output_streamer = MagicMock()
                scheduler.tree_cache = MagicMock()
                scheduler.beam_coordinator = MagicMock()
                scheduler.hisparse_coordinator = None
                scheduler.uocr_runtime = None
                scheduler.sampling_params_pool = idle_sampling_params_pool()
                scheduler.init_request_retirer()
                scheduler.server_args = SimpleNamespace(sampling_mask_max_tokens=64)
                scheduler._create_generation_req = lambda recv_req, **kw: Req(**kw)
                scheduler.session_controller = SessionController(MagicMock())
                scheduler.session_controller.open(
                    SimpleNamespace(
                        session_id="s",
                        capacity_of_str_len=0,
                        streaming=True,
                        attention_eviction=False,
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
                        share_history=None,
                        evict_attention_to=None,
                        evict_attention_keep_first_token_ids=None,
                        mrope_positions=None,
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


if __name__ == "__main__":
    unittest.main()
