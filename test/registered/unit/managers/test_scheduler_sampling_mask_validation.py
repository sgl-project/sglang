"""Reject requests the scheduler cannot serve before they enter any queue."""

import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend, prepare_abort
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import idle_sampling_params_pool

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _handle_request(
    mode,
    req,
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    enable_sampling_mask=False,
    backend=TransferBackend.MOONCAKE,
    max_req_len=128,
    max_total_num_tokens=128,
    page_size=1,
):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.enable_session_radix_cache = False
    scheduler.enable_unified_cache_external_linker = False
    scheduler.model_config = SimpleNamespace(
        hf_eos_token_id={1},
        vocab_size=128,
        token_id_vocab_size=120,
        hf_config=SimpleNamespace(architectures=None),
    )
    scheduler.transfer_backend = backend
    scheduler.disagg_metadata_buffers = SimpleNamespace(
        enable_sampling_mask=enable_sampling_mask
    )
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.tokenizer = None
    scheduler.dllm_config = None
    scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
    scheduler._record_kv_event_lora_name = MagicMock()
    scheduler.spec_algorithm = spec_algorithm
    scheduler.draft_worker = None
    scheduler._add_request_to_queue = MagicMock()
    scheduler.output_streamer = MagicMock()
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.send_abort_output = MagicMock()
    scheduler.sampling_params_pool = idle_sampling_params_pool()
    scheduler.server_args = SimpleNamespace(sampling_mask_max_tokens=64)
    scheduler.max_req_len = scheduler.max_req_input_len = max_req_len
    scheduler.max_total_num_tokens = max_total_num_tokens
    scheduler.kv_shard_widening = 1
    scheduler.page_size = scheduler.logical_page_size = page_size
    scheduler.max_new_tokens_limit = None
    scheduler._embedding_preserve_last_token_id = None
    scheduler.invariant_checker = SimpleNamespace(expect_output=lambda req: None)
    scheduler.grammar_manager = SimpleNamespace(
        process_req_with_grammar=lambda req: False
    )
    scheduler.tree_cache.cache_controller = None
    scheduler.tree_cache.supports_prefix_sharing.return_value = False
    scheduler.tree_cache.window_checkpoint_interval.return_value = 0
    if page_size > 1:
        scheduler.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
            size=max_total_num_tokens,
            page_size=page_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
    else:
        scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=max_total_num_tokens,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
    scheduler.sliding_window_size = scheduler.chunked_prefill_size = None
    scheduler.truncation_align_size = 1
    scheduler.init_request_retirer()
    recv_req = MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        mm_inputs=None,
        return_logprob=False,
        logprob_start_len=-1,
        token_ids_logprob=None,
        token_ids_logprob_rows=None,
        return_routed_experts=False,
        bootstrap_port=1,
        bootstrap_room=9,
    )
    req.exit_via = req.send_via = req.kv.retraction_backup = None
    if isinstance(req, MagicMock):
        req.kv.holds_kv = req.kv.holds_mamba = False
    with (
        get_disagg().override(disaggregation_mode=mode.value),
        patch(
            "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
            return_value=1,
        ),
        patch("sglang.srt.managers.scheduler.Req", return_value=req) as make_req,
        patch(
            "sglang.srt.managers.scheduler.prepare_abort", wraps=prepare_abort
        ) as abort,
    ):
        scheduler.handle_generate_request(recv_req)
    return abort, scheduler._add_request_to_queue, make_req


class TestSchedulerSamplingMaskValidation(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def test_decode_sampling_mask_requires_a_real_prefill_source(self):
        """Zero output must not bypass backend and peer checks before queueing."""
        for backend, host, budget, wire_enabled, error in (
            (TransferBackend.MOONCAKE, FAKE_BOOTSTRAP_HOST, 1, True, "synthesizes"),
            (TransferBackend.FAKE, None, 1, True, "synthesizes"),
            (TransferBackend.FAKE, "127.0.0.1", 1, True, "synthesizes"),
            (TransferBackend.MOONCAKE, FAKE_BOOTSTRAP_HOST, 0, True, "synthesizes"),
            (TransferBackend.FAKE, None, 0, False, "synthesizes"),
            (TransferBackend.FAKE, "127.0.0.1", 0, False, "synthesizes"),
            (TransferBackend.MOONCAKE, None, 0, False, "bootstrap_host"),
            (TransferBackend.MOONCAKE, None, 1, True, "bootstrap_host"),
        ):
            with self.subTest(backend=backend, host=host, budget=budget):
                req = Req(
                    rid="fake-capture",
                    origin_input_text="",
                    origin_input_ids=array("q", [1, 2]),
                    sampling_params=SamplingParams(max_new_tokens=budget, top_k=1),
                    bootstrap_host=host,
                    return_sampling_mask=True,
                    return_logprob=False,
                )
                abort, add_to_queue, _ = _handle_request(
                    DisaggregationMode.DECODE,
                    req,
                    enable_sampling_mask=wire_enabled,
                    backend=backend,
                )
                self.assertTrue(
                    abort.called, "sampling-mask source validation was bypassed"
                )
                self.assertIn(error, abort.call_args.args[1])
                self.assertEqual(
                    abort.call_args.kwargs["status_code"], HTTPStatus.BAD_REQUEST
                )
                add_to_queue.assert_not_called()

    def test_sampling_mask_admission_reaches_queue_on_each_pd_role(self):
        """Every role must wire parameter admission into its actual queue path."""
        cases = (
            ({"top_p": 0.7}, True),
            ({"top_p": 1.0}, False),
        )
        for mode in (
            DisaggregationMode.NULL,
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
        ):
            for params, admitted in cases:
                with self.subTest(role=mode, params=params):
                    req = Req(
                        rid="mask-admission",
                        origin_input_text="",
                        origin_input_ids=array("q", [1, 2]),
                        sampling_params=SamplingParams(max_new_tokens=1, **params),
                        return_sampling_mask=True,
                        bootstrap_host="127.0.0.1",
                    )
                    abort, queue, _ = _handle_request(
                        mode, req, enable_sampling_mask=True
                    )
                    self.assertEqual(not abort.called, admitted)
                    self.assertEqual(queue.called, admitted)
                    if admitted:
                        self.assertIs(queue.call_args.args[0], req)
                        self.assertIsNone(req.finished_reason)
                    else:
                        self.assertIn(
                            "return_sampling_mask requires", abort.call_args.args[1]
                        )

    def test_zero_output_disables_capture_without_requiring_wire_buffers(self):
        """No output row needs capture, even for real PD with wire masks disabled."""
        for mode, host, wire_enabled in (
            (DisaggregationMode.NULL, None, False),
            (DisaggregationMode.PREFILL, None, False),
            (DisaggregationMode.PREFILL, "127.0.0.1", False),
            (DisaggregationMode.DECODE, "127.0.0.1", False),
            (DisaggregationMode.PREFILL, "127.0.0.1", True),
            (DisaggregationMode.DECODE, "127.0.0.1", True),
        ):
            with self.subTest(role=mode, host=host, wire_enabled=wire_enabled):
                req = Req(
                    rid="zero-output-handoff",
                    origin_input_text="",
                    origin_input_ids=array("q", [1, 2]),
                    sampling_params=SamplingParams(max_new_tokens=0, top_p=0.7),
                    return_sampling_mask=True,
                    bootstrap_host=host,
                )
                abort, queue, _ = _handle_request(
                    mode, req, enable_sampling_mask=wire_enabled
                )
                self.assertFalse(abort.called)
                self.assertTrue(queue.called)
                self.assertFalse(req.return_sampling_mask)

    def test_budget_clipped_to_zero_disables_capture(self):
        """A request clipped to zero decode tokens skips sampling and must not expect a mask."""
        req = Req(
            rid="clipped-zero-budget",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 4065),
            sampling_params=SamplingParams(max_new_tokens=1, top_p=0.7),
            return_sampling_mask=True,
        )
        abort, queue, _ = _handle_request(
            DisaggregationMode.NULL,
            req,
            max_req_len=8192,
            max_total_num_tokens=4096,
            page_size=16,
        )
        self.assertFalse(abort.called)
        self.assertTrue(queue.called)
        self.assertEqual(req.sampling_params.max_new_tokens, 0)
        self.assertTrue(req.is_prefill_only)
        self.assertFalse(req.return_sampling_mask)

    def test_input_length_abort_disables_capture(self):
        """An over-long prompt must keep its length error, not a sampling-mask error."""
        req = Req(
            rid="over-long-prompt",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 200),
            sampling_params=SamplingParams(max_new_tokens=1, top_p=0.7),
            return_sampling_mask=True,
        )
        _, queue, _ = _handle_request(DisaggregationMode.NULL, req)
        queue.assert_called_once()
        self.assertIn("Input length", req.to_finish.message)
        self.assertFalse(req.return_sampling_mask)

    def test_dflash_family_sampling_mask_requires_finite_top_k(self):
        """Ordinary top-p-only admission must not admit finite-k verifiers."""
        for algorithm in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK):
            with self.subTest(algorithm=algorithm):
                req = Req(
                    rid="spec-top-p-only",
                    origin_input_text="",
                    origin_input_ids=array("q", [1, 2]),
                    sampling_params=SamplingParams(max_new_tokens=1, top_p=0.7),
                    return_sampling_mask=True,
                )
                abort, queue, _ = _handle_request(
                    DisaggregationMode.NULL, req, spec_algorithm=algorithm
                )
                abort.assert_called_once()
                self.assertIn("finite top_k", abort.call_args.args[1])
                queue.assert_not_called()

    def test_disabled_pd_masks_return_bad_request_before_admission(self):
        """Neither end of a real handoff may queue masks without wire buffers."""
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
