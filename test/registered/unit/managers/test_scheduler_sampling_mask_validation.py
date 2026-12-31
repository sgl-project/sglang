"""Reject requests the scheduler cannot serve before they enter any queue."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context, get_disagg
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
from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.sampling.sampling_mask_validation import validate_sampling_mask_request
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import idle_sampling_params_pool

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_scheduler(
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    token_id_vocab_size=120,
):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.enable_session_radix_cache = False
    scheduler.enable_unified_cache_external_linker = False
    scheduler.model_config = SimpleNamespace(
        hf_eos_token_id={1},
        vocab_size=128,
        token_id_vocab_size=token_id_vocab_size,
        hf_config=SimpleNamespace(architectures=None),
    )
    scheduler.transfer_backend = TransferBackend.MOONCAKE
    scheduler.server_args = SimpleNamespace(sampling_mask_max_tokens=64)
    scheduler.max_req_input_len = 128
    scheduler._embedding_preserve_last_token_id = None
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.tokenizer = None
    scheduler.dllm_config = None
    scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
    scheduler._record_kv_event_lora_name = MagicMock()
    scheduler.spec_algorithm = spec_algorithm
    scheduler.output_streamer = MagicMock()
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.send_abort_output = MagicMock()
    scheduler.sampling_params_pool = idle_sampling_params_pool()
    scheduler.init_request_retirer()
    return scheduler


def _handle_request(
    mode,
    req,
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    device="cuda",
    **scheduler_fields,
):
    scheduler = _make_scheduler(spec_algorithm=spec_algorithm)
    scheduler.device = device
    vars(scheduler).update(scheduler_fields)
    scheduler._add_request_to_queue = MagicMock()
    scheduler._bind_pp_arrival_prefetch = MagicMock()
    scheduler._finish_generate_request = scheduler._add_request_to_queue
    recv_req = MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        mm_inputs=None,
        return_logprob=False,
        logprob_start_len=-1,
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


def _sampling_req(params, *, logprobs=False, mask=False, bootstrap_host=None):
    return Req(
        "r",
        "",
        array("q", [1, 2]),
        SamplingParams(**params),
        return_sampling_logprobs=logprobs,
        return_sampling_mask=mask,
        bootstrap_host=bootstrap_host,
    )


class TestSchedulerSamplingMaskValidation(CustomTestCase):
    def test_speculative_min_p_admission(self):
        enter_scope(self, published_topology())
        for name, device, cuda, topk, min_p, allowed in (
            ("EAGLE", "cuda", True, 1, 0.1, True),
            ("EAGLE3", "cuda", True, 1, 0.1, True),
            ("NEXTN", "cuda", True, 1, 0.1, True),
            ("EAGLE", "cpu", True, 1, 0.1, False),
            ("EAGLE", "cuda", False, 1, 0.1, False),
            ("EAGLE3", "cuda", True, 2, 0.1, False),
            ("NEXTN", "cuda", True, 2, 0.1, False),
            ("FROZEN_KV_MTP", "cuda", True, 1, 0.1, False),
            ("NGRAM", "cuda", True, 1, 0.1, False),
            ("NGRAM", "cuda", True, 1, 0.0, True),
        ):
            with (
                self.subTest(
                    name=name, device=device, cuda=cuda, topk=topk, min_p=min_p
                ),
                get_context().override_server_args(speculative_eagle_topk=topk),
                patch("sglang.srt.managers.scheduler.is_cuda", return_value=cuda),
                patch.object(Scheduler, "init_req_max_new_tokens"),
            ):
                req = Req(
                    rid=f"min-p-{name}",
                    origin_input_text="",
                    origin_input_ids=array("q", [1, 2]),
                    sampling_params=SamplingParams(min_p=min_p),
                )
                abort, add_to_queue, _ = _handle_request(
                    DisaggregationMode.NULL,
                    req,
                    spec_algorithm=SpeculativeAlgorithm.from_string(name),
                    device=device,
                )
                abort.assert_not_called()
                add_to_queue.assert_called_once_with(req)
                if allowed:
                    self.assertIsNone(req.to_finish)
                elif name in ("EAGLE", "EAGLE3", "NEXTN"):
                    resolved = "EAGLE" if name == "NEXTN" else name
                    self.assertIsInstance(req.to_finish, FINISH_ABORT)
                    self.assertEqual(
                        req.to_finish.message,
                        f"min_p with {resolved} speculative decoding requires CUDA "
                        "and --speculative-eagle-topk 1. Otherwise, disable min_p.",
                    )
                else:
                    self.assertIsInstance(req.to_finish, FINISH_ABORT)
                    self.assertEqual(
                        req.to_finish.message,
                        f"min_p is not supported with {name} speculative decoding; "
                        "disable min_p or speculative decoding.",
                    )

    def test_sampling_mask_admission(self):
        enter_scope(self, published_topology())
        null = DisaggregationMode.NULL
        prefill = DisaggregationMode.PREFILL
        decode = DisaggregationMode.DECODE
        none, dflash = SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DFLASH
        peer = "127.0.0.1"
        top_p_only = {"top_p": 0.7}
        zero_output = {"max_new_tokens": 0}
        for mode, host, spec, params, error in (
            (null, None, none, {"top_k": 64, "min_p": 0.2}, None),
            (null, None, none, {"top_k": 65, "top_p": 0.7}, "1 <= top_k <= 64"),
            (null, None, none, top_p_only, None),
            (null, None, none, {"top_p": 1.0}, "1 <= top_k <= 64"),
            (null, None, none, {"top_p": 0.7, "min_p": 0.1}, "1 <= top_k <= 64"),
            (null, None, dflash, top_p_only, "finite top_k"),
            (prefill, None, none, top_p_only, None),
            (prefill, peer, none, zero_output, None),
            (decode, peer, none, top_p_only, "SGLANG_ENABLE_DISAGG_SAMPLING_MASK"),
            (decode, None, none, zero_output, "bootstrap_host"),
            (decode, FAKE_BOOTSTRAP_HOST, none, zero_output, "synthesizes"),
        ):
            with self.subTest(mode=mode, host=host, spec=spec, params=params):
                message = validate_sampling_mask_request(
                    _sampling_req(params, mask=True, bootstrap_host=host),
                    max_tokens=64,
                    spec_algorithm=spec,
                    disaggregation_mode=mode,
                    transfer_backend=TransferBackend.MOONCAKE,
                )
                if error is None:
                    self.assertIsNone(message)
                else:
                    self.assertIn(error, message)

    def test_logprobs_alone_have_no_support_bound(self):
        enter_scope(self, published_topology())
        null, decode = DisaggregationMode.NULL, DisaggregationMode.DECODE
        none, dspark = SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DSPARK
        eagle = SpeculativeAlgorithm.EAGLE
        for mode, spec, params, error in (
            (null, none, {}, None),
            (null, none, {"top_k": 65}, None),
            (null, none, {"top_p": 0.7, "min_p": 0.1}, None),
            (null, dspark, {}, None),
            (null, dspark, {"top_p": 0.7}, None),
            (null, eagle, {}, "speculative decoding"),
            (decode, none, {}, "SGLANG_ENABLE_DISAGG_SAMPLING_MASK"),
        ):
            with self.subTest(mode=mode, spec=spec, params=params):
                message = validate_sampling_mask_request(
                    _sampling_req(params, logprobs=True, bootstrap_host="127.0.0.1"),
                    max_tokens=64,
                    spec_algorithm=spec,
                    disaggregation_mode=mode,
                    transfer_backend=TransferBackend.MOONCAKE,
                )
                if error is None:
                    self.assertIsNone(message)
                else:
                    self.assertIn(error, message)

    def test_backends_without_mask_capture_refuse_the_request(self):
        enter_scope(self, published_topology())
        req = _sampling_req({"top_p": 0.7}, mask=True)
        self.assertIn("return_sampling_mask", LowConfidence.validate_request(req))
        with patch(
            "sglang.srt.sampling.sampling_mask_validation.use_mlx", return_value=True
        ):
            message = validate_sampling_mask_request(
                req,
                max_tokens=64,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                disaggregation_mode=DisaggregationMode.NULL,
                transfer_backend=TransferBackend.MOONCAKE,
            )
        self.assertIn("MLX", message)

    def test_prefill_drops_the_handoff_row_of_a_zero_output_request(self):
        """Prefill samples a handoff token even when the client asked for none."""
        enter_scope(self, published_topology())
        req = Req(
            rid="zero-output",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2]),
            sampling_params=SamplingParams(max_new_tokens=0, top_p=0.7),
            return_sampling_logprobs=True,
            return_sampling_mask=True,
            bootstrap_host="127.0.0.1",
        )
        _, add_to_queue, _ = _handle_request(DisaggregationMode.PREFILL, req)
        add_to_queue.assert_called_once()
        self.assertEqual(req.sampling_params.max_new_tokens, 1)
        self.assertFalse(req.return_sampling_logprobs)

    def test_decode_clamped_to_no_output_drops_its_capture(self):
        """Prefill captured a row for the budget the client asked for; the pages
        decode's KV pool reserves can leave none."""
        enter_scope(self, published_topology())
        allocator = PagedTokenToKVPoolAllocator(
            size=128,
            page_size=64,
            dtype=torch.int64,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        req = _sampling_req(
            {"max_new_tokens": 8, "top_k": 64},
            logprobs=True,
            mask=True,
            bootstrap_host="127.0.0.1",
        )
        self.assertTrue(req.return_sampling_logprobs)
        with envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(True):
            _, add_to_queue, _ = _handle_request(
                DisaggregationMode.DECODE,
                req,
                max_new_tokens_limit=None,
                max_req_len=128,
                max_req_input_len=122,
                num_reserved_tokens=0,
                max_total_num_tokens=128,
                kv_shard_widening=1,
                page_size=64,
                sliding_window_size=None,
                chunked_prefill_size=None,
                truncation_align_size=None,
                token_to_kv_pool_allocator=allocator,
            )
        add_to_queue.assert_called_once()
        self.assertIsNone(req.to_finish)
        self.assertEqual(req.sampling_params.max_new_tokens, 0)
        self.assertFalse(req.return_sampling_logprobs)
        self.assertFalse(req.return_sampling_mask)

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
                scheduler = _make_scheduler(token_id_vocab_size=128)
                scheduler.validate_dllm_request = lambda req: (
                    "dllm rejection" if name == "dllm" else None
                )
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
                    return_sampling_logprobs=name == "sampling_mask",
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
