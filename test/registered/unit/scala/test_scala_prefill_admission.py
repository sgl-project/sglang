# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A non-replayable prefill used to reach eager dispatch and kill the scheduler."""

import unittest
from array import array
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import MembershipLedger
from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
from sglang.test.scheduler_test_utils import empty_request_lists
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _AdmissionHarness:
    """Run scheduler intake and admission without a worker or event loop."""

    init_chunked_prefill = Scheduler.init_chunked_prefill
    maybe_init_scala_prefill_graph = Scheduler.maybe_init_scala_prefill_graph
    init_request_retirer = Scheduler.init_request_retirer
    _abort_waiting = Scheduler._abort_waiting
    _abort_chunked = Scheduler._abort_chunked
    _add_request_to_queue = Scheduler._add_request_to_queue
    _flush_linker_ingress_batch = Scheduler._flush_linker_ingress_batch
    _uses_pp_linker_boundary = Scheduler._uses_pp_linker_boundary
    _reject_bad_request = Scheduler._reject_bad_request
    _set_or_validate_priority = Scheduler._set_or_validate_priority
    _abort_on_queued_limit = Scheduler._abort_on_queued_limit
    _prefetch_kvcache = Scheduler._prefetch_kvcache
    _get_new_batch_prefill_raw = Scheduler._get_new_batch_prefill_raw
    _count_waiting_held_rows = Scheduler._count_waiting_held_rows
    _holds_or_borrows_req_row = Scheduler._holds_or_borrows_req_row
    _ack_waiting_health_checks = Scheduler._ack_waiting_health_checks
    _prepare_prefill_admission = Scheduler._prepare_prefill_admission
    _create_prefill_adder = Scheduler._create_prefill_adder
    _scan_waiting_queue = Scheduler._scan_waiting_queue
    _compatible_prefill_candidate = Scheduler._compatible_prefill_candidate
    _has_prefill_slot = Scheduler._has_prefill_slot
    _finish_prefill_batch = Scheduler._finish_prefill_batch
    _build_prefill_batch = Scheduler._build_prefill_batch
    _mix_prefill_with_running = Scheduler._mix_prefill_with_running
    _maybe_log_schedule_decision = Scheduler._maybe_log_schedule_decision
    get_max_running_requests = Scheduler.get_max_running_requests
    process_pending_chunked_abort = Scheduler.process_pending_chunked_abort
    chunked_req = Scheduler.chunked_req
    disaggregation_mode = Scheduler.disaggregation_mode
    _linker_ingress_pending = truncation_align_size = None
    log_schedule_decisions = False


def _graph(buckets):
    # Use the runner's own eligibility and bucketing logic without CUDA capture.
    graph = MagicMock(spec=PrefillCudaGraphRunner)
    graph.can_replay_locally = partial(PrefillCudaGraphRunner.can_replay_locally, graph)
    graph._pad_to_bucket = PrefillCudaGraphRunner._pad_to_bucket
    graph._uses_eager_prefill_tail = partial(
        PrefillCudaGraphRunner._uses_eager_prefill_tail, graph
    )
    graph._has_uncapturable_chunked_prefix = partial(
        PrefillCudaGraphRunner._has_uncapturable_chunked_prefix, graph
    )
    graph._captured_attn_metadata_max_bs = None
    graph._backend_prefill_graph_replay_matches_eager = None
    graph.enable_cp_bcg_capture = False
    graph.prefill_backend_name = Backend.BREAKABLE
    graph._is_full_backend = graph._capture_chunked_prefix = False
    graph.has_mha_companion_layers = False
    graph.capture_hidden_mode = CaptureHiddenMode.NULL
    graph.capture_num_tokens = buckets
    graph.max_num_tokens = max(buckets)
    graph.max_context_size = graph.max_seq_len = None
    return graph


def _scheduler(buckets, *, requires_graph=True, radix=False):
    s = _AdmissionHarness()
    empty_request_lists(s)
    s.model_config = SimpleNamespace(
        hf_eos_token_id=None,
        token_id_vocab_size=128,
        _resolved_model_impl="sglang",
        is_multimodal=False,
    )
    runner = SimpleNamespace(attn_backend=None, prefill_aware_swa=False)
    if requires_graph is not None:
        runner.scala_runtime = SimpleNamespace(requires_prefill_graph=requires_graph)
        runner.prefill_cuda_graph_runner = _graph(buckets) if requires_graph else None
    s.tp_worker = SimpleNamespace(model_runner=runner)
    s.device = "cpu"
    s.page_size = 4
    s.max_prefill_tokens = 16384
    s.max_running_requests = 8
    s.req_to_token_pool = ReqToTokenPool(
        size=8, row_width=32768, device="cpu", enable_memory_saver=False
    )
    allocator = s.token_to_kv_pool_allocator = ScalaPagedTokenToKVPoolAllocator(
        size=65536,
        page_size=4,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    allocator.scala_ledger = MembershipLedger(page_size=4, track_request_slots=False)
    s.disable_radix_cache = not radix
    s.tree_cache = ScalaUnifiedRadixCache(
        CacheInitParams(
            disable=not radix,
            req_to_token_pool=s.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    s.init_chunked_prefill()
    s.maybe_init_scala_prefill_graph()
    s.schedule_planner = SchedulePlanner("fcfs", s.tree_cache, False, False, False)
    s.decode_token_estimator = DecodeTokenEstimator.fixed(1.0)
    s.enable_unified_cache_external_linker = False
    s.enable_hicache_storage = s.enable_hierarchical_cache = s.enable_lmcache = False
    s.enable_priority_scheduling = s.enable_priority_preemption = False
    s.enable_lora = s.is_hybrid_swa = False
    s.max_prefill_bs = s.priority_scheduling_preemption_threshold = 0
    s.processed_tokens_counter = 0
    s.max_queued_requests = s.min_free_slots_delayer = s.dynamic_chunk_sizer = None
    s.spec_algorithm = SimpleNamespace(
        uses_block_verify=lambda: False, is_uno=lambda: False
    )
    s.grammar_manager.has_waiting_grammars = lambda: False
    s.get_num_allocatable_reqs = lambda *args, **kwargs: 8
    s.invariant_checker = MagicMock()
    s.beam_coordinator = MagicMock()
    s.sampling_params_pool = MagicMock()
    s.load_inquirer = MagicMock()
    s.output_streamer = MagicMock()
    s.send_abort_output = MagicMock()
    s.init_request_retirer()
    return s


def _generate(s, rid, length=2, **kwargs):
    params = SamplingParams(max_new_tokens=kwargs.pop("max_new_tokens", 1))
    params.normalize(None)
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", [1]) * length,
        sampling_params=params,
        **kwargs,
    )
    req.logprob_start_len = -1
    s._add_request_to_queue(req)


def _prefill(s):
    # Stop at the device allocation boundary, after the adder commits the batch.
    with patch.object(ScheduleBatch, "prepare_for_extend"):
        return s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))[0]


class TestScalaPrefillAdmission(CustomTestCase):
    def test_bad_request_does_not_join_good_requests(self):
        with published_topology(enable_scala=True, chunked_prefill_size=-1):
            s = _scheduler([2, 16384])
            _generate(s, "good")
            _generate(s, "embeds", input_embeds=[[0.0]])
            override = PositionalEmbeds(embeds=torch.zeros(1, 1), positions=[0])
            _generate(s, "override", positional_embed_overrides=override)
            _generate(s, "pool", token_indices_to_pool=[0], max_new_tokens=0)
            _generate(s, "bidir", bidir_prefix_len=0)
            _generate(s, "long", 20000)
            self.assertEqual([r.rid for r in s.waiting_queue], ["good"])
            errors = [
                c.args[0][0] for c in s.output_streamer.stream_output.call_args_list
            ]
            self.assertEqual(
                [r.rid for r in errors], ["embeds", "override", "pool", "bidir", "long"]
            )
            for req in errors:
                self.assertEqual(
                    req.finished_reason.status_code, HTTPStatus.BAD_REQUEST
                )
                self.assertIn("SCALA", req.finished_reason.message)
            self.assertEqual([r.rid for r in _prefill(s).reqs], ["good"])

    def test_uncached_length_decides_after_radix_match(self):
        """The same 20K prompt can miss the largest graph or fit it exactly."""
        with published_topology(enable_scala=True, chunked_prefill_size=-1):
            s = _scheduler([2, 16384], radix=True)
            _generate(s, "miss", 20000)
            self.assertIsNone(_prefill(s))
            abort, req = s.send_abort_output.call_args.args
            self.assertEqual(abort.rid, "miss")
            self.assertEqual(
                abort.finished_reason["status_code"], HTTPStatus.BAD_REQUEST
            )
            self.assertIsNone(req.owner_list)
            self.assertIsNone(req.lock)

            prefix = 20000 - 16384
            allocator = s.token_to_kv_pool_allocator
            s.tree_cache.insert(
                InsertParams(
                    key=RadixKey(array("q", [1]) * prefix),
                    value=allocator.alloc(prefix),
                    scala_pages=allocator.take_scala_allocated_pages(),
                )
            )
            _generate(s, "hit", 20000, return_logprob=True)
            batch = _prefill(s)
            self.assertEqual(batch.reqs[0].extend_len, 16384)
            self.assertTrue(batch.return_logprob)

    def test_combined_padding_gap_splits_two_good_requests(self):
        with published_topology(enable_scala=True, chunked_prefill_size=-1):
            s = _scheduler([2, 16])
            _generate(s, "first")
            _generate(s, "second")
            self.assertEqual([r.rid for r in _prefill(s).reqs], ["first"])
            self.assertEqual([r.rid for r in _prefill(s).reqs], ["second"])

    def test_partial_batch_does_not_create_an_unreplayable_tail(self):
        """Taking 8 of the next 12 tokens would strand 4 in a padding gap."""
        with published_topology(enable_scala=True, chunked_prefill_size=16):
            s = _scheduler([2, 16])
            _generate(s, "first", 8)
            _generate(s, "second", 12)
            self.assertEqual([r.rid for r in _prefill(s).reqs], ["first"])
            self.assertIsNone(s.chunked_req)
            self.assertEqual(_prefill(s).reqs[0].extend_len, 12)

    def test_uncovered_chunk_tail_aborts_only_that_request(self):
        with published_topology(enable_scala=True, chunked_prefill_size=16):
            s = _scheduler([2, 16])
            _generate(s, "chunked", 20)
            req = _prefill(s).chunked_req
            self.assertEqual(req.extend_len, 16)
            req.prefix_len = req.extend_end
            self.assertIsNone(_prefill(s))
            s.process_pending_chunked_abort()
            self.assertIsNone(s.chunked_req)
            self.assertEqual(req.finished_reason.status_code, HTTPStatus.BAD_REQUEST)

    def test_native_and_eager_dcp_accept_embeds_and_long_inputs(self):
        for required in (None, False):
            with (
                self.subTest(requires_graph=required),
                published_topology(
                    enable_scala=required is not None, chunked_prefill_size=-1
                ),
            ):
                s = _scheduler([], requires_graph=required)
                _generate(s, "embeds", input_embeds=[[0.0]])
                _generate(s, "long", 20000)
                self.assertEqual(_prefill(s).reqs[0].rid, "embeds")
                self.assertEqual(_prefill(s).reqs[0].extend_len, 20000)


if __name__ == "__main__":
    unittest.main()
