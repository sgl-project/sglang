"""Cancellation receipts wait for real request resource and host-step retirement."""

import base64
import json
import unittest
from array import array
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    AbortReq,
    CancellationRetirementOutput,
    CancellationRetirementReq,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    ScheduleBatch,
    decode_retraction_order,
    retract_all,
    retract_decode,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.inflight_steps import (  # noqa: E402
    InflightStep,
)
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    move,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.kv_cache_builder import KVCacheBuildResult  # noqa: E402
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixCache  # noqa: E402
from sglang.srt.mem_cache.registry import (  # noqa: E402
    TreeCacheBuildContext,
    default_radix_cache_factory,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    get_memory,
    get_parallel,
    get_server_args,
)
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _cpu_cache(model_config, cache_enabled, legacy_cache):
    rows = ReqToTokenPool(8, 32, "cpu", False)
    allocator = TokenToKVPoolAllocator(
        size=32, dtype=torch.int64, device="cpu", kvcache=None, need_sort=False
    )
    params = CacheInitParams(
        disable=not cache_enabled,
        req_to_token_pool=rows,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
    )
    if legacy_cache:
        tree = RadixCache(params)
    else:
        tree = default_radix_cache_factory(
            TreeCacheBuildContext(
                server_args=get_server_args(),
                params=params,
                is_hybrid_swa=False,
                is_hybrid_ssm=False,
                enable_hierarchical_cache=False,
                disable_radix_cache=not cache_enabled,
                tp_worker=None,
                model_config=model_config,
                tp_size=1,
                tp_rank=0,
                tp_group=None,
            )
        )
    return KVCacheBuildResult(
        is_hybrid_swa=False,
        is_hybrid_ssm=False,
        sliding_window_size=None,
        full_tokens_per_layer=None,
        swa_tokens_per_layer=None,
        req_to_token_pool=rows,
        sampling_params_pool=SamplingParamsPool(
            num_rows=8, vocab_size=32, device="cpu"
        ),
        token_to_kv_pool_allocator=allocator,
        disable_radix_cache=not cache_enabled,
        tree_cache=tree,
    )


def make_cpu_scheduler(send_output, *, cache_enabled=False, legacy_cache=False):
    """Run Scheduler's real queue, dispatcher and retirement initialization."""
    model = SimpleNamespace(
        is_multimodal=False,
        model_is_mrope=False,
        is_generation=True,
        vocab_size=32,
        token_id_vocab_size=32,
        hf_eos_token_id={2},
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        _resolved_model_arch="LlamaForCausalLM",
    )
    cache = _cpu_cache(model, cache_enabled, legacy_cache)

    def init_worker(scheduler):
        scheduler.tp_worker = Mock()
        scheduler.tp_worker.model_runner.canary_manager = None
        scheduler.draft_worker = None
        scheduler.dp_tp_cpu_group = None
        scheduler.pp_group = None
        scheduler.dp_tp_group = Mock(world_size=1, first_rank=0, is_first_rank=True)
        scheduler.max_total_num_tokens = 32
        scheduler.max_running_requests = 8
        scheduler.max_req_len = 32
        scheduler.max_req_input_len = 28
        scheduler.max_queued_requests = None
        scheduler.external_corpus_manager = None
        scheduler.beam_coordinator = Mock()
        scheduler.memory_saver_adapter = None
        scheduler.invariant_checker = Mock()

    def init_ipc(scheduler, port_args, output_sink=None):
        scheduler.ipc_channels = Mock()
        scheduler.ipc_channels.send_to_tokenizer.send_output = send_output

    # Stub external startup, leaving the scheduler to build all request lists,
    # launch tracking, the request retirer and the cancellation component.
    with (
        get_parallel().override(tp_group=Mock(cpu_group=None)),
        patch("sglang.srt.managers.scheduler.bootstrap"),
        patch(
            "sglang.srt.managers.scheduler.ModelConfig.from_server_args",
            return_value=model,
        ),
        patch(
            "sglang.srt.managers.scheduler.kv_cache_builder.build_kv_cache",
            return_value=cache,
        ),
        patch.multiple(
            Scheduler,
            init_model_worker=init_worker,
            init_model_execution_configs=Mock(),
            init_ipc_channels=init_ipc,
            init_moe_gemm_config=Mock(),
            init_mamba_backend=Mock(),
            init_watch_dog_memory_saver_input_blocker=Mock(),
            init_soft_watchdog=Mock(),
            init_overlap=Mock(),
            init_beam_coordinator=Mock(),
            init_dp_attn_adapter=Mock(),
            init_load_inquirer=Mock(),
            init_invariant_checker=Mock(),
            init_request_receiver=Mock(),
            init_batch_result_processor=Mock(),
            init_rank_consensus_checker=Mock(),
            init_startup_timing_summary=Mock(),
        ),
    ):
        return Scheduler(get_server_args(), port_args=SimpleNamespace(nccl_port=0))


def allocate_cpu_req(scheduler, rid="target", instance="instance-a"):
    req = Req(
        rid,
        "",
        array("q", [11, 12, 13]),
        SamplingParams(max_new_tokens=4),
        request_instance_id=instance,
    )
    row = scheduler.req_to_token_pool.alloc([req])[0]
    tokens = scheduler.token_to_kv_pool_allocator.alloc(3)
    scheduler.req_to_token_pool.write((row, slice(0, 3)), tokens.to(torch.int32))
    req.kv.set_row_len(3)
    return req


class TestSchedulerCancellationRetirement(CustomTestCase):
    def setUp(self):
        enter_scope(
            self,
            published_topology(device="cpu", page_size=1, skip_tokenizer_init=True),
        )
        enter_scope(self, envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS.override(True))
        self.outputs = []
        self.abort_outputs = []
        self.abort_observer = None
        self.drop_receipt_sends = 0

    def _scheduler(self, *, cache_enabled=False):
        return make_cpu_scheduler(self._send_output, cache_enabled=cache_enabled)

    def _send_output(self, output, req):
        if isinstance(output, CancellationRetirementOutput):
            if self.drop_receipt_sends > 0:
                self.drop_receipt_sends -= 1
                raise OSError("control link down")
            self.outputs.append((output, req))
        elif isinstance(output, AbortReq):
            if self.abort_observer is not None:
                self.abort_observer(req)
            self.abort_outputs.append(output)

    def _req(self, scheduler, rid="target", instance="instance-a"):
        return allocate_cpu_req(scheduler, rid, instance)

    def _cancel(self, scheduler, req, operation="operation-a", **kwargs):
        control = CancellationRetirementReq(
            rid=req.rid,
            request_instance_id=req.request_instance_id,
            cancellation_id=operation,
            **kwargs,
        )
        scheduler.handle_cancellation_retirement(control)
        return control

    def test_completed_receipt_does_not_copy_empty_pending_list(self):
        class NoPendingValues(dict):
            def values(self):
                raise AssertionError("pending values must not be copied")

        scheduler = self._scheduler()
        scheduler.cancellation_retirement.entries = {"completed": object()}
        scheduler.cancellation_retirement.pending = NoPendingValues()
        scheduler.cancellation_retirement.expiry = deque()
        scheduler.cancellation_retirement.retries = []
        with patch("time.monotonic", return_value=1.0):
            scheduler.cancellation_retirement.poll()

    def test_queued_output_precedes_release_but_receipt_follows_real_release(self):
        scheduler = self._scheduler()
        # UnifiedRadixCache is the default even with static, non-unified pools.
        self.assertIs(type(scheduler.tree_cache), UnifiedRadixCache)
        self.assertFalse(get_memory().enable_unified_memory)
        target = self._req(scheduler)
        neighbor = self._req(scheduler, "target-neighbor", "instance-b")
        target.sampling_params.presence_penalty = 1.0
        neighbor.sampling_params.presence_penalty = 1.0
        scheduler.sampling_params_pool.penalty_state_pool.alloc([target, neighbor])
        self.assertIsNotNone(target.penalty_index)
        neighbor_penalty_index = neighbor.penalty_index
        self.assertIsNotNone(neighbor_penalty_index)
        move([target, neighbor], scheduler.waiting_queue)

        def on_terminal(req):
            self.assertIs(req, target)
            self.assertTrue(req.finished())
            self.assertTrue(req.kv.holds_kv)
            self.assertIsNotNone(req.penalty_index)
            self.assertEqual(scheduler.req_to_token_pool.available_size(), 6)
            self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 26)
            scheduler.cancellation_retirement.poll()
            self.assertEqual(self.outputs, [])

        self.abort_observer = on_terminal
        control = self._cancel(scheduler, target)

        self.assertEqual(
            [(out.status, route) for out, route in self.outputs], [("retired", control)]
        )
        self.assertFalse(target.kv.holds_kv)
        self.assertTrue(target.kv.is_kv_released)
        self.assertIsNone(target.penalty_index)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 7)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 29)
        self.assertFalse(neighbor.finished())
        self.assertTrue(neighbor.kv.holds_kv)
        self.assertEqual(neighbor.penalty_index, neighbor_penalty_index)
        self.assertEqual(list(scheduler.waiting_queue), [neighbor])

    def test_receipt_waits_for_sampling_penalty_index(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        req.sampling_params.presence_penalty = 1.0
        pool = scheduler.sampling_params_pool.penalty_state_pool
        pool.alloc([req])
        batch = ScheduleBatch(reqs=[req])
        batch.add_inflight_step()
        scheduler.running_batch = batch
        move([req], scheduler.running_reqs)
        self._cancel(scheduler, req)

        req.finish_outside_step(FINISH_ABORT())
        # Simulate an incomplete release of the independently owned sampling row.
        # The real retirer still removes the live holder and releases KV.
        with patch.object(pool, "free"):
            scheduler.request_retirer.release(req, checkpoint=False)
        scheduler._on_step_processed(batch, None)
        self.assertFalse(req.kv.holds_kv)
        self.assertIsNotNone(req.penalty_index)
        self.assertEqual(self.outputs, [])

        pool.free(req)
        scheduler.cancellation_retirement.poll()
        self.assertIsNone(req.penalty_index)
        self.assertEqual(self.outputs[-1][0].status, "retired")

    def test_receipt_tracks_launch_snapshot_until_result_processing(self):
        for polling in (False, True):
            with self.subTest(polling=polling):
                self.outputs.clear()
                scheduler = self._scheduler()
                scheduler.enable_continuous_input_polling = polling
                req = self._req(scheduler)
                batch = ScheduleBatch(reqs=[req])
                batch.add_inflight_step()
                step = InflightStep(batch.copy(), None)
                scheduler.inflight_steps.push(step)
                # Filtering removed the row. Only the launch still names it.
                step.batch.reqs = []
                self._cancel(scheduler, req)
                self.assertIsInstance(req.to_finish, FINISH_ABORT)
                req.finish_outside_step(FINISH_ABORT())
                scheduler.request_retirer.release(req, checkpoint=False)
                scheduler.cancellation_retirement.poll()
                self.assertEqual(self.outputs, [])
                done = scheduler.inflight_steps.popleft()
                scheduler._on_step_processed(done.batch, done.result)
                self.assertEqual([out.status for out, _ in self.outputs], ["retired"])

    def test_distinct_matches_across_queue_and_inflight_step_are_ambiguous(self):
        scheduler = self._scheduler()
        first, second = self._req(scheduler), self._req(scheduler)
        move([first], scheduler.waiting_queue)
        scheduler.inflight_steps.push(InflightStep(ScheduleBatch(reqs=[second]), None))
        self._cancel(scheduler, first)
        self.assertEqual(self.outputs[-1][0].status, "unknown")
        self.assertFalse(first.finished())
        self.assertIsNone(second.to_finish)

    def test_running_receipt_waits_for_each_launched_step_and_all_live_holders(self):
        scheduler = self._scheduler(cache_enabled=True)
        req = self._req(scheduler)
        first, second = ScheduleBatch(reqs=[req]), ScheduleBatch(reqs=[req])
        first.add_inflight_step()
        second.add_inflight_step()
        scheduler.running_batch = second
        scheduler.last_batch = first
        move([req], scheduler.running_reqs)
        self._cancel(scheduler, req)
        self.assertIsInstance(req.to_finish, FINISH_ABORT)
        self.assertEqual(self.outputs, [])

        # Use the same real release path as finished result processing. The
        # prefix may remain cached, but the request row must be returned.
        req.finish_outside_step(FINISH_ABORT())
        scheduler.request_retirer.release(req, checkpoint=True)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 8)
        self.assertEqual(scheduler.tree_cache.evictable_size(), 3)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 29)
        scheduler._on_step_processed(first, None)
        self.assertEqual(req.inflight_steps, 1)
        self.assertEqual(self.outputs, [])

        # An unexpected live holder still forbids a positive receipt, even
        # when both step counters and allocation predicates are clear.
        move([req], scheduler.grammar_manager.grammar_queue)
        scheduler._on_step_processed(second, None)
        self.assertEqual(req.inflight_steps, 0)
        self.assertEqual(self.outputs, [])
        # The holding component settles it out of its queue, unreleased.
        scheduler.request_retirer.settle_output(req)
        scheduler.cancellation_retirement.poll()
        self.assertEqual(self.outputs[-1][0].status, "retired")
        self.assertIsNone(scheduler.cancellation_retirement.entries["operation-a"].req)

    def test_retraction_abort_waits_for_launched_steps_without_finishing_in_place(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        first, second = ScheduleBatch(reqs=[req]), ScheduleBatch(reqs=[req])
        first.add_inflight_step()
        second.add_inflight_step()
        move([req], scheduler.running_reqs)
        scheduler.running_batch = second
        self._cancel(scheduler, req)

        scheduler.request_retirer.retract(req, evict_for_req_count=1, offload_kv=False)
        scheduler.request_retirer.abort_retracted(req, reason=req.to_finish)
        self.assertFalse(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertTrue(req.kv.is_kv_released)
        scheduler.cancellation_retirement.poll()
        self.assertEqual(self.outputs, [])

        scheduler._on_step_processed(first, None)
        self.assertEqual(self.outputs, [])
        scheduler._on_step_processed(second, None)
        self.assertEqual([out.status for out, _ in self.outputs], ["retired"])
        self.assertFalse(req.finished())
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 8)

    def test_running_timeout_reason_survives_decode_retraction(self):
        """Decode memory pressure must deliver the running timeout, not a retraction error."""
        scheduler = self._scheduler()
        req = self._req(scheduler)
        survivor = self._req(scheduler, "survivor", "instance-b")
        survivor.output_ids = array("q", [20])
        batch = ScheduleBatch(reqs=[req, survivor])
        batch.model_config = SimpleNamespace(is_encoder_decoder=False)
        batch.tree_cache = scheduler.tree_cache
        batch.token_to_kv_pool_allocator = scheduler.token_to_kv_pool_allocator
        batch.device = "cpu"
        batch.req_pool_indices = torch.arange(2)
        batch.req_pool_indices_cpu = torch.arange(2)
        batch.seq_lens = torch.full((2,), 3)
        batch.orig_seq_lens = torch.full((2,), 3)
        batch.seq_lens_cpu = torch.full((2,), 3)
        batch.add_inflight_step()
        scheduler.running_batch = batch
        move([req, survivor], scheduler.running_reqs)

        def on_abort(aborted):
            self.assertIs(aborted, req)
            self.assertEqual(batch.reqs, [survivor])
            self.assertEqual(self.abort_outputs, [])
            self.assertEqual(self.outputs, [])

        self.abort_observer = on_abort
        timeout_message = "Request running timeout reached."
        scheduler.abort_request(
            AbortReq(rid=req.rid, abort_message=timeout_message),
            check_retirements=False,
        )
        self.assertEqual(req.to_finish.message, timeout_message)

        pressure = scheduler.token_to_kv_pool_allocator.alloc(24)
        self.addCleanup(scheduler.token_to_kv_pool_allocator.free, pressure)
        with patch.object(batch, "check_decode_mem", side_effect=[False] + [True] * 20):
            retracted, _, to_abort = retract_decode(
                batch=batch, request_retirer=scheduler.request_retirer
            )
        for aborted in to_abort:
            scheduler.request_retirer.abort_retracted(aborted, reason=aborted.to_finish)
        for resumed in retracted:
            scheduler._add_request_to_queue(resumed, is_retracted=True)

        self.assertNotIn(req, retracted)
        self.assertEqual(to_abort, [req])
        self.assertEqual(len(self.abort_outputs), 1)
        self.assertEqual(
            self.abort_outputs[0].finished_reason["message"], timeout_message
        )
        self.assertNotIn(
            "input_embeds", self.abort_outputs[0].finished_reason["message"]
        )
        scheduler._on_step_processed(batch, None)
        self.assertEqual(req.inflight_steps, 0)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(self.outputs, [])

    def test_waitable_abort_does_not_resume_through_decode_retraction(self):
        """A canceled request must not re-enter prefill during decode retraction."""
        scheduler = self._scheduler()
        req = self._req(scheduler)
        survivor = self._req(scheduler, "survivor", "instance-b")
        survivor.output_ids = array("q", [20])
        req.sampling_params.presence_penalty = 1.0
        scheduler.sampling_params_pool.penalty_state_pool.alloc([req])
        batch = ScheduleBatch(reqs=[req, survivor])
        batch.model_config = SimpleNamespace(is_encoder_decoder=False)
        batch.tree_cache = scheduler.tree_cache
        batch.token_to_kv_pool_allocator = scheduler.token_to_kv_pool_allocator
        batch.device = "cpu"
        batch.req_pool_indices = torch.arange(2)
        batch.req_pool_indices_cpu = torch.arange(2)
        batch.seq_lens = torch.full((2,), 3)
        batch.orig_seq_lens = torch.full((2,), 3)
        batch.seq_lens_cpu = torch.full((2,), 3)
        batch.add_inflight_step()
        scheduler.running_batch = batch
        move([req, survivor], scheduler.running_reqs)
        self._cancel(scheduler, req)

        self.assertEqual(decode_retraction_order(batch.reqs)[-1], 0)
        pressure = scheduler.token_to_kv_pool_allocator.alloc(24)
        self.addCleanup(scheduler.token_to_kv_pool_allocator.free, pressure)

        with patch.object(batch, "check_decode_mem", side_effect=[False] + [True] * 20):
            retracted, _, to_abort = retract_decode(
                batch=batch, request_retirer=scheduler.request_retirer
            )
        for aborted in to_abort:
            scheduler.request_retirer.abort_retracted(aborted, reason=aborted.to_finish)
        for resumed in retracted:
            scheduler._add_request_to_queue(resumed, is_retracted=True)

        self.assertNotIn(req, retracted)
        self.assertEqual(to_abort, [req])
        self.assertNotIn(req, scheduler.waiting_queue)
        self.assertIsNone(req.finished_reason)
        self.assertIsInstance(req.to_finish, FINISH_ABORT)
        self.assertTrue(req.retraction_aborted)
        self.assertIsNone(req.penalty_index)
        self.assertEqual(self.outputs, [])
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 7)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 5)
        scheduler._on_step_processed(batch, None)
        self.assertEqual([out.status for out, _ in self.outputs], ["retired"])

    def test_parked_chunked_abort_releases_real_resources_before_receipt(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.chunked_reqs)
        self._cancel(scheduler, req)
        self.assertEqual(self.outputs, [])
        self.assertIs(scheduler._pending_chunked_abort_req, req)

        scheduler.process_pending_chunked_abort()

        self.assertTrue(req.finished())
        self.assertIsNone(scheduler.chunked_req)
        self.assertIsNone(scheduler._pending_chunked_abort_req)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 8)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 32)
        self.assertEqual(self.outputs[-1][0].status, "retired")

    def test_retract_pause_retires_cancelled_chunk_before_resume(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.chunked_reqs)
        self._cancel(scheduler, req)
        self.assertEqual(self.outputs, [])

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual([out.status for out, _ in self.outputs], ["retired"])
        self.assertIsNone(scheduler._pending_chunked_abort_req)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 8)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 32)

        scheduler.continue_generation(
            ContinueGenerationReqInput(torch_empty_cache=False)
        )
        scheduler.process_pending_chunked_abort()
        scheduler.cancellation_retirement.poll()
        self.assertEqual(len(self.abort_outputs), 1)
        self.assertEqual(len(self.outputs), 1)

    def test_unknown_instance_and_cached_operation_do_not_abort_reused_rid(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        control = CancellationRetirementReq(
            rid=req.rid, request_instance_id="stale", cancellation_id="same-operation"
        )
        scheduler.handle_cancellation_retirement(control)
        self.assertEqual(self.outputs[-1][0].status, "unknown")
        req.request_instance_id = "stale"
        scheduler.handle_cancellation_retirement(control)
        self.assertEqual(self.outputs[-1][0].status, "unknown")
        self.assertFalse(req.finished())
        self.assertTrue(req.kv.holds_kv)

    def test_retirement_ipc_separates_control_rid_from_target_rid(self):
        """Native control callers route receipts on a new RID, not the generation RID."""
        scheduler = self._scheduler()
        target = self._req(scheduler, "internal-rid", "internal-rid")
        neighbor = self._req(scheduler, "corr", "corr")
        move([target, neighbor], scheduler.waiting_queue)

        # The native Rust caller in #50042 sends this six-element tagged array.
        def send(correlation_rid):
            control = msgpack_decode(
                msgspec.msgpack.encode(
                    [
                        "CancellationRetirementReq",
                        correlation_rid,
                        None,
                        "rust-op",
                        "internal-rid",
                        "internal-rid",
                    ]
                )
            )
            scheduler.handle_cancellation_retirement(control)

        send("corr")
        send("retry-corr")
        self.assertEqual(
            [(out.rid, out.status) for out, _ in self.outputs],
            [("corr", "retired"), ("retry-corr", "retired")],
        )
        self.assertTrue(target.kv.is_kv_released)
        self.assertTrue(neighbor.kv.holds_kv)

        # The former five-element layout must still target its original RID.
        legacy = msgpack_decode(
            msgspec.msgpack.encode(
                ["CancellationRetirementReq", "corr", None, "legacy-op", "corr"]
            )
        )
        scheduler.handle_cancellation_retirement(legacy)
        self.assertEqual(self.outputs[-1][0].status, "retired")
        self.assertTrue(neighbor.kv.is_kv_released)

    def test_unsupported_topology_and_grammar_queue_leave_request_untouched(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.grammar_manager.grammar_queue)
        self._cancel(scheduler, req)
        self.assertEqual(self.outputs[-1][0].reason, "unsupported_request_queue")
        with get_parallel().override(dp_size=2):
            scheduler.maybe_init_cancel_retirement_static_scope()
            self._cancel(scheduler, req, "distributed-operation")
        self.assertEqual(self.outputs[-1][0].reason, "distributed_scheduler")
        with envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS.override(False):
            scheduler.maybe_init_cancel_retirement_static_scope()
            self._cancel(scheduler, req, "disabled-operation")
        self.assertEqual(self.outputs[-1][0].reason, "feature_disabled")
        self.assertFalse(req.finished())
        self.assertTrue(req.kv.holds_kv)

    def test_static_capability_is_snapshotted_once_for_initialized_scheduler(self):
        scheduler = self._scheduler()
        scheduler.maybe_init_cancel_retirement_static_scope()
        self.assertEqual(scheduler._cancel_retirement_static_scope, "")
        with patch.object(
            type(scheduler.cancellation_retirement),
            "cache_supported",
            side_effect=AssertionError("recomputed static cache capability"),
        ):
            req = self._req(scheduler)
            move([req], scheduler.waiting_queue)
            self._cancel(scheduler, req)
            self.assertEqual(self.outputs[-1][0].status, "retired")

    def test_feature_off_req_uses_class_level_feature_defaults(self):
        scheduler = self._scheduler()
        req = self._req(scheduler, instance=None)
        self.assertNotIn("request_instance_id", req.__dict__)
        self.assertNotIn("retraction_aborted", req.__dict__)
        self.assertIsNone(req.request_instance_id)
        self.assertFalse(req.retraction_aborted)

    def test_unified_receipts_reject_other_cache_owners_and_custom_cores(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        cache = scheduler.tree_cache
        allocator = scheduler.token_to_kv_pool_allocator
        unsupported = (
            (cache, "cache_controller", object()),
            (cache, "linker", object()),
            (cache, "enable_session_radix_cache", True),
            (cache, "components", {}),
            (cache, "_tree_core_backend", "custom"),
            (cache, "tree_core", object()),
            (allocator, "storage", object()),
            (allocator, "state", object()),
            (scheduler, "tree_cache", object()),
        )
        for index, (owner, attr, value) in enumerate(unsupported):
            with self.subTest(owner=type(owner).__name__, attr=attr):
                with patch.object(owner, attr, value):
                    scheduler.maybe_init_cancel_retirement_static_scope()
                    self._cancel(scheduler, req, f"unsupported-{index}")
                self.assertEqual(self.outputs[-1][0].status, "unsupported")
                self.assertFalse(req.finished())
                self.assertTrue(req.kv.holds_kv)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 7)
        self.assertEqual(allocator.available_size(), 29)

    def test_legacy_static_radix_cache_still_returns_resources(self):
        scheduler = make_cpu_scheduler(self._send_output, legacy_cache=True)
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        self._cancel(scheduler, req)
        self.assertEqual(self.outputs[-1][0].status, "retired")
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 8)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 32)

    def test_pending_check_short_circuits_before_building_live_requests(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.running_reqs)
        scheduler.running_batch = ScheduleBatch(reqs=[req])
        scheduler.running_batch.add_inflight_step()
        self._cancel(scheduler, req)
        self.assertEqual(
            scheduler.cancellation_retirement.entries["operation-a"].status, None
        )

        with patch.object(
            scheduler,
            "request_lists",
            side_effect=AssertionError("built a live set before cheap fences"),
        ):
            scheduler.cancellation_retirement.poll()
        self.assertEqual(
            scheduler.cancellation_retirement.entries["operation-a"].status, None
        )

    def test_completed_receipt_poll_does_not_scan_operation_table(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        self._cancel(scheduler, req)
        self.assertEqual(
            scheduler.cancellation_retirement.entries["operation-a"].status, "retired"
        )

        class NoItemsDict(dict):
            def items(self):
                raise AssertionError("scanned completed operations")

        scheduler.cancellation_retirement.entries = NoItemsDict(
            scheduler.cancellation_retirement.entries
        )
        scheduler.cancellation_retirement.poll()

    def test_pending_duplicates_expiry_and_capacity_never_fabricate_release(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.running_reqs)
        scheduler.running_batch = ScheduleBatch(reqs=[req])
        scheduler.running_batch.add_inflight_step()
        self._cancel(scheduler, req, http_worker_ipc="worker-a")
        self._cancel(scheduler, req, http_worker_ipc="worker-b")
        self.assertEqual(self.outputs, [])
        self.assertEqual(len(scheduler.cancellation_retirement.entries), 1)
        entry = scheduler.cancellation_retirement.entries["operation-a"]
        with patch(
            "sglang.srt.managers.scheduler_components.cancellation_retirement.CANCELLATION_RETIREMENT_MAX_ENTRIES",
            1,
        ):
            self._cancel(scheduler, req, "overflow")
        self.assertEqual(self.outputs[-1][0].reason, "receipt_capacity")
        with patch("time.monotonic", return_value=entry.expires_at):
            scheduler.cancellation_retirement.poll()
        self.assertFalse(scheduler.cancellation_retirement.entries)
        self.assertEqual([out.status for out, _ in self.outputs], ["unknown"] * 3)
        self.assertEqual(
            {route.http_worker_ipc for _, route in self.outputs[1:]},
            {"worker-a", "worker-b"},
        )
        self.assertEqual(self.outputs[-1][0].reason, "receipt_expired")
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(req.inflight_steps, 1)

    def test_completion_does_not_restart_the_receipt_capacity_window(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.running_reqs)
        batch = scheduler.running_batch = ScheduleBatch(reqs=[req])
        batch.add_inflight_step()
        with (
            patch("time.monotonic", return_value=10.0) as clock,
            patch(
                "sglang.srt.managers.scheduler_components.cancellation_retirement.CANCELLATION_RETIREMENT_MAX_ENTRIES",
                1,
            ),
        ):
            self._cancel(scheduler, req)
            clock.return_value = 70.0
            scheduler.request_retirer.retract(
                req, evict_for_req_count=0, offload_kv=False
            )
            scheduler.request_retirer.abort_retracted(req, reason=req.to_finish)
            scheduler._on_step_processed(batch, None)
            self.assertEqual(self.outputs[-1][0].status, "retired")

            replacement = self._req(scheduler, instance="instance-b")
            move([replacement], scheduler.waiting_queue)
            clock.return_value = 309.0
            self._cancel(scheduler, req)
            self.assertEqual(self.outputs[-1][0].status, "retired")
            self._cancel(scheduler, replacement, "operation-b")
            self.assertEqual(self.outputs[-1][0].reason, "receipt_capacity")
            self.assertFalse(replacement.finished())

            clock.return_value = 310.0
            self._cancel(scheduler, replacement, "operation-c")
            self.assertEqual(self.outputs[-1][0].status, "retired")
            self.assertTrue(replacement.finished())

    def test_failed_receipt_delivery_is_retried_within_ttl(self):
        self.drop_receipt_sends = 1
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        control = self._cancel(scheduler, req)

        # The cached result exists, but the first delivery failed and the
        # route is kept on the completed entry for a later scheduler step.
        self.assertEqual(self.outputs, [])
        entry = scheduler.cancellation_retirement.entries[control.cancellation_id]
        self.assertEqual(entry.status, "retired")
        self.assertEqual(len(entry.replies), 1)

        with patch(
            "sglang.srt.managers.scheduler_components.cancellation_retirement.CANCELLATION_RETIREMENT_MAX_ENTRIES",
            1,
        ):
            self._cancel(scheduler, req, "overflow")
        self.assertEqual(self.outputs.pop()[0].reason, "receipt_capacity")
        self.assertIs(
            scheduler.cancellation_retirement.entries[control.cancellation_id], entry
        )

        scheduler.cancellation_retirement._schedule_retry(entry, 0.0)
        scheduler.cancellation_retirement.poll()
        self.assertEqual([out.status for out, _ in self.outputs], ["retired"])
        self.assertEqual(entry.replies, {})

        # A frontend retry with the same operation replays the cached result.
        self._cancel(scheduler, req)
        self.assertEqual([out.status for out, _ in self.outputs][-1], "retired")

    def test_pending_retirement_preserves_distinct_control_replies(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        batch = ScheduleBatch(reqs=[req])
        batch.add_inflight_step()
        scheduler.running_batch = batch
        move([req], scheduler.running_reqs)

        def wait(correlation_rid):
            scheduler.handle_cancellation_retirement(
                CancellationRetirementReq(
                    rid=correlation_rid,
                    target_rid=req.rid,
                    request_instance_id=req.request_instance_id,
                    cancellation_id="operation-a",
                )
            )

        with patch(
            "sglang.srt.managers.scheduler_components.cancellation_retirement.CANCELLATION_RETIREMENT_MAX_ROUTES",
            2,
        ):
            wait("receipt-a")
            wait("receipt-a")  # A duplicate of the same route uses one slot.
            wait("receipt-b")
            self.assertEqual(self.outputs, [])
            wait("receipt-c")
        self.assertEqual(len(self.outputs), 1)
        self.assertEqual(self.outputs.pop()[0].reason, "too_many_waiters")

        req.finish_outside_step(FINISH_ABORT())
        scheduler.request_retirer.release(req, checkpoint=True)
        scheduler._on_step_processed(batch, None)
        self.assertEqual(
            [(out.rid, out.status) for out, _ in self.outputs],
            [("receipt-a", "retired"), ("receipt-b", "retired")],
        )

    def test_failed_completed_receipt_replay_keeps_bounded_retry_routes(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        move([req], scheduler.waiting_queue)
        control = self._cancel(scheduler, req)
        entry = scheduler.cancellation_retirement.entries[control.cancellation_id]
        self.assertEqual(entry.status, "retired")
        self.outputs.clear()
        expires_at = entry.expires_at

        def replay(correlation_rid):
            scheduler.handle_cancellation_retirement(
                CancellationRetirementReq(
                    rid=correlation_rid,
                    target_rid=req.rid,
                    request_instance_id=req.request_instance_id,
                    cancellation_id=control.cancellation_id,
                )
            )

        with patch(
            "sglang.srt.managers.scheduler_components.cancellation_retirement.CANCELLATION_RETIREMENT_MAX_ROUTES",
            1,
        ):
            self.drop_receipt_sends = 1
            replay("retry-a")
            self.assertEqual(self.outputs, [])
            self.assertEqual(len(entry.replies), 1)
            deadline = entry.next_retry_at
            self.drop_receipt_sends = 1
            replay("retry-b")
            self.assertEqual(len(entry.replies), 1)
            self.assertEqual(entry.next_retry_at, deadline)
            self.assertEqual(entry.expires_at, expires_at)

        scheduler.cancellation_retirement._schedule_retry(entry, 0)
        scheduler.cancellation_retirement.poll()
        self.assertEqual(
            [(out.rid, out.status) for out, _ in self.outputs],
            [("retry-a", "retired")],
        )
        self.assertEqual(entry.replies, {})

        # An explicit retry that succeeds also clears its queued delivery.
        self.outputs.clear()
        self.drop_receipt_sends = 1
        replay("retry-c")
        replay("retry-c")
        scheduler.cancellation_retirement._schedule_retry(entry, 0)
        scheduler.cancellation_retirement.poll()
        self.assertEqual([out.rid for out, _ in self.outputs], ["retry-c"])
        self.assertEqual(entry.replies, {})

    def test_legacy_prefix_abort_and_targeted_chunk_retry_remain_separate(self):
        scheduler = self._scheduler()
        old = self._req(scheduler)
        replacement = self._req(scheduler, instance="new-instance")
        move([old], scheduler.chunked_reqs)
        control = self._cancel(scheduler, old)
        # The chunk left the chunked slot for another queue, unreleased.
        scheduler.request_retirer.settle_output(old)
        # Until the retry runs the pending marker is its only holder.
        self.assertIs(
            scheduler._find_cancellation_retirement_target(control),
            old,
        )
        scheduler.running_batch = ScheduleBatch(reqs=[replacement])
        move([replacement], scheduler.running_reqs)
        scheduler.process_pending_chunked_abort()
        self.assertIsNone(replacement.to_finish)
        move(
            [old, self._req(scheduler, "target-suffix", "other")],
            scheduler.waiting_queue,
        )
        scheduler.abort_request(AbortReq(rid="target"))
        self.assertTrue(old.finished())
        self.assertEqual(list(scheduler.waiting_queue), [])
        self.assertIsInstance(replacement.to_finish, FINISH_ABORT)

    def test_retirement_wire_matches_rust_frontend_fixture(self):
        from sglang.srt.rust_server.server import RustServer

        fixture_path = (
            Path(__file__).resolve().parents[4]
            / "rust/sglang-server/testdata/cancellation_retirement_wire.json"
        )
        fixture = json.loads(fixture_path.read_text())
        scheduler = self._scheduler()
        scheduler.rust_server = RustServer(Mock(), http_port=0)
        scheduler.rust_server.push_abort = Mock()
        target = self._req(scheduler, "internal-rid", instance=None)
        move([target], scheduler.waiting_queue)
        request = msgpack_decode(base64.b64decode(fixture["rust_request"]))
        scheduler.handle_cancellation_retirement(request)

        self.assertTrue(target.kv.is_kv_released)
        scheduler.rust_server.server.push_control_result.assert_called_once_with(
            "corr", base64.b64decode(fixture["python_reply"])
        )

    def test_retirement_waits_for_sampling_penalty_slot(self):
        scheduler = self._scheduler()
        req = self._req(scheduler)
        req.sampling_params.frequency_penalty = 1.0
        penalties = scheduler.sampling_params_pool.penalty_state_pool
        penalties.alloc([req])
        self.assertIsNotNone(req.penalty_index)
        move([req], scheduler.waiting_queue)

        # Delay just this owner's release while the normal abort releases KV.
        with patch.object(penalties, "free") as held:
            self._cancel(scheduler, req)
        held.assert_called_once_with(req)
        self.assertTrue(req.kv.is_kv_released)
        self.assertIsNone(
            scheduler.cancellation_retirement.entries["operation-a"].status
        )
        penalties.free(req)
        scheduler.cancellation_retirement.poll()
        self.assertEqual(
            scheduler.cancellation_retirement.entries["operation-a"].status, "retired"
        )

    def test_rust_control_correlation_distinct_from_target_rid(self):
        """Rust replies route on correlation rid; lookup uses target_rid."""
        encoded = CancellationRetirementReq(
            rid="corr",
            cancellation_id="op",
            request_instance_id="internal",
            target_rid="internal",
        )
        decoded = msgpack_decode(msgpack_encode(encoded))
        self.assertIsInstance(decoded, CancellationRetirementReq)
        self.assertEqual(decoded.rid, "corr")
        self.assertEqual(decoded.target_rid, "internal")
        http_shaped = msgpack_decode(
            msgpack_encode(
                CancellationRetirementReq(
                    rid="http-rid",
                    cancellation_id="http-op",
                    request_instance_id="http-instance",
                )
            )
        )
        self.assertIsNone(http_shaped.target_rid)

        scheduler = self._scheduler()
        target = self._req(scheduler, rid="internal-gen", instance=None)
        move([target], scheduler.waiting_queue)

        def bind_pre_release_observer(expected_req, completed_baseline):
            baseline = list(completed_baseline)

            def on_terminal(req):
                self.assertIs(req, expected_req)
                self.assertTrue(req.finished())
                self.assertTrue(req.kv.holds_kv)
                scheduler.cancellation_retirement.poll()
                self.assertEqual(self.outputs, baseline)

            self.abort_observer = on_terminal

        bind_pre_release_observer(target, self.outputs)
        control = CancellationRetirementReq(
            rid="rust-control-corr",
            cancellation_id="rust-op-a",
            request_instance_id=target.rid,
            target_rid=target.rid,
        )
        scheduler.handle_cancellation_retirement(control)
        self.assertEqual(len(self.outputs), 1)
        out, route = self.outputs[-1]
        self.assertEqual(out.status, "retired")
        self.assertEqual(out.rid, "rust-control-corr")
        self.assertIs(route, control)
        self.assertFalse(target.kv.holds_kv)
        self.assertTrue(target.kv.is_kv_released)
        # HTTP-shaped request without target_rid still uses rid as identity.
        other = self._req(scheduler, rid="http-target", instance="http-instance")
        move([other], scheduler.waiting_queue)
        bind_pre_release_observer(other, self.outputs)
        http_control = CancellationRetirementReq(
            rid=other.rid,
            cancellation_id="http-op",
            request_instance_id=other.request_instance_id,
        )
        scheduler.handle_cancellation_retirement(http_control)
        self.assertEqual(self.outputs[-1][0].status, "retired")
        self.assertEqual(self.outputs[-1][0].rid, other.rid)

    def test_rust_receipt_redelivery_keeps_correlation_after_target_rid_reuse(self):
        scheduler = self._scheduler()
        target = self._req(scheduler, rid="internal-gen", instance="original")
        move([target], scheduler.waiting_queue)
        control = CancellationRetirementReq(
            rid="rust-control-corr",
            cancellation_id="rust-op",
            request_instance_id=target.request_instance_id,
            target_rid=target.rid,
        )
        self.drop_receipt_sends = 1
        scheduler.handle_cancellation_retirement(control)
        self.assertEqual(self.outputs, [])
        self.assertTrue(target.kv.is_kv_released)
        entry = scheduler.cancellation_retirement.entries[control.cancellation_id]
        self.assertEqual(entry.status, "retired")
        self.assertIsNone(entry.req)
        self.assertEqual(len(entry.replies), 1)

        replacement = self._req(scheduler, rid=target.rid, instance="replacement")
        move([replacement], scheduler.waiting_queue)
        scheduler.cancellation_retirement._schedule_retry(entry, 0)
        scheduler.cancellation_retirement.poll()

        self.assertEqual(len(self.outputs), 1)
        output, route = self.outputs[0]
        self.assertEqual(output.status, "retired")
        self.assertEqual(output.rid, control.rid)
        self.assertEqual(output.request_instance_id, "original")
        self.assertIs(route, control)
        self.assertEqual(entry.replies, {})
        self.assertFalse(replacement.finished())
        self.assertIsNone(replacement.to_finish)
        self.assertTrue(replacement.kv.holds_kv)
        self.assertIn(replacement, scheduler.waiting_queue)

    def test_rust_listener_receives_the_scheduler_capability_snapshot(self):
        scheduler = self._scheduler()
        scheduler.rust_server = SimpleNamespace(server=Mock())
        scheduler.maybe_init_cancel_retirement_static_scope()
        publish_scope = scheduler.rust_server.server.set_cancel_retirement_scope
        publish_scope.assert_called_once_with("")

        unsupported = self._scheduler()
        unsupported.rust_server = SimpleNamespace(server=Mock())
        with get_parallel().override(dp_size=2):
            # Published capabilities are scoped to the initialized listener.
            self.assertEqual(scheduler.cancellation_retirement.static_scope, "")
            unsupported.maybe_init_cancel_retirement_static_scope()
        unsupported.rust_server.server.set_cancel_retirement_scope.assert_called_once_with(
            "distributed_scheduler"
        )
        self.assertEqual(
            unsupported.cancellation_retirement.static_scope, "distributed_scheduler"
        )

    def test_rust_server_presence_no_longer_excludes_retirement_scope(self):
        scheduler = self._scheduler()
        scheduler.rust_server = object()
        self.assertEqual(scheduler.cancellation_retirement.static_scope, "")
        # Multimodal still fails closed; only the unconditional rust_server
        # exclusion was removed for this Rust text integration.
        scheduler.model_config.is_multimodal = True
        self.assertEqual(
            scheduler._cancellation_retirement_static_scope_error(),
            "unsupported_execution_mode",
        )

    def test_running_timeout_reason_survives_retract_all(self):
        """Retract-all (pause path) must deliver the running timeout, not 503."""
        scheduler = self._scheduler()
        req = self._req(scheduler)
        survivor = self._req(scheduler, "survivor", "instance-b")
        survivor.output_ids = array("q", [20])
        move([req, survivor], scheduler.running_reqs)

        # Simulate a running timeout: the scheduler set to_finish before the pause.
        timeout_message = "Request running timeout reached."
        req.request_finish(FINISH_ABORT(timeout_message, status_code=503))
        self.assertEqual(req.to_finish.message, timeout_message)

        # retract_all must not overwrite the pending reason with the unresumable 503.
        to_abort = retract_all(
            reqs=[req, survivor],
            request_retirer=scheduler.request_retirer,
        )
        self.assertIn(req, to_abort)
        self.assertEqual(req.to_finish.message, timeout_message)
        self.assertNotIn("input_embeds", req.to_finish.message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
