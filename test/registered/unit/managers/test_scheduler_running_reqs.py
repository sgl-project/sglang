import time
import unittest
from array import array
from collections import deque
from dataclasses import MISSING, fields
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.lora.eviction_policy import LRUEvictionPolicy
from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.managers.utils import EmbeddingBatchResult, GenerationBatchResult
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import (
    empty_request_lists,
    leaving_retirer,
    release_only_retirer,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _req(rid):
    return Req(rid, "", array("q", [1, 2, 3]), SamplingParams())


def _finish(req):
    req.finished_reason = FINISH_LENGTH(length=1)


def _batch(reqs, mode, chunked_req=None):
    batch = ScheduleBatch(reqs=reqs, forward_mode=mode, chunked_req=chunked_req)
    n = len(reqs)
    batch.device = "cpu"
    batch.model_config = MagicMock(is_encoder_decoder=False)
    batch.sampling_info = MagicMock()
    batch.req_pool_indices = torch.arange(n)
    batch.req_pool_indices_cpu = torch.arange(n)
    batch.seq_lens = torch.full((n,), 4)
    batch.seq_lens_cpu = torch.full((n,), 4)
    batch.orig_seq_lens = torch.full((n,), 4, dtype=torch.int32)
    return batch


class _ForwardLaunched(Exception):
    pass


class _Scheduler(Scheduler):
    """Real scheduling up to the model forward, which run_batch never reaches."""

    @property
    def is_generation(self):
        raise _ForwardLaunched


def _invariant_checker(s):
    return SchedulerInvariantChecker(
        disaggregation_mode=DisaggregationMode.NULL,
        page_size=1,
        tree_cache=None,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=None,
        pool_stats_observer=None,
        scheduler_stage_metrics=None,
        get_request_lists=s.request_lists,
        get_chunked_req=lambda: s.chunked_req,
        get_running_batches=lambda: (s.running_batch,),
    )


def _scheduler():
    s = _Scheduler.__new__(_Scheduler)
    empty_request_lists(s)
    s.dllm_manager = SimpleNamespace(waiting_queue=IndexedReqList(ListKind.DLLM))
    s.running_batch = ScheduleBatch(reqs=[])
    s.invariant_checker = _invariant_checker(s)
    s.disaggregation_mode = DisaggregationMode.NULL
    s.enable_hisparse = False
    # run_batch up to the forward
    s.scheduler_stage_metrics = None
    s.metrics_reporter = MagicMock()
    s.forward_ct = 0
    s._sched_idled = False
    s.processed_tokens_counter = 0
    s.scripted_scheduler_hook = None
    s.profiler_manager = MagicMock()
    s.forward_sleep_time = None
    s.enable_staging = False
    # process_batch_result, with the mode-specific processing mocked
    s.publish_load_snapshot = Mock()
    s.load_publisher = MagicMock()
    s.load_inquirer = MagicMock()
    s.batch_result_processor = MagicMock()
    s.tree_cache = MagicMock()
    s._record_step_counters = Mock()
    s.enable_fpm = False
    s._maybe_clear_mm_inputs = Mock()
    s.maybe_send_health_check_signal = Mock()
    return s


def _schedule_without_admission(s):
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.require_mlp_sync = False
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s._should_defer_prefill = Mock(return_value=True)
    s.update_running_batch = lambda b: b
    s.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda b, **_: b,
        maybe_convert_decode_to_extend=lambda b: b,
    )
    s._arm_prefill_decode_interval = Mock()
    s.ngram_embedding_manager = SimpleNamespace(prepare_for_forward=lambda b, **_: b)


def _launch(s, batch):
    try:
        s.run_batch(batch)
    except _ForwardLaunched:
        pass


class TestRequestListsCheck(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.s = _scheduler()
        self.check = partial(self.s.invariant_checker.run, CheckPhase.LAUNCH)
        enter_scope(self, published_topology())
        enter_scope(self, envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True))

    def _start_running(self, reqs):
        self.s.running_batch = ScheduleBatch(reqs=reqs)
        move(reqs, self.s.running_reqs)

    def test_fails_a_request_owned_by_another_list(self):
        req = _req("a")
        move([req], IndexedReqList(ListKind.WAITING))
        # Corrupt the lists: running also holds the request another list owns.
        self.s.running_reqs._reqs[req] = None

        with self.assertRaisesRegex(
            RuntimeError, "a is in DECODING but owned by WAITING"
        ):
            self.check(ScheduleBatch(reqs=[]))

    def test_fails_a_launched_row_in_no_list(self):
        orphan, done = _req("o"), _req("d")
        _finish(done)

        with self.assertRaisesRegex(RuntimeError, r"in no list: \['o'\]"):
            self.check(ScheduleBatch(reqs=[orphan, done]))

    def test_fails_a_running_batch_row_not_running(self):
        decoding, retracted, chunk = _req("r"), _req("w"), _req("c")
        self._start_running([decoding])
        self.s.running_batch.reqs += [retracted, chunk]
        move([retracted], self.s.waiting_queue)
        move([chunk], self.s.chunked_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"running batch but not in running: \['w'\]"
        ):
            self.check(self.s.running_batch)

    def test_fails_a_running_request_held_by_nothing(self):
        decoding, lost = _req("r"), _req("l")
        self._start_running([decoding])
        move([lost], self.s.running_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"in no running batch or step: \['l'\]"
        ):
            self.check(self.s.running_batch)

    def test_fails_a_launched_prefill_in_a_running_batch(self):
        merged = _req("m")
        self.s.running_batch = ScheduleBatch(reqs=[merged])
        move([merged], self.s.prefill_launched_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"prefill_launched but in a running batch: \['m'\]"
        ):
            self.check(self.s.running_batch)

    def test_passes_a_request_its_queued_result_finishes(self):
        # Overlap took it out of the running batch; its queued result finishes it.
        decoding, finishing = _req("r"), _req("f")
        self._start_running([decoding, finishing])
        _launch(self.s, _batch([decoding, finishing], ForwardMode.DECODE))
        self.s.running_batch = ScheduleBatch(reqs=[decoding])

        self.assertEqual(finishing.inflight_steps, 1)
        self.check(_batch([decoding], ForwardMode.DECODE))

    def test_passes_the_decode_rows_of_another_microbatch_mixed_step(self):
        # A mixed step of another microbatch took these decode rows out of its
        # running batch.
        new, decoding = _req("n"), _req("d")
        mixed = _batch([new, decoding], ForwardMode.MIXED)
        move([decoding], self.s.running_reqs)
        move([new], self.s.prefill_launched_reqs)
        _launch(self.s, mixed)
        self.s.invariant_checker.get_pp_mbs = lambda: [mixed, None]
        self.s.invariant_checker.get_running_batches = lambda: (
            self.s.running_batch,
            ScheduleBatch(reqs=[]),
        )

        self.assertEqual(list(self.s.prefill_launched_reqs), [new])
        self.check(_batch([], ForwardMode.IDLE))


class TestPrefillOnlyMerge(CustomTestCase):
    """A pending prefill-only result keeps its requests out of decode ownership."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.s = _scheduler()
        _schedule_without_admission(self.s)
        self.s.enable_overlap = True
        self.s._should_defer_prefill = Mock(return_value=False)
        self.s.get_new_batch_prefill = Mock(
            side_effect=lambda batch: NextBatchPlan(None, batch)
        )
        self.s.update_running_batch = Mock(side_effect=lambda batch: batch)

    def _prefill(self, req, *, prefill_only=True):
        if prefill_only:
            req.sampling_params.max_new_tokens = 0
        req.sampling_params.normalize(None)
        batch = _batch([req], ForwardMode.EXTEND)
        batch.is_prefill_only = req.is_prefill_only
        batch.enable_overlap = True
        move([req], self.s.prefill_launched_reqs)
        return batch

    def test_prefill_only_reopens_admission_without_entering_decode(self):
        req = _req("embed")
        last = self._prefill(req)
        running = ScheduleBatch(reqs=[], batch_is_full=True)

        plan = self.s.get_next_batch_to_run(running, last)

        self.assertIs(plan.running_batch, running)
        self.assertIsNone(plan.batch_to_run)
        self.assertFalse(running.batch_is_full)
        self.assertEqual(last.reqs, [req])
        self.assertEqual(list(self.s.prefill_launched_reqs), [req])
        self.assertEqual(list(self.s.running_reqs), [])
        self.s.update_running_batch.assert_not_called()
        self.s.get_new_batch_prefill.assert_called_once_with(running)

    def test_generation_prefill_still_merges(self):
        req = _req("generate")
        last = self._prefill(req, prefill_only=False)

        plan = self.s.get_next_batch_to_run(ScheduleBatch(reqs=[]), last)

        self.assertIs(plan.running_batch, last)
        self.assertIs(plan.batch_to_run, last)
        self.assertEqual(list(self.s.prefill_launched_reqs), [])
        self.assertEqual(list(self.s.running_reqs), [req])

    def test_existing_decode_requests_keep_running(self):
        decoding, embedding = _req("decode"), _req("embed")
        running = _batch([decoding], ForwardMode.DECODE)
        running.batch_is_full = True
        move([decoding], self.s.running_reqs)

        plan = self.s.get_next_batch_to_run(running, self._prefill(embedding))

        self.assertIs(plan.batch_to_run, running)
        self.assertEqual(running.reqs, [decoding])
        self.assertEqual(list(self.s.running_reqs), [decoding])
        self.assertEqual(list(self.s.prefill_launched_reqs), [embedding])

    def test_chunk_is_stashed_and_excluded_before_merge_is_skipped(self):
        chunk = _req("chunk")
        last = self._prefill(chunk)
        chunk.extend_end = len(chunk.origin_input_ids)
        move([chunk], self.s.chunked_reqs)
        self.s.stash_chunked_request = Mock()

        self.s.get_next_batch_to_run(ScheduleBatch(reqs=[]), last)

        self.assertEqual(last.reqs, [])
        self.assertEqual(list(self.s.chunked_reqs), [chunk])
        self.assertEqual(list(self.s.running_reqs), [])
        self.s.stash_chunked_request.assert_called_once_with(chunk)

    def test_dllm_staging_is_preserved(self):
        req = _req("dllm")
        last = self._prefill(req)
        move([req], self.s.dllm_manager.waiting_queue)
        self.s.dllm_config = object()
        self.s.dllm_manager.staged_reqs = lambda batch: [req]
        self.s.finish_dllm_forward = Mock()
        self.s.get_new_batch_dllm = Mock(return_value=None)
        running = ScheduleBatch(reqs=[])

        self.s.get_next_batch_to_run(running, last)

        self.assertEqual(last.reqs, [])
        self.assertEqual(list(self.s.dllm_manager.waiting_queue), [req])
        self.assertEqual(list(self.s.running_reqs), [])
        self.s.finish_dllm_forward.assert_called_once_with(req)
        self.s.get_new_batch_dllm.assert_called_once_with(running, [req])

    def test_running_extend_batch_is_not_merged_with_itself(self):
        req = _req("converted")
        running = _batch([req], ForwardMode.EXTEND)
        move([req], self.s.running_reqs)

        plan = self.s.get_next_batch_to_run(running, running)

        self.assertIs(plan.running_batch, running)
        self.assertEqual(running.reqs, [req])
        self.assertEqual(list(self.s.running_reqs), [req])

    def test_submitted_embedding_result_retires_request_and_kv(self):
        """Selecting the next batch before result processing must preserve the
        submitted row, deliver its embedding once, and release its CPU KV slots."""
        req = _req("embed")
        req.sampling_params.max_new_tokens = 0
        req.sampling_params.normalize(None)
        req_pool = ReqToTokenPool(2, 8, "cpu", enable_memory_saver=False)
        allocator = TokenToKVPoolAllocator(
            8, torch.float32, "cpu", SimpleNamespace(device="cpu"), need_sort=False
        )
        cache = RadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                is_eagle=False,
            )
        )
        self.s.req_to_token_pool = req_pool
        self.s.token_to_kv_pool_allocator = allocator
        req_pool.alloc([req])
        tokens = allocator.alloc(len(req.origin_input_ids))
        req_pool.write((req.kv.req_pool_idx, slice(0, len(tokens))), tokens)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = len(tokens)
        last = self._prefill(req)
        self.s._on_step_launch(last)
        submitted = last.copy()
        result = EmbeddingBatchResult(embeddings=torch.tensor([[1.0, 2.0]]))
        running = ScheduleBatch(reqs=[], batch_is_full=True)

        plan = self.s.get_next_batch_to_run(running, last)
        self.s.running_batch = plan.running_batch
        self.assertIs(req.owner_list, self.s.prefill_launched_reqs)
        self.assertEqual(submitted.reqs, [req])
        self.assertEqual(req.inflight_steps, 1)

        delivered = []
        kwargs = dict.fromkeys(
            f.name
            for f in fields(SchedulerBatchResultProcessor)
            if f.default is MISSING
        )
        kwargs.update(
            is_generation=False,
            disaggregation_mode=DisaggregationMode.NULL,
            token_to_kv_pool_allocator=allocator,
            tree_cache=cache,
            req_to_token_pool=req_pool,
            request_retirer=release_only_retirer(tree_cache=cache),
            still_in_batch=self.s.still_in_batch,
            output_streamer=SimpleNamespace(
                stream_output=lambda reqs, *_: delivered.extend(
                    (r.rid, r.embedding) for r in reqs
                )
            ),
        )
        self.s.tree_cache = cache
        self.s.batch_result_processor = SchedulerBatchResultProcessor(**kwargs)
        with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
            self.s.process_batch_result(submitted, result)

        self.assertEqual(delivered, [("embed", [1.0, 2.0])])
        self.assertTrue(req.finished())
        self.assertIsNone(req.owner_list)
        self.assertEqual(req.inflight_steps, 0)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(req_pool.available_size(), 2)
        self.assertEqual(allocator.available_size(), 8)
        self.assertIsNone(self.s.get_next_batch_to_run(running, last).batch_to_run)


class _BatchBuilt(Exception):
    pass


class TestPendingPrefillAdmission(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        enter_scope(self, get_context().override_server_args(pp_max_micro_batch_size=3))
        self.s = s = _scheduler()
        _schedule_without_admission(s)
        s.req_to_token_pool = ReqToTokenPool(2, 16, "cpu", enable_memory_saver=False)
        s.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            32, torch.float32, "cpu", SimpleNamespace(device="cpu"), need_sort=False
        )
        s.tree_cache = RadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=s.req_to_token_pool,
                token_to_kv_pool_allocator=s.token_to_kv_pool_allocator,
                page_size=1,
                is_eagle=False,
            )
        )
        s.grammar_manager.has_waiting_grammars = lambda: False
        s.enable_priority_preemption = s.is_hybrid_swa = False
        s.min_free_slots_delayer = None
        s.policy = SchedulePolicy("fcfs", s.tree_cache, False, False, False)
        s.chunked_prefill_size = 8
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.model_config = None
        s.page_size = 1
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 32
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 3
        s.enable_lora = False
        s.enable_hicache_storage = s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.truncation_align_size = None
        s.enable_overlap = True
        s.last_batch = None
        s.result_queue = deque()
        s.enable_continuous_input_polling = False
        s.spec_algorithm = SpeculativeAlgorithm.NONE
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
            retire_group=lambda req: None,
        )
        s.sampling_params_pool = SamplingParamsPool(
            num_rows=3, vocab_size=4, device="cpu"
        )
        s.send_abort_output = Mock()
        s.output_streamer = SimpleNamespace(stream_output=Mock())
        s.init_request_retirer()

    def _hold(self, req, owner):
        s = self.s
        req.sampling_params.normalize(None)
        s.req_to_token_pool.alloc([req])
        tokens = s.token_to_kv_pool_allocator.alloc(len(req.origin_input_ids))
        s.req_to_token_pool.write((req.kv.req_pool_idx, slice(0, len(tokens))), tokens)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = len(tokens)
        move([req], owner)

    def _admit(self):
        def built(reqs, *args, **kwargs):
            raise _BatchBuilt(reqs)

        with patch.object(ScheduleBatch, "init_new", side_effect=built):
            try:
                batch, _ = self.s._get_new_batch_prefill_raw(None, self.s.running_batch)
            except _BatchBuilt as built:
                return built.args[0]
        self.assertIsNone(batch)
        return []

    def _embedding_processor(self, *, generation=False):
        s = self.s
        kwargs = dict.fromkeys(
            f.name
            for f in fields(SchedulerBatchResultProcessor)
            if f.default is MISSING
        )
        kwargs.update(
            is_generation=generation,
            model_config=SimpleNamespace(self_opened_think_start_ids=[]),
            disaggregation_mode=DisaggregationMode.NULL,
            token_to_kv_pool_allocator=s.token_to_kv_pool_allocator,
            tree_cache=s.tree_cache,
            req_to_token_pool=s.req_to_token_pool,
            request_retirer=s.request_retirer,
            still_in_batch=s.still_in_batch,
            output_streamer=s.output_streamer,
        )
        s.batch_result_processor = SchedulerBatchResultProcessor(**kwargs)

    def _check_retiring_prefill(self, *, pp=False):
        """A score that retires after admission re-latches full must let the next
        waiting request enter while the long decode continues."""
        s = self.s
        decode, score, waiting = (_req(x) for x in ("decode", "score", "waiting"))
        waiting.sampling_params.max_new_tokens = 1
        score.sampling_params.max_new_tokens = 0
        for req, owner in ((decode, s.running_reqs), (score, s.prefill_launched_reqs)):
            self._hold(req, owner)
        s.running_batch = _batch([decode], ForwardMode.DECODE)
        last = _batch([score], ForwardMode.EXTEND)
        last.is_prefill_only = True
        s._on_step_launch(last)
        submitted = last.copy()
        if pp:
            s.running_mbs = [
                ScheduleBatch(reqs=[], batch_is_full=True),
                s.running_batch,
            ]
            s.mbs = [last, None]
        move([waiting], s.waiting_queue)
        s._should_defer_prefill = lambda batch: False
        s.prefill_delayer = None
        s.get_new_batch_prefill = lambda running: NextBatchPlan(
            *s._get_new_batch_prefill_raw(None, running)
        )
        plan = s.get_next_batch_to_run(s.running_batch, last)
        self.assertIs(plan.batch_to_run, s.running_batch)
        self.assertTrue(s.running_batch.batch_is_full)
        self.assertEqual(s.req_to_token_pool.available_size(), 0)
        # A latched pass neither rechecks capacity nor scans the waiting queue.
        with patch.object(
            s, "get_num_allocatable_reqs", side_effect=AssertionError("capacity scan")
        ):
            self.assertEqual(self._admit(), [])
        s.running_batch = plan.running_batch
        s._on_step_launch(plan.batch_to_run)
        self._embedding_processor()
        s.process_batch_result(
            submitted, EmbeddingBatchResult(embeddings=torch.tensor([[1.0, 2.0]]))
        )
        if pp:
            self.assertTrue(all(not mb.batch_is_full for mb in s.running_mbs))
        self.assertEqual(decode.inflight_steps, 1)
        self.assertEqual(score.embedding, [1.0, 2.0])
        self.assertIsNone(score.owner_list)
        self.assertEqual(score.inflight_steps, 0)
        self.assertEqual(s.req_to_token_pool.available_size(), 1)
        self.assertEqual(s.token_to_kv_pool_allocator.available_size(), 29)
        self.assertEqual(self._admit(), [waiting])
        self.assertEqual(s.running_batch.reqs, [decode])

    def test_retiring_prefill_reopens_a_relatched_full_decode_batch(self):
        self._check_retiring_prefill()

    def test_retiring_prefill_reopens_all_shared_pool_pp_microbatches(self):
        with get_parallel().override(pp_size=2):
            self._check_retiring_prefill(pp=True)

    def test_session_retained_row_does_not_reopen_admission(self):
        """Finishing a turn whose session retains its row releases no admission
        capacity; a later unrelated retirement must still reopen it."""
        s = self.s
        decode, score, holder, waiting = (
            _req(x) for x in ("decode", "score", "session", "waiting")
        )
        for req, owner in ((decode, s.running_reqs), (score, s.prefill_launched_reqs)):
            self._hold(req, owner)
        s.running_batch = _batch([decode], ForwardMode.DECODE)
        s.running_batch.batch_is_full = True
        move([waiting], s.waiting_queue)
        _finish(score)

        def keep_row(req):
            holder.kv, req.kv = req.kv, ReqKvInfo()
            return True

        with patch.object(s.tree_cache, "claim_kv_row", side_effect=keep_row):
            s.request_retirer.release(score, checkpoint=True)
        self.assertIsNone(score.owner_list)
        self.assertTrue(holder.kv.holds_kv)
        self.assertEqual(s.req_to_token_pool.available_size(), 0)
        self.assertTrue(s.running_batch.batch_is_full)
        self.assertEqual(self._admit(), [])
        s.request_retirer.release(holder, checkpoint=False)
        self.assertFalse(s.running_batch.batch_is_full)
        self.assertEqual(s.req_to_token_pool.available_size(), 1)

    def _enable_lora(self, *, slots, pinned=(), overlap=True):
        """Adapter A loaded in a pool of `slots`; returns the per-slot weights."""
        s = self.s
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.max_loras_per_batch = slots
        pool.uid_to_buffer_id = {"A": 0}
        pool.buffer_id_to_uid = ["A", *[None] * (slots - 1)]
        pool.eviction_policy = LRUEvictionPolicy()
        pool.eviction_policy.mark_used("A")
        weights = list(pool.buffer_id_to_uid)
        pool.load_lora_weight_to_buffer = lambda uid, index, *args: weights.__setitem__(
            index, uid
        )
        manager = LoRAManager.__new__(LoRAManager)
        manager.device = "cpu"
        manager.memory_pool = pool
        manager.max_loras_per_batch = slots
        manager.num_pinned_loras = len(pinned)
        manager.lora_refs = {
            uid: SimpleNamespace(pinned=uid in pinned) for uid in ("A", "B")
        }
        manager.loras = {}
        manager.lora_modules = []
        manager.embed_tokens_module = manager.lm_head_module = None
        manager.pending_lora_load_events = {}
        manager._notify_lora_slots_updated = Mock()
        s.tp_worker.model_runner.lora_manager = manager
        s.enable_lora = True
        s.enable_lora_overlap_loading = overlap
        s.lora_drainer = None
        device = MagicMock()
        device.Event.return_value.query.return_value = True
        enter_scope(
            self,
            patch(
                "sglang.srt.lora.lora_overlap_loader.torch.get_device_module",
                return_value=device,
            ),
        )
        s.lora_overlap_loader = LoRAOverlapLoader(manager)
        return weights

    def _check_one_slot_lora(
        self,
        *,
        finished=False,
        chunked=False,
        abort_before_result=False,
        pp=False,
        generation=False,
    ):
        """Loading B must not overwrite A while a prefill, including an aborted
        or middle chunk, still has an unprocessed forward using A."""
        s = self.s
        a, b = _req("A"), _req("B")
        a.lora_id, b.lora_id = "A", "B"
        b.sampling_params.max_new_tokens = 1
        a.sampling_params.max_new_tokens = 4 if generation else 0
        owner = s.chunked_reqs if chunked else s.prefill_launched_reqs
        self._hold(a, owner)
        batch = _batch(
            [a],
            ForwardMode.EXTEND,
            chunked_req=a if chunked else None,
        )
        batch.is_prefill_only = not generation
        s._on_step_launch(batch)
        submitted = batch.copy()
        s.last_batch = batch
        if pp:
            s.running_mbs = [s.running_batch, ScheduleBatch(reqs=[])]
            s.mbs = [None, batch]
        if abort_before_result:
            s._pending_chunked_abort_req = a
            s.process_pending_chunked_abort = partial(
                Scheduler.process_pending_chunked_abort, s
            )
            s.process_pending_chunked_abort()
            self.assertIsNone(a.owner_list)
            self.assertEqual(a.inflight_steps, 1)
            batch.filter_batch()
            self.assertEqual(batch.reqs, [])
        if finished:
            a.finish_outside_step(FINISH_ABORT())
        move([b], s.waiting_queue)
        weights = self._enable_lora(slots=1)
        self.assertEqual(
            self._admit(), [a] if chunked and not abort_before_result else []
        )
        self.assertEqual(weights, ["A"])
        self.assertEqual(a.inflight_steps, 1)
        if not abort_before_result:
            self.assertIs(a.owner_list, s.prefill_launched_reqs)
        self._embedding_processor(generation=generation)
        result = (
            GenerationBatchResult(
                logits_output=LogitsProcessorOutput(next_token_logits=None),
                next_token_ids=torch.tensor([2]),
            )
            if generation
            else EmbeddingBatchResult(embeddings=torch.tensor([[1.0, 2.0]]))
        )
        s.process_batch_result(submitted, result)
        if generation:
            self.assertEqual(list(a.output_ids), [2])
        if (chunked and not abort_before_result) or generation:
            # A middle chunk retains its row until a deferred abort.
            s.request_retirer.abort(a)
        self.assertEqual(a.inflight_steps, 0)
        self.assertEqual(self._admit(), [b])
        self.assertEqual(weights, ["B"])
        # Reset only the admitted boundary; it allocated no row.
        s.request_retirer.release(b, checkpoint=False)

    def test_one_slot_lora_is_protected_until_pending_result_retires(self):
        self._check_one_slot_lora()

    def test_aborted_chunk_keeps_lora_after_leaving_ownership(self):
        self._check_one_slot_lora(chunked=True, abort_before_result=True)

    def test_pending_prefill_in_another_pp_microbatch_keeps_its_lora(self):
        with get_parallel().override(pp_size=2):
            self._check_one_slot_lora(pp=True, finished=True)

    def test_pending_generation_prefill_keeps_its_lora(self):
        self._check_one_slot_lora(generation=True)

    def test_finished_pending_prefill_keeps_its_lora_until_retirement(self):
        self._check_one_slot_lora(finished=True)

    def test_chunk_result_keeps_its_lora_until_abort(self):
        self._check_one_slot_lora(chunked=True)

    def _launch_score(self, req):
        s = self.s
        self._hold(req, s.prefill_launched_reqs)
        batch = _batch([req], ForwardMode.EXTEND)
        batch.is_prefill_only = True
        s._on_step_launch(batch)
        s.last_batch = batch
        return batch.copy()

    def _retire_score(self, submitted):
        self._embedding_processor()
        self.s.process_batch_result(
            submitted, EmbeddingBatchResult(embeddings=torch.tensor([[1.0, 2.0]]))
        )

    def test_back_to_back_scores_cannot_starve_a_drain(self):
        """Pending A scores must count toward the drainer, or a fresh A score
        keeps reusing the one slot and B never gets it."""
        s = self.s
        a1, a2, a3, b = (_req(x) for x in ("a1", "a2", "a3", "B"))
        for req in (a1, a2, a3):
            req.lora_id = "A"
            req.sampling_params.max_new_tokens = 0
        b.lora_id = "B"
        b.sampling_params.max_new_tokens = 1
        weights = self._enable_lora(slots=1)
        s.lora_drainer = LoRADrainer(max_loras_per_batch=1, max_wait_time_secs=0.0)
        submitted_a1 = self._launch_score(a1)
        move([b, a2], s.waiting_queue)
        now = time.monotonic()
        b.time_stats.wait_queue_entry_time = now - 10.0
        a2.time_stats.wait_queue_entry_time = now
        # A drains for B; a score ending no later than A's anchor may still join.
        self.assertEqual(self._admit(), [a2])
        self.assertEqual(s.lora_drainer.drained_adapter_to_drain["A"].anchor_req, a1)
        # Reset the admitted boundary, then launch a2 with its row; the test
        # reuses a2, so clear the exit the reset recorded.
        s.request_retirer.release(a2, checkpoint=False)
        a2.exit_via = None
        submitted_a2 = self._launch_score(a2)
        self._retire_score(submitted_a1)
        move([a3], s.waiting_queue)
        a3.time_stats.wait_queue_entry_time = time.monotonic()
        # The anchor is done, so A takes nothing new while a2 still holds its slot.
        self.assertEqual(self._admit(), [])
        self._retire_score(submitted_a2)
        self.assertEqual(self._admit(), [b])
        self.assertEqual(weights, ["B"])
        s.request_retirer.release(b, checkpoint=False)

    def test_unloaded_lora_leaves_protection_once_its_forward_is_fenced(self):
        """A finished request's extra decode step can still name A after A is
        unloaded; admitting pinned B must not look A up again."""
        s = self.s
        r, b = _req("r"), _req("B")
        r.lora_id, b.lora_id = "A", "B"
        b.sampling_params.max_new_tokens = 1
        self._enable_lora(slots=2, pinned=("B",), overlap=False)
        self._hold(r, s.running_reqs)
        batch = _batch([r], ForwardMode.DECODE)
        s._on_step_launch(batch)
        s.last_batch = batch
        _finish(r)
        s.request_retirer.release(r, checkpoint=False)
        self.assertIsNone(r.owner_list)
        self.assertEqual(r.inflight_steps, 1)
        # Scheduler.unload_lora_adapter fences the launched forward, then drops A.
        del s.tp_worker.model_runner.lora_manager.lora_refs["A"]
        move([b], s.waiting_queue)
        self.assertEqual(self._admit(), [b])
        s.request_retirer.release(b, checkpoint=False)

    def test_overlap_load_into_an_unloaded_slot_waits_for_its_clear(self):
        """Unloading A clears its slot on the scheduler's stream; B's overlapped
        copy into that slot must be ordered after the clear."""
        s = self.s
        b = _req("B")
        b.lora_id = "B"
        b.sampling_params.max_new_tokens = 1
        self._enable_lora(slots=1)
        manager = s.tp_worker.model_runner.lora_manager
        manager.configs = {}
        manager.create_lora_update_result = Mock()
        events = []
        manager.memory_pool._clear_buffer_slot_for_base = lambda index: events.append(
            ("clear", index)
        )
        manager.memory_pool.load_lora_weight_to_buffer = lambda uid, index, *args: (
            events.append(("load", uid, index))
        )
        load_stream = s.lora_overlap_loader.load_stream
        load_stream.wait_stream.side_effect = lambda stream: events.append(
            ("wait", stream)
        )
        s.tp_worker.unload_lora_adapter = lambda req: manager._unload_lora_adapter(
            SimpleNamespace(lora_id="A")
        )
        s.forward_stream = s.schedule_stream = object()
        s.device_module = MagicMock()

        Scheduler.unload_lora_adapter(s, None)
        move([b], s.waiting_queue)
        self.assertEqual(self._admit(), [b])
        self.assertEqual(
            events,
            [
                ("clear", 0),
                ("wait", s.device_module.current_stream()),
                ("load", "B", 0),
            ],
        )
        s.request_retirer.release(b, checkpoint=False)


class TestRunningReqsHooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_prefills_wait_in_prefill_launched_until_the_merge(self):
        s = _scheduler()
        a, chunk, new, decoding = (_req(rid) for rid in ("a", "c", "n", "d"))
        s.running_batch = ScheduleBatch(reqs=[decoding])
        move([decoding], s.running_reqs)
        move([chunk], s.chunked_reqs)
        # A parked chunk: scheduling has no KV of it to stash.
        chunk.extend_end = chunk.prefix_len
        # As admission leaves them.
        move([a, new], s.prefill_launched_reqs)

        # A launch moves no request between lists.
        _launch(s, _batch([a, chunk], ForwardMode.EXTEND, chunked_req=chunk))
        mixed = _batch([new, decoding], ForwardMode.MIXED)
        _launch(s, mixed)
        _launch(s, _batch([decoding], ForwardMode.DECODE))

        self.assertEqual(list(s.running_reqs), [decoding])

        # The merge moves the mixed step's prefill; its decode row stays put.
        _schedule_without_admission(s)
        with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
            Scheduler.get_next_batch_to_run(
                s, ScheduleBatch(reqs=[], batch_is_full=False), mixed
            )
        self.assertEqual(list(s.prefill_launched_reqs), [a])
        self.assertEqual(list(s.running_reqs), [decoding, new])

        # dLLM keeps its requests in its own queue.
        s = _scheduler()
        s.dllm_config = object()
        move([_req("p")], s.dllm_manager.waiting_queue)
        _launch(s, _batch(list(s.dllm_manager.waiting_queue), ForwardMode.EXTEND))
        self.assertEqual(list(s.prefill_launched_reqs), [])

    def test_ngram_grammar_step_launches_no_finished_row(self):
        # A grammar row under NGRAM processes the previous result early; once it
        # finishes, the loop overlaps again.
        done, kept = _req("done"), _req("kept")
        done.grammar = MagicMock()
        for req in (done, kept):
            req.kv.kv_committed_len = 4
        running = _batch([done, kept], ForwardMode.DECODE)
        running.spec_algorithm = SpeculativeAlgorithm.NGRAM
        running.has_grammar = True
        # No custom logit processor: under NGRAM one would process every result early.
        running.sampling_info.facts = SamplingFacts()
        s = Scheduler.__new__(Scheduler)
        empty_request_lists(s)
        s.running_batch = running
        s.last_batch = None
        move(running.reqs, s.running_reqs)
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_hisparse = False
        s.invariant_checker = _invariant_checker(s)
        s._confidence_budget_prepare = None
        # Event loop
        s.gracefully_exit = False
        s.pause_state = PauseState()
        s.increment_scheduler_iterations = Mock()
        s.ingest_requests = Mock(side_effect=[None, None, None, StopIteration])
        s.is_generation = True
        s.enable_unified_memory = False
        s._apply_war_barrier = Mock()
        s.launch_batch_sample_if_needed = Mock()
        # Scheduling: no admission; every step decodes.
        s.scheduler_stage_metrics = None
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.require_mlp_sync = False
        s.spec_algorithm = SpeculativeAlgorithm.NGRAM
        s.is_mixed_chunk = False
        s._should_defer_prefill = Mock(return_value=False)
        s.get_new_batch_prefill = lambda b: NextBatchPlan(None, b)
        s.update_running_batch = lambda b: b
        s.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda b, **_: b,
            maybe_convert_decode_to_extend=lambda b: b,
        )
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda b, **_: b
        )
        # Launch up to the forward.
        s.metrics_reporter = MagicMock()
        s.forward_ct = 0
        s._sched_idled = False
        s.processed_tokens_counter = 0
        s.scripted_scheduler_hook = None
        s.profiler_manager = MagicMock()
        s.forward_sleep_time = None
        s.enable_overlap = True
        s.sampling_params_pool = SamplingParamsPool(
            num_rows=8, vocab_size=1, device="cpu"
        )
        s.future_map = Mock()
        s.future_map.resolve_seq_lens_cpu.side_effect = _ForwardLaunched
        # Each launch's rows, and whether each has an earlier step unprocessed.
        launched = []

        def run_batch(batch):
            rids = [req.rid for req in batch.reqs]
            try:
                Scheduler.run_batch(s, batch)
            except _ForwardLaunched:
                launched.append((rids, [r.inflight_steps > 1 for r in batch.reqs]))
                return SimpleNamespace()

        def process_batch_result(batch, result):
            _finish(done)
            leaving_retirer().release(done, checkpoint=True)
            s._on_step_processed(batch, result)

        s.run_batch = run_batch
        s.process_batch_result = process_batch_result

        with (
            envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True),
            self.assertRaises(StopIteration),
        ):
            s.event_loop_overlap()

        self.assertEqual(
            launched,
            [
                (["done", "kept"], [False, False]),
                (["kept"], [False]),
                (["kept"], [True]),
            ],
        )

    def test_preemption_leaves_even_when_nothing_is_admitted(self):
        s = _scheduler()
        victim, other = _req("v"), _req("o")
        running_batch = ScheduleBatch(reqs=[victim, other])
        move(running_batch.reqs, s.running_reqs)
        waiting = SimpleNamespace(
            owner_list=None,
            beam_group=None,
            init_next_round_input=Mock(),
            kv=SimpleNamespace(holds_mamba=False),
        )

        class _Adder(PrefillAdder):
            def __init__(self, page_size, tree_cache, allocator, batch, *_, **__):
                self.running_batch = batch
                self.can_run_list = []
                self.preempt_list = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_to_schedule(self, req):
                self.preempt_list.append(self.running_batch.reqs.pop(0))
                return True

            def add_one_req(self, req, **_):
                return AddReqResult.NO_TOKEN

        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = True
        s.is_hybrid_swa = False
        move([waiting], s.waiting_queue)
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = lambda *args, **kwargs: 0
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
            prefill_token_budget=lambda **kwargs: None,
        )
        s.disagg_prefill_bootstrap_queue = None
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Adder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(buffer_pipeline=None)
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 4
        s.enable_lora = False
        s.enable_hicache_storage = False
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.truncation_align_size = None
        s.uocr_runtime = None
        s._set_or_validate_priority = Mock(return_value=True)
        s._abort_on_queued_limit = Mock(return_value=False)
        s._prefetch_kvcache = Mock()

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        self.assertEqual(list(s.waiting_queue), [waiting, victim])
        self.assertEqual(list(s.running_reqs), [other])

    def test_launch_counts_in_flight_steps_and_processing_drops_them(self):
        s = _scheduler()
        a, b = _req("a"), _req("b")
        first = _batch([a, b], ForwardMode.DECODE)
        second = _batch([a], ForwardMode.DECODE)
        s.running_batch = ScheduleBatch(reqs=[a, b])
        move([a, b], s.running_reqs)
        _launch(s, first)
        _launch(s, second)
        self.assertEqual((a.inflight_steps, b.inflight_steps), (2, 1))

        with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
            s.process_batch_result(first, MagicMock())
            s.process_batch_result(second, MagicMock())
            self.assertEqual((a.inflight_steps, b.inflight_steps), (0, 0))
            with self.assertRaisesRegex(RuntimeError, r"launched with \[\]"):
                never_launched = _batch([_req("c")], ForwardMode.DECODE)
                s.process_batch_result(never_launched, MagicMock())


if __name__ == "__main__":
    unittest.main()
