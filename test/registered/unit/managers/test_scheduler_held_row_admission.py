"""Prefill admission groups requests by input format and multi-item scoring mode."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False
    session = None

    def __init__(
        self,
        holds_row,
        rid=None,
        input_len=0,
        prefix_len=0,
        input_embeds=None,
        bidir_prefix_len=-1,
    ):
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = prefix_len
        self.prefix_len = prefix_len
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None
        self.input_embeds = input_embeds
        self.bidir_prefix_len = bidir_prefix_len

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.can_run_list = []
        self.counted_reqs = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.remaining_mm_patches = None
        self.rem_chunk_tokens = 0
        self.chunked_req_waits = False
        self._chunked_hold = None

    def add_chunked_req(
        self, req, chunk_tokens, truncation_align_size=None, *, expandable=False
    ):
        self._admit(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size, *, match):
        match.keep()
        self._admit(req)
        return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, running, final_chunk, waiting, adder_class=_Adder):
        s = Scheduler.__new__(Scheduler)
        s.device = "cpu"
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.schedule_planner.plan_chunked_req.return_value = (8192, None)
        s.schedule_planner.needs_consensus_clock = False
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s._create_prefill_adder = lambda **kwargs: adder_class()
        s.page_size = 1
        s.tree_cache = RadixCache.create_simulated()
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.tree_cache.token_to_kv_pool_allocator = s.token_to_kv_pool_allocator
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def test_prefill_keeps_input_embeds_separate_from_token_ids(self):
        for first_embeds, bidir_len, resumed in (
            (True, 2, False),
            (False, 2, False),
            (True, -1, False),
            (False, -1, True),
        ):
            with self.subTest(
                first_embeds=first_embeds, bidir_len=bidir_len, resumed=resumed
            ):

                def request(rid, embeds):
                    return _Req(
                        holds_row=resumed and rid == "first",
                        rid=rid,
                        input_len=2 if embeds else 3,
                        input_embeds=[[0.1, 0.2]] * 2 if embeds else None,
                        bidir_prefix_len=-1 if embeds else bidir_len,
                    )

                first = request("first", first_embeds)
                second = request("second", not first_embeds)
                third = request("third", first_embeds)
                self._assert_separate_batches(first, second, third, resumed=resumed)

    def test_mis_delimiters_required_on_all_or_no_prefill_rows(self):
        for first_mis in (True, False):
            with self.subTest(first_mis=first_mis):
                first = _Req(holds_row=False, rid="first", input_len=4)
                second = _Req(holds_row=False, rid="second", input_len=4)
                third = _Req(holds_row=False, rid="third", input_len=4)
                first.multi_item_delimiter_indices = [1, 3] if first_mis else None
                second.multi_item_delimiter_indices = None if first_mis else [1, 3]
                third.multi_item_delimiter_indices = first.multi_item_delimiter_indices
                self._assert_separate_batches(first, second, third, enable_mis=True)

    def _assert_separate_batches(
        self, first, second, third, *, enable_mis=False, resumed=False
    ):
        s = self._scheduler(
            running=[],
            final_chunk=first,
            waiting=[second, third],
        )
        if not resumed:
            move(items=[first], dst=s.waiting_queue, at=0)

        def capture(can_run_list, *_args, **_kwargs):
            raise _BatchBuilt([r.rid for r in can_run_list])

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS, enable_mis=enable_mis
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )
        self.assertEqual(built.exception.args[0], ["first", "third"])
        self.assertEqual(list(s.waiting_queue), [second])

    def _build_prefix_reopen_scheduler(self, *, chunked_prefill_size: int = 8192):
        shared_prefix = list(range(100, 700))
        allocator = TokenToKVPoolAllocator(
            size=2450,
            dtype=torch.int64,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        req_pool = ReqToTokenPool(
            size=16,
            row_width=1024,
            device="cpu",
            enable_memory_saver=False,
        )
        cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
            )
        )

        def make_req(rid, input_ids, *, max_new_tokens=80, output_len=0):
            req = Req(
                rid=rid,
                origin_input_text="",
                origin_input_ids=array("q", input_ids),
                sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
            )
            req.output_ids = array("q", [0] * output_len)
            req.refresh_fill_ids()
            return req

        def alloc_running(req, total_len):
            slot = req_pool.alloc([req])[0]
            kv_indices = allocator.alloc(total_len)
            assert kv_indices is not None
            req_pool.write((slot, slice(0, total_len)), kv_indices)
            req.kv = ReqKvInfo(req_pool_idx=slot, kv_allocated_len=total_len)

        leader = make_req(
            "leader",
            [*shared_prefix, *range(9000, 9010)],
            max_new_tokens=300,
            output_len=250,
        )
        alloc_running(leader, 860)
        leader.extend_end = 610
        leader.last_node = cache.root_node_handle()

        running = [leader]
        for idx, (prompt_len, out_len) in enumerate(
            ((100, 260), (100, 200), (100, 140), (100, 80))
        ):
            base = 20_000 + idx * 500
            bg = make_req(
                f"bg{idx}",
                list(range(base, base + prompt_len)),
                max_new_tokens=300,
                output_len=out_len,
            )
            alloc_running(bg, prompt_len + out_len)
            bg.last_node = cache.root_node_handle()
            running.append(bg)

        sib1 = make_req("sib1", [*shared_prefix, *range(30_000, 30_010)])
        sib2 = make_req("sib2", [*shared_prefix, *range(31_000, 31_010)])
        unrelated = make_req("unrelated", list(range(50_000, 50_020)))

        dummy_chunk = _Req(holds_row=False, rid="dummy_chunk")
        s = self._scheduler(
            running=running,
            final_chunk=dummy_chunk,
            waiting=[sib1, sib2, unrelated],
        )
        del s._create_prefill_adder
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.tree_cache = cache
        s.token_to_kv_pool_allocator = allocator
        s.req_to_token_pool = req_pool
        s.max_running_requests = 16
        s.chunked_prefill_size = chunked_prefill_size
        s.decode_token_estimator = DecodeTokenEstimator.fixed(1.0)
        s._ack_waiting_health_checks = Mock()
        s._maybe_log_schedule_decision = Mock()
        running_batch = ScheduleBatch(reqs=running, batch_is_full=True)
        return s, cache, leader, [sib1, sib2, unrelated], running_batch

    def test_batch_is_full_reopens_after_prefix_publish_for_matched_siblings_only(self):
        """A full running batch stays closed until a checkpoint publishes a new
        prefix, then admits matched siblings under DecodeProjection without
        admitting unmatched requests or spinning afterwards."""
        s, cache, leader, (sib1, sib2, unrelated), running_batch = (
            self._build_prefix_reopen_scheduler()
        )
        built_rids: list[list[str]] = []

        def fake_build_prefill_batch(*, adder, running_batch, batch_chunked_req):
            built_rids.append([r.rid for r in adder.can_run_list])
            return ScheduleBatch(reqs=list(adder.can_run_list))

        s._build_prefill_batch = fake_build_prefill_batch
        s._mix_prefill_with_running = lambda *, new_batch, running_batch: running_batch

        with (
            get_context().override_server_args(pp_max_micro_batch_size=16),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            # Before leader checkpoints, latch stays closed without scanning.
            batch, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNone(batch)
            self.assertTrue(running_batch.batch_is_full)
            self.assertEqual(s.schedule_planner.poll_storage_prefetches.call_count, 0)

            # Leader checkpoints shared prefix; reopen admits both siblings and stops at unrelated.
            checkpoint_kv_cache(leader, cache)
            batch, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNotNone(batch)
            self.assertEqual(built_rids, [["sib1", "sib2"]])
            self.assertEqual(list(s.waiting_queue), [unrelated])
            self.assertTrue(running_batch.batch_is_full)

            # Without another publish, the latch stays closed (no spin on unrelated).
            polls_after_reopen = s.schedule_planner.poll_storage_prefetches.call_count
            batch, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNone(batch)
            self.assertEqual(
                s.schedule_planner.poll_storage_prefetches.call_count,
                polls_after_reopen,
            )

    def test_prefix_reopen_continues_next_step_after_chunk_quota_stop(self):
        """When a prefix-reopen pass admits siblings until the per-step chunk
        quota is spent, the next step continues draining remaining siblings."""
        s, cache, leader, (sib1, sib2, unrelated), running_batch = (
            self._build_prefix_reopen_scheduler(chunked_prefill_size=12)
        )
        built_rids: list[list[str]] = []

        def fake_build_prefill_batch(*, adder, running_batch, batch_chunked_req):
            built_rids.append([r.rid for r in adder.can_run_list])
            return ScheduleBatch(reqs=list(adder.can_run_list))

        s._build_prefill_batch = fake_build_prefill_batch
        s._mix_prefill_with_running = lambda *, new_batch, running_batch: running_batch

        with (
            get_context().override_server_args(pp_max_micro_batch_size=16),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            checkpoint_kv_cache(leader, cache)
            batch1, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNotNone(batch1)
            self.assertEqual(built_rids, [["sib1"]])
            self.assertEqual(list(s.waiting_queue), [sib2, unrelated])

            # Next step drains sib2 without waiting for another publish, then stops at unrelated.
            batch2, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNotNone(batch2)
            self.assertEqual(built_rids, [["sib1"], ["sib2"]])
            self.assertEqual(list(s.waiting_queue), [unrelated])
            self.assertTrue(running_batch.batch_is_full)

            # Subsequent step does not spin on unrelated.
            polls = s.schedule_planner.poll_storage_prefetches.call_count
            batch3, running_batch = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None,
                running_batch=running_batch,
            )
            self.assertIsNone(batch3)
            self.assertEqual(
                s.schedule_planner.poll_storage_prefetches.call_count, polls
            )


if __name__ == "__main__":
    unittest.main()
