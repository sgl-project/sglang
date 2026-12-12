"""Regression tests for the SWA chunked-req stash gate (#24252)."""

import unittest
from array import array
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

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import complete_mm_embedding_validations
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _make_req(
    *,
    req_pool_idx: int,
    fill_ids: list,
    prefix_len: int,
    fill_len: int,
) -> Req:
    req = Req.__new__(Req)
    req.rid = "test-req"
    req.origin_input_ids = array("q", fill_ids)
    req.output_ids = array("q")
    req.full_untruncated_fill_ids = array("q", fill_ids)
    req.prefix_len = prefix_len
    req.extend_end = fill_len
    req.host_hit_length = 0
    req.kv = ReqKvInfo(req_pool_idx=req_pool_idx)
    req.skip_radix_cache_insert = False
    req.mm_embedding_validation_count = 0
    req.pp_linker_verdict_pending = False
    req.finished_reason = None
    req.last_node = None
    req.lock = None
    req.session = None
    req.return_logprob = False
    req.logprob_start_len = -1
    req.positional_embed_overrides = None
    req.extra_key = None
    req.cache_salt = None
    req.media_prefix_identity = EMPTY_MEDIA_PREFIX
    req.kv.mamba_pool_idx = None
    req.sampling_params = SimpleNamespace(max_new_tokens=128, ignore_eos=False)
    return req


def _make_tree_cache() -> BasePrefixCache:
    # The gate under test lives in the scheduler; the cache is a stub.
    return MagicMock(spec=BasePrefixCache)


def _scheduler_for_get_next_batch(*, tree_cache, chunked_req) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s.scheduler_stage_metrics = None
    s.dllm_config = None
    s.dllm_manager = None
    s.enable_hisparse = False
    s.enable_fpm = False
    # Exercise the unconditional scheduler-loop HiCache event-drain point.
    s.enable_hierarchical_cache = True
    s.enable_hicache_storage = False
    s.enable_unified_cache_external_linker = False
    s.last_batch = None
    s.require_mlp_sync = False
    s.spec_algorithm = MagicMock()
    s.server_args = MagicMock()
    s.running_batch = MagicMock()
    s.running_batch.is_empty.return_value = True
    s.running_batch.batch_size.return_value = 0
    s.running_batch.is_prefill_only = False
    s.running_batch.batch_is_full = False
    s.running_batch.reqs = []
    s.prefill_decode_interval = 0
    s._prefill_decode_interval_remaining = 0
    s.get_new_batch_prefill = MagicMock(
        return_value=NextBatchPlan(batch_to_run=None, running_batch=s.running_batch)
    )
    s.dp_attn_adapter = MagicMock()
    s.dp_attn_adapter.maybe_prepare_mlp_sync_batch = MagicMock(
        side_effect=lambda batch, **_: batch
    )
    s.ngram_embedding_manager = MagicMock()
    s.ngram_embedding_manager.prepare_for_forward = MagicMock(
        side_effect=lambda batch, **_: batch
    )
    s.update_running_batch = MagicMock(side_effect=lambda batch: batch)
    tree_cache.check_hicache_events = MagicMock()
    s.tree_cache = tree_cache
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    if chunked_req is not None:
        move([chunked_req], s.chunked_reqs)
    s._pending_chunked_abort_req = None
    s.running_reqs = KeyedReqList(ListKind.DECODING)
    s.invariant_checker = MagicMock()
    return s


def _scheduler_for_raw_prefill(*, chunked_req, waiting_queue) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    s.grammar_manager = MagicMock()
    s.grammar_manager.has_waiting_grammars.return_value = False
    s.enable_hierarchical_cache = False
    s.enable_unified_cache_external_linker = False
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    move([chunked_req], s.chunked_reqs)
    s.waiting_queue = IndexedReqList(ListKind.WAITING)
    move(waiting_queue, s.waiting_queue)
    s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
    s.disagg_prefill_bootstrap_queue = None
    s.disagg_prefill_transfer_queue = []
    s.truncation_align_size = 1
    s.uocr_runtime = None
    s.hisparse_coordinator = None
    s.invariant_checker = MagicMock()
    s.request_retirer = MagicMock()
    s.sampling_params_pool = MagicMock()
    s._maybe_log_schedule_decision = Mock()
    s.min_free_slots_delayer = None
    s.get_num_allocatable_reqs = MagicMock(return_value=1)
    s.policy = MagicMock()
    s.policy.calc_priority.side_effect = lambda queue, *args, **kwargs: list(queue)
    s.policy.prefill_token_budget.return_value = None
    s.policy._bounded_active = False
    s.processed_tokens_counter = 0
    s.dynamic_chunk_sizer = None
    s.chunked_prefill_size = 8
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(), prefill_aware_swa=False
        )
    )
    s.page_size = 1
    s.tree_cache = MagicMock()
    s.token_to_kv_pool_allocator = MagicMock()
    s.new_token_ratio_tracker = SimpleNamespace(current=0.5)
    s.max_prefill_tokens = 32
    s.is_mixed_chunk = False
    s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = 4
    s.max_running_requests = 4
    s.dllm_config = None
    s.enable_lora = False
    s.req_to_token_pool = SimpleNamespace(mamba_allocator=None)
    s.enable_hicache_storage = False
    s.enable_priority_scheduling = False
    s.model_config = MagicMock()
    s.enable_overlap = False
    s.spec_algorithm = MagicMock()
    s.load_inquirer = MagicMock()
    s.load_inquirer._get_num_pending_tokens.return_value = 0
    return s


class TestStashGatePreservesPrefix(CustomTestCase):
    """The stash gate advances prefix_len iff `fill_len > prefix_len`, i.e. the
    chunk computed new KV; a parked chunk must be left untouched."""

    POOL_IDX = 4
    INITIAL_PREFIX_LEN = 8  # what was really cached last iter
    POST_RESET_FILL_LEN = 32  # length after init_next_round_input rebuilds

    def _build(self, *, fill_len: int):
        enter_scope(self, published_topology())
        cache = _make_tree_cache()
        req = _make_req(
            req_pool_idx=self.POOL_IDX,
            fill_ids=list(range(self.POST_RESET_FILL_LEN)),
            prefix_len=self.INITIAL_PREFIX_LEN,
            fill_len=fill_len,
        )
        s = _scheduler_for_get_next_batch(tree_cache=cache, chunked_req=req)
        return s, req

    def test_parked_chunked_req_keeps_its_prefix(self):
        # A parked chunk has fill_len == prefix_len: no new KV was computed,
        # so the gate must skip stash and leave the prefix intact.
        s, req = self._build(fill_len=self.INITIAL_PREFIX_LEN)

        Scheduler.get_next_batch_to_run(
            s, running_batch=s.running_batch, last_batch=s.last_batch
        )

        self.assertEqual(req.prefix_len, self.INITIAL_PREFIX_LEN)
        s.tree_cache.checkpoint.assert_not_called()

    def test_scheduled_chunked_req_advances_prefix_via_real_stash(self):
        # Symmetric guard against over-gating: when fill_len has advanced past
        # the cached prefix, stash must run and advance prefix_len.
        s, req = self._build(fill_len=self.POST_RESET_FILL_LEN)

        Scheduler.get_next_batch_to_run(
            s, running_batch=s.running_batch, last_batch=s.last_batch
        )

        self.assertEqual(req.prefix_len, self.POST_RESET_FILL_LEN)
        s.tree_cache.checkpoint.assert_called_once_with(
            req, up_to=self.POST_RESET_FILL_LEN
        )


class TestMMEmbeddingValidationGate(CustomTestCase):
    def _make_chunked_req(self):
        req = Mock(owner_list=None, pp_linker_verdict_pending=False)
        req.rid = "chunk-owner"
        req.bidir_prefix_len = -1
        req.input_embeds = None
        req.mm_embedding_validation_count = 1
        req.prefix_len = 0
        req.extend_end = 8

        def advance():
            req.prefix_len = 8
            req.extend_end = 16

        req.init_next_round_input.side_effect = advance
        return req

    def test_pending_validation_parks_owner_before_init_and_admission(self):
        req = self._make_chunked_req()
        queued = [SimpleNamespace(rid=f"queued-{i}", owner_list=None) for i in range(2)]
        scheduler = _scheduler_for_raw_prefill(chunked_req=req, waiting_queue=queued)
        scheduler.enable_priority_preemption = True
        running_batch = SimpleNamespace(
            reqs=[], batch_is_full=True, is_empty=lambda: True
        )
        original_span = (req.prefix_len, req.extend_end)

        with (
            patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=SimpleNamespace(enable_flexkv=False),
            ),
            patch("sglang.srt.managers.scheduler.PrefillAdder") as prefill_adder,
        ):
            for _ in range(3):
                batch, returned_running = Scheduler._get_new_batch_prefill_raw(
                    scheduler, None, running_batch
                )
                self.assertIsNone(batch)
                self.assertIs(returned_running, running_batch)

        self.assertIs(scheduler.chunked_req, req)
        self.assertEqual((req.prefix_len, req.extend_end), original_span)
        self.assertIs(req.owner_list, scheduler.chunked_reqs)
        self.assertEqual(req.mm_embedding_validation_count, 1)
        self.assertEqual(list(scheduler.waiting_queue), queued)
        self.assertFalse(running_batch.batch_is_full)
        req.init_next_round_input.assert_not_called()
        scheduler.get_num_allocatable_reqs.assert_not_called()
        scheduler.policy.calc_priority.assert_not_called()
        prefill_adder.assert_not_called()

    def test_completed_validation_advances_next_chunk_once(self):
        req = self._make_chunked_req()
        scheduler = _scheduler_for_raw_prefill(chunked_req=req, waiting_queue=[])
        running_batch = SimpleNamespace(
            reqs=[], batch_is_full=False, is_empty=lambda: True, return_logprob=False
        )
        adder = MagicMock()
        adder.can_run_list = []
        adder.preempt_list = []
        adder.new_chunked_req = None

        def add_chunked_req(owner):
            adder.can_run_list.append(owner)
            return owner

        adder.add_chunked_req.side_effect = add_chunked_req
        new_batch = MagicMock(return_logprob=False, input_embeds=None)

        complete_mm_embedding_validations([req], torch.tensor([[1, 0, 0, 0]]))
        with (
            patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=SimpleNamespace(enable_flexkv=False),
            ),
            patch("sglang.srt.managers.scheduler.PrefillAdder", return_value=adder),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(prefill_max_requests=4),
            ),
            patch(
                "sglang.srt.managers.scheduler.ScheduleBatch.init_new",
                return_value=new_batch,
            ),
            patch("sglang.srt.managers.scheduler.PrefillStats.from_adder"),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            batch, _ = Scheduler._get_new_batch_prefill_raw(
                scheduler, None, running_batch
            )

            req.mm_embedding_validation_count = 1
            parked_batch, _ = Scheduler._get_new_batch_prefill_raw(
                scheduler, None, running_batch
            )

        self.assertIs(batch, new_batch)
        self.assertIsNone(parked_batch)
        self.assertIs(scheduler.chunked_req, req)
        self.assertEqual((req.prefix_len, req.extend_end), (8, 16))
        self.assertIs(req.owner_list, scheduler.chunked_reqs)
        req.init_next_round_input.assert_called_once_with()
        adder.add_chunked_req.assert_called_once_with(req)


if __name__ == "__main__":
    unittest.main()
