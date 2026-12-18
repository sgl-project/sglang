import json
import threading
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.decode import (  # noqa: E402
    DecodePreallocQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.lora.lora_manager import LoRAManager  # noqa: E402
from sglang.srt.managers.req import Req, ReqKvInfo  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.srt.runtime_context import get_context, publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.separate_buffer_allocator_double import (
    bind_separate_buffer_capacity,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestOptimisticPrefillCacheOwnership(unittest.TestCase):
    def _new_unpublished_swa_state(self):
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.is_mamba_enabled = False
        cache.request_mamba_only = False
        cache.tree_core = SimpleNamespace(is_eagle=False)
        cache.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(16, dtype=torch.int64).reshape(2, 8)
        )
        component = MagicMock()
        component.prepare_for_caching_req.return_value = None
        cache._components_tuple = (component,)
        cache.insert = MagicMock()
        req = FakeReq(
            rid="req",
            get_fill_ids=lambda: [1, 2, 3, 4],
            kv=SimpleNamespace(
                req_pool_idx=1,
                cache_protected_len=2,
            ),
            prefix_len=2,
            priority=3,
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            kv_rotation_base=None,
            last_node=object(),
            swa_branching_seqlen=None,
        )
        return cache, component, req

    def _pop_bootstrapping_swa_branch(
        self, write_policy, *, queue_cls=PrefillBootstrapQueue, is_retracted=False
    ):
        queue = queue_cls.__new__(queue_cls)
        queue.scheduler_stage_metrics = None
        queue.pp_size = 1
        queue.room_waiters = IndexedReqList(ListKind.PD_ROOM_WAITERS)
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = SimpleNamespace(write_policy=write_policy)
        queue.scheduler = SimpleNamespace(
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            tree_cache=cache,
            processed_tokens_counter=0,
        )
        queue.ensure_metadata_buffer = MagicMock(return_value=True)
        req = FakeReq(
            rid="req",
            disagg_kv_sender=object(),
            prefill_attempt_count=0,
            is_retracted=is_retracted,
            swa_branching_seqlen=4,
            kv=SimpleNamespace(cache_protected_len=2),
            time_stats=MagicMock(),
        )
        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        move([req], queue.queue)

        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                return_value=[KVPoll.Bootstrapping],
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=SimpleNamespace(optimistic_prefill_attempts=2),
            ),
        ):
            result = queue.move_bootstrapped(IndexedReqList(ListKind.WAITING))

        return queue, req, result

    def test_write_through_pending_swa_branch_waits_for_bootstrap(self):
        queue, req, result = self._pop_bootstrapping_swa_branch("write_through")

        self.assertEqual(result, [])
        self.assertEqual(list(queue.queue), [req])
        self.assertEqual(req.prefill_attempt_count, 0)
        queue.ensure_metadata_buffer.assert_not_called()

    def test_subclass_eligibility_admits_prefill_but_never_a_paused_request(self):
        """`can_prefill_before_bootstrap` is the override point; the pause check
        stays outside it, so a permissive subclass cannot resume a retracted req."""

        class _Eager(PrefillBootstrapQueue):
            def can_prefill_before_bootstrap(self, req):
                return True

        queue, req, result = self._pop_bootstrapping_swa_branch(
            "write_through", queue_cls=_Eager
        )
        self.assertEqual(result, [req])
        self.assertEqual(req.prefill_attempt_count, 1)

        queue, req, result = self._pop_bootstrapping_swa_branch(
            "write_through", queue_cls=_Eager, is_retracted=True
        )
        self.assertEqual(result, [])
        self.assertEqual(list(queue.queue), [req])
        queue.ensure_metadata_buffer.assert_not_called()

    def test_unpublished_advance_preserves_swa_frontier_and_ownership(self):
        cache, component, req = self._new_unpublished_swa_state()
        last_node = req.last_node

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.advance_unpublished_req(req)

        self.assertEqual(req.kv.cache_protected_len, 2)
        self.assertIs(req.last_node, last_node)
        prepare_params = component.prepare_for_caching_req.call_args.kwargs[
            "insert_params"
        ]
        self.assertEqual(prepare_params.prev_prefix_len, 2)
        component.free_out_of_window_slots.assert_called_once_with(
            req, 3, prepare_params
        )
        component.cleanup_after_caching_req.assert_called_once_with(
            req, is_finished=False, insert_params=prepare_params
        )
        cache.insert.assert_not_called()

    def test_bootstrap_failure_after_swa_eviction_releases_once(self):
        cache, component, req = self._new_unpublished_swa_state()
        req.bootstrap_room = 7
        req.disagg_kv_sender = MagicMock()
        req.time_stats = SimpleNamespace(trace_ctx=MagicMock())
        req.return_logprob = False
        req.pending_bootstrap = True
        req.metadata_buffer_index = -1
        req.cache_request_handle = object()
        req.session = None
        req.get_mm_token_counts = MagicMock()
        req.release_mm_inputs_on_abort = MagicMock()
        req.kv.holds_kv = True
        req.kv.holds_mamba = False
        req.kv.retraction_backup = None
        cache.finish = MagicMock()
        scheduler = SimpleNamespace(
            tree_cache=cache,
            request_retirer=release_only_retirer(cache),
            ps=SimpleNamespace(tp_rank=0),
            req_to_metadata_buffer_idx_allocator=MagicMock(),
            output_streamer=MagicMock(),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            enable_hicache_storage=False,
        )
        scheduler.release_prefill_sender = partial(
            SchedulerDisaggregationPrefillMixin.release_prefill_sender, scheduler
        )
        scheduler._wait_sends_drained = partial(
            SchedulerDisaggregationPrefillMixin._wait_sends_drained, scheduler
        )

        with (
            envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ) as release_kv_cache,
            patch(
                "sglang.srt.disaggregation.prefill.prepare_abort",
                side_effect=lambda req, *a, **kw: setattr(
                    req, "finished_reason", FINISH_ABORT()
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
        ):
            cache.advance_unpublished_req(req)
            SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(scheduler, req)

        component.free_out_of_window_slots.assert_called_once()
        cache.insert.assert_not_called()
        release_kv_cache.assert_called_once_with(req, cache, checkpoint=False)
        cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
        self.assertFalse(req.pending_bootstrap)


class TestDecodePreallocQueuePriority(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_decode_req(self, rid: str, priority: int, *, failed: bool = False):
        req = FakeReq(
            rid=rid,
            priority=priority,
            origin_input_ids=[1, 2, 3],
            output_ids=[],
            finished_reason=FINISH_ABORT("failed") if failed else None,
            return_logprob=False,
            sampling_params=SimpleNamespace(max_new_tokens=8),
            kv=ReqKvInfo(req_pool_idx=int(priority) % 8, cache_protected_len=0),
            time_stats=MagicMock(),
        )
        return SimpleNamespace(
            req=req,
            waiting_for_input=True,
            kv_receiver=MagicMock(),
            metadata_buffer_index=-1,
            is_rebootstrap=False,
            host_staged=False,
        )

    def _new_queue(self, decode_reqs, *, low_priority_values_first: bool = False):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.queue = decode_queue(ListKind.PD_PREALLOC, decode_reqs)
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 0
        queue.draft_kv_ring = None
        # `move_preallocated` credits this counter; `__new__` skips the __init__
        # that seeds it.
        queue._num_published_destinations = 0
        queue._resolve_pending_reqs = MagicMock()
        queue._update_handshake_waiters = MagicMock()
        queue._allocatable_tokens = MagicMock(return_value=1000)

        def pre_alloc_mock(req, prefix_indices=None, prefix_len=0, total_prefix_len=0):
            return torch.arange(
                len(req.origin_input_ids) - prefix_len, dtype=torch.int64
            )

        queue._pre_alloc = MagicMock(side_effect=pre_alloc_mock)

        queue.req_to_token_pool = MagicMock()
        queue.req_to_token_pool.available_size.return_value = 100
        # Non-hybrid pools have no mamba allocator; MagicMock would otherwise
        # auto-create one and break the `available_size() <= 0` comparison in
        # move_preallocated.
        queue.req_to_token_pool.mamba_allocator = None
        queue.req_to_token_pool.holds_state_slots = False
        queue.req_to_token_pool.req_to_token = torch.arange(
            8 * 16, dtype=torch.int64
        ).reshape(8, 16)

        queue.req_to_metadata_buffer_idx_allocator = MagicMock()
        queue.req_to_metadata_buffer_idx_allocator.available_size.return_value = 100
        queue.req_to_metadata_buffer_idx_allocator.alloc.side_effect = iter(range(100))

        queue.token_to_kv_pool_allocator = MagicMock()

        queue.token_to_kv_pool_allocator.sub_pool_roles.return_value = (
            "full",
            (),
            None,
        )
        bind_separate_buffer_capacity(queue.token_to_kv_pool_allocator)
        queue.token_to_kv_pool_allocator.page_size = 1
        queue.token_to_kv_pool_allocator.available_size.return_value = 1000
        queue.token_to_kv_pool = MagicMock()
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING), enable_staging=False
        )
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
            enable_deferred_decode_kv_release=True,
            clear_deferred_abort_state=MagicMock(),
        )
        queue.tree_cache = MagicMock()

        scheduler = MagicMock()
        scheduler.enable_priority_scheduling = True
        scheduler.schedule_low_priority_values_first = low_priority_values_first
        scheduler.running_batch.reqs = []
        scheduler.server_args.disaggregation_decode_enable_radix_cache = False
        scheduler.enable_hisparse = False
        scheduler.enable_lora = False
        scheduler.waiting_queue = []
        scheduler.last_batch = None
        scheduler.output_streamer = MagicMock()
        queue.scheduler = scheduler
        queue.request_retirer = leaving_retirer()
        return queue

    def test_hisparse_prealloc_reserves_scratch_for_pending_transfers(self):
        """Pending PD requests consume a full buffer and scratch, not just a buffer."""
        for available, pending, admitted in (
            (4160, 0, 0),
            (8320, 1, 0),
            (10368, 1, 1),
            (10368, 0, 2),
        ):
            with self.subTest(available=available, pending=pending):
                reqs = [self._new_decode_req(f"hisparse-{i}", i) for i in range(3)]
                queue = self._new_queue(reqs)
                queue.scheduler.enable_priority_scheduling = False
                queue.scheduler.enable_hisparse = True
                queue.scheduler.enable_decode_hicache = False
                queue.scheduler.hisparse_coordinator = SimpleNamespace(
                    padded_buffer_size=4160,
                    spec_swap=SimpleNamespace(scratch_capacity=1024),
                )
                queue.token_to_kv_pool_allocator.logical_attn_allocator = (
                    SimpleNamespace(available_size=lambda: 32768)
                )
                queue.token_to_kv_pool_allocator.hisparse_attn_allocator = (
                    SimpleNamespace(available_size=lambda: available)
                )
                queue.token_to_kv_pool_allocator.page_size = 64
                queue.token_to_kv_pool.page_size = 64
                queue.draft_token_to_kv_pool = None
                queue.transfer_queue.queue = decode_queue(
                    ListKind.PD_RECEIVING,
                    [
                        SimpleNamespace(req=FakeReq(), host_staged=False)
                        for _ in range(pending)
                    ],
                )
                queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
                queue._uses_swa_reservation = MagicMock(return_value=False)
                queue._send_kv_metadata = MagicMock()

                preallocated, failed = queue.move_preallocated(
                    queue.transfer_queue.queue
                )

                self.assertEqual(failed, [])
                self.assertEqual(preallocated, reqs[:admitted])
                self.assertEqual(list(queue.queue.items()), reqs[admitted:])

    def test_prealloc_lora_slots_cover_inflight_microbatches_and_queues(self):
        """In-flight requests retain their adapter slots."""
        running, finished, transferring, waiting = [
            self._new_decode_req(rid, 0)
            for rid in ("running", "finished", "transferring", "waiting")
        ]
        reqs = [
            self._new_decode_req("new", 3),
            self._new_decode_req("blocked", 2),
            self._new_decode_req("same-adapter", 1),
        ]
        for entry in [running, finished, transferring, waiting, *reqs]:
            entry.req.lora_id = entry.req.rid
            entry.req.finished = MagicMock(return_value=entry is finished)
        reqs[2].req.lora_id = "running"

        queue = self._new_queue(reqs)
        queue.pp_size = 2
        queue.transfer_queue.queue = decode_queue(ListKind.PD_RECEIVING, [transferring])
        scheduler = queue.scheduler
        scheduler.running_batch.reqs = [finished.req]
        scheduler.running_mbs = [
            scheduler.running_batch,
            SimpleNamespace(reqs=[running.req]),
        ]
        scheduler.waiting_queue = [waiting.req]
        scheduler.enable_decode_hicache = False
        scheduler.enable_lora = True
        scheduler.enable_lora_overlap_loading = False
        scheduler.lora_drainer = None
        scheduler.can_schedule_lora_req = Scheduler.can_schedule_lora_req.__get__(
            scheduler
        )
        manager = LoRAManager.__new__(LoRAManager)
        manager.max_device_loras = 5
        manager.num_pinned_loras = 0
        scheduler.tp_worker.model_runner.lora_manager = manager

        preallocated, failed = queue.move_preallocated(
            queue.transfer_queue.queue,
            pp_good_rids=[entry.req.rid for entry in reqs],
            pp_bad_rids=[],
        )

        self.assertEqual(preallocated, [reqs[0], reqs[2]])
        self.assertEqual(failed, [])
        self.assertEqual(list(queue.queue.items()), [reqs[1]])
        self.assertEqual(
            [call.args[0] for call in queue._pre_alloc.call_args_list],
            [reqs[0].req, reqs[2].req],
        )

    def test_prealloc_budget_scales_with_capacity_and_allows_oversized_head(self):
        # Three tokens per request. At 1.0 only the allocator decides whether
        # they fit, even if shared prefixes take logical usage over 100%.
        for capacity, ratio, tokens, admitted in (
            (12, 0.5, 0, 2),
            (11, 0.5, 0, 1),
            (18, 0.5, 0, 3),
            (12, 0.001, 0, 1),
            (6, 1.0, 0, 3),
            (12, 1.0, 2, 1),
        ):
            with self.subTest(capacity=capacity, ratio=ratio, tokens=tokens):
                reqs = [self._new_decode_req(str(i), 1) for i in range(3)]
                queue = self._new_queue(reqs)
                queue.scheduler.max_total_num_tokens = capacity
                with get_context().override_server_args(
                    disaggregation_decode_prealloc_ratio=ratio,
                    disaggregation_decode_prealloc_token_budget=tokens,
                ):
                    ready, failed = queue.move_preallocated(queue.transfer_queue.queue)
                self.assertEqual(ready, reqs[:admitted])
                self.assertEqual(failed, [])
                self.assertEqual(list(queue.queue.items()), reqs[admitted:])

    def test_prealloc_ratio_floors_at_decimal_token_boundary(self):
        # Binary floating point puts 100 * 0.29 just below 29. A genuinely
        # smaller ratio must still round down and leave the second request queued.
        for ratio, admitted in ((0.29, 2), (0.289999, 1)):
            with self.subTest(ratio=ratio):
                reqs = [self._new_decode_req(str(i), 1) for i in range(2)]
                reqs[0].req.origin_input_ids = [1] * 14
                reqs[1].req.origin_input_ids = [2] * 15
                queue = self._new_queue(reqs)
                queue.scheduler.max_total_num_tokens = 100
                with get_context().override_server_args(
                    disaggregation_decode_prealloc_ratio=ratio
                ):
                    ready, failed = queue.move_preallocated(queue.transfer_queue.queue)
                self.assertEqual(ready, reqs[:admitted])
                self.assertEqual(failed, [])
                self.assertEqual(list(queue.queue.items()), reqs[admitted:])

    def test_prealloc_budget_excludes_host_and_reuses_released_capacity(self):
        host, device, first, second = [
            self._new_decode_req(str(i), 1) for i in range(4)
        ]
        queue = self._new_queue([first, second])
        queue.scheduler.enable_decode_hicache = False
        host.host_staged = True
        host.req.extend_end = device.req.extend_end = first.req.extend_end = 3
        receiving = queue.transfer_queue.queue
        move([host, device], receiving)
        with get_context().override_server_args(
            disaggregation_decode_prealloc_token_budget=6
        ):
            self.assertEqual(queue.move_preallocated(receiving), ([first], []))
            self.assertEqual(queue.move_preallocated(receiving), ([], []))
            queue.request_retirer.release(device.req)
            self.assertEqual(queue.move_preallocated(receiving), ([second], []))

    def test_oversized_head_still_reserves_generation_capacity(self):
        entry = self._new_decode_req("req", 1)
        queue = self._new_queue([entry])
        queue.num_reserved_decode_tokens = 10
        allocator = queue.token_to_kv_pool_allocator
        receiving = queue.transfer_queue.queue
        with get_context().override_server_args(
            disaggregation_decode_prealloc_token_budget=2
        ):
            allocator.available_size.return_value = 12
            self.assertEqual(queue.move_preallocated(receiving), ([], []))
            allocator.available_size.return_value = 13
            self.assertEqual(queue.move_preallocated(receiving), ([entry], []))

    def test_prealloc_queue_schedules_higher_priority_values_first_by_default(self):
        reqs = [
            self._new_decode_req("low", 1),
            self._new_decode_req("high", 10),
            self._new_decode_req("mid", 5),
        ]
        queue = self._new_queue(reqs)

        with patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)

        self.assertEqual(
            [decode_req.req.rid for decode_req in preallocated],
            [
                "high",
                "mid",
                "low",
            ],
        )
        self.assertEqual(failed, [])

    def test_failed_request_indices_stay_valid_after_priority_sort(self):
        failed_low = self._new_decode_req("failed-low", 1, failed=True)
        failed_low.req.bootstrap_room = 7
        healthy_high = self._new_decode_req("healthy-high", 10)
        queue = self._new_queue([failed_low, healthy_high])

        with patch("sglang.srt.disaggregation.decode.CLIP_MAX_NEW_TOKEN", 4096):
            preallocated, failed = queue.move_preallocated(queue.transfer_queue.queue)

        self.assertEqual(
            [decode_req.req.rid for decode_req in preallocated], ["healthy-high"]
        )
        self.assertEqual([decode_req.req.rid for decode_req in failed], ["failed-low"])
        self.assertEqual(list(queue.queue.items()), [])
        queue.scheduler.output_streamer.stream_output.assert_called_once_with(
            [failed_low.req], failed_low.req.return_logprob
        )
        queue.kv_manager.clear_deferred_abort_state.assert_called_once_with(7)

    def test_admission_without_radix_cache_charges_the_alloc_hook(self):
        """Bug regression: with the decode radix cache disabled, admission
        charged the raw fill length while ``_pre_alloc`` allocates the
        page-rounded ``_required_alloc_tokens``. On a paged pool a request
        could pass admission and then fail allocation; the radix-cache path
        already charged the rounded amount. Admission must charge what the
        pool will allocate, so the mocked charge decides whether the request
        fits."""
        for charge, fits in ((50, True), (200, False)):
            with self.subTest(charge=charge):
                decode_req = self._new_decode_req("req", 1)
                queue = self._new_queue([decode_req])
                queue.token_to_kv_pool_allocator.available_size.return_value = 100
                queue._required_alloc_tokens = MagicMock(return_value=charge)

                preallocated, failed = queue.move_preallocated(
                    queue.transfer_queue.queue
                )

                queue._required_alloc_tokens.assert_called_once_with(
                    fill_len=3, prefix_len=0
                )
                self.assertEqual(preallocated, [decode_req] if fits else [])
                self.assertEqual(
                    list(queue.queue.items()), [] if fits else [decode_req]
                )
                self.assertEqual(failed, [])


class TestDecodePreallocQueueRebootstrapPayload(unittest.TestCase):
    """The decode scheduler builds the rebootstrap ``/generate`` payload; the
    dispatch itself now lives on the kv manager (see
    ``TestCommonKVManagerPrefillRecompute``)."""

    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _sampling_params(self):
        return SimpleNamespace(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            ignore_eos=False,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
            watermark=None,
        )

    def _new_req(self):
        return SimpleNamespace(
            rid="rid-0",
            origin_input_ids=np.array([1, 2], dtype=np.int32),
            output_ids=[np.int32(3), np.int32(4)],
            sampling_params=self._sampling_params(),
            bootstrap_host="127.0.0.1",
            bootstrap_port=30000,
            bootstrap_room=7,
            priority=10,
            extra_key=None,
            cache_salt=None,
            routing_key=None,
            disagg_prefill_dp_rank=None,
        )

    def test_build_rebootstrap_payload_converts_numpy_ids_to_json_lists(self):
        req = self._new_req()

        # build_rebootstrap_payload lives on Req; exercise it unbound with a
        # namespace that carries the attributes it reads.
        payload = Req.build_rebootstrap_payload(req)

        # origin_input_ids + output_ids[:-1], coerced to plain python ints.
        self.assertEqual(payload["input_ids"], [1, 2, 3])
        self.assertTrue(all(type(x) is int for x in payload["input_ids"]))
        self.assertEqual(payload["sampling_params"]["max_new_tokens"], 1)
        self.assertEqual(payload["bootstrap_room"], 7)
        self.assertIsNone(payload["cache_salt"])
        # The prefill /generate URL is derived from bootstrap info on the decode
        # side, not sent in the payload.
        self.assertNotIn("pd_rebootstrap_prefill_url", payload)
        # Must be JSON-serializable (numpy scalars would raise here).
        json.dumps(payload)

    def test_rebootstrap_lengths_match_prefill_input(self):
        """The decode KV preallocation and admission length must equal the
        token count the prefill recomputes, with or without emitted output."""
        for output_ids in ([], [np.int32(3)], [np.int32(3), np.int32(4)]):
            with self.subTest(num_output_ids=len(output_ids)):
                req = self._new_req()
                req.output_ids = list(output_ids)

                prefill_len = len(Req.build_rebootstrap_payload(req)["input_ids"])

                self.assertEqual(pre_alloc_fill_len(req), prefill_len)
                self.assertEqual(req.output_ids, output_ids)


class TestCommonKVManagerPrefillRecompute(unittest.TestCase):
    """The kv manager owns the shared executor + HTTP session and routes any
    rebootstrap ``/generate`` failure through ``kv_receiver.abort()`` ->
    ``KVPoll.Failed`` so the scheduler's normal transfer-failure streaming runs.
    """

    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _new_manager(self):
        from sglang.srt.disaggregation.common.conn import CommonKVManager

        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr._prefill_recompute_executor = None
        mgr._prefill_recompute_executor_lock = threading.Lock()
        mgr._prefill_recompute_sessions = threading.local()
        mgr.waiting_timeout = 300
        mgr.failure_records = {}
        mgr.failure_lock = threading.Lock()
        mgr.request_status = {}
        # Only the attn-tp/attn-cp group leader on the first PP stage issues the
        # single rebootstrap /generate; default the mock manager to that leader.
        mgr.attn_tp_rank = 0
        mgr.attn_cp_rank = 0
        mgr.pp_rank = 0
        # Decode-side prefill info cache; the rebootstrap /generate URL is derived
        # from here (bootstrap_addr host + self-registered prefill_http_port)
        # instead of a router-injected pd_rebootstrap_prefill_url.
        mgr.prefill_info_table = {}
        return mgr

    def _register_prefill_info(self, mgr, bootstrap_addr, http_port):
        from sglang.srt.disaggregation.common.conn import PrefillServerInfo

        mgr.prefill_info_table[bootstrap_addr] = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=1,
            kv_cache_dtype=None,
            follow_bootstrap_room=True,
            prefill_http_port=http_port,
        )

    def _payload(self):
        return {
            "input_ids": [1, 2, 3, 4],
            "rid": "rid-0",
        }

    def test_run_splits_connect_and_read_timeout(self):
        from sglang.srt.disaggregation.common.conn import (
            REBOOTSTRAP_CONNECT_TIMEOUT_S,
        )

        mgr = self._new_manager()
        session = MagicMock()
        session.post.return_value = SimpleNamespace(status_code=200, text="")
        mgr._prefill_recompute_sessions.session = session
        receiver = MagicMock(bootstrap_room=7)

        mgr._run_prefill_recompute(receiver, "http://prefill", self._payload())

        kwargs = session.post.call_args.kwargs
        self.assertEqual(
            kwargs["timeout"],
            (REBOOTSTRAP_CONNECT_TIMEOUT_S, mgr.waiting_timeout),
        )
        self.assertLess(REBOOTSTRAP_CONNECT_TIMEOUT_S, mgr.waiting_timeout)
        # The one-shot JSON body is deliberate; no streaming workaround.
        self.assertEqual(kwargs["json"], self._payload())
        self.assertNotIn("data", kwargs)

    def test_run_connect_budget_never_exceeds_waiting_timeout(self):
        from sglang.srt.disaggregation.common.conn import (
            REBOOTSTRAP_CONNECT_TIMEOUT_S,
        )

        mgr = self._new_manager()
        mgr.waiting_timeout = 3
        self.assertLess(mgr.waiting_timeout, REBOOTSTRAP_CONNECT_TIMEOUT_S)
        session = MagicMock()
        session.post.return_value = SimpleNamespace(status_code=200, text="")
        mgr._prefill_recompute_sessions.session = session
        receiver = MagicMock(bootstrap_room=7)

        mgr._run_prefill_recompute(receiver, "http://prefill", self._payload())

        self.assertEqual(
            session.post.call_args.kwargs["timeout"],
            (mgr.waiting_timeout, mgr.waiting_timeout),
        )


class TestDecodePrebuilt(unittest.TestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", disable_overlap_schedule=True),
            role="tokenizer",
        )

    def _new_scheduler(self) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.grammar_manager = MagicMock()
        scheduler.grammar_manager.has_waiting_grammars.return_value = False
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.sampling_params_pool = MagicMock()
        scheduler.enable_priority_scheduling = False
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.batch_size.return_value = 0
        scheduler.req_to_token_pool = MagicMock(size=1, resident_row_lifecycle=None)
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.tree_cache = MagicMock()
        scheduler.model_config = MagicMock()
        scheduler.spec_algorithm = MagicMock()
        scheduler.draft_worker = None
        scheduler.max_running_requests = 1
        scheduler.future_map = MagicMock()
        scheduler.schedule_planner = MagicMock()
        scheduler.schedule_stream = MagicMock()
        scheduler.forward_stream = MagicMock()
        scheduler.ngram_embedding_manager = MagicMock()
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        return scheduler

    def test_prebuilt_waits_for_a_free_sparse_resident_row(self):
        scheduler = self._new_scheduler()
        scheduler.req_to_token_pool.size = scheduler.max_running_requests = 2
        first, second = (
            MagicMock(rid=rid, owner_list=None) for rid in ("first", "second")
        )
        for req in (first, second):
            req.kv.restore_done_event = None
        move([first, second], scheduler.waiting_queue)
        available = MagicMock(return_value=0)
        scheduler.req_to_token_pool.resident_row_lifecycle = MagicMock(
            available=available
        )

        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new"
            ) as init_new,
            get_context().override_server_args(
                disaggregation_decode_enable_radix_cache=False
            ),
        ):
            select = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch
            scheduler.running_batch.batch_size.return_value = 2
            self.assertIsNone(select(scheduler, scheduler.running_batch))
            available.assert_not_called()
            scheduler.running_batch.batch_size.return_value = 0
            self.assertIsNone(select(scheduler, scheduler.running_batch))
            self.assertEqual(list(scheduler.waiting_queue), [first, second])
            init_new.assert_not_called()

            available.return_value = 1
            self.assertIs(
                select(scheduler, scheduler.running_batch), init_new.return_value
            )
            self.assertEqual(init_new.call_args.args[0], [first])
            self.assertEqual(list(scheduler.waiting_queue), [second])


if __name__ == "__main__":
    unittest.main()
