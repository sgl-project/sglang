import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    _PendingPublish,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer
from sglang.test.separate_buffer_allocator_double import bind_separate_buffer_capacity
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _run_as_single_rank(test: unittest.TestCase) -> None:
    # The transfer queue sizes its release collectives from the gloo group;
    # these tests have no process group, so answer as one rank.
    world_size = patch("torch.distributed.get_world_size", return_value=1)
    world_size.start()
    test.addCleanup(world_size.stop)


class TestDecodePreallocBackfill(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", disable_overlap_schedule=True),
            role="scheduler",
        )

    def make_request(self, rid, tokens):
        receiver = SimpleNamespace(destinations=None)

        def send_metadata(pages, metadata_index, state_indices, **kwargs):
            receiver.destinations = pages.tolist()

        receiver.send_metadata = send_metadata
        req = FakeReq(
            rid=rid,
            _user_cache_salt=None,
            priority=0,
            origin_input_ids=[0] * tokens,
            bidir_prefix_len=-1,
            output_ids=[],
            finished_reason=None,
            sampling_params=SimpleNamespace(max_new_tokens=1),
            kv=ReqKvInfo(req_pool_idx=0, cache_protected_len=0),
            time_stats=MagicMock(),
        )
        return DecodeRequest(req, receiver, waiting_for_input=True)

    def make_queue(self, requests, free=5):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.enable_prealloc_backfill = True
        queue.draft_kv_ring = None
        queue.queue = decode_queue(ListKind.PD_PREALLOC, requests)
        queue.pending_reqs = []
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 1
        queue._num_published_destinations = 0
        # Transport handshakes are already complete; no RPC in this CPU case.
        queue._resolve_pending_reqs = MagicMock()
        queue._update_handshake_waiters = MagicMock()
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING), enable_staging=False
        )
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
        queue.tree_cache = MagicMock()
        queue.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(sub_pool=lambda kind: None)
        )
        pool = SimpleNamespace(free=free, allocations=[])
        allocator = MagicMock(page_size=1)
        bind_separate_buffer_capacity(allocator)
        allocator.sub_pool_roles.return_value = ("full", (), None)
        queue.tree_cache.full_evictable_size.return_value = 0
        allocator.available_size.side_effect = lambda: pool.free
        allocator.translate_kv_indices_for_transfer.side_effect = lambda x: x
        queue.token_to_kv_pool_allocator = allocator
        queue.req_to_token_pool = SimpleNamespace(
            available_size=lambda: 32,
            mamba_allocator=None,
            holds_state_slots=False,
            req_to_token=torch.arange(32 * 128).reshape(32, 128),
        )
        metadata_slots = iter(range(32))
        queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 32, alloc=lambda: next(metadata_slots)
        )
        queue.scheduler = SimpleNamespace(
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            enable_hisparse=False,
            enable_lora=False,
            enable_overlap=False,
            enable_decode_hicache=False,
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            last_batch=None,
        )

        def allocate(req, prefix_indices, prefix_len, total_prefix_len):
            count = len(req.origin_input_ids) - prefix_len
            self.assertLessEqual(count, pool.free)
            req.kv.req_pool_idx = len(pool.allocations)
            pool.allocations.append(req.rid)
            pool.free -= count
            return torch.arange(count)

        # Substitute device allocation, retaining the real reservation math.
        queue._pre_alloc = allocate
        return queue, pool

    def test_idle_scans_do_not_exhaust_later_request_backfill(self):
        """A KV-blocked head must not strand a fitting arrival after idle polls."""
        head = self.make_request("head", 8)
        queue, pool = self.make_queue([head])
        for _ in range(10):
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue), ([], [])
            )
        self.assertEqual(getattr(head, "prealloc_bypass_count", 0), 0)

        small = self.make_request("small", 2)
        move([small], queue.queue)
        admitted, failed = queue.move_preallocated(queue.transfer_queue.queue)
        self.assertEqual(admitted, [small])
        self.assertEqual(failed, [])
        self.assertEqual(list(queue.queue.items()), [head])
        self.assertEqual(pool.allocations, ["small"])
        self.assertEqual(small.kv_receiver.destinations, [0, 1])
        self.assertEqual(head.prealloc_bypass_count, 1)

    def test_successful_overtakes_are_bounded_across_scans(self):
        head = self.make_request("head", 100)
        small = [self.make_request(f"small-{i}", 1) for i in range(6)]
        queue, pool = self.make_queue([head, *small], free=64)
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue)[0], small[:4]
        )
        self.assertEqual(head.prealloc_bypass_count, 4)
        self.assertEqual(queue.move_preallocated(queue.transfer_queue.queue), ([], []))
        self.assertEqual(list(queue.queue.items()), [head, *small[4:]])

        # Once capacity is released, the aged head is admitted before the rest.
        pool.free = 128
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue)[0], [head, *small[4:]]
        )
        self.assertEqual(list(queue.queue.items()), [])

    def test_backfill_keeps_reserved_decode_headroom(self):
        head = self.make_request("head", 8)
        first = self.make_request("first", 3)
        second = self.make_request("second", 1)
        queue, pool = self.make_queue([head, first, second])
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue)[0], [first]
        )
        self.assertEqual(pool.free, 2)
        self.assertEqual(list(queue.queue.items()), [head, second])
        self.assertEqual(second.prealloc_bypass_count, 0)

    def test_blocked_prefix_lock_is_released_before_backfill(self):
        override = get_context().override_server_args(
            disaggregation_decode_enable_radix_cache=True, disable_overlap_schedule=True
        )
        override.install()
        self.addCleanup(override.restore)
        head = self.make_request("head", 8)
        small = self.make_request("small", 2)
        small.req.origin_input_ids = [1, 1]
        for request in (head, small):
            request.req.extra_key = None
            request.req.cache_salt = None
            request.req._compute_max_prefix_len = lambda length: length
            request.req.swa_prefix_lock_released = False
            request.req.cache_ignore = False
        queue, pool = self.make_queue([head, small], free=3)
        queue.scheduler.tp_worker = SimpleNamespace(is_hybrid_swa=False)
        queue.token_to_kv_pool_allocator.device = torch.device("cpu")
        cache = RadixCache.create_simulated(
            mock_allocator=queue.token_to_kv_pool_allocator, page_size=1
        )
        cache.insert(InsertParams(key=RadixKey([0]), value=torch.tensor([127])))
        queue.tree_cache = cache

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue)[0], [small]
        )
        self.assertEqual(list(queue.queue.items()), [head])
        self.assertEqual(pool.allocations, ["small"])
        self.assertEqual(cache.protected_size(), 0)
        self.assertEqual(cache.evictable_size(), 1)
        self.assertEqual(head.prealloc_bypass_count, 1)

    def test_slot_limits_still_block_the_whole_queue(self):
        for kind in ("request", "metadata"):
            with self.subTest(kind):
                head = self.make_request("head", 8)
                small = self.make_request("small", 2)
                queue, pool = self.make_queue([head, small])
                target = (
                    queue.req_to_token_pool
                    if kind == "request"
                    else queue.req_to_metadata_buffer_idx_allocator
                )
                target.available_size = lambda: 0
                self.assertEqual(
                    queue.move_preallocated(queue.transfer_queue.queue), ([], [])
                )
                self.assertEqual(pool.allocations, [])
                self.assertEqual(head.prealloc_bypass_count, 0)

    def test_disabled_priority_and_pipeline_modes_keep_fifo(self):
        for mode in ("disabled", "priority", "pipeline"):
            with self.subTest(mode):
                head = self.make_request("head", 8)
                small = self.make_request("small", 2)
                queue, pool = self.make_queue([head, small])
                kwargs = {}
                if mode == "disabled":
                    queue.enable_prealloc_backfill = False
                elif mode == "priority":
                    queue.scheduler.enable_priority_scheduling = True
                else:
                    queue.pp_size = 2
                    kwargs = dict(pp_good_rids=["head", "small"], pp_bad_rids=[])
                self.assertEqual(
                    queue.move_preallocated(queue.transfer_queue.queue, **kwargs),
                    ([], []),
                )
                self.assertEqual(pool.allocations, [])

    def test_blocked_lookahead_is_bounded_without_charging_idle_work(self):
        heads = [self.make_request(f"head-{i}", 100) for i in range(9)]
        small = self.make_request("small", 1)
        queue, pool = self.make_queue([*heads, small], free=64)
        self.assertEqual(queue.move_preallocated(queue.transfer_queue.queue), ([], []))
        self.assertEqual([r.prealloc_bypass_count for r in heads], [0] * 9)
        move([heads[0]], queue.transfer_queue.queue)
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue)[0], [small]
        )
        self.assertEqual([r.prealloc_bypass_count for r in heads[1:]], [1] * 8)


class TestDecodeQueueCleanup(CustomTestCase):
    def setUp(self):
        _run_as_single_rank(self)
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_a_request_stops_waiting_when_prefill_info_never_arrives(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 1
        queue._ensure_retry_interval = 0
        queue._ensure_retry_count = {"127.0.0.1:11500": 0}
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.try_ensure_parallel_info.return_value = False

        waiting = SimpleNamespace(
            req=SimpleNamespace(rid="waiting"),
            kv_receiver=MagicMock(),
            awaiting_prefill_dp_rank=True,
        )

        ready = queue._ensure_prefill_info({"127.0.0.1:11500": [waiting]})

        self.assertEqual(ready, {})
        waiting.kv_receiver.abort.assert_called_once()
        self.assertFalse(waiting.awaiting_prefill_dp_rank)


class TestHeldDestinationPublication(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def make_queue(self):
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.gloo_group = object()
        receiver = SimpleNamespace(
            poll=MagicMock(return_value=KVPoll.WaitingForInput),
            send_metadata=MagicMock(),
        )
        event = SimpleNamespace(query=MagicMock(return_value=True))
        entry = SimpleNamespace(
            req=FakeReq(),
            kv_receiver=receiver,
            pending_metadata=(event, ("pages", 3, None), {}),
            pending_receive=None,
            is_rebootstrap=False,
        )
        queue.queue = decode_queue(ListKind.PD_RECEIVING, [entry])
        return queue, entry, event, receiver

    def test_failed_receiver_keeps_destination_unpublished(self):
        queue, entry, _, receiver = self.make_queue()
        receiver.poll.return_value = KVPoll.Failed
        queue.publish_pending_metadata()
        receiver.send_metadata.assert_not_called()
        self.assertIsNotNone(entry.pending_metadata)


class _GateReceiver:
    def __init__(self, poll):
        self._poll = poll
        self.require_staging = False

    def poll(self):
        return self._poll

    def clear(self):
        pass

    def failure_exception(self):
        raise KVTransferError(
            7, "Failed due to an unknown reason from another rank", True
        )


def _gated_decode_req(poll, restore_status):
    return SimpleNamespace(
        req=FakeReq(rid="r", bootstrap_room=7, return_logprob=False),
        kv_receiver=_GateReceiver(poll),
        metadata_buffer_index=3,
        hicache_restore_status=restore_status,
        pending_metadata=None,
        pending_receive=None,
    )


class TestDecodeHiCacheRestoreGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def test_gate_folds_restore_outcome_into_terminal_poll_only(self):
        cases = [
            (KVPoll.Success, HiCacheRestoreResult.READY, KVPoll.Success),
            (KVPoll.Success, HiCacheRestoreResult.PENDING, KVPoll.Transferring),
            (KVPoll.Success, HiCacheRestoreResult.FAILED, KVPoll.Failed),
            (KVPoll.Transferring, HiCacheRestoreResult.FAILED, KVPoll.Transferring),
            (
                KVPoll.WaitingForInput,
                HiCacheRestoreResult.FAILED,
                KVPoll.WaitingForInput,
            ),
            (KVPoll.Failed, HiCacheRestoreResult.PENDING, KVPoll.Failed),
        ]
        for poll, status, expected in cases:
            with self.subTest(poll=poll, status=status):
                gated = HiCacheRestoreGatedKVReceiver(_gated_decode_req(poll, status))
                self.assertEqual(gated.poll(), expected)

    @patch("sglang.srt.disaggregation.decode.prepare_abort")
    def test_move_transferred_branches_on_reduced_poll_only(self, mock_prepare_abort):
        def make_queue(decode_req, peer_poll):
            queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
            queue.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
            queue.enable_staging = False
            queue.enable_host_receive = False
            queue.enable_deferred_kv_release = False
            queue.gloo_group = MagicMock()
            queue.req_to_metadata_buffer_idx_allocator = MagicMock()
            queue.tp_rank = 0
            queue.tree_cache = MagicMock()
            queue.metadata_buffers = SimpleNamespace(bootstrap_room=[None] * 4)
            queue.metadata_buffers.clear_slot = lambda idx: (
                queue.metadata_buffers.bootstrap_room.__setitem__(idx, 0)
            )
            queue._clean_hicache_prefetch_resources = MagicMock()
            queue._commit_transfer_to_req = MagicMock()
            queue._record_transfer_failure = MagicMock()
            queue.request_retirer = leaving_retirer()
            scheduler = MagicMock()
            scheduler.enable_decode_hicache = True
            scheduler.enable_hisparse = False
            scheduler.metrics_reporter.enable_metrics = False
            queue.scheduler = scheduler

            def reduce_with_peer(
                pollers, group, decode_reqs=None, metadata_buffers=None
            ):
                return [min(int(p.poll()), int(peer_poll)) for p in pollers]

            patcher = patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=reduce_with_peer,
            )
            patcher.start()
            self.addCleanup(patcher.stop)
            return queue

        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with("HiCache restore failed")
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.READY)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with(
            "Failed due to an unknown reason from another rank"
        )
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Transferring, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Success)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [decode_req])
        mock_prepare_abort.assert_not_called()
        queue.request_retirer.release.assert_not_called()


class _PollingReceiver:
    def __init__(self, poll=KVPoll.WaitingForInput):
        self.clear_called = False
        self.conclude_state = None
        self._poll = poll
        self.send_metadata = MagicMock()

    def poll(self):
        return self._poll

    def clear(self):
        self.clear_called = True

    def failure_exception(self):
        return None


def _local_reduce(flags, group, op):
    return flags


class _HoldingStorage:
    """The storage surface a deferred publish uses: the move count, the
    receive-row hold, and network-transfer recording (none: no rows move)."""

    owner = "full"

    def __init__(self, epochs=(0,)):
        self._epochs = iter(epochs)
        self._epoch = 0
        self.holds = {}
        self.ended = []
        self.recorded = []

    def move_epoch(self):
        self._epoch = next(self._epochs, self._epoch)
        return self._epoch

    def hold_receive_rows(self, req, *, token_start, token_end, signal):
        self.holds[req.rid] = (token_start, token_end, signal)

    def end_receive_hold(self, req):
        self.holds.pop(req.rid, None)
        self.ended.append(req.rid)

    def wire_entries(self):
        return ()

    def record_network_transfer(self, req, *, pages, page_size, states, writes, peer):
        self.recorded.append((req.rid, self.owner, list(np.asarray(pages))))


class TestDeferredDestinationPublish(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        for target in ("stream", "current_stream", "Event"):
            patcher = patch(f"sglang.srt.disaggregation.decode.torch.cuda.{target}")
            patcher.start()
            self.addCleanup(patcher.stop)
        self.storage = _HoldingStorage()
        patcher = patch(
            "sglang.srt.disaggregation.decode.kv_storage_of",
            side_effect=lambda *_: self.storage,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _deferring_queue(self, decode_reqs):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.gloo_group = object()
        queue.queue = decode_queue(ListKind.PD_PREALLOC, decode_reqs)
        queue.retracted_queue = []
        queue.num_reserved_decode_tokens = 0
        queue._num_published_destinations = 0
        queue._defer_publish = True
        queue._pending_publish = []
        queue._publish_stream = MagicMock()
        queue._resolve_pending_reqs = MagicMock()
        queue._update_handshake_waiters = MagicMock()
        queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
        queue._uses_swa_reservation = MagicMock(return_value=False)
        queue._allocatable_token_budgets = MagicMock(return_value=1000)
        queue._prealloc_reservation_fits = MagicMock(return_value=True)
        queue.req_to_token_pool = MagicMock()
        queue.req_to_token_pool.available_size.return_value = 4
        queue.req_to_token_pool.holds_state_slots = False
        queue.req_to_token_pool.req_to_token = torch.arange(32).reshape(4, 8)

        def pre_alloc(req, *args):
            req.kv.req_pool_idx = 1
            return queue.req_to_token_pool.req_to_token[1, : len(req.origin_input_ids)]

        queue._pre_alloc = MagicMock(side_effect=pre_alloc)
        queue.draft_kv_ring = None
        queue.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        queue.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=1,
            state=None,
            translate_kv_indices_for_transfer=lambda indices: indices,
            window_pool_names=lambda: (),
            request_allocators={},
        )
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING),
            enable_staging=False,
            enable_deferred_kv_release=False,
        )
        queue.tree_cache = MagicMock()
        queue.scheduler = MagicMock(
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            enable_decode_hicache=False,
        )
        queue.scheduler.running_batch.reqs = []
        return queue

    @staticmethod
    def _decode_req(receiver):
        req = FakeReq(
            rid="deferred",
            origin_input_ids=[1] * 5,
            output_ids=[],
            kv=ReqKvInfo(),
            finished_reason=None,
            sampling_params=SimpleNamespace(max_new_tokens=4),
            time_stats=MagicMock(),
        )
        return DecodeRequest(req=req, kv_receiver=receiver, waiting_for_input=True)

    @staticmethod
    def _pending(decode_req):
        decode_req.awaiting_publish = True
        return _PendingPublish(
            allocated=MagicMock(),
            decode_req=decode_req,
            dst_kv_indices=torch.arange(4),
            prefix_len=0,
            total_prefix_len=0,
            fill_len=4,
        )

    def test_deferred_destination_keeps_its_metadata_slot_until_published(self):
        # The transfer queue frees the metadata slot of any request it fails, so
        # a deferred request must own one before joining the queue, and the
        # publish must send that slot instead of taking a second one.
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertTrue(decode_req.awaiting_publish)
        self.assertEqual(decode_req.metadata_buffer_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        entry_time = decode_req.req.time_stats.set_decode_transfer_queue_entry_time
        entry_time.assert_called_once()

        allocated = queue._pending_publish[0].allocated
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_called_once_with(allocated)
        receiver.send_metadata.assert_called_once()
        entry_time.assert_called_once()
        page_indices, metadata_index, state_indices = (
            receiver.send_metadata.call_args.args
        )
        self.assertEqual(page_indices.tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(metadata_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        self.assertFalse(decode_req.awaiting_publish)
        self.assertEqual(queue._pending_publish, [])
        self.assertFalse(queue.has_published_destinations)

    def test_deferred_publish_waits_for_a_page_move_since_its_allocation(self):
        """A page move between the allocation and the deferred publish rebinds
        the destination ids on the schedule stream, so the publish reads them
        back after that stream instead of after the allocation alone."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        # A relief that could not keep the held rows moved pages in between.
        self.storage = _HoldingStorage(epochs=(0, 1))
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_not_called()
        queue._publish_stream.wait_stream.assert_called_once()
        receiver.send_metadata.assert_called_once()
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_inline_publish_holds_the_send_until_the_forward_is_done(self):
        """Where the deferred publish is off (staging, HiSparse, no WAR
        barrier), overlap still reuses pages the in-flight forward may write, so
        the inline publish records an event on the forward stream and holds the
        send for the transfer queue."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        recorded = []
        ready = SimpleNamespace(record=lambda stream: recorded.append(stream))
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.forward_stream = object()

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertEqual(recorded, [queue.scheduler.forward_stream])
        self.assertFalse(decode_req.awaiting_publish)
        event, args, kwargs = decode_req.pending_metadata
        self.assertIs(event, ready)
        self.assertEqual(args[0].tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(args[1], decode_req.metadata_buffer_index)
        self.assertEqual(kwargs, {"decode_prefix_len": 0})
        self.assertEqual(decode_req.metadata_buffer_index, 0)

    def test_staging_readback_preserves_payload_and_waits_for_both_events(self):
        payloads = []
        original_empty, original_copy = torch.empty, torch.Tensor.copy_
        for master, staging in ((False, True), (True, False), (True, True)):
            receiver = _PollingReceiver()
            receiver.require_staging = True
            entry = self._decode_req(receiver)
            entry.req.bootstrap_room, entry.req.bootstrap_host = 17, "127.0.0.1"
            queue = self._deferring_queue([entry])
            queue._defer_publish = False
            forward_done, readback_done = MagicMock(), MagicMock()
            forward_done.query.return_value = readback_done.query.return_value = False
            queue.scheduler.device_module = SimpleNamespace(Event=lambda: forward_done)
            queue.scheduler.forward_stream = object()
            queue.transfer_queue.enable_staging = staging
            queue.transfer_queue.staging_handler = MagicMock()
            queue.token_to_kv_pool_allocator.page_size = 2
            queue.token_to_kv_pool_allocator.state_ids = lambda _: SimpleNamespace(
                ids=lambda x: x + 100
            )
            queue.req_to_token_pool.req_index_to_mamba_index_mapping = torch.arange(
                4
            ).reshape(4, 1)
            queue.kv_manager.kv_args.state_types = [StateType.MAMBA]
            queue.kv_manager.kv_args.state_sub_pools = [None]
            # A held send re-reads its rows' ids at publish.
            queue.scheduler.disagg_decode_prealloc_queue = queue

            def pinned_empty(shape, *, dtype, pin_memory):
                return original_empty(shape, dtype=dtype)

            def copy(host, device, *, non_blocking):
                self.assertTrue(non_blocking)
                return original_copy(host, device)

            with (
                envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(master),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.is_available",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.Event",
                    return_value=readback_done,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.empty",
                    side_effect=pinned_empty,
                ),
                patch.object(torch.Tensor, "copy_", copy),
            ):
                queue.move_preallocated(queue.transfer_queue.queue)
            transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
            transfer.queue = queue.transfer_queue.queue
            transfer.gloo_group = object()
            transfer.scheduler = queue.scheduler
            with patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=_local_reduce,
            ):
                transfer.publish_pending_metadata()
                receiver.send_metadata.assert_not_called()
                forward_done.query.return_value = True
                transfer.publish_pending_metadata()
                self.assertEqual(
                    receiver.send_metadata.call_count, int(not (master and staging))
                )
                readback_done.query.return_value = True
                transfer.publish_pending_metadata()
            receiver.send_metadata.assert_called_once()
            pages, slot, states = receiver.send_metadata.call_args.args
            payloads.append(
                (
                    pages.tolist(),
                    slot,
                    [[x.tolist() for x in part] for part in states],
                    receiver.send_metadata.call_args.kwargs,
                )
            )
            self.assertIsNone(entry.pending_metadata)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[1], payloads[2])
        self.assertEqual(
            payloads[1], ([4, 5, 6], 0, [[[101]]], {"decode_prefix_len": 0})
        )

    def test_inline_publish_holds_its_rows_until_the_send(self):
        """REGRESSION: the inline publish holds its rows, not records them as
        the peer's, until the send, which re-reads their ids after a page move."""
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = True
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        # A page moves between the hold and the send.
        self.storage = _HoldingStorage(epochs=(0, 1))

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        self.assertIn(decode_req.req.rid, self.storage.holds)
        self.assertEqual(self.storage.recorded, [])
        receiver.send_metadata.assert_not_called()

        moved = queue.token_to_kv_pool_allocator
        moved.translate_kv_indices_for_transfer = lambda indices: indices + 100
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()

        receiver.send_metadata.assert_called_once()
        page_indices = receiver.send_metadata.call_args.args[0]
        self.assertEqual(page_indices.tolist(), [108, 109, 110, 111, 112])
        self.assertEqual(
            self.storage.recorded,
            [(decode_req.req.rid, "full", [108, 109, 110, 111, 112])],
        )
        self.assertEqual(self.storage.ended, [decode_req.req.rid])
        self.assertIsNone(decode_req.pending_receive)

    def test_recompute_waits_for_held_metadata_to_be_sent(self):
        receiver = _PollingReceiver()
        decode_req = self._decode_req(receiver)
        decode_req.is_rebootstrap = True
        queue = self._deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = False
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        queue._submit_prefill_recompute = MagicMock(
            side_effect=lambda _: receiver.send_metadata.assert_called_once()
        )

        queue.move_preallocated(queue.transfer_queue.queue)
        queue._submit_prefill_recompute.assert_not_called()
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()
            queue._submit_prefill_recompute.assert_not_called()
            ready.query.return_value = True
            transfer.publish_pending_metadata()
        queue._submit_prefill_recompute.assert_called_once_with(decode_req)

    def test_deferred_destination_holds_its_rows_until_published(self):
        """A later allocation in the same pop must not move a deferred
        request's rows before its publish reads their ids back. Unified memory
        keeps no pool-wide move gate: the deferral holds the request's receive
        rows in place, which a relief keeps whenever it can, until the publish
        has recorded the rows' transfer."""
        queue = self._deferring_queue([self._decode_req(_PollingReceiver())])

        queue.move_preallocated(queue.transfer_queue.queue)

        start, end, signal = self.storage.holds["deferred"]
        self.assertEqual((start, end), (0, 5))
        self.assertIs(signal, queue._pending_publish[0].allocated)
        self.assertFalse(queue.has_published_destinations)
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()
        self.assertEqual(self.storage.holds, {})
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_released_receiver_keeps_the_publish_reduction_aligned(self):
        """A pending request the transfer queue released keeps its slot in the
        all-reduced polls, polls as failed and is not published."""
        released = self._decode_req(None)
        live = self._decode_req(_PollingReceiver())
        queue = self._deferring_queue([])
        queue._pending_publish = [self._pending(released), self._pending(live)]
        queue._publish_destination = MagicMock()

        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ) as reduce:
            queue.publish_pending_destinations()

        self.assertEqual(
            reduce.call_args.kwargs["flags"],
            [int(KVPoll.Failed), int(KVPoll.WaitingForInput)],
        )
        queue._publish_destination.assert_called_once()
        self.assertIs(queue._publish_destination.call_args.kwargs["decode_req"], live)
        self.assertTrue(released.awaiting_publish)
        self.assertFalse(live.awaiting_publish)
        # Both holds end: the released one unpublished, the live one published.
        self.assertEqual(self.storage.ended, ["deferred", "deferred"])


class TestPublishedDestinationHandoff(CustomTestCase):
    def test_transfer_queue_takes_host_destinations_over(self):
        """REGRESSION: the transfer queue takes published host destinations
        over, so the host backing's peer-write gate reopens once they drain."""
        prealloc = DecodePreallocQueue.__new__(DecodePreallocQueue)
        prealloc._num_published_destinations = 0
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        decode_req = SimpleNamespace(req=FakeReq(rid="r"), host_staged=True)
        transfer.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
        transfer._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        prealloc.transfer_queue = transfer
        self.assertFalse(prealloc._host_destinations_quiescent())

        # The receive completes and the request moves on to waiting.
        move([decode_req.req], IndexedReqList(ListKind.WAITING))
        self.assertTrue(prealloc._host_destinations_quiescent())


class TestPreallocRequired(CustomTestCase):
    def _queue(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
        queue.num_reserved_decode_tokens = 8
        queue._window_tails = lambda fill_len: {"window_16": min(fill_len, 16)}
        return queue

    def test_owner_fill_and_window_tails_in_whole_pages(self):
        """BUG REGRESSION. A PD decode preallocation sizes the owner's fill and
        each window's tail in whole pages, plus the decode reservation."""
        from sglang.srt.runtime_context import get_context

        # Ten prompt tokens and three outputs: the last output is the pending
        # decode input, so twelve tokens of KV are filled.
        req = SimpleNamespace(origin_input_ids=[0] * 10, output_ids=[1, 2, 3])
        for disable_radix_cache, window_reserved in ((False, 8), (True, 0)):
            with self.subTest(disable_radix_cache=disable_radix_cache):
                override = get_context().override_server_args(
                    disable_radix_cache=disable_radix_cache
                )
                override.install()
                try:
                    full, windows = self._queue()._prealloc_required(req)
                finally:
                    override.restore()
                self.assertEqual(full, 12 + 8)
                self.assertEqual(windows, {"window_16": 12 + window_reserved})


if __name__ == "__main__":
    unittest.main()
