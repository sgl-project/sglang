import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import BaseKVManager, StateType
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    _PendingPublish,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodePrefixMatch,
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
from sglang.srt.runtime_context import get_disagg, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _run_as_single_rank(test: unittest.TestCase) -> None:
    # The transfer queue sizes its release collectives from the gloo group;
    # these tests have no process group, so answer as one rank.
    world_size = patch("torch.distributed.get_world_size", return_value=1)
    world_size.start()
    test.addCleanup(world_size.stop)


class TestDecodeQueueCleanup(CustomTestCase):
    def setUp(self):
        _run_as_single_rank(self)
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_each_request_stops_waiting_on_its_own_15th_try(self):
        """A dead prefill fails a waiting request on that request's 15th try, a
        second apart; one that arrives during the outage keeps its own 15."""
        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_interval = 1.0
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.try_ensure_parallel_info.return_value = False
        queue.kv_manager.has_parallel_info.return_value = False
        clock = SimpleNamespace(now=0.0)

        def waiting(rid):
            return DecodeRequest(
                req=SimpleNamespace(rid=rid),
                kv_receiver=MagicMock(),
                awaiting_prefill_dp_rank=True,
            )

        def poll_at(second, *reqs):
            clock.now = float(second)
            self.assertEqual(queue._ensure_prefill_info({addr: list(reqs)}), {})

        early, late = waiting("early"), waiting("late")
        with patch(
            "sglang.srt.disaggregation.decode.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        ):
            for second in range(10):
                poll_at(second, early)
            for second in range(10, 14):
                poll_at(second, early, late)
            early.kv_receiver.abort.assert_not_called()
            poll_at(14, early, late)
            early.kv_receiver.abort.assert_called_once()
            self.assertFalse(early.awaiting_prefill_dp_rank)
            # Still throttled for the request that waits on.
            self.assertIn(addr, queue._ensure_last_attempt_time)
            for second in range(15, 24):
                poll_at(second, late)
            late.kv_receiver.abort.assert_not_called()
            poll_at(24, late)
        late.kv_receiver.abort.assert_called_once()
        self.assertFalse(late.awaiting_prefill_dp_rank)
        # The last waiter left: the address keeps no state.
        self.assertEqual(queue._ensure_last_attempt_time, {})

    def test_a_landed_background_lookup_is_taken_on_the_next_pass(self):
        """A backend whose lookup runs in the background says when it lands;
        the queue then asks at once instead of after the retry interval."""

        class BackgroundLookup:
            landed = False

            def try_ensure_parallel_info(self, bootstrap_addr):
                return self.landed

            def has_parallel_info(self, bootstrap_addr):
                return self.landed

        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_interval = 3600
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = BackgroundLookup()
        waiting = DecodeRequest(
            req=SimpleNamespace(rid="waiting"),
            kv_receiver=MagicMock(),
            awaiting_prefill_dp_rank=True,
        )

        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        # Not landed: the interval still holds the second try back.
        self.assertEqual(waiting.prefill_info_attempts, 1)
        queue._ensure_last_attempt_time[addr] -= queue._ensure_retry_interval
        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        self.assertEqual(waiting.prefill_info_attempts, 2)
        queue.kv_manager.landed = True
        self.assertEqual(
            queue._ensure_prefill_info({addr: [waiting]}), {addr: [waiting]}
        )
        self.assertEqual(queue._ensure_last_attempt_time, {})

    def test_a_request_after_others_left_gets_all_its_attempts(self):
        """Attempts count per request: a request that arrives after earlier ones
        to the address failed 14 times and left, under the same rid, is not
        aborted while the recovered prefill's lookup lands."""
        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_interval = 0
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.has_parallel_info.return_value = False

        def waiting():
            return DecodeRequest(
                req=SimpleNamespace(rid="r"),
                kv_receiver=MagicMock(),
                awaiting_prefill_dp_rank=True,
            )

        gone = waiting()
        queue.kv_manager.try_ensure_parallel_info.return_value = False
        for _ in range(14):
            queue._ensure_prefill_info({addr: [gone]})
        gone.kv_receiver.abort.assert_not_called()

        later = waiting()
        # The prefill is back: the first poll starts its lookup, the next finds it.
        queue.kv_manager.try_ensure_parallel_info.side_effect = [False, True]
        self.assertEqual(queue._ensure_prefill_info({addr: [later]}), {})
        self.assertEqual(queue._ensure_prefill_info({addr: [later]}), {addr: [later]})
        later.kv_receiver.abort.assert_not_called()

    def test_a_waiting_lookup_is_tried_once_per_interval(self):
        """A backend whose call waits (Mooncake, NIXL) has no background
        lookup to report, so the queue keeps asking once per retry interval."""

        class WaitingLookup(BaseKVManager):
            tries = 0

            def __init__(self):
                pass

            def register_to_bootstrap(self):
                pass

            def try_ensure_parallel_info(self, bootstrap_addr):
                self.tries += 1
                return False

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_interval = 3600
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = WaitingLookup()
        waiting = DecodeRequest(req=SimpleNamespace(rid="waiting"), kv_receiver=None)
        for _ in range(3):
            queue._ensure_prefill_info({"127.0.0.1:11500": [waiting]})
        self.assertEqual(queue.kv_manager.tries, 1)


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


def _patch_decode_queue_env(test: unittest.TestCase) -> None:
    """Publish a dummy server config, stub the CUDA stream calls, and route
    kv_storage_of to ``test.storage``, which a test may replace."""
    reset_context()
    test.addCleanup(reset_context)
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    for target in ("stream", "current_stream", "Event"):
        patcher = patch(f"sglang.srt.disaggregation.decode.torch.cuda.{target}")
        patcher.start()
        test.addCleanup(patcher.stop)
    test.storage = _HoldingStorage()
    patcher = patch(
        "sglang.srt.disaggregation.decode.kv_storage_of",
        side_effect=lambda *_: test.storage,
    )
    patcher.start()
    test.addCleanup(patcher.stop)


def _deferring_queue(decode_reqs):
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


class TestDeferredDestinationPublish(CustomTestCase):
    def setUp(self):
        _patch_decode_queue_env(self)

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
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])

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
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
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
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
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
            entry = _decode_req(receiver)
            entry.req.bootstrap_room, entry.req.bootstrap_host = 17, "127.0.0.1"
            queue = _deferring_queue([entry])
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
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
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
        decode_req = _decode_req(receiver)
        decode_req.is_rebootstrap = True
        queue = _deferring_queue([decode_req])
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
        queue = _deferring_queue([_decode_req(_PollingReceiver())])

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
        released = _decode_req(None)
        live = _decode_req(_PollingReceiver())
        queue = _deferring_queue([])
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

    def test_batched_deferred_publish_handles_mixed_failed_prefix_hits_and_translation(
        self,
    ):
        """Batched publish_pending_destinations skips failed entries, translates
        page starts once across the batch, preserves exact int32 page indices
        (including empty 100%-prefix-hit slices), and handles stale move_epoch."""
        from sglang.srt.disaggregation.decode import _PendingPublish

        for page_size, stale_epoch in ((1, False), (4, False), (4, True)):
            with self.subTest(page_size=page_size, stale_epoch=stale_epoch):
                r_ok1 = _PollingReceiver()
                r_fail = _PollingReceiver()
                r_fail.poll = lambda: KVPoll.Failed
                r_ok2 = _PollingReceiver()
                r_empty = _PollingReceiver()

                reqs = [_decode_req(r) for r in (r_ok1, r_fail, r_ok2, r_empty)]
                for idx, dreq in enumerate(reqs):
                    dreq.req.rid = f"r-{idx}"
                    dreq.req.kv.req_pool_idx = idx
                    dreq.metadata_buffer_index = idx
                    dreq.awaiting_publish = True

                queue = _deferring_queue(reqs)
                queue.token_to_kv_pool_allocator.page_size = page_size
                translate_calls = []

                def translate(t):
                    translate_calls.append(int(t.numel()))
                    return t + 16

                queue.token_to_kv_pool_allocator.translate_kv_indices_for_transfer = (
                    translate
                )
                queue.req_to_token_pool.req_to_token = torch.arange(
                    4 * 16, dtype=torch.int32
                ).reshape(4, 16)
                self.storage = _HoldingStorage(epochs=(1 if stale_epoch else 0,))

                events = [MagicMock() for _ in reqs]
                spans = [(0, 8), (0, 8), (4, 12), (8, 8)]
                queue._pending_publish = [
                    _PendingPublish(
                        allocated=ev,
                        decode_req=dreq,
                        dst_kv_indices=queue.req_to_token_pool.req_to_token[idx][
                            start:end
                        ],
                        prefix_len=start,
                        total_prefix_len=start,
                        fill_len=end,
                        move_epoch=0,
                    )
                    for idx, (ev, dreq, (start, end)) in enumerate(
                        zip(events, reqs, spans)
                    )
                ]

                with patch(
                    "sglang.srt.disaggregation.decode.all_reduce_flags",
                    side_effect=_local_reduce,
                ):
                    queue.publish_pending_destinations()

                if stale_epoch:
                    queue._publish_stream.wait_event.assert_not_called()
                    queue._publish_stream.wait_stream.assert_called_once()
                else:
                    self.assertEqual(queue._publish_stream.wait_event.call_count, 3)
                    queue._publish_stream.wait_stream.assert_not_called()

                # Batched readback translated all page-start entries in one call
                # and skipped redundant per-request translation.
                expected_batched_len = 8 // page_size + 8 // page_size
                self.assertEqual(translate_calls, [expected_batched_len])
                r_fail.send_metadata.assert_not_called()
                for idx, r, (start, end) in (
                    (0, r_ok1, (0, 8)),
                    (2, r_ok2, (4, 12)),
                    (3, r_empty, (8, 8)),
                ):
                    r.send_metadata.assert_called_once()
                    pages, meta_idx, _ = r.send_metadata.call_args.args
                    expected = (
                        (
                            (
                                queue.req_to_token_pool.req_to_token[idx][
                                    start:end:page_size
                                ]
                                + 16
                            )
                            // page_size
                        )
                        .numpy()
                        .astype(np.int32)
                    )
                    self.assertEqual(pages.dtype, np.int32)
                    self.assertEqual(pages.tolist(), expected.tolist())
                    self.assertEqual(meta_idx, idx)
                self.assertEqual(len(self.storage.ended), 4)

    def test_precomputed_pages_still_sync_reset_state(self):
        """Passing precomputed_kv_page_indices must still synchronize reset_state
        even when kv_indices is a non-empty device tensor."""
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        decode_req.metadata_buffer_index = 0
        queue = _deferring_queue([decode_req])
        order = []
        queue.scheduler.device_module = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(
                synchronize=lambda: order.append("sync")
            )
        )
        receiver.send_metadata.side_effect = lambda *args, **kwargs: order.append(
            "send"
        )
        fake_cuda_indices = SimpleNamespace(
            device=torch.device("cuda"), numel=lambda: 4
        )
        queue._send_kv_metadata(
            decode_req,
            fake_cuda_indices,
            page_size=4,
            metadata_buffer_preassigned=True,
            reset_state=lambda: order.append("reset"),
            precomputed_kv_page_indices=np.array([0], dtype=np.int32),
        )
        self.assertEqual(order, ["reset", "sync", "send"])

    def test_move_preallocated_scopes_and_restores_admission_stats(self):
        """move_preallocated activates _HostStagedAdmissionStats and restores it on exit/error."""
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
        seen = []
        orig_budgets = queue._allocatable_token_budgets

        def spy_budgets(*args, **kwargs):
            seen.append(queue._host_staged_admission_stats is not None)
            return orig_budgets(*args, **kwargs)

        queue._allocatable_token_budgets = spy_budgets
        queue.move_preallocated(queue.transfer_queue.queue)
        self.assertTrue(seen and all(seen))
        self.assertIsNone(queue._host_staged_admission_stats)

        def failing_budgets(*args, **kwargs):
            raise RuntimeError("boom")

        queue_err = _deferring_queue([_decode_req(_PollingReceiver())])
        queue_err._allocatable_token_budgets = failing_budgets
        with self.assertRaisesRegex(RuntimeError, "boom"):
            queue_err.move_preallocated(queue_err.transfer_queue.queue)
        self.assertIsNone(queue_err._host_staged_admission_stats)

    def test_batched_publish_pinned_alloc_fallback_and_mixed_epoch(self):
        """A pinned-buffer allocation RuntimeError falls back to a pageable
        batched host copy, and mixed move_epoch uses wait_stream."""
        from sglang.srt.disaggregation.decode import _PendingPublish

        reqs = [_decode_req(_PollingReceiver()), _decode_req(_PollingReceiver())]
        for idx, dreq in enumerate(reqs):
            dreq.req.rid = f"fb-{idx}"
            dreq.req.kv.req_pool_idx = idx
            dreq.metadata_buffer_index = idx
            dreq.awaiting_publish = True
        queue = _deferring_queue(reqs)

        class _FakeCudaTensor:
            def __init__(self, data: torch.Tensor):
                self._data = data
                self.device = SimpleNamespace(type="cuda")
                self.dtype = data.dtype

            def to(self, target):
                if target == "cpu":
                    return self._data
                return _FakeCudaTensor(self._data.to(target))

        raw_table = torch.arange(2 * 8, dtype=torch.int32).reshape(2, 8)
        queue.req_to_token_pool.req_to_token = raw_table
        queue.token_to_kv_pool_allocator.translate_kv_indices_for_transfer = (
            lambda t: _FakeCudaTensor(t)
        )
        self.storage = _HoldingStorage(epochs=(1,))
        queue._pending_publish = [
            _PendingPublish(
                allocated=MagicMock(),
                decode_req=reqs[0],
                dst_kv_indices=raw_table[0][:4],
                prefix_len=0,
                total_prefix_len=0,
                fill_len=4,
                move_epoch=1,
            ),
            _PendingPublish(
                allocated=MagicMock(),
                decode_req=reqs[1],
                dst_kv_indices=raw_table[1][:4],
                prefix_len=0,
                total_prefix_len=0,
                fill_len=4,
                move_epoch=0,
            ),
        ]
        with (
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=_local_reduce,
            ),
            patch(
                "sglang.srt.disaggregation.decode.is_pin_memory_available",
                return_value=True,
            ),
            patch(
                "sglang.srt.disaggregation.decode.torch.empty",
                side_effect=RuntimeError("pinned alloc failed"),
            ),
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_stream.assert_called_once()
        queue._publish_stream.wait_event.assert_not_called()
        for idx, dreq in enumerate(reqs):
            self.assertFalse(dreq.awaiting_publish)
            dreq.kv_receiver.send_metadata.assert_called_once()
            pages = dreq.kv_receiver.send_metadata.call_args.args[0]
            self.assertEqual(pages.tolist(), list(range(idx * 8, idx * 8 + 4)))
        self.assertEqual(len(self.storage.ended), 2)


class TestDecodePreallocReclaim(CustomTestCase):
    """Admission credits evictable radix pages; each path must free them
    before _pre_alloc takes a request slot."""

    def setUp(self):
        _patch_decode_queue_env(self)

    def test_new_request_reclaims_evictable_pages_before_taking_a_slot(self):
        """A decode radix cache credits evictable pages to a full-attention
        admission; a reclaim shortfall must reject the request before _pre_alloc."""
        receiver = _PollingReceiver()
        receiver.abort = MagicMock()
        decode_req = _decode_req(receiver)
        decode_req.req.return_logprob = False
        queue = _deferring_queue([decode_req])
        queue.request_retirer = leaving_retirer()
        queue.kv_manager.enable_deferred_decode_kv_release = False
        queue._match_prefix_and_lock = MagicMock(
            return_value=DecodePrefixMatch(
                prefix_indices=torch.empty(0, dtype=torch.int64),
                l2_host_hit_length=0,
                l3_storage_hit_length=0,
                last_device_node=None,
            )
        )
        queue._reclaim_prealloc_capacity = MagicMock(
            return_value="KV eviction insufficient: needed=8, available=4"
        )
        with (
            get_disagg().override(disaggregation_decode_enable_radix_cache=True),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as abort,
        ):
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue),
                ([], [decode_req]),
            )

        queue._reclaim_prealloc_capacity.assert_called_once()
        queue._pre_alloc.assert_not_called()
        self.assertEqual(
            abort.call_args.kwargs["status_code"], HTTPStatus.SERVICE_UNAVAILABLE
        )
        receiver.abort.assert_called_once()
        self.assertTrue(receiver.clear_called)

    def test_swa_prealloc_reclaims_the_full_side_too(self):
        """A decode radix cache credits evictable full-attention pages to an SWA
        admission too; reclaim must free them, not only the sliding window."""
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        full_layers = [0, 4]
        kv_pool = SWAKVPool(
            size=64,
            size_swa=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[i for i in range(8) if i not in full_layers],
            full_attention_layer_ids=full_layers,
            device="cpu",
        )
        for full_tokens_freed, ready in ((16, True), (0, False)):
            with self.subTest(full_tokens_freed=full_tokens_freed):
                allocator = SWATokenToKVPoolAllocator(
                    size=64,
                    size_swa=32,
                    page_size=1,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=kv_pool,
                    need_sort=False,
                )
                # 16 full-attention tokens free, the window side untouched.
                cached = allocator.full_attn_allocator.alloc(48)
                tree_cache = MagicMock()
                tree_cache.supports_prefix_sharing.return_value = True
                tree_cache.evict_for_alloc.side_effect = lambda demand: (
                    allocator.full_attn_allocator.free(cached[:full_tokens_freed])
                    if demand.full_tokens
                    else None
                )
                demand = KVDemand(
                    full_tokens=32,
                    window_tokens=dict.fromkeys(allocator.window_pool_names(), 16),
                )

                shortfall = allocator.reclaim_for_prealloc(tree_cache, demand)

                tree_cache.evict_for_alloc.assert_called_once()
                self.assertEqual(
                    tree_cache.evict_for_alloc.call_args.args[0].full_tokens, 32
                )
                if ready:
                    self.assertIsNone(shortfall)
                else:
                    self.assertIn("needed=32", shortfall)

    def test_resume_reclaims_evictable_pages_before_taking_a_slot(self):
        """A separate-pool budget credits evictable radix pages; resume must
        free them before _pre_alloc, and keep the request queued if it cannot."""
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        for pages_freed_by_eviction, resumes in ((1, True), (0, False)):
            with self.subTest(pages_freed_by_eviction=pages_freed_by_eviction):
                allocator = PagedTokenToKVPoolAllocator(
                    size=64,
                    page_size=16,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=SimpleNamespace(page_size=16),
                    need_sort=False,
                )
                cached = allocator.alloc(48)
                tree_cache = MagicMock()
                tree_cache.supports_prefix_sharing.return_value = True
                tree_cache.full_evictable_size.return_value = 48
                tree_cache.evict_for_alloc.side_effect = lambda _demand: allocator.free(
                    cached[: 16 * pages_freed_by_eviction]
                )
                # 31 prompt + 2 written outputs = 32 tokens, two pages; 16 are free.
                req = FakeReq(
                    rid="r",
                    is_retracted=True,
                    origin_input_ids=[0] * 31,
                    output_ids=[1, 2],
                    kv=SimpleNamespace(req_pool_idx=3),
                )
                queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                queue.retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
                move([req], queue.retracted_queue)
                queue.req_to_token_pool = SimpleNamespace(available_size=lambda: 4)
                queue.token_to_kv_pool_allocator = allocator
                queue.tree_cache = tree_cache
                queue.draft_kv_ring = None
                queue.corrector_context = None
                queue._uses_swa_reservation = MagicMock(return_value=False)
                queue._allocatable_token_budgets = MagicMock(return_value=64)
                queue._prealloc_required = MagicMock(return_value=(32, {}))
                queue._pending_state_slots = MagicMock(return_value=0)
                queue._prealloc_demand = MagicMock(
                    side_effect=lambda _req, tokens, **_: KVDemand(full_tokens=tokens)
                )
                queue._pre_alloc = MagicMock(
                    side_effect=lambda _req: self.assertGreaterEqual(
                        allocator.available_size(), 32
                    )
                )
                with (
                    patch(
                        "sglang.srt.disaggregation.decode.ensure_mamba_capacity",
                        return_value=True,
                    ),
                    patch("sglang.srt.disaggregation.decode.restore_kv_cache"),
                    patch(
                        "sglang.srt.disaggregation.decode.get_schedule",
                        return_value=SimpleNamespace(launches_before_result=False),
                    ),
                ):
                    resumed = queue.move_resumed(IndexedReqList(ListKind.WAITING))

                tree_cache.evict_for_alloc.assert_called_once()
                if resumes:
                    self.assertEqual(resumed, [req])
                    queue._pre_alloc.assert_called_once_with(req)
                else:
                    self.assertEqual(resumed, [])
                    self.assertTrue(req.is_retracted)
                    self.assertIn(req, list(queue.retracted_queue))
                    queue._pre_alloc.assert_not_called()

    def test_hisparse_reclaims_on_the_logical_pool_it_takes_from(self):
        """A HiSparse decode preallocation takes logical rows only and its
        budget prices only the logical pool; a full device pool must not
        refuse it."""
        from sglang.srt.mem_cache.allocator.hisparse import (
            HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        for logical_tokens_cached, ready in ((0, True), (48, False)):
            with self.subTest(logical_tokens_cached=logical_tokens_cached):
                # 64 logical tokens over a 32-token device pool, pages of 16.
                allocator = HiSparseTokenToKVPoolAllocator(
                    size=32,
                    page_size=16,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=SimpleNamespace(
                        page_size=16, register_mapping=lambda _mapping: None
                    ),
                    need_sort=False,
                    host_to_device_ratio=2,
                )
                # Running requests hold the whole device pool.
                self.assertIsNotNone(allocator.hisparse_attn_allocator.alloc(32))
                if logical_tokens_cached:
                    allocator.logical_attn_allocator.alloc(logical_tokens_cached)

                shortfall = allocator.reclaim_for_prealloc(
                    None, KVDemand(full_tokens=32)
                )

                if ready:
                    self.assertIsNone(shortfall)
                else:
                    self.assertIn("needed=32", shortfall)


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

    def test_required_alloc_tokens_matches_get_num_new_pages(self):
        from sglang.srt.mem_cache.utils import get_num_new_pages

        queue = self._queue()
        for page_size in (1, 4, 16, 64):
            queue.token_to_kv_pool_allocator.page_size = page_size
            for fill_len in (0, 1, 4, 15, 16, 17, 65, 128):
                for prefix_len in (0, 1, 4, 16, fill_len):
                    if prefix_len > fill_len:
                        continue
                    expected = (
                        fill_len - prefix_len
                        if page_size == 1
                        else get_num_new_pages(
                            seq_lens=torch.tensor([fill_len], dtype=torch.int64),
                            prefix_lens=torch.tensor([prefix_len], dtype=torch.int64),
                            page_size=page_size,
                        )
                        * page_size
                    )
                    self.assertEqual(
                        queue._required_alloc_tokens(
                            fill_len=fill_len, prefix_len=prefix_len
                        ),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
